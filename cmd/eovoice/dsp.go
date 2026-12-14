package main

import (
	"fmt"
	"math"
	"math/cmplx"
	"sort"
)

// Pure-Go DSP foundations for the full-Go direction (docs/EOVOICE-HANDOFF.md
// roadmap 1-3): FFT, OpenVoice-style magnitude spectrogram, log-mel, and an
// autocorrelation F0 estimator used for multi-teacher routing. Zero deps.

// FFT computes the DFT of x in place (len must be a power of two) using an
// iterative radix-2 Cooley-Tukey transform.
func FFT(x []complex128) error {
	n := len(x)
	if n == 0 || n&(n-1) != 0 {
		return fmt.Errorf("fft: length %d is not a power of two", n)
	}
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j &^= bit
		}
		j |= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		ang := -2 * math.Pi / float64(size)
		wSize := complex(math.Cos(ang), math.Sin(ang))
		for i := 0; i < n; i += size {
			w := complex(1, 0)
			half := size / 2
			for j := 0; j < half; j++ {
				u := x[i+j]
				v := x[i+j+half] * w
				x[i+j] = u + v
				x[i+j+half] = u - v
				w *= wSize
			}
		}
	}
	return nil
}

// HannWindow returns a periodic Hann window (torch.hann_window default).
func HannWindow(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 0.5 * (1 - math.Cos(2*math.Pi*float64(i)/float64(n)))
	}
	return w
}

// reflectPad mirrors torch F.pad(mode="reflect"): pad must be smaller
// than the signal length. It errors instead of silently capping the pad
// (which would fabricate a spectrogram torch would refuse to compute).
func reflectPad(y []float32, pad int) ([]float32, error) {
	if pad < 0 {
		return nil, fmt.Errorf("reflectPad: negative pad %d", pad)
	}
	if pad == 0 {
		return append([]float32(nil), y...), nil
	}
	if pad >= len(y) {
		return nil, fmt.Errorf("reflectPad: pad %d >= signal length %d", pad, len(y))
	}
	out := make([]float32, 0, len(y)+2*pad)
	for i := pad; i >= 1; i-- {
		out = append(out, y[i])
	}
	out = append(out, y...)
	for i := len(y) - 2; i >= len(y)-1-pad; i-- {
		out = append(out, y[i])
	}
	return out, nil
}

// Spectrogram mirrors OpenVoice/VITS spectrogram_torch(center=False):
// reflect-pad by (filterLength-hopLength)/2 on both sides, periodic Hann
// window of winLength centred in a filterLength FFT frame, magnitude
// sqrt(re^2+im^2+1e-6). Result is [filterLength/2+1][frames], the exact
// tensor layout ref_enc / voice_conversion consume (before transpose).
// filterLength must be a power of two; winLength <= filterLength.
func Spectrogram(y []float32, filterLength, hopLength, winLength int) ([][]float32, error) {
	if filterLength <= 0 || filterLength&(filterLength-1) != 0 {
		return nil, fmt.Errorf("spectrogram: filter_length %d not a power of two", filterLength)
	}
	if hopLength <= 0 || winLength <= 0 || winLength > filterLength {
		return nil, fmt.Errorf("spectrogram: bad hop/win %d/%d", hopLength, winLength)
	}
	if len(y) == 0 {
		return nil, fmt.Errorf("spectrogram: empty signal")
	}
	padded, err := reflectPad(y, (filterLength-hopLength)/2)
	if err != nil {
		return nil, fmt.Errorf("spectrogram: signal too short: %w", err)
	}
	if len(padded) < filterLength {
		return nil, fmt.Errorf("spectrogram: padded signal %d shorter than filter_length %d", len(padded), filterLength)
	}
	frames := 1 + (len(padded)-filterLength)/hopLength
	win := HannWindow(winLength)
	winOff := (filterLength - winLength) / 2
	bins := filterLength/2 + 1
	spec := make([][]float32, bins)
	for b := range spec {
		spec[b] = make([]float32, frames)
	}
	buf := make([]complex128, filterLength)
	for f := 0; f < frames; f++ {
		for i := range buf {
			buf[i] = 0
		}
		start := f * hopLength
		for i := 0; i < winLength; i++ {
			idx := start + winOff + i
			if idx < len(padded) {
				buf[winOff+i] = complex(float64(padded[idx])*win[i], 0)
			}
		}
		if err := FFT(buf); err != nil {
			return nil, err
		}
		for b := 0; b < bins; b++ {
			m := cmplx.Abs(buf[b])
			spec[b][f] = float32(math.Sqrt(m*m + 1e-6))
		}
	}
	return spec, nil
}

// LogMel computes a log-mel spectrogram from a magnitude spectrogram using
// HTK mel scale triangular filters between fMin and fMax (fMax<=0 => sr/2).
func LogMel(spec [][]float32, sampleRate, nMels int, fMin, fMax float64) ([][]float32, error) {
	if len(spec) == 0 || nMels <= 0 || sampleRate <= 0 {
		return nil, fmt.Errorf("logmel: bad args bins=%d mels=%d sr=%d", len(spec), nMels, sampleRate)
	}
	if fMax <= 0 {
		fMax = float64(sampleRate) / 2
	}
	bins := len(spec)
	frames := len(spec[0])
	hzToMel := func(hz float64) float64 { return 2595 * math.Log10(1+hz/700) }
	melToHz := func(m float64) float64 { return 700 * (math.Pow(10, m/2595) - 1) }
	lo, hi := hzToMel(fMin), hzToMel(fMax)
	pts := make([]float64, nMels+2) // bin indices of filter corners
	for i := range pts {
		hz := melToHz(lo + (hi-lo)*float64(i)/float64(nMels+1))
		pts[i] = hz * float64(2*(bins-1)) / float64(sampleRate)
	}
	out := make([][]float32, nMels)
	for m := 0; m < nMels; m++ {
		out[m] = make([]float32, frames)
		l, c, r := pts[m], pts[m+1], pts[m+2]
		for f := 0; f < frames; f++ {
			var acc float64
			for b := 0; b < bins; b++ {
				bf := float64(b)
				var w float64
				switch {
				case bf > l && bf <= c && c > l:
					w = (bf - l) / (c - l)
				case bf > c && bf < r && r > c:
					w = (r - bf) / (r - c)
				}
				if w > 0 {
					acc += w * float64(spec[b][f])
				}
			}
			out[m][f] = float32(math.Log(acc + 1e-10))
		}
	}
	return out, nil
}

// EstimateF0Median estimates median voiced F0 (Hz) by per-frame normalized
// autocorrelation. Returns 0 if no voiced frame passes the energy/periodicity
// gates. Good enough for teacher routing (male/female/expressive bands),
// not a pitch tracker for scoring.
func EstimateF0Median(w WAV) float64 {
	if w.SampleRate <= 0 || len(w.Samples) < w.SampleRate/10 {
		return 0
	}
	const (
		frameMS = 40
		hopMS   = 20
		minHz   = 60.0
		maxHz   = 400.0
	)
	sr := float64(w.SampleRate)
	frame := int(sr * frameMS / 1000)
	hop := int(sr * hopMS / 1000)
	minLag := int(sr / maxHz)
	maxLag := int(sr / minHz)
	if maxLag >= frame {
		maxLag = frame - 1
	}
	var f0s []float64
	for start := 0; start+frame <= len(w.Samples); start += hop {
		seg := w.Samples[start : start+frame]
		var mean, energy float64
		for _, s := range seg {
			mean += float64(s)
		}
		mean /= float64(frame)
		x := make([]float64, frame)
		for i, s := range seg {
			x[i] = float64(s) - mean
			energy += x[i] * x[i]
		}
		if energy/float64(frame) < 1e-5 { // ~ -50 dBFS RMS gate
			continue
		}
		// Normalized autocorrelation per lag.
		corrs := make([]float64, maxLag+2)
		maxCorr := 0.0
		for lag := minLag; lag <= maxLag; lag++ {
			var num, denA, denB float64
			for i := 0; i+lag < frame; i++ {
				num += x[i] * x[i+lag]
				denA += x[i] * x[i]
				denB += x[i+lag] * x[i+lag]
			}
			if denA <= 0 || denB <= 0 {
				continue
			}
			corrs[lag] = num / math.Sqrt(denA*denB)
			if corrs[lag] > maxCorr {
				maxCorr = corrs[lag]
			}
		}
		if maxCorr <= 0.55 {
			continue
		}
		// Octave guard: take the shortest local peak that is nearly as
		// strong as the global maximum. The threshold must be tight
		// (99%): with a 2nd harmonic 20 dB above the fundamental, the
		// half-period correlation is already ~98% of the true-period
		// peak, and a looser guard reports double the F0.
		bestLag := 0
		for lag := minLag; lag <= maxLag; lag++ {
			if corrs[lag] < 0.99*maxCorr {
				continue
			}
			if lag > minLag && corrs[lag] < corrs[lag-1] {
				continue // not a local peak
			}
			if lag < maxLag && corrs[lag] < corrs[lag+1] {
				continue
			}
			bestLag = lag
			break
		}
		if bestLag == 0 {
			continue
		}
		// Parabolic interpolation around the peak lag for sub-sample F0.
		lagF := float64(bestLag)
		if bestLag > minLag && bestLag < maxLag {
			a, b, c := corrs[bestLag-1], corrs[bestLag], corrs[bestLag+1]
			if den := a - 2*b + c; den != 0 {
				shift := 0.5 * (a - c) / den
				if shift > -1 && shift < 1 {
					lagF += shift
				}
			}
		}
		f0s = append(f0s, sr/lagF)
	}
	if len(f0s) == 0 {
		return 0
	}
	sort.Float64s(f0s)
	return f0s[len(f0s)/2]
}
