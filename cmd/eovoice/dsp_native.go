package main

import (
	"fmt"
	"math"
)

// Native-clone DSP ports of the librosa calls in tools/vc_worker.py:
// resample (soxr-quality windowed sinc instead of ResampleLinear),
// effects.trim / effects.split (frame max-amplitude vs top_db), and
// the speaker-embedding chunking from _extract_se_from_audio.

// ResampleSinc resamples mono audio with a Blackman-windowed sinc
// kernel (32 zero crossings, cutoff 0.95*min(1, dst/src) Nyquist).
// Close enough to librosa/soxr for embedding extraction and
// conversion input; identity when rates already match.
func ResampleSinc(w WAV, targetSR int) WAV {
	if w.SampleRate == targetSR || len(w.Samples) == 0 || w.SampleRate <= 0 || targetSR <= 0 {
		return WAV{SampleRate: targetSR, Samples: append([]float32(nil), w.Samples...)}
	}
	ratio := float64(targetSR) / float64(w.SampleRate) // out per in
	outLen := int(math.Round(float64(len(w.Samples)) * ratio))
	out := make([]float32, outLen)
	cutoff := math.Min(1, ratio) * 0.95
	const zeroCrossings = 32.0
	halfWidth := zeroCrossings / cutoff // in input samples
	for i := 0; i < outLen; i++ {
		center := float64(i) / ratio
		lo := int(math.Ceil(center - halfWidth))
		hi := int(math.Floor(center + halfWidth))
		var acc, norm float64
		for j := lo; j <= hi; j++ {
			if j < 0 || j >= len(w.Samples) {
				continue
			}
			x := (float64(j) - center) * cutoff
			var sinc float64
			if math.Abs(x) < 1e-9 {
				sinc = 1
			} else {
				sinc = math.Sin(math.Pi*x) / (math.Pi * x)
			}
			// Blackman window over the kernel support.
			t := (float64(j) - center) / halfWidth // -1..1
			win := 0.42 - 0.5*math.Cos(math.Pi*(t+1)) + 0.08*math.Cos(2*math.Pi*(t+1))
			k := sinc * win
			acc += float64(w.Samples[j]) * k
			norm += k
		}
		if norm != 0 {
			out[i] = float32(acc / norm) // norm preserves DC gain at edges
		}
	}
	return WAV{SampleRate: targetSR, Samples: out}
}

// nonsilentFrames mirrors librosa.effects._signal_to_frame_nonsilent
// with defaults frame_length=2048, hop_length=512, aggregate=max,
// ref=global max: a frame is non-silent when its peak amplitude is
// within topDB of the signal peak.
func nonsilentFrames(y []float32, topDB float64) []bool {
	const frameLen, hop = 2048, 512
	if len(y) == 0 {
		return nil
	}
	var peak float64
	for _, s := range y {
		if a := math.Abs(float64(s)); a > peak {
			peak = a
		}
	}
	if peak == 0 {
		return nil
	}
	thresh := peak * math.Pow(10, -topDB/20)
	nFrames := 1
	if len(y) > frameLen {
		nFrames = 1 + (len(y)-frameLen)/hop
	}
	out := make([]bool, nFrames)
	for f := 0; f < nFrames; f++ {
		start := f * hop
		end := start + frameLen
		if end > len(y) {
			end = len(y)
		}
		for _, s := range y[start:end] {
			if math.Abs(float64(s)) > thresh {
				out[f] = true
				break
			}
		}
	}
	return out
}

// SplitSilence mirrors librosa.effects.split(y, top_db): sample
// intervals [start, end) of non-silent regions, merged when frames
// touch, clipped to the signal.
func SplitSilence(y []float32, topDB float64) [][2]int {
	const frameLen, hop = 2048, 512
	frames := nonsilentFrames(y, topDB)
	var intervals [][2]int
	for f, on := range frames {
		if !on {
			continue
		}
		start, end := f*hop, f*hop+frameLen
		if end > len(y) {
			end = len(y)
		}
		if n := len(intervals); n > 0 && start <= intervals[n-1][1] {
			if end > intervals[n-1][1] {
				intervals[n-1][1] = end
			}
		} else {
			intervals = append(intervals, [2]int{start, end})
		}
	}
	return intervals
}

// TrimSilence mirrors vc_worker._trim_silence: librosa trim at topDB
// plus padMS of context kept on both sides. Signals shorter than
// 50 ms pass through untouched (worker behaviour).
func TrimSilence(y []float32, sr int, topDB, padMS float64) []float32 {
	if sr <= 0 || len(y) < sr/20 {
		return append([]float32(nil), y...)
	}
	intervals := SplitSilence(y, topDB)
	if len(intervals) == 0 {
		return append([]float32(nil), y...)
	}
	pad := int(float64(sr) * padMS / 1000)
	start := intervals[0][0] - pad
	if start < 0 {
		start = 0
	}
	end := intervals[len(intervals)-1][1] + pad
	if end > len(y) {
		end = len(y)
	}
	return append([]float32(nil), y[start:end]...)
}

// TrimSpeech trims leading/trailing silence while protecting quiet unvoiced
// final fricatives (-s, -ŝ, -f) that sit 22-32 dB below vowel peaks in male
// voices. A frame counts as non-silent if either its broadband amplitude OR
// its 1st-order pre-emphasized amplitude (y[i] - 0.95*y[i-1], which boosts
// 4-8 kHz sibilants by ~12 dB relative to vowels) is within topDB of peak.
func TrimSpeech(y []float32, sr int, topDB, padMS float64) []float32 {
	if sr <= 0 || len(y) < sr/20 {
		return append([]float32(nil), y...)
	}
	pre := make([]float32, len(y))
	pre[0] = y[0]
	for i := 1; i < len(y); i++ {
		pre[i] = y[i] - 0.95*y[i-1]
	}
	ivBroad := SplitSilence(y, topDB)
	ivPre := SplitSilence(pre, topDB)
	if len(ivBroad) == 0 && len(ivPre) == 0 {
		return append([]float32(nil), y...)
	}
	start, end := len(y), 0
	for _, ivs := range [][][2]int{ivBroad, ivPre} {
		if len(ivs) == 0 {
			continue
		}
		if ivs[0][0] < start {
			start = ivs[0][0]
		}
		if ivs[len(ivs)-1][1] > end {
			end = ivs[len(ivs)-1][1]
		}
	}
	pad := int(float64(sr) * padMS / 1000)
	start -= pad
	end += pad
	if start < 0 {
		start = 0
	}
	if end > len(y) {
		end = len(y)
	}
	if start >= end {
		return append([]float32(nil), y...)
	}
	return append([]float32(nil), y[start:end]...)
}

// EmbeddingChunks ports _extract_se_from_audio's chunking: split at
// top_db=32, accumulate active segments to >=1.5 s, cut into <=5 s
// pieces (>=0.6 s kept), keep a >=0.4 s tail (or any tail when nothing
// else), fall back to the whole signal.
func EmbeddingChunks(y []float32, sr int) [][]float32 {
	intervals := SplitSilence(y, 32)
	var chunks [][]float32
	var buf []float32
	minLen := int(float64(sr) * 1.5)
	maxLen := int(float64(sr) * 5.0)
	for _, iv := range intervals {
		buf = append(buf, y[iv[0]:iv[1]]...)
		if len(buf) >= minLen {
			for off := 0; off < len(buf); off += maxLen {
				end := off + maxLen
				if end > len(buf) {
					end = len(buf)
				}
				if end-off >= int(float64(sr)*0.6) {
					chunks = append(chunks, append([]float32(nil), buf[off:end]...))
				}
			}
			buf = nil
		}
	}
	if len(buf) > 0 && (len(buf) >= int(float64(sr)*0.4) || len(chunks) == 0) {
		chunks = append(chunks, buf)
	}
	if len(chunks) == 0 {
		if len(y) == 0 {
			return nil
		}
		chunks = [][]float32{append([]float32(nil), y...)}
	}
	return chunks
}

// fadeNormalize mirrors vc_worker synth_ref post-processing.
func fadeNormalize(y []float32, sr int) []float32 {
	return PeakNormalize(CosineFade(y, sr, 15), 0.90)
}

var errNoAudio = fmt.Errorf("no audio samples")
