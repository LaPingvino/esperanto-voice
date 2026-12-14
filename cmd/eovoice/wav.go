package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
)

// WAV holds mono float32 samples in [-1, 1] at SampleRate Hz.
type WAV struct {
	SampleRate int
	Samples    []float32
}

// Duration returns audio length in seconds.
func (w WAV) Duration() float64 {
	if w.SampleRate <= 0 {
		return 0
	}
	return float64(len(w.Samples)) / float64(w.SampleRate)
}

// ReadWAV loads a standard 16-bit PCM (or 32-bit float) mono/stereo WAV file
// and downmixes to mono float32.
func ReadWAV(path string) (WAV, error) {
	f, err := os.Open(path)
	if err != nil {
		return WAV{}, err
	}
	defer f.Close()

	var hdr [12]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return WAV{}, fmt.Errorf("read wav header %s: %w", path, err)
	}
	if string(hdr[0:4]) != "RIFF" || string(hdr[8:12]) != "WAVE" {
		return WAV{}, fmt.Errorf("%s: not a RIFF/WAVE file", path)
	}

	var audioFmt, numCh, bitsPerSample uint16
	var sampleRate uint32
	var data []byte

	for {
		var chdr [8]byte
		_, err := io.ReadFull(f, chdr[:])
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			break
		}
		if err != nil {
			return WAV{}, err
		}
		id := string(chdr[0:4])
		size := binary.LittleEndian.Uint32(chdr[4:8])
		buf := make([]byte, size)
		if _, err := io.ReadFull(f, buf); err != nil {
			return WAV{}, err
		}
		if size%2 == 1 {
			_, _ = f.Seek(1, io.SeekCurrent)
		}
		switch id {
		case "fmt ":
			if len(buf) < 16 {
				return WAV{}, fmt.Errorf("%s: truncated fmt chunk", path)
			}
			audioFmt = binary.LittleEndian.Uint16(buf[0:2])
			numCh = binary.LittleEndian.Uint16(buf[2:4])
			sampleRate = binary.LittleEndian.Uint32(buf[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(buf[14:16])
		case "data":
			data = buf
		}
	}
	if sampleRate == 0 || numCh == 0 || len(data) == 0 {
		return WAV{}, fmt.Errorf("%s: incomplete wav (sr=%d ch=%d data=%d)", path, sampleRate, numCh, len(data))
	}

	var samples []float32
	switch {
	case audioFmt == 1 && bitsPerSample == 16:
		frameBytes := int(numCh) * 2
		nFrames := len(data) / frameBytes
		samples = make([]float32, nFrames)
		for i := 0; i < nFrames; i++ {
			var acc float32
			for c := 0; c < int(numCh); c++ {
				off := i*frameBytes + c*2
				v := int16(binary.LittleEndian.Uint16(data[off : off+2]))
				acc += float32(v) / 32768.0
			}
			samples[i] = acc / float32(numCh)
		}
	case audioFmt == 3 && bitsPerSample == 32:
		frameBytes := int(numCh) * 4
		nFrames := len(data) / frameBytes
		samples = make([]float32, nFrames)
		for i := 0; i < nFrames; i++ {
			var acc float32
			for c := 0; c < int(numCh); c++ {
				off := i*frameBytes + c*4
				bits := binary.LittleEndian.Uint32(data[off : off+4])
				acc += math.Float32frombits(bits)
			}
			samples[i] = acc / float32(numCh)
		}
	default:
		return WAV{}, fmt.Errorf("%s: unsupported wav format=%d bits=%d", path, audioFmt, bitsPerSample)
	}

	return WAV{SampleRate: int(sampleRate), Samples: samples}, nil
}

// WriteWAV writes a 16-bit PCM mono WAV file.
func WriteWAV(path string, w WAV) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	dataBytes := uint32(len(w.Samples) * 2)
	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], 36+dataBytes)
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(hdr[22:24], 1) // mono
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(w.SampleRate))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(w.SampleRate*2))
	binary.LittleEndian.PutUint16(hdr[32:34], 2)
	binary.LittleEndian.PutUint16(hdr[34:36], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], dataBytes)

	if _, err := f.Write(hdr[:]); err != nil {
		return err
	}
	pcm := make([]byte, len(w.Samples)*2)
	for i, s := range w.Samples {
		if s > 1 {
			s = 1
		} else if s < -1 {
			s = -1
		}
		v := int16(math.Round(float64(s) * 32767.0))
		binary.LittleEndian.PutUint16(pcm[i*2:i*2+2], uint16(v))
	}
	_, err = f.Write(pcm)
	return err
}

// CosineFade applies a raised-cosine fade-in and fade-out of fadeMS milliseconds.
func CosineFade(samples []float32, sr int, fadeMS float64) []float32 {
	out := append([]float32(nil), samples...)
	n := int(float64(sr) * fadeMS / 1000.0)
	if n > len(out)/4 {
		n = len(out) / 4
	}
	if n < 2 {
		return out
	}
	for i := 0; i < n; i++ {
		g := float32(0.5 * (1.0 - math.Cos(math.Pi*float64(i)/float64(n-1))))
		out[i] *= g
		out[len(out)-1-i] *= g
	}
	return out
}

// PeakNormalize scales samples to targetPeak (e.g. 0.90).
func PeakNormalize(samples []float32, targetPeak float32) []float32 {
	out := append([]float32(nil), samples...)
	var peak float32
	for _, s := range out {
		a := float32(math.Abs(float64(s)))
		if a > peak {
			peak = a
		}
	}
	if peak < 1e-6 {
		return out
	}
	scale := targetPeak / peak
	for i := range out {
		v := out[i] * scale
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		out[i] = v
	}
	return out
}

// ResampleLinear resamples mono audio to targetSR (sufficient for short menu stitching).
func ResampleLinear(w WAV, targetSR int) WAV {
	if w.SampleRate == targetSR || len(w.Samples) == 0 {
		return WAV{SampleRate: targetSR, Samples: append([]float32(nil), w.Samples...)}
	}
	ratio := float64(w.SampleRate) / float64(targetSR)
	outLen := int(math.Round(float64(len(w.Samples)) / ratio))
	out := make([]float32, outLen)
	for i := 0; i < outLen; i++ {
		pos := float64(i) * ratio
		idx := int(pos)
		frac := float32(pos - float64(idx))
		if idx+1 < len(w.Samples) {
			out[i] = w.Samples[idx]*(1-frac) + w.Samples[idx+1]*frac
		} else if idx < len(w.Samples) {
			out[i] = w.Samples[idx]
		}
	}
	return WAV{SampleRate: targetSR, Samples: out}
}

// StitchMenu concatenates multiple WAV files with peak normalization, cosine
// fades, and a clean silence gap + optional subtle separator beep between items.
func StitchMenu(paths []string, outPath string, gapMS float64, beep bool) (float64, error) {
	if len(paths) == 0 {
		return 0, fmt.Errorf("no input WAV files")
	}
	const targetSR = 22050
	gapSamples := make([]float32, int(float64(targetSR)*gapMS/1000.0))
	preBeepGap := make([]float32, targetSR*120/1000)

	makeBeep := func(idx int) []float32 {
		// Gentle rising sine pip (520 Hz + 55*idx Hz, 85 ms) so listeners know which option is next.
		n := targetSR * 85 / 1000
		freq := 520.0 + float64(idx%8)*55.0
		buf := make([]float32, n)
		for i := 0; i < n; i++ {
			env := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(n-1)))
			buf[i] = float32(0.14 * env * math.Sin(2.0*math.Pi*freq*float64(i)/float64(targetSR)))
		}
		return buf
	}

	var combined []float32
	for i, p := range paths {
		w, err := ReadWAV(p)
		if err != nil {
			return 0, err
		}
		w = ResampleLinear(w, targetSR)
		s := PeakNormalize(CosineFade(w.Samples, targetSR, 15.0), 0.88)
		if i > 0 {
			combined = append(combined, gapSamples...)
		}
		if beep {
			combined = append(combined, makeBeep(i)...)
			combined = append(combined, preBeepGap...)
		}
		combined = append(combined, s...)
	}
	combined = append(combined, preBeepGap...)
	out := WAV{SampleRate: targetSR, Samples: combined}
	if err := WriteWAV(outPath, out); err != nil {
		return 0, err
	}
	return out.Duration(), nil
}
