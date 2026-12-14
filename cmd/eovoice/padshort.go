package main

import (
	"math"
	"strings"
)

// IsIsolatedSingleWord reports whether text is a truly isolated single word or
// letter name (1..maxRunes characters after stripping trailing .!?, zero spaces
// or internal punctuation). Multi-word lines like "A, avo.", "Bo. Birdo.",
// "Mi ripetas.", or "Mi povas!" must never be carrier-trimmed.
func IsIsolatedSingleWord(text string, maxRunes int) (string, bool) {
	if maxRunes <= 0 {
		maxRunes = 8
	}
	inner := strings.TrimRight(strings.TrimSpace(text), ".!?")
	runes := []rune(inner)
	if len(runes) == 0 || len(runes) > maxRunes {
		return "", false
	}
	for _, r := range runes {
		if strings.ContainsRune(" ,.;:!?—–-\n\t", r) {
			return "", false
		}
	}
	return inner, true
}

func activeDurationSec(y []float32, sr int) float64 {
	if len(y) < 32 || sr <= 0 {
		return 0
	}
	var pk float32
	for _, s := range y {
		if a := float32(math.Abs(float64(s))); a > pk {
			pk = a
		}
	}
	if pk < 1e-5 {
		return 0
	}
	thr := pk * 0.05
	first, last := -1, -1
	for i, s := range y {
		if float32(math.Abs(float64(s))) > thr {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	if first < 0 || last <= first {
		return 0
	}
	return float64(last-first) / float64(sr)
}

// sliceCarrierMiddle extracts the target word from a double-comma carrier
// ("La vorto estas, , <word>, , kaj tio sufiĉas.") by locating the two widest
// silence valleys. Uses both broadband RMS and 1st-order pre-emphasized RMS so
// quiet trailing sibilants (e.g. "Jes!") stay inside the kept word slice.
func sliceCarrierMiddle(y []float32, sr int) ([]float32, bool) {
	if len(y) < sr/2 || sr <= 0 {
		return nil, false
	}
	win := int(0.012 * float64(sr))
	if win < 16 {
		win = 16
	}
	hop := int(0.005 * float64(sr))
	if hop < 8 {
		hop = 8
	}
	nFr := (len(y)-win)/hop + 1
	if nFr < 20 {
		return nil, false
	}

	// Pre-emphasized copy boosts 4-8 kHz fricatives (-s/-ŝ) by ~12 dB.
	pre := make([]float32, len(y))
	pre[0] = y[0]
	for i := 1; i < len(y); i++ {
		pre[i] = y[i] - 0.95*y[i-1]
	}

	rms := make([]float64, nFr)
	preRMS := make([]float64, nFr)
	var peak, prePeak float64
	for f := 0; f < nFr; f++ {
		off := f * hop
		var acc, pacc float64
		for k := 0; k < win; k++ {
			v := float64(y[off+k])
			pv := float64(pre[off+k])
			acc += v * v
			pacc += pv * pv
		}
		rms[f] = math.Sqrt(acc/float64(win) + 1e-12)
		preRMS[f] = math.Sqrt(pacc/float64(win) + 1e-12)
		if rms[f] > peak {
			peak = rms[f]
		}
		if preRMS[f] > prePeak {
			prePeak = preRMS[f]
		}
	}
	if peak < 1e-5 {
		return nil, false
	}

	// Active span: frame is active if broadband OR pre-emphasized RMS > 4% peak.
	a0, a1 := -1, -1
	activeCnt := 0
	for f := 0; f < nFr; f++ {
		if rms[f] > peak*0.04 || (prePeak > 1e-5 && preRMS[f] > prePeak*0.04) {
			if a0 < 0 {
				a0 = f
			}
			a1 = f
			activeCnt++
		}
	}
	if activeCnt < 20 || a1 <= a0 {
		return nil, false
	}
	span := float64(a1 - a0)

	type valley struct {
		start, end, width int
		relPos            float64
	}
	var valleys []valley
	m := a1 - a0 + 1
	for i := 0; i < m; {
		f := a0 + i
		isSil := rms[f] < peak*0.05 && (prePeak <= 1e-5 || preRMS[f] < prePeak*0.05)
		if !isSil {
			i++
			continue
		}
		j := i
		for j < m {
			fj := a0 + j
			if !(rms[fj] < peak*0.05 && (prePeak <= 1e-5 || preRMS[fj] < prePeak*0.05)) {
				break
			}
			j++
		}
		if j-i >= 4 {
			valleys = append(valleys, valley{
				start:  a0 + i,
				end:    a0 + j,
				width:  j - i,
				relPos: (0.5 * float64(i+j)) / span,
			})
		}
		i = j
	}

	var bestLeft *valley
	for idx := range valleys {
		v := &valleys[idx]
		if v.relPos >= 0.24 && v.relPos <= 0.56 {
			if bestLeft == nil || v.width > bestLeft.width {
				bestLeft = v
			}
		}
	}
	if bestLeft == nil {
		return nil, false
	}
	minRightFr := bestLeft.end + int(0.10/(float64(hop)/float64(sr)))
	var bestRight *valley
	for idx := range valleys {
		v := &valleys[idx]
		if v.start >= minRightFr && v.relPos <= 0.84 {
			if bestRight == nil || v.width > bestRight.width {
				bestRight = v
			}
		}
	}
	if bestRight == nil {
		return nil, false
	}

	pad := int(0.025 * float64(sr))
	s0 := bestLeft.end*hop - pad
	s1 := bestRight.start*hop + win + pad
	if s0 < 0 {
		s0 = 0
	}
	if s1 > len(y) {
		s1 = len(y)
	}
	if s1 <= s0 {
		return nil, false
	}
	return y[s0:s1], true
}

// SynthPiperPadShort wraps isolated single-word/single-letter inputs (e.g.
// "A.", "Ĉo.", "Du.", "Jes!") in a full-sentence double-comma carrier so VITS
// stays inside its trained sequence length and avoids bare-vowel onset puffs /
// trailing sighs. Includes a 50% raw-active duration sanity gate and 15 ms
// cosine fades; multi-word phrases pass straight through to SynthPiper.
func (e *NativeEngine) SynthPiperPadShort(onnxPath, text string, speakerID *int) (WAV, error) {
	raw, err := e.SynthPiper(onnxPath, text, speakerID)
	if err != nil {
		return WAV{}, err
	}
	inner, ok := IsIsolatedSingleWord(text, 8)
	if !ok {
		return raw, nil
	}
	rawAct := activeDurationSec(raw.Samples, raw.SampleRate)
	carrier := "La vorto estas, , " + inner + ", , kaj tio sufiĉas."
	cw, err := e.SynthPiper(onnxPath, carrier, speakerID)
	if err != nil {
		return raw, nil
	}
	seg, ok := sliceCarrierMiddle(cw.Samples, cw.SampleRate)
	if !ok {
		return raw, nil
	}
	segAct := activeDurationSec(seg, cw.SampleRate)
	minAct := 0.14
	if 0.50*rawAct > minAct {
		minAct = 0.50 * rawAct
	}
	if segAct < minAct || len(seg) > int(1.4*float64(cw.SampleRate)) {
		return raw, nil
	}
	return WAV{
		SampleRate: cw.SampleRate,
		Samples:    CosineFade(seg, cw.SampleRate, 15.0),
	}, nil
}
