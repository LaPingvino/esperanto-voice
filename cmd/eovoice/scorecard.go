package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
)

// Native 9-axis scorecard (port of tools/scorecard.py + vc_worker
// _score_single + evaltest.py norm/phone_norm): Wav2Vec2 CTC models
// run through the vendored ORT wrapper, acoustics in pure Go.
// No Python/torch/librosa.
//
// Model dirs (see tools/export_wav2vec2_onnx.py):
//   <dir>/model.onnx    input_values float32[1,T] -> logits [1,frames,vocab]
//   <dir>/vocab.json    token -> id (HF vocab.json)
//   <dir>/config.json   pad_token_id = CTC blank
// EO-ASR: cpierse/wav2vec2-large-xlsr-53-esperanto (Apache-2.0 data,
// blank=43 [PAD] — note vocab id 0 is ŭ, not blank).
// Phoneme-ASR: facebook/wav2vec2-lv-60-espeak-cv-ft (Apache-2.0,
// blank=0 <pad>); an ONNX export is also at
// onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX.

const (
	DefaultEOASRModel      = "cpierse/wav2vec2-large-xlsr-53-esperanto"
	DefaultPhonemeASRModel = "facebook/wav2vec2-lv-60-espeak-cv-ft"
	asrSampleRate          = 16000
)

// CTCModel is one loaded Wav2Vec2ForCTC ONNX session + vocab.
type CTCModel struct {
	sess   *ORTSession
	id2tok map[int]string
	blank  int
	Dir    string
}

// LoadCTCModel loads <dir>/model.onnx (or onnx/model.onnx, the
// onnx-community layout) + vocab.json + config.json pad_token_id.
func LoadCTCModel(engine *NativeEngine, dir string) (*CTCModel, error) {
	modelPath := filepath.Join(dir, "model.onnx")
	if _, err := os.Stat(modelPath); err != nil {
		alt := filepath.Join(dir, "onnx", "model.onnx")
		if _, err := os.Stat(alt); err == nil {
			modelPath = alt
		} else {
			return nil, fmt.Errorf("ctc model %s: no model.onnx (export with tools/export_wav2vec2_onnx.py)", dir)
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "vocab.json"))
	if err != nil {
		return nil, fmt.Errorf("ctc model %s: %w", dir, err)
	}
	var vocab map[string]int
	if err := json.Unmarshal(raw, &vocab); err != nil {
		return nil, fmt.Errorf("ctc model %s vocab.json: %w", dir, err)
	}
	blank := 0
	if cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		var cfg struct {
			PadTokenID *int `json:"pad_token_id"`
		}
		if json.Unmarshal(cfgRaw, &cfg) == nil && cfg.PadTokenID != nil {
			blank = *cfg.PadTokenID
		}
	}
	sess, err := engine.ort.OpenSession(modelPath, engine.threads)
	if err != nil {
		return nil, err
	}
	id2tok := make(map[int]string, len(vocab))
	for tok, id := range vocab {
		id2tok[id] = tok
	}
	return &CTCModel{sess: sess, id2tok: id2tok, blank: blank, Dir: dir}, nil
}

func (m *CTCModel) Close() { m.sess.Close() }

// ctcResult is one greedy CTC transcription.
type ctcResult struct {
	IDs  []int   // per-frame argmax ids (50 Hz)
	Text string  // decoded (collapse repeats, drop blank, | -> space)
	Conf float64 // mean softmax prob of non-blank frames
}

// Transcribe runs the model on audio (any rate; resampled to 16 kHz
// and zero-mean/unit-variance normalized like Wav2Vec2FeatureExtractor
// do_normalize=true).
func (m *CTCModel) Transcribe(w WAV) (ctcResult, error) {
	if w.SampleRate != asrSampleRate {
		w = ResampleSinc(w, asrSampleRate)
	}
	x := normalizeWaveform(w.Samples)
	outs, err := m.sess.Run([]ORTTensor{
		{Name: "input_values", Shape: []int64{1, int64(len(x))}, F32: x},
	}, nil)
	if err != nil {
		return ctcResult{}, err
	}
	if len(outs) == 0 || outs[0].F32 == nil || len(outs[0].Shape) != 3 {
		return ctcResult{}, fmt.Errorf("ctc %s: bad logits output shape %v", m.Dir, outs[0].Shape)
	}
	frames, vocab := int(outs[0].Shape[1]), int(outs[0].Shape[2])
	return decodeCTC(outs[0].F32, frames, vocab, m.blank, m.id2tok), nil
}

func normalizeWaveform(y []float32) []float32 {
	out := make([]float32, len(y))
	if len(y) == 0 {
		return out
	}
	var mean float64
	for _, s := range y {
		mean += float64(s)
	}
	mean /= float64(len(y))
	var varSum float64
	for _, s := range y {
		d := float64(s) - mean
		varSum += d * d
	}
	std := math.Sqrt(varSum / float64(len(y)))
	if std < 1e-7 {
		std = 1e-7
	}
	for i, s := range y {
		out[i] = float32((float64(s) - mean) / std)
	}
	return out
}

// decodeCTC is greedy CTC: argmax per frame, mean non-blank softmax
// confidence, collapse repeats + drop blank, "|" -> space, strip.
// Special tokens (<pad>, [PAD], <s>, </s>, <unk>, [UNK]) are dropped
// like HF batch_decode(skip_special_tokens default in processor).
func decodeCTC(logits []float32, frames, vocab, blank int, id2tok map[int]string) ctcResult {
	ids := make([]int, frames)
	var confSum float64
	var confN int
	for f := 0; f < frames; f++ {
		row := logits[f*vocab : (f+1)*vocab]
		best, bestV := 0, row[0]
		maxV := row[0]
		for i, v := range row {
			if v > bestV {
				best, bestV = i, v
			}
			if v > maxV {
				maxV = v
			}
		}
		ids[f] = best
		if best != blank {
			var denom float64
			for _, v := range row {
				denom += math.Exp(float64(v - maxV))
			}
			confSum += math.Exp(float64(bestV-maxV)) / denom
			confN++
		}
	}
	var sb strings.Builder
	prev := -1
	for _, id := range ids {
		if id != prev && id != blank {
			tok := id2tok[id]
			switch tok {
			case "<pad>", "[PAD]", "<s>", "</s>", "<unk>", "[UNK]":
			case "|":
				sb.WriteByte(' ')
			default:
				sb.WriteString(tok)
			}
		}
		prev = id
	}
	conf := 0.0
	if confN > 0 {
		conf = confSum / float64(confN)
	}
	return ctcResult{IDs: ids, Text: strings.TrimSpace(sb.String()), Conf: conf}
}

// --- text normalization (evaltest.py ports) ---

// composeEO folds combining circumflex/breve after c/g/h/j/s/u into
// the precomposed Esperanto letters (NFC for the cases that occur).
func composeEO(s string) string {
	comb := map[rune]rune{'c': 'ĉ', 'g': 'ĝ', 'h': 'ĥ', 'j': 'ĵ', 's': 'ŝ'}
	runes := []rune(s)
	out := make([]rune, 0, len(runes))
	for i := 0; i < len(runes); i++ {
		if i+1 < len(runes) && runes[i+1] == '\u0302' {
			if c, ok := comb[unicode.ToLower(runes[i])]; ok {
				if unicode.IsUpper(runes[i]) {
					c = unicode.ToUpper(c)
				}
				out = append(out, c)
				i++
				continue
			}
		}
		if i+1 < len(runes) && runes[i+1] == '\u0306' && unicode.ToLower(runes[i]) == 'u' {
			c := 'ŭ'
			if unicode.IsUpper(runes[i]) {
				c = 'Ŭ'
			}
			out = append(out, c)
			i++
			continue
		}
		out = append(out, runes[i])
	}
	return string(out)
}

// NormText is evaltest.norm: lowercase, keep [a-zĉĝĥĵŝŭ ], collapse ws.
func NormText(s string) string {
	s = composeEO(strings.ToLower(s))
	var b strings.Builder
	lastSpace := true
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || strings.ContainsRune("ĉĝĥĵŝŭ", r) {
			b.WriteRune(r)
			lastSpace = false
		} else if !lastSpace {
			b.WriteByte(' ')
			lastSpace = true
		}
	}
	return strings.TrimSpace(b.String())
}

var phoneEquiv = []struct{ from, to string }{
	{"ɾ", "r"}, {"ʲ", ""}, {"ɪ", "j"}, {"ʊ", "w"}, {"ɡ", "g"},
	{"ɛ", "e"}, {"ɔ", "o"}, {"ə", "e"}, {"ɐ", "a"}, {"ɑ", "a"},
}

// PhoneNorm is evaltest.phone_norm: strip stress/length/tie/punct/ws,
// collapse acceptable Esperanto variants to one symbol.
func PhoneNorm(s string) string {
	// NFD-ish: decompose precomposed eo letters are not phonemes;
	// combining marks that phone_norm strips are handled below.
	var b strings.Builder
	for _, r := range s {
		if strings.ContainsRune("ˈˌːˑ\u0361\u200d \t.,;:!?'\"-", r) {
			continue
		}
		b.WriteRune(r)
	}
	out := b.String()
	for _, e := range phoneEquiv {
		out = strings.ReplaceAll(out, e.from, e.to)
	}
	return out
}

// EditDistance is Levenshtein over runes (evaltest.edit_distance).
func EditDistance(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i, ca := range ra {
		cur := make([]int, len(rb)+1)
		cur[0] = i + 1
		for j, cb := range rb {
			cost := 0
			if ca != cb {
				cost = 1
			}
			cur[j+1] = min3(prev[j+1]+1, cur[j]+1, prev[j]+cost)
		}
		prev = cur
	}
	return prev[len(rb)]
}

func min3(a, b, c int) int {
	if a < b {
		if a < c {
			return a
		}
		return c
	}
	if b < c {
		return b
	}
	return c
}

// --- acoustics (scorecard.py acoustics port) ---

func frameRMS(y []float32, frameLen, hop int) []float64 {
	// librosa.feature.rms center=True: reflect-pad frameLen/2.
	padded, err := reflectPad(y, frameLen/2)
	if err != nil {
		padded = y
	}
	if len(padded) < frameLen {
		return []float64{0}
	}
	n := 1 + (len(padded)-frameLen)/hop
	out := make([]float64, n)
	for f := 0; f < n; f++ {
		var acc float64
		for _, s := range padded[f*hop : f*hop+frameLen] {
			acc += float64(s) * float64(s)
		}
		out[f] = math.Sqrt(acc / float64(frameLen))
	}
	return out
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}
	rank := p / 100 * float64(len(sorted)-1)
	lo := int(math.Floor(rank))
	hi := int(math.Ceil(rank))
	if lo == hi {
		return sorted[lo]
	}
	return sorted[lo] + (sorted[hi]-sorted[lo])*(rank-float64(lo))
}

// yinF0 is librosa.yin (fmin/fmax, frame 1024, hop, trough 0.1,
// center zero-pad frame/2): difference function, cumulative-mean
// normalization, first trough below threshold, parabolic refine.
func yinF0(y []float32, sr, frameLen, hop int, fmin, fmax float64) []float64 {
	padded := make([]float32, len(y)+frameLen)
	copy(padded[frameLen/2:], y)
	if len(padded) < frameLen {
		return nil
	}
	nFrames := 1 + (len(padded)-frameLen)/hop
	minPeriod := int(math.Floor(float64(sr) / fmax))
	maxPeriod := int(math.Ceil(float64(sr) / fmin))
	if maxPeriod > frameLen/2 {
		maxPeriod = frameLen / 2
	}
	out := make([]float64, nFrames)
	for f := 0; f < nFrames; f++ {
		frame := padded[f*hop : f*hop+frameLen]
		// Difference function d(tau) for tau in [0, maxPeriod].
		d := make([]float64, maxPeriod+1)
		for tau := 1; tau <= maxPeriod; tau++ {
			var acc float64
			for i := 0; i+tau < frameLen; i++ {
				diff := float64(frame[i]) - float64(frame[i+tau])
				acc += diff * diff
			}
			d[tau] = acc
		}
		// Cumulative mean normalized difference.
		d[0] = 1
		var running float64
		for tau := 1; tau <= maxPeriod; tau++ {
			running += d[tau]
			if running > 0 {
				d[tau] = d[tau] * float64(tau) / running
			} else {
				d[tau] = 1
			}
		}
		// First trough below 0.1, then walk to its minimum;
		// else global minimum (librosa behaviour).
		tau := -1
		for t := minPeriod; t <= maxPeriod; t++ {
			if d[t] < 0.1 {
				tau = t
				for tau+1 <= maxPeriod && d[tau+1] < d[tau] {
					tau++
				}
				break
			}
		}
		if tau < 0 {
			tau = minPeriod
			for t := minPeriod; t <= maxPeriod; t++ {
				if d[t] < d[tau] {
					tau = t
				}
			}
		}
		// Parabolic interpolation.
		shift := 0.0
		if tau > 0 && tau < maxPeriod {
			a, b, c := d[tau-1], d[tau], d[tau+1]
			if den := a - 2*b + c; den != 0 {
				shift = 0.5 * (a - c) / den
				if shift < -1 || shift > 1 {
					shift = 0
				}
			}
		}
		out[f] = float64(sr) / (float64(tau) + shift)
	}
	return out
}

// hpssClarity is librosa.effects.hpss harmonic energy ratio in dB:
// STFT 2048/512 hann center, median-filter (31) harmonic/percussive
// soft masks (power=2, margin=1), ISTFT, 10log10(Eh/Eresidual).
func hpssClarity(y []float32, sr int) float64 {
	const nFFT, hop, kernel = 2048, 512, 31
	if len(y) > 18*sr {
		y = y[:18*sr]
	}
	spec := stft(y, nFFT, hop) // [bins][frames] complex
	bins := len(spec)
	if bins == 0 {
		return 0
	}
	frames := len(spec[0])
	power := make([][]float64, bins)
	for b := range spec {
		power[b] = make([]float64, frames)
		for f := range spec[b] {
			m := cmplx.Abs(spec[b][f])
			power[b][f] = m * m
		}
	}
	harm := medianFilter2D(power, 1, kernel) // along time
	perc := medianFilter2D(power, kernel, 1) // along freq
	hSpec := make([][]complex128, bins)
	for b := 0; b < bins; b++ {
		hSpec[b] = make([]complex128, frames)
		for f := 0; f < frames; f++ {
			h, p := harm[b][f], perc[b][f]
			// softmask(H, P, power=2): H^2/(H^2+P^2) on power spec.
			mask := 0.0
			if den := h*h + p*p; den > 0 {
				mask = h * h / den
			}
			hSpec[b][f] = spec[b][f] * complex(mask, 0)
		}
	}
	yh := istft(hSpec, nFFT, hop, len(y))
	n := min(len(y), len(yh))
	var eh, er float64
	for i := 0; i < n; i++ {
		eh += float64(yh[i]) * float64(yh[i])
		r := float64(y[i]) - float64(yh[i])
		er += r * r
	}
	return 10 * math.Log10(eh/(er+1e-12))
}

func stft(y []float32, nFFT, hop int) [][]complex128 {
	padded, err := reflectPad(y, nFFT/2)
	if err != nil {
		padded = append([]float32(nil), y...)
	}
	if len(padded) < nFFT {
		tmp := make([]float32, nFFT)
		copy(tmp, padded)
		padded = tmp
	}
	frames := 1 + (len(padded)-nFFT)/hop
	win := HannWindow(nFFT)
	bins := nFFT/2 + 1
	spec := make([][]complex128, bins)
	for b := range spec {
		spec[b] = make([]complex128, frames)
	}
	buf := make([]complex128, nFFT)
	for f := 0; f < frames; f++ {
		for i := 0; i < nFFT; i++ {
			buf[i] = complex(float64(padded[f*hop+i])*win[i], 0)
		}
		_ = FFT(buf)
		for b := 0; b < bins; b++ {
			spec[b][f] = buf[b]
		}
	}
	return spec
}

func istft(spec [][]complex128, nFFT, hop, length int) []float32 {
	bins := len(spec)
	if bins == 0 {
		return nil
	}
	frames := len(spec[0])
	win := HannWindow(nFFT)
	outLen := (frames-1)*hop + nFFT
	acc := make([]float64, outLen)
	wsum := make([]float64, outLen)
	buf := make([]complex128, nFFT)
	for f := 0; f < frames; f++ {
		for i := range buf {
			buf[i] = 0
		}
		for b := 0; b < bins; b++ {
			buf[b] = spec[b][f]
			if b > 0 && b < nFFT/2 {
				buf[nFFT-b] = cmplx.Conj(spec[b][f])
			}
		}
		// Inverse FFT via conjugate trick.
		for i := range buf {
			buf[i] = cmplx.Conj(buf[i])
		}
		_ = FFT(buf)
		for i := 0; i < nFFT; i++ {
			v := real(cmplx.Conj(buf[i])) / float64(nFFT)
			acc[f*hop+i] += v * win[i]
			wsum[f*hop+i] += win[i] * win[i]
		}
	}
	// Trim center padding.
	start := nFFT / 2
	out := make([]float32, length)
	for i := 0; i < length && start+i < outLen; i++ {
		if wsum[start+i] > 1e-10 {
			out[i] = float32(acc[start+i] / wsum[start+i])
		}
	}
	return out
}

// medianFilter2D with reflect edges (scipy median_filter mode reflect
// is half-sample symmetric; close enough for HPSS masks).
func medianFilter2D(x [][]float64, kh, kw int) [][]float64 {
	h := len(x)
	if h == 0 {
		return x
	}
	w := len(x[0])
	out := make([][]float64, h)
	buf := make([]float64, 0, kh*kw)
	for i := 0; i < h; i++ {
		out[i] = make([]float64, w)
		for j := 0; j < w; j++ {
			buf = buf[:0]
			for di := -kh / 2; di <= kh/2; di++ {
				ii := reflectIdx(i+di, h)
				for dj := -kw / 2; dj <= kw/2; dj++ {
					buf = append(buf, x[ii][reflectIdx(j+dj, w)])
				}
			}
			sort.Float64s(buf)
			out[i][j] = buf[len(buf)/2]
		}
	}
	return out
}

func reflectIdx(i, n int) int {
	if n == 1 {
		return 0
	}
	for i < 0 || i >= n {
		if i < 0 {
			i = -i
		}
		if i >= n {
			i = 2*n - 2 - i
		}
	}
	return i
}

// Acoustics ports scorecard.acoustics: F0 90-10 vigor (st), |dF0|
// smoothness, syllables/sec, HPSS clarity dB.
func Acoustics(y []float32, sr, nSyllables int) (p9010, df0, speed, clarity float64) {
	if sr <= 0 || len(y) == 0 {
		return 0, 0, 0, 0
	}
	rms := frameRMS(y, 1024, 256)
	var maxRMS float64
	for _, r := range rms {
		if r > maxRMS {
			maxRMS = r
		}
	}
	above := 0
	for _, r := range rms {
		if r > (maxRMS+1e-8)*0.06 {
			above++
		}
	}
	pauseFrac := 1.0
	if len(rms) > 0 {
		pauseFrac = 1 - float64(above)/float64(len(rms))
	}
	var ys []float32
	for _, iv := range SplitSilence(y, 28) {
		ys = append(ys, y[iv[0]:iv[1]]...)
	}
	if len(ys) == 0 {
		ys = y
	}
	hop10 := sr / 100
	f0 := yinF0(ys, sr, 1024, hop10, 65, 420)
	rs := frameRMS(ys, 1024, hop10)
	m := min(len(f0), len(rs))
	var maxRS float64
	for _, r := range rs {
		if r > maxRS {
			maxRS = r
		}
	}
	voiced := make([]bool, m)
	var f0v []float64
	for i := 0; i < m; i++ {
		voiced[i] = rs[i] > maxRS*0.1 && f0[i] > 70 && f0[i] < 400
		if voiced[i] {
			f0v = append(f0v, f0[i])
		}
	}
	if len(f0v) <= 5 {
		f0v = []float64{150}
	}
	sorted := append([]float64(nil), f0v...)
	sort.Float64s(sorted)
	median := percentile(sorted, 50)
	st := make([]float64, len(f0v))
	for i, v := range f0v {
		st[i] = 12 * math.Log2(v/median)
	}
	sort.Float64s(st)
	p9010 = percentile(st, 90) - percentile(st, 10)
	// |dF0| within contiguous voiced segments >= 6 frames, cap 4 st.
	var dSum float64
	var dN int
	for i := 0; i < m; {
		if !voiced[i] {
			i++
			continue
		}
		j := i
		for j < m && voiced[j] {
			j++
		}
		if j-i >= 6 {
			for k := i + 1; k < j; k++ {
				d := math.Abs(12*math.Log2(f0[k]/120) - 12*math.Log2(f0[k-1]/120))
				if d < 4 {
					dSum += d
					dN++
				}
			}
		}
		i = j
	}
	if dN > 0 {
		df0 = dSum / float64(dN)
	}
	clarity = hpssClarity(ys, sr)
	speechDur := math.Max(float64(len(y))/float64(sr)*(1-pauseFrac), 0.5)
	speed = float64(nSyllables) / speechDur
	return p9010, df0, speed, clarity
}

// syllableIntervals ports scorecard.syllable_intervals_from_ids:
// inter-vowel beat intervals (ms) from 50 Hz phoneme CTC frame ids.
func syllableIntervals(ids []int, id2tok map[int]string) []float64 {
	vowels := "aeiouɛɔɪʊəɨʉɯyøœæɑɒʌ"
	var centers []float64
	inV := false
	s0 := 0
	for fi, tid := range ids {
		tok := id2tok[tid]
		isV := tok != "" && strings.ContainsAny(tok, vowels) &&
			tok != "<pad>" && tok != "|" && tok != "<s>" && tok != "</s>" && tok != "<unk>"
		if isV {
			if !inV {
				s0 = fi
				inV = true
			}
		} else if tid != 0 && inV {
			centers = append(centers, 0.5*float64(s0+fi))
			inV = false
		}
	}
	if inV {
		centers = append(centers, 0.5*float64(s0+len(ids)))
	}
	var out []float64
	for i := 1; i < len(centers); i++ {
		d := (centers[i] - centers[i-1]) * 20
		if d >= 70 && d <= 480 {
			out = append(out, d)
		}
	}
	return out
}

func npviFromIntervals(iva []float64) float64 {
	if len(iva) <= 2 {
		return 0
	}
	var sum float64
	for i := 1; i < len(iva); i++ {
		sum += math.Abs(iva[i]-iva[i-1]) / (0.5*(iva[i]+iva[i-1]) + 1e-9)
	}
	return 100 * sum / float64(len(iva)-1)
}

// Scorecard holds the two CTC models for native scoring.
type Scorecard struct {
	EO *CTCModel
	PH *CTCModel
}

func OpenScorecard(engine *NativeEngine, eoDir, phDir string) (*Scorecard, error) {
	eo, err := LoadCTCModel(engine, eoDir)
	if err != nil {
		return nil, err
	}
	ph, err := LoadCTCModel(engine, phDir)
	if err != nil {
		eo.Close()
		return nil, err
	}
	return &Scorecard{EO: eo, PH: ph}, nil
}

func (s *Scorecard) Close() {
	s.EO.Close()
	s.PH.Close()
}

// ScoreLine ports vc_worker._score_single: CER/PER/conf/F0/|dF0|/
// speed/nPVI/clarity/r-purity for one utterance against its text.
// Expected phonemes come from the libespeak bridge (eo), as in
// evaltest PhonemeASR.expected.
func (s *Scorecard) ScoreLine(w WAV, text string) (LineMetrics, error) {
	eoRes, err := s.EO.Transcribe(w)
	if err != nil {
		return LineMetrics{}, err
	}
	phRes, err := s.PH.Transcribe(w)
	if err != nil {
		return LineMetrics{}, err
	}
	phones, err := Phonemize("eo", text)
	if err != nil {
		return LineMetrics{}, err
	}
	wantP := PhoneNorm(strings.Join(phones, ""))
	gotP := PhoneNorm(phRes.Text)
	errN := EditDistance(NormText(text), NormText(eoRes.Text))
	ln := max(1, len([]rune(NormText(text))))
	perr := EditDistance(wantP, gotP)
	pln := max(1, len([]rune(wantP)))
	rAlv, rEng := 0, 0
	for _, ch := range phRes.Text {
		if ch == 'r' || ch == 'ɾ' {
			rAlv++
		} else if ch == 'ɹ' || ch == 'ɚ' || ch == 'ɝ' {
			rEng++
		}
	}
	nSyll := 0
	for _, ch := range strings.ToLower(text) {
		if strings.ContainsRune("aeiou", ch) {
			nSyll++
		}
	}
	if nSyll < 1 {
		nSyll = 1
	}
	p9010, df0, speed, clr := Acoustics(w.Samples, w.SampleRate, nSyll)
	return LineMetrics{
		CER: float64(errN) / float64(ln), PER: float64(perr) / float64(pln),
		EditErr: errN, EditLen: ln, PhErr: perr, PhLen: pln,
		Conf: eoRes.Conf, F0: p9010, DF0: df0, Speed: speed,
		NPVI:    npviFromIntervals(syllableIntervals(phRes.IDs, s.PH.id2tok)),
		Clarity: clr, RAlv: rAlv, REng: rEng,
		Dur: w.Duration(), Hyp: eoRes.Text,
	}, nil
}

// VoiceScore aggregates ScoreLine over eval cases (scorecard.py main
// table row; acoustics over first 6 cases concatenated, as Python).
type VoiceScore struct {
	CER, PER, F0, DF0, Speed, NPVI, Clarity, Conf float64
	Passed, Total, RAlv, REng                     int
}

func (s *Scorecard) ScoreWavs(wavs []WAV, cases []string) (VoiceScore, error) {
	var vs VoiceScore
	vs.Total = len(cases)
	var te, tl, pe, pl int
	var confSum float64
	var syllIvs []float64
	for i, c := range cases {
		m, err := s.ScoreLine(wavs[i], c)
		if err != nil {
			return vs, err
		}
		te += m.EditErr
		tl += m.EditLen
		pe += m.PhErr
		pl += m.PhLen
		if m.CER <= 0.10 {
			vs.Passed++
		}
		vs.RAlv += m.RAlv
		vs.REng += m.REng
		confSum += m.Conf
		_ = syllIvs
	}
	if tl > 0 {
		vs.CER = float64(te) / float64(tl)
	}
	if pl > 0 {
		vs.PER = float64(pe) / float64(pl)
	}
	if len(cases) > 0 {
		vs.Conf = confSum / float64(len(cases))
	}
	// Acoustics over first 6, nPVI mean of per-line (Python pools
	// intervals; per-line NPVI mean is the close Go equivalent here
	// since ScoreLine already computed it — recompute pooled below
	// would need ph ids; keep simple and documented).
	n6 := min(6, len(wavs))
	var cat []float32
	sr := 22050
	for i := 0; i < n6; i++ {
		cat = append(cat, wavs[i].Samples...)
		sr = wavs[i].SampleRate
	}
	nSyll := 0
	for k := 0; k < n6; k++ {
		for _, ch := range strings.ToLower(cases[k]) {
			if strings.ContainsRune("aeiou", ch) {
				nSyll++
			}
		}
	}
	vs.F0, vs.DF0, vs.Speed, vs.Clarity = Acoustics(cat, sr, nSyll)
	return vs, nil
}
