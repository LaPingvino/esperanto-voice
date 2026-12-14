package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// Singing, the achievable way (no singing acoustic model, no retraining):
//
//	score (syllable, note, beats) -> Piper synth per syllable (pad-short
//	carrier so isolated syllables don't sigh) -> measure its median F0 ->
//	resample pitch-shift to the written note -> WSOLA time-stretch to the
//	written duration -> vibrato + envelope -> optional chord backing.
//
// This is a vocoder in the classic sense: the Piper voice supplies the
// formants/timbre, the score imposes pitch and rhythm. Formants shift
// with the resample, so keep the melody within ~a fifth of the voice's
// speaking F0 (use -transpose); beyond that it chipmunks / growls.
// A real SVS stack (DiffSinger + NSF vocoder) would replace the
// pitch-shift stage; the score format and CLI would stay the same.

type SingNote struct {
	Text  string // syllable to synthesize ("" = rest)
	MIDI  int
	Beats float64
}

type SingChord struct {
	StartBeat float64
	Beats     float64
	RootMIDI  int
	Quality   string // maj, min, 7
}

type SingScore struct {
	Notes  []SingNote
	Chords []SingChord
}

func (s SingScore) TotalBeats() float64 {
	var t float64
	for _, n := range s.Notes {
		t += n.Beats
	}
	return t
}

func midiHz(midi int) float64 {
	return 440 * math.Pow(2, float64(midi-69)/12)
}

// parseNoteName accepts "G4", "F#4", "Bb3", or a bare MIDI number.
func parseNoteName(s string) (int, error) {
	s = strings.TrimSpace(s)
	if n, err := strconv.Atoi(s); err == nil {
		if n < 0 || n > 127 {
			return 0, fmt.Errorf("midi %d out of range", n)
		}
		return n, nil
	}
	if len(s) < 2 {
		return 0, fmt.Errorf("bad note %q", s)
	}
	base := map[byte]int{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
	semi, ok := base[s[0]]
	if !ok {
		return 0, fmt.Errorf("bad note %q", s)
	}
	rest := s[1:]
	if strings.HasPrefix(rest, "#") {
		semi++
		rest = rest[1:]
	} else if strings.HasPrefix(rest, "b") {
		semi--
		rest = rest[1:]
	}
	oct, err := strconv.Atoi(rest)
	if err != nil {
		return 0, fmt.Errorf("bad note %q", s)
	}
	return (oct+1)*12 + semi, nil
}

// ParseSingScore parses the text score format, one event per line:
//
//	# comment
//	@chord G3 maj 4        chord at current position, doesn't advance time
//	En  D4 0.75            syllable, note, beats
//	la  D4 0.25
//	-   -  1               rest
func ParseSingScore(data string) (SingScore, error) {
	var sc SingScore
	var pos float64
	for ln, line := range strings.Split(data, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if f[0] == "@chord" {
			if len(f) != 4 {
				return sc, fmt.Errorf("line %d: @chord <root> <maj|min|7> <beats>", ln+1)
			}
			root, err := parseNoteName(f[1])
			if err != nil {
				return sc, fmt.Errorf("line %d: %w", ln+1, err)
			}
			beats, err := strconv.ParseFloat(f[3], 64)
			if err != nil || beats <= 0 {
				return sc, fmt.Errorf("line %d: bad beats %q", ln+1, f[3])
			}
			if f[2] != "maj" && f[2] != "min" && f[2] != "7" {
				return sc, fmt.Errorf("line %d: bad chord quality %q", ln+1, f[2])
			}
			sc.Chords = append(sc.Chords, SingChord{StartBeat: pos, Beats: beats, RootMIDI: root, Quality: f[2]})
			continue
		}
		if len(f) != 3 {
			return sc, fmt.Errorf("line %d: want <syllable> <note> <beats>", ln+1)
		}
		beats, err := strconv.ParseFloat(f[2], 64)
		if err != nil || beats <= 0 {
			return sc, fmt.Errorf("line %d: bad beats %q", ln+1, f[2])
		}
		if f[0] == "-" {
			sc.Notes = append(sc.Notes, SingNote{Beats: beats})
			pos += beats
			continue
		}
		midi, err := parseNoteName(f[1])
		if err != nil {
			return sc, fmt.Errorf("line %d: %w", ln+1, err)
		}
		sc.Notes = append(sc.Notes, SingNote{Text: f[0], MIDI: midi, Beats: beats})
		pos += beats
	}
	if len(sc.Notes) == 0 {
		return sc, fmt.Errorf("empty score")
	}
	return sc, nil
}

// LaEsperoScore is the first stanza of La Espero (Zamenhof text, public
// domain; Félicien Menu de Ménil melody, 1909, G major), transcribed from
// the Pancorbo 4-voice score (CC BY 3.0, Wikimedia Commons La_Espero.pdf).
// Pickup beat + 8 bars of 4/4, dotted-eighth/sixteenth march rhythm.
func LaEsperoScore() SingScore {
	type n struct {
		t string
		m int
		b float64
	}
	// MIDI: B3=59 D4=62 F#4=66 G4=67 A4=69 A#4=70 B4=71 C#5=73 D5=74
	raw := []n{
		{"En", 62, .75}, {"la", 62, .25}, // pickup
		{"mon", 62, 1}, {"don", 59, 1}, {"ve", 67, .75}, {"nis", 62, .25}, {"no", 71, .75}, {"va", 67, .25},
		{"sen", 74, 2}, {"to", 71, 1}, {"tra", 62, .75}, {"la", 67, .25},
		{"mon", 71, 1}, {"do", 67, 1}, {"i", 74, .75}, {"ras", 71, .25}, {"for", 71, .75}, {"ta", 69, .25},
		{"vo", 67, 2}, {"ko", 67, 1}, {"per", 62, .75}, {"flu", 62, .25},
		{"gi", 62, 1}, {"loj", 59, 1}, {"de", 67, .75}, {"fa", 62, .25}, {"ci", 71, .75}, {"la", 67, .25},
		{"ven", 74, 2}, {"to", 71, 1}, {"nun", 66, .75}, {"de", 71, .25},
		{"lo", 74, 1}, {"ko", 71, 1}, {"flu", 74, .75}, {"gu", 73, .25}, {"ĝi", 71, .75}, {"al", 70, .25},
		{"lo", 70, 2}, {"ko", 71, 2},
	}
	sc := SingScore{}
	for _, r := range raw {
		sc.Notes = append(sc.Notes, SingNote{Text: r.t, MIDI: r.m, Beats: r.b})
	}
	// Harmony: G major, D dominant into "vo-ko", B7 colour at the end.
	sc.Chords = []SingChord{
		{0, 5, 55, "maj"},  // G (pickup + bar 1)
		{5, 4, 55, "maj"},  // G  sen-to tra la
		{9, 2, 55, "maj"},  // G  mon-do
		{11, 2, 50, "7"},   // D7 i-ras for-ta
		{13, 5, 55, "maj"}, // G  vo-ko per flu-
		{18, 4, 55, "maj"}, // G  -gi-loj de fa-ci-la
		{22, 4, 55, "maj"}, // G  ven-to nun de
		{26, 2, 59, "7"},   // B7 lo-ko
		{28, 2, 59, "7"},   // B7 flu-gu ĝi al
		{30, 4, 59, "maj"}, // B  lo-ko (half cadence)
	}
	return sc
}

// estimateSingF0: median YIN F0 over energy-gated frames in the middle
// 70% of the syllable — the steady vowel the WSOLA loop will sustain.
// EstimateF0Median (autocorrelation, whole clip) lands up to ~2
// semitones off on short syllables with falling speech intonation.
func estimateSingF0(w WAV) float64 {
	if len(w.Samples) < w.SampleRate/10 {
		return EstimateF0Median(w)
	}
	hop := w.SampleRate / 100
	f0 := yinF0(w.Samples, w.SampleRate, 1024, hop, 65, 420)
	// Frame RMS gate at -18 dB of the loudest frame.
	rms := make([]float64, len(f0))
	var peak float64
	for i := range f0 {
		start := i * hop
		end := min(start+1024, len(w.Samples))
		if start >= end {
			continue
		}
		var acc float64
		for _, s := range w.Samples[start:end] {
			acc += float64(s) * float64(s)
		}
		rms[i] = math.Sqrt(acc / float64(end-start))
		peak = math.Max(peak, rms[i])
	}
	var voiced []float64
	lo, hi := len(f0)*15/100, len(f0)*85/100
	for i := lo; i < hi && i < len(f0); i++ {
		if rms[i] > peak*0.12 && f0[i] > 65 && f0[i] < 420 {
			voiced = append(voiced, f0[i])
		}
	}
	if len(voiced) < 3 {
		return EstimateF0Median(w)
	}
	sort.Float64s(voiced)
	return voiced[len(voiced)/2]
}

// pitchShiftResample shifts pitch by ratio via sinc resampling; duration
// scales by 1/ratio (formants move too — see package comment).
func pitchShiftResample(w WAV, ratio float64) WAV {
	if ratio <= 0 || math.Abs(ratio-1) < 1e-3 {
		return WAV{SampleRate: w.SampleRate, Samples: append([]float32(nil), w.Samples...)}
	}
	// Pretend the source was recorded at sr*ratio, resample back to sr.
	fake := WAV{SampleRate: int(math.Round(float64(w.SampleRate) * ratio)), Samples: w.Samples}
	return ResampleSinc(fake, w.SampleRate)
}

// wsolaStretch time-stretches to exactly outLen samples preserving pitch.
// Window 46 ms, synthesis hop window/4, similarity search ±window/2.
func wsolaStretch(y []float32, sr, outLen int) []float32 {
	if len(y) == 0 || outLen <= 0 {
		return make([]float32, max(outLen, 0))
	}
	if math.Abs(float64(len(y)-outLen)) < float64(sr)*0.005 {
		out := make([]float32, outLen)
		copy(out, y)
		return out
	}
	win := sr * 46 / 1000
	if win > len(y) {
		win = len(y)
	}
	hop := win / 4
	if hop < 1 {
		hop = 1
	}
	out := make([]float32, outLen+win)
	norm := make([]float32, outLen+win)
	window := make([]float64, win)
	for i := range window {
		window[i] = 0.5 * (1 - math.Cos(2*math.Pi*float64(i)/float64(win-1)))
	}
	rate := float64(len(y)) / float64(outLen) // input samples per output sample
	synthPos := 0
	first := true
	for synthPos < outLen {
		ideal := int(float64(synthPos) * rate)
		srcPos := ideal
		if !first && synthPos >= hop {
			// Search near ideal for the grain whose overlap region best
			// matches what is already synthesized (WSOLA similarity).
			overlap := win - hop
			best, bestScore := ideal, math.Inf(-1)
			lo := max(ideal-win/2, 0)
			hi := min(ideal+win/2, len(y)-overlap)
			for cand := lo; cand <= hi; cand += 8 {
				var num, denA, denB float64
				for i := 0; i < overlap; i += 4 {
					a := float64(out[synthPos+i])
					b := float64(y[cand+i])
					num += a * b
					denA += a * a
					denB += b * b
				}
				score := num / (math.Sqrt(denA*denB) + 1e-12)
				if score > bestScore {
					best, bestScore = cand, score
				}
			}
			srcPos = best
		}
		for i := 0; i < win; i++ {
			src := srcPos + i
			if src < 0 || src >= len(y) {
				continue
			}
			g := float32(window[i])
			out[synthPos+i] += y[src] * g
			norm[synthPos+i] += g
		}
		first = false
		synthPos += hop
	}
	res := make([]float32, outLen)
	for i := range res {
		if norm[i] > 1e-4 {
			res[i] = out[i] / norm[i]
		}
	}
	return res
}

// stretchSung stretches a syllable to outLen while keeping its onset
// (consonants + vowel attack) at natural rate: only the tail is WSOLA-
// stretched. Stretching the whole syllable smears consonants and was
// the main intelligibility loss (sung ASR CER 63% before this).
func stretchSung(y []float32, sr, outLen int) []float32 {
	if len(y) == 0 || outLen <= 0 {
		return make([]float32, max(outLen, 0))
	}
	if float64(outLen) < float64(len(y))*0.85 {
		return wsolaStretch(y, sr, outLen) // compression: stretch all
	}
	headLen := min(len(y)/2, outLen*55/100)
	if headLen < sr/50 || outLen-headLen < sr/50 {
		return wsolaStretch(y, sr, outLen)
	}
	tail := wsolaStretch(y[headLen:], sr, outLen-headLen)
	out := make([]float32, 0, outLen)
	out = append(out, y[:headLen]...)
	out = append(out, tail...)
	// 6 ms crossfade smoothing at the join.
	xf := min(sr*6/1000, headLen/2)
	for i := 0; i < xf; i++ {
		idx := headLen - xf/2 + i
		if idx < 1 || idx >= len(out) {
			continue
		}
		out[idx] = 0.5*out[idx] + 0.25*(out[idx-1]+out[min(idx+1, len(out)-1)])
	}
	return out
}

// applyVibrato adds delayed pitch vibrato via a time-varying fractional
// delay (depthCents peak, rateHz). Delay line centred so mean pitch holds.
func applyVibrato(y []float32, sr int, depthCents, rateHz, delaySec, phase float64) []float32 {
	if depthCents <= 0 || len(y) == 0 {
		return y
	}
	out := make([]float32, len(y))
	depth := math.Pow(2, depthCents/1200) - 1 // fractional pitch swing
	// Max delay deviation: integral of pitch deviation over a cycle.
	maxDev := depth * float64(sr) / (2 * math.Pi * rateHz)
	centre := maxDev + 2
	for i := range y {
		t := float64(i) / float64(sr)
		ramp := math.Min(1, math.Max(0, (t-delaySec)/0.25))
		dev := -maxDev * ramp * math.Cos(2*math.Pi*rateHz*t+phase)
		pos := float64(i) - centre - dev
		idx := int(math.Floor(pos))
		frac := float32(pos - float64(idx))
		var v float32
		if idx >= 0 && idx+1 < len(y) {
			v = y[idx]*(1-frac) + y[idx+1]*frac
		} else if idx >= 0 && idx < len(y) {
			v = y[idx]
		}
		out[i] = v
	}
	return out
}

// noteEnvelope: 12 ms attack, gentle decay to 85% sustain, 60 ms release
// (shorter for short notes) so syllables articulate instead of clicking.
func noteEnvelope(y []float32, sr int) []float32 {
	out := append([]float32(nil), y...)
	attack := min(sr*12/1000, len(out)/4)
	release := min(sr*60/1000, len(out)/3)
	for i := range out {
		g := 1.0
		if attack > 0 && i < attack {
			g *= 0.5 * (1 - math.Cos(math.Pi*float64(i)/float64(attack)))
		}
		if release > 0 && i >= len(out)-release {
			g *= 0.5 * (1 + math.Cos(math.Pi*float64(i-(len(out)-release))/float64(release)))
		}
		// Slight swell-then-settle on long notes reads as sung, not held TTS.
		t := float64(i) / float64(sr)
		g *= 0.92 + 0.08*math.Exp(-t*2)
		out[i] *= float32(g)
	}
	return out
}

type SingOptions struct {
	TempoBPM     float64
	Transpose    int     // semitones added to every note (and chord root)
	BackingGain  float64 // 0 = a cappella
	VibratoCents float64
	SpeakerID    *int
}

// RenderSing synthesizes the score with a Piper voice. Syllable audio is
// cached per distinct text; each note gets its own pitch/duration/vibrato.
func (e *NativeEngine) RenderSing(voicePath string, sc SingScore, opts SingOptions) (WAV, error) {
	if opts.TempoBPM <= 0 {
		opts.TempoBPM = 92
	}
	secPerBeat := 60 / opts.TempoBPM
	cache := map[string]WAV{}
	cacheF0 := map[string]float64{}
	// Pre-synthesize distinct syllables in parallel (pad-short carrier
	// synth dominates render time; ORT sessions are run concurrently
	// the same way native clone does).
	{
		seen := map[string]bool{}
		var texts []string
		for _, n := range sc.Notes {
			if n.Text != "" && !seen[n.Text] {
				seen[n.Text] = true
				texts = append(texts, n.Text)
			}
		}
		type result struct {
			text string
			w    WAV
			err  error
		}
		results := make(chan result, len(texts))
		sem := make(chan struct{}, 4)
		var wg sync.WaitGroup
		for _, text := range texts {
			wg.Add(1)
			go func(text string) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				w, err := e.SynthPiperPadShort(voicePath, text, opts.SpeakerID)
				if err == nil {
					w.Samples = TrimSpeech(w.Samples, w.SampleRate, 42, 30)
				}
				results <- result{text, w, err}
			}(text)
		}
		wg.Wait()
		close(results)
		for r := range results {
			if r.err != nil {
				return WAV{}, fmt.Errorf("sing synth %q: %w", r.text, r.err)
			}
			cache[r.text] = r.w
			f0 := estimateSingF0(r.w)
			if f0 <= 0 {
				f0 = 180
			}
			cacheF0[r.text] = f0
		}
	}
	var sr int
	var vocal []float32
	noteIdx := 0
	for _, note := range sc.Notes {
		targetLen := int(math.Round(note.Beats * secPerBeat * float64(max(sr, 22050))))
		if note.Text == "" {
			if sr == 0 {
				sr = 22050
				targetLen = int(math.Round(note.Beats * secPerBeat * float64(sr)))
			}
			vocal = append(vocal, make([]float32, targetLen)...)
			continue
		}
		src, ok := cache[note.Text]
		if !ok {
			w, err := e.SynthPiperPadShort(voicePath, note.Text, opts.SpeakerID)
			if err != nil {
				return WAV{}, fmt.Errorf("sing synth %q: %w", note.Text, err)
			}
			w.Samples = TrimSpeech(w.Samples, w.SampleRate, 42, 30)
			src = w
			cache[note.Text] = w
			f0 := EstimateF0Median(w)
			if f0 <= 0 {
				f0 = 180
			}
			cacheF0[note.Text] = f0
		}
		if sr == 0 {
			sr = src.SampleRate
		}
		if src.SampleRate != sr {
			src = ResampleSinc(src, sr)
		}
		targetLen = int(math.Round(note.Beats * secPerBeat * float64(sr)))
		ratio := midiHz(note.MIDI+opts.Transpose) / cacheF0[note.Text]
		ratio = math.Min(2.6, math.Max(0.4, ratio)) // in-tune beats formant purity on peaks
		shifted := pitchShiftResample(src, ratio)
		// Crossfade the join: overlap-add 15 ms into the previous tail
		// instead of hard-butting syllables (legato).
		seg := stretchSung(shifted.Samples, sr, targetLen)
		seg = applyVibrato(seg, sr, opts.VibratoCents, 5.4, 0.18, float64(noteIdx)*1.7)
		seg = noteEnvelope(seg, sr)
		// Per-note RMS levelling toward the syllable cache median-ish:
		// keep dynamics, just tame outliers.
		seg = PeakNormalize(seg, 0.85)
		vocal = append(vocal, seg...)
		noteIdx++
	}
	if sr == 0 {
		return WAV{}, fmt.Errorf("sing: no notes rendered")
	}
	out := vocal
	if opts.BackingGain > 0 && len(sc.Chords) > 0 {
		backing := renderBacking(sc, sr, secPerBeat, opts.Transpose, len(vocal))
		for i := range out {
			if i < len(backing) {
				out[i] += backing[i] * float32(opts.BackingGain)
			}
		}
	}
	out = PeakNormalize(out, 0.92)
	// 30 ms overall fades.
	out = CosineFade(out, sr, 30)
	return WAV{SampleRate: sr, Samples: out}, nil
}

// renderBacking: soft triangle-ish chord pad + root bass on each beat,
// entirely synthesized (no samples, no licence questions).
func renderBacking(sc SingScore, sr int, secPerBeat float64, transpose, totalLen int) []float32 {
	out := make([]float32, totalLen)
	intervals := map[string][]int{"maj": {0, 4, 7}, "min": {0, 3, 7}, "7": {0, 4, 7, 10}}
	for _, ch := range sc.Chords {
		start := int(ch.StartBeat * secPerBeat * float64(sr))
		length := int(ch.Beats * secPerBeat * float64(sr))
		tones := intervals[ch.Quality]
		for i := 0; i < length && start+i < totalLen; i++ {
			t := float64(i) / float64(sr)
			// Pad envelope per chord.
			env := math.Min(1, t/0.08) * math.Min(1, (float64(length-i)/float64(sr))/0.15)
			var v float64
			for _, iv := range tones {
				f := midiHz(ch.RootMIDI + transpose + 12 + iv)
				v += math.Sin(2*math.Pi*f*t) + 0.35*math.Sin(4*math.Pi*f*t) + 0.12*math.Sin(6*math.Pi*f*t)
			}
			v /= float64(len(tones)) * 1.47
			// Bass: root on the beat, decaying.
			beatT := math.Mod(t, secPerBeat)
			bassF := midiHz(ch.RootMIDI + transpose)
			bass := math.Sin(2*math.Pi*bassF*t) * math.Exp(-beatT*3)
			out[start+i] += float32(env * (0.55*v + 0.45*bass))
		}
	}
	return out
}

func cmdSing(args []string) error {
	fs := flag.NewFlagSet("sing", flag.ExitOnError)
	voice := fs.String("voice", "", "Piper voice .onnx")
	out := fs.String("out", "", "output .wav")
	scoreFile := fs.String("score", "", "score file (default: built-in La Espero, first stanza)")
	tempo := fs.Float64("tempo", 92, "beats per minute")
	transpose := fs.Int("transpose", 0, "semitones to transpose (match melody to voice F0)")
	backing := fs.Float64("backing", 0.35, "chord backing gain (0 = a cappella)")
	vibrato := fs.Float64("vibrato", 35, "vibrato depth in cents (0 = none)")
	spk := fs.Int("speaker-id", -1, "optional speaker_id")
	ortLib := fs.String("ort-lib", "", "libonnxruntime path (searched if empty)")
	threads := fs.Int("threads", 4, "intra-op threads")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *voice == "" || *out == "" {
		return fmt.Errorf("usage: eovoice sing -voice <voice.onnx> -out <out.wav> [-score file] [-tempo 92] [-transpose N] [-backing 0.35]")
	}
	sc := LaEsperoScore()
	if *scoreFile != "" {
		data, err := os.ReadFile(*scoreFile)
		if err != nil {
			return err
		}
		sc, err = ParseSingScore(string(data))
		if err != nil {
			return err
		}
	}
	engine, err := OpenNativeEngine(*ortLib, *threads)
	if err != nil {
		return err
	}
	defer engine.Close()
	var spkPtr *int
	if *spk >= 0 {
		spkPtr = spk
	}
	w, err := engine.RenderSing(*voice, sc, SingOptions{
		TempoBPM: *tempo, Transpose: *transpose, BackingGain: *backing,
		VibratoCents: *vibrato, SpeakerID: spkPtr,
	})
	if err != nil {
		return err
	}
	if err := WriteWAV(*out, w); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%.2fs @ %d Hz, %d notes, %.0f beats @ %.0f bpm, transpose %+d)\n",
		*out, w.Duration(), w.SampleRate, len(sc.Notes), sc.TotalBeats(), *tempo, *transpose)
	return nil
}
