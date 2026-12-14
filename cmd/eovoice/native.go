package main

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// NativeEngine is the full-Go inference path (roadmap 1-2): Piper
// synthesis and OpenVoice V2 conversion through the vendored ORT
// dlopen wrapper, no Python/torch/librosa. Scoring (wav2vec2 ASR)
// stays on the Python worker / training machine for now; the cheap
// split is clone here, score there.
//
// OpenVoice geometry (config.json): 22050 Hz, filter 1024, hop 256,
// win 1024, gin 256, inter 192 — see openvoice_onnx.go.
const (
	openVoiceSR         = 22050
	openVoiceFilter     = 1024
	openVoiceHop        = 256
	openVoiceWin        = 1024
	defaultOpenVoiceDir = "vc-models/openvoice2-onnx"
)

type piperVoice struct {
	cfg  *PiperConfig
	sess *ORTSession
}

type NativeEngine struct {
	ort     *ORT
	threads int

	mu     sync.Mutex
	voices map[string]*piperVoice
	refEnc *ORTSession
	vc     *ORTSession
	ovDir  string
}

// OpenNativeEngine loads libonnxruntime (FindORTLib search when
// ortLib is empty). threads = intra-op threads per session.
func OpenNativeEngine(ortLib string, threads int) (*NativeEngine, error) {
	ort, err := OpenORT(ortLib)
	if err != nil {
		return nil, err
	}
	if threads <= 0 {
		threads = 4
	}
	return &NativeEngine{ort: ort, threads: threads, voices: map[string]*piperVoice{}}, nil
}

func (e *NativeEngine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, v := range e.voices {
		v.sess.Close()
	}
	if e.refEnc != nil {
		e.refEnc.Close()
	}
	if e.vc != nil {
		e.vc.Close()
	}
	e.ort.Close()
}

func (e *NativeEngine) voice(onnxPath string) (*piperVoice, error) {
	abs, err := filepath.Abs(onnxPath)
	if err != nil {
		abs = onnxPath
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if v, ok := e.voices[abs]; ok {
		return v, nil
	}
	cfg, err := LoadPiperConfig(abs)
	if err != nil {
		return nil, err
	}
	sess, err := e.ort.OpenSession(abs, e.threads)
	if err != nil {
		return nil, err
	}
	v := &piperVoice{cfg: cfg, sess: sess}
	e.voices[abs] = v
	return v, nil
}

// SynthPiper synthesizes text with a Piper voice, sentence by
// sentence like piper_tts (clauses split at .!?), espeak voice from
// the config. Scales come from the config inference block unless
// overridden via cfg copy — CloneOptions has no scale overrides, the
// adapted configs already carry per-voice optima.
func (e *NativeEngine) SynthPiper(onnxPath, text string, speakerID *int) (WAV, error) {
	v, err := e.voice(onnxPath)
	if err != nil {
		return WAV{}, err
	}
	sentences := splitSentences(text)
	if len(sentences) == 0 {
		return WAV{}, errNoAudio
	}
	var samples []float32
	for _, sentence := range sentences {
		phones, err := EspeakCLIPhonemize(v.cfg.EspeakVoice, sentence)
		if err != nil {
			return WAV{}, err
		}
		_, ids, missing := v.cfg.EncodePhonemes(phones)
		if len(missing) > 0 {
			// Piper logs and skips unknown phonemes; keep going but
			// surface it on stderr so silent quality loss is visible.
			fmt.Fprintf(os.Stderr, "eovoice: %s missing phonemes %q for %q\n",
				filepath.Base(onnxPath), missing, sentence)
		}
		in := v.cfg.ONNXInputs(ids, speakerID)
		inputs := []ORTTensor{
			{Name: "input", Shape: []int64{1, int64(len(in.Input))}, I64: in.Input},
			{Name: "input_lengths", Shape: []int64{1}, I64: in.InputLengths},
			{Name: "scales", Shape: []int64{3}, F32: in.Scales},
		}
		if in.SID != nil {
			inputs = append(inputs, ORTTensor{Name: "sid", Shape: []int64{1}, I64: in.SID})
		}
		outs, err := v.sess.Run(inputs, nil)
		if err != nil {
			return WAV{}, err
		}
		if len(outs) == 0 || outs[0].F32 == nil {
			return WAV{}, fmt.Errorf("piper %s: no float audio output", onnxPath)
		}
		samples = append(samples, outs[0].F32...)
	}
	sr := v.cfg.SampleRate
	if sr <= 0 {
		sr = openVoiceSR
	}
	return WAV{SampleRate: sr, Samples: samples}, nil
}

// splitSentences splits at .!? keeping the terminator, like piper's
// sentence tokenizer for plain prose (no abbreviation handling).
func splitSentences(text string) []string {
	var out []string
	start := 0
	runes := []rune(text)
	for i, r := range runes {
		if r == '.' || r == '!' || r == '?' {
			if s := strings.TrimSpace(string(runes[start : i+1])); s != "" {
				out = append(out, s)
			}
			start = i + 1
		}
	}
	if s := strings.TrimSpace(string(runes[start:])); s != "" {
		out = append(out, s)
	}
	return out
}

// openVoiceSessions lazily loads ref_enc.onnx + vc.onnx from dir
// (env EOVOICE_OPENVOICE_ONNX, else tts-work layout defaults).
func (e *NativeEngine) openVoiceSessions(dir string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.refEnc != nil && e.vc != nil {
		return nil
	}
	if dir == "" {
		dir = os.Getenv("EOVOICE_OPENVOICE_ONNX")
	}
	if dir == "" {
		_, work := defaultPaths()
		for _, cand := range []string{
			filepath.Join(work, "vc-models", "openvoice2-onnx"),
			defaultOpenVoiceDir,
		} {
			if _, err := os.Stat(filepath.Join(cand, OpenVoiceVCFile)); err == nil {
				dir = cand
				break
			}
		}
	}
	if dir == "" {
		return fmt.Errorf("openvoice onnx dir not found: pass -openvoice-onnx <dir with %s + %s> (copy from the training machine) or set EOVOICE_OPENVOICE_ONNX",
			OpenVoiceRefEncFile, OpenVoiceVCFile)
	}
	refEnc, err := e.ort.OpenSession(filepath.Join(dir, OpenVoiceRefEncFile), e.threads)
	if err != nil {
		return err
	}
	vc, err := e.ort.OpenSession(filepath.Join(dir, OpenVoiceVCFile), e.threads)
	if err != nil {
		refEnc.Close()
		return err
	}
	e.refEnc, e.vc, e.ovDir = refEnc, vc, dir
	return nil
}

// ExtractSE mirrors vc_worker._extract_se_from_audio + extract_se:
// resample to 22050, split/chunk, ref_enc per chunk, mean, then
// weighted blend across reference WAVs. Returns gin=256 embedding.
func (e *NativeEngine) ExtractSE(ovDir string, wavs []string, weights []float64) ([]float32, error) {
	if err := e.openVoiceSessions(ovDir); err != nil {
		return nil, err
	}
	if len(weights) != len(wavs) {
		weights = make([]float64, len(wavs))
		for i := range weights {
			weights[i] = 1
		}
	}
	var wsum float64
	for _, w := range weights {
		wsum += w
	}
	if wsum <= 0 {
		return nil, fmt.Errorf("extract_se: weights sum must be positive")
	}
	total := make([]float32, OpenVoiceGin)
	for wi, path := range wavs {
		w, err := ReadWAV(path)
		if err != nil {
			return nil, err
		}
		se, err := e.extractSEFromAudio(w)
		if err != nil {
			return nil, fmt.Errorf("extract_se %s: %w", path, err)
		}
		scale := float32(weights[wi] / wsum)
		for i := range total {
			total[i] += se[i] * scale
		}
	}
	return total, nil
}

func (e *NativeEngine) extractSEFromAudio(w WAV) ([]float32, error) {
	if w.SampleRate != openVoiceSR {
		w = ResampleSinc(w, openVoiceSR)
	}
	chunks := EmbeddingChunks(w.Samples, openVoiceSR)
	if len(chunks) == 0 {
		return nil, errNoAudio
	}
	mean := make([]float32, OpenVoiceGin)
	for _, chunk := range chunks {
		spec, err := Spectrogram(chunk, openVoiceFilter, openVoiceHop, openVoiceWin)
		if err != nil {
			return nil, err
		}
		flat, frames, err := FlattenSpecT(spec)
		if err != nil {
			return nil, err
		}
		outs, err := e.refEnc.Run([]ORTTensor{
			{Name: "spec_t", Shape: []int64{1, int64(frames), OpenVoiceBins}, F32: flat},
		}, nil)
		if err != nil {
			return nil, err
		}
		g := outs[0].F32
		if len(g) != OpenVoiceGin {
			return nil, fmt.Errorf("ref_enc output %d values, want %d (shape %v)", len(g), OpenVoiceGin, outs[0].Shape)
		}
		for i := range mean {
			mean[i] += g[i] / float32(len(chunks))
		}
	}
	return mean, nil
}

// Convert mirrors vc_worker._convert_audio: resample to 22050,
// spectrogram, vc.onnx with runtime tau + seeded eps, then
// trim(top_db=38, pad 40ms) -> fade 15ms -> peak-normalize 0.90.
func (e *NativeEngine) Convert(ovDir string, src WAV, srcSE, tgtSE []float32, tau float64, seed uint64) (WAV, error) {
	if err := e.openVoiceSessions(ovDir); err != nil {
		return WAV{}, err
	}
	if src.SampleRate != openVoiceSR {
		src = ResampleSinc(src, openVoiceSR)
	}
	spec, err := Spectrogram(src.Samples, openVoiceFilter, openVoiceHop, openVoiceWin)
	if err != nil {
		return WAV{}, err
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	t, err := BuildVCTensors(spec, srcSE, tgtSE, tau, rng)
	if err != nil {
		return WAV{}, err
	}
	outs, err := e.vc.Run([]ORTTensor{
		{Name: "spec", Shape: []int64{1, OpenVoiceBins, int64(t.Frames)}, F32: t.Spec},
		{Name: "spec_len", Shape: []int64{1}, I64: t.SpecLen},
		{Name: "sid_src", Shape: []int64{1, OpenVoiceGin, 1}, F32: t.SidSrc},
		{Name: "sid_tgt", Shape: []int64{1, OpenVoiceGin, 1}, F32: t.SidTgt},
		{Name: "eps", Shape: []int64{1, OpenVoiceInter, int64(t.Frames)}, F32: t.Eps},
		{Name: "tau", Shape: []int64{1}, F32: t.Tau},
	}, nil)
	if err != nil {
		return WAV{}, err
	}
	if len(outs) == 0 || outs[0].F32 == nil {
		return WAV{}, fmt.Errorf("vc.onnx: no float audio output")
	}
	out := TrimSilence(outs[0].F32, openVoiceSR, 38, 40)
	out = PeakNormalize(CosineFade(out, openVoiceSR, 15), 0.90)
	return WAV{SampleRate: openVoiceSR, Samples: out}, nil
}
