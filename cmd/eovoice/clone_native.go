package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

// RunCloneNative is RunClone without the Python worker: Piper teacher
// synth, OpenVoice ref_enc/vc, resample/trim/split all run in-process
// via the vendored ORT wrapper. With opts.Scorecard set (clone
// -native -score) lines are gated by the native Wav2Vec2 scorecard
// (CER/clarity, same thresholds as RunClone); without it every
// rendered line passes and metrics carry duration only.
// Identity/resume, metadata and manifest semantics are shared.
func RunCloneNative(engine *NativeEngine, opts CloneOptions) (CloneSummary, error) {
	if err := CheckLicenseClean(opts.Name+" "+opts.License+" "+opts.TargetPiperOnnx, ""); err != nil {
		return CloneSummary{}, err
	}
	if opts.TeacherOnnx == "" {
		return CloneSummary{}, fmt.Errorf("missing -teacher Piper .onnx path")
	}
	if len(opts.TargetWavs) == 0 && opts.TargetPiperOnnx == "" {
		return CloneSummary{}, fmt.Errorf("provide either -target-wav or -target-piper")
	}
	if opts.Tau != opts.Tau || opts.Tau > 1 {
		return CloneSummary{}, fmt.Errorf("bad tau %v (want 0<tau<=1)", opts.Tau)
	}
	opts.SkipScore = opts.Scorecard == nil
	opts, lines, wavDir, forceWavs, err := prepareClone(opts)
	if err != nil {
		return CloneSummary{}, err
	}

	// 1. Source embedding from the Esperanto teacher reference.
	tSpkKey := "none"
	if opts.TeacherSpkID != nil {
		tSpkKey = strconv.Itoa(*opts.TeacherSpkID)
	}
	srcKey := shortHash("src", fileStamp(opts.TeacherOnnx), tSpkKey)
	srcSEPath := filepath.Join(opts.CacheDir, "src_se_"+srcKey+".f32")
	srcSE, err := loadSECache(srcSEPath, opts.Force)
	if err != nil {
		ref, err := engine.SynthPiper(opts.TeacherOnnx, NativeRefText["eo"], opts.TeacherSpkID)
		if err != nil {
			return CloneSummary{}, fmt.Errorf("synth teacher ref: %w", err)
		}
		ref.Samples = fadeNormalize(ref.Samples, ref.SampleRate)
		srcRefWav := filepath.Join(opts.CacheDir, "src_ref_"+srcKey+".wav")
		if err := WriteWAV(srcRefWav, ref); err != nil {
			return CloneSummary{}, err
		}
		srcSE, err = engine.ExtractSE(opts.OpenVoiceDir, []string{srcRefWav}, []float64{1})
		if err != nil {
			return CloneSummary{}, fmt.Errorf("extract teacher se: %w", err)
		}
		if err := saveSECache(srcSEPath, srcSE); err != nil {
			return CloneSummary{}, err
		}
	}

	// 2. Target embedding from reference WAV(s) / target Piper voice.
	tgtWavs := append([]string(nil), opts.TargetWavs...)
	tgtWeights := append([]float64(nil), opts.TargetWeights...)
	targetDesc := strings.Join(tgtWavs, ",")
	if opts.TargetPiperOnnx != "" {
		lang := opts.TargetLang
		if lang == "" {
			lang = detectPiperLangFromJSON(opts.TargetPiperOnnx)
		}
		refText := NativeRefText[lang]
		if refText == "" {
			refText = NativeRefText["en"]
		}
		pSpkKey := "none"
		if opts.TargetPiperSpk != nil {
			pSpkKey = strconv.Itoa(*opts.TargetPiperSpk)
		}
		pKey := shortHash("tgt_piper", fileStamp(opts.TargetPiperOnnx), pSpkKey, lang)
		tgtRefWav := filepath.Join(opts.CacheDir, "tgt_ref_"+pKey+".wav")
		if _, err := os.Stat(tgtRefWav); err != nil || opts.Force {
			ref, err := engine.SynthPiper(opts.TargetPiperOnnx, refText, opts.TargetPiperSpk)
			if err != nil {
				return CloneSummary{}, fmt.Errorf("synth target piper ref (%s): %w", lang, err)
			}
			ref.Samples = fadeNormalize(ref.Samples, ref.SampleRate)
			if err := WriteWAV(tgtRefWav, ref); err != nil {
				return CloneSummary{}, err
			}
		}
		tgtWavs = append(tgtWavs, tgtRefWav)
		tgtWeights = append(tgtWeights, 1.0)
		targetDesc = filepath.Base(opts.TargetPiperOnnx) + " (native:" + lang + ")"
	}
	if len(tgtWeights) != len(tgtWavs) {
		tgtWeights = make([]float64, len(tgtWavs))
		for i := range tgtWeights {
			tgtWeights[i] = 1.0
		}
	}
	tgtKeyParts := []string{"tgt"}
	for _, p := range tgtWavs {
		tgtKeyParts = append(tgtKeyParts, fileStamp(p))
	}
	for _, w := range tgtWeights {
		tgtKeyParts = append(tgtKeyParts, fmt.Sprintf("%.4f", w))
	}
	tgtSEPath := filepath.Join(opts.CacheDir, "tgt_se_"+shortHash(tgtKeyParts...)+".f32")
	tgtSE, err := loadSECache(tgtSEPath, opts.Force)
	if err != nil {
		tgtSE, err = engine.ExtractSE(opts.OpenVoiceDir, tgtWavs, tgtWeights)
		if err != nil {
			return CloneSummary{}, fmt.Errorf("extract target se: %w", err)
		}
		if err := saveSECache(tgtSEPath, tgtSE); err != nil {
			return CloneSummary{}, err
		}
	}

	// 3. Convert lines in parallel; ORT sessions are Run-thread-safe.
	workers := opts.Workers
	if workers <= 0 {
		workers = 3
	}
	utts := make([]ClonedUtterance, len(lines))
	errs := make([]error, len(lines))
	var wg sync.WaitGroup
	sem := make(chan struct{}, workers)
	for i, text := range lines {
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, line string) {
			defer wg.Done()
			defer func() { <-sem }()
			id := fmt.Sprintf("%04d", idx+1)
			outWav := filepath.Join(wavDir, id+".wav")
			if !forceWavs {
				if st, err := os.Stat(outWav); err == nil && st.Size() > 1000 {
					w, _ := ReadWAV(outWav)
					if opts.Scorecard != nil {
						m, err := opts.Scorecard.ScoreLine(w, line)
						if err != nil {
							errs[idx] = fmt.Errorf("line %s score: %w", id, err)
							return
						}
						pass := m.CER <= opts.MaxCER && m.Clarity >= opts.MinClarity
						utts[idx] = ClonedUtterance{ID: id, Text: line, Wav: outWav, Passed: pass, Metrics: m}
						return
					}
					utts[idx] = ClonedUtterance{ID: id, Text: line, Wav: outWav, Passed: true,
						Metrics: LineMetrics{Dur: w.Duration()}}
					return
				}
			}
			src, err := engine.SynthPiper(opts.TeacherOnnx, line, opts.TeacherSpkID)
			if err != nil {
				errs[idx] = fmt.Errorf("line %s synth: %w", id, err)
				return
			}
			// Deterministic per-line eps seed from line index/length,
			// so re-renders reproduce and lines don't share noise.
			seed := uint64(idx+1)*0x2545F4914F6CDD1D ^ uint64(len(line))
			out, err := engine.Convert(opts.OpenVoiceDir, src, srcSE, tgtSE, opts.Tau, seed)
			if err != nil {
				errs[idx] = fmt.Errorf("line %s convert: %w", id, err)
				return
			}
			if err := WriteWAV(outWav, out); err != nil {
				errs[idx] = fmt.Errorf("line %s: %w", id, err)
				return
			}
			if opts.Scorecard != nil {
				m, err := opts.Scorecard.ScoreLine(out, line)
				if err != nil {
					errs[idx] = fmt.Errorf("line %s score: %w", id, err)
					return
				}
				pass := m.CER <= opts.MaxCER && m.Clarity >= opts.MinClarity
				utts[idx] = ClonedUtterance{ID: id, Text: line, Wav: outWav, Passed: pass, Metrics: m}
				return
			}
			utts[idx] = ClonedUtterance{ID: id, Text: line, Wav: outWav, Passed: true,
				Metrics: LineMetrics{Dur: out.Duration()}}
		}(i, text)
	}
	wg.Wait()
	for _, e := range errs {
		if e != nil {
			return CloneSummary{}, e
		}
	}
	return writeCloneOutputs(opts, targetDesc, utts)
}

// SE cache: raw little-endian float32, gin values. Distinct from the
// Python worker's torch .pt caches in the same directory.
func saveSECache(path string, se []float32) error {
	buf := make([]byte, 4*len(se))
	for i, v := range se {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func loadSECache(path string, force bool) ([]float32, error) {
	if force {
		return nil, fmt.Errorf("forced re-extract")
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(buf) != 4*OpenVoiceGin {
		return nil, fmt.Errorf("se cache %s: %d bytes, want %d", path, len(buf), 4*OpenVoiceGin)
	}
	se := make([]float32, OpenVoiceGin)
	for i := range se {
		se[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return se, nil
}
