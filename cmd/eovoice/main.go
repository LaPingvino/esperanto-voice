package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func defaultPaths() (repoRoot, workRoot string) {
	cwd, _ := os.Getwd()
	// Walk upward looking for esperanto-voice / tts-work layout.
	cur := cwd
	for i := 0; i < 6; i++ {
		if _, err := os.Stat(filepath.Join(cur, "tools", "vc_worker.py")); err == nil {
			repoRoot = cur
			parent := filepath.Dir(cur)
			if _, err := os.Stat(filepath.Join(parent, "tts-work")); err == nil {
				workRoot = filepath.Join(parent, "tts-work")
			}
			break
		}
		if _, err := os.Stat(filepath.Join(cur, "esperanto-voice", "tools", "vc_worker.py")); err == nil {
			repoRoot = filepath.Join(cur, "esperanto-voice")
			workRoot = filepath.Join(cur, "tts-work")
			break
		}
		next := filepath.Dir(cur)
		if next == cur {
			break
		}
		cur = next
	}
	// Fallback: ~/esperanto-voice-training/{esperanto-voice,tts-work}.
	home, _ := os.UserHomeDir()
	if repoRoot == "" {
		repoRoot = filepath.Join(home, "esperanto-voice-training", "esperanto-voice")
	}
	if workRoot == "" {
		workRoot = filepath.Join(home, "esperanto-voice-training", "tts-work")
	}
	return repoRoot, workRoot
}

func defaultWorkerConfig(workers, threads int) WorkerConfig {
	repo, work := defaultPaths()
	return WorkerConfig{
		PythonBin:     filepath.Join(work, "venv", "bin", "python"),
		WorkerScript:  filepath.Join(repo, "tools", "vc_worker.py"),
		OpenVoiceCode: filepath.Join(work, "vc-models", "OpenVoice"),
		OpenVoiceCkpt: filepath.Join(work, "vc-models", "openvoice2"),
		HFHome:        filepath.Join(work, "hf"),
		Threads:       threads,
		Workers:       workers,
	}
}

func usage() {
	fmt.Fprintf(os.Stderr, `eovoice — consolidated Esperanto voice adaptation, MIT VC cloning, and scorecard CLI

Usage:
  eovoice adapt  [flags] <src.onnx.json> <dst.onnx.json>
      Zero-training active-IPA adaptation of a European Piper config (pure Go).

  eovoice clone  [flags]
      OmniVoice-style timbre cloning via MIT OpenVoice V2 + EO teacher + 9-axis scorecard gate.
      Works from any 15-30s reference WAV (including weighted blends) OR any Piper voice
      (even worst fits like Greek/Russian/Finnish/Italian) to produce a Piper-ready dataset.

  eovoice score  [flags] <voice.onnx> [more.onnx ...]
      Run the 9-axis Esperanto scorecard across Piper voices. -native
      uses the Go Wav2Vec2 scorecard (-asr-dir/-phoneme-dir model dirs,
      env EOVOICE_ASR_DIR/EOVOICE_PHONEME_DIR); -wav f -text t scores
      one WAV natively. Default: Python worker.

  eovoice menu   [flags] -out <menu.wav> <a.wav> <b.wav> ...
      Pure-Go WAV stitcher with normalization, 15ms cosine fades, and clean separator beeps.

  eovoice batch  [flags] <manifest.json>
      Run a declarative multi-voice campaign (adapt + clone + score + leaderboard + menu.wav).

  eovoice synth [flags] -voice <voice.onnx> -out <out.wav> <text>
      Native Piper synthesis via vendored ORT wrapper (no Python).

  eovoice phonemes [flags] <text>
      Go Piper front-end: phonemize (espeak-ng CLI, approximate) or encode
      -phonemes exactly to Piper ids using a voice config. JSON output.

  eovoice sweep-tau [flags]
      Route to the teacher closest in F0 to the target, clone eval corpus
      at tau grid (default 0.15,0.25,0.35), rank by CER/clarity.

  eovoice sing   [flags] -voice <voice.onnx> -out <out.wav>
      Sing a score (default: La Espero, first stanza) with a Piper voice:
      per-syllable synth, F0-measured pitch shift to the written note,
      WSOLA time-stretch to the written rhythm, vibrato, chord backing.
      -score file for your own syllable/note/beats score; -transpose to
      fit the melody to the voice. See docs/SINGING.md.

  eovoice distill [flags]
      Validate/split a gated clone dataset for Piper/PAS-VITS training and
      write a command plan (-exec to actually run the trainer).
`)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]

	var err error
	switch cmd {
	case "adapt":
		err = cmdAdapt(args)
	case "clone":
		err = cmdClone(args)
	case "score":
		err = cmdScore(args)
	case "menu":
		err = cmdMenu(args)
	case "batch":
		err = cmdBatch(args)
	case "synth":
		err = cmdSynth(args)
	case "phonemes":
		err = cmdPhonemes(args)
	case "sweep-tau":
		err = cmdSweepTau(args)
	case "sing":
		err = cmdSing(args)
	case "distill":
		err = cmdDistill(args)
	case "-h", "--help", "help":
		usage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n\n", cmd)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func cmdAdapt(args []string) error {
	fs := flag.NewFlagSet("adapt", flag.ExitOnError)
	lang := fs.String("lang", "", "source language preset (auto-detected if empty)")
	ns := fs.Float64("noise-scale", -1, "override noise_scale")
	ls := fs.Float64("length-scale", -1, "override length_scale")
	nw := fs.Float64("noise-w", -1, "override noise_w")
	link := fs.Bool("link-onnx", true, "symlink sibling .onnx alongside dst .onnx.json")
	card := fs.String("model-card", "", "optional MODEL_CARD path for license purity check")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		return fmt.Errorf("usage: eovoice adapt [flags] <src.onnx.json> <dst.onnx.json>")
	}
	opts := AdaptOptions{Lang: *lang, LinkOnnx: *link, ModelCard: *card}
	if *ns >= 0 {
		opts.NoiseScale = ns
	}
	if *ls >= 0 {
		opts.LengthScale = ls
	}
	if *nw >= 0 {
		opts.NoiseW = nw
	}
	usedLang, inf, err := AdaptConfigFile(fs.Arg(0), fs.Arg(1), opts)
	if err != nil {
		return err
	}
	fmt.Printf("wrote %s (preset=%s, inference=%.2f/%.2f/%.2f)\n",
		fs.Arg(1), usedLang, inf.NoiseScale, inf.LengthScale, inf.NoiseW)
	return nil
}

func cmdClone(args []string) error {
	repo, _ := defaultPaths()
	fs := flag.NewFlagSet("clone", flag.ExitOnError)
	name := fs.String("name", "cloned-eo", "output voice name")
	lic := fs.String("license", "CC0+MIT-VC", "license label recorded in manifest.json")
	teacher := fs.String("teacher", "", "Esperanto teacher Piper .onnx path")
	teacherSpk := fs.Int("teacher-speaker", -1, "optional teacher speaker_id")
	targetWav := fs.String("target-wav", "", "target reference WAV or weighted blend 'a.wav:0.5,b.wav:0.5'")
	targetPiper := fs.String("target-piper", "", "target Piper .onnx (even worst fits; synthesizes native ref)")
	targetSpk := fs.Int("target-speaker", -1, "optional target Piper speaker_id")
	targetLang := fs.String("target-lang", "", "override native language for -target-piper")
	corpus := fs.String("corpus", filepath.Join(repo, "eval", "sentences.txt"), "Esperanto text corpus (1 line per utterance)")
	outDir := fs.String("out", "", "output dataset directory")
	tau := fs.Float64("tau", 0.30, "OpenVoice V2 conversion temperature (0.15-0.50)")
	maxCER := fs.Float64("max-cer", 0.10, "maximum CER for metadata.csv acceptance gate")
	minClr := fs.Float64("min-clarity", -2.0, "minimum HPSS clarity dB for acceptance gate")
	limit := fs.Int("limit", 0, "max lines to synthesize (0 = all)")
	skipScore := fs.Bool("skip-score", false, "skip Wav2Vec2 scoring (faster raw synth)")
	force := fs.Bool("force", false, "re-synthesize even if WAV already exists")
	workers := fs.Int("workers", 3, "parallel workers (Python pool or native lines)")
	threads := fs.Int("threads", 4, "CPU threads per worker/session")
	native := fs.Bool("native", false, "native ORT clone (no Python/torch)")
	score := fs.Bool("score", false, "native clone: gate lines with Go Wav2Vec2 scorecard")
	asrDir := fs.String("asr-dir", "", "EO-ASR ONNX dir (native score; env EOVOICE_ASR_DIR)")
	phDir := fs.String("phoneme-dir", "", "phoneme-ASR ONNX dir (native score; env EOVOICE_PHONEME_DIR)")
	ovDir := fs.String("openvoice-onnx", "", "dir with ref_enc.onnx + vc.onnx (native; env EOVOICE_OPENVOICE_ONNX)")
	ortLib := fs.String("ort-lib", "", "libonnxruntime path (native; searched if empty)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *outDir == "" {
		return fmt.Errorf("missing -out directory")
	}
	wavs, weights, err := parseWeightedWavs(*targetWav)
	if err != nil {
		return err
	}
	var tSpkPtr, pSpkPtr *int
	if *teacherSpk >= 0 {
		tSpkPtr = teacherSpk
	}
	if *targetSpk >= 0 {
		pSpkPtr = targetSpk
	}

	cloneOpts := CloneOptions{
		Name:            *name,
		License:         *lic,
		TeacherOnnx:     *teacher,
		TeacherSpkID:    tSpkPtr,
		TargetWavs:      wavs,
		TargetWeights:   weights,
		TargetPiperOnnx: *targetPiper,
		TargetPiperSpk:  pSpkPtr,
		TargetLang:      *targetLang,
		CorpusPath:      *corpus,
		OutDir:          *outDir,
		Tau:             *tau,
		MaxCER:          *maxCER,
		MinClarity:      *minClr,
		Limit:           *limit,
		SkipScore:       *skipScore,
		Force:           *force,
		Native:          *native,
		OpenVoiceDir:    *ovDir,
		ORTLib:          *ortLib,
		Workers:         *workers,
	}
	var sum CloneSummary
	if *native {
		engine, err := OpenNativeEngine(*ortLib, *threads)
		if err != nil {
			return err
		}
		defer engine.Close()
		if *score {
			sc, err := OpenScorecard(engine, asrDirOrEnv(*asrDir), phonemeDirOrEnv(*phDir))
			if err != nil {
				return err
			}
			defer sc.Close()
			cloneOpts.Scorecard = sc
			fmt.Printf("native clone: onnxruntime %s (%s), Go Wav2Vec2 scorecard gate\n", engine.ort.Version, engine.ort.LibPath)
		} else {
			fmt.Printf("native clone: onnxruntime %s (%s), no ASR gate\n", engine.ort.Version, engine.ort.LibPath)
		}
		sum, err = RunCloneNative(engine, cloneOpts)
		if err != nil {
			return err
		}
	} else {
		pool, err := NewWorkerPool(defaultWorkerConfig(*workers, *threads))
		if err != nil {
			return err
		}
		defer pool.Close()
		sum, err = RunClone(pool, cloneOpts)
		if err != nil {
			return err
		}
	}
	fmt.Printf("\n[%s] teacher=%s -> target=%s (tau=%.2f)\n", sum.Name, sum.Teacher, sum.Target, sum.Tau)
	fmt.Printf("  CER=%.1f%%  PER=%.1f%%  passed=%d/%d  F0=%.2fst  |dF0|=%.3f  spd=%.2f  clr=%+.2fdB  r=%d:%d  dur=%.1fs\n",
		sum.CER*100, sum.PER*100, sum.PassedLines, sum.TotalLines,
		sum.MeanF0, sum.MeanDF0, sum.MeanSpeed, sum.MeanClarity, sum.RAlv, sum.REng, sum.TotalDurSec)
	fmt.Printf("  Dataset written to %s (metadata.csv + manifest.json)\n", *outDir)
	return nil
}

func cmdScore(args []string) error {
	repo, _ := defaultPaths()
	fs := flag.NewFlagSet("score", flag.ExitOnError)
	casesPath := fs.String("cases", filepath.Join(repo, "eval", "sentences.txt"), "evaluation sentences file")
	spk := fs.Int("speaker-id", -1, "optional speaker_id")
	workers := fs.Int("workers", 2, "parallel workers")
	threads := fs.Int("threads", 4, "threads per worker")
	native := fs.Bool("native", false, "Go Wav2Vec2 scorecard (no Python/torch)")
	asrDir := fs.String("asr-dir", "", "EO-ASR ONNX dir (env EOVOICE_ASR_DIR)")
	phDir := fs.String("phoneme-dir", "", "phoneme-ASR ONNX dir (env EOVOICE_PHONEME_DIR)")
	ortLib := fs.String("ort-lib", "", "libonnxruntime path (native; searched if empty)")
	wavPath := fs.String("wav", "", "score one WAV file natively (with -text)")
	text := fs.String("text", "", "reference text for -wav")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *wavPath != "" {
		return cmdScoreWavNative(*wavPath, *text, *asrDir, *phDir, *ortLib, *threads)
	}
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: eovoice score [flags] <voice.onnx> [more.onnx ...]")
	}
	if *native {
		return cmdScoreNative(fs.Args(), *casesPath, *spk, *asrDir, *phDir, *ortLib, *threads)
	}
	cases, err := readCorpusLines(*casesPath, 0)
	if err != nil {
		return err
	}
	nWorkers := *workers
	if fs.NArg() < nWorkers {
		nWorkers = fs.NArg()
	}
	pool, err := NewWorkerPool(defaultWorkerConfig(nWorkers, *threads))
	if err != nil {
		return err
	}
	defer pool.Close()

	var spkPtr *int
	if *spk >= 0 {
		spkPtr = spk
	}
	fmt.Printf("%-32s | %5s %5s %5s | %7s %5s %5s %6s %5s | %6s\n",
		"voice", "CER", "PER", "pass", "F0", "|dF0|", "spd", "clr", "conf", "r")
	fmt.Println(strings.Repeat("-", 100))
	for _, onnx := range fs.Args() {
		var sresp struct {
			OK      bool   `json:"ok"`
			Error   string `json:"error"`
			Metrics struct {
				CER     float64 `json:"cer"`
				PER     float64 `json:"per"`
				Passed  int     `json:"passed"`
				Total   int     `json:"total"`
				F0      float64 `json:"f0"`
				DF0     float64 `json:"df0"`
				Speed   float64 `json:"speed"`
				Clarity float64 `json:"clarity"`
				Conf    float64 `json:"conf"`
				RAlv    int     `json:"r_alv"`
				REng    int     `json:"r_eng"`
			} `json:"metrics"`
		}
		if err := pool.Call(map[string]any{
			"op":         "score_voice",
			"piper":      onnx,
			"speaker_id": spkPtr,
			"cases":      cases,
		}, &sresp); err != nil || !sresp.OK {
			return fmt.Errorf("score %s: %v %s", onnx, err, sresp.Error)
		}
		m := sresp.Metrics
		fmt.Printf("%-32s | %4.1f%% %4.1f%% %2d/%-2d | %5.2fst %5.3f %5.2f %+6.2f %5.3f | %3d:%-2d\n",
			filepath.Base(onnx), m.CER*100, m.PER*100, m.Passed, m.Total,
			m.F0, m.DF0, m.Speed, m.Clarity, m.Conf, m.RAlv, m.REng)
	}
	return nil
}

func cmdMenu(args []string) error {
	fs := flag.NewFlagSet("menu", flag.ExitOnError)
	out := fs.String("out", "", "output menu .wav path")
	gap := fs.Float64("gap-ms", 550.0, "silence gap between clips in ms")
	beep := fs.Bool("beep", true, "insert gentle rising separator pip before each clip")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" || fs.NArg() == 0 {
		return fmt.Errorf("usage: eovoice menu -out <menu.wav> <a.wav> [b.wav ...]")
	}
	dur, err := StitchMenu(fs.Args(), *out, *gap, *beep)
	if err != nil {
		return err
	}
	fmt.Printf("wrote %s (%.1fs, %d clips)\n", *out, dur, fs.NArg())
	return nil
}

func cmdBatch(args []string) error {
	fs := flag.NewFlagSet("batch", flag.ExitOnError)
	workers := fs.Int("workers", 3, "parallel Python workers")
	threads := fs.Int("threads", 4, "CPU threads per worker")
	force := fs.Bool("force", false, "re-render existing cached WAVs")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: eovoice batch [flags] <manifest.json>")
	}
	pool, err := NewWorkerPool(defaultWorkerConfig(*workers, *threads))
	if err != nil {
		return err
	}
	defer pool.Close()
	return RunBatch(pool, fs.Arg(0), *force)
}

func cmdPhonemes(args []string) error {
	fs := flag.NewFlagSet("phonemes", flag.ExitOnError)
	config := fs.String("config", "", "Piper voice .onnx or .onnx.json")
	phonemes := fs.String("phonemes", "", "exact IPA phoneme string (one codepoint per phoneme); skips espeak-ng")
	voice := fs.String("voice", "", "espeak voice override (default: config espeak.voice)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *config == "" {
		return fmt.Errorf("usage: eovoice phonemes -config <voice.onnx> [-phonemes IPA] <text>")
	}
	cfg, err := LoadPiperConfig(*config)
	if err != nil {
		return err
	}
	var phones []string
	source := "phonemes"
	if *phonemes != "" {
		phones = SplitPhonemeString(*phonemes)
	} else {
		if fs.NArg() == 0 {
			return fmt.Errorf("missing text (or pass -phonemes)")
		}
		v := *voice
		if v == "" {
			v = cfg.EspeakVoice
		}
		phones, err = Phonemize(v, strings.Join(fs.Args(), " "))
		if err != nil {
			return err
		}
		source = "espeak-bridge"
	}
	merged, ids, missing := cfg.EncodePhonemes(phones)
	out := map[string]any{
		"source": source, "phonemes": merged, "ids": ids,
		"missing": missing, "sample_rate": cfg.SampleRate,
		"inference": cfg.Inference,
	}
	raw, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(raw))
	return nil
}

func cmdSweepTau(args []string) error {
	repo, _ := defaultPaths()
	fs := flag.NewFlagSet("sweep-tau", flag.ExitOnError)
	name := fs.String("name", "sweep-eo", "output voice name")
	lic := fs.String("license", "CC0+MIT-VC", "license label recorded in manifests")
	teachers := fs.String("teachers", "", "comma list name=path.onnx (F0 measured, closest routed)")
	targetWav := fs.String("target-wav", "", "target reference WAV or weighted blend")
	targetPiper := fs.String("target-piper", "", "target Piper .onnx")
	targetLang := fs.String("target-lang", "", "override native language for -target-piper")
	corpus := fs.String("corpus", filepath.Join(repo, "eval", "sentences.txt"), "eval corpus")
	outDir := fs.String("out", "", "output sweep directory")
	taus := fs.String("taus", "", "tau grid (default 0.15,0.25,0.35)")
	limit := fs.Int("limit", 16, "eval lines per tau run")
	maxCER := fs.Float64("max-cer", 0.10, "acceptance gate CER")
	minClr := fs.Float64("min-clarity", -2.0, "acceptance gate clarity dB")
	force := fs.Bool("force", false, "re-render existing WAVs")
	workers := fs.Int("workers", 3, "parallel Python workers")
	threads := fs.Int("threads", 4, "CPU threads per worker")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *outDir == "" || *teachers == "" {
		return fmt.Errorf("usage: eovoice sweep-tau -teachers a=x.onnx,b=y.onnx -target-wav ref.wav -out dir")
	}
	tc, err := ParseTeachers(*teachers)
	if err != nil {
		return err
	}
	tauGrid, err := ParseTaus(*taus)
	if err != nil {
		return err
	}
	wavs, weights, err := parseWeightedWavs(*targetWav)
	if err != nil {
		return err
	}
	pool, err := NewWorkerPool(defaultWorkerConfig(*workers, *threads))
	if err != nil {
		return err
	}
	defer pool.Close()
	_, err = RunSweepTau(pool, SweepOptions{
		Name: *name, License: *lic, Teachers: tc,
		TargetWavs: wavs, TargetWeights: weights,
		TargetPiper: *targetPiper, TargetLang: *targetLang,
		CorpusPath: *corpus, OutDir: *outDir, Taus: tauGrid,
		Limit: *limit, MaxCER: *maxCER, MinClarity: *minClr, Force: *force,
	})
	return err
}

func cmdDistill(args []string) error {
	fs := flag.NewFlagSet("distill", flag.ExitOnError)
	dataset := fs.String("dataset", "", "clone dataset dir (metadata.csv + wavs/)")
	outDir := fs.String("out", "", "output distill dir")
	name := fs.String("name", "", "voice name (default: dataset dir base)")
	valEvery := fs.Int("val-every", 10, "every Nth utterance to validation")
	minMinutes := fs.Float64("min-minutes", 30, "warn below this much gated audio")
	trainCmd := fs.String("train-cmd", "", "trainer shell template with {dataset} {out} {name}")
	execTrain := fs.Bool("exec", false, "actually run the rendered train command")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dataset == "" || *outDir == "" {
		return fmt.Errorf("usage: eovoice distill -dataset <clone-out> -out <dir> [-train-cmd ...] [-exec]")
	}
	_, err := RunDistill(DistillOptions{
		DatasetDir: *dataset, OutDir: *outDir, Name: *name,
		ValEvery: *valEvery, MinMinutes: *minMinutes,
		TrainCmd: *trainCmd, Exec: *execTrain,
	})
	return err
}

func cmdSynth(args []string) error {
	fs := flag.NewFlagSet("synth", flag.ExitOnError)
	voice := fs.String("voice", "", "Piper voice .onnx")
	out := fs.String("out", "", "output .wav")
	spk := fs.Int("speaker-id", -1, "optional speaker_id")
	ortLib := fs.String("ort-lib", "", "libonnxruntime path (searched if empty)")
	threads := fs.Int("threads", 4, "intra-op threads")
	padShort := fs.Bool("pad-short", false, "wrap isolated single words/letters (<=8 runes) in a double-comma carrier and trim valleys")
	trim := fs.Bool("trim", false, "trim leading/trailing silence using sibilant-safe TrimSpeech (42 dB + 80 ms pad)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *voice == "" || *out == "" || fs.NArg() == 0 {
		return fmt.Errorf("usage: eovoice synth [-pad-short] [-trim] -voice <voice.onnx> -out <out.wav> <text>")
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
	text := strings.Join(fs.Args(), " ")
	var w WAV
	if *padShort {
		w, err = engine.SynthPiperPadShort(*voice, text, spkPtr)
	} else {
		w, err = engine.SynthPiper(*voice, text, spkPtr)
	}
	if err != nil {
		return err
	}
	if *trim {
		w.Samples = TrimSpeech(w.Samples, w.SampleRate, 42, 80)
	}
	w.Samples = fadeNormalize(w.Samples, w.SampleRate)
	if err := WriteWAV(*out, w); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%.2fs @ %d Hz, onnxruntime %s)\n", *out, w.Duration(), w.SampleRate, engine.ort.Version)
	return nil
}

func asrDirOrEnv(flagVal string) string {
	if flagVal != "" {
		return flagVal
	}
	if v := os.Getenv("EOVOICE_ASR_DIR"); v != "" {
		return v
	}
	_, work := defaultPaths()
	return filepath.Join(work, "asr", "eo-wav2vec2")
}

func phonemeDirOrEnv(flagVal string) string {
	if flagVal != "" {
		return flagVal
	}
	if v := os.Getenv("EOVOICE_PHONEME_DIR"); v != "" {
		return v
	}
	_, work := defaultPaths()
	return filepath.Join(work, "asr", "phoneme-wav2vec2")
}

// cmdScoreNative is `eovoice score -native`: synth each eval case
// with the native Piper engine, score with the Go Wav2Vec2 card.
func cmdScoreNative(voices []string, casesPath string, spk int, asrDir, phDir, ortLib string, threads int) error {
	cases, err := readCorpusLines(casesPath, 0)
	if err != nil {
		return err
	}
	engine, err := OpenNativeEngine(ortLib, threads)
	if err != nil {
		return err
	}
	defer engine.Close()
	sc, err := OpenScorecard(engine, asrDirOrEnv(asrDir), phonemeDirOrEnv(phDir))
	if err != nil {
		return err
	}
	defer sc.Close()
	var spkPtr *int
	if spk >= 0 {
		spkPtr = &spk
	}
	fmt.Printf("%-32s | %5s %5s %5s | %7s %5s %5s %6s %5s | %6s\n",
		"voice", "CER", "PER", "pass", "F0", "|dF0|", "spd", "clr", "conf", "r")
	fmt.Println(strings.Repeat("-", 100))
	for _, onnx := range voices {
		wavs := make([]WAV, len(cases))
		for i, c := range cases {
			w, err := engine.SynthPiper(onnx, c, spkPtr)
			if err != nil {
				return fmt.Errorf("synth %s case %d: %w", onnx, i+1, err)
			}
			wavs[i] = w
		}
		vs, err := sc.ScoreWavs(wavs, cases)
		if err != nil {
			return fmt.Errorf("score %s: %w", onnx, err)
		}
		fmt.Printf("%-32s | %4.1f%% %4.1f%% %2d/%-2d | %5.2fst %5.3f %5.2f %+6.2f %5.3f | %3d:%-2d\n",
			filepath.Base(onnx), vs.CER*100, vs.PER*100, vs.Passed, vs.Total,
			vs.F0, vs.DF0, vs.Speed, vs.Clarity, vs.Conf, vs.RAlv, vs.REng)
	}
	return nil
}

// cmdScoreWavNative scores one WAV against reference text, JSON out.
func cmdScoreWavNative(wavPath, text, asrDir, phDir, ortLib string, threads int) error {
	if text == "" {
		return fmt.Errorf("usage: eovoice score -wav <file.wav> -text <reference>")
	}
	w, err := ReadWAV(wavPath)
	if err != nil {
		return err
	}
	engine, err := OpenNativeEngine(ortLib, threads)
	if err != nil {
		return err
	}
	defer engine.Close()
	sc, err := OpenScorecard(engine, asrDirOrEnv(asrDir), phonemeDirOrEnv(phDir))
	if err != nil {
		return err
	}
	defer sc.Close()
	m, err := sc.ScoreLine(w, text)
	if err != nil {
		return err
	}
	raw, _ := json.MarshalIndent(m, "", "  ")
	fmt.Println(string(raw))
	return nil
}
