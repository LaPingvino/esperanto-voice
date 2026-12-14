package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Roadmap 3: eovoice sweep-tau + multi-teacher routing. Pick the teacher
// whose median F0 is closest (in semitones) to the target's, then clone a
// short eval corpus at several tau values and rank by scorecard. The winner
// is the run to scale up to a full corpus clone.

// TeacherCandidate is one routable Esperanto teacher voice.
type TeacherCandidate struct {
	Name string  `json:"name"`
	Onnx string  `json:"onnx"`
	F0Hz float64 `json:"f0_hz,omitempty"` // measured median, 0 = unknown yet
}

// ParseTeachers parses "name=path,name2=path2" (name optional: derived
// from the file base name).
func ParseTeachers(spec string) ([]TeacherCandidate, error) {
	var out []TeacherCandidate
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		name, path, found := strings.Cut(part, "=")
		if !found {
			path = name
			name = strings.TrimSuffix(filepath.Base(path), ".onnx")
		}
		if path == "" {
			return nil, fmt.Errorf("teacher %q: empty path", part)
		}
		out = append(out, TeacherCandidate{Name: name, Onnx: path})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no teachers given")
	}
	return out, nil
}

// ParseTaus parses "0.15,0.25,0.35"; empty means the roadmap default grid.
func ParseTaus(spec string) ([]float64, error) {
	if strings.TrimSpace(spec) == "" {
		return []float64{0.15, 0.25, 0.35}, nil
	}
	var out []float64
	for _, p := range strings.Split(spec, ",") {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil || v <= 0 || v > 1 {
			return nil, fmt.Errorf("bad tau %q (want 0<tau<=1)", p)
		}
		out = append(out, v)
	}
	sort.Float64s(out)
	return out, nil
}

// SelectTeacher returns the candidate whose F0 is closest to targetF0 in
// semitones. Candidates with unknown F0 are only chosen if all are unknown
// (first one wins, preserving the caller's order as the prior).
func SelectTeacher(cands []TeacherCandidate, targetF0 float64) TeacherCandidate {
	best := cands[0]
	if targetF0 <= 0 {
		return best
	}
	bestDist := math.Inf(1)
	for _, c := range cands {
		if c.F0Hz <= 0 {
			continue
		}
		d := math.Abs(12 * math.Log2(c.F0Hz/targetF0))
		if d < bestDist {
			best, bestDist = c, d
		}
	}
	return best
}

// SweepResult is one (teacher, tau) clone run's scorecard summary.
type SweepResult struct {
	Teacher string  `json:"teacher"`
	Tau     float64 `json:"tau"`
	OutDir  string  `json:"out_dir"`
	CER     float64 `json:"cer"`
	PER     float64 `json:"per"`
	Clarity float64 `json:"clarity_db"`
	Passed  int     `json:"passed"`
	Total   int     `json:"total"`
	Score   float64 `json:"score"` // lower is better, see SweepScore
}

// SweepScore ranks runs: CER dominates (intelligibility first), clarity
// breaks near-ties. 1 CER point (0.01) outweighs ~10 dB of clarity, so a
// hazier-but-cleaner-reading run still wins; passed fraction is a final
// nudge. Documented here so leaderboard order is never magic.
func SweepScore(cer, clarity float64, passed, total int) float64 {
	passFrac := 0.0
	if total > 0 {
		passFrac = float64(passed) / float64(total)
	}
	return cer - 0.001*clarity - 0.01*passFrac
}

func RankSweep(results []SweepResult) []SweepResult {
	out := append([]SweepResult(nil), results...)
	for i := range out {
		out[i].Score = SweepScore(out[i].CER, out[i].Clarity, out[i].Passed, out[i].Total)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Score < out[j].Score })
	return out
}

// SweepOptions configures a sweep-tau run.
type SweepOptions struct {
	Name          string
	License       string
	Teachers      []TeacherCandidate
	TargetWavs    []string
	TargetWeights []float64
	TargetPiper   string
	TargetLang    string
	CorpusPath    string
	OutDir        string
	Taus          []float64
	Limit         int // eval lines per run (default 16)
	MaxCER        float64
	MinClarity    float64
	Force         bool
}

// measureF0Synth synthesizes the reference pangram with a Piper voice via
// the worker pool and estimates its median F0 in Go.
func measureF0Synth(pool *WorkerPool, cacheDir, key, onnx, lang string) (float64, error) {
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return 0, err
	}
	wavPath := filepath.Join(cacheDir, "f0_"+key+".wav")
	if _, err := os.Stat(wavPath); err != nil {
		text := NativeRefText[lang]
		if text == "" {
			text = NativeRefText["eo"]
		}
		var resp struct {
			OK    bool   `json:"ok"`
			Error string `json:"error"`
		}
		if err := pool.Call(map[string]any{
			"op": "synth_ref", "piper": onnx, "text": text, "out": wavPath,
		}, &resp); err != nil || !resp.OK {
			return 0, fmt.Errorf("synth ref %s: %v %s", onnx, err, resp.Error)
		}
	}
	w, err := ReadWAV(wavPath)
	if err != nil {
		return 0, err
	}
	return EstimateF0Median(w), nil
}

// RunSweepTau routes to the best-F0 teacher, clones the eval corpus at each
// tau (shared SE cache), ranks, and writes sweep.json + leaderboard.tsv.
func RunSweepTau(pool *WorkerPool, opts SweepOptions) ([]SweepResult, error) {
	if len(opts.Teachers) == 0 {
		return nil, fmt.Errorf("sweep: no teachers")
	}
	if opts.Limit <= 0 {
		opts.Limit = 16
	}
	cacheDir := filepath.Join(opts.OutDir, ".cache")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return nil, err
	}

	// Target F0: direct from reference WAV, or synth native ref for Piper.
	var targetF0 float64
	switch {
	case len(opts.TargetWavs) > 0:
		w, err := ReadWAV(opts.TargetWavs[0])
		if err != nil {
			return nil, err
		}
		targetF0 = EstimateF0Median(w)
	case opts.TargetPiper != "":
		lang := opts.TargetLang
		if lang == "" {
			lang = detectPiperLangFromJSON(opts.TargetPiper)
		}
		f0, err := measureF0Synth(pool, cacheDir, "target_"+shortHash(opts.TargetPiper), opts.TargetPiper, lang)
		if err != nil {
			return nil, err
		}
		targetF0 = f0
	default:
		return nil, fmt.Errorf("sweep: provide -target-wav or -target-piper")
	}

	// Teacher F0s (cached synth + Go estimate), then route.
	for i := range opts.Teachers {
		if opts.Teachers[i].F0Hz > 0 {
			continue
		}
		f0, err := measureF0Synth(pool, cacheDir, "teacher_"+shortHash(opts.Teachers[i].Onnx), opts.Teachers[i].Onnx, "eo")
		if err != nil {
			return nil, err
		}
		opts.Teachers[i].F0Hz = f0
	}
	teacher := SelectTeacher(opts.Teachers, targetF0)
	fmt.Printf("sweep: target F0=%.0fHz -> teacher %s (%.0fHz)\n", targetF0, teacher.Name, teacher.F0Hz)

	var results []SweepResult
	for _, tau := range opts.Taus {
		outDir := filepath.Join(opts.OutDir, fmt.Sprintf("tau-%.2f", tau))
		sum, err := RunClone(pool, CloneOptions{
			Name:            opts.Name,
			License:         opts.License,
			TeacherOnnx:     teacher.Onnx,
			TargetWavs:      opts.TargetWavs,
			TargetWeights:   opts.TargetWeights,
			TargetPiperOnnx: opts.TargetPiper,
			TargetLang:      opts.TargetLang,
			CorpusPath:      opts.CorpusPath,
			OutDir:          outDir,
			CacheDir:        cacheDir,
			Tau:             tau,
			MaxCER:          opts.MaxCER,
			MinClarity:      opts.MinClarity,
			Limit:           opts.Limit,
			Force:           opts.Force,
		})
		if err != nil {
			return results, fmt.Errorf("tau %.2f: %w", tau, err)
		}
		results = append(results, SweepResult{
			Teacher: teacher.Name, Tau: tau, OutDir: outDir,
			CER: sum.CER, PER: sum.PER, Clarity: sum.MeanClarity,
			Passed: sum.PassedLines, Total: sum.TotalLines,
		})
		fmt.Printf("  tau=%.2f CER=%.1f%% PER=%.1f%% clr=%+.2fdB passed=%d/%d\n",
			tau, sum.CER*100, sum.PER*100, sum.MeanClarity, sum.PassedLines, sum.TotalLines)
	}
	ranked := RankSweep(results)

	report := map[string]any{
		"name": opts.Name, "target_f0_hz": targetF0,
		"teachers": opts.Teachers, "chosen_teacher": teacher.Name,
		"results_ranked": ranked,
	}
	raw, _ := json.MarshalIndent(report, "", "  ")
	if err := os.WriteFile(filepath.Join(opts.OutDir, "sweep.json"), append(raw, '\n'), 0o644); err != nil {
		return ranked, err
	}
	var b strings.Builder
	b.WriteString("rank\tteacher\ttau\tcer\tper\tclarity_db\tpassed\ttotal\tscore\tout_dir\n")
	for i, r := range ranked {
		fmt.Fprintf(&b, "%d\t%s\t%.2f\t%.4f\t%.4f\t%.2f\t%d\t%d\t%.4f\t%s\n",
			i+1, r.Teacher, r.Tau, r.CER, r.PER, r.Clarity, r.Passed, r.Total, r.Score, r.OutDir)
	}
	if err := os.WriteFile(filepath.Join(opts.OutDir, "leaderboard.tsv"), []byte(b.String()), 0o644); err != nil {
		return ranked, err
	}
	if len(ranked) > 0 {
		fmt.Printf("sweep winner: teacher=%s tau=%.2f (CER=%.1f%% clr=%+.2fdB) -> scale up with eovoice clone -tau %.2f\n",
			ranked[0].Teacher, ranked[0].Tau, ranked[0].CER*100, ranked[0].Clarity, ranked[0].Tau)
	}
	return ranked, nil
}
