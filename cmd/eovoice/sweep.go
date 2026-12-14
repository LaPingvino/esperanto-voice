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
// NaN/Inf and duplicates are rejected: NaN would slip past range checks
// into the worker JSON, and a duplicate tau would clone twice into the
// same output directory.
func ParseTaus(spec string) ([]float64, error) {
	if strings.TrimSpace(spec) == "" {
		return []float64{0.15, 0.25, 0.35}, nil
	}
	var out []float64
	seen := map[float64]bool{}
	for _, p := range strings.Split(spec, ",") {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 || v > 1 {
			return nil, fmt.Errorf("bad tau %q (want 0<tau<=1)", p)
		}
		if seen[v] {
			return nil, fmt.Errorf("duplicate tau %q", p)
		}
		seen[v] = true
		out = append(out, v)
	}
	sort.Float64s(out)
	return out, nil
}

// tauDirName names a sweep run directory with full tau precision, so
// nearby taus (0.151 vs 0.154) never collide in one directory.
func tauDirName(tau float64) string {
	return "tau-" + strconv.FormatFloat(tau, 'f', -1, 64)
}

// weightedGeometricMeanF0 combines per-reference F0 estimates for a
// blended target. Geometric (log-domain) because pitch perception and
// teacher routing are in semitones. Non-positive estimates (unvoiced
// reference) are skipped; 0 if none are usable.
func weightedGeometricMeanF0(f0s, weights []float64) (float64, error) {
	var sum, wsum float64
	for i, f0 := range f0s {
		w := 1.0
		if i < len(weights) {
			w = weights[i]
		}
		if math.IsNaN(w) || math.IsInf(w, 0) || w < 0 {
			return 0, fmt.Errorf("bad target weight %v", w)
		}
		if f0 <= 0 || w == 0 {
			continue
		}
		sum += w * math.Log(f0)
		wsum += w
	}
	if wsum == 0 {
		return 0, nil
	}
	return math.Exp(sum / wsum), nil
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
// and passed fraction only break near-ties. The weights are sized so the
// tie-breakers cannot overturn a real CER gap: 10 dB of clarity is worth
// 0.005 (half a CER point) and a full passed-fraction swing 0.001, so a
// run 1 CER point worse can never win on clarity+passes combined unless
// clarity differs by >18 dB. Documented here so leaderboard order is
// never magic.
func SweepScore(cer, clarity float64, passed, total int) float64 {
	passFrac := 0.0
	if total > 0 {
		passFrac = float64(passed) / float64(total)
	}
	return cer - 0.0005*clarity - 0.001*passFrac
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
	// Stamp the voice file into the cache name: replacing the .onnx at the
	// same path must not reuse the old voice's reference audio.
	wavPath := filepath.Join(cacheDir, "f0_"+key+"_"+shortHash(fileStamp(onnx))+".wav")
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

	// Target F0: from every reference WAV (weighted, for blends) and/or a
	// synthesized native ref for a Piper target. Clone combines wav and
	// Piper targets into one blended embedding, so routing must too —
	// never silently route on the first wav alone.
	if len(opts.TargetWavs) == 0 && opts.TargetPiper == "" {
		return nil, fmt.Errorf("sweep: provide -target-wav or -target-piper")
	}
	var f0s, f0Weights []float64
	for i, p := range opts.TargetWavs {
		w, err := ReadWAV(p)
		if err != nil {
			return nil, err
		}
		f0s = append(f0s, EstimateF0Median(w))
		weight := 1.0
		if i < len(opts.TargetWeights) {
			weight = opts.TargetWeights[i]
		}
		f0Weights = append(f0Weights, weight)
	}
	if opts.TargetPiper != "" {
		lang := opts.TargetLang
		if lang == "" {
			lang = detectPiperLangFromJSON(opts.TargetPiper)
		}
		f0, err := measureF0Synth(pool, cacheDir, "target_"+shortHash(opts.TargetPiper), opts.TargetPiper, lang)
		if err != nil {
			return nil, err
		}
		f0s = append(f0s, f0)
		f0Weights = append(f0Weights, 1.0)
	}
	targetF0, err := weightedGeometricMeanF0(f0s, f0Weights)
	if err != nil {
		return nil, err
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
		outDir := filepath.Join(opts.OutDir, tauDirName(tau))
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
			return results, fmt.Errorf("tau %g: %w", tau, err)
		}
		results = append(results, SweepResult{
			Teacher: teacher.Name, Tau: tau, OutDir: outDir,
			CER: sum.CER, PER: sum.PER, Clarity: sum.MeanClarity,
			Passed: sum.PassedLines, Total: sum.TotalLines,
		})
		fmt.Printf("  tau=%g CER=%.1f%% PER=%.1f%% clr=%+.2fdB passed=%d/%d\n",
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
		fmt.Fprintf(&b, "%d\t%s\t%g\t%.4f\t%.4f\t%.2f\t%d\t%d\t%.4f\t%s\n",
			i+1, r.Teacher, r.Tau, r.CER, r.PER, r.Clarity, r.Passed, r.Total, r.Score, r.OutDir)
	}
	if err := os.WriteFile(filepath.Join(opts.OutDir, "leaderboard.tsv"), []byte(b.String()), 0o644); err != nil {
		return ranked, err
	}
	if len(ranked) > 0 {
		fmt.Printf("sweep winner: teacher=%s tau=%g (CER=%.1f%% clr=%+.2fdB) -> scale up with eovoice clone -tau %g\n",
			ranked[0].Teacher, ranked[0].Tau, ranked[0].CER*100, ranked[0].Clarity, ranked[0].Tau)
	}
	return ranked, nil
}
