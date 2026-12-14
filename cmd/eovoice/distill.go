package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// Roadmap 4: eovoice distill — turn a scorecard-gated clone dataset
// (metadata.csv + wavs/) into a validated, split, training-ready package
// plus an explicit command plan for Piper/PAS-VITS fine-tuning. Dataset
// prep and validation are pure Go and always run; executing the training
// command is opt-in (-exec) because the exact trainer invocation depends
// on the local Piper/PAS-VITS checkout. The default template is a
// placeholder that must be reviewed, never silently run.

type DistillOptions struct {
	DatasetDir string // clone output: metadata.csv + wavs/ (+ manifest.json)
	OutDir     string
	Name       string
	ValEvery   int     // every Nth utterance (sorted by id) goes to validation
	MinMinutes float64 // warn below this much gated audio
	TrainCmd   string  // shell template with {dataset} {out} {name} placeholders
	Exec       bool    // actually run TrainCmd after prep
}

type DistillUtterance struct {
	ID         string  `json:"id"`
	Text       string  `json:"text"`
	Wav        string  `json:"wav"`
	Duration   float64 `json:"duration_sec"`
	SampleRate int     `json:"sample_rate"`
	Split      string  `json:"split"` // train | val
}

type DistillPlan struct {
	Name          string             `json:"name"`
	DatasetDir    string             `json:"dataset_dir"`
	OutDir        string             `json:"out_dir"`
	Utterances    int                `json:"utterances"`
	TrainCount    int                `json:"train_count"`
	ValCount      int                `json:"val_count"`
	TotalMinutes  float64            `json:"total_minutes"`
	SampleRates   []int              `json:"sample_rates"`
	Warnings      []string           `json:"warnings,omitempty"`
	TrainCmd      string             `json:"train_cmd_template"`
	RenderedCmd   string             `json:"train_cmd_rendered"`
	Executed      bool               `json:"executed"`
	Files         []string           `json:"files"`
	UtteranceList []DistillUtterance `json:"utterance_list,omitempty"`
}

const defaultTrainCmdTemplate = "# REVIEW ME: point at your Piper/PAS-VITS trainer, e.g.\n" +
	"# python -m piper_train --dataset-dir {dataset} --output-dir {out} --voice-name {name}\n" +
	"echo 'distill: no trainer configured; dataset prepared in {out}'"

// LoadDistillDataset reads metadata.csv (id|text) and validates every wav.
func LoadDistillDataset(dir string) ([]DistillUtterance, error) {
	f, err := os.Open(filepath.Join(dir, "metadata.csv"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var utts []DistillUtterance
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		id, text, found := strings.Cut(line, "|")
		if !found || strings.TrimSpace(text) == "" {
			return nil, fmt.Errorf("metadata.csv: bad line %q (want id|text)", line)
		}
		id = strings.TrimSpace(id)
		wavPath := filepath.Join(dir, "wavs", id+".wav")
		w, err := ReadWAV(wavPath)
		if err != nil {
			return nil, fmt.Errorf("utterance %s: %w", id, err)
		}
		if w.Duration() < 0.2 {
			return nil, fmt.Errorf("utterance %s: wav too short (%.2fs)", id, w.Duration())
		}
		utts = append(utts, DistillUtterance{
			ID: id, Text: strings.TrimSpace(text), Wav: wavPath,
			Duration: w.Duration(), SampleRate: w.SampleRate,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(utts) == 0 {
		return nil, fmt.Errorf("%s: no utterances in metadata.csv (all gated out?)", dir)
	}
	sort.Slice(utts, func(i, j int) bool { return utts[i].ID < utts[j].ID })
	return utts, nil
}

// SplitDistill assigns deterministic train/val splits (every Nth sorted id
// to val; guarantees at least one val utterance when len>=2).
func SplitDistill(utts []DistillUtterance, valEvery int) {
	if valEvery <= 0 {
		valEvery = 10
	}
	for i := range utts {
		if (i+1)%valEvery == 0 {
			utts[i].Split = "val"
		} else {
			utts[i].Split = "train"
		}
	}
	if len(utts) >= 2 {
		hasVal := false
		for _, u := range utts {
			if u.Split == "val" {
				hasVal = true
			}
		}
		if !hasVal {
			utts[len(utts)-1].Split = "val"
		}
	}
}

func renderTrainCmd(tmpl string, opts DistillOptions) string {
	r := strings.NewReplacer(
		"{dataset}", opts.DatasetDir,
		"{out}", opts.OutDir,
		"{name}", opts.Name,
	)
	return r.Replace(tmpl)
}

// RunDistill validates + splits the dataset, writes filelists and
// distill-plan.json, and optionally executes the rendered training command.
func RunDistill(opts DistillOptions) (DistillPlan, error) {
	if opts.Name == "" {
		opts.Name = filepath.Base(filepath.Clean(opts.DatasetDir))
	}
	if opts.TrainCmd == "" {
		opts.TrainCmd = defaultTrainCmdTemplate
	}
	if opts.MinMinutes <= 0 {
		opts.MinMinutes = 30
	}
	utts, err := LoadDistillDataset(opts.DatasetDir)
	if err != nil {
		return DistillPlan{}, err
	}
	SplitDistill(utts, opts.ValEvery)

	plan := DistillPlan{
		Name: opts.Name, DatasetDir: opts.DatasetDir, OutDir: opts.OutDir,
		Utterances: len(utts), TrainCmd: opts.TrainCmd,
		RenderedCmd: renderTrainCmd(opts.TrainCmd, opts),
	}
	srSet := map[int]bool{}
	var totalSec float64
	for _, u := range utts {
		totalSec += u.Duration
		srSet[u.SampleRate] = true
		if u.Split == "val" {
			plan.ValCount++
		} else {
			plan.TrainCount++
		}
	}
	plan.TotalMinutes = totalSec / 60
	for sr := range srSet {
		plan.SampleRates = append(plan.SampleRates, sr)
	}
	sort.Ints(plan.SampleRates)
	if len(plan.SampleRates) > 1 {
		plan.Warnings = append(plan.Warnings, fmt.Sprintf("mixed sample rates %v; resample before training", plan.SampleRates))
	}
	if plan.TotalMinutes < opts.MinMinutes {
		plan.Warnings = append(plan.Warnings, fmt.Sprintf("only %.1f min gated audio (< %.0f min); clone a larger corpus first", plan.TotalMinutes, opts.MinMinutes))
	}
	if plan.TrainCount == 0 {
		return plan, fmt.Errorf("distill: no training utterances after split")
	}
	// License guard on the voice name, same as clone/batch.
	if err := CheckLicenseClean(opts.Name, ""); err != nil {
		return plan, err
	}

	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return plan, err
	}
	writeList := func(name, split string) error {
		var b strings.Builder
		for _, u := range utts {
			if u.Split == split {
				abs, _ := filepath.Abs(u.Wav)
				fmt.Fprintf(&b, "%s|%s\n", abs, u.Text)
			}
		}
		p := filepath.Join(opts.OutDir, name)
		plan.Files = append(plan.Files, p)
		return os.WriteFile(p, []byte(b.String()), 0o644)
	}
	if err := writeList("train.txt", "train"); err != nil {
		return plan, err
	}
	if err := writeList("val.txt", "val"); err != nil {
		return plan, err
	}
	plan.UtteranceList = utts
	raw, _ := json.MarshalIndent(plan, "", "  ")
	planPath := filepath.Join(opts.OutDir, "distill-plan.json")
	if err := os.WriteFile(planPath, append(raw, '\n'), 0o644); err != nil {
		return plan, err
	}
	plan.Files = append(plan.Files, planPath)

	fmt.Printf("distill %s: %d utts (%d train / %d val), %.1f min, sr=%v\n",
		plan.Name, plan.Utterances, plan.TrainCount, plan.ValCount, plan.TotalMinutes, plan.SampleRates)
	for _, w := range plan.Warnings {
		fmt.Printf("  warning: %s\n", w)
	}
	fmt.Printf("  plan: %s\n  train cmd:\n%s\n", planPath, indentLines(plan.RenderedCmd, "    "))

	if opts.Exec {
		cmd := exec.Command("sh", "-c", plan.RenderedCmd)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			return plan, fmt.Errorf("train command failed: %w", err)
		}
		plan.Executed = true
		raw, _ = json.MarshalIndent(plan, "", "  ")
		_ = os.WriteFile(planPath, append(raw, '\n'), 0o644)
	}
	return plan, nil
}

func indentLines(s, prefix string) string {
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = prefix + lines[i]
	}
	return strings.Join(lines, "\n")
}
