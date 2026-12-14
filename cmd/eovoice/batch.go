package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// BatchJob describes one target voice in a declarative JSON batch manifest.
type BatchJob struct {
	Name           string    `json:"name"`
	Mode           string    `json:"mode"` // "clone" (default) or "adapt"
	License        string    `json:"license"`
	TeacherOnnx    string    `json:"teacher_onnx,omitempty"`
	TargetPiper    string    `json:"target_piper,omitempty"`
	TargetSpkID    *int      `json:"target_speaker_id,omitempty"`
	TargetLang     string    `json:"target_lang,omitempty"`
	TargetWavs     []string  `json:"target_wavs,omitempty"`
	TargetWeights  []float64 `json:"target_weights,omitempty"`
	Tau            float64   `json:"tau,omitempty"`
	SrcJSON        string    `json:"src_json,omitempty"` // for mode == "adapt"
	Lang           string    `json:"lang,omitempty"`
	ModelCard      string    `json:"model_card,omitempty"`
}

// BatchManifest defines an automated multi-voice conversion & scoring campaign.
type BatchManifest struct {
	OutDir         string     `json:"out_dir"`
	Corpus         string     `json:"corpus"`
	DefaultTeacher string     `json:"default_teacher"`
	DefaultTau     float64    `json:"default_tau"`
	MaxCER         float64    `json:"max_cer"`
	MinClarity     float64    `json:"min_clarity"`
	Limit          int        `json:"limit"`
	MenuSentence   int        `json:"menu_sentence"` // 1-based line index for auto menu WAV (default 1)
	Jobs           []BatchJob `json:"jobs"`
}

type LeaderboardRow struct {
	Name    string
	Mode    string
	License string
	CER     float64
	PER     float64
	Passed  int
	Total   int
	F0      float64
	DF0     float64
	Speed   float64
	Clarity float64
	RAlv    int
	REng    int
	MenuWav string
}

func RunBatch(pool *WorkerPool, manifestPath string, force bool) error {
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return err
	}
	var man BatchManifest
	if err := json.Unmarshal(raw, &man); err != nil {
		return fmt.Errorf("parse %s: %w", manifestPath, err)
	}
	if man.OutDir == "" {
		return fmt.Errorf("manifest missing out_dir")
	}
	if man.DefaultTau <= 0 {
		man.DefaultTau = 0.30
	}
	if man.MaxCER <= 0 {
		man.MaxCER = 0.10
	}
	if man.MenuSentence <= 0 {
		man.MenuSentence = 1
	}
	if err := os.MkdirAll(man.OutDir, 0o755); err != nil {
		return err
	}

	cases, err := readCorpusLines(man.Corpus, man.Limit)
	if err != nil {
		return err
	}

	var rows []LeaderboardRow
	cacheDir := filepath.Join(man.OutDir, ".cache")

	for _, job := range man.Jobs {
		mode := job.Mode
		if mode == "" {
			mode = "clone"
		}
		fmt.Printf("==> [%s] %s (%s)\n", mode, job.Name, job.License)

		switch mode {
		case "adapt":
			dstDir := filepath.Join(man.OutDir, "adapted")
			dstJSON := filepath.Join(dstDir, job.Name+".onnx.json")
			dstOnnx := filepath.Join(dstDir, job.Name+".onnx")
			_, _, err := AdaptConfigFile(job.SrcJSON, dstJSON, AdaptOptions{
				Lang:      job.Lang,
				LinkOnnx:  true,
				ModelCard: job.ModelCard,
			})
			if err != nil {
				return fmt.Errorf("adapt %s: %w", job.Name, err)
			}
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
					RAlv    int     `json:"r_alv"`
					REng    int     `json:"r_eng"`
				} `json:"metrics"`
			}
			if err := pool.Call(map[string]any{
				"op":         "score_voice",
				"piper":      dstOnnx,
				"speaker_id": job.TargetSpkID,
				"cases":      cases,
			}, &sresp); err != nil || !sresp.OK {
				return fmt.Errorf("score adapted %s: %v %s", job.Name, err, sresp.Error)
			}
			// Render menu line WAV
			menuWav := filepath.Join(dstDir, job.Name+"_menu.wav")
			menuIdx := man.MenuSentence - 1
			if menuIdx >= len(cases) {
				menuIdx = 0
			}
			var mresp struct {
				OK    bool   `json:"ok"`
				Error string `json:"error"`
			}
			_ = pool.Call(map[string]any{
				"op":         "synth_ref",
				"piper":      dstOnnx,
				"speaker_id": job.TargetSpkID,
				"text":       cases[menuIdx],
				"out":        menuWav,
			}, &mresp)
			m := sresp.Metrics
			rows = append(rows, LeaderboardRow{
				Name: job.Name, Mode: mode, License: job.License,
				CER: m.CER, PER: m.PER, Passed: m.Passed, Total: m.Total,
				F0: m.F0, DF0: m.DF0, Speed: m.Speed, Clarity: m.Clarity,
				RAlv: m.RAlv, REng: m.REng, MenuWav: menuWav,
			})

		case "clone":
			teacher := job.TeacherOnnx
			if teacher == "" {
				teacher = man.DefaultTeacher
			}
			tau := job.Tau
			if tau <= 0 {
				tau = man.DefaultTau
			}
			jobOut := filepath.Join(man.OutDir, job.Name)
			sum, err := RunClone(pool, CloneOptions{
				Name:            job.Name,
				License:         job.License,
				TeacherOnnx:     teacher,
				TargetWavs:      job.TargetWavs,
				TargetWeights:   job.TargetWeights,
				TargetPiperOnnx: job.TargetPiper,
				TargetPiperSpk:  job.TargetSpkID,
				TargetLang:      job.TargetLang,
				CorpusPath:      man.Corpus,
				OutDir:          jobOut,
				CacheDir:        cacheDir,
				Tau:             tau,
				MaxCER:          man.MaxCER,
				MinClarity:      man.MinClarity,
				Limit:           man.Limit,
				Force:           force,
			})
			if err != nil {
				return fmt.Errorf("clone %s: %w", job.Name, err)
			}
			menuWav := ""
			menuIdx := man.MenuSentence - 1
			if menuIdx >= 0 && menuIdx < len(sum.Utterances) {
				menuWav = sum.Utterances[menuIdx].Wav
			}
			rows = append(rows, LeaderboardRow{
				Name: sum.Name, Mode: mode, License: sum.License,
				CER: sum.CER, PER: sum.PER, Passed: sum.PassedLines, Total: sum.TotalLines,
				F0: sum.MeanF0, DF0: sum.MeanDF0, Speed: sum.MeanSpeed, Clarity: sum.MeanClarity,
				RAlv: sum.RAlv, REng: sum.REng, MenuWav: menuWav,
			})
		default:
			return fmt.Errorf("unknown job mode %q for %s", mode, job.Name)
		}
	}

	sort.Slice(rows, func(i, j int) bool { return rows[i].CER < rows[j].CER })

	var tsv strings.Builder
	tsv.WriteString("name\tmode\tlicense\tcer\tper\tpassed\ttotal\tf0\tdf0\tspeed\tclarity\tr_alv\tr_eng\n")
	fmt.Printf("\n%-24s %-6s %-10s %6s %6s %6s %6s %6s %6s %6s\n",
		"name", "mode", "license", "CER", "PER", "pass", "F0", "spd", "clr", "r")
	fmt.Println(strings.Repeat("-", 92))
	var menuWavs []string
	for _, r := range rows {
		fmt.Printf("%-24s %-6s %-10s %5.1f%% %5.1f%% %2d/%-3d %5.2f %5.2f %+6.2f %3d:%-2d\n",
			r.Name, r.Mode, r.License, r.CER*100, r.PER*100, r.Passed, r.Total,
			r.F0, r.Speed, r.Clarity, r.RAlv, r.REng)
		fmt.Fprintf(&tsv, "%s\t%s\t%s\t%.4f\t%.4f\t%d\t%d\t%.2f\t%.3f\t%.2f\t%.2f\t%d\t%d\n",
			r.Name, r.Mode, r.License, r.CER, r.PER, r.Passed, r.Total,
			r.F0, r.DF0, r.Speed, r.Clarity, r.RAlv, r.REng)
		if r.MenuWav != "" {
			if _, err := os.Stat(r.MenuWav); err == nil {
				menuWavs = append(menuWavs, r.MenuWav)
			}
		}
	}
	tsvPath := filepath.Join(man.OutDir, "leaderboard.tsv")
	if err := os.WriteFile(tsvPath, []byte(tsv.String()), 0o644); err != nil {
		return err
	}
	fmt.Printf("\nWrote leaderboard: %s\n", tsvPath)

	if len(menuWavs) > 0 {
		menuPath := filepath.Join(man.OutDir, "menu.wav")
		dur, err := StitchMenu(menuWavs, menuPath, 550.0, true)
		if err != nil {
			return err
		}
		fmt.Printf("Wrote ear-check menu: %s (%.1fs, %d voices)\n", menuPath, dur, len(menuWavs))
	}
	return nil
}
