package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestCheckLicenseClean(t *testing.T) {
	if err := CheckLicenseClean("pl_PL-darkman-medium", "CC0 public domain"); err != nil {
		t.Fatalf("expected clean license, got %v", err)
	}
	for _, bad := range []string{"en_US-lessac-medium", "CC-BY-NC-4.0", "OmniVoice weights", "Emilia dataset"} {
		if err := CheckLicenseClean(bad, ""); err == nil {
			t.Fatalf("expected license guard to reject %q", bad)
		}
	}
}

func TestAdaptUkrainianDentalT(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "uk_UA-mykyta-high.onnx.json")
	dst := filepath.Join(dir, "eo-mykyta.onnx.json")

	input := map[string]any{
		"espeak": map[string]any{"voice": "uk"},
		"phoneme_id_map": map[string]any{
			"_":      []int{0},
			"e":      []int{18},
			"ɛ":      []int{61},
			"i":      []int{21},
			"r":      []int{30},
			"ɾ":      []int{88},
			"v":      []int{34},
			"β":      []int{51},
			"ɪ":      []int{74},
			"j":      []int{22},
			"ʊ":      []int{101},
			"u":      []int{33},
			"t":      []int{32},
			"s":      []int{31},
			"ʃ":      []int{96},
			"\u032a": []int{118},
		},
	}
	raw, _ := json.Marshal(input)
	if err := os.WriteFile(src, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	lang, inf, err := AdaptConfigFile(src, dst, AdaptOptions{LinkOnnx: false})
	if err != nil {
		t.Fatalf("AdaptConfigFile failed: %v", err)
	}
	if lang != "uk" {
		t.Fatalf("expected lang=uk, got %q", lang)
	}
	if inf.LengthScale != 1.10 {
		t.Fatalf("expected mykyta default length_scale=1.10, got %.2f", inf.LengthScale)
	}

	outRaw, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal(outRaw, &out); err != nil {
		t.Fatal(err)
	}
	pid := out["phoneme_id_map"].(map[string]any)

	// Verify t -> [32, 0, 118] (t + PAD + dental diacritic) while ts -> [32, 0, 31]
	wantT := []any{float64(32), float64(0), float64(118)}
	if !reflect.DeepEqual(pid["t"], wantT) {
		t.Fatalf("t mapping = %v, want %v", pid["t"], wantT)
	}
	wantTS := []any{float64(32), float64(0), float64(31)}
	if !reflect.DeepEqual(pid["ts"], wantTS) {
		t.Fatalf("ts mapping = %v, want %v", pid["ts"], wantTS)
	}
	wantE := []any{float64(61)}
	if !reflect.DeepEqual(pid["e"], wantE) {
		t.Fatalf("e mapping = %v, want %v", pid["e"], wantE)
	}
	// Verify vowel_clusters contains ["i","ʲ"], ["t","s"], ["t","ʃ"]
	vc := out["vowel_clusters"].([]any)
	if len(vc) != 3 {
		t.Fatalf("expected 3 vowel_clusters, got %v", vc)
	}
}
