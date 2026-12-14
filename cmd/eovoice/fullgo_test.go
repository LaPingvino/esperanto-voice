package main

import (
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"testing"
)

func TestFFTMatchesNaiveDFT(t *testing.T) {
	x := []complex128{1, 2, 3, 4, 0, -1, 0.5, 2}
	want := make([]complex128, len(x))
	for k := range x {
		for n := range x {
			ang := -2 * math.Pi * float64(k*n) / float64(len(x))
			want[k] += x[n] * complex(math.Cos(ang), math.Sin(ang))
		}
	}
	got := append([]complex128(nil), x...)
	if err := FFT(got); err != nil {
		t.Fatal(err)
	}
	for k := range want {
		if cmplx.Abs(got[k]-want[k]) > 1e-9 {
			t.Fatalf("bin %d: got %v want %v", k, got[k], want[k])
		}
	}
	if err := FFT(make([]complex128, 3)); err == nil {
		t.Fatal("non-power-of-two should error")
	}
}

func sineWAV(sr int, hz, secs float64) WAV {
	n := int(float64(sr) * secs)
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(0.5 * math.Sin(2*math.Pi*hz*float64(i)/float64(sr)))
	}
	return WAV{SampleRate: sr, Samples: s}
}

func TestSpectrogramAndLogMel(t *testing.T) {
	w := sineWAV(22050, 440, 0.5)
	spec, err := Spectrogram(w.Samples, 1024, 256, 1024)
	if err != nil {
		t.Fatal(err)
	}
	if len(spec) != 513 {
		t.Fatalf("bins=%d want 513", len(spec))
	}
	// Peak bin in a middle frame should sit at 440 Hz: bin = 440*1024/22050 ≈ 20.4
	mid := len(spec[0]) / 2
	peak, peakVal := 0, float32(0)
	for b := range spec {
		if spec[b][mid] > peakVal {
			peak, peakVal = b, spec[b][mid]
		}
	}
	if peak < 19 || peak > 22 {
		t.Fatalf("peak bin %d, want ~20", peak)
	}
	mel, err := LogMel(spec, 22050, 80, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(mel) != 80 || len(mel[0]) != len(spec[0]) {
		t.Fatalf("mel shape %dx%d", len(mel), len(mel[0]))
	}
}

func TestEstimateF0Median(t *testing.T) {
	for _, hz := range []float64{110, 220} {
		got := EstimateF0Median(sineWAV(22050, hz, 1.0))
		if math.Abs(got-hz)/hz > 0.03 {
			t.Fatalf("f0 %.1f want ~%.0f", got, hz)
		}
	}
	if got := EstimateF0Median(WAV{SampleRate: 22050, Samples: make([]float32, 22050)}); got != 0 {
		t.Fatalf("silence f0=%v want 0", got)
	}
}

// Ground truth from Python piper (eo-gosia config) 2026-12-14:
// phonemize("eo","Saluton, kiel vi fartas?", clusters) then phonemes_to_ids.
func TestPhonemeEncodingMatchesPiper(t *testing.T) {
	cfg := &PiperConfig{
		PhonemeIDMap: map[string][]int{
			"_": {0}, "^": {1}, "$": {2}, " ": {3}, ",": {8}, "?": {13},
			"a": {14}, "e": {61}, "f": {19}, "i": {21}, "k": {23}, "l": {24},
			"n": {26}, "o": {54}, "r": {30}, "s": {31}, "t": {32}, "u": {33},
			"v": {34}, "ˈ": {120}, "ˌ": {121}, "ʲ": {119}, "iʲ": {21},
		},
		VowelClusters: [][]string{{"i", "ʲ"}},
	}
	phones := SplitPhonemeString("salˈuton, kˌiʲel vi fˈartas?")
	merged, ids, missing := cfg.EncodePhonemes(phones)
	if len(missing) != 0 {
		t.Fatalf("missing %v", missing)
	}
	// iʲ merged, mapped to i id (21) as in the adapted eo config.
	want := []int{1, 0, 31, 0, 14, 0, 24, 0, 120, 0, 33, 0, 32, 0, 54, 0, 26, 0, 8, 0, 3, 0, 23, 0, 121, 0, 21, 0, 61, 0, 24, 0, 3, 0, 34, 0, 21, 0, 3, 0, 19, 0, 120, 0, 14, 0, 30, 0, 32, 0, 14, 0, 31, 0, 13, 0, 2}
	if len(ids) != len(want) {
		t.Fatalf("ids %v\nwant %v (merged %q)", ids, want, merged)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids[%d]=%d want %d\n%v", i, ids[i], want[i], ids)
		}
	}
	// Missing phonemes are reported, not fatal.
	_, _, missing = cfg.EncodePhonemes([]string{"a", "Ω", "Ω"})
	if len(missing) != 1 || missing[0] != "Ω" {
		t.Fatalf("missing=%v", missing)
	}
}

func TestSweepRoutingAndRanking(t *testing.T) {
	cands := []TeacherCandidate{
		{Name: "mc_speech", F0Hz: 115},
		{Name: "kasandra", F0Hz: 205},
		{Name: "darkman", F0Hz: 95},
	}
	if got := SelectTeacher(cands, 200); got.Name != "kasandra" {
		t.Fatalf("female target -> %s", got.Name)
	}
	if got := SelectTeacher(cands, 100); got.Name != "darkman" {
		t.Fatalf("low male target -> %s", got.Name)
	}
	if got := SelectTeacher(cands, 0); got.Name != "mc_speech" {
		t.Fatalf("unknown target keeps caller prior, got %s", got.Name)
	}
	ranked := RankSweep([]SweepResult{
		{Tau: 0.15, CER: 0.05, Clarity: 4, Passed: 16, Total: 16},
		{Tau: 0.25, CER: 0.04, Clarity: -1, Passed: 14, Total: 16},
		{Tau: 0.35, CER: 0.09, Clarity: 6, Passed: 16, Total: 16},
	})
	if ranked[0].Tau != 0.25 {
		t.Fatalf("CER should dominate clarity, winner tau=%v", ranked[0].Tau)
	}
	taus, err := ParseTaus("")
	if err != nil || len(taus) != 3 || taus[0] != 0.15 {
		t.Fatalf("default taus %v %v", taus, err)
	}
	if _, err := ParseTaus("2"); err == nil {
		t.Fatal("tau>1 should error")
	}
	tc, err := ParseTeachers("kasandra=/x/eo-kasandra.onnx,/y/eo-mc_speech.onnx")
	if err != nil || tc[0].Name != "kasandra" || tc[1].Name != "eo-mc_speech" {
		t.Fatalf("teachers %+v %v", tc, err)
	}
}

func TestDistillPrep(t *testing.T) {
	dir := t.TempDir()
	ds := filepath.Join(dir, "clone-out")
	if err := os.MkdirAll(filepath.Join(ds, "wavs"), 0o755); err != nil {
		t.Fatal(err)
	}
	meta := ""
	for i := 1; i <= 20; i++ {
		id := filepath.Base(filepath.Join(ds, "wavs")) // placeholder, replaced below
		_ = id
		name := string(rune('0'+i/10)) + string(rune('0'+i%10))
		meta += "00" + name + "|Frazo numero " + name + ".\n"
		if err := WriteWAV(filepath.Join(ds, "wavs", "00"+name+".wav"), sineWAV(22050, 150, 1.0)); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(ds, "metadata.csv"), []byte(meta), 0o644); err != nil {
		t.Fatal(err)
	}
	plan, err := RunDistill(DistillOptions{
		DatasetDir: ds, OutDir: filepath.Join(dir, "distill"), Name: "test-eo",
	})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Utterances != 20 || plan.TrainCount != 18 || plan.ValCount != 2 {
		t.Fatalf("plan %+v", plan)
	}
	if len(plan.Warnings) == 0 {
		t.Fatal("20s of audio should warn below min minutes")
	}
	for _, f := range []string{"train.txt", "val.txt", "distill-plan.json"} {
		if _, err := os.Stat(filepath.Join(dir, "distill", f)); err != nil {
			t.Fatal(err)
		}
	}
	// Missing wav must fail loudly.
	_ = os.Remove(filepath.Join(ds, "wavs", "0001.wav"))
	if _, err := LoadDistillDataset(ds); err == nil {
		t.Fatal("missing wav should error")
	}
}

func TestPiperONNXInputs(t *testing.T) {
	cfg := &PiperConfig{NumSpeakers: 1, Inference: InferenceParams{0.2, 1.08, 0.6}}
	in := cfg.ONNXInputs([]int{1, 0, 31, 2}, nil)
	if len(in.Input) != 4 || in.InputLengths[0] != 4 || in.SID != nil {
		t.Fatalf("inputs %+v", in)
	}
	if in.Scales[0] != 0.2 || in.Scales[2] != 0.6 {
		t.Fatalf("scales %v", in.Scales)
	}
	cfg.NumSpeakers = 4
	spk := 2
	if in = cfg.ONNXInputs([]int{1}, &spk); in.SID[0] != 2 {
		t.Fatalf("sid %v", in.SID)
	}
}
