package main

import (
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"strings"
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
	// -exec with the default (no-trainer) template must not claim it ran.
	plan, err = RunDistill(DistillOptions{
		DatasetDir: ds, OutDir: filepath.Join(dir, "distill-exec"), Name: "test-eo", Exec: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Executed {
		t.Fatal("default template must not mark the plan executed")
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

// --- Audit 8b87243 regression tests ---

func TestParseTausRejectsNaNAndDupes(t *testing.T) {
	for _, spec := range []string{"nan", "NaN", "inf", "0.25,0.25", "0.15,,0.25", "-0.1"} {
		if _, err := ParseTaus(spec); err == nil {
			t.Fatalf("ParseTaus(%q) should error", spec)
		}
	}
	if tauDirName(0.151) == tauDirName(0.154) {
		t.Fatal("nearby taus must not share a directory")
	}
}

func TestSweepScoreCERDominates(t *testing.T) {
	// Audit counterexample: worse CER must not win on passes/clarity.
	ranked := RankSweep([]SweepResult{
		{Tau: 0.15, CER: 0.049, Clarity: 6, Passed: 16, Total: 16},
		{Tau: 0.25, CER: 0.040, Clarity: -6, Passed: 0, Total: 16},
	})
	if ranked[0].Tau != 0.25 {
		t.Fatalf("CER 4.0%% should beat 4.9%% despite clarity/passes, got tau=%v", ranked[0].Tau)
	}
}

func TestWeightedGeometricMeanF0(t *testing.T) {
	got, err := weightedGeometricMeanF0([]float64{100, 200}, []float64{1, 1})
	if err != nil || math.Abs(got-math.Sqrt(20000)) > 0.01 {
		t.Fatalf("blend f0=%v err=%v", got, err)
	}
	got, _ = weightedGeometricMeanF0([]float64{0, 200}, []float64{3, 1})
	if math.Abs(got-200) > 0.01 {
		t.Fatalf("unvoiced ref skipped, got %v", got)
	}
	if _, err := weightedGeometricMeanF0([]float64{100}, []float64{math.NaN()}); err == nil {
		t.Fatal("NaN weight should error")
	}
}

func TestCloneIdentityResumeGate(t *testing.T) {
	dir := t.TempDir()
	lines := []string{"Saluton.", "Kiel vi fartas?"}
	opts := CloneOptions{TeacherOnnx: "/x/eo-gosia.onnx", TargetWavs: []string{"/y/ref.wav"}, Tau: 0.25}
	id := computeCloneIdentity(opts, lines)
	if resumeAllowed(dir, id) {
		t.Fatal("no identity file: resume must not be allowed")
	}
	raw := []byte(`{"fingerprint":"` + id.Fingerprint + `"}`)
	if err := os.WriteFile(filepath.Join(dir, "clone-identity.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if !resumeAllowed(dir, id) {
		t.Fatal("matching identity should allow resume")
	}
	opts.Tau = 0.35
	if resumeAllowed(dir, computeCloneIdentity(opts, lines)) {
		t.Fatal("different tau must not resume stale audio")
	}
	opts.Tau = 0.25
	opts.TeacherOnnx = "/x/eo-darkman.onnx"
	if resumeAllowed(dir, computeCloneIdentity(opts, lines)) {
		t.Fatal("different teacher must not resume stale audio")
	}
}

func TestDistillRejectsDupEscapeAndManifestLicense(t *testing.T) {
	mk := func(t *testing.T, meta, manifest string) string {
		dir := t.TempDir()
		if err := os.MkdirAll(filepath.Join(dir, "wavs"), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, id := range []string{"0001", "0002"} {
			if err := WriteWAV(filepath.Join(dir, "wavs", id+".wav"), sineWAV(22050, 150, 1.0)); err != nil {
				t.Fatal(err)
			}
		}
		if err := os.WriteFile(filepath.Join(dir, "metadata.csv"), []byte(meta), 0o644); err != nil {
			t.Fatal(err)
		}
		if manifest != "" {
			if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return dir
	}
	if _, err := LoadDistillDataset(mk(t, "0001|A.\n0001|B.\n", "")); err == nil {
		t.Fatal("duplicate id should error")
	}
	if _, err := LoadDistillDataset(mk(t, "../../x|A.\n0002|B.\n", "")); err == nil {
		t.Fatal("path-escape id should error")
	}
	// Renamed lessac-derived dataset: manifest must still trip the guard.
	ds := mk(t, "0001|A.\n0002|B.\n", `{"name":"renamed-eo","license":"CC0","teacher":"eo-gosia.onnx","target":"en_US-lessac-medium.onnx"}`)
	if _, err := RunDistill(DistillOptions{DatasetDir: ds, OutDir: filepath.Join(t.TempDir(), "o"), Name: "renamed-eo"}); err == nil {
		t.Fatal("manifest lessac target should be rejected")
	}
	// One utterance: no val split possible, must error not succeed empty.
	one := mk(t, "0001|A.\n", "")
	if _, err := RunDistill(DistillOptions{DatasetDir: one, OutDir: filepath.Join(t.TempDir(), "o"), Name: "one-eo"}); err == nil {
		t.Fatal("single utterance should error (empty val)")
	}
	// Plan on disk lists itself; exec placeholders are shell-quoted.
	ds2 := mk(t, "0001|A.\n0002|B.\n", "")
	out := filepath.Join(t.TempDir(), "o")
	plan, err := RunDistill(DistillOptions{DatasetDir: ds2, OutDir: out, Name: "a'b; rm -rf /"})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(filepath.Join(out, "distill-plan.json"))
	if !strings.Contains(string(raw), "distill-plan.json") {
		t.Fatal("on-disk plan should list itself in files")
	}
	if strings.Contains(plan.RenderedCmd, "a'b; rm") {
		t.Fatalf("name not shell-quoted: %s", plan.RenderedCmd)
	}
}

func TestF0StrongSecondHarmonic(t *testing.T) {
	sr := 22050
	s := make([]float32, sr)
	for i := range s {
		tsec := float64(i) / float64(sr)
		// Fundamental 110 Hz with 2nd harmonic 20 dB (10x) above it.
		s[i] = float32(0.05*math.Sin(2*math.Pi*110*tsec) + 0.5*math.Sin(2*math.Pi*220*tsec))
	}
	got := EstimateF0Median(WAV{SampleRate: sr, Samples: s})
	if math.Abs(got-110)/110 > 0.03 {
		t.Fatalf("f0=%.1f want ~110 (not octave-up 220)", got)
	}
}

func TestSpectrogramExactAndTooShort(t *testing.T) {
	// Constant signal, periodic Hann: bin0 = sum(hann) = n/2, bin1 = n/4.
	y := make([]float32, 64)
	for i := range y {
		y[i] = 1
	}
	spec, err := Spectrogram(y, 8, 4, 8)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(spec[0][0])-4) > 1e-3 || math.Abs(float64(spec[1][0])-2) > 1e-3 {
		t.Fatalf("exact bins: bin0=%v bin1=%v want 4/2", spec[0][0], spec[1][0])
	}
	if _, err := Spectrogram(make([]float32, 100), 1024, 256, 1024); err == nil {
		t.Fatal("too-short signal should error, not fabricate a frame")
	}
	if _, err := reflectPad(make([]float32, 10), 10); err == nil {
		t.Fatal("pad >= len should error")
	}
}

func TestPhonemeNFDAndConfigDefaults(t *testing.T) {
	cfg := &PiperConfig{PhonemeIDMap: map[string][]int{
		"_": {0}, "^": {1}, "$": {2}, "a": {14}, "\u0303": {99},
	}}
	_, ids, missing := cfg.EncodePhonemes([]string{"ã"}) // U+00E3 precomposed
	if len(missing) != 0 {
		t.Fatalf("precomposed ã missing %v", missing)
	}
	want := []int{1, 0, 14, 0, 99, 0, 2}
	if len(ids) != len(want) {
		t.Fatalf("ids %v want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids %v want %v", ids, want)
		}
	}
	// Empty PAD slice and missing inference in a config file.
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.onnx.json")
	_ = os.WriteFile(bad, []byte(`{"phoneme_id_map":{"_":[],"^":[1],"$":[2]}}`), 0o644)
	if _, err := LoadPiperConfig(bad); err == nil {
		t.Fatal("empty PAD ids should error")
	}
	good := filepath.Join(dir, "good.onnx.json")
	_ = os.WriteFile(good, []byte(`{"phoneme_id_map":{"_":[0],"^":[1],"$":[2],"a":[14]}}`), 0o644)
	loaded, err := LoadPiperConfig(good)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Inference != (InferenceParams{0.667, 1.0, 0.8}) {
		t.Fatalf("inference defaults %+v", loaded.Inference)
	}
	if in := (&PiperConfig{}).ONNXInputs([]int{1}, nil); in.Scales[1] != 1.0 {
		t.Fatalf("zero-config scales %v", in.Scales)
	}
}
