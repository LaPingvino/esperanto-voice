package main

import (
	"math"
	"path/filepath"
	"testing"
)

func TestWAVRoundTripAndStitch(t *testing.T) {
	dir := t.TempDir()
	sr := 22050
	n := sr / 2 // 0.5s
	samples := make([]float32, n)
	for i := 0; i < n; i++ {
		samples[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/float64(sr)))
	}
	p1 := filepath.Join(dir, "a.wav")
	p2 := filepath.Join(dir, "b.wav")
	if err := WriteWAV(p1, WAV{SampleRate: sr, Samples: samples}); err != nil {
		t.Fatal(err)
	}
	if err := WriteWAV(p2, WAV{SampleRate: sr, Samples: samples}); err != nil {
		t.Fatal(err)
	}

	got, err := ReadWAV(p1)
	if err != nil {
		t.Fatal(err)
	}
	if got.SampleRate != sr || len(got.Samples) != n {
		t.Fatalf("unexpected wav: sr=%d len=%d", got.SampleRate, len(got.Samples))
	}
	if math.Abs(float64(got.Samples[100]-samples[100])) > 1e-3 {
		t.Fatalf("sample mismatch: got %f want %f", got.Samples[100], samples[100])
	}

	menu := filepath.Join(dir, "menu.wav")
	dur, err := StitchMenu([]string{p1, p2}, menu, 400, true)
	if err != nil {
		t.Fatal(err)
	}
	if dur < 1.5 || dur > 2.2 {
		t.Fatalf("unexpected menu duration %.2fs", dur)
	}
}

func TestParseWeightedWavs(t *testing.T) {
	wavs, weights, err := parseWeightedWavs("/tmp/a.wav:0.6,/tmp/b.wav:0.4")
	if err != nil {
		t.Fatal(err)
	}
	if len(wavs) != 2 || wavs[0] != "/tmp/a.wav" || wavs[1] != "/tmp/b.wav" {
		t.Fatalf("unexpected wavs: %v", wavs)
	}
	if math.Abs(weights[0]-0.6) > 1e-6 || math.Abs(weights[1]-0.4) > 1e-6 {
		t.Fatalf("unexpected weights: %v", weights)
	}
}
