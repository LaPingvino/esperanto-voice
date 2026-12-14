package main

import (
	"math"
	"testing"
)

func TestParseNoteName(t *testing.T) {
	for in, want := range map[string]int{"C4": 60, "A4": 69, "G3": 55, "F#4": 66, "Bb3": 58, "62": 62} {
		got, err := parseNoteName(in)
		if err != nil || got != want {
			t.Errorf("parseNoteName(%q) = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "H4", "G", "999"} {
		if _, err := parseNoteName(bad); err == nil {
			t.Errorf("parseNoteName(%q) should fail", bad)
		}
	}
	if math.Abs(midiHz(69)-440) > 1e-9 {
		t.Errorf("midiHz(69) != 440")
	}
}

func TestParseSingScore(t *testing.T) {
	sc, err := ParseSingScore("# demo\n@chord G3 maj 4\nEn D4 0.75\nla D4 0.25\n- - 1\nmon 62 1\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(sc.Notes) != 4 || len(sc.Chords) != 1 || sc.TotalBeats() != 3 {
		t.Fatalf("notes=%d chords=%d beats=%v", len(sc.Notes), len(sc.Chords), sc.TotalBeats())
	}
	if sc.Notes[2].Text != "" {
		t.Errorf("rest not parsed: %+v", sc.Notes[2])
	}
	if _, err := ParseSingScore("En D4\n"); err == nil {
		t.Error("short line should fail")
	}
	if _, err := ParseSingScore("@chord G3 dim 4\nEn D4 1\n"); err == nil {
		t.Error("bad chord quality should fail")
	}
}

func TestLaEsperoScore(t *testing.T) {
	sc := LaEsperoScore()
	if len(sc.Notes) != 40 {
		t.Fatalf("notes = %d, want 40 syllables", len(sc.Notes))
	}
	// Pickup (1) + 8 bars x 4 = 33 beats.
	if sc.TotalBeats() != 33 {
		t.Fatalf("beats = %v, want 33", sc.TotalBeats())
	}
	lo, hi := 127, 0
	for _, n := range sc.Notes {
		lo = min(lo, n.MIDI)
		hi = max(hi, n.MIDI)
		if n.Text == "" || n.Beats <= 0 {
			t.Fatalf("bad note %+v", n)
		}
	}
	if lo != 59 || hi != 74 { // B3..D5
		t.Fatalf("range %d..%d, want 59..74", lo, hi)
	}
	if sc.Notes[0].Text != "En" || sc.Notes[len(sc.Notes)-1].Text != "ko" {
		t.Fatalf("first/last syllable wrong")
	}
}

func sineSamples(sr int, hz, sec float64) []float32 {
	n := int(float64(sr) * sec)
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.7 * math.Sin(2*math.Pi*hz*float64(i)/float64(sr)))
	}
	return out
}

func TestPitchShiftResample(t *testing.T) {
	sr := 22050
	src := WAV{SampleRate: sr, Samples: sineSamples(sr, 220, 1.0)}
	up := pitchShiftResample(src, 1.5) // 220 -> 330 Hz, 0.67 s
	if got := EstimateF0Median(up); math.Abs(got-330) > 12 {
		t.Errorf("shifted F0 = %.1f, want ~330", got)
	}
	if math.Abs(up.Duration()-2.0/3.0) > 0.03 {
		t.Errorf("shifted duration = %.3f, want ~0.667", up.Duration())
	}
}

func TestWSOLAStretch(t *testing.T) {
	sr := 22050
	src := sineSamples(sr, 220, 0.5)
	for _, target := range []float64{0.25, 1.0, 1.6} {
		out := wsolaStretch(src, sr, int(target*float64(sr)))
		if len(out) != int(target*float64(sr)) {
			t.Fatalf("stretch to %.2fs: len %d", target, len(out))
		}
		if got := EstimateF0Median(WAV{SampleRate: sr, Samples: out}); math.Abs(got-220) > 10 {
			t.Errorf("stretch to %.2fs: F0 %.1f, want ~220 (pitch preserved)", target, got)
		}
		var peak float32
		for _, s := range out {
			peak = max(peak, float32(math.Abs(float64(s))))
		}
		if peak < 0.3 || peak > 1.0 {
			t.Errorf("stretch to %.2fs: peak %.2f", target, peak)
		}
	}
}

func TestVibratoAndEnvelope(t *testing.T) {
	sr := 22050
	src := sineSamples(sr, 330, 1.0)
	out := applyVibrato(append([]float32(nil), src...), sr, 35, 5.4, 0.18, 0)
	if len(out) != len(src) {
		t.Fatal("vibrato changed length")
	}
	if got := EstimateF0Median(WAV{SampleRate: sr, Samples: out}); math.Abs(got-330) > 15 {
		t.Errorf("vibrato median F0 = %.1f, want ~330", got)
	}
	env := noteEnvelope(src, sr)
	if math.Abs(float64(env[0])) > 0.01 || math.Abs(float64(env[len(env)-1])) > 0.05 {
		t.Errorf("envelope endpoints not faded: %v %v", env[0], env[len(env)-1])
	}
}

func TestRenderBacking(t *testing.T) {
	sc := LaEsperoScore()
	sr := 22050
	total := int(sc.TotalBeats() * 60 / 92 * float64(sr))
	out := renderBacking(sc, sr, 60.0/92, -5, total)
	if len(out) != total {
		t.Fatal("backing length")
	}
	var peak float32
	for _, s := range out {
		peak = max(peak, float32(math.Abs(float64(s))))
	}
	if peak < 0.1 || peak > 1.2 {
		t.Errorf("backing peak %.2f", peak)
	}
}

func TestStretchSung(t *testing.T) {
	sr := 22050
	src := sineSamples(sr, 220, 0.4)
	for _, target := range []float64{0.2, 0.65, 1.3} {
		out := stretchSung(src, sr, int(target*float64(sr)))
		if len(out) != int(target*float64(sr)) {
			t.Fatalf("stretchSung %.2fs len %d", target, len(out))
		}
		if got := EstimateF0Median(WAV{SampleRate: sr, Samples: out}); math.Abs(got-220) > 12 {
			t.Errorf("stretchSung %.2fs F0 %.1f", target, got)
		}
	}
}
