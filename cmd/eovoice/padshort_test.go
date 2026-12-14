package main

import (
	"math"
	"testing"
)

func TestIsIsolatedSingleWord(t *testing.T) {
	wantTrue := []string{"A.", "Bo.", "Ĉo.", "ĥo", "Jes!", "Du.", "Unu."}
	for _, s := range wantTrue {
		if inner, ok := IsIsolatedSingleWord(s, 8); !ok || inner == "" {
			t.Fatalf("expected isolated single word for %q, got ok=%v inner=%q", s, ok, inner)
		}
	}
	wantFalse := []string{
		"", "   ", "A, avo.", "Bo. Birdo.", "Mi ripetas.", "Mi povas!",
		"A avo.", "elefantido", "ĝis la revido",
	}
	for _, s := range wantFalse {
		if inner, ok := IsIsolatedSingleWord(s, 8); ok {
			t.Fatalf("expected non-isolated for %q, got ok=true inner=%q", s, inner)
		}
	}
}

func TestTrimSpeechPreservesQuietFinalS(t *testing.T) {
	sr := 22050
	// Build: 300ms silence + 300ms loud 440Hz vowel (0.8) + 30ms dip +
	// 120ms quiet -28 dB 6kHz sibilant (/s/) + 500ms silence.
	total := int(1.25 * float64(sr))
	y := make([]float32, total)
	vStart := int(0.30 * float64(sr))
	vEnd := int(0.60 * float64(sr))
	for i := vStart; i < vEnd; i++ {
		y[i] = float32(0.8 * math.Sin(2*math.Pi*440*float64(i)/float64(sr)))
	}
	sStart := int(0.63 * float64(sr))
	sEnd := int(0.75 * float64(sr))
	sAmp := 0.8 * math.Pow(10, -28.0/20.0) // -28 dB relative to vowel peak
	for i := sStart; i < sEnd; i++ {
		y[i] = float32(sAmp * math.Sin(2*math.Pi*6000*float64(i)/float64(sr)))
	}

	// Naive 25 dB trim chops the -28 dB /s/; TrimSpeech(42, 80) must keep it
	// while still cutting the 300ms leading & 500ms trailing dead silence.
	trimmed := TrimSpeech(y, sr, 42, 80)
	// Expected active region [0.30s .. 0.75s] = 0.45s + 2*0.08s pad ≈ 0.61s (with frame slack).
	dur := float64(len(trimmed)) / float64(sr)
	if dur < 0.55 || dur > 0.85 {
		t.Fatalf("TrimSpeech dur=%.3fs, want ~0.61s (preserving -28dB final /s/)", dur)
	}
	// Verify high-frequency 6 kHz sibilant energy is actually inside the tail of trimmed.
	tail := trimmed[int(0.35*float64(sr)):]
	var maxPre float64
	for i := 1; i < len(tail); i++ {
		d := math.Abs(float64(tail[i] - 0.95*tail[i-1]))
		if d > maxPre {
			maxPre = d
		}
	}
	if maxPre < sAmp {
		t.Fatalf("final /s/ energy lost in TrimSpeech tail: maxPre=%.5f < sAmp=%.5f", maxPre, sAmp)
	}
}

func TestSliceCarrierValleys(t *testing.T) {
	sr := 22050
	// Build a 2.4s carrier:
	// [0.10..0.70] "La vorto estas"
	// [0.70..0.95] left comma valley (250ms silence)
	// [0.95..1.25] target word + [1.25..1.35] quiet -26dB /s/
	// [1.35..1.60] right comma valley (250ms silence)
	// [1.60..2.30] "kaj tio sufiĉas"
	y := make([]float32, int(2.40*float64(sr)))
	fillTone := func(t0, t1, freq, amp float64) {
		for i := int(t0 * float64(sr)); i < int(t1*float64(sr)); i++ {
			y[i] = float32(amp * math.Sin(2*math.Pi*freq*float64(i)/float64(sr)))
		}
	}
	fillTone(0.10, 0.70, 300, 0.7)
	fillTone(0.95, 1.25, 440, 0.7)
	fillTone(1.25, 1.35, 6000, 0.7*math.Pow(10, -26.0/20.0))
	fillTone(1.60, 2.30, 320, 0.7)

	seg, ok := sliceCarrierMiddle(y, sr)
	if !ok {
		t.Fatal("expected sliceCarrierMiddle to succeed")
	}
	dur := float64(len(seg)) / float64(sr)
	// Target word + /s/ is 0.40s + 2*25ms pad ≈ 0.45s
	if dur < 0.38 || dur > 0.56 {
		t.Fatalf("sliced duration=%.3fs, want ~0.45s (including quiet -26dB /s/)", dur)
	}
}
