package main

import (
	"math"
	"os"
	"strings"
	"testing"
)

func TestEspeakBridgeMatchesCLI(t *testing.T) {
	if !EspeakBridgeAvailable() {
		t.Skip("libespeak-ng not available")
	}
	for _, text := range []string{
		"Saluton, kiel vi fartas?",
		"Ĉu vi ŝatas ĝardenojn kun freŝaj floroj?",
		"Esperanto estas internacia lingvo.",
		"Hodiaŭ mi lernis dudek novajn vortojn.",
		"La ĥoro kantis ĵaŭde vespere en la preĝejo.",
	} {
		bridge, err := Phonemize("eo", text)
		if err != nil {
			t.Fatalf("bridge %q: %v", text, err)
		}
		cli, err := EspeakCLIPhonemize("eo", text)
		if err != nil {
			t.Skipf("espeak-ng CLI unavailable: %v", err)
		}
		if strings.Join(bridge, "") != strings.Join(cli, "") {
			t.Errorf("%q bridge %q != cli %q", text, strings.Join(bridge, ""), strings.Join(cli, ""))
		}
	}
}

func TestNormAndPhoneNorm(t *testing.T) {
	if got := NormText("Ĉu vi ŜATAS ĝardenojn? 123"); got != "ĉu vi ŝatas ĝardenojn" {
		t.Errorf("NormText = %q", got)
	}
	if got := NormText("c\u0302u"); got != "ĉu" {
		t.Errorf("NormText combining = %q", got)
	}
	if got := PhoneNorm("sˈaluton, kˌiʲel"); got != "salutonkiel" {
		t.Errorf("PhoneNorm = %q", got)
	}
	if d := EditDistance("esperanto", "esperanta"); d != 1 {
		t.Errorf("EditDistance = %d", d)
	}
}

func TestDecodeCTCBlankAndConf(t *testing.T) {
	// vocab: 0=ŭ 1=a 2=| 3=[PAD](blank). Frames: a a blank | ŭ ŭ
	vocab := 4
	ids := []int{1, 1, 3, 2, 0, 0}
	logits := make([]float32, len(ids)*vocab)
	for f, id := range ids {
		for i := range vocab {
			logits[f*vocab+i] = -10
		}
		logits[f*vocab+id] = 10
	}
	id2tok := map[int]string{0: "ŭ", 1: "a", 2: "|", 3: "[PAD]"}
	res := decodeCTC(logits, len(ids), vocab, 3, id2tok)
	if res.Text != "a ŭ" {
		t.Errorf("decode = %q, want %q", res.Text, "a ŭ")
	}
	if res.Conf < 0.99 {
		t.Errorf("conf = %f", res.Conf)
	}
}

func TestAcousticsToneAndNoise(t *testing.T) {
	sr := 22050
	// Harmonic tone stack with slow pitch glide: high clarity, F0 swing.
	var tone []float32
	for i := 0; i < sr*3; i++ {
		f := 120 + 40*math.Sin(2*math.Pi*float64(i)/float64(sr)/3)
		ph := 2 * math.Pi * f * float64(i) / float64(sr)
		tone = append(tone, float32(0.5*math.Sin(ph)+0.25*math.Sin(2*ph)+0.12*math.Sin(3*ph)))
	}
	_, _, _, clrTone := Acoustics(tone, sr, 12)
	// White noise: low clarity.
	noise := make([]float32, sr*3)
	seed := uint32(12345)
	for i := range noise {
		seed = seed*1664525 + 1013904223
		noise[i] = float32(int32(seed>>9))/float32(1<<23)*0.5 - 0.25
	}
	_, _, _, clrNoise := Acoustics(noise, sr, 12)
	if clrTone < clrNoise+3 {
		t.Errorf("clarity tone %.2f dB vs noise %.2f dB, want tone >> noise", clrTone, clrNoise)
	}
	// YIN on a steady 150 Hz tone.
	steady := make([]float32, sr)
	for i := range steady {
		steady[i] = float32(0.5 * math.Sin(2*math.Pi*150*float64(i)/float64(sr)))
	}
	f0 := yinF0(steady, sr, 1024, sr/100, 65, 420)
	mid := f0[len(f0)/2]
	if math.Abs(mid-150) > 5 {
		t.Errorf("yin mid = %.1f Hz, want ~150", mid)
	}
}

func TestSyllableIntervalsNPVI(t *testing.T) {
	id2tok := map[int]string{0: "<pad>", 1: "a", 2: "t", 3: "e"}
	// vowel centers at frames ~2, 12, 22 -> 200ms intervals, nPVI ~0
	ids := make([]int, 30)
	ids[2], ids[12], ids[22] = 1, 3, 1
	for i := range ids {
		if ids[i] == 0 {
			ids[i] = 2
		}
	}
	ivs := syllableIntervals(ids, id2tok)
	if len(ivs) != 2 || math.Abs(ivs[0]-200) > 1 {
		t.Errorf("intervals = %v", ivs)
	}
	if npvi := npviFromIntervals([]float64{100, 200, 100, 200}); npvi < 60 {
		t.Errorf("npvi alternating = %.1f", npvi)
	}
}

// TestNativeScorecardE2E runs when model dirs are provided:
// EOVOICE_ASR_DIR + EOVOICE_PHONEME_DIR (+ optional
// EOVOICE_TEST_WAV / EOVOICE_TEST_TEXT, else synth eo-gosia if present).
func TestNativeScorecardE2E(t *testing.T) {
	eoDir, phDir := os.Getenv("EOVOICE_ASR_DIR"), os.Getenv("EOVOICE_PHONEME_DIR")
	if eoDir == "" || phDir == "" {
		t.Skip("EOVOICE_ASR_DIR/EOVOICE_PHONEME_DIR not set")
	}
	engine, err := OpenNativeEngine("", 4)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	sc, err := OpenScorecard(engine, eoDir, phDir)
	if err != nil {
		t.Fatal(err)
	}
	defer sc.Close()
	text := os.Getenv("EOVOICE_TEST_TEXT")
	var w WAV
	if wavPath := os.Getenv("EOVOICE_TEST_WAV"); wavPath != "" {
		w, err = ReadWAV(wavPath)
		if err != nil {
			t.Fatal(err)
		}
		if text == "" {
			text = "Esperanto estas internacia lingvo."
		}
	} else {
		voice := os.Getenv("EOVOICE_TEST_VOICE")
		if voice == "" {
			t.Skip("no EOVOICE_TEST_WAV or EOVOICE_TEST_VOICE")
		}
		text = "Esperanto estas internacia lingvo."
		w, err = engine.SynthPiper(voice, text, nil)
		if err != nil {
			t.Fatal(err)
		}
	}
	m, err := sc.ScoreLine(w, text)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("CER=%.1f%% PER=%.1f%% conf=%.3f F0=%.2fst clr=%+.2fdB r=%d:%d hyp=%q",
		m.CER*100, m.PER*100, m.Conf, m.F0, m.Clarity, m.RAlv, m.REng, m.Hyp)
	if m.CER > 0.35 {
		t.Errorf("CER %.1f%% implausibly high for clean synth", m.CER*100)
	}
}
