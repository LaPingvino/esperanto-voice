package main

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func nativeSineWAV(sr int, freq, dur, amp float64) WAV {
	n := int(float64(sr) * dur)
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(amp * math.Sin(2*math.Pi*freq*float64(i)/float64(sr)))
	}
	return WAV{SampleRate: sr, Samples: s}
}

func nativeRMS(y []float32) float64 {
	var acc float64
	for _, s := range y {
		acc += float64(s) * float64(s)
	}
	if len(y) == 0 {
		return 0
	}
	return math.Sqrt(acc / float64(len(y)))
}

func TestResampleSinc(t *testing.T) {
	// 440 Hz at 44100 -> 22050: length halves, amplitude preserved.
	out := ResampleSinc(nativeSineWAV(44100, 440, 1, 0.5), 22050)
	if len(out.Samples) != 22050 {
		t.Fatalf("len %d want 22050", len(out.Samples))
	}
	if r := nativeRMS(out.Samples[1000:21000]); math.Abs(r-0.5/math.Sqrt2) > 0.01 {
		t.Fatalf("rms %.4f want ~%.4f", r, 0.5/math.Sqrt2)
	}
	// 15 kHz is above 22050 Nyquist: anti-alias filter must kill it
	// (linear resampling would alias it to 7050 Hz at full level).
	alias := ResampleSinc(nativeSineWAV(44100, 15000, 1, 0.5), 22050)
	if r := nativeRMS(alias.Samples[1000:21000]); r > 0.02 {
		t.Fatalf("alias rms %.4f, want < 0.02", r)
	}
	// Upsample 16000 -> 22050 keeps duration/amplitude.
	up := ResampleSinc(nativeSineWAV(16000, 440, 1, 0.5), 22050)
	if len(up.Samples) != 22050 {
		t.Fatalf("up len %d want 22050", len(up.Samples))
	}
	if r := nativeRMS(up.Samples[1000:21000]); math.Abs(r-0.5/math.Sqrt2) > 0.02 {
		t.Fatalf("up rms %.4f", r)
	}
	// Identity.
	same := nativeSineWAV(22050, 440, 0.1, 0.5)
	if got := ResampleSinc(same, 22050); len(got.Samples) != len(same.Samples) {
		t.Fatalf("identity len %d", len(got.Samples))
	}
}

func TestTrimSplitSilence(t *testing.T) {
	sr := 22050
	y := make([]float32, sr*3)
	for i := sr; i < sr*2; i++ { // 1s tone in the middle
		y[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/float64(sr)))
	}
	intervals := SplitSilence(y, 32)
	if len(intervals) != 1 {
		t.Fatalf("intervals %v want 1", intervals)
	}
	if intervals[0][0] > sr || intervals[0][1] < sr*2 {
		t.Fatalf("interval %v does not cover tone [%d,%d]", intervals[0], sr, sr*2)
	}
	trimmed := TrimSilence(y, sr, 38, 40)
	if len(trimmed) < sr || len(trimmed) > sr+sr/2 {
		t.Fatalf("trimmed len %d, want ~1s+pad/frame slack", len(trimmed))
	}
	// All silence: no intervals, trim passes through.
	silence := make([]float32, sr)
	if iv := SplitSilence(silence, 32); len(iv) != 0 {
		t.Fatalf("silence intervals %v", iv)
	}
	if got := TrimSilence(silence, sr, 38, 40); len(got) != sr {
		t.Fatalf("silence trim len %d", len(got))
	}
	// Short signal passes through (worker <50ms rule).
	short := make([]float32, 100)
	if got := TrimSilence(short, sr, 38, 40); len(got) != 100 {
		t.Fatalf("short trim len %d", len(got))
	}
}

func TestEmbeddingChunks(t *testing.T) {
	sr := 22050
	// 8 s continuous tone -> chunks of <=5s, >=0.6s, covering most.
	y := nativeSineWAV(sr, 440, 8, 0.5).Samples
	chunks := EmbeddingChunks(y, sr)
	if len(chunks) < 1 || len(chunks) > 3 {
		t.Fatalf("chunks %d", len(chunks))
	}
	total := 0
	for _, c := range chunks {
		if len(c) > sr*5 {
			t.Fatalf("chunk %d > 5s", len(c))
		}
		total += len(c)
	}
	if total < sr*6 {
		t.Fatalf("chunks cover %d samples, want most of 8s", total)
	}
	// Silence falls back to whole signal.
	if got := EmbeddingChunks(make([]float32, sr), sr); len(got) != 1 || len(got[0]) != sr {
		t.Fatalf("silence chunks %v", len(got))
	}
}

func TestSplitSentences(t *testing.T) {
	got := splitSentences("Saluton, kiel vi fartas? Bone! Dankon.")
	want := []string{"Saluton, kiel vi fartas?", "Bone!", "Dankon."}
	if len(got) != len(want) {
		t.Fatalf("got %q want %q", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %q want %q", got, want)
		}
	}
}

func TestEspeakCLIPhonemizePunctuation(t *testing.T) {
	if _, err := exec.LookPath("espeak-ng"); err != nil {
		t.Skip("espeak-ng not installed")
	}
	phones, err := EspeakCLIPhonemize("eo", "Saluton, kiel vi fartas?")
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(phones, "")
	// Bridge reference (piper_tts): saluton , kˌiʲel ... fartas ?
	for _, want := range []string{",", "?", "iʲ"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("phonemes %q missing %q", joined, want)
		}
	}
	if strings.Contains(joined, "\u200d") {
		t.Fatalf("phonemes %q still contain tie bar", joined)
	}
}

func TestSECacheRoundtrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "se.f32")
	se := make([]float32, OpenVoiceGin)
	for i := range se {
		se[i] = float32(i) / 100
	}
	if err := saveSECache(path, se); err != nil {
		t.Fatal(err)
	}
	got, err := loadSECache(path, false)
	if err != nil {
		t.Fatal(err)
	}
	for i := range se {
		if got[i] != se[i] {
			t.Fatalf("se[%d] %v want %v", i, got[i], se[i])
		}
	}
	if _, err := loadSECache(path, true); err == nil {
		t.Fatal("force load should miss")
	}
}

// Integration: native Piper synth through the vendored ORT wrapper.
// Skips unless a Piper voice + libonnxruntime are findable (env
// EOVOICE_TEST_PIPER overrides ~/.local/share/piper-voices/eo-gosia-medium.onnx).
func TestNativePiperSynth(t *testing.T) {
	voice := os.Getenv("EOVOICE_TEST_PIPER")
	if voice == "" {
		home, _ := os.UserHomeDir()
		voice = filepath.Join(home, ".local", "share", "piper-voices", "eo-gosia-medium.onnx")
	}
	if _, err := os.Stat(voice); err != nil {
		t.Skipf("no test piper voice at %s", voice)
	}
	engine, err := OpenNativeEngine("", 2)
	if err != nil {
		t.Skipf("onnxruntime unavailable: %v", err)
	}
	defer engine.Close()
	w, err := engine.SynthPiper(voice, "Saluton, kiel vi fartas?", nil)
	if err != nil {
		t.Fatal(err)
	}
	if w.SampleRate != 22050 || w.Duration() < 0.8 || w.Duration() > 4 {
		t.Fatalf("synth %d Hz %.2fs", w.SampleRate, w.Duration())
	}
	if r := nativeRMS(w.Samples); r < 0.02 {
		t.Fatalf("synth rms %.4f, looks silent", r)
	}
}

// Integration: native OpenVoice convert, only when the exported
// models are present (EOVOICE_OPENVOICE_ONNX / -openvoice-onnx dir
// copied from the training machine).
func TestNativeOpenVoiceConvert(t *testing.T) {
	dir := os.Getenv("EOVOICE_OPENVOICE_ONNX")
	if dir == "" {
		t.Skip("EOVOICE_OPENVOICE_ONNX not set (vc.onnx/ref_enc.onnx live on the training machine)")
	}
	if _, err := os.Stat(filepath.Join(dir, OpenVoiceVCFile)); err != nil {
		t.Skipf("no %s in %s", OpenVoiceVCFile, dir)
	}
	engine, err := OpenNativeEngine("", 2)
	if err != nil {
		t.Skipf("onnxruntime unavailable: %v", err)
	}
	defer engine.Close()
	src := nativeSineWAV(22050, 220, 2, 0.4)
	se := make([]float32, OpenVoiceGin)
	out, err := engine.Convert(dir, src, se, se, 0.3, 42)
	if err != nil {
		t.Fatal(err)
	}
	if out.SampleRate != 22050 || len(out.Samples) == 0 {
		t.Fatalf("convert out %d Hz %d samples", out.SampleRate, len(out.Samples))
	}
}
