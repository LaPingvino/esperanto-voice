package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// Go Piper front-end (roadmap 2): config loading, vowel-cluster merging and
// phoneme->id encoding are byte-exact ports of piper's phonemize_espeak /
// phoneme_ids logic. The neural leg is a single ONNX session (input ids +
// scales -> audio) run by the vendored ORT wrapper (ort.go, piper_native.go);
// the `phonemes` subcommand exposes this front-end for verification.
//
// Phonemization itself: Piper uses libespeak-ng via its espeakbridge.
// EspeakCLIPhonemize approximates it with the espeak-ng CLI plus
// punctuation/ʲ/tie-bar post-processing; EncodePhonemes on
// bridge-produced phonemes is exact.

// PiperConfig is the subset of a Piper .onnx.json the Go runner needs.
type PiperConfig struct {
	SampleRate     int              `json:"-"`
	EspeakVoice    string           `json:"-"`
	NumSpeakers    int              `json:"num_speakers"`
	Inference      InferenceParams  `json:"inference"`
	PhonemeIDMap   map[string][]int `json:"phoneme_id_map"`
	VowelClusters  [][]string       `json:"vowel_clusters"`
	SpeakerIDMap   map[string]int   `json:"speaker_id_map"`
	DefaultSpeaker *int             `json:"default_speaker_id"`
	raw            map[string]any
}

func LoadPiperConfig(path string) (*PiperConfig, error) {
	// Accept either the .onnx or its .onnx.json.
	if !strings.HasSuffix(path, ".json") {
		path += ".json"
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg PiperConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if err := json.Unmarshal(raw, &cfg.raw); err != nil {
		return nil, err
	}
	if audio, ok := cfg.raw["audio"].(map[string]any); ok {
		if sr, ok := audio["sample_rate"].(float64); ok {
			cfg.SampleRate = int(sr)
		}
	}
	if esp, ok := cfg.raw["espeak"].(map[string]any); ok {
		cfg.EspeakVoice, _ = esp["voice"].(string)
	}
	if len(cfg.PhonemeIDMap) == 0 {
		return nil, fmt.Errorf("%s: missing phoneme_id_map", path)
	}
	for _, sym := range []string{"_", "^", "$"} {
		if len(cfg.PhonemeIDMap[sym]) == 0 {
			return nil, fmt.Errorf("%s: phoneme_id_map missing/empty %q (PAD/BOS/EOS)", path, sym)
		}
	}
	// Fill absent inference fields with Piper defaults (noise 0.667,
	// length 1.0, noise_w 0.8) instead of silently using zero scales.
	// Explicitly present fields (including noise_scale 0) are kept.
	infRaw, _ := cfg.raw["inference"].(map[string]any)
	if _, ok := infRaw["noise_scale"]; !ok {
		cfg.Inference.NoiseScale = 0.667
	}
	if _, ok := infRaw["length_scale"]; !ok {
		cfg.Inference.LengthScale = 1.0
	}
	if _, ok := infRaw["noise_w"]; !ok {
		cfg.Inference.NoiseW = 0.8
	}
	if cfg.Inference.LengthScale <= 0 || cfg.Inference.NoiseScale < 0 || cfg.Inference.NoiseW < 0 {
		return nil, fmt.Errorf("%s: bad inference scales %+v", path, cfg.Inference)
	}
	return &cfg, nil
}

// nfdDecompose maps precomposed Latin letters to base + combining mark
// (Unicode NFD), covering Latin-1 and Latin Extended-A letters that can
// reach the phoneme encoder. Piper phoneme maps are NFD; without this a
// precomposed "ã" (U+00E3) is reported missing where Piper encodes
// "a" + U+0303. Zero-dep Go has no unicode/norm, hence the table.
var nfdDecompose = map[rune][]string{}

func init() {
	// Combining marks: grave 0300 acute 0301 circumflex 0302 tilde 0303
	// macron 0304 breve 0306 dot 0307 diaeresis 0308 ring 030A double
	// acute 030B caron 030C cedilla 0327 ogonek 0328.
	groups := []struct {
		mark  string
		pairs string // precomposed,base,... as runes
	}{
		{"\u0300", "ÀAÈEÌIÒOÙUàaèeìiòoùu"},
		{"\u0301", "ÁAÉEÍIÓOÚUÝYáaéeíióoúuýyĆCćcĹLĺlŃNńnŔRŕrŚSśsŹZźz"},
		{"\u0302", "ÂAÊEÎIÔOÛUâaêeîiôoûuĈCĉcĜGĝgĤHĥhĴJĵjŜSŝsŶYŷy"},
		{"\u0303", "ÃAÑNÕOãañnõoĨIĩiŨUũu"},
		{"\u0308", "ÄAËEÏIÖOÜUŸYäaëeïiöoüuÿy"},
		{"\u030a", "ÅAåaŮUůu"},
		{"\u0327", "ÇCçcĢGģgĶKķkĻLļlŅNņnŖRŗrŞSşsŢTţt"},
		{"\u0304", "ĀAāaĒEēeĪIīiŌOōoŪUūu"},
		{"\u0306", "ĂAăaĔEĕeĞGğgĬIĭiŎOŏoŬUŭu"},
		{"\u0328", "ĄAąaĘEęeĮIįiŲUųu"},
		{"\u0307", "ĊCċcĖEėeĠGġgİIŻZżz"},
		{"\u030c", "ČCčcĎDďdĚEěeĽLľlŇNňnŘRřrŠSšsŤTťtŽZžz"},
		{"\u030b", "ŐOőoŰUűu"},
	}
	for _, g := range groups {
		r := []rune(g.pairs)
		for i := 0; i+1 < len(r); i += 2 {
			nfdDecompose[r[i]] = []string{string(r[i+1]), g.mark}
		}
	}
}

// normalizeNFD expands precomposed phonemes that are absent from the map
// into base + combining mark. Phonemes present as-is (including merged
// clusters) are left untouched.
func (c *PiperConfig) normalizeNFD(phones []string) []string {
	out := make([]string, 0, len(phones))
	for _, p := range phones {
		if _, ok := c.PhonemeIDMap[p]; ok {
			out = append(out, p)
			continue
		}
		r := []rune(p)
		if len(r) == 1 {
			if dec, ok := nfdDecompose[r[0]]; ok {
				out = append(out, dec...)
				continue
			}
		}
		out = append(out, p)
	}
	return out
}

// MergeClusters is piper's _merge_known_vowel_clusters: greedy longest
// match of adjacent phonemes against the config's vowel_clusters.
func MergeClusters(phones []string, clusters [][]string) []string {
	if len(clusters) == 0 {
		return append([]string(nil), phones...)
	}
	set := make(map[string]bool, len(clusters))
	maxLen := 0
	for _, c := range clusters {
		set[strings.Join(c, "\x00")] = true
		if len(c) > maxLen {
			maxLen = len(c)
		}
	}
	out := make([]string, 0, len(phones))
	for i := 0; i < len(phones); {
		matched := 0
		for n := min(maxLen, len(phones)-i); n > 1; n-- {
			if set[strings.Join(phones[i:i+n], "\x00")] {
				matched = n
				break
			}
		}
		if matched > 0 {
			out = append(out, strings.Join(phones[i:i+matched], ""))
			i += matched
		} else {
			out = append(out, phones[i])
			i++
		}
	}
	return out
}

// PhonemesToIDs is piper's phonemes_to_ids: BOS PAD (id PAD)* EOS.
// Phonemes absent from the map are skipped and reported in missing
// (deduplicated, first-seen order) instead of only logged.
func (c *PiperConfig) PhonemesToIDs(phones []string) (ids []int, missing []string) {
	phones = c.normalizeNFD(phones)
	seen := map[string]bool{}
	ids = append(ids, c.PhonemeIDMap["^"]...)
	ids = append(ids, c.PhonemeIDMap["_"]...)
	for _, p := range phones {
		pid, ok := c.PhonemeIDMap[p]
		if !ok {
			if !seen[p] {
				seen[p] = true
				missing = append(missing, p)
			}
			continue
		}
		ids = append(ids, pid...)
		ids = append(ids, c.PhonemeIDMap["_"]...)
	}
	ids = append(ids, c.PhonemeIDMap["$"]...)
	return ids, missing
}

// EncodePhonemes merges clusters then encodes: the full exact front-end
// given bridge phonemes (one codepoint per element, NFD).
func (c *PiperConfig) EncodePhonemes(phones []string) (merged []string, ids []int, missing []string) {
	merged = MergeClusters(c.normalizeNFD(phones), c.VowelClusters)
	ids, missing = c.PhonemesToIDs(merged)
	return merged, ids, missing
}

// SplitPhonemeString splits an IPA string into one-codepoint phonemes,
// preserving spaces (word boundaries are phoneme " " in Piper maps).
func SplitPhonemeString(s string) []string {
	out := make([]string, 0, len(s))
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

// Phonemize phonemizes via the libespeak-ng bridge
// (espeak_bridge_cgo.go — the same library Piper's espeakbridge
// wraps), falling back to the espeak-ng CLI when the library is
// unavailable (CGO_ENABLED=0, no libespeak-ng installed). Both paths
// share the bridge-style post-processing in phonemizeWith, verified
// against piper_tts EspeakPhonemizer for eo 2026-12-14:
//   - espeak drops clause punctuation: the text is split at ,.!?;:
//     and the punctuation phoneme (plus a following space,
//     bridge-style) is reinserted between clauses.
//   - CLI --ipa=3 emits tie bars (t‍ʃ with U+200D): stripped, the
//     bridge (and libespeak IPA mode) has t ʃ as two codepoints.
//   - espeak drops ʲ: reinserted after i before a vowel
//     (kiel -> k i ʲ e l), which MergeClusters then folds into the
//     iʲ cluster where present.
//
// Remaining known gap: r vs ɾ (same id in eo configs). Word boundaries
// become " " phonemes; stress marks split as own phonemes.
func Phonemize(voice, text string) ([]string, error) {
	if EspeakBridgeAvailable() {
		return phonemizeWith(voice, text, espeakBridgeClause)
	}
	return EspeakCLIPhonemize(voice, text)
}

// EspeakCLIPhonemize phonemizes via the espeak-ng CLI subprocess.
func EspeakCLIPhonemize(voice, text string) ([]string, error) {
	return phonemizeWith(voice, text, func(voice, clause string) (string, error) {
		cmd := exec.Command("espeak-ng", "-v", voice, "--ipa=3", "-q", "--", clause)
		out, err := cmd.Output()
		if err != nil {
			return "", fmt.Errorf("espeak-ng: %w", err)
		}
		return strings.Join(strings.Fields(string(out)), " "), nil
	})
}

func phonemizeWith(voice, text string, clauseIPA func(voice, clause string) (string, error)) ([]string, error) {
	if voice == "" {
		voice = "eo"
	}
	// Split into clause/punctuation segments, keeping punctuation.
	type segment struct {
		text  string
		punct string
	}
	var segs []segment
	start := 0
	runes := []rune(text)
	for i, r := range runes {
		if strings.ContainsRune(",.!?;:", r) {
			segs = append(segs, segment{string(runes[start:i]), string(r)})
			start = i + 1
		}
	}
	if start < len(runes) {
		segs = append(segs, segment{string(runes[start:]), ""})
	}
	var phones []string
	for si, seg := range segs {
		clause := strings.TrimSpace(seg.text)
		if clause != "" {
			ipa, err := clauseIPA(voice, clause)
			if err != nil {
				return nil, err
			}
			joined := strings.ReplaceAll(strings.Join(strings.Fields(ipa), " "), "\u200d", "")
			if len(phones) > 0 && phones[len(phones)-1] != " " {
				phones = append(phones, " ")
			}
			phones = append(phones, SplitPhonemeString(joined)...)
		}
		if seg.punct != "" {
			phones = append(phones, seg.punct)
			// Bridge style: space after clause punctuation except at end.
			if si < len(segs)-1 {
				phones = append(phones, " ")
			}
		}
	}
	// Reinsert ʲ after i before a vowel (bridge phonemization).
	vowels := map[string]bool{"a": true, "e": true, "i": true, "o": true, "u": true,
		"ɑ": true, "ɛ": true, "ɪ": true, "ɔ": true, "ʊ": true, "ə": true, "y": true, "ø": true}
	out := make([]string, 0, len(phones)+4)
	for i, p := range phones {
		out = append(out, p)
		if p == "i" && i+1 < len(phones) && vowels[phones[i+1]] {
			out = append(out, "ʲ")
		}
	}
	return out, nil
}

// PiperONNXInputs is the exact tensor set a Piper VITS .onnx session takes
// (piper_tts voice.py): input int64[1,T], input_lengths int64[1],
// scales float32[3] = {noise_scale, length_scale, noise_w}, and sid
// int64[1] only for multi-speaker voices. A future onnxruntime_go runner
// feeds these verbatim; output is float audio at config sample rate.
type PiperONNXInputs struct {
	Input        []int64
	InputLengths []int64
	Scales       []float32
	SID          []int64 // nil for single-speaker
}

func (c *PiperConfig) ONNXInputs(ids []int, speakerID *int) PiperONNXInputs {
	inf := c.Inference
	if inf == (InferenceParams{}) {
		inf = InferenceParams{NoiseScale: 0.667, LengthScale: 1.0, NoiseW: 0.8}
	} else if inf.LengthScale <= 0 {
		inf.LengthScale = 1.0
	}
	in := PiperONNXInputs{
		InputLengths: []int64{int64(len(ids))},
		Scales: []float32{
			float32(inf.NoiseScale),
			float32(inf.LengthScale),
			float32(inf.NoiseW),
		},
	}
	in.Input = make([]int64, len(ids))
	for i, id := range ids {
		in.Input[i] = int64(id)
	}
	if c.NumSpeakers > 1 {
		sid := 0
		if c.DefaultSpeaker != nil {
			sid = *c.DefaultSpeaker
		}
		if speakerID != nil {
			sid = *speakerID
		}
		in.SID = []int64{int64(sid)}
	}
	return in
}
