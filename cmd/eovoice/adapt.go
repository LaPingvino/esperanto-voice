package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Preset describes how espeak-ng Esperanto IPA symbols map onto the active
// IPA symbol inventory of a source-language Piper voice.
type Preset struct {
	Aliases       map[string]string   // 1-to-1 IPA alias, e.g. "e" -> "ɛ"
	MultiAliases  map[string][]string // multi-symbol expansion separated by PAD (0), e.g. uk "t" -> ["t", "̪"]
	VowelClusters [][]string          // extra multi-char merges before phoneme_id_map lookup, e.g. ["t", "s"]
}

// InferenceParams holds Piper VITS sampling controls.
type InferenceParams struct {
	NoiseScale  float64 `json:"noise_scale"`
	LengthScale float64 `json:"length_scale"`
	NoiseW      float64 `json:"noise_w"`
}

// Active-IPA language presets derived from espeak-ng output audits.
var LangPresets = map[string]Preset{
	"pl": {
		Aliases: map[string]string{"e": "ɛ", "o": "ɔ", "ɾ": "r", "ɪ": "j", "ʊ": "w"},
	},
	"cs": {
		Aliases: map[string]string{"ɾ": "r", "ɪ": "j"},
	},
	"sl": {
		// Slovenian bare e/o only appear long (eː/oː); short e/o are ɛ/ɔ (6.0% -> 4.1% CER, 15/16).
		Aliases: map[string]string{"e": "ɛ", "o": "ɔ", "ɾ": "r", "v": "ʋ", "h": "x", "ɪ": "j", "ʊ": "u"},
	},
	"ro": {
		Aliases: map[string]string{},
	},
	"hu": {
		Aliases: map[string]string{"a": "ɑ", "e": "ɛ", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
	},
	"sk": {
		Aliases: map[string]string{"ɾ": "r", "ɪ": "j", "ʊ": "u"},
	},
	"de": {
		// German espeak emits tense o/i/u exclusively with ː (5.5% -> 3.9% CER, 15/16, 1.4% r+i).
		Aliases: map[string]string{"e": "ɛ", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
		MultiAliases: map[string][]string{
			"o": {"o", "ː"},
			"i": {"i", "ː"},
			"u": {"u", "ː"},
		},
	},
	"uk": {
		// Ukrainian espeak emits dental t̪ for every standalone t while keeping
		// bare t inside ts (ц) and tʃ (ч), and uses ɛ instead of bare e (tCER 7.6% -> 2.5%).
		Aliases: map[string]string{"e": "ɛ", "ɾ": "r", "v": "β", "ɪ": "j", "ʊ": "u"},
		MultiAliases: map[string][]string{
			"t":  {"t", "\u032a"},
			"ts": {"t", "s"},
			"tʃ": {"t", "ʃ"},
		},
		VowelClusters: [][]string{{"t", "s"}, {"t", "ʃ"}},
	},
	"ca": {
		// Catalan uses β for v and ɛ/ɔ for open mid vowels (12/16 -> 15/16, 4.7% CER).
		Aliases: map[string]string{"e": "ɛ", "o": "ɔ", "v": "β", "ɾ": "r", "ɪ": "j", "ʊ": "w"},
	},
	"es": {
		Aliases: map[string]string{"v": "β", "ɪ": "j", "ʊ": "w"},
	},
	"nl": {
		// Flemish/Dutch espeak emits a/o exclusively as aː/oː (18.8% -> 10.7% PER, 11/16 -> 15/16).
		Aliases: map[string]string{"e": "ɛ", "ɾ": "r", "x": "ɣ", "ɪ": "j", "ʊ": "u"},
		MultiAliases: map[string][]string{
			"a": {"a", "ː"},
			"o": {"o", "ː"},
		},
	},
	"bg": {
		Aliases: map[string]string{"h": "x", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
	},
	"it": {
		Aliases: map[string]string{"ɪ": "j", "ʊ": "w"},
	},
	"pt": {
		Aliases: map[string]string{"r": "ɾ", "ɪ": "j", "ʊ": "w"},
	},
}

// Per-voice tuned inference optima from our 108-config & European sweeps.
var VoiceDefaults = map[string]InferenceParams{
	"gosia":     {NoiseScale: 0.20, LengthScale: 1.08, NoiseW: 0.60},
	"darkman":   {NoiseScale: 0.20, LengthScale: 1.16, NoiseW: 0.80},
	"mc_speech": {NoiseScale: 0.35, LengthScale: 1.18, NoiseW: 0.80},
	"jirka":     {NoiseScale: 0.35, LengthScale: 1.02, NoiseW: 0.80},
	"kasandra":  {NoiseScale: 0.25, LengthScale: 1.22, NoiseW: 0.80},
	"artur":     {NoiseScale: 0.30, LengthScale: 1.10, NoiseW: 0.80},
	"thorsten":  {NoiseScale: 0.30, LengthScale: 1.12, NoiseW: 0.80},
	"mykyta":    {NoiseScale: 0.30, LengthScale: 1.10, NoiseW: 0.80},
	"tetiana":   {NoiseScale: 0.30, LengthScale: 1.12, NoiseW: 0.80},
	"nathalie":  {NoiseScale: 0.30, LengthScale: 1.12, NoiseW: 0.80},
	"upc_ona":   {NoiseScale: 0.30, LengthScale: 1.12, NoiseW: 0.80},
}

var FallbackInference = InferenceParams{NoiseScale: 0.35, LengthScale: 1.12, NoiseW: 0.80}

// ForbiddenLicenseMarkers enforces the project's strict license-purity rule:
// reject non-commercial or lessac-derived inputs unless explicitly audited.
var ForbiddenLicenseMarkers = []string{
	"cc-by-nc", "cc by-nc", "non-commercial", "noncommercial",
	"lessac", "emilia", "omnivoice",
}

// CheckLicenseClean rejects known non-free / NC / lessac markers in a model
// name, license label, or MODEL_CARD text.
func CheckLicenseClean(label string, modelCardText string) error {
	hay := strings.ToLower(label + "\n" + modelCardText)
	for _, bad := range ForbiddenLicenseMarkers {
		if strings.Contains(hay, bad) {
			return fmt.Errorf("license guard rejected %q: matched forbidden marker %q", label, bad)
		}
	}
	return nil
}

// DetectLang infers the preset language key from the Piper config or filename.
func DetectLang(cfg map[string]any, path string) string {
	if esp, ok := cfg["espeak"].(map[string]any); ok {
		if v, ok := esp["voice"].(string); ok {
			for k := range LangPresets {
				if strings.HasPrefix(strings.ToLower(v), k) {
					return k
				}
			}
		}
	}
	base := strings.ToLower(filepath.Base(path))
	for k := range LangPresets {
		if strings.HasPrefix(base, k+"_") {
			return k
		}
	}
	return ""
}

// DetectVoiceDefaults returns tuned inference params for known voices.
func DetectVoiceDefaults(path string) InferenceParams {
	base := strings.ToLower(filepath.Base(path))
	// Deterministic order by key name
	keys := make([]string, 0, len(VoiceDefaults))
	for k := range VoiceDefaults {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if strings.Contains(base, k) {
			return VoiceDefaults[k]
		}
	}
	return FallbackInference
}

// AdaptOptions controls zero-training Esperanto config adaptation.
type AdaptOptions struct {
	Lang        string
	NoiseScale  *float64
	LengthScale *float64
	NoiseW      *float64
	LinkOnnx    bool
	ModelCard   string // optional MODEL_CARD path for license checking
}

// AdaptConfigFile converts a source-language Piper .onnx.json into an Esperanto
// .onnx.json using pure Go (zero training, zero weight changes).
func AdaptConfigFile(srcJSON, dstJSON string, opts AdaptOptions) (string, InferenceParams, error) {
	cardText := ""
	if opts.ModelCard != "" {
		if raw, err := os.ReadFile(opts.ModelCard); err == nil {
			cardText = string(raw)
		}
	}
	if err := CheckLicenseClean(filepath.Base(srcJSON), cardText); err != nil {
		return "", InferenceParams{}, err
	}

	raw, err := os.ReadFile(srcJSON)
	if err != nil {
		return "", InferenceParams{}, err
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return "", InferenceParams{}, fmt.Errorf("parse %s: %w", srcJSON, err)
	}

	lang := opts.Lang
	if lang == "" {
		lang = DetectLang(cfg, srcJSON)
	}
	preset, ok := LangPresets[lang]
	if !ok {
		return "", InferenceParams{}, fmt.Errorf("no language preset for %q (%s); pass -lang", lang, srcJSON)
	}

	// Switch espeak voice to Esperanto.
	esp, _ := cfg["espeak"].(map[string]any)
	if esp == nil {
		esp = map[string]any{}
		cfg["espeak"] = esp
	}
	esp["voice"] = "eo"

	pidRaw, ok := cfg["phoneme_id_map"].(map[string]any)
	if !ok {
		return "", InferenceParams{}, fmt.Errorf("%s missing phoneme_id_map", srcJSON)
	}

	// Snapshot original IDs so chained aliases/expansions never clobber sources.
	orig := make(map[string][]int, len(pidRaw))
	for k, v := range pidRaw {
		arr, ok := v.([]any)
		if !ok {
			continue
		}
		ids := make([]int, 0, len(arr))
		for _, elem := range arr {
			if f, ok := elem.(float64); ok {
				ids = append(ids, int(f))
			}
		}
		orig[k] = ids
	}

	toAny := func(ids []int) []any {
		out := make([]any, len(ids))
		for i, id := range ids {
			out[i] = id
		}
		return out
	}

	for eoSym, srcSym := range preset.Aliases {
		if ids, ok := orig[srcSym]; ok {
			pidRaw[eoSym] = toAny(ids)
		}
	}

	padID := 0
	if p, ok := orig["_"]; ok && len(p) > 0 {
		padID = p[0]
	}
	for eoSym, seq := range preset.MultiAliases {
		expanded := make([]int, 0, len(seq)*2)
		allFound := true
		for i, sym := range seq {
			ids, ok := orig[sym]
			if !ok {
				allFound = false
				break
			}
			if i > 0 {
				expanded = append(expanded, padID)
			}
			expanded = append(expanded, ids...)
		}
		if allFound && len(expanded) > 0 {
			pidRaw[eoSym] = toAny(expanded)
		}
	}

	// Drop espeak's inserted palatal glide after i (kiel, hodiaŭ, tiu), and
	// register any preset-specific clusters (e.g. Ukrainian ts, tʃ).
	clusters := make([][]string, 0, 1+len(preset.VowelClusters))
	if _, hasI := orig["i"]; hasI {
		pidRaw["iʲ"] = pidRaw["i"]
		clusters = append(clusters, []string{"i", "ʲ"})
	}
	clusters = append(clusters, preset.VowelClusters...)
	cfg["vowel_clusters"] = clusters

	inf := DetectVoiceDefaults(srcJSON)
	if opts.NoiseScale != nil {
		inf.NoiseScale = *opts.NoiseScale
	}
	if opts.LengthScale != nil {
		inf.LengthScale = *opts.LengthScale
	}
	if opts.NoiseW != nil {
		inf.NoiseW = *opts.NoiseW
	}
	cfg["inference"] = map[string]any{
		"noise_scale":  inf.NoiseScale,
		"length_scale": inf.LengthScale,
		"noise_w":      inf.NoiseW,
	}

	if err := os.MkdirAll(filepath.Dir(dstJSON), 0o755); err != nil {
		return "", InferenceParams{}, err
	}
	outBytes, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return "", InferenceParams{}, err
	}
	outBytes = append(outBytes, '\n')
	if err := os.WriteFile(dstJSON, outBytes, 0o644); err != nil {
		return "", InferenceParams{}, err
	}

	if opts.LinkOnnx && strings.HasSuffix(srcJSON, ".onnx.json") && strings.HasSuffix(dstJSON, ".onnx.json") {
		srcOnnx := strings.TrimSuffix(srcJSON, ".json")
		dstOnnx := strings.TrimSuffix(dstJSON, ".json")
		absSrc, err := filepath.Abs(srcOnnx)
		if err == nil {
			if _, statErr := os.Stat(absSrc); statErr == nil {
				_ = os.Remove(dstOnnx)
				if linkErr := os.Symlink(absSrc, dstOnnx); linkErr != nil {
					return lang, inf, fmt.Errorf("symlink %s -> %s: %w", dstOnnx, absSrc, linkErr)
				}
			}
		}
	}

	return lang, inf, nil
}
