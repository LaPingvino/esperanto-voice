package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

// NativeRefText provides ~15-25s of phonetically rich native text for extracting
// clean target speaker embeddings from any Piper voice (including poor Esperanto fits).
var NativeRefText = map[string]string{
	"eo": "La riĉa sinjorino kuras krize laŭ la rivero kaj ridas. Hodiaŭ la homoj havas horloĝon hejme kaj helpas la hundon. Ĉiu civitano scias pri la ĝusta decido de la ĉefurbo. Kiel vi fartas hodiaŭ? Tiu ĉi libro estas tre bona.",
	"el": "Καλημέρα σας, πώς είστε σήμερα; Ο καιρός είναι πολύ όμορφος και ο ήλιος λάμπει πάνω από τη θάλασσα. Το βιβλίο αυτό είναι εξαιρετικά ενδιαφέρον και μας διδάσκει πολλά νέα πράγματα κάθε μέρα.",
	"ru": "Добрый день, как ваши дела сегодня? Погода прекрасная, солнце светит ярко над рекой и парком. Эта книга очень интересная и рассказывает удивительную историю о путешествии через горы и леса.",
	"fi": "Hyvää huomenta, mitä sinulle kuuluu tänään? Sää on todella kaunis ja aurinko paistaa kirkkaasti järven yllä. Tämä kirja on erittäin mielenkiintoinen ja kertoo upean tarinan pitkästä matkasta.",
	"it": "Buongiorno, come sta oggi? Il tempo è davvero splendido e il sole splende caldo sopra il fiume e le colline. Questo libro è molto interessante e racconta una storia affascinante di amicizia e avventura.",
	"nl": "Goedendag, hoe gaat het vandaag met u? Het weer is prachtig en de zon schijnt helder boven de rivier en het park. Dit boek is bijzonder boeiend en vertelt een mooi verhaal over een lange reis.",
	"de": "Guten Tag, wie geht es Ihnen heute? Das Wetter ist wunderbar und die Sonne scheint hell über dem Fluss und den Bergen. Dieses Buch ist sehr spannend und erzählt eine lebendige Geschichte über eine weite Reise.",
	"bg": "Добър ден, как сте днес? Времето е прекрасно и слънцето грее ярко над реката и планината. Тази книга е много интересна и разказва увлекателна история за далечно пътуване.",
	"pl": "Dzień dobry, jak się dzisiaj masz? Pogoda jest wspaniała, a słońce świeci jasno nad rzeką i parkiem. Ta książka jest bardzo ciekawa i opowiada niezwykłą historię o długiej podróży.",
	"cs": "Dobrý den, jak se dnes máte? Počasí je nádherné a slunce jasně svítí nad řekou i městem. Tato kniha je velmi zajímavá a vypráví poutavý příběh o daleké cestě.",
	"sl": "Dober dan, kako ste danes? Vreme je čudovito in sonce sije jasno nad reko in mestom. Ta knjiga je zelo zanimiva in pripoveduje lepo zgodbo o dolgem potovanju.",
	"uk": "Добрий день, як ваші справи сьогодні? Погода чудова, і сонце яскраво світить над річкою та містом. Ця книга дуже цікава і розповідає дивовижну історію про далеку подорож.",
	"es": "Buenos días, ¿cómo está usted hoy? El tiempo es maravilloso y el sol brilla con fuerza sobre el río y las montañas. Este libro es muy interesante y cuenta una historia fascinante de un largo viaje.",
	"ca": "Bon dia, com estàs avui? El temps és meravellós i el sol brilla amb força sobre el riu i la ciutat. Aquest llibre és molt interessant i explica una història captivadora d'un llarg viatge.",
	"ro": "Bună ziua, ce mai faceți astăzi? Vremea este minunată și soarele strălucește puternic deasupra râului și parcului. Această carte este foarte interesantă și spune o poveste frumoasă despre o călătorie lungă.",
	"hu": "Jó napot kívánok, hogyan van ma? Az időjárás csodálatos, és a nap fényesen süt a folyó és a város felett. Ez a könyv nagyon érdekes, és egy izgalmas történetet mesél el egy hosszú utazásról.",
	"lv": "Labdien, kā jums šodien klājas? Laiks ir brīnišķīgs, un saule spoži spīd pār upi un pilsētu. Šī grāmata ir ļoti interesanta un stāsta aizraujošu stāstu par tālu ceļojumu.",
	"sk": "Dobrý deň, ako sa dnes máte? Počasie je nádherné a slnko jasne svieti nad riekou aj mestom. Táto kniha je veľmi zaujímavá a rozpráva pútavý príbeh o dlhej ceste.",
	"fr": "Bonjour, comment allez-vous aujourd'hui ? Le temps est magnifique et le soleil brille doucement sur la rivière et le jardin. Ce livre est très intéressant et raconte une belle histoire de voyage.",
	"en": "Good morning, how are you doing today? The weather is wonderful and the sun shines brightly over the river and the hills. This book is very interesting and tells a lively story about a long journey.",
	"pt": "Bom dia, como você está hoje? O tempo está maravilhoso e o sol brilha forte sobre o rio e as montanhas. Este livro é muito interessante e conta uma história incrível sobre uma longa viagem.",
	"vi": "Xin chào, hôm nay bạn có khỏe không? Thời tiết thật tuyệt vời và ánh nắng chiếu rực rỡ trên dòng sông và công viên. Cuốn sách này rất thú vị và kể một câu chuyện hấp dẫn về một chuyến đi xa.",
	"ne": "नमस्ते, आज तपाईंलाई कस्तो छ? मौसम धेरै राम्रो छ र नदी र पहाडमाथि घाम चम्किलो गरी लागिरहेको छ। यो किताब निकै रोचक छ र लामो यात्राको सुन्दर कथा सुनाउँछ।",
	"te": "నమస్కారం, ఈ రోజు మీరు ఎలా ఉన్నారు? వాతావరణం చాలా బాగుంది మరియు నది పైన సూర్యుడు ప్రకాశవంతంగా వెలుగుతున్నాడు. ఈ పుస్తకం చాలా ఆసక్తికరంగా ఉంది.",
	"kk": "Сәлеметсіз бе, бүгін халіңіз қалай? Ауа райы өте тамаша, күн өзен мен таулардың үстінде жарқырап тұр. Бұл кітап өте қызықты және алыс саяхат туралы әңгімелейді.",
	"fa": "سلام، حال شما امروز چطور است؟ هوا بسیار دلپذیر است و خورشید به زیبایی بر فراز رودخانه و کوه‌ها می‌تابد. این کتاب بسیار جالب است و داستانی شنیدنی درباره یک سفر طولانی روایت می‌کند.",
	"ar": "مرحبا، كيف حالك اليوم؟ الطقس جميل جدا والشمس تشرق بوضوح فوق النهر والحديقة. هذا الكتاب ممتع للغاية ويروي قصة رائعة عن رحلة طويلة عبر الجبال.",
}

// LineMetrics mirrors the per-utterance 9-axis metrics returned by vc_worker.py.
type LineMetrics struct {
	CER     float64 `json:"cer"`
	PER     float64 `json:"per"`
	EditErr int     `json:"edit_err"`
	EditLen int     `json:"edit_len"`
	PhErr   int     `json:"ph_err"`
	PhLen   int     `json:"ph_len"`
	Conf    float64 `json:"conf"`
	F0      float64 `json:"f0"`
	DF0     float64 `json:"df0"`
	Speed   float64 `json:"speed"`
	NPVI    float64 `json:"npvi"`
	Clarity float64 `json:"clarity"`
	RAlv    int     `json:"r_alv"`
	REng    int     `json:"r_eng"`
	Dur     float64 `json:"dur"`
	Hyp     string  `json:"hyp"`
}

// ClonedUtterance records one converted + gated dataset utterance.
type ClonedUtterance struct {
	ID      string      `json:"id"`
	Text    string      `json:"text"`
	Wav     string      `json:"wav"`
	Passed  bool        `json:"passed"`
	Metrics LineMetrics `json:"metrics"`
}

// CloneSummary aggregates 9-axis metrics across a cloned voice run.
type CloneSummary struct {
	Name        string            `json:"name"`
	License     string            `json:"license"`
	Teacher     string            `json:"teacher"`
	Target      string            `json:"target"`
	Tau         float64           `json:"tau"`
	TotalLines  int               `json:"total_lines"`
	PassedLines int               `json:"passed_lines"`
	CER         float64           `json:"cer"`
	PER         float64           `json:"per"`
	MeanF0      float64           `json:"mean_f0"`
	MeanDF0     float64           `json:"mean_df0"`
	MeanSpeed   float64           `json:"mean_speed"`
	MeanNPVI    float64           `json:"mean_npvi"`
	MeanClarity float64           `json:"mean_clarity"`
	MeanConf    float64           `json:"mean_conf"`
	RAlv        int               `json:"r_alv"`
	REng        int               `json:"r_eng"`
	TotalDurSec float64           `json:"total_dur_sec"`
	Utterances  []ClonedUtterance `json:"utterances"`
}

// CloneOptions configures an OmniVoice-style reference -> Esperanto dataset run.
type CloneOptions struct {
	Name            string
	License         string
	TeacherOnnx     string
	TeacherSpkID    *int
	TargetWavs      []string  // explicit target reference WAV(s)
	TargetWeights   []float64 // optional blend weights matching TargetWavs
	TargetPiperOnnx string    // optional: synthesize native ref WAV from any Piper voice (even worst fits!)
	TargetPiperSpk  *int
	TargetLang      string // native language code for TargetPiperOnnx (auto-detected if empty)
	CorpusPath      string // 1 Esperanto sentence per line
	OutDir          string
	CacheDir        string
	Tau             float64
	MaxCER          float64
	MinClarity      float64
	Limit           int  // 0 = all lines
	SkipScore       bool // skip ASR scoring (faster raw generation)
	Force           bool // re-render existing WAVs
	// Native ORT path (RunCloneNative): no Python worker, no ASR gate.
	Native       bool
	OpenVoiceDir string     // dir with ref_enc.onnx + vc.onnx
	ORTLib       string     // libonnxruntime path (FindORTLib search if empty)
	Workers      int        // parallel conversion lines (native)
	Scorecard    *Scorecard // native ASR gate (clone -native -score); nil = no gate
}

func readCorpusLines(path string, limit int) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		s := strings.TrimSpace(sc.Text())
		if s == "" || strings.HasPrefix(s, "#") {
			continue
		}
		// Support both plain lines and LJSpeech "id|text" corpora.
		if idx := strings.IndexByte(s, '|'); idx > 0 {
			s = strings.TrimSpace(s[idx+1:])
		}
		if s != "" {
			lines = append(lines, s)
			if limit > 0 && len(lines) >= limit {
				break
			}
		}
	}
	return lines, sc.Err()
}

func shortHash(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))[:12]
}

// fileStamp identifies a file version (size + mtime) for cache keys, so
// replacing a voice/wav at the same path invalidates cached embeddings
// and reference audio instead of silently reusing the old file's.
func fileStamp(path string) string {
	st, err := os.Stat(path)
	if err != nil {
		return path + ":missing"
	}
	return fmt.Sprintf("%s:%d:%d", path, st.Size(), st.ModTime().UnixNano())
}

// cloneIdentity fingerprints everything that determines the rendered
// audio. It is written to clone-identity.json before rendering; resume
// only reuses existing WAVs when the fingerprint still matches, so a
// re-run into the same -out with a different teacher/target/corpus/tau
// re-renders instead of scoring stale audio under the new labels.
type cloneIdentity struct {
	Fingerprint string  `json:"fingerprint"`
	Engine      string  `json:"engine"` // python-worker | native-ort
	Teacher     string  `json:"teacher"`
	Target      string  `json:"target"`
	Tau         float64 `json:"tau"`
	Lines       int     `json:"lines"`
	CorpusHash  string  `json:"corpus_hash"`
}

func computeCloneIdentity(opts CloneOptions, lines []string) cloneIdentity {
	teacher := fileStamp(opts.TeacherOnnx)
	if opts.TeacherSpkID != nil {
		teacher += fmt.Sprintf(":spk%d", *opts.TeacherSpkID)
	}
	var targetParts []string
	for i, p := range opts.TargetWavs {
		w := 1.0
		if i < len(opts.TargetWeights) {
			w = opts.TargetWeights[i]
		}
		targetParts = append(targetParts, fmt.Sprintf("%s:%.4f", fileStamp(p), w))
	}
	if opts.TargetPiperOnnx != "" {
		lang := opts.TargetLang
		if lang == "" {
			lang = detectPiperLangFromJSON(opts.TargetPiperOnnx)
		}
		spk := "none"
		if opts.TargetPiperSpk != nil {
			spk = strconv.Itoa(*opts.TargetPiperSpk)
		}
		targetParts = append(targetParts, fmt.Sprintf("piper:%s:%s:%s", fileStamp(opts.TargetPiperOnnx), lang, spk))
	}
	target := strings.Join(targetParts, ",")
	corpusHash := shortHash(lines...)
	engine := "python-worker"
	if opts.Native {
		engine = "native-ort"
	}
	fp := shortHash(teacher, target, corpusHash, strconv.FormatFloat(opts.Tau, 'f', -1, 64), engine)
	return cloneIdentity{
		Fingerprint: fp, Engine: engine, Teacher: teacher, Target: target,
		Tau: opts.Tau, Lines: len(lines), CorpusHash: corpusHash,
	}
}

// resumeAllowed reports whether existing WAVs in outDir may be reused for
// identity: only when a stored identity matches exactly. A directory
// with WAVs but no identity (pre-fingerprint runs) is not trusted.
func resumeAllowed(outDir string, identity cloneIdentity) bool {
	raw, err := os.ReadFile(filepath.Join(outDir, "clone-identity.json"))
	if err != nil {
		return false
	}
	var stored cloneIdentity
	if json.Unmarshal(raw, &stored) != nil {
		return false
	}
	return stored.Fingerprint == identity.Fingerprint
}

// parseWeightedWavs parses "a.wav" or "a.wav:0.5,b.wav:0.5".
func parseWeightedWavs(spec string) ([]string, []float64, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, nil, nil
	}
	parts := strings.Split(spec, ",")
	wavs := make([]string, 0, len(parts))
	weights := make([]float64, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		w := 1.0
		path := p
		if colon := strings.LastIndexByte(p, ':'); colon > 0 {
			if parsed, err := strconv.ParseFloat(p[colon+1:], 64); err == nil {
				path = p[:colon]
				w = parsed
			}
		}
		wavs = append(wavs, path)
		weights = append(weights, w)
	}
	return wavs, weights, nil
}

func detectPiperLangFromJSON(onnxPath string) string {
	raw, err := os.ReadFile(onnxPath + ".json")
	if err == nil {
		var cfg map[string]any
		if json.Unmarshal(raw, &cfg) == nil {
			if esp, ok := cfg["espeak"].(map[string]any); ok {
				if v, ok := esp["voice"].(string); ok && len(v) >= 2 {
					code := strings.ToLower(strings.Split(v, "-")[0])
					if _, exists := NativeRefText[code]; exists {
						return code
					}
					if len(code) >= 2 {
						if _, exists := NativeRefText[code[:2]]; exists {
							return code[:2]
						}
					}
				}
			}
		}
	}
	base := strings.ToLower(filepath.Base(onnxPath))
	if len(base) >= 2 {
		if _, exists := NativeRefText[base[:2]]; exists {
			return base[:2]
		}
	}
	return "en"
}

// prepareClone normalizes options, creates output/cache dirs, loads the
// corpus, and applies the clone-identity resume gate. Shared by the
// Python-worker and native ORT clone paths.
func prepareClone(opts CloneOptions) (CloneOptions, []string, string, bool, error) {
	if opts.Tau <= 0 {
		opts.Tau = 0.30
	}
	if opts.MaxCER <= 0 {
		opts.MaxCER = 0.10
	}
	if opts.CacheDir == "" {
		opts.CacheDir = filepath.Join(opts.OutDir, ".cache")
	}
	wavDir := filepath.Join(opts.OutDir, "wavs")
	if err := os.MkdirAll(wavDir, 0o755); err != nil {
		return opts, nil, "", false, err
	}
	if err := os.MkdirAll(opts.CacheDir, 0o755); err != nil {
		return opts, nil, "", false, err
	}

	// Load corpus up front: the clone identity (teacher/target/corpus/tau
	// fingerprint) decides whether existing WAVs may be resumed or must
	// be re-rendered. Mismatch or legacy no-identity WAVs => re-render,
	// never score stale audio under new labels.
	lines, err := readCorpusLines(opts.CorpusPath, opts.Limit)
	if err != nil {
		return opts, nil, "", false, err
	}
	if len(lines) == 0 {
		return opts, nil, "", false, fmt.Errorf("empty corpus %s", opts.CorpusPath)
	}
	identity := computeCloneIdentity(opts, lines)
	forceWavs := opts.Force || !resumeAllowed(opts.OutDir, identity)
	if forceWavs && !opts.Force {
		if entries, err := os.ReadDir(wavDir); err == nil {
			for _, e := range entries {
				name := e.Name()
				if strings.HasSuffix(name, ".wav") && len(name) > 4 {
					if _, err := strconv.Atoi(strings.TrimSuffix(name, ".wav")); err == nil {
						_ = os.Remove(filepath.Join(wavDir, name))
					}
				}
			}
		}
	}
	idRaw, _ := json.MarshalIndent(identity, "", "  ")
	if err := os.WriteFile(filepath.Join(opts.OutDir, "clone-identity.json"), append(idRaw, '\n'), 0o644); err != nil {
		return opts, nil, "", false, err
	}

	return opts, lines, wavDir, forceWavs, nil
}

// RunClone executes the full Teacher -> MIT OpenVoice V2 VC -> Scorecard Gate pipeline.
func RunClone(pool *WorkerPool, opts CloneOptions) (CloneSummary, error) {
	if err := CheckLicenseClean(opts.Name+" "+opts.License+" "+opts.TargetPiperOnnx, ""); err != nil {
		return CloneSummary{}, err
	}
	if opts.TeacherOnnx == "" {
		return CloneSummary{}, fmt.Errorf("missing -teacher Piper .onnx path")
	}
	if len(opts.TargetWavs) == 0 && opts.TargetPiperOnnx == "" {
		return CloneSummary{}, fmt.Errorf("provide either -target-wav or -target-piper")
	}
	if opts.Tau != opts.Tau || opts.Tau > 1 { // NaN or out of range
		return CloneSummary{}, fmt.Errorf("bad tau %v (want 0<tau<=1)", opts.Tau)
	}
	opts, lines, wavDir, forceWavs, err := prepareClone(opts)
	if err != nil {
		return CloneSummary{}, err
	}

	// 1. Extract (or reuse cached) source speaker embedding from Esperanto teacher.
	tSpkKey := "none"
	if opts.TeacherSpkID != nil {
		tSpkKey = strconv.Itoa(*opts.TeacherSpkID)
	}
	srcKey := shortHash("src", fileStamp(opts.TeacherOnnx), tSpkKey)
	srcRefWav := filepath.Join(opts.CacheDir, "src_ref_"+srcKey+".wav")
	srcSE := filepath.Join(opts.CacheDir, "src_se_"+srcKey+".pt")
	if _, err := os.Stat(srcSE); err != nil || opts.Force {
		var sresp struct {
			OK    bool   `json:"ok"`
			Error string `json:"error"`
		}
		if err := pool.Call(map[string]any{
			"op":         "synth_ref",
			"piper":      opts.TeacherOnnx,
			"speaker_id": opts.TeacherSpkID,
			"text":       NativeRefText["eo"],
			"out":        srcRefWav,
		}, &sresp); err != nil || !sresp.OK {
			return CloneSummary{}, fmt.Errorf("synth teacher ref failed: %v %s", err, sresp.Error)
		}
		var eresp struct {
			OK    bool   `json:"ok"`
			Error string `json:"error"`
		}
		if err := pool.Call(map[string]any{
			"op":      "extract_se",
			"wavs":    []string{srcRefWav},
			"weights": []float64{1.0},
			"out":     srcSE,
		}, &eresp); err != nil || !eresp.OK {
			return CloneSummary{}, fmt.Errorf("extract teacher se failed: %v %s", err, eresp.Error)
		}
	}

	// 2. Prepare target reference WAV(s) & extract (or blend) target speaker embedding.
	tgtWavs := append([]string(nil), opts.TargetWavs...)
	tgtWeights := append([]float64(nil), opts.TargetWeights...)
	targetDesc := strings.Join(tgtWavs, ",")

	if opts.TargetPiperOnnx != "" {
		lang := opts.TargetLang
		if lang == "" {
			lang = detectPiperLangFromJSON(opts.TargetPiperOnnx)
		}
		refText := NativeRefText[lang]
		if refText == "" {
			refText = NativeRefText["en"]
		}
		pSpkKey := "none"
		if opts.TargetPiperSpk != nil {
			pSpkKey = strconv.Itoa(*opts.TargetPiperSpk)
		}
		pKey := shortHash("tgt_piper", fileStamp(opts.TargetPiperOnnx), pSpkKey, lang)
		tgtRefWav := filepath.Join(opts.CacheDir, "tgt_ref_"+pKey+".wav")
		if _, err := os.Stat(tgtRefWav); err != nil || opts.Force {
			var sresp struct {
				OK    bool   `json:"ok"`
				Error string `json:"error"`
			}
			if err := pool.Call(map[string]any{
				"op":         "synth_ref",
				"piper":      opts.TargetPiperOnnx,
				"speaker_id": opts.TargetPiperSpk,
				"text":       refText,
				"out":        tgtRefWav,
			}, &sresp); err != nil || !sresp.OK {
				return CloneSummary{}, fmt.Errorf("synth target piper ref (%s) failed: %v %s", lang, err, sresp.Error)
			}
		}
		tgtWavs = append(tgtWavs, tgtRefWav)
		tgtWeights = append(tgtWeights, 1.0)
		targetDesc = filepath.Base(opts.TargetPiperOnnx) + " (native:" + lang + ")"
	}
	if len(tgtWeights) != len(tgtWavs) {
		tgtWeights = make([]float64, len(tgtWavs))
		for i := range tgtWeights {
			tgtWeights[i] = 1.0
		}
	}

	tgtKeyParts := []string{"tgt"}
	for _, p := range tgtWavs {
		tgtKeyParts = append(tgtKeyParts, fileStamp(p))
	}
	for _, w := range tgtWeights {
		tgtKeyParts = append(tgtKeyParts, fmt.Sprintf("%.4f", w))
	}
	tgtSE := filepath.Join(opts.CacheDir, "tgt_se_"+shortHash(tgtKeyParts...)+".pt")
	if _, err := os.Stat(tgtSE); err != nil || opts.Force {
		var eresp struct {
			OK    bool   `json:"ok"`
			Error string `json:"error"`
		}
		if err := pool.Call(map[string]any{
			"op":      "extract_se",
			"wavs":    tgtWavs,
			"weights": tgtWeights,
			"out":     tgtSE,
		}, &eresp); err != nil || !eresp.OK {
			return CloneSummary{}, fmt.Errorf("extract target se failed: %v %s", err, eresp.Error)
		}
	}

	// 3. Fan out voice conversion + scorecard gating across the worker pool.

	utts := make([]ClonedUtterance, len(lines))
	errs := make([]error, len(lines))
	var wg sync.WaitGroup
	sem := make(chan struct{}, len(pool.workers))

	for i, text := range lines {
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, line string) {
			defer wg.Done()
			defer func() { <-sem }()

			id := fmt.Sprintf("%04d", idx+1)
			outWav := filepath.Join(wavDir, id+".wav")

			// Resume support: reuse only identity-verified WAVs (forceWavs
			// is set on -force, identity mismatch, or legacy directories).
			if !forceWavs {
				if st, err := os.Stat(outWav); err == nil && st.Size() > 1000 {
					if opts.SkipScore {
						w, _ := ReadWAV(outWav)
						utts[idx] = ClonedUtterance{
							ID: id, Text: line, Wav: outWav, Passed: true,
							Metrics: LineMetrics{Dur: w.Duration()},
						}
						return
					}
					var sresp struct {
						OK      bool        `json:"ok"`
						Error   string      `json:"error"`
						Metrics LineMetrics `json:"metrics"`
					}
					if err := pool.Call(map[string]any{
						"op":   "score_wav",
						"wav":  outWav,
						"text": line,
					}, &sresp); err == nil && sresp.OK {
						pass := sresp.Metrics.CER <= opts.MaxCER && sresp.Metrics.Clarity >= opts.MinClarity
						utts[idx] = ClonedUtterance{ID: id, Text: line, Wav: outWav, Passed: pass, Metrics: sresp.Metrics}
						return
					}
				}
			}

			var cresp struct {
				OK      bool        `json:"ok"`
				Error   string      `json:"error"`
				Dur     float64     `json:"dur"`
				Metrics LineMetrics `json:"metrics"`
			}
			err := pool.Call(map[string]any{
				"op":         "clone_line",
				"teacher":    opts.TeacherOnnx,
				"speaker_id": opts.TeacherSpkID,
				"text":       line,
				"src_se":     srcSE,
				"tgt_se":     tgtSE,
				"tau":        opts.Tau,
				"out":        outWav,
				"score":      !opts.SkipScore,
			}, &cresp)
			if err != nil {
				errs[idx] = fmt.Errorf("line %s: %w", id, err)
				return
			}
			if !cresp.OK {
				errs[idx] = fmt.Errorf("line %s: %s", id, cresp.Error)
				return
			}
			m := cresp.Metrics
			if opts.SkipScore {
				m.Dur = cresp.Dur
			}
			pass := opts.SkipScore || (m.CER <= opts.MaxCER && m.Clarity >= opts.MinClarity)
			utts[idx] = ClonedUtterance{
				ID:      id,
				Text:    line,
				Wav:     outWav,
				Passed:  pass,
				Metrics: m,
			}
		}(i, text)
	}
	wg.Wait()

	for _, e := range errs {
		if e != nil {
			return CloneSummary{}, e
		}
	}

	return writeCloneOutputs(opts, targetDesc, utts)
}

// writeCloneOutputs aggregates metrics & writes Piper-ready LJSpeech
// metadata.csv + manifest.json. Shared by the Python-worker clone and
// the native ORT clone.
func writeCloneOutputs(opts CloneOptions, targetDesc string, utts []ClonedUtterance) (CloneSummary, error) {
	summary := CloneSummary{
		Name:       opts.Name,
		License:    opts.License,
		Teacher:    filepath.Base(opts.TeacherOnnx),
		Target:     targetDesc,
		Tau:        opts.Tau,
		TotalLines: len(utts),
		Utterances: utts,
	}

	var te, tl, pe, pl int
	var sumF0, sumDF0, sumSpd, sumNPVI, sumClr, sumConf float64
	var metaLines []string

	for _, u := range utts {
		if u.Passed {
			summary.PassedLines++
			metaLines = append(metaLines, fmt.Sprintf("%s|%s", u.ID, u.Text))
		}
		te += u.Metrics.EditErr
		tl += u.Metrics.EditLen
		pe += u.Metrics.PhErr
		pl += u.Metrics.PhLen
		sumF0 += u.Metrics.F0
		sumDF0 += u.Metrics.DF0
		sumSpd += u.Metrics.Speed
		sumNPVI += u.Metrics.NPVI
		sumClr += u.Metrics.Clarity
		sumConf += u.Metrics.Conf
		summary.RAlv += u.Metrics.RAlv
		summary.REng += u.Metrics.REng
		summary.TotalDurSec += u.Metrics.Dur
	}

	n := float64(len(utts))
	if tl > 0 {
		summary.CER = float64(te) / float64(tl)
	}
	if pl > 0 {
		summary.PER = float64(pe) / float64(pl)
	}
	if n > 0 {
		summary.MeanF0 = sumF0 / n
		summary.MeanDF0 = sumDF0 / n
		summary.MeanSpeed = sumSpd / n
		summary.MeanNPVI = sumNPVI / n
		summary.MeanClarity = sumClr / n
		summary.MeanConf = sumConf / n
	}

	metaPath := filepath.Join(opts.OutDir, "metadata.csv")
	if err := os.WriteFile(metaPath, []byte(strings.Join(metaLines, "\n")+"\n"), 0o644); err != nil {
		return CloneSummary{}, err
	}
	manPath := filepath.Join(opts.OutDir, "manifest.json")
	manBytes, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		return CloneSummary{}, err
	}
	if err := os.WriteFile(manPath, append(manBytes, '\n'), 0o644); err != nil {
		return CloneSummary{}, err
	}
	return summary, nil
}
