# Config sweep results — 2026-12-14 (Muĉjo VM, CPU)

Grid: noise_scale {0.2,0.35,0.5} × noise_w {0.6,0.8,1.0} ×
length {0.95,1.0,1.05}, eo-gosia + eo-darkman,
`eval/alfabeto.txt` (66) + first 10 `eval/sentences.txt`.
Acoustic proxies only (duration/RMS/autocorrelation F0 swing);
CER gate still needs `tools/scorecard.py` locally.
Raw: `docs/sweep-results-2026-12-14.json`, script
`tools/config_sweep.py`.

## Headlines
- Config knobs barely move F0 swing (means within ~0.2 st
  across noise_scale). Intonation gap will not close by config;
  PAS-VITS phase is justified if CER gate allows.
- Best F0, gosia alfabeto: noise 0.35 / noise_w 1.0 / len 0.95
  → 6.21 st. Sentences: 0.35/0.6/1.0 → 7.05 st.
- Best F0, darkman alfabeto: 0.5/1.0/0.95 → 6.05 st.
  Sentences: 0.2/0.6/0.95 → 8.65 st (darkman vigor confirmed).
- Pad probe: bare letter ~0.92–0.97 s; carrier
  ("La litero estas X") ~1.99–2.14 s — carrier synthesis +
  trim is feasible, accuracy effect unmeasured (needs ASR).
- Recommendation unchanged: gosia leads (accuracy), darkman
  dialogue (vigor); per-voice defaults above are starting
  points for scorecard verification, not final.
