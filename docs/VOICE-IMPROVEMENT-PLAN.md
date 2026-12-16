# Voice improvement analysis — focus/correct plan (local iGPU)

Date: 2026-12-14. Trigger: alphabet video — second voice
(`eo-gosia-medium`) is much more accurate on letter names than
`eo-darkman-medium`, so gosia now leads (teacher), darkman repeats.

## What the numbers already say

| voice | CER | PER | F0 swing | clarity | verdict |
|---|---:|---:|---:|---:|---|
| eo-gosia | **1.9%** | 8.4% | 7.45 st | **+8.16 dB** | most accurate, cleanest — lead/teacher, screen readers |
| eo-mc_speech | 2.7% | **8.2%** | 5.22 st | −0.19 dB | purest isolated `[u]`, flattest |
| eo-darkman | 3.1% | 10.5% | **8.35 st** | +0.08 dB | best by ear, most vigor — dialogue/learner |
| human band | — | — | 10.3–16.2 st | >−1 dB | intonation is the remaining gap |

Source: `docs/ZERO-SHOT-CC0.md` scorecard, 5-human calibration.

## Diagnosis

1. **Accuracy is solved enough; intonation is not.** All zero-training bases
   sit at 5–8.6 st F0 swing vs 10–16 st human. Focus effort there,
   not on more phoneme surgery.
2. **Alphabet = worst case.** Letter names are 1-word/short
   utterances — exactly VITS's short-sequence edge case (fronted
   `[ʉ/ɯ/y]`, glitches). Gosia survives it best; darkman doesn't.
   Any teaching/screen-reader use hits this constantly (spelling,
   abbreviations, single words).
3. **Full VITS retraining is a known hole.** Cross-speaker
   fine-tuning through frozen `enc_q` scrambles MAS alignment
   (CER 3% → 20–26%). PAS-VITS (wav2vec2 forced alignment, train
   `enc_p` along the self-calibrated pitch axis, lock the
   orthogonal subspace) avoided degradation but only matched
   untouched weights. Don't re-enter the hole on small data.
4. **Config-level wins are free.** `noise_scale 0.65→0.35`
   already improved clarity/PER/smoothness. Untried per-voice:
   `noise_w`, length-scale per context (spelling vs sentence).

## Focus/correct plan (local iGPU)

Muĉjo's VM has no GPU (4 CPU, ~7 GB) — training/inference sweeps
belong on Joop's local machine iGPU; VM does eval bookkeeping,
config generation, rendering. Piper VITS-medium is small: iGPU
via ROCm (AMD) / oneAPI (Intel) PyTorch, or Vulkan/ONNX Runtime
for inference sweeps. Verify stack first (`rocminfo`/`sycl-ls`),
fall back to CPU — a scorecard run is ~1 min, fine-tuning `dp`
only is hours CPU / tens of minutes iGPU.

### Phase 0 — alphabet eval set (VM, now)
- Add `eval/alfabeto.txt`: 28 letter names isolated, letter+word
  pairs, minimal pairs (c/ĉ, g/ĝ, h/ĥ, j/ĵ, s/ŝ, u/ŭ), spelling
  sequences. Score gosia/darkman/mc_speech/jirka with
  `scorecard.py` + per-letter CER. This is the regression gate
  for everything below; lead-voice choice becomes a number.

### Phase 1 — pad-and-trim for short utterances (VM, config/pipeline)
- Dialogue/TTS wrapper: pad 1-word lines with a carrier
  (e.g. leading/trailing silence token or a throwaway syllable),
  synthesize, trim by forced alignment / energy. Test on
  alfabeto set; expect darkman's letter accuracy to approach
  gosia's. Ship in the Piper worker (`eovoice synth -pad-short`) + document for
  screen-reader packaging (speech-dispatcher module does the same).

### Phase 2 — per-voice config sweep (iGPU inference, VM scoring)
- Grid `noise_scale ∈ {0.2,0.35,0.5}`, `noise_w ∈ {0.6,0.8,1.0}`,
  length-scale `{0.95,1.0,1.05}` × 4 voices × (sentences +
  alfabeto). Pick per-voice optima; bake into `make_eo_config.py`
  defaults per base. No training, pure measurement.

### Phase 3 — intonation polish, PAS-VITS only (iGPU training)
- Only if Phase 2 plateaus below ~9 st: fine-tune `dp` +
  pitch-axis `enc_p` (PAS-VITS recipe) on the most expressive
  clean Esperanto audio available, gosia base first (accuracy
  headroom), darkman second. Gate: CER must not regress >0.3 pt
  on sentences+alfabeto, F0 swing target ≥9.5 st, clarity ≥0 dB.
  Roll back on any gate failure — untouched weights are the floor.

### Phase 4 — package the lead voice
- `eo-gosia` as the reference Esperanto Piper voice: submit
  upstream to piper-voices (`eo` slot is empty), speech-dispatcher/
  Orca + NVDA notes, esperanto-kurso.net pronunciation practice
  reusing the same ASR. Screen-reader users are the adoption test.

## Correct-order summary
Measure alphabet → pad-and-trim → config sweep → (only then)
PAS-VITS intonation → package gosia. Never full-retrain on small
data; never trade CER for vigor in the lead voice.
