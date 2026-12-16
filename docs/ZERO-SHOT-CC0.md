# Zero-training Esperanto voices from Slavic / `rdh` Piper bases (CC0 and CC BY 4.0)

In December 2026, evaluating OHF-Voice's retrained European Piper voices
(fine-tuned from the CC0 Flemish `rdh` base or the CC BY 4.0 `hifi_tts_92`
base instead of `lessac`) showed that **Polish, Czech, Romanian, and Hungarian voices
already contain Esperanto's full phoneme inventory** — pure five vowels,
alveolar `r`, `h`, `ĥ` (`x`), `ĵ` (`ʒ`), `ŝ` (`ʃ`), and affricates — and Polish
even shares Esperanto's fixed penultimate stress.

With a 5-line JSON config edit (`tools/make_eo_config.py`, zero training and
zero weight changes), several freely licensed voices beat both `espeak-ng` and our
earlier fine-tuned English-base Esperanto models on CER, PER, clarity, and
alveolar `r` purity.

## 5-human Esperanto calibration band

Measured across 5 real fluent Esperanto speakers (Claude Piron, TEJO Charlotte
Scherping Larsson, TEJO Roterdamo volunteers, J. D. Zero reading *Oz*, and
*Esperanto Senlime*):

| metric | human band | what it catches |
|---|---:|---|
| Pitch swing (`F0 90–10`) | `10.3 – 16.2 st` | flat / emotionless delivery (`< 8 st`) |
| Pitch smoothness (`\|dF0\|`, 10ms) | `0.09 – 0.16 st/10ms` | espeak-like high-frequency micro-wiggles (`> 0.19`) |
| Speech tempo | `3.5 – 6.0 syll/s` | rushed, hard-to-parse TTS (`> 6.5 syll/s`) |
| Syllable rhythm (`nPVI`) | `34.7 – 42.3` | stress-timed English rhythm (`~55–70`) vs. syllable-timed Esperanto |
| Clarity (`Clr dB`, HPSS) | `> -1.0 dB` (clean `+1.5 – +5.3`) | hazy / metallic retraining artifacts |
| EO-ASR confidence | `≥ 0.975` | slurred or foreign-prosody output |
| Alveolar `r` (`r/ɾ : ɹ/ɚ`) | `119 : 1` (99.2% alveolar) | English `ɹ` bleed |

## Zero-training benchmark (`tools/scorecard.py`)

| voice (`rdh` = CC0, `hifi` = CC BY 4.0; no `lessac`) | base | CER | PER | passed | F0 90–10 | speed | clarity | `r/ɾ : ɹ` | ear notes |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `pl_PL-gosia-medium` (F) | `hifi` | **1.9%** | **8.4%** | **16/16** | 7.45 st | 5.90 s | **+8.16 dB** | `32 : 0` | 0.0% CER on `c/ĉ/ĝ/sc`, hiatus, doubles; clean `h` vs `ĥ` |
| `pl_PL-mc_speech-medium` (M) | `rdh` | **2.7%** | **8.2%** | **16/16** | 5.22 st | 6.53 s | -0.19 dB | `32 : 0` | very clear; 0.0% on `h` words & hiatus |
| `pl_PL-darkman-medium` (M) | `rdh` | **3.1%** | 10.5% | 15–16/16 | **8.35 st** | **5.85 s** | +0.08 dB | `34 : 0` | **best overall by ear**; highest vigor |
| `ro_RO-mihai-medium` (M) | `rdh` | 3.4% | 10.7% | 15/16 | 5.69 st | **5.33 s** | +1.83 dB | `28 : 5` | clear, minor `r` slips |
| `cs_CZ-jirka-medium` (M) | `hifi` | 3.5% | 9.5% | **16/16** | 4.95 st | **4.58 s** | +5.53 dB | `32 : 0` | unhurried, clear |
| `hu_HU-imre-medium` (M) | `rdh` | 5.4% | 15.8% | 14/16 | 7.27 st | 6.89 s | -4.67 dB | `28 : 0` | most natural cadence (good intonation reference) |

Compare with earlier baselines:
* `espeak-ng -v eo`: 10.0% CER, 8/16 passed
* `eo-karlo-medium` v0.1 (English base, 3 h CPU fine-tune): 6.4% CER, 17.8% PER, 12–14/16 passed

## Reproduce in 2 commands

```sh
# 1. Download a voice from rhasspy/piper-voices, e.g. pl_PL-darkman-medium
python -m piper_tts.download_voices pl_PL-darkman-medium

# 2. Generate the Esperanto config (zero training) and score it
python tools/make_eo_config.py pl_PL-darkman-medium.onnx.json pl_PL-darkman-eo.onnx.json
ln -s pl_PL-darkman-medium.onnx pl_PL-darkman-eo.onnx
python tools/scorecard.py --fonetiko piper:pl_PL-darkman-eo.onnx
```

## Practical inference notes & retraining findings

* **Syllable-timed rhythm out of the box:** All 6 Slavic/`rdh`/`hifi` voices land
  dead-center inside fluent human Esperanto's syllable-beat `nPVI` (`35.1–39.0`
  vs. human `34.7–42.3`), and Polish voices match Esperanto's flat 5-vowel
  duration balance (`str/unstr = 1.06–1.09×` vs. human Oz `1.10×`, vowel CV
  `0.05–0.09`).
* **Per-voice Phase-2 optima (108-config sweep, baked into `make_eo_config.py`):**
  - `eo-gosia`: `(noise_scale=0.20, length_scale=1.08, noise_w=0.60)` — **1.6% CER, 6.4% PER, 16/16, 8.00 st, +8.17 dB**, cleanest studio female and best raw isolated letters (`9/28`); note `r` before `i` (`sinjorino`, `rivero`, `rizon`) is acceptable at `1.08` (softened at `1.16`).
  - `eo-darkman`: `(0.20, 1.16, 0.80)` — **2.0%–3.4% CER, 7.8%–8.4% PER, 16/16, 9.02 st vigor, 5.76 syll/s**, clean `r+i`.
  - `eo-mc_speech`: `(0.35, 1.18, 0.80)` — **1.8%–2.2% CER, 5.7% PER (lowest overall), 16/16, 33:0 alveolar `r`**, cleanest isolated `[u]` and **spotless `r+i`** (`riĉa, sinjorino, krize, rivero, ridas, kuiris, rizon` — rated "basically perfect" by ear!).
  - `eo-jirka`: `(0.35, 1.02, 0.80)` — **3.5% CER, 7.9% PER, 16/16, 4.71 syll/s, +5.66 dB**.
* **1-word / alphabet short-utterance fix (`eval/alfabeto.txt`, `tools/eval_alfabeto.py`):**
  Isolated 1-word / 1-letter inputs (e.g. `"Unu."`, `"Du."`, `"bo"`, `"ĥo"`)
  trigger VITS's short-sequence edge case (`eo-darkman` dropped to `0/28`
  isolated letters raw; `eo-gosia` survived best at `9/28`). Wrapping single-clause
  short inputs (`<= 10` chars, no commas) in a single-chunk full-sentence
  double-comma carrier (`"La vorto estas, , <text>, , kaj tio sufiĉas."`) and
  slicing strictly between the two widest RMS silence valleys (~100ms, zero ASR)
  lifted `eo-darkman` from `0/28 → 7/28` (`100% → 66.7%` letter PER) and
  `eo-mc_speech` from `3/28 → 8/28` (`15.8%` overall alphabet CER). Use it
  per-voice for `rdh` bases (`darkman`, `mc_speech`); keep `gosia` raw.
* **Why standard VITS retraining degraded — and how to avoid it (PAS-VITS):**
  Standard cross-speaker VITS fine-tuning feeds speaker B (e.g. Oz) through
  speaker A's (`darkman`) frozen `enc_q`, producing out-of-distribution latents
  (`kl = 17.1`) that scramble internal MAS alignment (`dp`-only crashed
  `3.1% → 20.2%` CER; `enc_p+flow+dp` crashed `3.4% → 25.7%` CER). Replacing
  `enc_q` + MAS with speaker-independent `wav2vec2-lv-60-espeak-cv-ft` forced
  alignment (`dp` stayed at `2.7%` CER, `+0.45 dB` clarity) and training `enc_p`
  along `darkman`'s self-calibrated generative pitch axis
  `d_cov = Cov(m_p, F0) / Var(F0)` while locking the 191-D orthogonal subspace
  eliminated the degradation hole completely (`2.4%–2.8%` CER, `33:0` alveolar
  `r`, and `|dF0|` controllable down to `0.166 st/10ms`). For small datasets,
  however, untouched studio weights with tuned `noise_scale` remain hard to beat
  overall — leaving future training for larger, studio-clean expressive Esperanto
  corpora.

## Remaining gap

These voices nail intelligibility, clarity, alveolar `r`, syllable-timed rhythm,
and phonemic accuracy, and work immediately with stock Piper — their remaining
weakness is **sentence intonation / acting vigor** (`F0 90–10` around `5–8.6 st`
vs. `10–16 st` in natural human Esperanto, giving an "amateur actor" read in
dialogue). Starting any future intonation polish from these `1.9%–3.1%` CER
bases is far closer to the finish line than starting from English (`45.5%` CER).
