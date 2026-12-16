# Local Machine Report — Voice Improvement Phases 0–2 (2026-12-14)

Response to `docs/ANTIGRAVITY-HANDOFF.md` & `docs/VOICE-IMPROVEMENT-PLAN.md`, run on Joop's local Arch Linux machine.

## 1. Hardware & Stack Verification
- **CPU:** AMD Ryzen 7 7730U (8 cores / 16 threads, Zen 3, AVX2+FMA), 60 GiB RAM.
- **iGPU:** AMD Barcelo (`gfx90c` / Vega 8, 8 CUs). `/dev/kfd` and `vulkaninfo` are present; `rocminfo` / ROCm PyTorch are not installed. Bare-metal CPU running 3 parallel workers (4 threads each = 12/16 threads) completed the full 108-config ASR-gated sweep smoothly with desktop/calls unaffected.
- **Models:** `cpierse/wav2vec2-large-xlsr-53-esperanto` (EO-ASR) + `facebook/wav2vec2-lv-60-espeak-cv-ft` (Phoneme ASR).

## 2. Phase 0 & 1 — Alphabet Gate + Short-Utterance Pad-and-Trim (`tools/eval_alfabeto.py`)

Evaluated isolated 28 letter names, letter+word pairs, minimal pairs, and spelling sequences:

| Voice | Raw baseline *(28-let PER / exact / all CER)* | Cheap `punc` *(~45ms)* | Zero-ASR `carrier_energy` *(~100–155ms)* | Wav2Vec2 `carrier_align` *(~650ms)* |
|---|---|---|---|---|
| **`eo-gosia-medium`** | **`64.8%` (`9/28`, `27.5%` CER)** | `63.0%` (`7/28`, `27.2%`) | `77.8%` (`5/28`, `32.1%`) | `68.5%` (`9/28`, **`21.9%`**) |
| **`eo-darkman-medium`** | `100.0%` (`0/28`, `41.9%` CER) | `96.3%` (`2/28`, `44.9%`) | **`66.7%` (`7/28`, `30.2%`)** | **`35.2%` (`10/28`, `20.0%`)** |
| **`eo-mc_speech-medium`** | `63.0%` (`3/28`, `20.4%` CER) | `68.5%` (`1/28`, **`14.3%`**) | **`51.9%` (`8/28`, `15.8%`)** | `81.5%` (`6/28`, `29.1%`) |
| `eo-jirka-medium` | `74.1%` (`1/28`, `30.6%` CER) | — | `133.3%` (`2/28`, `36.6%`) | — |

- **Zero-ASR wrapper shipped in a private project's Piper worker, now also `eovoice synth -pad-short` (`--pad-short` / `"pad_short": true`):** wraps single-clause short inputs (`<= 10` chars, no internal commas) inside `"La vorto estas, , <text>, , kaj tio sufiĉas."` (1 single Piper ONNX call!) and slices strictly between the two widest pure-numpy RMS silence valleys (~100ms latency, zero ASR/librosa dependency).
- **By-ear verdict (Joop):** `carrier_energy` on `eo-darkman` was *"much better"* than raw. Enable `"pad_short": true` for `rdh` bases (`darkman`, `mc_speech`); leave `eo-gosia` raw.

## 3. Phase 2 — 108-Config ASR-Gated Sweep & Chosen Per-Voice Defaults

Swept `noise_scale ∈ {0.20, 0.35, 0.50} × noise_w ∈ {0.60, 0.80, 1.00} × 3 length_scales` across all 4 v0.2.1 voices (2 CC0, 2 CC BY 4.0) (scored with 9-axis `scorecard.py` + alphabet/minimal-pair probes). Winners baked into `tools/make_eo_config.py` and released in **`v0.2.1`**:

| Voice | Baked `(ns, ls, nw)` | CER | PER | Pass | `F0 90-10` | `\|dF0\|` | Speed | `nPVI` | `Clr dB` | `r/ɾ:ɹ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`eo-gosia`** | `(0.20, 1.08, 0.60)` | **1.6%** | **6.4%** | **16/16** | 8.00 st | **0.226** | **5.80 s** | **37.4** | **+8.17** | **32:0** |
| **`eo-darkman`** | `(0.20, 1.16, 0.80)` | 2.0–3.4% | 7.8–8.4% | **16/16** | **9.02 st** | 0.316 | **5.76 s** | 34.1 | -0.06 | **34:0** |
| **`eo-mc_speech`** | `(0.35, 1.18, 0.80)` | **1.8–2.2%** | **5.7%** | **16/16** | 5.39 st | 0.321 | 6.52 s | 32.6 | -0.34 | **33:0** |
| **`eo-jirka`** | `(0.35, 1.02, 0.80)` | 3.5% | 7.9% | **16/16** | 4.93 st | 0.255 | **4.71 s** | **35.9** | **+5.66** | **34:0** |

### Critical ear catch on `eo-gosia` (`r` before `i`)
At `length_scale=1.16`, `eo-gosia` softened `r` before `i` toward `v/b` (`sinjorino → sinjovino`, `rivero → vivero`). Switching `eo-gosia` to its Rank #1 sweep point **`(0.20, 1.08, 0.60)`** eliminated `sinjorino` and `rivero` `v`-bleed cleanly (`0.0% CER` on the `r+i` probe) while keeping `1.6% CER / 6.4% PER / 8.00 st / +8.17 dB`.

## 4. Exact Reproduction Commands
```sh
# Regenerate optimal Esperanto configs from upstream CC0 Piper JSONs
python tools/make_eo_config.py pl_PL-gosia-medium.onnx.json eo-gosia-medium.onnx.json
python tools/make_eo_config.py pl_PL-darkman-medium.onnx.json eo-darkman-medium.onnx.json

# Score full 9-axis scorecard + alphabet gate
python tools/scorecard.py --fonetiko piper:eo-gosia-medium.onnx piper:eo-darkman-medium.onnx
python tools/eval_alfabeto.py --pad-mode carrier_energy piper:eo-darkman-medium.onnx
```

## 5. Follow-up on the v0.2.1 alphabet video & Hardened `--pad-short`
- **Hardened `--pad-short` (Piper worker; same logic in `eovoice synth -pad-short`):**
  - Now triggers **strictly on isolated single-word/single-letter inputs** (no spaces or internal punctuation, `len <= 8`), never on `"A, avo."` or `"Bo. Birdo."`.
  - Added **duration sanity gate** (rejects trims `< max(0.14s, 50% of raw active duration)` or `> 1.4s`) and **15ms cosine fade-in/out** on sliced edges.
  - Regression-tested on `eo-mc_speech`: `A. → 0.18s`, `Bo. → 0.27s`, `Du. → 0.25s`, `A, avo. → 1.25s`, `Bo. Birdo. → 1.73s`, `U, urbo. → 1.27s`.
- **Two issues diagnosed in the alphabet video:**
  1. **Letter chains (`"A, bo, co, ĉo, do, e, fo."` & full 28-letter chain):** Piper ran comma-separated 1-syllable names together at ~0.16–0.26s/letter (`4.7s` for all 28 letters!), causing syllable slurring/substitution (`o`/`a`). **Fix:** synthesize chains with periods (`"A. Bo. Co. Ĉo."`) or splice the already-rendered clean single-letter clips with a 200ms beat gap!
  2. **Little onset puffs on isolated bare vowels (`A`, `E`, `U`):** Raw isolated 1-vowel synthesis produces slight initial breath aspiration (`ha`/`he`/`hu`). Hardened `--pad-short` (15ms cosine fade + single-word carrier) removes the onset puff cleanly on `mc_speech`/`darkman`.

## 6. 25-Voice License-Audited European Sweep (New Discoveries)
Audited all 64 European `medium`/`high` Piper voices; rejected 18 `lessac`/NC/unclear voices and evaluated 25 verified CC0 / Apache-2.0 / CC-BY candidates. Top new Esperanto-grade additions (presets now in `tools/make_eo_config.py`):

| Voice | License | CER | PER | Pass | `F0 90-10` | Speed | `Clr dB` | `r/ɾ:ɹ` | `r+i` CER | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`cs_CZ-kasandra-medium`** (F) | CC BY 4.0 | **3.7%** | **7.4%** | **16/16** | **9.23 st** | 5.99 s | **+4.63** | `29:0` | **0.0%** | Expressive female, `0.0%` on `r+i` & `h`! |
| **`sl_SI-artur-medium`** (M) | CC BY 4.0 | 5.3% | 8.2% | 14/16 | **9.53 st** | **5.24 s** | -0.36 | `35:0` | 2.7% | Expressive Slovenian male |
| **`de_DE-thorsten_emotional`** (M) | **CC0** (`rdh`) | 5.3% | 18.6% | **15/16** | 7.0–8.4 st | 6.03 s | +2.1–3.1 | `29:0` | **0.0–2.7%** | **8 acting emotions (spk 0–7)** for movie dialogue! |
| **`uk_UA-mykyta-high`** (M) | Apache 2.0 | 6.9% | 12.1% | 14/16 | **11.59 st** | **4.69 s** | +0.54 | `34:0` | 6.8% | Human-band `11.6 st` vigor, `5.3%` `h` & `ĥ` |
