# Zero-training CC0 Esperanto voices from Slavic / `rdh` Piper bases

In December 2026, evaluating OHF-Voice's retrained CC0 European Piper voices
(fine-tuned from the CC0 Flemish `rdh` base or `hifi_tts_92` instead of
`lessac`) showed that **Polish, Czech, Romanian, and Hungarian CC0 voices
already contain Esperanto's full phoneme inventory** — pure five vowels,
alveolar `r`, `h`, `ĥ` (`x`), `ĵ` (`ʒ`), `ŝ` (`ʃ`), and affricates — and Polish
even shares Esperanto's fixed penultimate stress.

With a 5-line JSON config edit (`tools/make_eo_config.py`, zero training and
zero weight changes), several 100% CC0 voices beat both `espeak-ng` and our
earlier fine-tuned English-base Esperanto models on CER, PER, clarity, and
alveolar `r` purity.

## 5-human Esperanto calibration band

Measured across 5 real fluent Esperanto speakers (Claude Piron, TEJO Charlotte
Scherping Larsson, TEJO Roterdamo volunteers, J. D. Zero reading *Oz*, and
*Esperanto Senlime*):

| metric | human band | what it catches |
|---|---:|---|
| Pitch swing (`F0 90–10`) | `10.3 – 16.2 st` | flat / emotionless delivery (`< 8 st`) |
| Speech tempo | `3.5 – 6.0 syll/s` | rushed, hard-to-parse TTS (`> 6.5 syll/s`) |
| Clarity (`Clr dB`, HPSS) | `> -1.0 dB` (clean `+1.5 – +5.3`) | hazy / metallic retraining artifacts |
| EO-ASR confidence | `≥ 0.975` | slurred or foreign-prosody output |
| Alveolar `r` (`r/ɾ : ɹ/ɚ`) | `119 : 1` (99.2% alveolar) | English `ɹ` bleed |

## Zero-training CC0 benchmark (`tools/scorecard.py`)

| voice (all CC0, no `lessac`) | base | CER | PER | passed | F0 90–10 | speed | clarity | `r/ɾ : ɹ` | ear notes |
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
# 1. Download a CC0 voice from rhasspy/piper-voices, e.g. pl_PL-darkman-medium
python -m piper_tts.download_voices pl_PL-darkman-medium

# 2. Generate the Esperanto config (zero training) and score it
python tools/make_eo_config.py pl_PL-darkman-medium.onnx.json pl_PL-darkman-eo.onnx.json
ln -s pl_PL-darkman-medium.onnx pl_PL-darkman-eo.onnx
python tools/scorecard.py --fonetiko piper:pl_PL-darkman-eo.onnx
```

## Remaining gap

These voices nail intelligibility, clarity, alveolar `r`, and phonemic accuracy,
and work immediately with stock Piper — their remaining weakness is **sentence
intonation / acting vigor** (`F0 90–10` around `5–8.4 st` vs. `10–16 st` in
natural human Esperanto, giving an "amateur actor" read in dialogue). Starting
any future intonation polish from these `1.9%–3.1%` CER CC0 bases is far closer
to the finish line than starting from English (`45.5%` CER).
