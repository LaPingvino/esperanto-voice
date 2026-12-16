# Using the Esperanto Piper Voices in Screen Readers & Apps

All four voices in the **`v0.2.1`** release ([releases/tag/v0.2.1](https://github.com/LaPingvino/esperanto-voice/releases/tag/v0.2.1)) are freely licensed and work drop-in with stock `piper` / `piper-tts` (zero custom code or runtime patches required). Darkman and MC Speech are **CC0 1.0** (`rdh` base). Gosia and Jirka are CC BY 4.0: fine-tuned by OHF-Voice from the Piper `hifi_tts_92` base model, trained on Hi-Fi TTS (Bakhturina et al., 2021; [OpenSLR 109](https://www.openslr.org/109/), CC BY 4.0), reader 92 (Cori Samuel, LibriVox).

## Which voice should I pick?

| Voice | Gender | Best for | Key numbers (`v0.2.1`) |
|---|---|---|---|
| **`eo-gosia-medium`** | F | **Screen readers, raw single-letter echo, cleanest studio audio** | `1.6% CER`, `6.4% PER`, `16/16`, `+8.17 dB`, `8.00 st`, `9/28` raw letters |
| **`eo-mc_speech-medium`** | M | **Pronunciation teaching (`esperanto-kurso.net`), purest `r+i` & `[u]`** | `1.8% CER`, **`5.7% PER`**, `16/16`, spotless `r+i` & `[u]`, `15.8%` alphabet CER (with pad-short) |
| **`eo-darkman-medium`** | M | **Dialogue, audiobooks, animated series** | `2.0–3.4% CER`, `7.8–8.4% PER`, `16/16`, **`9.02 st` vigor** |
| **`eo-jirka-medium`** | M | **Beginners / calm unhurried listening** | `3.5% CER`, `7.9% PER`, `16/16`, `4.71 syll/s`, `+5.66 dB` |

Download both `<voice>.onnx` and `<voice>.onnx.json` into the same folder (e.g. `~/.local/share/piper-voices/`).

---

## 1. Linux: `speech-dispatcher` + Orca

1. Install `piper` (or `piper-tts` in a virtualenv) and `aplay` / `pw-play`.
2. Create `~/.config/speech-dispatcher/modules/piper-eo-generic.conf`:

```text
GenericExecuteSynth \
"printf %s '$DATA' | piper --model $HOME/.local/share/piper-voices/eo-gosia-medium.onnx --length_scale 1.08 --output-raw | aplay -r 22050 -f S16_LE -t raw -"

GenericRateAdd 100
GenericRateMultiply 1
GenericRateForceInteger 0
GenericLanguage "eo" "eo" "utf-8"
AddVoice "eo" "FEMALE1" "eo-gosia-medium"
DefaultVoiceType "FEMALE1"
```

3. Register the module in `~/.config/speech-dispatcher/speechd.conf`:

```text
AddModule "piper-eo" "sd_generic" "piper-eo-generic.conf"
DefaultModule piper-eo
DefaultLanguage eo
```

4. Restart `speech-dispatcher` (`killall speech-dispatcher && spd-say -l eo "Saluton, mondo!"`) and select **piper-eo / eo-gosia-medium** in **Orca → Preferences → Voice**.

> **Tip for character-by-character typing echo:** `eo-gosia-medium` handles isolated 1-letter names (`a, bo, co, ĉo…`) cleanly without extra wrapping. If you prefer `eo-mc_speech-medium` or `eo-darkman-medium` for spelling/single-word echo, wrap single-clause short inputs (`<= 10` chars) with the carrier-and-trim helper shown in `tools/eval_alfabeto.py` (`"La vorto estas, , <text>, , kaj tio sufiĉas."` + RMS valley trim, ~100ms latency).

---

## 2. Windows: NVDA

1. Install the **Piper Neural Voices** (or **Sonata**) NVDA add-on from the NVDA Add-on Store.
2. Download `eo-gosia-medium.onnx` and `eo-gosia-medium.onnx.json` (or `eo-mc_speech-medium`) from the `v0.2.1` release.
3. Place both files into the add-on's local voices directory (`%APPDATA%\nvda\addons\piper\voices\eo_EO-gosia-medium\`, or import via the add-on's *Manage Voices → Install from local file* dialog).
4. In **NVDA → Preferences → Settings → Speech**, switch synthesizer to **Piper** and choose the Esperanto voice.

---

## 3. Home Assistant (Wyoming-Piper)

Drop `eo-gosia-medium.onnx` and `eo-gosia-medium.onnx.json` into your Wyoming-Piper `--data-dir` (typically `/share/piper/` on Home Assistant OS) and set `--voice eo-gosia-medium` (or select it under **Settings → Voice Assistants → Text-to-speech**).

---

## 4. Upstream `piper-voices` (`eo`) Packaging Checklist

The Esperanto (`eo` / `eo_EO`) slot in `rhasspy/piper-voices` / OHF-Voice is currently empty. Because `eo-gosia-medium` and `eo-mc_speech-medium` are pure JSON adaptations of upstream voices (CC BY 4.0 and CC0) (zero weight edits), upstream packaging options are:

- [x] **License lineage checked:** `pl_PL-mc_speech-medium` & `pl_PL-darkman-medium` are CC0 (Flemish `rdh` base); `pl_PL-gosia-medium` is CC BY 4.0 via the `hifi_tts_92` base (Hi-Fi TTS, OpenSLR 109) — zero `lessac` / CC-BY-NC lineage.
- [x] **9-axis human-calibrated benchmark + 66-line alphabet gate:** documented in `docs/ZERO-SHOT-CC0.md` and `docs/LOCAL-REPORT-2026-12-14.md`.
- [x] **Reproducible build recipe:** 1-command generation from upstream JSON via `tools/make_eo_config.py`.
- [x] **Public release pack + `MODEL_CARD.md` + audio sample:** live at `v0.2.1`.
- [ ] **Community screen-reader adoption check:** collect feedback from blind/low-vision Esperanto Orca & NVDA users before opening an upstream `OHF-Voice/piper1-gpl` / `piper-voices` PR (proposing either an official `eo` config alias or dedicated `eo/eo_EO/gosia/medium` entry).
