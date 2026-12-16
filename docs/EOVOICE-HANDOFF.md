# `eovoice` Go CLI — Architecture, Benchmarks & Handoff for Muĉjo

This document describes the consolidated Go CLI ([cmd/eovoice/](../cmd/eovoice/main.go)) and its persistent MIT Voice Conversion + 9-axis scorecard worker ([tools/vc_worker.py](../tools/vc_worker.py)), plus where things stand so you can push the **full-Go** architecture further while we run the current pipeline across all European voices.

## 1. What Is Built & Verified

### Pure Go (`cmd/eovoice/`, zero external Go dependencies)
- **`eovoice adapt`** ([adapt.go](../cmd/eovoice/adapt.go)): Pure-Go active-IPA adapter with **single-ID aliases**, **multi-ID diacritic expansions** (joined with `PAD=0`), **`vowel_clusters`**, per-voice tuned inference defaults, and a **built-in license guard** (`CheckLicenseClean`) that rejects `CC-BY-NC`, `lessac`, `OmniVoice`, and `Emilia` markers.
- **`eovoice clone`** ([clone.go](../cmd/eovoice/clone.go)): OmniVoice-style zero-shot timbre transfer without OmniVoice's license or Esperanto phonetic hallucinations:
  1. Synthesizes spotless Esperanto from a clean teacher (`eo-mc_speech` for M, `eo-kasandra` for F — both `0.0%` on `r+i`).
  2. Extracts a cached target speaker embedding from **any 15–30 s reference WAV** (or a weighted blend `a.wav:0.5,b.wav:0.5` for synthetic non-impersonating timbres), **OR** auto-synthesizes a ~20 s native-language reference from **any Piper `.onnx`** (using built-in native pangrams for 20 languages, so even the worst zero-shot fits like Greek/Russian/Finnish/Italian work cleanly).
  3. Runs **MIT-licensed OpenVoice V2 `ToneColorConverter`** (`myshell-ai/OpenVoiceV2`, 126 MB, 22,050 Hz — Piper's native rate!) in parallel across a persistent Go worker pool (`-workers 3 -threads 4`).
  4. Scorecard-gates every utterance (`CER <= max_cer`, `clarity >= min_clarity`) and exports a Piper/PAS-VITS-ready **LJSpeech dataset** (`wavs/0001.wav...`, `metadata.csv`, `manifest.json`). Resumable on restart.
- **`eovoice score`** ([main.go](../cmd/eovoice/main.go)): Parallel 9-axis scorecard across Piper voices.
- **`eovoice menu`** ([wav.go](../cmd/eovoice/wav.go)): Pure-Go 16-bit PCM WAV reader/writer, linear resampler, peak normalizer, 15 ms cosine fader, and listening-menu stitcher with subtle rising separator pips.
- **`eovoice batch`** ([batch.go](../cmd/eovoice/batch.go)): Declarative JSON manifest runner mixing `adapt` and `clone` jobs, writing a ranked `leaderboard.tsv` and an automatic `menu.wav`.

### Persistent Python Worker ([tools/vc_worker.py](../tools/vc_worker.py))
- JSONL stdin/stdout protocol (same pattern as `kredu-min-sinjorino/tools/tts/piper_worker.py`), keeping Piper, OpenVoice V2 (`SynthesizerTrn` directly — zero `wavmark`/`whisper` bloat), and Wav2Vec2 ASR warm in RAM per worker.
- Ops: `ping`, `synth_ref`, `extract_se`, `clone_line`, `score_wav`, `score_voice`.

## 2. Verified 2026-12-14 Results

### A. Active-IPA Zero-Training Upgrades (19-variant sweep)
Auditing each source language's *actual* espeak-ng output (rather than Piper's shared 130-symbol `phoneme_id_map`) unlocked multi-symbol diacritic & vowel-length mappings in stock Piper:

| Voice | License | Fix | Before | After |
|---|---|---|---|---|
| `de_DE-thorsten_emotional` (M, **8 emotions**) | **CC0** (`rdh`) | `o/i/u → oː/iː/uː`, `e→ɛ` | `5.5% CER / 15.5% PER / 13/16` | **`3.9% CER / 11.9% PER / 15/16`**, `r+i 1.4%` |
| `nl_BE-nathalie` (F) | CC BY 4.0 (`hifi_tts_92`) | `a/o → aː/oː`, `e→ɛ` | `6.0% CER / 18.8% PER / 11/16` | **`4.2% CER / 10.7% PER / 15/16`**, `+3.07 dB` |
| `sl_SI-artur` (M) | CC BY 4.0 | `e/o → ɛ/ɔ` | `6.0% CER / 8.5% PER / 13/16` | **`4.1% CER / 7.4% PER / 15/16`**, `0.0% r+i` |
| `ca_ES-upc_ona` (F) | CC-BY-SA | `v→β`, `e/o → ɛ/ɔ` | `5.3% CER / 13.2% PER / 12/16` | **`4.7% CER / 13.5% PER / 15/16`**, `\|dF0\| 0.222` |
| `uk_UA-mykyta-high` (M, `11.58 st`) | Apache 2.0 | `t→[t,0,̪]` + `ts`/`tʃ` clusters, `e→ɛ` | `6.9% CER`, `t`-gauntlet `7.6%` (`t` dropped) | **`6.0% CER / 13/16`**, `t`-gauntlet **`2.5%`** |
| `bg_BG-dimitar` (M) | **CC0** | `h→x` | `7.7% CER / 17.1% PER / 11/16` | **`6.0% CER / 15.3% PER / 12/16`**, `0.0% r+i` |

### B. MIT OpenVoice V2 Rescue of Worst Zero-Shot Fits (`eovoice batch`, 2m38s on CPU)
Running `eovoice batch` on our worst zero-shot Piper voices + a self-distillation test (`eo-kasandra` → `pl_PL-gosia` timbre):

| Target Voice | License | Zero-Shot Before | **`eovoice clone` (MIT OpenVoice V2)** |
|---|---|---|---|
| `it_IT-paola` (Italian F) | **CC0** | `7.9% CER / 17.2% PER / 12/16` | **`4.7% CER / 11.2% PER / 16/16 / +5.63 dB / 30:0 r`** |
| `el_GR-rapunzelina` (Greek F) | **CC0** | `21.8% CER / 28.2% PER / 4/16` | **`4.6% CER / 12.1% PER / 14/16 / +2.20 dB / 32:0 r`** |
| `pl_PL-gosia` upgraded (Polish F) | CC BY 4.0 (`hifi_tts_92`) | `r+i` softened at `ls=1.16` | **`4.5% CER / 9.6% PER / 14/16 / +4.31 dB / 32:0 r`** |
| `fi_FI-harri` (Finnish M) | **CC0** | `10.2% CER / 16.7% PER / 8/16` | **`5.4% CER / 14.4% PER / 32:0 r`** |
| `ru_RU-dmitri` (Russian M) | **CC0** | `21.8% CER / 36.1% PER / 6/16` | **`5.7% CER / 12.1% PER / 11/16 / +0.76 dB / 32:1 r`** |

## 3. Quick Start

```sh
# Build & test the Go CLI
go test -v ./...
go build -o ../tts-work/bin/eovoice ./cmd/eovoice

# 1. Pure-Go zero-training active-IPA adaptation
../tts-work/bin/eovoice adapt src.onnx.json dst.onnx.json

# 2. Clone Esperanto into ANY 15-30s reference WAV (or weighted blend a.wav:0.5,b.wav:0.5)
../tts-work/bin/eovoice clone \
  -name my-eo-voice \
  -teacher ../tts-work/runs/vc-poc/teachers/eo-mc_speech.onnx \
  -target-wav /path/to/ref.wav \
  -corpus eval/sentences.txt \
  -out ../tts-work/runs/my-eo-voice

# 3. Rescue ANY Piper voice (even a worst fit) via native-language reference extraction
../tts-work/bin/eovoice clone \
  -name el_rapunzelina_eo \
  -teacher ../tts-work/runs/vc-poc/teachers/eo-kasandra.onnx \
  -target-piper ../tts-work/base-euro/el_GR-rapunzelina-medium.onnx \
  -out ../tts-work/runs/el_rapunzelina_eo

# 4. Run a declarative batch manifest (see eval/sample-vc-batch.json)
../tts-work/bin/eovoice batch -workers 3 -threads 4 eval/sample-vc-batch.json
```

## 4. Roadmap for Muĉjo (Full-Go Direction)

**Progress 2026-12-14 (Muĉjo):** items 3 and 4 implemented in Go
(`eovoice sweep-tau`, `eovoice distill`); items 1-2 foundations landed
(`cmd/eovoice/dsp.go` FFT/spectrogram/log-mel/F0, `cmd/eovoice/phonemes.go`
exact Piper cluster-merge + id encoding + ONNX input tensors, verified
against Python piper ids for eo-gosia; `eovoice phonemes` CLI;
`tools/export_openvoice_onnx.py`). **Native ORT clone landed 2026-12-14 (Muĉjo):** vendored ORT C API
header (`internal/ort/`, MIT, comments stripped) + dlopen cgo wrapper
(`cmd/eovoice/ort*.go`, no external Go module, no link-time dep;
`CGO_ENABLED=0` builds stub with a clear error), native Piper synth
(`eovoice synth`, espeak-CLI phonemizer now reinserting
punctuation/ʲ and stripping tie bars — eo phoneme ids match the
libespeak bridge), Go sinc resample + librosa-style trim/split +
embedding chunking (`dsp_native.go`), and `eovoice clone -native
-openvoice-onnx <dir>` running teacher synth -> ref_enc SE -> vc.onnx
conversion in-process (parallel lines, identity resume with
engine-tagged fingerprint, `.f32` SE cache). Verified on Muĉjo's VM:
ORT 1.32 from the Piper venv, eo-gosia synth 5.98s vs Python Piper
6.01s same text, `go test ./...` green incl. native Piper E2E.
Not yet verified there: vc/ref_enc conversion end-to-end — copy
`vc.onnx` (128MB) + `ref_enc.onnx` (3.26MB) from the training
machine and run `EOVOICE_OPENVOICE_ONNX=<dir> go test -run
TestNativeOpenVoiceConvert ./cmd/eovoice/`. Native clone has no ASR
gate (all lines pass, duration-only metrics): clone on the VM, score
on the training machine. **Wav2Vec2 scorecard + libespeak bridge
landed 2026-12-14 (Muĉjo):** `cmd/eovoice/scorecard.go` ports
`tools/scorecard.py`/`vc_worker._score_single` (EO-ASR CER/conf,
phoneme-ASR PER/r-purity/nPVI, YIN F0 vigor/|dF0|, HPSS clarity,
tempo) over the vendored ORT wrapper — `eovoice score -native`,
`score -wav f -text t`, and `clone -native -score` (CER/clarity gate,
same thresholds); model dirs via `tools/export_wav2vec2_onnx.py`
(`-asr-dir`/`-phoneme-dir`, env `EOVOICE_ASR_DIR`/`EOVOICE_PHONEME_DIR`).
`cmd/eovoice/espeak_bridge_cgo.go` dlopens libespeak-ng directly
(serialized, process-global voice), CLI fallback when unavailable;
bridge output verified identical to CLI on eval sentences.
Remaining: `sweep-tau`/`batch` still drive the Python worker;
FONETIKO/Dutch-ear probes stay Python-only. `sweep-tau`/`distill -exec` likewise
need the worker/trainer machine for end-to-end runs; their routing,
ranking, validation and split logic are unit-tested.

**Audit fixes 2026-12-14 (Muĉjo, post-8b87243):** clone resume is now
gated on `clone-identity.json` (teacher/target/corpus/tau fingerprint;
mismatch or legacy dirs re-render, never score stale audio); sweep tau
dirs/filenames keep full precision, NaN/dupe taus rejected, ranking
weights can't overturn a CER gap, blended targets route on weighted
geometric-mean F0; distill rejects duplicate/traversal ids, checks the
dataset manifest against the license guard, errors on empty val, and
shell-quotes `-exec` placeholders; F0 does parabolic interpolation with
a tight octave guard; spectrogram errors on too-short signals;
phoneme encoder NFD-expands precomposed input and Piper inference
defaults fill absent fields; export `--verify` uses fresh
different-length inputs with distinct src/tgt embeddings and checkpoint
key mismatch fails unless `--allow-partial-checkpoint`.

If you want to push `eovoice` to a **true full-Go** factory that saturates all 16 threads with zero Python overhead at inference time:

1. **Export OpenVoice V2 to ONNX + call from Go (`onnxruntime_go`):** ✅ export verified 2026-12-14 on the training machine (Antigravity): `ref_enc.onnx` max|torch-onnx| ~1e-6 (frames 47/100/163), single runtime-tau `vc.onnx` ~1e-8..1.6e-7 (frames=73, tau 0/0.15/0.25/0.35). Three fixes baked into `tools/export_openvoice_onnx.py`: `dynamo=False` (torch>=2.9 dynamo exporter needs onnxscript, can't trace VITS), registered submodules + `requires_grad_(False)` (grad-tensor constant error), and PosteriorEncoder inlined with explicit `eps [1,192,frames]` + runtime `tau [1]` inputs (deterministic `--verify`, one vc.onnx for every tau, tau=0 valid). Signature: `spec [1,513,frames]`, `spec_len [1]` int64, `sid_src`/`sid_tgt [1,256,1]`, `eps`, `tau` -> `audio [1,1,samples]`; `ref_enc`: `spec_t [1,frames,513]` -> `g [1,256]`. Go tensor builder: `cmd/eovoice/openvoice_onnx.go` (`BuildVCTensors`, seeded eps). Session wrapper: ✅ vendored dlopen wrapper (see progress note above).
2. **Direct Go Piper ONNX runner:** ✅ done (`eovoice synth`, native clone teacher/target legs; libespeak-ng bridge phonemizer with punctuation/ʲ post-processing, CLI fallback).
3. **Add `eovoice sweep-tau` & multi-teacher routing:** ✅ done (F0 measured per teacher via synth+Go autocorr, closest-in-semitones routing, shared SE cache, sweep.json/leaderboard.tsv).
   - Auto-select male/female teacher (`eo-mc_speech`, `eo-darkman`, `eo-kasandra`, `de-thorsten_emotional`) by target F0 median, and sweep `tau ∈ {0.15, 0.25, 0.35}` to pick peak clarity + lowest CER per target voice.
4. **PAS-VITS / Piper distillation launcher (`eovoice distill`):** ✅ dataset prep done (validate/split/filelists/plan, `-exec` opt-in with reviewed `-train-cmd` template); trainer invocation still to wire on the training machine.
   - Take the scorecard-gated `metadata.csv` + `wavs/*.wav` from `eovoice clone` (1–2 h corpus) and orchestrate Piper VITS fine-tuning with external Wav2Vec2 alignment (`docs/ZERO-SHOT-CC0.md`) so the cloned voice compiles down to a single 15–60 MB stock Piper `.onnx`.
5. **Quick note on `kredu-min-sinjorino` alphabet video (`v0.2.1`):**
   - Hardened `--pad-short` is already pushed to `kredu-min-sinjorino` `master` (`a2b1242`, strict single-word guard + 50% duration sanity gate + 15 ms cosine fades).
   - For the letter chains (`"A, bo, co, ĉo..."` and the 28-letter finale), switch commas to periods (`"A. Bo. Co. Ĉo."`) or splice the single-letter clips with a ~200 ms beat gap so Piper stops compressing 28 letters into `4.7s` (`0.16s/letter`).
