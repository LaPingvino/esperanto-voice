# esperanto-voice

Open, natural-sounding Esperanto speech — for screen readers, learning apps,
and anyone else — built only from freely licensed data.

Today the only freely licensed Esperanto voice is espeak-ng: intelligible,
but robotic. The good neural voices that speak Esperanto (OmniVoice and
friends) carry non-commercial licenses inherited from their training data.
Esperanto is unusually well placed to fix this: its spelling is phonemic and
its stress is fixed, so a small model fine-tuned on a little clean audio can
go a long way.

## Goals

1. **A Piper voice for Esperanto** (`eo` doesn't exist in
   [piper-voices](https://huggingface.co/rhasspy/piper-voices) yet). Piper runs
   faster than real time on a CPU and plugs into NVDA, Orca/speech-dispatcher
   and Home Assistant, so one voice helps many projects at once.
2. **Every input and tool open**: public-domain or CC0 audio, a CC BY base
   checkpoint, MIT/Apache tooling — so the result can be released as
   CC BY 4.0 and packaged anywhere.
3. **Fast iteration over big data**: a `go test`-style harness scores every
   experiment in about a minute, so changes are judged by numbers, not hope.
4. **Speech recognition alongside**: the same aligned data serves ASR
   (e.g. pronunciation practice in [esperanto-kurso.net](https://esperanto-kurso.net)).

## Layout

| path | what |
|---|---|
| `tools/prepare_librivox.py` | Cut a LibriVox audiobook + Gutenberg text into sentence clips (CTC segmentation with an Esperanto wav2vec2 model). Unread text, like exercise questions, is dropped by confidence. |
| `tools/evaltest.py` | Regression harness: synthesize the test sentences, transcribe with Esperanto ASR, report per-case character error rate (CER) as PASS/FAIL. |
| `tools/scorecard.py` | 9-axis scorecard calibrated against 5 fluent human speakers: CER, PER, ASR confidence, alveolar `r` purity, clarity (anti-haze), vigor (`F0 90–10`), smoothness (`|dF0|`), tempo (`syll/s`), syllable rhythm (`nPVI`), plus optional FONETIKO & Dutch-ear `h`/`ĥ` probes. |
| `cmd/eovoice/` | Consolidated zero-dependency Go CLI (`adapt`, `clone`, `score`, `menu`, `batch`, `phonemes`, `sweep-tau`, `distill`, `sing`): active-IPA adaptation with multi-ID diacritics + license guard, MIT OpenVoice V2 reference-voice cloning / worst-fit rescue, parallel worker pools, and pure-Go WAV menu stitching. |
| `tools/vc_worker.py` | Persistent JSONL worker for `eovoice` wrapping Piper TTS, MIT OpenVoice V2 `ToneColorConverter`, and the 9-axis Wav2Vec2 scorecard. |
| `tools/make_eo_config.py` | Turn a freely licensed European Piper `.onnx.json` (`pl`, `cs`, `sl`, `de`, `nl`, `ca`, `uk`, `ro`, `hu`, `bg`, `es`) into a zero-training stock-Piper Esperanto voice via active-IPA symbol aliases and multi-ID diacritic expansions. |
| `tools/experiment.py` | One iteration as one command: subset → fine-tune from the CC BY base → export ONNX → test → one row in `results.tsv`. |
| `tools/select_coverage.py` | Pick the N minutes of clips that cover the most phonemes and phoneme pairs (text only). 5 min this way covers 438/481 units vs 344 for "the first 5 minutes". |
| `tools/seed_embeddings.py` | Text-only model surgery: start sounds English never trained (trill `r`, glide `ʲ`, `x`) from their nearest English neighbours. |
| `tools/eval_alfabeto.py` | Alphabet & short-utterance regression gate (28 isolated letter names, letter+word pairs, minimal pairs, spelling sequences) with optional `--pad-mode` carrier-and-trim benchmarking. |
| `eval/sentences.txt` | Held-out test sentences covering every accented letter and stress pattern. |
| `eval/alfabeto.txt` | 66-line alphabet, letter+word, minimal-pair (`c/ĉ, g/ĝ, h/ĥ, j/ĵ, s/ŝ, u/ŭ`), and spelling test set. |
| `espeak-ng/eo-glide-onset.patch` | *Experimental, not proposed upstream.* Makes `j`/`ŭ` before a vowel a syllable onset (`lerne-jo`) instead of a glide (`lernej-o`). Both occur in real speech, so this is a style choice, not a bug fix. |
| `eval/sample-vc-batch.json` | Example declarative batch manifest for `eovoice batch` mixing zero-training `adapt` and MIT OpenVoice V2 `clone` jobs. |
| `docs/EOVOICE-HANDOFF.md` | Architecture, active-IPA & MIT OpenVoice V2 rescue benchmarks, quick-start commands, and full-Go roadmap for Muĉjo. |
| `docs/SOURCES.md` | Every data source, model and license used or considered. |
| `docs/ZERO-SHOT-CC0.md` | Zero-training CC0 Slavic / `rdh` Piper voice benchmarks, 5-human Esperanto calibration band, Phase-2 per-voice optima, and reproduction recipe. |
| `docs/SINGING.md` | `eovoice sing`: Piper voices sing a syllable/note/beats score (built-in La Espero) via per-syllable synth + F0-measured pitch shift + WSOLA time-stretch + vibrato + synthesized chord backing. No singing model, no retraining. |
| `docs/SCREEN-READERS.md` | Copy-paste setup for Linux `speech-dispatcher`/Orca, Windows NVDA, Home Assistant, voice selection guide, and upstream `piper-voices` packaging checklist. |
| `docs/WORKING-WITH-AN-LLM.md` | How this project used a coding agent effectively — lessons for similar work. |

## The test harness

```sh
python tools/evaltest.py -v espeak                      # the baseline
python tools/evaltest.py espeak piper:eo-voice.onnx     # compare voices
```

```
--- FAIL: espeak/10 (CER 21.4%)
    want: la ĥoro kantis ĵaŭde vespere en la preĝejo
    got:  la ĵolo kantis laŭde mezreme en apreĝejo
FAIL  espeak                                   CER 10.0%  8/16 passed
```

CER measures intelligibility, not naturalness: it's the gate every change has
to pass, and listening decides between voices that pass it.

## Baseline

| voice | CER | PER | passed |
|---|---:|---:|---:|
| espeak-ng 1.52 (`-v eo`) | 10.0% | — | 8/16 |
| Piper English `_base_model` untrained on Esperanto | 45.5% | — | 0/16 |
| Piper fine-tuned on 4.9 min of *Karlo* (`v0.1`, 3 h CPU) | 6.4% | 17.8% | 12–14/16 |
| **CC0 Polish `pl_PL-darkman-medium` + `make_eo_config.py` (zero training)** | **3.1%** | **10.5%** | **15–16/16** |
| **CC0 Polish `pl_PL-mc_speech-medium` + `make_eo_config.py` (zero training)** | **2.7%** | **8.2%** | **16/16** |
| **CC BY 4.0 Polish `pl_PL-gosia-medium` + `make_eo_config.py` (zero training)** | **1.9%** | **8.4%** | **16/16** |

See [docs/ZERO-SHOT-CC0.md](docs/ZERO-SHOT-CC0.md) for the full 9-axis benchmark
and the 5-human Esperanto calibration band.

Typical espeak failures: *Esperanto* heard as "espemanco", *ĵaŭde* as
"laŭde", *vespere* as "mezreme" — the confusions a learner hears too.

## Status

Active (December 2026). Zero-training config adaptation of OHF-Voice's
Slavic / `rdh`- and `hifi_tts_92`-based Piper voices now hits 1.9%–3.5% CER (16/16 passed) with
pure alveolar `r`, native `h`/`ĥ`/`ĵ`/`ŝ`/affricates, and stock Piper
compatibility. Next focus: improving sentence intonation/vigor and integrating
the cast into a rewritten Esperanto movie pipeline.

## License

Code: MIT. Test sentences and documentation: CC0. Trained voices will carry
the licenses of their inputs (see `docs/SOURCES.md`) — the aim is CC BY 4.0.

Adapted voices keep the licence of their upstream weights: `rdh`-based voices
(Darkman, MC Speech, Thorsten, Mihai, Imre) are CC0; Mykyta is Apache-2.0;
Kasandra and Artur are CC BY 4.0. Gosia, Jirka and Nathalie are CC BY 4.0: fine-tuned by OHF-Voice from the Piper `hifi_tts_92` base model, trained on Hi-Fi TTS (Bakhturina et al., 2021; [OpenSLR 109](https://www.openslr.org/109/), CC BY 4.0), reader 92 (Cori Samuel, LibriVox).
