# Antigravity handoff — voice improvement (2026-12-14)

Read `docs/VOICE-IMPROVEMENT-PLAN.md` first. This file is the
short, executable version so local work starts immediately.

## Already done on Muĉjo's VM (don't redo)
- Alphabet eval set: `eval/alfabeto.txt` (66 lines: 28 isolated
  letter names, 28 letter+word, 6 minimal pairs, 4 spelling groups).
- Config sweep script: `tools/config_sweep.py` — grid
  noise_scale {0.2,0.35,0.5} × noise_w {0.6,0.8,1.0} ×
  length {0.95,1.0,1.05}, gosia+darkman, alfabeto+sentences,
  acoustic proxies (duration/RMS/F0-swing) + pad-and-trim probe.
  Results: `docs/SWEEP-RESULTS-2026-12-14.md` (when present).
- Verdict so far: eo-gosia leads/teaches (CER 1.9%), eo-darkman
  repeats/dialogue. Intonation (F0 swing) is the gap, not accuracy.

## Local machine: do in this order
1. Verify iGPU stack: `rocminfo` (AMD) or `sycl-ls` (Intel);
   PyTorch device visible? ONNX Runtime providers? Note result
   at top of your report. CPU fallback is acceptable.
2. Run `tools/scorecard.py` on gosia/darkman with
   `eval/alfabeto.txt` for per-letter CER (the VM sweep only
   measured acoustic proxies — CER gate is still yours).
3. Pick per-voice config optima from sweep + scorecard; bake
   into `tools/make_eo_config.py` defaults per base voice.
4. Pad-and-trim short utterances in the TTS wrapper; re-score
   alfabeto; gate: darkman letter CER approaches gosia's.
5. Only if F0 swing still <9 st: PAS-VITS intonation polish
   (dp + pitch-axis enc_p, gosia first). Gates: CER regression
   ≤0.3 pt, F0 ≥9.5 st, clarity ≥0 dB. Roll back on failure.
   Never full-retrain on small data (MAS hole, CER 3%→20-26%).
6. Report back: stack, per-letter CER table, chosen configs,
   gate results, exact commands. Commit to a branch, don't
   overwrite main without Joop.
