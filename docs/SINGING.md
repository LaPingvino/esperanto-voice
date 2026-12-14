# Singing with eovoice (`eovoice sing`)

Added 2026-12-14. No singing model, no retraining, no new downloads:
the existing Piper voices sing by imposing a score on them.

## How it works

```
score (syllable, note, beats)
  -> Piper synth per syllable (pad-short carrier, so isolated syllables
     don't sigh; cached per distinct syllable)
  -> measure the syllable's median F0 (autocorrelation, dsp.go)
  -> resample pitch-shift to the written note
  -> WSOLA time-stretch to the written duration (pitch preserved)
  -> delayed vibrato + sung envelope
  -> optional synthesized chord backing (pad + bass, no samples)
```

This is a vocoder in the classic sense: the Piper voice supplies
formants/timbre, the score imposes pitch and rhythm. It is **not** SVS
(DiffSinger/SoulX-Singer): there is no singing acoustic model, so
phrasing, breath and vowel colour on long notes are approximated by
WSOLA + vibrato + envelope, not learned.

## Use

```sh
# Built-in demo: La Espero, first stanza (Zamenhof text, public domain;
# Menu de Ménil melody 1909, G major, pickup + 8 bars, 40 syllables).
# Transpose so the melody sits near the voice's speaking F0:
eovoice sing -voice eo-gosia-medium.onnx     -transpose -5  -out la-espero.wav
eovoice sing -voice eo-mc_speech-medium.onnx -transpose -12 -out la-espero.wav

# Your own score:
eovoice sing -voice eo-gosia-medium.onnx -score song.txt -tempo 92 -out song.wav
```

Flags: `-tempo` (bpm, default 92), `-transpose` (semitones),
`-backing` (chord gain, 0 = a cappella, default 0.35),
`-vibrato` (cents, default 35), `-speaker-id`, `-ort-lib`, `-threads`.

### Transpose guidance

Resample pitch-shifting moves formants with pitch. Keep the melody
within about a fifth of the voice's speaking F0 or it chipmunks/growls
(the same metallic failure as naive Zamenhof pitch-shifting).
La Espero as written spans B3–D5: `-5` puts it at F#3–A4 for a female
voice (~200 Hz), `-12` at B2–D4 for a male voice (~115 Hz). The shift
ratio is clamped to 0.4–2.6 per syllable (in-tune beats formant
purity on melodic peaks; transpose so peaks stay below ~2x).

## Score format

One event per line; `#` comments.

```
@chord G3 maj 4     # chord at current position (maj|min|7), no time advance
En  D4 0.75         # syllable, note name (or MIDI number), beats
la  D4 0.25
-   -  1            # rest
mon 62 1
```

Syllables are synthesized as isolated fragments, so write them as they
should sound (`mon`, `don`, `ĝi`), not as orthographic chunks that need
the next syllable to pronounce. Esperanto's phonemic spelling makes
this mostly mechanical.

## Limits / next steps

- Sixteenth-note syllables at march tempo are ~160 ms: consonant
  clusters get rushed. Slower tempo helps intelligibility.
- Identical syllables reuse cached audio (same timbre every time);
  vibrato phase varies per note, but a repeated word still sounds
  stamped. Synthesizing per occurrence would fix that at ~3x cost.
- Long held vowels are WSOLA loops of a spoken vowel: intelligible and
  in tune, not a trained singer's sustain.
- The clean upgrade path stays: record/commission 1–2 h of consented
  Esperanto singing -> DiffSinger acoustic model (Apache-2.0 code) +
  own NSF/pc-ddsp vocoder -> first CC-BY Esperanto singing voicebank.
  `eovoice sing`'s score format and CLI would carry over; only the
  pitch-shift stage would be replaced. See the FLOSS vocoder research
  notes (2026-12-14) for the licence analysis: ready-made singing
  vocoder weights (OpenVPI PC-NSF-HiFiGAN) are CC BY-NC-SA, fine for
  making songs, not shippable in the CC0/CC-BY pack.
