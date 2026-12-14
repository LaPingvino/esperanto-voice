#!/usr/bin/env python3
"""Alphabet & short-utterance evaluation gate for Esperanto Piper voices.

Evaluates isolated 28 Esperanto letter names, letter+word pairs, minimal pairs
(c/ĉ, g/ĝ, h/ĥ, j/ĵ, s/ŝ, u/ŭ), and spelling sequences using BOTH phoneme ASR
(wav2vec2-lv-60-espeak-cv-ft, primary gate for 1-syllable names) and EO-ASR
(cpierse/wav2vec2-large-xlsr-53-esperanto).

Also supports short-utterance pad-and-trim wrappers (--pad-mode) to benchmark
Phase 1 fixes directly against raw synthesis:
  - none           : raw synthesis
  - punc           : cheap punctuation padding (", <text>.") — zero extra ASR/trim
  - carrier_energy : synthesize in a carrier sentence ("La litero. <text>. Bone.")
                     and slice the middle spoken island by silence/energy valleys
  - carrier_align  : synthesize in a carrier sentence and slice the exact target
                     phoneme span via Wav2Vec2 forced alignment (upper bound)

Usage:
    eval_alfabeto.py piper:eo-gosia-medium.onnx piper:eo-darkman-medium.onnx
    eval_alfabeto.py --pad-mode carrier_energy -v piper:eo-darkman-medium.onnx
"""

import argparse
import os
import sys
import time

import librosa
import numpy as np
import torch
import torchaudio.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaltest as E  # noqa: E402


def load_sections(path):
    sections = []
    cur = None
    for raw in open(path, encoding="utf-8"):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            cur = s.lstrip("#").strip()
            continue
        if cur is not None:
            sections.append((cur, s))
        else:
            # Auto-classify plain lines (compatible with Muse's 66-line eval/alfabeto.txt)
            stripped = s.rstrip(".!?")
            if "," not in stripped and " " not in stripped and len(stripped) <= 4:
                sec = "letters"
            elif stripped.count(",") >= 3:
                sec = "spelling"
            elif " kaj " in stripped.lower():
                sec = "minimal"
            else:
                sec = "pairs"
            sections.append((sec, s))
    return sections


def trim_silence(y, sr, top_db=36, pad_ms=25):
    if len(y) < 32:
        return y
    yt, idx = librosa.effects.trim(y, top_db=top_db)
    if len(yt) < 32:
        return y
    p = int(sr * pad_ms / 1000.0)
    return y[max(0, idx[0] - p):min(len(y), idx[1] + p)]


def synth_raw(voice, text, sc):
    chunks = [c.audio_float_array for c in voice.synthesize(text, syn_config=sc)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)


def synth_carrier_energy(voice, text, sc, sr):
    """Synthesize short 1-word/short text inside ONE full-sentence double-comma
    carrier ('La vorto estas, , <text>, , kaj tio sufiĉas.') and slice strictly
    between the two widest silence valleys surrounding <text>.
    Zero ASR, zero librosa needed — pure numpy RMS (~60-90ms, screen-reader ready!)."""
    inner = text.strip().rstrip(".!?")
    carrier = f"La vorto estas, , {inner}, , kaj tio sufiĉas."
    y = synth_raw(voice, carrier, sc)
    if len(y) < int(0.5 * sr):
        return synth_raw(voice, text, sc)

    win = max(16, int(0.012 * sr))
    hop = max(8, int(0.005 * sr))
    n_fr = max(1, (len(y) - win) // hop + 1)
    idx = np.arange(win)[None, :] + np.arange(n_fr)[:, None] * hop
    rms = np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-5:
        return synth_raw(voice, text, sc)

    active = np.where(rms > peak * 0.04)[0]
    if len(active) < 20:
        return synth_raw(voice, text, sc)
    a0, a1 = int(active[0]), int(active[-1])
    span = max(1, a1 - a0)

    silent = rms[a0:a1 + 1] < (peak * 0.05)
    valleys = []
    i = 0
    m = len(silent)
    while i < m:
        if silent[i]:
            j = i
            while j < m and silent[j]:
                j += 1
            if (j - i) >= 4:
                mid_frac = (0.5 * (i + j)) / span
                valleys.append((a0 + i, a0 + j, j - i, mid_frac))
            i = j
        else:
            i += 1

    # Left comma sits in ~[0.24, 0.56] of active span; right comma sits after it in ~[v_left+100ms, 0.84]
    left_cands = [v for v in valleys if 0.24 <= v[3] <= 0.56]
    if left_cands:
        v_left = max(left_cands, key=lambda v: v[2])
        min_right_fr = v_left[1] + int(0.10 / (hop / sr))
        right_cands = [v for v in valleys if v[0] >= min_right_fr and v[3] <= 0.84]
        if right_cands:
            v_right = max(right_cands, key=lambda v: v[2])
            pad = int(0.025 * sr)
            s0 = max(0, v_left[1] * hop - pad)
            s1 = min(len(y), v_right[0] * hop + win + pad)
            if s1 - s0 >= int(0.08 * sr):
                return y[s0:s1]

    return synth_raw(voice, text, sc)


def synth_carrier_align(voice, text, sc, sr, espeak, ph_proc, ph_asr, ph_tok):
    """Gold-standard upper bound: synthesize in carrier phrase and slice exact
    target phoneme span via speaker-independent Wav2Vec2 forced alignment."""
    prefix = "La vorto estas"
    suffix = "kaj tio sufiĉas."
    carrier = f"{prefix}, {text}, {suffix}"
    y = synth_raw(voice, carrier, sc)
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y

    def to_w2v_ids(txt):
        seqs = espeak.phonemize("eo", txt)
        out = []
        for sub in seqs:
            for s in sub:
                if s in " ,.?!;ˈˌ":
                    continue
                cand = "r" if s == "ɾ" else ("ɡ" if (s == "ɡ" and "ɡ" in ph_tok) else ("g" if s == "ɡ" else s))
                if cand in ph_tok:
                    out.append(ph_tok[cand])
        return out

    id_pre = to_w2v_ids(prefix)
    id_tgt = to_w2v_ids(text)
    id_suf = to_w2v_ids(suffix)
    all_ids = id_pre + id_tgt + id_suf
    if not id_tgt:
        return trim_silence(y, sr)

    with torch.no_grad():
        lp = ph_asr(ph_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.log_softmax(-1)
        if lp.shape[1] < len(all_ids) + 4:
            return trim_silence(y, sr)
        al, sc_al = F.forced_align(lp, torch.tensor([all_ids]), blank=0)
    spans = F.merge_tokens(al[0], sc_al[0].exp(), blank=0)
    if len(spans) != len(all_ids):
        return trim_silence(y, sr)

    i0 = len(id_pre)
    i1 = i0 + len(id_tgt) - 1
    # 50 Hz frames -> 20ms/frame; give 45ms lead & 85ms release so consonants & vowels aren't clipped
    t_start = max(0.0, spans[i0].start * 0.020 - 0.045)
    t_end = min(len(y) / sr, (spans[i1].end + 1) * 0.020 + 0.085)
    seg = y[int(t_start * sr):int(t_end * sr)]
    return seg if len(seg) > int(0.08 * sr) else trim_silence(y, sr)


def synth_with_mode(voice, text, sc, sr, mode, espeak, ph_proc, ph_asr, ph_tok, short_max=10):
    # Only pad short single-clause utterances (<= short_max chars, no internal commas)
    if mode == "none" or len(text) > short_max or "," in text:
        return synth_raw(voice, text, sc)
    if mode == "punc":
        return trim_silence(synth_raw(voice, f"... {text} ...", sc), sr)
    if mode == "comma":
        return trim_silence(synth_raw(voice, f", {text},", sc), sr)
    if mode == "carrier_energy":
        return synth_carrier_energy(voice, text, sc, sr)
    if mode == "carrier_align":
        return synth_carrier_align(voice, text, sc, sr, espeak, ph_proc, ph_asr, ph_tok)
    raise ValueError(f"unknown pad mode: {mode}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("voices", nargs="+", help="piper:<path.onnx> (one or more)")
    ap.add_argument("--cases", default=os.path.join(HERE, "..", "eval", "alfabeto.txt"))
    ap.add_argument("--pad-mode", default="none",
                    choices=["none", "punc", "comma", "carrier_energy", "carrier_align"])
    ap.add_argument("--short-max", type=int, default=10,
                    help="apply pad-mode to single-clause texts with len <= short-max (default 10)")
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--length-scale", type=float, default=None)
    ap.add_argument("--noise-w", type=float, default=None)
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print every mismatched letter/item with want vs got IPA")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        from piper_tts import PiperVoice, SynthesisConfig
        from piper_tts.phonemize_espeak import EspeakPhonemizer
    except ImportError:
        from piper import PiperVoice, SynthesisConfig
        from piper.phonemize_espeak import EspeakPhonemizer

    items = load_sections(args.cases)
    espeak = EspeakPhonemizer()
    want_p = [E.phone_norm("".join("".join(s) for s in espeak.phonemize("eo", txt))) for _, txt in items]

    eo_proc = Wav2Vec2Processor.from_pretrained(E.ASR_MODEL)
    eo_asr = Wav2Vec2ForCTC.from_pretrained(E.ASR_MODEL).eval()
    ph_proc = Wav2Vec2Processor.from_pretrained(E.PHONEME_MODEL)
    ph_asr = Wav2Vec2ForCTC.from_pretrained(E.PHONEME_MODEL).eval()
    ph_tok = ph_proc.tokenizer.get_vocab()

    print(f"pad-mode={args.pad_mode} (short_max={args.short_max})")
    print(f"{'voice':26s} | {'28-let PER':>10s} {'exact':>6s} | {'pairs PER':>9s} {'min PER':>7s} {'spell':>6s} | {'all CER':>7s} {'all PER':>7s} | {'ms/lt':>5s}")
    print("-" * 102)

    for spec in args.voices:
        kind, _, path = spec.partition(":")
        if kind != "piper":
            sys.exit(f"expected piper:<onnx>, got {spec!r}")
        v = PiperVoice.load(path)
        sr = v.config.sample_rate
        sc = SynthesisConfig(
            noise_scale=args.noise_scale if args.noise_scale is not None else v.config.noise_scale,
            length_scale=args.length_scale if args.length_scale is not None else v.config.length_scale,
            noise_w_scale=args.noise_w if args.noise_w is not None else v.config.noise_w_scale,
        )

        sec_pe = {}
        sec_pl = {}
        let_exact = 0
        let_total = 0
        let_ms = []
        tot_ce = tot_cl = tot_pe = tot_pl = 0
        misses = []

        for idx, (sec, txt) in enumerate(items):
            t0 = time.perf_counter()
            y = synth_with_mode(v, txt, sc, sr, args.pad_mode, espeak, ph_proc, ph_asr, ph_tok, args.short_max)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if sec == "letters":
                let_ms.append(dt_ms)

            # Pad 80ms silence on both sides for Wav2Vec2 CTC decoding stability
            pad80 = np.zeros(int(0.08 * sr), dtype=np.float32)
            yp = np.concatenate([pad80, y, pad80])
            y16 = librosa.resample(yp, orig_sr=sr, target_sr=16000) if sr != 16000 else yp
            with torch.no_grad():
                ehyp = eo_proc.batch_decode(
                    eo_asr(eo_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
                )[0]
                phyp = ph_proc.batch_decode(
                    ph_asr(ph_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
                )[0]

            wp = want_p[idx]
            gp = E.phone_norm(phyp)
            pe = E.edit_distance(wp, gp)
            pl = max(1, len(wp))
            ce = E.edit_distance(E.norm(txt), E.norm(ehyp))
            cl = max(1, len(E.norm(txt)))

            sec_pe[sec] = sec_pe.get(sec, 0) + pe
            sec_pl[sec] = sec_pl.get(sec, 0) + pl
            tot_pe += pe
            tot_pl += pl
            tot_ce += ce
            tot_cl += cl

            if sec == "letters":
                let_total += 1
                if pe == 0:
                    let_exact += 1
                else:
                    misses.append((txt, wp, gp, ehyp))
            elif args.verbose and (pe / pl) > 0.15:
                misses.append((f"[{sec}] {txt}", wp, gp, ehyp))

        def pct(sec):
            return sec_pe.get(sec, 0) / max(1, sec_pl.get(sec, 1))

        label = os.path.basename(path)[:26]
        print(
            f"{label:26s} | {pct('letters'):10.1%} {let_exact:2d}/{let_total:<2d}  | "
            f"{pct('pairs'):9.1%} {pct('minimal'):7.1%} {pct('spelling'):6.1%} | "
            f"{tot_ce/tot_cl:7.1%} {tot_pe/tot_pl:7.1%} | {np.mean(let_ms):5.0f}",
            flush=True,
        )
        if args.verbose and misses:
            for item_txt, wp, gp, ehyp in misses:
                print(f"    MISS {item_txt:22s} | IPA want={wp!r:10s} got={gp!r:14s} | EO={ehyp!r}")


if __name__ == "__main__":
    main()
