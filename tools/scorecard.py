#!/usr/bin/env python3
"""9-axis Esperanto voice scorecard calibrated against real fluent speakers.

Beyond CER and PER, this measures the failure modes that ASR error rate alone
misses: vocal haze (harmonic-to-residual clarity), flat/emotionless delivery
(F0 90-10 pitch swing), espeak-like pitch micro-wiggles (|dF0| smoothness),
rushed tempo (syllables/sec), non-Esperanto stress-timed rhythm (syllable nPVI),
English-r bleed (alveolar r/ɾ vs approximant ɹ/ɚ), and FONETIKO edge cases
(h, ĥ, ĵ, c/ĉ/ĝ, hiatus, double consonants).

Human Esperanto reference band (5 speakers: Claude Piron, TEJO Charlotte,
TEJO Roterdamo, Oz narrator, Esperanto Senlime):
  - Vigor (F0 90-10): 10.3 – 16.2 semitones
  - Smoothness (|dF0|): 0.09 – 0.16 st/10ms (lower = smoother, less espeak-like)
  - Tempo (speech):    3.5 –  6.0 syll/s (sweet spot 4.5 – 5.8)
  - Rhythm (nPVI):    34.7 – 42.3 (syllable-timed; stress-timed English ~55-70)
  - Clarity (HPSS):   > -1.0 dB (clean voices +1.5 to +5.3 dB)
  - EO-ASR conf:      >= 0.975
  - Alveolar r:       > 95% r/ɾ vs ɹ/ɚ (humans: 119 : 1)

Usage:
    scorecard.py piper:voice.onnx [piper:other.onnx ...]
    scorecard.py --fonetiko piper:voice.onnx
    scorecard.py --speaker-id 218 --length-scale 1.12 piper:voice.onnx
"""

import argparse
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaltest as E  # noqa: E402

NL_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-dutch"

FONETIKO_PROBES = [
    ("ĵ",        "Ĵaŭde la ĵurnalisto ĵetis aĵojn en la ĝardenon."),
    ("h words",  "Hodiaŭ la homoj havas horloĝon hejme kaj helpas la hundon."),
    ("ĥ words",  "La ĥoro kantis pri ĥaoso, eĥo, ĥemio, monaĥo kaj arĥitekturo."),
    ("c/ĉ/ĝ/sc", "Ĉiu civitano scias pri la ĝusta decido de la ĉefurbo."),
    ("hiatus",   "Kiel vi fartas hodiaŭ? Tiu ĉi libro estas tre bona."),
    ("doubles",  "La mallonga vojo ekkomencis kaj la knabo ekkuris."),
]
H_SENT = "Hejmo, horo, havas, hundo, helpo, heroo, hela, hieraŭ."
H_TPL  = "#eimo #oro #avas #oendo #elpo #eroo #ela #ierau"
X_SENT = "Ĥoro, ĥaoso, eĥo, ĥemio, monaĥo, ĥino."
X_TPL  = "#oro #aoso e#o #emio mona#o #ino"
NL_VAR = ["h", "g", "ch", "k", "s", "f", "v", ""]


VOWEL_CHARS = set("aeiouɛɔɪʊəɨʉɯyøœæɑɒʌ")


def syllable_intervals_from_ids(ph_ids, id2tok):
    """Inter-vowel syllable beat intervals (ms) from 50 Hz phoneme CTC frame IDs."""
    vc, in_v, s0 = [], False, 0
    for fi, tid in enumerate(ph_ids):
        tok = id2tok.get(tid, "")
        is_v = bool(tok) and any(c in VOWEL_CHARS for c in tok) and tok not in ("<pad>", "|", "<s>", "</s>", "<unk>")
        if is_v:
            if not in_v:
                s0 = fi
                in_v = True
        elif tid != 0 and in_v:
            vc.append(0.5 * (s0 + fi))
            in_v = False
    if in_v:
        vc.append(0.5 * (s0 + len(ph_ids)))
    return [(b - a) * 20.0 for a, b in zip(vc, vc[1:]) if 70.0 <= (b - a) * 20.0 <= 480.0]


def acoustics(y, sr, n_syllables):
    y = y.astype(np.float32)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    pause_frac = 1.0 - float(np.mean(rms > (np.max(rms) + 1e-8) * 0.06))
    intervals = librosa.effects.split(y, top_db=28)
    ys = np.concatenate([y[a:b] for a, b in intervals]) if len(intervals) else y
    hop10 = int(sr * 0.01)
    f0 = librosa.yin(ys, fmin=65, fmax=420, sr=sr, frame_length=1024, hop_length=hop10)
    rs = librosa.feature.rms(y=ys, frame_length=1024, hop_length=hop10)[0]
    m = min(len(f0), len(rs))
    vm = (rs[:m] > np.max(rs) * 0.1) & (f0[:m] > 70) & (f0[:m] < 400)
    f0v = f0[:m][vm] if vm.sum() > 5 else np.array([150.0])
    st = 12.0 * np.log2(f0v / np.median(f0v))
    p9010 = float(np.percentile(st, 90) - np.percentile(st, 10))
    # 10ms F0 micro-wiggle smoothness |dF0| within contiguous voiced segments (outlier-capped at 4 st)
    d1 = []
    i = 0
    while i < m:
        if vm[i]:
            j = i
            while j < m and vm[j]:
                j += 1
            if j - i >= 6:
                seg_st = 12.0 * np.log2(f0[i:j] / 120.0)
                df = np.abs(np.diff(seg_st))
                d1.extend(df[df < 4.0])
            i = j
        else:
            i += 1
    df0 = float(np.mean(d1)) if d1 else 0.0
    yh, _ = librosa.effects.hpss(ys[:min(len(ys), 18 * sr)])
    clr = 10.0 * np.log10(np.sum(yh ** 2) / (np.sum((ys[:len(yh)] - yh) ** 2) + 1e-12))
    speech_dur = max((len(y) / sr) * (1.0 - pause_frac), 0.5)
    return p9010, df0, n_syllables / speech_dur, clr


def nl_ctc(nl_proc, nl_asr, nl_tok, y, sr, tpl, ref):
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    with torch.no_grad():
        lp = nl_asr(nl_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.log_softmax(-1)[0]
    parts = tpl.split("#")
    n = len(parts) - 1
    P = np.zeros((n, len(NL_VAR)))
    for i in range(n):
        ls = []
        for vv in NL_VAR:
            txt = "".join(parts[j] + (vv if j == i else ref) for j in range(n)) + parts[-1]
            ids = torch.tensor([nl_tok["|" if c == " " else c] for c in txt])
            loss = torch.nn.functional.ctc_loss(
                lp[:, None], ids[None], torch.tensor([lp.shape[0]]),
                torch.tensor([len(ids)]), blank=0, reduction="sum",
            ).item()
            ls.append(-loss)
        P[i] = np.exp(np.array(ls) - max(ls))
        P[i] /= P[i].sum()
    return dict(zip(NL_VAR, P.mean(0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("voices", nargs="+", help="piper:<path.onnx> (one or more)")
    ap.add_argument("--cases", default=os.path.join(HERE, "..", "eval", "sentences.txt"))
    ap.add_argument("--speaker-id", type=int, default=None)
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--length-scale", type=float, default=None)
    ap.add_argument("--noise-w", type=float, default=None)
    ap.add_argument("--fonetiko", action="store_true",
                    help="also run FONETIKO edge-case probes and Dutch-ear h/ĥ check")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        from piper_tts import PiperVoice, SynthesisConfig
        from piper_tts.phonemize_espeak import EspeakPhonemizer
    except ImportError:
        from piper import PiperVoice, SynthesisConfig
        from piper.phonemize_espeak import EspeakPhonemizer

    cases = [l.strip() for l in open(args.cases, encoding="utf-8") if l.strip() and not l.strip().startswith("#")]
    espeak = EspeakPhonemizer()
    want_p = [E.phone_norm("".join("".join(s) for s in espeak.phonemize("eo", c))) for c in cases]

    eo_proc = Wav2Vec2Processor.from_pretrained(E.ASR_MODEL)
    eo_asr = Wav2Vec2ForCTC.from_pretrained(E.ASR_MODEL).eval()
    ph_proc = Wav2Vec2Processor.from_pretrained(E.PHONEME_MODEL)
    ph_asr = Wav2Vec2ForCTC.from_pretrained(E.PHONEME_MODEL).eval()
    ph_id2tok = {v: k for k, v in ph_proc.tokenizer.get_vocab().items()}
    nl_proc = nl_asr = nl_tok = None
    if args.fonetiko:
        nl_proc = Wav2Vec2Processor.from_pretrained(NL_MODEL)
        nl_asr = Wav2Vec2ForCTC.from_pretrained(NL_MODEL).eval()
        nl_tok = nl_proc.tokenizer.get_vocab()

    print(f"{'voice':30s} | {'CER':>5s} {'PER':>5s} {'pass':>5s} | {'F0-9010':>7s} {'|dF0|':>5s} {'Speed':>6s} {'nPVI':>4s} {'Clr dB':>6s} {'conf':>5s} | {'r/ɾ:ɹ':>6s}")
    print("-" * 107)

    for spec in args.voices:
        kind, _, path = spec.partition(":")
        if kind != "piper":
            sys.exit(f"expected piper:<onnx>, got {spec!r}")
        v = PiperVoice.load(path)
        sr = v.config.sample_rate
        sc = SynthesisConfig(
            speaker_id=args.speaker_id,
            noise_scale=args.noise_scale if args.noise_scale is not None else v.config.noise_scale,
            length_scale=args.length_scale if args.length_scale is not None else v.config.length_scale,
            noise_w_scale=args.noise_w if args.noise_w is not None else v.config.noise_w_scale,
        )

        def synth(txt):
            chunks = [c.audio_float_array for c in v.synthesize(txt, syn_config=sc)]
            return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)

        te = tl = pe = pl = ok = 0
        wavs, confs, syll_ivs, rc = [], [], [], [0, 0]
        for i, c in enumerate(cases):
            y = synth(c)
            wavs.append(y)
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
            with torch.no_grad():
                eo_o = eo_asr(eo_proc(y16, sampling_rate=16000, return_tensors="pt").input_values)
                ep = eo_o.logits.softmax(-1)[0]
                tp, tid = ep.max(-1)
                if (tid != 0).any():
                    confs.append(float(tp[tid != 0].mean().item()))
                hyp = eo_proc.batch_decode(tid.unsqueeze(0))[0]
                ph_ids = ph_asr(ph_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
                phyp = ph_proc.batch_decode(ph_ids)[0]
                syll_ivs.extend(syllable_intervals_from_ids(ph_ids[0].tolist(), ph_id2tok))
            err = E.edit_distance(E.norm(c), E.norm(hyp))
            ln = len(E.norm(c))
            te += err
            tl += ln
            ok += (err / max(1, ln)) <= 0.10
            pe += E.edit_distance(want_p[i], E.phone_norm(phyp))
            pl += len(want_p[i])
            for ch in phyp:
                if ch in "rɾ":
                    rc[0] += 1
                elif ch in "ɹɚɝ":
                    rc[1] += 1

        n_syll = sum(sum(1 for ch in cases[k].lower() if ch in "aeiou") for k in range(min(6, len(cases))))
        p9010, df0, speed, clr = acoustics(np.concatenate(wavs[:6]), sr, n_syll)
        iva = np.array(syll_ivs, dtype=float)
        npvi = 100.0 * float(np.mean(np.abs(iva[1:] - iva[:-1]) / (0.5 * (iva[1:] + iva[:-1]) + 1e-9))) if len(iva) > 2 else 0.0
        label = os.path.basename(path)[:30]
        print(f"{label:30s} | {te/tl:5.1%} {pe/pl:5.1%} {ok:2d}/{len(cases):<2d} | "
              f"{p9010:5.2f}st {df0:5.3f} {speed:5.2f}s {npvi:4.1f} {clr:+6.2f} {np.mean(confs):.3f} | {rc[0]:2d}:{rc[1]:<2d}", flush=True)

        if args.fonetiko:
            ch = nl_ctc(nl_proc, nl_asr, nl_tok, synth(H_SENT), sr, H_TPL, "h")
            cx = nl_ctc(nl_proc, nl_asr, nl_tok, synth(X_SENT), sr, X_TPL, "ch")
            print(f"  NL-h: h={ch['h']:.2f} g/ch={ch['g']+ch['ch']:.2f} -={ch['']:.2f}  |  "
                  f"NL-ĥ: g/ch={cx['g']+cx['ch']:.2f} h={cx['h']:.2f} k={cx['k']:.2f}")
            for tag, sent in FONETIKO_PROBES:
                y = synth(sent)
                y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
                with torch.no_grad():
                    hyp = eo_proc.batch_decode(
                        eo_asr(eo_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
                    )[0]
                print(f"  [{tag:8s}] CER {E.cer(sent, hyp):5.1%} | {hyp}", flush=True)


if __name__ == "__main__":
    main()
