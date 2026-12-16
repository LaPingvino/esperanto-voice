#!/usr/bin/env python3
"""Adapt a European Piper voice config (.onnx.json) to speak Esperanto
with zero training and zero weight edits.

OHF-Voice's voices fine-tuned from Flemish `rdh` (nl_BE, CC0) or
`hifi_tts_92` (Hi-Fi TTS, CC BY 4.0) into Slavic/phonetic European languages already contain
Esperanto's vowels, alveolar r, affricates, h, and ĥ (x). Switching espeak
to `eo`, aliasing the handful of IPA symbol spelling differences, and
dropping espeak's inserted `iʲ` hiatus glide yields 1.9%–3.5% CER voices
compatible with stock Piper.

Usage:
    make_eo_config.py pl_PL-darkman-medium.onnx.json eo-darkman.onnx.json
    make_eo_config.py --lang cs cs_CZ-jirka-medium.onnx.json eo-jirka.onnx.json
"""

import argparse
import json
import os
import sys

# IPA symbol aliases from espeak `eo` to the source language's trained symbols.
PRESETS = {
    "pl": {"e": "ɛ", "o": "ɔ", "ɾ": "r", "ɪ": "j", "ʊ": "w"},
    "cs": {"ɾ": "r", "ɪ": "j"},
    "sl": {"e": "ɛ", "o": "ɔ", "ɾ": "r", "v": "ʋ", "h": "x", "ɪ": "j", "ʊ": "u"},
    "ro": {},
    "hu": {"a": "ɑ", "e": "ɛ", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
    "sk": {"ɾ": "r", "ɪ": "j", "ʊ": "u"},
    "de": {"e": "ɛ", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
    "uk": {"e": "ɛ", "ɾ": "r", "v": "β", "ɪ": "j", "ʊ": "u"},
    "ca": {"e": "ɛ", "o": "ɔ", "v": "β", "ɾ": "r", "ɪ": "j", "ʊ": "w"},
    "es": {"v": "β", "ɪ": "j", "ʊ": "w"},
    "nl": {"e": "ɛ", "ɾ": "r", "x": "ɣ", "ɪ": "j", "ʊ": "u"},
    "bg": {"h": "x", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
}

# Multi-symbol active-IPA expansions (joined by PAD id 0) + extra vowel_clusters.
MULTI_PRESETS = {
    "de": ({"o": ["o", "ː"], "i": ["i", "ː"], "u": ["u", "ː"]}, []),
    "uk": ({"t": ["t", "\u032a"], "ts": ["t", "s"], "tʃ": ["t", "ʃ"]}, [["t", "s"], ["t", "ʃ"]]),
    "nl": ({"a": ["a", "ː"], "o": ["o", "ː"]}, []),
}


# Per-voice Phase-2 & European sweep optima (noise_scale, length_scale, noise_w).
VOICE_DEFAULTS = {
    "gosia":     (0.20, 1.08, 0.60),  # 1.6% CER, 6.4% PER, 16/16, 8.00st, 5.80 syll/s, +8.17 dB
    "darkman":   (0.20, 1.16, 0.80),  # 2.0% CER, 7.8% PER, 16/16, 9.02st, 5.76 syll/s, -0.06 dB
    "mc_speech": (0.35, 1.18, 0.80),  # 1.8% CER, 5.7% PER, 16/16, spotless r+i & [u]
    "jirka":     (0.35, 1.02, 0.80),  # 3.5% CER, 7.9% PER, 16/16, 4.71 syll/s, +5.66 dB
    "kasandra":  (0.25, 1.22, 0.80),  # 3.7% CER, 7.4% PER, 16/16, 9.23st, +4.63 dB, 0.0% r+i (CC BY 4.0)
    "artur":     (0.30, 1.10, 0.80),  # 4.1% CER, 7.4% PER, 15/16, 35:0 r, 0.0% r+i (CC BY 4.0)
    "thorsten":  (0.30, 1.12, 0.80),  # 3.9% CER, 11.9% PER, 15/16, 8 emotions (spk 0-7), CC0 rdh base
    "nathalie":  (0.30, 1.12, 0.80),  # 4.2% CER, 10.7% PER, 15/16, +3.07 dB, 29:0 r, 1.4% r+i (CC BY 4.0, hifi_tts_92 base)
    "upc_ona":   (0.30, 1.12, 0.80),  # 4.7% CER, 13.5% PER, 15/16, 8.62st, 0.222 |dF0| (CC-BY-SA)
    "mykyta":    (0.30, 1.10, 0.80),  # 6.0% CER, 12.2% PER, 13/16, 11.58st vigor, dental t fixed (Apache 2.0)
}
FALLBACK_INFERENCE = (0.35, 1.12, 0.80)


def detect_voice_defaults(path):
    base = os.path.basename(path).lower()
    for key, vals in VOICE_DEFAULTS.items():
        if key in base:
            return vals
    return FALLBACK_INFERENCE


def detect_lang(cfg, path):
    code = (cfg.get("espeak") or {}).get("voice", "")
    for prefix in PRESETS:
        if code.startswith(prefix) or os.path.basename(path).startswith(prefix + "_"):
            return prefix
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_json", help="input Piper .onnx.json")
    ap.add_argument("dst_json", help="output Esperanto .onnx.json")
    ap.add_argument("--lang", choices=sorted(PRESETS),
                    help="source language preset (auto-detected if omitted)")
    ap.add_argument("--noise-scale", type=float, default=None,
                    help="override per-voice Phase-2 default noise_scale")
    ap.add_argument("--length-scale", type=float, default=None,
                    help="override per-voice Phase-2 default length_scale")
    ap.add_argument("--noise-w", type=float, default=None,
                    help="override per-voice Phase-2 default noise_w")
    args = ap.parse_args()

    with open(args.src_json, encoding="utf-8") as f:
        cfg = json.load(f)

    lang = args.lang or detect_lang(cfg, args.src_json)
    if lang is None:
        sys.exit(f"could not auto-detect language preset for {args.src_json}; pass --lang")

    d_ns, d_ls, d_nw = detect_voice_defaults(args.src_json)

    cfg.setdefault("espeak", {})["voice"] = "eo"
    pid = cfg["phoneme_id_map"]
    orig_pid = {k: list(v) for k, v in pid.items()}
    for eo_sym, src_sym in PRESETS[lang].items():
        if src_sym in orig_pid:
            pid[eo_sym] = list(orig_pid[src_sym])

    multi_aliases, extra_clusters = MULTI_PRESETS.get(lang, ({}, []))
    pad_id = orig_pid.get("_", [0])[0]
    for eo_sym, seq in multi_aliases.items():
        if all(s in orig_pid for s in seq):
            expanded = []
            for idx, sym in enumerate(seq):
                if idx > 0:
                    expanded.append(pad_id)
                expanded.extend(orig_pid[sym])
            pid[eo_sym] = expanded

    # Drop espeak's inserted palatal glide after i (kiel, hodiaŭ, tiu), and
    # register any language-specific clusters (e.g. Ukrainian ts/tʃ).
    clusters = []
    if "i" in orig_pid:
        pid["iʲ"] = list(pid["i"])
        clusters.append(["i", "ʲ"])
    clusters.extend(extra_clusters)
    cfg["vowel_clusters"] = clusters

    cfg["inference"] = {
        "noise_scale": args.noise_scale if args.noise_scale is not None else d_ns,
        "length_scale": args.length_scale if args.length_scale is not None else d_ls,
        "noise_w": args.noise_w if args.noise_w is not None else d_nw,
    }

    with open(args.dst_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"wrote {args.dst_json} (preset={lang}, aliases={PRESETS[lang]}, "
          f"inference={cfg['inference']})")


if __name__ == "__main__":
    main()
