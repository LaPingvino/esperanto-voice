#!/usr/bin/env python3
"""Adapt a CC0 European Piper voice config (.onnx.json) to speak Esperanto
with zero training and zero weight edits.

OHF-Voice's CC0 voices fine-tuned from Flemish `rdh` (nl_BE, CC0) or
`hifi_tts_92` into Slavic/phonetic European languages already contain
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
    "ro": {},
    "hu": {"a": "ɑ", "e": "ɛ", "ɾ": "r", "ɪ": "j", "ʊ": "u"},
    "sk": {"ɾ": "r", "ɪ": "j", "ʊ": "u"},
}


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
    ap.add_argument("--noise-scale", type=float, default=0.35,
                    help="default 0.35 reduces frame-level pitch wiggles and improves harmonic clarity")
    ap.add_argument("--length-scale", type=float, default=1.12,
                    help="default 1.12 brings most voices into the 4.5–5.8 syll/s human band")
    ap.add_argument("--noise-w", type=float, default=0.80)
    args = ap.parse_args()

    with open(args.src_json, encoding="utf-8") as f:
        cfg = json.load(f)

    lang = args.lang or detect_lang(cfg, args.src_json)
    if lang is None:
        sys.exit(f"could not auto-detect language preset for {args.src_json}; pass --lang")

    cfg.setdefault("espeak", {})["voice"] = "eo"
    pid = cfg["phoneme_id_map"]
    for eo_sym, src_sym in PRESETS[lang].items():
        if src_sym in pid:
            pid[eo_sym] = pid[src_sym]

    # Drop espeak's inserted palatal glide after i (kiel, hodiaŭ, tiu), and
    # clear any source-language diphthong clusters that would mangle aŭ/eŭ/aj.
    if "i" in pid:
        pid["iʲ"] = pid["i"]
        cfg["vowel_clusters"] = [["i", "ʲ"]]

    cfg["inference"] = {
        "noise_scale": args.noise_scale,
        "length_scale": args.length_scale,
        "noise_w": args.noise_w,
    }

    with open(args.dst_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"wrote {args.dst_json} (preset={lang}, aliases={PRESETS[lang]}, "
          f"inference={cfg['inference']})")


if __name__ == "__main__":
    main()
