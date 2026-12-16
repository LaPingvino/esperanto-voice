#!/usr/bin/env python3
"""Persistent JSONL worker for eovoice (Go CLI).

Handles the neural steps that Go orchestrates:
  - Piper TTS synthesis (for Esperanto teacher lines or native-language target references)
  - MIT OpenVoice V2 ToneColorConverter (extract/blend speaker embeddings, convert audio)
  - 9-axis Esperanto scorecard (Wav2Vec2 EO-ASR, phoneme-ASR, F0 vigor, clarity, r-purity)

Protocol: one JSON object per line on stdin, one JSON object per line on stdout.
All diagnostic logs go to stderr so stdout stays strictly machine-readable JSONL.
"""

import argparse
import json
import os
import sys
import traceback

import librosa
import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _eprint(*args, **kwargs):
    print(*args, file=sys.stderr, flush=True, **kwargs)


def _fade_edges(y: np.ndarray, sr: int, ms: float = 15.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(y) // 4)
    if n < 2:
        return y
    y = y.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def _trim_silence(y: np.ndarray, sr: int, top_db: float = 38.0, pad_ms: float = 40.0) -> np.ndarray:
    if len(y) < int(sr * 0.05):
        return y
    _, (s, e) = librosa.effects.trim(y, top_db=top_db)
    pad = int(sr * pad_ms / 1000.0)
    s = max(0, s - pad)
    e = min(len(y), e + pad)
    return y[s:e]


def _peak_normalize(y: np.ndarray, target_peak: float = 0.90) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y * (target_peak / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


class Worker:
    def __init__(self, openvoice_code: str, openvoice_ckpt_dir: str, threads: int):
        torch.set_num_threads(threads)
        self.openvoice_code = openvoice_code
        self.openvoice_ckpt_dir = openvoice_ckpt_dir
        self._piper_cache = {}
        self._ov_model = None
        self._ov_hps = None
        self._se_cache = {}
        self._asr_loaded = False
        self._eo_proc = None
        self._eo_asr = None
        self._ph_proc = None
        self._ph_asr = None
        self._ph_id2tok = None
        self._espeak = None

    def _get_piper(self, onnx_path: str):
        path = os.path.abspath(onnx_path)
        if path not in self._piper_cache:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice
            self._piper_cache[path] = PiperVoice.load(path)
        return self._piper_cache[path]

    def _synth_piper(self, onnx_path: str, text: str, speaker_id=None,
                     noise_scale=None, length_scale=None, noise_w=None):
        try:
            from piper_tts import SynthesisConfig
        except ImportError:
            from piper import SynthesisConfig
        v = self._get_piper(onnx_path)
        sc = SynthesisConfig(
            speaker_id=speaker_id,
            noise_scale=noise_scale if noise_scale is not None else v.config.noise_scale,
            length_scale=length_scale if length_scale is not None else v.config.length_scale,
            noise_w_scale=noise_w if noise_w is not None else v.config.noise_w_scale,
        )
        chunks = [c.audio_float_array for c in v.synthesize(text, syn_config=sc)]
        y = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)
        return y, int(v.config.sample_rate)

    def _ensure_openvoice(self):
        if self._ov_model is not None:
            return
        if self.openvoice_code not in sys.path:
            sys.path.insert(0, self.openvoice_code)
        from openvoice import utils as ov_utils
        from openvoice.models import SynthesizerTrn

        cfg_path = os.path.join(self.openvoice_ckpt_dir, "config.json")
        ckpt_path = os.path.join(self.openvoice_ckpt_dir, "checkpoint.pth")
        hps = ov_utils.get_hparams_from_file(cfg_path)
        model = SynthesizerTrn(
            0,
            hps.data.filter_length // 2 + 1,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        ).eval()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        self._ov_model = model
        self._ov_hps = hps

    def _extract_se_from_audio(self, y: np.ndarray, sr: int) -> torch.Tensor:
        self._ensure_openvoice()
        from openvoice.mel_processing import spectrogram_torch

        hps = self._ov_hps
        target_sr = int(hps.data.sampling_rate)
        if sr != target_sr:
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target_sr)
        # Split into active non-silent chunks (~2-5s) as OpenVoice recommends for clean embeddings
        intervals = librosa.effects.split(y, top_db=32)
        chunks = []
        buf = []
        buf_len = 0
        min_len = int(target_sr * 1.5)
        max_len = int(target_sr * 5.0)
        for s, e in intervals:
            seg = y[s:e]
            buf.append(seg)
            buf_len += len(seg)
            if buf_len >= min_len:
                cat = np.concatenate(buf)
                for off in range(0, len(cat), max_len):
                    piece = cat[off:off + max_len]
                    if len(piece) >= int(target_sr * 0.6):
                        chunks.append(piece)
                buf, buf_len = [], 0
        if buf:
            cat = np.concatenate(buf)
            if len(cat) >= int(target_sr * 0.4) or not chunks:
                chunks.append(cat)
        if not chunks:
            chunks = [y]

        gs = []
        with torch.no_grad():
            for ch in chunks:
                t = torch.from_numpy(ch.astype(np.float32)).unsqueeze(0)
                spec = spectrogram_torch(
                    t, hps.data.filter_length, target_sr,
                    hps.data.hop_length, hps.data.win_length, center=False
                )
                g = self._ov_model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
                gs.append(g.detach())
        return torch.stack(gs).mean(0)

    def _load_se(self, path: str) -> torch.Tensor:
        p = os.path.abspath(path)
        if p not in self._se_cache:
            self._se_cache[p] = torch.load(p, map_location="cpu", weights_only=False)
        return self._se_cache[p]

    def _convert_audio(self, y: np.ndarray, sr: int, src_se: torch.Tensor,
                       tgt_se: torch.Tensor, tau: float = 0.3) -> tuple[np.ndarray, int]:
        self._ensure_openvoice()
        from openvoice.mel_processing import spectrogram_torch

        hps = self._ov_hps
        target_sr = int(hps.data.sampling_rate)
        if sr != target_sr:
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target_sr)
        with torch.no_grad():
            t = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
            spec = spectrogram_torch(
                t, hps.data.filter_length, target_sr,
                hps.data.hop_length, hps.data.win_length, center=False
            )
            spec_len = torch.LongTensor([spec.size(-1)])
            out = self._ov_model.voice_conversion(
                spec, spec_len, sid_src=src_se, sid_tgt=tgt_se, tau=tau
            )[0][0, 0].cpu().float().numpy()
        out = _fade_edges(_trim_silence(out, target_sr), target_sr)
        out = _peak_normalize(out, 0.90)
        return out, target_sr

    def _ensure_asr(self):
        if self._asr_loaded:
            return
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        try:
            from piper_tts.phonemize_espeak import EspeakPhonemizer
        except ImportError:
            from piper.phonemize_espeak import EspeakPhonemizer
        import evaltest as E

        self._eo_proc = Wav2Vec2Processor.from_pretrained(E.ASR_MODEL)
        self._eo_asr = Wav2Vec2ForCTC.from_pretrained(E.ASR_MODEL).eval()
        self._ph_proc = Wav2Vec2Processor.from_pretrained(E.PHONEME_MODEL)
        self._ph_asr = Wav2Vec2ForCTC.from_pretrained(E.PHONEME_MODEL).eval()
        self._ph_id2tok = {v: k for k, v in self._ph_proc.tokenizer.get_vocab().items()}
        self._espeak = EspeakPhonemizer()
        self._asr_loaded = True

    def _score_single(self, y: np.ndarray, sr: int, text: str) -> dict:
        self._ensure_asr()
        import evaltest as E
        import scorecard as S

        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y.astype(np.float32)
        with torch.no_grad():
            eo_o = self._eo_asr(self._eo_proc(y16, sampling_rate=16000, return_tensors="pt").input_values)
            ep = eo_o.logits.softmax(-1)[0]
            tp, tid = ep.max(-1)
            conf = float(tp[tid != 0].mean().item()) if (tid != 0).any() else 0.0
            hyp = self._eo_proc.batch_decode(tid.unsqueeze(0))[0]
            ph_ids = self._ph_asr(self._ph_proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
            phyp = self._ph_proc.batch_decode(ph_ids)[0]

        want_p = E.phone_norm("".join("".join(s) for s in self._espeak.phonemize("eo", text)))
        got_p = E.phone_norm(phyp)
        err = E.edit_distance(E.norm(text), E.norm(hyp))
        ln = max(1, len(E.norm(text)))
        perr = E.edit_distance(want_p, got_p)
        pln = max(1, len(want_p))

        r_alv = sum(1 for ch in phyp if ch in "rɾ")
        r_eng = sum(1 for ch in phyp if ch in "ɹɚɝ")
        n_syll = max(1, sum(1 for ch in text.lower() if ch in "aeiou"))
        p9010, df0, speed, clr = S.acoustics(y, sr, n_syll)
        syll_ivs = S.syllable_intervals_from_ids(ph_ids[0].tolist(), self._ph_id2tok)
        iva = np.array(syll_ivs, dtype=float)
        npvi = 100.0 * float(np.mean(np.abs(iva[1:] - iva[:-1]) / (0.5 * (iva[1:] + iva[:-1]) + 1e-9))) if len(iva) > 2 else 0.0

        return {
            "cer": err / ln,
            "per": perr / pln,
            "edit_err": err,
            "edit_len": ln,
            "ph_err": perr,
            "ph_len": pln,
            "conf": conf,
            "f0": float(p9010),
            "df0": float(df0),
            "speed": float(speed),
            "npvi": float(npvi),
            "clarity": float(clr),
            "r_alv": int(r_alv),
            "r_eng": int(r_eng),
            "dur": float(len(y) / sr),
            "hyp": hyp,
        }

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        if op == "ping":
            return {"ok": True}

        if op == "synth_ref":
            y, sr = self._synth_piper(
                req["piper"],
                req["text"],
                speaker_id=req.get("speaker_id"),
                noise_scale=req.get("noise_scale"),
                length_scale=req.get("length_scale"),
                noise_w=req.get("noise_w"),
            )
            y = _peak_normalize(_fade_edges(y, sr), 0.90)
            out = req["out"]
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            sf.write(out, y, sr, subtype="PCM_16")
            return {"ok": True, "out": out, "sr": sr, "dur": float(len(y) / sr)}

        if op == "extract_se":
            wavs = req["wavs"]
            weights = req.get("weights") or [1.0] * len(wavs)
            if len(weights) != len(wavs):
                raise ValueError("weights length must match wavs length")
            wsum = sum(weights)
            if wsum <= 0:
                raise ValueError("weights sum must be positive")
            se_total = None
            for wpath, w in zip(wavs, weights):
                y, sr = sf.read(wpath, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                se = self._extract_se_from_audio(y, sr) * (float(w) / wsum)
                se_total = se if se_total is None else (se_total + se)
            out = req["out"]
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            torch.save(se_total.cpu(), out)
            self._se_cache[os.path.abspath(out)] = se_total.cpu()
            return {"ok": True, "out": out, "norm": float(se_total.norm().item())}

        if op == "clone_line":
            text = req["text"]
            if req.get("src_wav"):
                y_src, sr_src = sf.read(req["src_wav"], dtype="float32")
                if y_src.ndim > 1:
                    y_src = y_src.mean(axis=1)
            else:
                y_src, sr_src = self._synth_piper(
                    req["teacher"],
                    text,
                    speaker_id=req.get("speaker_id"),
                    noise_scale=req.get("noise_scale"),
                    length_scale=req.get("length_scale"),
                    noise_w=req.get("noise_w"),
                )
            src_se = self._load_se(req["src_se"])
            tgt_se = self._load_se(req["tgt_se"])
            tau = float(req.get("tau", 0.3))
            y_out, sr_out = self._convert_audio(y_src, sr_src, src_se, tgt_se, tau=tau)

            out = req["out"]
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            sf.write(out, y_out, sr_out, subtype="PCM_16")

            resp = {"ok": True, "out": out, "sr": sr_out, "dur": float(len(y_out) / sr_out)}
            if req.get("score", True):
                resp["metrics"] = self._score_single(y_out, sr_out, text)
            return resp

        if op == "score_wav":
            y, sr = sf.read(req["wav"], dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            return {"ok": True, "metrics": self._score_single(y, sr, req["text"])}

        if op == "score_voice":
            cases = req["cases"]
            piper_path = req["piper"]
            spk = req.get("speaker_id")
            wavs = []
            te = tl = pe = pl = ok_cnt = 0
            ra = re_ = 0
            confs = []
            sr_last = 22050
            for c in cases:
                y, sr_last = self._synth_piper(piper_path, c, speaker_id=spk)
                wavs.append(y)
                m = self._score_single(y, sr_last, c)
                te += m["edit_err"]
                tl += m["edit_len"]
                pe += m["ph_err"]
                pl += m["ph_len"]
                ok_cnt += int(m["cer"] <= 0.10)
                ra += m["r_alv"]
                re_ += m["r_eng"]
                confs.append(m["conf"])
            import scorecard as S
            n_syll = sum(sum(1 for ch in cases[k].lower() if ch in "aeiou") for k in range(min(6, len(cases))))
            p9010, df0, speed, clr = S.acoustics(np.concatenate(wavs[:6]), sr_last, n_syll)
            return {
                "ok": True,
                "metrics": {
                    "cer": te / max(1, tl),
                    "per": pe / max(1, pl),
                    "passed": ok_cnt,
                    "total": len(cases),
                    "f0": float(p9010),
                    "df0": float(df0),
                    "speed": float(speed),
                    "clarity": float(clr),
                    "conf": float(np.mean(confs)) if confs else 0.0,
                    "r_alv": ra,
                    "r_eng": re_,
                },
            }

        raise ValueError(f"unknown op: {op!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openvoice-code", default=os.path.expanduser("~/esperanto-voice-training/tts-work/vc-models/OpenVoice"))
    ap.add_argument("--openvoice-ckpt", default=os.path.expanduser("~/esperanto-voice-training/tts-work/vc-models/openvoice2"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    w = Worker(args.openvoice_code, args.openvoice_ckpt, args.threads)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = w.handle(req)
        except Exception as exc:
            _eprint(traceback.format_exc())
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
