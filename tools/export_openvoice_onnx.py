#!/usr/bin/env python3
"""Export MIT OpenVoice V2 ref_enc + voice_conversion to ONNX for the Go runner.

Roadmap 1 in docs/EOVOICE-HANDOFF.md. Mirrors tools/vc_worker.py model
loading exactly (SynthesizerTrn, config.json + checkpoint.pth). Produces:

  ref_enc.onnx   input  spec_t [1, frames, filter_length/2+1] float32
                 output g      [1, gin_channels] speaker embedding
                 (vc_worker: model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1))
  vc.onnx        inputs spec [1, bins, frames], spec_len [1] int64,
                        sid_src [1, gin, 1], sid_tgt [1, gin, 1]
                 output audio [1, 1, samples] float32
                 (vc_worker: model.voice_conversion(spec, spec_len,
                             sid_src=..., sid_tgt=..., tau=...)[0])

Go side already provides the spectrogram (cmd/eovoice/dsp.go Spectrogram,
matching spectrogram_torch center=False); what remains after export is an
onnxruntime_go session wrapper feeding these tensors.

tau is baked in at export (--tau, default 0.3): voice_conversion takes it
as a Python float, so a traced graph cannot vary it per call. Export one
vc-<tau>.onnx per sweep tau, or keep tau sweeps on the Python worker.

STATUS: untested on Muĉjo's VM (no torch / OpenVoice checkpoint there).
Run on the training machine and verify with --verify (needs onnxruntime):
it compares ONNX vs PyTorch outputs on dummy tensors and fails loudly on
mismatch. Do not ship the .onnx files until --verify passes there.
"""

import argparse
import math
import os
import sys


def validate_tau(tau: float) -> float:
    if not math.isfinite(tau) or not (0 < tau <= 1):
        raise ValueError(f"bad tau {tau!r} (want 0<tau<=1)")
    return tau


def tau_filename(tau: float) -> str:
    """Full-precision tau in the filename: 0.151 and 0.154 must not
    collide in vc-tau0.15.onnx."""
    return f"vc-tau{validate_tau(tau):.10f}".rstrip("0").rstrip(".") + ".onnx"


def check_checkpoint_keys(missing, unexpected, allow_partial: bool) -> None:
    """Fail loudly on a mismatched checkpoint instead of exporting
    garbage that --verify (same model both sides) cannot catch."""
    if (missing or unexpected) and not allow_partial:
        raise RuntimeError(
            f"checkpoint mismatch: missing={list(missing)} "
            f"unexpected={list(unexpected)}; wrong checkpoint/config? "
            "Pass --allow-partial-checkpoint only if this is expected."
        )
    if missing or unexpected:
        print(f"warning: partial checkpoint missing={list(missing)} "
              f"unexpected={list(unexpected)}", file=sys.stderr)


def load_model(openvoice_code: str, ckpt_dir: str, allow_partial: bool = False):
    sys.path.insert(0, openvoice_code)
    import torch
    from openvoice import utils as ov_utils
    from openvoice.models import SynthesizerTrn

    hps = ov_utils.get_hparams_from_file(os.path.join(ckpt_dir, "config.json"))
    model = SynthesizerTrn(
        0,
        hps.data.filter_length // 2 + 1,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).eval()
    ckpt = torch.load(
        os.path.join(ckpt_dir, "checkpoint.pth"),
        map_location="cpu",
        weights_only=False,
    )
    result = model.load_state_dict(ckpt["model"], strict=False)
    check_checkpoint_keys(result.missing_keys, result.unexpected_keys,
                          allow_partial)
    return model, hps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openvoice-code", required=True, help="OpenVoice repo dir")
    ap.add_argument("--ckpt-dir", required=True, help="dir with config.json + checkpoint.pth")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--allow-partial-checkpoint", action="store_true",
                    help="export even if checkpoint keys mismatch the model")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify", action="store_true",
                    help="compare ONNX vs PyTorch on dummy inputs (needs onnxruntime)")
    args = ap.parse_args()

    import torch

    try:
        validate_tau(args.tau)
    except ValueError as e:
        ap.error(str(e))
    model, hps = load_model(args.openvoice_code, args.ckpt_dir,
                            args.allow_partial_checkpoint)
    bins = hps.data.filter_length // 2 + 1
    gin = hps.model.gin_channels
    os.makedirs(args.out_dir, exist_ok=True)

    class RefEnc(torch.nn.Module):
        def forward(self, spec_t):  # [1, frames, bins]
            return model.ref_enc(spec_t)

    class VoiceConversion(torch.nn.Module):
        def forward(self, spec, spec_len, sid_src, sid_tgt):
            return model.voice_conversion(
                spec, spec_len, sid_src=sid_src, sid_tgt=sid_tgt, tau=args.tau
            )[0]

    frames = 100
    dummy_spec_t = torch.randn(1, frames, bins)
    dummy_spec = torch.randn(1, bins, frames)
    dummy_len = torch.LongTensor([frames])
    dummy_se_src = torch.randn(1, gin, 1)
    dummy_se_tgt = torch.randn(1, gin, 1)

    ref_path = os.path.join(args.out_dir, "ref_enc.onnx")
    vc_path = os.path.join(args.out_dir, tau_filename(args.tau))
    with torch.no_grad():
        torch.onnx.export(
            RefEnc().eval(), (dummy_spec_t,), ref_path,
            input_names=["spec_t"], output_names=["g"],
            dynamic_axes={"spec_t": {1: "frames"}},
            opset_version=args.opset,
        )
        torch.onnx.export(
            VoiceConversion().eval(),
            (dummy_spec, dummy_len, dummy_se_src, dummy_se_tgt), vc_path,
            input_names=["spec", "spec_len", "sid_src", "sid_tgt"],
            output_names=["audio"],
            dynamic_axes={"spec": {2: "frames"}, "audio": {2: "samples"}},
            opset_version=args.opset,
        )
    print(f"wrote {ref_path}\nwrote {vc_path} (tau={args.tau} baked in)")

    if args.verify:
        import numpy as np
        import onnxruntime as ort

        # Fresh inputs, deliberately unlike the tracing dummies: different
        # frame count (catches baked-in length) and distinct src/tgt
        # embeddings (catches a sid_src/sid_tgt swap).
        gen = torch.Generator().manual_seed(20261214)
        v_frames = 73
        v_spec_t = torch.randn(1, v_frames, bins, generator=gen)
        v_spec = torch.randn(1, bins, v_frames, generator=gen)
        v_len = torch.LongTensor([v_frames])
        v_src = torch.randn(1, gin, 1, generator=gen)
        v_tgt = torch.randn(1, gin, 1, generator=gen)
        with torch.no_grad():
            want_g = model.ref_enc(v_spec_t).numpy()
            want_audio = VoiceConversion()(v_spec, v_len, v_src, v_tgt).numpy()
        got_g = ort.InferenceSession(ref_path).run(
            None, {"spec_t": v_spec_t.numpy()})[0]
        got_audio = ort.InferenceSession(vc_path).run(None, {
            "spec": v_spec.numpy(), "spec_len": v_len.numpy(),
            "sid_src": v_src.numpy(), "sid_tgt": v_tgt.numpy(),
        })[0]
        for name, want, got in [("ref_enc", want_g, got_g), ("vc", want_audio, got_audio)]:
            if want.shape != got.shape:
                print(f"FAIL: {name} shape torch={want.shape} onnx={got.shape}",
                      file=sys.stderr)
                return 1
            err = float(np.max(np.abs(want - got)))
            print(f"{name}: max|torch-onnx| = {err:.3e}")
            if err > 1e-3:
                print(f"FAIL: {name} mismatch; do not use these exports", file=sys.stderr)
                return 1
        print("verify OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
