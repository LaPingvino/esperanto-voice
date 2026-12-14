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
import os
import sys


def load_model(openvoice_code: str, ckpt_dir: str):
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
    model.load_state_dict(ckpt["model"], strict=False)
    return model, hps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openvoice-code", required=True, help="OpenVoice repo dir")
    ap.add_argument("--ckpt-dir", required=True, help="dir with config.json + checkpoint.pth")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify", action="store_true",
                    help="compare ONNX vs PyTorch on dummy inputs (needs onnxruntime)")
    args = ap.parse_args()

    import torch

    model, hps = load_model(args.openvoice_code, args.ckpt_dir)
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
    dummy_se = torch.randn(1, gin, 1)

    ref_path = os.path.join(args.out_dir, "ref_enc.onnx")
    vc_path = os.path.join(args.out_dir, f"vc-tau{args.tau:.2f}.onnx")
    with torch.no_grad():
        torch.onnx.export(
            RefEnc().eval(), (dummy_spec_t,), ref_path,
            input_names=["spec_t"], output_names=["g"],
            dynamic_axes={"spec_t": {1: "frames"}},
            opset_version=args.opset,
        )
        torch.onnx.export(
            VoiceConversion().eval(),
            (dummy_spec, dummy_len, dummy_se, dummy_se), vc_path,
            input_names=["spec", "spec_len", "sid_src", "sid_tgt"],
            output_names=["audio"],
            dynamic_axes={"spec": {2: "frames"}, "audio": {2: "samples"}},
            opset_version=args.opset,
        )
    print(f"wrote {ref_path}\nwrote {vc_path} (tau={args.tau} baked in)")

    if args.verify:
        import numpy as np
        import onnxruntime as ort

        with torch.no_grad():
            want_g = model.ref_enc(dummy_spec_t).numpy()
            want_audio = VoiceConversion()(dummy_spec, dummy_len, dummy_se, dummy_se).numpy()
        got_g = ort.InferenceSession(ref_path).run(
            None, {"spec_t": dummy_spec_t.numpy()})[0]
        got_audio = ort.InferenceSession(vc_path).run(None, {
            "spec": dummy_spec.numpy(), "spec_len": dummy_len.numpy(),
            "sid_src": dummy_se.numpy(), "sid_tgt": dummy_se.numpy(),
        })[0]
        for name, want, got in [("ref_enc", want_g, got_g), ("vc", want_audio, got_audio)]:
            err = float(np.max(np.abs(want - got)))
            print(f"{name}: max|torch-onnx| = {err:.3e}")
            if err > 1e-3:
                print(f"FAIL: {name} mismatch; do not use these exports", file=sys.stderr)
                return 1
        print("verify OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
