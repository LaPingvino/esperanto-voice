#!/usr/bin/env python3
"""Export MIT OpenVoice V2 ref_enc + voice_conversion to ONNX for the Go runner.

Roadmap 1 in docs/EOVOICE-HANDOFF.md. Mirrors tools/vc_worker.py model
loading exactly (SynthesizerTrn, config.json + checkpoint.pth). Produces:

  ref_enc.onnx   input  spec_t [1, frames, filter_length/2+1] float32
                 output g      [1, gin_channels] speaker embedding
                 (vc_worker: model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1))
  vc.onnx        inputs spec [1, bins, frames], spec_len [1] int64,
                        sid_src [1, gin, 1], sid_tgt [1, gin, 1],
                        eps [1, inter_channels, frames] float32 (N(0,1)),
                        tau [1] float32 (runtime, 0..1)
                 output audio [1, 1, samples] float32

Go side already provides the spectrogram (cmd/eovoice/dsp.go Spectrogram,
matching spectrogram_torch center=False); what remains after export is an
onnxruntime_go session wrapper feeding these tensors.

One vc.onnx serves every tau: PosteriorEncoder's stochastic step
z = (m + randn * tau * exp(logs)) * mask is inlined with explicit eps and
runtime tau inputs, which also makes --verify deterministic (calling
voice_conversion twice would draw different noise). --tau only picks the
extra tau --verify checks besides 0/0.15/0.25/0.35.

Verified on the training machine 2026-12-14 (Antigravity, PyTorch
2.15.0+cpu): ref_enc max|torch-onnx| ~1e-6 at frames 47/100/163;
vc.onnx ~1e-8..1.6e-7 at frames=73, tau 0/0.15/0.25/0.35. Re-run
--verify after any change here; do not ship exports that fail it.
"""

import argparse
import math
import os
import sys


def validate_tau(tau: float) -> float:
    """Runtime tau input range; 0 is valid (deterministic posterior mean)."""
    if not math.isfinite(tau) or not (0 <= tau <= 1):
        raise ValueError(f"bad tau {tau!r} (want 0<=tau<=1)")
    return tau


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
    # Export-only model: without this the TorchScript exporter dies with
    # "Cannot insert a Tensor that requires grad as a constant".
    model.requires_grad_(False)
    return model, hps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openvoice-code", required=True, help="OpenVoice repo dir")
    ap.add_argument("--ckpt-dir", required=True, help="dir with config.json + checkpoint.pth")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.3,
                    help="extra tau for --verify (export itself is runtime-tau)")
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
    inter = hps.model.inter_channels
    os.makedirs(args.out_dir, exist_ok=True)

    # Submodules must be registered attributes (self.ref_enc = ...), not
    # closure captures over `model`, or the exporter hits grad tensors.
    class RefEnc(torch.nn.Module):
        def __init__(self, ref_enc):
            super().__init__()
            self.ref_enc = ref_enc

        def forward(self, spec_t):  # [1, frames, bins]
            return self.ref_enc(spec_t)

    class VoiceConversion(torch.nn.Module):
        """model.voice_conversion with PosteriorEncoder inlined.

        Upstream: z,_,_,mask = enc_q(spec, len, g=g_src_enc, tau=tau)
        where enc_q draws randn_like(m) internally. Inlining that step
        with explicit eps [1, inter, frames] + runtime tau [1] makes
        one vc.onnx serve every tau and makes --verify deterministic.
        zero_g (OpenVoice V2 converter): enc_q/dec get zero conditioning,
        the flow still gets the real src/tgt embeddings.
        """

        def __init__(self, enc_q, flow, dec, zero_g):
            super().__init__()
            self.enc_q = enc_q
            self.flow = flow
            self.dec = dec
            self.zero_g = zero_g

        def forward(self, spec, spec_len, sid_src, sid_tgt, eps, tau):
            g_src_enc = torch.zeros_like(sid_src) if self.zero_g else sid_src
            g_dec = torch.zeros_like(sid_tgt) if self.zero_g else sid_tgt
            x_mask = (torch.arange(spec.size(2), device=spec.device)[None, :]
                      < spec_len[:, None]).unsqueeze(1).to(spec.dtype)
            x = self.enc_q.pre(spec) * x_mask
            x = self.enc_q.enc(x, x_mask, g=g_src_enc)
            stats = self.enc_q.proj(x) * x_mask
            m, logs = torch.split(stats, self.enc_q.out_channels, dim=1)
            z = (m + eps * tau.view(1, 1, 1) * torch.exp(logs)) * x_mask
            z_p = self.flow(z, x_mask, g=sid_src)
            z_hat = self.flow(z_p, x_mask, g=sid_tgt, reverse=True)
            return self.dec(z_hat * x_mask, g=g_dec)

    ref_enc = RefEnc(model.ref_enc).eval()
    vc = VoiceConversion(model.enc_q, model.flow, model.dec,
                         bool(getattr(model, "zero_g",
                                      getattr(hps.model, "zero_g", False)))).eval()

    frames = 100
    gen = torch.Generator().manual_seed(20261214)
    dummy_spec_t = torch.randn(1, frames, bins, generator=gen)
    dummy_spec = torch.randn(1, bins, frames, generator=gen)
    dummy_len = torch.LongTensor([frames])
    # Distinct src/tgt dummies: a swap must change the traced graph.
    dummy_se_src = torch.randn(1, gin, 1, generator=gen)
    dummy_se_tgt = torch.randn(1, gin, 1, generator=gen)
    dummy_eps = torch.randn(1, inter, frames, generator=gen)
    dummy_tau = torch.tensor([0.3])

    ref_path = os.path.join(args.out_dir, "ref_enc.onnx")
    vc_path = os.path.join(args.out_dir, "vc.onnx")
    with torch.no_grad():
        # dynamo=False: torch>=2.9 defaults to the dynamo exporter, which
        # needs onnxscript and cannot trace VITS (see tools/experiment.py).
        torch.onnx.export(
            ref_enc, (dummy_spec_t,), ref_path,
            input_names=["spec_t"], output_names=["g"],
            dynamic_axes={"spec_t": {1: "frames"}},
            opset_version=args.opset, dynamo=False,
        )
        torch.onnx.export(
            vc,
            (dummy_spec, dummy_len, dummy_se_src, dummy_se_tgt,
             dummy_eps, dummy_tau), vc_path,
            input_names=["spec", "spec_len", "sid_src", "sid_tgt",
                         "eps", "tau"],
            output_names=["audio"],
            dynamic_axes={"spec": {2: "frames"}, "eps": {2: "frames"},
                          "audio": {2: "samples"}},
            opset_version=args.opset, dynamo=False,
        )
    print(f"wrote {ref_path}\nwrote {vc_path} (runtime tau + eps)")

    if args.verify:
        import numpy as np
        import onnxruntime as ort

        # Fresh inputs, deliberately unlike the tracing dummies: different
        # frame counts (catch baked-in length), distinct src/tgt
        # embeddings (catch a sid_src/sid_tgt swap), fixed eps (catch a
        # graph that redraws its own noise), several taus incl. 0.
        ref_sess = ort.InferenceSession(ref_path)
        vc_sess = ort.InferenceSession(vc_path)
        taus = sorted({0.0, 0.15, 0.25, 0.35, float(args.tau)})
        checks = []
        for v_frames in (47, 73, 100, 163):
            v_spec_t = torch.randn(1, v_frames, bins, generator=gen)
            with torch.no_grad():
                want_g = ref_enc(v_spec_t).numpy()
            got_g = ref_sess.run(None, {"spec_t": v_spec_t.numpy()})[0]
            checks.append((f"ref_enc frames={v_frames}", want_g, got_g))
        v_frames = 73
        v_spec = torch.randn(1, bins, v_frames, generator=gen)
        v_len = torch.LongTensor([v_frames])
        v_src = torch.randn(1, gin, 1, generator=gen)
        v_tgt = torch.randn(1, gin, 1, generator=gen)
        v_eps = torch.randn(1, inter, v_frames, generator=gen)
        for tau in taus:
            v_tau = torch.tensor([tau])
            with torch.no_grad():
                want = vc(v_spec, v_len, v_src, v_tgt, v_eps, v_tau).numpy()
            got = vc_sess.run(None, {
                "spec": v_spec.numpy(), "spec_len": v_len.numpy(),
                "sid_src": v_src.numpy(), "sid_tgt": v_tgt.numpy(),
                "eps": v_eps.numpy(), "tau": v_tau.numpy(),
            })[0]
            checks.append((f"vc frames={v_frames} tau={tau:.2f}", want, got))
        for name, want, got in checks:
            if want.shape != got.shape:
                print(f"FAIL: {name} shape torch={want.shape} onnx={got.shape}",
                      file=sys.stderr)
                return 1
            err = float(np.max(np.abs(want - got)))
            print(f"{name}: max|torch-onnx| = {err:.3e}")
            if err > 1e-3:
                print(f"FAIL: {name} mismatch; do not use these exports",
                      file=sys.stderr)
                return 1
        print("verify OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
