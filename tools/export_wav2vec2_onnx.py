#!/usr/bin/env python3
"""Export the scorecard Wav2Vec2 CTC models to ONNX for the Go scorecard.

Produces model dirs the native `eovoice score -native` /
`clone -native -score` consume:
    <out>/model.onnx    input_values float32[1,T] -> logits [1,frames,vocab]
    <out>/vocab.json    token -> id
    <out>/config.json   pad_token_id = CTC blank

Models (both Apache-2.0):
    EO-ASR:      cpierse/wav2vec2-large-xlsr-53-esperanto (blank 43)
    Phoneme-ASR: facebook/wav2vec2-lv-60-espeak-cv-ft (blank 0)
                 (pre-exported ONNX also at
                 onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX,
                 onnx/model.onnx + vocab.json + config.json)

Usage (training machine, torch + transformers installed):
    export_wav2vec2_onnx.py --out tts-work/asr
    # -> tts-work/asr/eo-wav2vec2/, tts-work/asr/phoneme-wav2vec2/
    EOVOICE_ASR_DIR=tts-work/asr/eo-wav2vec2 \
    EOVOICE_PHONEME_DIR=tts-work/asr/phoneme-wav2vec2 \
        eovoice score -native voices/eo-gosia-medium.onnx

--verify checks torch-vs-ONNX logits on a fixed 1s probe
(max|diff| should be ~1e-4 or better in fp32).
"""

import argparse
import json
import os
import shutil

MODELS = {
    "eo-wav2vec2": "cpierse/wav2vec2-large-xlsr-53-esperanto",
    "phoneme-wav2vec2": "facebook/wav2vec2-lv-60-espeak-cv-ft",
}


def export_one(model_id, out_dir, verify):
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    os.makedirs(out_dir, exist_ok=True)
    proc = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id, attn_implementation="eager").eval()
    model.requires_grad_(False)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_values):
            return self.m(input_values).logits

    wrapper = Wrapper(model).eval()
    dummy = torch.randn(1, 16000)
    onnx_path = os.path.join(out_dir, "model.onnx")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            onnx_path,
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={"input_values": {0: "batch", 1: "samples"},
                          "logits": {0: "batch", 1: "frames"}},
            opset_version=17,
            dynamo=False,  # torch>=2.9 dynamo exporter can't trace wav2vec2 cleanly
        )
    # vocab + config beside the model (Go loader reads both).
    vocab = proc.tokenizer.get_vocab()
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    cfg = {"pad_token_id": model.config.pad_token_id,
           "vocab_size": model.config.vocab_size,
           "source_model": model_id}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    size = os.path.getsize(onnx_path) / 1e6
    print(f"{model_id} -> {onnx_path} ({size:.0f} MB, blank={cfg['pad_token_id']})")

    if verify:
        import numpy as np
        import onnxruntime as ort

        rng = np.random.default_rng(42)
        probe = (rng.standard_normal(16000) * 0.1).astype(np.float32)
        probe = (probe - probe.mean()) / probe.std()
        with torch.no_grad():
            want = model(torch.from_numpy(probe[None])).logits.numpy()
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"input_values": probe[None]})[0]
        diff = float(np.abs(want - got).max())
        print(f"  verify: shape={got.shape} max|torch-onnx|={diff:.3e}")
        if diff > 1e-3:
            raise SystemExit(f"verify FAILED for {model_id}: {diff}")
    return onnx_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="tts-work/asr", help="parent dir for model dirs")
    ap.add_argument("--only", choices=list(MODELS), help="export just one model")
    ap.add_argument("--verify", action="store_true", help="torch-vs-ONNX logits check")
    ap.add_argument("--safetensors", metavar="DIR",
                    help="no-torch backend: convert DIR/model.safetensors to --out/model.onnx")
    args = ap.parse_args()
    if args.safetensors:
        export_safetensors(args.safetensors, args.out)
        return
    for name, model_id in MODELS.items():
        if args.only and name != args.only:
            continue
        export_one(model_id, os.path.join(args.out, name), args.verify)




# --- No-torch backend: safetensors -> ONNX graph construction ---
# For machines without torch (Muĉjo's VM): builds the exact
# Wav2Vec2ForCTC inference graph (stable layer norm or not, layer/
# group conv norm) from model.safetensors + config.json with only
# numpy + onnx. Verified against the EO model: clean Piper synth
# scores CER ~0% through the Go scorecard.
#   export_wav2vec2_onnx.py --safetensors <model-dir> --out <parent>
# reads <model-dir>/model.safetensors + config.json + vocab.json,
# writes <parent>/model.onnx (+ copies vocab/config).

def _load_safetensors(path):
    """mmap the safetensors file; return (tensors, raw_refs).

    tensors: name -> numpy view (no copy). raw_refs: name ->
    (absolute_offset, byte_length, shape) for ONNX external-data
    initializers pointing straight into the safetensors file, so
    converting a 1.2 GB model needs ~no RAM.
    """
    import json as _json
    import mmap
    import struct

    import numpy as np

    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n = struct.unpack("<Q", mm[:8])[0]
    header = _json.loads(mm[8:8 + n])
    base = 8 + n
    tensors, refs = {}, {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            raise SystemExit(f"{name}: dtype {meta['dtype']} unsupported (want F32)")
        s, e = meta["data_offsets"]
        tensors[name] = np.frombuffer(mm, dtype=np.float32, count=(e - s) // 4,
                                      offset=base + s).reshape(meta["shape"])
        refs[name] = (base + s, e - s, meta["shape"])
    return tensors, refs


def export_safetensors(model_dir, out_dir):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    W, refs = _load_safetensors(os.path.join(model_dir, "model.safetensors"))
    # External-data location is relative to the .onnx file; keep the
    # safetensors beside it (copied/symlinked below if needed).
    ext_location = "model.safetensors"
    nodes, inits = [], []
    counter = [0]

    def uniq(prefix):
        counter[0] += 1
        return f"{prefix}_{counter[0]}"

    def init(name, arr):
        if name in refs:  # weight: external reference, zero copy
            offset, length, shape = refs[name]
            t = TensorProto()
            t.name, t.data_type = name, TensorProto.FLOAT
            t.dims.extend(shape)
            t.data_location = TensorProto.EXTERNAL
            for key, val in (("location", ext_location), ("offset", str(offset)),
                             ("length", str(length))):
                entry = t.external_data.add()
                entry.key, entry.value = key, val
            inits.append(t)
            return name
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr, dtype=np.float32), name=name))
        return name

    def node(op, inputs, attrs=None, prefix="n"):
        out = uniq(prefix)
        nodes.append(helper.make_node(op, inputs, [out], **(attrs or {})))
        return out

    def linear(x, wname, bname):
        # Gemm is rank-2 in ONNX; MatMul with a transposed-weight
        # node + broadcast bias handles [B,T,C]. Transpose of an
        # external-data initializer is folded by ORT at load.
        wt = node("Transpose", [init(wname, W[wname])], {"perm": [1, 0]}, "wt")
        y = node("MatMul", [x, wt], None, "matmul")
        return node("Add", [y, init(bname, W[bname])], None, "bias")

    def layernorm(x, prefix):
        return node("LayerNormalization",
                    [x, init(prefix + ".weight", W[prefix + ".weight"]),
                     init(prefix + ".bias", W[prefix + ".bias"])],
                    {"axis": -1, "epsilon": cfg.get("layer_norm_eps", 1e-5)}, "ln")

    def gelu(x):
        return node("Gelu", [x], None, "gelu")

    # input_values [B,T] -> [B,1,T]
    axes_init = numpy_helper.from_array(np.array([1], dtype=np.int64), name="unsqueeze_axes")
    inits.append(axes_init)
    x = node("Unsqueeze", ["input_values", "unsqueeze_axes"], None, "unsq")

    # Feature extractor conv layers.
    for i in range(cfg["num_feat_extract_layers"]):
        p = f"wav2vec2.feature_extractor.conv_layers.{i}"
        x = node("Conv", [x, init(p + ".conv.weight", W[p + ".conv.weight"]),
                          init(p + ".conv.bias", W[p + ".conv.bias"])],
                 {"kernel_shape": [cfg["conv_kernel"][i]], "strides": [cfg["conv_stride"][i]]}, "conv")
        if cfg.get("feat_extract_norm") == "layer":
            x = node("Transpose", [x], {"perm": [0, 2, 1]}, "tr")
            x = layernorm(x, p + ".layer_norm")
            x = node("Transpose", [x], {"perm": [0, 2, 1]}, "tr")
        else:  # group norm == per-channel instance norm here
            x = node("InstanceNormalization",
                     [x, init(p + ".layer_norm.weight", W[p + ".layer_norm.weight"]),
                      init(p + ".layer_norm.bias", W[p + ".layer_norm.bias"])],
                     {"epsilon": 1e-5}, "gn")
        x = gelu(x)

    x = node("Transpose", [x], {"perm": [0, 2, 1]}, "tr")  # [B,T,512]
    x = layernorm(x, "wav2vec2.feature_projection.layer_norm")
    x = linear(x, "wav2vec2.feature_projection.projection.weight",
               "wav2vec2.feature_projection.projection.bias")

    # Positional conv embedding (weight_norm dim=2 folded in numpy).
    g = W["wav2vec2.encoder.pos_conv_embed.conv.weight_g"]
    v = W["wav2vec2.encoder.pos_conv_embed.conv.weight_v"]
    norm = np.sqrt((v ** 2).sum(axis=(0, 1), keepdims=True))
    pos_w = g * v / norm
    xt = node("Transpose", [x], {"perm": [0, 2, 1]}, "tr")
    k = cfg["num_conv_pos_embeddings"]
    pos = node("Conv", [xt, init("pos_conv.weight", pos_w),
                        init("wav2vec2.encoder.pos_conv_embed.conv.bias",
                             W["wav2vec2.encoder.pos_conv_embed.conv.bias"])],
               {"kernel_shape": [k], "pads": [k // 2, k // 2],
                "group": cfg["num_conv_pos_embedding_groups"]}, "posconv")
    if k % 2 == 0:  # SamePad: drop last time step
        starts = numpy_helper.from_array(np.array([0], dtype=np.int64), name="slice_starts")
        ends = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="slice_ends")
        saxes = numpy_helper.from_array(np.array([2], dtype=np.int64), name="slice_axes")
        inits += [starts, ends, saxes]
        pos = node("Slice", [pos, "slice_starts", "slice_ends", "slice_axes"], None, "samepad")
    pos = gelu(pos)
    pos = node("Transpose", [pos], {"perm": [0, 2, 1]}, "tr")
    x = node("Add", [x, pos], None, "addpos")

    stable = cfg.get("do_stable_layer_norm", False)
    if not stable:
        x = layernorm(x, "wav2vec2.encoder.layer_norm")

    heads = cfg["num_attention_heads"]
    head_dim = cfg["hidden_size"] // heads
    scale = init("attn_scale", np.array(head_dim ** -0.5, dtype=np.float32))

    def reshape(x, shape, name):
        s = numpy_helper.from_array(np.array(shape, dtype=np.int64), name=name)
        inits.append(s)
        return node("Reshape", [x, name], None, "reshape")

    for layer in range(cfg["num_hidden_layers"]):
        p = f"wav2vec2.encoder.layers.{layer}"
        residual = x
        h = layernorm(x, p + ".layer_norm") if stable else x
        q = linear(h, p + ".attention.q_proj.weight", p + ".attention.q_proj.bias")
        kk = linear(h, p + ".attention.k_proj.weight", p + ".attention.k_proj.bias")
        vv = linear(h, p + ".attention.v_proj.weight", p + ".attention.v_proj.bias")
        q = node("Transpose", [reshape(q, [0, 0, heads, head_dim], f"shape_q{layer}")],
                 {"perm": [0, 2, 1, 3]}, "tr")
        kk = node("Transpose", [reshape(kk, [0, 0, heads, head_dim], f"shape_k{layer}")],
                  {"perm": [0, 2, 3, 1]}, "tr")
        vv = node("Transpose", [reshape(vv, [0, 0, heads, head_dim], f"shape_v{layer}")],
                  {"perm": [0, 2, 1, 3]}, "tr")
        attn = node("MatMul", [q, kk], None, "attn")
        attn = node("Mul", [attn, scale], None, "scale")
        attn = node("Softmax", [attn], {"axis": -1}, "softmax")
        ctx = node("MatMul", [attn, vv], None, "ctx")
        ctx = node("Transpose", [ctx], {"perm": [0, 2, 1, 3]}, "tr")
        ctx = reshape(ctx, [0, 0, cfg["hidden_size"]], f"shape_ctx{layer}")
        ctx = linear(ctx, p + ".attention.out_proj.weight", p + ".attention.out_proj.bias")
        x = node("Add", [residual, ctx], None, "residual")
        if stable:
            ff = layernorm(x, p + ".final_layer_norm")
            ff = linear(ff, p + ".feed_forward.intermediate_dense.weight",
                        p + ".feed_forward.intermediate_dense.bias")
            ff = gelu(ff)
            ff = linear(ff, p + ".feed_forward.output_dense.weight",
                        p + ".feed_forward.output_dense.bias")
            x = node("Add", [x, ff], None, "residual")
        else:
            x = layernorm(x, p + ".layer_norm")
            ff = linear(x, p + ".feed_forward.intermediate_dense.weight",
                        p + ".feed_forward.intermediate_dense.bias")
            ff = gelu(ff)
            ff = linear(ff, p + ".feed_forward.output_dense.weight",
                        p + ".feed_forward.output_dense.bias")
            x = node("Add", [x, ff], None, "residual")
            x = layernorm(x, p + ".final_layer_norm")

    if stable:
        x = layernorm(x, "wav2vec2.encoder.layer_norm")
    logits = linear(x, "lm_head.weight", "lm_head.bias")
    nodes[-1].output[0] = "logits"

    graph = helper.make_graph(
        nodes, "wav2vec2-ctc",
        [helper.make_tensor_value_info("input_values", TensorProto.FLOAT, ["batch", "samples"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT,
                                       ["batch", "frames", cfg["vocab_size"]])],
        initializer=inits)
    model = helper.make_model(graph, producer_name="eovoice-export",
                              opset_imports=[helper.make_opsetid("", 20)])
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "model.onnx")
    onnx.save_model(model, onnx_path)
    for extra in ("vocab.json", "config.json", "model.safetensors"):
        src = os.path.join(model_dir, extra)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(os.path.join(out_dir, extra)):
            shutil.copy(src, os.path.join(out_dir, extra))
    print(f"safetensors {model_dir} -> {onnx_path} ({os.path.getsize(onnx_path)/1e6:.0f} MB)")
    return onnx_path


if __name__ == "__main__":
    main()
