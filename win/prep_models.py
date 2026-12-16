"""Prepared nets for 8-bit input (efficiency spec fixes 3 and 4): each source ONNX gets a uint8 NHWC input, with the
Cast to float, the scale the net needs and the NHWC -> NCHW Transpose folded into the graph, so the engine (and
ovbench --variant u8) hands the request bytes. Every other input, output and weight stays as it is.

    python win\\prep_models.py [MODELS]      MODELS defaults to <data>\\models: DESPUDDER_DATA, else %USERPROFILE%\\Projects\\deSpudder

Writes <MODELS>\\prepared\\*.onnx and manifest.json (per file: source and output sha256, the input's name, shape,
dtype, layout and value range). The four fetched files must match fetch_models' sha256; the SVDLUT backbone (from
export_svdlut.py) is prepared when present and skipped with a line otherwise.

YuNet: one channel (luma) in, conv0's weights summed over its three input channels (exact when the three channels are
equal, as bench feeds it), in three sizes, rows x cols: 640x640 (reference), 384x640 (the 640x360 image in its top 360
rows, the rest zero) and 192x320 (the 320x180 half-size image in its top 180 rows). The two smaller ones are a model
change: adopt only after the face-agreement check on the laptop.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_models import MODELS, models_dir, sha256  # noqa: E402

# source file -> (divisor, native layout). Ranges as bench and ov_h1h2.py feed them: YuNet 0-255 luma replicated into
# B, G, R (camera_probe.yunet_outputs); SVDLUT analysis224 of the 0-1 pre-chain frame (ov_h3); Longpipe 0-1 RGB
# (seg_eval); palm and landmarks u8 / 255, NHWC (gestures).
NETS = {
    "yunet.onnx": (None, "NCHW"),
    "svdlut_ppr10k_b_backbone.onnx": (255.0, "NCHW"),
    "medium_matting_landscape.onnx": (255.0, "NCHW"),
    "palm_detection_mediapipe_2023feb.onnx": (255.0, "NHWC"),
    "handpose_estimation_mediapipe_2023feb.onnx": (255.0, "NHWC"),
}
YUNET_SIZES = [(640, 640), (384, 640), (192, 320)]  # rows x cols (the ONNX input is N, C, H, W)
PINNED = {name: want for name, _, want in MODELS}


def out_name(src: str, rows=None, cols=None) -> str:
    stem = src.removesuffix(".onnx")
    return f"{stem}.u8.{rows}x{cols}.onnx" if rows else f"{stem}.u8.onnx"


def prepare(src: Path, dst: Path, div, layout: str, rows=None, cols=None) -> dict:
    """Write dst from src with a uint8 NHWC first input; rows/cols (YuNet only) also make it 1-channel at that size."""
    m = onnx.load(str(src))
    g = m.graph
    x = g.input[0]
    name = x.name
    d = [v.dim_value for v in x.type.tensor_type.shape.dim]
    n, c, h, w = d if layout == "NCHW" else (d[0], d[3], d[1], d[2])
    inner = f"{name}__f32"
    for node in g.node:
        node.input[:] = [inner if i == name else i for i in node.input]
    pre, t = [], f"{name}__cast"
    pre.append(helper.make_node("Cast", [name], [t], to=TensorProto.FLOAT))
    if div:
        g.initializer.append(numpy_helper.from_array(np.array(div, np.float32), f"{name}__div"))
        pre.append(helper.make_node("Div", [t, f"{name}__div"], [t + "_s"]))
        t += "_s"
    if layout == "NCHW":
        pre.append(helper.make_node("Transpose", [t], [t + "_t"], perm=[0, 3, 1, 2]))
        t += "_t"
    pre[-1].output[0] = inner
    nodes = pre + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    if rows:
        users = [nd for nd in g.node if inner in nd.input]
        assert len(users) == 1 and users[0].op_type == "Conv", "YuNet's input should feed one Conv"
        wname = users[0].input[1]
        assert sum(wname in nd.input for nd in g.node) == 1, "conv0's weight is shared"
        init = next(i for i in g.initializer if i.name == wname)
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).sum(axis=1, keepdims=True), wname))
        c, h, w = 1, rows, cols
        # output lengths follow the input size (every Reshape is [1, -1, k]): re-infer them
        del g.value_info[:]
        for o in g.output:
            o.type.tensor_type.ClearField("shape")
    x.type.tensor_type.elem_type = TensorProto.UINT8
    for v, s in zip(x.type.tensor_type.shape.dim, (n, h, w, c)):
        v.Clear()
        v.dim_value = s
    if rows:
        m = shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return {"input": {"name": name, "shape": [n, h, w, c], "dtype": "uint8", "layout": "NHWC",
                      "value_range": [0, 255],
                      "graph_feeds": f"{'x / 255' if div else 'x'} as float32 {layout}" + (
                          ", conv0 summed over channels (1-channel luma)" if rows else "")},
            "outputs": {o.name: [v.dim_value for v in o.type.tensor_type.shape.dim] for o in m.graph.output}}


def main() -> int:
    src_dir = models_dir()
    dst_dir = src_dir / "prepared"
    manifest, bad = {}, 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src, (div, layout) in NETS.items():
        p = src_dir / src
        if not p.exists():
            print(f"SKIP {src}: not in {src_dir}" + (" (export_svdlut.py makes it)" if "svdlut" in src else ""))
            bad += src in PINNED
            continue
        got = sha256(p)
        if src in PINNED and got != PINNED[src]:
            print(f"BAD {src}: sha256 {got} is not fetch_models' pin")
            bad += 1
            continue
        for rows, cols in YUNET_SIZES if src == "yunet.onnx" else [(None, None)]:
            dst = dst_dir / out_name(src, rows, cols)
            info = prepare(p, dst, div, layout, rows, cols)
            manifest[dst.name] = {"source": src, "source_sha256": got, "sha256": sha256(dst), **info}
            print(f"OK  {manifest[dst.name]['sha256']}  {dst}")
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {dst_dir / 'manifest.json'}" + (f"; {bad} source(s) missing or bad" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
