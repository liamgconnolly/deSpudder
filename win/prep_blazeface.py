"""BlazeFace full range (MediaPipe face_detection_full_range.tflite, Apache-2.0) prepared for the engine's face input
(`face_model = blaze`), as an OpenVINO IR beside prep_models.py's ONNX:

    prepared/blazeface_full.u8.360x640.xml/.bin   luma: uint8 [1,360,640,1], the 640x360 face luma YuNet gets
        -> regressors [1,2304,16], classificators [1,2304,1] (the tflite's own outputs, unchanged)

The graph does MediaPipe's ImageToTensor for a 16:9 frame in front of the net: x / 127.5 - 1, a bilinear resize to
192x108 (half-pixel centres, as ONNX and torch), letterboxed into 192x192 (42 rows of -1, black, above and below), the luma copied into
R, G and B. The detector was trained on colour; luma in is the same compromise YuNet makes here.

    python win\\prep_blazeface.py [MODELS]      MODELS defaults to <data>\\models (fetch_models.models_dir)

Downloads the tflite (sha256-checked), writes the IR, adds it to prepared/manifest.json (run prep_models.py first: it
rewrites the manifest), and checks the IR on OpenVINO's CPU against the tflite fed the same preprocessing done in torch.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from fetch_models import fetch, models_dir, sha256  # noqa: E402

URL = "https://storage.googleapis.com/mediapipe-assets/face_detection_full_range.tflite"
SHA = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"
OUT = "blazeface_full.u8.360x640.xml"
ROWS, COLS, SIDE, PAD = 360, 640, 192, 42  # 640x360 -> 192x108, (192 - 108) / 2 rows above and below


def main() -> int:
    import openvino as ov
    from openvino import opset13 as op

    src_dir = models_dir()
    src = src_dir / "face_detection_full_range.tflite"
    if not fetch(src, URL, SHA):
        return 1
    core = ov.Core()
    net = core.read_model(str(src))
    luma = op.parameter([1, ROWS, COLS, 1], ov.Type.u8, name="luma")
    x = op.subtract(op.multiply(op.convert(luma, ov.Type.f32), np.float32(2 / 255)), np.float32(1))
    x = op.interpolate(x, np.array([SIDE * ROWS // COLS, SIDE], np.int64), "linear_onnx", "sizes",
                       axes=np.array([1, 2], np.int64), coordinate_transformation_mode="half_pixel")
    x = op.pad(x, np.array([0, PAD, 0, 0], np.int64), np.array([0, PAD, 0, 0], np.int64), "constant",
               np.float32(-1))
    x = op.concat([x, x, x], 3)
    (inner,) = net.get_parameters()
    for t in list(inner.output(0).get_target_inputs()):
        t.replace_source_output(x.output(0))
    model = ov.Model(net.get_results(), [luma], "blazeface_full_u8")
    dst_dir = src_dir / "prepared"
    dst = dst_dir / OUT
    ov.save_model(model, str(dst), compress_to_fp16=False)

    # check: the IR against the tflite fed the same preprocessing in torch, on random and on smooth luma
    import torch
    import torch.nn.functional as F

    f32 = {"INFERENCE_PRECISION_HINT": "f32"}  # a bf16-capable CPU would otherwise default to bf16
    ir, ref = core.compile_model(str(dst), "CPU", f32), core.compile_model(str(src), "CPU", f32)  # net was rewired
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    worst = 0.0
    for img in (rng.integers(0, 256, (ROWS, COLS)), 128 + 100 * np.sin(xx / 40) * np.cos(yy / 30)):
        img = img.astype(np.uint8)
        t = torch.from_numpy(img.astype(np.float32) * (2 / 255) - 1)[None, None]
        t = F.interpolate(t, size=(SIDE * ROWS // COLS, SIDE), mode="bilinear", align_corners=False)
        t = F.pad(t, (0, 0, PAD, PAD), value=-1.0).repeat(1, 3, 1, 1).permute(0, 2, 3, 1).numpy()
        a, b = ir(img[None, :, :, None]), ref(t)
        for i in range(2):
            worst = max(worst, float(np.abs(a[i] - b[i]).max()))
    print(f"IR vs tflite on torch-preprocessed input: max abs error {worst:.2e}")
    if worst > 1e-2:  # outputs are box offsets in pixels (up to ~100) and logits
        print("BAD the IR's preprocessing does not match")
        return 1

    manifest_path = dst_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[OUT] = {
        "source": src.name, "source_sha256": SHA, "sha256": sha256(dst),
        "input": {"name": "luma", "shape": [1, ROWS, COLS, 1], "dtype": "uint8", "layout": "NHWC",
                  "value_range": [0, 255],
                  "graph_feeds": "x / 127.5 - 1, bilinear to 192x108, letterboxed to 192x192 with -1, luma to RGB"},
        "outputs": {o.get_any_name(): list(o.get_shape()) for o in model.outputs},
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"OK  {manifest[OUT]['sha256']}  {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
