"""Check prep_models.py on OpenVINO's CPU device at f32, synthetic random inputs only.

    uv run --project win python win\\test_prep_models.py [MODELS]      (MODELS as prep_models.py; prepares into a temp dir)

Gates (exit 1 if one fails): each prepared u8 net vs its source fed the same values as float32, max abs diff <= 1e-4;
YuNet 1-channel 640x640 vs the 3-channel source with the luma replicated, <= 1e-5. Reported, not gated: YuNet 384x640
and 192x320 vs the 640x640 reference on the cells that cover the image. A missing source is NOT RUN (exit 1).
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")  # as the other harness scripts

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_models as P  # noqa: E402

core = ov.Core()
rng = np.random.default_rng(0)


def run(path, x) -> dict:
    c = core.compile_model(str(path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    r = c.infer_new_request({0: x})
    return {o.get_any_name(): r[o] for o in c.outputs}


def maxdiff(a: dict, b: dict) -> float:
    return max(float(np.abs(a[k] - b[k]).max()) for k in a)


def main() -> int:
    src_dir = P.models_dir()
    tmp = Path(tempfile.mkdtemp())
    fails = 0
    yunet = {}
    for src, (div, layout) in P.NETS.items():
        if not (src_dir / src).exists():
            print(f"NOT RUN {src}: missing in {src_dir}")
            fails += 1
            continue
        for rows, cols in P.YUNET_SIZES if src == "yunet.onnx" else [(None, None)]:
            dst = tmp / P.out_name(src, rows, cols)
            shape = P.prepare(src_dir / src, dst, div, layout, rows, cols)["input"]["shape"]
            if rows:
                yunet[(rows, cols)] = dst
                if rows != 640:
                    continue
            u8 = rng.integers(0, 256, shape, dtype=np.uint8)
            f = u8.astype(np.float32) / div if div else u8.astype(np.float32)
            if layout == "NCHW":
                f = f.transpose(0, 3, 1, 2)
            if rows:
                f = np.repeat(f, 3, axis=1)  # the luma replicated into the source's three channels
            d = maxdiff(run(dst, u8), run(src_dir / src, np.ascontiguousarray(f)))
            gate = 1e-5 if rows else 1e-4
            ok = d <= gate
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'} {dst.name}: max abs diff vs {src} {d:.3g} (gate {gate:g})")
    if (640, 640) in yunet:
        # smooth random 640x360 luma (a blurred noise field), so the half-size variant sees the same scene
        img = cv2.resize(rng.integers(0, 256, (23, 40), dtype=np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC)
        x640 = np.zeros((1, 640, 640, 1), np.uint8)
        x640[0, :360, :, 0] = img
        ref = run(yunet[(640, 640)], x640)
        for (rows, cols), path in yunet.items():
            if rows == 640:
                continue
            x = np.zeros((1, rows, cols, 1), np.uint8)
            k = 640 // cols  # 1 for 384x640, 2 for 192x320 (ref stride = k x this model's stride)
            x[0, : 360 // k, :, 0] = img if k == 1 else cv2.resize(img, (cols, 360 // k), interpolation=cv2.INTER_AREA)
            out = run(path, x)
            line = []
            for kind in ("cls", "obj", "bbox", "kps"):
                worst = 0.0
                for st in (8, 16, 32):
                    if f"{kind}_{st * k}" not in ref:
                        continue
                    gc = cols // st  # same grid width in both
                    img_rows = -(-360 // k // st)  # cell rows that cover the image
                    a = out[f"{kind}_{st}"].reshape(rows // st, gc, -1)[:img_rows]
                    b = ref[f"{kind}_{st * k}"].reshape(640 // (st * k), gc, -1)[:img_rows]
                    worst = max(worst, float(np.abs(a - b).max()))
                line.append(f"{kind} {worst:.3g}")
            print(f"REPORT yunet {rows}x{cols} vs 640x640 on the image's cells (stride x{k}): max abs diff " + ", ".join(line))
    print("all gates pass" if not fails else f"{fails} gate(s) failed or not run")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
