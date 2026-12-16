"""Float references for cv-npu's tests (`tests/decoders.rs`, `tests/nets.rs`) and clearvideo's hand decoder test, from
bench/ on synthetic data (seeded noise, no camera images):

    cd win && uv run python ../engine/crates/cv-npu/tests/decoder_ref.py OUT [MODELS]

OUT gets raw little-endian arrays (*.bin) and ref.json. Decoders: YuNet's `camera_probe.decode_faces` on synthetic
outputs, the Longpipe alpha rounding of `background.Oracle`, `net_ref.Svdlut.params` on synthetic features (needs
CLEARVIDEO_WEIGHTS with the SVDLUT checkpoint), `gestures.decode_palms` / `decode_landmarks`. With MODELS (the prepared
directory of win/prep_models.py): each prepared net run by OpenVINO on the CPU at f32 on random u8 inputs, inputs and
outputs saved for the engine's `Nets` to match.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "bench"))
import background  # noqa: E402
import camera_probe  # noqa: E402
import gestures  # noqa: E402

YUNET_NAMES = [f"{k}_{s}" for k in ("cls", "obj", "bbox") for s in (8, 16, 32)]


def save(out, name, a, dtype):
    np.ascontiguousarray(a, dtype).tofile(out / f"{name}.bin")


def faces_json(faces):
    return [[*map(int, f[0]), float(f[1])] for f in faces]


def yunet_case(rng, rows=640):
    """Synthetic YuNet outputs: low scores everywhere, some cells (often clustered) high, random boxes."""
    o = {}
    for s in (8, 16, 32):
        n = (rows // s) * (640 // s)
        cls = rng.random(n, np.float32) * 0.3
        obj = rng.random(n, np.float32) * 0.3
        hot = rng.choice(n, size=rng.integers(0, 40), replace=False)
        cls[hot] = 0.5 + 0.5 * rng.random(hot.size, np.float32)
        obj[hot] = 0.5 + 0.5 * rng.random(hot.size, np.float32)
        bbox = np.stack([rng.uniform(-0.5, 1.5, n), rng.uniform(-0.5, 1.5, n),
                         rng.uniform(-1, 3.5, n), rng.uniform(-1, 3.5, n)], 1).astype(np.float32)
        o[f"cls_{s}"], o[f"obj_{s}"], o[f"bbox_{s}"] = cls[None, :, None], obj[None, :, None], bbox[None]
    return o


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261216)
    ref = {}

    cases = [yunet_case(rng) for _ in range(32)]
    save(out, "yunet_out", np.concatenate([c[n].ravel() for c in cases for n in YUNET_NAMES]), "<f4")
    ref["yunet"] = [faces_json(camera_probe.decode_faces(c)[0]) for c in cases]

    alpha = rng.uniform(-0.2, 1.2, (1, 1, 320, 512)).astype(np.float32)
    oracle = object.__new__(background.Oracle)
    oracle.sess, oracle.name = type("Stub", (), {"run": lambda self, *a, **k: [alpha]})(), "rgb"
    save(out, "alpha", alpha, "<f4")
    save(out, "alpha_ref", oracle(np.zeros((320, 512, 3), np.uint8)), "u1")

    try:
        import net_ref
        svd = net_ref.Svdlut()
    except Exception as e:  # no checkpoint here
        print(f"SKIP svdlut: {e}")
    else:
        feats = (rng.random((4, 512)) * 2).astype(np.float32)
        save(out, "svd_feat", feats, "<f4")
        preds = []
        for f in feats:
            svd.reset()
            preds += [t.numpy().ravel() for t in svd.params(f, ema=0.0)]
        save(out, "svd_pred", np.concatenate(preds), "<f4")

    palm_boxes, palm_logits, palms = [], [], []
    coeffs = gestures.letterbox_coeffs(1920, 1080)
    for _ in range(16):
        b = np.concatenate([rng.uniform(-20, 20, (2016, 2)), rng.uniform(-5, 60, (2016, 2)),
                            rng.uniform(-40, 40, (2016, 14))], 1).astype(np.float32)
        lg = rng.uniform(-8, 1, 2016).astype(np.float32)
        lg[rng.choice(2016, 12, replace=False)] = rng.uniform(0, 6, 12)
        palm_boxes.append(b)
        palm_logits.append(lg)
        palms.append([[*p.box, *p.keypoints.ravel(), p.score] for p in gestures.decode_palms(b, lg, coeffs)])
    save(out, "palm_boxes", np.stack(palm_boxes), "<f4")
    save(out, "palm_logits", np.stack(palm_logits), "<f4")
    ref["palm_coeffs"] = coeffs.tolist()
    ref["palms"] = palms

    lm_raw, lm_presence, lm_coeffs, hands = [], [], [], []
    for _ in range(16):
        raw = rng.uniform(-10, 234, 63).astype(np.float32)
        pres = np.float32(rng.random())
        c = gestures.Roi(rng.uniform(0, 1920), rng.uniform(0, 1080), rng.uniform(50, 600),
                         rng.uniform(-np.pi, np.pi)).coeffs()
        h = gestures.decode_landmarks(raw, pres, c)
        lm_raw.append(raw)
        lm_presence.append(pres)
        lm_coeffs.append(c.ravel())
        hands.append([*h.points.ravel(), h.presence])
    save(out, "lm_raw", np.stack(lm_raw), "<f4")
    save(out, "lm_presence", np.array(lm_presence), "<f4")
    save(out, "lm_coeffs", np.stack(lm_coeffs), "<i4")
    ref["hands"] = hands

    if len(sys.argv) > 2:
        import openvino as ov

        models = Path(sys.argv[2])
        core = ov.Core()
        core.set_property("CPU", {"INFERENCE_PRECISION_HINT": "f32"})

        def run(file, x):
            c = core.compile_model(str(models / file), "CPU")
            r = c.create_infer_request()
            r.infer({0: x})
            return {n: r.get_tensor(o).data.copy() for o in c.outputs for n in o.get_names()}

        luma = rng.integers(0, 256, (360, 640), dtype=np.uint8)
        x = np.zeros((1, 640, 640, 1), np.uint8)
        x[0, :360, :, 0] = luma
        ref["net_faces"] = faces_json(camera_probe.decode_faces(run("yunet.u8.640x640.onnx", x))[0])
        save(out, "net_luma", luma, "u1")
        rgb224 = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        save(out, "net_rgb224", rgb224, "u1")
        save(out, "net_features", run("svdlut_ppr10k_c_backbone.u8.onnx", rgb224[None])["features"], "<f4")
        rgbx = rng.integers(0, 256, (320, 512, 4), dtype=np.uint8)
        save(out, "net_rgbx", rgbx, "u1")
        a = run("medium_matting_landscape.u8.onnx", rgbx[None, :, :, :3])["alpha"]
        save(out, "net_alpha", (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "u1")
        palm = rng.integers(0, 256, (192, 192, 3), dtype=np.uint8)
        save(out, "net_palm", palm, "u1")
        p = run("palm_detection_mediapipe_2023feb.u8.onnx", palm[None])
        save(out, "net_palm_boxes", p["Identity"], "<f4")
        save(out, "net_palm_logits", p["Identity_1"], "<f4")
        crops = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
        save(out, "net_crops", crops, "u1")
        lms = [run("handpose_estimation_mediapipe_2023feb.u8.onnx", c[None]) for c in crops]
        save(out, "net_landmarks", np.stack([np.concatenate([l[f"Identity{s}"].ravel() for s in ("", "_1", "_2", "_3")])
                                             for l in lms]), "<f4")

    (out / "ref.json").write_text(json.dumps(ref) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
