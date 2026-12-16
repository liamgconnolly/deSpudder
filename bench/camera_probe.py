#!/usr/bin/env python3
"""YuNet face detection for the bench reference: the model session, its input (`yunet_outputs`) and the decode
(`decode_faces`, `detect_faces`, `detect_face`) that engine cv-npu face.rs ports.
"""
import functools
from pathlib import Path

import numpy as np

W, H = 1920, 1080

YUNET = Path.home() / ".cache/clearvideo/models/yunet.onnx"


@functools.cache
def _yunet():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not YUNET.exists():
        return None
    return ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])


FACE_THRESHOLD = 0.6  # a cell is a face candidate at this score or above
FACE_SCRATCH = 64  # candidates kept for the NMS: the highest scores (the engine's fixed scratch)
FACE_MAX = 4  # faces returned
FACE_NMS_IOU = 0.3  # a candidate overlapping a better one by more than this IoU (clipped float boxes) is dropped
FACE_MIN_WIDTH = (2, 5)  # a face narrower than 2/5 of the widest kept one is dropped: 5 * w < 2 * widest


def yunet_outputs(gray):
    """YuNet (opencv_zoo 2023mar, fixed 640x640 input) on a 640x360 luma frame: its outputs by name, or None without
    the model. Dark frames are stretched (no-op on lit ones)."""
    s = _yunet()
    if s is None:
        return None
    h, w = gray.shape
    g = gray.astype(np.float32)
    g *= 255 / max(float(np.percentile(g, 99.5)), 16.0)  # stretch dark frames; no-op on lit ones
    x = np.zeros((1, 3, 640, 640), np.float32)
    x[0, :, :h, :w] = np.minimum(g, 255)  # luma replicated into B, G, R
    return dict(zip((o.name for o in s.get_outputs()), s.run(None, {s.get_inputs()[0].name: x})))


def _face_box(box, h, w):
    """A cell's (cx, cy, bw, bh) in 640x360 pixels -> (clipped float corners, the 1080p int box)."""
    cx, cy, bw, bh = box
    x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x1, y1 = min(w, cx + bw / 2), min(h, cy + bh / 2)
    k = W / w
    return (float(x0), float(y0), float(x1), float(y1)), (int(x0 * k), int(y0 * k), int((x1 - x0) * k), int((y1 - y0) * k))


def _core_empty(box):
    """The face core of a 1080p (x, y, w, h) box, the inner 60 % `[y + h//5, y + 4h//5) x [x + w//5, x + 4w//5)` in
    integer pixels (what FaceStat and `golden._core_mean` measure), has no pixel: the box is under 2 px wide or high."""
    return box[2] // 5 >= 4 * box[2] // 5 or box[3] // 5 >= 4 * box[3] // 5


def _iou_over(a, b, limit):
    """IoU of two clipped float boxes (x0, y0, x1, y1) is above `limit`."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union > limit


def decode_faces(out, h=360, w=640, width_rule=True, limit=FACE_MAX):
    """The faces of YuNet's outputs `out` (a `yunet_outputs` dict) in a h x w frame: ([(box, score, stride, cell)], info).

    Every cell with score sqrt(cls * obj) >= FACE_THRESHOLD is a candidate; the FACE_SCRATCH highest are kept, ordered
    by score (descending), then stride 8, 16, 32, then row-major cell. A candidate whose box has an empty face core
    (`_core_empty`: under 2 px wide or high in 1080p pixels, after clipping both corners to the frame) is dropped; the
    greedy NMS drops those with IoU above FACE_NMS_IOU with a better kept one (on the clipped float boxes); faces
    narrower than 40 % of the widest survivor go; the FACE_MAX best remain. `box` is (x, y, w, h) in 1080p pixels,
    `score` the unrounded cell score.
    `info`: above (all candidates), overflow (more than FACE_SCRATCH), nms (survivors of the NMS), kept, best (the
    best cell score over all cells, whatever the threshold) and its raw cell (stride, cell). `width_rule=False` keeps the
    narrow faces and `limit` raises the cap (test-data calibration only)."""
    cands, best = [], (0.0, None)
    for k, st in enumerate((8, 16, 32)):
        score = np.sqrt(np.clip(out[f"cls_{st}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{st}"][0, :, 0], 0, 1))
        i = int(np.argmax(score))
        if score[i] > best[0]:
            best = (float(score[i]), (st, i))
        cands += [(float(score[j]), k, int(j)) for j in np.flatnonzero(score >= FACE_THRESHOLD)]
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    info = {"above": len(cands), "overflow": len(cands) > FACE_SCRATCH, "best": best[0], "best_cell": best[1]}
    kept = []
    for sc, k, i in cands[:FACE_SCRATCH]:
        st = (8, 16, 32)[k]
        r, c = divmod(i, 640 // st)
        b = out[f"bbox_{st}"][0, i]
        clip, box = _face_box(((c + b[0]) * st, (r + b[1]) * st, np.exp(b[2]) * st, np.exp(b[3]) * st), h, w)
        if not _core_empty(box) and not any(_iou_over(clip, f[4], FACE_NMS_IOU) for f in kept):
            kept.append((box, sc, st, i, clip))
    info["nms"] = len(kept)
    widest = max((f[0][2] for f in kept), default=0) if width_rule else 0
    kept = [f for f in kept if FACE_MIN_WIDTH[1] * f[0][2] >= FACE_MIN_WIDTH[0] * widest][:limit]
    info["kept"] = len(kept)
    return [f[:4] for f in kept], info


def detect_faces(gray):
    """The faces in a 640x360 luma frame with YuNet: ([((x, y, w, h) in 1080p coordinates, score)], best cell score),
    best first (`decode_faces`); scores rounded to 3 decimals."""
    out = yunet_outputs(gray)
    if out is None:
        return [], 0.0
    faces, info = decode_faces(out, *gray.shape)
    return [(f[0], round(f[1], 3)) for f in faces], round(info["best"], 3)


def detect_face(gray):
    """The best face in a 640x360 luma frame, as ((x, y, w, h) in 1080p coordinates or None, score): the first of
    `detect_faces` (the highest score of the faces kept); without one, None and the best cell's score."""
    faces, best = detect_faces(gray)
    return faces[0] if faces else (None, best)
