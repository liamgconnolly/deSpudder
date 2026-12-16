#!/usr/bin/env python3
"""Mask helpers from upstream's person-segmentation study (g0-eval), kept for win/ov_h3.py: frame decode
(`stream_frames`), the CPU ONNX session (`ort_session`), the network feed (`prep`), the guided upsample (`guided_up`)
and the boundary and flicker metrics (`contour`, `dist_to`, `boundary_f`, `flicker_run`).
"""
import os
import subprocess
import sys
from pathlib import Path

THREADS = 6
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(THREADS))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import chains  # noqa: E402  (read-only use: constants)

cv2.setNumThreads(THREADS)

CLIPS = Path.home() / ".local/share/clearvideo/clips"
OUT = CLIPS / "seg"
CACHE = OUT / "cache"
W, H = chains.W, chains.H

GF_R, GF_EPS = 8, 1e-3  # the guided upsample of every model: radius in 1080p pixels, eps on a [0, 1] guide
IMNET_MEAN, IMNET_STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def stream_frames(clip, start, stop, threads=3):
    """Yield (index, rgb uint8 HxWx3) for start <= index < stop, decoded by ffmpeg with a bounded thread count."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", str(threads), "-i", str(clip), "-fps_mode",
           "passthrough", "-vf", f"select=gte(n\\,{start})", "-frames:v", str(stop - start), "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    i = start
    try:
        while i < stop:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield i, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def pre_path(take, i):
    return CACHE / "frames" / take / f"pre_{i:04d}.png"


def load_png(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def ort_session(path, threads=THREADS, lean=False, spin=True):
    """One CPU session. `lean`: no memory arena / pattern planning (big models: BiRefNet)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.log_severity_level = 3
    if lean:
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    if not spin:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # spin-wait inflates CPU time
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def prep(kind, img, h, w):
    """1080p RGB uint8 -> the network feed (an area-averaged downscale, as the engine's box downscale would give)."""
    x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if kind in ("mp", "mpmc"):
        return x[None]  # NHWC, [0, 1]
    if kind in ("modnet", "ppmat", "pphs"):
        x = (x - 0.5) / 0.5  # [-1, 1]
    elif kind == "birefnet":
        x = (x - IMNET_MEAN) / IMNET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # NCHW (rvm, lp: [0, 1])


def guide_of(img):
    return img.astype(np.float32) / 255


def guided_up(lo, guide):
    """The same upsample for every model: bilinear to 1080p, then a guided filter on the frame (r=8, eps=1e-3)."""
    up = cv2.resize(lo.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.ximgproc.guidedFilter(guide, up, GF_R, GF_EPS), 0, 1)


K3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
BAND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))  # +-8 px around a contour


def contour(fg):
    """1-px inner contour of a bool mask. The frame border is not a contour (the person is cut by it)."""
    er = cv2.erode(fg.astype(np.uint8) * 255, K3, borderType=cv2.BORDER_CONSTANT, borderValue=255)
    return fg & (er == 0)


def dist_to(b):
    """Distance of every pixel to the nearest True pixel of b."""
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)


def boundary_f(pb, gb, dp, dg, taus, box=None):
    """Boundary F-measure at each tolerance (px): precision = share of the prediction's contour within tau of the
    teacher's, recall the other way round. `box` = (y0, y1, x0, x1) keeps only the contour pixels inside it."""
    if box is not None:
        y0, y1, x0, x1 = box
        pb, gb, dp, dg = pb[y0:y1, x0:x1], gb[y0:y1, x0:x1], dp[y0:y1, x0:x1], dg[y0:y1, x0:x1]
    n_p, n_g = int(pb.sum()), int(gb.sum())
    out = {}
    for t in taus:
        if n_p == 0 and n_g == 0:
            out[t] = 1.0
        elif n_p == 0 or n_g == 0:
            out[t] = 0.0
        else:
            p, r = float((dg[pb] <= t).mean()), float((dp[gb] <= t).mean())
            out[t] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return out


def flicker_run(lo, take, a, b, get=None):
    """Mean |m_t - m_(t-1)| of the upsampled masks over frames a..b-1: in the +-8 px band around the contours of
    both frames, over the whole frame, and the foreground-area change (% of the frame) between frames."""
    prev, prev_c, band_v, all_v, area_v = None, None, [], [], []
    for i in range(a, b):
        M = get(i) if get else guided_up(lo[i], guide_of(load_png(pre_path(take, i))))
        c = contour(M > 0.5)
        if prev is not None:
            band = cv2.dilate((c | prev_c).astype(np.uint8), BAND) > 0
            diff = np.abs(M - prev)
            band_v.append(float(diff[band].mean()) if band.any() else 0.0)
            all_v.append(float(diff.mean()))
            area_v.append(abs(float((M > 0.5).mean() - (prev > 0.5).mean())) * 100)
        prev, prev_c = M, c
    return dict(band=float(np.mean(band_v)) * 100, all=float(np.mean(all_v)) * 100, area_pct=float(np.mean(area_v)))
