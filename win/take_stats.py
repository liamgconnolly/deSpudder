"""Bare-webcam brightness and noise on raw NV12 takes (plan rev 11), with bench's own definitions
(bench/chains.py run_chain metrics with no stages: face-core luma, frame_noise between consecutive frames,
p1/p50/p99 luma, clipped %). Computed twice: on RGB converted from NV12 (bench's luma, Rec. 709 weights, 0-255) and
directly on the NV12 Y plane, whose numbers are video-range codes (16-235), not comparable with the RGB side or with
upstream's reference 31; its clipped figure counts codes >= 235 (nominal white). Every number is the mean over the n
frames read (bench's run_chain reports its last frame instead). The input is NV12 decoded by the camera driver, not
upstream's ffmpeg MJPEG decode.

    uv run --project win python win\\take_stats.py <take.nv12> [--frames 300]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import benchwin  # first: stubs and data paths
import cv2
import numpy as np

import camera_probe as cp
import chains

cp.YUNET = benchwin.MODELS / "yunet.onnx"


def core(lum, face):
    fx, fy, fw, fh = face
    return float(lum[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5].mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("take", type=Path)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--start", type=int, default=60, help="skip the camera's start-up frames (exposure settling)")
    a = ap.parse_args()
    take = a.take if a.take.exists() else benchwin.RECORDINGS / a.take
    meta = benchwin.take_meta(take)
    n = min(a.start + a.frames, meta["frames"])
    if n <= a.start + 1:
        sys.exit(f"{take.name} has {meta['frames']} frames: nothing after --start {a.start}")
    out = {"take": take.name, "start": a.start, "frames": n - a.start, "of": meta["frames"], "assumed": meta["assumed"],
           "input": "NV12 decoded by the camera driver (not upstream's ffmpeg MJPEG decode)"}
    face = None
    sides = {"rgb": {"noise": [], "face": [], "p": [], "clip": []}, "y": {"noise": [], "face": [], "p": [], "clip": []}}
    clip_at = {"rgb": 254, "y": 235}  # y: video-range codes, nominal white 235
    prev = {}
    for i, _, rgb in benchwin.take_frames(take, a.start, n):
        if face is None:  # the face of the first frame where YuNet finds one (bench's detect_face, 640x360 luma)
            gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
            face = cp.detect_face(gray)[0]
        lums = {"rgb": rgb @ chains.LUMA, "y": benchwin.take_luma(take, i).astype(np.float32)}
        for k, lum in lums.items():
            s = sides[k]
            if k in prev:
                s["noise"].append(chains.frame_noise(prev[k], lum))
            prev[k] = lum
            s["p"].append(np.percentile(lum[::4, ::4], (1, 50, 99)))
            s["clip"].append(float(((rgb.max(axis=2) if k == "rgb" else lum) >= clip_at[k]).mean() * 100))
            if face is not None:
                s["face"].append(core(lum, face))
    out["face"] = None if face is None else [int(v) for v in face]
    out["aggregate"] = f"mean over {n - a.start} frames (bench's run_chain reports its last frame)"
    for k, s in sides.items():
        out[k] = {"temporal_noise_dn": round(float(np.mean(s["noise"])), 3) if s["noise"] else None,
                  "face_luma": round(float(np.mean(s["face"])), 2) if s["face"] else None,
                  "p1_p50_p99": [round(float(v), 1) for v in np.mean(s["p"], axis=0)],
                  "clipped_hi_pct": round(float(np.mean(s["clip"])), 3), "clipped_at": clip_at[k],
                  "units": "RGB 0-255 (bench's luma)" if k == "rgb" else "video-range codes (16-235), Y plane"}
        print(f"{'rgb' if k == 'rgb' else 'y (video-range codes)'}: face luma {out[k]['face_luma']}, noise "
              f"{out[k]['temporal_noise_dn']} DN, p1/p50/p99 {out[k]['p1_p50_p99']}, clipped (>= {clip_at[k]}) "
              f"{out[k]['clipped_hi_pct']} %  (mean over n {n - a.start} frames of {meta['frames']})")
    if face is None:
        print("no face found: face luma not measured")
    res = benchwin.DATA / "results" / f"stats-{take.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(benchwin.redact(json.dumps(out, indent=1)))
    print(f"wrote {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
