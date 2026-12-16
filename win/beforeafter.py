"""Before/after look at one webcam take (plans: orchestrator Q1-PLAN rev 1). A CPU stand-in for the real engine: it
shows the look of upstream's shipped chain (bench/chains.py SHIPPED_CHAIN, 14_maf: adaptive denoise | SVDLUT c | tone
anchor | face-only lift | shadow toe | sharpen, default look), not its speed or power.

    uv run --project win python win\\beforeafter.py <take.nv12 or name in $D\\recordings> [--start N] [--frames N] [--blur] [--no-face] [--no-svdlut] [--sat1]

Writes only to <data>\\results\\private\\ (never committed, uploaded or shared):
  beforeafter-<take>.mp4          left: the raw take, right: 14_maf
  beforeafter-<take>-blur.mp4     the same with background blur on (--blur; needs the segmentation model)
  beforeafter-<take>-noface.mp4   the same with the face-aimed step off (--no-face: the chain sees no face, so the
                                  face-only lift does nothing; SVDLUT, trained on portrait retouches, and the denoise
                                  still run scene-wide and can change skin)
  beforeafter-<take>-nosvdlut.mp4 the same without the SVDLUT colour stage (--no-svdlut; a diagnostic, not a tuned
                                  look: the later stages were tuned with SVDLUT in front); with both flags, one video
                                  beforeafter-<take>-noface-nosvdlut.mp4 with both off
  beforeafter-<take>-sat1.mp4     the same with saturation 1.0 instead of the default look's 1.2 (--sat1: look step
                                  color -2); it combines with the two flags above into one video, e.g.
                                  beforeafter-<take>-noface-sat1.mp4
  beforeafter-<take><suffix>-<frame>.png  3 stills per video, side by side
Prints numbers only (frames, s/frame). Needs ffmpeg on PATH (or DESPUDDER_FFMPEG), and the SVDLUT checkpoint that
win\\export_svdlut.py fetches into <data>\\models\\weights.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchwin  # noqa: E402  (paths, stubs, private-folder guard; before any bench module)

os.environ.setdefault("CLEARVIDEO_WEIGHTS", str(benchwin.MODELS / "weights"))
import camera_probe as cp  # noqa: E402
import chains  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402


def encoder(path, w, h):
    """ffmpeg reading raw RGB frames on stdin, writing H.264 tagged BT.709 studio range (what Windows' players assume,
    so neither half shifts in colour). benchwin puts DESPUDDER_FFMPEG on PATH."""
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                             "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None, help="default: to the end of the take")
    ap.add_argument("--blur", action="store_true", help="also write a version with background blur on")
    ap.add_argument("--no-face", action="store_true", help="also write a version with no face-aimed processing (no face lift)")
    ap.add_argument("--no-svdlut", action="store_true", help="also write a version without the SVDLUT colour stage "
                    "(with --no-face: one version with both off)")
    ap.add_argument("--sat1", action="store_true", help="also write a version at saturation 1.0 (look color -2; "
                    "combines with --no-face and --no-svdlut into one version)")
    a = ap.parse_args()
    if a.start < 0 or (a.frames is not None and a.frames < 1):
        sys.exit("--start must be >= 0 and --frames >= 1")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found: put it on PATH or set DESPUDDER_FFMPEG (see win/README.md)")

    take = Path(a.take)
    take = take if take.exists() else benchwin.RECORDINGS / take
    take = benchwin.private(take if take.suffix == ".nv12" else take.parent / (take.name + ".nv12"))
    meta = benchwin.take_meta(take)
    if (meta["width"], meta["height"]) != (chains.W, chains.H):
        sys.exit(f"the take is {meta['width']}x{meta['height']}; the chain expects {chains.W}x{chains.H}")
    stop = meta["frames"] if a.frames is None else min(meta["frames"], a.start + a.frames)
    n = stop - a.start
    if n < 1:
        sys.exit("no frames in that range")
    # bench looks for YuNet under its own (redirected) home; fetch_models.py puts it in <data>\models (as take_stats.py)
    cp.YUNET = benchwin.MODELS / "yunet.onnx"
    if not cp.YUNET.exists():
        sys.exit(f"{cp.YUNET} missing (win\\fetch_models.py): without it no face is found and the face lift never runs")
    if any(w.startswith("(WARNING") for w in meta["assumed"]):
        sys.exit(f"the take's range is in doubt ({'; '.join(meta['assumed'])}): both halves would show wrong colours")
    out = benchwin.private(benchwin.DATA / "results" / "private")
    out.mkdir(parents=True, exist_ok=True)
    # Outputs of an earlier run of this take (stills, a -blur.mp4 this run would not replace) go first.
    old = re.compile(rf"beforeafter-{re.escape(take.stem)}(-blur|(?:-noface)?(?:-nosvdlut)?(?:-sat1)?)(-\d+\.png|\.mp4)")
    for f in out.iterdir():
        if old.fullmatch(f.name):
            f.unlink()

    if a.blur:
        import background

        if not background.QNET.exists():
            sys.exit(f"--blur needs the segmentation net's calibration {background.QNET}: run `python npu\\longpipe.py "
                     "calibrate` (bench's NPU build step) first, or leave --blur off")
    # Variants: suffix -> (look, the chain sees faces, SVDLUT on). --no-face, --no-svdlut and --sat1 make one variant.
    plain = "-noface" * a.no_face + "-nosvdlut" * a.no_svdlut + "-sat1" * a.sat1
    variants = {"": (None, True, True), **({"-blur": ({"background": "blur"}, True, True)} if a.blur else {}),
                **({plain: ({"color": -2} if a.sat1 else None, not a.no_face, not a.no_svdlut)} if plain else {})}
    runs, sees_face = {}, {}
    for k, (look, face, svdlut) in variants.items():
        stages = chains.build_stages(chains.SHIPPED_CHAIN, look)
        if not svdlut:
            kept = [s for s in stages if not isinstance(s, chains.Model)]
            assert len(kept) == len(stages) - 1, "the shipped chain should hold exactly one SVDLUT stage"
            stages = kept
        runs[k], sees_face[k] = stages, face
    mp4s = {k: out / f"beforeafter-{take.stem}{k}.mp4" for k in runs}
    encs = {k: encoder(p, 2 * chains.W, chains.H) for k, p in mp4s.items()}
    stills = {a.start + n // 4, a.start + n // 2, a.start + 3 * n // 4}
    tracker = chains.FaceTracker()
    with_face = 0
    t_cpu, t0 = dict.fromkeys(runs, 0.0), time.perf_counter()
    done = False
    try:
        for j, (i, _, rgb) in enumerate(benchwin.take_frames(take, a.start, stop)):
            # as chains.run_chain: the face tracker ticks every frame and sees YuNet every FACE_EVERY-th
            tracker.tick(chains.frame_ns(j))
            if j % chains.FACE_EVERY == 0:
                tracker.observe(chains.faces_of(rgb))
            tracker.settle()
            with_face += tracker.face is not None
            for k, stages in runs.items():
                if not sees_face[k]:  # Liam (2026-12-16): no skin smoothing or face retouching; the chain sees no face
                    ctx = {"face": None, "slots": [None] * chains.FACE_SLOTS, "primary": None}
                else:
                    ctx = {"face": tracker.face, "slots": tracker.slots, "primary": tracker.primary}
                x = rgb.astype(np.float32) / 255
                c0 = time.process_time()
                for s in stages:
                    x = s(x, ctx)
                t_cpu[k] += time.process_time() - c0
                pair = np.concatenate([rgb, (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)], axis=1)
                try:
                    encs[k].stdin.write(pair.tobytes())
                except OSError:
                    sys.exit(f"ffmpeg stopped (exit {encs[k].wait()}) at frame {j + 1}: see its message above")
                if i in stills:
                    ok, png = cv2.imencode(".png", cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
                    if not ok:
                        sys.exit("PNG encode failed")
                    (out / f"beforeafter-{take.stem}{k}-{i}.png").write_bytes(png.tobytes())  # imwrite fails on non-ASCII paths
            if j in (9, n - 1) or (j + 1) % 60 == 0:
                cpu = ", ".join(f"{k or 'maf'} {t / (j + 1):.2f}" for k, t in t_cpu.items())
                print(f"frame {j + 1}/{n}: CPU s/frame {cpu}; wall {(time.perf_counter() - t0) / (j + 1):.2f} s/frame "
                      "(offline CPU stand-in: not a speed result)", flush=True)
        done = True
    finally:
        for e in encs.values():
            try:
                e.stdin.close()
            except OSError:
                pass
            e.wait()
        bad = [k or "maf" for k, e in encs.items() if e.returncode]
        if not done or bad:  # never leave a truncated video under the real name
            for p in mp4s.values():
                p.unlink(missing_ok=True)
    if bad:
        sys.exit(f"ffmpeg failed for {bad}")
    print(f"done: {n} frames ({with_face} with a tracked face), {len(runs)} chain(s), {len(stills)} stills; assumed: "
          f"{', '.join(meta['assumed']) or 'nothing (MF reported range and matrix)'}; outputs in <data>\\results\\private")


if __name__ == "__main__":
    main()
