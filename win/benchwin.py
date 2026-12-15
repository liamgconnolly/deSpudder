"""Run bench/ and npu/ reference code on Windows, unchanged. Import this before any bench module:

    import benchwin            # sets up stubs and paths
    import gestures, camera_probe, chains, seg_eval, oracle

- `fcntl` and `resource` (Linux only, imported at the top of camera_probe and seg_eval) get stubs; the bench functions
  the harness calls never use them (v4l2 ioctls, maxrss in logs).
- Path.home() points at the private data folder's bench-home, so every ~/.cache/clearvideo and
  ~/.local/share/clearvideo path bench builds at import (clips, caches, scratch output) stays in that folder.
- CLEARVIDEO_WEIGHTS points at <data>/models/weights (where export_svdlut.py puts the SVDLUT checkpoint).
- ffmpeg and ffprobe must be on PATH, or in the folder named by DESPUDDER_FFMPEG.
The data folder is %USERPROFILE%/Projects/deSpudder unless DESPUDDER_DATA names another.
"""
import os
import shutil
import sys
import types
from pathlib import Path

os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"  # no OpenVINO usage telemetry from the laptop

DATA = Path(os.environ.get("DESPUDDER_DATA", Path.home() / "Projects" / "deSpudder"))
MODELS = DATA / "models"
RECORDINGS = DATA / "recordings"
BENCH_HOME = DATA / "bench-home"
REPO = Path(__file__).resolve().parent.parent

for d in (REPO / "bench", REPO / "npu", REPO / "win"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

if sys.platform == "win32":
    fcntl = types.ModuleType("fcntl")

    def _no_ioctl(*_a, **_k):
        raise OSError("fcntl.ioctl is Linux only (v4l2); not available on Windows")

    fcntl.ioctl = _no_ioctl
    sys.modules.setdefault("fcntl", fcntl)

    resource = types.ModuleType("resource")
    resource.RUSAGE_SELF = 0
    resource.getrusage = lambda _who: types.SimpleNamespace(ru_maxrss=0, ru_utime=0.0, ru_stime=0.0)
    sys.modules.setdefault("resource", resource)

BENCH_HOME.mkdir(parents=True, exist_ok=True)
Path.home = classmethod(lambda cls: cls(BENCH_HOME))  # type: ignore[method-assign]
os.environ.setdefault("CLEARVIDEO_WEIGHTS", str(MODELS / "weights"))

if os.environ.get("DESPUDDER_FFMPEG"):
    os.environ["PATH"] = os.environ["DESPUDDER_FFMPEG"] + os.pathsep + os.environ["PATH"]
for tool in ("ffmpeg", "ffprobe"):
    if shutil.which(tool) is None:
        print(f"benchwin: {tool} not found on PATH (set DESPUDDER_FFMPEG to its folder)", file=sys.stderr)


# Raw NV12 takes from `mftool record` (plan rev 11): <name>.nv12 (frames back to back) + <name>.json (format, QPC times).
_RANGE_FULL, _RANGE_STUDIO = 1, 2  # MFNominalRange_0_255, MFNominalRange_16_235
_MATRIX = {1: (0.2126, 0.0722), 2: (0.299, 0.114)}  # MFVideoTransferMatrix_BT709, _BT601: (Kr, Kb)


def take_meta(path):
    import json

    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    # shortcut: MF left range/matrix unset -> BT.601 studio range, MF's own default for video; recorded in results
    meta.setdefault("assumed", [])
    if meta.get("nominal_range", -1) not in (_RANGE_FULL, _RANGE_STUDIO):
        meta["assumed"].append("nominal range 16-235")
    if meta.get("yuv_matrix", -1) not in _MATRIX:
        meta["assumed"].append("BT.601 matrix")
    return meta


def nv12_to_rgb(buf, meta):
    """One NV12 frame (bytes) -> RGB uint8 HxWx3, with the range and matrix the take's metadata gives."""
    import cv2
    import numpy as np

    w, h = meta["width"], meta["height"]
    a = np.frombuffer(buf, np.uint8)
    y = a[: w * h].reshape(h, w).astype(np.float32)
    uv = cv2.resize(a[w * h:].reshape(h // 2, w // 2, 2), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    u, v = uv[..., 0] - 128, uv[..., 1] - 128
    if meta.get("nominal_range") == _RANGE_FULL:
        ys, cs = 1.0, 1.0
    else:
        y = y - 16
        ys, cs = 255 / 219, 255 / 224
    kr, kb = _MATRIX.get(meta.get("yuv_matrix"), _MATRIX[2])
    kg = 1 - kr - kb
    y, u, v = y * ys, u * cs, v * cs
    r = y + 2 * (1 - kr) * v
    b = y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / kg
    return (np.clip(np.stack([r, g, b], -1), 0, 255) + 0.5).astype(np.uint8)


def take_frames(path, start=0, stop=None, step=1):
    """Yield (index, QPC arrival ns since the take's first frame, RGB uint8) from a raw NV12 take."""
    path = Path(path)
    meta = take_meta(path)
    if meta["assumed"]:
        print(f"benchwin: {path.name}: MF did not report {' / '.join(meta['assumed'])}; assumed", file=sys.stderr)
    n, size = meta["frames"], meta["frame_bytes"]
    stop = n if stop is None else min(stop, n)
    with open(path, "rb") as f:
        for i in range(start, stop, step):
            f.seek(i * size)
            buf = f.read(size)
            if len(buf) < size:
                raise ValueError(f"{path.name}: truncated at frame {i}")
            yield i, int(meta["qpc_ns"][i]), nv12_to_rgb(buf, meta)


def take_luma(path, i):
    """The Y plane of frame i of a raw NV12 take (uint8 HxW), no conversion."""
    import numpy as np

    meta = take_meta(path)
    w, h = meta["width"], meta["height"]
    with open(path, "rb") as f:
        f.seek(i * meta["frame_bytes"])
        return np.frombuffer(f.read(w * h), np.uint8).reshape(h, w)
