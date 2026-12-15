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
