"""Download the four round 1 ONNX models at pinned revisions and check each sha256 (Windows twin of the
model part of bench/setup.sh, stdlib only). A file already present is only re-verified.

    python win\\fetch_models.py [DEST]      DEST defaults to <data>\\models: DESPUDDER_DATA, else %USERPROFILE%\\Projects\\deSpudder
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models"
# Longpipe's own published P3M results (sb2702/longpipe benchmarks/quality/results/2026-11-15-p3m.json) pin this
# revision and sha256.
LONGPIPE = "https://huggingface.co/Longpipe/longpipe/resolve/521aefefe13e238aeb8bab0916e6dfe2456bbdd1/onnx"
MODELS = [  # file name, url, sha256
    ("yunet.onnx", f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("medium_matting_landscape.onnx", f"{LONGPIPE}/medium/matting_landscape.onnx",
     "a0b385d6690b2d08c1e393ff2258b6f3b3065d8bee0f1ff0f0ce2d68a0ce0cf7"),
    ("palm_detection_mediapipe_2023feb.onnx", f"{ZOO}/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx",
     "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"),
    ("handpose_estimation_mediapipe_2023feb.onnx",
     f"{ZOO}/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
     "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def models_dir() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    return Path(os.environ.get("DESPUDDER_DATA", Path.home() / "Projects" / "deSpudder")) / "models"  # as benchwin


def fetch(p: Path, url: str, want: str) -> bool:
    """Download url to p unless present, then check its sha256. Prints one OK/BAD line."""
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size == 0:
        part = p.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, part)
        except OSError as e:
            print(f"BAD download failed: {url}: {e}")
            return False
        part.replace(p)
    got = sha256(p)
    print(f"{'OK ' if got == want else 'BAD'} {got}  {p}")
    return got == want


def main() -> int:
    dest = models_dir()
    bad = sum(not fetch(dest / name, url, want) for name, url, want in MODELS)
    print("models OK" if not bad else f"{bad} model(s) failed sha256: delete them and rerun")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
