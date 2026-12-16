#!/usr/bin/env bash
# Recreate everything the bench scripts need outside the project tree. Idempotent:
# present files are only re-verified (sha256). Recordings are not recreatable; they
# live in ~/.local/share/clearvideo/clips.
set -euo pipefail
cd "$(dirname "$0")"
C=~/.cache/clearvideo
V=$C/venv

[ -x $V/bin/python ] || uv venv --python 3.12 $V
VIRTUAL_ENV=$V uv pip install -q --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

fetch() {  # dest url sha256
  if [ ! -s "$1" ]; then
    mkdir -p "$(dirname "$1")"
    curl -fsSL -o "$1.part" "$2"
    mv "$1.part" "$1"
  fi
  echo "$3  $1" | sha256sum -c --quiet
}
fetch $C/models/yunet.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
  8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
# Longpipe medium: background.Oracle's reference mask (revision and sha256 as win/fetch_models.py).
fetch $C/models/seg/longpipe/medium_matting_landscape.onnx \
  https://huggingface.co/Longpipe/longpipe/resolve/521aefefe13e238aeb8bab0916e6dfe2456bbdd1/onnx/medium/matting_landscape.onnx \
  a0b385d6690b2d08c1e393ff2258b6f3b3065d8bee0f1ff0f0ce2d68a0ce0cf7
# Phase I's frozen MediaPipe models (NHWC fp32 graphs; transport is RGB u8).
HANDS=https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models
fetch $C/models/hands/palm_detection_mediapipe_2023feb.onnx \
  $HANDS/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx \
  78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c
fetch $C/models/hands/handpose_estimation_mediapipe_2023feb.onnx \
  $HANDS/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx \
  db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c
SVD=https://github.com/WontaeaeKim/SVDLUT/raw/4759030
fetch $C/weights/svdlut/fiveK_sRGB.pth $SVD/pretrained/fiveK_sRGB.pth d4db6c5db125c271c71592c629375da92e4d6c975dbc5b8d637a3c66091bb6b1
fetch $C/weights/svdlut/ppr10K_a.pth $SVD/pretrained/ppr10K_a.pth 6ac8d5f016bd08dff45c89ae30e8996ccf07c699018241a0f04b8cec43359f42
fetch $C/weights/svdlut/ppr10K_b.pth $SVD/pretrained/ppr10K_b.pth 5443c51b0f919c6192ae35317e6033c068273a60335c2906bc74905fd9f3bc23
fetch $C/weights/svdlut/ppr10K_c.pth $SVD/pretrained/ppr10K_c.pth c539b0a633479b178e829a95014d4b453c42d13ddb940fad3b49ad6e5e7f2d75

# Upstream code at the revisions the ports were checked against (only bench/parity needs it).
clone() {  # dir repo rev
  [ -d $C/src/$1 ] || { git clone -q https://github.com/$2 $C/src/$1 && git -C $C/src/$1 checkout -q $3; }
}
clone SVDLUT WontaeaeKim/SVDLUT 4759030
echo "setup OK"
