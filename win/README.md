# Windows tools for round 1 (Framework 13 Pro, Core Ultra X9)

Plan: `plans/R1-PLAN.md` in this repo (active round). Everything here stays out of `bench/` and the engine.
Nothing here changes the laptop beyond one venv and one models folder; deleting both undoes it.

## Step 0 kit

Run from a clone of this branch, in PowerShell. Everything lands in the private data folder
`%USERPROFILE%\Projects\deSpudder` (outside OneDrive; recordings go in its `recordings\`, never anywhere else):

       $D = "$env:USERPROFILE\Projects\deSpudder"
       $env:OPENVINO_TELEMETRY_OPTOUT = "1"   # OpenVINO otherwise sends usage telemetry to Google Analytics

Set `OPENVINO_TELEMETRY_OPTOUT=1` in every shell that runs OpenVINO (it lasts for that shell only; nothing to undo).
The harness scripts also set it themselves.

1. OpenVINO venv (Python 3.12; `benchmark_app` comes with the `openvino` wheel):

       py -3.12 -m venv $D\venv-step0
       & $D\venv-step0\Scripts\Activate.ps1
       pip install -r win\requirements.txt
       python -c "import openvino as ov; c = ov.Core(); print(ov.__version__, c.available_devices, c.get_property('NPU', 'FULL_DEVICE_NAME'))"

   Undo: `Remove-Item -Recurse $D\venv-step0`.

2. The four ready ONNX models, sha256-checked (prints `models OK`, exit code 0):

       python win\fetch_models.py

   They land in `$D\models`. Undo: delete that folder.

3. `benchmark_app` on each model, NPU then GPU (compile yes/no and median latency; FP16 is the NPU and GPU default):

       $m = "$D\models"
       foreach ($d in "NPU", "GPU") {
         benchmark_app -m $m\yunet.onnx -d $d -hint latency -shape "[1,3,640,640]"
         benchmark_app -m $m\medium_matting_landscape.onnx -d $d -hint latency -shape "rgb[1,3,320,512]"
         benchmark_app -m $m\palm_detection_mediapipe_2023feb.onnx -d $d -hint latency -shape "[1,192,192,3]"
         benchmark_app -m $m\handpose_estimation_mediapipe_2023feb.onnx -d $d -hint latency -shape "[1,224,224,3]"
       }

   If Longpipe's input is not called `rgb`, use `-shape "[1,3,320,512]"`. A model that does not compile on NPU
   is an early stop: report before anything else.

4. `mftool.exe`, the Media Foundation probe. It is built by GitHub Actions on Windows, so the laptop needs no Rust:

       $run = gh run list -R liamgconnolly/deSpudder -w mftool -b dev/r1-step0-kit -s success -L 1 --json databaseId -q '.[0].databaseId'
       gh run download $run -R liamgconnolly/deSpudder -n mftool --dir $D\bin
       & $D\bin\mftool.exe types      # webcam native media types; last line is the MJPG 1080p30 verdict
       & $D\bin\mftool.exe decoders   # MJPEG decoder MFTs and their output subtypes (YUY2 vs NV12)

   Close every app using the camera first (Teams, Zoom, the Camera app). `types` ends with
   `MJPG 1920x1080 @ 30 native: yes|NO`; NO is the Step 0 early stop.
   Undo: delete `$D\bin`.

To build it yourself instead (needs Rust with the MSVC toolchain): `cargo build --release` in `win\mftool`.

## Steps 1-3 (harness venv)

The harness venv adds bench's reference stack (torch CPU, onnxruntime, OpenCV) to OpenVINO:

       py -3.12 -m venv $D\venv-r1
       & $D\venv-r1\Scripts\Activate.ps1
       pip install -r win\requirements-r1.txt
       python win\fetch_models.py
       python win\export_svdlut.py      # SVDLUT backbone -> $D\models\svdlut_ppr10k_c_backbone.onnx; prints its sha256

`export_svdlut.py` downloads the PPR10K retoucher c checkpoint (sha256-pinned, as bench/setup.sh) into
`$D\models\weights\svdlut`, exports the ResNet-18 backbone (input `x` [1,3,224,224], output `features` [1,512]) and
checks onnxruntime against torch before printing `OK <sha256>`. Undo: delete `$D\venv-r1`.
