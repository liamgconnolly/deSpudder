# Windows tools: run recipes (Core Ultra X7/X9 laptops; tested on the Framework 13 Pro, X9)

| Section | Serves |
|---|---|
| State changes and undo | every tool: what each changes on the laptop, and how to undo it |
| Step 0 kit; Steps 1-3 | the uv project environment (OpenVINO), `fetch_models.py`, `benchmark_app`, `mftool` download; the uv project, `export_svdlut.py` |
| Recordings; H4 interval log | `mftool record`, `take_stats.py`; `mftool intervals`, `mftool camprops` |
| H1 and H2 (ovbench, ov_h1h2.py); H3 agreement | `ovbench`, `prep_models.py`, `test_prep_models.py`, `ov_h1h2.py`; `ov_h3.py` |
| Round 2 Stage 0: virtual camera probe | `vcam` (`vcamsrc.dll`, `vcamctl.exe`, `vcam.ps1`) |
| vkprobe v2 | `vkprobe` |
| Round 2 Stage A | `vcamctl run --webcam`: the real webcam through the virtual camera |
| Q1 before/after look | `beforeafter.py` |
| Release installer (MSI) | `win/installer/`, `.github/workflows/release.yml`: build, install, uninstall |

These recipes were written for round 1 (`plans/R1-PLAN.md`, now closed) and later rounds. Everything here stays out of
`bench/` and the engine.
Every install and state change is listed under "State changes and undo" below, with its undo.

## State changes and undo

| Change | Made by | Undo |
|---|---|---|
| `uv` installed | uv's installer (before Step 0) | `uv self uninstall` (or remove it the way it was installed) |
| uv's package cache and the uv-managed Python 3.12 | `uv sync` | `uv cache clean`; `uv python uninstall 3.12` |
| `gh` (GitHub CLI) installed | winget / installer (before Step 0) | `winget uninstall GitHub.cli` (or Apps > Installed apps) |
| `gh auth login`: a GitHub token in Windows Credential Manager | `gh auth login` | `gh auth logout` |
| `$D\venv-r1` (uv project environment: OpenVINO, benchmark_app) | `uv sync` (Step 0.1) | `Remove-Item -Recurse $D\venv-r1` |
| `$D\models` (ONNX models, SVDLUT checkpoint) | fetch_models.py, export_svdlut.py | `Remove-Item -Recurse $D\models` |
| `$D\bin` (mftool.exe, ovbench.exe, any portable ffmpeg) | `gh run download` | `Remove-Item -Recurse $D\bin` |
| `$D\recordings` (raw takes; they show a face: private) | `mftool record` | delete when the round closes, unless told to keep |
| `$D\inputs` (preprocessed frames from the takes; private) | `ov_h1h2.py --dump-inputs` | delete with the recordings |
| `$D\bench-home` (bench's ~/.cache and ~/.local/share) | any Python harness (benchwin) | `Remove-Item -Recurse $D\bench-home` |
| `$D\ov-cache`, `$D\ov-cache-rs` (compiled-model caches) | ov_h1h2.py / ov_h3.py, ovbench | `Remove-Item -Recurse $D\ov-cache, $D\ov-cache-rs` |
| `$D\results` (numbers only, camprops.txt) | every tool | keep for the report; delete after |
| Camera properties (exposure priority, sharpness, ...) | `mftool intervals --exposure-priority off --sharpness0` | restored by the tool on exit; `mftool camprops restore $D\results\camprops.txt` |
| vcamsrc.dll in `C:\Program Files\deSpudder`, its COM class (HKLM), `C:\ProgramData\deSpudder\logs` (LocalService may write) | `vcam.ps1 install` (admin) | `vcam.ps1 undo` (admin; keeps the log in `$D\results`) |
| The "deSpudder probe" virtual camera (this session only) | `vcamctl run` | gone when vcamctl exits; `vcam.ps1 undo` removes a leftover |
| `C:\Program Files\deSpudder` (vcamctl, vcamsrc.dll, OpenVINO, VC++ runtime), the COM class, `C:\ProgramData\deSpudder` (logs, models), the "deSpudder" logon task | the release MSI (admin) | `msiexec /x deSpudder-<version>.msi` (admin; also deletes the models and logs) |
| `$D\snapshots` (before/after text: registry key, files, ACL, camera devices) | `vcam.ps1` | `Remove-Item -Recurse $D\snapshots` |
| Studio Effects toggles (manual) | nobody: checklist below | restore what was recorded |
| Camera enhancements (manual) | nobody: checklist below | restore what was recorded |
| Power mode (manual) | nobody: checklist below | restore what was recorded |

Before the run, write down (and after the run, set back), then set as the plan requires:
- [ ] Settings > Bluetooth & devices > Cameras > (webcam) > Windows Studio Effects: every toggle (background, eye
      contact, automatic framing, portrait light, ...), on or off. Then turn every one OFF for the run.
- [ ] The same page's camera enhancements / basic settings (brightness, contrast, HDR, "basic camera" toggle). Then
      set them to their defaults (no enhancement) for the run.
- [ ] Settings > System > Power & battery > Power mode, and whether the laptop is on mains.
- [ ] `& $D\bin\mftool.exe camprops save $D\results\camprops.txt` (camera properties, below).

Delete the whole data folder `$D` when the round closes (after the report), unless told to keep it.

## Step 0 kit

Run from a clone of main, in PowerShell. Everything lands in the private data folder
`%USERPROFILE%\Projects\deSpudder` (outside OneDrive; recordings go in its `recordings\`, never anywhere else).
The clone must NOT be inside the data folder, nor the data folder inside the clone (the laptop's clone is
`%USERPROFILE%\Claude\deSpudder\repo`); `mftool record`, `--dump-inputs` and every Python harness refuse to run if it is:

       $D = "$env:USERPROFILE\Projects\deSpudder"
       $env:OPENVINO_TELEMETRY_OPTOUT = "1"   # OpenVINO otherwise sends usage telemetry to Google Analytics

Set `OPENVINO_TELEMETRY_OPTOUT=1` in every shell that runs OpenVINO (it lasts for that shell only; nothing to undo).
The harness scripts also set it themselves.

1. The uv project environment (Python 3.12; `benchmark_app` comes with the `openvino` wheel; Steps 1-3 below use the
   same one). No `Activate.ps1` (the default execution policy blocks it, and changing the policy is a state change):
   call the venv's exes directly:

       $env:UV_PROJECT_ENVIRONMENT = "$D\venv-r1"
       uv sync --project win --locked
       $py = "$D\venv-r1\Scripts\python.exe"; $ba = "$D\venv-r1\Scripts\benchmark_app.exe"
       & $py -c "import openvino as ov; c = ov.Core(); print(ov.__version__, c.available_devices, c.get_property('NPU', 'FULL_DEVICE_NAME'))"

   Undo: `Remove-Item -Recurse $D\venv-r1`.

2. The four ready ONNX models, sha256-checked (prints `models OK`, exit code 0):

       & $py win\fetch_models.py

   They land in `$D\models`. Undo: delete that folder.

3. `benchmark_app` on each model, NPU then GPU (compile yes/no and median latency; FP16 is the NPU and GPU default):

       $m = "$D\models"
       foreach ($d in "NPU", "GPU") {
         & $ba -m $m\yunet.onnx -d $d -hint latency -shape "[1,3,640,640]"
         & $ba -m $m\medium_matting_landscape.onnx -d $d -hint latency -shape "rgb[1,3,320,512]"
         & $ba -m $m\palm_detection_mediapipe_2023feb.onnx -d $d -hint latency -shape "[1,192,192,3]"
         & $ba -m $m\handpose_estimation_mediapipe_2023feb.onnx -d $d -hint latency -shape "[1,224,224,3]"
       }

   If Longpipe's input is not called `rgb`, use `-shape "[1,3,320,512]"`. A model that does not compile on NPU
   is an early stop: report before anything else.

4. `mftool.exe`, the Media Foundation probe. It is built by GitHub Actions on Windows, so the laptop needs no Rust.

       $run = gh run list -R liamgconnolly/deSpudder -w mftool -b main -s success -L 1 --json databaseId -q '.[0].databaseId'
       gh run download $run -R liamgconnolly/deSpudder -n mftool --dir $D\bin
       gh run view $run -R liamgconnolly/deSpudder --json headSha -q .headSha; git log -1 --first-parent --format=%H -- win .github   # must match
       & $D\bin\mftool.exe types      # webcam native media types (NV12 1920x1080 @ 30 must be listed)
       & $D\bin\mftool.exe decoders   # MJPEG decoder MFTs and their output subtypes (YUY2 vs NV12)

   Close every app using the camera first (Teams, Zoom, the Camera app). `types` still ends with
   `MJPG 1920x1080 @ 30 native: yes|NO`; since plan rev 11 (NV12 addendum) NO is expected and no longer a stop: Round 1
   runs on NV12. The early stop is now a `native ... NV12 1920x1080 @ 30` line missing from the list.
   Undo: delete `$D\bin`.

To build it yourself instead (needs Rust with the MSVC toolchain): `cargo build --release` in `win\mftool`.

## Steps 1-3 (Python side, uv project)

The Python side (bench's reference code for H3, the SVDLUT export, the Python cross-check of H2) is the uv project
in `win/` (`pyproject.toml` + `uv.lock`). Keep its environment in the data folder, then run everything with `uv run`:

       $env:UV_PROJECT_ENVIRONMENT = "$D\venv-r1"
       uv sync --project win --locked
       uv run --project win python win\fetch_models.py
       uv run --project win python win\export_svdlut.py   # SVDLUT backbone -> $D\models\svdlut_ppr10k_b_backbone.onnx; prints its sha256
       uv run --project win python win\export_fastdvdnet.py   # DN1 K5b candidate: FastDVDnet stages -> $D\models\fastdvdnet_s{1,2}_480x272.onnx
       uv run --project win python win\export_lavernet.py   # optional, dn_model = laver: LaverNet's recurrent step -> $D\models\lavernet_480x272.onnx
       uv run --project win python win\prep_blazeface.py   # optional, face_model = blaze: BlazeFace full range -> $D\models\prepared\blazeface_full.u8.360x640.xml (after prep_models.py)
       $env:CLEARVIDEO_WEIGHTS = "$D\models\weights"; uv run --project win python bench\export_heads.py --out $D\models\prepared   # its heads -> svdlut_ppr10k_b_heads.bin (the engine reads both; the file names carry the retoucher)

`export_svdlut.py` downloads the PPR10K retoucher b checkpoint (sha256-pinned, as bench/setup.sh) into
`$D\models\weights\svdlut`, exports the ResNet-18 backbone (input `x` [1,3,224,224], output `features` [1,512]) and
checks onnxruntime against torch before printing `OK <sha256>`. Undo: delete `$D\venv-r1`; the heads file:
`Remove-Item $D\models\prepared\svdlut_ppr10k_b_heads.bin`.

## Recordings (raw NV12, plan rev 11)

The webcam gives no MJPEG on Windows, so takes are the driver's native NV12 1080p30, raw, with QPC arrival times.
`mftool record` writes them only into `$D\recordings` (a bare file name, never a path); about 93 MB per second.
The camera must be free; its properties are not touched.

       & $D\bin\mftool.exe record 300 a        # (a) 10 s, no hand in view   -> $D\recordings\a.nv12 + a.json
       & $D\bin\mftool.exe record 600 b        # (b) 20 s, two hands in view -> b.nv12 + b.json
       & $D\bin\mftool.exe record 300 empty    # empty room, for H3's empty-room frames
       & $D\bin\mftool.exe record 300 dark     # lights off, face in view, Windows stock camera settings (before any
                                               # intervals run; camprops save first): brightness and noise

Every tool prints the commit it was built from (`built from <sha>`): it must be the clone's last commit touching
`win` or `.github` (`git log -1 --first-parent --format=%H -- win .github`).
The first 60 frames (2 s) of every take are the camera's exposure settling: the recipes below skip them.

`<name>.json` holds the format, the nominal range and YUV matrix Media Foundation reports (the Python side converts
NV12 to RGB with them, and says so when it has to assume BT.601 studio range), and per frame the QPC arrival time.
Every tool below takes `<name>.nv12` wherever it takes a recording. Bare-webcam brightness and noise, with bench's
definitions, on RGB from NV12 and on the Y plane directly:

       uv run --project win python win\take_stats.py dark.nv12   # the plan's number: lights off, stock settings
       uv run --project win python win\take_stats.py a.nv12      # lit, for comparison

Each number is the mean over the n frames read (bench's run_chain reports its last frame). The `y` line is in
video-range codes (16-235, clipped counts codes >= 235), so it is not comparable with the RGB line or upstream's 31.

Delete the recordings (and `$D\inputs`) when the round closes, unless Liam says keep.

## Reference fixtures and the whole-pipeline replay check (W1)

The engine is checked against `bench/` (the Python reference) on four takes, recorded as raw NV12 with these exact
names. Webcam data: everything below stays in `$D` (the fixtures go to `$D\bench-home\.cache\clearvideo`).

       & $D\bin\mftool.exe record 300 still     # lit room, sitting still facing the camera, 10 s
       & $D\bin\mftool.exe record 300 moving    # lit room, face in view, moving (turn, lean, wave), 10 s
       & $D\bin\mftool.exe record 300 empty     # the same room with nobody in it, 10 s
       & $D\bin\mftool.exe record 1300 dark     # lights off, face in view: still for the first 15 s, then move the
                                               # head until 30 s, then anything (43 s)

An earlier `empty` or `dark` from the H3/H4 recipes above can be reused only if it matches: `dark` needs the 1300
frames and the still-then-moving script. Start times are taken by arrival time (the camera slows in the dark), and
index.json records the frame and second each fixture starts at.

Once per shell, from the repo root (the engine's NPU nets need the prepared models, the heads file and OpenVINO's C
library on PATH, as for H1 above):

       $env:UV_PROJECT_ENVIRONMENT = "$D\venv-r1"; $env:OPENVINO_TELEMETRY_OPTOUT = "1"
       $env:PATH = "$D\venv-r1\Lib\site-packages\openvino\libs;$env:PATH"     # this shell only
       uv run --project win python win\fetch_models.py; uv run --project win python win\export_svdlut.py   # once
       uv run --project win python win\prep_models.py                                                     # once
       $env:CLEARVIDEO_WEIGHTS = "$D\models\weights"; uv run --project win python bench\export_heads.py --out $D\models\prepared

Then (about 8 minutes per take):

       uv run --project win python bench\golden.py                    # the four takes' fixtures
       uv run --project win python bench\golden.py --check
       uv run --project win python bench\golden.py --look room=-2,face=1,color=2,sharpness=1,warmth=2
       uv run --project win python bench\golden.py --look denoise=-2 --frames 20
       uv run --project win python bench\golden.py --look denoise=2 --frames 20
       uv run --project win python bench\golden.py --background --take still
       uv run --project win python bench\golden.py --background --take dark

`golden.py` converts each take to RGB once, with the range and matrix in its `.json` (as beforeafter.py does), and
stores that input beside the fixtures, so bench and the engine see the same pixels. The engine's checks are built on
GitHub Actions (workflow `engine`, artifact `engine-tests`: every test binary as `<crate>-<test>.exe`, plus
`replay.exe`), so the laptop needs neither Rust nor glslc:

       gh run download -R liamgconnolly/deSpudder -w engine -b <branch> -n engine-tests --dir $D\bin\engine
       $E = "$D\bin\engine"
       & $E\cv-pre-chain.exe --nocapture                                  # the pre-chain on every take
       & $E\clearvideo-alloc.exe face_frames_do_not_allocate --nocapture   # a real face, no allocation
       & $E\cv-pre-stages.exe; & $E\cv-pre-fused.exe                    # the stage tests these takes cover
       & $E\cv-post-golden.exe --skip multiface; & $E\cv-post-look.exe; & $E\cv-post-pack.exe; & $E\cv-post-fused.exe
       & $E\cv-post-background.exe                                       # still and dark (multi-synth-a skipped)
       & $E\clearvideo-look_golden.exe
       & $E\cv-npu-svdlut.exe; & $E\cv-npu-nets.exe   # their golden checks also need CV_NPU_OPENVINO and CV_NPU_REF
       uv run --project win python engine\crates\clearvideo\tools\e2e.py --bin $E\replay.exe   # whole pipeline vs bench

`gh run download` picks the branch's latest run: check its commit (`gh run list -w engine -b <branch>`) is the one
under test. `replay.exe` writes its output only under the fixture cache. With Rust and glslc installed, the same
tests run with `cargo test --release -p <crate> --test <name>` in `engine\`.

Not covered yet: the synthetic multi-face takes (`bench\multiface_synth.py` needs more source takes), the gesture
fixtures and the tests that start bench's Python through `systemd-run`. Undo: delete `$D\bench-home\.cache\clearvideo`
and the four takes.

## H4 interval log

`mftool intervals` reads native NV12 1080p30 from the webcam through Media Foundation (no conversion) for N seconds and logs each frame's arrival
time (QPC, kept in RAM, written at the end). It prints the camera properties it read, sets, and restores, then the median
and max interval, the count over 50 ms and the H4 PASS/FAIL line. The camera must be free (close Teams, Zoom, Camera).
Output goes to `$D\results`; a property the driver does not expose is reported as "not exposed by driver" (take is report-only).

       New-Item -ItemType Directory -Force $D\results | Out-Null
       & $D\bin\mftool.exe intervals 60 $D\results\h4-lit-gated.csv  --subtype NV12 --exposure-priority off --sharpness0   # lights on
       & $D\bin\mftool.exe intervals 60 $D\results\h4-dark-gated.csv --subtype NV12 --exposure-priority off --sharpness0   # lights off
       & $D\bin\mftool.exe intervals 60 $D\results\h4-dark-default.csv --subtype NV12                        # lights off, Windows defaults, no pass line

CSV columns: index, qpc_ns (since first frame), mf_ts_ns, interval_ns, flags. Ctrl+C ends a take early and still restores
the camera settings. `--device N` picks another camera (numbering as in `mftool types`).

Also measured, not gated: YUY2 1080p30 through DirectShow (capture filter, Sample Grabber, Null Renderer, no graph clock),
same CSV and summary, last line "YUY2 DirectShow (not gated): ...". `--exposure-priority` and `--sharpness0` work on it too.

       & $D\bin\mftool.exe intervals 60 $D\results\h4-yuy2-dshow.csv --route dshow --exposure-priority off --sharpness0

### Camera properties: save and restore

Save every property the driver exposes (exposure priority, IAMCameraControl, IAMVideoProcAmp) before any gated take, and
restore after it, and after any failed or interrupted run. `restore` runs standalone and sets back only the lines in the file.

       & $D\bin\mftool.exe camprops save    $D\results\camprops.txt
       & $D\bin\mftool.exe camprops restore $D\results\camprops.txt

## H1 and H2, run of record (ovbench, Rust + openvino crate)

`ovbench.exe` times the nets through the openvino crate, the runtime path the engine will use. It loads OpenVINO's C
library from the uv environment's wheel, and is built on GitHub Actions like mftool:

       $run = gh run list -R liamgconnolly/deSpudder -w mftool -b main -s success -L 1 --json databaseId -q '.[0].databaseId'
       gh run download $run -R liamgconnolly/deSpudder -n ovbench --dir $D\bin
       $ov = "$D\venv-r1\Lib\site-packages\openvino\libs\openvino_c.dll"
       $env:PATH = "$(Split-Path $ov);$env:PATH"   # openvino.dll and tbb12.dll sit beside openvino_c.dll (this shell only)
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU
       & $D\bin\ovbench.exe --lib $ov h1 --device GPU

H2 replays a schedule: gestures.Tracker's plan of which nets run on which frame of a recording, plus one real input
per net. Make it once per recording with the Python harness on the CPU, then replay it on the NPU:

       uv run --project win python win\ov_h1h2.py h2 --clip $D\recordings\a.nv12 --seconds 300 --device CPU --no-pace --dump-inputs $D\inputs\a
       uv run --project win python win\ov_h1h2.py h2 --clip $D\recordings\b.nv12 --seconds 120 --device CPU --no-pace --dump-inputs $D\inputs\b --hands
       $env:PATH = "$(Split-Path $ov);$env:PATH"   # as above, if this is a new shell
       & $D\bin\ovbench.exe --lib $ov h2 --schedule $D\results\h2-CPU-<time>.json --inputs $D\inputs\a --device NPU
       & $D\bin\ovbench.exe --lib $ov h2 --schedule <phase B schedule> --inputs $D\inputs\b --device NPU --hands
       & $D\bin\ovbench.exe --lib $ov h2 --schedule <phase A schedule> --inputs $D\inputs\a --device NPU --nets yunet,svdlut

Results go to `$D\results\h1-NPU-rs-<unix time>.json` / `h2-...`. `$D\inputs` holds preprocessed frames: delete it when
the round closes, with the recordings.

N1 power knobs (h2 only; the N1 plan is not in this repo). Each prints and records what the compiled model reads back:

       & $D\bin\ovbench.exe --lib $ov h2 --schedule <a> --inputs $D\inputs\a --nets yunet,svdlut --seconds 180 --no-infer          # harness only, 30 Hz
       & $D\bin\ovbench.exe --lib $ov h2 --schedule <a> --inputs $D\inputs\a --nets yunet,svdlut --seconds 180 --workload EFFICIENT
       & $D\bin\ovbench.exe --lib $ov h2 --schedule <a> --inputs $D\inputs\a --nets yunet,svdlut --seconds 180 --tiles 1   # NPU only
       & $D\bin\ovbench.exe --lib $ov h2 --schedule <a> --inputs $D\inputs\a --nets yunet,svdlut --seconds 180 --rate 15   # or 5

With `--seconds`, the schedule repeats (each pass shifted in time) until the time is filled. `--rate HZ` plays its
frames at a fixed rate (same per-frame net plan). `--tiles N` empties and compiles into its own cache folder (`$D\ov-cache-rs\<net>-NPU-tilesN`, a cold
compile before the loop) and prints each blob as `name hash`. Knob-live gate for `--tiles`: run `--tiles 1` twice (the
hashes must match, or compiles are not repeatable and the hash proves nothing), then `--tiles <NPU_MAX_TILES>`. Compare
the hashes only, not the file names. Call the knob live only if the hashes differ and the per-frame median also moves.
`--workload` is set on the compiled model and read back. A knob that does not take (set refused, or read-back differs)
prints KNOB NOT APPLIED. Any net that is missing or not ready stops the run before the window (exit 1): a run with
fewer nets than asked is never measured. An unreadable NPU_TILES only warns (judge it by the gate). Every run settles
30 s after compile and warm-up, then prints `LOOP START` / `LOOP END` (unix seconds, also in the JSON) around the
measured window for lining up the power log; the power figure's 30 s drop counts from LOOP START, and the JSON's
`over_20ms_after_30s` drops the same 30 s. Undo: delete the cache folders.

### 8-bit inputs and YuNet size (efficiency spec fixes 3 and 4)

`prep_models.py` writes prepared copies of the five nets into `$D\models\prepared` (uint8 NHWC input; the cast, the
/255 where the net takes 0-1, and the NHWC -> NCHW transpose are in the graph; YuNet takes one luma channel, in three
sizes rows x cols 640x640, 384x640 and 192x320) with `manifest.json` (source and output sha256, input shape, layout,
range). `test_prep_models.py` checks them against the sources on the CPU at f32 (exit 0 = every gate passes). Then
ovbench times them: `--variant u8` loads the prepared files, `--yunet-rows 640|384|192` picks YuNet's size (u8 only),
`--tensor request` writes the input into the request's own tensor instead of setting one of ours (`own`, the default).
All three are recorded in the JSON; each setting compiles into its own cache folder.

       uv run --project win python win\prep_models.py          # after fetch_models.py and export_svdlut.py
       uv run --project win python win\test_prep_models.py
       $env:PATH = "$(Split-Path $ov);$env:PATH"   # as above, if this is a new shell
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU                                   # f32, own tensor (R1's run)
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU --tensor request                  # f32, request's tensor
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU --variant u8 --tensor request     # u8, request's tensor
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU --variant u8 --tensor request --nets yunet --yunet-rows 384
       & $D\bin\ovbench.exe --lib $ov h1 --device NPU --variant u8 --tensor request --nets yunet --yunet-rows 192

h2 takes the same flags; with `--variant u8` it reads `<inputs>\<net>.u8.bin` (raw bytes in the prepared input's shape)
if present, else random bytes (ov_h1h2.py dumps only the f32 `<net>.bin`). The 384 and 192 YuNet sizes change the
model: adopt one only after the face-agreement check on the recordings. Undo: delete `$D\models\prepared` (and the
cache folders, as above).

## H2, Python cross-check (ov_h1h2.py)

Python cross-check and fallback (the Rust harness is the run of record), with `UV_PROJECT_ENVIRONMENT` as above:

       uv run --project win python win\ov_h1h2.py h2 --clip $D\recordings\a.nv12 --seconds 300                     # phase A, all five
       uv run --project win python win\ov_h1h2.py h2 --clip $D\recordings\b.nv12 --seconds 120 --hands             # phase B, p99 from the hands' entry
       uv run --project win python win\ov_h1h2.py h2 --clip $D\recordings\a.nv12 --seconds 300 --nets yunet,svdlut  # default configuration

Results (numbers only) go to `$D\results\h2-*.json`. H2 precomputes every net's input for one loop of
the take before the clock starts (about 10 MB of RAM per frame with all five nets: ~3 GB for (a), ~6 GB for (b)), then
paces at the take's own timestamps, loops it to `--seconds`, and prints how many frames were submitted more than 5 ms
late. Its CPU figure is process CPU time inside the timed windows / wall time. A requested net that is missing or does
not compile exits 1, with a top-level `"failed"` list in the JSON (the plan's early stop). Package power is read separately (Windows energy counter or HWiNFO), against an idle baseline.

## H3 agreement

`ov_h3.py` compares OpenVINO FP16 (NPU by default) with fp32 onnxruntime on the CPU on recorded clips, using bench's
own decode, preprocessing and metrics. Clips are names under `$D\recordings` (or paths); `START:STOP[:STEP]` picks
source frames (the flicker set must be consecutive frames of recording (a)):

       uv run --project win python win\ov_h3.py --faces b.nv12 60:600:2 --empty empty.nv12 60:300:12 --flicker a.nv12 60:90 [--device GPU]

It prints one PASS / FAIL / NOT RUN line per check with n of the plan's requested count (200 face frames, about 40
with a hand, about 20 empty-room frames, 30 consecutive flicker frames; the ranges above give 270, 20 spread over the
take, and 30, all after the 2 s of exposure settling; YuNet is NOT RUN if fp32 sees a face in fewer than 100 of them), writes the numbers to
`$D\results\h3-<time>.json`, and exits 0 only if every line passes. A set smaller than requested reads
"PASS (n < plan)", never a plain PASS. A missing model file or a failed compile is a NOT RUN line (exit 1, listed under
`"failed"` in the JSON), never a pass; so are Palm and Landmarks with fewer than 10 hand frames (the count is printed).

## Round 2 Stage 0: virtual camera probe (vcam, plans/R2-PLAN.md)

`vcamsrc.dll` is our media source, loaded by the camera service; `vcamctl.exe` is the engine side. It only ever moves
dummy frames (grey, a moving bar, the frame's own time stamped in the top rows): no webcam is opened (Stage A's `--webcam`, below, opens it). Logs and results
hold counts, names and times only. No screenshots or screen viewing while a preview is open.

       gh run download <run id> -n vcam -D $D\bin\vcam                       # vcamsrc.dll, vcamctl.exe, vcam.ps1
       cd $D\bin\vcam; powershell -ExecutionPolicy Bypass -File .\vcam.ps1 install          # elevated; snapshots + diff
       .\vcamctl.exe run --seconds 120 --out $D\results\vcam-run.json        # terminal 1, normal user
       .\vcamctl.exe consume --frames 300 --out $D\results\vcam-cpu.json     # terminal 2: system-memory samples
       .\vcamctl.exe consume --gpu --frames 300 --out $D\results\vcam-gpu.json   # GPU (DXGI) samples
       .\vcamctl.exe run --cpu --seconds 60 --out $D\results\vcam-run-cpu.json  # CPU copy fills the samples (they may still be DXGI buffers)
       .\vcamctl.exe run --d3d-aware --seconds 60 --out $D\results\vcam-run-aware.json  # experiment: source reports MF_SA_D3D11_AWARE
       .\vcamctl.exe run --own-allocator [plain|keyed|nt|nt-nomutex] --seconds 60 --out $D\results\vcam-run-own.json  # experiment: source makes its own GPU samples
       .\vcamctl.exe enum --out $D\results\vcam-enum.json  # while run is up: the cameras as Chromium enumerates them
       # against it, once each: consume --gpu, then consume without --gpu (most apps; Frame Server must read GPU samples back)
       powershell -ExecutionPolicy Bypass -File .\vcam.ps1 undo                # elevated, after vcamctl has exited

Use 64-bit PowerShell. `consume` passes (exit 0) when it read every frame and every frame it could read back carries a
stamped time equal to the sample time the app got (the engine's time passed through); with `--gpu` it must also have
got GPU (DXGI) samples. It exits 3 if no frame comes for 15 s (then read vcamsrc.log). Run `consume` (without `--gpu`) once against `run --cpu` too, so the source's CPU copy is
exercised whatever Frame Server hands it. `run` reports how the source started and stopped, frames
written, and what the source delivered (GPU vs CPU samples). `C:\ProgramData\deSpudder\logs\vcamsrc.log` says how the
config reached the source and every attribute it was given. On every open it also logs the token check and our adapter
LUID ("transport created ..."), the first sample's kind ("first sample: DXGI buffer ..., D3D manager ..."), whether
Frame Server called `SetD3DManager`, and on the GPU path which device it copies on and both adapter LUIDs ("GPU path
..."). With `run --cpu` the app may still get DXGI samples, filled by the CPU copy: the proof is the engine's CPU
sample count, not the buffer kind. Without a D3D manager the GPU copy needs Frame Server's device to be
multithread-protected; if it is not, the log says "not multithread-protected" and every sample is a CPU copy by design.

Stage 0c showed Frame Server's allocator gives system-memory samples and never a D3D manager. `run --own-allocator`
(not with `--cpu` or `--d3d-aware`) makes the source report a custom allocator and allocate shared NV12 GPU samples on
its own device: `plain` (default) legacy shared textures without a mutex, `keyed` legacy shared with a keyed mutex
(MF_SA_D3D11_SHARED), `nt` NT-handle shared with a keyed mutex from a pool of our own (MF's allocator cannot make those), `nt-nomutex`
the same pool without the mutex; the "first sample" line's `sharing:` part says whether an NT handle
(CreateSharedHandle) or a legacy one (GetSharedHandle) can be made from the texture Frame Server gets;
the log's "own allocator mode" line names it, and each "stream started" line numbers the session; in this mode "D3D manager true (ours: own allocator)" in the log is our manager, not Frame Server's. Read the outcome
from vcamsrc.log, the run JSON and consume's JSON:

| What you see | Meaning |
|---|---|
| no "GetAllocatorUsage called" line | Frame Server never asked: the run says nothing about custom allocators |
| "allocator offered by Frame Server: ignored" too | Frame Server asked and still handed its allocator over: note whether the stream runs |
| a Start error on the "own GPU allocator" line | our allocator failed locally (the error is on that line) |
| run JSON `source_gpu_samples` > 0 but consume's `frames_read` < `frames_asked` or `pass` false | Frame Server took our samples but could not forward them (suspect the share-handle kind first) |
| consume --gpu: `dxgi_samples` > 0 and `first_dxgi_texture` misc has 0x2 | the app got our shared texture: success. misc without 0x2, or no DXGI frames: memory, or a texture the app's own pipeline made |

"on the app's device" in `first_dxgi_texture` does not tell these apart (a texture shared from another process is
opened on the app's device too); only the misc flags do. "stream stopped" reports how many samples went out before the
GPU copy was known done (the wait is bounded at 10 ms).

To find where a latency tail comes from, read three places. `vcamctl run`'s JSON gives `arrival_to_ring_median_ms`
and `_p99_ms`: webcam frame arrival to its write into the ring, including the wait for the engine's 30 fps tick.
"stream stopped" gives median, p99 and max from that same engine stamp to the sample being queued on the source's event
queue, so it also holds the ring time, the time until Frame Server's next request and the GPU copy with its bounded wait.
consume's JSON splits its own tail: over the frames at or above `engine_to_app_p99_ms`, `tail_queued_ms` is the mean
time a frame waited for consume to ask for it and `tail_stack_ms` the mean rest (source plus Frame Server plus MF), and
the two add up to those frames' latency; `app_work_p99_ms` is consume's own time from a frame's arrival to its next
ReadSample call. The stop line covers every sample of the session and consume only its own frames, so compare them as
distributions. Use `--frames 1800` or more for tail work: with 300 frames, p99 is the third-largest value.

The DLL builds reproducibly (pinned toolchain, `/Brepro`): the CI log prints each
file's SHA-256 (also in the artifact as SHA256.txt), and the same commit should give the same hash on the same runner image (an image update can change it).

## vkprobe v2: can the engine write the vcam ring texture from Vulkan? (efficiency spec WP0)

`vkprobe.exe` changes nothing on the machine (no install, no camera, no virtual camera, no driver setting): it makes
one D3D11 texture and one Vulkan device in its own process, with synthetic byte patterns only. Nothing to undo.
Built by the same workflow as the other tools (artifact `vkprobe`); use the branch the WP0 change lands on:

       $run = gh run list -R liamgconnolly/deSpudder -w mftool -b <branch> -s success -L 1 --json databaseId -q '.[0].databaseId'
       gh run download $run -R liamgconnolly/deSpudder -n vkprobe --dir $D\bin
       & $D\bin\vkprobe.exe *> $D\results\vkprobe-v2.txt; "exit $LASTEXITCODE" | Add-Content $D\results\vkprobe-v2.txt

Output, in order: the first lines name the build, the D3D11 adapter and LUID, every Vulkan device (the one used is
marked "same adapter as D3D11"), the extensions and features that matter. Then the original Stage 0 cases (NV12, BGRA,
unchanged). Then v2, on one texture made exactly like a vcam ring slot (NV12 1920x1080, bind SHADER_RESOURCE, misc
SHARED_NTHANDLE | SHARED_KEYEDMUTEX, key 0): the optimal-tiling format features of NV12, R8 and RG8, then one line per
case, `PASS`, `FAIL (why, with the Vulkan result code)` or `NOT OFFERED (the query and its result)`:

| Case | What it proves | Decides |
|---|---|---|
| A | import the ring-identical texture, transfer copy into it, D3D11 reads it under the keyed mutex | the fallback output path of record |
| B | STORAGE plane views (R8, RG8; MUTABLE_FORMAT + EXTENDED_USAGE) on the imported NV12, compute writes both planes | direct compute write, no vcam change |
| C | compute writes Vulkan-owned R8 + RG8, then a copy into the NV12 planes | the middle option (one 3 MB GPU copy) |
| E | SAMPLED plane views on the imported NV12, compute reads both planes and counts wrong bytes | the shared texture as a shader input |
| D | VkWin32KeyedMutexAcquireReleaseInfoKHR on the submit (acquire 0, release 1), CPU does not wait on the fence; D3D11 AcquireSync(1) and reads | keyed mutex in the submission, no CPU fence wait |

A, B, C and E wait on a Vulkan fence and do not take the keyed mutex on the Vulkan side; D runs last. Each line also
gives the import time and the time of one frame (submit to fence; for D, submit to D3D11's AcquireSync returning and
whether the Vulkan fence was already signalled then). These are single-shot wall times of a probe, not benchmarks:
quote none of them as per-frame cost. If B is NOT OFFERED or FAILs, the next question is whether the ring needs
`D3D11_BIND_UNORDERED_ACCESS` (a vcam change, Software's to make); this probe does not test that.

Exit code: 0 = original NV12 case and case A pass; 4 = original NV12 passes but A does not; 2 = only BGRA passes;
1 = neither (unchanged from before v2). B to E never change the exit code: read their lines.

Shaders: `win/vkprobe/shaders/*.comp` (GLSL) are checked in as SPIR-V words in `src/shaders.rs`, because the CI
runner has no glslc. After editing a shader, regenerate from `win/vkprobe` (bash, glslc from shaderc):

       { echo '// @generated from shaders/*.comp by the command under "vkprobe v2" in win/README.md (CI'"'"'s windows-latest has no glslc).'; for s in write check; do echo "pub static ${s^^}: &[u32] = &["; glslc -fshader-stage=compute --target-env=vulkan1.3 -O -mfmt=num shaders/$s.comp -o -; echo "];"; done; } > src/shaders.rs

## Round 2 Stage A: the real webcam through the virtual camera (vcamctl run --webcam)

Same install, undo and artifact as Stage 0 (above). `run --webcam` passes the real webcam's frames through the virtual
camera unchanged: native NV12 1920x1080 30 fps, read with Media Foundation only while an app streams the probe camera
(the webcam is off otherwise, except up to 2 s after an app pauses, and a reader stuck in the driver stays open until
`run` exits). Windows' "Let desktop apps access your camera" must be on. No frame is saved anywhere; the JSON holds
counts, times and the webcam's name only.

       .\vcamctl.exe run --webcam --seconds 120 --out $D\results\vcamA-run.json            # terminal 1, normal user
       .\vcamctl.exe consume --frames 300 --out $D\results\vcamA-cpu.json                  # terminal 2
       .\vcamctl.exe consume --gpu --frames 300 --out $D\results\vcamA-gpu.json

`--device N` picks the Nth camera that is not the probe (default 0; this numbering differs from mftool's while the probe
is registered; the console lists the cameras seen). The engine still
draws the sample-time stamp (a strip of black/white 16x16 blocks along the top-left edge; "unchanged" means apart from it) so `consume` can check every
frame; `--clean` leaves it out for a look in a real app such as the Camera app or Teams (then `consume` fails its stamp
check by design). `run` adds: `frames_from`, `webcam` (its name), `webcam_buffer_layout` (pitch and bytes of the first
frame), `webcam_frames_captured`, `webcam_capture_to_arrival_median_ms` (camera capture time to arrival in vcamctl, from
the `webcam_samples_with_capture_time` frames that carry it), `cpu_percent_of_one_core` (all of vcamctl over the whole run, idle time included: use a `--seconds` run that
streams throughout), and
`arrival_to_ring_median_ms` (from ReadSample returning a frame in vcamctl to its write into the ring, written frames
only). Only the newest frame is written: a frame is dropped when a newer one arrives first (`webcam_frames_captured`
minus `frames_written`) or the source holds the slot (`frames_skipped_slot_busy`). vcamctl copies each frame once on the
CPU (into a staging texture; the GPU copies it into the ring); the source adds one more if it takes its CPU path.
A frame's sample time is its arrival time in vcamctl, so `consume`'s engine-to-app latency starts there; the webcam's
own delay is not included. If the webcam errors or fails to open, `run` ends at once with `end_reason` "webcam failed"
and the reason on the console (a silent stall does not end it).

## Round 3: the live enhanced camera (vcamctl run --webcam --enhance)

The same install, undo and `vcam` artifact as Stage 0, from a build of the `dev/r3-gpu-port` branch. Reinstall the DLL
first (`vcam.ps1 undo` then `install`, elevated): its media type now declares BT.709 full range (the webcam's own). `--enhance` runs every
webcam frame through the engine on the GPU the ring lives on (Vulkan, picked by the D3D11 adapter's LUID) and the NPU,
and writes the result into the ring as NV12: no CPU copy into a staging texture, no stamp (so `consume` fails its stamp
check by design; judge the picture in the Camera app). It needs the prerequisites of "Reference fixtures" above: the
OpenVINO libraries on PATH and the prepared models in `$D\models\prepared`. No frame is saved.

       $env:PATH = "$D\venv-r1\Lib\site-packages\openvino\libs;$env:PATH"     # this shell only
       .\vcamctl.exe run --webcam --enhance --seconds 120 --out $D\results\vcam3-run.json   # then open the Camera app on "deSpudder probe"

For every day, `serve` keeps the camera there with no time limit (in a normal-user terminal; Ctrl+C, closing it or
signing out removes the camera cleanly). The webcam and the engine run only while an app streams "deSpudder probe". If
another app holds the webcam, `serve` joins it in Frame Server sharing mode when that app uses NV12 1080p30 (Windows 11
24H2+); otherwise apps see a plain grey frame and the webcam is retried every 2 s.

       .\vcamctl.exe serve --enhance

`run` adds `enhance_adapter`, `enhance_frame_median_ms` / `enhance_frame_p95_ms` (wall time from a webcam frame taken in
the loop to its ring texture written: input pass, pipeline, NV12 pass and copy), `enhance_gpu_submissions_per_frame`
(2 on most frames: the NV12 input pass rides in the pre-chain's submission; the tone map, NV12 pass and copy in the
post-chain's; a background mode with `current` segmentation timing adds one on segmenting frames),
`enhance_npu_down_at_end`, and for light control `enhance_clip_pct_in_median_p95` / `..._out_...` (share of the luma at
or above 250, input and output, every 4th pixel of every 4th row) and `enhance_face_y_in_median_p95` / `..._out_...`
(mean luma over the AE face's core, 0..255, frames with a face). `mftool controls [--device N]` lists, read-only, the
exposure controls the webcam offers (exposure, backlight compensation, gain, exposure priority, and the extended EV
compensation, ROI, video HDR and face detection); run it while no app holds the camera. `--backlight N` on `run --webcam` or `serve` sets the
webcam's backlight compensation (in its range, `mftool controls`) for each capture session and puts the old value back
when the session ends; if vcamctl is killed instead, `mftool camprops restore` from a saved file undoes it. `--tonemap S`
(with `--enhance`, S in (0, 1]; default off: B-w7, Liam's pick) adds local tone mapping in front of the post-chain (bench
`chains.LocalTone`, L1): a bright window comes down and a dark room comes up, detail and colour kept; the stream's first
frame only measures. `--tone-mid` keeps midtones (a face, a normally lit room) at their level and moves only bright
and dark areas (no measuring frame). JSON keys `enhance_tonemap`, `enhance_tone_mid`. Live settings (M1): while serve or run --enhance
is up it watches `%APPDATA%\deSpudder\settings.txt` (once a second) and applies it from the next frame, with no camera
reload: `tonemap = 0.5`, `tone_mid = true` (`key = value` lines, `#` comments; the command line's value applies wherever the
file does not set the key), plus `anchor_unclipped = true` (the highlight anchor ignores clipped pixels, L1 K1a) and `anchor_floor =
0.85` (its darken floor, default 0.4). The JSON keys report the last values. Stage switches for live comparisons:
`sharpen = 0.6` (unsharp amount; default 0, off, since RC1), `net = 0` (colour net strength; 0 is off), `face_gain = 1` (FaceTone's
largest gain; 1 is off; default 1.1), `saturation = 1`, `mctf = 0.001` (temporal denoise history cap, default 0.85; 0.001 keeps almost
none), `motion = false` (the temporal denoise blends its history without the optical flow's warp), `flow_gate = 6` (the flow
gate's threshold in chance SDs, default 3: higher keeps fewer vectors fitted to noise), `net_ema = 0.97` (the colour
net's per-frame parameter EMA, default 0.8: higher moves its tables slower), `sharpen_thr = 3` (the sharpen's coring
threshold as a multiple of its default 1.5 sigma: detail below it is left unsharpened), `dn = off` (DN1 K5, on by default on the NPU: FastDVDnet
denoises the frame's 480x272 low band and the change is added back to the full frame, so fine detail is untouched;
`npu` (default), `gpu`, `cpu` or `off`; the video lags three frames more; the net runs on that device and its change is added in the GPU input pass; needs `export_fastdvdnet.py`'s models), `dn_sigma = 6`
(its noise level in code values; with `dn_auto` the cap; default 8), `dn_reset = 3` (its history restarts when the frame's mean moves by more than this
many code values between frames, a light change, so it doesn't blend across it; 0 = never), `dn_causal = true` (no lookahead: its two future frames
are mirrored from the past, so the video lags one frame instead of three, for three times the net's first-stage work),
`dn_model = laver` (the denoiser's net: `fastdvdnet`, the default, or LaverNet, a recurrent net with no lookahead: the
video lags one frame, one run a frame; it has no noise input, so `dn_sigma` and `dn_auto`'s level do not reach it, while
`dn_auto`'s idle, `dn_face` and `dn_reset` do; needs `export_lavernet.py`'s model), `dn_floor = 4` (the least noise level the denoiser assumes in a dark frame, code values, full below a low-band green mean of 0.15 and none above 0.30; 0: off; the measured noise falls in the dark), `dn_mix = 0.6` (how much of the denoiser's correction is added back, 0..1,
default 1: LaverNet's strength knob; works for FastDVDnet too),
`face_model = blaze` (the face finder: `yunet`, the default, or MediaPipe's BlazeFace full range on the same 640x360
luma; needs `prep_blazeface.py`'s model before the engine starts; the `faces:` line every 300 frames counts detections
that found a face),
`dn_auto = 1` (adaptive denoise, default 1; 0 = off: its noise level follows the noise measured in the low band frame to
frame, times this, at most `dn_sigma`; under 1 code value the net stops until it passes 1.5, saving the NPU in good
light; the `dn ms` line every 300 frames prints the measured noise, the level used and the share of frames idle),
`net_level = true` (the colour net keeps the frame's overall brightness: its tables are scaled so a grey ramp comes
out as bright as it went in, keeping its colour and contrast changes; default true), `net_chroma = 1` (0..1, default 1: how much of the camera's
colour the colour net's output keeps; 1 scales the input's RGB to the net's luma, so the net changes brightness only), `net_chroma_exp = 0.5`
(0..1, default 0.5: the kept colour's chroma grows with the net's brightening r as r^exp; 1 keeps chroma per luma, 0
keeps the camera's absolute chroma), `wb_auto = 1` / `contrast = 0.1` / `vibrance = 0.4` (the colour
step in the fused tone pass, each 0..1, default 0 = off: auto white balance strength (grey-world over near-neutral,
unclipped pixels, EMA'd over about a second), a filmic S-curve on the luma about mid-grey, and a chroma boost that is
largest on dull colours and mostly spares skin hues; the S-curve raises face grain by its midtone slope, about 1 +
0.44 x contrast), `contrast_local = 0.3` (0..1, default 0.15: the S-curve on the tone map's edge-aware base luma instead,
in stops about mid-grey, flat 3 stops out, so detail and grain keep slope 1; runs the tone map's passes even at
`tonemap = 0`), `dim_sat = 0.2` (0..0.5, default 0: extra chroma in a dim scene, x1.2 at 0.2 in the dark,
fading out over `tone_auto`'s band (0.6..0.9 when off) in a lit scene, skin hues mostly spared), `dn_face = 0.5` (the denoise's weight on the face, default 1: below 1 the face keeps more of its own texture),
`dn_early = true` (default false; T1: the denoiser's frame goes to the net in the middle of the frame, as soon as
its low band is computed on the GPU, so its NPU work runs in one burst with the frame's other nets instead of after
them), `dn_gain = true` (default true: the denoiser's noise map is raised over the face by the face lift applied after it, in
code values, so a lifted face is denoised for the noise it ends up with; presets in `win/presets/`),
`tone_auto = 0.6,0.9` (default; `off` turns it off: the tone map's shadow lift and FaceTone's face lift fade from full at a scene p95
of 0.6 to none at 0.9, sRGB, so a well-lit scene keeps its shadows and face level; an `engine: light:` line every 300
frames prints the scene p95 and the weight), `face_every = 3` (T1 K1: face detection every N frames, default 2;
1..8, 0 never) and `net_every = 2` (T1 K2: the colour net's backbone every N frames, default 1; its tables are reused between; 0 never: with `face_every = 0`, `dn = off` and `bypass = true` these split the
engine's power by stage),
`label_secs = 0.5` (how long a `label` card shows, default 1 s; the file is checked every 200 ms),
`cam_backlight = 0` / `cam_exposure = -7` (webcam controls set mid-stream by `serve`'s capture session: backlight
compensation, and exposure in log2 seconds, `auto` for the camera's own; removing the key leaves the camera as it is
until the session ends), `cam_exposure_priority = 0` (AE2: 0 keeps the frame rate, 1 lets the exposure slow it;
over IKsControl) and `cam_face_detect = 0` (AE2: the camera's own face detection flags, which ships at 3 and drives
its AE's face metering; 0 turns it off), `cam_roi = frame` (AE2: the camera's exposure region of interest,
RoiIspControl, as `frame` or fractions `x0,y0,x1,y1`; it holds one exposure ROI, a face-ish box by default), all through the same restore file, `ae = engine` (AE1 trial, default `camera`: the engine sets the webcam's exposure itself,
backlight compensation 0 unless `cam_backlight` says otherwise. It is the Raspberry Pi AGC's logic from libcamera:
the gain that brings the mean (face weighted half) to 0.16 linear, bounded so the top 2% of the frame lands between 0.5
and 0.8, taken in whole stops at once, no smoothing; once found it holds until the wanted gain stays half a stop darker
or 1.5 stops brighter for 5 s. Levels are against the brightest code seen, since the camera's white can sit under 255.
`ae_clip = 1`: up to this share (%) at white (a lamp, a specular) may clip and is left out of the highlight bound;
over it, it never brightens; `ae_max = -5` the longest exposure (-5 = 31 ms keeps
30 fps); `ae = camera` puts the camera's own AE back). Every control a session changes is saved first to
`%LOCALAPPDATA%\deSpudder\camera-restore.json` and put back when the session ends (any exit of the capture thread);
after a crash the next capture session restores it first, or run `vcamctl restore-camera [--device N]`. The
`engine: light:` line adds the AE's exposure, steps and clipped share.
`bypass = true`
(no processing: the webcam through the same NV12 passes) and any look.toml key (`denoise = -2`, `sharpness`, ...). `label = C: tonemap 0.5` shows that text as a full
title card in the camera's video for 3 s after the file changes, then the video returns. A key the file stops setting
returns to its default (tonemap and tone_mid to the command line's `--tonemap` / `--tone-mid`, else off and mid). serve
echoes the file to `%APPDATA%\deSpudder\applied.txt` (bad look.toml keys as `ignored: look keys: ...`); serve, `vcamctl
set` / `preset` and the settings app write these files whole (temp file renamed over), so no reader sees half a file.

**GPU renders of a take** (`render.exe` in the `engine-tests` artifact): `render <take.nv12> <out.mp4> [--start N]
[--frames N] [--settings FILE] [--box x,y,w,h] [--tonemap S [--tone-mid]] [--anchor-unclipped] [--anchor-floor F]`
(the output is optional; `--settings` takes a settings.txt, live keys included) runs a recorded take through the engine
on the Arc and writes the webcam (left) beside the engine's output (right) as H.264 (ffmpeg on PATH); `.nv12` output
writes the raw frames instead. The output must be in the take's folder. It prints the frame-to-frame noise, webcam
and output, over the face box (or `--box`) and the whole frame: grain (SD of the luma difference) and blotch (SD of its
32x32 block means), in 8-bit code values. Use it for look comparisons; beforeafter.py
stays the CPU reference for stage-by-stage checks. beforeafter takes the same
`--tone-mid`. The engine's own check first: `cv-gpu-nv12_out.exe --nocapture` from the `engine-tests`
artifact writes a ring-identical texture by NT handle and by name and reads it back on the D3D11 side.

## Q1 before/after look (beforeafter.py; Q1-PLAN rev 1)

A CPU stand-in for the engine: upstream's shipped chain 14_maf at the default look, offline, on one take. It shows the
look only (about 1 s per frame on CPU), not speed or power. Outputs go to `$D\results\private` only and never leave
the laptop; delete them with the take unless Liam says keep. Prints numbers only.

       & $D\bin\mftool.exe record ...                     # a 20 s NV12 1920x1080 take into $D\recordings (as in Recordings)
       uv run --project win python win\export_svdlut.py   # once: the SVDLUT checkpoint (already there after Round 1)
       uv run --project win python win\beforeafter.py <take name> [--start N --frames N] [--blur] [--no-face] [--no-svdlut] [--face N] [--model b|a|c|fivek] [--strength S] [--neutral] [--variant-only] [--windows START:COUNT,...]

Writes `beforeafter-<take>.mp4` (left raw, right 14_maf, 3840x1080 H.264 at 30 fps, needs ffmpeg as above) and three
side-by-side PNG stills. A 20 s take is about 10 min; `--frames 300` halves it. The done line says how many frames had a
tracked face (0 means the face lift never ran) and what colour range was assumed. Tell Liam before he looks: upstream
tuned 14_maf on a deliberately flat camera setup (low contrast and saturation, sharpening off), and this take is at
Windows defaults, so the right half may look more saturated and sharper than upstream intended. `--no-face` also writes `beforeafter-<take>-noface.mp4` (and its stills): the same chain with its face-aimed step off
(the face-only lift never runs), for Liam's rule of 2026-12-16 (no skin smoothing or face retouching). It is not free
of everything that can change skin: the SVDLUT colour stage (trained on PPR10K portrait retouches) and the denoise still
run on the whole scene. `--no-svdlut` writes a version without SVDLUT; with both flags it writes one
`beforeafter-<take>-noface-nosvdlut.mp4` with both off. That is 14_maf minus a stage, a diagnostic comparison and not a
tuned look: denoise, the highlight anchor and saturation (MafTone), the shadow toe and the sharpen still run, and they
were tuned with SVDLUT in front, so expect it flatter. `--model a|c|fivek` swaps the colour net's checkpoint (PPR10K retoucher a or c,
or FiveK; b ships; the others are fetched on first use, sha256-pinned as bench/setup.sh), `--strength S` blends
raw + S*(net - raw), and `--neutral` evaluates each frame's colour table on a grey ramp and scales the channels (by at
most 2x either way) so greys stay grey. They join the flags above in the one extra version (suffix e.g.
`-netc-s0.50-neutral`, only what differs from the shipped net) and not with `--no-svdlut`. Every run ends with a Lab
summary per version against the raw take, numbers only, on every 10th frame: the b* shift of near-neutral pixels, the
chroma ratio of coloured pixels (beside it, in brackets: the block-mean chroma ratio, from 16x16-pixel means of a* and
b* over the whole frame, which noise does not inflate, and the C/L ratio, chroma over lightness on the same pixels, which darkening alone
does not shrink; real desaturation lowers both, block-mean alone falling is darkening, C/L alone falling is
denoising), and the hue shift of the face (+ is towards yellow), each for the whole chain and for
up to the colour net (denoise, then the net), with the face's L* change, and one line per version with the face lift's
mean gain on the primary face (face-core linear luma after over before it; n/a with `--no-face`). `--face N` (-2, -1, 1, 2) sets the look's face step for the extra version: the face lift's target,
0.40 / 0.425 / 0.45 (default) / 0.50 / 0.55, and its largest gain; suffix e.g. `-face-1` or `-face+1`; -1 or -2 make it subtler. Each extra version adds up to half the run time, and is separate from `--blur`
(no blur combination). `--blur` is not available on the laptop yet: it needs the fp32 segmentation ONNX that `fetch_models.py` downloads, at the path bench
looks for it under `$D\bench-home\.cache\clearvideo\`, and stops with a message naming that path without it. Close the
video before a re-run (an open player locks it). Each run writes into its own folder `$D\results\private\<take>__<tag>`,
the tag being the extra version's suffix (or `base`), `-blur`, `-only` and the frame range, so earlier runs are never deleted
(a re-run of the same flags replaces that folder's files). `--variant-only` skips the base chain (and `--blur`) and
pairs raw against the extra version alone, halving the run. `--windows 300:80,1500:80,2700:80` renders only those
runs of frames, each from fresh chain state (denoise history, face tracking), joined in one video; the first 20 frames
of each window run (and are in the video) but are not scored, the Lab summary is printed per window, and with
several windows each gives one still. Windows must not overlap. It replaces `--start` and `--frames`. The video is tagged BT.709; view it
at 100 % (each half is full 1080p), or the screen's scaling hides denoise and sharpen differences. A failed run leaves no
partial video. Undo: remove the run's folder,
named on the done line (`Remove-Item -Recurse $D\results\private\<take>__<tag>`); never `q1-orig-d541558`.

## Live comparison tools (serve must be running with an app streaming the camera)

- `vcamctl set key=value ...` changes those keys in the live settings file and prints serve's echo of every line it
  applied (and any it ignored), from `%APPDATA%\deSpudder\applied.txt`.
- `vcamctl preset NAME` makes a preset (`win\presets\NAME.txt`, or `%APPDATA%\deSpudder\presets\NAME.txt`, or a
  path) the live settings, with its name as the title card.
- `vcamctl cycle a,b,c --secs 6 --rounds 2` shows each preset live in turn, then puts the settings from before back.
  Don't run it with the settings app (deSpudder.exe) open: both write settings.txt. Runs of record are made with the
  app closed.
- `%APPDATA%\deSpudder\settings.txt` overriding the defaults (an RC1 known issue) is the normal path once the
  settings app writes it: the app shows what the file sets and resets a key by removing its line.
- `vcamctl snap --presets a,b,c [--no-live] [--out DIR]` runs one live moment through the settings in force and each
  preset (the look's averages settled on the frame first; the denoiser's correction is the live one), writes a
  labelled side-by-side picture (raw first) and a numbers file to
  `%USERPROFILE%\Projects\deSpudder\recordings\private\snaps`, opens the picture, and prints per version the face's
  and frame's L*, C*, C*/L*, b*, CIEDE2000 from raw, grain, blotch and clipped %. Snaps are webcam images: they stay
  in that private folder (never committed, uploaded or shared).

## Release installer (MSI; R5 step 1, unsigned)

The `release` workflow (`.github/workflows/release.yml`, run on demand or on a change under `win/installer/`) builds
`deSpudder-0.0.<run>.msi` with WiX 5 and its `SHA256.txt` (artifact `msi`); a tag `vX.Y.Z[-rc.N]` builds
`deSpudder-X.Y.Z[-rc.N].msi` (ProductVersion X.Y.Z) and the models zip, and makes a draft GitHub release of both. One per-machine MSI, one admin prompt.
Tested only on Liam's Framework Laptop 13 Pro (once step 2 runs). It installs:

- `C:\Program Files\deSpudder`: vcamctl.exe, deSpudder.exe (the settings app, with an all-users Start menu entry
  "deSpudder"), vcamsrc.dll (its COM class written as `regsvr32` would), the OpenVINO
  runtime of the pinned wheel (NPU and GPU plugins only; vcamctl loads it from beside itself, so no PATH change), the
  VC++ runtime OpenVINO needs, LICENSE, NOTICE, and the installer's `task.xml` and `msi.ps1`.
- `C:\ProgramData\deSpudder\logs` and `models` with `vcam.ps1`'s ACLs (models: Users may read).
- The logon task "deSpudder": `vcamctl serve --enhance --log` for each user who signs in, with no window; `--log`
  appends stderr to `%LOCALAPPDATA%\deSpudder\serve.log` (past 5 MB it becomes serve.old.log).

The models are not in the MSI: the `models` workflow builds them as an artifact (`models.zip`, with its SHA256 and
NOTICE). Extract it into `C:\ProgramData\deSpudder\models` from an elevated shell, so that
`C:\ProgramData\deSpudder\models\prepared\manifest.json` exists (the FastDVDnet stages sit in `models` itself, as in
`$D\models`). vcamctl uses `$D\models\prepared` while that has a
`manifest.json` (or `$DESPUDDER_DATA`), else the ProgramData folder, and then keeps OpenVINO's compiled-model cache in
`%LOCALAPPDATA%\deSpudder\cache`.

       gh run download <run id> -n msi -D $D\bin\msi; Get-FileHash $D\bin\msi\*.msi   # compare with SHA256.txt
       msiexec /i $D\bin\msi\deSpudder-0.0.<run>.msi /l*v $D\results\msi-install.log       # one admin prompt
       msiexec /x $D\bin\msi\deSpudder-0.0.<run>.msi /l*v $D\results\msi-uninstall.log     # undo (or Settings > Apps)

Uninstall (and an upgrade) stops the installed vcamctl and deSpudder.exe; uninstall also deletes the task, removes a leftover "deSpudder probe" camera, restarts
FrameServer and FrameServerMonitor if they hold vcamsrc.dll (open camera apps lose the camera briefly), and deletes
both folders with the models and logs. Per-user files stay: `%APPDATA%\deSpudder` (settings) and
`%LOCALAPPDATA%\deSpudder` (cache, camera-restore.json); delete them by hand. Do not mix with `vcam.ps1`: run
`vcam.ps1 undo` before installing the MSI, since both use the same DLL path and COM class.

## Settings and preview app (deSpudder.exe, win/ui)

`deSpudder.exe` previews the "deSpudder probe" camera as a second client and edits `%APPDATA%\deSpudder\settings.txt`
(presets, the four groups of controls, More settings, Raw, Snap). Tested only on Liam's Framework Laptop 13 Pro. It
never starts serve, never opens the webcam itself and never saves or sends a frame (Snap asks serve to write one to
the private snaps folder, as `vcamctl snap`); serve stays the one engine. Opening the preview turns the webcam on
through serve; Pause, minimise or close turn it off again (unless another app streams). Its window is hidden from
screen capture unless "Allow screen capture" in the toolbar's Menu is ticked, for that run only.

       gh run download $run -R liamgconnolly/deSpudder -n ui --dir $D\bin\ui   # the mftool workflow's `ui` artifact
       & $D\bin\ui\deSpudder.exe

"Compare with stock" saves one snap with a third panel, the last frame of `$D\recordings\stock.nv12` (one take
recorded with Realtek's processing on and Windows' default camera settings; the light may differ from now).

Close it for runs of record (its preview is a second camera client). Don't run `vcamctl cycle` with it open: both
write settings.txt. Undo: delete `deSpudder.exe`; its presets are in `%APPDATA%\deSpudder\presets` and its start,
exit and panic lines in `%LOCALAPPDATA%\deSpudder\ui.log`.

win/ui/Cargo.lock also pins the engine crates' dependencies: after changing them run `cargo update -p clearvideo` in
win/ui, or the `ui` build fails `--locked`.
