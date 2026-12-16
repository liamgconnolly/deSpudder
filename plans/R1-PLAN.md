# Round 1: can the X9 run ClearVideo's networks, and what does the bare webcam give? (rev 11, APPROVED by Liam 2026-12-15 22:09 UTC; NV12 addendum per his 22:37 choice)

> Closed: an approved round plan, kept for the record. It is not updated; paths and facts in it may be out of date.

Planning lead, 2026-12-15. Status: DRAFT, in review (LEADS.md rule 7), then to Liam for approval at round level.
No engine code changes. This round measures, so rounds 2+ are planned on numbers, not guesses.
Rev 2 folded in review 1 (14 fixes); rev 3 folded in review 2 (15 fixes); rev 4 folded in review 3 (11 fixes); rev 5 folded in review 4 (3 fixes); rev 6 folded in review 5 (2 fixes); rev 7 folded in review 6 (3 fixes); rev 8 folded in review 7 (1 fix); rev 9 folded in review 8 (1 fix); review 9 found none; rev 10 folds in the strongest-model review 10
(4 must-fixes, 3 optional taken). Reviews: orchestrator/reviews/2026-12-15-R1-plan/.

## Problem
Upstream runs its networks on the AMD NPU as hand-written integer kernels (IRON/MLIR-AIE); none of that runs on Intel.
On Liam's Framework 13 Pro (Core Ultra X9, Windows) we do not know:
1. whether each network compiles for the Intel NPU through OpenVINO, how fast it runs alone and all together at
   upstream's cadences, and which (if any) must go to the Arc iGPU instead;
2. what the real webcam delivers on Windows. These bare-webcam numbers are the reference for every later round.

## Networks (what is compiled; static shapes)
| Net | Source | Compiled input | Cadence (upstream) |
|---|---|---|---|
| YuNet face | opencv_zoo face_detection_yunet_2023mar.onnx | 640x640 3-ch float, 640x360 zero-padded as bench does | every 2nd frame (15 Hz) |
| SVDLUT backbone | ResNet-18 of SVDLUT PPR10K retoucher c (bench's SHIPPED_RETOUCHER) .pth -> ONNX (the only export) | RGB 224x224 from oracle.py's analysis224 downscale -> 512 features; heads, EMA, tables on host | every frame |
| Longpipe matting | medium_matting_landscape.onnx (already ONNX) | RGB [1,3,320,512] | every frame at Full, only with background on |
| Palm detection | opencv_zoo palm_detection_mediapipe_2023feb.onnx | 192x192 letterbox | search every 500 ms (2 Hz) while fewer than 2 hands are tracked |
| Hand landmarks | opencv_zoo handpose_estimation_mediapipe_2023feb.onnx | 224x224 | 10 Hz per tracked hand (default rate) |
RVM is out of scope. Software records each file's sha256. Preprocessing is bench's, unchanged: YuNet via
camera_probe.yunet_outputs/decode_faces (luma in 3 channels, float 0-255, dark-frame stretch, threshold 0.6, NMS 0.3);
palm and landmarks via gestures.py (letterbox 192, u8/255, NHWC).

## Hypothesis (each with its pass line)
H1. All five compile for the NPU with OpenVINO at FP16 and run under 5 ms median each (Longpipe under 12 ms; upstream's
    hand-written call is about 9.5 ms).
H2. All five together, at upstream cadences, from one submitting thread into the NPU: per-frame NPU time (wall clock,
    submit to last result, queue wait included) p99 under 20 ms; 20-33 ms = schedulable but no margin; over 33 ms =
    fails. The schedule is driven by gestures.py's own schedule logic, not a hand-written timer. Phase A 5 minutes,
    no hand in view (palm search at 2 Hz); phase B 2 minutes, two hands tracked (two landmark runs at 10 Hz), p99 taken
    from the moment the hands enter, so acquisition frames count.
    H1 passing does not imply H2: worst serial frame is about 20 ms (A) and 21 ms (B, steady tracking) at the expected
    upper medians, but 27 ms (A) and 32 ms (B) at H1's limits. B's acquisition and lost-track frames also run a palm
    search: 24 ms expected, 37 ms at H1's limits. They are rare and move p99 only above 1 % of B's frames, so their
    count and max are reported beside p99. A result over 33 ms with H1 passing is read from the per-net serial sum (a scheduling problem for
    round 2), not as an NPU failure by itself.
H3. FP16 on the NPU matches fp32 onnxruntime on the CPU on frames recorded on the laptop:
    Longpipe mean IoU >= 0.98 and mean BF@3 >= 0.95 over the face frames (min and p5 reported, not gated) (upstream's gate numbers, after seg_eval's guided
    upsample to 1080p; upstream's shoulder recall needs a BiRefNet teacher run and is left out this round), plus about 20 empty-room frames (alpha <= 0.5 %) and still-scene flicker within 10 % of fp32's (ratio <= 1.10,
    upstream's print_quality, on consecutive frames of recording (a)); YuNet decoded boxes within 2 px in
    640x360 coordinates and the same faces found (a new line, not upstream's); SVDLUT applied-LUT PSNR >= 40 dB on the worst
    frame, as npu/oracle.py parity defines it (upstream's gate), feature relative error reported, not gated; palm same detections,
    landmarks mean error <= 1 px at 224.
H4. The webcam lists native MJPG 1920x1080 at 30 fps through Media Foundation, and delivers it with median frame
    interval 33.3 +/- 1 ms and max under 50 ms over 60 s (interval = QPC arrival time at the source reader, kept in
    RAM), gated on the lit room and the lights-off room with the camera's exposure priority (dynamic frame rate) off,
    as upstream sets it (bench/capture.py TUNED). A lights-off take at Windows defaults is also recorded and reported
    with no pass line (exposure priority is expected to drop its fps). Gated takes also set sharpness 0, as TUNED does.
    Both are set through the camera's Windows camera-control properties (exposure priority is the
    KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY property). If the driver does not expose one, the dark take is
    report-only and that becomes a finding for round 2.

H3 input: there is no GPU pre-chain on the laptop yet, so the decoded 1080p frame stands in for upstream's pre-chain
output in every H3 comparison. NPU FP16 and fp32 onnxruntime get identical float32 inputs (no u8 transport), and the
SVDLUT LUT is applied by npu/oracle.py's host Svdlut class for both. The gate numbers are upstream's lines on a
different input, not upstream's exact test.

## Knobs (the only things this round varies)
- K1 device: NPU for all; Arc GPU for a net that fails NPU compile or misses its H1 line there (Step 0 gives every
  net's Arc number anyway).
- Precision is FP16 throughout. INT8 is not a knob this round (no decision hangs on it: YuNet is expected at 1-2 ms
  against a 5 ms line); it comes back only if a net misses H1 or H2 lands over 20 ms.
Fixed and recorded: OpenVINO, NPU driver, GPU driver, Windows build, display refresh rate; PERFORMANCE_HINT=LATENCY;
plugged in, Windows "Best performance". Battery repeat dropped (no decision hangs on it).
Windows Studio Effects and the camera's Windows enhancements OFF for the whole round (same NPU, changes the picture).

## Run order, with early stops
Step 0 (read-only, no installs except a portable OpenVINO in a uv environment, no device changes; about 20 minutes, before
Software builds the H3 comparators or anything is recorded):
- Windows inventory: Windows build (the Windows virtual camera API needs 11 build 22000+); `vulkaninfo` on Arc: driver
  version, VK_KHR_push_descriptor (required, cv-gpu/src/gpu.rs), VK_KHR_external_memory_win32 (replaces the Linux
  dma-buf import), VK_KHR_global_priority; the MJPEG decoders Media Foundation lists and their output subtypes
  (upstream decodes to 4:2:2 YUYV; an NV12-only decoder halves chroma against the reference).
- Webcam native media types. No native MJPG 1080p30 -> stop, back to Planning (H4 and every recording depend on it).
- OpenVINO's own `benchmark_app -hint latency` on the four nets already in ONNX, `-d NPU` and `-d GPU`: compile yes/no
  and median latency, no harness code. A net that will not compile on NPU -> stop and report before the rest.
Steps 1-3: recordings, then H1/H2 harness runs, then H3 agreement and H4 takes.

## Measurements (CLAUDE.md order)
- Per net x precision: cold compile (cache dir deleted first), first inference after a cold and after a warm-cache load,
  then 100 warm-up and 1000 timed runs back to back, and 300 paced at its cadence: median and p99 ms. Confirm the
  device (OpenVINO EXECUTION_DEVICES, Task Manager NPU engine counter). CPU = process CPU time / wall time. Python
  3.11+ (high-resolution sleep) or timeBeginPeriod(1), recorded, so paced timings are not distorted.
- Combined (H2): 5 minutes, per-frame NPU time, CPU. Also reported for the default configuration (background and
  reactions off by default: YuNet + SVDLUT only) beside the all-five worst case. Package power from a Windows energy counter or HWiNFO
  against a 5-minute idle baseline; "unreadable" if neither exists.
- NPU + Arc contention: deferred to round 2 (no Arc stages exist yet).
- Recordings (native MJPEG stream-copied into .mkv by `ffmpeg -f dshow ... -c copy`, the Windows twin of bench's own
  `ffmpeg -f v4l2` capture, in the laptop's private folder), made once: (a) 5 min, no hand in view; (b) 2 min, two
  hands held in view throughout; plus the H3 frames below. H2 replays (a) and (b) through gestures.py's schedule
  (looping if short); decode and preprocessing sit outside the timed window, which is NPU submit to last result.
- Agreement (H3): 200 face frames, about 40 with a hand up and about 20 empty-room frames. bench/ capture is Linux-only
  (ffmpeg v4l2), so ffmpeg dshow records the webcam's native MJPEG packets, and bench's own ffmpeg decode and
  stats path runs on them unchanged (same files for H3 and for brightness and noise).
- Bare webcam (H4): native vs delivered media types (MFEnumDeviceSources / IMFSourceReader::GetNativeMediaType); frame
  intervals over 60 s, lit and dark (H4); face brightness and frame-to-frame noise in the lights-off room, the first take
  at Windows stock camera settings. Latency is measured in round 2 on the new frame path (no round 1 decision needs it).

## Privacy and undo
Every recording that shows Liam stays in one folder on the laptop outside the repo and
the shared folder (Device testing names it), and is deleted when the round closes unless Liam says keep. Result files
hold numbers only. Before the run, record and afterwards restore: Studio Effects toggles, camera enhancements, camera
properties (sharpening, auto-exposure, exposure priority), power mode. Python packages go in a venv only; deleting the
venv undoes them. Driver versions (NPU, GPU) are recorded first; any driver update or tool install (e.g. HWiNFO) is
listed with its uninstall or roll-back step before it is done.

## Expected numbers
NPU FP16: YuNet 1-2 ms, SVDLUT backbone 1-3 ms, palm 1-3 ms, landmarks 1-2 ms, Longpipe 4-12 ms.
 Combined p99 10-20 ms. Webcam: H4 passes. Dark-room brightness and noise: whatever this laptop gives; they
become the reference (different sensor and room from upstream's 31 and 1.43), not a pass line.

## Next step for each outcome
- All pass -> Round 2 builds the thin end-to-end path with no enhancement (see below), then nets join in round 4.
- A net fails H1 or H3 on NPU -> it moves to Arc in round 2 (its Arc number from this round); the rest stay on NPU.
- H2 20-33 ms or over -> round 2 adds NPU scheduling (stagger cadences, Longpipe at Light 15 fps).
- H4 fails -> round 2 plans for what the webcam does give, and dark-room exposure becomes a planned item.

## Who does what
Tooling (Liam, 2026-12-15): Python environments are managed with uv, never venv/pip. New code is Rust where it makes
sense: the H1/H2 timing harness and the H4 interval logger are Rust (openvino crate, the same runtime path the engine
will use; mftool is already Rust). Python stays only where bench/'s Python reference is reused (H3 reference side,
bench's brightness/noise stats) and for the SVDLUT ONNX export (PyTorch), run with uv. Where this section says
"Python harness" below, read it this way.
Software: small OpenVINO harness (Python, on a branch) with its own H3 comparisons (upstream's quality script and
bench/parity do not call OpenVINO, so this is real work, not reuse), SVDLUT backbone export, a small MF tool for media-type
enumeration and the H4 interval log (C++ or Rust via the windows crate; Software picks), sha list. Longpipe's medium_matting_landscape.onnx is not fetched by
bench/setup.sh: Software names its source (sb2702/longpipe) and pins it.
bench/ does not import on Windows as is (camera_probe imports fcntl, seg_eval imports resource, paths are hard-coded
to ~/.cache and ~/.local/share, ffmpeg/ffprobe are shelled out, setup.sh is bash): Software runs bench code through a
small wrapper outside bench/ (stub modules, paths pointed at the laptop's private folder), ports the sha256 model fetch
to a venv step. Recordings are .mkv with real timestamps (raw .mjpeg has none).
Device testing: one test request covering nets + webcam, with the undo list above plus ffmpeg/ffprobe (installed or
portable, with its removal step).
Results: report + two reviews.

## Later rounds (sketch, not for approval)
Riskiest first. R2 thin end-to-end path with no enhancement: Media Foundation capture, MJPEG decode, Vulkan on Arc,
and the Windows virtual camera that Zoom/Teams/Meet pick (the only way apps can see the output; runs inside the Windows
camera service), measured as fps and webcam-to-app latency against the bare webcam. R3 cv-pre/cv-post Vulkan shaders
on Arc with bench/ parity. R4 nets through OpenVINO in the engine, plus NPU + Arc contention. R5 tray app and
installer. Then Linux (OpenVINO + Intel NPU driver, V4L2 kept).
Note for Liam: "no virtual anything" is read as no virtual INPUT camera in testing (always the real webcam). The
product's output on Windows is necessarily a virtual camera, as upstream's is on Linux.

## Addendum 2026-12-15 22:35 UTC: H3 readings (Planning, on Software's questions; pass lines unchanged)
1. Palm "same detections": boxes paired one to one at IoU >= 0.9 (a new line, not upstream's; report unpaired boxes).
2. SVDLUT: compare with the EMA off (per-frame LUT on both sides), since the H3 face frames are not consecutive.
3. Landmarks: mean per-point xy distance in 224-px crop space, every hand found, both sides cropping from the CPU
   palm's ROI.
4. YuNet: decode_faces' 1080p integer boxes / 3; up to 1/3 px rounding is inside the 2 px line.
5. Empty-room alpha gate on the device side's upsampled mask, as print_quality does; fp32 printed beside it.
H2 may feed Longpipe from a plain bilinear resize (timing only); H3 uses seg_eval's exact preprocessing.
Tooling: H1/H2 harness in Rust (openvino crate) as the run of record, since it also proves the engine's runtime path
on the NPU early; Software's Python ov_h1h2.py stays as a cross-check and fallback.

## Addendum 2026-12-15 23:10 UTC (rev 11): the webcam gives no MJPEG on Windows; Round 1 continues on NV12
Step 0 and the probe (requests 2026-12-15_r1-step0-inventory.md, _r1-step0b-mjpeg-probe.md) found no MJPG by any route:
Media Foundation lists NV12 only; DirectShow lists YUY2 and NV12 (1080/720/480/360, all 30 fps). The decode happens
below the apps, in the camera driver stack. Per Liam's choice (22:37 UTC, DECISIONS.md), Round 1 continues on what
Windows delivers. Where this plan says MJPEG or MJPG above, read it as follows. Pass lines are unchanged in substance.
- H4 becomes: NV12 1920x1080 at 30 fps through Media Foundation delivered with median interval 33.3 +/- 1 ms and max
  under 50 ms over 60 s, gated on the lit take and the lights-off take with exposure priority off (as before).
  Also measured, not gated: YUY2 1080p30 through DirectShow with the same interval log. YUY2 is 4:2:2 like upstream's
  decode, while NV12 is 4:2:0, so it is the closer match to the reference. Round 2 picks between them on these numbers.
- Recordings: no ffmpeg (the laptop blocked the download, and nothing needs it now). Software's tool writes raw
  NV12 frames with QPC timestamps into the private folder. H2 loops short takes: (a) 10 s with no hand (YuNet,
  SVDLUT and Longpipe run every frame regardless of content, and palm search runs at 2 Hz regardless) and (b) 20 s
  with two hands in view, about 1 GB and 2 GB raw. H3 uses about 260 raw frames. bench's brightness and noise run on
  the NV12 luma through the wrapper, and the report notes that the input is NV12 decoded by the driver, not
  upstream's ffmpeg MJPEG decode.
- Every recording is deleted when the round closes, unless Liam says to keep it.
- Closed 23:25 UTC: the "basic camera" toggle also showed no MJPG (only YUY2/NV12 1080p30).
- Roadmap note: Round 2's capture path takes NV12 or YUY2 from the driver, so it needs no MJPEG decode stage of its
  own (one stage fewer than upstream). Deblocking still applies, because the driver's decoded frames carry the JPEG
  block grid. Round 2 should confirm this on the recorded frames.
