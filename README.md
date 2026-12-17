<div align="center">

<img src="docs/logo.png" width="280" alt="deSpudder logo: a white glove pulling a pixel-art potato out of a webcam">

## 
## 

**Taking the potato out of your webcam.**

A better-looking webcam for Intel Core Ultra X7/X9 (Panther Lake) laptops, powered by the Intel NPU and Arc GPU.

## 
## 

[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue)](LICENSE)
![Platform: Windows 11](https://img.shields.io/badge/platform-Windows%2011-0078d4)
![Hardware: Intel Core Ultra X7/X9 (Panther Lake)](https://img.shields.io/badge/hardware-Core%20Ultra%20X7%2FX9%20(Panther%20Lake)-555)
![Tested on: Framework Laptop 13 Pro](https://img.shields.io/badge/tested%20on-Framework%20Laptop%2013%20Pro-555)
![Status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange)
[![Windows tools build](https://github.com/liamgconnolly/deSpudder/actions/workflows/mftool.yml/badge.svg)](https://github.com/liamgconnolly/deSpudder/actions/workflows/mftool.yml)

[What it does](#what-it-does) · [Installing](#installing) · [Using it](#using-it) · [How it works](#how-it-works) ·
[Principles](#principles) · [Layout](#repository-layout) · [Building](#building-and-testing) · [Roadmap](#roadmap) ·
[Licence](#licence-and-credits)

</div>

deSpudder makes the built-in webcam of **Intel Core Ultra X7/X9 (Panther Lake) laptops** look better and closer to
real life, in every video-call app, while adding as little power draw as it can. It is a fork of
[ClearVideo](https://github.com/LLJY/clearvideo), rebuilt for Intel hardware and Windows.

It is written for any laptop with a Panther Lake X7/X9 chip, its NPU and its Arc GPU, but it has only been tested on
one: the **Framework Laptop 13 Pro** (Core Ultra X9 388H). Other Panther Lake laptops should work and are untested.

### Which chips should work

deSpudder needs an Intel NPU (the nets) and an Intel GPU with Vulkan (the image work). Only the X9 388H has been run.

| Chips | Expected | Why |
|---|---|---|
| Core Ultra X9 388H, X7 368H, X7 358H (Series 3, Panther Lake) | Should work | The tested chip's family: the same 50 TOPS NPU and Arc B390 GPU |
| Core Ultra 9 386H, 7 366H, 7 356H, 5 338H, 5 336H; Core Ultra 7 365, 7 355, 5 335, 5 325, 5 332, 5 322 (Series 3, Panther Lake) | Should work, more slowly | The same generation of NPU; a smaller GPU (2 to 10 Xe cores against 12), so the image work takes longer and may cost more power |
| Earlier Core Ultra with an NPU (Series 1 Meteor Lake, Series 2 Lunar Lake and Arrow Lake H) | Might work | An older, slower NPU and GPU: the models may need recompiling and 30 fps is not assured |
| Chips without an NPU (11th to 14th generation Core, Iris Xe) | Not supported | The nets need the NPU |

Series 3 models from Intel's [Core Ultra Series 3 quick reference guide](https://cdrdv2-public.intel.com/871380/Intel%20Core%20Ultra%20Series%203%20Processors%20-%20Quick%20Reference%20Guide%20v1.pdf).

It sits between the webcam and your apps. The picture is cleaned up on the laptop's own Intel NPU and Arc GPU and
shows up as an ordinary camera that Teams, Zoom, Meet, Discord, OBS or a browser can select. Nothing leaves the laptop.

> [!NOTE]
> This page describes how deSpudder is meant to work when it is finished. It is still being built: the engine runs
> live on the laptop and is being tuned and measured there, and the first installer is built but still being tested.
> The [roadmap](#roadmap) shows what is done. deSpudder is non-commercial personal research.

## What it does

| Feature | Runs on | What it is for |
|---|---|---|
| Deblock and denoise | Arc GPU | removes compression blocks and grain, guided by optical flow to limit ghosting on movement |
| Video denoise | NPU + GPU | a learned video denoiser (FastDVDnet) cleans the slow, blotchy noise of a small webcam sensor on a low-resolution copy of each frame; fine detail is left as the camera saw it. It adapts to how noisy the picture is and rests when the picture is clean |
| Colour and tone | NPU + GPU | a colour net (SVDLUT) predicts colour tables for each frame and the GPU applies them, keeping the camera's own colour so skin stays true; a light local contrast that does not raise grain |
| Light fixes | Arc GPU | lift a dim scene and hold bright highlights, fading out by themselves in a well-lit room |
| Face lighting | NPU + GPU | finds faces (YuNet) and gently lifts a face that is in shadow; lighting only, never retouching |
| Sharpen | Arc GPU | restores detail after the clean-up |
| Background blur or replace | NPU + GPU | person matting (Longpipe); off unless asked for |
| Gesture reactions | NPU + GPU | hand landmarks (MediaPipe) trigger overlays; off unless asked for |
| Virtual camera | Windows | publishes the result to every app as a normal camera, through Media Foundation |

## Installing

deSpudder installs from one Windows Installer package (MSI) plus a separate models download, both attached to each
[release](https://github.com/liamgconnolly/deSpudder/releases) with a `SHA256SUMS` file. GitHub Actions builds them from
a version tag (the `release` and `models` workflows). The models ship apart because the colour net's weights are
licensed for non-commercial research only (see [Licence](#licence-and-credits)).

1. Download `deSpudder-<version>.msi`, `deSpudder-models-<version>.zip` and `SHA256SUMS` from the release, and check
   both files against `SHA256SUMS` (`Get-FileHash <file>` in PowerShell prints the SHA-256).
2. If this PC has a development install of the camera made with `win\vcam\vcam.ps1`, undo it first: stop any running
   `vcamctl`, then in an administrator PowerShell in that folder run
   `powershell -ExecutionPolicy Bypass -File .\vcam.ps1 undo`. The installer checks for one and stops with this
   instruction if it finds it.
3. Install the MSI (one administrator prompt). It installs the engine, the virtual camera and the OpenVINO runtime
   into `C:\Program Files\deSpudder`, and adds a task that starts the engine when you sign in.
4. From an administrator PowerShell in the download folder, put the models in place and restart the engine (the
   installer started it before the models were there):

   ```powershell
   Expand-Archive -Force deSpudder-models-<version>.zip "$env:ProgramData\deSpudder\models"
   Stop-ScheduledTask deSpudder; Start-ScheduledTask deSpudder   # or sign out and back in
   ```

5. The "deSpudder probe" camera is then listed in every app. The first start compiles the nets for the NPU, which
   takes a little while; later starts use the compiled copies.

To uninstall, use **Settings > Apps > Installed apps** or `msiexec /x` with the MSI. This stops the engine, removes
the camera, the task, the program folder and `C:\ProgramData\deSpudder` (with the models). Your own settings in
`%APPDATA%\deSpudder` stay until you delete them.

### Known issues

- The installer is unsigned for now: Windows SmartScreen warns before it runs ("More info", then "Run anyway"), and a
  PC with Smart App Control switched on may refuse it.
- Intel Core Ultra X7/X9 (Panther Lake) laptops on Windows 11 only, with up-to-date Intel NPU and Arc graphics drivers;
  tested only on the Framework Laptop 13 Pro.
- The camera is listed as "deSpudder probe" (its development name) until a later release renames it.
- The installed engine has no OpenVINO CPU plugin, so `dn = cpu` does not work in it.
- An existing `%APPDATA%\deSpudder\settings.txt` (from `vcamctl set` or `preset`) overrides the defaults; delete or
  rename it to get them.
- A developer's models folder (`%USERPROFILE%\Projects\deSpudder\models\prepared` with a `manifest.json`, or
  `DESPUDDER_DATA`) takes precedence over the installed models.

## Using it

1. In your video-call app, choose the "deSpudder probe" camera instead of the built-in one.
2. That is all. The webcam and the NPU only work while an app is using the camera, so it costs almost nothing when
   the camera is off.

The defaults aim for a natural picture with nothing to tune. To change the look, edit
`%APPDATA%\deSpudder\settings.txt` (one `key = value` per line). Changes apply on the next frame, with no restart
and no camera reload. `vcamctl` (in `C:\Program Files\deSpudder`) also drives the running engine from a terminal:

```powershell
vcamctl set dim_sat=0.2          # change one or more settings live
vcamctl preset B-w7              # apply a saved look: %APPDATA%\deSpudder\presets\B-w7.txt (examples in win/presets)
vcamctl cycle B-w7,B-w7-dimsat   # alternate between presets, labelled in the corner, to compare by eye
vcamctl snap --presets B-w7,C1-local   # one side-by-side picture of each, with colour and grain numbers
```

Snapshots are saved on the laptop only. Every setting, with its default, is listed in
[win/README.md](win/README.md). Camera controls that deSpudder changes are always put back when it stops.

## How it works

```mermaid
flowchart LR
  cam[Webcam, NV12 1080p30, Media Foundation] --> pre[Arc GPU: clean]
  pre --> nets[Intel NPU: five nets]
  pre --> post[Arc GPU: finish]
  nets --> post
  post --> ring[Shared D3D11 texture ring]
  ring --> vcam[Windows virtual camera]
```

1. **Capture:** the webcam delivers NV12 1080p30 through Media Foundation.
2. **Clean (GPU, NPU):** deblocking and denoising guided by optical flow, to limit ghosting on movement. A learned
   video denoiser works on a low-resolution copy of each frame on the NPU and its correction is added back on the GPU.
   It looks two frames ahead, so the picture runs a few frames behind the sound, which is fine for calls.
3. **Nets (NPU):** YuNet finds faces; SVDLUT, a colour and tone net, predicts colour tables from a thumbnail;
   Longpipe separates the person from the background; the MediaPipe palm detector and hand landmarks read gestures.
   Running them on the NPU keeps the CPU and GPU nearly idle, which is where the power saving comes from.
4. **Finish (GPU):** colour tables, face lighting, sharpening, background blur or replacement, and reactions.
5. **Output:** the frame goes into a shared D3D11 texture ring that the virtual camera's media source reads, so no
   frame is copied through the CPU on the way to the app.

Frames stay on the GPU from capture to output; the CPU copies each frame in once and does little else. Nets that do
not need every frame run less often, and optional features that are switched off cost nothing.

## Principles

- **Real hardware only.** Every claim about speed, power, latency or image quality comes from a run on a real
  laptop (so far the Framework Laptop 13 Pro) with its real webcam. This page quotes no numbers.
- **Low power first.** Minimal added power draw is a top goal. Where power and raw speed conflict, the lower-power
  design wins.
- **Natural fidelity.** The goal is a faithful, natural picture of the whole scene. Fixing lighting is in scope;
  brightening a face in a dark room is a secondary aim.
- **No beauty filters.** No skin smoothing, beauty filters or face retouching, ever.
- **Webcam privacy.** Frames stay on the laptop. No webcam image or recording is ever committed to this repository;
  recordings live in a private data folder outside it.

## Repository layout

The repository today holds the parts the finished engine is assembled from.

```text
engine/crates/cv-gpu       Vulkan device, buffers, commands, colour conversion
engine/crates/cv-pre       GPU clean-up: deblock, denoise, optical flow, net inputs
engine/crates/cv-post      GPU finishing: colour tables, face lighting, sharpen, background, reactions
engine/crates/cv-npu       the five nets on OpenVINO (Intel NPU), their decoders, the CPU half of SVDLUT
engine/crates/clearvideo   pipeline orchestration (pipeline, face tracking, look, stats)
engine/setup/emoji_atlas.py  builds the reactions atlas from Noto Color Emoji (needs fontconfig: Linux only today)
bench/                     Python prototype of the whole pipeline: the reference
win/                       Windows tools (mftool, ovbench, vkprobe, vcam: the engine program vcamctl and the virtual
                           camera) and Python helpers (uv project)
win/installer/             the MSI's WiX source, its sign-in task and install actions
win/presets/               saved looks for vcamctl preset, cycle and snap
docs/research/             research notes (auto exposure)
plans/                     closed round plans, kept for the record
```

## Building and testing

GitHub Actions builds everything on `windows-latest`:

- `mftool.yml`: tests and builds `win/mftool`, `win/ovbench`, `win/vkprobe` and `win/vcam`, one artifact per tool.
- `engine.yml`: the engine's test binaries and the `replay` and `render` examples, so the laptop runs them without
  Rust or `glslc`.
- `release.yml`: the MSI (see [Installing](#installing)).
- `models.yml`: the models zip, built from pinned, checksum-checked sources.
 To build one locally, run `cargo build --release` in its folder;
this needs Rust with the MSVC toolchain on Windows (`win/vcam` pins its toolchain in `rust-toolchain.toml`).

The Python side is a uv project in `win/` (`pyproject.toml`, `uv.lock`, Python 3.12):

```powershell
uv sync --project win --locked
uv run --project win python win\fetch_models.py      # the four ONNX models, sha256-checked
uv run --project win python win\export_svdlut.py     # the SVDLUT backbone to ONNX
uv run --project win python win\prep_models.py       # 8-bit prepared copies the engine loads
uv run --project win python win\test_prep_models.py  # checks them against the sources
```

[win/README.md](win/README.md) has the full recipes for each tool, including every state change and its undo.

The engine crates are a Cargo workspace in `engine/` (for example `cargo test --release -p cv-npu` from `engine/`).
What each needs:

- `cv-gpu`, `cv-pre` and `cv-post` compile their shaders with `glslc` (from shaderc) at build time, and their tests
  need a Vulkan GPU.
- `cv-npu` loads the OpenVINO runtime at run time and reads the prepared models from the data folder.
- Most engine tests compare against golden fixtures rendered by `bench/golden.py`. The fixtures are made from webcam
  recordings, so they are never in the repository; tests skip or fail with a message when they are missing.
- The whole-pipeline replay check (`engine/crates/clearvideo/tools/e2e.py`) runs every golden take through
  `Pipeline::process` and compares the output with `bench/`'s metrics. On Windows the fixtures come from four raw NV12
  takes; win/README.md has the recipe. Tests find the fixtures through `cv_gpu::cache_dir()`.
- Still Linux-bound: the synthetic multi-face and gesture fixtures, and the tests that start bench's Python through
  `systemd-run`.

## Roadmap

Where the build stands against the design above.

- [x] All five nets compile and run on the Intel NPU through OpenVINO
- [x] Windows virtual camera that a test app can read
- [x] AMD backend and Linux capture, output and packaging layers removed (tests, the reactions atlas lookup and
      `bench/` are still Linux-bound)
- [x] Windows engine program: webcam in, GPU stages, nets, virtual camera out, live
- [x] Learned video denoiser on the NPU
- [x] Live settings, presets and side-by-side snapshots for tuning the look on the laptop
- [x] Default look chosen by eye on the laptop
- [ ] Whole-pipeline replay check against the Python reference, on Windows
- [ ] Added power brought down (measured; not yet low enough) and latency measured end to end
- [ ] Installer tested on the laptop, then signed
- [ ] Mirrored preview to match the Windows Camera app
- [ ] A tray app for on/off and presets
- [ ] Linux, rebuilt from scratch

## Upstream, Linux and AMD

deSpudder supports Windows only for now. The inherited Linux layer (V4L2 capture, v4l2loopback output, Arch and
systemd packaging, the GTK tray app, VA-API decode) has been removed, and Linux support will be rebuilt later from
scratch.
AMD support has been removed. If you want ClearVideo on Linux or an AMD Ryzen AI laptop today, use upstream
[ClearVideo](https://github.com/LLJY/clearvideo).

## Licence and credits

GPL-3.0-or-later; see [LICENSE](LICENSE). deSpudder is Copyright (C) 2026 Liam G. Connolly, a modified fork of ClearVideo, Copyright (C) 2026 Lucas Lee
Jing Yi. Third-party code and models (SVDLUT, YuNet, Longpipe, MediaPipe hand models, Noto Color Emoji, VCamSample and
others) are under their own licences, listed in [NOTICE](NOTICE). The colour net's published weights were trained on
the PPR10K dataset, which is licensed for non-commercial research only.
