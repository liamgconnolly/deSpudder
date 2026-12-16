<div align="center">

<img src="docs/logo.svg" width="160" alt="deSpudder logo: a floating white glove pulling a pixel-art potato out of a webcam">

# deSpudder

**Taking the potato out of your webcam.**

A webcam clean-up pipeline for the Framework Laptop 13 Pro, running on its Intel NPU and Arc GPU.

[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue)](LICENSE)
![Platform: Windows 11](https://img.shields.io/badge/platform-Windows%2011-0078d4)
![Hardware: Framework 13 Pro, Core Ultra X7/X9](https://img.shields.io/badge/hardware-Framework%2013%20Pro%20%C2%B7%20Core%20Ultra%20X7%2FX9-555)
![Status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange)
[![Windows tools build](https://github.com/liamgconnolly/deSpudder/actions/workflows/mftool.yml/badge.svg)](https://github.com/liamgconnolly/deSpudder/actions/workflows/mftool.yml)

[Why the name](#why-the-name) · [Status](#status) · [What it does](#what-it-does) · [How it is meant to work](#how-it-is-meant-to-work) ·
[Principles](#principles) · [Layout](#repository-layout) · [Building](#building-and-testing) · [Roadmap](#roadmap) ·
[Licence](#licence-and-credits)

</div>

deSpudder is a webcam clean-up pipeline for one machine: the **Framework Laptop 13 Pro with an Intel Core Ultra X7/X9
(Panther Lake), on Windows**. It is a fork of [ClearVideo](https://github.com/LLJY/clearvideo), which targets AMD
laptops on Linux.

The aim is to make everything the webcam shoots look better and closer to real life: the whole scene, in normal light.
The design: five neural nets run on the Intel NPU through OpenVINO, the image processing runs on the Arc iGPU through
Vulkan, and the result appears in video-call apps as a Windows virtual camera. The pieces exist; they are not joined yet.

It is work in progress and non-commercial personal research.

## Why the name

A "potato camera" is a camera so bad its pictures look like they were taken with a potato. Laptop webcams have a
reputation. deSpudder takes the spud out.

## Status

There is no installer and no end-user app. Nothing here is ready for everyday use.

What exists today:

- **Windows tools** in `win/`: `mftool` (webcam formats, frame timing, camera properties, raw NV12 recordings),
  `ovbench` (times the nets through the Rust `openvino` crate), `vkprobe` (checks that Vulkan can write the shared
  D3D11 texture the virtual camera reads), `vcam` (the virtual camera: a media source DLL and a test driver), and
  Python helpers (model download and export, prepared 8-bit models, agreement checks, webcam statistics).
- **GPU stage crates** in `engine/crates`: `cv-gpu` (Vulkan device and helpers), `cv-pre` (clean-up) and `cv-post`
  (finishing).
- **`cv-npu`**: the five nets on OpenVINO, with their output decoders and the CPU half of the colour net.
- **`bench/`**: the Python prototype of the whole pipeline. It is the reference the engine must match stage by stage.

On the laptop so far, all five nets have compiled and run on the NPU, and `vcam` has delivered synthetic test frames to
a test app reading the virtual camera. No webcam frame has gone through the pipeline to an app yet.

Not built yet: a Windows engine program that joins capture, the GPU stages, the nets and the virtual camera; settings;
an installer.

## What it does

These are the stages the pipeline is built from. Each exists as code; none is joined into a running app yet.

| Stage | Runs on | What it is for |
|---|---|---|
| Deblock and denoise | Arc GPU | removes compression blocks and grain, guided by optical flow to limit ghosting on movement |
| Colour and tone | NPU + GPU | a colour net (SVDLUT) predicts colour tables for each frame; the GPU applies them |
| Face lighting | NPU + GPU | finds faces (YuNet) and lifts a face that is in shadow; lighting only, never retouching |
| Sharpen | Arc GPU | restores detail after the clean-up |
| Background blur or replace | NPU + GPU | person matting (Longpipe); off unless asked for |
| Gesture reactions | NPU + GPU | hand landmarks (MediaPipe) trigger overlays; off unless asked for |
| Virtual camera | Windows | publishes the result to video-call apps through Media Foundation |

## How it is meant to work

This is the design the pieces are built for. No program runs the whole path yet.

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
2. **Clean (GPU):** deblocking and denoising guided by optical flow, to limit ghosting on movement.
3. **Nets (NPU):** YuNet finds faces; SVDLUT, a colour and tone net, predicts colour tables from a thumbnail;
   Longpipe separates the person from the background; the MediaPipe palm detector and hand landmarks read gestures.
4. **Finish (GPU):** colour tables, face lighting, sharpening, background blur or replacement, and reactions.
5. **Output:** the frame goes into a shared D3D11 texture ring that the virtual camera's media source reads.

## Principles

- **Real hardware only.** Every claim about speed, power, latency or image quality comes from a run on the target
  laptop with its real webcam. This page quotes no numbers.
- **Low power first.** Minimal added power draw is a top goal. Where power and raw speed conflict, the lower-power
  design wins.
- **Natural fidelity.** The goal is a faithful, natural picture of the whole scene. Fixing lighting is in scope;
  brightening a face in a dark room is a secondary aim.
- **No beauty filters.** No skin smoothing, beauty filters or face retouching, ever.
- **Webcam privacy.** Frames stay on the laptop. No webcam image or recording is ever committed to this repository;
  recordings live in a private data folder outside it.

## Repository layout

```text
engine/crates/cv-gpu       Vulkan device, buffers, commands, colour conversion
engine/crates/cv-pre       GPU clean-up: deblock, denoise, optical flow, net inputs
engine/crates/cv-post      GPU finishing: colour tables, face lighting, sharpen, background, reactions
engine/crates/cv-npu       the five nets on OpenVINO (Intel NPU), their decoders, the CPU half of SVDLUT
engine/crates/clearvideo   pipeline orchestration (pipeline, face tracking, look, stats)
engine/setup/emoji_atlas.py  builds the reactions atlas from Noto Color Emoji (needs fontconfig: Linux only today)
bench/                     Python prototype of the whole pipeline: the reference
win/                       Windows tools (mftool, ovbench, vkprobe, vcam) and Python helpers (uv project)
plans/                     closed round plans, kept for the record
```

## Building and testing

The Windows tools are built on GitHub Actions by `.github/workflows/mftool.yml`, which runs `cargo test --release
--locked` and `cargo build --release --locked` for `win/mftool`, `win/ovbench`, `win/vkprobe` and `win/vcam` on
`windows-latest` and uploads one artifact per tool. To build one locally, run `cargo build --release` in its folder;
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
- There is currently no whole-pipeline replay check against `bench/`: the stage tests remain, and a Windows replay
  check is still to be built.
- `bench/` and the golden fixture tools were written for Linux (they read `HOME` and `~/.cache`) and have not been
  moved to Windows yet.

## Roadmap

- [x] All five nets compile and run on the Intel NPU through OpenVINO
- [x] Windows virtual camera that a test app can read
- [x] AMD backend and Linux capture, output and packaging layers removed (tests, the reactions atlas lookup and
      `bench/` are still Linux-bound)
- [ ] Windows engine program: webcam in, GPU stages, nets, virtual camera out
- [ ] Whole-pipeline replay check against the Python reference, on Windows
- [ ] Measured frame rate, added power, latency and image quality on the laptop
- [ ] Settings and an installer
- [ ] Linux, rebuilt from scratch

## Upstream, Linux and AMD

deSpudder supports Windows only for now. The inherited Linux layer (V4L2 capture, v4l2loopback output, Arch and
systemd packaging, the GTK tray app, VA-API decode) has been removed, and Linux support will be rebuilt later from
scratch.
AMD support has been removed. If you want ClearVideo on Linux or an AMD Ryzen AI laptop today, use upstream
[ClearVideo](https://github.com/LLJY/clearvideo).

## Licence and credits

GPL-3.0-or-later; see [LICENSE](LICENSE). deSpudder is a modified fork of ClearVideo, Copyright (C) 2026 Lucas Lee
Jing Yi. Third-party code and models (SVDLUT, YuNet, Longpipe, MediaPipe hand models, Noto Color Emoji, VCamSample and
others) are under their own licences, listed in [NOTICE](NOTICE). The colour net's published weights were trained on
the PPR10K dataset, which is licensed for non-commercial research only.
