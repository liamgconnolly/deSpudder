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


</div>

deSpudder makes a laptop's built-in webcam look cleaner and closer to real life in every video-call app, using the
Intel NPU and Arc GPU so the CPU stays nearly idle. It is a fork of [ClearVideo](https://github.com/LLJY/clearvideo)
for Intel Core Ultra X7/X9 (Panther Lake) laptops on Windows 11, tested only on the Framework Laptop 13 Pro.
Non-commercial personal research.

## What it does

It sits between the webcam and your apps and shows up as an ordinary camera. Nothing leaves the laptop.

- **Video denoise:** a learned denoiser (FastDVDnet) on the NPU removes the webcam's slow, blotchy grain.
- **Colour and tone:** a colour net (SVDLUT) keeps natural skin colour; dim scenes are lifted and highlights held.
- **Face lighting:** a face in shadow is gently lit (YuNet face finder). Lighting only, never retouching or smoothing.
- **Optional:** background blur or replace, and gesture reactions (off by default).

## Install

Download the MSI, the models zip and `SHA256SUMS` from the latest
[release](https://github.com/liamgconnolly/deSpudder/releases) and follow its notes. In short: install the MSI, unzip
the models into `%ProgramData%\deSpudder\models`, then sign out and back in. Pick the "deSpudder probe" camera in
your app.

The installer is unsigned for now, so SmartScreen warns before it runs ("More info", then "Run anyway").

## Use and tune

The defaults need no tuning. To change the look, edit `%APPDATA%\deSpudder\settings.txt` (`key = value` lines; changes
apply live) or use `vcamctl set`, `vcamctl preset` and `vcamctl snap`. Every setting is listed in
[win/README.md](win/README.md).

## How it works

```mermaid
flowchart LR
  cam[Webcam] --> pre[Arc GPU: clean]
  pre --> nets[Intel NPU: nets]
  pre --> post[Arc GPU: finish]
  nets --> post
  post --> vcam[Windows virtual camera]
```

Frames stay on the GPU from capture to output. The nets run on the NPU through OpenVINO, image work on the GPU
through Vulkan, and capture and the virtual camera use Media Foundation.

## Building

GitHub Actions builds everything on Windows (`mftool.yml`, `engine.yml`, `release.yml`, `models.yml`). The engine is
a Cargo workspace in `engine/`, the Windows tools are in `win/`, and `bench/` is the Python reference. See
[win/README.md](win/README.md) for the recipes.

## Licence and credits

GPL-3.0-or-later; see [LICENSE](LICENSE). Copyright (C) 2026 Liam G. Connolly, a modified fork of ClearVideo,
Copyright (C) 2026 Lucas Lee Jing Yi. Third-party code and models are under their own licences, listed in
[NOTICE](NOTICE). The colour net's weights were trained on PPR10K, licensed for non-commercial research only.
