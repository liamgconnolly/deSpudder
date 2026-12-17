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
your app. To upgrade, run the new MSI over the old one.

The installer is unsigned for now, so SmartScreen warns before it runs ("More info", then "Run anyway").

## Use and tune

Open **deSpudder** from the Start menu to see the picture and change the look: light, colour, denoise and face
controls, presets, a Raw switch and side-by-side snapshots. The defaults need no tuning. Settings live in
`%APPDATA%\deSpudder\settings.txt` and apply live; `vcamctl set`, `preset` and `snap` do the same from a terminal.
Every setting is listed in [win/README.md](win/README.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img src="docs/how-it-works-light.svg" width="880" alt="Webcam to GPU clean-up, small copies to the NPU nets, GPU finishing, then the virtual camera that your apps read">
</picture>

Each webcam frame is copied to the GPU once and stays there until the virtual camera hands it to your app. Image
work runs on the Arc GPU through Vulkan; the nets get small copies and run on the NPU through OpenVINO. Capture and the
virtual camera use Media Foundation.

## Building

GitHub Actions builds everything on Windows (`mftool.yml`, `engine.yml`, `release.yml`, `models.yml`). The engine is
a Cargo workspace in `engine/`, the Windows tools are in `win/`, and `bench/` is the Python reference. See
[win/README.md](win/README.md) for the recipes.

## Licence and credits

GPL-3.0-or-later; see [LICENSE](LICENSE). Copyright (C) 2026 Liam G. Connolly, a modified fork of ClearVideo,
Copyright (C) 2026 Lucas Lee Jing Yi. Third-party code and models are under their own licences, listed in
[NOTICE](NOTICE). The colour net's weights were trained on PPR10K, licensed for non-commercial research only.
