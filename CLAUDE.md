# deSpudder

A fork of [ClearVideo](https://github.com/LLJY/clearvideo) (GPL-3.0) that targets one machine: the Framework Laptop 13
Pro with an Intel Core Ultra X7/X9 (Panther Lake). Neural nets run on the Intel NPU, image processing on the Arc iGPU.
**Windows first, Linux second.** Upstream is Linux + AMD Ryzen AI only; its AMD NPU backend is removed, and the only
net backend is the Intel NPU via OpenVINO. Most other hardware-facing code must be replaced too.

## Where things are (inherited from upstream)

```text
engine/crates/clearvideo   main binary: config, pipeline, stats
engine/crates/cv-camera    webcam capture (V4L2, Linux)            -> needs a Windows (Media Foundation) path
engine/crates/cv-gpu       Vulkan + VA-API decode/convert (RADV)    -> Vulkan should carry to Arc; VA-API is Linux only
engine/crates/cv-pre       GPU pre-processing: deblock, denoise, optical flow
engine/crates/cv-post      GPU finishing: colour LUTs, face lighting, sharpen, background, reactions
engine/crates/cv-npu       the nets: being rewritten on OpenVINO (Intel NPU); still calls the removed AMD shim
engine/crates/cv-output    v4l2loopback output (Linux)              -> needs a Windows camera output
engine/setup/              Arch packaging, systemd unit, loopback installer (Linux)
bench/                     Python prototype of the whole pipeline: the reference the engine must match stage by stage
                           (float; nets run fp32 on the CPU), net_ref.py (net inputs, SVDLUT heads), export_heads.py
win/                       Windows tools: OpenVINO bench (ovbench, ov_h1h2/ov_h3), camera (mftool), Vulkan probe
                           (vkprobe), virtual camera (vcam)
tray/                      GTK tray app (Linux)
```

## Ethos: what gets triple-checked

- **Real hardware only.** Every claim about speed, latency, power or image quality comes from a run on Liam's laptop
  with the real webcam, never from a simulation or guess. Only the Device testing lead runs things there.
- **Match the reference.** A ported stage must match `bench/` (or the upstream engine) stage by stage before anything
  is tuned. Say how close (PSNR or max abs diff) and on which clip.
- **Anything that touches the device:** drivers, system settings, camera controls, installed packages. State how to
  undo it before running it.
- **Low power first (Liam, 2026-12-15).** Minimal added power draw is a top success criterion. Where power and raw
  speed conflict, choose the lower-power design: the NPU's sub-ms latencies leave room to trade.
- **Licensing:** keep GPL-3.0, upstream copyright and NOTICE; credit third-party models.

## Top-line reporting order

Every result leads with, in this order: frame rate (fps), added package power (W over the bare-webcam baseline, if
measured), webcam-to-app latency (median ms), processing time per frame (median ms), CPU (% of one core), then image quality against the reference (face
brightness in a dark room, frame-to-frame noise), each beside the bare webcam and the previous build.

## Hard rules

- Implementation goes on its own branch; only a reviewed merge reaches main. Big changes (a new backend, a new
  platform layer, a change to what is measured or how) are merged only by Liam after reading them.
- Commits are authored by `Liam G. Connolly <68346297+liamgconnolly@users.noreply.github.com>`.
- Never commit recordings or captures that show a face, credentials, or personal data.
- Read `LESSONS.md` before any new on-device run, and add a line when a run is wasted or an assumption proves wrong.
- Sub-agents never commit, push or merge.
