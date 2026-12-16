# deSpudder

A fork of [ClearVideo](https://github.com/LLJY/clearvideo) (GPL-3.0) that targets one machine: the Framework Laptop 13
Pro with an Intel Core Ultra X7/X9 (Panther Lake). The five nets run on the Intel NPU through OpenVINO, image processing
on the Arc iGPU through Vulkan; capture and the virtual camera use Media Foundation. **Windows only for now; Linux is
rebuilt later.** AMD support and upstream's Linux layer are removed. Non-commercial personal research.

## Where things are

```text
engine/crates/clearvideo   pipeline orchestration: pipeline, face tracking, look, stats
engine/crates/cv-gpu       Vulkan device, buffers, commands, colour conversion
engine/crates/cv-pre       GPU pre-processing: deblock, denoise, optical flow, net inputs
engine/crates/cv-post      GPU finishing: colour LUTs, face lighting, sharpen, background, reactions
engine/crates/cv-npu       the five nets on OpenVINO (Intel NPU): Nets::open, Nets::run, float decoders, SVDLUT heads
engine/setup/emoji_atlas.py  builds the reactions atlas from Noto Color Emoji
bench/                     Python prototype of the whole pipeline: the reference the engine must match stage by stage
                           (float; nets run fp32 on the CPU), net_ref.py (net inputs, SVDLUT heads), export_heads.py
win/                       Windows tools: camera (mftool), OpenVINO bench (ovbench, ov_h1h2, ov_h3), Vulkan probe
                           (vkprobe), virtual camera (vcam); models (fetch_models, export_svdlut, prep_models);
                           Python via uv only (pyproject.toml, uv.lock)
plans/                     closed round plans (R1, R2), kept for the record
```

Inherited Linux code, being removed:

```text
engine/crates/cv-camera    V4L2 webcam capture
engine/crates/cv-output    v4l2loopback output
engine/crates/clearvideo   its Linux front end (main.rs, run.rs and their helpers)
engine/crates/cv-gpu       its VA-API MJPEG decode (decoder.rs, va.rs)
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
- **Natural fidelity (Liam, 2026-12-16).** Make everything the camera shoots look better and closer to real life: the
  whole scene in normal light, not a flattering face in bad light. Lighting fixes are fine.
- **No skin smoothing, beauty filters or face retouching, ever (Liam, 2026-12-16).**
- **No webcam image in the repo.** Recordings and frames stay in the private data folder outside the tree.
- **Licensing:** keep GPL-3.0, upstream copyright and NOTICE; credit third-party models.

## Top-line reporting order

Every result leads with, in this order: frame rate (fps), added package power (W over the bare-webcam baseline, if
measured), webcam-to-app latency (median ms), processing time per frame (median ms), CPU (% of one core), then image
quality against the reference (natural fidelity of the whole scene in normal light, frame-to-frame noise; dark-room
face brightness secondary), each beside the bare webcam and the previous build.

## Hard rules

- Implementation goes on its own branch; only a reviewed merge reaches main. Big changes (a new backend, a new
  platform layer, a change to what is measured or how) are merged only by Liam after reading them.
- Commits are authored by `Liam G. Connolly <68346297+liamgconnolly@users.noreply.github.com>`.
- Never commit recordings or captures that show a face, credentials, or personal data.
- Read `LESSONS.md` before any new on-device run, and add a line when a run is wasted or an assumption proves wrong.
- Sub-agents never commit, push or merge.
