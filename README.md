# deSpudder

A fork of [ClearVideo](https://github.com/LLJY/clearvideo) for one machine: the **Framework Laptop 13 Pro with an Intel
Core Ultra X7/X9 (Panther Lake)**, Windows first, Linux second. It is work in progress: upstream ran on AMD laptops under
Linux only, its AMD NPU backend has been removed, and the neural networks are being moved to the Intel NPU through
OpenVINO, with the image processing on the Arc iGPU (Vulkan).

ClearVideo lights your face, removes noise and JPEG blockiness, corrects colour, and can blur or replace your
background. It shows up as a camera called **ClearVideo** in Zoom, Google Meet, Teams, Discord, OBS, Firefox and
Chrome. The rest of this page describes upstream's features, which deSpudder keeps.

| Webcam only | ClearVideo on |
|:---:|:---:|
| [![Face in shadow against a bright wall](screenshots/chain_off.jpg)](screenshots/chain_off.jpg) | [![ClearVideo brightens the face and tones down the wall](screenshots/chain_on.jpg)](screenshots/chain_on.jpg) |

The neural networks run on the NPU and the image processing on the iGPU. Everything stays on your machine.

- **Face lighting:** brightens each face (up to four) and keeps bright walls and windows in check.
- **Noise reduction:** removes dark-room grain without leaving ghost trails when you move.
- **Colour:** a portrait-retouching model (SVDLUT) adjusts tone and colour every frame.
- **Background:** blur your room, or replace it with a picture.
- **[macOS-style reactions](#macos-style-reactions):** trigger animated effects with hand gestures.
- **Tray app:** change all of it live.
- **Off when unused:** the webcam (and its LED) is on only while an app is using ClearVideo.

## Requirements and install

- A Framework Laptop 13 Pro with an Intel Core Ultra X7/X9 (Panther Lake): Intel NPU (OpenVINO) and Arc iGPU (Vulkan).
- A webcam that streams 1080p30. ClearVideo is tuned for the Framework Laptop Webcam Module (2nd Gen).

There is no release yet. The Windows tools are in `win/` (see [win/README.md](win/README.md)). On Linux,
`engine/setup/install.sh` builds and installs the Arch package from a checkout; the engine runs once its nets are on
OpenVINO.

## Using it

The tray icon shows whether ClearVideo is streaming, idle, stopped or failed, turns it on and off, and changes the look
while you are on a call:

| Menu | Choices (default in bold) |
|---|---|
| Room brightness | Much darker · Darker · **Default** · Brighter · No darkening |
| Face brightness | Dimmer · Slightly dimmer · **Default** · Brighter · Much brighter |
| Colour | Camera colour · Subtle · **Default** · Rich · Vivid |
| Warmth | Much cooler · Cooler · **Default** · Warmer · Much warmer |
| Sharpness | Off · Soft · **Default** · Crisp · Maximum |
| Noise reduction | Minimum · Less · **Default** · More · Maximum: more is cleaner but softer |

### Background

<p align="center">
  <a href="screenshots/bg_blur.jpg"><img src="screenshots/bg_blur.jpg" width="640" alt="Background blur keeps the person in focus and softens the room behind them"></a>
</p>

| Menu | Choices (default in bold) |
|---|---|
| Mode | **Off** · Blur · Image |
| Blur strength | Lightest · Light · **Default** · Strong · Strongest |
| Edge | Tighter · Tight · **Default** · Soft · Softer: how sharply you are cut out |
| Quality | **Full (30 fps)** · Light (15 fps, less power, follows fast movement less closely) |
| Timing | **Low latency** · Exact (follows you more precisely, about 10 ms more latency) |
| Choose image… | any picture; the five most recent ones are listed below it |

- A person segmentation network on the NPU finds you in every frame. Until it has found you, the whole frame is
  treated as background, so your room is never shown by accident.
- Pictures can be JPEG, PNG, WebP, AVIF, HEIC (iPhone photos), GIF, BMP, TIFF, JPEG XL or SVG. They are scaled and
  cropped to fill the frame. HDR pictures are not supported. If a picture can't be loaded, ClearVideo blurs instead.
- If Background is greyed out, the menu says why (see [Troubleshooting](#troubleshooting)).

### macOS-style reactions

Turn **Reactions → On** in the tray to add animated effects to your video. Reactions are **Off** by default.

| Thumbs up | Two thumbs up | Two thumbs down |
|:---:|:---:|:---:|
| [![Thumbs-up bubble](screenshots/reaction.jpg)](screenshots/reaction.jpg) | [![Fireworks above the speaker](screenshots/reaction_fireworks.jpg)](screenshots/reaction_fireworks.jpg) | [![Storm cloud and falling rain](screenshots/reaction_thunderstorms.jpg)](screenshots/reaction_thunderstorms.jpg) |

Hold a gesture for about half a second. Fingers can bend slightly and thumbs can tilt up to 45°.
A hand is ignored when its palm centre is inside a face box; two-hand gestures work on either side of your face.

| Gesture | Effect |
|---|---|
| Thumbs up, one hand | 👍 bubble rising from the hand |
| Thumbs down, one hand | 👎 bubble |
| Thumbs up, both hands | Fireworks |
| Thumbs down, both hands | Storm cloud and rain |
| Peace, one hand | Balloons |
| Peace, both hands | Confetti |
| Heart (curve both hands, index tips together above the thumbs) | Floating hearts |
| Rock on (index and pinky extended on both hands) | Laser beams |

**Detection rate** offers **5 Hz (less power)**, **10 Hz** (default) and **15 Hz (most responsive)**.
If Reactions is greyed out, its menu says why; Off is always available.

## Settings files

The tray saves your choices to `~/.config/clearvideo/look.toml`. After editing it by hand, run
`systemctl --user reload clearvideo`.

```toml
room = 0          # each of these six is a step from -2 to 2; 0 is the default
face = 0
color = 0
warmth = 0
sharpness = 0
denoise = 0       # noise reduction
background = "off"                 # "off", "blur" or "image"
blur = 0                           # -2 (lightest) to 2 (strongest)
edge = 0                           # -2 (tighter) to 2 (softer)
background_image = ""              # a picture converted by the tray (a .cvbg file)
segmentation = "full"              # "full" (30 fps) or "light" (15 fps)
segmentation_timing = "previous"   # "previous" (low latency) or "current" (exact)
reactions = "off"                  # "off" or "on"
reactions_rate = 10                # 5, 10 or 15 Hz
```

To convert a picture without the tray, run `python3 /usr/lib/clearvideo/cvbg.py PICTURE`.

Device settings go in `~/.config/clearvideo/config.toml` (all optional):

```toml
camera = "/dev/video0"          # your webcam
loopback_label = "ClearVideo"   # the virtual camera to publish on
enhance = true                  # false: pass the camera through unchanged
face_roi = true                 # point the webcam's auto-exposure at your face
```

## How it works

```mermaid
flowchart LR
  cam[Webcam, 1080p30 MJPEG] --> dec[GPU video engine: decode]
  dec --> pre[GPU: deblock, denoise]
  dec -->|faces, every 2nd frame| yunet[NPU: YuNet face detection]
  pre -->|thumbnail| resnet[NPU: ResNet-18 colour model]
  pre -->|512x320| seg[NPU: person segmentation]
  resnet --> post[GPU: colour, face lighting, sharpening, background]
  yunet --> post
  seg --> post
  yunet -->|exposure on your face| cam
  post --> out[Virtual camera 'ClearVideo']
```

1. **Capture:** the webcam's own sharpening is turned off and its auto-exposure is pointed at your face.
2. **Decode:** the GPU's video engine decodes each frame straight into GPU memory, with no copy.
3. **Clean (GPU):** removes the JPEG block grid, then averages each frame with the previous one wherever optical flow
   says they match. Moving areas get less of this, so movement doesn't leave ghosts. All thresholds follow the noise
   measured from the camera, so the same settings work in a bright room and a dark one.
4. **Analyse (NPU):** [SVDLUT](https://github.com/WontaeaeKim/SVDLUT) predicts colour lookup tables from a thumbnail,
   YuNet finds the faces, and [Longpipe](https://github.com/sb2702/longpipe) finds you for the background. They run
   with OpenVINO on the Intel NPU.
5. **Finish (GPU):** applies the colour tables, holds back highlights, brightens the faces, deepens the blacks,
   sharpens, and blurs or replaces the background.
6. **Output:** writes the frame to the virtual camera, `/dev/video42`.

When no app is using the ClearVideo camera, the webcam is closed, the NPU sleeps and the engine uses no CPU.

## Performance

Upstream's measurements were made on AMD hardware and do not apply here. deSpudder's numbers come only from runs on the
target laptop with its webcam, reported in this order: frame rate, added package power over the bare webcam,
webcam-to-app latency, processing time per frame, CPU, then image quality against the reference.

## Troubleshooting

Logs: `journalctl --user -u clearvideo`.

- **No "ClearVideo" camera in any app:** run `sudo clearvideo-setup-camera`, and check that the service is running
  (`systemctl --user status clearvideo`). The camera only appears while it runs.
- **"ClearVideo" missing in OBS's PipeWire source or in browser camera lists, but listed by `v4l2-ctl --list-devices`:**
  run `sudo clearvideo-setup-camera` again and log out and back in. To fix it for the current session only, run
  `systemctl --user restart wireplumber`.
- **Background greyed out:**
  - "engine not running": turn on *ClearVideo Enabled* in the tray.
  - "needs a newer ClearVideo engine": update the package.
- **"GPU queue priority default" in the log:** reinstall the package, or run
  `sudo setcap cap_sys_nice+ep /usr/bin/clearvideo`. ClearVideo still works; frame times just vary more while other
  apps use the GPU.
- **The webcam LED stays on:** an app still has the ClearVideo camera open.

## Development

```text
engine/   Rust engine: camera, Vulkan shaders, net host code, virtual camera output
bench/    Python prototype of the whole pipeline (the reference), model ports, test fixture tools
win/      Windows tools: OpenVINO benchmarks, camera tools, Vulkan probe, virtual camera
tray/     GTK tray app and its picture converter
```

`bench/chains.py` and `bench/background.py` are the reference: the engine must match them stage by stage. The networks'
reference is their published float model run in fp32 on the CPU (onnxruntime or OpenVINO). The test recordings are not
published because they show a face. Record your own with `bench/capture.py` and render the test fixtures with
`bench/golden.py`.

```sh
bench/setup.sh                          # Python environment and model weights (Linux)
sudo engine/setup/loopback/install.sh   # the virtual camera, once (Linux)
engine/setup/install.sh                 # builds and installs the package from your working tree (Linux)
```

```sh
python3 -m pytest tray/                          # tray, no hardware needed
cd engine && cargo test --release -p cv-post     # needs the GPU and the test fixtures
```

## License

GPL-3.0-or-later; see [LICENSE](LICENSE). SVDLUT, Image-Adaptive-3DLUT, LPTN, MobileIE, YuNet, Longpipe, MediaPipe and
Noto Color Emoji are under their own licenses, listed in [NOTICE](NOTICE).
