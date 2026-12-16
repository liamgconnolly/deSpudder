# Round 2: a thin end-to-end path to apps on Windows, and what it costs in power (rev 7, APPROVED by Liam 2026-12-16 00:31 UTC)

> Closed: an approved round plan, kept for the record. It is not updated; paths and facts in it may be out of date.
> The R1 power figures quoted under "What R1 settled" were later declared invalid: the baselines were taken in Modern
> Standby (DECISIONS, 2026-12-16 01:58 UTC).

Planning lead, 2026-12-16. Status: DRAFT, reviews complete (rev 7 folds in the strongest model's second look: 3 fixes), to Liam.
Builds on R1 (rounds/R1-PLAN.md rev 11; leads/results/reports/2026-12-15_r1-*.md, 2026-12-16_r1-steps1-3.md).
Reviews: orchestrator/reviews/2026-12-16-R2-plan/ (1-5 cheaper model, 6 strongest: 8 must-fix and 6 optional, folded in).

## What R1 settled (numbers of record)
- Webcam on Windows: NV12 (Media Foundation) or YUY2 (DirectShow), no MJPEG; native NV12 at 1080p, 720p, 480p, 360p;
  29.5 fps (32/48 ms cadence); 23.8 fps dark at Windows defaults. Bare webcam streaming +0.96 W over idle (P0 6.96 W).
- NPU: five nets at FP16, 0.4-1.3 ms each; all five p99 5.5 ms per frame; FP16 matches fp32. Nets, camera closed:
  +1.62 W default pair, +5.13 W all five (upper-side). The frame path around them must add little.

## Problem
No frame reaches an app yet. The riskiest parts are Windows-only and untested:
1. A virtual camera apps list and open: a Media Foundation virtual camera (MFCreateVirtualCamera, Windows 11 22000+; this
   laptop runs pre-release build 26300, recorded) whose media source runs inside the Windows camera service (Frame
   Server, LocalService, session 0), so frames cross a process and session boundary.
2. Moving frames webcam -> engine -> media source with as few copies as possible, since every copy costs power.
3. Holding the webcam only while an app uses the virtual camera, and never leaving it on by mistake.

## Design fixed for this round (not knobs)
- Lifetime (superseded 2026-12-16: the camera is now registered once at install with System lifetime, because Edge
  running in the background never listed a camera that appeared after it started; see win/README.md): Session lifetime, CurrentUser access. The camera exists only while the engine holds the virtual camera object
  (it goes when the engine exits), so apps list it only while the engine runs: the shipped app starts at sign-in and
  idles, and P5 below is that standing cost. Stage 0 confirms this.
- Registration: the media source is a Rust COM DLL (windows crate, static C runtime) in C:\Program Files\deSpudder\
  (default ACL: Administrators write, everyone read; checked, and the services that load it listed). CLSID in HKLM.
  Expect one admin prompt per DLL revision and one for undo, and a camera service restart or sign-out to unload an old
  DLL.
- Start/stop: the engine creates a Start event and a Stop event itself (events need no privilege) under a random name
  and blocks on them: no timer or polling while idle. The media source signals Start when an app opens the camera and
  Stop when it closes; the engine opens the webcam on Start and closes it on Stop or by the liveness rule below.
- Frame transport: the camera-service side (which has the privilege to create Global\ objects) creates the shared
  section, the per-frame events and the shared textures; the engine opens them. The engine passes the user's SID, session id and a
  random name suffix to the media source as attributes on the virtual camera object. ACLs allow only that user and
  LocalService. Creator uses create-new and opener checks the owner (squatting is not a risk on this one-user laptop;
  required before any release). Ring of 3, newest frame wins, one event per frame; GPU arms flush and use a keyed mutex
  or fence before signalling.
- Liveness: the shared header holds a read counter; the engine closes the webcam after 2 s with no reads, so a dead
  camera service or consumer can never leave the LED on.
- Pacing: frames pushed on arrival with the webcam's own sample time (no fixed clock).
- Types: Stage A advertises NV12 1920x1080 30 fps only. Stage B adds 1280x720 and 640x360, served by opening the webcam
  at the native size the app asked for (R1: native modes exist), not by GPU scaling. Negotiated type logged.
- Alternative considered, not chosen: the media source opens the real webcam itself inside the camera service
  (AddDeviceSourceInfo), so Windows handles start/stop and the LED; with effects on, frames would cross to the engine and
  back anyway. Kept as the fallback if the P5 or liveness lines fail.

## Stage 0: probes before building the full path (early stop; about 1 hour on the laptop, most of the media-source work
## for Software)
1. Smart App Control state read first; it is never turned off as a fix (that cannot be undone without resetting Windows).
2. An unmodified MIT sample virtual camera (Microsoft's VirtualCamera sample or smourier/VCamSample, built on Actions):
   registers, lists and opens in a local getUserMedia page; lifetime (engine exit, sign-out, reboot). A failure here is
   Windows' answer, not a bug in new code.
3. Our minimal Rust media source with dummy frames: the Start/Stop events and the section handshake across sessions;
   the sample time it stamps arrives unchanged at the consumer; a shared NV12 D3D11
   texture opened inside the camera service and delivered as a GPU-backed sample.
4. Vulkan on Arc imports a D3D11 NV12 texture by NT handle (VK_KHR_external_memory_win32), reads and writes it; BGRA
   import probed as the fallback.
5. Undo script tested: remove the virtual camera, unregister, delete the DLL (handles a camera-service lock), with
   before/after registry, file, ACL and `Get-PnpDevice -Class Camera` listings.
Any of 2-4 fails -> stop and bring Liam the options (a Vulkan failure changes R3's direction: his call).

## Hypothesis (each with its pass line)
H1. Listed, opens and shows live video for 60 s in: the Windows Camera app; a local getUserMedia page in Edge; Teams and
    Zoom device-settings previews (no call joined). Pass = every MF consumer among them. OBS and any app that captures
    through DirectShow (possibly Zoom) are reported on their own line. Evidence: the media source's delivered-frame
    count over 60 s and the negotiated type, plus Liam confirming by eye. Only apps already installed are tested;
    installing Zoom or OBS needs Liam's yes and an undo line.
H2. Every webcam frame reaches the consumer: counted at the engine's capture callback vs at the consumer, lost <= 1 per
    minute over 5 min; consumer mean interval within 0.5 ms of the webcam's mean (sample times).
H3. Added latency: engine capture QPC to consumer arrival QPC for the same sample time, median <= 10 ms, p99 <= 33 ms;
    the consumer reading the webcam directly reported beside it.
H4. The frame that arrives is the frame captured: per arm, a 60 s hash comparison (engine capture vs consumer, joined by
    sample time), 0 mismatches (catches swapped chroma, 1080/1088 stride, stale or torn frames). Hashes only; no image.
H5. Added power (package: typeperf "\Energy Meter(RAPL_Package0_PKG)\Power", which excludes the camera module and the
    display), steady state, 3 interleaved 5-minute runs per point, first 10 s dropped, gated on the mean, Studio Effects
    off. Per session: P0 idle and P1' (headless consumer reads the webcam directly) in one interleaved block. Per arm:
    3 P4 (engine + virtual camera + the same consumer) and 3 P5 (engine running, no consumer) interleaved with P0. Stage
    B re-runs the CPU arm's P4 as an anchor. "Spread" = range of the 3 P0 run means.
    Lines: P4 - P1' <= max(0.5 W, 2 x spread) on the best arm; P5 - P0 <= max(0.1 W, 2 x spread), webcam closed.
    These are Best-performance figures; one Balanced block for the best arm (P0, P1', P4, P5, 2 runs each; powercfg
    undo as in N1) shows whether frequent wake-ups cost more there.
H6. CPU and leaks: engine CPU <= 2 % of one core on the best arm; engine, camera service host and consumer flat in memory
    and handles over one 30-minute P4 run on the best arm; no camera service restarts. Liveness: killing the consumer
    mid-stream closes the webcam within 2 s (engine log); what an app sees if the engine dies is recorded.

## Knob: K1 frame path, with every copy listed (the consumer reads either system memory or GPU textures via a D3D
## manager; both modes are run, and every P4 states which)
- CPU arm: webcam sample (system memory) -> copy into the shared section -> copy into the source's sample. 2 CPU copies.
  Consumer in system-memory mode.
- D3D11 arm: webcam sample (system memory) -> upload to a D3D11 texture -> GPU copy into the shared texture -> source
  delivers it GPU-backed. Consumer in D3D-manager mode: 1 upload + 1 GPU copy. In system-memory mode add the readback.
- Vulkan arm: as D3D11, plus the frame passes through Vulkan on Arc (import, one compute copy, export): 1 upload + 2 GPU
  copies (+ readback in system-memory mode). Its cost over D3D11 is the price of keeping upstream's Vulkan code.
Stage B (D3D11 and Vulkan arms, 720p and 360p types, one 720p P1'/P4 pair) runs if Stage A passes H2, H3, H4 and H1 for
the Camera app and Edge; a type-only H1 failure in A is "retest in B"; H1 re-run for every app in B.
Fixed: NV12 from Media Foundation; exposure priority off; AC; same scene and lights; other camera apps closed.

## Expected numbers
H2 0 lost; H3 median 3-12 ms; H4 0 mismatches; H5 P4 - P1': CPU arm +0.3-1 W; D3D11 arm in D3D-manager mode +0.2-0.6 W,
in system-memory mode possibly above the CPU arm (extra readback); Vulkan arm +0.1-0.3 W over D3D11; 720p lower than
1080p on every arm; P5 - P0 ~0 W; engine CPU 1-4 % (CPU arm), under 1 % (GPU arms). Balanced: added power somewhat higher.

## What would count against the hypothesis
Any MF consumer fails H1; lost frames; H3 over the lines; any hash mismatch; best arm over the H5 line; engine draws power
or holds the webcam with no app; the liveness test leaves the LED on.

## Next step for each outcome
- Vulkan arm within the H5 line -> R3 ports cv-pre/cv-post Vulkan shaders onto it, with bench/ parity and power per stage.
- Only the D3D11 arm within the line -> Planning brings Liam the choice: rewrite the stages for D3D11 compute, or accept
  the Vulkan arm's extra watts.
- Only the CPU arm works -> R3 on the CPU path; zero-copy revisited later.
- P5 or liveness fails -> try the alternative design (source opens the webcam inside the camera service).
- Every arm over the H5 line -> Planning brings Liam the numbers before more stages are added.
- If Stage B slips, the Vulkan arm can move to the start of R3.

## Image rule (Liam, 2026-12-15)
No webcam image leaves the laptop. While any preview is open: no screenshots, screen recording or computer-use viewing
of the screen; Liam opens the previews and confirms by eye; the LED is confirmed by Liam once. Logs, counts and hashes only.

## Device changes and undo
DLL in C:\Program Files\deSpudder\, CLSID in HKLM (admin prompt per revision), the virtual camera (exists only while the
engine runs), camera properties via mftool camprops save/restore, Studio Effects set off and restored, power mode for the
Balanced block (powercfg, restored in a finally step). Undo script tested in Stage 0 with before/after snapshots.

## Time budget (laptop)
Stage 0 about 1 hour (Liam for admin prompts). Stage A about 75 min unattended plus about 15 min of Liam for H1. Stage B
about 135 min plus the 720p pair (20 min), the Balanced block (40 min) and the 30-min leak run, plus about 15 min of Liam.
About 7 hours over three sessions (390 min listed, plus about 30 min for both consumer modes on the GPU arms). Software's share is mostly Stage 0 and the media source.

## Who does what
Software: Stage 0 probes (sample build, Rust media source, transport, Vulkan import, undo script); the engine skeleton
(MF capture, three arms), consumer modes, hashing and logging in mftool; all on GitHub Actions. Device testing: one test
request in stages 0, A, B. Results: report + two reviews per stage.

## For Liam to confirm with the round
Admin prompts (one per DLL revision, one for undo); preview-only app checks with whatever is installed (installing Zoom
or OBS only on his yes); Smart App Control never switched off; Balanced block included; power on AC (battery optional).

## Not in this round
Image processing (R3), nets in the engine (R4), tray app and installer (R5), Linux, any look tuning.
