//! The per-frame image path: decoded camera frame in, final working image out.
//!
//! frame → `PreChain::submit` (one GPU submission: the pre-chain and every net input of the frame) → the nets due on
//! the frame in one `Nets::run` (one NPU wait): the backbone on the 224² input → `Svdlut` (heads, EMA 0.8, tables);
//! YuNet on the 640×360 luma (every 2nd frame, 15 Hz: up to four faces, tracked in slots that hold their box between
//! detections and through misses, one of them the AE primary); person segmentation while `background` is blur or
//! image (every frame at the full rate, the detection frames at the light rate); palm and hand landmarks on the frames
//! the hands tracker samples → `PostChain::submit` (one GPU submission) with the tables, the faces in use and the
//! pre-chain's sigma and scene p95. One frame at a time on the calling thread; every buffer is created in `new`.
//!
//! The mask: with `segmentation_timing = "previous"` a frame's alpha is uploaded first thing in the next frame's
//! pre-chain submission, so the mask is one frame late; with "current" it is copied into the mask image in a small
//! submission of its own before the post-chain, so the mask is the frame's own. The post-chain's hand-off
//! (`cv_post::Background`) carries the latest valid mask, or none (the start, an outage: the whole frame is background).

mod hands;

use crate::face::{FaceTracker, SlotState};
use crate::look::{BackgroundMode, Look, Reactions, Segmentation, SegmentationTiming, load_cvbg};
use crate::state::BackgroundState;
use anyhow::{Context, Result, anyhow};
use cv_gpu::{Buffer, ExtNv12, Fmt, Gpu, Image, Mem, Nv12In, Nv12Out, PackOut, Timestamps};
use cv_npu::{FACE_LUMA_LEN, Faces, Inputs, Nets, Outputs, SEG_ALPHA_BYTES, SEG_IN_ROW, Svdlut};
use cv_post::{
    Background, FACE_SLOTS, Fill, LookParams, MASK_H, MASK_W, Mask, PostChain, PostParams, PostState, PostTimings,
};
use cv_pre::{HandCrop, HandInput, HandWork, PreChain, RGB224_BYTES, SEG_INPUT_BYTES, SegWork};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The camera frame size (1080p).
pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
/// EMA of the six SVDLUT parameter tensors (`Enhancer._smooth`).
pub const SVDLUT_EMA: f32 = 0.8;
/// After an NPU error the nets are compiled afresh after this long, doubling up to `NPU_RETRY_MAX` until a run on
/// them works again (an open alone does not end the outage).
const NPU_RETRY_FIRST: Duration = Duration::from_secs(1);
const NPU_RETRY_MAX: Duration = Duration::from_secs(30);
/// shortcut: the nets' OpenVINO device is fixed, a config key once a second device is wanted.
const NPU_DEVICE: &str = "NPU";
const NPU_FIX: &str = "prepare the nets with win/prep_models.py and bench/export_heads.py into that directory \
                       (DESPUDDER_DATA), or open the pipeline with enhance = false for the bypass";
/// The `background` status in the bypass.
const BYPASS: &str = "the engine runs without enhancement (enhance = false)";

// The network's input pass, the net and the mask images agree on the mask's size.
const _: () = assert!(
    MASK_W as usize == cv_npu::SEG_W
        && MASK_H as usize == cv_npu::SEG_H
        && SEG_INPUT_BYTES == SEG_IN_ROW * cv_npu::SEG_H
        && SEG_ALPHA_BYTES == (MASK_W * MASK_H) as usize
);

/// Costs of the last frame. `pre`, `post` are None in the bypass. The nets run together in one wait: each NPU time is
/// that wait's wall ms (the same value for every net of the frame), None when the net did not run (bypass, not its
/// turn, or the NPU is down).
pub struct Timings<'a> {
    pub pre: Option<&'a [Option<Timestamps>; 2]>,
    pub post: Option<PostTimings>,
    pub backbone_ms: Option<f32>,
    pub face_ms: Option<f32>,
    /// This frame ran segmentation.
    pub seg_ms: Option<f32>,
}

/// One tracked face after the last frame (`Scalars::faces`).
#[derive(Clone, Copy, Debug)]
pub struct FaceInfo {
    /// The track's id: 1, 2, ... in order of birth, never reused.
    pub id: u32,
    /// The filtered box the post-chain used.
    pub rect: [u32; 4],
    pub state: SlotState,
    /// 1 while found or held, then falling to 0 as the face fades out.
    pub ramp: f64,
    /// FaceTone's face-core median (linear luma) of this face; None while it fades out.
    pub median: Option<f32>,
    /// This face's EMA'd log gain (before the ramp); None before its first measurement.
    pub log_gain: Option<f32>,
}

/// The background of the last frame (`Scalars::background`, None while it is off).
#[derive(Clone, Copy, Debug)]
pub struct BackgroundScalars {
    /// What replaced the background: `Blur`, or `Image` once its picture is in (blur while it loads, is missing or
    /// is invalid).
    pub fill: BackgroundMode,
    pub blur: i8,
    /// The person's edge step of the look.
    pub edge: i8,
    pub segmentation: Segmentation,
    pub timing: SegmentationTiming,
    /// The mask the frame was given: its source frame and age; None = no mask, the whole frame was background.
    pub mask: Option<(u64, u64)>,
    /// The post-chain composited the frame over the background with a mask state (false: the whole frame was
    /// background: no mask yet, or the newest one older than `cv_post::HOLD_NS`).
    pub matte: bool,
}

/// Hand sampling, observations and the event emitted on this source frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandsScalars {
    pub sampled: bool,
    pub plan: Option<crate::hands::SamplePlan>,
    pub observed_frame: Option<u64>,
    pub observed_plan: Option<crate::hands::SamplePlan>,
    pub search: bool,
    pub tracks: [Option<crate::hands::Track>; 2],
    pub faces: Faces,
    pub presence: [Option<f64>; 2],
    pub gesture: [Option<crate::hands::Gesture>; 2],
    pub event: Option<crate::hands::Reaction>,
    pub palm_ms: Option<f32>,
    pub landmark_ms: [Option<f32>; 2],
    pub active: usize,
}

/// The scalar state after the last frame (enhance only).
#[derive(Clone, Copy, Debug)]
pub struct Scalars {
    /// The pre-chain's published sigma_med (the post-chain's sharpen input).
    pub sigma: f32,
    /// The scene's brightness this frame: np.percentile(y[::8, ::8], 95) of the pre-chain's deblocked sRGB luma.
    pub scene_p95: f32,
    /// The face lift's fade for it (1 in a lit scene, 0 in a near-black one) and the largest face gain that leaves
    /// (the look's `face_max_gain` at fade 1, no lift at 0).
    pub face_fade: f64,
    pub face_max_gain: f64,
    /// The light fixes' weight for it (`cv_post::light_weight`; 1 without `set_light_auto`).
    pub light: f64,
    /// sigma_med and threshold of this frame's deblock.
    pub deblock_sigma: f32,
    pub deblock_t: f32,
    /// The calibration after this frame: noise sigma and rejection scale per luma band.
    pub nlf: [f32; 8],
    pub rej: [f32; 8],
    /// The AE primary's face box the post-chain used.
    pub face: Option<[u32; 4]>,
    /// Every tracked face by slot: id, box, state, gain ramp, face-core median and EMA'd log gain.
    pub faces: [Option<FaceInfo>; FACE_SLOTS],
    /// The AE primary's slot, and whether it changed to another face on this frame.
    pub primary: Option<usize>,
    pub primary_switch: bool,
    /// This frame's face detection: None = not run (not its turn, or the NPU is down), Some(None) = the primary was
    /// not matched (no face scored >= 0.6, or only others), Some(Some(score)) = the score of its detection.
    pub detection: Option<Option<f32>>,
    /// FaceTone's face-core median (linear luma) of the primary on this frame; None without a primary or while it
    /// fades out.
    pub face_median: Option<f32>,
    /// FaceTone's and ShadowToe's EMA state.
    pub post: PostState,
    /// The look the post-chain used (the tunables in force).
    pub look: LookParams,
    /// The tables come from this frame's backbone dispatch (false: the NPU is down, the last good tables were used).
    pub npu_ok: bool,
    /// The background hand-off of this frame (None: off).
    pub background: Option<BackgroundScalars>,
    pub hands: Option<HandsScalars>,
}

impl Scalars {
    /// The primary face's lift in code values (FaceTone's linear gain, its EMA'd log gain times the ramp, through the
    /// sRGB curve's ~1/2.2 slope); 1 without a primary or a measurement.
    pub fn face_lift(&self) -> f32 {
        let f = self.primary.and_then(|i| self.faces[i].as_ref());
        f.and_then(|f| f.log_gain.map(|g| (g * f.ramp as f32 / 2.2).exp())).unwrap_or(1.0)
    }
}

/// A decoded camera frame -> the final frame packed for output (YUYV or rgb24, from the working image before its u8
/// clip). With `enhance = false` the input frame is the output (the bypass).
pub struct Pipeline {
    enhance: Option<Enhance>,
}

impl Pipeline {
    /// With `enhance`, compiles the nets and runs the backbone and YuNet once: missing or broken prepared models fail
    /// here, naming the directory.
    pub fn new(gpu: &Gpu, enhance: bool) -> Result<Pipeline> {
        let enhance = if enhance { Some(Enhance::new(gpu)?) } else { None };
        Ok(Pipeline { enhance })
    }

    /// Back to the initial stage state (a new stream: the next frame is a first frame, the EMAs start over, no
    /// face, no mask). The last good SVDLUT tables are kept for an NPU outage.
    pub fn reset(&mut self) {
        if let Some(e) = &mut self.enhance {
            e.pre.reset();
            e.post.reset();
            e.svdlut.reset();
            e.face.reset();
            e.hand_faces = Faces::default();
            e.drop_masks();
            e.hand_tracker = crate::hands::Tracker::new(e.reactions_rate).expect("validated rate");
            e.effects = hands::Effects::default();
        }
    }

    /// Local tone mapping strength in [0, 1] (chains.LocalTone; 0, the default, skips the stage). From the next frame;
    /// switching it on starts from a measuring frame. With `mid` the midtones keep their level (LocalTone mid=True).
    /// The bypass ignores it.
    pub fn set_tonemap(&mut self, strength: f32, mid: bool) {
        if let Some(e) = &mut self.enhance {
            e.post.set_tonemap(strength, mid);
        }
    }

    /// `PostChain::set_light_auto`: the tone map's shadow lift and the face lift fade out over this scene-p95 band
    /// (None: always full). The bypass ignores it.
    pub fn set_light_auto(&mut self, band: Option<(f32, f32)>) {
        if let Some(e) = &mut self.enhance {
            e.post.set_light_auto(band);
        }
    }

    /// The highlight anchor's live overrides (L1 K1a): leave clipped pixels out of its p95, and its darken floor in
    /// (0, 1]; None keeps the look's. The bypass ignores them.
    pub fn set_anchor(&mut self, unclipped: Option<bool>, floor: Option<f64>) {
        if let Some(e) = &mut self.enhance {
            e.post.set_anchor(unclipped, floor);
        }
    }

    /// Motion compensation of the temporal denoise on or off (off: the history blends unwarped). A live diagnostic.
    pub fn set_motion(&mut self, on: bool) {
        if let Some(e) = &mut self.enhance {
            e.pre.set_motion(on);
        }
    }

    /// The flow gate's threshold (cv_pre::FLOW_GATE_K by default). A live diagnostic.
    pub fn set_flow_gate(&mut self, k: f32) {
        if let Some(e) = &mut self.enhance {
            e.pre.set_flow_gate(k);
        }
    }

    /// The colour net's parameter EMA per frame ([`SVDLUT_EMA`] by default; higher: its tables move slower). A live
    /// diagnostic (DN1: the tables following the noise).
    pub fn set_net_ema(&mut self, ema: f32) {
        if let Some(e) = &mut self.enhance {
            e.svdlut_ema = ema;
        }
    }

    /// T1 K1/K2: face detection every `face` frames (default 2) and the colour net's backbone every `net` frames
    /// (default 1; its tables keep easing toward the last result in between). Fewer NPU runs, less power. 0: never
    /// (a power breakdown's stage switch: no face found, the colour net's tables as they last were).
    pub fn set_net_rates(&mut self, face: u32, net: u32) {
        if let Some(e) = &mut self.enhance {
            e.face.every_n = face.max(1);
            e.face_off = face == 0;
            e.backbone_every = net;
        }
    }

    /// BlazeFace full range finds the faces instead of YuNet (`face_model = blaze`, if `win/prep_blazeface.py` was
    /// run before the engine started).
    pub fn set_face_blaze(&mut self, on: bool) -> Result<()> {
        if let Some(e) = &mut self.enhance {
            if let Some(n) = &mut e.link.nets {
                n.set_face_blaze(on)?;
            }
            e.link.blaze = on;
        }
        Ok(())
    }

    /// (face detections run, those that found a face) since the last call.
    pub fn take_face_counts(&mut self) -> [u32; 2] {
        self.enhance.as_mut().map_or([0; 2], |e| std::mem::take(&mut e.face_counts))
    }

    /// The sharpen's coring threshold as a multiple of its default 1.5 sigma (1). A live diagnostic (DN1).
    pub fn set_sharpen_thr(&mut self, scale: f32) {
        if let Some(e) = &mut self.enhance {
            e.post.set_sharpen_thr(scale);
        }
    }

    /// The end of a streaming session: [`Pipeline::reset`].
    pub fn end_session(&mut self) {
        self.reset();
    }

    /// Switches the pre-chain's noise reduction, the post-chain and the background to `look` from the next frame (no
    /// state is reset; the EMAs ramp, the MCTF history carries over). Image mode's picture loads on a helper thread
    /// (blur until it is in). The bypass has no look to apply.
    pub fn set_look(&mut self, look: &Look) {
        self.set_look_params(look, &look.params(), look.denoise_params());
    }

    /// [`Pipeline::set_look`] with the post-chain's and the noise reduction's parameters given (the look's, with live
    /// overrides).
    pub fn set_look_params(&mut self, look: &Look, params: &cv_post::LookParams, denoise: cv_pre::DenoiseParams) {
        if let Some(e) = &mut self.enhance {
            e.pre.set_denoise(denoise);
            e.post.set_look(params);
            e.set_background(look);
            if e.reactions_on != (look.reactions == Reactions::On) {
                e.hand_tracker = crate::hands::Tracker::new(look.reactions_rate.hz()).expect("validated rate");
            }
            if look.reactions == Reactions::Off {
                e.effects = hands::Effects::default();
            }
            e.reactions_on = look.reactions == Reactions::On;
            e.reactions_rate = look.reactions_rate.hz();
        }
    }

    /// Waits until the look's background picture is loaded (or failed). A replay calls it after `set_look`, so that
    /// it does not depend on how fast that was; a live caller never waits for it.
    pub fn settle(&mut self) {
        if let Some(e) = &mut self.enhance {
            e.bg.take_loaded(true);
        }
    }

    /// The NPU is in an outage: frames are post-processed with the last good tables and face box, or the caller
    /// passes them through and calls [`Pipeline::poll_npu`] each frame instead.
    pub fn npu_down(&self) -> bool {
        self.enhance.as_ref().is_some_and(|e| e.link.down)
    }

    /// For a caller passing frames through in an outage: moves the reopen on (never waits). Returns whether the
    /// outage is over.
    pub fn poll_npu(&mut self) -> bool {
        self.enhance.as_mut().is_none_or(|e| {
            e.link.poll();
            !e.link.down
        })
    }

    /// (outages, reopen attempts) since the engine started.
    pub fn npu_counts(&self) -> [u32; 2] {
        self.enhance.as_ref().map_or([0; 2], |e| [e.link.losses, e.link.reopens])
    }

    /// The `background` status file's line: an NPU outage while a background mode is on is its error.
    pub fn background_state(&mut self) -> BackgroundState<'_> {
        let Some(e) = &self.enhance else { return BackgroundState::Unavailable(BYPASS) };
        match (&e.link.error, e.bg.mode) {
            (Some(error), BackgroundMode::Blur | BackgroundMode::Image) => BackgroundState::Error(error),
            _ => BackgroundState::Available,
        }
    }

    /// The reactions capability, or an NPU outage while reactions are on, using the same three-line status protocol.
    pub fn reactions_state(&mut self) -> BackgroundState<'_> {
        let Some(e) = &self.enhance else { return BackgroundState::Unavailable(BYPASS) };
        if let Some(reason) = &e.hands_unavailable {
            return BackgroundState::Unavailable(reason);
        }
        match &e.link.error {
            Some(error) if e.reactions_on => BackgroundState::Error(error),
            _ => BackgroundState::Available,
        }
    }

    /// Processes one decoded camera frame captured at `ts_ns` (source time, ns: the capture timestamp, or the frame
    /// index at 30 fps in a replay; the face tracker's holds and the primary's 2 s run on it) and packs it into `out`:
    /// the post-chain's last pass writes it, the bypass converts `frame`. `frame` is an Rgba16f `WIDTH` x `HEIGHT`
    /// image of sRGB-encoded RGB on the 8-bit grid (k/255 in [0, 1]), alpha 1: what `cv_gpu::Nv12In` makes of the
    /// camera's NV12 (bench's conversion, bit-exact) and `cv_gpu::upload_rgb` of rgb24 / 255. Its
    /// writes must be submitted to the queue before this call. The bytes are valid until `out`'s converter is used
    /// again.
    pub fn process<'o>(&mut self, gpu: &Gpu, frame: &Image, ts_ns: u64, out: PackOut<'o>) -> Result<&'o [u8]> {
        let Some(e) = &mut self.enhance else {
            return out.convert(gpu, frame);
        };
        e.frame(gpu, Src::Image(frame), ts_ns, Some(&out), None, None)?;
        Ok(out.packed())
    }

    /// `process` without packing: the frame's final Rgba16f image (`frame` itself in the bypass), valid until the
    /// next call (the caller converts it; `process_nv12` folds the virtual camera's NV12 in and out into the frame's
    /// submissions).
    pub fn process_image<'s>(&'s mut self, gpu: &Gpu, frame: &'s Image, ts_ns: u64) -> Result<&'s Image> {
        let Some(e) = &mut self.enhance else {
            return Ok(frame);
        };
        e.frame(gpu, Src::Image(frame), ts_ns, None, None, None)?;
        Ok(e.post.output())
    }

    /// A webcam frame (loaded into `input`, `Nv12In::load`) through the engine into `dst`, the virtual camera's
    /// texture, in two GPU submissions: the NV12 conversion with the pre-chain, the NV12 output with the post-chain
    /// (the nets run between them). The bypass converts in and out in one.
    pub fn process_nv12(&mut self, gpu: &Gpu, input: &Nv12In, ts_ns: u64, out: &Nv12Out, dst: &ExtNv12) -> Result<()> {
        self.process_nv12_mid(gpu, input, ts_ns, out, dst, None)
    }

    /// `process_nv12`, calling `mid` with the input's low band (`Nv12In::set_low`) as soon as the conversion's
    /// submission completed, before the frame's nets run (T1 K3: the denoiser's NPU work starts with theirs, one
    /// burst a frame). Without the enhance chain `mid` is called after its one submission.
    pub fn process_nv12_mid(
        &mut self,
        gpu: &Gpu,
        input: &Nv12In,
        ts_ns: u64,
        out: &Nv12Out,
        dst: &ExtNv12,
        mid: Option<&mut dyn FnMut(&[f32])>,
    ) -> Result<()> {
        let Some(e) = &mut self.enhance else {
            let mut cmd = gpu.begin()?;
            input.record(&mut cmd);
            out.record_write(&mut cmd, input.image(), dst)?;
            cmd.submit_wait()?;
            // SAFETY: the submission completed and nothing is recorded while the slice lives
            if let (Some(m), Some(low)) = (mid, unsafe { input.low_band_shared() }) {
                m(low);
            }
            return Ok(());
        };
        e.frame(gpu, Src::Nv12(input), ts_ns, None, Some((out, dst)), mid)
    }

    pub fn timings(&self) -> Timings<'_> {
        match &self.enhance {
            None => Timings { pre: None, post: None, backbone_ms: None, face_ms: None, seg_ms: None },
            Some(e) => Timings {
                pre: Some(e.pre.timestamps()),
                post: Some(e.post.timings()),
                backbone_ms: e.backbone_ms,
                face_ms: e.face_ms,
                seg_ms: e.seg_ms,
            },
        }
    }

    pub fn scalars(&self) -> Option<Scalars> {
        let e = self.enhance.as_ref()?;
        let (deblock_sigma, deblock_t) = e.pre.deblock_sigma_t();
        let calib = e.pre.calib();
        let (medians, post) = (e.post.face_medians(), e.post.state());
        let faces = std::array::from_fn(|i| {
            e.face.slots()[i].as_ref().map(|s| FaceInfo {
                id: s.id(),
                rect: s.rect(),
                state: s.state(),
                ramp: s.ramp(),
                median: medians[i],
                log_gain: post.log_gain[i],
            })
        });
        let primary = e.face.primary();
        Some(Scalars {
            sigma: e.sigma,
            scene_p95: e.scene_p95,
            face_fade: e.post.face_fade(),
            face_max_gain: e.post.face_max_gain(),
            light: e.post.light_weight(),
            deblock_sigma,
            deblock_t,
            nlf: calib.nlf,
            rej: calib.rej,
            face: e.face_used,
            faces,
            primary,
            primary_switch: e.face.switched(),
            detection: e.detection,
            face_median: primary.and_then(|p| medians[p]),
            post,
            look: *e.post.look(),
            npu_ok: e.backbone_ms.is_some(),
            background: e.background.map(|b| BackgroundScalars { matte: e.post.compositor().has_matte(), ..b }),
            hands: e.reactions_on.then_some(e.hand_scalars),
        })
    }

    /// The SVDLUT tables of the last frame: gtab, ltab, bias (None in the bypass).
    pub fn tables(&self) -> Option<(&[f32], &[f32], [f32; 3])> {
        self.enhance.as_ref().map(|e| e.svdlut.tables())
    }
}

/// A frame's input: the working image, or a webcam frame loaded into an `Nv12In` (converted in the pre-chain's
/// submission).
#[derive(Clone, Copy)]
enum Src<'x> {
    Image(&'x Image),
    Nv12(&'x Nv12In),
}

struct Enhance {
    /// For the background picture's loader thread.
    gpu: Gpu,
    pre: PreChain,
    post: PostChain,
    svdlut: Svdlut,
    /// The colour net's parameter EMA ([`SVDLUT_EMA`] unless set live).
    svdlut_ema: f32,
    /// The backbone runs on every this-many-th frame (`set_net_rates`).
    backbone_every: u32,
    /// `set_net_rates` with face 0: no face detection.
    face_off: bool,
    /// Face detections run and those that found a face, since `take_face_counts`.
    face_counts: [u32; 2],
    link: NpuLink,
    /// The face-detection input (`FACE_LUMA_LEN` bytes, host-readable): the pre-chain writes it on detection frames.
    face_luma: Buffer,
    /// The segmentation input (`SEG_INPUT_BYTES`, host-readable, rows of `SEG_IN_ROW`), and the alpha the pre-chain
    /// or a copy of its own uploads (`SEG_ALPHA_BYTES`, host-written).
    seg_input: Buffer,
    seg_alpha: Buffer,
    face: FaceTracker,
    /// `svdlut` holds tables from a successful run. Never cleared: a reset only restarts the EMA, and the
    /// tables stay the last good ones for an NPU outage.
    tables: bool,
    sigma: f32,
    scene_p95: f32,
    face_used: Option<[u32; 4]>,
    detection: Option<Option<f32>>,
    backbone_ms: Option<f32>,
    face_ms: Option<f32>,
    bg: BgState,
    masks: Masks,
    /// The number of the next frame: frames processed so far.
    frames: u64,
    /// "previous" timing: the frame whose alpha is in `seg_alpha`, to be uploaded by the next frame.
    seg_pending: Option<u64>,
    /// The last frame wrote the segmentation input (and segmented).
    seg_ran: bool,
    seg_ms: Option<f32>,
    background: Option<BackgroundScalars>,
    /// The hand inputs; None when the post-chain cannot draw reactions.
    hand_bufs: Option<hands::Inputs>,
    hands_unavailable: Option<String>,
    reactions_on: bool,
    reactions_rate: u32,
    hand_input: HandInput,
    hand_tracker: crate::hands::Tracker,
    hand_scalars: HandsScalars,
    hand_faces: Faces,
    effects: hands::Effects,
}

impl Enhance {
    fn new(gpu: &Gpu) -> Result<Enhance> {
        let (link, svdlut) = NpuLink::open(cv_npu::models_dir())?;
        let post = PostChain::new(gpu)?;
        let (hand_bufs, hands_unavailable) = match post.reactions_available() {
            Ok(()) => (Some(hands::Inputs::new(gpu)?), None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        Ok(Enhance {
            gpu: gpu.clone(),
            pre: PreChain::new(gpu)?,
            post,
            svdlut,
            svdlut_ema: SVDLUT_EMA,
            backbone_every: 1,
            face_off: false,
            link,
            face_luma: gpu.buffer(FACE_LUMA_LEN, Mem::Readback)?,
            seg_input: gpu.buffer(SEG_INPUT_BYTES, Mem::Readback)?,
            seg_alpha: gpu.buffer(SEG_ALPHA_BYTES, Mem::Upload)?,
            face: FaceTracker::default(),
            tables: false,
            sigma: 0.0,
            scene_p95: 1.0,
            face_used: None,
            detection: None,
            backbone_ms: None,
            face_ms: None,
            face_counts: [0; 2],
            bg: BgState::default(),
            masks: Masks::new(gpu)?,
            frames: 0,
            seg_pending: None,
            seg_ran: false,
            seg_ms: None,
            background: None,
            hand_bufs,
            hands_unavailable,
            reactions_on: false,
            reactions_rate: 10,
            hand_input: HandInput::new(gpu)?,
            hand_tracker: crate::hands::Tracker::new(10)?,
            hand_scalars: HandsScalars::default(),
            hand_faces: Faces::default(),
            effects: hands::Effects::default(),
        })
    }

    /// The background part of a look change.
    fn set_background(&mut self, look: &Look) {
        let bg = &mut self.bg;
        (bg.mode, bg.blur, bg.edge, bg.rate, bg.timing) =
            (look.background, look.blur, look.edge, look.segmentation, look.segmentation_timing);
        match bg.mode {
            BackgroundMode::Off => {
                bg.picture = None;
                bg.loading = None;
                self.drop_masks();
            }
            BackgroundMode::Blur => {
                bg.picture = None;
                bg.loading = None;
            }
            BackgroundMode::Image => bg.request(&self.gpu, &look.background_image),
        }
    }

    /// No mask is valid any more (a new stream, the background off), nor the alpha waiting for its upload.
    fn drop_masks(&mut self) {
        self.seg_pending = None;
        self.masks.clear();
    }

    fn frame(
        &mut self,
        gpu: &Gpu,
        src: Src<'_>,
        ts_ns: u64,
        out: Option<&PackOut>,
        nv12: Option<(&Nv12Out, &ExtNv12)>,
        mid: Option<&mut dyn FnMut(&[f32])>,
    ) -> Result<()> {
        let frame = self.frames;
        self.frames += 1;
        self.bg.take_loaded(false);
        let seg_on = self.bg.mode != BackgroundMode::Off;
        self.hand_scalars = HandsScalars::default();
        // The prototype's `tracker.observe(faces_of(f))` before the stages run: this frame already uses the new boxes.
        self.face.tick(ts_ns, !self.link.down);
        let detect = self.face.due() && !self.face_off;
        let hand_plan = match &self.hand_bufs {
            Some(_) if self.reactions_on => self.hand_tracker.plan(ts_ns, Some(self.reactions_rate))?,
            _ => None,
        };
        // "previous" timing: the last segmenting frame's alpha, uploaded first thing in this frame's submission.
        let fresh = self.seg_pending.take().filter(|_| seg_on);
        // Every frame segments at the full rate, the frames with face detection at the light rate.
        self.seg_ran = seg_on && (self.bg.rate == Segmentation::Full || detect);
        let crops = match (&self.hand_bufs, hand_plan) {
            (Some(b), Some(plan)) => {
                Some(std::array::from_fn::<_, 2, _>(|i| HandCrop { coeffs: plan.crops[i].coeffs, out: &b.crops[i] }))
            }
            _ => None,
        };
        let hands = hand_plan.zip(self.hand_bufs.as_ref()).map(|(p, b)| HandWork {
            pass: &self.hand_input,
            palm: p.search.then_some(&b.palm),
            crops: &crops.as_ref().unwrap()[..p.count],
        });
        let work = SegWork {
            input: self.seg_ran.then_some(&self.seg_input),
            mask: fresh.map(|_| (&self.seg_alpha, self.masks.next())),
            hands,
        };
        let face_luma = detect.then_some(&self.face_luma);
        let pre = match src {
            Src::Image(input) => self.pre.submit(gpu, input, face_luma, work)?,
            Src::Nv12(input) => self.pre.submit_nv12(gpu, input, face_luma, work)?,
        };
        if let (Some(m), Src::Nv12(input)) = (mid, src) {
            // SAFETY: the pre-chain's submission (the conversion's) completed; the next is recorded after `m` returns
            if let Some(low) = unsafe { input.low_band_shared() } {
                m(low);
            }
        }
        if let Some(source) = fresh {
            self.masks.uploaded(source);
        }
        let (mut palm, mut landmarks) = (None, [None, None]);
        if let (Some(plan), Some(hands::Inputs { palm: p, crops: [c0, c1] })) = (hand_plan, self.hand_bufs.as_mut()) {
            palm = plan.search.then(|| p.mapped());
            landmarks = [(plan.count > 0).then(|| c0.mapped()), (plan.count > 1).then(|| c1.mapped())];
        }
        let inputs = Inputs {
            face: detect.then(|| self.face_luma.mapped()),
            backbone: (self.backbone_every > 0 && frame.is_multiple_of(self.backbone_every as u64))
                .then_some(pre.rgb224),
            seg: if self.seg_ran { Some(self.seg_input.mapped()) } else { None },
            palm,
            landmarks,
        };
        let ran = self.link.run(self.tables, &inputs)?;
        (self.backbone_ms, self.face_ms, self.seg_ms) = (None, None, None);
        let mut found = None;
        let mut sample = None;
        if let Some((nets, ms)) = ran {
            self.svdlut.update(&nets.features, self.svdlut_ema);
            self.tables = true;
            self.backbone_ms = inputs.backbone.is_some().then_some(ms);
            if detect {
                (found, self.face_ms) = (Some(nets.faces), Some(ms));
                self.face_counts[0] += 1;
                self.face_counts[1] += !nets.faces.is_empty() as u32;
            }
            if self.seg_ran {
                self.seg_alpha.mapped_mut().copy_from_slice(&nets.alpha);
                self.seg_ms = Some(ms);
            }
            sample = hand_plan.map(|plan| hands::sample(plan, nets, ms));
        }
        if self.seg_ms.is_some() {
            match self.bg.timing {
                SegmentationTiming::Previous => self.seg_pending = Some(frame),
                SegmentationTiming::Current => {
                    let mut cmd = gpu.begin()?;
                    cmd.copy_buffer_to_image(&self.seg_alpha, self.masks.next());
                    cmd.submit_wait()?;
                    self.masks.uploaded(frame);
                }
            }
        }
        if let Some(faces) = found {
            self.face.observe(faces.as_slice());
            self.hand_faces = faces;
        }
        self.face.settle();
        // The primary's detection score, if this round matched it.
        self.detection = found.map(|_| self.face.primary().and_then(|p| self.face.slots()[p].as_ref()?.score()));
        if let Some(plan) = hand_plan {
            let pending = hands::Pending { frame, t: ts_ns, plan, faces: self.hand_faces };
            self.hand_scalars.sampled = true;
            self.hand_scalars.plan = Some(plan);
            self.hand_scalars.search = plan.search;
            hands::complete(&mut self.hand_tracker, &mut self.hand_scalars, pending, sample)?;
        }
        let (effects, count) = self.effects.frame(ts_ns, self.hand_scalars.event);
        self.hand_scalars.active = count;
        self.post.set_reactions(&effects[..count])?;
        let background = handoff(&self.bg, &self.masks, frame, ts_ns, pre.flow);
        self.background = background.as_ref().map(|b| BackgroundScalars {
            fill: match b.fill {
                Fill::Blur => BackgroundMode::Blur,
                Fill::Image(_) => BackgroundMode::Image,
            },
            blur: b.blur,
            edge: self.bg.edge,
            segmentation: self.bg.rate,
            timing: self.bg.timing,
            mask: b.mask.map(|m| (m.frame, m.age)),
            matte: false,
        });
        self.sigma = pre.sigma;
        self.scene_p95 = pre.scene_p95;
        self.face_used = self.face.primary_rect();
        let faces = self.face.post_faces();
        self.face.advance();
        let (gtab, ltab, bias) = self.svdlut.tables();
        let params = PostParams { gtab, ltab, bias, faces, sigma: pre.sigma, scene_p95: pre.scene_p95, background };
        self.post.submit_to(gpu, pre.image, &params, out, nv12)
    }
}

/// The post-chain's background hand-off for frame `frame` at source time `ts_ns` (None: off).
fn handoff<'a>(
    bg: &'a BgState,
    masks: &'a Masks,
    frame: u64,
    ts_ns: u64,
    flow: Option<&'a Image>,
) -> Option<Background<'a>> {
    if bg.mode == BackgroundMode::Off {
        return None;
    }
    let fill = match (bg.mode, &bg.picture) {
        (BackgroundMode::Image, Some((_, picture))) => Fill::Image(picture),
        _ => Fill::Blur,
    };
    let (mask, previous) = masks.latest(frame);
    Some(Background { fill, blur: bg.blur, mask, previous, flow, frame, ts_ns })
}

/// The background settings in force and image mode's picture.
#[derive(Default)]
struct BgState {
    mode: BackgroundMode,
    blur: i8,
    /// The look's edge step (the post-chain has its parameters through `LookParams::edge`).
    edge: i8,
    rate: Segmentation,
    timing: SegmentationTiming,
    /// Image mode's picture and its path, once loaded.
    picture: Option<(PathBuf, Image)>,
    /// A picture loading on a helper thread (`cv-bg`): its path and the thread.
    loading: Option<(PathBuf, JoinHandle<Result<Image>>)>,
}

impl BgState {
    /// Image mode's picture is `path`: kept if it is the one shown or loading, else loaded and uploaded on a helper
    /// thread, while the picture shown stays until the new one is in. No picture (blur), logged, when `path` is empty
    /// or the thread cannot start.
    fn request(&mut self, gpu: &Gpu, path: &Path) {
        if self.picture.as_ref().is_some_and(|(p, _)| p == path) {
            self.loading = None;
            return;
        }
        if self.loading.as_ref().is_some_and(|(p, _)| p == path) {
            return;
        }
        let started = if path.as_os_str().is_empty() {
            Err(anyhow!("background_image is not set"))
        } else {
            let (gpu, file) = (gpu.clone(), path.to_path_buf());
            std::thread::Builder::new()
                .name("cv-bg".into())
                .spawn(move || load_cvbg(&gpu, &file))
                .context("could not start the background picture loader")
        };
        match started {
            Ok(thread) => self.loading = Some((path.to_path_buf(), thread)),
            Err(e) => self.fall_back(path, &e),
        }
    }

    /// Takes in a finished load (the frame thread, every frame: nothing to do and no allocation unless one finished);
    /// `wait`: one still running is waited for.
    fn take_loaded(&mut self, wait: bool) {
        if !self.loading.as_ref().is_some_and(|(_, thread)| wait || thread.is_finished()) {
            return;
        }
        let (path, thread) = self.loading.take().expect("checked above");
        match thread.join() {
            Ok(Ok(picture)) => {
                eprintln!("clearvideo: background image {}", path.display());
                self.picture = Some((path, picture));
            }
            Ok(Err(e)) => self.fall_back(&path, &e),
            Err(_) => self.fall_back(&path, &anyhow!("the picture loader panicked")),
        }
    }

    /// The picture is unusable: blur at the current strength, logged.
    fn fall_back(&mut self, path: &Path, e: &anyhow::Error) {
        eprintln!("clearvideo: background image \"{}\": {e:#}; using blur {}", path.display(), self.blur);
        self.picture = None;
        self.loading = None;
    }
}

/// The person masks: two R8u 512x320 images, double-buffered (a new mask goes into the older one, so the latest and
/// the one before stay readable), with the frame each was computed from.
struct Masks {
    images: [Image; 2],
    /// The source frame of each image's mask; None: no valid mask in it.
    frames: [Option<u64>; 2],
    /// The image of the latest mask.
    cur: usize,
}

impl Masks {
    fn new(gpu: &Gpu) -> Result<Masks> {
        let image = || gpu.image(MASK_W, MASK_H, Fmt::R8u);
        Ok(Masks { images: [image()?, image()?], frames: [None; 2], cur: 0 })
    }

    /// The image the next mask is uploaded into: the older one.
    fn next(&self) -> &Image {
        &self.images[self.cur ^ 1]
    }

    /// The mask of frame `source` is in [`Masks::next`]: it becomes the latest.
    fn uploaded(&mut self, source: u64) {
        self.cur ^= 1;
        self.frames[self.cur] = Some(source);
    }

    fn clear(&mut self) {
        self.frames = [None; 2];
    }

    /// The latest valid mask and the one before it, as frame `now` sees them.
    fn latest(&self, now: u64) -> (Option<Mask<'_>>, Option<Mask<'_>>) {
        let mask = |i: usize| {
            self.frames[i].map(|frame| Mask { image: &self.images[i], frame, age: now.saturating_sub(frame) })
        };
        match mask(self.cur) {
            Some(latest) => (Some(latest), mask(self.cur ^ 1)),
            None => (None, None),
        }
    }
}

/// The nets with their failure policy: before the first good tables an error is fatal; after them, the first error
/// of an outage is logged and the nets are dropped (every OpenVINO handle on the lost device goes with them), the
/// frame keeps the last tables and face box (a caller may pass the frames through instead: [`Pipeline::npu_down`]),
/// and the nets are compiled afresh on a helper thread with backoff, so no reopen stalls the frame path. A newer set
/// of prepared models takes effect on the next engine start.
struct NpuLink {
    /// None in an outage.
    nets: Option<Nets>,
    models: PathBuf,
    /// In an outage (logged): the last run failed; the nets are reopened from `retry_at`.
    down: bool,
    /// The outage's message, for the status files.
    error: Option<String>,
    retry_at: Instant,
    backoff: Duration,
    /// BlazeFace instead of YuNet (`Nets::set_face_blaze`), kept across a reopen.
    blaze: bool,
    /// A reopen in flight on its helper thread.
    reopen: Option<mpsc::Receiver<Result<Nets>>>,
    /// Outages, and reopen attempts in this outage and in all, since the engine started.
    losses: u32,
    attempts: u32,
    reopens: u32,
    /// When the last outage ended: a loss soon after keeps the backoff (a device that opens but fails to run).
    back_at: Option<Instant>,
    /// This outage's start and the frames that ran without nets.
    down_at: Instant,
    lost_frames: u64,
}

impl NpuLink {
    /// Compiles the nets of `models` and runs the backbone and YuNet once (a reopen's check too).
    fn open_nets(models: &Path, blaze: bool) -> Result<Nets> {
        let fix = || format!("{}; {NPU_FIX}", models.display());
        let mut nets =
            Nets::open(models, NPU_DEVICE).with_context(|| format!("the nets are not usable from {}", fix()))?;
        nets.set_face_blaze(blaze)?;
        let (rgb224, luma) = (vec![0; RGB224_BYTES], vec![0; FACE_LUMA_LEN]);
        nets.run(&Inputs { face: Some(&luma), backbone: Some(&rgb224), ..Inputs::default() })
            .with_context(|| format!("the first run of the nets failed; {}", fix()))?;
        Ok(nets)
    }

    /// Compiles the nets of `models`, loads the SVDLUT heads beside them and runs the backbone and YuNet once.
    fn open(models: PathBuf) -> Result<(NpuLink, Svdlut)> {
        let nets = NpuLink::open_nets(&models, false)?;
        let heads = std::fs::read(models.join(cv_npu::HEADS_FILE))
            .with_context(|| format!("reading the SVDLUT heads from {}; {NPU_FIX}", models.display()))?;
        let svdlut = Svdlut::from_bytes(&heads)
            .with_context(|| format!("the SVDLUT heads in {}; {NPU_FIX}", models.display()))?;
        let link = NpuLink {
            nets: Some(nets),
            models,
            down: false,
            error: None,
            retry_at: Instant::now(),
            backoff: NPU_RETRY_FIRST,
            blaze: false,
            reopen: None,
            losses: 0,
            attempts: 0,
            reopens: 0,
            back_at: None,
            down_at: Instant::now(),
            lost_frames: 0,
        };
        Ok((link, svdlut))
    }

    /// In an outage, one frame without nets: takes a finished reopen (the outage ends) or starts one when it is due.
    /// Never waits.
    fn poll(&mut self) {
        if !self.down {
            return;
        }
        self.lost_frames += 1;
        if let Some(rx) = &self.reopen {
            match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {}
                Ok(Ok(mut nets)) => {
                    self.reopen = None;
                    // `set_face_blaze` may have changed it while the reopen ran
                    if let Err(e) = nets.set_face_blaze(self.blaze) {
                        eprintln!("clearvideo: the reopened nets kept their face finder: {e:#}");
                    }
                    eprintln!(
                        "clearvideo: the NPU is back after {:.1} s ({} frames without nets, reopen attempt {}; \
                         outage {}, reopens in all {})",
                        self.down_at.elapsed().as_secs_f32(),
                        self.lost_frames,
                        self.attempts,
                        self.losses,
                        self.reopens
                    );
                    (self.nets, self.down, self.error) = (Some(nets), false, None);
                    self.back_at = Some(Instant::now());
                }
                Ok(Err(e)) => {
                    self.reopen = None;
                    eprintln!("clearvideo: NPU reopen attempt {} failed: {e:#}", self.attempts);
                    self.retry_later();
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.reopen = None;
                    eprintln!("clearvideo: NPU reopen attempt {} ended without an answer", self.attempts);
                    self.retry_later();
                }
            }
        } else if Instant::now() >= self.retry_at {
            let (tx, rx) = mpsc::sync_channel(1);
            let (models, blaze) = (self.models.clone(), self.blaze);
            let spawned = std::thread::Builder::new().name("npu-reopen".into()).spawn(move || {
                let _ = tx.send(NpuLink::open_nets(&models, blaze));
            });
            match spawned {
                Ok(_) => {
                    (self.attempts, self.reopens) = (self.attempts + 1, self.reopens + 1);
                    self.reopen = Some(rx);
                }
                Err(e) => {
                    eprintln!("clearvideo: NPU reopen thread: {e}");
                    self.retry_later();
                }
            }
        }
    }

    /// Runs the due nets of `inputs` and returns their outputs with the wall ms of the run, or None while the NPU
    /// is down (the caller keeps its tables and face box). `have_tables`: a good run happened before, so an error
    /// is survivable.
    fn run(&mut self, have_tables: bool, inputs: &Inputs) -> Result<Option<(&Outputs, f32)>> {
        self.poll();
        if self.down {
            return Ok(None);
        }
        let t0 = Instant::now();
        let nets = self.nets.as_mut().expect("nets are open outside an outage");
        match nets.run(inputs).map(|_| ()) {
            Ok(()) => Ok(Some((self.nets.as_ref().unwrap().outputs(), t0.elapsed().as_secs_f32() * 1e3))),
            Err(e) if !have_tables => Err(e.context(format!("the first NPU runs failed; {NPU_FIX}"))),
            Err(e) => {
                self.losses += 1;
                eprintln!(
                    "clearvideo: NPU lost (outage {}): {e:#}; the nets are dropped and reopened on a helper thread \
                     with backoff from {} s",
                    self.losses,
                    NPU_RETRY_FIRST.as_secs()
                );
                (self.down, self.error) = (true, Some(format!("{e:#}")));
                // OpenVINO's teardown on a lost device may block: not on the frame thread
                if let Some(nets) = self.nets.take() {
                    let _ = std::thread::Builder::new().name("npu-drop".into()).spawn(move || drop(nets));
                }
                (self.down_at, self.lost_frames, self.attempts) = (Instant::now(), 0, 0);
                if self.back_at.is_none_or(|t| t.elapsed() > NPU_RETRY_MAX) {
                    self.backoff = NPU_RETRY_FIRST;
                }
                self.retry_later();
                Ok(None)
            }
        }
    }

    fn retry_later(&mut self) {
        self.retry_at = Instant::now() + self.backoff;
        self.backoff = (self.backoff * 2).min(NPU_RETRY_MAX);
    }
}
