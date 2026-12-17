//! `FaceTone` (chains.FaceTone's image part) and `FaceStat` (its face-core median), for up to [`FACE_SLOTS`] faces.

use crate::opencv::{fill_ellipse, gaussian_kernel, gaussian_ksize};
use crate::svdlut::SvdlutTables;
use crate::{ColourStep, FACE_SLOTS, LookParams, check_size, groups, put_f32, shaders};
use anyhow::{Context, Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Hist, Image, Mem, Pipeline, Res, push_u32, spirv_words};

/// The mask resolution divisor (`s = 8` in chains.FaceTone).
const S: u32 = 8;

/// The YCrCb -> RGB gains of the fused pass for chroma scale `saturation`: (1.403, 0.714) * (0.713 * s) and
/// (0.344, 1.773) * (0.564 * s), for (R from Cr, G from Cr, G from Cb, B from Cb). In float32, grouped the way the
/// driver folds the constants of the unparameterized shader: the default look reproduces its output bit for bit.
fn chroma_gains(saturation: f32) -> [f32; 4] {
    let (cr, cb) = (0.713 * saturation, 0.564 * saturation);
    [1.403 * cr, 0.714 * cr, 0.344 * cb, 1.773 * cb]
}

/// A face box `[x, y, w, h]` must be non-empty and inside the `w x h` frame.
fn check_face(face: [u32; 4], w: u32, h: u32) -> Result<()> {
    let [fx, fy, fw, fh] = face;
    ensure!(
        fw > 0 && fh > 0 && fx.checked_add(fw).is_some_and(|r| r <= w) && fy.checked_add(fh).is_some_and(|b| b <= h),
        "face box {face:?} is empty or outside the {w}x{h} frame"
    );
    Ok(())
}

/// Everything the mask depends on: the 1/8-resolution ellipse centre and axes (what cv2.ellipse rasterizes) and the
/// box width, which gives the blur's sigma (0.35 fw / 8) and so its kernel size. Two boxes with the same key give
/// bit-identical masks, so a slot's mask is rebuilt only when its key changes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MaskKey {
    centre: (i64, i64),
    axes: (i64, i64),
    fw: i64,
}

/// A staged mask rebuild of one slot: the key it builds and the blur kernel size the GPU half uses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaskBuild {
    slot: usize,
    key: MaskKey,
    ksize: u32,
}

/// One face slot's mask: the buffers its rebuild uses and the key of the mask they hold.
struct MaskSlot {
    /// The filled ellipse at 1/8 resolution (f32), rasterized on the CPU when the face box changes.
    raster: Buffer,
    /// The blur kernel taps (f32).
    kernel: Buffer,
    tmp: Buffer,
    /// The blurred, normalized mask the tone shader samples.
    mask: Buffer,
    /// What `mask` was built from.
    key: Option<MaskKey>,
}

/// Anchor exposure and face-only gain in linear light under a knee-0.55 shoulder, followed by chroma scaling. Every
/// face slot has its own mask (float32, normalized by its own max) and log gain; the image gain is `exp(max over the
/// faces of log_gain * mask)`. The chain's pass (`record_pre`) applies the SVDLUT to its input itself and counts the
/// toe's black-point histogram of its output; `run` is the stage alone, on the SVDLUT output.
pub struct FaceTone {
    pipe: Pipeline,
    pre: Pipeline,
    /// `pre` with the exposure and the face lift from the GPU state (facetone_state.comp).
    state: Pipeline,
    blur: Pipeline,
    norm: Pipeline,
    slots: [MaskSlot; FACE_SLOTS],
    out: Image,
    toe_hist: Hist,
    w: u32,
    h: u32,
    mw: u32,
    mh: u32,
    max_ksize: usize,
    /// The chroma gains of the fused pass (`set_saturation`).
    chroma: [f32; 4],
    /// Linear white-balance gains (`set_warmth`).
    warmth: [f32; 3],
    /// The colour step (`set_colour`), the auto white balance's sums from the chain's pass (linear r, g, b x 1024 and
    /// the pixels counted; read and cleared after each frame) and its EMA'd gains.
    colour: ColourStep,
    /// The light weight `dim_sat` is scaled by (`set_dim`).
    dim: f32,
    wb_sums: Buffer,
    wb: [f32; 3],
}

impl FaceTone {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FaceTone> {
        let (mw, mh) = (w / S, h / S);
        ensure!(mw > 0 && mh > 0, "FaceTone needs a frame of at least {S}x{S}, got {w}x{h}");
        let n = mw as usize * mh as usize * 4;
        // The widest face (w) gives sigma = 0.35 w / 8, so ksize = round(0.35 w + 1) | 1.
        let max_ksize = gaussian_ksize(w as f64 * 0.35 / S as f64);
        let slot = || -> Result<MaskSlot> {
            Ok(MaskSlot {
                raster: gpu.buffer(n, Mem::Upload)?,
                kernel: gpu.buffer(max_ksize * 4, Mem::Upload)?,
                tmp: gpu.buffer(n, Mem::Device)?,
                mask: gpu.buffer(n, Mem::Device)?,
                key: None,
            })
        };
        // src, dst, the four masks; the chain's pass also the SVDLUT tables and the toe's histogram, and with the state
        // the GPU state (post_state.glsl).
        let mut binds = [Bind::StorageBuffer; 10];
        binds[..2].fill(Bind::StorageImage);
        Ok(FaceTone {
            pipe: gpu.pipeline(&spirv_words(shaders::FACETONE), &binds[..6], PUSH_BYTES)?,
            pre: gpu.pipeline(&spirv_words(shaders::FACETONE_PRE), &binds[..8], PUSH_BYTES)?,
            // and the auto white balance's sums (binding 9)
            state: gpu.pipeline(&spirv_words(shaders::FACETONE_STATE), &binds, PUSH_BYTES)?,
            blur: gpu.pipeline(
                &spirv_words(shaders::FACE_MASK_BLUR),
                &[Bind::StorageBuffer, Bind::StorageBuffer, Bind::StorageBuffer],
                16,
            )?,
            norm: gpu.pipeline(&spirv_words(shaders::FACE_MASK_NORM), &[Bind::StorageBuffer], 4)?,
            slots: [slot()?, slot()?, slot()?, slot()?],
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            toe_hist: Hist::new(gpu)?,
            w,
            h,
            mw,
            mh,
            max_ksize,
            chroma: chroma_gains(LookParams::default().saturation),
            warmth: LookParams::default().warmth,
            colour: ColourStep::default(),
            dim: 1.0,
            wb_sums: {
                let mut b = gpu.buffer(16, Mem::Readback)?;
                b.mapped_mut().fill(0);
                b
            },
            wb: [1.0; 3],
        })
    }

    /// The chroma scale of the following passes (the look's saturation); takes effect at once.
    pub fn set_saturation(&mut self, saturation: f32) {
        self.chroma = chroma_gains(saturation);
    }

    /// The linear white-balance gains applied after the face lift (the look's warmth); take effect at once.
    pub fn set_warmth(&mut self, gains: [f32; 3]) {
        self.warmth = gains;
    }

    /// The colour step (white balance strength, contrast, vibrance); takes effect at once.
    pub fn set_colour(&mut self, c: ColourStep) {
        self.colour = c;
    }

    /// The scene's light weight (1: dim, 0: lit) that scales the colour step's `dim_sat`; takes effect at once.
    pub(crate) fn set_dim(&mut self, w: f32) {
        self.dim = w;
    }

    /// After a frame of the chain's pass: the auto white balance's grey-world gains from its sums (green kept, the
    /// gains' luma 1, each within 0.67..1.5), EMA'd at 0.03 a frame; the sums cleared. Nothing with too few greys.
    pub(crate) fn update_wb(&mut self) {
        let m = self.wb_sums.mapped_mut();
        let v: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap()));
        m.fill(0);
        if let Some(t) = wb_target(v) {
            for k in 0..3 {
                self.wb[k] += 0.03 * (t[k] - self.wb[k]);
            }
        }
    }

    /// The white-balance gains the pass applies: the look's warmth times the auto gains to the power `wb_auto`.
    fn warm(&self) -> [f32; 3] {
        std::array::from_fn(|k| self.warmth[k] * self.wb[k].powf(self.colour.wb_auto))
    }

    /// The CPU half of a mask rebuild of `slot` for `face`: None when the mask built last is the one this box gives,
    /// else the ellipse is rasterized (cv2.ellipse) and the blur kernel written, and the GPU half is returned for
    /// `record_mask`. Until `mask_built` confirms it, the slot counts as having no mask built.
    pub(crate) fn stage_mask(&mut self, slot: usize, face: [u32; 4]) -> Result<Option<MaskBuild>> {
        check_face(face, self.w, self.h)?;
        let [fx, fy, fw, fh] = face.map(i64::from);
        let s = S as i64;
        let key = MaskKey {
            centre: ((fx + fw / 2) / s, (fy + fh / 2) / s),
            axes: ((fw as f64 * 0.9) as i64 / s, (fh as f64 * 0.9) as i64 / s),
            fw,
        };
        let m = &mut self.slots[slot];
        if m.key == Some(key) {
            return Ok(None);
        }
        m.key = None;
        let (mw, mh) = (self.mw as usize, self.mh as usize);
        let raster = m.raster.mapped_mut();
        raster.fill(0);
        fill_ellipse(mw as i64, mh as i64, key.centre, key.axes, |y, x0, x1| {
            (x0..=x1).for_each(|x| put_f32(raster, y * mw + x, 1.0))
        });
        let sigma = fw as f64 * 0.35 / S as f64;
        let ksize = gaussian_ksize(sigma);
        ensure!(ksize <= self.max_ksize, "face mask kernel of {ksize} taps exceeds {}", self.max_ksize);
        let k = m.kernel.mapped_mut();
        gaussian_kernel(ksize, sigma, |i, v| put_f32(k, i, v));
        Ok(Some(MaskBuild { slot, key, ksize: ksize as u32 }))
    }

    /// The GPU half of a mask rebuild: the Gaussian blur (sigma = 0.35 fw / 8) of the rasterized ellipse and the
    /// normalization by its max, three dispatches.
    pub(crate) fn record_mask<'a>(&'a self, cmd: &mut Cmd<'a>, build: &MaskBuild) {
        let n = self.mw * self.mh;
        let blur_groups = [groups(n, 64), 1, 1];
        let ksize = build.ksize;
        let m = &self.slots[build.slot];
        cmd.dispatch(
            &self.blur,
            &[Res::Buffer(&m.raster), Res::Buffer(&m.tmp), Res::Buffer(&m.kernel)],
            push_u32(&[self.mw, self.mh, ksize, 0]),
            blur_groups,
        );
        cmd.dispatch(
            &self.blur,
            &[Res::Buffer(&m.tmp), Res::Buffer(&m.mask), Res::Buffer(&m.kernel)],
            push_u32(&[self.mw, self.mh, ksize, 1]),
            blur_groups,
        );
        cmd.dispatch(&self.norm, &[Res::Buffer(&m.mask)], push_u32(&[n]), [1, 1, 1]);
    }

    /// The submission that recorded `build` completed: its mask is the one built.
    pub(crate) fn mask_built(&mut self, build: MaskBuild) {
        self.slots[build.slot].key = Some(build.key);
    }

    /// The pass's push constants for `lift` (per slot the log gain to apply, None for a slot without a face; no slot:
    /// no face lift at all) and `exposure`.
    fn push(&self, lift: [Option<f32>; FACE_SLOTS], exposure: f32) -> [u32; PUSH_WORDS] {
        let scale = |m: u32, n: u32| (m as f64 / n as f64) as f32;
        let active = lift.iter().enumerate().fold(0u32, |bits, (i, g)| bits | (g.is_some() as u32) << i);
        let lg = lift.map(|g| g.unwrap_or(0.0).to_bits());
        let warm = self.warm();
        [
            self.w,
            self.h,
            self.mw,
            self.mh,
            lg[0],
            lg[1],
            lg[2],
            lg[3],
            scale(self.mw, self.w).to_bits(),
            scale(self.mh, self.h).to_bits(),
            exposure.to_bits(),
            active,
            self.chroma[0].to_bits(),
            self.chroma[1].to_bits(),
            self.chroma[2].to_bits(),
            self.chroma[3].to_bits(),
            warm[0].to_bits(),
            warm[1].to_bits(),
            warm[2].to_bits(),
            self.colour.contrast.to_bits(),
            self.colour.vibrance.to_bits(),
            (self.colour.dim_sat * self.dim).to_bits(),
        ]
    }

    /// The chain's pass: the SVDLUT (`tables`) of `input` (the pre-chain output), toned with the masks of the last
    /// `mask_built` of the slots in `lift` (see `push`), and the toe's histogram of the result (`toe_percentile`).
    pub(crate) fn record_pre<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        lift: [Option<f32>; FACE_SLOTS],
        exposure: f32,
    ) {
        let m = |i: usize| Res::Buffer(&self.slots[i].mask);
        cmd.dispatch(
            &self.pre,
            &[
                Res::Image(input),
                Res::Image(&self.out),
                m(0),
                m(1),
                m(2),
                m(3),
                Res::Buffer(tables.buffer()),
                Res::Buffer(self.toe_hist.buffer()),
            ],
            push_u32(&self.push(lift, exposure)),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
    }

    /// `record_pre` with the exposure, the slots' log gains and which slots are lit from `state` (post_state.glsl),
    /// written earlier in the same submission (`PostChain::submit`).
    pub(crate) fn record_state<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        state: &'a Buffer,
    ) {
        let m = |i: usize| Res::Buffer(&self.slots[i].mask);
        let res = [
            Res::Image(input),
            Res::Image(&self.out),
            m(0),
            m(1),
            m(2),
            m(3),
            Res::Buffer(tables.buffer()),
            Res::Buffer(self.toe_hist.buffer()),
            Res::Buffer(state),
            Res::Buffer(&self.wb_sums),
        ];
        // the push constants' gains, lit slots and exposure are not read
        let push = self.push([None; FACE_SLOTS], 0.0);
        cmd.dispatch(&self.state, &res, push_u32(&push), [groups(self.w, 16), groups(self.h, 16), 1]);
    }

    /// The toe's histogram, for the GPU state pass (`StatePass::record_toe`).
    pub(crate) fn toe_hist(&self) -> &Hist {
        &self.toe_hist
    }

    /// ShadowToe's black-point measurement of the last `record_pre`'s output (after the submission completed): the
    /// 0.5th percentile of its luma at stride 8, as `LumaPercentile::run` takes it. Resets the histogram.
    pub(crate) fn toe_percentile(&mut self) -> Result<f32> {
        self.toe_hist.take_quantile(0.005).context("empty luma histogram")
    }

    /// Tone `input` (the SVDLUT output) for the face box `face` (`[x, y, w, h]`, slot 0) with `log_gain`.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        input: &Image,
        face: Option<[u32; 4]>,
        log_gain: f32,
        exposure: f32,
    ) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        let build = match face {
            Some(face) => self.stage_mask(0, face)?,
            None => None,
        };
        let mut cmd = gpu.begin()?;
        if let Some(b) = &build {
            self.record_mask(&mut cmd, b);
        }
        let m = |i: usize| Res::Buffer(&self.slots[i].mask);
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out), m(0), m(1), m(2), m(3)],
            push_u32(&self.push([face.map(|_| log_gain), None, None, None], exposure)),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
        cmd.submit_wait()?;
        if let Some(b) = build {
            self.mask_built(b);
        }
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}

/// The shader's push constants.
const PUSH_WORDS: usize = 22;

/// Grey-world gains from the pass's sums (linear r, g, b x 1024, count): green kept, scaled so the gains' luma is 1,
/// each within 0.67..1.5; None under 500 grey pixels.
fn wb_target([r, g, b, n]: [u32; 4]) -> Option<[f32; 3]> {
    if n < 500 || r == 0 || b == 0 {
        return None;
    }
    let raw = [g as f32 / r as f32, 1.0, g as f32 / b as f32];
    let luma = 0.2126 * raw[0] + 0.7152 * raw[1] + 0.0722 * raw[2];
    Some(raw.map(|x| (x / luma).clamp(0.67, 1.5)))
}

#[cfg(test)]
#[test]
fn wb_target_balances_a_warm_grey() {
    // greys that came out warm (r high, b low): red down, blue up, luma kept
    let t = wb_target([1200 * 1000, 1000 * 1000, 800 * 1000, 1000]).unwrap();
    assert!(t[0] < 1.0 && t[2] > 1.0, "{t:?}");
    assert!((0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2] - 1.0).abs() < 1e-5);
    assert_eq!(wb_target([1, 1, 1, 10]), None);
}
const PUSH_BYTES: u32 = PUSH_WORDS as u32 * 4;

/// The face core of the box `face` (`[x, y, w, h]`) in a `w x h` frame, the inner 60 %
/// (`[fy + fh/5, fy + 4 fh/5) x [fx + fw/5, fx + 4 fw/5)`): `[x0, y0, x1, y1]`, x1 and y1 exclusive.
pub(crate) fn face_core(face: [u32; 4], w: u32, h: u32) -> [u32; 4] {
    let [fx, fy, fw, fh] = face;
    [(fx + fw / 5).min(w), (fy + fh / 5).min(h), (fx + 4 * fw / 5).min(w), (fy + 4 * fh / 5).min(h)]
}

/// The median of the linear-light luma `to_lin(x) @ LUMA` over the face core (`face_core`), from a GPU histogram: the
/// stage the golden tests check. The chain takes it in `SvdlutStats`.
pub struct FaceStat {
    pipe: Pipeline,
    hist: Hist,
    w: u32,
    h: u32,
}

impl FaceStat {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FaceStat> {
        Ok(FaceStat {
            pipe: gpu.pipeline(&spirv_words(shaders::FACE_STAT), &[Bind::StorageImage, Bind::StorageBuffer], 16)?,
            hist: Hist::new(gpu)?,
            w,
            h,
        })
    }

    /// The face-core median of `input` (the SVDLUT output) for the face box `face` (`[x, y, w, h]`).
    pub fn run(&mut self, gpu: &Gpu, input: &Image, face: [u32; 4]) -> Result<f32> {
        check_size(input, self.w, self.h)?;
        check_face(face, self.w, self.h)?;
        let [x0, y0, x1, y1] = face_core(face, self.w, self.h);
        let mut cmd = gpu.begin()?;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(self.hist.buffer())],
            push_u32(&[x0, y0, x1, y1]),
            [groups(x1.saturating_sub(x0).max(1), 16), groups(y1.saturating_sub(y0).max(1), 16), 1],
        );
        cmd.submit_wait()?;
        self.hist.take_quantile(0.5).context("the face core is empty")
    }
}
