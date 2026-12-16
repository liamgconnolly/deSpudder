//! `Tone`: Maf's scene tone (the highlight anchor's exposure, warmth and saturation; shaders/tone.glsl).

use crate::svdlut::SvdlutTables;
use crate::{LookParams, check_size, groups, shaders};
use anyhow::{Context, Result};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Hist, Image, Pipeline, Res, push_u32, spirv_words};

/// The YCrCb -> RGB gains of the fused pass for chroma scale `saturation`: (1.403, 0.714) * (0.713 * s) and
/// (0.344, 1.773) * (0.564 * s), for (R from Cr, G from Cr, G from Cb, B from Cb). In float32, grouped the way the
/// driver folds the constants of the unparameterized shader: the default look reproduces its output bit for bit.
fn chroma_gains(saturation: f32) -> [f32; 4] {
    let (cr, cb) = (0.713 * saturation, 0.564 * saturation);
    [1.403 * cr, 0.714 * cr, 0.344 * cb, 1.773 * cb]
}

/// The shader's push constants.
const PUSH_WORDS: usize = 10;
const PUSH_BYTES: u32 = PUSH_WORDS as u32 * 4;

/// Anchor exposure in linear light and the warmth gains, followed by chroma scaling. The chain's pass (`record_pre`)
/// applies the SVDLUT to its input itself and counts the toe's black-point histogram of its output; `run` is the
/// stage alone, on the SVDLUT output.
pub struct Tone {
    pipe: Pipeline,
    pre: Pipeline,
    /// `pre` with the exposure from the GPU state (tone_state.comp).
    state: Pipeline,
    out: Image,
    toe_hist: Hist,
    w: u32,
    h: u32,
    /// The chroma gains of the fused pass (`set_saturation`).
    chroma: [f32; 4],
    /// Linear white-balance gains (`set_warmth`).
    warmth: [f32; 3],
}

impl Tone {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Tone> {
        // src, dst; the chain's pass also the SVDLUT tables and the toe's histogram, and with the state the GPU state
        // (post_state.glsl).
        let mut binds = [Bind::StorageBuffer; 5];
        binds[..2].fill(Bind::StorageImage);
        Ok(Tone {
            pipe: gpu.pipeline(&spirv_words(shaders::TONE), &binds[..2], PUSH_BYTES)?,
            pre: gpu.pipeline(&spirv_words(shaders::TONE_PRE), &binds[..4], PUSH_BYTES)?,
            state: gpu.pipeline(&spirv_words(shaders::TONE_STATE), &binds, PUSH_BYTES)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            toe_hist: Hist::new(gpu)?,
            w,
            h,
            chroma: chroma_gains(LookParams::default().saturation),
            warmth: LookParams::default().warmth,
        })
    }

    /// The chroma scale of the following passes (the look's saturation); takes effect at once.
    pub fn set_saturation(&mut self, saturation: f32) {
        self.chroma = chroma_gains(saturation);
    }

    /// The linear white-balance gains (the look's warmth); take effect at once.
    pub fn set_warmth(&mut self, gains: [f32; 3]) {
        self.warmth = gains;
    }

    /// The pass's push constants for `exposure`.
    fn push(&self, exposure: f32) -> [u32; PUSH_WORDS] {
        let [k_r, k_gr, k_gb, k_b] = self.chroma.map(f32::to_bits);
        let [warm_r, warm_g, warm_b] = self.warmth.map(f32::to_bits);
        [self.w, self.h, exposure.to_bits(), k_r, k_gr, k_gb, k_b, warm_r, warm_g, warm_b]
    }

    /// The chain's pass: the SVDLUT (`tables`) of `input` (the pre-chain output) toned at `exposure`, and the toe's
    /// histogram of the result (`toe_percentile`).
    pub(crate) fn record_pre<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, tables: &'a SvdlutTables, exposure: f32) {
        let res = [
            Res::Image(input),
            Res::Image(&self.out),
            Res::Buffer(tables.buffer()),
            Res::Buffer(self.toe_hist.buffer()),
        ];
        cmd.dispatch(&self.pre, &res, push_u32(&self.push(exposure)), [groups(self.w, 16), groups(self.h, 16), 1]);
    }

    /// `record_pre` with the exposure from `state` (post_state.glsl), written earlier in the same submission
    /// (`PostChain::submit`).
    pub(crate) fn record_state<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        state: &'a Buffer,
    ) {
        let res = [
            Res::Image(input),
            Res::Image(&self.out),
            Res::Buffer(tables.buffer()),
            Res::Buffer(self.toe_hist.buffer()),
            Res::Buffer(state),
        ];
        // the push constants' exposure is not read
        cmd.dispatch(&self.state, &res, push_u32(&self.push(0.0)), [groups(self.w, 16), groups(self.h, 16), 1]);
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

    /// Tone `input` (the SVDLUT output) at `exposure`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, exposure: f32) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        let res = [Res::Image(input), Res::Image(&self.out)];
        cmd.dispatch(&self.pipe, &res, push_u32(&self.push(exposure)), [groups(self.w, 16), groups(self.h, 16), 1]);
        cmd.submit_wait()?;
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}
