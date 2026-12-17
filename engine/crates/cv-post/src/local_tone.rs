//! `LocalTone`: bench/chains.py LocalTone (L1), local tone mapping in front of the post-chain. An edge-aware base of
//! log2 linear luma (a self-guided filter at 1/8 resolution) is pulled towards the scene's log-average `m` by
//! `strength`; each pixel's linear RGB is scaled by the one gain 2^(-strength (base - m)), so detail and colour ratios
//! are kept and nothing is smoothed.
//!
//! `m` is the EMA of the low-res mean, read back after the frame (a one-frame lag): the first frame of a stream only
//! measures it and passes the image through, as bench does.
//!
//! With `mid` the midtones keep their level instead: the base is pulled only past the knees `MID_HI` (down) and
//! `MID_LO` (up), so there is no `m` and no measuring frame.

use crate::{check_size, groups, shaders};
use anyhow::Result;
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Image, Mem, Pipeline, Res, push_u32, spirv_words};

/// chains.LocalTone defaults.
const SCALE: u32 = 8;
const RADIUS: u32 = 4;
const EPS: f32 = 0.1;
const EMA: f64 = 0.9;
/// chains.LocalTone MID_HI, MID_LO: log2 of linear luma 0.45 and 0.05.
const MID_HI: f32 = -1.152_003;
const MID_LO: f32 = -4.321_928;

pub struct LocalTone {
    down: Pipeline,
    ab: Pipeline,
    abbox: Pipeline,
    apply: Pipeline,
    lo: Image,
    ab0: Image,
    ab1: Image,
    out: Image,
    readback: Buffer,
    w: u32,
    h: u32,
    m: Option<f64>,
}

impl LocalTone {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<LocalTone> {
        let (lw, lh) = (w / SCALE, h / SCALE);
        let si = Bind::StorageImage;
        Ok(LocalTone {
            down: gpu.pipeline(&spirv_words(shaders::TONE_DOWN), &[si, si], 8)?,
            ab: gpu.pipeline(&spirv_words(shaders::TONE_AB), &[si, si], 16)?,
            abbox: gpu.pipeline(&spirv_words(shaders::TONE_ABBOX), &[si, si], 12)?,
            apply: gpu.pipeline(&spirv_words(shaders::TONE_APPLY), &[si, si, si], 36)?,
            lo: gpu.image(lw, lh, Fmt::R32f)?,
            ab0: gpu.image(lw, lh, Fmt::Rg32f)?,
            ab1: gpu.image(lw, lh, Fmt::Rg32f)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            readback: gpu.buffer(lw as usize * lh as usize * 4, Mem::Readback)?,
            w,
            h,
            m: None,
        })
    }

    /// A new stream: the next frame is a first frame.
    pub fn reset(&mut self) {
        self.m = None;
    }

    /// The `m` the next frame uses (log2 linear luma), if measured.
    pub fn m(&self) -> Option<f64> {
        self.m
    }

    /// Tone `input` (sRGB Rgba16f) with `strength` in [0, 1], in a submission of its own. Returns `input` itself on a
    /// first frame (not with `mid`).
    pub fn run<'a>(&'a mut self, gpu: &Gpu, input: &'a Image, strength: f32, mid: bool) -> Result<&'a Image> {
        let mut cmd = gpu.begin()?;
        let toned = self.record(&mut cmd, input, strength, mid, 1.0, 0.0)?;
        cmd.submit_wait()?;
        self.finish(mid);
        Ok(if toned { &self.out } else { input })
    }

    /// `run`'s passes, recorded into `cmd`; call `finish` once it completed. Returns whether they write `output()`
    /// (false on a first frame: the frame stays `input`). `lift` in [0, 1] scales the pull up of the dark side (1: as
    /// `run`), so a well-lit scene keeps its shadows. `contrast` in [0, 1] adds a bounded S on the base about mid-grey
    /// (0: none): slope 1 + contrast at mid-grey, flat 3 stops out, at most 2 x contrast stops.
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        strength: f32,
        mid: bool,
        lift: f32,
        contrast: f32,
    ) -> Result<bool> {
        check_size(input, self.w, self.h)?;
        let (lw, lh) = (self.w / SCALE, self.h / SCALE);
        let lg = [groups(lw, 16), groups(lh, 16), 1];
        cmd.dispatch(&self.down, &[Res::Image(input), Res::Image(&self.lo)], push_u32(&[lw, lh]), lg);
        let knees = if mid { Some((MID_HI, MID_LO)) } else { self.m.map(|m| (m as f32, m as f32)) };
        if let Some((hi, lo)) = knees {
            cmd.dispatch(
                &self.ab,
                &[Res::Image(&self.lo), Res::Image(&self.ab0)],
                push_u32(&[lw, lh, RADIUS, EPS.to_bits()]),
                lg,
            );
            cmd.dispatch(&self.abbox, &[Res::Image(&self.ab0), Res::Image(&self.ab1)], push_u32(&[lw, lh, RADIUS]), lg);
            cmd.dispatch(
                &self.apply,
                &[Res::Image(input), Res::Image(&self.ab1), Res::Image(&self.out)],
                push_u32(&[
                    self.w,
                    self.h,
                    lw,
                    lh,
                    strength.to_bits(),
                    hi.to_bits(),
                    lo.to_bits(),
                    lift.to_bits(),
                    contrast.to_bits(),
                ]),
                [groups(self.w, 16), groups(self.h, 16), 1],
            );
        }
        if !mid {
            cmd.copy_image_to_buffer(&self.lo, &self.readback);
        }
        Ok(knees.is_some())
    }

    /// After `record`'s submission: the scene mean's EMA for the next frame (not with `mid`).
    pub fn finish(&mut self, mid: bool) {
        if mid {
            return;
        }
        let n = (self.w / SCALE * (self.h / SCALE)) as f64;
        let cur = self.readback.mapped().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).sum::<f64>() / n;
        self.m = Some(self.m.map_or(cur, |m| EMA * m + (1.0 - EMA) * cur));
    }

    /// The toned image `record` wrote.
    pub fn output(&self) -> &Image {
        &self.out
    }
}
