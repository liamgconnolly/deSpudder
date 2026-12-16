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
use cv_gpu::{Bind, Buffer, Fmt, Gpu, Image, Mem, Pipeline, Res, push_u32, spirv_words};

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
            apply: gpu.pipeline(&spirv_words(shaders::TONE_APPLY), &[si, si, si], 28)?,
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

    /// Tone `input` (sRGB Rgba16f) with `strength` in [0, 1]. Returns `input` itself on a first frame (not with `mid`).
    // shortcut: its own submission and wait (~0.2 ms); fold into the pre- or post-chain submission at R3 step 4.
    pub fn run<'a>(&'a mut self, gpu: &Gpu, input: &'a Image, strength: f32, mid: bool) -> Result<&'a Image> {
        check_size(input, self.w, self.h)?;
        let (lw, lh) = (self.w / SCALE, self.h / SCALE);
        let lg = [groups(lw, 16), groups(lh, 16), 1];
        let mut cmd = gpu.begin()?;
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
                push_u32(&[self.w, self.h, lw, lh, strength.to_bits(), hi.to_bits(), lo.to_bits()]),
                [groups(self.w, 16), groups(self.h, 16), 1],
            );
        }
        if mid {
            cmd.submit_wait()?;
            return Ok(&self.out);
        }
        cmd.copy_image_to_buffer(&self.lo, &self.readback);
        cmd.submit_wait()?;
        let m = self.m;
        let lo = self.readback.mapped();
        let cur = lo.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).sum::<f64>()
            / (lw * lh) as f64;
        self.m = Some(m.map_or(cur, |m| EMA * m + (1.0 - EMA) * cur));
        Ok(if m.is_some() { &self.out } else { input })
    }
}
