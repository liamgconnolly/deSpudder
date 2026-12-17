//! DN1 K5, the CPU side of the low-band video denoiser ([`cv_npu::VideoDenoiser`], FastDVDnet at 480x272): the
//! frame's low band (4x4 luma, 2x2 chroma box means, as RGB in [0, 1]) goes to the net, and the net's change to it,
//! back in Y'CbCr, is upsampled bilinearly and added to the full-resolution NV12. Fine detail is never touched: only
//! what the 480x270 copy holds changes. The net's result is two frames old, so the frames are delayed by two to match.
//! The webcam's NV12 frames go in before the engine's input pass, so nothing downstream changes.
//!
//! shortcut: CPU box means, conversion and bilinear add (about 3 M pixel ops a frame); move to a GPU pass beside
//! `Nv12In` once the denoiser earns its place.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Result, ensure};
use cv_gpu::Nv12Format;
use cv_npu::{DN_H, DN_LEN, DN_W, VideoDenoiser};

use crate::pipeline::{HEIGHT, WIDTH};

const W: usize = WIDTH as usize;
const H: usize = HEIGHT as usize;
/// The low band's real rows (270): the net's 272 repeat the last.
const LH: usize = H / 4;

pub struct LowBand {
    net: VideoDenoiser,
    /// The last three full frames and their times.
    frames: VecDeque<(i64, Vec<u8>)>,
    low: Vec<f32>,
    /// The noise map: the noise SD in 8-bit code values (the net's sigma x 255).
    pub sigma: f32,
}

impl LowBand {
    pub fn open(models_dir: &Path, device: &str) -> Result<LowBand> {
        Ok(LowBand { net: VideoDenoiser::open(models_dir, device)?, frames: VecDeque::new(), low: vec![0.0; DN_LEN], sigma: 8.0 })
    }

    /// [`LowBand::open`] on the models `win/export_fastdvdnet.py` writes: `<data>/models`, beside the prepared ones.
    pub fn open_default(device: &str) -> Result<LowBand> {
        let prepared = cv_npu::models_dir();
        LowBand::open(prepared.parent().unwrap_or(&prepared), device)
    }

    /// Replaces `nv12` (tight 1920x1080, taken at `time`) with the frame two before it, its low band denoised, and
    /// returns that frame's time; while the history fills, the oldest frame kept, unchanged.
    pub fn process(&mut self, nv12: &mut [u8], fmt: Nv12Format, time: i64) -> Result<i64> {
        ensure!(nv12.len() == W * H * 3 / 2, "denoiser: {} bytes, expected a 1920x1080 NV12 frame", nv12.len());
        low_rgb(nv12, fmt, &mut self.low);
        let mut slot = if self.frames.len() == 3 { self.frames.pop_front().unwrap().1 } else { vec![0; nv12.len()] };
        slot.copy_from_slice(nv12);
        self.frames.push_back((time, slot));
        let done = self.net.push(&self.low, self.sigma / 255.0)?;
        // always the oldest frame, so the times handed on never go back (the first ones repeat while the net fills)
        nv12.copy_from_slice(&self.frames[0].1);
        if let Some((inp, den)) = done {
            add_delta(nv12, fmt, inp, den);
        }
        Ok(self.frames[0].0)
    }

    pub fn reset(&mut self) {
        self.net.reset();
        self.frames.clear();
    }
}

/// (y scale, c scale, y offset) of the code values: y = (Y - off) / ys, c = (C - 128) / cs.
fn scales(fmt: Nv12Format) -> (f32, f32, f32) {
    if fmt.full_range { (255.0, 255.0, 0.0) } else { (219.0, 224.0, 16.0) }
}

/// The low band of `nv12` as planar RGB `[3][DN_H][DN_W]` in [0, 1] (not clipped).
fn low_rgb(nv12: &[u8], fmt: Nv12Format, out: &mut [f32]) {
    let (ys, cs, yo) = scales(fmt);
    let (kr, kb) = (fmt.kr as f32, fmt.kb as f32);
    let kg = 1.0 - kr - kb;
    let uv = &nv12[W * H..];
    let p = DN_W * DN_H;
    for ly in 0..DN_H {
        let r = ly.min(LH - 1);
        for lx in 0..DN_W {
            let mut s = 0u32;
            for yy in 4 * r..4 * r + 4 {
                s += nv12[yy * W + 4 * lx..yy * W + 4 * lx + 4].iter().map(|&v| v as u32).sum::<u32>();
            }
            let (mut su, mut sv) = (0u32, 0u32);
            for cy in 2 * r..2 * r + 2 {
                for cx in 2 * lx..2 * lx + 2 {
                    su += uv[cy * W + 2 * cx] as u32;
                    sv += uv[cy * W + 2 * cx + 1] as u32;
                }
            }
            let y = (s as f32 / 16.0 - yo) / ys;
            let (u, v) = ((su as f32 / 4.0 - 128.0) / cs, (sv as f32 / 4.0 - 128.0) / cs);
            let (rr, bb) = (y + 2.0 * (1.0 - kr) * v, y + 2.0 * (1.0 - kb) * u);
            let i = ly * DN_W + lx;
            out[i] = rr;
            out[p + i] = (y - kr * rr - kb * bb) / kg;
            out[2 * p + i] = bb;
        }
    }
}

/// Adds the net's change (`den - inp`, planar RGB low band) to `nv12`, as Y'CbCr code values upsampled bilinearly
/// (pixel centres aligned: the low pixel x covers full pixels 4x..4x+3, chroma 2x..2x+1). Each plane's mean change is
/// taken out first: noise is zero-mean, and the net lifts dark frames (it clips at 0) without it.
fn add_delta(nv12: &mut [u8], fmt: Nv12Format, inp: &[f32], den: &[f32]) {
    let (ys, cs, _) = scales(fmt);
    let (kr, kb) = (fmt.kr as f32, fmt.kb as f32);
    let kg = 1.0 - kr - kb;
    let p = DN_W * DN_H;
    let n = DN_W * LH;
    let (mut dy, mut du, mut dv) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for i in 0..n {
        let d = |c: usize| den[c * p + i] - inp[c * p + i];
        let (r, g, b) = (d(0), d(1), d(2));
        let y = kr * r + kg * g + kb * b;
        dy[i] = y * ys;
        du[i] = (b - y) / (2.0 * (1.0 - kb)) * cs;
        dv[i] = (r - y) / (2.0 * (1.0 - kr)) * cs;
    }
    for plane in [&mut dy, &mut du, &mut dv] {
        let m = plane.iter().sum::<f32>() / n as f32;
        plane.iter_mut().for_each(|v| *v -= m);
    }
    let (luma, uv) = nv12.split_at_mut(W * H);
    up_add(&dy, 4, W, H, 1, luma);
    up_add(&du, 2, W / 2, H / 2, 2, uv);
    up_add(&dv, 2, W / 2, H / 2, 2, &mut uv[1..]);
}

/// Bilinear upsampling of a `DN_W` x `LH` plane by `f` to `ow` x `oh`, added to `dst` (row pitch W bytes, `step`
/// bytes between samples), rounded and clamped. Separable: each low row is widened once.
fn up_add(plane: &[f32], f: usize, ow: usize, oh: usize, step: usize, dst: &mut [u8]) {
    let taps = |o: usize, max: usize| -> Vec<(usize, usize, f32)> {
        (0..o)
            .map(|x| {
                let fx = ((x as f32 + 0.5) / f as f32 - 0.5).clamp(0.0, (max - 1) as f32);
                let x0 = fx as usize;
                (x0, (x0 + 1).min(max - 1), fx - x0 as f32)
            })
            .collect()
    };
    let (tx, ty) = (taps(ow, DN_W), taps(oh, LH));
    let wide: Vec<f32> = (0..LH)
        .flat_map(|r| tx.iter().map(move |&(x0, x1, a)| plane[r * DN_W + x0] * (1.0 - a) + plane[r * DN_W + x1] * a))
        .collect();
    for (y, &(y0, y1, a)) in ty.iter().enumerate() {
        let (r0, r1) = (&wide[y0 * ow..(y0 + 1) * ow], &wide[y1 * ow..(y1 + 1) * ow]);
        // `as u8` saturates, so + 0.5 then truncation rounds and clamps in one
        for ((v, &a0), &a1) in dst[y * W..].iter_mut().step_by(step).zip(r0).zip(r1) {
            *v = (*v as f32 + a0 + (a1 - a0) * a + 0.5) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(y: u8, u: u8, v: u8) -> Vec<u8> {
        let mut f = vec![y; W * H * 3 / 2];
        for c in f[W * H..].chunks_mut(2) {
            c.copy_from_slice(&[u, v]);
        }
        f
    }

    #[test]
    fn low_band_round_trips_colour() {
        for fmt in [Nv12Format::BT709_FULL, Nv12Format::BT601_STUDIO] {
            let mut out = vec![0.0; DN_LEN];
            low_rgb(&frame(128, 128, 128), fmt, &mut out);
            // neutral grey: R = G = B
            let p = DN_W * DN_H;
            assert!((out[0] - out[p]).abs() < 1e-5 && (out[0] - out[2 * p]).abs() < 1e-5, "{fmt:?}");
            // a coloured frame: no change when the net changes nothing, a uniform change when it lifts every channel
            let f = frame(90, 100, 170);
            low_rgb(&f, fmt, &mut out);
            let mut g = f.clone();
            add_delta(&mut g, fmt, &out, &out);
            assert_eq!(g, f, "{fmt:?}");
            // a uniform lift is all mean: taken out
            let lifted: Vec<f32> = out.iter().map(|v| v + 10.0 / 255.0).collect();
            add_delta(&mut g, fmt, &out, &lifted);
            assert_eq!(g, f, "{fmt:?}");
            // the left half lifted by 10 (grey): +5 there, -5 on the right, after the mean comes out; chroma kept
            let left: Vec<f32> = out.iter().enumerate().map(|(i, v)| v + if i % DN_W < DN_W / 2 { 10.0 / 255.0 } else { 0.0 }).collect();
            add_delta(&mut g, fmt, &out, &left);
            let ys = if fmt.full_range { 5.0 } else { 5.0 * 219.0 / 255.0 };
            let mid = H / 2 * W;
            assert_eq!(g[mid + W / 4], (90.0 + ys as f32).round() as u8, "{fmt:?}");
            assert_eq!(g[mid + 3 * W / 4], (90.0 - ys as f32).round() as u8, "{fmt:?}");
            assert_eq!(&g[W * H + W / 2..W * H + W / 2 + 2], &f[W * H..W * H + 2], "grey change leaves chroma: {fmt:?}");
        }
    }

    /// The CPU side's cost per frame (run with --release --ignored --nocapture).
    #[test]
    #[ignore]
    fn cpu_cost() {
        let f = frame(90, 100, 170);
        let (mut g, mut out) = (f.clone(), vec![0.0; DN_LEN]);
        let t = std::time::Instant::now();
        for _ in 0..20 {
            low_rgb(&f, Nv12Format::BT709_FULL, &mut out);
        }
        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            add_delta(&mut g, Nv12Format::BT709_FULL, &out, &out);
        }
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3 / 20.0;
        println!("low band {:.1} ms, add back {:.1} ms a frame", ms(t, t1), ms(t1, std::time::Instant::now()));
    }
}
