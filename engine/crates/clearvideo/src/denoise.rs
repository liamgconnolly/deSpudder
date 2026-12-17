//! DN1 K5, the CPU side of the low-band video denoiser ([`cv_npu::VideoDenoiser`], FastDVDnet at 480x272): the
//! frame's low band (4x4 luma, 2x2 chroma box means, as RGB in [0, 1]) goes to the net, and the net's change to it,
//! back in Y'CbCr, is upsampled bilinearly and added to the full-resolution NV12. Fine detail is never touched: only
//! what the 480x270 copy holds changes. The net's result is two frames old and it runs a frame behind on its own thread, so the frames are delayed by three.
//! The webcam's NV12 frames go in before the engine's input pass, so nothing downstream changes.
//!
//! shortcut: CPU box means, conversion and a 4-thread bilinear add (about 6 ms a frame); move to a GPU pass beside
//! `Nv12In` once the denoiser earns its place.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;

use anyhow::{Result, ensure};
use cv_gpu::Nv12Format;
use cv_npu::{DN_H, DN_LEN, DN_W, VideoDenoiser};

use crate::pipeline::{HEIGHT, WIDTH};

const W: usize = WIDTH as usize;
const H: usize = HEIGHT as usize;
/// The low band's real rows (270): the net's 272 repeat the last.
const LH: usize = H / 4;

/// The net's answer for one pushed frame: (its input, the denoised) of the frame two before, once it is full, and
/// its wall times (copy in, infer, copy out; ms).
type NetOut = Result<(Option<(Vec<f32>, Vec<f32>)>, [f32; 3])>;

pub struct LowBand {
    /// The net runs on its own thread, one frame behind: (low band, sigma, restart first) in, its answer out.
    tx: mpsc::SyncSender<(Vec<f32>, f32, bool)>,
    rx: mpsc::Receiver<NetOut>,
    pending: bool,
    /// The last four full frames and their times.
    frames: VecDeque<(i64, Vec<u8>)>,
    low: Vec<f32>,
    prev: Vec<f32>,
    /// The light-change reset's threshold: green's frame-mean change between frames, in code values (0: off).
    pub reset: f32,
    /// How many times the reset fired.
    pub resets: u32,
    /// The noise map: the noise SD in 8-bit code values (the net's sigma x 255).
    pub sigma: f32,
    /// Per frame (ms): low band, wait for the net, add back, and the net's copy in, infer, copy out.
    times: Vec<[f32; 6]>,
}

impl LowBand {
    pub fn open(models_dir: &Path, device: &str) -> Result<LowBand> {
        let (tx, wrx) = mpsc::sync_channel::<(Vec<f32>, f32, bool)>(1);
        let (wtx, rx) = mpsc::sync_channel::<NetOut>(1);
        let (dir, device) = (models_dir.to_path_buf(), device.to_string());
        // opened on its thread, so the OpenVINO objects never cross threads
        std::thread::Builder::new().name("dn-net".into()).spawn(move || {
            let mut net = match VideoDenoiser::open(&dir, &device) {
                Ok(n) => {
                    let _ = wtx.send(Ok((None, [0.0; 3])));
                    n
                }
                Err(e) => {
                    let _ = wtx.send(Err(e));
                    return;
                }
            };
            while let Ok((low, sigma, restart)) = wrx.recv() {
                if restart {
                    net.reset();
                }
                let out = net.push(&low, sigma).map(|o| o.map(|(i, d)| (i.to_vec(), d.to_vec())));
                let out = out.map(|o| (o, net.ms));
                if wtx.send(out).is_err() {
                    return;
                }
            }
        })?;
        rx.recv().map_err(|_| anyhow::anyhow!("denoiser thread ended"))??;
        Ok(LowBand { tx, rx, pending: false, frames: VecDeque::new(), low: vec![0.0; DN_LEN], prev: Vec::new(), reset: 3.0, resets: 0, sigma: 8.0, times: Vec::new() })
    }

    /// [`LowBand::open`] on the models `win/export_fastdvdnet.py` writes: `<data>/models`, beside the prepared ones.
    pub fn open_default(device: &str) -> Result<LowBand> {
        let prepared = cv_npu::models_dir();
        LowBand::open(prepared.parent().unwrap_or(&prepared), device)
    }

    /// Replaces `nv12` (tight 1920x1080, taken at `time`) with the frame three before it, its low band denoised, and
    /// returns that frame's time; while the history fills, the oldest frame kept, unchanged. The net works on this
    /// frame while the caller goes on: its answer is taken at the next call (hence three frames, not two).
    pub fn process(&mut self, nv12: &mut [u8], fmt: Nv12Format, time: i64) -> Result<i64> {
        ensure!(nv12.len() == W * H * 3 / 2, "denoiser: {} bytes, expected a 1920x1080 NV12 frame", nv12.len());
        let t0 = std::time::Instant::now();
        low_rgb(nv12, fmt, &mut self.low);
        let t1 = std::time::Instant::now();
        // a light change: the net's 5-frame window would blend across it (ghosts), so it starts again and the next
        // frames pass unfiltered while it refills
        let restart = self.reset > 0.0 && self.prev.len() == DN_LEN && light_change(&self.prev, &self.low, self.reset);
        self.resets += restart as u32;
        self.prev.clone_from(&self.low);
        let mut slot = if self.frames.len() == 4 { self.frames.pop_front().unwrap().1 } else { vec![0; nv12.len()] };
        slot.copy_from_slice(nv12);
        self.frames.push_back((time, slot));
        // the answer for the last frame pushed (t-1): the denoised t-3, which is frames[0] once four are kept
        let t2 = std::time::Instant::now();
        let (done, net_ms) = if self.pending { self.rx.recv().map_err(|_| anyhow::anyhow!("denoiser thread ended"))?? } else { (None, [0.0; 3]) };
        let t3 = std::time::Instant::now();
        self.tx.send((self.low.clone(), self.sigma / 255.0, restart)).map_err(|_| anyhow::anyhow!("denoiser thread ended"))?;
        self.pending = true;
        // always the oldest frame, so the times handed on never go back (the first ones repeat while the net fills)
        nv12.copy_from_slice(&self.frames[0].1);
        if let Some((inp, den)) = done {
            add_delta(nv12, fmt, &inp, &den);
        }
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f32() * 1e3;
        self.times.push([ms(t0, t1), ms(t2, t3), ms(t3, std::time::Instant::now()), net_ms[0], net_ms[1], net_ms[2]]);
        Ok(self.frames[0].0)
    }

    /// Every 300 frames, a line of median wall times (ms) for the denoiser's steps; None between.
    pub fn report(&mut self) -> Option<String> {
        if self.times.len() < 300 {
            return None;
        }
        let med = |k: usize| {
            let mut v: Vec<f32> = self.times.iter().map(|t| t[k]).collect();
            let m = v.len() / 2;
            *v.select_nth_unstable_by(m, f32::total_cmp).1
        };
        let line = format!(
            "dn ms (median of {}): low band {:.2}, wait for net {:.2}, add back {:.2}; net thread: copy in {:.2}, infer {:.2}, copy out {:.2}; restarts {}",
            self.times.len(), med(0), med(1), med(2), med(3), med(4), med(5), self.resets
        );
        self.times.clear();
        Some(line)
    }

    /// The frame the last `process` handed on, as it came in (for a side-by-side with matching frames).
    pub fn raw(&self) -> Option<&[u8]> {
        self.frames.front().map(|f| f.1.as_slice())
    }
}

/// DN1 K6: a long-window recursive filter of the frame's low band (4x4 luma, 2x2 chroma box means at 480x270, in
/// code values), for the camera's slowly drifting blotches that a 5-frame window cannot reach. Per low pixel the
/// state keeps weight w = a exp(-(e / (k sigma))^2) against the new frame, e the 3x3 box mean of the luma change
/// (as local RMS: the 3x3 box mean of its square; the frame's mean change taken out, so lighting moves at once), sigma the MAD estimate of the unboxed change this
/// frame (the low band's own noise, which the drift is comparable to) among pixels of similar luma (16 bins: the
/// webcam's noise grows in the dark): drift below k sigma averages away over about 1 / (1 - a) frames, motion above it
/// passes. The gate is the temporal-variance weighting of FilterFusion (arXiv 2610.21505) with the variance from the
/// frame's noise per luma, not per pixel over time, which motion would inflate (ghosting). The change goes back into the
/// full frame as `LowBand` does (bilinear, fine detail untouched). No delay.
pub struct LowRec {
    state: Option<[Vec<f32>; 3]>,
    low: [Vec<f32>; 3],
    e: Vec<f32>,
    /// The history cap a (0..1) and the rejection threshold k (in sigmas).
    pub a: f32,
    pub k: f32,
}

impl LowRec {
    pub fn new(a: f32, k: f32) -> LowRec {
        let n = DN_W * LH;
        LowRec { state: None, low: [vec![0.0; n], vec![0.0; n], vec![0.0; n]], e: vec![0.0; n], a, k }
    }

    pub fn reset(&mut self) {
        self.state = None;
    }

    /// Filters `nv12` (tight 1920x1080) in place.
    pub fn process(&mut self, nv12: &mut [u8]) -> Result<()> {
        ensure!(nv12.len() == W * H * 3 / 2, "lowrec: {} bytes, expected a 1920x1080 NV12 frame", nv12.len());
        low_ycc(nv12, &mut self.low);
        let Some(st) = &mut self.state else {
            self.state = Some(self.low.clone());
            return Ok(());
        };
        let n = DN_W * LH;
        let mean = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x - y).sum::<f32>() / n as f32;
        let m: [f32; 3] = std::array::from_fn(|c| mean(&self.low[c], &st[c]));
        // the state follows the frame's mean change at once (lighting, exposure)
        for c in 0..3 {
            st[c].iter_mut().for_each(|v| *v += m[c]);
        }
        let d: Vec<f32> = self.low[0].iter().zip(&st[0]).map(|(l, s)| l - s).collect();
        // local RMS, not a boxed signed change: a moving edge's +/- pair cancels in a box mean and was kept (ghosts)
        let d2: Vec<f32> = d.iter().map(|v| v * v).collect();
        box3(&d2, &mut self.e);
        let mad = |mut v: Vec<f32>| {
            let mid = v.len() / 2;
            (1.4826 * *v.select_nth_unstable_by(mid, f32::total_cmp).1).max(0.25)
        };
        let bin = |y: f32| (y as usize / 16).min(15);
        let mut bins: [Vec<f32>; 16] = Default::default();
        for (&dv, &y) in d.iter().zip(&self.low[0]) {
            bins[bin(y)].push(dv.abs());
        }
        let global = mad(d.iter().map(|v| v.abs()).collect());
        // a bin under 1% of the frame takes the frame's sigma; at most 3x the frame's, since a bin that is mostly one
        // moving object would otherwise read its motion as noise and keep it (ghosts)
        let thr: [f32; 16] = bins.map(|b| 1.0 / (self.k * if b.len() >= n / 100 { mad(b).min(3.0 * global) } else { global }).powi(2));
        for i in 0..n {
            let w = self.a * (-self.e[i] * thr[bin(self.low[0][i])]).exp();
            for c in 0..3 {
                let v = self.low[c][i] + w * (st[c][i] - self.low[c][i]);
                st[c][i] = v;
                self.low[c][i] = v - self.low[c][i]; // the change, for the add-back
            }
        }
        let (luma, uv) = nv12.split_at_mut(W * H);
        up_add(&self.low[0], 4, W, H, 1, luma);
        up_add(&self.low[1], 2, W / 2, H / 2, 2, uv);
        up_add(&self.low[2], 2, W / 2, H / 2, 2, &mut uv[1..]);
        Ok(())
    }
}

/// The low band of `nv12` in code values: Y (4x4 means), Cb and Cr (2x2 chroma means), each `DN_W` x `LH`.
fn low_ycc(nv12: &[u8], out: &mut [Vec<f32>; 3]) {
    let uv = &nv12[W * H..];
    for r in 0..LH {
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
            let i = r * DN_W + lx;
            out[0][i] = s as f32 / 16.0;
            out[1][i] = su as f32 / 4.0;
            out[2][i] = sv as f32 / 4.0;
        }
    }
}

/// 3x3 box mean of a `DN_W` x `LH` plane (edges replicated).
fn box3(src: &[f32], dst: &mut [f32]) {
    for r in 0..LH {
        for x in 0..DN_W {
            let mut s = 0.0;
            for dr in [r.saturating_sub(1), r, (r + 1).min(LH - 1)] {
                for dx in [x.saturating_sub(1), x, (x + 1).min(DN_W - 1)] {
                    s += src[dr * DN_W + dx];
                }
            }
            dst[r * DN_W + x] = s / 9.0;
        }
    }
}

/// (y scale, c scale, y offset) of the code values: y = (Y - off) / ys, c = (C - 128) / cs.
fn scales(fmt: Nv12Format) -> (f32, f32, f32) {
    if fmt.full_range { (255.0, 255.0, 0.0) } else { (219.0, 224.0, 16.0) }
}

/// Whether two low bands (planar RGB in [0, 1]) differ by a light change: green's frame mean moves by over `codes`
/// code values. A signed mean, not a mean absolute change, so motion (which moves means both ways) does not fire it.
fn light_change(a: &[f32], b: &[f32], codes: f32) -> bool {
    let p = DN_W * DN_H;
    (a[p..2 * p].iter().zip(&b[p..2 * p]).map(|(x, y)| x - y).sum::<f32>() / p as f32).abs() > codes / 255.0
}

/// The low band of `nv12` as planar RGB `[3][DN_H][DN_W]`, clipped to [0, 1] (the net's range: unclipped, its
/// output clips a bright window and the change there is a large false darkening).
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
            out[i] = rr.clamp(0.0, 1.0);
            out[p + i] = ((y - kr * rr - kb * bb) / kg).clamp(0.0, 1.0);
            out[2 * p + i] = bb.clamp(0.0, 1.0);
        }
    }
}

/// Adds the net's change (`den - inp`, planar RGB low band) to `nv12`, as Y'CbCr code values upsampled bilinearly
/// (pixel centres aligned: the low pixel x covers full pixels 4x..4x+3, chroma 2x..2x+1). Each plane's median change
/// is taken out first: noise is zero-mean, and the net shifts whole frames a little; a median, not a mean, so a large
/// change in a small area (a clipped window) does not shift everything else.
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
        // every 7th value: plenty for a median, a seventh of the cost
        let mut v: Vec<f32> = plane.iter().step_by(7).copied().collect();
        let mid = v.len() / 2;
        let m = *v.select_nth_unstable_by(mid, f32::total_cmp).1;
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
    // four bands of rows on their own threads; each widens only the low rows it reads
    let rows = oh.div_ceil(4);
    std::thread::scope(|sc| {
        for (k, band) in dst.chunks_mut(rows * W).enumerate() {
            let (tx, ty) = (&tx, &ty);
            sc.spawn(move || {
                let ys = &ty[k * rows..((k + 1) * rows).min(oh)];
                let lo = ys[0].0;
                let hi = ys.last().unwrap().1;
                let wide: Vec<f32> = (lo..=hi)
                    .flat_map(|r| tx.iter().map(move |&(x0, x1, a)| plane[r * DN_W + x0] * (1.0 - a) + plane[r * DN_W + x1] * a))
                    .collect();
                for (row, &(y0, y1, a)) in band.chunks_mut(W).zip(ys) {
                    let (r0, r1) = (&wide[(y0 - lo) * ow..(y0 - lo + 1) * ow], &wide[(y1 - lo) * ow..(y1 - lo + 1) * ow]);
                    // `as u8` saturates, so + 0.5 then truncation rounds and clamps in one
                    for ((v, &a0), &a1) in row.iter_mut().step_by(step).zip(r0).zip(r1) {
                        *v = (*v as f32 + a0 + (a1 - a0) * a + 0.5) as u8;
                    }
                }
            });
        }
    });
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
            // a uniform lift is all median: taken out
            let lifted: Vec<f32> = out.iter().map(|v| v + 10.0 / 255.0).collect();
            add_delta(&mut g, fmt, &out, &lifted);
            assert_eq!(g, f, "{fmt:?}");
            // the left quarter lifted by 10 (grey): +10 there, the rest untouched (a median, not a mean); chroma kept
            let left: Vec<f32> = out.iter().enumerate().map(|(i, v)| v + if i % DN_W < DN_W / 4 { 10.0 / 255.0 } else { 0.0 }).collect();
            add_delta(&mut g, fmt, &out, &left);
            let ys = if fmt.full_range { 10.0 } else { 10.0 * 219.0 / 255.0 };
            let mid = H / 2 * W;
            assert_eq!(g[mid + W / 8], (90.0 + ys as f32).round() as u8, "{fmt:?}");
            assert_eq!(g[mid + 3 * W / 4], 90, "{fmt:?}");
            assert_eq!(&g[W * H + W / 2..W * H + W / 2 + 2], &f[W * H..W * H + 2], "grey change leaves chroma: {fmt:?}");
        }
    }

    #[test]
    fn lowrec_averages_drift_and_passes_motion() {
        let mut f = frame(100, 128, 128);
        let mut rec = LowRec::new(0.95, 3.0);
        let mut seed = 12345u32;
        // random noise per 4x4 block (-2..=2, new each frame) plus a 64-px blotch drifting +-3 with a 16-frame period
        let mut fill = |f: &mut Vec<u8>, blob: i32| {
            for by in 0..H / 4 {
                for bx in 0..W / 4 {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let n = (seed % 5) as i32 - 2;
                    let b = if (100..116).contains(&bx) && (100..116).contains(&by) { blob } else { 0 };
                    for y in 4 * by..4 * by + 4 {
                        f[y * W + 4 * bx..y * W + 4 * bx + 4].fill((100 + n + b) as u8);
                    }
                }
            }
        };
        let blob_mean = |f: &[u8]| (400..464).flat_map(|y| (400..464).map(move |x| f[y * W + x] as f32)).sum::<f32>() / 4096.0 - 100.0;
        let mut amp = 0f32;
        for t in 0..80 {
            fill(&mut f, (3.0 * (t as f32 * std::f32::consts::TAU / 16.0).sin()).round() as i32);
            rec.process(&mut f).unwrap();
            if t >= 48 {
                amp = amp.max(blob_mean(&f).abs());
            }
        }
        assert!(amp < 2.0, "blotch amplitude {amp} (was 3)"); // 1.85 at a 0.95, k 3
        // a large step (motion) passes at once
        fill(&mut f, 60);
        rec.process(&mut f).unwrap();
        assert!((blob_mean(&f) - 60.0).abs() < 3.0, "{}", blob_mean(&f));
        // a thin bright bar (one low pixel) stepping one low pixel a frame leaves no ghost behind it
        let mut edge = LowRec::new(0.95, 3.0);
        for t in 0..20 {
            let mut e = frame(60, 128, 128);
            for y in 0..H {
                e[y * W + 400 + 4 * t..y * W + 404 + 4 * t].fill(200);
            }
            edge.process(&mut e).unwrap();
            if t > 2 {
                let behind = e[500 * W + 400 + 4 * t - 3] as i32;
                assert!((behind - 60).abs() <= 8, "frame {t}: {behind} behind the bar (60)");
                let on = e[500 * W + 401 + 4 * t] as i32;
                assert!((on - 200).abs() <= 8, "frame {t}: {on} on the bar (200)");
            }
        }
        // a uniform lighting change passes at once
        let mut g = frame(150, 128, 128);
        rec.process(&mut g).unwrap();
        assert!((g[100 * W + 100] as i32 - 150).abs() <= 2, "{}", g[100 * W + 100]);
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
