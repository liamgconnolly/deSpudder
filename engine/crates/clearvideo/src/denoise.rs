//! DN1 K5, the CPU side of the low-band video denoiser ([`cv_npu::VideoDenoiser`], FastDVDnet at 480x272): the
//! frame's low band (4x4 luma, 2x2 chroma box means, as RGB in [0, 1]) goes to the net, and the net's change to it
//! comes back as a 480x270 RGB correction that `cv_gpu::Nv12In::set_delta` upsamples bilinearly and adds in the input
//! pass. Fine detail is never touched: only what the low-resolution copy holds changes. The net's result is two frames
//! old and it runs a frame behind on its own thread, so the frames are delayed by three.
//!
//! Two ways in: `process` takes CPU frames (box means and the frame delay on the CPU, for the offline renders); the
//! live engine uses `begin` and `end` with `cv_gpu::Nv12In`'s frame slots and low band, so neither the frames nor the
//! box means touch the CPU (T1 K6).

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
/// The low band as `Nv12In::set_low` takes it: width, height, real rows.
pub const LOW_SIZE: [u32; 3] = [DN_W as u32, DN_H as u32, LH as u32];

/// The net's answer for one pushed frame: (its input, the denoised) of the frame two before, once it is full, and
/// its wall times (copy in, infer, copy out; ms).
type NetOut = Result<(Option<(Vec<f32>, Vec<f32>)>, [f32; 3])>;

pub struct LowBand {
    /// No lookahead: the frames are delayed by one, not three.
    pub causal: bool,
    /// The net is LaverNet (`dn_model = laver`; always causal), not FastDVDnet.
    pub laver: bool,
    /// The net runs on its own thread, one frame behind: (low band, noise map, restart first) in, its answer out.
    tx: mpsc::SyncSender<(Vec<f32>, Vec<f32>, bool)>,
    rx: mpsc::Receiver<NetOut>,
    pending: bool,
    /// The net is still compiling on its thread.
    opening: bool,
    /// `process`: the last four full frames and their times.
    frames: VecDeque<(i64, Vec<u8>)>,
    /// `begin`: the times of the frames in the slots, oldest first, and how many frames came in.
    slot_times: VecDeque<i64>,
    count: usize,
    /// This frame's row of `times`, filled by `take` and `send`.
    row: [f32; 8],
    low: Vec<f32>,
    prev: Vec<f32>,
    /// The light-change reset's threshold: green's frame-mean change between frames, in code values (0: off).
    pub reset: f32,
    /// How many times the reset fired.
    pub resets: u32,
    /// Set by the caller while a jump is its own exposure step (the engine AE): the reset does not fire then.
    pub hold_reset: bool,
    /// The noise map: the noise SD in 8-bit code values (the net's sigma x 255); with `auto`, the most it goes to.
    pub sigma: f32,
    /// Adaptive strength (0: off, `sigma` always): sigma = min(auto x the measured noise, `sigma`), where the noise is
    /// the low band's own frame-to-frame SD (code values, smoothed over about a second). Below 1 code the net stops
    /// (no correction, no NPU work) until it climbs back over 1.5.
    pub auto: f32,
    noise: Option<f32>,
    /// The least sigma in a dark frame (code values; 0: off): it reaches full strength as the low band's green mean
    /// falls from `DARK_FROM` to `DARK_FULL` (`dn_floor`).
    pub floor: f32,
    /// This window's per-frame (green mean, green p95, dark weight, sigma used, idle) of the low band, for `window`.
    win: Vec<[f32; 5]>,
    idle: bool,
    /// Idle on/off changes since the last report.
    switches: u32,
    /// The face box (`[x, y, w, h]`, 1080p pixels) and the correction's weight on it (1: as everywhere else), so the
    /// face keeps more of its texture than the rest of the frame.
    pub face: Option<[u32; 4]>,
    pub face_w: f32,
    /// How much of the net's correction is added back (0..1; 1: all): LaverNet's strength knob (`dn_mix`).
    pub mix: f32,
    /// The face lift applied after the denoiser (FaceTone's gain on the face; 1: none): the noise map is raised by it
    /// over the face, so the face is denoised for the noise it ends up with, not the camera's (settings `dn_gain`).
    pub face_gain: f32,
    /// The net's noise map (`[DN_H][DN_W]`, sigma / 255).
    map: Vec<f32>,
    /// Per frame: low band, wait for the net, correction, and the net's copy in, infer, copy out (ms); the measured
    /// noise and the sigma used (code values; 0 while idle).
    times: Vec<[f32; 8]>,
    /// The correction for the frame handed on (`delta_rgb`).
    delta: Vec<f32>,
}

impl LowBand {
    /// `causal`: no lookahead (`VideoDenoiser::causal`), one frame of delay instead of three. `laver`: LaverNet, which is
    /// causal anyway.
    pub fn open(models_dir: &Path, device: &str, causal: bool, laver: bool) -> Result<LowBand> {
        let causal = causal || laver;
        let (tx, wrx) = mpsc::sync_channel::<(Vec<f32>, Vec<f32>, bool)>(1);
        let (wtx, rx) = mpsc::sync_channel::<NetOut>(1);
        let (dir, device) = (models_dir.to_path_buf(), device.to_string());
        // opened on its thread, so the OpenVINO objects never cross threads
        std::thread::Builder::new().name("dn-net".into()).spawn(move || {
            let mut net = match VideoDenoiser::open(&dir, &device, laver) {
                Ok(mut n) => {
                    n.causal |= causal;
                    let _ = wtx.send(Ok((None, [0.0; 3])));
                    n
                }
                Err(e) => {
                    let _ = wtx.send(Err(e));
                    return;
                }
            };
            while let Ok((low, map, restart)) = wrx.recv() {
                if restart {
                    net.reset();
                }
                let out = net.push(&low, &map).map(|o| o.map(|(i, d)| (i.to_vec(), d.to_vec())));
                let out = out.map(|o| (o, net.ms));
                if wtx.send(out).is_err() {
                    return;
                }
            }
        })?;
        // not waited for: an NPU compile (LaverNet: 19 s uncached) would stop the stream; frames pass unfiltered
        // until the net is ready (`send` polls), or `wait_open` blocks
        Ok(LowBand {
            causal,
            laver,
            tx,
            rx,
            pending: false,
            opening: true,
            frames: VecDeque::new(),
            slot_times: VecDeque::new(),
            count: 0,
            row: [0.0; 8],
            low: vec![0.0; DN_LEN],
            prev: Vec::new(),
            reset: crate::settings::DN_RESET,
            resets: 0,
            hold_reset: false,
            sigma: 6.0,
            auto: 0.0,
            noise: None,
            floor: 0.0,
            win: Vec::new(),
            idle: false,
            switches: 0,
            face: None,
            face_w: 1.0,
            mix: 1.0,
            face_gain: 1.0,
            map: vec![0.0; DN_W * DN_H],
            times: Vec::new(),
            delta: vec![0.0; 3 * DN_W * LH],
        })
    }

    /// [`LowBand::open`] on the models `win/export_fastdvdnet.py` (and `export_lavernet.py`) writes: `<data>/models`, beside the prepared ones.
    pub fn open_default(device: &str, causal: bool, laver: bool) -> Result<LowBand> {
        let prepared = cv_npu::models_dir();
        LowBand::open(prepared.parent().unwrap_or(&prepared), device, causal, laver)
    }

    /// Blocks until the net is compiled (offline renders, where every frame should be filtered).
    pub fn wait_open(&mut self) -> Result<()> {
        if self.opening {
            self.rx.recv().map_err(|_| anyhow::anyhow!("denoiser thread ended"))??;
            self.opening = false;
        }
        Ok(())
    }

    /// Whether the net is compiled and running (an error: it failed to open). Does not block.
    pub fn poll_open(&mut self) -> Result<bool> {
        if self.opening {
            match self.rx.try_recv() {
                Ok(r) => {
                    r?;
                    self.opening = false;
                    eprintln!("clearvideo: denoiser net ready");
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("denoiser thread ended"),
            }
        }
        Ok(!self.opening)
    }

    /// How many frames are kept: the net's lookahead (2, causal 0), the frame it is working on, and the newest.
    pub fn slots(&self) -> usize {
        if self.causal { 2 } else { 4 }
    }

    /// Replaces `nv12` (tight 1920x1080, taken at `time`) with the frame three before it and returns that frame's time
    /// and its correction for `Nv12In::set_delta` (None: none, pass it on as such); while the history fills, the oldest
    /// frame kept, unchanged. The net works on this frame while the caller goes on: its answer is taken at the next
    /// call (hence three frames, not two).
    pub fn process(
        &mut self,
        nv12: &mut [u8],
        fmt: Nv12Format,
        time: i64,
    ) -> Result<(i64, Option<(&[f32], u32, u32)>)> {
        ensure!(nv12.len() == W * H * 3 / 2, "denoiser: {} bytes, expected a 1920x1080 NV12 frame", nv12.len());
        let t0 = std::time::Instant::now();
        let mut low = std::mem::take(&mut self.low);
        low_rgb(nv12, fmt, &mut low);
        let low_ms = t0.elapsed().as_secs_f32() * 1e3;
        let keep = self.slots();
        let mut slot = if self.frames.len() == keep { self.frames.pop_front().unwrap().1 } else { vec![0; nv12.len()] };
        slot.copy_from_slice(nv12);
        self.frames.push_back((time, slot));
        let corrected = self.take()?;
        self.send(&low, low_ms)?;
        self.low = low;
        // always the oldest frame, so the times handed on never go back (the first ones repeat while the net fills)
        nv12.copy_from_slice(&self.frames[0].1);
        Ok((self.frames[0].0, corrected.then_some((&self.delta[..], DN_W as u32, LH as u32))))
    }

    /// The live path, at a frame's start: frame `time` goes into slot `in` of `Nv12In` (`set_slots(slots())`, its low
    /// band asked for with `set_low`); the frame to convert is slot `out`, three before (the oldest kept while the
    /// history fills), taken at the returned time, with its correction for `set_delta`. Call `end` with the low band
    /// once the frame's GPU work is done.
    pub fn begin(&mut self, time: i64) -> Result<(usize, usize, i64, Option<(&[f32], u32, u32)>)> {
        let keep = self.slots();
        let slot_in = self.count % keep;
        self.count += 1;
        if self.slot_times.len() == keep {
            self.slot_times.pop_front();
        }
        self.slot_times.push_back(time);
        let slot_out = (self.count - self.slot_times.len()) % keep;
        let corrected = self.take()?;
        Ok((slot_in, slot_out, self.slot_times[0], corrected.then_some((&self.delta[..], DN_W as u32, LH as u32))))
    }

    /// The live path, at a frame's end: the newest frame's low band (`Nv12In::low_band`) to the net.
    pub fn end(&mut self, low: &[f32]) -> Result<()> {
        ensure!(low.len() == DN_LEN, "low band of {} floats, expected {DN_LEN}", low.len());
        self.send(low, 0.0)
    }

    /// The net's answer for the frame pushed last (the denoised frame two before it, once full) as `delta`: whether
    /// there is one.
    fn take(&mut self) -> Result<bool> {
        let t2 = std::time::Instant::now();
        let (done, net_ms) = if self.pending {
            self.rx.recv().map_err(|_| anyhow::anyhow!("denoiser thread ended"))??
        } else {
            (None, [0.0; 3])
        };
        self.pending = false;
        let t3 = std::time::Instant::now();
        let corrected = done.map(|(inp, den)| delta_rgb(&inp, &den, &mut self.delta)).is_some();
        if corrected && self.mix != 1.0 {
            self.delta.iter_mut().for_each(|d| *d *= self.mix);
        }
        if corrected && let Some(face) = self.face.filter(|_| self.face_w != 1.0) {
            weigh_face(&mut self.delta, DN_W * LH, face, self.face_w);
        }
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f32() * 1e3;
        self.row[1..6].copy_from_slice(&[
            ms(t2, t3),
            ms(t3, std::time::Instant::now()),
            net_ms[0],
            net_ms[1],
            net_ms[2],
        ]);
        Ok(corrected)
    }

    /// The newest frame's low band: a light change restarts the net, the noise is measured, and unless the net idles
    /// it goes to the net with its noise map.
    fn send(&mut self, low: &[f32], low_ms: f32) -> Result<()> {
        // a light change: the net's 5-frame window would blend across it (ghosts), so it starts again and the next
        // frames pass unfiltered while it refills
        let restart = self.reset > 0.0
            && !self.hold_reset
            && self.prev.len() == DN_LEN
            && light_change(&self.prev, low, self.reset);
        self.resets += restart as u32;
        if !restart && self.prev.len() == DN_LEN {
            if let Some(n) = temporal_noise(&self.prev, low) {
                self.noise = Some(self.noise.map_or(n, |m| m + 0.05 * (n - m)));
            }
        }
        self.prev.clear();
        self.prev.extend_from_slice(low);
        let (mean, p95) = green_level(low);
        let dark = ((DARK_FROM - mean) / (DARK_FROM - DARK_FULL)).clamp(0.0, 1.0);
        let sigma = match self.noise {
            Some(n) if self.auto > 0.0 => (self.auto * n).max(dark * self.floor).min(self.sigma),
            _ => self.sigma,
        };
        let lift = if self.face.is_some() { self.face_gain.max(1.0) } else { 1.0 };
        let was_idle = self.idle;
        // idle only while the noise is small after the lift too
        self.idle = self.auto > 0.0 && sigma * lift < if self.idle { 1.5 } else { 1.0 };
        self.switches += (self.idle != was_idle) as u32;
        // idle: nothing sent; on waking the net starts its history again
        self.poll_open()?;
        if !self.idle && !self.opening {
            self.map.fill(sigma / 255.0);
            if let Some(face) = self.face.filter(|_| lift != 1.0) {
                weigh_face(&mut self.map, DN_W * DN_H, face, lift);
            }
            self.tx
                .send((low.to_vec(), self.map.clone(), restart || was_idle))
                .map_err(|_| anyhow::anyhow!("denoiser thread ended"))?;
        }
        self.pending = !self.idle && !self.opening;
        self.row[0] = low_ms;
        self.row[6] = self.noise.unwrap_or(0.0);
        self.row[7] = if self.idle || self.opening { 0.0 } else { sigma };
        self.win.push([mean, p95, dark, self.row[7], self.idle as u8 as f32]);
        self.times.push(self.row);
        Ok(())
    }

    /// Every 30 frames (1 s at 30 fps, 2 s at 15), a line of the noise gate's inputs: the measured noise (smoothed), the low
    /// band's green mean and p95 (0..1), the dark weight of `floor`, the mean sigma used and the idle share. None
    /// between.
    pub fn window(&mut self) -> Option<String> {
        if self.win.len() < 30 {
            return None;
        }
        let n = self.win.len() as f32;
        let avg = |k: usize| self.win.iter().map(|r| r[k]).sum::<f32>() / n;
        let line = format!(
            "dn window: noise {:.2}, mean {:.3}, p95 {:.3}, dark {:.2}, sigma {:.2}, idle {:.0}%",
            self.noise.unwrap_or(0.0),
            avg(0),
            avg(1),
            avg(2),
            avg(3),
            100.0 * avg(4)
        );
        self.win.clear();
        Some(line)
    }

    /// Every 300 frames, a line of median wall times (ms) for the denoiser's steps; None between.
    pub fn report(&mut self) -> Option<String> {
        if self.times.len() < 300 {
            return None;
        }
        // the net's own times over the frames it ran (an idle frame has none)
        let med = |k: usize| {
            let mut v: Vec<f32> =
                self.times.iter().filter(|t| !(3..6).contains(&k) || t[7] > 0.0).map(|t| t[k]).collect();
            let m = v.len() / 2;
            if v.is_empty() { 0.0 } else { *v.select_nth_unstable_by(m, f32::total_cmp).1 }
        };
        let line = format!(
            "dn ms (median of {}): low band {:.2}, wait for net {:.2}, correction {:.2}; net thread (frames it ran): copy in {:.2}, infer {:.2}, copy out {:.2}; restarts (light changes) {}; noise {:.2}, sigma {:.2} (median, codes), idle {:.0}%, on/off switches {}",
            self.times.len(),
            med(0),
            med(1),
            med(2),
            med(3),
            med(4),
            med(5),
            self.resets,
            med(6),
            med(7),
            100.0 * self.times.iter().filter(|t| t[7] == 0.0).count() as f32 / self.times.len() as f32,
            self.switches
        );
        self.times.clear();
        self.switches = 0;
        Some(line)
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

/// The dark weight's ramp: none at a low-band green mean of `DARK_FROM` and above, full at `DARK_FULL` and below.
const DARK_FROM: f32 = 0.30;
const DARK_FULL: f32 = 0.15;

/// The low band's green plane: (mean, p95), from every 5th value.
fn green_level(low: &[f32]) -> (f32, f32) {
    let p = DN_W * DN_H;
    let mut g: Vec<f32> = low[p..2 * p].iter().step_by(5).copied().collect();
    let mean = g.iter().sum::<f32>() / g.len() as f32;
    let k = g.len() * 95 / 100;
    (mean, *g.select_nth_unstable_by(k, f32::total_cmp).1)
}

/// The frame-to-frame noise SD of a low band, in code values: the lower quartile of green's absolute change between
/// two frames (every 5th value) over 0.3186 sqrt 2, a Gaussian's. None when the frame moved: motion adds large changes,
/// so the median runs more than 2.3 times the quartile (2.12 for noise alone), and the last estimate is kept.
/// None too for a repeated frame (the camera below 30 fps in the dark): no measurement, not zero noise.
fn temporal_noise(a: &[f32], b: &[f32]) -> Option<f32> {
    let p = DN_W * DN_H;
    let mut d: Vec<f32> = a[p..2 * p].iter().zip(&b[p..2 * p]).step_by(5).map(|(x, y)| (x - y).abs()).collect();
    if d.iter().all(|&x| x == 0.0) {
        return None;
    }
    let (q, mid) = (d.len() / 4, d.len() / 2);
    let med = *d.select_nth_unstable_by(mid, f32::total_cmp).1;
    let quart = *d[..mid].select_nth_unstable_by(q, f32::total_cmp).1;
    (med <= 2.3 * quart).then_some(quart * 255.0 / (0.3186 * std::f32::consts::SQRT_2))
}

/// Scales each `n`-long plane of `buf` (rows of DN_W) by `wt` over the face box's ellipse (1080p box), back to 1 by 1.3
/// times its radius.
fn weigh_face(buf: &mut [f32], n: usize, [x, y, w, h]: [u32; 4], wt: f32) {
    let (cx, cy) = ((x as f32 + w as f32 / 2.0) / 4.0, (y as f32 + h as f32 / 2.0) / 4.0);
    let (rx, ry) = ((w as f32 / 8.0).max(1.0), (h as f32 / 8.0).max(1.0));
    let (y0, y1) = (((cy - 1.3 * ry).floor().max(0.0)) as usize, ((cy + 1.3 * ry).ceil() as usize).min(LH));
    let (x0, x1) = (((cx - 1.3 * rx).floor().max(0.0)) as usize, ((cx + 1.3 * rx).ceil() as usize).min(DN_W));
    for ly in y0..y1 {
        for lx in x0..x1 {
            let r = (((lx as f32 + 0.5 - cx) / rx).powi(2) + ((ly as f32 + 0.5 - cy) / ry).powi(2)).sqrt();
            let k = wt + (1.0 - wt) * ((r - 1.0) / 0.3).clamp(0.0, 1.0);
            for c in 0..buf.len() / n {
                buf[c * n + ly * DN_W + lx] *= k;
            }
        }
    }
}

/// The low band of `nv12` as planar RGB `[3][DN_H][DN_W]`, clipped to [0, 1] (the net's range: unclipped, its
/// output clips a bright window and the change there is a large false darkening).
pub fn low_rgb(nv12: &[u8], fmt: Nv12Format, out: &mut [f32]) {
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

/// The net's change (`den - inp`, planar RGB low band in [0, 1]) as the correction `Nv12In::set_delta` adds: planar
/// RGB `[3][LH][DN_W]` in code values. Each channel's median change is taken out first: noise is zero-mean, the net
/// shifts whole frames a little, and a median (not a mean) keeps a large change in a small area (a clipped window)
/// from shifting everything else.
fn delta_rgb(inp: &[f32], den: &[f32], out: &mut [f32]) {
    let (p, n) = (DN_W * DN_H, DN_W * LH);
    for c in 0..3 {
        let o = &mut out[c * n..(c + 1) * n];
        for ((o, d), i) in o.iter_mut().zip(&den[c * p..c * p + n]).zip(&inp[c * p..c * p + n]) {
            *o = (d - i) * 255.0;
        }
        // every 7th value: plenty for a median, a seventh of the cost
        let mut v: Vec<f32> = o.iter().step_by(7).copied().collect();
        let mid = v.len() / 2;
        let m = *v.select_nth_unstable_by(mid, f32::total_cmp).1;
        o.iter_mut().for_each(|x| *x -= m);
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
    fn green_level_and_dark_ramp() {
        let p = DN_W * DN_H;
        let mut low = vec![0.5; DN_LEN];
        low[p..2 * p].iter_mut().enumerate().for_each(|(i, v)| *v = if i % 10 < 5 { 0.1 } else { 0.2 });
        let (mean, p95) = green_level(&low);
        assert!((mean - 0.15).abs() < 0.01 && (p95 - 0.2).abs() < 1e-6, "{mean} {p95}");
        // the ramp: none from DARK_FROM up, full from DARK_FULL down
        let w = |m: f32| ((DARK_FROM - m) / (DARK_FROM - DARK_FULL)).clamp(0.0, 1.0);
        // a repeated frame is no noise reading
        assert_eq!(temporal_noise(&low, &low), None);
        assert!(w(0.5) == 0.0 && w(0.1) == 1.0 && (w(0.225) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn low_band_round_trips_colour() {
        let n = DN_W * LH;
        let mut d = vec![0.0; 3 * n];
        for fmt in [Nv12Format::BT709_FULL, Nv12Format::BT601_STUDIO] {
            let mut out = vec![0.0; DN_LEN];
            low_rgb(&frame(128, 128, 128), fmt, &mut out);
            // neutral grey: R = G = B
            let p = DN_W * DN_H;
            assert!((out[0] - out[p]).abs() < 1e-5 && (out[0] - out[2 * p]).abs() < 1e-5, "{fmt:?}");
            // a coloured frame: no correction when the net changes nothing
            low_rgb(&frame(90, 100, 170), fmt, &mut out);
            delta_rgb(&out, &out, &mut d);
            assert!(d.iter().all(|&v| v == 0.0), "{fmt:?}");
            // a uniform lift is all median: taken out
            let lifted: Vec<f32> = out.iter().map(|v| v + 10.0 / 255.0).collect();
            delta_rgb(&out, &lifted, &mut d);
            assert!(d.iter().all(|&v| v.abs() < 1e-3), "{fmt:?}");
            // the left quarter lifted by 10: +10 there in every channel, the rest untouched (a median, not a mean)
            let left: Vec<f32> =
                out.iter().enumerate().map(|(i, v)| v + if i % DN_W < DN_W / 4 { 10.0 / 255.0 } else { 0.0 }).collect();
            delta_rgb(&out, &left, &mut d);
            for c in 0..3 {
                assert!(
                    (d[c * n + 100 * DN_W + 10] - 10.0).abs() < 1e-3 && d[c * n + 100 * DN_W + 300].abs() < 1e-3,
                    "{fmt:?} {c}"
                );
            }
        }
    }

    #[test]
    fn noise_and_face_weight() {
        let p = DN_W * DN_H;
        // Gaussian noise of SD 2 codes on green: about 2
        let mut seed = 1u64;
        let mut gauss = || {
            let mut u = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
            };
            ((-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
        };
        let a: Vec<f32> = (0..DN_LEN).map(|_| 0.5 + 2.0 / 255.0 * gauss()).collect();
        let b: Vec<f32> = (0..DN_LEN).map(|_| 0.5 + 2.0 / 255.0 * gauss()).collect();
        let n = temporal_noise(&a, &b).unwrap();
        assert!((n - 2.0).abs() < 0.1, "{n}");
        // a move over a third of the frame: no estimate (the last is kept)
        let moved: Vec<f32> =
            b.iter().enumerate().map(|(i, v)| v + if i % DN_W < DN_W / 3 { 0.1 } else { 0.0 }).collect();
        assert_eq!(temporal_noise(&a, &moved), None);
        let _ = p;
        let n = DN_W * LH;
        let mut d = vec![10.0f32; 3 * n];
        weigh_face(&mut d, n, [800, 400, 320, 400], 0.5);
        // the face centre (240, 150 in the low band) halved, far away untouched
        assert!((d[n + 150 * DN_W + 240] - 5.0).abs() < 1e-4 && d[n + 10 * DN_W + 10] == 10.0);
        // the noise map (one plane): raised by a face lift of 1.2 at the centre only
        let mut m = vec![1.0f32; DN_W * DN_H];
        weigh_face(&mut m, DN_W * DN_H, [800, 400, 320, 400], 1.2);
        assert!((m[150 * DN_W + 240] - 1.2).abs() < 1e-6 && m[10 * DN_W + 10] == 1.0);
    }

    /// The CPU side's cost per frame (run with --release --ignored --nocapture).
    #[test]
    #[ignore]
    fn cpu_cost() {
        let f = frame(90, 100, 170);
        let (mut d, mut out) = (vec![0.0; 3 * DN_W * LH], vec![0.0; DN_LEN]);
        let t = std::time::Instant::now();
        for _ in 0..20 {
            low_rgb(&f, Nv12Format::BT709_FULL, &mut out);
        }
        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            delta_rgb(&out, &out, &mut d);
        }
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3 / 20.0;
        println!("low band {:.1} ms, correction {:.1} ms a frame", ms(t, t1), ms(t1, std::time::Instant::now()));
    }
}
