//! AE1: the engine's own auto exposure, ported from the Raspberry Pi AGC in libcamera
//! (src/ipa/rpi/controller/rpi/agc_channel.cpp, BSD-2-Clause, Raspberry Pi Ltd): its logic, not its code.
//!
//! Like the AGC, the gain wanted is the one that brings the metered mean luma (linear) to a target (0.16, its
//! default), with the face weighted in, found iteratively since clipped pixels stop getting brighter; then two
//! histogram constraints on the top 2% of the frame (its "highlight" mode): their inter-quantile mean (linear) at most
//! 0.8 (upper bound: highlights are not blown) and at least 0.5 (lower bound). Unlike the AGC, the webcam only has
//! whole stops (IAMCameraControl Exposure, log2 s) and no analogue gain, and Liam wants no smoothing ("quickly find
//! the right exposure and keep it there"): the gain is turned into whole stops and set at once; once a search lands
//! it holds, and only a gain over a wide band (half a stop darker, or 1.5 stops brighter) for 5 s searches again.
//!
//! The levels are the camera's processed output: a wall clipped at the sensor sits flat at the camera's white, which
//! may be under 255, so levels are taken against the brightest code seen this session (at least 230), and the
//! highlight constraint reads a quantile, not a share at one code.
//!
//! The metering is the 256-bin raw-frame luma histogram the caller already builds (every 4th row and column) and the
//! face core's mean: a few scalar operations a frame on top. The camera is only written on a change.

/// The metering's knobs (live settings `ae_clip`, `ae_max`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeParams {
    /// The share of the frame (%) allowed at the camera's white (lamps, speculars: left out of the highlight bound);
    /// over it, never brighter.
    pub clip_pct: f32,
    /// The longest and shortest exposure (log2 s); -5 (31 ms) keeps 30 fps.
    pub max: i32,
    pub min: i32,
}

impl Default for AeParams {
    fn default() -> AeParams {
        AeParams { clip_pct: 1.0, max: -5, min: -12 }
    }
}

/// The AGC's mean target (linear) and its highlight constraints on the top 2% (quantiles 0.98..1).
const Y_TARGET: f32 = 0.16;
const Q_LO: f32 = 0.98;
const HI_UPPER: f32 = 0.8;
const HI_LOWER: f32 = 0.5;
/// The face's weight in the metered mean, when there is one.
const FACE_WEIGHT: f32 = 0.5;
/// Frames for a new exposure to reach the metered frames (the sensor takes 1-3, the denoiser delays 3).
const SETTLE_FRAMES: u32 = 8;
/// While holding: frames (5 s) the gain must stay outside the band before a new search.
const CHANGE_FRAMES: u32 = 150;
/// The camera's white is at least this code (full range).
const MIN_WHITE: f32 = 230.0;

fn lin(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[derive(Debug)]
pub struct Ae {
    pub params: AeParams,
    /// The exposure asked for last (log2 s).
    pub exp: i32,
    /// The camera's white (code value): the brightest seen this session.
    white: f32,
    /// Frames left before the last change shows; 0: settled.
    settle: u32,
    /// Searching (else holding) and, while holding, frames in a row outside the band.
    searching: bool,
    changed: u32,
    /// Changes asked for, the last frame's share at white (%) and its wanted gain (stops).
    pub steps: u32,
    pub clipped: f32,
    pub want: f32,
}

impl Ae {
    /// Starts a search from the camera's current exposure `now`; returns the controller and the exposure to set first
    /// (manual mode, inside [min, max]).
    pub fn new(now: i32, params: AeParams) -> (Ae, i32) {
        let exp = now.clamp(params.min, params.max);
        let ae = Ae {
            params,
            exp,
            white: 0.0,
            settle: SETTLE_FRAMES,
            searching: true,
            changed: 0,
            steps: 0,
            clipped: 0.0,
            want: 0.0,
        };
        (ae, exp)
    }

    /// A change asked for and not yet in the frames (the denoiser's light-change reset should ignore its jump).
    pub fn stepping(&self) -> bool {
        self.settle > 0
    }

    /// One frame's raw luma histogram (code values; `full`: full range, else studio) and its face core's mean code
    /// value; returns a new exposure to ask the camera for, if any.
    pub fn frame(&mut self, hist: &[u32; 256], full: bool, face: Option<f32>) -> Option<i32> {
        let off = if full { 0.0 } else { 16.0 };
        let top = hist.iter().rposition(|&k| k > 0).unwrap_or(255) as f32;
        self.white = self.white.max(top).max(off + (MIN_WHITE - off) * if full { 1.0 } else { 219.0 / 255.0 });
        let y = |code: f32| lin((code - off) / (self.white - off));
        let n = hist.iter().sum::<u32>().max(1) as f32;
        let at_white =
            hist.iter().enumerate().filter(|(c, _)| *c as f32 >= self.white - 2.0).map(|(_, k)| *k).sum::<u32>();
        self.clipped = 100.0 * at_white as f32 / n;
        if self.settle > 0 {
            self.settle -= 1;
            return None;
        }
        // the AGC's mean: iterate, since saturated pixels stop at 1
        let mean = |g: f32| {
            let frame = hist.iter().enumerate().map(|(c, k)| (y(c as f32) * g).min(1.0) * *k as f32).sum::<f32>() / n;
            face.map_or(frame, |m| (1.0 - FACE_WEIGHT) * frame + FACE_WEIGHT * (y(m) * g).min(1.0))
        };
        let mut gain = 1.0f32;
        for _ in 0..8 {
            let extra = (Y_TARGET / (mean(gain) + 0.001)).min(10.0);
            gain *= extra;
            if (extra - 1.0).abs() < 0.01 {
                break;
            }
        }
        // the top 2%'s inter-quantile mean: at least HI_LOWER, at most HI_UPPER
        // up to ae_clip % at white (a lamp, a specular) may clip: left out of the highlight bound
        let allowed = if self.clipped <= self.params.clip_pct { at_white } else { 0 };
        let iqm = top_mean(hist, Q_LO, allowed, &y);
        gain = gain.max(HI_LOWER / iqm.max(1e-4)).min(HI_UPPER / iqm.max(1e-4));
        if self.clipped > self.params.clip_pct {
            gain = gain.min(0.99); // at white over the limit: never brighter
        }
        self.want = gain.log2();
        let blown = iqm > HI_UPPER || self.clipped > self.params.clip_pct;
        if !self.searching {
            let out = self.want < -0.5 || (blown && self.want < -0.1) || self.want >= 1.5;
            self.changed = if out { self.changed + 1 } else { 0 };
            if self.changed < CHANGE_FRAMES {
                return None;
            }
            (self.searching, self.changed) = (true, 0);
        }
        // whole stops: darker when the mean is over by more than half a stop, or by any whole stop's worth once the
        // highlights pass their bound (a blown wall); brighter only by whole stops that stay at or under the gain
        let d = if self.want < -0.5 || (blown && self.want < -0.1) {
            self.want.floor() as i32
        } else {
            self.want.floor().max(0.0) as i32
        };
        let next = (self.exp + d).clamp(self.params.min, self.params.max);
        if next == self.exp {
            self.searching = false;
            return None;
        }
        (self.exp, self.settle) = (next, SETTLE_FRAMES);
        self.steps += 1;
        Some(next)
    }
}

/// The mean of `y` over the samples between quantile `q` and the top (the AGC's inter-quantile mean).
/// The first `skip` samples from the top are left out (a lamp or a specular highlight allowed to clip).
fn top_mean(hist: &[u32; 256], q: f32, skip: u32, y: &dyn Fn(f32) -> f32) -> f32 {
    let n = hist.iter().sum::<u32>().saturating_sub(skip);
    let mut left = (n as f32 * (1.0 - q)).ceil().max(1.0) as u32;
    let (mut s, mut k, mut skip) = (0.0, 0u32, skip);
    for c in (0..256).rev() {
        let pass = hist[c].min(skip);
        skip -= pass;
        let take = (hist[c] - pass).min(left);
        s += y(c as f32) * take as f32;
        k += take;
        left -= take;
        if left == 0 {
            break;
        }
    }
    if k == 0 { 0.0 } else { s / k as f32 }
}

/// The histogram `Ae::frame` takes, of a tight luma plane `w` wide: every 4th pixel of every 4th row.
pub fn luma_hist(y: &[u8], w: usize) -> [u32; 256] {
    let mut hist = [0u32; 256];
    for row in y.chunks_exact(w).step_by(4) {
        for &v in row.iter().step_by(4) {
            hist[v as usize] += 1;
        }
    }
    hist
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;

    /// A frame at `level` with its top `rows` at `bright`.
    fn hist(level: u8, rows: usize, bright: u8) -> [u32; 256] {
        let mut y = vec![level; W * 64];
        y[..W * rows].fill(bright);
        luma_hist(&y, W)
    }

    /// Runs frames until `ae` asks for something (or `max` frames).
    fn run(ae: &mut Ae, h: &[u32; 256], face: Option<f32>, max: usize) -> Option<i32> {
        (0..max).find_map(|_| ae.frame(h, true, face))
    }

    #[test]
    fn a_wall_flat_under_255_counts_as_blown() {
        // the camera's white is 240 here: a quarter of the frame sits flat there
        let (mut ae, first) = Ae::new(-5, AeParams::default());
        assert_eq!(first, -5);
        assert_eq!(run(&mut ae, &hist(120, 16, 240), None, 20), Some(-6));
        assert!(ae.clipped > 20.0, "{}", ae.clipped);
    }

    #[test]
    fn finds_the_exposure_then_holds_it() {
        let (mut ae, _) = Ae::new(-5, AeParams::default());
        assert_eq!(run(&mut ae, &hist(120, 16, 250), None, 20), Some(-6));
        // the wall comes back under white (top 2% at 200: about 0.6 linear) and the room is grey: it lands
        assert_eq!(run(&mut ae, &hist(80, 16, 200), None, 20), None);
        // a brief change does nothing; 5 s of a blown wall searches again
        assert_eq!(run(&mut ae, &hist(80, 16, 250), None, 100), None);
        assert_eq!(run(&mut ae, &hist(80, 16, 200), None, 5), None);
        assert_eq!(run(&mut ae, &hist(80, 16, 250), None, 170), Some(-7));
    }

    #[test]
    fn a_dark_scene_jumps_straight_up() {
        // grey 30 (about 0.013 linear) and nothing bright: several stops up at once, capped at max, then holds
        let (mut ae, first) = Ae::new(-10, AeParams::default());
        assert_eq!(first, -10);
        assert_eq!(run(&mut ae, &hist(30, 0, 30), None, 20), Some(-5));
        assert_eq!(run(&mut ae, &hist(90, 0, 90), None, 300), None);
    }

    #[test]
    fn a_dim_room_with_a_small_lamp_still_brightens() {
        // grey 40 with 0.8% of the frame at white (a lamp): the lamp may clip, the room comes up
        let mut y = vec![40u8; W * 64];
        y[..8].fill(255); // 2 of the 256 samples: 0.8%
        let h = luma_hist(&y, W);
        let (mut ae, _) = Ae::new(-9, AeParams::default());
        assert!(run(&mut ae, &h, None, 20).is_some_and(|e| e > -9), "want {}", ae.want);
    }
}
