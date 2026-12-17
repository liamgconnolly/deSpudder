//! AE1: the engine's own auto exposure. The webcam's exposure (IAMCameraControl Exposure, log2 seconds, a factor of 2
//! a step) is set so the highlights sit just under clipping; the face and shadows are then lifted digitally (tone map,
//! face lift). Each step is hidden: once the frames show it, the input pass applies the inverse gain and eases it out
//! over half a second. The caller owns the camera: this only says which exposure it wants.
//!
//! The metering is a 256-bin histogram of the raw frame's luma, before any engine gain, which the caller already
//! builds for its clip statistics (every 4th row and column), and the face core's mean: a few scalar operations a
//! frame on top. The camera is only written when the step changes.

/// The metering's knobs (live settings `ae_clip`, `ae_max`, `ae_face`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeParams {
    /// The share of the frame (%) allowed at clipping: more steps down, a step up must stay under half of it.
    pub clip_pct: f32,
    /// The longest and shortest exposure (log2 s); -5 (31 ms) keeps 30 fps.
    pub max: i32,
    pub min: i32,
    /// No step down that would leave the face's mean under this (sRGB, 0..1).
    pub face_floor: f32,
}

impl Default for AeParams {
    fn default() -> AeParams {
        AeParams { clip_pct: 0.5, max: -5, min: -12, face_floor: 0.25 }
    }
}

/// Frames over the clip share before a step down, and frames with room before a step up (slow: no hunting).
const OVER_FRAMES: u32 = 6;
const UNDER_FRAMES: u32 = 30;
/// No step within this many frames (3 s) of the last: no flicking between two levels.
const DWELL_FRAMES: u32 = 90;
/// A step not seen in the frames by then is taken as done.
const WAIT_FRAMES: u32 = 10;
/// The hiding gain eases out at this many stops a frame (one stop over 15 frames, 0.5 s).
const EASE: f32 = 1.0 / 15.0;
/// sRGB level at which a pixel counts as clipped.
const CLIP: f32 = 0.98;

fn lin(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn srgb(l: f32) -> f32 {
    if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

#[derive(Debug)]
struct Pending {
    /// Linear factor of the step asked for (0.5: one stop down).
    factor: f32,
    waited: u32,
    mean0: f32,
}

#[derive(Debug)]
pub struct Ae {
    pub params: AeParams,
    /// The exposure asked for last (log2 s).
    pub exp: i32,
    pending: Option<Pending>,
    /// The hiding gain, in stops (0: none).
    log_gain: f32,
    over: u32,
    under: u32,
    /// Frames since the last step was asked for.
    since: u32,
    /// Steps taken, and the last frame's clipped share (%).
    pub steps: u32,
    pub clipped: f32,
}

impl Ae {
    /// Starts from the camera's current exposure `now`; returns the controller and the exposure to set first (manual
    /// mode, inside [min, max]).
    pub fn new(now: i32, params: AeParams) -> (Ae, i32) {
        let exp = now.clamp(params.min, params.max);
        let pending = (exp != now).then(|| Pending { factor: 2f32.powi(exp - now), waited: 0, mean0: -1.0 });
        (Ae { params, exp, pending, log_gain: 0.0, over: 0, under: 0, since: DWELL_FRAMES, steps: 0, clipped: 0.0 }, exp)
    }

    /// A step asked for and not yet seen in the frames (the denoiser's light-change reset should ignore its jump).
    pub fn stepping(&self) -> bool {
        self.pending.is_some()
    }

    /// The input pass's gain for this frame (`Nv12In::set_gain`), linear.
    pub fn gain(&self) -> f32 {
        2f32.powf(self.log_gain)
    }

    /// One frame's raw luma histogram (code values; `full`: full range, else studio) and its face core's mean code
    /// value: eases the gain, and returns a new exposure to ask the camera for, if any.
    pub fn frame(&mut self, hist: &[u32; 256], full: bool, face: Option<f32>) -> Option<i32> {
        let (off, range) = if full { (0.0, 255.0) } else { (16.0, 219.0) };
        let n = hist.iter().sum::<u32>().max(1) as f32;
        let level = |code: usize| (code as f32 - off) / range;
        let share = |from: f32| {
            hist.iter().enumerate().filter(|(c, _)| level(*c) >= from).map(|(_, k)| *k).sum::<u32>() as f32 / n
        };
        let mean = hist.iter().enumerate().map(|(c, k)| level(c) * *k as f32).sum::<f32>() / n;
        self.clipped = 100.0 * share(CLIP);
        self.since = self.since.saturating_add(1);
        // a step in flight: the first frame that shows it gets the full inverse gain
        if let Some(p) = &mut self.pending {
            if p.mean0 < 0.0 {
                p.mean0 = mean;
            }
            p.waited += 1;
            // half the expected change in sRGB (about the 2.2 root of the linear factor), in log
            let half = p.factor.powf(0.5 / 2.2);
            let seen = if p.factor < 1.0 { mean < p.mean0 * half } else { mean > p.mean0 * half };
            if seen || p.waited > WAIT_FRAMES {
                self.log_gain = -p.factor.log2();
                self.pending = None;
            }
            return None;
        }
        self.log_gain =
            if self.log_gain > 0.0 { (self.log_gain - EASE).max(0.0) } else { (self.log_gain + EASE).min(0.0) };
        if self.log_gain != 0.0 {
            return None;
        }
        let limit = self.params.clip_pct / 100.0;
        self.over = if share(CLIP) > limit { self.over + 1 } else { 0 };
        // what one stop up would clip
        self.under = if share(srgb(lin(CLIP) / 2.0)) < limit / 2.0 { self.under + 1 } else { 0 };
        let face_after_down = face.map(|m| srgb(lin(((m - off) / range).clamp(0.0, 1.0)) / 2.0));
        let step = if self.since < DWELL_FRAMES {
            return None;
        } else if self.over >= OVER_FRAMES
            && self.exp > self.params.min
            && face_after_down.is_none_or(|f| f >= self.params.face_floor)
        {
            -1
        } else if self.under >= UNDER_FRAMES && self.exp < self.params.max {
            1
        } else {
            return None;
        };
        self.exp += step;
        self.steps += 1;
        self.since = 0;
        (self.over, self.under) = (0, 0);
        self.pending = Some(Pending { factor: 2f32.powi(step), waited: 0, mean0: mean });
        Some(self.exp)
    }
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

    fn frame(level: u8, clipped_rows: usize) -> Vec<u8> {
        let mut y = vec![level; W * 64];
        y[..W * clipped_rows].fill(255);
        y
    }

    #[test]
    fn steps_down_on_clipping_hides_it_and_steps_back_up() {
        let (mut ae, first) = Ae::new(-4, AeParams::default());
        assert_eq!(first, -5, "capped at -5");
        // the cap's step: seen when the frame darkens, then hidden by the inverse gain
        assert_eq!(ae.frame(&luma_hist(&frame(120, 0), W), true, None), None);
        assert_eq!(ae.frame(&luma_hist(&frame(90, 0), W), true, None), None);
        assert!((ae.gain() - 2.0).abs() < 1e-5);
        for _ in 0..15 {
            ae.frame(&luma_hist(&frame(90, 0), W), true, None);
        }
        assert_eq!(ae.gain(), 1.0, "eased out in 15 frames");
        // a quarter of the frame clipped: down a stop after OVER_FRAMES
        let clipped = luma_hist(&frame(90, 16), W);
        let asks: Vec<_> = (0..OVER_FRAMES).map(|_| ae.frame(&clipped, true, None)).collect();
        assert_eq!(asks.last(), Some(&Some(-6)));
        assert!(asks[..OVER_FRAMES as usize - 1].iter().all(Option::is_none));
        // a dim frame with nothing near clipping: back up after UNDER_FRAMES (step not seen: taken as done by then)
        let dim = luma_hist(&frame(60, 0), W);
        let ups: Vec<_> = (0..300).filter_map(|i| ae.frame(&dim, true, None).map(|e| (i, e))).collect();
        assert_eq!(ups.len(), 1, "up one stop, never past max: {ups:?}");
        assert_eq!(ups[0].1, -5);
        assert!(ups[0].0 + 1 >= DWELL_FRAMES as usize, "not within 3 s of the last step: {ups:?}");
    }

    #[test]
    fn a_dark_face_holds_the_exposure() {
        let (mut ae, _) = Ae::new(-6, AeParams::default());
        let clipped = luma_hist(&frame(40, 16), W);
        assert!(
            (0..20).all(|_| ae.frame(&clipped, true, Some(40.0)).is_none()),
            "face at 40 would fall under the floor"
        );
        assert!((0..20).any(|_| ae.frame(&clipped, true, Some(160.0)).is_some()), "a bright face lets it step down");
    }
}
