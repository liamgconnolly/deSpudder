//! The hands nets' inputs and the decode of their outputs into a tracker sample.
use super::*;
use crate::hands::{Hand, Palm, SamplePlan, decode_landmarks, decode_palms, palm_coeffs};
use cv_pre::{HAND_INPUT_BYTES, PALM_INPUT_BYTES};

/// The sampled hand inputs the pre-chain writes: the palm detector's letterbox and up to two landmark crops.
pub(super) struct Inputs {
    pub palm: Buffer,
    pub crops: [Buffer; 2],
}

impl Inputs {
    pub fn new(gpu: &Gpu) -> Result<Inputs> {
        let crop = || gpu.buffer(HAND_INPUT_BYTES, Mem::Readback);
        Ok(Inputs { palm: gpu.buffer(PALM_INPUT_BYTES, Mem::Readback)?, crops: [crop()?, crop()?] })
    }
}

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub palms: [Option<Palm>; 2],
    pub hands: [Option<Hand>; 2],
    pub palm_ms: Option<f32>,
    pub landmark_ms: [Option<f32>; 2],
}

/// The decoded hands of a sampled frame whose nets ran in `ms` (one wait for all of the frame's nets).
pub(super) fn sample(plan: SamplePlan, nets: &Outputs, ms: f32) -> Sample {
    let mut s = Sample::default();
    if plan.search {
        s.palms = decode_palms(&nets.palm_boxes, &nets.palm_logits, palm_coeffs(WIDTH, HEIGHT));
        s.palm_ms = Some(ms);
    }
    for (i, crop) in plan.crops().iter().enumerate() {
        let raw = &nets.landmarks[i];
        s.hands[i] = Some(decode_landmarks(&raw.points, raw.presence, crop.coeffs));
        s.landmark_ms[i] = Some(ms);
    }
    s
}

#[derive(Clone, Copy)]
pub(super) struct Pending {
    pub frame: u64,
    pub t: u64,
    pub plan: SamplePlan,
    pub faces: Faces,
}

pub(super) fn complete(
    tracker: &mut crate::hands::Tracker,
    scalars: &mut HandsScalars,
    pending: Pending,
    sample: Option<Sample>,
) -> Result<()> {
    let Pending { frame, t, plan, faces } = pending;
    scalars.observed_frame = Some(frame);
    scalars.observed_plan = Some(plan);
    scalars.faces = faces;
    let mut rects = [[0.0; 4]; FACE_SLOTS];
    for (dst, face) in rects.iter_mut().zip(faces.as_slice()) {
        *dst = face.rect.map(f64::from);
    }
    if let Some(s) = sample {
        let mut palms = [Palm::default(); 2];
        let mut n = 0;
        for palm in s.palms.into_iter().flatten() {
            palms[n] = palm;
            n += 1;
        }
        let empty = Hand { points: [[0.0; 3]; 21], presence: 0.0 };
        let mut obs = [(0, &empty); 2];
        let mut m = 0;
        for (i, hand) in s.hands.iter().enumerate() {
            if let Some(hand) = hand {
                obs[m] = (plan.crops[i].id, hand);
                m += 1;
                scalars.presence[i] = Some(hand.presence);
                scalars.gesture[i] = crate::hands::gesture(&hand.points);
            }
        }
        scalars.event = tracker.update(t, &palms[..n], &obs[..m], &rects[..faces.len()], false)?;
        scalars.palm_ms = s.palm_ms;
        scalars.landmark_ms = s.landmark_ms;
    } else {
        tracker.update(t, &[], &[], &rects[..faces.len()], true)?;
    }
    scalars.tracks = [None; 2];
    for (dst, src) in scalars.tracks.iter_mut().zip(tracker.tracks()) {
        *dst = Some(*src);
    }
    Ok(())
}

/// Fixed slots, source-time age, and an event-derived seed: replay never depends on worker or wall-clock timing.
#[derive(Default)]
pub(super) struct Effects([Option<crate::hands::Reaction>; cv_post::REACTION_SLOTS]);

impl Effects {
    pub fn frame(&mut self, t: u64, event: Option<crate::hands::Reaction>) -> ([cv_post::Reaction; 2], usize) {
        for slot in &mut self.0 {
            if slot.is_some_and(|e| t.saturating_sub(e.t) as f64 * 1e-9 >= f64::from(cv_post::REACTION_DURATION_S)) {
                *slot = None;
            }
        }
        if let Some(event) = event {
            let slot = self
                .0
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| usize::from(self.0[1].unwrap().t < self.0[0].unwrap().t));
            self.0[slot] = Some(event);
        }
        let mut out =
            [cv_post::Reaction { kind: cv_post::ReactionKind::ThumbsUp, anchor_px: [0.0; 2], age_s: 0.0, seed: 0 }; 2];
        let mut n = 0;
        for e in self.0.iter().flatten() {
            use crate::hands::ReactionKind as H;
            use cv_post::ReactionKind as P;
            let kind = match e.kind {
                H::ThumbsUp => P::ThumbsUp,
                H::ThumbsDown => P::ThumbsDown,
                H::Balloons => P::Balloons,
                H::Fireworks => P::Fireworks,
                H::Rain => P::Rain,
                H::Confetti => P::Confetti,
                H::Hearts => P::Hearts,
                H::Lasers => P::Lasers,
            };
            let mut seed = e.t ^ ((e.kind as u64) << 56);
            seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
            out[n] = cv_post::Reaction {
                kind,
                anchor_px: [e.x as f32, e.y as f32],
                age_s: t.saturating_sub(e.t) as f32 * 1e-9,
                seed: (seed ^ (seed >> 31)) as u32,
            };
            n += 1;
        }
        (out, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hands::{Reaction, ReactionKind};

    #[test]
    fn effects_age_expire_and_keep_their_seed_when_slots_change() {
        let event = Reaction { kind: ReactionKind::Hearts, x: 123.25, y: 456.5, t: 1_000_000_000 };
        let mut effects = Effects::default();
        let (first, n) = effects.frame(event.t, Some(event));
        assert_eq!(n, 1);
        assert_eq!(first[0].anchor_px, [123.25, 456.5]);
        let (aged, n) = effects.frame(event.t + 500_000_000, None);
        assert_eq!(n, 1);
        assert_eq!((aged[0].age_s, aged[0].seed), (0.5, first[0].seed));
        let second = Reaction { t: event.t + 1_000_000_000, ..event };
        assert_eq!(effects.frame(second.t, Some(second)).1, 2);
        let (survivor, n) = effects.frame(event.t + 2_500_000_000, None);
        assert_eq!(n, 1);
        assert_eq!(survivor[0].age_s, 1.5);
        let mut replay = Effects::default();
        assert_eq!(replay.frame(second.t, Some(second)).0[0].seed, survivor[0].seed);
        assert_eq!(effects.frame(second.t + 2_500_000_000, None).1, 0);
    }
}
