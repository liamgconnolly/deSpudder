//! The post-chain's frame state on the GPU, for `PostChain::submit`: the `PostState` EMAs and what the passes after
//! each update read (shaders/post_state.glsl), and `StatePass` (shaders/post_state.comp), which runs the CPU steps of
//! the reference path between its submissions as single-workgroup passes in f32.

use crate::{FACE_SLOTS, LookParams, PostState, shaders};
use cv_gpu::{Bind, Buffer, Cmd, Gpu, Hist, Pipeline, Res, push_u32, spirv_words};

/// Word offsets of post_state.glsl's `PostStateBuf`.
const EXPOSURE: usize = 2;
const BP: usize = 4;
const LIFT: usize = 8;
const LIT: usize = 12;
const LOG_GAIN: usize = 13;
const HAS_LOG_GAIN: usize = 17;
const MEDIAN: usize = 18;
const HAS_MEDIAN: usize = 22;
/// post_state.comp's push constants.
const PUSH_WORDS: usize = 6;
/// Bytes of the state buffer.
pub(crate) const STATE_BYTES: usize = 23 * 4;

fn word(m: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap())
}

fn put(m: &mut [u8], i: usize, v: u32) {
    m[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}

/// An `Option<f32>` as its value and, in the next word, a flag (None: 0 and 0).
fn put_opt(m: &mut [u8], at: usize, v: Option<f32>) {
    put(m, at, v.unwrap_or(0.0).to_bits());
    put(m, at + 1, v.is_some() as u32);
}

fn opt(m: &[u8], at: usize) -> Option<f32> {
    (word(m, at + 1) != 0).then(|| f32::from_bits(word(m, at)))
}

impl PostState {
    /// Into the GPU state layout: the EMAs, and the face lift of the slots that are not measured this frame (`lift`,
    /// None: not lit; the measured slots' lift is written by `StatePass::record_face`). No median yet.
    pub(crate) fn store(&self, m: &mut [u8], lift: [Option<f32>; FACE_SLOTS]) {
        put_opt(m, EXPOSURE, self.exposure);
        put_opt(m, BP, self.bp);
        let bits =
            |v: [Option<f32>; FACE_SLOTS]| v.iter().enumerate().fold(0, |b, (i, g)| b | (g.is_some() as u32) << i);
        for (i, (g, lg)) in lift.iter().zip(self.log_gain).enumerate() {
            put(m, LIFT + i, g.unwrap_or(0.0).to_bits());
            put(m, LOG_GAIN + i, lg.unwrap_or(0.0).to_bits());
        }
        put(m, LIT, bits(lift));
        put(m, HAS_LOG_GAIN, bits(self.log_gain));
        put(m, HAS_MEDIAN, 0);
    }

    /// From the GPU state layout, and the face-core medians measured this frame.
    pub(crate) fn load(m: &[u8]) -> (PostState, [Option<f32>; FACE_SLOTS]) {
        let slot =
            |at: usize, has: usize, i: usize| (word(m, has) >> i & 1 != 0).then(|| f32::from_bits(word(m, at + i)));
        let state = PostState {
            log_gain: std::array::from_fn(|i| slot(LOG_GAIN, HAS_LOG_GAIN, i)),
            exposure: opt(m, EXPOSURE),
            bp: opt(m, BP),
        };
        (state, std::array::from_fn(|i| slot(MEDIAN, HAS_MEDIAN, i)))
    }
}

/// post_state.comp: step 0 (`record_exposure`) after the anchor's statistics, step 2 (`record_face`) after it for
/// each measured face slot, step 1 (`record_toe`) after the tone pass.
pub(crate) struct StatePass {
    pipe: Pipeline,
}

impl StatePass {
    pub(crate) fn new(gpu: &Gpu) -> anyhow::Result<StatePass> {
        Ok(StatePass { pipe: gpu.pipeline(&spirv_words(shaders::POST_STATE), &[Bind::StorageBuffer; 2], PUSH_WORDS as u32 * 4)? })
    }

    /// The anchor's p95 and the exposure.
    pub(crate) fn record_exposure<'a>(&'a self, cmd: &mut Cmd<'a>, anchor: &'a Hist, state: &'a Buffer, look: &LookParams) {
        let push = [0, (look.anchor_target as f32).to_bits(), (look.anchor_floor as f32).to_bits(), 0, 0, 0];
        cmd.dispatch(&self.pipe, &[Res::Buffer(anchor.buffer()), Res::Buffer(state)], push_u32(&push), [1, 1, 1]);
    }

    /// Face slot `slot`'s median (of `face`, its face-core histogram) and log gain, toward `face_target` (linear) with
    /// the largest gain `ln_max_gain` (its log).
    pub(crate) fn record_face<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        face: &'a Hist,
        state: &'a Buffer,
        slot: usize,
        face_target: f32,
        ln_max_gain: f32,
    ) {
        let push = [2, 0, 0, slot as u32, face_target.to_bits(), ln_max_gain.to_bits()];
        cmd.dispatch(&self.pipe, &[Res::Buffer(face.buffer()), Res::Buffer(state)], push_u32(&push), [1, 1, 1]);
    }

    /// The toe's percentile, its black point and b, b_eff.
    pub(crate) fn record_toe<'a>(&'a self, cmd: &mut Cmd<'a>, toe: &'a Hist, state: &'a Buffer) {
        cmd.dispatch(&self.pipe, &[Res::Buffer(toe.buffer()), Res::Buffer(state)], push_u32(&[1, 0, 0, 0, 0, 0]), [1, 1, 1]);
    }
}
