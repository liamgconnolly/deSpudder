//! The post-chain's frame state on the GPU, for `PostChain::submit`: the `PostState` EMAs and what the passes after
//! each update read (shaders/post_state.glsl), and `StatePass` (shaders/post_state.comp), which runs the CPU steps of
//! the reference path between its submissions as single-workgroup passes in f32.

use crate::{LookParams, PostState, shaders};
use cv_gpu::{Bind, Buffer, Cmd, Gpu, Hist, Pipeline, Res, push_u32, spirv_words};

/// Word offsets of post_state.glsl's `PostStateBuf`.
const EXPOSURE: usize = 2;
const BP: usize = 4;
/// Bytes of the state buffer.
pub(crate) const STATE_BYTES: usize = 8 * 4;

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
    /// Into the GPU state layout (the EMAs only).
    pub(crate) fn store(&self, m: &mut [u8]) {
        put_opt(m, EXPOSURE, self.exposure);
        put_opt(m, BP, self.bp);
    }

    /// From the GPU state layout.
    pub(crate) fn load(m: &[u8]) -> PostState {
        PostState { exposure: opt(m, EXPOSURE), bp: opt(m, BP) }
    }
}

/// post_state.comp: step 0 (`record_exposure`) after the anchor's statistics, step 1 (`record_toe`) after the tone
/// pass.
pub(crate) struct StatePass {
    pipe: Pipeline,
}

impl StatePass {
    pub(crate) fn new(gpu: &Gpu) -> anyhow::Result<StatePass> {
        Ok(StatePass { pipe: gpu.pipeline(&spirv_words(shaders::POST_STATE), &[Bind::StorageBuffer; 2], 3 * 4)? })
    }

    /// The anchor's p95 and the exposure.
    pub(crate) fn record_exposure<'a>(&'a self, cmd: &mut Cmd<'a>, anchor: &'a Hist, state: &'a Buffer, look: &LookParams) {
        let push = [0, (look.anchor_target as f32).to_bits(), (look.anchor_floor as f32).to_bits()];
        cmd.dispatch(&self.pipe, &[Res::Buffer(anchor.buffer()), Res::Buffer(state)], push_u32(&push), [1, 1, 1]);
    }

    /// The toe's percentile, its black point and b, b_eff.
    pub(crate) fn record_toe<'a>(&'a self, cmd: &mut Cmd<'a>, toe: &'a Hist, state: &'a Buffer) {
        cmd.dispatch(&self.pipe, &[Res::Buffer(toe.buffer()), Res::Buffer(state)], push_u32(&[1, 0, 0]), [1, 1, 1]);
    }
}
