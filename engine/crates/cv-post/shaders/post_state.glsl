// The post-chain's frame state on the GPU (src/state.rs): written by post_state.comp, read by the passes after it in
// the same submission (`PostChain::submit`) and by the host after the wait. The including shader defines
// POST_STATE_BIND. b and b_eff come first: toe.glsl's `ToeState` reads them as a buffer of their own.

layout(binding = POST_STATE_BIND, std430) buffer PostStateBuf {
    float b;            // the toe's black point min(bp, 0.6 pivot) and its b_eff (toe.glsl)
    float b_eff;
    float exposure;     // PostState::exposure, has_exposure: Some
    uint has_exposure;
    float bp;           // PostState::bp
    uint has_bp;
    float anchor_p95;   // the anchor's linear-luma p95 and the toe's 0.5th luma percentile
    float toe_pct;
    float lift[4];      // the log gain each face slot applies (the ramp of a fading face applied) and the lit slots,
    uint lit;           // bit i: slot i applies lift[i] (facetone.glsl `lit`)
    float log_gain[4];  // PostState::log_gain, has_log_gain bit i: Some
    uint has_log_gain;
    float median[4];    // the face-core medians measured this frame, has_median bit i: Some
    uint has_median;
} st;
