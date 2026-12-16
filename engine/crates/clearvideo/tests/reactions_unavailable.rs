//! An invalid atlas disables reactions only: the enhanced bytes and resident dispatches are unchanged.

mod common;
use clearvideo::look::{Look, Reactions};
use clearvideo::state::BackgroundState;
use common::{Replay, frames};
use cv_gpu::Gpu;
use std::io::sink;

#[test]
fn invalid_atlas_is_unavailable_and_does_not_change_enhancement() {
    let missing = std::env::temp_dir().join(format!("clearvideo-invalid-atlas-{}", std::process::id()));
    std::fs::write(&missing, b"invalid atlas").unwrap();
    // SAFETY: this binary has one test and has not started any worker yet.
    unsafe { std::env::set_var("CLEARVIDEO_REACTIONS_ATLAS", &missing) };
    let gpu = Gpu::new().unwrap();
    let packets = frames(&gpu, 8);
    let mut off = Replay::new(&gpu);
    assert!(matches!(off.pipe.reactions_state(), BackgroundState::Unavailable(e) if e.contains("atlas")));
    let mut baseline = Vec::new();
    for (i, frame) in packets.iter().take(4).enumerate() {
        off.frame(&gpu, i, frame, &mut baseline, &mut sink());
    }
    off.pipe.reset();
    off.pipe.set_look(&Look { reactions: Reactions::On, ..Look::default() });
    off.pipe.settle();
    assert!(matches!(off.pipe.reactions_state(), BackgroundState::Unavailable(_)));
    let mut reacted = Vec::new();
    for (i, frame) in packets.iter().take(4).enumerate() {
        off.frame(&gpu, i, frame, &mut reacted, &mut sink());
        assert!(!off.pipe.npu_down());
        assert!(!off.pipe.scalars().unwrap().hands.unwrap().sampled);
    }
    assert!(reacted == baseline, "unavailable hands must not change enhanced bytes");
    std::fs::remove_file(missing).unwrap();
}
