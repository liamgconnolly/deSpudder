//! Hands must preserve mask age in every background schedule, including live rate/on/off changes.

mod common;
use clearvideo::look::{BackgroundMode, Look, Reactions, Segmentation, SegmentationTiming};
use clearvideo::state::BackgroundState;
use common::{Replay, frames};
use cv_gpu::Gpu;
use std::io::sink;

#[test]
fn hand_samples_preserve_background_schedule_and_live_look_changes() {
    let gpu = Gpu::new().unwrap();
    let packets = frames(&gpu, 8);
    let mut off = Replay::new(&gpu);
    if let BackgroundState::Unavailable(reason) = off.pipe.reactions_state() {
        eprintln!("SKIP: hands unavailable: {reason}");
        return;
    }
    let has_seg = off.pipe.background_state() == BackgroundState::Available;
    let mut index = 0;
    for (mode, rate, timing) in [
        (BackgroundMode::Off, Segmentation::Full, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Full, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Full, SegmentationTiming::Current),
        (BackgroundMode::Blur, Segmentation::Light, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Light, SegmentationTiming::Current),
    ] {
        let mut look = Look {
            background: mode,
            segmentation: rate,
            segmentation_timing: timing,
            reactions: Reactions::On,
            ..Look::default()
        };
        off.pipe.reset();
        off.pipe.set_look(&look);
        off.pipe.settle();
        let (mut latest, mut pending) = (None, None);
        let mut samples = 0;
        for j in 0..32 {
            if j == 8 {
                look.reactions_rate = toml::from_str::<Look>("reactions_rate = 15").unwrap().reactions_rate;
                off.pipe.set_look(&look);
            }
            off.frame(&gpu, index, &packets[index % packets.len()], &mut sink(), &mut sink());
            let s = off.pipe.scalars().unwrap();
            let hands = s.hands.unwrap();
            samples += usize::from(hands.sampled);
            if j == 0 || j == 8 {
                assert!(hands.sampled, "new stream or rate must sample immediately");
            }
            assert!(!off.pipe.npu_down());
            if mode != BackgroundMode::Off && has_seg {
                if let Some(p) = pending.take() {
                    latest = Some(p);
                }
                let segment = rate == Segmentation::Full || s.detection.is_some();
                if segment {
                    match timing {
                        SegmentationTiming::Previous => pending = Some(index as u64),
                        SegmentationTiming::Current => latest = Some(index as u64),
                    }
                }
                let expected = latest.map(|f| (f, index as u64 - f));
                assert_eq!(s.background.unwrap().mask, expected, "{rate:?}/{timing:?}, frame {index}");
            }
            index += 1;
        }
        assert!(samples >= 2);
        look.reactions = Reactions::Off;
        off.pipe.set_look(&look);
        off.frame(&gpu, index, &packets[0], &mut sink(), &mut sink());
        index += 1;
        assert!(off.pipe.scalars().unwrap().hands.is_none());
        assert_eq!(off.pipe.reactions_state(), BackgroundState::Available);
    }
}
