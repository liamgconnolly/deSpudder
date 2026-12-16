//! The background runtime through `Pipeline` on synthetic frames, on hardware with the prepared nets
//! (`cv_npu::models_dir`):
//! - the schedule: a frame segments always at the full rate and on the frames with face detection at the light rate;
//!   with `segmentation_timing = "previous"` each frame gets the latest mask from before it (the previous frame's at
//!   the full rate), with "current" a frame that segments gets its own (age 0), and a switch between the two applies
//!   on the next frame; with the background off there is no background record at all; the `background` status is
//!   `available`;
//! - image mode: a missing picture falls back to blur, a `.cvbg` is used once loaded, and its upload holds the
//!   picture's 8-bit values exactly.

mod common;

use clearvideo::look::{BackgroundMode, CVBG_H, CVBG_W, Look, Segmentation, SegmentationTiming, load_cvbg};
use clearvideo::state::BackgroundState;
use common::{Replay, frames};
use cv_gpu::{Gpu, Image, download_rgb};
use serde_json::Value;
use std::io::sink;
use std::ops::Range;
use std::path::PathBuf;

fn blur(segmentation: Segmentation, segmentation_timing: SegmentationTiming) -> Look {
    Look { background: BackgroundMode::Blur, segmentation, segmentation_timing, ..Look::default() }
}

/// A pipeline whose NPU build segments, None (with a message) otherwise.
fn segmenting(gpu: &Gpu) -> Option<Replay> {
    let mut off = Replay::new(gpu);
    if let BackgroundState::Unavailable(reason) = off.pipe.background_state() {
        eprintln!("SKIP: the NPU build cannot segment: {reason}");
        return None;
    }
    Some(off)
}

/// Runs frames `frames` (the synthetic frames, repeated); the scalar records, parsed.
fn run(gpu: &Gpu, off: &mut Replay, packets: &[Image], frames: Range<usize>) -> Vec<Value> {
    let mut json = Vec::new();
    for i in frames {
        off.frame(gpu, i, &packets[i % packets.len()], &mut sink(), &mut json);
    }
    std::str::from_utf8(&json).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// The (source frame, age) of a record's mask; None: no mask.
fn mask(record: &Value) -> Option<(u64, u64)> {
    let m = &record["background"]["mask"];
    (!m.is_null()).then(|| (m["frame"].as_u64().unwrap(), m["age"].as_u64().unwrap()))
}

/// Checks the masks of `records` (frames `first`..) against `look`'s schedule, from `latest` (the last frame that
/// segmented before them): a frame segments at the full rate always, at the light rate when it detects faces; with
/// "previous" it gets the latest mask before its own, with "current" its own. Returns the new latest.
fn check(records: &[Value], first: usize, look: &Look, mut latest: Option<u64>) -> Option<u64> {
    for (i, r) in records.iter().enumerate() {
        let frame = (first + i) as u64;
        let segments = look.segmentation == Segmentation::Full || r["face_detect"] == true;
        if segments && look.segmentation_timing == SegmentationTiming::Current {
            latest = Some(frame);
        }
        assert_eq!(mask(r), latest.map(|s| (s, frame - s)), "{look}: frame {frame}");
        if segments {
            latest = Some(frame);
        }
    }
    latest
}

#[test]
fn masks_follow_the_schedule_at_both_rates_and_timings_and_off_does_nothing() {
    let gpu = Gpu::new().unwrap();
    let packets = frames(&gpu, 8);
    let Some(mut off) = segmenting(&gpu) else { return };
    assert_eq!(off.pipe.background_state(), BackgroundState::Available);

    // Each rate from a stream restart (no mask, detection on the next frame), switched live from "previous" to
    // "current" and back.
    let mut first = 0;
    for rate in [Segmentation::Full, Segmentation::Light] {
        off.pipe.reset();
        let mut latest = None;
        for timing in [SegmentationTiming::Previous, SegmentationTiming::Current, SegmentationTiming::Previous] {
            let look = blur(rate, timing);
            off.pipe.set_look(&look);
            off.pipe.settle();
            let records = run(&gpu, &mut off, &packets, first..first + 20);
            assert!(records.iter().all(|r| r["background"]["fill"] == "blur"), "{look}");
            latest = check(&records, first, &look, latest);
            let detections = records.iter().filter(|r| r["face_detect"] == true).count();
            assert!(detections >= 9, "{look}: {detections} detections in 20 frames, not every second frame");
            if rate == Segmentation::Full {
                assert!(off.pipe.timings().seg_ms.is_some(), "{look}: the last frame uploaded a mask");
            }
            first += 20;
        }
    }

    // Off: no background work and no record of it.
    off.pipe.set_look(&Look::default());
    let plain = run(&gpu, &mut off, &packets, first..first + 4);
    assert!(plain.iter().all(|r| r.get("background").is_none()), "a background record with the background off");
    assert_eq!(off.pipe.timings().seg_ms, None);
}

/// A `.cvbg` file of a picture whose pixel (x, y) is `rgb(x, y)`.
fn cvbg(path: &std::path::Path, rgb: impl Fn(u32, u32) -> [u8; 3]) {
    let mut data = b"CVBG".to_vec();
    data.extend(1u16.to_le_bytes());
    data.extend(0u16.to_le_bytes());
    data.extend(CVBG_W.to_le_bytes());
    data.extend(CVBG_H.to_le_bytes());
    for y in 0..CVBG_H {
        for x in 0..CVBG_W {
            data.extend(rgb(x, y));
            data.push(255);
        }
    }
    std::fs::write(path, data).unwrap();
}

#[test]
fn image_mode_uses_its_picture_once_loaded_and_blur_without_one() {
    let gpu = Gpu::new().unwrap();
    let dir = std::env::temp_dir().join(format!("cv-seg-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let picture = dir.join("0123456789abcdef.cvbg");
    let rgb = |x: u32, y: u32| [(x % 256) as u8, (y % 256) as u8, ((x / 7 + y * 3) % 256) as u8];
    cvbg(&picture, rgb);

    // The upload holds the 8-bit values exactly (k / 255 through the engine's u8 conversion).
    let img = load_cvbg(&gpu, &picture).unwrap();
    let values = download_rgb(&gpu, &img).unwrap();
    let mut bad = 0;
    for (i, px) in values.as_chunks::<3>().0.iter().enumerate() {
        let want = rgb(i as u32 % CVBG_W, i as u32 / CVBG_W);
        bad += (px.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8) != want) as usize;
    }
    assert_eq!(bad, 0, "pixels of the uploaded picture differ from the file's");

    let packets = frames(&gpu, 8);
    let Some(mut off) = segmenting(&gpu) else { return };
    let image = |path: PathBuf| Look { background: BackgroundMode::Image, background_image: path, ..Look::default() };
    off.pipe.set_look(&image(dir.join("missing.cvbg")));
    off.pipe.settle();
    let missing = run(&gpu, &mut off, &packets, 0..2);
    assert!(missing.iter().all(|r| r["background"]["fill"] == "blur"), "a missing picture must fall back to blur");
    off.pipe.set_look(&image(picture));
    off.pipe.settle();
    let loaded = run(&gpu, &mut off, &packets, 2..4);
    assert!(loaded.iter().all(|r| r["background"]["fill"] == "image"), "the loaded picture must be used");
    assert!(loaded.iter().all(|r| mask(r).is_some()), "the masks carry over a change of fill");
    std::fs::remove_dir_all(dir).unwrap();
}
