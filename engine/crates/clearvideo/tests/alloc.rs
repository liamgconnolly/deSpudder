//! The whole enhancement pipeline (pre-chain, NPU face detection on its cadence and backbone, SVDLUT, post-chain,
//! rgb24 conversion and the scalar record) makes no Rust heap allocation per frame after warm-up, on synthetic frames:
//! with the background off; with it on, blurred or replaced (the segmentation input pass, the mask upload, the
//! segmentation calls, the hand-off, the compositor's passes, its scalars and the `background` status); and with
//! reactions on (the hand sampling schedule and the hands thread). The synthetic frames hold no face or hand; the
//! face-box path is covered on the golden `still` take (a real face). Multi-face and gesture paths are not covered. A separate test binary, so the counting allocator sees
//! only this test's thread and the pipeline's NPU threads; the tests run one at a time, so each sees its own pipeline's.

mod common;

use clearvideo::face::FACE_EVERY;
use clearvideo::look::{BackgroundMode, CVBG_H, CVBG_W, Look, Reactions, Segmentation, SegmentationTiming};
use clearvideo::state::BackgroundState;
use common::{Replay, frames, take_frames};
use cv_gpu::Gpu;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{BufWriter, sink};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Allocations on the face-detection thread (`cv-face`), which runs YuNet for the frames.
static FACE_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
/// Allocations on the segmentation thread (`cv-seg`), which runs the segmentation calls.
static SEG_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
/// Allocations on the hands thread (`cv-hands`), which runs the palm and hand-landmark nets.
static HAND_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
    let name = thread_name();
    if name.starts_with(b"cv-face\0") {
        FACE_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    } else if name.starts_with(b"cv-seg\0") {
        SEG_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    } else if name.starts_with(b"cv-hands\0") {
        HAND_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// The calling thread's name, NUL-padded to 16 bytes, without a Rust heap allocation (this runs inside the allocator).
#[cfg(unix)]
fn thread_name() -> [u8; 16] {
    let mut name = [0u8; 16];
    // SAFETY: the calling thread and a buffer of the kernel's 16-byte name limit; this does not allocate.
    unsafe { libc::pthread_getname_np(libc::pthread_self(), name.as_mut_ptr().cast(), name.len()) };
    name
}

/// Windows: the thread description `std::thread::Builder::name` sets. The string comes from the OS heap (LocalAlloc),
/// not the Rust allocator, so reading it does not recurse into the counter.
#[cfg(windows)]
fn thread_name() -> [u8; 16] {
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadDescription(thread: isize, description: *mut *mut u16) -> i32;
        fn LocalFree(mem: *mut u16) -> *mut u16;
    }
    let mut name = [0u8; 16];
    let mut p = std::ptr::null_mut();
    // SAFETY: the pseudo-handle of the calling thread; on success `p` is a NUL-terminated wide string we free.
    unsafe {
        if GetThreadDescription(GetCurrentThread(), &mut p) >= 0 && !p.is_null() {
            for (i, slot) in name.iter_mut().take(15).enumerate() {
                let c = *p.add(i);
                if c == 0 {
                    break;
                }
                *slot = if c < 128 { c as u8 } else { b'?' };
            }
            LocalFree(p);
        }
    }
    name
}

// SAFETY: forwards to the system allocator; the counter is a const thread-local without a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The default look (background and reactions off) over 60 synthetic frames: after a 3-frame warm-up, every measured
/// frame runs face detection on its cadence and carries the calibration, and neither the frame thread nor the face
/// thread allocates.
#[test]
fn background_off_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let gpu = Gpu::new().unwrap();
    // 60 frames (a golden take's length), from eight distinct synthetic frames uploaded up front.
    let images = frames(&gpu, 8);
    let mut off = Replay::new(&gpu);
    // The scalar records land in a buffer reserved up front (a few hundred bytes per frame), so writing them does not
    // allocate, and afterwards they show what the measured frames did.
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(1 << 20));
    let mut frames = (0..60).map(|i| off.frame(&gpu, i, &images[i % images.len()], &mut rgb, &mut json));
    // Warm-up: the pre-chain's first frame takes the short path; command slots and their scratch lists are created
    // on first use.
    frames.by_ref().take(3).for_each(drop);
    let (before, face_before) = (ALLOCATIONS.with(Cell::get), FACE_ALLOCATIONS.load(Ordering::Relaxed));
    let n = frames.count();
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_before;
    let records: Vec<&str> = std::str::from_utf8(&json).unwrap().lines().skip(3).collect();
    let detections = records.iter().filter(|r| r.contains("\"face_detect\":true")).count();
    let with_calib = records.iter().filter(|r| r.contains("\"nlf\":[") && r.contains("\"rej\":[")).count();
    println!(
        "{allocations} heap allocations ({face_allocations} on the face thread) in {n} steady-state synthetic frames \
         ({detections} face detections)"
    );
    assert_eq!(records.len(), n);
    assert!(detections >= n / FACE_EVERY as usize, "the measured frames must run face detection on its cadence");
    assert_eq!(with_calib, n, "every record carries the calibration");
    assert_eq!((allocations, face_allocations), (0, 0));
}

/// The default look over the golden `still` take's first 30 frames (a real face): after a 3-frame warm-up every measured
/// frame has a face box and the face-core median, face detection runs on its cadence, and neither the frame thread nor
/// the face thread allocates.
#[test]
fn face_frames_do_not_allocate() {
    const TAKE: &str = "still";
    let _serial = one_at_a_time();
    let gpu = Gpu::new().unwrap();
    let images = take_frames(&gpu, TAKE, 30);
    let mut off = Replay::new(&gpu);
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(1 << 20));
    let mut frames = images.iter().enumerate().map(|(i, img)| off.frame(&gpu, i, img, &mut rgb, &mut json));
    frames.by_ref().take(3).for_each(drop);
    let (before, face_before) = (ALLOCATIONS.with(Cell::get), FACE_ALLOCATIONS.load(Ordering::Relaxed));
    let n = frames.count();
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_before;
    let records: Vec<&str> = std::str::from_utf8(&json).unwrap().lines().skip(3).collect();
    let detections = records.iter().filter(|r| r.contains("\"face_detect\":true")).count();
    let with_face = records.iter().filter(|r| !r.contains("\"face\":null")).count();
    let with_median = records.iter().filter(|r| !r.contains("\"face_median\":null")).count();
    println!(
        "{allocations} heap allocations ({face_allocations} on the face thread) in {n} steady-state frames of {TAKE} \
         ({detections} face detections, {with_face} frames with a face box)"
    );
    assert_eq!(records.len(), n);
    assert!(detections >= n / FACE_EVERY as usize && with_face == n, "the measured frames must run the face path");
    assert_eq!(with_median, n, "every record carries the face-core median");
    assert_eq!((allocations, face_allocations), (0, 0));
}

/// The background on, Blur and then Image, at both rates and both timings, switched live: every measured
/// frame gets the mask its schedule gives (with "previous" timing the previous segmenting frame's, age 1 at the full
/// rate and 1 or 2 at the light one; with "current" a segmenting frame's own, age 0, and 0 or 1 at the light rate) and
/// is composited with a mask state, while the look's edge and blur steps change every few frames (a look change within
/// a mode); neither the frame thread nor the NPU threads allocate. Skips (with a message) when the NPU build cannot
/// segment.
#[test]
fn segmentation_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let gpu = Gpu::new().unwrap();
    // 60 frames per setting (a golden take's length), from eight distinct synthetic frames uploaded up front.
    let images = frames(&gpu, 8);
    let packets: Vec<_> = (0..60).map(|i| &images[i % images.len()]).collect();
    let mut off = Replay::new(&gpu);
    if let BackgroundState::Unavailable(reason) = off.pipe.background_state() {
        eprintln!("SKIP: the NPU build cannot segment: {reason}");
        return;
    }
    // A synthetic picture for Image mode: a gradient.
    let picture = std::env::temp_dir().join(format!("cv-alloc-seg-{}.cvbg", std::process::id()));
    let mut cvbg = b"CVBG\x01\x00\x00\x00".to_vec();
    cvbg.extend(CVBG_W.to_le_bytes());
    cvbg.extend(CVBG_H.to_le_bytes());
    cvbg.extend((0..CVBG_W * CVBG_H).flat_map(|i| [(i % CVBG_W / 8) as u8, (i / CVBG_W / 5) as u8, 128, 255]));
    std::fs::write(&picture, cvbg).unwrap();
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(1 << 20));
    let mut index = 0usize;
    let (full, light) = (Segmentation::Full, Segmentation::Light);
    let (previous, current) = (SegmentationTiming::Previous, SegmentationTiming::Current);
    let settings =
        [(full, previous, &[1][..]), (light, previous, &[1, 2]), (full, current, &[0]), (light, current, &[0, 1])];
    for (mode, (rate, timing, ages)) in
        [BackgroundMode::Blur, BackgroundMode::Image].into_iter().flat_map(|m| settings.map(|s| (m, s)))
    {
        // The looks of this setting: every edge step, with the blur step against it.
        let looks: Vec<Look> = (-2..=2)
            .map(|edge| Look {
                background: mode,
                segmentation: rate,
                segmentation_timing: timing,
                edge,
                blur: -edge,
                background_image: picture.clone(),
                ..Look::default()
            })
            .collect();
        off.pipe.set_look(&looks[2]);
        off.pipe.settle();
        let mut frame = |p: &cv_gpu::Image, json: &mut Vec<u8>| {
            if index.is_multiple_of(4) {
                off.pipe.set_look(&looks[index / 4 % looks.len()]);
            }
            off.frame(&gpu, index, p, &mut rgb, json);
            assert_eq!(off.pipe.background_state(), BackgroundState::Available);
            index += 1;
        };
        // Warm-up: the first frames of a setting (a new schedule, its first mask; the compositor's images).
        packets[..3].iter().for_each(|p| frame(p, &mut json));
        let (counted, face_counted, seg_counted) = (
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            SEG_ALLOCATIONS.load(Ordering::Relaxed),
        );
        let measured_from = json.len();
        packets[3..].iter().for_each(|p| frame(p, &mut json));
        let allocations = ALLOCATIONS.with(Cell::get) - counted;
        let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_counted;
        let seg_allocations = SEG_ALLOCATIONS.load(Ordering::Relaxed) - seg_counted;
        let records: Vec<&str> = std::str::from_utf8(&json[measured_from..]).unwrap().lines().collect();
        let counts: Vec<usize> =
            ages.iter().map(|a| records.iter().filter(|r| r.contains(&format!("\"age\":{a}}}"))).count()).collect();
        let fill = format!("\"fill\":\"{}\"", mode.name());
        let composited = records.iter().filter(|r| r.contains(&fill) && r.contains("\"matte\":true")).count();
        println!(
            "{mode:?} {rate:?} {timing:?}: {allocations} heap allocations ({face_allocations} on the face thread, \
             {seg_allocations} on the segmentation thread) in {} measured frames, with masks of age {ages:?}: {counts:?}",
            records.len()
        );
        let setting = format!("{mode:?} {rate:?} {timing:?}");
        assert_eq!(counts.iter().sum::<usize>(), records.len(), "{setting}: every frame needs a mask of age {ages:?}");
        assert!(counts.iter().all(|&n| n > 0), "{setting}: masks of each age in {ages:?}");
        assert_eq!(composited, records.len(), "{setting}: every measured frame composited with a mask state");
        assert_eq!((allocations, face_allocations, seg_allocations), (0, 0, 0), "{setting}");
    }
    std::fs::remove_file(&picture).unwrap();
}

/// Reactions on over 60 synthetic frames: after a 3-frame warm-up, both sampled and unsampled hand frames occur (the
/// sampling schedule, with no hand to find) and neither the frame thread nor the face or hands threads allocate;
/// switching reactions off drops the hand scalars and leaves the state available.
#[test]
fn reactions_on_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let gpu = Gpu::new().unwrap();
    let images = frames(&gpu, 8);
    let mut off = Replay::new(&gpu);
    off.pipe.set_look(&Look { reactions: Reactions::On, ..Look::default() });
    off.pipe.settle();
    assert_eq!(off.pipe.reactions_state(), BackgroundState::Available);
    let mut json = Vec::with_capacity(16384);
    let mut totals = [0usize; 2];
    let mut allocations = [0u64; 3];
    for i in 0..60 {
        json.clear();
        let before = [
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            HAND_ALLOCATIONS.load(Ordering::Relaxed),
        ];
        off.frame(&gpu, i, &images[i % images.len()], &mut sink(), &mut json);
        let after = [
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            HAND_ALLOCATIONS.load(Ordering::Relaxed),
        ];
        if i < 3 {
            continue;
        }
        for j in 0..3 {
            allocations[j] += after[j] - before[j];
        }
        totals[usize::from(off.pipe.scalars().unwrap().hands.unwrap().sampled)] += 1;
    }
    println!("reactions allocations main/face/hands {allocations:?}; unsampled/sampled {totals:?}");
    assert_eq!(allocations, [0; 3]);
    assert!(totals.iter().all(|&n| n > 0), "must cover sampled and unsampled hand frames");
    off.pipe.set_look(&Look::default());
    assert_eq!(off.pipe.reactions_state(), BackgroundState::Available);
    off.frame(&gpu, 60, &images[0], &mut sink(), &mut sink());
    assert!(off.pipe.scalars().unwrap().hands.is_none());
}
