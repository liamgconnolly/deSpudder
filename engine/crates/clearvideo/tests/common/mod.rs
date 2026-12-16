//! Drives `Pipeline` on synthetic frames for the tests that check behaviour or allocation, not pixel values against
//! a fixture (there is no decoded whole-take fixture without the removed MJPEG decoder).
#![allow(dead_code)] // each test binary uses a subset

use clearvideo::face::frame_ns;
use clearvideo::pipeline::{HEIGHT, Pipeline, WIDTH};
use clearvideo::stats;
use cv_gpu::{Gpu, Image, PackOut, Rgb8Out, upload_rgb};
use std::io::Write;

/// `n` distinct synthetic 1080p frames on the 8-bit grid (values k/255), uploaded as `Pipeline::process` takes them.
pub fn frames(gpu: &Gpu, n: usize) -> Vec<Image> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    (0..n)
        .map(|i| {
            let rgb: Vec<f32> = (0..w * h * 3)
                .map(|k| ((k / 3 % w + 2 * (k / 3 / w) + 5 * i + 80 * (k % 3)) % 256) as f32 / 255.0)
                .collect();
            upload_rgb(gpu, &rgb, WIDTH, HEIGHT).unwrap()
        })
        .collect()
}

/// The first `n` input frames of a golden take (`bench/golden.py` from an NV12 take: `<take>.rgb` under
/// `cv_gpu::cache_dir()/golden/<take>/`), uploaded as `Pipeline::process` takes them. Panics, naming golden.py, when the
/// take is not rendered.
pub fn take_frames(gpu: &Gpu, take: &str, n: usize) -> Vec<Image> {
    let root = cv_gpu::cache_dir().join("golden").join(take);
    let index: serde_json::Value = std::fs::read(root.join("index.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| panic!("{}: no golden fixtures; render them with bench/golden.py", root.display()));
    let input = index["input"].as_str().unwrap_or_else(|| panic!("{take}: no rgb24 input; re-render from an NV12 take"));
    let data = std::fs::read(root.join(input)).unwrap();
    let size = (WIDTH * HEIGHT * 3) as usize;
    assert!(data.len() >= n * size, "{take}: {} frames, {n} wanted", data.len() / size);
    data.chunks_exact(size)
        .take(n)
        .map(|f| upload_rgb(gpu, &f.iter().map(|&v| v as f32 / 255.0).collect::<Vec<f32>>(), WIDTH, HEIGHT).unwrap())
        .collect()
}

/// The pipeline plus its rgb24 output.
pub struct Replay {
    pub pipe: Pipeline,
    rgb: Rgb8Out,
}

impl Replay {
    pub fn new(gpu: &Gpu) -> Replay {
        Replay {
            pipe: Pipeline::new(gpu, true).unwrap_or_else(|e| panic!("{e:#}")),
            rgb: Rgb8Out::new(gpu, WIDTH, HEIGHT).unwrap(),
        }
    }

    /// Processes `frame` as frame `index` (30 fps source time): its rgb24 bytes go to `rgb`, one JSON line to `json`:
    /// `{"frame"}` plus `stats::scalars`.
    pub fn frame(&mut self, gpu: &Gpu, index: usize, frame: &Image, rgb: &mut impl Write, json: &mut impl Write) {
        rgb.write_all(self.pipe.process(gpu, frame, frame_ns(index as u64), PackOut::Rgb8(&mut self.rgb)).unwrap())
            .unwrap();
        write!(json, "{{\"frame\":{index}").unwrap();
        stats::scalars(json, &self.pipe).unwrap();
        json.write_all(b"}\n").unwrap();
    }
}
