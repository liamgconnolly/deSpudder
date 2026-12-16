//! The NV12 input pass against bench's conversion on the golden takes: `<take>.nv12` (the camera's frames, as
//! bench/golden.py stored them) through `Nv12In` must give `<take>.rgb` (win/benchwin.py `nv12_to_rgb`). The shader
//! follows bench's arithmetic step by step; only the GPU's division (not correctly rounded in Vulkan) may move a value
//! across a rounding edge, so a rare 1 DN is allowed and counted. Run with `--nocapture` for the numbers.

use cv_gpu::{Gpu, Nv12Format, Nv12In, cache_dir, download_rgb};
use serde_json::Value;

const TAKES: [&str; 4] = ["still", "moving", "empty", "dark"];
const W: u32 = 1920;
const H: u32 = 1080;

#[test]
fn nv12_input_matches_bench() {
    let gpu = Gpu::new().unwrap();
    for take in TAKES {
        let root = cache_dir().join("golden").join(take);
        let index: Value = serde_json::from_slice(&std::fs::read(root.join("index.json")).unwrap_or_else(|e| {
            panic!("{take}: no golden fixture in {} ({e}); render it with bench/golden.py", root.display())
        }))
        .unwrap();
        let name = |k: &str| {
            root.join(index[k].as_str().unwrap_or_else(|| panic!("{take}: no {k} in index.json; re-render the fixture")))
        };
        let (nv12, rgb) = (std::fs::read(name("nv12")).unwrap(), std::fs::read(name("input")).unwrap());
        // bench's assumption when MF reports nothing: BT.601, studio range
        let full_range = index["nominal_range"].as_i64() == Some(1);
        let fmt = match index["yuv_matrix"].as_i64() {
            Some(1) => Nv12Format { full_range, ..Nv12Format::BT709_STUDIO },
            _ => Nv12Format { full_range, ..Nv12Format::BT601_STUDIO },
        };
        let mut conv = Nv12In::new(&gpu, W, H, fmt).unwrap();
        let (fb, rb) = ((W * H * 3 / 2) as usize, (W * H * 3) as usize);
        assert_eq!(nv12.len() / fb, rgb.len() / rb, "{take}: frame counts of .nv12 and .rgb");
        let (mut worst, mut off, mut total) = (0u8, 0usize, 0usize);
        for (src, want) in nv12.chunks_exact(fb).zip(rgb.chunks_exact(rb)) {
            let got = download_rgb(&gpu, conv.convert(&gpu, src).unwrap()).unwrap();
            for (&g, &w) in got.iter().zip(want) {
                let d = ((g * 255.0).round() as i32 - w as i32).unsigned_abs() as u8;
                worst = worst.max(d);
                off += (d > 0) as usize;
            }
            total += rb;
        }
        let share = off as f64 / total as f64;
        println!("{take} ({fmt:?}): {} frames, max abs {worst} DN, {off} of {total} values differ ({:.2e})", nv12.len() / fb, share);
        assert!(worst <= 1 && share < 1e-4, "{take}: the NV12 input pass is not bench's conversion");
    }
}
