//! T1 K6: the denoiser's low band from `Nv12In` (GPU) against `denoise::low_rgb` (CPU), on a noisy frame in both
//! ranges, from a second slot.

use clearvideo::denoise::{LOW_SIZE, low_rgb};
use cv_gpu::{Gpu, Nv12Format, Nv12In};

#[test]
fn gpu_low_band_matches_the_cpu() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (1920usize, 1080usize);
    let mut x = 12345u32;
    let frame: Vec<u8> = (0..w * h * 3 / 2)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect();
    for fmt in [Nv12Format::BT709_FULL, Nv12Format::BT601_STUDIO] {
        let mut input = Nv12In::new(&gpu, w as u32, h as u32, fmt).unwrap();
        input.set_slots(&gpu, 4).unwrap();
        input.load_slot(2, &frame).unwrap();
        input.load_slot(0, &vec![0; frame.len()]).unwrap();
        input.use_slot(0);
        input.set_low(&gpu, Some((2, LOW_SIZE))).unwrap();
        let mut cmd = gpu.begin().unwrap();
        input.record(&mut cmd);
        cmd.submit_wait().unwrap();
        let mut want = vec![0.0; 3 * (LOW_SIZE[0] * LOW_SIZE[1]) as usize];
        low_rgb(&frame, fmt, &mut want);
        let got = input.low_band().unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "{fmt:?}: worst difference {worst}");
    }
}
