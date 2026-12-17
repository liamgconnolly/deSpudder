//! LocalTone on a synthetic backlit frame: the first frame passes through; then the window comes down, the room comes
//! up and the flat room's texture is kept. With `CV_TONE_DUMP=<dir>` the input and the second frame's output are
//! written there as raw f32 RGB, for the cross-check against bench (chains.LocalTone).

use cv_gpu::{Gpu, download_rgb, upload_rgb};
use cv_post::{HEIGHT, LocalTone, WIDTH};

fn frame() -> Vec<f32> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut x = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for i in 0..w {
            let px: [f32; 3] = if i >= 1200 {
                [0.97; 3] // a bright window
            } else if (300..800).contains(&y) && (700..1100).contains(&i) {
                [0.35, 0.27, 0.22] // a face
            } else {
                [0.25; 3]
            };
            let t = 0.02 * (((i * 7 + y * 13) % 11) as f32 / 10.0 - 0.5); // texture
            for c in 0..3 {
                x[(y * w + i) * 3 + c] = (px[c] + t).clamp(0.0, 1.0);
            }
        }
    }
    x
}

fn mean(img: &[f32], x0: usize, x1: usize) -> f64 {
    let w = WIDTH as usize;
    let (mut s, mut n) = (0.0, 0);
    for p in img.chunks_exact(3).enumerate().filter(|(i, _)| (x0..x1).contains(&(i % w))) {
        s += p.1[1] as f64;
        n += 1;
    }
    s / n as f64
}

#[test]
fn tones_a_backlit_frame() {
    let gpu = Gpu::new().unwrap();
    let x = frame();
    let input = upload_rgb(&gpu, &x, WIDTH, HEIGHT).unwrap();
    let mut tone = LocalTone::new(&gpu, WIDTH, HEIGHT).unwrap();
    let first = tone.run(&gpu, &input, 0.4, false).unwrap() as *const _;
    assert_eq!(first, &input as *const _, "a first frame passes through");
    let y = download_rgb(&gpu, tone.run(&gpu, &input, 0.4, false).unwrap()).unwrap();
    println!("m {:.4}", tone.m().unwrap());
    assert!(mean(&y, 1400, 1920) < mean(&x, 1400, 1920) - 0.1, "window down");
    assert!(mean(&y, 0, 500) > mean(&x, 0, 500) + 0.02, "room up");
    let z = download_rgb(&gpu, LocalTone::new(&gpu, WIDTH, HEIGHT).unwrap().run(&gpu, &input, 0.5, true).unwrap()).unwrap();
    assert!(mean(&z, 1400, 1920) < mean(&x, 1400, 1920) - 0.05, "mid: window down at once");
    assert!((mean(&z, 800, 1000) - mean(&x, 800, 1000)).abs() < 0.01, "mid: face kept");
    if let Some(dir) = std::env::var_os("CV_TONE_DUMP") {
        let raw = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(std::path::Path::new(&dir).join("in.f32"), raw(&x)).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("out.f32"), raw(&y)).unwrap();
        let z = download_rgb(&gpu, tone.run(&gpu, &input, 0.5, true).unwrap()).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("mid.f32"), raw(&z)).unwrap();
    }
}

/// Local contrast alone (strength 0, mid knees) on flat frames: the base is the luma, so the gain is the S at it.
#[test]
fn local_contrast_follows_its_curve() {
    let gpu = Gpu::new().unwrap();
    let tone = LocalTone::new(&gpu, WIDTH, HEIGHT).unwrap();
    let srgb = |l: f32| if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    for lin in [0.03f32, 0.18, 0.6] {
        let input = upload_rgb(&gpu, &[srgb(lin); 3].repeat((WIDTH * HEIGHT) as usize), WIDTH, HEIGHT).unwrap();
        let mut cmd = gpu.begin().unwrap();
        assert!(tone.record(&mut cmd, &input, 0.0, true, 1.0, 0.5).unwrap());
        cmd.submit_wait().unwrap();
        let out = download_rgb(&gpu, tone.output()).unwrap();
        let k = ((lin.log2() + 2.473931) / 3.0).clamp(-1.0, 1.0);
        let want = srgb((lin * (0.5 * 3.0 * (k - k * k * k / 3.0)).exp2()).min(1.0));
        assert!((out[0] - want).abs() < 3e-3, "lin {lin}: {} vs {want}", out[0]);
    }
}
