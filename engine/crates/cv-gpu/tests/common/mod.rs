//! Helpers shared by the integration tests. They need `ffmpeg` and `glslc` on the machine.
#![allow(dead_code)] // each test binary uses a subset

use std::path::PathBuf;
use std::process::Command;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Values beyond [0, 1] on purpose: the converters must clip.
pub fn noise(w: u32, h: u32, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..w * h * 3).map(|_| r.next() * 1.3 - 0.15).collect()
}

pub fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

pub fn run(cmd: &str, args: &[&str]) {
    let out = Command::new(cmd).args(args).output().unwrap_or_else(|e| panic!("{cmd} must be installed: {e}"));
    assert!(out.status.success(), "{cmd} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

pub fn ffmpeg(args: &[&str]) {
    let mut all = vec!["-v", "error", "-y"];
    all.extend(args);
    run("ffmpeg", &all);
}

pub fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cv-gpu-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// A 1080p gradient as rgb24 values / 255 (`upload_rgb`'s input).
pub fn gradient(name: &str) -> Vec<f32> {
    let raw = scratch(&format!("{name}.rgb"));
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "gradients=size=1920x1080:rate=30:seed=4:speed=0.02:nb_colors=5",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        raw.to_str().unwrap(),
    ]);
    std::fs::read(&raw).unwrap().iter().map(|&v| v as f32 / 255.0).collect()
}

/// Compile a GLSL compute shader to SPIR-V words.
pub fn compile_compute(name: &str, glsl: &str) -> Vec<u32> {
    let src = scratch(&format!("{name}.comp"));
    let spv = scratch(&format!("{name}.spv"));
    std::fs::write(&src, glsl).unwrap();
    run(
        "glslc",
        &["-fshader-stage=compute", "--target-env=vulkan1.3", "-O", src.to_str().unwrap(), "-o", spv.to_str().unwrap()],
    );
    cv_gpu::spirv_words(&std::fs::read(&spv).unwrap())
}
