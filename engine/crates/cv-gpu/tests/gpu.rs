//! Needs a Vulkan GPU, `ffmpeg` and `glslc` on the machine, as the engine and its build do.

mod common;

use common::{compile_compute, ffmpeg, gradient, noise, psnr, scratch};
use cv_gpu::{Bind, Gpu, Mem, Res, Rgb8Out, YuyvOut, download_rgb, push_u32, upload_rgb};

#[test]
fn upload_download_roundtrip() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (37, 19);
    let src = noise(w, h, 7);
    let img = upload_rgb(&gpu, &src, w, h).unwrap();
    let back = download_rgb(&gpu, &img).unwrap();
    assert_eq!(back.len(), src.len());
    for (a, b) in src.iter().zip(&back) {
        // fp16 keeps 11 significant bits.
        assert!((a - b).abs() <= a.abs().max(1.0) * 1e-3, "{a} vs {b}");
    }
}

/// `dst[i] = src[n - 1 - i] + 1`, after `spin` rounds of busy work that only slow the invocation down.
const REVERSE_ADD: &str = r#"
#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Src { uint src[]; };
layout(std430, binding = 1) writeonly buffer Dst { uint dst[]; };
layout(push_constant) uniform P { uint n; uint spin; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= n) return;
    uint x = i;
    for (uint k = 0u; k < spin; k++) x = x * 1664525u + 1013904223u;
    // Never true for the spin counts used here, but the compiler cannot drop the loop.
    if (spin == 0xFFFFFFFFu && x == 0u) return;
    dst[i] = src[n - 1u - i] + 1u;
}
"#;

#[test]
fn dependent_dispatches_see_previous_writes() {
    // The second dispatch reads, in reverse order, what the first (slow) one writes: without the barrier after
    // each dispatch it starts while the first still runs and reads the sentinel.
    let gpu = Gpu::new().unwrap();
    let pipe = gpu
        .pipeline(&compile_compute("reverse_add", REVERSE_ADD), &[Bind::StorageBuffer, Bind::StorageBuffer], 8)
        .unwrap();
    let n = 1u32 << 20;
    let bytes = n as usize * 4;
    let mut a = gpu.buffer(bytes, Mem::Upload).unwrap();
    let mut b = gpu.buffer(bytes, Mem::Upload).unwrap();
    let mut c = gpu.buffer(bytes, Mem::Readback).unwrap();
    let sentinel = 0xDEAD_BEEFu32;
    for (k, v) in a.mapped_mut().as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *v = (k as u32 * 7).to_le_bytes();
    }
    for buf in [&mut b, &mut c] {
        buf.mapped_mut().as_chunks_mut::<4>().0.fill(sentinel.to_le_bytes());
    }
    let groups = [n.div_ceil(64), 1, 1];
    let mut cmd = gpu.begin().unwrap();
    cmd.timestamp("start");
    cmd.dispatch(&pipe, &[Res::Buffer(&a), Res::Buffer(&b)], push_u32(&[n, 2000]), groups);
    cmd.dispatch(&pipe, &[Res::Buffer(&b), Res::Buffer(&c)], push_u32(&[n, 0]), groups);
    cmd.timestamp("end");
    let t = cmd.submit_wait().unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!(t[0], ("start", 0.0));
    assert!(t[1].1 > 0.0 && t[1].1 < 1000.0, "{t:?}");
    let wrong = c
        .mapped()
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|&(k, &v)| u32::from_le_bytes(v) != k as u32 * 7 + 2)
        .count();
    assert_eq!(wrong, 0, "{wrong} of {n} values did not see the first dispatch's writes");
}

#[test]
fn rgb8_output_is_clip_round_exactly() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (68, 21);
    let img = upload_rgb(&gpu, &noise(w, h, 11), w, h).unwrap();
    let want: Vec<u8> =
        download_rgb(&gpu, &img).unwrap().iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    let mut out = Rgb8Out::new(&gpu, w, h).unwrap();
    let got = out.convert(&gpu, &img).unwrap();
    // f32 products of f16 inputs can land on a .5 tie either way: allow one level, require nearly all exact.
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(got.iter().zip(&want).all(|(a, b)| a.abs_diff(*b) <= 1));
    assert!(diff * 1000 < want.len(), "{diff} of {} bytes differ", want.len());
}

#[test]
fn yuyv_output_matches_bt601_limited_reference() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (70usize, 21usize);
    let img = upload_rgb(&gpu, &noise(w as u32, h as u32, 5), w as u32, h as u32).unwrap();
    let rgb = download_rgb(&gpu, &img).unwrap();
    let px = |x: usize, y: usize| -> [f32; 3] { std::array::from_fn(|c| rgb[(y * w + x) * 3 + c].clamp(0.0, 1.0)) };
    let mut out = YuyvOut::new(&gpu, w as u32, h as u32).unwrap();
    let got = out.convert(&gpu, &img).unwrap().to_vec();
    assert_eq!(got.len(), w * h * 2);
    for y in 0..h {
        for p in 0..w / 2 {
            let (a, b) = (px(2 * p, y), px(2 * p + 1, y));
            let luma = |c: [f32; 3]| 16.0 + 219.0 * (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);
            let m: [f32; 3] = std::array::from_fn(|c| 0.5 * (a[c] + b[c]));
            let cb = 128.0 + 224.0 * (-0.168736 * m[0] - 0.331264 * m[1] + 0.5 * m[2]);
            let cr = 128.0 + 224.0 * (0.5 * m[0] - 0.418688 * m[1] - 0.081312 * m[2]);
            let want = [luma(a), cb, luma(b), cr].map(|v| v.round().clamp(0.0, 255.0) as u8);
            let g = &got[(y * (w / 2) + p) * 4..][..4];
            for k in 0..4 {
                assert!(g[k].abs_diff(want[k]) <= 1, "pixel pair ({p},{y}) byte {k}: got {g:?} want {want:?}");
            }
        }
    }
}

#[test]
fn yuyv_roundtrip_through_ffmpeg() {
    let gpu = Gpu::new().unwrap();
    let img = upload_rgb(&gpu, &gradient("rt"), 1920, 1080).unwrap();
    let input = Rgb8Out::new(&gpu, 1920, 1080).unwrap().convert(&gpu, &img).unwrap().to_vec();

    let yuyv = scratch("rt.yuyv");
    std::fs::write(&yuyv, YuyvOut::new(&gpu, 1920, 1080).unwrap().convert(&gpu, &img).unwrap()).unwrap();
    let back = scratch("rt.rgb");
    ffmpeg(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuyv422",
        "-s",
        "1920x1080",
        "-i",
        yuyv.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        back.to_str().unwrap(),
    ]);
    let db = psnr(&std::fs::read(&back).unwrap(), &input);
    println!("YUYV round trip through ffmpeg: {db:.2} dB");
    assert!(db >= 38.0, "YUYV round trip PSNR {db:.2} dB");
}
