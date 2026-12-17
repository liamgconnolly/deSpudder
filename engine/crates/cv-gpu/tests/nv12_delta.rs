//! `Nv12In::set_delta`: the denoiser's low-resolution correction is added before the clip, upsampled bilinearly,
//! and nothing changes without one.

use cv_gpu::{Gpu, Nv12Format, Nv12In, download_rgb};

#[test]
fn correction_is_added_and_upsampled() {
    let (w, h, dw, dh) = (64u32, 32u32, 16u32, 8u32);
    let gpu = Gpu::new().unwrap();
    let mut conv = Nv12In::new(&gpu, w, h, Nv12Format::BT709_FULL).unwrap();
    let mut nv12 = vec![128u8; (w * h * 3 / 2) as usize];
    nv12[..(w * h) as usize].fill(100); // grey 100
    let at = |img: &[f32], x: u32, y: u32, c: usize| (img[((y * w + x) * 3) as usize + c] * 255.0).round() as i32;
    let base = download_rgb(&gpu, conv.convert(&gpu, &nv12).unwrap()).unwrap();
    assert_eq!(at(&base, 5, 5, 0), 100);
    // red +10 on the left half of the low grid, green -20 everywhere
    let n = (dw * dh) as usize;
    let mut d = vec![0.0f32; 3 * n];
    for i in 0..n {
        d[i] = if (i as u32 % dw) < dw / 2 { 10.0 } else { 0.0 };
        d[n + i] = -20.0;
    }
    conv.set_delta(&gpu, Some((&d, dw, dh))).unwrap();
    let got = download_rgb(&gpu, conv.convert(&gpu, &nv12).unwrap()).unwrap();
    assert_eq!(at(&got, 2, 10, 0), 110, "left: +10");
    assert_eq!(at(&got, w - 3, 10, 0), 100, "right: none");
    // x 32 sits at low x 7.625: 10 x (1 - 0.625) = 3.75
    assert_eq!(at(&got, w / 2, 10, 0), 104, "the seam: bilinear");
    assert_eq!(at(&got, 20, 20, 1), 80, "green -20");
    assert_eq!(at(&got, 20, 20, 2), 100, "blue untouched");
    conv.set_delta(&gpu, None).unwrap();
    let off = download_rgb(&gpu, conv.convert(&gpu, &nv12).unwrap()).unwrap();
    assert_eq!(off, base, "no correction: unchanged");
    // twice the light: 100 is 0.1275 linear, x 2 = 0.2549, back to sRGB 0.5410 = 138; then gain 1 is the base again
    conv.set_gain(2.0);
    let lit = download_rgb(&gpu, conv.convert(&gpu, &nv12).unwrap()).unwrap();
    assert_eq!(at(&lit, 5, 5, 0), 138, "gain 2 in linear light");
    conv.set_gain(1.0);
    assert_eq!(download_rgb(&gpu, conv.convert(&gpu, &nv12).unwrap()).unwrap(), base, "gain 1: unchanged");
}
