//! The colour net's chroma keep (`NetMix::chroma`, `chroma_exp`) on the GPU, against its formula.

use cv_gpu::{Gpu, download_rgb, upload_rgb};
use cv_post::{GTAB_LEN, LTAB_LEN, NetMix, SvdlutApply};

#[test]
fn chroma_keep_follows_its_formula() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (16u32, 16u32);
    let x = [0.5f32, 0.3, 0.2];
    let input = upload_rgb(&gpu, &x.repeat((w * h) as usize), w, h).unwrap();
    // zero tables: the net maps every colour to its bias, a flat grey 0.6
    let (gt, lt, bias) = (vec![0.0; GTAB_LEN], vec![0.0; LTAB_LEN], [0.6f32; 3]);
    let mut s = SvdlutApply::new(&gpu, w, h).unwrap();
    let yx = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2];
    for (chroma, e) in [(0.0f32, 1.0f32), (1.0, 1.0), (1.0, 0.0), (0.5, 0.5)] {
        let mix = NetMix { chroma, chroma_exp: e, ..NetMix::default() };
        let out = download_rgb(&gpu, s.run(&gpu, &input, &gt, &lt, bias, mix).unwrap()).unwrap();
        let r = 0.6 / yx;
        let want: Vec<f32> =
            x.iter().map(|&c| 0.6 + chroma * ((0.6 + (c - yx) * r.powf(e)).clamp(0.0, 1.0) - 0.6)).collect();
        for c in 0..3 {
            assert!((out[c] - want[c]).abs() < 2e-3, "chroma {chroma} exp {e}: {:?} vs {want:?}", &out[..3]);
        }
    }
}
