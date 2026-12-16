//! `PostChain::submit` (one submission, the CPU steps between the passes on the GPU) against the reference `run` /
//! `run_packed` (three submissions, those steps on the CPU), frame by frame on synthetic frames: output within 1/255
//! everywhere (the image, or one code of the packed YUYV / rgb24), and the scalar state (exposure, toe black point)
//! within relative 1e-5. Covers a moving shape, noise, a very dark scene, a look switch, the blur and picture
//! backgrounds with and without a mask and flow, and every output. Also counts the submissions per frame of each path.

mod common;

use common::{ellipse_mask, uniform_flow};
use cv_gpu::{Gpu, Image, PackOut, Rgb8Out, YuyvOut, download_rgb, upload_rgb};
use cv_post::{
    Background, Edge, Fill, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, Mask, PostChain,
    PostParams, WIDTH,
};

const W: u32 = WIDTH;
const H: u32 = HEIGHT;
const FRAMES: usize = 32;
/// Frames of a very dark scene: everything at 6 %.
const DARK: [usize; 2] = [6, 7];

/// The moving disc's centre on frame `f`.
fn disc(f: usize) -> (f32, f32) {
    (500.0 + 30.0 * f as f32, 450.0 + 5.0 * f as f32)
}

/// A procedural frame on the camera's 8-bit grid: a diagonal gradient, an ellipse and a box moving across it, a darker band, per-frame noise of a few codes; the dark frames scaled to 6 %.
fn frame(f: usize) -> Vec<f32> {
    let mut seed = 0x9e3779b97f4a7c15u64 ^ (f as u64).wrapping_mul(0x2545f4914f6cdd1d);
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let (cx, cy) = disc(f);
    let (bx, by) = (1500.0 - 12.0 * f as f32, 300.0 + 4.0 * f as f32);
    let scale = if DARK.contains(&f) { 0.06 } else { 1.0 };
    let mut out = Vec::with_capacity((W * H * 3) as usize);
    for y in 0..H {
        for x in 0..W {
            let (xf, yf) = (x as f32, y as f32);
            let g = 0.15 + 0.5 * (xf / W as f32) + 0.25 * (yf / H as f32);
            let mut c = [g, g * 0.9 + 0.04, 0.75 - 0.4 * g];
            if (xf - cx).powi(2) / 150.0f32.powi(2) + (yf - cy).powi(2) / 190.0f32.powi(2) < 1.0 {
                c = [0.55, 0.38, 0.3];
            }
            if (xf - bx).abs() < 100.0 && (yf - by).abs() < 120.0 {
                c = [0.7, 0.55, 0.45];
            }
            if y > 920 {
                c = c.map(|v| v * 0.3);
            }
            for v in c {
                let n = (rnd() + rnd() + rnd() - 1.5) * 6.0 / 255.0;
                out.push(((v * scale + n).clamp(0.0, 1.0) * 255.0).round() / 255.0);
            }
        }
    }
    out
}

/// SVDLUT tables close to the identity: each pair table holds half its two colours where they are the output colour
/// (so the three pairs sum to the colour), plus a small bias; the 3D tables are 0.
fn tables() -> (Vec<f32>, Vec<f32>) {
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    let mut ltab = vec![0.0f32; LTAB_LEN];
    for c in 0..3 {
        for (pair, (first, second)) in PAIRS.into_iter().enumerate() {
            for v in 0..33 {
                for u in 0..33 {
                    let mut x = 0.0;
                    if first == c {
                        x += 0.5 * u as f32 / 32.0;
                    }
                    if second == c {
                        x += 0.5 * v as f32 / 32.0;
                    }
                    ltab[(c * 3 + pair) * 33 * 33 + v * 33 + u] = x;
                }
            }
        }
    }
    (vec![0.0; GTAB_LEN], ltab)
}

/// What one frame of a chain gives the rest of the engine: the output (the image, or the packed bytes as floats) and
/// the scalar state.
struct Out {
    pixels: Vec<f32>,
    scalars: Vec<(&'static str, Option<f32>)>,
}

fn scalars(chain: &PostChain) -> Vec<(&'static str, Option<f32>)> {
    let s = chain.state();
    vec![("exposure", s.exposure), ("bp", s.bp)]
}

fn rel(a: f32, b: f32) -> f64 {
    if a == b { 0.0 } else { ((a as f64 - b as f64) / b.abs().max(f32::MIN_POSITIVE) as f64).abs() }
}

#[test]
fn one_submission_matches_the_three_submission_reference() {
    let gpu = Gpu::new().unwrap();
    println!("device: {}", gpu.name());
    let mut old = PostChain::new(&gpu).unwrap();
    let mut new = PostChain::new(&gpu).unwrap();
    let (gtab, ltab) = tables();
    let masks: Vec<Image> = (0..3).map(|i| ellipse_mask(&gpu, 20.0 * i as f32)).collect();
    let flow = uniform_flow(&gpu, 1.5, -0.5);
    let picture = {
        let rgb: Vec<f32> = (0..W * H * 3).map(|i| ((i / 3 % W / 8 + i % 3 * 40) % 256) as f32 / 255.0).collect();
        upload_rgb(&gpu, &rgb, W, H).unwrap()
    };
    let mut yuyv = [YuyvOut::new(&gpu, W, H).unwrap(), YuyvOut::new(&gpu, W, H).unwrap()];
    let mut rgb8 = [Rgb8Out::new(&gpu, W, H).unwrap(), Rgb8Out::new(&gpu, W, H).unwrap()];
    let look = LookParams {
        anchor_target: 0.45,
        saturation: 1.4,
        sharpen_amount: 0.8,
        warmth: [1.06, 0.99, 0.92],
        edge: Edge { eps: 4e-3, radius: 3, lo: 0.1, k: 1.25 },
        ..LookParams::default()
    };

    let (mut worst_px, mut subs, mut toe_on) = ([0.0f32; 2], [0u64; 2], 0);
    let mut worst: Vec<(&str, f64)> = Vec::new();
    for f in 0..FRAMES {
        let input = upload_rgb(&gpu, &frame(f), W, H).unwrap();
        let l = if (16..=23).contains(&f) { look } else { LookParams::default() };
        old.set_look(&l);
        new.set_look(&l);
        // Background: blur on 10..=19 (no mask on 10, this frame's own mask on 15, no flow on 12), the picture on
        // 20..=25, off otherwise.
        let background = match f {
            10..=25 => Some(Background {
                fill: if f >= 20 { Fill::Image(&picture) } else { Fill::Blur },
                blur: (f % 5) as i8 - 2,
                mask: (f != 10).then(|| {
                    let age = if f == 15 { 0 } else { 1 };
                    Mask { image: &masks[f % 3], frame: (f - age) as u64, age: age as u64 }
                }),
                previous: None,
                flow: (f != 12).then_some(&flow),
                frame: f as u64,
                ts_ns: f as u64 * 33_333_333,
            }),
            _ => None,
        };
        let p = PostParams {
            gtab: &gtab,
            ltab: &ltab,
            bias: [0.01, 0.0, -0.01],
            sigma: 0.004 + 0.0005 * (f % 4) as f32,
            background,
        };

        let mut outs = Vec::new();
        let mut n = [0u64; 2];
        for (i, chain) in [&mut old, &mut new].into_iter().enumerate() {
            let n0 = gpu.submissions();
            let pixels: Vec<f32> = match f % 3 {
                0 => {
                    if i == 0 {
                        chain.run(&gpu, &input, &p).unwrap();
                    } else {
                        chain.submit(&gpu, &input, &p, None).unwrap();
                    }
                    n[i] = gpu.submissions() - n0;
                    download_rgb(&gpu, chain.output()).unwrap()
                }
                k => {
                    let out = if k == 1 { PackOut::Yuyv(&mut yuyv[i]) } else { PackOut::Rgb8(&mut rgb8[i]) };
                    if i == 0 {
                        chain.run_packed(&gpu, &input, &p, &out).unwrap();
                    } else {
                        chain.submit(&gpu, &input, &p, Some(&out)).unwrap();
                    }
                    n[i] = gpu.submissions() - n0;
                    out.packed().iter().map(|&v| v as f32 / 255.0).collect()
                }
            };
            outs.push(Out { pixels, scalars: scalars(chain) });
        }
        let (a, b) = (&outs[0], &outs[1]);
        // Both paths count the one-off submissions that allocate the background's images on its first frame.
        assert_eq!(n[1] + 2, n[0], "frame {f}: submissions, reference {} vs new {}", n[0], n[1]);
        subs = [subs[0] + n[0], subs[1] + n[1]];
        toe_on += old.state().bp.is_some_and(|bp| bp > 0.03) as usize;

        let px = a.pixels.iter().zip(&b.pixels).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let k = (f % 3 != 0) as usize;
        worst_px[k] = worst_px[k].max(px);
        assert!(px <= 1.0 / 255.0 + 1e-7, "frame {f}: output max abs diff {px}");
        for (i, (&(name, x), &(_, y))) in a.scalars.iter().zip(&b.scalars).enumerate() {
            assert_eq!(x.is_some(), y.is_some(), "frame {f}: {name} (#{i}) {x:?} vs {y:?}");
            let e = x.zip(y).map_or(0.0, |(x, y)| rel(x, y));
            match worst.iter_mut().find(|(n, _)| *n == name) {
                Some(w) => w.1 = w.1.max(e),
                None => worst.push((name, e)),
            }
            assert!(e <= 1e-5, "frame {f}: {name} (#{i}) {x:?} vs {y:?}, relative {e:.2e}");
        }
    }
    println!(
        "{FRAMES} frames: output max abs diff, image {} ({:.3} /255), packed {:.0} code; toe active on {toe_on} frames",
        worst_px[0],
        worst_px[0] * 255.0,
        worst_px[1] * 255.0
    );
    println!(
        "submissions per frame: reference {:.2}, new {:.2}",
        subs[0] as f64 / FRAMES as f64,
        subs[1] as f64 / FRAMES as f64
    );
    println!("worst relative scalar differences: {worst:?}");
}
