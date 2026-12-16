//! `PostChain::submit` (one submission, the CPU steps between the passes on the GPU) against the reference `run` /
//! `run_packed` (three submissions, those steps on the CPU), frame by frame on synthetic frames: output within 1/255
//! everywhere (the image, or one code of the packed YUYV / rgb24), and the scalar state (exposure, toe black point)
//! within relative 1e-5. The scalars include each face slot's log gain and face-core median. Covers a moving shape,
//! noise, a very dark scene, a look switch, the blur and picture backgrounds with and without a mask and flow, every
//! output, and the face lift: 0, 1 and 2 face boxes, a dark scene where the lift is active and faded (scene p95 in the
//! fade's range), faces born (`First`, `Later`), fading out (ramp < 1, not measured) and freed. Also counts the
//! submissions per frame of each path; and checks that a lift with `face_max_gain` 1 is bit-identical to no face.

mod common;

use common::{ellipse_mask, uniform_flow};
use cv_gpu::{Gpu, Image, PackOut, Rgb8Out, YuyvOut, download_rgb, upload_rgb};
use cv_post::{
    Background, Birth, Edge, FACE_SLOTS, FaceSlot, Fill, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, Mask, PostChain,
    PostParams, WIDTH, face_fade,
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

/// The scene p95 the pre-chain would report: in the face lift's fade range on the dark frames (fade 0.10, 0.50), 0.8
/// (no fade) elsewhere.
fn scene_p95(f: usize) -> f32 {
    match f {
        6 => 0.20,
        7 => 0.275,
        _ => 0.8,
    }
}

/// The face slots on frame `f`: slot 0 on the disc (the session's first face born on 2, fading out on 18 and 19, freed
/// on 20, then a new face born `Later` on 22 on the moving box's old place), slot 1 on the moving box (born `Later` on
/// 4, its box held while it fades on 13 and 14, freed on 15), slot 2 a second new face 24..=27.
fn faces(f: usize) -> [Option<FaceSlot>; FACE_SLOTS] {
    let on_disc = |g: usize| {
        let (cx, cy) = disc(g);
        [cx as u32 - 150, cy as u32 - 190, 300, 380]
    };
    let on_box = |g: usize| [1400 - 12 * g as u32, 180 + 4 * g as u32, 200, 240];
    let slot = |rect, ramp, birth| Some(FaceSlot { rect, ramp, birth });
    let s0 = match f {
        2 => slot(on_disc(f), 1.0, Some(Birth::First)),
        3..=17 => slot(on_disc(f), 1.0, None),
        18 => slot(on_disc(17), 0.6, None),
        19 => slot(on_disc(17), 0.2, None),
        22 => slot(on_box(0), 1.0, Some(Birth::Later)),
        23..=29 => slot(on_box(0), 1.0, None),
        _ => None,
    };
    let s1 = match f {
        4 => slot(on_box(f), 1.0, Some(Birth::Later)),
        5..=12 => slot(on_box(f), 1.0, None),
        13 => slot(on_box(12), 0.5, None),
        14 => slot(on_box(12), 0.25, None),
        _ => None,
    };
    let s2 = match f {
        24 => slot([200, 600, 180, 220], 1.0, Some(Birth::Later)),
        25..=27 => slot([200 + 4 * (f as u32 - 24), 600, 180, 220], 1.0, None),
        _ => None,
    };
    [s0, s1, s2, None]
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
    const LG: [&str; FACE_SLOTS] = ["log_gain0", "log_gain1", "log_gain2", "log_gain3"];
    const MED: [&str; FACE_SLOTS] = ["median0", "median1", "median2", "median3"];
    let s = chain.state();
    let mut v = vec![("exposure", s.exposure), ("bp", s.bp)];
    v.extend(LG.into_iter().zip(s.log_gain));
    v.extend(MED.into_iter().zip(chain.face_medians()));
    v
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
    let (mut lit_frames, mut faded_lit) = (0, 0);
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
            faces: faces(f),
            sigma: 0.004 + 0.0005 * (f % 4) as f32,
            scene_p95: scene_p95(f),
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
        assert_eq!(new.face_fade(), old.face_fade(), "frame {f}: face fade");
        let lit = old.state().log_gain.iter().any(|g| g.is_some_and(|g| g > 0.0));
        lit_frames += lit as usize;
        faded_lit += (lit && face_fade(scene_p95(f)) > 0.0 && face_fade(scene_p95(f)) < 1.0) as usize;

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
        "{FRAMES} frames: output max abs diff, image {} ({:.3} /255), packed {:.0} code; toe active on {toe_on} frames; \
         a face lift on {lit_frames} frames ({faded_lit} with the dark scene's fade)",
        worst_px[0],
        worst_px[0] * 255.0,
        worst_px[1] * 255.0
    );
    assert!(toe_on > 0 && faded_lit == 2, "toe active on {toe_on} frames, faded face lift on {faded_lit}");
    println!(
        "submissions per frame: reference {:.2}, new {:.2}",
        subs[0] as f64 / FRAMES as f64,
        subs[1] as f64 / FRAMES as f64
    );
    println!("worst relative scalar differences: {worst:?}");
}

/// With `face_max_gain` 1 the face lift is disabled: on both paths, frames with faces give exactly the output (and the
/// exposure and black point) of the same frames without any face.
#[test]
fn a_disabled_lift_equals_no_face() {
    let gpu = Gpu::new().unwrap();
    let (gtab, ltab) = tables();
    let look = LookParams { face_max_gain: 1.0, ..LookParams::default() };
    let mut chains: Vec<PostChain> = (0..4).map(|_| PostChain::new(&gpu).unwrap()).collect();
    for c in &mut chains {
        c.set_look(&look);
    }
    let with_faces = faces(9).map(|s| s.map(|s| FaceSlot { birth: None, ..s }));
    for f in [2, 6, 9] {
        let input = upload_rgb(&gpu, &frame(f), W, H).unwrap();
        let mut outs = Vec::new();
        // chains 0, 1: the reference without and with faces; 2, 3: the one-submission path
        for (i, chain) in chains.iter_mut().enumerate() {
            let p = PostParams {
                gtab: &gtab,
                ltab: &ltab,
                bias: [0.01, 0.0, -0.01],
                faces: if i % 2 == 1 { with_faces } else { [None; FACE_SLOTS] },
                sigma: 0.004,
                scene_p95: scene_p95(f),
                background: None,
            };
            if i < 2 {
                chain.run(&gpu, &input, &p).unwrap();
            } else {
                chain.submit(&gpu, &input, &p, None).unwrap();
            }
            let s = chain.state();
            outs.push((download_rgb(&gpu, chain.output()).unwrap(), s.exposure, s.bp, s.log_gain));
        }
        assert!(outs[1].3[..2].iter().all(|g| *g == Some(0.0)), "frame {f}: two faces, gain 0: {:?}", outs[1].3);
        for (a, b) in [(0, 1), (2, 3)] {
            let diff = outs[a].0.iter().zip(&outs[b].0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(diff, 0, "frame {f}, chains {a} vs {b}: {diff} values differ");
            assert_eq!((outs[a].1, outs[a].2), (outs[b].1, outs[b].2), "frame {f}: exposure and black point");
        }
    }
    println!("face_max_gain 1 with two faces: bit-identical to no face on 3 frames, both paths");
}
