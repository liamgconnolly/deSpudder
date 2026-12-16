//! Plan B2 validation against the golden fixtures of the three takes (`cargo test -p cv-post --test golden --
//! --nocapture` prints the numbers).

mod common;

use common::{DARK, Golden, TAKES, opt, psnr};
use cv_gpu::{Gpu, download_rgb, upload_rgb};
use cv_post::{
    GTAB_LEN, HEIGHT, LTAB_LEN, LumaPercentile, PostChain, PostParams, PostState, ShadowToe, Sharpen, SvdlutApply,
    Tone, WIDTH,
};

const STAGE_DB: f64 = 45.0;
const CHAIN_DB: f64 = 42.0;

/// The golden tables of frame `f`.
struct Tables {
    gtab: Vec<f32>,
    ltab: Vec<f32>,
    bias: Vec<f32>,
}

impl Tables {
    fn load(g: &Golden) -> Tables {
        Tables { gtab: g.f32s("gtab"), ltab: g.f32s("ltab"), bias: g.f32s("bias") }
    }

    fn frame(&self, f: usize) -> (&[f32], &[f32], [f32; 3]) {
        let b = &self.bias[f * 3..f * 3 + 3];
        (&self.gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN], &self.ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN], [b[0], b[1], b[2]])
    }
}

fn rel(a: f32, b: f64) -> f64 {
    (a as f64 - b).abs() / b.abs()
}

/// Each stage from its golden input and golden scalars; LumaPercentile against the golden statistics. Every
/// comparison meets its threshold on its own (a NaN fails) before the worst cases are aggregated.
///
/// shortcut: the fixtures were rendered with the face lift (removed 2026-12-16), so the tone stage is compared only on
/// frames without a face; compare every frame once bench/golden.py renders without the lift.
#[test]
fn stages_match_golden() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (WIDTH, HEIGHT);
    let mut svdlut = SvdlutApply::new(&gpu, w, h).unwrap();
    let mut tone = Tone::new(&gpu, w, h).unwrap();
    let mut pct = LumaPercentile::new(&gpu, w, h).unwrap();
    let mut anchor = LumaPercentile::linear(&gpu, w, h).unwrap();
    let mut toe = ShadowToe::new(&gpu, w, h).unwrap();
    let mut sharpen = Sharpen::new(&gpu, w, h).unwrap();
    let (mut worst_db, mut worst_pct) = (f64::INFINITY, 0.0f64);
    let (mut frames, mut tone_frames) = (0usize, 0usize);
    println!("take             frame  svdlut  tone   toe   sharpen (dB)   pct rel");
    for take in TAKES {
        let g = Golden::load(take);
        let tables = Tables::load(&g);
        let (toe_b, sigma, toe_pct) = (g.f64s("toe_b"), g.f64s("sigma"), g.f64s("toe_pct"));
        let (anchor_p95, exposure) = (g.f64s("anchor_p95"), g.f64s("anchor_k_after"));
        let faces = g.faces();
        for &f in &g.spatial {
            let stage =
                |img: &cv_gpu::Image, golden: &str| psnr(&download_rgb(&gpu, img).unwrap(), &g.spatial(f, golden));
            let input = |name: &str| upload_rgb(&gpu, &g.spatial(f, name), w, h).unwrap();

            let (gtab, ltab, bias) = tables.frame(f);
            let db_svd = stage(svdlut.run(&gpu, &input("pre"), gtab, ltab, bias).unwrap(), "svdlut");

            let svd_golden = input("svdlut");
            let anchor_rel = rel(anchor.run_quantile(&gpu, &svd_golden, 0.95).unwrap(), anchor_p95[f]);
            assert!(anchor_rel <= 0.005, "{take} f{f}: anchor p95 error {:.4}%", anchor_rel * 100.0);
            let db_tone = faces[f].is_none().then(|| stage(tone.run(&gpu, &svd_golden, exposure[f] as f32).unwrap(), "facetone"));

            let tone_golden = input("facetone");
            let pct_rel = rel(pct.run(&gpu, &tone_golden).unwrap(), toe_pct[f]);
            let db_toe = stage(toe.run(&gpu, &tone_golden, toe_b[f] as f32).unwrap(), "toe");
            // the toe's black point 0: the stage alone, from the golden toe output
            sharpen.run(&gpu, &input("toe"), 0.0, sigma[f] as f32, None).unwrap();
            let db_sharp = stage(sharpen.output(), "final");

            println!(
                "{take:16} {f:5}  {db_svd:6.2}  {:>6}  {db_toe:6.2}  {db_sharp:7.2}   {:.5}%",
                db_tone.map_or("-".into(), |db| format!("{db:.2}")),
                pct_rel * 100.0
            );
            tone_frames += db_tone.is_some() as usize;
            let dbs = [("svdlut", Some(db_svd)), ("tone", db_tone), ("toe", Some(db_toe)), ("sharpen", Some(db_sharp))];
            for (name, db) in dbs.into_iter().filter_map(|(n, db)| Some((n, db?))) {
                assert!(db >= STAGE_DB, "{take} f{f} {name}: {db:.2} dB, below {STAGE_DB} dB");
                worst_db = worst_db.min(db);
            }
            assert!(pct_rel <= 0.005, "{take} f{f}: LumaPercentile off by {:.4} %", pct_rel * 100.0);
            worst_pct = worst_pct.max(pct_rel);
            frames += 1;
        }
    }
    println!(
        "{frames} frames ({tone_frames} without a face): worst stage {worst_db:.2} dB, worst percentile error {:.4}%",
        worst_pct * 100.0
    );
    assert!(tone_frames > 0, "every spatial frame has a face: Tone was never compared");
}

/// The whole chain per spatial frame, from the golden pre output, tables and EMA state before the frame.
///
/// shortcut: frames with a face are skipped (their fixtures hold the removed face lift); compare every frame once
/// bench/golden.py renders without the lift.
#[test]
fn chain_matches_golden() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let mut worst = f64::INFINITY;
    println!("take             frame  final dB   bp after (golden)");
    for take in TAKES.into_iter().chain([DARK]) {
        let g = Golden::load(take);
        let tables = Tables::load(&g);
        let (bp0, bp1) = (g.f64s("toe_bp_before"), g.f64s("toe_bp_after"));
        let exposure0 = g.f64s("anchor_k_before");
        let sigma = g.f64s("sigma");
        let faces = g.faces();
        for &f in g.spatial.iter().filter(|&&f| faces[f].is_none()) {
            let (gtab, ltab, bias) = tables.frame(f);
            let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
            chain.set_state(PostState { bp: opt(bp0[f]), exposure: opt(exposure0[f]) });
            let p = PostParams { gtab, ltab, bias, sigma: sigma[f] as f32, background: None };
            let out = chain.run(&gpu, &input, &p).unwrap();
            let db = psnr(&download_rgb(&gpu, out).unwrap(), &g.spatial(f, "final"));
            let s = chain.state();
            println!("{take:16} {f:5}  {db:8.2}   {:.6} ({:.6})", s.bp.unwrap(), bp1[f]);
            println!("  post GPU {:.3} ms (correctness run, not timing-grade)", chain.timings().total());
            assert!(db >= CHAIN_DB, "{take} f{f}: the chain is below {CHAIN_DB} dB: {db:.2} dB");
            worst = worst.min(db);
        }
    }
    println!("worst chain {worst:.2} dB");
}

/// The CPU EMA logic over all frames, fed the golden per-frame statistics.
#[test]
fn ema_reproduces_golden() {
    for take in TAKES.into_iter().chain([DARK]) {
        let g = Golden::load(take);
        let (pct, bp, toe_b) = (g.f64s("toe_pct"), g.f64s("toe_bp_after"), g.f64s("toe_b"));
        let (p95, exposure) = (g.f64s("anchor_p95"), g.f64s("anchor_k_after"));
        let active = g.f64s("toe_active");
        let mut s = PostState::default();
        let mut d_bp = 0.0f64;
        for i in 0..g.n {
            let k = s.exposure_step(p95[i] as f32);
            assert!((k as f64 - exposure[i]).abs() <= 1e-6, "{take} frame {i}: exposure {k} vs golden {}", exposure[i]);
            let b = s.toe_step(pct[i] as f32);
            assert_eq!(ShadowToe::active(b), active[i] != 0.0, "{take} frame {i}: toe activity");
            let bp_mine = s.bp.unwrap();
            let (e_bp, e_b) = ((bp_mine as f64 - bp[i]).abs(), (b as f64 - toe_b[i]).abs());
            assert!(
                e_bp <= 1e-4 && e_b <= 1e-4,
                "{take} frame {i}: bp {bp_mine} vs golden {}, b {b} vs golden {}",
                bp[i],
                toe_b[i]
            );
            d_bp = d_bp.max(e_bp).max(e_b);
        }
        println!("{take:16} {} frames: max |bp - golden| {d_bp:.2e}", g.n);
    }
}
