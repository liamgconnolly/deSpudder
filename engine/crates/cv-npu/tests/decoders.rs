//! The float decoders against bench/ on the synthetic data of `tests/decoder_ref.py` (`$CV_NPU_REF`; skipped
//! without it): YuNet's face decode, the Longpipe mask rounding and the SVDLUT heads with their reconstruction.

mod common;

use common::{max_abs, ref_bytes, ref_dir, ref_f32, ref_json};
use cv_npu::{Faces, SEG_ALPHA_BYTES, Svdlut};

/// [x, y, w, h, score] per face, as ref.json has them.
fn rows(faces: &Faces) -> Vec<[f64; 5]> {
    faces
        .as_slice()
        .iter()
        .map(|f| [f.rect[0], f.rect[1], f.rect[2], f.rect[3]].map(f64::from))
        .zip(faces.as_slice())
        .map(|(r, f)| [r[0], r[1], r[2], r[3], f64::from(f.score)])
        .collect()
}

/// Max abs difference of two face lists with the same number of faces (boxes in 1080p px, scores).
pub fn face_diff(ours: &Faces, want: &serde_json::Value) -> (f64, f64) {
    let want: Vec<Vec<f64>> = serde_json::from_value(want.clone()).unwrap();
    let ours = rows(ours);
    assert_eq!(ours.len(), want.len(), "face count: ours {ours:?}, bench {want:?}");
    let (mut boxes, mut scores) = (0f64, 0f64);
    for (o, w) in ours.iter().zip(&want) {
        boxes = (0..4).map(|i| (o[i] - w[i]).abs()).fold(boxes, f64::max);
        scores = scores.max((o[4] - w[4]).abs());
    }
    (boxes, scores)
}

#[test]
fn yunet_decode_matches_bench() {
    let Some(dir) = ref_dir() else { return };
    let want = ref_json(&dir)["yunet"].as_array().unwrap().clone();
    let data = ref_f32(&dir, "yunet_out");
    let cells = [6400, 1600, 400];
    let per_case = 2 * 8400 + 4 * 8400;
    assert_eq!(data.len(), want.len() * per_case);
    let (mut boxes, mut scores, mut faces) = (0f64, 0f64, 0);
    for (case, want) in data.chunks(per_case).zip(&want) {
        let mut at = 0;
        let mut take = |n: usize| {
            at += n;
            &case[at - n..at]
        };
        let cls = cells.map(&mut take);
        let obj = cells.map(&mut take);
        let bbox = cells.map(|n| take(4 * n));
        let ours = cv_npu::decode_faces(cls, obj, bbox);
        let (b, s) = face_diff(&ours, want);
        (boxes, scores, faces) = (boxes.max(b), scores.max(s), faces + ours.len());
    }
    println!("YuNet decode: {} cases, {faces} faces, max abs diff box {boxes} px, score {scores:.2e}", want.len());
    assert!(boxes == 0.0 && scores <= 1e-7, "decode differs from bench");
}

#[test]
fn alpha_rounding_matches_bench() {
    let Some(dir) = ref_dir() else { return };
    let alpha = ref_f32(&dir, "alpha");
    let want = ref_bytes(&dir, "alpha_ref");
    let mut ours = vec![0u8; SEG_ALPHA_BYTES];
    cv_npu::decode_alpha(&alpha, &mut ours);
    let diff = ours.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    println!("Longpipe mask: {} px, max abs diff {diff}", ours.len());
    assert_eq!(diff, 0);
}

#[test]
fn svdlut_heads_match_bench() {
    let Some(dir) = ref_dir() else { return };
    let Some(heads) = common::heads() else { return };
    if !dir.join("svd_feat.bin").exists() {
        eprintln!("SKIP: decoder_ref.py ran without the SVDLUT checkpoint");
        return;
    }
    let (feats, want) = (ref_f32(&dir, "svd_feat"), ref_f32(&dir, "svd_pred"));
    let mut svdlut = Svdlut::from_bytes(&heads).unwrap();
    let mut worst = [0f32; 6];
    let per = want.len() / (feats.len() / 512);
    for (f, w) in feats.chunks(512).zip(want.chunks(per)) {
        svdlut.reset();
        svdlut.update(f.try_into().unwrap(), 0.0);
        let p = svdlut.predicted();
        let ours: [&[f32]; 6] = [&p.lut, &p.lw, &p.lb, &p.grid, &p.gw, &p.gb];
        let mut at = 0;
        for (e, o) in worst.iter_mut().zip(ours) {
            *e = e.max(max_abs(o, &w[at..at + o.len()]));
            at += o.len();
        }
        assert_eq!(at, per);
    }
    println!("SVDLUT heads: {} features, max abs diff lut/lw/lb/grid/gw/gb {worst:?}", feats.len() / 512);
    assert!(worst.iter().all(|&e| e <= 1e-5));
}
