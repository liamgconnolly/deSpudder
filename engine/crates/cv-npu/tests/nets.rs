//! `Nets::open` + `Nets::run` on OpenVINO's CPU device (f32), skipped unless `$CV_NPU_OPENVINO` names the OpenVINO C
//! library (e.g. win/.venv/.../openvino/libs/libopenvino_c.so.2651) and [`cv_npu::models_dir`] (`$DESPUDDER_DATA`)
//! holds the prepared models. With `$CV_NPU_REF` (`tests/decoder_ref.py` with MODELS), the outputs must match
//! OpenVINO's Python API on the same inputs. No timing: the CPU device says nothing about the NPU.

mod common;

use common::{ref_bytes, ref_dir, ref_f32, ref_json};
use cv_npu::{FACE_LUMA_LEN, FEATURES, Inputs, LANDMARK_INPUT_BYTES, Nets, PALM_INPUT_BYTES, SEG_H, SEG_IN_ROW};
use std::sync::Once;

fn open() -> Option<Nets> {
    let Some(lib) = std::env::var_os("CV_NPU_OPENVINO") else {
        eprintln!("SKIP: set CV_NPU_OPENVINO to the OpenVINO C library");
        return None;
    };
    let models = cv_npu::models_dir();
    if !models.join("manifest.json").exists() {
        eprintln!("SKIP: no prepared models in {} (win/prep_models.py)", models.display());
        return None;
    }
    static LOAD: Once = Once::new();
    LOAD.call_once(|| openvino_sys::library::load_from(lib).expect("loading OpenVINO"));
    Some(Nets::open(&models, "CPU").unwrap_or_else(|e| panic!("{e:#}")))
}

/// Deterministic noise bytes.
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as u8
        })
        .collect()
}

#[test]
fn all_five_nets_run_and_match_openvino_python() {
    let Some(mut nets) = open() else { return };
    let refs = ref_dir().filter(|d| d.join("net_luma.bin").exists());
    let input = |name: &str, n: usize, seed: u64| match &refs {
        Some(d) => ref_bytes(d, name),
        None => noise(n, seed),
    };
    let luma = input("net_luma", FACE_LUMA_LEN, 1);
    let rgb224 = input("net_rgb224", 224 * 224 * 3, 2);
    let rgbx = input("net_rgbx", SEG_H * SEG_IN_ROW, 3);
    let palm = input("net_palm", PALM_INPUT_BYTES, 4);
    let crops = input("net_crops", 2 * LANDMARK_INPUT_BYTES, 5);
    let (c0, c1) = crops.split_at(LANDMARK_INPUT_BYTES);
    let inputs = Inputs {
        face: Some(&luma),
        backbone: Some(&rgb224),
        seg: Some(&rgbx),
        palm: Some(&palm),
        landmarks: [Some(c0), Some(c1)],
    };
    let out = nets.run(&inputs).unwrap();
    assert!(out.features.iter().all(|v| v.is_finite()) && out.features.iter().any(|&v| v != 0.0));
    let Some(dir) = refs else {
        eprintln!("SKIP comparison: no $CV_NPU_REF with net outputs");
        return;
    };
    let feat = common::max_abs(&out.features, &ref_f32(&dir, "net_features"));
    let alpha = out.alpha.iter().zip(ref_bytes(&dir, "net_alpha")).map(|(a, b)| a.abs_diff(b)).max().unwrap();
    let boxes = common::max_abs(out.palm_boxes.as_flattened(), &ref_f32(&dir, "net_palm_boxes"));
    let logits = common::max_abs(&out.palm_logits[..], &ref_f32(&dir, "net_palm_logits"));
    let lm_ref = ref_f32(&dir, "net_landmarks");
    let mut lm = 0f32;
    for (o, w) in out.landmarks.iter().zip(lm_ref.chunks(128)) {
        let ours: Vec<f32> = o.points.iter().chain([&o.presence, &o.handedness]).chain(&o.world).copied().collect();
        lm = lm.max(common::max_abs(&ours, w));
    }
    let want: Vec<Vec<f64>> = serde_json::from_value(ref_json(&dir)["net_faces"].clone()).unwrap();
    println!(
        "CPU f32 vs OpenVINO Python: features {feat:.2e}, mask {alpha} (u8), palm boxes {boxes:.2e} logits \
         {logits:.2e}, landmarks {lm:.2e}, faces {} vs {}",
        out.faces.len(),
        want.len()
    );
    assert_eq!(out.faces.len(), want.len());
    assert!(feat <= 1e-4 && alpha <= 1 && boxes <= 1e-3 && logits <= 1e-4 && lm <= 1e-3);
}

#[test]
fn a_subset_runs_and_the_rest_keeps_its_outputs() {
    let Some(mut nets) = open() else { return };
    let (luma, rgb224, rgbx) = (noise(FACE_LUMA_LEN, 7), noise(224 * 224 * 3, 8), noise(SEG_H * SEG_IN_ROW, 9));
    let all = Inputs { face: Some(&luma), backbone: Some(&rgb224), seg: Some(&rgbx), ..Inputs::default() };
    let first = nets.run(&all).unwrap();
    let (features, alpha) = (first.features, first.alpha.clone());
    let other = noise(224 * 224 * 3, 10);
    let out = nets.run(&Inputs { backbone: Some(&other), ..Inputs::default() }).unwrap();
    assert_ne!(out.features, features, "the backbone ran on its new input");
    assert_eq!(out.alpha, alpha, "segmentation was not due: its mask is the last one");
    let out = nets.run(&Inputs { backbone: Some(&rgb224), ..Inputs::default() }).unwrap();
    assert_eq!(out.features, features, "the same input gives the same features");
    assert!(nets.run(&Inputs { backbone: Some(&rgb224[1..]), ..Inputs::default() }).is_err(), "a short input");
    assert_eq!(nets.run(&Inputs::default()).unwrap().features.len(), FEATURES);
}
