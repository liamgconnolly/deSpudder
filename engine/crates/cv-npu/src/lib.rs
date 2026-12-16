//! The nets of the engine through OpenVINO (the Intel NPU), and the CPU half of SVDLUT.
//!
//! - [`Nets`]: YuNet face detection, the SVDLUT backbone (ResNet-18 of PPR10K), Longpipe person segmentation and the
//!   MediaPipe palm detector and hand landmarks, compiled from the prepared models of `win/prep_models.py`
//!   ([`models_dir`]); [`Nets::run`] runs the nets due on a frame together and decodes their outputs in float, as
//!   `bench/` does.
//! - [`Svdlut`]: the SVDLUT heads on the 512 backbone features, the rank-8 SVD LUT reconstruction, the
//!   parameter EMA and the folding into the tables `cv-post`'s `SvdlutApply` reads, exactly as
//!   `bench/enhance_lut.py` (`SVDLUT._predict`, `Enhancer._smooth`, the top of `SVDLUT._transform`).

mod face;
mod nets;
mod svdlut;

use std::path::PathBuf;

pub use face::{FACE_LUMA_LEN, Face, Faces, MAX_FACES, decode as decode_faces};
pub use nets::{
    Inputs, LANDMARK_INPUT_BYTES, LandmarkOutput, Nets, Outputs, PALM_ANCHORS, PALM_INPUT_BYTES, SEG_ALPHA_BYTES,
    SEG_H, SEG_IN_ROW, SEG_W, decode_alpha,
};
pub use svdlut::{FEATURES, GTAB_LEN, HEADS_FILE, LTAB_LEN, Params, Svdlut};

/// bench/'s fixture cache, where `bench/golden.py` writes the golden fixtures: `$CLEARVIDEO_CACHE`, else on Windows
/// `<data>/bench-home/.cache/clearvideo` (`win/benchwin.py` redirects bench's home there; `<data>` is
/// `$DESPUDDER_DATA`, else `%USERPROFILE%/Projects/deSpudder`), else `~/.cache/clearvideo`.
pub fn cache_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("CLEARVIDEO_CACHE").unwrap_or_else(|| {
        if cfg!(windows) {
            let data = var("DESPUDDER_DATA")
                .unwrap_or_else(|| var("USERPROFILE").unwrap_or_default().join("Projects").join("deSpudder"));
            data.join("bench-home").join(".cache").join("clearvideo")
        } else {
            var("HOME").unwrap_or_default().join(".cache").join("clearvideo")
        }
    })
}

/// The prepared models (`manifest.json`) and `svdlut_ppr10k_b_heads.bin`: `<data>/models/prepared`, `<data>` being
/// `$DESPUDDER_DATA`, else `~/Projects/deSpudder` (`%USERPROFILE%` on Windows), as `win/fetch_models.py` has it.
pub fn models_dir() -> PathBuf {
    let data = std::env::var_os("DESPUDDER_DATA").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).unwrap_or_default();
        PathBuf::from(home).join("Projects").join("deSpudder")
    });
    data.join("models").join("prepared")
}
