//! The nets of the engine through OpenVINO (the Intel NPU), and the CPU half of SVDLUT.
//!
//! - [`Nets`]: YuNet face detection, the SVDLUT backbone (ResNet-18 of PPR10K), Longpipe person segmentation and the
//!   MediaPipe palm detector and hand landmarks, compiled from the prepared models of `win/prep_models.py`
//!   ([`models_dir`]); [`Nets::run`] runs the nets due on a frame together and decodes their outputs in float, as
//!   `bench/` does.
//! - [`Svdlut`]: the SVDLUT heads on the 512 backbone features, the rank-8 SVD LUT reconstruction, the
//!   parameter EMA and the folding into the tables `cv-post`'s `SvdlutApply` reads, exactly as
//!   `bench/enhance_lut.py` (`SVDLUT._predict`, `Enhancer._smooth`, the top of `SVDLUT._transform`).

mod denoise;
mod face;
mod nets;
mod svdlut;

use std::path::{Path, PathBuf};

pub use denoise::{DN_H, DN_LEN, DN_W, VideoDenoiser};
pub use face::{FACE_LUMA_LEN, Face, Faces, MAX_FACES, decode as decode_faces, decode_blaze};
pub use nets::{
    Inputs, LANDMARK_INPUT_BYTES, LandmarkOutput, Nets, Outputs, PALM_ANCHORS, PALM_INPUT_BYTES, SEG_ALPHA_BYTES,
    SEG_H, SEG_IN_ROW, SEG_W, decode_alpha,
};
pub use svdlut::{FEATURES, GTAB_LEN, HEADS_FILE, LTAB_LEN, Params, Svdlut};

/// bench/'s fixture cache, where `bench/golden.py` writes the golden fixtures: on Windows
/// `<data>/bench-home/.cache/clearvideo` (`win/benchwin.py` redirects bench's home there; `<data>` is
/// `$DESPUDDER_DATA`, else `%USERPROFILE%/Projects/deSpudder`), else `~/.cache/clearvideo`.
pub fn cache_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        let data = var("DESPUDDER_DATA")
            .unwrap_or_else(|| var("USERPROFILE").unwrap_or_default().join("Projects").join("deSpudder"));
        data.join("bench-home").join(".cache").join("clearvideo")
    } else {
        var("HOME").unwrap_or_default().join(".cache").join("clearvideo")
    }
}

/// The prepared models (`manifest.json`) and `svdlut_ppr10k_b_heads.bin`: `<data>/models/prepared`, `<data>` being
/// `$DESPUDDER_DATA`, else `~/Projects/deSpudder` (`%USERPROFILE%` on Windows), as `win/fetch_models.py` has it. When
/// `$DESPUDDER_DATA` is unset and that folder has no manifest: the installer's `%ProgramData%\deSpudder\models\prepared` if it
/// has one.
pub fn models_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = var(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).unwrap_or_default();
    models_dir_from(var("DESPUDDER_DATA"), &home, installed_models())
}

/// `%ProgramData%\deSpudder\models\prepared`, where the installed release keeps the models as the dev folder has
/// them (the FastDVDnet stages one level up, in `models`; users may only read it).
fn installed_models() -> Option<PathBuf> {
    std::env::var_os("ProgramData").filter(|v| !v.is_empty()).map(|p| PathBuf::from(p).join("deSpudder").join("models").join("prepared"))
}

fn models_dir_from(data: Option<PathBuf>, home: &Path, installed: Option<PathBuf>) -> PathBuf {
    if let Some(data) = data {
        return data.join("models").join("prepared");
    }
    let dev = home.join("Projects").join("deSpudder").join("models").join("prepared");
    match installed {
        Some(i) if !dev.join("manifest.json").is_file() && i.join("manifest.json").is_file() => i,
        _ => dev,
    }
}

/// OpenVINO's compiled-blob cache for the models in `models_dir`: `<models_dir>/cache`, except for the installed
/// models, whose folder users cannot write: `%LOCALAPPDATA%\deSpudder\cache`.
pub fn blob_cache_dir(models_dir: &Path) -> PathBuf {
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
    blob_cache_from(models_dir, installed_models(), local)
}

fn blob_cache_from(models_dir: &Path, installed: Option<PathBuf>, local: Option<PathBuf>) -> PathBuf {
    match local {
        Some(l) if installed.as_deref() == Some(models_dir) => l.join("deSpudder").join("cache"),
        _ => models_dir.join("cache"),
    }
}

/// An OpenVINO `Core`, loading `openvino_c` from beside the running exe when it is there (the installer puts the
/// runtime beside vcamctl.exe), else from where `openvino-sys` looks (`PATH` and OpenVINO's variables: the dev setup).
pub(crate) fn ov_core() -> anyhow::Result<openvino::Core> {
    let file = format!("{}openvino_c{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join(file)));
    if let Some(p) = beside.filter(|p| p.is_file()) {
        openvino_sys::library::load_from(&p).map_err(|e| anyhow::anyhow!("loading {}: {e}", p.display()))?;
    }
    Ok(openvino::Core::new()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_and_blob_cache_paths() {
        let tmp = std::env::temp_dir().join(format!("cv-npu-paths-{}", std::process::id()));
        let home = tmp.join("home");
        let dev = home.join("Projects").join("deSpudder").join("models").join("prepared");
        let inst = tmp.join("pd").join("deSpudder").join("models").join("prepared");
        let pick = |data: Option<PathBuf>| models_dir_from(data, &home, Some(inst.clone()));
        // No manifest anywhere: the dev path, so the error names the folder the dev recipes fill.
        assert_eq!(pick(None), dev);
        std::fs::create_dir_all(&inst).unwrap();
        std::fs::write(inst.join("manifest.json"), "{}").unwrap();
        assert_eq!(pick(None), inst);
        assert_eq!(pick(Some(tmp.join("data"))), tmp.join("data").join("models").join("prepared"));
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::write(dev.join("manifest.json"), "{}").unwrap();
        assert_eq!(pick(None), dev); // the dev setup wins over an installed release
        assert_eq!(models_dir_from(None, &home, None), dev);
        std::fs::remove_dir_all(&tmp).unwrap();

        let local = Some(tmp.join("local"));
        let cache = |m: &Path, l: Option<PathBuf>| blob_cache_from(m, Some(inst.clone()), l);
        assert_eq!(cache(&inst, local.clone()), tmp.join("local").join("deSpudder").join("cache"));
        assert_eq!(cache(&dev, local), dev.join("cache"));
        assert_eq!(cache(&inst, None), inst.join("cache"));
    }
}
