//! Helpers shared by the integration tests: the golden fixtures (raw format of `bench/golden.py`) and the SVDLUT
//! heads file.
#![allow(dead_code)] // each test binary uses a subset

use std::path::PathBuf;

pub const TAKES: [&str; 3] = ["20261206-143831", "20261206-145214", "empty-window"];

fn cache() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/clearvideo")
}

/// One golden take: `~/.cache/clearvideo/golden/<take>/`, arrays as raw little-endian `<name>.bin`.
pub struct Take {
    pub name: &'static str,
    dir: PathBuf,
    /// N, the number of sequence frames, from index.json.
    pub frames: usize,
}

impl Take {
    /// None (with a message) when the take has not been rendered completely.
    pub fn open(name: &'static str) -> Option<Take> {
        let dir = cache().join("golden").join(name);
        let Ok(text) = std::fs::read_to_string(dir.join("index.json")) else {
            eprintln!("SKIP {name}: no golden fixtures in {} (render them with bench/golden.py)", dir.display());
            return None;
        };
        let index: serde_json::Value = serde_json::from_str(&text).expect("index.json");
        if index["complete"] != true {
            eprintln!("SKIP {name}: golden render incomplete");
            return None;
        }
        let frames = index["frames"].as_u64().expect("frames") as usize;
        Some(Take { name, dir, frames })
    }

    pub fn bytes(&self, name: &str, per_frame: usize) -> Vec<u8> {
        let path = self.dir.join(format!("{name}.bin"));
        let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(data.len(), self.frames * per_frame, "{}: unexpected size", path.display());
        data
    }

    /// A float32 sequence array with `per_frame` values per frame, all N frames.
    pub fn f32(&self, name: &str, per_frame: usize) -> Vec<f32> {
        le_f32(&self.bytes(name, per_frame * 4))
    }
}

/// The bytes of `svdlut_ppr10k_b_heads.bin` from `$CV_NPU_HEADS_DIR`, else [`cv_npu::models_dir`]. None (with a message) when
/// it is missing.
pub fn heads() -> Option<Vec<u8>> {
    let dir = std::env::var_os("CV_NPU_HEADS_DIR").map(PathBuf::from).unwrap_or_else(cv_npu::models_dir);
    let path = dir.join(cv_npu::HEADS_FILE);
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("SKIP: no {} (write it with `bench/export_heads.py --out <dir>`)", path.display());
        return None;
    };
    Some(bytes)
}

pub fn le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Max abs difference; panics on a non-finite operand or difference (`f32::max` would silently drop a NaN).
pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| {
            let d = (x - y).abs();
            assert!(d.is_finite(), "non-finite value at {i}: {x} vs {y}");
            d
        })
        .fold(0.0, f32::max)
}

/// `$CV_NPU_REF`: the directory `tests/decoder_ref.py` wrote. None (with a message) when unset.
pub fn ref_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("CV_NPU_REF").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("SKIP: set CV_NPU_REF to a directory written by tests/decoder_ref.py");
    }
    dir
}

/// `<dir>/<name>.bin` as little-endian f32.
pub fn ref_f32(dir: &std::path::Path, name: &str) -> Vec<f32> {
    le_f32(&ref_bytes(dir, name))
}

pub fn ref_bytes(dir: &std::path::Path, name: &str) -> Vec<u8> {
    let path = dir.join(format!("{name}.bin"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn ref_json(dir: &std::path::Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("ref.json")).expect("ref.json")).expect("ref.json")
}
