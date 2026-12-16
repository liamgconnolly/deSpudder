//! Whole-pipeline replay for the reference check (`tools/e2e.py`): rgb24 1920x1080 frames back to back (a golden
//! take's `<take>.rgb`) through `Pipeline::process` from a fresh state with the default look, writing the final rgb24
//! frames to `<output>` and one JSON line of scalars per frame (`{"frame"}` plus `stats::scalars`) to
//! `<output>` with the extension `.jsonl`.
//!
//!     cargo run --release --example replay -- <input.rgb> <output.rgb>

use anyhow::{Context, Result, bail};
use clearvideo::face::frame_ns;
use clearvideo::look::Look;
use clearvideo::pipeline::{HEIGHT, Pipeline, WIDTH};
use clearvideo::stats;
use cv_gpu::{Gpu, PackOut, Rgb8Out, upload_rgb};
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [input, output] = &args[..] else { bail!("usage: replay <input.rgb> <output.rgb>") };
    // The output is processed webcam frames: it stays in the fixture cache (the private data folder on Windows).
    let cache = cv_gpu::cache_dir().canonicalize().context("the fixture cache does not exist")?;
    let dir = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    if !dir.canonicalize().with_context(|| format!("{}", dir.display()))?.starts_with(&cache) {
        bail!("{}: the output must be under {} (webcam frames stay there)", output.display(), cache.display());
    }
    let gpu = Gpu::new()?;
    let mut pipe = Pipeline::new(&gpu, true)?;
    pipe.set_look(&Look::default()); // never the user's look.toml: a replay is the same whatever the tray last wrote
    pipe.settle();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT)?;
    let mut src = BufReader::new(File::open(input).with_context(|| format!("opening {}", input.display()))?);
    let mut out = BufWriter::with_capacity(1 << 20, File::create(output)?);
    let mut json = BufWriter::new(File::create(output.with_extension("jsonl"))?);
    let mut frame = vec![0u8; (WIDTH * HEIGHT * 3) as usize];
    let mut i = 0usize;
    loop {
        match src.read_exact(&mut frame) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            r => r.with_context(|| format!("reading frame {i}"))?,
        }
        let rgb: Vec<f32> = frame.iter().map(|&v| v as f32 / 255.0).collect();
        let img = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT)?;
        out.write_all(pipe.process(&gpu, &img, frame_ns(i as u64), PackOut::Rgb8(&mut rgb8))?)?;
        write!(json, "{{\"frame\":{i}")?;
        stats::scalars(&mut json, &pipe)?;
        json.write_all(b"}\n")?;
        i += 1;
    }
    out.flush()?;
    json.flush()?;
    eprintln!("replay: {i} frames");
    Ok(())
}
