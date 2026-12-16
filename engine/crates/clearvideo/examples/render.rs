//! Renders an NV12 take (`mftool record`: `<take>.nv12` + `<take>.json`) through the engine on the GPU, with the
//! default look and the L1 light settings: what the virtual camera would show, in seconds (bench/beforeafter.py stays
//! the stage-by-stage reference). `<output>.mp4`: the webcam as it came in (left) beside the engine's output (right),
//! H.264 through ffmpeg (on PATH); `<output>.nv12`: the output's BT.709 full-range NV12 frames back to back
//! (`--side-by-side`: 3840 wide, as the video). The output is processed webcam frames: it must go in the take's own
//! folder (the private data folder).
//!
//!     render <take.nv12> <output.mp4|.nv12> [--start N] [--frames N] [--side-by-side]
//!         [--tonemap S [--tone-mid]] [--anchor-unclipped] [--anchor-floor F]

use anyhow::{Context, Result, bail, ensure};
use clearvideo::face::frame_ns;
use clearvideo::look::Look;
use clearvideo::pipeline::{HEIGHT, Pipeline, WIDTH};
use cv_gpu::{Gpu, Nv12Format, Nv12In, Nv12Out};
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let value = |f: &str| -> Result<Option<f64>> {
        match args.iter().position(|a| a == f) {
            None => Ok(None),
            Some(i) => Ok(Some(args.get(i + 1).with_context(|| format!("{f} needs a value"))?.parse()?)),
        }
    };
    let paths: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    let [input, output] = paths[..] else {
        bail!("usage: render <take.nv12> <output.nv12> [--start N] [--frames N] [--tonemap S [--tone-mid]] [--anchor-unclipped] [--anchor-floor F]")
    };
    let (input, output) = (PathBuf::from(input), PathBuf::from(output));
    let dir = |p: &Path| -> Result<PathBuf> {
        let d = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        d.canonicalize().with_context(|| format!("{}", d.display()))
    };
    ensure!(dir(&output)? == dir(&input)?, "{}: the output must be in the take's folder (webcam frames stay there)", output.display());

    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(input.with_extension("json"))?)?;
    let get = |k: &str| meta[k].as_i64().unwrap_or(-1);
    ensure!(get("width") == WIDTH as i64 && get("height") == HEIGHT as i64, "the take is not 1920x1080");
    // as vcamctl: MF's matrix (1 = BT.709) and range (1 = 0..255), BT.601 studio when not reported
    let base = if get("yuv_matrix") == 1 { Nv12Format::BT709_STUDIO } else { Nv12Format::BT601_STUDIO };
    let fmt = Nv12Format { full_range: get("nominal_range") == 1, ..base };

    let gpu = Gpu::new()?;
    let mut pipe = Pipeline::new(&gpu, true)?;
    pipe.set_look(&Look::default());
    pipe.settle();
    let tonemap = value("--tonemap")?.unwrap_or(0.0) as f32;
    ensure!((0.0..=1.0).contains(&tonemap), "--tonemap takes 0..1");
    pipe.set_tonemap(tonemap, flag("--tone-mid"));
    let floor = value("--anchor-floor")?;
    ensure!(floor.is_none_or(|f| f > 0.0 && f <= 1.0), "--anchor-floor takes (0, 1]");
    pipe.set_anchor(Some(flag("--anchor-unclipped")), floor);

    let mut nv12_in = Nv12In::new(&gpu, WIDTH, HEIGHT, fmt)?;
    let mut nv12_out = Nv12Out::new(&gpu, WIDTH, HEIGHT, Nv12Format::BT709_FULL)?;
    let bytes = (WIDTH * HEIGHT * 3 / 2) as usize;
    let mut src = BufReader::new(File::open(&input).with_context(|| format!("opening {}", input.display()))?);
    let start = value("--start")?.unwrap_or(0.0) as u64;
    src.seek(SeekFrom::Start(start * bytes as u64))?;
    let frames = value("--frames")?.map_or(usize::MAX, |n| n as usize);
    let mp4 = output.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4"));
    let wide = mp4 || flag("--side-by-side");
    let ow = if wide { 2 * WIDTH } else { WIDTH };
    let mut ffmpeg = None;
    let sink: Box<dyn Write> = if mp4 {
        let mut c = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", &format!("{ow}x{HEIGHT}")])
            .args(["-r", "30", "-color_range", "pc", "-colorspace", "bt709", "-i", "-", "-c:v", "libx264", "-crf", "16"])
            .args(["-pix_fmt", "yuv420p", "-vf", "scale=out_range=tv:out_color_matrix=bt709", "-color_range", "tv"])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"])
            .arg(&output)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .context("starting ffmpeg (needed for .mp4 output)")?;
        let stdin = c.stdin.take().unwrap();
        ffmpeg = Some(c);
        Box::new(stdin)
    } else {
        Box::new(File::create(&output)?)
    };
    let mut out = BufWriter::with_capacity(1 << 22, sink);
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut left = vec![0u8; bytes];
    let mut row = vec![0u8; 2 * w];
    let mut frame = vec![0u8; bytes];
    let t = std::time::Instant::now();
    let mut i = 0usize;
    while i < frames {
        match src.read_exact(&mut frame) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            r => r.with_context(|| format!("reading frame {i}"))?,
        }
        let img = nv12_in.convert(&gpu, &frame)?;
        if wide {
            // the input through the same NV12 output pass, so both halves share range and matrix
            left.copy_from_slice(nv12_out.convert(&gpu, img)?);
        }
        let done = pipe.process_image(&gpu, img, frame_ns(i as u64))?;
        let right = nv12_out.convert(&gpu, done)?;
        if wide {
            // Y rows, then UV rows (h / 2 of them, also w bytes each): left half then right half
            for y in 0..h * 3 / 2 {
                row[..w].copy_from_slice(&left[y * w..(y + 1) * w]);
                row[w..].copy_from_slice(&right[y * w..(y + 1) * w]);
                out.write_all(&row)?;
            }
        } else {
            out.write_all(right)?;
        }
        i += 1;
    }
    out.flush()?;
    drop(out);
    if let Some(mut c) = ffmpeg {
        ensure!(c.wait()?.success(), "ffmpeg failed");
    }
    eprintln!("render: {i} frames from {start} in {:.1} s ({fmt:?}, tonemap {tonemap})", t.elapsed().as_secs_f64());
    Ok(())
}
