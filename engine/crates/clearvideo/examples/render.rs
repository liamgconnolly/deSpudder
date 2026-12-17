//! Renders an NV12 take (`mftool record`: `<take>.nv12` + `<take>.json`) through the engine on the GPU, with the
//! default look and the L1 light settings: what the virtual camera would show, in seconds (bench/beforeafter.py stays
//! the stage-by-stage reference). `<output>.mp4`: the webcam as it came in (left) beside the engine's output (right),
//! H.264 through ffmpeg (on PATH); `<output>.nv12`: the output's BT.709 full-range NV12 frames back to back
//! (`--side-by-side`: 3840 wide, as the video). The output is processed webcam frames: it must go in the take's own
//! folder (the private data folder).
//!
//! Without an output it only measures. Either way it prints the temporal noise, input and output, over the face's
//! box (or `--box x,y,w,h`) and the whole frame: per frame pair, the SD of the luma difference (grain) and of its
//! 32x32 block means (slow blotches), averaged over the pairs, in 8-bit code values of the BT.709 full-range output;
//! and the swirl: the lag 1, 5 and 15 autocorrelation of the 32x32 block means' residuals over a still box (`--box`,
//! else the first face box), which a recursive filter raises when it turns random grain into slow drift.
//!
//!     render <take.nv12> [<output.mp4|.nv12>] [--start N] [--frames N] [--side-by-side] [--settings FILE]
//!         [--box x,y,w,h] [--tonemap S [--tone-mid]] [--anchor-unclipped] [--anchor-floor F]
//!
//! `--settings` takes a settings.txt (`clearvideo::settings`: stage switches, look keys) applied before the flags.

use anyhow::{Context, Result, bail, ensure};
use clearvideo::face::frame_ns;
use clearvideo::look::Look;
use clearvideo::settings::Settings;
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
    let (input, output) = match paths[..] {
        [i] => (PathBuf::from(i), None),
        [i, o] => (PathBuf::from(i), Some(PathBuf::from(o))),
        _ => bail!("usage: render <take.nv12> [<output.mp4|.nv12>] [--start N] [--frames N] [--settings FILE] [--box x,y,w,h] [--tonemap S [--tone-mid]] [--anchor-unclipped] [--anchor-floor F]"),
    };
    let dir = |p: &Path| -> Result<PathBuf> {
        let d = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        d.canonicalize().with_context(|| format!("{}", d.display()))
    };
    if let Some(o) = &output {
        ensure!(dir(o)? == dir(&input)?, "{}: the output must be in the take's folder (webcam frames stay there)", o.display());
    }
    let text = |f: &str| args.iter().position(|a| a == f).map(|i| args.get(i + 1).with_context(|| format!("{f} needs a value"))).transpose();
    let fixed_box = match text("--box")? {
        None => None,
        Some(b) => {
            let v: Vec<usize> = b.split(',').map(str::parse).collect::<Result<_, _>>().context("--box takes x,y,w,h")?;
            ensure!(v.len() == 4 && v[2] > 0 && v[3] > 0 && v[0] + v[2] <= WIDTH as usize && v[1] + v[3] <= HEIGHT as usize, "--box: x,y,w,h inside 1920x1080");
            Some([v[0], v[1], v[2], v[3]])
        }
    };

    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(input.with_extension("json"))?)?;
    let get = |k: &str| meta[k].as_i64().unwrap_or(-1);
    ensure!(get("width") == WIDTH as i64 && get("height") == HEIGHT as i64, "the take is not 1920x1080");
    // as vcamctl: MF's matrix (1 = BT.709) and range (1 = 0..255), BT.601 studio when not reported
    let base = if get("yuv_matrix") == 1 { Nv12Format::BT709_STUDIO } else { Nv12Format::BT601_STUDIO };
    let fmt = Nv12Format { full_range: get("nominal_range") == 1, ..base };

    let gpu = Gpu::new()?;
    let mut pipe = Pipeline::new(&gpu, true)?;
    pipe.set_look(&Look::default());
    let settings = match text("--settings")? {
        None => Settings::default(),
        Some(f) => {
            let (s, warn) = Settings::parse(&std::fs::read_to_string(f).with_context(|| f.clone())?);
            ensure!(warn.is_empty(), "{f}: {}", warn.join("; "));
            s
        }
    };
    ensure!(settings.bypass != Some(true), "bypass is vcamctl's: the input half of a side-by-side is the bypass");
    let mut dn = match settings.dn_device() {
        None => None,
        Some(d) => {
            let mut l = clearvideo::denoise::LowBand::open_default(d, settings.dn_causal == Some(true))?;
            l.sigma = settings.dn_sigma.unwrap_or(6.0);
            l.reset = settings.dn_reset.unwrap_or(3.0);
            l.auto = settings.dn_auto.unwrap_or(0.0);
            l.face_w = settings.dn_face.unwrap_or(1.0);
            eprintln!("render: denoiser on {d}, sigma {}, reset {}, causal {} (the output lags the input by {} frames)", l.sigma, l.reset, l.causal, if l.causal { 1 } else { 3 });
            Some(l)
        }
    };
    let (p, d) = settings.apply(&mut pipe);
    pipe.settle();
    let tonemap = value("--tonemap")?.map(|v| v as f32).or(settings.tonemap).unwrap_or(0.5);
    ensure!((0.0..=1.0).contains(&tonemap), "--tonemap takes 0..1");
    // default look D (tonemap 0.5, midtones kept); tone_mid = false or --tonemap without --tone-mid turns mid off
    let mid = flag("--tone-mid") || (value("--tonemap")?.is_none() && settings.tone_mid != Some(false));
    pipe.set_tonemap(tonemap, mid);
    let floor = value("--anchor-floor")?.or(settings.anchor_floor);
    ensure!(floor.is_none_or(|f| f > 0.0 && f <= 1.0), "--anchor-floor takes (0, 1]");
    pipe.set_anchor(Some(flag("--anchor-unclipped") || settings.anchor_unclipped == Some(true)), floor);
    eprintln!(
        "render: tonemap {tonemap}{}, sharpen {} net {} face_gain {} saturation {} mctf {} motion {}",
        if mid { " mid" } else { "" },
        p.sharpen_amount,
        p.net.strength,
        p.face_max_gain,
        p.saturation,
        d.a_max,
        settings.motion != Some(false)
    );

    let mut nv12_in = Nv12In::new(&gpu, WIDTH, HEIGHT, fmt)?;
    let mut nv12_out = Nv12Out::new(&gpu, WIDTH, HEIGHT, Nv12Format::BT709_FULL)?;
    let bytes = (WIDTH * HEIGHT * 3 / 2) as usize;
    let mut src = BufReader::new(File::open(&input).with_context(|| format!("opening {}", input.display()))?);
    let start = value("--start")?.unwrap_or(0.0) as u64;
    src.seek(SeekFrom::Start(start * bytes as u64))?;
    let frames = value("--frames")?.map_or(usize::MAX, |n| n as usize);
    let mp4 = output.as_ref().is_some_and(|o| o.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")));
    let wide = mp4 || flag("--side-by-side");
    let ow = if wide { 2 * WIDTH } else { WIDTH };
    let mut ffmpeg = None;
    let sink: Box<dyn Write> = if mp4 {
        let mut c = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", &format!("{ow}x{HEIGHT}")])
            .args(["-r", "30", "-color_range", "pc", "-colorspace", "bt709", "-i", "-", "-c:v", "libx264", "-crf", "16"])
            .args(["-pix_fmt", "yuv420p", "-vf", "scale=out_range=tv:out_color_matrix=bt709", "-color_range", "tv"])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"])
            .arg(output.as_ref().unwrap())
            .stdin(std::process::Stdio::piped())
            .spawn()
            .context("starting ffmpeg (needed for .mp4 output)")?;
        let stdin = c.stdin.take().unwrap();
        ffmpeg = Some(c);
        Box::new(stdin)
    } else if let Some(o) = &output {
        Box::new(File::create(o)?)
    } else {
        Box::new(std::io::sink())
    };
    let mut out = BufWriter::with_capacity(1 << 22, sink);
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut left = vec![0u8; bytes];
    let mut row = vec![0u8; 2 * w];
    let mut frame = vec![0u8; bytes];
    let t = std::time::Instant::now();
    let mut i = 0usize;
    // [face or box, frame][input, output]: (grain, blotch) per frame pair; the previous luma, input and output
    let mut noise: [[Vec<(f64, f64, f64)>; 2]; 2] = Default::default();
    let mut prev: [Option<Vec<u8>>; 2] = [None, None];
    // the whole frame's share of luma at 254 or more (clipped), input and output, summed over the frames
    let mut clipped = [0f64; 2];
    // [face or box, frame][input, output]: summed CIELAB L*, a*, b*, C* means, and frames counted
    let mut colour = [[[0f64; 4]; 2]; 2];
    let mut colour_n = [0usize; 2];
    // [face or box, frame]: summed (mean CIEDE2000, mean squared luma error) of the output against the input
    let mut dist = [(0f64, 0f64); 2];
    // The swirl measure's box (--box, else the first face box, then held still) and its 32x32 block means per frame,
    // input and output.
    let mut still: Option<[usize; 4]> = fixed_box;
    let mut series: [Vec<Vec<f64>>; 2] = Default::default();
    // settings `ae = engine`: what AE1 would ask for on this take (the exposure is the recording's, fixed)
    let mut ae = settings.ae().map(|p| clearvideo::ae::Ae::new(p.max, p).0);
    while i < frames {
        match src.read_exact(&mut frame) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            r => r.with_context(|| format!("reading frame {i}"))?,
        }
        // dn hands back an older frame (so in and out pair up) and its correction, which the input pass adds
        let delta = match &mut dn {
            Some(l) => {
                if let Some(r) = l.report() {
                    eprintln!("render: {r}");
                }
                l.face = pipe.scalars().and_then(|s| s.face);
                l.face_gain = if settings.dn_gain == Some(true) { pipe.scalars().map_or(1.0, |s| s.face_lift()) } else { 1.0 };
                l.process(&mut frame, fmt, i as i64)?.1.map(|(d, dw, dh)| (d.to_vec(), dw, dh))
            }
            None => None,
        };
        if let Some(a) = &mut ae {
            let fm = pipe.scalars().and_then(|s| s.face).map(|[x, y, w, h]| {
                let (w0, x0, y0) = (WIDTH as usize, x as usize, y as usize);
                let rows = (y0..(y0 + h as usize).min(HEIGHT as usize)).step_by(4);
                let px: Vec<f32> = rows.flat_map(|r| frame[r * w0 + x0..r * w0 + (x0 + w as usize).min(w0)].iter().step_by(4).map(|&v| v as f32)).collect();
                px.iter().sum::<f32>() / px.len().max(1) as f32
            });
            a.frame(&clearvideo::ae::luma_hist(&frame[..(WIDTH * HEIGHT) as usize], WIDTH as usize), fmt.full_range, fm);
            if i % 60 == 59 {
                eprintln!("render: ae at frame {i}: at white {:.2}%, wanted {:+.2} stops", a.clipped, a.want);
            }
        }
        nv12_in.set_delta(&gpu, None)?;
        let img = nv12_in.convert(&gpu, &frame)?;
        // the input through the same NV12 output pass, so both halves (and the noise numbers) share range and matrix
        left.copy_from_slice(nv12_out.convert(&gpu, img)?);
        nv12_in.set_delta(&gpu, delta.as_ref().map(|(d, dw, dh)| (&d[..], *dw, *dh)))?;
        let img = nv12_in.convert(&gpu, &frame)?;
        let done = pipe.process_image(&gpu, img, frame_ns(i as u64))?;
        let right = nv12_out.convert(&gpu, done)?;
        // live serve rides out an NPU loss on the last tables; a render's numbers would be void
        ensure!(!pipe.npu_down(), "frame {i}: the NPU failed (see above); the render is void");
        let face = pipe.scalars().and_then(|s| s.face).map(|[x, y, w, h]| [x as usize, y as usize, w as usize, h as usize]);
        let boxes = [fixed_box.or(face), Some([0, 0, w, h])];
        if let Some(b) = still.or(face) {
            still = Some(b);
            series[0].push(block_means(&left[..w * h], w, b));
            series[1].push(block_means(&right[..w * h], w, b));
        }
        for (j, b) in boxes.iter().enumerate() {
            if let Some(b) = b {
                for (k, f) in [&left[..], &right[..]].into_iter().enumerate() {
                    let m = lab_means(f, w, h, *b);
                    (0..4).for_each(|c| colour[j][k][c] += m[c]);
                }
                colour_n[j] += 1;
                let d = distance(&left, right, w, h, *b);
                dist[j] = (dist[j].0 + d.0, dist[j].1 + d.1);
            }
        }
        for (k, plane) in [&left[..w * h], &right[..w * h]].into_iter().enumerate() {
            clipped[k] += plane.iter().filter(|&&v| v >= 254).count() as f64 / plane.len() as f64;
            for (j, b) in boxes.iter().enumerate() {
                if let (Some(b), Some(p)) = (b, &prev[k]) {
                    noise[j][k].push(temporal_noise(p, plane, w, *b));
                }
            }
            let p = prev[k].get_or_insert_with(Vec::new);
            p.clear();
            p.extend_from_slice(plane);
        }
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
    if let Some(b) = still {
        let r: Vec<String> = [1, 5, 15]
            .iter()
            .map(|&l| format!("lag {l} in {:.2} out {:.2}", autocorr(&series[0], l), autocorr(&series[1], l)))
            .collect();
        println!("swirl {b:?}: block-mean residual autocorrelation, {}", r.join(", "));
    }
    if let Some(l) = &dn {
        println!("dn: history restarted {} times (light or scene changes over {} codes)", l.resets, l.reset);
    }
    for (j, name) in [if fixed_box.is_some() { "box" } else { "face" }, "frame"].into_iter().enumerate() {
        type N = (f64, f64, f64);
        let mean = |v: &[N], f: fn(&N) -> f64| v.iter().map(f).sum::<f64>() / v.len().max(1) as f64;
        let [a, b] = &noise[j];
        println!(
            "noise {name}: grain in {:.2} out {:.2}, blotch in {:.2} out {:.2}, mean luma in {:.1} out {:.1} ({} pairs)",
            mean(a, |x| x.0),
            mean(b, |x| x.0),
            mean(a, |x| x.1),
            mean(b, |x| x.1),
            mean(a, |x| x.2),
            mean(b, |x| x.2),
            b.len()
        );
    }
    for (j, name) in [if fixed_box.is_some() { "box" } else { "face" }, "frame"].into_iter().enumerate() {
        let m = |k: usize, c: usize| colour[j][k][c] / colour_n[j].max(1) as f64;
        println!(
            "colour {name}: L* in {:.1} out {:.1}, a* in {:.2} out {:.2}, b* in {:.2} out {:.2}, C* in {:.2} out {:.2}, C*/L* in {:.3} out {:.3} ({} frames)",
            m(0, 0), m(1, 0), m(0, 1), m(1, 1), m(0, 2), m(1, 2), m(0, 3), m(1, 3), m(0, 3) / m(0, 0).max(1e-6), m(1, 3) / m(1, 0).max(1e-6), colour_n[j]
        );
        let n = colour_n[j].max(1) as f64;
        println!(
            "distance {name}, output from input: CIEDE2000 mean {:.2}, luma PSNR {:.2} dB",
            dist[j].0 / n,
            10.0 * (255f64.powi(2) / (dist[j].1 / n).max(1e-12)).log10()
        );
    }
    println!("clipped (luma >= 254, whole frame): in {:.2}% out {:.2}%", 100.0 * clipped[0] / i.max(1) as f64, 100.0 * clipped[1] / i.max(1) as f64);
    Ok(())
}

/// Over box [x, y, w, h] of two luma planes (row pitch `pitch`): the SD of their difference, the SD of its 32x32
/// block means (whole blocks only; the box's own when it is smaller), and the mean of `b`.
fn temporal_noise(a: &[u8], b: &[u8], pitch: usize, [x, y, w, h]: [usize; 4]) -> (f64, f64, f64) {
    let (bw, bh) = ((w / 32).max(1), (h / 32).max(1));
    let (sx, sy) = (w.min(32), h.min(32));
    let (mut s, mut s2, mut sum, mut blocks) = (0.0, 0.0, 0.0, vec![0.0; bw * bh]);
    for r in 0..h {
        for c in 0..w {
            let d = b[(y + r) * pitch + x + c] as f64 - a[(y + r) * pitch + x + c] as f64;
            s += d;
            s2 += d * d;
            sum += b[(y + r) * pitch + x + c] as f64;
            if r / sy < bh && c / sx < bw {
                blocks[r / sy * bw + c / sx] += d / (sx * sy) as f64;
            }
        }
    }
    let sd = |s: f64, s2: f64, n: f64| (s2 / n - (s / n).powi(2)).max(0.0).sqrt();
    let (bs, bs2) = blocks.iter().fold((0.0, 0.0), |(s, s2), v| (s + v, s2 + v * v));
    (sd(s, s2, (w * h) as f64), sd(bs, bs2, blocks.len() as f64), sum / (w * h) as f64)
}

/// The 32x32 block means of box [x, y, w, h] of a luma plane (whole blocks only; at least one).
/// CIELAB (D65) of pixel (`xx`, `yy`) of a BT.709 full-range NV12 frame `w0` pixels wide and `h0` high.
fn lab_px(f: &[u8], w0: usize, h0: usize, xx: usize, yy: usize) -> [f64; 3] {
    let lin = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let ft = |t: f64| if t > 216.0 / 24389.0 { t.cbrt() } else { (24389.0 / 27.0 * t + 16.0) / 116.0 };
    let luma = f[yy * w0 + xx] as f64 / 255.0;
    let c = w0 * h0 + (yy / 2) * w0 + (xx / 2) * 2;
    let (cb, cr) = ((f[c] as f64 - 128.0) / 255.0, (f[c + 1] as f64 - 128.0) / 255.0);
    let r = lin((luma + 1.5748 * cr).clamp(0.0, 1.0));
    let g = lin((luma - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0));
    let b = lin((luma + 1.8556 * cb).clamp(0.0, 1.0));
    let (fx, fy, fz) = (
        ft((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047),
        ft(0.2126 * r + 0.7152 * g + 0.0722 * b),
        ft((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883),
    );
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// The box's pixels at stride 4 (x, y).
fn samples([x, y, w, h]: [usize; 4], w0: usize, h0: usize) -> impl Iterator<Item = (usize, usize)> {
    (y..(y + h).min(h0)).step_by(4).flat_map(move |yy| (x..(x + w).min(w0)).step_by(4).map(move |xx| (xx, yy)))
}

/// Over box [x, y, w, h] of a BT.709 full-range NV12 frame (`w0` x `h0`), every 4th pixel: the means of CIELAB L*, a*,
/// b* (D65) and of the chroma C*.
fn lab_means(f: &[u8], w0: usize, h0: usize, b: [usize; 4]) -> [f64; 4] {
    let (mut acc, mut n) = ([0f64; 4], 0usize);
    for (xx, yy) in samples(b, w0, h0) {
        let [l, a, bb] = lab_px(f, w0, h0, xx, yy);
        acc[0] += l;
        acc[1] += a;
        acc[2] += bb;
        acc[3] += a.hypot(bb);
        n += 1;
    }
    acc.map(|v| v / n.max(1) as f64)
}

/// Over the box, every 4th pixel, of two NV12 frames: (the mean CIEDE2000 between them, the mean squared luma
/// difference in code values).
fn distance(p: &[u8], q: &[u8], w0: usize, h0: usize, b: [usize; 4]) -> (f64, f64) {
    let (mut de, mut se, mut n) = (0f64, 0f64, 0usize);
    for (xx, yy) in samples(b, w0, h0) {
        de += de2000(lab_px(p, w0, h0, xx, yy), lab_px(q, w0, h0, xx, yy));
        se += (p[yy * w0 + xx] as f64 - q[yy * w0 + xx] as f64).powi(2);
        n += 1;
    }
    (de / n.max(1) as f64, se / n.max(1) as f64)
}

/// CIEDE2000 (Sharma, Wu and Dalal 2005), kL = kC = kH = 1.
fn de2000([l1, a1, b1]: [f64; 3], [l2, a2, b2]: [f64; 3]) -> f64 {
    use std::f64::consts::PI;
    let deg = |r: f64| r * 180.0 / PI;
    let rad = |d: f64| d * PI / 180.0;
    let cbar = (a1.hypot(b1) + a2.hypot(b2)) / 2.0;
    let g = 0.5 * (1.0 - (cbar.powi(7) / (cbar.powi(7) + 25f64.powi(7))).sqrt());
    let (a1p, a2p) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (c1p, c2p) = (a1p.hypot(b1), a2p.hypot(b2));
    let hp = |b: f64, a: f64| if b == 0.0 && a == 0.0 { 0.0 } else { deg(b.atan2(a)).rem_euclid(360.0) };
    let (h1p, h2p) = (hp(b1, a1p), hp(b2, a2p));
    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        h2p - h1p - 360.0
    } else {
        h2p - h1p + 360.0
    };
    let dhh = 2.0 * (c1p * c2p).sqrt() * rad(dhp / 2.0).sin();
    let lbp = (l1 + l2) / 2.0;
    let cbp = (c1p + c2p) / 2.0;
    let hbp = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * rad(hbp - 30.0).cos() + 0.24 * rad(2.0 * hbp).cos() + 0.32 * rad(3.0 * hbp + 6.0).cos()
        - 0.20 * rad(4.0 * hbp - 63.0).cos();
    let dth = 30.0 * (-((hbp - 275.0) / 25.0).powi(2)).exp();
    let rc = 2.0 * (cbp.powi(7) / (cbp.powi(7) + 25f64.powi(7))).sqrt();
    let sl = 1.0 + 0.015 * (lbp - 50.0).powi(2) / (20.0 + (lbp - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cbp;
    let sh = 1.0 + 0.015 * cbp * t;
    let rt = -rad(2.0 * dth).sin() * rc;
    ((dlp / sl).powi(2) + (dcp / sc).powi(2) + (dhh / sh).powi(2) + rt * (dcp / sc) * (dhh / sh)).sqrt()
}

#[test]
fn de2000_matches_sharma_pairs() {
    // Sharma, Wu and Dalal's test data, pairs 1, 7 and 17
    for (p, q, want) in [
        ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
        ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
        ([50.0, 2.5, 0.0], [56.0, -27.0, -3.0], 31.9030),
    ] {
        let d = de2000(p, q);
        assert!((d - want).abs() < 1e-3, "{p:?} {q:?}: {d}");
    }
}

#[test]
fn lab_means_reads_grey_and_warm() {
    let (w, h) = (16, 8);
    let mut f = vec![128u8; w * h * 3 / 2];
    let g = lab_means(&f, w, h, [0, 0, w, h]);
    assert!((g[0] - 53.6).abs() < 0.5 && g[1].abs() < 0.2 && g[2].abs() < 0.2, "{g:?}");
    // Cb below and Cr above neutral: warm (b* and a* up)
    f[w * h..].chunks_mut(2).for_each(|c| (c[0], c[1]) = (110, 140));
    let warm = lab_means(&f, w, h, [0, 0, w, h]);
    assert!(warm[2] > 10.0 && warm[1] > 0.0 && warm[3] > 10.0, "{warm:?}");
}

fn block_means(p: &[u8], pitch: usize, [x, y, w, h]: [usize; 4]) -> Vec<f64> {
    let (bw, bh) = ((w / 32).max(1), (h / 32).max(1));
    let (sx, sy) = (w.min(32), h.min(32));
    let mut m = vec![0.0; bw * bh];
    for r in 0..bh * sy {
        for c in 0..bw * sx {
            m[r / sy * bw + c / sx] += p[(y + r) * pitch + x + c] as f64 / (sx * sy) as f64;
        }
    }
    m
}

/// The lag-`lag` autocorrelation over time of the block means' residuals (each block less its mean over the run),
/// pooled over the blocks: 0 for independent frames, near 1 for slowly drifting blotches. NaN when too short.
fn autocorr(series: &[Vec<f64>], lag: usize) -> f64 {
    if series.len() <= lag + 1 {
        return f64::NAN;
    }
    let n = series.len() as f64;
    let mean: Vec<f64> = (0..series[0].len()).map(|b| series.iter().map(|f| f[b]).sum::<f64>() / n).collect();
    let r = |t: usize, b: usize| series[t][b] - mean[b];
    let (mut num, mut den) = (0.0, 0.0);
    for b in 0..mean.len() {
        for t in 0..series.len() {
            den += r(t, b) * r(t, b);
            if t + lag < series.len() {
                num += r(t, b) * r(t + lag, b);
            }
        }
    }
    num / den.max(1e-12)
}

#[test]
fn autocorr_tells_drift_from_flicker() {
    // alternating +-1 per frame: lag 1 is strongly negative; a slow sine: lag 1 near 1
    let flicker: Vec<Vec<f64>> = (0..100).map(|t| vec![if t % 2 == 0 { 1.0 } else { -1.0 }]).collect();
    assert!(autocorr(&flicker, 1) < -0.9);
    let drift: Vec<Vec<f64>> = (0..300).map(|t| vec![(t as f64 / 30.0).sin()]).collect();
    assert!(autocorr(&drift, 1) > 0.95 && autocorr(&drift, 15) > 0.5);
    let img: Vec<u8> = (0..64 * 64).map(|i| (i % 64 / 32 * 100) as u8).collect();
    assert_eq!(block_means(&img, 64, [0, 0, 64, 64]), vec![0.0, 100.0, 0.0, 100.0]);
}

#[test]
fn temporal_noise_splits_grain_and_blotch() {
    let (w, h) = (128, 64);
    let a = vec![100u8; w * h];
    // a flat +4 shift: no spread at all
    assert_eq!(temporal_noise(&a, &vec![104u8; w * h], w, [0, 0, w, h]), (0.0, 0.0, 104.0));
    // checkerboard +-4: grain 4, the block means cancel
    let b: Vec<u8> = (0..w * h).map(|i| if (i % w + i / w) % 2 == 0 { 104 } else { 96 }).collect();
    let (g, l, _) = temporal_noise(&a, &b, w, [0, 0, w, h]);
    assert!((g - 4.0).abs() < 1e-9 && l < 1e-9, "{g} {l}");
    // the left half +8: half the blocks move, grain and blotch both 4
    let c: Vec<u8> = (0..w * h).map(|i| if i % w < 64 { 108 } else { 100 }).collect();
    let (g, l, _) = temporal_noise(&a, &c, w, [0, 0, w, h]);
    assert!((g - 4.0).abs() < 1e-9 && (l - 4.0).abs() < 1e-9, "{g} {l}");
}
