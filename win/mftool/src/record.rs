//! `mftool record <frames> <out-name> [--device N] [--subtype NV12]`: the round 1 recorder (plan rev 11 addendum).
//! Reads the native 1920x1080 30 fps type through Media Foundation (no conversion) and writes, in
//! %USERPROFILE%\Projects\deSpudder\recordings (or DESPUDDER_DATA\recordings):
//!   <out-name>.nv12   the frames back to back, each width*height*3/2 bytes (Y plane, then interleaved UV)
//!   <out-name>.json   width, height, subtype, frame_bytes, frames, nominal range and YUV matrix as MF reports them,
//!                     and per frame the QPC arrival time (ns since the first frame) and the MF sample time (ns)
//! Camera properties are not touched. A frame whose buffer is not exactly frame_bytes long stops the take with an error.

use crate::win::{activates, describe, string};
use std::io::Write;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::core::Result;

fn data_dir() -> std::path::PathBuf {
    std::env::var_os("DESPUDDER_DATA").map(Into::into).unwrap_or_else(|| {
        std::path::PathBuf::from(std::env::var_os("USERPROFILE").unwrap_or_default()).join("Projects").join("deSpudder")
    })
}

pub unsafe fn record(args: &[String]) -> Result<()> {
    let usage = || -> ! {
        eprintln!("usage: mftool record <frames> <out-name> [--device N] [--subtype NV12]");
        std::process::exit(2);
    };
    let (Some(n_frames), Some(name)) = (args.first().and_then(|s| s.parse::<usize>().ok()), args.get(1)) else { usage() };
    if name.contains(['/', '\\', ':']) {
        eprintln!("out-name is a file name only; takes always go in the private recordings folder");
        std::process::exit(2);
    }
    let (mut dev_n, mut want) = (0usize, "NV12".to_string());
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => dev_n = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--subtype" => want = args.get(i + 1).cloned().unwrap_or_else(|| usage()),
            _ => usage(),
        }
        i += 2;
    }
    let dir = data_dir().join("recordings");
    // Takes may show a face: refuse a data folder that sits inside a git work tree.
    let abs = std::path::absolute(&dir).unwrap_or(dir.clone());
    if abs.ancestors().any(|d| d.join(".git").exists()) {
        eprintln!("{} is inside a git work tree: move the data folder (DESPUDDER_DATA) out of the repo", abs.display());
        std::process::exit(2);
    }
    std::fs::create_dir_all(&dir).map_err(|e| windows::core::Error::new(windows::core::HRESULT(-1), e.to_string()))?;
    let io = |e: std::io::Error| windows::core::Error::new(windows::core::HRESULT(-1), e.to_string());
    unsafe {
        let mut attrs = None;
        MFCreateAttributes(&mut attrs, 1)?;
        let attrs = attrs.unwrap();
        attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
        let mut p = std::ptr::null_mut();
        let mut n = 0u32;
        MFEnumDeviceSources(&attrs, &mut p, &mut n)?;
        let devs = activates(p, n);
        let Some(dev) = devs.get(dev_n) else {
            eprintln!("no capture device {dev_n} ({} found)", devs.len());
            std::process::exit(1);
        };
        println!("device {dev_n}: {}", string(dev, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME));
        let src: IMFMediaSource = dev.ActivateObject()?;
        let reader = MFCreateSourceReaderFromMediaSource(&src, None)?;
        let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
        let mut k = 0;
        let native = loop {
            let Ok(t) = reader.GetNativeMediaType(stream, k) else {
                eprintln!("no native {want} 1920x1080 @ 30 fps type on device {dev_n}");
                std::process::exit(1);
            };
            let (sub, w, h, fps) = describe(&t);
            if sub == want && w == 1920 && h == 1080 && (fps - 30.0).abs() < 0.5 {
                break t;
            }
            k += 1;
        };
        reader.SetCurrentMediaType(stream, None, &native)?;
        let range = native.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE).map(|v| v as i64).unwrap_or(-1);
        let matrix = native.GetUINT32(&MF_MT_YUV_MATRIX).map(|v| v as i64).unwrap_or(-1);
        let stride = native.GetUINT32(&MF_MT_DEFAULT_STRIDE).map(|v| v as i32 as i64).unwrap_or(0);
        // MFVideoChromaSubsampling flags (-1: not reported); bench's conversion assumes centred chroma
        let siting = native.GetUINT32(&MF_MT_VIDEO_CHROMA_SITING).map(|v| v as i64).unwrap_or(-1);
        let frame_bytes = 1920 * 1080 * 3 / 2;
        println!("media type: native {k}, {want} 1920x1080 @ 30 fps; nominal range {range}, YUV matrix {matrix}, stride {stride}, chroma siting {siting}");

        let raw_path = dir.join(format!("{name}.nv12"));
        let mut out = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&raw_path).map_err(io)?);
        let mut freq = 0;
        QueryPerformanceFrequency(&mut freq)?;
        let (mut qpc, mut mf_ts) = (Vec::with_capacity(n_frames), Vec::with_capacity(n_frames));
        let mut ticks = 0usize;
        let mut t_start = 0;
        QueryPerformanceCounter(&mut t_start)?;
        let cap = (n_frames as i64 / 30 * 3 + 10) * freq; // 3x the take's length: the stream has stalled
        let mut failure = None;
        // Every error inside the loop becomes a failure, so the partial raw file is always deleted below.
        let mut grab = || -> Result<()> {
        while qpc.len() < n_frames {
            let (mut flags, mut ts) = (0u32, 0i64);
            let mut sample = None;
            if let Err(e) = reader.ReadSample(stream, 0, None, Some(&mut flags), Some(&mut ts), Some(&mut sample)) {
                failure = Some(format!("ReadSample failed: {e}"));
                break;
            }
            let mut now = 0;
            QueryPerformanceCounter(&mut now)?;
            if flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 | MF_SOURCE_READERF_ERROR.0 as u32) != 0 {
                failure = Some(format!("stream ended (flags {flags:#x}): camera taken by another app or shutter closed?"));
                break;
            }
            if now - t_start > cap {
                failure = Some("no frames for 3x the take's length".to_string());
                break;
            }
            let Some(sample) = sample else {
                ticks += 1;
                continue;
            };
            let buf = sample.ConvertToContiguousBuffer()?;
            let (mut ptr, mut len) = (std::ptr::null_mut(), 0u32);
            buf.Lock(&mut ptr, None, Some(&mut len))?;
            let ok = len as usize == frame_bytes;
            let wrote = if ok { out.write_all(std::slice::from_raw_parts(ptr, frame_bytes)).map_err(io) } else { Ok(()) };
            buf.Unlock()?;
            wrote?;
            if !ok {
                failure = Some(format!("frame {} has {len} bytes, expected {frame_bytes} (padded stride?)", qpc.len()));
                break;
            }
            qpc.push(now);
            mf_ts.push(ts * 100);
        }
        out.flush().map_err(io)
        };
        let grabbed = grab();
        drop(grab);
        if let Err(e) = grabbed {
            failure.get_or_insert(e.to_string());
        }
        drop(out);
        let _ = src.Shutdown();
        let _ = dev.ShutdownObject();
        if let Some(why) = failure {
            // A take without its .json must not linger (it may show a face): delete the partial raw file.
            let _ = std::fs::remove_file(&raw_path);
            eprintln!("take failed after {} frames: {why}; partial {} deleted", qpc.len(), raw_path.display());
            std::process::exit(1);
        }
        let t0 = qpc.first().copied().unwrap_or(0);
        let ns = |q: i64| ((q - t0) as i128 * 1_000_000_000 / freq as i128) as i64;
        let mut js = format!(
            "{{\"width\": 1920, \"height\": 1080, \"subtype\": \"{want}\", \"frame_bytes\": {frame_bytes}, \"frames\": {}, \
             \"null_samples\": {ticks}, \"nominal_range\": {range}, \"yuv_matrix\": {matrix}, \"chroma_siting\": {siting}, \"default_stride\": {stride}, \"qpc_ns\": [",
            qpc.len()
        );
        js.push_str(&qpc.iter().map(|&q| ns(q).to_string()).collect::<Vec<_>>().join(","));
        js.push_str("], \"mf_ts_ns\": [");
        js.push_str(&mf_ts.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
        js.push_str("]}\n");
        std::fs::write(dir.join(format!("{name}.json")), js).map_err(io)?;
        println!("wrote {} frames to {} (+ .json)", qpc.len(), raw_path.display());
        if qpc.len() < n_frames {
            std::process::exit(1);
        }
        Ok(())
    }
}
