//! Media Foundation probes for round 1 (Step 0 of R1-PLAN.md).
//!   mftool types      every video capture device and its native media types; ends with the MJPG 1080p30 verdict
//!   mftool record     raw native NV12 1080p30 frames + QPC arrival times into the private recordings folder
//!   mftool decoders   every MJPEG video decoder MFT, its registered output subtypes and those it offers for
//!                     MJPG 1920x1080 input
//!   mftool camprops save|restore <file> [--device N]
//!                     camera properties (exposure priority, IAMCameraControl, IAMVideoProcAmp) to/from a text file
//!   mftool controls [--device N]
//!                     read-only: the exposure-related controls the camera offers (IAMCameraControl and IAMVideoProcAmp
//!                     ranges, exposure priority, and the extended controls' capability and current flags); sets nothing
//!   mftool xu [--device N]
//!                     read-only: the camera's vendor extension units (UVC XU topology nodes, DirectShow): each node,
//!                     the property sets it answers and, per control 1..31, its length and current bytes (GET only)
//!   mftool intervals <seconds> <out.csv> [--device N] [--exposure-priority off|default] [--sharpness0] [--subtype NV12|MJPG] (default NV12) [--route mf|dshow]
//!                     frame arrival intervals of native 1080p30 (H4); camera controls restored on exit.
//!                     --route dshow measures YUY2 1080p30 through a DirectShow graph (not gated)
//! Plain text on stdout, one fact per line, so the Device testing lead can paste it into the test request.

/// H4 numbers from inter-arrival intervals (ns): median ms, max ms, count over 50 ms, gate verdict.
#[derive(Debug, PartialEq)]
pub struct Stats {
    pub median_ms: f64,
    pub max_ms: f64,
    pub over_50: usize,
    pub pass: bool,
}

pub fn interval_stats(intervals_ns: &[i64]) -> Option<Stats> {
    if intervals_ns.is_empty() {
        return None;
    }
    let mut v = intervals_ns.to_vec();
    v.sort_unstable();
    let n = v.len();
    let med = if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] + v[n / 2]) as f64 / 2.0 };
    let (median_ms, max_ms) = (med / 1e6, v[n - 1] as f64 / 1e6);
    let over_50 = v.iter().filter(|&&x| x > 50_000_000).count();
    Some(Stats { median_ms, max_ms, over_50, pass: (median_ms - 33.3).abs() <= 1.0 && max_ms < 50.0 })
}

#[cfg(test)]
mod tests {
    use super::interval_stats;

    #[test]
    fn stats_and_verdict() {
        let ok = [33_000_000, 33_400_000, 34_000_000, 33_300_000];
        let s = interval_stats(&ok).unwrap();
        assert_eq!((s.median_ms, s.max_ms, s.over_50, s.pass), (33.35, 34.0, 0, true));
        let bad = [33_300_000, 33_300_000, 66_000_000];
        let s = interval_stats(&bad).unwrap();
        assert_eq!((s.over_50, s.pass), (1, false));
        assert!(!interval_stats(&[40_000_000; 3]).unwrap().pass); // median too far from 33.3
        assert_eq!(interval_stats(&[]), None);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("mftool runs on Windows only");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    eprintln!("mftool built from {}", option_env!("GITHUB_SHA").unwrap_or("a local build"));
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let r = unsafe { win::run(&cmd, &std::env::args().skip(2).collect::<Vec<_>>()) };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod record;

#[cfg(windows)]
#[allow(non_snake_case)] // the Sample Grabber interfaces keep their SDK method names
mod win {
    use windows::Win32::Media::MediaFoundation::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows::Win32::Media::DirectShow::*;
    use windows::Win32::Media::KernelStreaming::*;
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree};
    use windows::Win32::System::Console::SetConsoleCtrlHandler;
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    use windows::core::{BOOL, GUID, HRESULT, IUnknown, Interface, PWSTR, Result, implement, interface};
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    pub unsafe fn run(cmd: &str, args: &[String]) -> Result<()> {
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
            MFStartup(MF_VERSION, MFSTARTUP_FULL)?;
            match cmd {
                "types" => types()?,
                "decoders" => decoders()?,
                "intervals" => intervals(args)?,
                "camprops" => camprops(args)?,
                "controls" => controls(args)?,
                "xu" => xu(args)?,
                "record" => crate::record::record(args)?,
                _ => {
                    eprintln!("usage: mftool types | decoders | controls [--device N] | xu [--device N] | camprops save|restore <file> [--device N] | record <frames> <out-name> | intervals <seconds> <out.csv> [--device N] [--exposure-priority off|default] [--sharpness0] [--subtype NV12|MJPG] (default NV12) [--route mf|dshow]");
                    std::process::exit(2);
                }
            }
            MFShutdown()?;
            if RESTORE_BAD.load(Ordering::SeqCst) {
                eprintln!("a camera property did not restore: run `mftool camprops restore <saved file>`");
                std::process::exit(1);
            }
            Ok(())
        }
    }

    /// FourCC subtypes (MJPG, YUY2, NV12) print as text; anything else as its GUID.
    pub fn fourcc(g: &GUID) -> String {
        let b = g.data1.to_le_bytes();
        let is_fourcc = g.data2 == 0 && g.data3 == 0x0010 && b.iter().all(|c| c.is_ascii_graphic() || *c == b' ');
        if is_fourcc { String::from_utf8_lossy(&b).trim_end().to_string() } else { format!("{g:?}") }
    }

    pub(crate) unsafe fn string(a: &IMFAttributes, key: &GUID) -> String {
        unsafe {
            let mut p = PWSTR::null();
            let mut n = 0u32;
            if a.GetAllocatedString(key, &mut p, &mut n).is_err() {
                return "?".into();
            }
            let s = p.to_string().unwrap_or_default();
            CoTaskMemFree(Some(p.0 as _));
            s
        }
    }

    /// Splits a packed UINT64 attribute (frame size, frame rate) into its high and low halves.
    pub(crate) unsafe fn pair(a: &IMFAttributes, key: &GUID) -> (u32, u32) {
        let v = unsafe { a.GetUINT64(key) }.unwrap_or(0);
        ((v >> 32) as u32, v as u32)
    }

    /// One line per media type: subtype, size, frame rate (and the min/max range when the driver gives one).
    pub(crate) unsafe fn describe(t: &IMFMediaType) -> (String, u32, u32, f64) {
        unsafe {
            let sub = t.GetGUID(&MF_MT_SUBTYPE).map(|g| fourcc(&g)).unwrap_or("?".into());
            let (w, h) = pair(t, &MF_MT_FRAME_SIZE);
            let (n, d) = pair(t, &MF_MT_FRAME_RATE);
            let fps = if d == 0 { 0.0 } else { n as f64 / d as f64 };
            (sub, w, h, fps)
        }
    }

    pub(crate) unsafe fn activates(p: *mut Option<IMFActivate>, n: u32) -> Vec<IMFActivate> {
        unsafe {
            let v = (0..n as usize).filter_map(|i| (*p.add(i)).take()).collect();
            CoTaskMemFree(Some(p as _));
            v
        }
    }

    unsafe fn types() -> Result<()> {
        unsafe {
            let mut attrs = None;
            MFCreateAttributes(&mut attrs, 1)?;
            let attrs = attrs.unwrap();
            attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
            let mut p = std::ptr::null_mut();
            let mut n = 0u32;
            MFEnumDeviceSources(&attrs, &mut p, &mut n)?;
            let devs = activates(p, n);
            println!("capture devices: {}", devs.len());
            let mut mjpg_1080p30 = false;
            for (i, dev) in devs.iter().enumerate() {
                println!("device {i}: {}", string(dev, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME));
                println!("  link: {}", string(dev, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK));
                let src: IMFMediaSource = match dev.ActivateObject() {
                    Ok(s) => s,
                    Err(e) => {
                        println!("  activate failed: {e} (camera in use by another app?)");
                        continue;
                    }
                };
                let reader = MFCreateSourceReaderFromMediaSource(&src, None)?;
                let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
                let mut k = 0;
                // Native types only: what the camera itself sends, before any MF conversion.
                while let Ok(t) = reader.GetNativeMediaType(stream, k) {
                    let (sub, w, h, fps) = describe(&t);
                    let (maxn, maxd) = pair(&t, &MF_MT_FRAME_RATE_RANGE_MAX);
                    let (minn, mind) = pair(&t, &MF_MT_FRAME_RATE_RANGE_MIN);
                    let range = if maxd != 0 && mind != 0 {
                        format!("  (range {:.2}-{:.2})", minn as f64 / mind as f64, maxn as f64 / maxd as f64)
                    } else {
                        String::new()
                    };
                    println!("  native {k}: {sub} {w}x{h} @ {fps:.3} fps{range}");
                    mjpg_1080p30 |= sub == "MJPG" && w == 1920 && h == 1080 && (fps - 30.0).abs() < 0.5;
                    k += 1;
                }
                let _ = src.Shutdown();
                dev.ShutdownObject()?;
            }
            println!("MJPG 1920x1080 @ 30 native: {}", if mjpg_1080p30 { "yes" } else { "NO (Step 0 early stop)" });
            Ok(())
        }
    }

    unsafe fn decoders() -> Result<()> {
        unsafe {
            let input = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: MFVideoFormat_MJPG };
            let mut p = std::ptr::null_mut();
            let mut n = 0u32;
            MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL, Some(&input), None, &mut p, &mut n)?;
            let mfts = activates(p, n);
            println!("MJPEG decoder MFTs: {}", mfts.len());
            for (i, a) in mfts.iter().enumerate() {
                let flags = a.GetUINT32(&MF_TRANSFORM_FLAGS_Attribute).unwrap_or(0);
                let hw = flags & MFT_ENUM_FLAG_HARDWARE.0 as u32 != 0;
                println!("decoder {i}: {}  ({})", string(a, &MFT_FRIENDLY_NAME_Attribute), if hw { "hardware" } else { "software" });
                // Registered output subtypes: what the MFT says it can produce, without loading it.
                let mut size = 0u32;
                if a.GetBlobSize(&MFT_OUTPUT_TYPES_Attributes).map(|s| size = s).is_ok() && size > 0 {
                    let mut buf = vec![0u8; size as usize];
                    a.GetBlob(&MFT_OUTPUT_TYPES_Attributes, &mut buf, None)?;
                    let infos = std::slice::from_raw_parts(
                        buf.as_ptr() as *const MFT_REGISTER_TYPE_INFO,
                        buf.len() / size_of::<MFT_REGISTER_TYPE_INFO>(),
                    );
                    let subs: Vec<String> = infos.iter().map(|t| fourcc(&t.guidSubtype)).collect();
                    println!("  registered outputs: {}", subs.join(" "));
                }
                // Offered outputs: load it and ask, for the 1080p30 MJPG input this project uses.
                match offered(a) {
                    Ok(subs) => println!("  outputs for MJPG 1920x1080: {}", subs.join(" ")),
                    Err(e) => println!("  outputs for MJPG 1920x1080: could not load ({e})"),
                }
                let _ = a.ShutdownObject();
            }
            Ok(())
        }
    }

    unsafe fn offered(a: &IMFActivate) -> Result<Vec<String>> {
        unsafe {
            let mft: IMFTransform = a.ActivateObject()?;
            // Hardware MFTs are asynchronous and refuse type calls until unlocked.
            if let Ok(attrs) = mft.GetAttributes() {
                if attrs.GetUINT32(&MF_TRANSFORM_ASYNC).unwrap_or(0) != 0 {
                    attrs.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)?;
                }
            }
            let t = MFCreateMediaType()?;
            t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            t.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_MJPG)?;
            t.SetUINT64(&MF_MT_FRAME_SIZE, (1920u64 << 32) | 1080)?;
            t.SetUINT64(&MF_MT_FRAME_RATE, (30u64 << 32) | 1)?;
            t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            mft.SetInputType(0, &t, 0)?;
            let mut subs = vec![];
            let mut k = 0;
            while let Ok(o) = mft.GetOutputAvailableType(0, k) {
                subs.push(describe(&o).0);
                k += 1;
            }
            Ok(subs)
        }
    }

    static STOP: AtomicBool = AtomicBool::new(false);
    /// Set when a restored camera property does not read back as written: the run exits 1.
    static RESTORE_BAD: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn on_ctrl_c(_: u32) -> BOOL {
        STOP.store(true, Ordering::SeqCst);
        BOOL(1)
    }

    fn qpc() -> i64 {
        let mut t = 0;
        unsafe { QueryPerformanceCounter(&mut t) }.ok();
        t
    }

    /// Exposure priority over IKsControl (it has no IAMCameraControl entry): (value, flags) get/set.
    unsafe fn ks_prio(ks: &IKsControl, set: Option<(i32, u32)>) -> Result<(i32, u32)> {
        unsafe {
            let mut p = KSPROPERTY_CAMERACONTROL_S::default();
            p.Property.Anonymous.Anonymous = KSIDENTIFIER_0_0 {
                Set: PROPSETID_VIDCAP_CAMERACONTROL,
                Id: KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY.0 as u32,
                Flags: if set.is_some() { KSPROPERTY_TYPE_SET } else { KSPROPERTY_TYPE_GET },
            };
            if let Some((v, f)) = set {
                (p.Value, p.Flags) = (v, f);
            }
            let (ptr, len) = (&mut p as *mut _ as *mut core::ffi::c_void, size_of::<KSPROPERTY_CAMERACONTROL_S>() as u32);
            let mut ret = 0u32;
            ks.KsProperty(&p.Property, len, ptr, len, &mut ret)?;
            Ok((p.Value, p.Flags))
        }
    }

    /// Everything the camera controls need: what was read, so it can be put back.
    struct Controls {
        ks: Option<IKsControl>,
        vp: Option<IAMVideoProcAmp>,
        prio: Option<(i32, u32)>,
        sharp: Option<(i32, i32)>,
    }

    impl Controls {
        unsafe fn restore(&self) {
            unsafe {
                if let (Some(ks), Some((v, f))) = (&self.ks, self.prio) {
                    match ks_prio(ks, Some((v, f))).and_then(|_| ks_prio(ks, None)) {
                        Ok(back) if back == (v, f) || (f & 1 != 0 && back.1 & 1 != 0) => println!("restored exposure priority: {v} (flags {f}), read back"),
                        Ok(back) => {
                            println!("restore exposure priority MISMATCH: wrote {v} (flags {f}), reads {} (flags {})", back.0, back.1);
                            RESTORE_BAD.store(true, Ordering::SeqCst);
                        }
                        Err(e) => {
                            println!("restore exposure priority FAILED: {e}");
                            RESTORE_BAD.store(true, Ordering::SeqCst);
                        }
                    }
                }
                if let (Some(vp), Some((v, f))) = (&self.vp, self.sharp) {
                    let (mut bv, mut bf) = (0, 0);
                    match vp.Set(VideoProcAmp_Sharpness.0, v, f).and_then(|_| vp.Get(VideoProcAmp_Sharpness.0, &mut bv, &mut bf)) {
                        Ok(()) if (bv, bf) == (v, f) || (f & 1 != 0 && bf & 1 != 0) => println!("restored sharpness: {v} (flags {f}), read back"), // Auto: value may drift
                        Ok(()) => {
                            println!("restore sharpness MISMATCH: wrote {v} (flags {f}), reads {bv} (flags {bf})");
                            RESTORE_BAD.store(true, Ordering::SeqCst);
                        }
                        Err(e) => {
                            println!("restore sharpness FAILED: {e}");
                            RESTORE_BAD.store(true, Ordering::SeqCst);
                        }
                    }
                }
            }
        }
    }

    /// Read-print-set-restore for exposure priority and sharpness on any object that may expose IKsControl / IAMVideoProcAmp.
    /// Returns run's result and why the take is report-only (None = exposure priority off and sharpness 0 both set
    /// and read back, as H4's gated takes need).
    unsafe fn with_controls<R>(obj: &IUnknown, prio_off: bool, sharp0: bool, run: impl FnOnce() -> Result<R>) -> Result<(R, Option<String>)> {
        unsafe {
        let mut c = Controls { ks: obj.cast().ok(), vp: obj.cast().ok(), prio: None, sharp: None };
        if let Some(ks) = &c.ks {
            match ks_prio(ks, None) {
                Ok(o) => {
                    println!("exposure priority: original {} (flags {})", o.0, o.1);
                    c.prio = Some(o);
                }
                Err(_) => println!("exposure priority: not exposed by driver"),
            }
        } else {
            println!("exposure priority: not exposed by driver (no IKsControl)");
        }
        if let Some(vp) = &c.vp {
            let (mut v, mut f) = (0, 0);
            match vp.Get(VideoProcAmp_Sharpness.0, &mut v, &mut f) {
                Ok(()) => {
                    println!("sharpness: original {v} (flags {f})");
                    c.sharp = Some((v, f));
                }
                Err(_) => println!("sharpness: not exposed by driver"),
            }
        } else {
            println!("sharpness: not exposed by driver (no IAMVideoProcAmp)");
        }
        let mut why = vec![];
        if !prio_off {
            why.push("exposure priority not set off".to_string());
        }
        if !sharp0 {
            why.push("sharpness not set to 0".to_string());
        }
        let r = (|| {
            if prio_off {
                match (&c.ks, c.prio) {
                    (Some(ks), Some(_)) => {
                        let want = (0, CameraControl_Flags_Manual.0 as u32);
                        ks_prio(ks, Some(want))?;
                        let back = ks_prio(ks, None)?;
                        println!("exposure priority: set to 0 manual, reads back {} (flags {})", back.0, back.1);
                        // Value 0 is what counts: this laptop's driver reads back flags 0 (no Manual bit) for this property.
                        if back.0 != 0 {
                            why.push("exposure priority did not read back as 0".into());
                        }
                    }
                    _ => why.push("exposure priority not exposed by driver".into()),
                }
            }
            if sharp0 {
                match (&c.vp, c.sharp) {
                    (Some(vp), Some(_)) => {
                        vp.Set(VideoProcAmp_Sharpness.0, 0, VideoProcAmp_Flags_Manual.0)?;
                        let (mut v, mut f) = (0, 0);
                        vp.Get(VideoProcAmp_Sharpness.0, &mut v, &mut f)?;
                        println!("sharpness: set to 0 manual, reads back {v} (flags {f})");
                        if v != 0 {
                            why.push("sharpness did not read back as 0".into());
                        }
                    }
                    _ => why.push("sharpness not exposed by driver".into()),
                }
            }
            run()
        })();
        c.restore();
        r.map(|r| (r, if why.is_empty() { None } else { Some(why.join("; ")) }))
        }
    }

    unsafe fn intervals(args: &[String]) -> Result<()> {
        let usage = || -> ! {
            eprintln!("usage: mftool intervals <seconds> <out.csv> [--device N] [--exposure-priority off|default] [--sharpness0] [--subtype NV12|MJPG] (default NV12) [--route mf|dshow]");
            std::process::exit(2);
        };
        let (Some(secs), Some(out)) = (args.first().and_then(|s| s.parse::<u64>().ok()), args.get(1)) else { usage() };
        let (mut dev_n, mut prio_off, mut sharp0, mut want) = (0usize, false, false, "NV12".to_string());
        let (mut dshow_route, mut sub_given) = (false, false);
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--device" => {
                    i += 1;
                    dev_n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
                }
                "--exposure-priority" => {
                    i += 1;
                    match args.get(i).map(String::as_str) {
                        Some("off") => prio_off = true,
                        Some("default") => {}
                        _ => usage(),
                    }
                }
                "--sharpness0" => sharp0 = true,
                "--subtype" => {
                    i += 1;
                    want = args.get(i).cloned().unwrap_or_else(|| usage());
                    sub_given = true;
                }
                "--route" => {
                    i += 1;
                    match args.get(i).map(String::as_str) {
                        Some("mf") => dshow_route = false,
                        Some("dshow") => dshow_route = true,
                        _ => usage(),
                    }
                }
                _ => usage(),
            }
            i += 1;
        }
        if dshow_route {
            if sub_given {
                eprintln!("--subtype does not apply to --route dshow (always YUY2)");
                std::process::exit(2);
            }
            return unsafe { intervals_dshow(secs, out, dev_n, prio_off, sharp0) };
        }
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl_c), true)?;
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
            let result = (|| {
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
                // The delivered type must be the native one: no converter inserted by the source reader.
                let cur = describe(&reader.GetCurrentMediaType(stream)?);
                println!("media type: native {k}; delivered {} {}x{} @ {:.3} fps", cur.0, cur.1, cur.2, cur.3);
                if (cur.0.as_str(), cur.1, cur.2) != (want.as_str(), 1920, 1080) || (cur.3 - 30.0).abs() >= 0.5 {
                    eprintln!("delivered type differs from the native {want} 1920x1080 @ 30: stopping");
                    std::process::exit(1);
                }

                with_controls(&src.cast::<IUnknown>()?, prio_off, sharp0, || capture(&reader, stream, secs, (want == "NV12").then_some(1920 * 1080 * 3 / 2)))
            })();
            let _ = src.Shutdown();
            dev.ShutdownObject()?;
            let ((qpcs, ts, flags, nulls), mut why) = result?;
            // Gate on what was measured: first to last frame must cover the requested time, and that must be >= 60 s.
            let mut freq = 0;
            QueryPerformanceFrequency(&mut freq)?;
            let span = qpcs.last().zip(qpcs.first()).map_or(0.0, |(l, f)| (l - f) as f64 / freq as f64);
            let mut short = Vec::new();
            if secs < 60 {
                short.push("shorter than the plan's 60 s".to_string());
            }
            if STOP.load(Ordering::SeqCst) || span < secs as f64 - 0.2 {
                short.push(format!("stopped early: frames span {span:.1} s of {secs} s"));
            }
            if !short.is_empty() {
                why = Some(why.into_iter().chain(short).collect::<Vec<_>>().join("; "));
            }
            report(out, &qpcs, &ts, &flags, nulls, false, why.as_deref())
        }
    }

    /// Per-sample QPC counts (raw), MF timestamps (100 ns), stream flags, and the count of null samples.
    type Take = (Vec<i64>, Vec<i64>, Vec<u32>, u64);

    /// `frame_bytes`: the exact size the first sample must have (NV12); None for compressed types.
    unsafe fn capture(reader: &IMFSourceReader, stream: u32, secs: u64, frame_bytes: Option<u32>) -> Result<Take> {
        unsafe {
            let mut freq = 0;
            QueryPerformanceFrequency(&mut freq)?;
            let cap = (secs as usize + 5) * 60;
            let (mut qpcs, mut ts, mut flags) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
            let mut nulls = 0u64;
            println!("reading for {secs} s (Ctrl+C stops early)");
            // The take's clock starts at the first frame, not when the stream is opened.
            let opened = qpc();
            while !STOP.load(Ordering::SeqCst) {
                let (mut f, mut t) = (0u32, 0i64);
                let mut sample = None;
                reader.ReadSample(stream, 0, None, Some(&mut f), Some(&mut t), Some(&mut sample))?;
                let now = qpc();
                let start = qpcs.first().copied().unwrap_or(now);
                if now - start >= secs as i64 * freq || now - opened >= (secs as i64 * 3 + 10) * freq {
                    break;
                }
                if let (Some(s), Some(want), true) = (&sample, frame_bytes, qpcs.is_empty()) {
                    let len = s.GetTotalLength()?;
                    if len != want {
                        return Err(windows::core::Error::new(HRESULT(-1), format!("first sample has {len} bytes, expected {want}: not the native frames")));
                    }
                }
                if sample.is_none() {
                    nulls += 1;
                } else {
                    (qpcs.push(now), ts.push(t), flags.push(f));
                }
                if f & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                    println!("end of stream");
                    break;
                }
            }
            Ok((qpcs, ts, flags, nulls))
        }
    }

    /// Sample Grabber (qedit.dll, not in the windows crate): declared here in the SDK's vtable order.
    #[interface("6B652FFF-11FE-4FCE-92AD-0266B5D7C78F")]
    unsafe trait ISampleGrabber: IUnknown {
        fn SetOneShot(&self, one_shot: BOOL) -> HRESULT;
        fn SetMediaType(&self, mt: *const AM_MEDIA_TYPE) -> HRESULT;
        fn GetConnectedMediaType(&self, mt: *mut AM_MEDIA_TYPE) -> HRESULT;
        fn SetBufferSamples(&self, buffer: BOOL) -> HRESULT;
        fn GetCurrentBuffer(&self, size: *mut i32, buf: *mut i32) -> HRESULT;
        fn GetCurrentSample(&self, sample: *mut *mut c_void) -> HRESULT;
        fn SetCallback(&self, cb: *mut c_void, which: i32) -> HRESULT;
    }

    #[interface("0579154A-2B53-4994-B0D0-E773148EFF85")]
    unsafe trait ISampleGrabberCB: IUnknown {
        fn SampleCB(&self, time: f64, sample: *mut c_void) -> HRESULT;
        fn BufferCB(&self, time: f64, buf: *mut u8, len: i32) -> HRESULT;
    }

    /// QPC counts and sample start times (100 ns), preallocated; the callback never grows them.
    type Rec = Mutex<(Vec<i64>, Vec<i64>)>;

    #[implement(ISampleGrabberCB)]
    struct Cb(Arc<Rec>);

    #[allow(non_snake_case)]
    impl ISampleGrabberCB_Impl for Cb_Impl {
        unsafe fn SampleCB(&self, time: f64, _sample: *mut c_void) -> HRESULT {
            let now = qpc();
            if let Ok(mut r) = self.0.lock() {
                if r.0.len() < r.0.capacity() {
                    r.0.push(now);
                    r.1.push((time * 1e7) as i64);
                }
            }
            HRESULT(0)
        }
        unsafe fn BufferCB(&self, _time: f64, _buf: *mut u8, _len: i32) -> HRESULT {
            HRESULT(0)
        }
    }

    unsafe fn first_pin(f: &IBaseFilter, dir: PIN_DIRECTION) -> Result<IPin> {
        unsafe {
            let pins = f.EnumPins()?;
            loop {
                let mut p = [None];
                if pins.Next(&mut p, None).is_err() || p[0].is_none() {
                    return Err(windows::core::Error::new(HRESULT(-1), "filter has no pin in that direction"));
                }
                let p = p[0].take().unwrap();
                if p.QueryDirection()? == dir {
                    return Ok(p);
                }
            }
        }
    }

    /// DirectShow route of H4: capture filter -> Sample Grabber (YUY2) -> Null Renderer, no graph clock, YUY2 1080p30.
    /// Measured, not gated.
    unsafe fn intervals_dshow(secs: u64, out: &str, dev_n: usize, prio_off: bool, sharp0: bool) -> Result<()> {
        use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IBindCtx, IEnumMoniker, IMoniker};
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl_c), true)?;
            let devenum: ICreateDevEnum = CoCreateInstance(&CLSID_SystemDeviceEnum, None, CLSCTX_INPROC_SERVER)?;
            let mut en: Option<IEnumMoniker> = None;
            devenum.CreateClassEnumerator(&CLSID_VideoInputDeviceCategory, &mut en, 0)?;
            let mut mon = None;
            if let Some(en) = en {
                for _ in 0..=dev_n {
                    let mut m = [None];
                    if en.Next(&mut m, None).is_err() || m[0].is_none() {
                        mon = None;
                        break;
                    }
                    mon = m[0].take();
                }
            }
            let Some(mon) = mon else {
                eprintln!("no DirectShow capture device {dev_n}");
                std::process::exit(1);
            };
            let capture_filter: IBaseFilter = mon.BindToObject(None::<&IBindCtx>, None::<&IMoniker>)?;
            println!("DirectShow device {dev_n}");

            // Select YUY2 1920x1080 @ 30 on the output pin that offers it.
            let mut cap_pin = None;
            let pins = capture_filter.EnumPins()?;
            'pins: loop {
                let mut pin = [None];
                if pins.Next(&mut pin, None).is_err() || pin[0].is_none() {
                    break;
                }
                let pin: IPin = pin[0].take().unwrap();
                if pin.QueryDirection()? != PINDIR_OUTPUT {
                    continue;
                }
                let Ok(cfg) = pin.cast::<IAMStreamConfig>() else { continue };
                let (mut n, mut size) = (0i32, 0i32);
                cfg.GetNumberOfCapabilities(&mut n, &mut size)?;
                let mut caps = vec![0u8; size.max(0) as usize];
                for k in 0..n {
                    let mut pmt: *mut AM_MEDIA_TYPE = std::ptr::null_mut();
                    if cfg.GetStreamCaps(k, &mut pmt, caps.as_mut_ptr()).is_err() || pmt.is_null() {
                        continue;
                    }
                    let mt = &*pmt;
                    let hit = mt.subtype == MFVideoFormat_YUY2
                        && mt.formattype == FORMAT_VideoInfo
                        && mt.cbFormat as usize >= size_of::<VIDEOINFOHEADER>()
                        && {
                            let vi = &*(mt.pbFormat as *const VIDEOINFOHEADER);
                            vi.bmiHeader.biWidth == 1920
                                && vi.bmiHeader.biHeight.abs() == 1080
                                && vi.AvgTimePerFrame > 0
                                && (1e7 / vi.AvgTimePerFrame as f64 - 30.0).abs() < 0.5
                        };
                    let set = if hit { Some(cfg.SetFormat(pmt)) } else { None };
                    if !mt.pbFormat.is_null() {
                        CoTaskMemFree(Some(mt.pbFormat as _));
                    }
                    if let Some(u) = (*pmt).pUnk.take() {
                        drop(u);
                    }
                    CoTaskMemFree(Some(pmt as _));
                    if let Some(r) = set {
                        r?;
                        println!("media type: DirectShow format {k}, YUY2 1920x1080 @ 30 fps, set on the capture pin");
                        cap_pin = Some(pin);
                        break 'pins;
                    }
                }
            }
            let Some(cap_pin) = cap_pin else {
                eprintln!("no YUY2 1920x1080 @ 30 fps format on DirectShow device {dev_n}");
                std::process::exit(1);
            };

            let graph: IGraphBuilder = CoCreateInstance(&CLSID_FilterGraph, None, CLSCTX_INPROC_SERVER)?;
            let grabber_f: IBaseFilter = CoCreateInstance(&GUID::from_u128(0xC1F400A0_3F08_11D3_9F0B_006008039E37), None, CLSCTX_INPROC_SERVER)?;
            let null_f: IBaseFilter = CoCreateInstance(&GUID::from_u128(0xC1F400A4_3F08_11D3_9F0B_006008039E37), None, CLSCTX_INPROC_SERVER)?;
            let grabber: ISampleGrabber = grabber_f.cast()?;
            let want = AM_MEDIA_TYPE { majortype: MFMediaType_Video, subtype: MFVideoFormat_YUY2, ..Default::default() };
            grabber.SetMediaType(&want).ok()?;
            let cap = (secs as usize + 5) * 60;
            let rec: Arc<Rec> = Arc::new(Mutex::new((Vec::with_capacity(cap), Vec::with_capacity(cap))));
            let cb: ISampleGrabberCB = Cb(rec.clone()).into();
            grabber.SetCallback(cb.as_raw(), 0).ok()?;
            graph.AddFilter(&capture_filter, windows::core::w!("Capture"))?;
            graph.AddFilter(&grabber_f, windows::core::w!("Grabber"))?;
            graph.AddFilter(&null_f, windows::core::w!("Null"))?;
            graph.Connect(&cap_pin, &first_pin(&grabber_f, PINDIR_INPUT)?)?;
            graph.Connect(&first_pin(&grabber_f, PINDIR_OUTPUT)?, &first_pin(&null_f, PINDIR_INPUT)?)?;
            // No reference clock: frames are delivered as they arrive, not paced.
            graph.cast::<IMediaFilter>()?.SetSyncSource(None::<&windows::Win32::Media::IReferenceClock>)?;
            let ctl: IMediaControl = graph.cast()?;

            let r = with_controls(&capture_filter.cast::<IUnknown>()?, prio_off, sharp0, || {
                let mut freq = 0;
                QueryPerformanceFrequency(&mut freq)?;
                println!("reading for {secs} s (Ctrl+C stops early)");
                ctl.Run()?;
                let start = qpc();
                while !STOP.load(Ordering::SeqCst) && qpc() - start < secs as i64 * freq {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                ctl.Stop()
            });
            let _ = ctl.Stop();
            r?;
            let (qpcs, ts) = std::mem::take(&mut *rec.lock().unwrap());
            if qpcs.is_empty() {
                println!("no frames delivered");
                return Ok(());
            }
            report(out, &qpcs, &ts, &vec![0; qpcs.len()], 0, true, Some("YUY2 route is measured, not gated"))
        }
    }

    const CAM_PROPS: [&str; 7] = ["Pan", "Tilt", "Roll", "Zoom", "Exposure", "Iris", "Focus"];
    const VP_PROPS: [&str; 10] =
        ["Brightness", "Contrast", "Hue", "Saturation", "Sharpness", "Gamma", "ColorEnable", "WhiteBalance", "BacklightCompensation", "Gain"];

    /// Extended camera controls (KSPROPERTY_CAMERACONTROL_EXTENDED_*) that bear on exposure in a backlit or dark scene.
    const EXT_PROPS: [(&str, KSPROPERTY_CAMERACONTROL_EXTENDED_PROPERTY); 8] = [
        ("ExposureMode", KSPROPERTY_CAMERACONTROL_EXTENDED_EXPOSUREMODE),
        ("EvCompensation", KSPROPERTY_CAMERACONTROL_EXTENDED_EVCOMPENSATION),
        ("Iso", KSPROPERTY_CAMERACONTROL_EXTENDED_ISO),
        ("RoiConfigCaps", KSPROPERTY_CAMERACONTROL_EXTENDED_ROI_CONFIGCAPS),
        ("RoiIspControl", KSPROPERTY_CAMERACONTROL_EXTENDED_ROI_ISPCONTROL),
        ("VideoHdr", KSPROPERTY_CAMERACONTROL_EXTENDED_VIDEOHDR),
        ("FaceDetection", KSPROPERTY_CAMERACONTROL_EXTENDED_FACEDETECTION),
        ("BackgroundSegmentation", KSPROPERTY_CAMERACONTROL_EXTENDED_BACKGROUNDSEGMENTATION),
    ];

    /// The whole payload of an ROI control, every 32-bit word with its byte offset, then decoded both ways the driver
    /// might lay it out: with and without the 32-byte KSCAMERA_EXTENDEDPROP_HEADER in front (ksmedia.h:
    /// ROI_CONFIGCAPSHEADER {Size, ConfigCapCount, u64 Reserved} + ROI_CONFIGCAPS {ControlId, MaxNumberOfROIs,
    /// u64 Capability}; ROI_ISPCONTROLHEADER {Size, ControlCount, u64 Reserved} + ROI_ISPCONTROL {ControlId, ROICount,
    /// Result, Reserved} + ROI_INFO {RECT Region (Q31 of the frame), u64 Flags, Weight, RegionOfInterestType}).
    /// Capability and ControlId bits: 0x1 white balance, 0x2 exposure, 0x4 focus; ROI type 0 unknown, 1 face.
    fn roi_dump(name: &str, b: &[u8]) {
        let u = |o: usize| b.get(o..o + 4).map_or(0, |s| u32::from_le_bytes(s.try_into().unwrap()));
        let q = |o: usize| b.get(o..o + 8).map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()));
        let words: Vec<String> = (0..b.len() / 4).map(|i| format!("+{}:{:#x}", 4 * i, u(4 * i))).collect();
        println!("  {name} words: {}", words.join(" "));
        for base in [0usize, 32] {
            if b.len() < base + 16 {
                continue;
            }
            let (size, count) = (u(base), u(base + 4));
            print!("  {name} decoded from +{base}: header size {size} count {count}");
            let mut o = base + 16;
            if name == "RoiConfigCaps" {
                for _ in 0..count.min(8) {
                    if b.len() < o + 16 {
                        break;
                    }
                    print!(" | caps: control {:#x} max ROIs {} capability {:#x}", u(o), u(o + 4), q(o + 8));
                    o += 16;
                }
            } else {
                for _ in 0..count.min(8) {
                    if b.len() < o + 16 {
                        break;
                    }
                    let rois = u(o + 4);
                    print!(" | control {:#x} ROIs {rois} result {:#x}", u(o), u(o + 8));
                    o += 16;
                    // each ROI: ROI_INFO (32 B) + the control's u64 reserved
                    for _ in 0..rois.min(8) {
                        if b.len() < o + 40 {
                            break;
                        }
                        let r = |k: usize| u(o + 4 * k) as i32 as f64 / 2f64.powi(31);
                        print!(
                            " [rect {:.3},{:.3}..{:.3},{:.3} flags {:#x} weight {} type {}]",
                            r(0), r(1), r(2), r(3), q(o + 16), u(o + 24) as i32, u(o + 28)
                        );
                        o += 40;
                    }
                }
            }
            println!();
        }
    }

    /// `mftool controls [--device N]`: lists, changes nothing. Ranges as min..max step default (caps flags: 1 auto,
    /// 2 manual); extended controls as capability and current flags (KSCAMERA_EXTENDEDPROP_*), then the payload's
    /// 32-bit words after its 32-byte header (EV compensation: mode, min, max, value, step in its units).
    /// One KSP_NODE property request on `ks` (TOPOLOGY flag added): `Ok(bytes)` on success, `Err((hr, bytes))` with the
    /// length the driver asked for on a size query.
    unsafe fn ks_node(ks: &IKsControl, set: GUID, id: u32, flags: u32, node: u32, buf: &mut [u8]) -> std::result::Result<usize, (HRESULT, u32)> {
        let mut p = KSP_NODE::default();
        p.Property.Anonymous.Anonymous = KSIDENTIFIER_0_0 { Set: set, Id: id, Flags: flags | KSPROPERTY_TYPE_TOPOLOGY };
        p.NodeId = node;
        let mut ret = 0u32;
        let ptr = if buf.is_empty() { std::ptr::null_mut() } else { buf.as_mut_ptr() as *mut c_void };
        match unsafe { ks.KsProperty(&p.Property, size_of::<KSP_NODE>() as u32, ptr, buf.len() as u32, &mut ret) } {
            Ok(()) => Ok(ret as usize),
            Err(e) => Err((e.code(), ret)),
        }
    }

    /// Read-only listing of the extension units (KSNODETYPE_DEV_SPECIFIC nodes) of the DirectShow capture filter.
    /// Only GET, size and set-support queries are sent: nothing on the camera changes.
    unsafe fn xu(args: &[String]) -> Result<()> {
        use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IBindCtx, IEnumMoniker, IMoniker};
        let dev_n = match args {
            [] => 0usize,
            [f, n] if f == "--device" => n.parse().unwrap_or_else(|_| std::process::exit(2)),
            _ => {
                eprintln!("usage: mftool xu [--device N]");
                std::process::exit(2);
            }
        };
        // Microsoft's UVC 1.5 extension unit, whose controls are documented (uvc-extensions-1-5).
        const MSXU: GUID = GUID::from_u128(0x0F3F95DC_2632_4C4E_92C9_A04782F43BC8);
        unsafe {
            let devenum: ICreateDevEnum = CoCreateInstance(&CLSID_SystemDeviceEnum, None, CLSCTX_INPROC_SERVER)?;
            let mut en: Option<IEnumMoniker> = None;
            devenum.CreateClassEnumerator(&CLSID_VideoInputDeviceCategory, &mut en, 0)?;
            let mut mon = None;
            if let Some(en) = en {
                for _ in 0..=dev_n {
                    let mut m = [None];
                    if en.Next(&mut m, None).is_err() || m[0].is_none() {
                        mon = None;
                        break;
                    }
                    mon = m[0].take();
                }
            }
            let Some(mon) = mon else {
                eprintln!("no DirectShow capture device {dev_n}");
                std::process::exit(1);
            };
            let filter: IBaseFilter = mon.BindToObject(None::<&IBindCtx>, None::<&IMoniker>)?;
            let topo: IKsTopologyInfo = filter.cast()?;
            let ks: IKsControl = filter.cast()?;
            let n = topo.NumNodes()?;
            println!("DirectShow device {dev_n}: {n} topology nodes");
            for node in 0..n {
                let ty = topo.get_NodeType(node)?;
                let mut name = [0u16; 256];
                let mut len = 0u32;
                let _ = topo.get_NodeName(node, Some(PWSTR(name.as_mut_ptr())), name.len() as u32, &mut len);
                let end = name.iter().position(|&c| c == 0).unwrap_or(0);
                let xu = ty == KSNODETYPE_DEV_SPECIFIC;
                println!("node {node}: type {ty:?}{} name \"{}\"", if xu { " (extension unit)" } else { "" }, String::from_utf16_lossy(&name[..end]));
                if !xu {
                    continue;
                }
                // The sets the node answers: SETSUPPORT on GUID_NULL lists them (size query first).
                let mut sets: Vec<GUID> = Vec::new();
                match ks_node(&ks, GUID::zeroed(), 0, KSPROPERTY_TYPE_SETSUPPORT, node, &mut []) {
                    Err((_, need)) if need > 0 => {
                        let mut b = vec![0u8; need as usize];
                        if let Ok(got) = ks_node(&ks, GUID::zeroed(), 0, KSPROPERTY_TYPE_SETSUPPORT, node, &mut b) {
                            sets = b[..got].chunks_exact(16).map(|c| GUID::from_u128(u128::from_be_bytes(guid_be(c)))).collect();
                        }
                    }
                    r => println!("  set list not offered ({r:?})"),
                }
                if !sets.contains(&MSXU) {
                    sets.push(MSXU); // probe Microsoft's XU even when the list is missing
                }
                for set in sets {
                    let mut found = 0;
                    for id in 1..32u32 {
                        let need = match ks_node(&ks, set, id, KSPROPERTY_TYPE_GET, node, &mut []) {
                            Ok(n) => n as u32,
                            Err((_, need)) => need,
                        };
                        if need == 0 {
                            continue;
                        }
                        found += 1;
                        let mut b = vec![0u8; need as usize];
                        match ks_node(&ks, set, id, KSPROPERTY_TYPE_GET, node, &mut b) {
                            Ok(got) => println!("  set {set:?} control {id}: {need} bytes, now {}", hex(&b[..got])),
                            Err((hr, _)) => println!("  set {set:?} control {id}: {need} bytes, GET failed {hr:?}"),
                        }
                    }
                    if found == 0 {
                        println!("  set {set:?}: no readable controls");
                    }
                }
            }
        }
        Ok(())
    }

    /// A GUID's 16 wire bytes (Data1..3 little-endian) in the big-endian order `GUID::from_u128` takes.
    fn guid_be(c: &[u8]) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..4].copy_from_slice(&[c[3], c[2], c[1], c[0]]);
        b[4..6].copy_from_slice(&[c[5], c[4]]);
        b[6..8].copy_from_slice(&[c[7], c[6]]);
        b[8..].copy_from_slice(&c[8..16]);
        b
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" ")
    }

    unsafe fn controls(args: &[String]) -> Result<()> {
        let dev_n = match args {
            [] => 0usize,
            [f, n] if f == "--device" => n.parse().unwrap_or_else(|_| std::process::exit(2)),
            _ => {
                eprintln!("usage: mftool controls [--device N]");
                std::process::exit(2);
            }
        };
        unsafe {
            let mut attrs = None;
            MFCreateAttributes(&mut attrs, 1)?;
            let attrs = attrs.unwrap();
            attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
            let (mut p, mut n) = (std::ptr::null_mut(), 0u32);
            MFEnumDeviceSources(&attrs, &mut p, &mut n)?;
            let devs = activates(p, n);
            let Some(dev) = devs.get(dev_n) else {
                eprintln!("no capture device {dev_n} ({} found)", devs.len());
                std::process::exit(1);
            };
            println!("device {dev_n}: {}", string(dev, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME));
            let src: IMFMediaSource = dev.ActivateObject()?;
            let range = |name: &str, kind: &str, get: &dyn Fn(&mut [i32; 7]) -> bool| {
                let mut r = [0i32; 7]; // min max step default caps value flags
                if get(&mut r) {
                    println!("{kind} {name}: {}..{} step {} default {} caps {} | now {} flags {}", r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
                } else {
                    println!("{kind} {name}: not offered");
                }
            };
            let cam: Option<IAMCameraControl> = src.cast().ok();
            let vp: Option<IAMVideoProcAmp> = src.cast().ok();
            for (i, name) in CAM_PROPS.iter().enumerate().filter(|(_, n)| matches!(**n, "Exposure" | "Iris")) {
                range(name, "camera", &|r| {
                    cam.as_ref().is_some_and(|c| {
                        let [a, b, c2, d, e, v, f] = r;
                        c.GetRange(i as i32, a, b, c2, d, e).is_ok() && c.Get(i as i32, v, f).is_ok()
                    })
                });
            }
            for (i, name) in VP_PROPS.iter().enumerate().filter(|(_, n)| matches!(**n, "Brightness" | "Contrast" | "Gamma" | "BacklightCompensation" | "Gain")) {
                range(name, "videoproc", &|r| {
                    vp.as_ref().is_some_and(|c| {
                        let [a, b, c2, d, e, v, f] = r;
                        c.GetRange(i as i32, a, b, c2, d, e).is_ok() && c.Get(i as i32, v, f).is_ok()
                    })
                });
            }
            match src.cast::<IKsControl>().ok().map(|ks| ks_prio(&ks, None)) {
                Some(Ok((v, f))) => println!("ks ExposurePriority: now {v} flags {f}"),
                _ => println!("ks ExposurePriority: not offered"),
            }
            let ext: Option<IMFExtendedCameraController> =
                src.cast::<IMFGetService>().ok().and_then(|g| g.GetService(&GUID::zeroed()).ok());
            let Some(ext) = ext else {
                println!("extended controls: no IMFExtendedCameraController on this source");
                let _ = src.Shutdown();
                return Ok(());
            };
            for (name, id) in EXT_PROPS {
                // Filter-level first (the whole source), then the first stream (pin-level controls).
                let got = [(MF_CAPTURE_ENGINE_MEDIASOURCE.0, "source"), (0, "stream 0")]
                    .into_iter()
                    .find_map(|(at, w)| ext.GetExtendedCameraControl(at, id.0 as u32).ok().map(|c| (c, w)));
                let Some((c, at)) = got else {
                    println!("extended {name}: not offered");
                    continue;
                };
                let (mut ptr, mut len) = (std::ptr::null_mut(), 0u32);
                let (words, all) = if c.LockPayload(&mut ptr, &mut len).is_ok() {
                    let all: Vec<u8> = std::slice::from_raw_parts(ptr, len as usize).to_vec();
                    let _ = c.UnlockPayload();
                    let w: Vec<i32> = all.chunks_exact(4).skip(8).take(8).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
                    (format!("payload {len} bytes {w:?}"), all)
                } else {
                    ("no payload".into(), vec![])
                };
                println!("extended {name} ({at}): capability {:#x} flags now {:#x} {words}", c.GetCapabilities(), c.GetFlags());
                if name.starts_with("Roi") && !all.is_empty() {
                    roi_dump(name, &all);
                }
            }
            let _ = src.Shutdown();
            Ok(())
        }
    }

    /// `mftool camprops save|restore <file> [--device N]`: every camera property the driver exposes, as text lines
    /// "<kind> <name> <value> <flags>" (kind: ks, camera, videoproc). restore sets back only the lines in the file.
    unsafe fn camprops(args: &[String]) -> Result<()> {
        let usage = || -> ! {
            eprintln!("usage: mftool camprops save|restore <file> [--device N]");
            std::process::exit(2);
        };
        let (Some(mode), Some(file)) = (args.first().map(String::as_str), args.get(1)) else { usage() };
        let dev_n = match args.get(2).map(String::as_str) {
            None => 0usize,
            Some("--device") if args.len() == 4 => args[3].parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        };
        if mode != "save" && mode != "restore" {
            usage();
        }
        let io = |e: std::io::Error| windows::core::Error::new(HRESULT(-1), format!("{file}: {e}"));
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
            let ks: Option<IKsControl> = src.cast().ok();
            let cam: Option<IAMCameraControl> = src.cast().ok();
            let vp: Option<IAMVideoProcAmp> = src.cast().ok();
            let r = (|| -> Result<()> {
                if mode == "save" {
                    let mut text = String::new();
                    let mut add = |line: String| {
                        println!("{line}");
                        text += &(line + "\n");
                    };
                    if let Some(ks) = &ks {
                        if let Ok((v, f)) = ks_prio(ks, None) {
                            add(format!("ks ExposurePriority {v} {f}"));
                        }
                    }
                    for (i, name) in CAM_PROPS.iter().enumerate() {
                        let (mut v, mut f) = (0, 0);
                        if let Some(c) = &cam {
                            if c.Get(i as i32, &mut v, &mut f).is_ok() {
                                add(format!("camera {name} {v} {f}"));
                            }
                        }
                    }
                    for (i, name) in VP_PROPS.iter().enumerate() {
                        let (mut v, mut f) = (0, 0);
                        if let Some(c) = &vp {
                            if c.Get(i as i32, &mut v, &mut f).is_ok() {
                                add(format!("videoproc {name} {v} {f}"));
                            }
                        }
                    }
                    std::fs::write(file, text).map_err(io)?;
                    println!("saved to {file}");
                    return Ok(());
                }
                let mut failed = 0;
                for line in std::fs::read_to_string(file).map_err(io)?.lines().filter(|l| !l.trim().is_empty()) {
                    let t: Vec<&str> = line.split_whitespace().collect();
                    let parsed = match t[..] {
                        [kind, name, v, f] => v.parse::<i32>().ok().zip(f.parse::<i32>().ok()).map(|(v, f)| (kind, name, v, f)),
                        _ => None,
                    };
                    let Some((kind, name, v, f)) = parsed else {
                        println!("skipped (bad line): {line}");
                        failed += 1;
                        continue;
                    };
                    let (mut ov, mut of) = (0, 0);
                    let res: Result<()> = match kind {
                        "ks" if name == "ExposurePriority" => match &ks {
                            Some(k) => ks_prio(k, None).map(|o| (ov, of) = (o.0, o.1 as i32)).and_then(|_| ks_prio(k, Some((v, f as u32))).map(|_| ())),
                            None => Err(windows::core::Error::new(HRESULT(-1), "no IKsControl")),
                        },
                        "camera" => match (&cam, CAM_PROPS.iter().position(|p| *p == name)) {
                            (Some(c), Some(i)) => {
                                let _ = c.Get(i as i32, &mut ov, &mut of);
                                c.Set(i as i32, v, f)
                            }
                            _ => Err(windows::core::Error::new(HRESULT(-1), "not available")),
                        },
                        "videoproc" => match (&vp, VP_PROPS.iter().position(|p| *p == name)) {
                            (Some(c), Some(i)) => {
                                let _ = c.Get(i as i32, &mut ov, &mut of);
                                c.Set(i as i32, v, f)
                            }
                            _ => Err(windows::core::Error::new(HRESULT(-1), "not available")),
                        },
                        _ => Err(windows::core::Error::new(HRESULT(-1), "unknown kind or property")),
                    };
                    // Read back what the driver now holds; a Set the driver ignores is a failed restore.
                    let back: Option<(i32, i32)> = match kind {
                        "ks" => ks.as_ref().and_then(|k| ks_prio(k, None).ok()).map(|b| (b.0, b.1 as i32)),
                        "camera" => cam.as_ref().zip(CAM_PROPS.iter().position(|p| *p == name)).and_then(|(c, i)| {
                            let (mut bv, mut bf) = (0, 0);
                            c.Get(i as i32, &mut bv, &mut bf).ok().map(|_| (bv, bf))
                        }),
                        "videoproc" => vp.as_ref().zip(VP_PROPS.iter().position(|p| *p == name)).and_then(|(c, i)| {
                            let (mut bv, mut bf) = (0, 0);
                            c.Get(i as i32, &mut bv, &mut bf).ok().map(|_| (bv, bf))
                        }),
                        _ => None,
                    };
                    let res = res.and_then(|_| match back {
                        Some(b) if b == (v, f) => Ok(()),
                        // Auto (flag bit 1, camera and videoproc alike): the driver moves the value, so only Auto must hold.
                        Some(b) if f & 1 != 0 && b.1 & 1 != 0 => Ok(()),
                        Some(b) => Err(windows::core::Error::new(HRESULT(-1), format!("reads back {} (flags {})", b.0, b.1))),
                        None => Err(windows::core::Error::new(HRESULT(-1), "could not read back")),
                    });
                    match res {
                        Ok(()) => println!("{kind} {name}: {ov} (flags {of}) -> restored {v} (flags {f}), read back"),
                        Err(e) => {
                            println!("{kind} {name}: restore FAILED: {e}");
                            failed += 1;
                        }
                    }
                }
                if failed > 0 {
                    return Err(windows::core::Error::new(HRESULT(-1), format!("{failed} line(s) not restored")));
                }
                Ok(())
            })();
            let _ = src.Shutdown();
            dev.ShutdownObject()?;
            r
        }
    }

    fn report(out: &str, qpcs: &[i64], ts: &[i64], flags: &[u32], nulls: u64, dshow: bool, report_only: Option<&str>) -> Result<()> {
        let mut freq = 0;
        unsafe { QueryPerformanceFrequency(&mut freq) }?;
        let ns: Vec<i64> = qpcs.iter().map(|q| ((q - qpcs[0]) as i128 * 1_000_000_000 / freq as i128) as i64).collect();
        let iv: Vec<i64> = ns.windows(2).map(|w| w[1] - w[0]).collect();
        let mut csv = String::from("index,qpc_ns,mf_ts_ns,interval_ns,flags\n");
        for i in 0..ns.len() {
            let d = if i == 0 { String::new() } else { iv[i - 1].to_string() };
            csv += &format!("{i},{},{},{d},{}\n", ns[i], ts[i] * 100, flags[i]);
        }
        std::fs::write(out, csv).map_err(|e| windows::core::Error::new(windows::core::HRESULT(-1), format!("write {out}: {e}")))?;
        println!("wrote {out}");
        println!("frames: {}  null samples (stream ticks): {nulls}", ns.len());
        match crate::interval_stats(&iv) {
            Some(s) => {
                println!("median interval: {:.3} ms", s.median_ms);
                println!("max interval: {:.3} ms", s.max_ms);
                println!("intervals over 50 ms: {}", s.over_50);
                match (dshow, report_only) {
                    (true, _) => println!("YUY2 DirectShow (not gated): median {:.3} ms, max {:.3} ms, {} over 50 ms", s.median_ms, s.max_ms, s.over_50),
                    (false, Some(why)) => println!("H4 (report only: {why}): median {:.3} ms, max {:.3} ms, {} over 50 ms", s.median_ms, s.max_ms, s.over_50),
                    (false, None) => println!("H4 lit/dark gate: median 33.3 +/- 1 ms and max < 50 ms: {}", if s.pass { "PASS" } else { "FAIL" }),
                }
            }
            None => println!("too few frames for intervals"),
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn fourcc_names() {
            assert_eq!(super::fourcc(&windows::Win32::Media::MediaFoundation::MFVideoFormat_MJPG), "MJPG");
            assert_eq!(super::fourcc(&windows::Win32::Media::MediaFoundation::MFVideoFormat_NV12), "NV12");
        }
    }
}
