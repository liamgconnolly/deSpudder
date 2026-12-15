//! Media Foundation probes for round 1 (Step 0 of R1-PLAN.md).
//!   mftool types      every video capture device and its native media types; ends with the MJPG 1080p30 verdict
//!   mftool decoders   every MJPEG video decoder MFT, its registered output subtypes and those it offers for
//!                     MJPG 1920x1080 input
//! Plain text on stdout, one fact per line, so the Device testing lead can paste it into the test request.

#[cfg(not(windows))]
fn main() {
    eprintln!("mftool runs on Windows only");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let r = unsafe { win::run(&cmd) };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod win {
    use windows::Win32::Media::MediaFoundation::*;
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree};
    use windows::core::{GUID, PWSTR, Result};

    pub unsafe fn run(cmd: &str) -> Result<()> {
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
            MFStartup(MF_VERSION, MFSTARTUP_FULL)?;
            match cmd {
                "types" => types()?,
                "decoders" => decoders()?,
                _ => {
                    eprintln!("usage: mftool types | decoders");
                    std::process::exit(2);
                }
            }
            MFShutdown()
        }
    }

    /// FourCC subtypes (MJPG, YUY2, NV12) print as text; anything else as its GUID.
    pub fn fourcc(g: &GUID) -> String {
        let b = g.data1.to_le_bytes();
        let is_fourcc = g.data2 == 0 && g.data3 == 0x0010 && b.iter().all(|c| c.is_ascii_graphic() || *c == b' ');
        if is_fourcc { String::from_utf8_lossy(&b).trim_end().to_string() } else { format!("{g:?}") }
    }

    unsafe fn string(a: &IMFAttributes, key: &GUID) -> String {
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
    unsafe fn pair(a: &IMFAttributes, key: &GUID) -> (u32, u32) {
        let v = unsafe { a.GetUINT64(key) }.unwrap_or(0);
        ((v >> 32) as u32, v as u32)
    }

    /// One line per media type: subtype, size, frame rate (and the min/max range when the driver gives one).
    unsafe fn describe(t: &IMFMediaType) -> (String, u32, u32, f64) {
        unsafe {
            let sub = t.GetGUID(&MF_MT_SUBTYPE).map(|g| fourcc(&g)).unwrap_or("?".into());
            let (w, h) = pair(t, &MF_MT_FRAME_SIZE);
            let (n, d) = pair(t, &MF_MT_FRAME_RATE);
            let fps = if d == 0 { 0.0 } else { n as f64 / d as f64 };
            (sub, w, h, fps)
        }
    }

    unsafe fn activates(p: *mut Option<IMFActivate>, n: u32) -> Vec<IMFActivate> {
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

    #[cfg(test)]
    mod tests {
        #[test]
        fn fourcc_names() {
            assert_eq!(super::fourcc(&windows::Win32::Media::MediaFoundation::MFVideoFormat_MJPG), "MJPG");
            assert_eq!(super::fourcc(&windows::Win32::Media::MediaFoundation::MFVideoFormat_NV12), "NV12");
        }
    }
}
