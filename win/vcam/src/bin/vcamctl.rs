//! vcamctl: the engine side of the Round 2 Stage 0 virtual-camera probe (plans/R2-PLAN.md).
//!
//!   vcamctl run [--seconds N] [--out run.json]
//!       Registers the "deSpudder probe" virtual camera for this session, waits for the camera service to start it,
//!       then writes dummy NV12 frames (a moving grey bar plus the frame's own sample time stamped in the Y plane) at
//!       30 fps into the shared ring until the source signals Stop, the reads stop for 2 s, Ctrl+C or --seconds.
//!       Removes the camera on exit. Prints and saves counts and times only.
//!   vcamctl run --webcam [--device N] [--clean] ...  (Round 2 Stage A)
//!       The same, but the frames are the real webcam's (native NV12 1920x1080 30 fps, device N among the cameras that
//!       are not this probe), passed through unchanged. The webcam runs only while an app streams the probe camera. The
//!       sample time stamp is still drawn along the top edge so `consume` can check it; --clean leaves it out (then
//!       `consume` fails its stamp check by design). Frames go only to the camera's shared ring: nothing is saved.
//!   vcamctl run --webcam --enhance ...  (Round 3)
//!       The webcam's frames through the engine (clearvideo `Pipeline`, nets on the NPU, image work on the GPU the
//!       ring's textures live on) into the ring as BT.709 full-range NV12 (what the media type declares); no stamp.
//!       Needs the OpenVINO libraries on PATH and the prepared models (win/README.md, "Reference fixtures"). Reports
//!       the engine's wall ms per frame (webcam frame in, ring texture written) beside the run's other counts.
//!   vcamctl serve [--enhance] [--device N] [--out serve.json]
//!       Always on: `run --webcam --clean [--enhance]` with no time limit. The camera stays registered and listed; the
//!       webcam (and with --enhance the engine) runs only while an app streams it. If the webcam is busy (another app
//!       controls it) it is opened in Frame Server sharing mode when that app uses NV12 1080p30, else the app sees a
//!       plain grey frame and the webcam is retried every 2 s. Ends on Ctrl+C, closing the console or signing out.
//!   --backlight N (run --webcam, serve): sets the webcam's backlight compensation (VideoProcAmp) for each capture
//!       session and puts the old value back when the session ends.
//!   --tonemap S (with --enhance): local tone mapping at strength S in (0, 1] (bench chains.LocalTone): brings a
//!       bright window down and a dark room up, keeping detail and colour. Default off (B-w7, Liam's pick). `--tone-mid` keeps the
//!       midtones (a face, a normally lit room) at their level and moves only bright and dark areas.
//!   Live settings (M1): serve and run --enhance watch %APPDATA%\deSpudder\settings.txt (checked once a second) and
//!       apply it from the next frame, with no camera reload. Lines `key = value`, `#` comments; keys: `tonemap` (0
//!       off .. 1), `tone_mid` (true/false), `anchor_unclipped` (true/false: the highlight anchor ignores clipped
//!       pixels), `anchor_floor` (0..1, its darken floor; default 0.4). Command-line values apply where the file does not set the key; unknown keys are
//!       reported and ignored.
//!   vcamctl enum [--out enum.json]
//!       Lists the cameras an app would see the way Chromium enumerates them (Media Foundation video-capture sources,
//!       also with the sensor-camera category) and the device interfaces under each camera category. Run it while
//!       `run` is up, in the same user session, to see whether and how the probe camera is listed. Opens nothing.
//!   vcamctl consume [--gpu] [--frames N] [--out consume.json]
//!       Opens the probe camera like an app would (Source Reader, NV12 1080p30), reads N frames and checks that the
//!       sample time the engine stamped arrived unchanged. --gpu hands the reader a D3D11 device and passes only if
//!       DXGI (GPU) samples arrive. `run --cpu` makes the source use its CPU copy. `run --d3d-aware` makes the source report
//!       MF_SA_D3D11_AWARE (experiment: does Frame Server then call SetD3DManager?). `run --own-allocator [plain|keyed|nt|nt-nomutex]` makes the
//!       source allocate its own GPU samples on its device instead of Frame Server's system-memory ones (experiment). Saves counts and times only; no pixels are written anywhere.

#[cfg(not(windows))]
fn main() {
    eprintln!("vcamctl runs on Windows only");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    if let Err(er) = win::main() {
        eprintln!("error: {er}");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod win {
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};
    use clearvideo::settings::Settings;
    use vcamsrc::keyed_acquire;
    use vcamsrc::proto::*;
    use vcamsrc::sec::{Sa, current_user_sid};
    use windows::Win32::Foundation::*;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Media::MediaFoundation::*;
    use windows::Win32::Media::DirectShow::{
        CameraControl_Exposure, CameraControl_Flags_Auto, CameraControl_Flags_Manual, IAMCameraControl, IAMVideoProcAmp,
        VideoProcAmp_BacklightCompensation, VideoProcAmp_Flags_Auto, VideoProcAmp_Flags_Manual,
    };
    use windows::Win32::Media::KernelStreaming::{
        IKsControl, KSIDENTIFIER_0_0, KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY,
        KSPROPERTY_CAMERACONTROL_EXTENDED_EXPOSUREMODE, KSPROPERTY_CAMERACONTROL_EXTENDED_FACEDETECTION,
        KSPROPERTY_CAMERACONTROL_EXTENDED_ROI_ISPCONTROL, KSPROPERTY_CAMERACONTROL_S, KSPROPERTY_TYPE_GET,
        KSPROPERTY_TYPE_SET, PROPSETID_VIDCAP_CAMERACONTROL,
    };
    use windows::Win32::System::Com::*;
    use windows::Win32::System::Console::{STD_ERROR_HANDLE, SetConsoleCtrlHandler, SetStdHandle};
    use windows::Win32::System::Memory::*;
    use windows::Win32::System::RemoteDesktop::ProcessIdToSessionId;
    use windows::Win32::System::Threading::*;
    use windows::core::{BOOL, GUID, HSTRING, Interface, PCWSTR, Result};

    type Res<T> = std::result::Result<T, String>;

    fn arg<T: std::str::FromStr>(args: &[String], flag: &str) -> Res<Option<T>> {
        match args.iter().position(|a| a == flag) {
            None => Ok(None),
            Some(i) => args.get(i + 1).and_then(|v| v.parse().ok()).map(Some).ok_or(format!("{flag} needs a value")),
        }
    }

    pub fn main() -> Res<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok().map_err(|e| e.to_string())?;
            MFStartup(MF_VERSION, MFSTARTUP_FULL).map_err(|e| e.to_string())?;
        }
        // snap's --out is its picture folder, not the JSON file
        let out: Option<String> = if args.first().is_some_and(|a| a == "snap") { None } else { arg(&args, "--out")? };
        let (json, code) = match args.first().map(String::as_str).filter(|_| !args.iter().any(|a| a == "--help" || a == "-h")) {
            Some("run") | Some("serve") if arg::<i32>(&args, "--backlight")?.is_some_and(|b| b < 0) => {
                return Err("--backlight takes a value of 0 or more (the webcam's range: mftool controls)".into());
            }
            Some("run") | Some("serve") if arg::<f32>(&args, "--tonemap")?.is_some_and(|s| !(s > 0.0 && s <= 1.0)) => {
                return Err("--tonemap takes a strength in (0, 1]".into());
            }
            Some("run") | Some("serve") if args.iter().any(|a| a == "--tonemap") && !args.iter().any(|a| a == "--enhance") => {
                return Err("--tonemap is an engine stage: it needs --enhance".into());
            }
            Some("run") | Some("serve") if args.iter().any(|a| a == "--tone-mid") && !args.iter().any(|a| a == "--tonemap") => {
                return Err("--tone-mid goes with --tonemap S".into());
            }
            Some("run") => {
                BACKLIGHT.store(arg(&args, "--backlight")?.unwrap_or(-1), Ordering::Relaxed);
                // default: B-w7, Liam's pick (no tone map); --tonemap S sets it, mid only with --tone-mid
                let tm = arg::<f32>(&args, "--tonemap")?;
                TONEMAP_START.store(tm.unwrap_or(clearvideo::settings::TONEMAP).to_bits(), Ordering::Relaxed);
                TONE_MID_START.store((tm.is_none() && clearvideo::settings::TONE_MID) || args.iter().any(|a| a == "--tone-mid"), Ordering::Relaxed);
                // the JSON keys report the start values until the first settings read
                TONEMAP.store(TONEMAP_START.load(Ordering::Relaxed), Ordering::Relaxed);
                TONE_MID.store(TONE_MID_START.load(Ordering::Relaxed), Ordering::Relaxed);
                let has = |f: &str| args.iter().any(|a| a == f);
                if has("--own-allocator") && (has("--cpu") || has("--d3d-aware")) {
                    return Err("--own-allocator makes its own GPU samples: it does not combine with --cpu or --d3d-aware".into());
                }
                let webcam = has("--webcam").then(|| arg(&args, "--device").map(|d| (d.unwrap_or(0), has("--clean")))).transpose()?;
                // --own-allocator [plain|keyed|nt|nt-nomutex]: which shared textures the source's own samples use (plain if bare)
                let own = match args.iter().position(|a| a == "--own-allocator") {
                    None => 0,
                    Some(i) => match args.get(i + 1).map(String::as_str) {
                        Some("keyed") => 2,
                        Some("nt") => 3,
                        Some("nt-nomutex") => 4,
                        Some("plain") | None => 1,
                        Some(v) if v.starts_with("--") => 1,
                        Some(v) => return Err(format!("--own-allocator {v}: expected plain, keyed, nt or nt-nomutex")),
                    },
                };
                let enhance = has("--enhance");
                if enhance && webcam.is_none() {
                    return Err("--enhance processes the webcam's frames: it needs --webcam".into());
                }
                (run(arg(&args, "--seconds")?, has("--cpu"), (has("--d3d-aware"), own), webcam, enhance, false)?, 0)
            }
            // Always on: the camera stays listed until Ctrl+C or sign-out; webcam and NPU work only while an app streams.
            Some("serve") => {
                BACKLIGHT.store(arg(&args, "--backlight")?.unwrap_or(-1), Ordering::Relaxed);
                // default: B-w7, Liam's pick (no tone map); --tonemap S sets it, mid only with --tone-mid
                let tm = arg::<f32>(&args, "--tonemap")?;
                TONEMAP_START.store(tm.unwrap_or(clearvideo::settings::TONEMAP).to_bits(), Ordering::Relaxed);
                TONE_MID_START.store((tm.is_none() && clearvideo::settings::TONE_MID) || args.iter().any(|a| a == "--tone-mid"), Ordering::Relaxed);
                // the JSON keys report the start values until the first settings read
                TONEMAP.store(TONEMAP_START.load(Ordering::Relaxed), Ordering::Relaxed);
                TONE_MID.store(TONE_MID_START.load(Ordering::Relaxed), Ordering::Relaxed);
                let has = |f: &str| args.iter().any(|a| a == f);
                if has("--log") {
                    start_log();
                }
                // a fresh process started by one whose NPU stayed down: the camera is free once that one has gone
                if let Some(pid) = arg::<u32>(&args, "--wait-pid")? {
                    eprintln!("{} serve: waiting for the previous engine (pid {pid}) to exit", utc_now());
                    unsafe {
                        if let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
                            WaitForSingleObject(h, 30_000);
                            let _ = CloseHandle(h);
                        }
                    }
                }
                let webcam = Some((arg(&args, "--device")?.unwrap_or(0), true));
                (run(None, false, (false, 0), webcam, has("--enhance"), true)?, 0)
            }
            Some("enum") => (enumerate()?, 0),
            Some("set") => (live_set(&args[1..])?, 0),
            Some("preset") => (live_preset(args.get(1).ok_or("preset NAME")?)?, 0),
            Some("cycle") => (live_cycle(args.get(1).ok_or("cycle a,b,c [--secs 6] [--rounds 2]")?, arg(&args, "--secs")?.unwrap_or(6.0), arg(&args, "--rounds")?.unwrap_or(2))?, 0),
            Some("snap") => (snap(arg(&args, "--presets")?, arg(&args, "--out")?, args.iter().any(|a| a == "--no-live"))?, 0),
            Some("restore-camera") => (restore_camera(arg(&args, "--device")?.unwrap_or(0))?, 0),
            Some("consume") => consume(args.iter().any(|a| a == "--gpu"), arg(&args, "--frames")?.unwrap_or(300))?,
            _ => return Err("usage: vcamctl run [--seconds N] [--cpu] [--d3d-aware] [--own-allocator [plain|keyed|nt|nt-nomutex]] [--webcam [--device N] [--clean] [--enhance [--tonemap S [--tone-mid]]] [--backlight N]] [--out f.json] | consume [--gpu] [--frames N] [--out f.json] | serve [--enhance [--tonemap S [--tone-mid]]] [--device N] [--backlight N] [--log] [--out f.json] | enum [--out f.json] | restore-camera [--device N] | set key=value ... | preset NAME | cycle a,b,c [--secs 6] [--rounds 2] | snap [--presets a,b,c] [--no-live] [--out DIR]".into()),
        };
        let text = serde_like(&json);
        println!("{text}");
        if let Some(p) = out {
            std::fs::write(&p, text + "\n").map_err(|e| format!("{p}: {e}"))?;
        }
        std::process::exit(code)
    }

    /// What an app enumerating cameras sees, the way Chromium does (MFEnumDeviceSources with the video-capture source
    /// type, then the same with the sensor-camera category), plus the device interfaces registered under each camera
    /// category. Names and interface paths only: nothing is opened.
    fn enumerate() -> Res<Vec<(&'static str, String)>> {
        use windows::Win32::Devices::DeviceAndDriverInstallation::*;
        use windows::Win32::Media::KernelStreaming::*;
        let list = |v: Vec<String>| format!("[{}]", v.iter().map(|s| q(s)).collect::<Vec<_>>().join(", "));
        let mf = |sensor: bool| -> Res<Vec<String>> {
            unsafe {
                let mut a = None;
                MFCreateAttributes(&mut a, 2).map_err(|e| e.to_string())?;
                let a = a.unwrap();
                a.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID).map_err(|e| e.to_string())?;
                if sensor {
                    a.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_CATEGORY, &KSCATEGORY_SENSOR_CAMERA).map_err(|e| e.to_string())?;
                }
                let (mut p, mut n) = (core::ptr::null_mut(), 0u32);
                MFEnumDeviceSources(&a, &mut p, &mut n).map_err(|e| e.to_string())?;
                let mut out = vec![];
                for i in 0..n as usize {
                    if let Some(d) = (*p.add(i)).take() {
                        let get = |k: &GUID| {
                            let (mut w, mut len) = (windows::core::PWSTR::null(), 0);
                            d.GetAllocatedString(k, &mut w, &mut len).ok().map(|_| {
                                let s = w.to_string().unwrap_or_default();
                                CoTaskMemFree(Some(w.0 as *const _));
                                s
                            })
                        };
                        let name = get(&MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).unwrap_or_else(|| "(no friendly name)".into());
                        let link = get(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK).unwrap_or_else(|| "(no symbolic link)".into());
                        out.push(format!("{name} | {link}"));
                    }
                }
                CoTaskMemFree(Some(p as *const _));
                Ok(out)
            }
        };
        let iface = |cat: &GUID| -> Vec<String> {
            unsafe {
                // A device can arrive between the two calls (CR_BUFFER_SMALL): try a few times.
                let mut last = CR_SUCCESS;
                for _ in 0..3 {
                    let mut len = 0u32;
                    let r = CM_Get_Device_Interface_List_SizeW(&mut len, cat, PCWSTR::null(), CM_GET_DEVICE_INTERFACE_LIST_PRESENT);
                    if r != CR_SUCCESS {
                        return vec![format!("(size query failed: CONFIGRET {})", r.0)];
                    }
                    let mut buf = vec![0u16; len as usize];
                    last = CM_Get_Device_Interface_ListW(cat, PCWSTR::null(), &mut buf, CM_GET_DEVICE_INTERFACE_LIST_PRESENT);
                    if last == CR_SUCCESS {
                        return buf.split(|&c| c == 0).filter(|w| !w.is_empty()).map(String::from_utf16_lossy).collect();
                    }
                }
                vec![format!("(list query failed: CONFIGRET {})", last.0)]
            }
        };
        let (vidcap, sensor) = (mf(false)?, mf(true)?);
        let ours = |v: &[String]| v.iter().any(|s| s.starts_with(FRIENDLY_NAME));
        eprintln!("MF video-capture sources: {} (ours listed: {}); with the sensor-camera category: {} (ours: {})",
                  vidcap.len(), ours(&vidcap), sensor.len(), ours(&sensor));
        Ok(vec![
            ("probe_listed_mf", ours(&vidcap).to_string()),
            ("probe_listed_mf_sensor_category", ours(&sensor).to_string()),
            ("mf_vidcap", list(vidcap)),
            ("mf_vidcap_sensor_category", list(sensor)),
            ("ifaces_video_camera", list(iface(&KSCATEGORY_VIDEO_CAMERA))),
            ("ifaces_video", list(iface(&KSCATEGORY_VIDEO))),
            ("ifaces_capture", list(iface(&KSCATEGORY_CAPTURE))),
            ("ifaces_sensor_camera", list(iface(&KSCATEGORY_SENSOR_CAMERA))),
        ])
    }

    /// Flat key/value results; values are already JSON (numbers, strings in quotes, booleans).
    fn serde_like(kv: &[(&str, String)]) -> String {
        let body: Vec<String> = kv.iter().map(|(k, v)| format!("  \"{k}\": {v}")).collect();
        format!("{{\n{}\n}}", body.join(",\n"))
    }
    fn q(s: &str) -> String {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Median and 95th percentile of successive differences (ms), and their count.
    fn intervals(times_100ns: &[i64]) -> (f64, f64, usize) {
        let mut d: Vec<f64> = times_100ns.windows(2).map(|w| (w[1] - w[0]) as f64 / 1e4).collect();
        if d.is_empty() {
            return (0.0, 0.0, 0);
        }
        d.sort_by(f64::total_cmp);
        (d[d.len() / 2], d[(d.len() * 95 / 100).min(d.len() - 1)], d.len())
    }

    // ------------------------------------------------------------ run (engine side)

    static mut QUIT: HANDLE = HANDLE(core::ptr::null_mut());
    /// Set once `run` has removed the camera, so a close or sign-out waits for that before the process is ended.
    static mut DONE: HANDLE = HANDLE(core::ptr::null_mut());
    extern "system" fn on_ctrl(kind: u32) -> BOOL {
        unsafe {
            let ok = SetEvent(QUIT).is_ok();
            // CTRL_CLOSE_EVENT (2), CTRL_LOGOFF_EVENT (5), CTRL_SHUTDOWN_EVENT (6): Windows ends the process when this
            // returns, so give the loop up to 4 s to release the webcam and remove the camera.
            let done = DONE;
            if kind >= 2 && !done.is_invalid() {
                let _ = WaitForSingleObject(done, 4000);
            }
            ok.into()
        }
    }

    /// What the camera service made for one streaming session, opened by the engine.
    struct Opened {
        section: HANDLE,
        view: MEMORY_MAPPED_VIEW_ADDRESS,
        frame_evt: HANDLE,
        tex: Vec<ID3D11Texture2D>,
        /// The same textures imported into the engine's Vulkan device (--enhance), by name.
        ext: Vec<cv_gpu::ExtNv12>,
        ctx: ID3D11DeviceContext,
        /// The source's counters when this engine opened the ring (they run on across a pause/resume or stale close).
        base: [u64; 5],
    }
    impl Opened {
        fn hdr(&self) -> &Header {
            unsafe { &*(self.view.Value as *const Header) }
        }
        unsafe fn open(suffix: &str, dev: &ID3D11Device1, ctx: &ID3D11DeviceContext, gpu: Option<&cv_gpu::Gpu>) -> Res<Opened> {
            unsafe {
                let n = wide(&name(suffix, "section"));
                let section = OpenFileMappingW(FILE_MAP_ALL_ACCESS.0, false, PCWSTR(n.as_ptr())).map_err(|e| format!("open section: {e}"))?;
                let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, SECTION_BYTES);
                let mut o = Opened { section, view, frame_evt: HANDLE::default(), tex: vec![], ext: vec![], ctx: ctx.clone(), base: [0; 5] };
                if view.Value.is_null() {
                    return Err("map section failed".into());
                }
                let h = o.hdr();
                if h.magic.load(Ordering::Acquire) != MAGIC || h.version.load(Ordering::Relaxed) != VERSION {
                    return Err("section magic/version mismatch".into());
                }
                h.engine_pid.store(std::process::id(), Ordering::Relaxed);
                let base = [
                    h.read_count.load(Ordering::Acquire),
                    h.gpu_samples.load(Ordering::Relaxed),
                    h.cpu_samples.load(Ordering::Relaxed),
                    h.newer_skips.load(Ordering::Relaxed),
                    h.deliver_fails.load(Ordering::Relaxed),
                ];
                o.base = base;
                let n = wide(&name(suffix, "frame"));
                o.frame_evt = OpenEventW(EVENT_MODIFY_STATE, false, PCWSTR(n.as_ptr())).map_err(|e| format!("open frame event: {e}"))?;
                for i in 0..RING {
                    let n = wide(&tex_name(suffix, i));
                    let t: ID3D11Texture2D = dev
                        .OpenSharedResourceByName(PCWSTR(n.as_ptr()), (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0)
                        .map_err(|e| format!("open texture {i}: {e}"))?;
                    o.tex.push(t);
                    if let Some(g) = gpu {
                        o.ext.push(g.import_nv12(W, H, cv_gpu::Shared::Name(&n), true).map_err(|e| format!("import texture {i}: {e:#}"))?);
                    }
                }
                Ok(o)
            }
        }
    }
    impl Drop for Opened {
        fn drop(&mut self) {
            unsafe {
                // Let go of the textures now, so the source's next session can reuse their names at once.
                self.ext.clear();
                self.tex.clear();
                self.ctx.ClearState();
                self.ctx.Flush();
                if !self.view.Value.is_null() {
                    let _ = UnmapViewOfFile(self.view);
                }
                for h in [self.frame_evt, self.section] {
                    if !h.is_invalid() {
                        let _ = CloseHandle(h);
                    }
                }
            }
        }
    }

    /// `webcam`: Some((device, clean)) for Stage A (the real webcam's frames), None for the dummy frames.
    /// `exp`: the GPU-path experiments (--d3d-aware, --own-allocator).
    fn run(seconds: Option<f64>, cpu: bool, exp: (bool, u32), webcam: Option<(usize, bool)>, enhance: bool, serve: bool) -> Res<Vec<(&'static str, String)>> {
        unsafe { run_inner(seconds, cpu, exp, webcam, enhance, serve).map_err(|e| e.to_string()) }
    }

    unsafe fn run_inner(seconds: Option<f64>, cpu: bool, (d3d_aware, own_alloc): (bool, u32), webcam: Option<(usize, bool)>, enhance: bool, serve: bool) -> std::result::Result<Vec<(&'static str, String)>, String> {
        unsafe {
            let suffix = format!("{:016x}", {
                let mut g = GUID::new().map_err(|e| e.to_string())?.to_u128();
                g ^= g >> 64;
                g as u64
            });
            let sid = current_user_sid().map_err(|e| e.to_string())?;
            let mut session = 0u32;
            ProcessIdToSessionId(std::process::id(), &mut session).map_err(|e| e.to_string())?;
            let sa = Sa::for_user(&sid, false).map_err(|e| e.to_string())?;
            let mk = |what: &str| -> Res<HANDLE> {
                let n = wide(&name(&suffix, what));
                let h = CreateEventW(Some(&sa.sa), false, false, PCWSTR(n.as_ptr())).map_err(|e| format!("create {what} event: {e}"))?;
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    return Err(format!("{what} event already exists"));
                }
                Ok(h)
            };
            let start_evt = mk("start")?;
            let stop_evt = mk("stop")?;
            QUIT = CreateEventW(None, true, false, None).map_err(|e| e.to_string())?;
            DONE = CreateEventW(None, true, false, None).map_err(|e| e.to_string())?;
            let _ = SetConsoleCtrlHandler(Some(on_ctrl), true);
            let timer = CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0).map_err(|e| e.to_string())?;

            // The engine's D3D11 device: it writes the dummy frames through a staging texture into the shared ring.
            let mut dev = None;
            let mut ctx = None;
            D3D11CreateDevice(None, D3D_DRIVER_TYPE_HARDWARE, HMODULE::default(), D3D11_CREATE_DEVICE_BGRA_SUPPORT, Some(&[D3D_FEATURE_LEVEL_11_1]), D3D11_SDK_VERSION, Some(&mut dev), None, Some(&mut ctx))
                .map_err(|e| e.to_string())?;
            let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
            let dev1: ID3D11Device1 = dev.cast().map_err(|e| e.to_string())?;
            let td = D3D11_TEXTURE2D_DESC {
                Width: W,
                Height: H,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            dev.CreateTexture2D(&td, None, Some(&mut staging)).map_err(|e| e.to_string())?;
            let staging = staging.unwrap();
            // Round 3: the engine on the adapter the ring's textures live on.
            // Made at the first Start and kept (later sessions start at once); the NPU idles between sessions.
            let mut engine: Option<Engine> = None;
            let (hi, lo) = luid(&dev).ok_or("no adapter LUID for the D3D11 device")?;
            let mut adapter = [0u8; 8];
            adapter[..4].copy_from_slice(&lo.to_le_bytes());
            adapter[4..].copy_from_slice(&hi.to_le_bytes());
            let mut retry_at = Instant::now();

            let cam = MFCreateVirtualCamera(
                MFVirtualCameraType_SoftwareCameraSource,
                MFVirtualCameraLifetime_Session,
                MFVirtualCameraAccess_CurrentUser,
                &HSTRING::from(FRIENDLY_NAME),
                &HSTRING::from(format!("{{{:?}}}", GUID::from_u128(CLSID_VCAM))),
                None,
            )
            .map_err(|e| format!("MFCreateVirtualCamera: {e}"))?;
            // Two ways to pass the config; the source logs which one reached it (a Stage 0 question).
            cam.SetString(&GUID::from_u128(ATTR_SUFFIX), &HSTRING::from(&suffix)).map_err(|e| e.to_string())?;
            cam.SetString(&GUID::from_u128(ATTR_SID), &HSTRING::from(&sid)).map_err(|e| e.to_string())?;
            cam.SetUINT32(&GUID::from_u128(ATTR_SESSION), session).map_err(|e| e.to_string())?;
            cam.SetUINT32(&GUID::from_u128(ATTR_FORCE_CPU), cpu as u32).map_err(|e| e.to_string())?;
            cam.SetUINT32(&GUID::from_u128(ATTR_D3D_AWARE), d3d_aware as u32).map_err(|e| e.to_string())?;
            if own_alloc != 0 {
                cam.SetUINT32(&GUID::from_u128(ATTR_OWN_ALLOC), own_alloc).map_err(|e| e.to_string())?;
            }
            // No AddProperty route: it needs an administrator caller (Microsoft docs), so it was refused (Access denied) on the laptop.
            cam.Start(None).map_err(|e| format!("IMFVirtualCamera::Start: {e}"))?;
            eprintln!("camera \"{FRIENDLY_NAME}\" registered (suffix {suffix}); waiting for an app to open it. Ctrl+C ends.");

            let t0 = Instant::now();
            let deadline = seconds.map(Duration::from_secs_f64);
            let (mut starts, mut stops, mut stale_closes, mut frames, mut open_errors) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let (mut reads_total, mut gpu_total, mut cpu_total) = (0u64, 0u64, 0u64);
            let mut matched_reads = 0u64; // reads whose sample time equals a time this engine stamped
            let mut written: Vec<i64> = vec![];
            let mut opened: Option<Opened> = None;
            let mut last_reads = (0u64, Instant::now());
            let mut next = MFGetSystemTime();
            let mut seq = 0u64;
            let mut end_reason = "ctrl+c";
            // serve: when the source stopped with the NPU still down (a fresh engine process after 15 s idle)
            let mut npu_stop_at: Option<Instant> = None;
            let mut skipped = 0u64;
            // Stage A: the webcam capture for the current streaming session, what it delivered, and the delay from a
            // frame's arrival to its write into the ring.
            let mut cap: Option<Capture> = None;
            let (mut cams, mut cam_used, mut superseded) = (CamStats::default(), 0u64, 0u64);
            let mut to_ring: Vec<i64> = vec![];
            let mut last_tick = Instant::now();

            let unsent = core::cell::Cell::new([0u64; 2]); // source: newer-frame skips, failed deliveries
            let close = |o: Option<Opened>, reads: &mut u64, gpu: &mut u64, cpu: &mut u64, matched: &mut u64, written: &[i64]| {
                if let Some(o) = o {
                    let h = o.hdr();
                    let [a, b] = unsent.get();
                    unsent.set([
                        a + h.newer_skips.load(Ordering::Relaxed) - o.base[3],
                        b + h.deliver_fails.load(Ordering::Relaxed) - o.base[4],
                    ]);
                    let r = h.read_count.load(Ordering::Acquire);
                    *reads += r - o.base[0];
                    *gpu += h.gpu_samples.load(Ordering::Relaxed) - o.base[1];
                    *cpu += h.cpu_samples.load(Ordering::Relaxed) - o.base[2];
                    let last = h.last_read_time.load(Ordering::Acquire);
                    if r > o.base[0] && written.contains(&last) {
                        *matched += 1;
                    }
                }
            };

            loop {
                if let Some(d) = deadline
                    && t0.elapsed() >= d
                {
                    end_reason = "seconds";
                    break;
                }
                // Not streaming: no frame timer, only a 1 s wake for the deadline.
                let due = if opened.is_some() && (webcam.is_none() || cap.is_none()) { -((next - MFGetSystemTime()).max(1)) } else { -10_000_000 };
                if cap.is_none() {
                    SetWaitableTimer(timer, &due, 0, None, None, false).map_err(|e| e.to_string())?;
                }
                // With the webcam, a frame's arrival paces the writes instead of the timer.
                let tick = cap.as_ref().map_or(timer, |c| c.evt);
                // Stop before Start: when an app closes and reopens fast, both are set, and the old Stop must not close
                // the new session.
                let w = WaitForMultipleObjects(&[QUIT, stop_evt, start_evt, tick], false, 1000);
                if w.0 != 0 && w.0 != 2 && opened.is_none() && npu_stop_at.is_some_and(|s| s.elapsed() >= Duration::from_secs(15)) {
                    npu_stop_at = None;
                    match respawn() {
                        Ok(pid) => {
                            eprintln!("{} engine: the NPU stayed down; started a fresh engine (pid {pid}) and exiting", utc_now());
                            end_reason = "restarted for the NPU";
                            break;
                        }
                        Err(e) => eprintln!("{} engine: could not start a fresh engine: {e}", utc_now()),
                    }
                }
                match w.0 {
                    0 => break,
                    2 => {
                        starts += 1;
                        close(opened.take(), &mut reads_total, &mut gpu_total, &mut cpu_total, &mut matched_reads, &written);
                        // The webcam first, so the ring is held only once frames can flow (the source refuses a new
                        // session while the old names are open); a capture still running (a resume) is kept.
                        if let Some((d, _)) = webcam
                            && !cap.as_ref().is_some_and(|c| c.alive.load(Ordering::Acquire))
                        {
                            end_capture(&mut cap, &mut cams);
                            match open_webcam(d, serve) {
                                Ok(c) => {
                                    cam_used = 0;
                                    cap = Some(c);
                                }
                                Err(er) if serve => {
                                    eprintln!("webcam: {er}; showing the busy frame, retrying every 2 s");
                                    retry_at = Instant::now() + Duration::from_secs(2);
                                }
                                Err(er) => {
                                    end_reason = "webcam failed";
                                    eprintln!("webcam: {er}");
                                    break;
                                }
                            }
                        }
                        if enhance && webcam.is_some() && engine.is_none() {
                            match Engine::new(adapter) {
                                Ok(e) => engine = Some(e),
                                // serve: the webcam passes through this call; the next start tries again
                                Err(e) if serve => eprintln!("{} engine: {e:#}; passing the webcam through", utc_now()),
                                Err(e) => Err(format!("engine: {e:#}"))?,
                            }
                        }
                        match Opened::open(&suffix, &dev1, &ctx, engine.as_ref().map(|e| &e.gpu)) {
                            Ok(o) => {
                                eprintln!("source started streaming (service pid {})", o.hdr().service_pid.load(Ordering::Relaxed));
                                last_reads = (0, Instant::now());
                                seq = 0;
                                next = MFGetSystemTime();
                                opened = Some(o);
                                npu_stop_at = None;
                            }
                            Err(er) => {
                                open_errors += 1;
                                eprintln!("could not open the source's objects: {er}");
                                end_capture(&mut cap, &mut cams); // the webcam stays off while nothing streams
                            }
                        }
                    }
                    1 => {
                        stops += 1;
                        eprintln!("source stopped");
                        close(opened.take(), &mut reads_total, &mut gpu_total, &mut cpu_total, &mut matched_reads, &written);
                        end_capture(&mut cap, &mut cams);
                        // The NPU stayed lost through the call: a reopen in this process has never brought it back
                        // (RC1), a fresh process did. Between calls, so no app loses the camera mid-call.
                        // Only once nothing has streamed for 15 s: video off and on again in a call stops the source too.
                        if serve && engine.as_ref().is_some_and(|e| e.pipe.npu_down()) {
                            npu_stop_at = Some(Instant::now());
                        }
                    }
                    3 => {
                        next += FRAME_100NS;
                        if cap.as_ref().is_some_and(|c| !c.alive.load(Ordering::Acquire)) {
                            end_capture(&mut cap, &mut cams); // prints why
                            if !serve {
                                end_reason = "webcam failed";
                                break;
                            }
                            retry_at = Instant::now() + Duration::from_secs(2);
                        }
                        // serve: the webcam was busy or lost while an app streams; try it again every 2 s.
                        if let Some((d, _)) = webcam.filter(|_| serve && cap.is_none() && opened.is_some() && Instant::now() >= retry_at) {
                            match open_webcam(d, true) {
                                Ok(c) => {
                                    cam_used = 0;
                                    cap = Some(c);
                                }
                                Err(_) => retry_at = Instant::now() + Duration::from_secs(2),
                            }
                        }
                        let Some(o) = opened.as_ref() else { continue };
                        // Liveness: no reads for 2 s means the source is gone without a Stop. A webcam stall offers the
                        // source nothing to read, so the 2 s count from the first frame after one.
                        let r = o.hdr().read_count.load(Ordering::Acquire);
                        if last_tick.elapsed() > Duration::from_secs(1) {
                            last_reads = (r, Instant::now());
                        }
                        last_tick = Instant::now();
                        if r != last_reads.0 {
                            last_reads = (r, Instant::now());
                        } else if seq > 0 && last_reads.1.elapsed() > Duration::from_secs(2) {
                            stale_closes += 1;
                            eprintln!("no reads for 2 s: closing the shared objects");
                            close(opened.take(), &mut reads_total, &mut gpu_total, &mut cpu_total, &mut matched_reads, &written);
                            end_capture(&mut cap, &mut cams);
                            if serve && engine.as_ref().is_some_and(|e| e.pipe.npu_down()) {
                                npu_stop_at = Some(Instant::now());
                            }
                            continue;
                        }
                        let (time, wrote) = match (&cap, webcam) {
                            // Stage A: the newest webcam frame, once; its time is its arrival here (MF system time).
                            (Some(c), Some((_, clean))) => {
                                // Take the sample out so the capture thread is never held up by our write.
                                let (time, smp, spitch, yuv) = {
                                    let mut l = c.latest.lock().unwrap_or_else(|p| p.into_inner());
                                    if l.n == cam_used {
                                        continue;
                                    }
                                    superseded += l.n.saturating_sub(cam_used + 1); // arrived, replaced before a write
                                    cam_used = l.n;
                                    (l.time, l.sample.take(), l.pitch, l.yuv)
                                };
                                let Some(smp) = smp else { continue };
                                if let Some(e) = engine.as_mut() {
                                    let r = match e.settings() {
                                        Some(label) => write_frame(&ctx, &staging, o, time, |y, pitch| {
                                            card(y, pitch, label);
                                            Ok(())
                                        }),
                                        None => e.frame(o, &smp.0, spitch, yuv, time).map_err(|er| format!("engine: {er:#}")),
                                    };
                                    (time, r)
                                } else {
                                let r = write_frame(&ctx, &staging, o, time, |y, pitch| {
                                    copy_sample(&smp.0, spitch, y, pitch)?;
                                    if !clean {
                                        stamp(y, pitch, time);
                                    }
                                    Ok(())
                                });
                                (time, r)
                                }
                            }
                            _ => {
                                let time = MFGetSystemTime();
                                (time, write_frame(&ctx, &staging, o, time, |y, pitch| {
                                    if webcam.is_some() {
                                        busy(y, pitch); // serve: no webcam frame to show
                                    } else {
                                        dummy(y, pitch, seq, time);
                                    }
                                    Ok(())
                                }))
                            }
                        };
                        match wrote {
                            Ok(true) => {
                                if webcam.is_some() && to_ring.len() < 1_000_000 {
                                    to_ring.push(MFGetSystemTime() - time);
                                }
                            }
                            Ok(false) => {
                                skipped += 1; // the source held the slot: drop this frame, keep going
                                continue;
                            }
                            Err(er) => return Err(er),
                        }
                        seq += 1;
                        frames += 1;
                        if written.len() < 1_000_000 {
                            written.push(time);
                        }
                    }
                    0x102 => {} // WAIT_TIMEOUT: check the deadline again
                    _ => return Err(format!("wait failed: {:?}", GetLastError())),
                }
            }
            close(opened.take(), &mut reads_total, &mut gpu_total, &mut cpu_total, &mut matched_reads, &written);
            end_capture(&mut cap, &mut cams);
            let removed = cam.Remove().map(|_| true).unwrap_or_else(|e| {
                eprintln!("IMFVirtualCamera::Remove: {e}");
                false
            });
            let _ = cam.Shutdown();
            let _ = SetEvent(DONE);
            for h in [start_evt, stop_evt, timer, QUIT] {
                let _ = CloseHandle(h);
            }
            let (med, p95, n) = intervals(&written);
            Ok(vec![
                ("mode", q(if serve { "serve" } else { "run" })),
                ("end_reason", q(end_reason)),
                ("enhance", enhance.to_string()),
                ("enhance_adapter", engine.as_ref().map_or("null".into(), |e| q(e.gpu.name()))),
                ("enhance_tonemap", format!("{}", f32::from_bits(TONEMAP.load(Ordering::Relaxed)))),
                ("enhance_tone_mid", TONE_MID.load(Ordering::Relaxed).to_string()),
                ("enhance_frame_median_ms", engine.as_mut().map_or("null".into(), |e| format!("{:.3}", e.quantile(0.5)))),
                ("enhance_frame_p95_ms", engine.as_mut().map_or("null".into(), |e| format!("{:.3}", e.quantile(0.95)))),
                ("enhance_gpu_submissions_per_frame", engine.as_ref().map_or("null".into(), |e| format!("{:.2}", (e.gpu.submissions() - e.setup_submits.unwrap_or(0)) as f64 / e.ms.len().max(1) as f64))),
                ("enhance_clip_pct_in_median_p95", engine.as_mut().map_or("null".into(), |e| Engine::spread(&mut e.clip[0]))),
                ("enhance_clip_pct_out_median_p95", engine.as_mut().map_or("null".into(), |e| Engine::spread(&mut e.clip[1]))),
                ("enhance_face_y_in_median_p95", engine.as_mut().map_or("null".into(), |e| Engine::spread(&mut e.face_y[0]))),
                ("enhance_face_y_out_median_p95", engine.as_mut().map_or("null".into(), |e| Engine::spread(&mut e.face_y[1]))),
                ("enhance_npu_down_at_end", engine.as_ref().map_or("null".into(), |e| e.pipe.npu_down().to_string())),
                ("wall_s", format!("{:.3}", t0.elapsed().as_secs_f64())),
                ("session", session.to_string()),
                ("source_starts", starts.to_string()),
                ("source_stops", stops.to_string()),
                ("open_errors", open_errors.to_string()),
                ("stale_closes", stale_closes.to_string()),
                ("force_cpu", cpu.to_string()),
                ("d3d_aware", d3d_aware.to_string()),
                ("own_allocator", q(["off", "plain", "keyed", "nt", "nt-nomutex"][own_alloc as usize])),
                ("frames_from", q(if webcam.is_some() { "webcam" } else { "dummy" })),
                ("webcam", q(&cams.name)),
                ("webcam_clean", webcam.is_some_and(|w| w.1).to_string()),
                ("webcam_buffer_layout", q(&cams.layout)),
                ("webcam_frames_captured", cams.frames.to_string()),
                // captured = written + superseded (a newer one came before the write, which includes frames that came
                // before the ring opened) + slot busy + this rest: arrived after the last write. Signed, as above.
                ("webcam_frames_superseded", superseded.to_string()),
                ("webcam_frames_not_written_other", if webcam.is_some() {
                    (cams.frames as i64 - (frames + superseded + skipped) as i64).to_string()
                } else {
                    "null".into()
                }),
                ("webcam_samples_with_capture_time", cams.with_capture_time.to_string()),
                ("webcam_capture_to_arrival_median_ms", {
                    cams.delays.sort_unstable();
                    cams.delays.get(cams.delays.len() / 2).map_or("null".into(), |&v| format!("{:.3}", v as f64 / 1e4))
                }),
                ("cpu_percent_of_one_core", format!("{:.2}", cpu_pct(t0.elapsed().as_secs_f64()))),
                ("arrival_to_ring_median_ms", format!("{:.3}", {
                    to_ring.sort_unstable();
                    to_ring.get(to_ring.len() / 2).map_or(0.0, |&v| v as f64 / 1e4)
                })),
                ("arrival_to_ring_p99_ms", format!("{:.3}", { // to_ring was sorted by the median entry just above
                    to_ring.get((to_ring.len() * 99 / 100).min(to_ring.len().saturating_sub(1))).map_or(0.0, |&v| v as f64 / 1e4)
                })),
                ("frames_written", frames.to_string()),
                ("frames_skipped_slot_busy", skipped.to_string()),
                ("write_interval_median_ms", format!("{med:.3}")),
                ("write_interval_p95_ms", format!("{p95:.3}")),
                ("frames_never_sent_newer_was_ready", unsent.get()[0].to_string()),
                ("frames_never_sent_delivery_failed", unsent.get()[1].to_string()),
                // written = read + skipped + failed + this rest: written after the app's last request (still in the
                // ring at Stop). Signed, so an accounting overshoot shows as a negative number.
                ("frames_written_unread_at_stop", (frames as i64 - (reads_total + unsent.get()[0] + unsent.get()[1]) as i64).to_string()),
                ("write_intervals", n.to_string()),
                ("source_reads", reads_total.to_string()),
                ("source_gpu_samples", gpu_total.to_string()),
                ("source_cpu_samples", cpu_total.to_string()),
                ("sessions_last_read_time_matched", matched_reads.to_string()),
                ("camera_removed", removed.to_string()),
            ])
        }
    }

    /// A device's adapter LUID as (high, low), to compare with the source's in vcamsrc.log.
    fn luid(d: &ID3D11Device) -> Option<(i32, u32)> {
        unsafe { d.cast::<IDXGIDevice>().and_then(|g| g.GetAdapter()).and_then(|a| a.GetDesc()).map(|d| (d.AdapterLuid.HighPart, d.AdapterLuid.LowPart)).ok() }
    }

    /// This process's user + kernel CPU time over `wall_s`, as a percentage of one core.
    fn cpu_pct(wall_s: f64) -> f64 {
        let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 / 1e7;
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) }.map_or(0.0, |_| (ft(k) + ft(u)) / wall_s.max(1e-9) * 100.0)
    }

    /// The frame shown while the webcam is busy (another app holds it) or lost: plain dark grey, no captured image.
    fn busy(y: &mut [u8], pitch: usize) {
        let h = H as usize;
        y[..pitch * h].fill(40);
        y[pitch * h..].fill(128);
    }

    /// A settings title card: `label` in large white capitals, centred on dark grey (lower case shows as capitals;
    /// characters the font lacks show as spaces).
    fn card(y: &mut [u8], pitch: usize, label: &str) {
        let (w, h) = (W as usize, H as usize);
        y[..pitch * h].fill(32);
        y[pitch * h..].fill(128);
        let chars: Vec<char> = label.chars().map(|c| c.to_ascii_uppercase()).collect();
        let n = chars.len().max(1);
        let scale = (w * 9 / 10 / (6 * n)).clamp(4, 24);
        let (x0, y0) = ((w.saturating_sub(n * 6 * scale - scale)) / 2, (h - 7 * scale) / 2);
        for (i, &c) in chars.iter().enumerate() {
            for (r, bits) in clearvideo::snap::glyph(c).iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 1 {
                        let x = x0 + (i * 6 + col) * scale;
                        if x >= w {
                            continue;
                        }
                        for yy in y0 + r * scale..y0 + (r + 1) * scale {
                            y[yy * pitch + x..(yy * pitch + x + scale).min(yy * pitch + w)].fill(235);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn card_draws_inside_the_frame() {
        let (w, h) = (W as usize, H as usize);
        for label in ["", "A", "C: TONEMAP 0.5 MID", &"X".repeat(200)] {
            let mut y = vec![0u8; w * h * 3 / 2];
            card(&mut y, w, label); // panics on an out-of-range write
            assert_eq!(y[..w * h].contains(&235), !label.is_empty());
        }
    }

    /// Opens the webcam; `serve` falls back to sharing it with the app that controls it.
    unsafe fn open_webcam(d: usize, serve: bool) -> Res<Capture> {
        unsafe {
            Capture::start(d, false).or_else(|er| {
                if !serve {
                    return Err(er);
                }
                Capture::start(d, true).map_err(|e2| format!("{er}; in sharing mode: {e2}"))
            })
        }
    }

    /// One dummy frame: grey background, a white bar that moves 8 px a frame, the sample time stamped on top, neutral
    /// chroma.
    fn dummy(y: &mut [u8], pitch: usize, seq: u64, time: i64) {
        let (w, h) = (W as usize, H as usize);
        let bar = (seq as usize * 8) % w;
        for row in 0..h {
            let r = &mut y[row * pitch..row * pitch + w];
            r.fill(96);
            r[bar..(bar + 32).min(w)].fill(220);
        }
        y[pitch * h..].fill(128);
        stamp(y, pitch, time);
    }

    /// Fills the staging texture (NV12, `fill` gets the mapped bytes and the row pitch), then copies it into the ring
    /// slot for the next write_seq under its keyed mutex and publishes it with sample time `time`.
    /// Ok(false): the slot's keyed mutex was busy for 100 ms and the frame was dropped.
    unsafe fn write_frame(ctx: &ID3D11DeviceContext, staging: &ID3D11Texture2D, o: &Opened, time: i64, fill: impl FnOnce(&mut [u8], usize) -> Res<()>) -> Res<bool> {
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            ctx.Map(staging, 0, D3D11_MAP_WRITE, 0, Some(&mut m)).map_err(|e| e.to_string())?;
            let pitch = m.RowPitch as usize;
            let r = fill(core::slice::from_raw_parts_mut(m.pData as *mut u8, pitch * H as usize * 3 / 2), pitch);
            ctx.Unmap(staging, 0);
            r?;

            let (wseq, slot) = next_slot(o);
            let km: IDXGIKeyedMutex = o.tex[slot].cast().map_err(|e| e.to_string())?;
            if !keyed_acquire(&km, 0, 100).map_err(|e| format!("keyed mutex: {e}"))? {
                return Ok(false);
            }
            ctx.CopyResource(&o.tex[slot], staging);
            ctx.Flush();
            km.ReleaseSync(0).map_err(|e| e.to_string())?;
            publish(o, wseq, slot, time)?;
            Ok(true)
        }
    }

    /// Over a tight luma plane (every 4th pixel of every 4th row): the share at or above `top` (%), the mean over
    /// the middle 60% of `face` ([x, y, w, h], as the face lift's core), and the histogram (the engine AE's metering).
    fn luma_stats(y: &[u8], top: u8, face: Option<[u32; 4]>) -> (f32, Option<f32>, [u32; 256]) {
        let (w, h) = (W as usize, H as usize);
        let hist = clearvideo::ae::luma_hist(&y[..w * h], w);
        let n = hist.iter().sum::<u32>().max(1);
        let hi: u32 = hist[top as usize..].iter().sum();
        let mean = face.and_then(|[fx, fy, fw, fh]| {
            let (x0, y0) = ((fx + fw / 5) as usize, (fy + fh / 5) as usize);
            let (x1, y1) = (((fx + 4 * fw / 5) as usize).min(w), ((fy + 4 * fh / 5) as usize).min(h));
            let (mut s, mut c) = (0u64, 0u64);
            for r in (y0..y1).step_by(2) {
                for &v in y[r * w + x0..r * w + x1.max(x0)].iter().step_by(2) {
                    s += v as u64;
                    c += 1;
                }
            }
            (c > 0).then(|| s as f32 / c as f32)
        });
        (hi as f32 * 100.0 / n as f32, mean, hist)
    }

    /// How long a settings label stays on screen by default (`label_secs`).
    const CARD_S: f32 = 1.0;

    /// The settings file watch: its path, the modification time last read (Some(None): read as missing), and when it
    /// was last checked.
    struct Watch {
        path: Option<std::path::PathBuf>,
        stamp: Option<Option<std::time::SystemTime>>,
        checked: Option<Instant>,
        /// When the snap request file was last looked for.
        snap_checked: Option<Instant>,
    }

    impl Watch {
        fn new() -> Watch {
            let path = std::env::var_os("APPDATA").map(|a| std::path::Path::new(&a).join("deSpudder").join("settings.txt"));
            Watch { path, stamp: None, checked: None, snap_checked: None }
        }

        /// Reads the file again at the next poll (after a snap ran other settings through the engine).
        fn force(&mut self) {
            (self.stamp, self.checked) = (None, None);
        }

        /// A pending `vcamctl snap` request (looked for at most every 200 ms; taken: the file is removed).
        fn snap_request(&mut self) -> Option<String> {
            if self.snap_checked.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
                return None;
            }
            self.snap_checked = Some(Instant::now());
            let p = app_file("snap-request.txt")?;
            let text = std::fs::read_to_string(&p).ok()?;
            let modified = std::fs::metadata(&p).and_then(|m| m.modified());
            let _ = std::fs::remove_file(&p);
            // left by a closed settings app or a stopped `vcamctl snap`: nobody waits for it, so take no picture
            if modified.is_ok_and(|m| clearvideo::snap::snap_request_stale(m, std::time::SystemTime::now())) {
                if let Some(r) = app_file("snap-result.txt") {
                    let _ = clearvideo::snap::write_atomic(&r, "error\tstale request (older than 20 s): not run\n");
                }
                return None;
            }
            Some(text)
        }

        /// The file's settings when it changed since the last call (checked at most every 200 ms), with its text and
        /// the lines ignored.
        fn poll(&mut self) -> Option<(Settings, String, Vec<String>)> {
            if self.checked.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
                return None;
            }
            self.checked = Some(Instant::now());
            let path = self.path.as_ref()?;
            // no file (a fresh install) is the code defaults, applied once; so is a file that is deleted later
            // only a missing file is "no file": a refused look (a rename in flight) is retried at the next poll, so a
            // writer's change is never taken for a deleted file (defaults) or skipped
            let stamp = match std::fs::metadata(path).and_then(|m| m.modified()) {
                Ok(t) => Some(t),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(_) => return None,
            };
            if self.stamp == Some(stamp) {
                return None;
            }
            let text = match stamp {
                None => String::new(),
                Some(_) => std::fs::read_to_string(path).map_err(|e| eprintln!("settings: {}: {e}", path.display())).ok()?,
            };
            self.stamp = Some(stamp);
            let (s, warn) = Settings::parse(&text);
            Some((s, text, warn))
        }
    }

    // ------------------------------------------------------------ live tools (M2): set, preset, cycle, snap

    /// A preset's file: `name` itself when it is a path, else NAME.txt in %APPDATA%\deSpudder\presets or in the repo's
    /// win\presets (found from this program's folder upwards, then from the working folder).
    fn find_preset(name: &str) -> Res<std::path::PathBuf> {
        let file = format!("{name}.txt");
        let mut c: Vec<std::path::PathBuf> = vec![name.into()];
        c.extend(app_file("presets").map(|d| d.join(&file)));
        for start in [std::env::current_exe().ok(), std::env::current_dir().ok()].into_iter().flatten() {
            c.extend(start.ancestors().flat_map(|a| [a.join("win").join("presets").join(&file), a.join("presets").join(&file)]));
        }
        c.into_iter().find(|p| p.is_file()).ok_or(format!("no preset {name:?} (looked for {file} in %APPDATA%\\deSpudder\\presets and win\\presets)"))
    }

    /// Writes the live settings file and waits up to 3 s for serve's echo of it (applied.txt).
    fn write_settings(text: &str) -> Res<String> {
        let path = app_file("settings.txt").ok_or("no APPDATA")?;
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let before = std::time::SystemTime::now();
        clearvideo::snap::write_atomic(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        // the file's own stamp: NTFS's coarse clock, the one serve's applied.txt gets too (a precise now() can be later)
        let since = std::fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(before);
        let echo = app_file("applied.txt").ok_or("no APPDATA")?;
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(3) {
            if std::fs::metadata(&echo).and_then(|m| m.modified()).is_ok_and(|m| m >= since) {
                return std::fs::read_to_string(&echo).map_err(|e| e.to_string());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok("written; no echo from serve in 3 s (serve applies settings while an app streams the camera)\n".into())
    }

    /// `vcamctl set key=value ...`: those keys changed in the live settings, the rest kept.
    fn live_set(kvs: &[String]) -> Res<Vec<(&'static str, String)>> {
        let pairs: Vec<(&str, &str)> = kvs
            .iter()
            .map(|a| a.split_once('=').map(|(k, v)| (k.trim(), v.trim())).ok_or(format!("{a}: expected key=value")))
            .collect::<Res<_>>()?;
        let old = app_file("settings.txt").and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        let echo = write_settings(&clearvideo::snap::set_keys(&old, &pairs))?;
        eprint!("{echo}");
        Ok(vec![("echo", q(echo.trim_end()))])
    }

    /// `vcamctl preset NAME`: the live settings become the preset's, with its name as the title card.
    fn live_preset(name: &str) -> Res<Vec<(&'static str, String)>> {
        let path = find_preset(name)?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let label = path.file_stem().map_or(name.into(), |s| s.to_string_lossy().to_string());
        let echo = write_settings(&clearvideo::snap::set_keys(&text, &[("label", &label)]))?;
        eprint!("{echo}");
        Ok(vec![("preset", q(&path.display().to_string())), ("echo", q(echo.trim_end()))])
    }

    /// `vcamctl cycle a,b,c --secs 6 --rounds 2`: each preset live in turn (its title card first), then the settings
    /// from before put back.
    fn live_cycle(list: &str, secs: f32, rounds: u32) -> Res<Vec<(&'static str, String)>> {
        let names: Vec<&str> = list.split(',').map(str::trim).filter(|n| !n.is_empty()).collect();
        for n in &names {
            find_preset(n)?;
        }
        let before = app_file("settings.txt").and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        for r in 0..rounds {
            for n in &names {
                eprintln!("cycle {}/{rounds}: {n}", r + 1);
                live_preset(n)?;
                std::thread::sleep(Duration::from_secs_f32(secs.max(1.0)));
            }
        }
        let echo = write_settings(&before)?;
        Ok(vec![("shown", names.len().to_string()), ("rounds", rounds.to_string()), ("restored", q(echo.trim_end()))])
    }

    /// `vcamctl snap [--presets a,b,c] [--no-live] [--out DIR]`: serve runs one live moment through the settings in
    /// force and each preset, writes the labelled picture (raw first) and its numbers to DIR (default the private
    /// %USERPROFILE%\Projects\deSpudder\recordings\private\snaps) and opens it. Webcam images: they stay there.
    fn snap(presets: Option<String>, dir: Option<String>, no_live: bool) -> Res<Vec<(&'static str, String)>> {
        let dir = match dir {
            Some(d) => std::path::PathBuf::from(d),
            None => {
                let home = std::env::var_os("USERPROFILE").ok_or("no USERPROFILE")?;
                ["Projects", "deSpudder", "recordings", "private", "snaps"].iter().fold(std::path::PathBuf::from(home), |p, c| p.join(c))
            }
        };
        let mut versions: Vec<(String, String)> = if no_live { vec![] } else { vec![("live".into(), "live".into())] };
        for n in presets.iter().flat_map(|p| p.split(',')).map(str::trim).filter(|n| !n.is_empty()) {
            versions.push((n.into(), find_preset(n)?.display().to_string()));
        }
        let v: Vec<(&str, &str)> = versions.iter().map(|(n, p)| (n.as_str(), p.as_str())).collect();
        let req = clearvideo::snap::snap_request(&dir.display().to_string(), &v);
        let (rq, rs) = (app_file("snap-request.txt").ok_or("no APPDATA")?, app_file("snap-result.txt").ok_or("no APPDATA")?);
        let _ = std::fs::remove_file(&rs);
        clearvideo::snap::write_atomic(&rq, &req).map_err(|e| format!("{}: {e}", rq.display()))?;
        let t = Instant::now();
        let text = loop {
            if let Ok(t) = std::fs::read_to_string(&rs) {
                break t;
            }
            if t.elapsed() > Duration::from_secs(15) {
                let _ = std::fs::remove_file(&rq);
                return Err("no snap from serve in 15 s (it snaps while an app streams the camera)".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut out = vec![("seconds", format!("{:.2}", t.elapsed().as_secs_f64()))];
        for l in text.lines() {
            let f: Vec<&str> = l.splitn(3, '\t').collect();
            match f[..] {
                ["error", e] => return Err(format!("snap failed in serve: {e}")),
                ["image", p] => {
                    let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
                    out.push(("image", q(p)));
                }
                ["numbers", name, n] => {
                    eprintln!("{name}: {n}");
                    out.push(("numbers", q(&format!("{name}: {n}"))));
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// `%APPDATA%\deSpudder\<name>`: the live settings and the files the live tools hand over.
    /// The time of day in UTC, `HH:MM:SSZ`, for the log lines that a reader lines up with other logs.
    fn utc_now() -> String {
        let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        format!("{:02}:{:02}:{:02}Z", s / 3600 % 24, s / 60 % 60, s % 60)
    }

    /// `serve --log`: stderr to `%LOCALAPPDATA%\deSpudder\serve.log` (appended; past 5 MB the old one becomes
    /// serve.old.log), so the logon task's engine, which has no console anyone reads, keeps its lines.
    fn start_log() {
        let Some(dir) = std::env::var_os("LOCALAPPDATA").map(|a| std::path::Path::new(&a).join("deSpudder")) else { return };
        let path = dir.join("serve.log");
        let _ = std::fs::create_dir_all(&dir);
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > 5 << 20) {
            let _ = std::fs::rename(&path, dir.join("serve.old.log"));
        }
        if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            use std::os::windows::io::IntoRawHandle;
            // std's stderr looks the handle up on every write
            if unsafe { SetStdHandle(STD_ERROR_HANDLE, HANDLE(f.into_raw_handle())) }.is_ok() {
                let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                eprintln!("\n{} serve: started (pid {}, unix time {unix}, version {})", utc_now(), std::process::id(), env!("CARGO_PKG_VERSION"));
            }
        }
    }

    /// Starts this program again with the same arguments, waiting for this process to exit (`--wait-pid`), with no
    /// window; returns its pid.
    fn respawn() -> std::io::Result<u32> {
        use std::os::windows::process::CommandExt;
        let mut args: Vec<String> = vec![];
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            if a == "--wait-pid" {
                it.next();
            } else {
                args.push(a);
            }
        }
        args.extend(["--wait-pid".to_string(), std::process::id().to_string()]);
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let child = std::process::Command::new(std::env::current_exe()?)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()?;
        Ok(child.id())
    }

    fn app_file(name: &str) -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA").map(|a| std::path::Path::new(&a).join("deSpudder").join(name))
    }

    #[cfg(test)]
    #[test]
    fn restore_file_round_trips() {
        let old = [(1, 4, -6, 1), (0, 8, 1, 2), (3, 7, 3, 0)];
        let rows = old.map(|(c, p, v, f)| format!("[{c}, {p}, {v}, {f}]")).join(", ");
        let text = format!("{{\"device\": \"Laptop Webcam Module (2nd Gen)\", \"controls\": [{rows}]}}");
        assert_eq!(parse_restore(&text), ("Laptop Webcam Module (2nd Gen)".to_string(), old.to_vec()));
        assert!(parse_restore("").1.is_empty());
    }

    #[cfg(test)]
    #[test]
    fn roi_offset_finds_the_exposure_entry() {
        // the webcam's layout (DMFT off): header, a focus entry (0xD) with one ROI, then the exposure entry (0xC)
        let mut b = vec![0u8; 16 + 2 * 56];
        let mut put = |o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 128);
        put(4, 2);
        put(16, 0xD);
        put(20, 1);
        put(72, 0xC);
        put(76, 1);
        put(88, 0x1234);
        assert_eq!(roi_offset(&b, 0xC), Some(88));
        assert_eq!(roi_offset(&b, 0xD), Some(32));
        assert_eq!(roi_offset(&b, 0xB), None);
        assert_eq!(roi_offset(&b[..80], 0xC), None);
    }

    #[cfg(test)]
    #[test]
    fn luma_stats_counts_clip_and_face_core() {
        let (w, h) = (W as usize, H as usize);
        let mut y = vec![100u8; w * h];
        y[..w * h / 4].fill(255); // the top quarter clipped
        // face 400x400 at (800, 400): its core is (880, 480)..(1120, 720); fill it with 50
        for r in 480..720 {
            y[r * w + 880..r * w + 1120].fill(50);
        }
        let (clip, face, _) = luma_stats(&y, 250, Some([800, 400, 400, 400]));
        assert!((clip - 25.0).abs() < 0.5, "{clip}"); // 68 of the 270 sampled rows
        assert_eq!(face, Some(50.0));
        assert_eq!(luma_stats(&y, 250, None).1, None);
    }

    /// The write_seq of the next frame and the slot the source reads for it.
    fn next_slot(o: &Opened) -> (u64, usize) {
        let wseq = o.hdr().write_seq.load(Ordering::Relaxed) + 1;
        (wseq, ((wseq - 1) % RING as u64) as usize)
    }

    /// Hands the frame written into `slot` to the source with sample time `time`.
    unsafe fn publish(o: &Opened, wseq: u64, slot: usize, time: i64) -> Res<()> {
        let hd = o.hdr();
        hd.slot_time[slot].store(time, Ordering::Relaxed);
        hd.slot_seq[slot].store(wseq, Ordering::Relaxed);
        hd.write_seq.store(wseq, Ordering::Release);
        unsafe { SetEvent(o.frame_evt) }.map_err(|e| e.to_string())
    }

    // ------------------------------------------------------------ the engine (Round 3, --enhance)

    /// The clearvideo pipeline between the webcam and the ring.
    struct Engine {
        gpu: cv_gpu::Gpu,
        pipe: clearvideo::pipeline::Pipeline,
        /// The input pass for the webcam's reported matrix and range (made at the first frame, remade on a change).
        input: Option<(cv_gpu::Nv12Format, cv_gpu::Nv12In)>,
        out: cv_gpu::Nv12Out,
        /// One tight NV12 frame (the webcam's rows without their padding).
        frame: Vec<u8>,
        /// Wall ms per frame, webcam sample in to ring texture written.
        ms: Vec<f32>,
        /// GPU submissions before the first frame (setup), left out of the per-frame count.
        setup_submits: Option<u64>,
        /// Per frame, for light control (L1): clipped share of the luma (%), input then output, and the mean luma
        /// (0..255 code values) over the AE face's core, input then output (frames with a face only).
        clip: [Vec<f32>; 2],
        face_y: [Vec<f32>; 2],
        watch: Watch,
        /// The settings label on screen and when it went up.
        card: Option<(String, Instant)>,
        card_s: f32,
        /// `bypass = true`: the webcam through the NV12 passes only (made at the first use).
        raw: Option<clearvideo::pipeline::Pipeline>,
        bypass: bool,
        /// The last frame saw an NPU outage.
        npu_was_down: bool,
        /// The last slow-frame line.
        slow_at: Option<Instant>,
        /// DN1 K5: the low-band video denoiser (settings `dn`) and the device it was opened on.
        dn: Option<(&'static str, clearvideo::denoise::LowBand)>,
        /// A new denoiser compiling on its thread after a switch; `dn` keeps running until it is ready.
        dn_next: Option<(&'static str, clearvideo::denoise::LowBand)>,
        /// settings `dn_gain`: the noise map follows the face lift (`LowBand::face_gain`).
        dn_gain: bool,
        /// settings `dn_early` (T1 K3): the denoiser's send in the middle of the frame, with the other nets.
        dn_early: bool,
        /// AE1 (settings `ae = engine`): its knobs and backlight compensation, and the controller with the capture
        /// session it started in (a new session starts it again from the camera's exposure).
        ae_want: Option<(clearvideo::ae::AeParams, i32)>,
        ae: Option<(u32, clearvideo::ae::Ae)>,
        /// A `vcamctl snap` in progress (collecting its two frames) and the passes it reuses.
        snap: Option<Snap>,
        snap_io: Option<(cv_gpu::Nv12Format, cv_gpu::Nv12In, cv_gpu::Nv12Out)>,
    }

    /// A snap request: where the picture goes, the versions (label, settings text), and the two consecutive input
    /// frames as the live engine had them (after the denoiser's delay) with the denoiser's correction for each.
    struct Snap {
        dir: std::path::PathBuf,
        versions: Vec<(String, String)>,
        /// Versions whose settings file could not be read: not run (an empty text would silently be the defaults).
        unread: Vec<String>,
        /// A reference panel (label, raw NV12 take): its last frame as recorded, after the versions.
        reference: Option<(String, String)>,
        frames: Vec<(Vec<u8>, Option<(Vec<f32>, u32, u32)>)>,
    }

    impl Snap {
        /// The request file (`clearvideo::snap::snap_request`; "live" for the settings file in force); None when it
        /// names no folder.
        fn parse(text: &str) -> Option<Snap> {
            let (dir, versions) = clearvideo::snap::parse_snap_request(text);
            let reference = clearvideo::snap::parse_snap_ref(text);
            let mut s = Snap { dir: dir?.into(), versions: vec![], unread: vec![], reference, frames: vec![] };
            for (name, path) in versions {
                let p = if path == "live" { app_file("settings.txt") } else { Some(path.as_str().into()) };
                match p.map(|p| (std::fs::read_to_string(&p), p)) {
                    Some((Ok(t), _)) => s.versions.push((name, t)),
                    // no settings file in force: the defaults are what runs live
                    None => s.versions.push((name, String::new())),
                    Some((Err(_), p)) if path == "live" && !p.exists() => s.versions.push((name, String::new())),
                    Some((Err(e), p)) => s.unread.push(format!("numbers\t{name}\tnot run: could not read {}: {e}", p.display())),
                }
            }
            Some(s)
        }
    }

    impl Engine {
        fn new(luid: [u8; 8]) -> anyhow::Result<Engine> {
            let gpu = cv_gpu::Gpu::on_adapter(luid)?;
            let mut pipe = clearvideo::pipeline::Pipeline::new(&gpu, true)?;
            pipe.set_look(&clearvideo::look::Look::default());
            pipe.set_tonemap(f32::from_bits(TONEMAP_START.load(Ordering::Relaxed)), TONE_MID_START.load(Ordering::Relaxed));
            eprintln!("engine on {}", gpu.name());
            Ok(Engine {
                out: cv_gpu::Nv12Out::new(&gpu, W, H, cv_gpu::Nv12Format::BT709_FULL)?,
                pipe,
                gpu,
                input: None,
                frame: vec![0; W as usize * H as usize * 3 / 2],
                ms: Vec::with_capacity(1 << 16),
                setup_submits: None,
                clip: [vec![], vec![]],
                face_y: [vec![], vec![]],
                watch: Watch::new(),
                card: None,
                card_s: CARD_S,
                raw: None,
                bypass: false,
                npu_was_down: false,
                slow_at: None,
                dn: None,
                dn_next: None,
                dn_gain: false,
                dn_early: false,
                ae_want: None,
                ae: None,
                snap: None,
                snap_io: None,
            })
        }

        /// One webcam frame (MF_MT_YUV_MATRIX and MF_MT_VIDEO_NOMINAL_RANGE as `yuv`, 0 when unreported) through the
        /// pipeline into the next ring slot, then published with sample time `time`.
        /// Applies the settings file when it changed; returns the label to show instead of the video, while it is up.
        fn settings(&mut self) -> Option<&str> {
            if self.snap.is_none()
                && let Some(req) = self.watch.snap_request()
            {
                self.snap = Snap::parse(&req);
                // no folder or a relative one: refused, never the working folder (it can be the repo)
                if let (None, Some(p)) = (&self.snap, app_file("snap-result.txt")) {
                    let _ = clearvideo::snap::write_atomic(&p, "error\tno dir, or a relative one, in the snap request (it must be absolute)\n");
                }
            }
            if let Some((s, text, mut warn)) = self.watch.poll() {
                // every line as applied, and what was ignored: the log and applied.txt (`vcamctl set` prints it)
                warn.extend(s.look_error().map(|e| format!("look keys: {e}")));
                let echo = clearvideo::snap::render_applied(&text, &warn);
                eprint!("settings: {echo}");
                if let Some(p) = app_file("applied.txt") {
                    let _ = clearvideo::snap::write_atomic(&p, &echo);
                }
                let (p, d) = s.apply(&mut self.pipe);
                eprintln!(
                    "settings: sharpen {} net {} (level {}, neutral {}, chroma {} exp {}) face_gain {} saturation {} warmth {:?} mctf {}",
                    p.sharpen_amount, p.net.strength, p.net.level, p.net.neutral, p.net.chroma, p.net.chroma_exp, p.face_max_gain, p.saturation, p.warmth, d.a_max
                );
                // a key the file does not set is the start value, so removing it resets
                let v = s.tonemap.unwrap_or(f32::from_bits(TONEMAP_START.load(Ordering::Relaxed)));
                let m = s.tone_mid.unwrap_or(TONE_MID_START.load(Ordering::Relaxed));
                TONEMAP.store(v.to_bits(), Ordering::Relaxed);
                TONE_MID.store(m, Ordering::Relaxed);
                self.pipe.set_tonemap(v, m);
                eprintln!("settings: tonemap {v}{}, anchor unclipped {:?} floor {:?}", if m { " mid" } else { "" }, s.anchor_unclipped, s.anchor_floor);
                self.bypass = s.bypass == Some(true);
                eprintln!("settings: bypass {}, light auto {:?}", self.bypass, s.tone_auto);
                let (laver, causal) = (s.dn_model.as_deref() == Some("laver"), s.dn_causal == Some(true));
                let same = |(o, l): &(&str, clearvideo::denoise::LowBand), d: &str| {
                    *o == d && l.laver == laver && (laver || l.causal == causal)
                };
                match s.dn_device() {
                    None => (self.dn, self.dn_next) = (None, None),
                    Some(d) if self.dn.as_ref().is_some_and(|x| same(x, d)) => self.dn_next = None,
                    Some(d) if self.dn_next.as_ref().is_some_and(|x| same(x, d)) => {}
                    // not on a device that is down: it reopens with the settings once the NPU is back
                    Some("NPU") if self.pipe.npu_down() => eprintln!("settings: denoiser waits for the NPU"),
                    Some(d) => {
                        // compiled on its own thread: the running net keeps going until the new one is ready
                        let new = clearvideo::denoise::LowBand::open_default(d, causal, laver)
                            .map_err(|e| eprintln!("settings: denoiser on {d}: {e:#} (off)"))
                            .ok()
                            .map(|l| (d, l));
                        if self.dn.is_some() { self.dn_next = new } else { self.dn = new }
                    }
                }
                for (d, l) in self.dn.iter_mut().chain(self.dn_next.iter_mut()) {
                    l.sigma = s.dn_sigma.unwrap_or(clearvideo::settings::DN_SIGMA);
                    l.reset = s.dn_reset.unwrap_or(clearvideo::settings::DN_RESET);
                    l.auto = s.dn_auto.unwrap_or(clearvideo::settings::DN_AUTO);
                    l.face_w = s.dn_face.unwrap_or(1.0);
                    l.mix = s.dn_mix.unwrap_or(1.0);
                    l.floor = s.dn_floor.unwrap_or(clearvideo::settings::DN_FLOOR);
                    eprintln!("settings: denoiser on {d}{}, sigma {}, reset {}, causal {}, auto {}, floor {}, face {}, mix {}, gain {}", if l.laver { " (LaverNet)" } else { "" }, l.sigma, l.reset, l.causal, l.auto, l.floor, l.face_w, l.mix, s.dn_gain != Some(false));
                }
                self.dn_gain = s.dn_gain != Some(false);
                self.dn_early = s.dn_early == Some(true);
                self.card_s = s.label_secs.unwrap_or(CARD_S);
                self.card = s.label.clone().filter(|l| !l.is_empty()).map(|l| (l, Instant::now()));
                // camera controls, set by the capture thread mid-stream (restored when the session ends)
                if let Some(b) = s.cam_backlight {
                    CAM_BACKLIGHT.store(b, Ordering::Relaxed);
                }
                if let Some(e) = s.cam_exposure {
                    CAM_EXPOSURE.store(e, Ordering::Relaxed);
                }
                if let Some(p) = s.cam_exposure_priority {
                    CAM_EXP_PRIORITY.store(p, Ordering::Relaxed);
                }
                if let Some(f) = s.cam_face_detect {
                    CAM_FACE_DETECT.store(f, Ordering::Relaxed);
                }
                if s.cam_roi.is_some() {
                    *CAM_ROI.lock().unwrap_or_else(|p| p.into_inner()) = s.cam_roi;
                }
                // AE1: off puts the camera's own exposure and backlight compensation back
                self.ae_want = s.ae().map(|p| (p, s.cam_backlight.unwrap_or(0)));
                match (&self.ae_want, &mut self.ae) {
                    (None, Some(_)) => {
                        self.ae = None;
                        CAM_RESTORE.store(true, Ordering::Relaxed);
                    }
                    (Some((p, _)), Some((_, a))) => a.params = *p,
                    _ => {}
                }
                eprintln!("settings: ae {:?}", self.ae_want);
            }
            if self.card.as_ref().is_some_and(|(_, t)| t.elapsed().as_secs_f32() > self.card_s) {
                self.card = None;
            }
            self.card.as_ref().map(|(l, _)| l.as_str())
        }

        unsafe fn frame(&mut self, o: &Opened, sample: &IMFSample, pitch: usize, yuv: (u32, u32), time: i64) -> anyhow::Result<bool> {
            let t = Instant::now();
            self.setup_submits.get_or_insert(self.gpu.submissions());
            // bench's assumption when MF reports nothing: BT.601 studio range
            let base = if yuv.0 == MFVideoTransferMatrix_BT709.0 as u32 { cv_gpu::Nv12Format::BT709_STUDIO } else { cv_gpu::Nv12Format::BT601_STUDIO };
            let fmt = cv_gpu::Nv12Format { full_range: yuv.1 == MFNominalRange_0_255.0 as u32, ..base };
            if self.input.as_ref().is_none_or(|(f, _)| *f != fmt) {
                eprintln!("engine: webcam input {fmt:?}");
                self.input = Some((fmt, cv_gpu::Nv12In::new(&self.gpu, W, H, fmt)?));
            }
            unsafe { copy_sample(sample, pitch, &mut self.frame, W as usize) }.map_err(anyhow::Error::msg)?;
            // the denoiser hands back an older frame: it goes out with its own sample time, so e2a counts the delay
            let mut time = time;
            let input = &mut self.input.as_mut().unwrap().1;
            // its correction goes into the input pass (GPU); none when off or while it fills
            let (mut delta, mut failed, mut out_slot) = (None, false, None);
            if self.ms.len() % 300 == 299 && let Some(s) = self.pipe.scalars() {
                let ae = self.ae.as_ref().map(|(_, a)| format!(", ae exposure {} (changes {}, at white {:.2}%, wanted {:+.2} stops)", a.exp, a.steps, a.clipped, a.want));
                eprintln!("engine: light: scene p95 {:.3}, light weight {:.2}, face lift fade {:.2}{}", s.scene_p95, s.light, s.face_fade, ae.unwrap_or_default());
            }
            if self.ms.len() % 300 == 299 {
                let [runs, found] = self.pipe.take_face_counts();
                eprintln!("engine: faces: found in {found} of {runs} detections");
            }
            let face = self.pipe.scalars().and_then(|s| s.face);
            if let Some((d, n)) = &mut self.dn_next {
                match n.poll_open() {
                    Ok(true) => {
                        eprintln!("engine: denoiser on {d}: the new net takes over");
                        self.dn = self.dn_next.take();
                    }
                    Ok(false) => {}
                    Err(e) => {
                        eprintln!("engine: new denoiser on {d}: {e:#} (keeping the running one)");
                        self.dn_next = None;
                    }
                }
            }
            if let Some((d, l)) = &mut self.dn {
                if let Some(r) = l.report() {
                    eprintln!("engine: {r}");
                }
                if let Some(w) = l.window() {
                    let e = CAM_EXPOSURE_NOW.load(Ordering::Relaxed);
                    let e = if e == CAM_NONE { "?".to_string() } else { e.to_string() };
                    eprintln!("{} engine: {w}, camera exposure {e} (log2 s; gain not readable)", utc_now());
                }
                l.face = face;
                l.face_gain = if self.dn_gain { self.pipe.scalars().map_or(1.0, |s| s.face_lift()) } else { 1.0 };
                // an AE step's jump reaches the denoiser (undelayed frames) while the step is still pending
                l.hold_reset = self.ae.as_ref().is_some_and(|(_, a)| a.stepping());
                // T1 K6: the frames wait in the input's slots and their low band comes from the GPU, so the CPU
                // only copies the frame in
                input.set_slots(&self.gpu, l.slots())?;
                match l.begin(time) {
                    Ok((slot_in, slot_out, t, c)) => {
                        input.load_slot(slot_in, &self.frame)?;
                        input.use_slot(slot_out);
                        input.set_low(&self.gpu, Some((slot_in, clearvideo::denoise::LOW_SIZE)))?;
                        time = t;
                        delta = c;
                        out_slot = Some(slot_out);
                    }
                    Err(e) => {
                        eprintln!("engine: denoiser on {d}: {e:#} (off)");
                        failed = true;
                    }
                }
            }
            if out_slot.is_none() {
                input.set_low(&self.gpu, None)?;
                input.set_slots(&self.gpu, 1)?;
                input.load(&self.frame)?;
            }
            if let Some(job) = self.snap.as_mut().filter(|j| j.frames.len() < 2) {
                // the frame that goes out (the denoiser's delayed one), with its correction
                let f = match out_slot {
                    Some(i) => input.slot_bytes(i).to_vec(),
                    None => self.frame.clone(),
                };
                job.frames.push((f, delta.map(|(d, w, h)| (d.to_vec(), w, h))));
            }
            input.set_delta(&self.gpu, delta)?;
            if failed {
                self.dn = None;
            }
            // the raw frame's luma statistics (the clip log's input half), and with AE1 its metering, before any gain
            let face = self.pipe.scalars().and_then(|s| s.face);
            // every 4th frame for the log (T1 K6: CPU off the frame path); every frame while the engine AE meters
            let log_stats = self.ms.len() % 4 == 0;
            let raw_stats = (log_stats || self.ae_want.is_some() || self.ae.is_some())
                .then(|| luma_stats(&self.frame[..(W * H) as usize], if fmt.full_range { 250 } else { 233 }, face));
            let session = CAM_SESSION.load(Ordering::Relaxed);
            if let Some((p, blc)) = self.ae_want
                && self.ae.as_ref().is_none_or(|(s, _)| *s != session)
            {
                let now = CAM_EXPOSURE_NOW.load(Ordering::Relaxed);
                if now != CAM_NONE {
                    let (a, first) = clearvideo::ae::Ae::new(now, p);
                    eprintln!("ae: engine exposure from {now}: {first}, backlight compensation {blc}");
                    CAM_BACKLIGHT.store(blc, Ordering::Relaxed);
                    CAM_EXPOSURE.store(first, Ordering::Relaxed);
                    self.ae = Some((session, a));
                }
            }
            if let Some((_, a)) = &mut self.ae
                && let Some(e) = a.frame(&raw_stats.as_ref().unwrap().2, fmt.full_range, raw_stats.as_ref().unwrap().1)
            {
                eprintln!("ae: exposure {e} (change {}, at white {:.2}%, wanted {:+.2} stops)", a.steps, a.clipped, a.want);
                CAM_EXPOSURE.store(e, Ordering::Relaxed);
            }
            let (wseq, slot) = next_slot(o);
            // An NPU outage: the frames pass through (no frozen tables) while the nets reopen off the frame path, and
            // the denoiser is dropped so no OpenVINO handle on the lost device stays; it reopens with the settings.
            let npu_down = self.pipe.npu_down();
            if npu_down {
                if !self.npu_was_down {
                    eprintln!("{} engine: NPU outage: passing the webcam through until the nets are back", utc_now());
                    (self.dn, self.dn_next) = (None, None);
                }
                if self.pipe.poll_npu() {
                    eprintln!("{} engine: NPU back: enhancing again (outages, reopens: {:?})", utc_now(), self.pipe.npu_counts());
                    // the averages restart (stale after the outage), and the settings again: the denoiser reopens
                    self.pipe.end_session();
                    self.watch.force();
                }
            }
            self.npu_was_down = self.pipe.npu_down();
            let pass = self.bypass || self.pipe.npu_down();
            if pass {
                if self.raw.is_none() {
                    self.raw = Some(clearvideo::pipeline::Pipeline::new(&self.gpu, false)?);
                }
            }
            // T1 K3 (dn_early): the newest frame's low band to the net in the middle of the frame; else at its end
            let mut sent = None;
            {
                let dn = &mut self.dn;
                let mut send = |low: &[f32]| {
                    if let Some((_, l)) = dn {
                        sent = Some(l.end(low));
                    }
                };
                let mid: Option<&mut dyn FnMut(&[f32])> = (self.dn_early && out_slot.is_some()).then_some(&mut send);
                let pipe = if pass { self.raw.as_mut().unwrap() } else { &mut self.pipe };
                pipe.process_nv12_mid(&self.gpu, input, time as u64 * 100, &self.out, &o.ext[slot], mid)?;
            }
            unsafe { publish(o, wseq, slot, time) }.map_err(anyhow::Error::msg)?;
            // the newest frame's low band, computed with this frame's GPU work, to the net
            if sent.is_none()
                && out_slot.is_some()
                && let Some((_, l)) = &mut self.dn
                && let Some(low) = input.low_band()
            {
                sent = Some(l.end(low));
            }
            if let Some(Err(e)) = sent
                && let Some((d, _)) = &self.dn
            {
                eprintln!("engine: denoiser on {d}: {e:#} (off)");
                self.dn = None;
            }
            let ms = t.elapsed().as_secs_f32() * 1e3;
            // a stall is visible in the log, not only in the exit's median and p95 (at most one line a second)
            if ms > 100.0 && self.slow_at.is_none_or(|s| s.elapsed() >= Duration::from_secs(1)) {
                eprintln!("{} engine: slow frame {ms:.0} ms (NPU down {})", utc_now(), self.pipe.npu_down());
                self.slow_at = Some(Instant::now());
            }
            if self.ms.len() < 1_000_000 {
                self.ms.push(t.elapsed().as_secs_f32() * 1e3);
                // Highlights clip at 250 in full range, 233 in studio (white is 235).
                let out_stats = log_stats.then(|| luma_stats(&self.out.last()[..(W * H) as usize], 250, face));
                for (k, (clip, mean, _)) in [raw_stats.filter(|_| log_stats), out_stats].into_iter().flatten().enumerate() {
                    self.clip[k].push(clip);
                    if let Some(m) = mean {
                        self.face_y[k].push(m);
                    }
                }
            }
            if self.snap.as_ref().is_some_and(|j| j.frames.len() == 2) {
                let job = self.snap.take().unwrap();
                let t0 = Instant::now();
                let result = self.run_snap(fmt, job, time).unwrap_or_else(|e| format!("error\t{e:#}\n"));
                eprintln!("snap: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
                if let Some(p) = app_file("snap-result.txt") {
                    let _ = clearvideo::snap::write_atomic(&p, &result);
                }
                // the live settings again from the next frame
                self.watch.force();
            }
            Ok(true)
        }

        /// The snap's two frames through each version: settings applied, the first frame run until the look's EMAs
        /// settle, then both frames; writes the labelled picture and the numbers beside it and returns the result
        /// file's text ("image\t<path>" then one "numbers\t<label>\t..." line per version, raw first). The denoiser's
        /// correction is the live one (its own keys in a version are not applied).
        fn run_snap(&mut self, fmt: cv_gpu::Nv12Format, job: Snap, time: i64) -> anyhow::Result<String> {
            const SETTLE: u64 = 10;
            anyhow::ensure!(!self.pipe.npu_down(), "the NPU is down (the webcam passes through): snap again once it is back");
            if self.snap_io.as_ref().is_none_or(|(f, ..)| *f != fmt) {
                let i = cv_gpu::Nv12In::new(&self.gpu, W, H, fmt)?;
                let o = cv_gpu::Nv12Out::new(&self.gpu, W, H, cv_gpu::Nv12Format::BT709_FULL)?;
                self.snap_io = Some((fmt, i, o));
            }
            let (w, h) = (W as usize, H as usize);
            let (_, sin, sout) = self.snap_io.as_mut().unwrap();
            let mut raw = vec![];
            for (f, _) in &job.frames {
                sin.set_delta(&self.gpu, None)?;
                let img = sin.convert(&self.gpu, f)?;
                raw.push(sout.convert(&self.gpu, img)?.to_vec());
            }
            let face0 = self.pipe.scalars().and_then(|s| s.face).map(|[x, y, w, h]| [x as usize, y as usize, w as usize, h as usize]);
            let mut lines = vec![format!("numbers\traw\t{}", clearvideo::snap::numbers(&raw[0], &raw[1], &raw[0], w, h, face0))];
            lines.extend(job.unread.iter().cloned());
            let mut outs = vec![];
            let mut ts = time as u64 * 100;
            let mut spent = vec![];
            for (name, text) in &job.versions {
                let t_v = Instant::now();
                let (s, mut warn) = Settings::parse(text);
                warn.extend(s.look_error().map(|e| format!("look keys: {e}")));
                s.apply(&mut self.pipe);
                let tm = s.tonemap.unwrap_or(f32::from_bits(TONEMAP_START.load(Ordering::Relaxed)));
                self.pipe.set_tonemap(tm, s.tone_mid.unwrap_or(TONE_MID_START.load(Ordering::Relaxed)));
                let mut out = [vec![], vec![]];
                for k in 0..SETTLE + 2 {
                    let i = k.saturating_sub(SETTLE) as usize;
                    let (frame, delta) = &job.frames[i];
                    sin.set_delta(&self.gpu, delta.as_ref().map(|(d, dw, dh)| (&d[..], *dw, *dh)))?;
                    let img = sin.convert(&self.gpu, frame)?;
                    ts += 1_000_000; // 1 ms a pass: the live clock stays ahead
                    let done = self.pipe.process_image(&self.gpu, img, ts)?;
                    let bytes = sout.convert(&self.gpu, done)?;
                    if k >= SETTLE {
                        out[i] = bytes.to_vec();
                    }
                }
                let face = self.pipe.scalars().and_then(|s| s.face).map(|[x, y, w, h]| [x as usize, y as usize, w as usize, h as usize]);
                let mut l = format!("numbers\t{name}\t{}", clearvideo::snap::numbers(&out[0], &out[1], &raw[0], w, h, face));
                if !warn.is_empty() {
                    l += &format!(" (ignored: {})", warn.join("; "));
                }
                if [s.dn.is_some(), s.dn_model.is_some(), s.dn_mix.is_some(), s.dn_sigma.is_some()].contains(&true) {
                    l += " (dn keys are not applied in a snap: every version gets the live denoiser's correction)";
                }
                lines.push(l);
                outs.push((name.clone(), std::mem::take(&mut out[0])));
                spent.push(format!("{name} {:.0}", t_v.elapsed().as_secs_f64() * 1e3));
            }
            // where a slow snap goes (each version is SETTLE + 2 engine passes, sharing the GPU and NPU with the live stream)
            eprintln!("snap: ms per version: {}; compose and write follow", spent.join(", "));
            // the reference: one frame read from its take (seeking to the last); a missing or odd-sized take is reported
            // and the snap goes on without it
            let reference = job.reference.as_ref().and_then(|(name, path)| match clearvideo::snap::read_last_frame(std::path::Path::new(path), w, h) {
                Ok(f) => Some((name.clone(), f)),
                Err(e) => {
                    lines.push(format!("numbers\t{name}\tnot shown: {e}"));
                    None
                }
            });
            let mut panels = vec![("raw".to_string(), &raw[0][..])];
            panels.extend(outs.iter().map(|(n, o)| (n.clone(), &o[..])));
            panels.extend(reference.iter().map(|(n, f)| (n.clone(), &f[..])));
            let (rgb, ow, oh) = clearvideo::snap::compose(&panels, w, h);
            std::fs::create_dir_all(&job.dir)?;
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let path = job.dir.join(format!("snap-{stamp}.bmp"));
            std::fs::write(&path, clearvideo::snap::bmp(&rgb, ow, oh))?;
            let numbers = lines.join("\n") + "\n";
            std::fs::write(path.with_extension("txt"), &numbers)?;
            Ok(format!("image\t{}\n{numbers}", path.display()))
        }

        /// The median and p95 of `v`, as "median/p95" (null when empty).
        fn spread(v: &mut [f32]) -> String {
            v.sort_unstable_by(f32::total_cmp);
            let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
            if v.is_empty() { "null".into() } else { format!("\"{:.2}/{:.2}\"", at(0.5), at(0.95)) }
        }

        fn quantile(&mut self, q: f64) -> f32 {
            self.ms.sort_unstable_by(f32::total_cmp);
            self.ms.get(((self.ms.len() as f64 - 1.0) * q).round().max(0.0) as usize).copied().unwrap_or(f32::NAN)
        }
    }

    // ------------------------------------------------------------ webcam capture (Stage A)

    /// A webcam sample handed from the capture thread to the main loop (MF samples are free-threaded).
    struct SendSample(IMFSample);
    unsafe impl Send for SendSample {}

    /// The newest webcam frame, kept as the reader's sample (no copy until it goes into the staging texture), with its
    /// row pitch, arrival time (MF system time, 100 ns) and how many frames have arrived; plus what the run reports.
    #[derive(Default)]
    struct Latest {
        sample: Option<SendSample>,
        /// The native type's MF_MT_YUV_MATRIX and MF_MT_VIDEO_NOMINAL_RANGE (0: not reported).
        yuv: (u32, u32),
        pitch: usize,
        time: i64,
        n: u64,
        /// Arrival minus the capture time the camera stamped (MFSampleExtension_DeviceReferenceSystemTime), per frame.
        delays: Vec<i64>,
        with_capture_time: u64,
        layout: String,
    }

    /// What the webcam sessions of one run delivered.
    #[derive(Default)]
    struct CamStats {
        frames: u64,
        delays: Vec<i64>,
        with_capture_time: u64,
        layout: String,
        name: String,
    }

    fn end_capture(cap: &mut Option<Capture>, st: &mut CamStats) {
        if let Some(c) = cap.take() {
            c.finish(st);
        }
    }

    /// The real webcam, read on its own thread for one streaming session (opened on the source's Start, closed on its
    /// Stop, so the camera is off while no app streams). `evt` is set at every new frame and when the thread ends;
    /// `alive` goes false when it ends (a read error, the camera gone).
    struct Capture {
        name: String,
        latest: Arc<Mutex<Latest>>,
        evt: HANDLE,
        stop: Arc<AtomicBool>,
        alive: Arc<AtomicBool>,
        done: mpsc::Receiver<Res<u64>>,
        finished: bool,
    }

    impl Capture {
        /// Opens capture device `dev_n` (counting only cameras that are not this probe) at its native NV12 1920x1080
        /// 30 fps type and starts reading; returns once the type is set, or the reason it could not be.
        /// The webcam in controlling mode, or (`share`) beside another app that controls it.
        unsafe fn start(dev_n: usize, share: bool) -> Res<Capture> {
            unsafe {
                let evt = CreateEventW(None, false, false, None).map_err(|e| e.to_string())?;
                let latest = Arc::new(Mutex::new(Latest::default()));
                let (stop, alive) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(true)));
                let (tx, rx) = mpsc::channel();
                let (done_tx, done) = mpsc::channel();
                let (l, s, al, e) = (latest.clone(), stop.clone(), alive.clone(), evt.0 as usize); // HANDLE is not Send
                std::thread::spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| capture_thread(dev_n, share, &l, &s, HANDLE(e as *mut _), &tx)))
                        .unwrap_or_else(|_| Err("webcam reader panicked".into()));
                    al.store(false, Ordering::Release);
                    let _ = SetEvent(HANDLE(e as *mut _)); // wake the main loop to notice; before the send, which lets the handle close
                    let _ = done_tx.send(r);
                });
                let mut c = Capture { name: String::new(), latest, evt, stop, alive, done, finished: false };
                // Opening a camera can stall: don't let it hang the run (the camera must still be removed at the end).
                match rx.recv_timeout(Duration::from_secs(10)) {
                    Ok(Ok((name, names))) => {
                        eprintln!("webcam: {name} (cameras other than the probe: {names:?})");
                        c.name = name;
                        Ok(c)
                    }
                    Ok(Err(er)) => Err(er),
                    Err(_) => Err(c.shutdown().err().unwrap_or_else(|| "webcam did not open within 10 s".into())),
                }
            }
        }

        /// Stops the reader; the frames it delivered, or why it ended. Waits at most 3 s: a reader stuck in ReadSample
        /// is left behind (its event handle too) rather than holding up the camera's removal.
        fn shutdown(&mut self) -> Res<u64> {
            if self.finished {
                return Ok(0);
            }
            self.finished = true;
            self.stop.store(true, Ordering::Relaxed);
            match self.done.recv_timeout(Duration::from_secs(3)) {
                Ok(r) => {
                    unsafe {
                        let _ = CloseHandle(self.evt);
                    }
                    r
                }
                Err(_) => Err("webcam reader did not stop within 3 s: left running".into()),
            }
        }

        /// Stops the reader and adds what it delivered to `st`, printing why it ended if that was an error.
        fn finish(mut self, st: &mut CamStats) {
            let r = self.shutdown();
            let mut l = self.latest.lock().unwrap_or_else(|p| p.into_inner());
            st.frames += r.unwrap_or_else(|er| {
                eprintln!("webcam: {er}");
                l.n
            });
            st.delays.append(&mut l.delays);
            st.with_capture_time += l.with_capture_time;
            if st.layout.is_empty() {
                st.layout = std::mem::take(&mut l.layout);
            }
            st.name = self.name.clone();
            l.sample = None;
        }
    }

    impl Drop for Capture {
        fn drop(&mut self) {
            if let Err(er) = self.shutdown() {
                eprintln!("webcam: {er}");
            }
        }
    }

    /// Copies a webcam sample's NV12 rows (at `pitch`) into the mapped staging texture (at `dpitch`): the one CPU copy
    /// of a frame in vcamctl.
    unsafe fn copy_sample(sample: &IMFSample, pitch: usize, dst: &mut [u8], dpitch: usize) -> Res<()> {
        unsafe {
            let buf = sample.GetBufferByIndex(0).map_err(|e| e.to_string())?;
            let b2 = buf.cast::<IMF2DBuffer2>().ok();
            let mut ptr = core::ptr::null_mut();
            match &b2 {
                Some(b) => {
                    let (mut p, mut start, mut len) = (0i32, core::ptr::null_mut(), 0u32);
                    b.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut ptr, &mut p, &mut start, &mut len).map_err(|e| e.to_string())?;
                }
                None => buf.Lock(&mut ptr, None, None).map_err(|e| e.to_string())?,
            }
            let w = W as usize;
            for r in 0..H as usize * 3 / 2 {
                dst[r * dpitch..r * dpitch + w].copy_from_slice(core::slice::from_raw_parts(ptr.add(r * pitch), w));
            }
            match &b2 {
                Some(b) => b.Unlock2D(),
                None => buf.Unlock(),
            }
            .map_err(|e| e.to_string())
        }
    }

    /// `--backlight N` (VideoProcAmp BacklightCompensation for our capture sessions); -1 leaves it alone.
    static BACKLIGHT: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(-1);
    /// Live camera control requests from the settings file (`cam_backlight`, `cam_exposure`; `CAM_NONE`: none
    /// pending, `CAM_AUTO`: back to auto), taken by the capture thread between frames.
    pub(crate) const CAM_NONE: i32 = i32::MIN;
    use clearvideo::settings::CAM_AUTO;
    static CAM_BACKLIGHT: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(CAM_NONE);
    static CAM_EXPOSURE: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(CAM_NONE);
    /// AE2: exposure priority (`cam_exposure_priority`) and the camera's face detection flags (`cam_face_detect`).
    static CAM_EXP_PRIORITY: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(CAM_NONE);
    static CAM_FACE_DETECT: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(CAM_NONE);
    /// AE2: a pending exposure ROI request (`cam_roi`, fractions x0, y0, x1, y1).
    static CAM_ROI: std::sync::Mutex<Option<[f32; 4]>> = std::sync::Mutex::new(None);
    /// The webcam's exposure now (log2 s; `CAM_NONE`: unknown), a request to put every changed control back, and
    /// the capture session's count (the engine's AE starts again in a new session).
    static CAM_EXPOSURE_NOW: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(CAM_NONE);
    static CAM_RESTORE: AtomicBool = AtomicBool::new(false);
    static CAM_SESSION: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    /// The tone map in force as f32 bits (0: off) and its midtone mode (the JSON keys report them).
    static TONEMAP: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    static TONE_MID: AtomicBool = AtomicBool::new(false);
    /// `--tonemap S` / `--tone-mid` as given at start: what applies whenever the settings file does not set the key.
    static TONEMAP_START: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    static TONE_MID_START: AtomicBool = AtomicBool::new(false);

    /// MF_DEVSOURCE_ATTRIBUTE_FRAMESERVER_SHARE_MODE (mfidl.h; not in the windows crate 0.101).
    const FRAMESERVER_SHARE_MODE: GUID = GUID::from_u128(0x44d1a9bc_2999_4238_ae43_0730ceb2ab1b);

    /// The webcams (video capture devices other than our own camera): their names and activation objects.
    unsafe fn webcams() -> Res<(Vec<String>, Vec<IMFActivate>)> {
        unsafe {
            let mut a = None;
            MFCreateAttributes(&mut a, 1).map_err(|e| e.to_string())?;
            let a = a.unwrap();
            a.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID).map_err(|e| e.to_string())?;
            let (mut p, mut n) = (core::ptr::null_mut(), 0u32);
            MFEnumDeviceSources(&a, &mut p, &mut n).map_err(|e| e.to_string())?;
            let all: Vec<IMFActivate> = (0..n as usize).filter_map(|i| (*p.add(i)).take()).collect();
            CoTaskMemFree(Some(p as *const _));
            let mut names = vec![];
            let mut devs = vec![];
            for d in all {
                let mut w = windows::core::PWSTR::null();
                let mut len = 0;
                let nm = d.GetAllocatedString(&MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &mut w, &mut len).ok().map(|_| {
                    let s = w.to_string().unwrap_or_default();
                    CoTaskMemFree(Some(w.0 as *const _));
                    s
                });
                let nm = nm.unwrap_or_default();
                // An unnamed device could be our own probe: never pick it.
                if !nm.is_empty() && !nm.starts_with(FRIENDLY_NAME) {
                    names.push(nm);
                    devs.push(d);
                }
            }
            Ok((names, devs))
        }
    }

    fn capture_thread(dev_n: usize, share: bool, latest: &Mutex<Latest>, stop: &AtomicBool, evt: HANDLE, ready: &mpsc::Sender<Res<(String, Vec<String>)>>) -> Res<u64> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let (names, devs) = webcams()?;
            let Some(dev) = devs.get(dev_n) else {
                let er = format!("no webcam {dev_n}; cameras seen: {names:?}");
                let _ = ready.send(Err(er.clone()));
                return Err(er);
            };
            let opened = (|| -> Res<(IMFMediaSource, IMFSourceReader, u32, (u32, u32))> {
                if share {
                    // Frame Server sharing mode (Windows 11 24H2+): runs beside the app that controls the camera, in its type.
                    dev.SetUINT32(&FRAMESERVER_SHARE_MODE, 1).map_err(|e| format!("share mode: {e}"))?;
                }
                let src: IMFMediaSource = dev.ActivateObject().map_err(|e| format!("activate: {e}"))?;
                let reader = MFCreateSourceReaderFromMediaSource(&src, None).map_err(|e| format!("source reader: {e}"))?;
                let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
                let want = |t: &IMFMediaType| -> bool {
                    let size = t.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0);
                    let rate = t.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or(0);
                    let fps = (rate >> 32) as f64 / (rate as u32).max(1) as f64;
                    t.GetGUID(&MF_MT_SUBTYPE).ok() == Some(MFVideoFormat_NV12) && size == ((W as u64) << 32 | H as u64) && (fps - 30.0).abs() < 0.5
                };
                let mut k = 0;
                let native = loop {
                    if share {
                        // A sharing client cannot set the type: it takes the controlling app's.
                        break reader.GetCurrentMediaType(stream).map_err(|e| format!("shared type: {e}"))?;
                    }
                    match reader.GetNativeMediaType(stream, k) {
                        Ok(t) if want(&t) => break t,
                        Ok(_) => k += 1,
                        Err(_) => {
                            let _ = src.Shutdown();
                            return Err("no native NV12 1920x1080 30 fps type".into());
                        }
                    }
                };
                if !share {
                    reader.SetCurrentMediaType(stream, None, &native).map_err(|e| format!("set type: {e}"))?;
                }
                // The delivered type must be the native one: no converter in between.
                if !reader.GetCurrentMediaType(stream).is_ok_and(|t| want(&t)) {
                    let _ = src.Shutdown();
                    return Err("delivered type is not the native NV12 1920x1080 30 fps".into());
                }
                let yuv = (native.GetUINT32(&MF_MT_YUV_MATRIX).unwrap_or(0), native.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE).unwrap_or(0));
                Ok((src, reader, stream, yuv))
            })();
            let (src, reader, stream, yuv) = match opened {
                Ok(x) => x,
                Err(er) => {
                    let _ = dev.ShutdownObject();
                    let _ = ready.send(Err(er.clone()));
                    return Err(er);
                }
            };
            latest.lock().unwrap_or_else(|p| p.into_inner()).yuv = yuv;
            // Camera controls we change (--backlight N, live keys, the engine's AE) go back when this session ends, on
            // every exit (the guard's drop); a crash leaves the restore file, which is applied here first.
            let mut cam = CamControls::open(&names[dev_n], &src, load_restore(&names[dev_n]));
            if !cam.old.is_empty() {
                eprintln!("webcam: camera controls left changed by an earlier session ({}): restoring them", restore_path().map(|p| p.display().to_string()).unwrap_or_default());
                cam.restore();
            }
            let backlight = BACKLIGHT.load(Ordering::Relaxed);
            if backlight >= 0 {
                cam.set(PROCAMP, VideoProcAmp_BacklightCompensation.0, backlight);
            }
            CAM_EXPOSURE_NOW.store(cam.get(CAMERA, CameraControl_Exposure.0).map_or(CAM_NONE, |(v, _)| v), Ordering::Relaxed);
            CAM_SESSION.fetch_add(1, Ordering::Relaxed);
            let _ = ready.send(Ok((names[dev_n].clone(), names.clone())));
            let bytes = W as usize * H as usize * 3 / 2;
            let r = (|| -> Res<u64> {
                let mut got = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    if CAM_RESTORE.swap(false, Ordering::Relaxed) {
                        cam.restore();
                        CAM_EXPOSURE_NOW.store(cam.get(CAMERA, CameraControl_Exposure.0).map_or(CAM_NONE, |(v, _)| v), Ordering::Relaxed);
                    }
                    for (req, kind, prop) in [
                        (&CAM_BACKLIGHT, PROCAMP, VideoProcAmp_BacklightCompensation.0),
                        (&CAM_EXPOSURE, CAMERA, CameraControl_Exposure.0),
                        (&CAM_EXP_PRIORITY, KS_PRIO, 0),
                        (&CAM_FACE_DETECT, EXT_FLAGS, KSPROPERTY_CAMERACONTROL_EXTENDED_FACEDETECTION.0),
                    ] {
                        let want = req.swap(CAM_NONE, Ordering::Relaxed);
                        if want != CAM_NONE {
                            cam.set(kind, prop, want);
                        }
                    }
                    if let Some(r) = CAM_ROI.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        cam.set_roi(r);
                    }
                    let (mut f, mut t) = (0u32, 0i64);
                    let mut sample = None;
                    reader.ReadSample(stream, 0, None, Some(&mut f), Some(&mut t), Some(&mut sample)).map_err(|e| format!("ReadSample: {e}"))?;
                    let arrived = MFGetSystemTime();
                    if f & (MF_SOURCE_READERF_ENDOFSTREAM.0 | MF_SOURCE_READERF_ERROR.0) as u32 != 0 {
                        return Err(format!("webcam stream ended (flags {f:#x})"));
                    }
                    let Some(sample) = sample else { continue };
                    // the driver's QPC capture stamp; when the driver sets none, the sample time, which
                    // capture sources take from the same QPC clock, when it reads as a plausible age (0 to 1 s)
                    let cap_t = sample
                        .GetUINT64(&MFSampleExtension_DeviceReferenceSystemTime)
                        .ok()
                        .or_else(|| (0..10_000_000).contains(&(arrived - t)).then_some(t as u64));
                    // Check the layout here (no copy): rows may be padded, and chroma must follow the 1080 luma rows.
                    let buf = sample.GetBufferByIndex(0).map_err(|e| e.to_string())?;
                    let (pitch, len, two_d) = match buf.cast::<IMF2DBuffer2>() {
                        Ok(b2) => {
                            let (mut ptr, mut pitch, mut start, mut len) = (core::ptr::null_mut(), 0i32, core::ptr::null_mut(), 0u32);
                            b2.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut ptr, &mut pitch, &mut start, &mut len).map_err(|e| e.to_string())?;
                            let _ = b2.Unlock2D();
                            (pitch, len as usize, true)
                        }
                        Err(_) => (W as i32, buf.GetCurrentLength().map_err(|e| e.to_string())? as usize, false),
                    };
                    let rows = H as usize * 3 / 2;
                    // Less than a row of slack: chroma then sits right after the 1080 luma rows (a padded height would not).
                    let need = pitch as usize * rows;
                    if pitch < W as i32 || len < need || len >= need + pitch as usize || (!two_d && len != bytes) {
                        return Err(format!("webcam frame layout: pitch {pitch}, {len} bytes, 2D {two_d} (need pitch >= {W} and pitch x {rows} bytes, under a row of slack)"));
                    }
                    {
                        let mut l = latest.lock().unwrap_or_else(|p| p.into_inner());
                        if l.layout.is_empty() {
                            l.layout = format!("pitch {pitch}, {len} bytes, 2D buffer {two_d}");
                        }
                        l.sample = Some(SendSample(sample));
                        l.pitch = pitch as usize;
                        l.time = arrived;
                        l.n += 1;
                        if let Some(c) = cap_t {
                            l.with_capture_time += 1;
                            if l.delays.len() < 1_000_000 {
                                l.delays.push(arrived - c as i64);
                            }
                        }
                    }
                    got += 1;
                    // the camera's exposure as it is now (auto moves it), for the engine's once-a-second dn line
                    if got % 30 == 0 {
                        CAM_EXPOSURE_NOW.store(cam.get(CAMERA, CameraControl_Exposure.0).map_or(CAM_NONE, |(v, _)| v), Ordering::Relaxed);
                    }
                    let _ = SetEvent(evt);
                }
                Ok(got)
            })();
            cam.restore();
            drop(cam);
            let _ = src.Shutdown();
            let _ = dev.ShutdownObject();
            r
        }
    }

    /// Which interface a camera control goes through (the restore file's first number; 0 and 1 as before).
    const PROCAMP: i32 = 0; // IAMVideoProcAmp
    const CAMERA: i32 = 1; // IAMCameraControl
    const KS_PRIO: i32 = 2; // exposure priority over IKsControl (no IAMCameraControl entry)
    const EXT_FLAGS: i32 = 3; // an extended control's flags (IMFExtendedCameraController); value = flags
    const EXT_ROI: i32 = 4; // the exposure ROI's rect; property = coordinate 0..3 (x0, y0, x1, y1), value Q31

    fn kind_name(kind: i32) -> &'static str {
        ["procamp", "camera", "ks", "extended", "exposure roi"].get(kind as usize).copied().unwrap_or("?")
    }

    /// Exposure priority over IKsControl: (value, flags) get, or set.
    unsafe fn ks_prio(ks: &IKsControl, set: Option<(i32, u32)>) -> windows::core::Result<(i32, u32)> {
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

    /// The webcam controls this capture session changed, each with its value and flags before (kind: `PROCAMP`,
    /// `CAMERA`, `KS_PRIO`, `EXT_FLAGS`; property; value; flags). Saved to the restore file at each change, put back by
    /// `restore` and on drop (every exit of the capture thread, a panic included).
    struct CamControls {
        /// The webcam's name: the restore file names it, and a file for another camera is left alone.
        dev: String,
        vp: Option<IAMVideoProcAmp>,
        cc: Option<IAMCameraControl>,
        ks: Option<IKsControl>,
        ext: Option<IMFExtendedCameraController>,
        old: Vec<(i32, i32, i32, i32)>,
    }

    impl CamControls {
        fn open(dev: &str, src: &IMFMediaSource, old: Vec<(i32, i32, i32, i32)>) -> CamControls {
            let ext = src.cast::<IMFGetService>().ok().and_then(|g| unsafe { g.GetService(&GUID::zeroed()) }.ok());
            CamControls { dev: dev.to_string(), vp: src.cast().ok(), cc: src.cast().ok(), ks: src.cast().ok(), ext, old }
        }

        /// An extended control, filter level first, then the first stream (pin-level controls).
        fn ext_control(&self, id: i32) -> Option<IMFExtendedCameraControl> {
            let ext = self.ext.as_ref()?;
            [MF_CAPTURE_ENGINE_MEDIASOURCE.0, 0].into_iter().find_map(|at| unsafe { ext.GetExtendedCameraControl(at, id as u32) }.ok())
        }

        fn get(&self, kind: i32, prop: i32) -> Option<(i32, i32)> {
            let (mut v, mut f) = (0, 0);
            unsafe {
                match kind {
                    CAMERA => self.cc.as_ref()?.Get(prop, &mut v, &mut f).ok()?,
                    PROCAMP => self.vp.as_ref()?.Get(prop, &mut v, &mut f).ok()?,
                    KS_PRIO => return ks_prio(self.ks.as_ref()?, None).ok().map(|(v, f)| (v, f as i32)),
                    EXT_FLAGS => return Some((self.ext_control(prop)?.GetFlags() as i32, 0)),
                    EXT_ROI => return self.roi().map(|r| (r[prop as usize & 3], 0)),
                    _ => return None,
                }
            }
            Some((v, f))
        }

        fn put(&self, kind: i32, prop: i32, v: i32, f: i32) -> std::result::Result<(), String> {
            let missing = || "no such control interface on this source".to_string();
            let r = unsafe {
                match kind {
                    CAMERA => self.cc.as_ref().ok_or_else(missing)?.Set(prop, v, f),
                    PROCAMP => self.vp.as_ref().ok_or_else(missing)?.Set(prop, v, f),
                    KS_PRIO => ks_prio(self.ks.as_ref().ok_or_else(missing)?, Some((v, f as u32))).map(|_| ()),
                    EXT_FLAGS => {
                        let c = self.ext_control(prop).ok_or_else(missing)?;
                        c.SetFlags(v as u32 as u64).and_then(|_| c.CommitSettings())
                    }
                    _ => return Err(missing()),
                }
            };
            r.map_err(|e| e.to_string())
        }

        /// The exposure ROI's rect (Q31 fractions x0, y0, x1, y1): RoiIspControl's payload is a header {size, count,
        /// u64} then per control {id, ROI count, result, reserved} and its ROIs (ROI_INFO {rect, u64 flags, weight,
        /// type} + u64 reserved: 40 B). With `set`, writes that rect and commits.
        fn roi_io(&self, set: Option<[i32; 4]>) -> std::result::Result<[i32; 4], String> {
            let c = self.ext_control(KSPROPERTY_CAMERACONTROL_EXTENDED_ROI_ISPCONTROL.0).ok_or("no RoiIspControl on this source")?;
            let (mut ptr, mut len) = (core::ptr::null_mut(), 0u32);
            unsafe { c.LockPayload(&mut ptr, &mut len) }.map_err(|e| format!("RoiIspControl payload: {e}"))?;
            let b = unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) };
            let found = roi_offset(b, KSPROPERTY_CAMERACONTROL_EXTENDED_EXPOSUREMODE.0 as u32);
            let r = found.map(|o| core::array::from_fn(|k| i32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap())));
            if let (Some(o), Some(want)) = (found, set) {
                for (k, v) in want.iter().enumerate() {
                    b[o + 4 * k..o + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            let _ = unsafe { c.UnlockPayload() };
            let r = r.ok_or("no exposure ROI in RoiIspControl")?;
            if set.is_some() {
                unsafe { c.CommitSettings() }.map_err(|e| format!("RoiIspControl commit: {e}"))?;
            }
            Ok(r)
        }

        fn roi(&self) -> Option<[i32; 4]> {
            self.roi_io(None).ok()
        }

        /// Sets the exposure ROI to fractions `[x0, y0, x1, y1]`, first saving its rect before.
        fn set_roi(&mut self, f: [f32; 4]) {
            let Some(r) = self.roi() else {
                eprintln!("webcam: exposure roi not available on this source");
                return;
            };
            if !self.old.iter().any(|o| o.0 == EXT_ROI) {
                self.old.extend((0..4).map(|k| (EXT_ROI, k, r[k as usize], 0)));
                save_restore(&self.dev, &self.old);
            }
            let want = f.map(|x| (x as f64 * 2f64.powi(31)).clamp(0.0, i32::MAX as f64) as i32);
            match self.roi_io(Some(want)) {
                Ok(_) => eprintln!("webcam: exposure roi {r:?} -> {want:?} (Q31; {f:?})"),
                Err(e) => eprintln!("webcam: exposure roi not set to {f:?}: {e}"),
            }
        }

        /// Sets a control to `want` (`CAM_AUTO`: auto mode at its current value; for `EXT_FLAGS`, the flags), first
        /// saving its value before.
        fn set(&mut self, kind: i32, prop: i32, want: i32) {
            let name = kind_name(kind);
            let Some((v, f)) = self.get(kind, prop) else {
                eprintln!("webcam: {name} control {prop} not available on this source");
                return;
            };
            if !self.old.iter().any(|o| o.0 == kind && o.1 == prop) {
                self.old.push((kind, prop, v, f));
                save_restore(&self.dev, &self.old);
            }
            let auto = want == CAM_AUTO;
            let (nv, nf) = match kind {
                CAMERA if auto => (v, CameraControl_Flags_Auto.0),
                CAMERA => (want, CameraControl_Flags_Manual.0),
                PROCAMP if auto => (v, VideoProcAmp_Flags_Auto.0),
                PROCAMP => (want, VideoProcAmp_Flags_Manual.0),
                KS_PRIO => (want, 2), // KSPROPERTY_CAMERACONTROL_FLAGS_MANUAL
                _ => (want, 0),
            };
            match self.put(kind, prop, nv, nf) {
                Ok(()) => {
                    eprintln!("webcam: {name} control {prop}: {v} -> {}", if auto { "auto".into() } else { nv.to_string() });
                    if kind == CAMERA && prop == CameraControl_Exposure.0 {
                        CAM_EXPOSURE_NOW.store(nv, Ordering::Relaxed);
                    }
                }
                Err(e) => eprintln!("webcam: {name} control {prop} not set to {want}: {e}"),
            }
        }

        /// Puts every changed control back (last changed first) and removes the restore file once all went back.
        fn restore(&mut self) {
            let mut failed = vec![];
            // the ROI's four coordinates go back in one write
            let roi: Vec<_> = self.old.iter().copied().filter(|o| o.0 == EXT_ROI).collect();
            if let Some(mut r) = (!roi.is_empty()).then(|| self.roi()).flatten() {
                roi.iter().for_each(|&(_, k, v, _)| r[k as usize & 3] = v);
                match self.roi_io(Some(r)) {
                    Ok(_) => eprintln!("webcam: exposure roi restored to {r:?}"),
                    Err(e) => {
                        eprintln!("webcam: exposure roi NOT restored to {r:?} ({e}): kept in the restore file");
                        failed.extend(roi.iter().rev());
                    }
                }
            } else if !roi.is_empty() {
                eprintln!("webcam: exposure roi NOT restored (control not available): kept in the restore file");
                failed.extend(roi.iter().rev());
            }
            for &(kind, prop, v, f) in self.old.iter().rev().filter(|o| o.0 != EXT_ROI) {
                match self.put(kind, prop, v, f) {
                    Ok(()) => eprintln!("webcam: {} control {prop} restored to {v} (flags {f})", kind_name(kind)),
                    Err(e) => {
                        eprintln!("webcam: {} control {prop} NOT restored to {v} ({e}): kept in the restore file", kind_name(kind));
                        failed.push((kind, prop, v, f));
                    }
                }
            }
            failed.reverse();
            self.old = failed;
            if self.old.is_empty() {
                if let Some(p) = restore_path() {
                    let _ = std::fs::remove_file(p);
                }
            } else {
                save_restore(&self.dev, &self.old);
            }
        }
    }

    impl Drop for CamControls {
        fn drop(&mut self) {
            if !self.old.is_empty() {
                self.restore();
            }
        }
    }

    /// The byte offset of control `id`'s first ROI rect in a RoiIspControl payload (see `CamControls::roi_io`).
    fn roi_offset(b: &[u8], id: u32) -> Option<usize> {
        let u = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
        let mut o = 16;
        for _ in 0..u(4)?.min(8) {
            let (cid, rois) = (u(o)?, u(o + 4)? as usize);
            if cid == id && rois >= 1 && b.len() >= o + 16 + 16 {
                return Some(o + 16);
            }
            o += 16 + 40 * rois.min(8);
        }
        None
    }

    /// `%LOCALAPPDATA%\deSpudder\camera-restore.json`: the webcam controls a session changed and their values before.
    fn restore_path() -> Option<std::path::PathBuf> {
        std::env::var_os("LOCALAPPDATA").map(|a| std::path::Path::new(&a).join("deSpudder").join("camera-restore.json"))
    }

    fn save_restore(dev: &str, old: &[(i32, i32, i32, i32)]) {
        let Some(p) = restore_path() else { return };
        let rows: Vec<String> = old.iter().map(|&(kind, prop, v, f)| format!("[{kind}, {prop}, {v}, {f}]")).collect();
        let name: String = dev.chars().filter(|c| *c != '"' && *c != '\\').collect();
        let text = format!("{{\"device\": \"{name}\", \"controls\": [{}]}}\n", rows.join(", "));
        if let Err(e) = p.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|_| std::fs::write(&p, text)) {
            eprintln!("webcam: restore file {}: {e}", p.display());
        }
    }

    /// The restore file's controls for webcam `dev` (none when absent, or when the file names another camera).
    fn load_restore(dev: &str) -> Vec<(i32, i32, i32, i32)> {
        let Some(text) = restore_path().and_then(|p| std::fs::read_to_string(p).ok()) else { return vec![] };
        let (name, old) = parse_restore(&text);
        let mine: String = dev.chars().filter(|c| *c != '"' && *c != '\\').collect();
        if name != mine {
            eprintln!("webcam: the restore file is for {name:?}, not {dev:?}: left alone");
            return vec![];
        }
        old
    }

    /// The file's device name and controls: every integer after "controls", four per control.
    fn parse_restore(text: &str) -> (String, Vec<(i32, i32, i32, i32)>) {
        let name = text.split_once("\"device\": \"").and_then(|(_, r)| r.split_once('"')).map_or("", |(n, _)| n).to_string();
        let rest = text.split_once("\"controls\"").map_or("", |(_, r)| r);
        let nums: Vec<i32> = rest.split(|c: char| !(c.is_ascii_digit() || c == '-')).filter_map(|t| t.parse().ok()).collect();
        (name, nums.chunks_exact(4).map(|c| (c[0], c[1], c[2], c[3])).collect())
    }

    /// `vcamctl restore-camera`: puts back what the restore file holds on webcam `dev_n`, for a crashed session.
    fn restore_camera(dev_n: usize) -> Res<Vec<(&'static str, String)>> {
        unsafe {
            let (names, devs) = webcams()?;
            let dev = devs.get(dev_n).ok_or(format!("no webcam {dev_n}; cameras seen: {names:?}"))?;
            let old = load_restore(&names[dev_n]);
            if old.is_empty() {
                return Ok(vec![("restored", "0".into()), ("note", "\"no restore file for this webcam: nothing to do\"".into())]);
            }
            let src: IMFMediaSource = dev.ActivateObject().map_err(|e| format!("activate: {e}"))?;
            let n = old.len();
            let mut cam = CamControls::open(&names[dev_n], &src, old);
            cam.restore();
            let left = cam.old.len();
            cam.old.clear(); // kept in the file; no second try on drop
            let _ = src.Shutdown();
            let _ = dev.ShutdownObject();
            Ok(vec![("restored", (n - left).to_string()), ("failed", left.to_string())])
        }
    }

    // ------------------------------------------------------------ consume (app side)

    fn consume(gpu: bool, frames: usize) -> Res<(Vec<(&'static str, String)>, i32)> {
        unsafe { consume_inner(gpu, frames).map_err(|e| e.to_string()) }
    }

    /// Windows lists a virtual camera as "<name> (Windows Virtual Camera)": match the name as a prefix. Returns the
    /// source, or every name it saw.
    unsafe fn find_camera() -> Result<std::result::Result<IMFMediaSource, Vec<String>>> {
        unsafe {
            let mut a = None;
            MFCreateAttributes(&mut a, 1)?;
            let a = a.unwrap();
            a.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
            let mut list = core::ptr::null_mut();
            let mut n = 0u32;
            MFEnumDeviceSources(&a, &mut list, &mut n)?;
            let acts = core::slice::from_raw_parts_mut(list, n as usize);
            let (mut found, mut names) = (None, vec![]);
            for act in acts.iter_mut() {
                if let Some(act) = act.take() {
                    let mut p = windows::core::PWSTR::null();
                    let mut len = 0u32;
                    if act.GetAllocatedString(&MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &mut p, &mut len).is_ok() {
                        let name = p.to_string().unwrap_or_default();
                        CoTaskMemFree(Some(p.0 as *const _));
                        if found.is_none() && name.starts_with(FRIENDLY_NAME) {
                            eprintln!("opening \"{name}\"");
                            found = Some(act.ActivateObject::<IMFMediaSource>());
                        }
                        names.push(name);
                    }
                }
            }
            CoTaskMemFree(Some(list as *const _));
            match found {
                Some(src) => Ok(Ok(src?)),
                None => Ok(Err(names)),
            }
        }
    }

    unsafe fn consume_inner(gpu: bool, frames: usize) -> std::result::Result<(Vec<(&'static str, String)>, i32), String> {
        unsafe {
            // The camera appears only once vcamctl registers it, which with --webcam waits for the webcam to open (over
            // 10 s): look for up to 25 s.
            let mut tries = 0;
            let src = loop {
                match find_camera().map_err(|e| e.to_string())? {
                    Ok(s) => break s,
                    Err(names) if tries >= 25 => {
                        return Err(format!("no camera named \"{FRIENDLY_NAME}...\" (is vcamctl run going?); cameras seen: {names:?}"));
                    }
                    Err(_) => {
                        tries += 1;
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
            };
            let mut a = None;
            MFCreateAttributes(&mut a, 2).map_err(|e| e.to_string())?;
            let a = a.unwrap();
            let mut _mgr_keep = None;
            let mut our_dev: Option<ID3D11Device> = None;
            if gpu {
                let mut dev = None;
                D3D11CreateDevice(None, D3D_DRIVER_TYPE_HARDWARE, HMODULE::default(), D3D11_CREATE_DEVICE_VIDEO_SUPPORT, Some(&[D3D_FEATURE_LEVEL_11_1]), D3D11_SDK_VERSION, Some(&mut dev), None, None)
                    .map_err(|e| e.to_string())?;
                let dev = dev.unwrap();
                if let Ok(mt) = dev.cast::<ID3D11Multithread>() {
                    let _ = mt.SetMultithreadProtected(true);
                }
                let (mut token, mut mgr) = (0u32, None);
                MFCreateDXGIDeviceManager(&mut token, &mut mgr).map_err(|e| e.to_string())?;
                let mgr = mgr.unwrap();
                mgr.ResetDevice(&dev, token).map_err(|e| e.to_string())?;
                a.SetUnknown(&MF_SOURCE_READER_D3D_MANAGER, &mgr).map_err(|e| e.to_string())?;
                _mgr_keep = Some(mgr);
                our_dev = Some(dev);
            }
            let reader = MFCreateSourceReaderFromMediaSource(&src, &a).map_err(|e| format!("source reader: {e}"))?;
            let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
            let ty = MFCreateMediaType().map_err(|e| e.to_string())?;
            ty.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(|e| e.to_string())?;
            ty.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12).map_err(|e| e.to_string())?;
            ty.SetUINT64(&MF_MT_FRAME_SIZE, ((W as u64) << 32) | H as u64).map_err(|e| e.to_string())?;
            reader.SetCurrentMediaType(stream, None, &ty).map_err(|e| format!("set NV12 1080p: {e}"))?;

            let t0 = Instant::now();
            // ReadSample blocks: if no frame comes for 15 s, say where to look and stop.
            static PROGRESS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            std::thread::spawn(|| {
                let mut last = (usize::MAX, Instant::now());
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let p = PROGRESS.load(Ordering::Relaxed);
                    if p != last.0 {
                        last = (p, Instant::now());
                    } else if last.1.elapsed() > Duration::from_secs(15) {
                        eprintln!("no frame for 15 s after {p} frames: is vcamctl run going? See %ProgramData%\\deSpudder\\logs\\vcamsrc.log");
                        std::process::exit(3);
                    }
                }
            });
            let (mut got, mut dxgi, mut stamp_checked, mut stamp_ok, mut gaps) = (0usize, 0usize, 0usize, 0usize, 0usize);
            let mut first_tex = String::new();
            let mut times = vec![];
            let mut arrivals = vec![];
            let mut calls = vec![]; // when each ReadSample that returned a frame was called
            let (mut last_arrival, mut app_work) = (None::<i64>, vec![]); // frame arrival to the very next ReadSample call
            let mut first_ms = None;
            while got < frames && t0.elapsed() < Duration::from_secs(60 + frames as u64 / 10) {
                let (mut flags, mut ts, mut sample) = (0u32, 0i64, None);
                let called = MFGetSystemTime();
                if let Some(a) = last_arrival.take() {
                    app_work.push((called - a) as f64 / 1e4);
                }
                reader.ReadSample(stream, 0, None, Some(&mut flags), Some(&mut ts), Some(&mut sample)).map_err(|e| format!("ReadSample: {e}"))?;
                if flags & MF_SOURCE_READERF_STREAMTICK.0 as u32 != 0 {
                    gaps += 1;
                }
                if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 || flags & MF_SOURCE_READERF_ERROR.0 as u32 != 0 {
                    break;
                }
                let Some(sample) = sample else { continue };
                first_ms.get_or_insert(t0.elapsed().as_secs_f64() * 1e3);
                got += 1;
                PROGRESS.store(got, Ordering::Relaxed);
                times.push(ts);
                let arrived = MFGetSystemTime();
                arrivals.push(arrived);
                calls.push(called);
                last_arrival = Some(arrived);
                let buf = sample.GetBufferByIndex(0).map_err(|e| e.to_string())?;
                // GPU samples are counted and also read back (MF copies a DXGI buffer to memory on Lock2D), so the
                // stamp is checked on both paths; a buffer that cannot be locked is counted, not failed.
                if let Ok(dx) = buf.cast::<IMFDXGIBuffer>() {
                    // Where the GPU sample came from: a texture shared from another process (Frame Server) carries
                    // the shared flags; one this app's MF pipeline uploaded itself does not.
                    if dxgi == 0 {
                        let mut p = core::ptr::null_mut();
                        if dx.GetResource(&ID3D11Texture2D::IID, &mut p).is_ok() {
                            let t = ID3D11Texture2D::from_raw(p);
                            let mut d = D3D11_TEXTURE2D_DESC::default();
                            t.GetDesc(&mut d);
                            first_tex = format!(
                                "misc {:#x}, bind {:#x}, on the app's device {}, adapter {:?}",
                                d.MiscFlags,
                                d.BindFlags,
                                t.GetDevice().ok().zip(our_dev.as_ref()).is_some_and(|(a, b)| a.as_raw() == b.as_raw()),
                                t.GetDevice().ok().as_ref().and_then(luid)
                            );
                        }
                    }
                    dxgi += 1;
                }
                let (mut p, mut pitch) = (core::ptr::null_mut(), 0i32);
                let b2 = buf.cast::<IMF2DBuffer>().ok();
                let locked = match &b2 {
                    Some(b) => b.Lock2D(&mut p, &mut pitch).is_ok(),
                    None => {
                        pitch = W as i32;
                        buf.Lock(&mut p, None, None).is_ok()
                    }
                };
                if locked && pitch >= W as i32 {
                    let y = core::slice::from_raw_parts(p, pitch as usize * STAMP_BLOCK);
                    stamp_checked += 1;
                    stamp_ok += (read_stamp(y, pitch as usize) == ts) as usize;
                    match &b2 {
                        Some(b) => {
                            let _ = b.Unlock2D();
                        }
                        None => {
                            let _ = buf.Unlock();
                        }
                    }
                }
            }
            let _ = src.Shutdown();
            let (med, p95, n) = intervals(&times);
            // Engine stamp to app arrival, both on MFGetSystemTime: the transport's latency.
            let mut lat: Vec<f64> = times.iter().zip(&arrivals).map(|(t, a)| (a - t) as f64 / 1e4).collect();
            lat.sort_by(f64::total_cmp);
            let lat_med = lat.get(lat.len() / 2).copied().unwrap_or(0.0);
            let lat_p95 = lat.get((lat.len() * 95 / 100).min(lat.len().saturating_sub(1))).copied().unwrap_or(0.0);
            let lat_p99 = lat.get((lat.len() * 99 / 100).min(lat.len().saturating_sub(1))).copied().unwrap_or(0.0);
            // Where a latency tail comes from. Each frame's latency splits exactly into time queued waiting for the app
            // to ask (stamp to ReadSample call, 0 if the call came first) and the stack's own delay (the rest); the
            // mean of each part over the frames at or above the p99 says which one makes the tail.
            let p99 = |mut v: Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v.get((v.len() * 99 / 100).min(v.len().saturating_sub(1))).copied().unwrap_or(0.0)
            };
            let (mut tail_queued, mut tail_stack, mut tail_n) = (0.0, 0.0, 0usize);
            for ((t, c), a) in times.iter().zip(&calls).zip(&arrivals) {
                if (a - t) as f64 / 1e4 >= lat_p99 {
                    let start = (*t).max(*c);
                    tail_queued += (start - t) as f64 / 1e4;
                    tail_stack += (a - start) as f64 / 1e4;
                    tail_n += 1;
                }
            }
            let tail_n = tail_n.max(1) as f64;
            let app_work_p99 = p99(app_work);
            // --gpu must really get GPU samples; without it the stamp must be read on every frame it could lock.
            let pass = got == frames && stamp_ok == stamp_checked && if gpu { dxgi > 0 } else { stamp_checked > 0 };
            Ok((
                vec![
                    ("mode", q("consume")),
                    ("gpu_requested", gpu.to_string()),
                    ("frames_asked", frames.to_string()),
                    ("frames_read", got.to_string()),
                    ("first_frame_ms", format!("{:.1}", first_ms.unwrap_or(-1.0))),
                    ("wall_s", format!("{:.3}", t0.elapsed().as_secs_f64())),
                    ("dxgi_samples", dxgi.to_string()),
                    ("stream_ticks", gaps.to_string()),
                    ("sample_interval_median_ms", format!("{med:.3}")),
                    ("sample_interval_p95_ms", format!("{p95:.3}")),
                    ("sample_intervals", n.to_string()),
                    ("stamp_checked", stamp_checked.to_string()),
                    ("stamp_equals_sample_time", stamp_ok.to_string()),
                    ("app_adapter_luid", q(&format!("{:?}", our_dev.as_ref().and_then(luid)))),
                    ("first_dxgi_texture", q(&first_tex)),
                    ("engine_to_app_median_ms", format!("{lat_med:.3}")),
                    ("engine_to_app_p95_ms", format!("{lat_p95:.3}")),
                    ("engine_to_app_p99_ms", format!("{lat_p99:.3}")), // R2-PLAN H3's criterion is p99
                    ("tail_queued_ms", format!("{:.3}", tail_queued / tail_n)),
                    ("tail_stack_ms", format!("{:.3}", tail_stack / tail_n)),
                    ("app_work_p99_ms", format!("{app_work_p99:.3}")),
                    ("pass", pass.to_string()),
                ],
                if pass { 0 } else { 2 },
            ))
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn intervals_median() {
            let (m, p, n) = super::intervals(&[0, 333_333, 666_666, 1_000_000]);
            assert_eq!(n, 3);
            assert!((m - 33.333).abs() < 0.01 && (p - 33.334).abs() < 0.01);
        }
    }
}
