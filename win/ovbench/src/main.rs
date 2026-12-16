//! Round 1 H1 and H2 through the openvino crate, the runtime path the engine will use (plans/R1-PLAN.md).
//!
//!   ovbench --lib <openvino_c.dll> --models <dir> h1 [--device NPU] [--nets a,b] [--variant f32|u8] [--yunet-rows R] [--tensor own|request]
//!   ovbench --lib <openvino_c.dll> --models <dir> h2 --schedule <h2-CPU-*.json> --inputs <dir> [--device NPU]
//!       [--seconds S] [--hands] [--nets a,b] [--rate HZ] [--workload DEFAULT|EFFICIENT] [--tiles N] [--no-infer]
//!       [--variant f32|u8] [--yunet-rows R] [--tensor own|request]
//!
//! H1, per net: cold compile (cache dir deleted first) and its first inference, warm-cache compile and its first
//! inference, 100 warm-up + 1000 timed runs back to back, 300 paced at the net's cadence: median, p99, max ms,
//! EXECUTION_DEVICES, process CPU time / wall time.
//! H2 replays the schedule win/ov_h1h2.py wrote on the CPU (`--no-pace --dump-inputs`): gestures.Tracker's plan of which
//! nets run on which frame, at the recording's own timestamps. Each frame's requests start from this one thread; the
//! timed window is the first submit to the last result. Inputs are one real preprocessed input per net
//! (`<inputs>/<net>.bin`; random in range if absent): dense nets, so content does not change their latency.
//! Results (numbers only) go to <out>/<mode>-<device>-<unix time>.json.
//! Power knobs (N1, h2 only): --rate HZ plays the schedule's frames at a fixed rate (same per-frame net plan, frame i at
//! i/HZ s); --workload sets WORKLOAD_TYPE on each compiled model and reads it back; --tiles sets NPU_TILES before compile
//! (own cache folder per setting) and the compiled blob's hash is recorded for every net; --no-infer is the harness-only
//! control: same loop and sleeps, nothing compiled and no inference (OpenVINO is only loaded, at start-up).
//! Input knobs (efficiency spec fixes 3 and 4, h1 and h2): --variant u8 loads the prepared models from <models>/prepared
//! (win/prep_models.py: u8 NHWC input, conversion, scale and layout in the graph; YuNet 1-channel) and feeds bytes;
//! --yunet-rows 640|384|192 picks YuNet's prepared size (640x640, 384x640, 192x320; u8 only); --tensor request writes
//! the input into the request's own tensor (get_input_tensor) instead of setting a tensor of ours (own, the default).
//! Each setting compiles into its own cache folder.

use openvino::{Core, DeviceType, ElementType, InferRequest, PropertyKey, RwPropertyKey, Tensor};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

const NETS: [(&str, &str, f64); 5] = [
    // name, file, upstream cadence period (s)
    ("yunet", "yunet.onnx", 2.0 / 30.0),
    ("svdlut", "svdlut_ppr10k_c_backbone.onnx", 1.0 / 30.0),
    ("longpipe", "medium_matting_landscape.onnx", 1.0 / 30.0),
    ("palm", "palm_detection_mediapipe_2023feb.onnx", 0.5),
    ("landmarks", "handpose_estimation_mediapipe_2023feb.onnx", 0.1),
];

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Nets that were requested but did not run (missing model, failed compile, knob not applied): the run exits 1 and lists them.
static FAILED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

struct Args {
    mode: String,
    lib: Option<PathBuf>,
    models: PathBuf,
    out: PathBuf,
    device: String,
    nets: Vec<String>,
    schedule: Option<PathBuf>,
    inputs: Option<PathBuf>,
    seconds: Option<f64>,
    hands: bool,
    rate: Option<f64>,
    workload: Option<String>,
    tiles: Option<u32>,
    no_infer: bool,
    variant: String,
    yunet_rows: Option<u32>,
    tensor: String,
}

fn parse_args() -> Res<Args> {
    let mut it = std::env::args().skip(1);
    let data = std::env::var_os("DESPUDDER_DATA").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("USERPROFILE").or(std::env::var_os("HOME")).unwrap_or_default())
            .join("Projects")
            .join("deSpudder")
    });
    let mut a = Args {
        mode: String::new(),
        lib: None,
        models: data.join("models"),
        out: data.join("results"),
        device: "NPU".into(),
        nets: NETS.iter().map(|n| n.0.to_string()).collect(),
        schedule: None,
        inputs: None,
        seconds: None,
        hands: false,
        rate: None,
        workload: None,
        tiles: None,
        no_infer: false,
        variant: "f32".into(),
        yunet_rows: None,
        tensor: "own".into(),
    };
    while let Some(s) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{s} needs a value"));
        match s.as_str() {
            "h1" | "h2" => a.mode = s.clone(),
            "--lib" => a.lib = Some(val()?.into()),
            "--models" => a.models = val()?.into(),
            "--out" => a.out = val()?.into(),
            "--device" => a.device = val()?,
            "--nets" => a.nets = val()?.split(',').map(String::from).collect(),
            "--schedule" => a.schedule = Some(val()?.into()),
            "--inputs" => a.inputs = Some(val()?.into()),
            "--seconds" => a.seconds = Some(val()?.parse()?),
            "--hands" => a.hands = true,
            "--rate" => a.rate = Some(val()?.parse::<f64>().ok().filter(|r| r.is_finite() && *r > 0.0).ok_or("--rate needs a finite Hz > 0")?),
            "--workload" => a.workload = Some(val()?),
            "--tiles" => a.tiles = Some(val()?.parse()?),
            "--no-infer" => a.no_infer = true,
            "--variant" => a.variant = val()?,
            "--yunet-rows" => a.yunet_rows = Some(val()?.parse()?),
            "--tensor" => a.tensor = val()?,
            _ => return Err(format!("unknown argument {s}").into()),
        }
    }
    if a.mode.is_empty() {
        return Err("usage: ovbench [--lib openvino_c.dll] [--models dir] h1|h2 ... (see the source header)".into());
    }
    if let Some(n) = a.nets.iter().find(|n| !NETS.iter().any(|m| m.0 == n.as_str())) {
        return Err(format!("unknown net {n}").into());
    }
    if a.mode == "h1" && (a.rate.is_some() || a.workload.is_some() || a.tiles.is_some() || a.no_infer) {
        return Err("--rate, --workload, --tiles and --no-infer are h2 options".into());
    }
    if a.no_infer && (a.workload.is_some() || a.tiles.is_some()) {
        return Err("--no-infer compiles nothing: --workload and --tiles would be ignored".into());
    }
    if a.workload.as_deref().is_some_and(|w| w != "DEFAULT" && w != "EFFICIENT") {
        return Err("--workload is DEFAULT or EFFICIENT".into());
    }
    if a.tiles.is_some() && a.device != "NPU" {
        return Err("--tiles is an NPU property".into());
    }
    if a.variant != "f32" && a.variant != "u8" {
        return Err("--variant is f32 or u8".into());
    }
    if a.tensor != "own" && a.tensor != "request" {
        return Err("--tensor is own or request".into());
    }
    if a.yunet_rows.is_some() && a.variant != "u8" {
        return Err("--yunet-rows needs --variant u8 (the prepared models)".into());
    }
    if a.yunet_rows.is_some_and(|r| ![640, 384, 192].contains(&r)) {
        return Err("--yunet-rows is 640, 384 or 192".into());
    }
    if a.mode == "h2" && a.schedule.is_none() {
        return Err("h2 needs --schedule".into());
    }
    Ok(a)
}

/// (median, p99, max) of a sample in ms; percentiles interpolate linearly, as numpy's default.
fn quantiles(ms: &[f64]) -> (f64, f64, f64) {
    let mut v = ms.to_vec();
    v.sort_by(f64::total_cmp);
    let q = |p: f64| {
        let x = p * (v.len() - 1) as f64;
        let i = x.floor() as usize;
        v[i] + (v[(i + 1).min(v.len() - 1)] - v[i]) * (x - i as f64)
    };
    (q(0.5), q(0.99), v[v.len() - 1])
}

fn stats(ms: &[f64]) -> String {
    if ms.is_empty() {
        return "{\"n\": 0}".into();
    }
    let (m, p, x) = quantiles(ms);
    format!("{{\"n\": {}, \"median\": {m:.4}, \"p99\": {p:.4}, \"max\": {x:.4}}}", ms.len())
}

fn median_p99(ms: &[f64]) -> (f64, f64) {
    if ms.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let (m, p, _) = quantiles(ms);
    (m, p)
}

/// Process CPU time (user + kernel) in seconds.
fn cpu_seconds() -> f64 {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::FILETIME;
        use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        if GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u).is_err() {
            return f64::NAN;
        }
        let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
        t(k) + t(u)
    }
    #[cfg(unix)]
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
        t(r.ru_utime) + t(r.ru_stime)
    }
}

/// 1 ms scheduler resolution for the paced loops (recorded in the results).
fn high_res_timer() -> &'static str {
    #[cfg(windows)]
    unsafe {
        if windows::Win32::Media::timeBeginPeriod(1) == 0 { "timeBeginPeriod(1) ok" } else { "timeBeginPeriod(1) failed" }
    }
    #[cfg(not(windows))]
    "default"
}

/// Sleep until `deadline` (1 ms scheduler resolution via timeBeginPeriod; no spinning, so CPU % stays the nets').
fn sleep_until(deadline: Instant) {
    let now = Instant::now();
    if deadline > now {
        std::thread::sleep(deadline - now);
    }
}

struct Net {
    name: &'static str,
    file: PathBuf,
    period: f64,
}

fn nets(a: &Args) -> Vec<Net> {
    NETS.iter()
        .filter(|n| a.nets.iter().any(|m| m == n.0))
        .map(|n| Net { name: n.0, file: model_file(a, n.0, n.1), period: n.2 })
        .collect()
}

/// The source ONNX (f32), or prep_models.py's prepared file (u8: `<stem>.u8.onnx`, YuNet `yunet.u8.<rows>x<cols>.onnx`).
fn model_file(a: &Args, net: &str, file: &str) -> PathBuf {
    if a.variant == "f32" {
        return a.models.join(file);
    }
    let stem = file.trim_end_matches(".onnx");
    let name = match (net, a.yunet_rows.unwrap_or(640)) {
        ("yunet", 192) => format!("{stem}.u8.192x320.onnx"),
        ("yunet", r) => format!("{stem}.u8.{r}x640.onnx"),
        _ => format!("{stem}.u8.onnx"),
    };
    a.models.join("prepared").join(name)
}

/// Cache-folder suffix for the input knobs (empty at the defaults, so existing folders keep their names).
fn knob_suffix(a: &Args, net: &str) -> String {
    let rows = a.yunet_rows.filter(|r| net == "yunet" && *r != 640).map_or(String::new(), |r| format!("-rows{r}"));
    let variant = if a.variant == "u8" { "-u8" } else { "" };
    let tensor = if a.tensor == "request" { "-request" } else { "" };
    format!("{variant}{rows}{tensor}")
}

fn configure(core: &mut Core, device: &str, cache: Option<&Path>) -> Res<()> {
    let d = DeviceType::from_str(device)?;
    core.set_property(&d, &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
    if device != "CPU" {
        core.set_property(&d, &RwPropertyKey::HintInferencePrecision, "f16")?;
    }
    core.set_property(&d, &RwPropertyKey::CacheDir, cache.map(|p| p.to_str().unwrap_or("")).unwrap_or(""))?;
    Ok(())
}

/// Give a request its input: a tensor of ours set on it (`own`), or written into the request's own tensor (`request`).
fn set_input(req: &mut InferRequest, net: &str, a: &Args) -> Res<()> {
    let mut t = req.get_input_tensor()?;
    if a.tensor == "own" {
        t = Tensor::new(t.get_element_type()?, &t.get_shape()?)?;
    }
    fill_input(&mut t, net, a.inputs.as_deref())?;
    if a.tensor == "own" {
        req.set_input_tensor(&t)?;
    }
    Ok(())
}

/// `<inputs>/<net>.bin` (f32) or `<inputs>/<net>.u8.bin` (u8 tensors) if it has the right size, else deterministic
/// noise in range (random bytes for u8).
fn fill_input(t: &mut Tensor, net: &str, inputs: Option<&Path>) -> Res<()> {
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut noise = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s >> 40
    };
    if t.get_element_type()? == ElementType::U8 {
        let data = t.get_data_mut::<u8>()?;
        let file = inputs.map(|d| d.join(format!("{net}.u8.bin")));
        match file.and_then(|f| std::fs::read(f).ok()).filter(|b| b.len() == data.len()) {
            Some(bytes) => data.copy_from_slice(&bytes),
            None => data.iter_mut().for_each(|d| *d = noise() as u8),
        }
        return Ok(());
    }
    let data = t.get_data_mut::<f32>()?;
    let file = inputs.map(|d| d.join(format!("{net}.bin")));
    if let Some(bytes) = file.and_then(|f| std::fs::read(f).ok()).filter(|b| b.len() == data.len() * 4) {
        for (d, c) in data.iter_mut().zip(bytes.chunks_exact(4)) {
            *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    } else {
        let scale = if net == "yunet" { 255.0 } else { 1.0 }; // YuNet takes 0-255, the rest 0-1
        for d in data.iter_mut() {
            *d = noise() as f32 / (1u64 << 24) as f32 * scale;
        }
    }
    Ok(())
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn h1(a: &Args, json: &mut String) -> Res<()> {
    let cache_root = a.out.parent().unwrap_or(&a.out).join("ov-cache-rs");
    json.push_str("{");
    let list = nets(a);
    for (k, n) in list.iter().enumerate() {
        let _ = write!(json, "{}\"{}\": ", if k > 0 { ", " } else { "" }, n.name);
        if !n.file.exists() {
            println!("{}: NOT RUN ({} missing)", n.name, n.file.display());
            json.push_str("{\"error\": \"model missing\"}");
            FAILED.lock().unwrap().push(n.name);
            continue;
        }
        let cache = cache_root.join(format!("{}-{}{}", n.name, a.device, knob_suffix(a, n.name)));
        let _ = std::fs::remove_dir_all(&cache);
        let mut core = Core::new()?;
        configure(&mut core, &a.device, Some(&cache))?;
        let d = DeviceType::from_str(&a.device)?;
        let file = n.file.to_str().ok_or("non-UTF-8 path")?;
        let t = Instant::now();
        let compiled = match core.compile_model_from_file(file, d.to_owned()) {
            Ok(c) => c,
            Err(e) => {
                println!("{}: COMPILE FAILED on {}: {e}", n.name, a.device);
                FAILED.lock().unwrap().push(n.name);
                let _ = write!(json, "{{\"error\": {}}}", serde_json::Value::from(format!("compile failed: {e}")));
                continue;
            }
        };
        let cold = ms_since(t);
        let mut req = compiled.create_infer_request()?;
        set_input(&mut req, n.name, a)?;
        let t = Instant::now();
        req.infer()?;
        let first_cold = ms_since(t);
        drop(req);
        drop(compiled);
        let mut core = Core::new()?;
        configure(&mut core, &a.device, Some(&cache))?;
        let t = Instant::now();
        let compiled = core.compile_model_from_file(file, d)?;
        let warm = ms_since(t);
        let devices = compiled
            .get_property(&PropertyKey::Other("EXECUTION_DEVICES".into()))
            .map(|s| s.to_string())
            .unwrap_or_else(|e| format!("? ({e})"));
        let mut req = compiled.create_infer_request()?;
        set_input(&mut req, n.name, a)?;
        let t = Instant::now();
        req.infer()?;
        let first_warm = ms_since(t);
        for _ in 0..100 {
            req.infer()?;
        }
        let (c0, w0) = (cpu_seconds(), Instant::now());
        let mut b2b = Vec::with_capacity(1000);
        for _ in 0..1000 {
            let t = Instant::now();
            req.infer()?;
            b2b.push(ms_since(t));
        }
        let b2b_cpu = 100.0 * (cpu_seconds() - c0) / w0.elapsed().as_secs_f64();
        let (c0, w0) = (cpu_seconds(), Instant::now());
        let mut paced = Vec::with_capacity(300);
        let mut next = Instant::now();
        for _ in 0..300 {
            next += Duration::from_secs_f64(n.period);
            let t = Instant::now();
            req.infer()?;
            paced.push(ms_since(t));
            sleep_until(next);
        }
        let paced_cpu = 100.0 * (cpu_seconds() - c0) / w0.elapsed().as_secs_f64();
        let ((bm, bp), (pm, pp)) = (median_p99(&b2b), median_p99(&paced));
        println!(
            "{:10} {}: cold {cold:.0} ms, back-to-back median {bm:.2} p99 {bp:.2}, paced median {pm:.2} p99 {pp:.2} ms  [{devices}]",
            n.name, a.device
        );
        let _ = write!(
            json,
            "{{\"cold_compile_ms\": {cold:.3}, \"first_infer_cold_ms\": {first_cold:.3}, \"warm_cache_compile_ms\": {warm:.3}, \
             \"first_infer_warm_ms\": {first_warm:.3}, \"execution_devices\": {}, \"back_to_back\": {}, \
             \"back_to_back_cpu_pct\": {b2b_cpu:.2}, \"paced\": {}, \"paced_period_ms\": {:.3}, \"paced_cpu_pct\": {paced_cpu:.2}}}",
            serde_json::Value::from(devices.as_str()),
            stats(&b2b),
            stats(&paced),
            n.period * 1e3
        );
    }
    json.push('}');
    Ok(())
}

struct Frame {
    t_ns: i64,
    nets: Vec<String>,
    tracks: i64,
}

fn load_schedule(path: &Path, seconds: Option<f64>, rate: Option<f64>) -> Res<Vec<Frame>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let frames = v["results"]["per_frame"].as_array().ok_or("schedule has no results.per_frame (an ov_h1h2.py h2 JSON)")?;
    let end = seconds.map(|s| (s * 1e9) as i64).unwrap_or(i64::MAX);
    let t: Vec<i64> = frames.iter().map(|f| f["t_ns"].as_i64().unwrap_or(0)).collect();
    // One pass lasts last - first + one frame interval; with --seconds the schedule repeats (each pass shifted by that)
    // until the time is filled, so a run is never shorter than asked. The per-frame plan is what matters.
    let step = if t.len() > 1 { (t[t.len() - 1] - t[0]) / (t.len() as i64 - 1) } else { 33_333_333 };
    let pass = t.last().copied().unwrap_or(0) - t.first().copied().unwrap_or(0) + step;
    if frames.is_empty() || (rate.is_none() && pass <= 0) {
        return Err("schedule has no frames or no increasing t_ns".into());
    }
    let mut out = vec![];
    for i in 0.. {
        let (k, j) = (i / frames.len().max(1), i % frames.len().max(1));
        let Some(f) = frames.get(j) else { break };
        let t_ns = match rate {
            Some(hz) => (i as f64 * 1e9 / hz) as i64,
            None => t[j] - t[0] + k as i64 * pass,
        };
        if t_ns >= end || (seconds.is_none() && k > 0) {
            break;
        }
        out.push(Frame {
            t_ns,
            nets: f["nets"].as_array().map(|a| a.iter().filter_map(|n| n.as_str().map(String::from)).collect()).unwrap_or_default(),
            tracks: f["tracks"].as_i64().unwrap_or(0),
        });
    }
    Ok(out)
}

/// FNV-1a 64 of each compiled blob in a cache folder ("<file> <hash>", sorted; stable across builds). The folder is
/// per setting and emptied before compile when --tiles is given, so it holds only this setting's blob.
fn blob_hash(dir: &Path) -> String {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    files.retain(|f| f.extension().is_some_and(|x| x == "blob"));
    files.sort();
    let each: Vec<String> = files
        .iter()
        .map(|f| {
            let h = std::fs::read(f).unwrap_or_default().iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3));
            format!("{} {h:016x}", f.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())
        })
        .collect();
    if each.is_empty() { "none".into() } else { each.join("; ") }
}

fn h2(a: &Args, json: &mut String) -> Res<()> {
    let schedule = load_schedule(a.schedule.as_deref().unwrap(), a.seconds, a.rate)?;
    let list = nets(a);
    let cache_root = a.out.parent().unwrap_or(&a.out).join("ov-cache-rs");
    let mut core = Core::new()?;
    let d = DeviceType::from_str(&a.device)?;
    let mut reqs: BTreeMap<&str, Vec<InferRequest>> = BTreeMap::new();
    let mut devices = String::new();
    let mut compiled_keep = vec![];
    let mut knobs = String::new();
    for n in list.iter().filter(|_| !a.no_infer) {
        if !n.file.exists() {
            println!("{}: NOT RUN (model missing)", n.name);
            FAILED.lock().unwrap().push(n.name);
            continue;
        }
        let cache = cache_root.join(format!("{}-{}{}{}", n.name, a.device, a.tiles.map_or(String::new(), |t| format!("-tiles{t}")), knob_suffix(a, n.name)));
        if a.tiles.is_some() {
            let _ = std::fs::remove_dir_all(&cache); // only this setting's blob in the folder (a cold compile, before the loop)
        }
        configure(&mut core, &a.device, Some(&cache))?;
        if let Some(t) = a.tiles {
            core.set_property(&d, &RwPropertyKey::Other("NPU_TILES".into()), &t.to_string())?;
        }
        let mut c = core.compile_model_from_file(n.file.to_str().ok_or("non-UTF-8 path")?, d.to_owned())?;
        let get = |c: &openvino::CompiledModel, k: &str| c.get_property(&PropertyKey::Other(k.to_string().into())).map(|v| v.to_string());
        let set_err = match &a.workload {
            Some(w) => c.set_property(&RwPropertyKey::Other("WORKLOAD_TYPE".into()), w).err().map(|e| e.to_string()),
            None => None,
        };
        let (wl, tl) = (get(&c, "WORKLOAD_TYPE"), get(&c, "NPU_TILES"));
        let hash = blob_hash(&cache);
        // A knob that was asked for but did not take is a failed run, never a ranked one.
        let wl_bad = a.workload.as_ref().is_some_and(|w| set_err.is_some() || wl.as_deref().ok() != Some(w.as_str()));
        // An unreadable NPU_TILES is only a warning (the blob hash decides if the knob is live); a different number fails.
        let tl_num = tl.as_deref().ok().and_then(|v| v.trim().parse::<u32>().ok());
        let tl_bad = a.tiles.is_some_and(|t| tl_num.is_some_and(|v| v != t));
        if a.tiles.is_some() && tl_num.is_none() {
            println!("{}: NPU_TILES not readable on the compiled model: judge the knob by the blob hash", n.name);
        }
        if wl_bad || tl_bad {
            println!("{}: KNOB NOT APPLIED ({}{}): not run", n.name, if wl_bad { "WORKLOAD_TYPE " } else { "" }, if tl_bad { "NPU_TILES" } else { "" });
            FAILED.lock().unwrap().push(n.name);
            continue;
        }
        println!(
            "{}: WORKLOAD_TYPE {} (asked {}){}, NPU_TILES {} (asked {}), blob {hash}",
            n.name,
            wl.as_deref().unwrap_or("unreadable"),
            a.workload.as_deref().unwrap_or("-"),
            set_err.as_deref().map_or(String::new(), |e| format!(" SET FAILED: {}", e.split_whitespace().collect::<Vec<_>>().join(" "))),
            tl.as_deref().unwrap_or("unreadable"),
            a.tiles.map_or("-".to_string(), |t| t.to_string())
        );
        let _ = write!(
            knobs,
            "{}\"{}\": {}",
            if knobs.is_empty() { "" } else { ", " },
            n.name,
            serde_json::json!({"workload_asked": a.workload, "workload_set_error": set_err, "workload_read_back": wl.ok(),
                "tiles_asked": a.tiles, "tiles_read_back": tl.ok(), "blob_hash": hash})
        );
        let ed = c.get_property(&PropertyKey::Other("EXECUTION_DEVICES".into())).map(|s| s.to_string()).unwrap_or_default();
        let _ = write!(devices, "{}\"{}\": {}", if devices.is_empty() { "" } else { ", " }, n.name, serde_json::Value::from(ed.to_string()));
        let copies = if n.name == "landmarks" { 2 } else { 1 }; // two tracked hands at most
        let mut v = vec![];
        for _ in 0..copies {
            let mut r = c.create_infer_request()?;
            set_input(&mut r, n.name, a)?;
            r.infer()?; // warm, outside the run
            v.push(r);
        }
        reqs.insert(n.name, v);
        compiled_keep.push(c);
    }
    if !a.no_infer && reqs.is_empty() {
        return Err("no net is ready to run (see the lines above): nothing measured".into());
    }
    // A partial set of nets draws less power and would rank as the best setting: never measure one.
    if !FAILED.lock().unwrap().is_empty() {
        return Err("a net asked for is not ready (see the lines above): nothing measured".into());
    }
    // Every run, control included, settles the same 30 s after compiles and warm-up before the window opens.
    println!("settling {SETTLE_S} s before the measured window");
    std::thread::sleep(Duration::from_secs(SETTLE_S));
    let mut ms = Vec::with_capacity(schedule.len());
    let mut ran: Vec<Vec<&str>> = Vec::with_capacity(schedule.len());
    let (c0, w0) = (cpu_seconds(), Instant::now());
    let unix = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let loop_start = unix();
    println!("LOOP START {loop_start:.3} (unix s): the measured window begins here");
    let start = Instant::now();
    let t_first = schedule.first().map(|f| f.t_ns).unwrap_or(0);
    for f in &schedule {
        sleep_until(start + Duration::from_nanos((f.t_ns - t_first).max(0) as u64));
        let mut used: BTreeMap<&str, usize> = BTreeMap::new();
        let mut started: Vec<(&str, usize)> = vec![];
        let t = Instant::now();
        for name in &f.nets {
            let Some((key, pool)) = reqs.get_key_value(name.as_str()).map(|(k, v)| (*k, v.len())) else { continue };
            let i = used.entry(key).or_insert(0);
            if *i < pool {
                reqs.get_mut(key).unwrap()[*i].infer_async()?;
                started.push((key, *i));
                *i += 1;
            }
        }
        for (key, i) in &started {
            reqs.get_mut(key).unwrap()[*i].wait(60_000)?; // ms; OpenVINO rejects negative (infinite) timeouts
        }
        ms.push(ms_since(t));
        ran.push(started.iter().map(|s| s.0).collect());
    }
    let wall = w0.elapsed().as_secs_f64();
    let cpu = 100.0 * (cpu_seconds() - c0) / wall;
    let loop_end = unix();
    println!("LOOP END {loop_end:.3} (unix s), {wall:.1} s");
    let n = ms.len();
    let over = |x: f64| ms.iter().filter(|&&m| m > x).count();
    // The power figure drops the window's first 30 s; this count does too, so one start-up stall cannot disqualify.
    let over_20_after_30 = schedule.iter().zip(&ms).filter(|(f, m)| f.t_ns - t_first >= 30_000_000_000 && **m > 20.0).count();
    let (med, p99) = median_p99(&ms);
    let names: Vec<&str> = reqs.keys().copied().collect();
    println!(
        "H2 {} {}: {n} frames, per-frame NPU time median {med:.2} p99 {p99:.2} ms, over 20 ms {} of {n}, over 33 ms {} of {n}, CPU {cpu:.1} % of one core",
        a.device,
        names.join(","),
        over(20.0),
        over(33.0)
    );
    let _ = write!(
        json,
        "{{\"frames\": {n}, \"rate_hz\": {}, \"no_infer\": {}, \"loop_start_unix\": {loop_start:.3}, \"loop_end_unix\": {loop_end:.3}, \"wall_s\": {wall:.3}, \"knobs\": {{{knobs}}}, \"all\": {}, \"over_20ms\": {}, \"over_20ms_after_30s\": {over_20_after_30}, \"over_33ms\": {}, \"cpu_pct\": {cpu:.2}, \"execution_devices\": {{{devices}}}",
        serde_json::json!(a.rate),
        a.no_infer,
        stats(&ms),
        over(20.0),
        over(33.0)
    );
    if a.hands {
        let entry = schedule.iter().position(|f| f.tracks > 0);
        let after: Vec<f64> = entry.map(|e| ms[e..].to_vec()).unwrap_or_default();
        let search: Vec<f64> = entry
            .map(|e| (e..n).filter(|&i| ran[i].contains(&"palm")).map(|i| ms[i]).collect())
            .unwrap_or_default();
        println!("  from the hands' entry (frame {entry:?}): {}; frames with a palm search: {}", stats(&after), stats(&search));
        let _ = write!(
            json,
            ", \"hands_entry_frame\": {}, \"from_entry\": {}, \"from_entry_with_palm_search\": {}",
            entry.map(|e| e.to_string()).unwrap_or("null".into()),
            stats(&after),
            stats(&search)
        );
    }
    json.push_str(", \"per_frame_ms\": [");
    for (i, m) in ms.iter().enumerate() {
        let _ = write!(json, "{}{m:.4}", if i > 0 { "," } else { "" });
    }
    json.push_str("]}");
    Ok(())
}

/// Seconds every h2 run waits after compile and warm-up, before LOOP START.
const SETTLE_S: u64 = 30;

fn main() -> Res<()> {
    eprintln!("ovbench built from {}", option_env!("GITHUB_SHA").unwrap_or("a local build"));
    let a = parse_args()?;
    if let Some(lib) = &a.lib {
        // LoadLibraryExW(path, 0) does not search the DLL's own folder for openvino.dll / tbb12.dll beside it.
        if let Some(dir) = lib.parent() {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let joined = std::env::join_paths(std::iter::once(dir.to_path_buf()).chain(std::env::split_paths(&path)))?;
            unsafe { std::env::set_var("PATH", joined) }; // single-threaded here, before anything else runs
        }
        openvino_sys::library::load_from(lib.clone())?;
    }
    let timer = high_res_timer();
    let core = Core::new()?;
    let devs: Vec<String> = core.available_devices()?.iter().map(|d| d.as_ref().to_string()).collect();
    drop(core);
    let mut res = String::new();
    if a.mode == "h1" { h1(&a, &mut res)? } else { h2(&a, &mut res)? }
    let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let json = format!(
        "{{\"tool\": \"ovbench\", \"built_from\": \"{}\", \"mode\": \"{}\", \"device\": \"{}\", \"available_devices\": {}, \"timer\": \"{timer}\", \
         \"schedule\": {}, \"variant\": \"{}\", \"yunet_rows\": {}, \"tensor\": \"{}\", \"unix_time\": {started}, \"failed\": {}, \"results\": {res}}}\n",
        option_env!("GITHUB_SHA").unwrap_or("local"),
        a.mode,
        a.device,
        serde_json::json!(devs),
        serde_json::json!(a.schedule.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
        a.variant,
        serde_json::json!(if a.variant == "u8" { Some(a.yunet_rows.unwrap_or(640)) } else { None }),
        a.tensor,
        serde_json::json!(*FAILED.lock().unwrap()),
    );
    // Results are shared: the profile path (and so the Windows user name) in error text becomes %USERPROFILE%.
    let json = match std::env::var("USERPROFILE") {
        Ok(h) if !h.is_empty() => json.replace(&h.replace('\\', "\\\\"), "%USERPROFILE%").replace(&h, "%USERPROFILE%"),
        _ => json,
    };
    serde_json::from_str::<serde_json::Value>(&json)?; // never write a results file that does not parse
    std::fs::create_dir_all(&a.out)?;
    let out = a.out.join(format!("{}-{}-rs-{started}.json", a.mode, a.device));
    std::fs::write(&out, json)?;
    println!("wrote {}", out.display());
    let failed = FAILED.lock().unwrap();
    if !failed.is_empty() {
        println!("FAILED: {} did not run as asked (missing, failed compile, or a knob not applied)", failed.join(", "));
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn stats_match_numpy() {
        // numpy: median 2.5, percentile(99) = 3.97 for [1, 2, 3, 4]
        let (m, p) = super::median_p99(&[4.0, 1.0, 3.0, 2.0]);
        assert!((m - 2.5).abs() < 1e-9 && (p - 3.97).abs() < 1e-9, "{m} {p}");
    }
}
