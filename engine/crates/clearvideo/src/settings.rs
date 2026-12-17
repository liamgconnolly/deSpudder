//! Live settings (M1): `%APPDATA%\deSpudder\settings.txt` as vcamctl watches it, and `render --settings`. `key = value`
//! lines, `#` comments: the L1 light keys, stage switches for live comparisons, a label, and any look.toml key.

use crate::look::{DenoiseParams, Look, LookParams};
use crate::pipeline::Pipeline;

/// Live settings from the settings file (M1): each key the file sets.
/// The defaults where a key is unset: B-w7, Liam's pick (2026-12-17): the camera's colour kept by the colour net
/// (chroma growing with the square root of its brightening), the net keeping the frame's brightness, no tone map,
/// adaptive denoise at most `DN_SIGMA` raised over the face, the face lift capped at `FACE_GAIN`, light fixes fading
/// out over `TONE_AUTO`.
pub const DN_SIGMA: f32 = 8.0;
pub const DN_AUTO: f32 = 1.0;
pub const FACE_GAIN: f64 = 1.1;
pub const TONE_AUTO: (f32, f32) = (0.6, 0.9);
/// Local contrast on the tone map's base (Liam, 2026-12-17: between B-w7 and B-w7 with 0.3).
pub const CONTRAST_LOCAL: f32 = 0.15;
/// The sharpen's amount (RC1, 2026-12-17: off; face grain rose about 1 after the denoiser with it at the look's 0.6).
pub const SHARPEN: f32 = 0.0;
/// vcamctl's tone map strength when neither the file nor `--tonemap` sets it.
pub const TONEMAP: f32 = 0.0;
/// vcamctl's tone map keeps the midtones when neither the file nor `--tonemap` sets it (`--tonemap S` alone: off).
pub const TONE_MID: bool = true;
/// FastDVDnet's history restart threshold (`dn_reset`), in code values of frame mean.
pub const DN_RESET: f32 = 3.0;
/// The denoiser's least noise level in a dark frame (`dn_floor`, code values; `LowBand::floor`): the measured
/// frame-to-frame noise of the low band falls in the dark, where the slow blotch is worst (Results, 2026-12-17).
pub const DN_FLOOR: f32 = 4.0;
/// The colour net's kept camera colour and its chroma exponent (`net_chroma`, `net_chroma_exp`; B-w7).
pub const NET_CHROMA: f32 = 1.0;
pub const NET_CHROMA_EXP: f32 = 0.5;

#[derive(Debug, Default, PartialEq)]
pub struct Settings {
    pub tonemap: Option<f32>,
    pub tone_mid: Option<bool>,
    pub anchor_unclipped: Option<bool>,
    pub anchor_floor: Option<f64>,
    /// Raw overrides of the look's parameters, for switching stages off live: the unsharp amount (0: off), the
    /// colour net's strength (0: off), FaceTone's largest gain (1: off) and the saturation (1: unchanged).
    pub sharpen: Option<f32>,
    pub net: Option<f32>,
    pub face_gain: Option<f64>,
    pub saturation: Option<f32>,
    /// The MCTF temporal denoise's history cap a_max (look default 0.85; 0.001 leaves almost no history).
    pub mctf: Option<f32>,
    /// The webcam through the same NV12 in and out passes with no processing at all (vcamctl only).
    pub bypass: Option<bool>,
    /// `motion = false`: the temporal denoise blends the history without the optical flow's warp.
    pub motion: Option<bool>,
    /// The flow gate's threshold in chance SDs (default 3): a vector is kept only where it explains the frame this much
    /// better than chance. Higher: fewer vectors fitted to noise.
    pub flow_gate: Option<f32>,
    /// The colour net's per-frame EMA on its parameters (default 0.8; 0.97 moves its tables about 7x slower).
    pub net_ema: Option<f32>,
    /// T1 K1: face detection every this many frames (default 2, 15 Hz; 0: never).
    pub face_every: Option<u32>,
    /// T1 K2: the colour net's backbone every this many frames (default 1, 30 Hz; 0: never).
    pub net_every: Option<u32>,
    /// The sharpen's coring threshold as a multiple of its default 1.5 sigma (1): detail below it is not sharpened.
    pub sharpen_thr: Option<f32>,
    /// DN1 K5: the low-band video denoiser (FastDVDnet, `crate::denoise`) on "npu" (the default), "gpu" or "cpu"; "off":
    /// none. The caller owns it (it delays the frames by three).
    pub dn: Option<String>,
    /// Its noise map, the noise SD in 8-bit code values (with `dn_auto`: the cap; default `DN_SIGMA`).
    pub dn_sigma: Option<f32>,
    /// FastDVDnet's history restarts when the frame's mean moves by more than this many code values between frames
    /// (a light change; default `DN_RESET`, 0 = never).
    pub dn_reset: Option<f32>,
    /// true: FastDVDnet without lookahead (its future frames mirrored from the past): one frame of delay instead of
    /// three, three times the stage-1 work.
    pub dn_causal: Option<bool>,
    /// The denoiser's net: "fastdvdnet" (the default) or "laver" (LaverNet: causal, no noise input, so `dn_sigma` and
    /// `dn_auto`'s strength do not reach it; `dn_auto`'s idle, `dn_face` and `dn_reset` do).
    pub dn_model: Option<String>,
    /// How much of the denoiser's correction is added back (`LowBand::mix`, 0..1; default 1): LaverNet's strength.
    pub dn_mix: Option<f32>,
    /// The denoiser's least noise level in a dark frame (`LowBand::floor`, code values 0..30; default `DN_FLOOR`).
    pub dn_floor: Option<f32>,
    /// The face finder: "yunet" (the default) or "blaze" (BlazeFace full range, `win/prep_blazeface.py`).
    pub face_model: Option<String>,
    /// The colour net keeps the frame's brightness (`NetMix::level`; default true, B-w7).
    pub net_level: Option<bool>,
    /// How much of the camera's colour the colour net's output keeps (`NetMix::chroma`, 0..1; default `NET_CHROMA`, B-w7).
    pub net_chroma: Option<f32>,
    /// How the kept colour's chroma follows the net's brightening (`NetMix::chroma_exp`, 0..1; default `NET_CHROMA_EXP`, B-w7).
    pub net_chroma_exp: Option<f32>,
    /// C1 K2, the colour step (`cv_post::ColourStep`, each 0..1, default 0 = off): auto white balance strength, the
    /// S-curve's contrast, vibrance.
    pub wb_auto: Option<f32>,
    pub contrast: Option<f32>,
    pub vibrance: Option<f32>,
    /// Local contrast on the tone map's base luma (`ColourStep::local`, 0..1, default `CONTRAST_LOCAL`): grain keeps slope 1.
    pub contrast_local: Option<f32>,
    /// Extra chroma in a dim scene (`ColourStep::dim_sat`, 0..0.5, default 0): all of it in the dark, fading out over
    /// `tone_auto`'s band in a lit scene; skin hues mostly spared.
    pub dim_sat: Option<f32>,
    /// Adaptive denoise (`LowBand::auto`; default 1, B-w7; 0: off): sigma = this x the measured noise, at most `dn_sigma`.
    pub dn_auto: Option<f32>,
    /// The denoise's weight on the face (`LowBand::face_w`; default 1, as the rest of the frame).
    pub dn_face: Option<f32>,
    /// true: the noise map is raised over the face by the face lift applied after the denoiser
    /// (`LowBand::face_gain`, from `Scalars::face_lift`), so a lifted face is denoised for the noise it ends up with
    /// (default true, B-w7).
    pub dn_gain: Option<bool>,
    /// T1 K3: the denoiser's frame goes to the net as soon as its low band is on the GPU's side of the frame, so its
    /// NPU work runs with the frame's other nets (one burst), not after them (default false).
    pub dn_early: Option<bool>,
    /// Light fixes that fade out in a well-lit scene (`PostChain::set_light_auto`): the scene p95 (sRGB) band
    /// "lo,hi" over which the tone map's shadow lift and the face lift go from full to none (default `TONE_AUTO`, B-w7),
    /// or "off" (Some(None)).
    pub tone_auto: Option<Option<(f32, f32)>>,
    /// AE1: "engine" (vcamctl sets the webcam's exposure itself, `crate::ae`, backlight compensation 0 unless
    /// `cam_backlight` says otherwise) or "camera" (the default: the camera's own AE; switching back restores it).
    pub ae_engine: Option<bool>,
    /// Its knobs: the share at the camera's white allowed (%) and the longest exposure (log2 s).
    pub ae_clip: Option<f32>,
    pub ae_max: Option<i32>,
    /// How long `label`'s card shows, in seconds (vcamctl; default 1).
    pub label_secs: Option<f32>,
    /// Webcam controls set mid-stream by vcamctl serve's capture thread and put back when its session ends:
    /// backlight compensation (IAMVideoProcAmp) and exposure (IAMCameraControl, log2 seconds, e.g. -6 = 1/64 s);
    /// "auto" gives `CAM_AUTO`. Removing the key leaves the camera as it is until the session ends.
    pub cam_backlight: Option<i32>,
    pub cam_exposure: Option<i32>,
    /// AE2, steering the camera's own AE: exposure priority (0: keep the frame rate, 1: let exposure slow it) and the
    /// camera's face detection flags (0: off, so its AE stops metering on the face; the webcam ships 3).
    pub cam_exposure_priority: Option<i32>,
    pub cam_face_detect: Option<i32>,
    /// AE2: the camera's exposure region of interest as fractions `[x0, y0, x1, y1]` ("frame" = the whole frame);
    /// unset leaves the camera's own (its face box while the Realtek DMFT runs).
    pub cam_roi: Option<[f32; 4]>,
    /// Shown as a full title card in the camera's video for 3 s after the file changes (vcamctl).
    pub label: Option<String>,
    /// Every other line, handed to the look file's parser (look.toml keys such as `denoise = -2`).
    pub look: String,
}

impl Settings {
    /// AE1's knobs, the defaults where unset; None with `ae` not "engine".
    pub fn ae(&self) -> Option<crate::ae::AeParams> {
        let d = crate::ae::AeParams::default();
        (self.ae_engine == Some(true)).then(|| crate::ae::AeParams {
            clip_pct: self.ae_clip.unwrap_or(d.clip_pct),
            max: self.ae_max.unwrap_or(d.max),
            ..d
        })
    }
}

/// `cam_backlight` / `cam_exposure = auto`.
pub const CAM_AUTO: i32 = i32::MAX;

impl Settings {
    /// Parses the settings file: `key = value` lines, `#` comments, blank lines. Returns the settings and one
    /// warning per line it skipped (unknown key, bad value).
    pub fn parse(text: &str) -> (Settings, Vec<String>) {
        let (mut s, mut warn) = (Settings::default(), Vec::new());
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            // The label keeps its `#` and spacing: everything after the first `=`.
            if let Some(v) = raw_line(text, n).strip_prefix("label").and_then(|r| r.trim_start().strip_prefix('=')) {
                s.label = Some(v.trim().to_string());
                continue;
            }
            let Some((k, v)) = line.split_once('=').map(|(k, v)| (k.trim(), v.trim())) else {
                warn.push(format!("line {}: expected key = value", n + 1));
                continue;
            };
            match k {
                "tonemap" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=1.0).contains(&x) => s.tonemap = Some(x),
                    _ => warn.push(format!("line {}: tonemap takes 0..1, got {v}", n + 1)),
                },
                "tone_mid" | "anchor_unclipped" | "bypass" | "motion" => match v.parse::<bool>() {
                    Ok(b) if k == "tone_mid" => s.tone_mid = Some(b),
                    Ok(b) if k == "bypass" => s.bypass = Some(b),
                    Ok(b) if k == "motion" => s.motion = Some(b),
                    Ok(b) => s.anchor_unclipped = Some(b),
                    Err(_) => warn.push(format!("line {}: {k} takes true or false, got {v}", n + 1)),
                },
                "anchor_floor" => match v.parse::<f64>() {
                    Ok(x) if x > 0.0 && x <= 1.0 => s.anchor_floor = Some(x),
                    _ => warn.push(format!("line {}: anchor_floor takes (0, 1], got {v}", n + 1)),
                },
                "sharpen" | "net" | "saturation" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=4.0).contains(&x) => {
                        *match k {
                            "sharpen" => &mut s.sharpen,
                            "net" => &mut s.net,
                            _ => &mut s.saturation,
                        } = Some(x)
                    }
                    _ => warn.push(format!("line {}: {k} takes 0..4, got {v}", n + 1)),
                },
                "mctf" => match v.parse::<f32>() {
                    Ok(x) if (0.001..=0.95).contains(&x) => s.mctf = Some(x),
                    _ => warn.push(format!("line {}: mctf takes 0.001..0.95, got {v}", n + 1)),
                },
                "dn" => match v {
                    "npu" | "gpu" | "cpu" | "off" => s.dn = Some(v.to_string()),
                    _ => warn.push(format!("line {}: dn takes npu, gpu, cpu or off, got {v}", n + 1)),
                },
                "dn_sigma" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=60.0).contains(&x) => s.dn_sigma = Some(x),
                    _ => warn.push(format!("line {}: dn_sigma takes 0..60, got {v}", n + 1)),
                },
                "dn_auto" | "dn_face" => match v.parse::<f32>() {
                    Ok(x) if k == "dn_auto" && (0.0..=8.0).contains(&x) => s.dn_auto = Some(x),
                    Ok(x) if k == "dn_face" && (0.0..=1.0).contains(&x) => s.dn_face = Some(x),
                    _ => warn.push(format!(
                        "line {}: {k} takes {}, got {v}",
                        n + 1,
                        if k == "dn_auto" { "0..8" } else { "0..1" }
                    )),
                },
                "tone_auto" => {
                    match v.split_once(',').map(|(a, b)| (a.trim().parse::<f32>(), b.trim().parse::<f32>())) {
                        _ if v == "off" => s.tone_auto = Some(None),
                        Some((Ok(a), Ok(b))) if (0.0..b).contains(&a) && b <= 1.0 => s.tone_auto = Some(Some((a, b))),
                        _ => warn
                            .push(format!("line {}: tone_auto takes off or lo,hi (0 <= lo < hi <= 1), got {v}", n + 1)),
                    }
                }
                "net_chroma" | "net_chroma_exp" | "wb_auto" | "contrast" | "contrast_local" | "vibrance" => {
                    match v.parse::<f32>() {
                        Ok(x) if (0.0..=1.0).contains(&x) => {
                            *match k {
                                "net_chroma" => &mut s.net_chroma,
                                "net_chroma_exp" => &mut s.net_chroma_exp,
                                "wb_auto" => &mut s.wb_auto,
                                "contrast" => &mut s.contrast,
                                "contrast_local" => &mut s.contrast_local,
                                _ => &mut s.vibrance,
                            } = Some(x)
                        }
                        _ => warn.push(format!("line {}: {k} takes 0..1, got {v}", n + 1)),
                    }
                }
                "net_level" => match v.parse::<bool>() {
                    Ok(b) => s.net_level = Some(b),
                    _ => warn.push(format!("line {}: net_level takes true or false, got {v}", n + 1)),
                },
                "ae" => match v {
                    "engine" | "camera" => s.ae_engine = Some(v == "engine"),
                    _ => warn.push(format!("line {}: ae takes engine or camera, got {v}", n + 1)),
                },
                "ae_clip" => match v.parse::<f32>() {
                    Ok(x) if (0.01..=10.0).contains(&x) => s.ae_clip = Some(x),
                    _ => warn.push(format!("line {}: ae_clip takes 0.01..10, got {v}", n + 1)),
                },
                "ae_max" => match v.parse::<i32>() {
                    Ok(x) if (-12..=-3).contains(&x) => s.ae_max = Some(x),
                    _ => warn.push(format!("line {}: ae_max takes -12..-3, got {v}", n + 1)),
                },
                "cam_exposure_priority" | "cam_face_detect" => match v.parse::<i32>() {
                    Ok(x) if (0..=3).contains(&x) => {
                        *if k == "cam_face_detect" { &mut s.cam_face_detect } else { &mut s.cam_exposure_priority } =
                            Some(x)
                    }
                    _ => warn.push(format!("line {}: {k} takes 0..3, got {v}", n + 1)),
                },
                "cam_roi" => {
                    let r: Vec<f32> = if v == "frame" {
                        vec![0.0, 0.0, 1.0, 1.0]
                    } else {
                        v.split(',').filter_map(|t| t.trim().parse().ok()).collect()
                    };
                    match r[..] {
                        [x0, y0, x1, y1] if 0.0 <= x0 && x0 < x1 && x1 <= 1.0 && 0.0 <= y0 && y0 < y1 && y1 <= 1.0 => {
                            s.cam_roi = Some([x0, y0, x1, y1])
                        }
                        _ => warn.push(format!("line {}: cam_roi takes frame or x0,y0,x1,y1 in 0..1, got {v}", n + 1)),
                    }
                }
                "label_secs" => match v.parse::<f32>() {
                    Ok(x) if (0.1..=10.0).contains(&x) => s.label_secs = Some(x),
                    _ => warn.push(format!("line {}: label_secs takes 0.1..10, got {v}", n + 1)),
                },
                "cam_backlight" | "cam_exposure" => match v.parse::<i32>() {
                    _ if v == "auto" => {
                        *if k == "cam_backlight" { &mut s.cam_backlight } else { &mut s.cam_exposure } = Some(CAM_AUTO)
                    }
                    Ok(x) if (-20..=1000).contains(&x) => {
                        *if k == "cam_backlight" { &mut s.cam_backlight } else { &mut s.cam_exposure } = Some(x)
                    }
                    _ => warn.push(format!("line {}: {k} takes an integer or auto, got {v}", n + 1)),
                },
                "dn_causal" | "dn_gain" | "dn_early" => match v {
                    "true" | "false" if k == "dn_causal" => s.dn_causal = Some(v == "true"),
                    "true" | "false" if k == "dn_early" => s.dn_early = Some(v == "true"),
                    "true" | "false" => s.dn_gain = Some(v == "true"),
                    _ => warn.push(format!("line {}: {k} takes true or false, got {v}", n + 1)),
                },
                "face_model" => match v {
                    "yunet" | "blaze" => s.face_model = Some(v.to_string()),
                    _ => warn.push(format!("line {}: face_model takes yunet or blaze, got {v}", n + 1)),
                },
                "dn_model" => match v {
                    "fastdvdnet" | "laver" => s.dn_model = Some(v.to_string()),
                    _ => warn.push(format!("line {}: dn_model takes fastdvdnet or laver, got {v}", n + 1)),
                },
                "dn_mix" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=1.0).contains(&x) => s.dn_mix = Some(x),
                    _ => warn.push(format!("line {}: dn_mix takes 0..1, got {v}", n + 1)),
                },
                "dn_floor" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=30.0).contains(&x) => s.dn_floor = Some(x),
                    _ => warn.push(format!("line {}: dn_floor takes 0..30, got {v}", n + 1)),
                },
                "dn_reset" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=50.0).contains(&x) => s.dn_reset = Some(x),
                    _ => warn.push(format!("line {}: dn_reset takes 0..50, got {v}", n + 1)),
                },
                "sharpen_thr" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=20.0).contains(&x) => s.sharpen_thr = Some(x),
                    _ => warn.push(format!("line {}: sharpen_thr takes 0..20, got {v}", n + 1)),
                },
                "face_every" | "net_every" => match v.parse::<u32>() {
                    Ok(x) if (0..=8).contains(&x) => {
                        *if k == "face_every" { &mut s.face_every } else { &mut s.net_every } = Some(x);
                    }
                    _ => warn.push(format!("line {}: {k} takes 0..8 (frames; 0: never), got {v}", n + 1)),
                },
                "net_ema" => match v.parse::<f32>() {
                    Ok(x) if (0.0..1.0).contains(&x) => s.net_ema = Some(x),
                    _ => warn.push(format!("line {}: net_ema takes 0..1 (below 1), got {v}", n + 1)),
                },
                "flow_gate" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=100.0).contains(&x) => s.flow_gate = Some(x),
                    _ => warn.push(format!("line {}: flow_gate takes 0..100, got {v}", n + 1)),
                },
                "dim_sat" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=0.5).contains(&x) => s.dim_sat = Some(x),
                    _ => warn.push(format!("line {}: dim_sat takes 0..0.5, got {v}", n + 1)),
                },
                "face_gain" => match v.parse::<f64>() {
                    Ok(x) if (1.0..=4.0).contains(&x) => s.face_gain = Some(x),
                    _ => warn.push(format!("line {}: face_gain takes 1..4, got {v}", n + 1)),
                },
                _ => {
                    s.look.push_str(line);
                    s.look.push('\n');
                }
            }
        }
        (s, warn)
    }

    /// The look the settings ask for: their look.toml lines (the default look when they fail to parse, with a warning)
    /// and its post-chain parameters with the raw overrides.
    pub fn look(&self) -> (Look, LookParams, DenoiseParams) {
        let s = self;
        let look = Look::parse(&s.look).unwrap_or_else(|e| {
            eprintln!("settings: look keys ignored: {e:#}");
            Look::default()
        });
        let mut p = look.params();
        p.sharpen_amount = s.sharpen.unwrap_or(SHARPEN);
        p.net.strength = s.net.unwrap_or(p.net.strength);
        p.net.level = s.net_level.unwrap_or(true);
        p.net.chroma = s.net_chroma.unwrap_or(NET_CHROMA);
        p.net.chroma_exp = s.net_chroma_exp.unwrap_or(NET_CHROMA_EXP);
        p.colour.wb_auto = s.wb_auto.unwrap_or(p.colour.wb_auto);
        p.colour.contrast = s.contrast.unwrap_or(p.colour.contrast);
        p.colour.vibrance = s.vibrance.unwrap_or(p.colour.vibrance);
        p.colour.local = s.contrast_local.unwrap_or(CONTRAST_LOCAL);
        p.colour.dim_sat = s.dim_sat.unwrap_or(p.colour.dim_sat);
        p.face_max_gain = s.face_gain.unwrap_or(FACE_GAIN);
        p.saturation = s.saturation.unwrap_or(p.saturation);
        let mut d = look.denoise_params();
        d.a_max = s.mctf.unwrap_or(d.a_max);
        (look, p, d)
    }

    /// `Look::parse`'s error for the look lines (which `look()` then drops, all of them) on one line, so applied.txt
    /// and a snap's numbers line stay one line each; None when they parse. Its line numbers count the look lines only.
    pub fn look_error(&self) -> Option<String> {
        Look::parse(&self.look).err().map(|e| format!("{e:#}").split_whitespace().collect::<Vec<_>>().join(" ") + " (line within the look keys)")
    }

    /// The denoiser's OpenVINO device ("NPU", "GPU", "CPU"), None when off.
    pub fn dn_device(&self) -> Option<&'static str> {
        match self.dn.as_deref() {
            Some("npu") => Some("NPU"),
            Some("gpu") => Some("GPU"),
            Some("cpu") => Some("CPU"),
            // on by default (Liam's pick, DN1: +1.5 W live); without its models it reports and stays off
            None => Some("NPU"),
            _ => None,
        }
    }

    /// Applies the look, its overrides and the anchor's to `pipe` (from the next frame); the tone map is the caller's
    /// (vcamctl: the file's value, else its `--tonemap` / `--tone-mid` start value). Returns what it applied.
    pub fn apply(&self, pipe: &mut Pipeline) -> (LookParams, DenoiseParams) {
        let (look, p, d) = self.look();
        pipe.set_look_params(&look, &p, d);
        pipe.set_anchor(self.anchor_unclipped, self.anchor_floor);
        pipe.set_motion(self.motion != Some(false));
        pipe.set_sharpen_thr(self.sharpen_thr.unwrap_or(1.0));
        pipe.set_net_ema(self.net_ema.unwrap_or(crate::pipeline::SVDLUT_EMA));
        pipe.set_flow_gate(self.flow_gate.unwrap_or(cv_pre::FLOW_GATE_K));
        pipe.set_light_auto(self.tone_auto.unwrap_or(Some(TONE_AUTO)));
        pipe.set_net_rates(self.face_every.unwrap_or(crate::face::FACE_EVERY), self.net_every.unwrap_or(1));
        if let Err(e) = pipe.set_face_blaze(self.face_model.as_deref() == Some("blaze")) {
            eprintln!("settings: face_model blaze: {e:#} (YuNet)");
        }
        (p, d)
    }
}

/// Line `n` of `text`, trimmed, comments kept.
fn raw_line(text: &str, n: usize) -> &str {
    text.lines().nth(n).unwrap_or("").trim()
}

#[cfg(test)]
#[test]
fn settings_parse() {
    let (s, w) = Settings::parse(
        "# look\ntonemap = 0.4 # live\n\ntone_mid=true\ndenoise = -2\ntonemap = 2\nbad line\nlabel = C: tm 0.5 #2\nnet = 0\n",
    );
    let want = Settings {
        tonemap: Some(0.4),
        tone_mid: Some(true),
        net: Some(0.0),
        label: Some("C: tm 0.5 #2".into()),
        look: "denoise = -2\n".into(),
        ..Settings::default()
    };
    assert_eq!(s, want);
    assert_eq!(w.len(), 2, "{w:?}");
    assert_eq!(s.look().1.net.strength, 0.0);
}

#[cfg(test)]
#[test]
fn settings_parse_adaptive_keys() {
    let (a, w) = Settings::parse("ae = engine\nae_max = -6\nae_max = -2\n");
    assert_eq!((a.ae().map(|p| (p.max, p.clip_pct)), w.len()), (Some((-6, 1.0)), 1));
    assert_eq!(Settings::parse("ae = camera\n").0.ae(), None);
    let (r, w) = Settings::parse("cam_roi = frame\ncam_roi = 0.5,0.2,0.4,0.9\n");
    assert_eq!((r.cam_roi, w.len()), (Some([0.0, 0.0, 1.0, 1.0]), 1));
    assert_eq!(Settings::parse("cam_roi = 0.1, 0.2, 0.9, 1\n").0.cam_roi, Some([0.1, 0.2, 0.9, 1.0]));
    let (p, w) = Settings::parse("cam_exposure_priority = 0\ncam_face_detect = 0\ncam_face_detect = 9\n");
    assert_eq!((p.cam_exposure_priority, p.cam_face_detect, w.len()), (Some(0), Some(0), 1));
    let (c, w) = Settings::parse("cam_exposure = auto\ncam_backlight = 1\nlabel_secs = 0.5\ncam_backlight = x\n");
    assert_eq!((c.cam_exposure, c.cam_backlight, c.label_secs, w.len()), (Some(CAM_AUTO), Some(1), Some(0.5), 1));
    let (s, w) = Settings::parse(
        "dn_auto = 1.5\ndn_face = 0.5\ntone_auto = 0.6, 0.9\ntone_auto = 0.9,0.6\ndn_face = 2\ndn_gain = true\n",
    );
    assert_eq!(
        (s.dn_auto, s.dn_face, s.tone_auto, s.dn_gain),
        (Some(1.5), Some(0.5), Some(Some((0.6, 0.9))), Some(true))
    );
    assert_eq!(w.len(), 2, "{w:?}");
}

#[test]
fn settings_parse_colour_keys() {
    let (s, w) = Settings::parse("contrast = 0.1\ncontrast_local = 0.4\ncontrast_local = 2\nvibrance = 0.3\n");
    assert_eq!((s.contrast, s.contrast_local, s.vibrance, w.len()), (Some(0.1), Some(0.4), Some(0.3), 1));
    let (s, w) = Settings::parse("dim_sat = 0.2\ndim_sat = 0.8\n");
    assert_eq!((s.dim_sat, w.len()), (Some(0.2), 1));
    assert_eq!(s.look().1.colour.dim_sat, 0.2);
    assert_eq!(Settings::parse("dn_early = true").0.dn_early, Some(true));
    let (s, w) = Settings::parse("face_every = 0\nnet_every = 0\nnet_every = 9");
    assert_eq!((s.face_every, s.net_every, w.len()), (Some(0), Some(0), 1));
}

#[test]
fn empty_settings_are_b_w7() {
    let (_, p, _) = Settings::parse("").0.look();
    assert_eq!((p.net.level, p.net.chroma, p.net.chroma_exp, p.face_max_gain), (true, NET_CHROMA, NET_CHROMA_EXP, FACE_GAIN));
    assert_eq!(p.colour.local, CONTRAST_LOCAL);
    assert_eq!(p.sharpen_amount, SHARPEN);
    assert_eq!(Settings::parse("tone_auto = off").0.tone_auto, Some(None));
}

#[test]
fn default_consts_parse_clean() {
    assert_eq!((NET_CHROMA, NET_CHROMA_EXP, DN_RESET, TONE_MID), (1.0, 0.5, 3.0, true));
    let (s, w) = Settings::parse(&format!(
        "tone_mid = {TONE_MID}\ndn_reset = {DN_RESET}\nnet_chroma = {NET_CHROMA}\nnet_chroma_exp = {NET_CHROMA_EXP}\n"
    ));
    assert!(w.is_empty() && s.look_error().is_none(), "{w:?}");
    let ((_, p, _), (_, d, _)) = (s.look(), Settings::parse("").0.look());
    assert_eq!((p.net.chroma, p.net.chroma_exp), (d.net.chroma, d.net.chroma_exp));
    let e = Settings::parse("denoise = loud\n").0.look_error().unwrap();
    assert!(!e.contains('\n') && e.contains("denoise"), "{e}");
}
