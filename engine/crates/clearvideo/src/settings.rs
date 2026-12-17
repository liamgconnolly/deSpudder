//! Live settings (M1): `%APPDATA%\deSpudder\settings.txt` as vcamctl watches it, and `render --settings`. `key = value`
//! lines, `#` comments: the L1 light keys, stage switches for live comparisons, a label, and any look.toml key.

use crate::look::{DenoiseParams, Look, LookParams};
use crate::pipeline::Pipeline;

/// Live settings from the settings file (M1): each key the file sets.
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
    /// The sharpen's coring threshold as a multiple of its default 1.5 sigma (1): detail below it is not sharpened.
    pub sharpen_thr: Option<f32>,
    /// DN1 K5: the low-band video denoiser (FastDVDnet, `crate::denoise`) on "npu", "gpu" or "cpu"; "off" or unset:
    /// none; "vebox": the GPU media engine's noise reduction instead (vcamctl only, Windows). The caller owns it
    /// (FastDVDnet delays the frames by two).
    pub dn: Option<String>,
    /// Its noise map, the noise SD in 8-bit code values (default 8).
    pub dn_sigma: Option<f32>,
    /// `dn = vebox`'s level on the driver's scale (default the driver's default; clamped to its range).
    pub dn_level: Option<i32>,
    /// FastDVDnet's history restarts when the low band's mean absolute change between frames exceeds this many code
    /// values (a light or scene change; default 3, 0 = never).
    pub dn_reset: Option<f32>,
    /// DN1 K6a: the low band's long-window recursion (`crate::denoise::LowRec`), its history cap a (0 or unset: off;
    /// 0.95 averages slow drift over about 20 frames). No delay.
    pub lowrec: Option<f32>,
    /// Its rejection threshold in sigmas of the low band's own frame-to-frame noise (default 3): changes above it
    /// pass as motion.
    pub lowrec_k: Option<f32>,
    /// Shown as a full title card in the camera's video for 3 s after the file changes (vcamctl).
    pub label: Option<String>,
    /// Every other line, handed to the look file's parser (look.toml keys such as `denoise = -2`).
    pub look: String,
}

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
                    "npu" | "gpu" | "cpu" | "vebox" | "off" => s.dn = Some(v.to_string()),
                    _ => warn.push(format!("line {}: dn takes npu, gpu, cpu, vebox or off, got {v}", n + 1)),
                },
                "dn_sigma" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=60.0).contains(&x) => s.dn_sigma = Some(x),
                    _ => warn.push(format!("line {}: dn_sigma takes 0..60, got {v}", n + 1)),
                },
                "dn_reset" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=50.0).contains(&x) => s.dn_reset = Some(x),
                    _ => warn.push(format!("line {}: dn_reset takes 0..50, got {v}", n + 1)),
                },
                "dn_level" => match v.parse::<i32>() {
                    Ok(x) if (0..=100).contains(&x) => s.dn_level = Some(x),
                    _ => warn.push(format!("line {}: dn_level takes 0..100, got {v}", n + 1)),
                },
                "lowrec" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=0.99).contains(&x) => s.lowrec = Some(x),
                    _ => warn.push(format!("line {}: lowrec takes 0..0.99, got {v}", n + 1)),
                },
                "lowrec_k" => match v.parse::<f32>() {
                    Ok(x) if (0.5..=20.0).contains(&x) => s.lowrec_k = Some(x),
                    _ => warn.push(format!("line {}: lowrec_k takes 0.5..20, got {v}", n + 1)),
                },
                "sharpen_thr" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=20.0).contains(&x) => s.sharpen_thr = Some(x),
                    _ => warn.push(format!("line {}: sharpen_thr takes 0..20, got {v}", n + 1)),
                },
                "net_ema" => match v.parse::<f32>() {
                    Ok(x) if (0.0..1.0).contains(&x) => s.net_ema = Some(x),
                    _ => warn.push(format!("line {}: net_ema takes 0..1 (below 1), got {v}", n + 1)),
                },
                "flow_gate" => match v.parse::<f32>() {
                    Ok(x) if (0.0..=100.0).contains(&x) => s.flow_gate = Some(x),
                    _ => warn.push(format!("line {}: flow_gate takes 0..100, got {v}", n + 1)),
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
        p.sharpen_amount = s.sharpen.unwrap_or(p.sharpen_amount);
        p.net.strength = s.net.unwrap_or(p.net.strength);
        p.face_max_gain = s.face_gain.unwrap_or(p.face_max_gain);
        p.saturation = s.saturation.unwrap_or(p.saturation);
        let mut d = look.denoise_params();
        d.a_max = s.mctf.unwrap_or(d.a_max);
        (look, p, d)
    }

    /// The denoiser's OpenVINO device ("NPU", "GPU", "CPU"), None when off.
    /// The K6a recursion these settings ask for, if any.
    pub fn lowrec(&self) -> Option<crate::denoise::LowRec> {
        self.lowrec.filter(|&a| a > 0.0).map(|a| crate::denoise::LowRec::new(a, self.lowrec_k.unwrap_or(3.0)))
    }

    pub fn dn_device(&self) -> Option<&'static str> {
        match self.dn.as_deref() {
            Some("npu") => Some("NPU"),
            Some("gpu") => Some("GPU"),
            Some("cpu") => Some("CPU"),
            _ => None,
        }
    }

    /// Applies the look, its overrides and the anchor's to `pipe` (from the next frame); the tone map is the caller's
    /// (vcamctl keeps the last value when the file stops setting it). Returns what it applied.
    pub fn apply(&self, pipe: &mut Pipeline) -> (LookParams, DenoiseParams) {
        let (look, p, d) = self.look();
        pipe.set_look_params(&look, &p, d);
        pipe.set_anchor(self.anchor_unclipped, self.anchor_floor);
        pipe.set_motion(self.motion != Some(false));
        pipe.set_sharpen_thr(self.sharpen_thr.unwrap_or(1.0));
        pipe.set_net_ema(self.net_ema.unwrap_or(crate::pipeline::SVDLUT_EMA));
        pipe.set_flow_gate(self.flow_gate.unwrap_or(cv_pre::FLOW_GATE_K));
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
        "# look\ntonemap = 0.4 # live\n\ntone_mid=true\ndenoise = -2\ntonemap = 2\nbad line\nlabel = C: tm 0.5 #2\nnet = 0\nlowrec = 0.95\n",
    );
    let want = Settings {
        tonemap: Some(0.4),
        tone_mid: Some(true),
        net: Some(0.0),
        lowrec: Some(0.95),
        label: Some("C: tm 0.5 #2".into()),
        look: "denoise = -2\n".into(),
        ..Settings::default()
    };
    assert_eq!(s, want);
    assert_eq!(w.len(), 2, "{w:?}");
    assert_eq!(s.look().1.net.strength, 0.0);
    assert_eq!(s.lowrec().map(|r| (r.a, r.k)), Some((0.95, 3.0)));
}
