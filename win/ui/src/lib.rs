//! deSpudder.exe's pure parts (build and test on Linux): the control table, settings-file edits, serve's echo, the
//! busy frame, the theme's colours and the preview's NV12 shader.

use clearvideo::settings::{self, Settings};
use clearvideo::snap::{drop_keys, render_applied, set_keys};
use std::time::SystemTime;

/// What a control edits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Slider(f64, f64),
    Toggle,
    Choice(&'static [&'static str]),
}

pub struct Control {
    pub group: &'static str,
    pub key: &'static str,
    pub kind: Kind,
    /// The value serve uses when the file does not set the key, as the file would spell it.
    pub default: String,
    /// The hover text: what the setting is and how changing it changes the picture.
    pub help: &'static str,
}

/// The four groups, in the order shown.
pub const GROUPS: [&str; 4] = ["Light", "Colour", "Denoise", "Face"];

/// The controls (SPEC section 4); ranges sit inside settings.rs's.
pub fn controls() -> Vec<Control> {
    let (_, p, _) = Settings::parse("").0.look();
    let dn = Settings::default().dn_device().map_or("off".to_string(), str::to_lowercase);
    let c = |group, key, kind, default: String, help| Control { group, key, kind, default, help };
    vec![
        c("Light", "tonemap", Kind::Slider(0.0, 1.0), fmt(settings::TONEMAP as f64), "Local tone mapping strength (0 = off). Brings bright areas such as a window down and a dark room up, keeping detail and colour. Higher: more even light across the scene; too high looks flat."),
        c("Light", "tone_mid", Kind::Toggle, settings::TONE_MID.to_string(), "With tone mapping on: keeps the midtones (a face, a normally lit room) at their level and moves only the bright and dark areas. Off: the tone map may also shift the midtones."),
        c("Light", "contrast_local", Kind::Slider(0.0, 1.0), fmt(settings::CONTRAST_LOCAL as f64), "Local contrast on the tone map's base, which leaves grain alone. Higher: more depth in shapes and textures; too high looks harsh. 0 = off."),
        c("Colour", "net", Kind::Slider(0.0, 2.0), fmt(p.net.strength as f64), "Strength of the colour net, a learned correction of colour and contrast. 0 = off, 1 = as trained, 2 = twice as strong. Higher: a stronger correction of colour casts."),
        c("Colour", "net_chroma", Kind::Slider(0.0, 1.0), fmt(settings::NET_CHROMA as f64), "How much of the camera's own colour the colour net keeps. 1: the net changes brightness only and colours stay the camera's; 0: the net's own colours."),
        c("Colour", "net_chroma_exp", Kind::Slider(0.0, 1.0), fmt(settings::NET_CHROMA_EXP as f64), "How the kept colour follows the net's brightening (only with net_chroma above 0: it scales the kept colour). 1: colour grows with brightness, so lifted areas keep their colourfulness; 0: colour stays as the camera had it, so lifted areas look paler."),
        c("Colour", "saturation", Kind::Slider(0.0, 2.0), fmt(p.saturation as f64), "Colour intensity. 1 = unchanged, 0 = black and white, 2 = twice as colourful."),
        c("Denoise", "dn", Kind::Choice(&["npu", "gpu", "cpu", "off"]), dn, "Where the video denoiser (FastDVDnet) runs: npu (the default, chosen for low power), gpu, cpu, or off. Off: more grain, but less delay and power."),
        c("Denoise", "dn_sigma", Kind::Slider(0.0, 30.0), fmt(settings::DN_SIGMA as f64), "The most noise the denoiser will assume, in 8-bit steps. It measures the noise itself (dn_auto, on by default) and uses up to this value: lower caps the smoothing and keeps more grain; higher changes nothing once above the measured noise. No effect with the LaverNet denoiser (dn_model = laver)."),
        c("Denoise", "dn_reset", Kind::Slider(0.0, 20.0), fmt(settings::DN_RESET as f64), "The denoiser restarts when the picture's average brightness jumps by more than this many steps between frames (a light change). Lower: restarts more readily, so fewer smears after a light change but brief bursts of grain; higher: fewer restarts. 0 = never."),
        c("Face", "face_gain", Kind::Slider(1.0, 2.0), fmt(settings::FACE_GAIN), "How much a face in dim light may be brightened (lighting only, no smoothing). 1 = off. Higher: a dark face is lifted more."),
    ]
}

/// A slider value as written to the file: at most 3 decimals, no trailing zeros.
pub fn fmt(x: f64) -> String {
    let s = format!("{x:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

/// The value the file sets for `key` (its last line for it, comment removed), as set_keys/drop_keys see keys.
pub fn value_of(text: &str, key: &str) -> Option<String> {
    text.lines().rev().find_map(|l| {
        let (k, v) = l.split('#').next().unwrap_or("").split_once('=')?;
        (k.trim() == key).then(|| v.trim().to_string())
    })
}

/// Every app write: `label` dropped (only a preset click keeps one), `drop` removed, `set` set; `bypass` untouched
/// unless named.
pub fn edit(text: &str, set: &[(&str, &str)], drop: &[&str]) -> String {
    let keys: Vec<&str> = std::iter::once("label").chain(drop.iter().copied()).collect();
    let t = drop_keys(text, &keys);
    if set.is_empty() { t } else { set_keys(&t, set) }
}

/// A saved preset: the file without its title card and Raw switch.
pub fn preset_text(text: &str) -> String {
    drop_keys(text, &["label", "bypass"])
}

/// Preset names become file names: letters, digits, `-` and `_` only, and not a Windows device name (`con.txt` is the
/// console).
pub fn preset_name_ok(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let device = ["con", "prn", "aux", "nul"].contains(&n.as_str())
        || (n.len() == 4 && (n.starts_with("com") || n.starts_with("lpt")) && n.as_bytes()[3].is_ascii_digit() && !n.ends_with('0'));
    !name.is_empty() && !device && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// A More settings entry (`key = value`) checked as serve will read it; the new file text, or why it is refused.
pub fn check_entry(file: &str, entry: &str) -> Result<String, String> {
    let (k, v) = entry.split_once('=').map(|(k, v)| (k.trim(), v.trim())).ok_or("expected key = value")?;
    if k.is_empty() || v.is_empty() || k.contains(char::is_whitespace) {
        return Err("expected key = value".into());
    }
    let line = format!("{k} = {v}");
    let (s, warn) = Settings::parse(&line);
    if let Some(w) = warn.first() {
        return Err(w.trim_start_matches("line 1: ").to_string());
    }
    let text = if k == "label" { set_keys(file, &[(k, v)]) } else { edit(file, &[(k, v)], &[]) };
    match s.look_error().or_else(|| Settings::parse(&text).0.look_error()) {
        Some(e) => Err(format!("{k}: {e}")),
        None => Ok(text),
    }
}

/// serve's echo of the app's last write.
#[derive(Debug, PartialEq)]
pub enum Echo {
    Waiting,
    /// Applied, with serve's `ignored:` lines.
    Applied(Vec<String>),
    /// applied.txt is newer but its first line is not ours (version skew): serve's text as it is.
    Other(String),
}

/// How many recent writes the echo is matched against: while a slider is dragged (a write every 250 ms, serve
/// reading every 200 ms) serve's echo of the previous write often lands after the next one.
pub const RECENT: usize = 4;

/// Matches applied.txt (its text and mtime; None if unreadable) against the app's recent writes (newest last, the
/// newest made at `at`): the newest's echo is Applied, an older one's is still Waiting.
pub fn echo(written: &[String], at: SystemTime, applied: Option<(&str, SystemTime)>) -> Echo {
    let Some((text, _)) = applied.filter(|(t, m)| !t.trim().is_empty() && *m >= at) else { return Echo::Waiting };
    let first = |w: &String| render_applied(w, &[]).lines().next().map(String::from);
    let line = text.lines().next().map(String::from);
    match written.iter().rposition(|w| first(w) == line) {
        Some(i) if i + 1 == written.len() => {
            Echo::Applied(text.lines().filter(|l| l.starts_with("ignored:")).map(String::from).collect())
        }
        Some(_) => Echo::Waiting,
        None => Echo::Other(text.trim_end().to_string()),
    }
}

/// serve's busy frame (vcamctl.rs `busy()`: Y 40, UV 128 everywhere) checked at 16 fixed pixels of an NV12 frame
/// `w` x `h` with rows `pitch` apart and the UV plane right after the Y plane.
pub fn is_busy(f: &[u8], w: usize, h: usize, pitch: usize) -> bool {
    (0..16).all(|i| {
        let (x, y) = ((w * (2 * (i % 4) + 1) / 8) & !1, (h * (2 * (i / 4) + 1) / 8) & !1);
        let uv = pitch * h + (y / 2) * pitch + x;
        f.get(y * pitch + x) == Some(&40) && f.get(uv..uv + 2) == Some(&[128, 128][..])
    })
}

/// One theme's fixed colours (no system accent). The accent is text, focus ring and slider fill; `selected` is the fill
/// behind selected buttons, whose text is the accent too; `error` is red text (serve's ignored lines, refusals).
pub struct Palette {
    pub bg: [u8; 3],
    pub card: [u8; 3],
    pub accent: [u8; 3],
    pub selected: [u8; 3],
    pub error: [u8; 3],
    pub backdrop: [u8; 3],
}

pub const DARK: Palette = Palette {
    bg: [0x1b; 3],
    card: [0x26; 3],
    accent: [0x5a, 0xa2, 0xff],
    selected: [0x1d, 0x35, 0x57],
    error: [0xff, 0x8a, 0x7a],
    backdrop: [0x11; 3],
};
pub const LIGHT: Palette = Palette {
    bg: [0xf3; 3],
    card: [0xff; 3],
    accent: [0x0b, 0x5c, 0xd5],
    selected: [0xdc, 0xe8, 0xfb],
    error: [0xc4, 0x2b, 0x1c],
    backdrop: [0xe6; 3],
};
/// The Raw bar's fill, under white text, in both themes.
pub const RAW_BAR: [u8; 3] = [0xc4, 0x2b, 0x1c];

/// WCAG 2 contrast ratio of two sRGB colours.
pub fn contrast(a: [u8; 3], b: [u8; 3]) -> f64 {
    let lum = |c: [u8; 3]| {
        let l = c.map(|v| {
            let x = v as f64 / 255.0;
            if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        });
        0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
    };
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// The preview's shader: NV12 (R8 Y, RG8 UV) to RGB, BT.709 full range; `u.uv` is the picture's part to show.
pub const SHADER: &str = r#"
const KR_V: f32 = 1.5748;
const KG_U: f32 = -0.1873;
const KG_V: f32 = -0.4681;
const KB_U: f32 = 1.8556;
const MID: f32 = 0.50196078;

struct U { uv: vec4<f32> };
@group(0) @binding(0) var ty: texture_2d<f32>;
@group(0) @binding(1) var tuv: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@group(0) @binding(3) var<uniform> u: U;

struct V { @builtin(position) pos: vec4<f32>, @location(0) t: vec2<f32> };

@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let c = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    return V(vec4<f32>(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0), mix(u.uv.xy, u.uv.zw, c));
}

@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    let y = textureSample(ty, s, v.t).r;
    let c = textureSample(tuv, s, v.t).rg - vec2<f32>(MID, MID);
    let rgb = vec3<f32>(y + KR_V * c.y, y + KG_U * c.x + KG_V * c.y, y + KB_U * c.x);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn every_control_min_max_and_default_parse_clean() {
        for c in controls() {
            let vals: Vec<String> = match c.kind {
                Kind::Slider(a, b) => vec![fmt(a), fmt(b), c.default.clone()],
                Kind::Toggle => vec!["true".into(), "false".into()],
                Kind::Choice(o) => o.iter().map(|s| s.to_string()).collect(),
            };
            for v in vals {
                let (s, w) = Settings::parse(&format!("{} = {v}\n", c.key));
                assert!(w.is_empty() && s.look.is_empty() && s.look_error().is_none(), "{} = {v}: {w:?}", c.key);
            }
        }
    }

    #[test]
    fn every_control_has_hover_help() {
        assert!(controls().iter().all(|c| c.help.len() > 40 && !c.help.contains('"')), "a control lacks its tooltip");
    }

    #[test]
    fn defaults_match_the_consts() {
        let d = |k: &str| controls().into_iter().find(|c| c.key == k).unwrap().default;
        assert_eq!(d("tonemap").parse::<f32>().unwrap(), settings::TONEMAP);
        assert_eq!(d("tone_mid").parse::<bool>().unwrap(), settings::TONE_MID);
        assert_eq!(d("dn_reset").parse::<f32>().unwrap(), settings::DN_RESET);
        assert_eq!(d("dn_sigma").parse::<f32>().unwrap(), settings::DN_SIGMA);
        assert_eq!(d("dn"), "npu");
        // the look keys: writing the default changes nothing serve computes
        let base = Settings::parse("").0.look().1;
        for k in ["contrast_local", "net", "net_chroma", "net_chroma_exp", "saturation", "face_gain"] {
            let p = Settings::parse(&format!("{k} = {}", d(k))).0.look().1;
            assert_eq!(format!("{p:?}"), format!("{base:?}"), "{k}");
        }
    }

    #[test]
    fn more_settings_refuses_typos_and_bad_values() {
        assert!(check_entry("", "tonmap = 0.3").is_err());
        assert!(check_entry("", "denoise = banana").is_err());
        assert!(check_entry("", "tonemap = 3").unwrap_err().contains("0..1"));
        assert!(check_entry("", "tonemap").is_err());
        assert_eq!(check_entry("label = x\ndn = off\n", "tonemap = 0.3").unwrap(), "dn = off\ntonemap = 0.3\n");
    }

    #[test]
    fn edits_keep_comments_and_drop_the_label() {
        let f = "# mine\ntonemap = 0.2 # tm\nlabel = A #2\nbypass = true\n";
        assert_eq!(edit(f, &[("tonemap", "0.4")], &[]), "# mine\nbypass = true\ntonemap = 0.4\n");
        assert_eq!(edit(f, &[], &["tonemap"]), "# mine\nbypass = true\n");
        assert_eq!(edit("tonemap = 1\n", &[], &["tonemap"]), "");
        assert_eq!(preset_text(f), "# mine\ntonemap = 0.2 # tm\n");
        assert_eq!(value_of(f, "tonemap").as_deref(), Some("0.2"));
        assert_eq!(value_of(f, "net"), None);
    }

    #[test]
    fn preset_names() {
        assert!(preset_name_ok("warm-2_b"));
        assert!(preset_name_ok("com0") && preset_name_ok("console") && preset_name_ok("lpt10"));
        for bad in ["", "a b", "../x", "a.txt", "é", "CON", "nul", "Aux", "prn", "com1", "LPT9"] {
            assert!(!preset_name_ok(bad), "{bad}");
        }
    }

    #[test]
    fn echo_matching() {
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1000);
        let w = vec!["tonemap = 0.4\nnet = 1 # c\n".to_string()];
        let ok = render_applied(&w[0], &["line 3: x".into()]);
        assert_eq!(echo(&w, t0, Some((&ok, t0))), Echo::Applied(vec!["ignored: line 3: x".into()]));
        assert_eq!(echo(&w, t0, Some((&ok, t0 - Duration::from_secs(1)))), Echo::Waiting);
        assert_eq!(echo(&w, t0, Some(("", t0))), Echo::Waiting);
        assert_eq!(echo(&w, t0, None), Echo::Waiting);
        assert_eq!(echo(&w, t0, Some(("applied tonemap = 0.4\n", t0))), Echo::Other("applied tonemap = 0.4".into()));
    }

    #[test]
    fn echo_is_judged_by_the_written_files_own_stamp() {
        // NTFS stamps files with a coarse clock: serve's echo in the same tick as the app's write can read 10 ms
        // before a precise now() taken at the write, so `at` must be settings.txt's own mtime (main.rs write_file)
        let file_stamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1000);
        let precise = file_stamp + Duration::from_millis(10);
        let w = vec!["tonemap = 0.4\n".to_string()];
        let e = render_applied(&w[0], &[]);
        assert_eq!(echo(&w, precise, Some((&e, file_stamp))), Echo::Waiting);
        assert_eq!(echo(&w, file_stamp, Some((&e, file_stamp))), Echo::Applied(vec![]));
    }

    #[test]
    fn echo_of_an_older_write_while_dragging_is_waiting() {
        let t1 = SystemTime::UNIX_EPOCH + Duration::from_secs(1000);
        let w = vec!["tonemap = 0.3\n".to_string(), "tonemap = 0.35\n".to_string()];
        // serve's echo of the first write lands after the second was made
        let old = render_applied(&w[0], &[]);
        assert_eq!(echo(&w, t1, Some((&old, t1 + Duration::from_millis(50)))), Echo::Waiting);
        let new = render_applied(&w[1], &[]);
        assert_eq!(echo(&w, t1, Some((&new, t1 + Duration::from_millis(250)))), Echo::Applied(vec![]));
    }

    #[test]
    fn busy_frame() {
        let (w, h) = (64, 36);
        let pitch = 80;
        let mut f = vec![40u8; pitch * h * 3 / 2];
        f[pitch * h..].fill(128);
        assert!(is_busy(&f, w, h, pitch));
        f[pitch * ((h / 8) & !1) + ((w / 8) & !1)] = 41;
        assert!(!is_busy(&f, w, h, pitch));
        assert!(!is_busy(&f[..10], w, h, pitch));
    }

    #[test]
    fn accent_contrast_both_themes() {
        for p in [DARK, LIGHT] {
            for bg in [p.bg, p.card, p.selected] {
                assert!(contrast(p.accent, bg) >= 4.5, "text {:?} on {bg:?}", p.accent);
            }
            for bg in [p.bg, p.card] {
                assert!(contrast(p.accent, bg) >= 3.0, "focus ring and slider fill {:?} on {bg:?}", p.accent);
                assert!(contrast(p.error, bg) >= 4.5, "error text {:?} on {bg:?}", p.error);
            }
        }
    }

    #[test]
    fn raw_bar_text() {
        assert!(contrast([0xff; 3], RAW_BAR) >= 4.5);
    }

    #[test]
    fn shader_parses_validates_and_maps_channels() {
        let m = naga::front::wgsl::parse_str(SHADER).expect("WGSL parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
            .validate(&m)
            .expect("WGSL validate");
        // Y from .r of the Y texture, U = .x and V = .y of the UV texture less MID, in R, G, B order
        assert!(SHADER.contains("let y = textureSample(ty, s, v.t).r;"));
        assert!(SHADER.contains("let c = textureSample(tuv, s, v.t).rg - vec2<f32>(MID, MID);"));
        assert!(SHADER.contains("vec3<f32>(y + KR_V * c.y, y + KG_U * c.x + KG_V * c.y, y + KB_U * c.x)"));
    }

    #[test]
    fn shader_is_bt709_full_range() {
        let k = |name: &str| -> f64 {
            let l = SHADER.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap();
            l.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
        };
        let (kr, kb) = (0.2126, 0.0722);
        let kg = 1.0 - kr - kb;
        for y in (0..=255).step_by(15) {
            for u in (0..=255).step_by(15) {
                for v in (0..=255).step_by(15) {
                    let (yf, cb, cr) = (y as f64, u as f64 - 128.0, v as f64 - 128.0);
                    let want = [
                        yf + 2.0 * (1.0 - kr) * cr,
                        yf - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr,
                        yf + 2.0 * (1.0 - kb) * cb,
                    ];
                    let (c, d) = (u as f64 / 255.0 - k("MID"), v as f64 / 255.0 - k("MID"));
                    let yn = y as f64 / 255.0;
                    let got = [yn + k("KR_V") * d, yn + k("KG_U") * c + k("KG_V") * d, yn + k("KB_U") * c];
                    for i in 0..3 {
                        let (a, b) = (want[i].clamp(0.0, 255.0), (got[i] * 255.0).clamp(0.0, 255.0));
                        assert!((a - b).abs() <= 1.0, "yuv {y} {u} {v} ch {i}: {a} vs {b}");
                    }
                }
            }
        }
    }
}
