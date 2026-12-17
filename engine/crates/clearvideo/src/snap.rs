//! The live comparison tools' pure parts (vcamctl snap, set, preset, cycle): editing the settings file's keys, writing
//! the hand-over files whole, serve's echo and the snap request's lines, the
//! side-by-side picture of one frame through several presets (BT.709 full-range NV12 in, a labelled 24-bit BMP out),
//! the 5x7 font the title card shares, and one line of numbers per version.

use crate::metrics::{distance, lab_means, spatial_grain, temporal_noise};

/// A settings line's key: the part before `#`, before `=`, trimmed (None for comments, blanks and bad lines).
fn line_key(l: &str) -> Option<String> {
    l.split('#').next().unwrap_or("").split_once('=').map(|(k, _)| k.trim().to_string())
}

/// `text` (a settings file) with each `(key, value)` set: earlier lines for that key dropped, `key = value` appended.
pub fn set_keys(text: &str, kvs: &[(&str, &str)]) -> String {
    let mut out: Vec<&str> = text.lines().filter(|l| line_key(l).is_none_or(|k| !kvs.iter().any(|(q, _)| *q == k))).collect();
    let added: Vec<String> = kvs.iter().map(|(k, v)| format!("{k} = {v}")).collect();
    out.extend(added.iter().map(String::as_str));
    out.join("\n") + "\n"
}

/// `text` with every line setting one of `keys` dropped, comments and other lines kept: those keys back to default.
pub fn drop_keys(text: &str, keys: &[&str]) -> String {
    let out: Vec<&str> = text.lines().filter(|l| line_key(l).is_none_or(|k| !keys.contains(&k.as_str()))).collect();
    if out.is_empty() { String::new() } else { out.join("\n") + "\n" }
}

/// Writes `text` to `path` through a temp file in the same folder renamed over it, so a reader (serve, the settings
/// app, vcamctl) never sees half a file; a rename refused while another process has the file open is retried.
pub fn write_atomic(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = path.file_name().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no file name"))?;
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{}.{}.{n}.tmp", name.to_string_lossy(), std::process::id()));
    // no fsync: serve calls this on its frame thread (applied.txt, snap-result.txt) and must not stall a frame
    let written = std::fs::File::create(&tmp).and_then(|mut f| f.write_all(text.as_bytes()));
    // a reader that does not share delete (antivirus, an editor) can block the rename: one retry, as the spec asks
    let r = written.and_then(|_| {
        std::fs::rename(&tmp, path).or_else(|_| {
            std::thread::sleep(std::time::Duration::from_millis(50));
            std::fs::rename(&tmp, path)
        })
    });
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// serve's applied.txt for a settings file's `text`: every line as applied, then what was ignored (`vcamctl set` and
/// the settings app match its first line).
pub fn render_applied(text: &str, warnings: &[String]) -> String {
    let lines: Vec<&str> = text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()).collect();
    let mut echo = format!("applied {}\n", lines.join("; "));
    for w in warnings {
        echo += &format!("ignored: {w}\n");
    }
    echo
}

/// The snap request serve takes: "dir\t<folder>" then "version\t<label>\t<settings file or live>" per version.
pub fn snap_request(dir: &str, versions: &[(&str, &str)]) -> String {
    snap_request_with_ref(dir, versions, None)
}

/// `snap_request` plus a reference panel: "ref\t<label>\t<raw NV12 take>", whose last frame is shown as recorded.
pub fn snap_request_with_ref(dir: &str, versions: &[(&str, &str)], reference: Option<(&str, &str)>) -> String {
    let mut req = format!("dir\t{dir}\n");
    for (label, path) in versions {
        req += &format!("version\t{label}\t{path}\n");
    }
    if let Some((label, path)) = reference {
        req += &format!("ref\t{label}\t{path}\n");
    }
    req
}

/// A snap request's reference (label, take); None without one, or unless the take is a `.nv12` file on a drive
/// (`C:\...`): serve opens it in its frame loop, where a pipe, a device or a network share could block.
pub fn parse_snap_ref(text: &str) -> Option<(String, String)> {
    text.lines().filter_map(|l| l.strip_prefix("ref\t")?.split_once('\t')).last().and_then(|(label, path)| {
        let b = path.as_bytes();
        let on_drive = b.len() > 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/');
        let nv12 = std::path::Path::new(path).extension().is_some_and(|x| x.eq_ignore_ascii_case("nv12"));
        (on_drive && nv12).then(|| (label.to_string(), path.to_string()))
    })
}

/// The byte offset of the last whole frame of a raw take `len` bytes long, `frame` bytes a frame; or why there is none.
pub fn last_frame_offset(len: u64, frame: u64) -> Result<u64, String> {
    match len {
        _ if frame == 0 || len < frame => Err(format!("{len} bytes, less than one {frame}-byte frame")),
        _ if !len.is_multiple_of(frame) => Err(format!("{len} bytes is not a whole number of {frame}-byte frames")),
        _ => Ok(len - frame),
    }
}

/// The last NV12 frame (`w` x `h`) of a raw take, read by seeking to it (the take is not read whole).
pub fn read_last_frame(path: &std::path::Path, w: usize, h: usize) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let frame = (w * h * 3 / 2) as u64;
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return Err(format!("{}: no such file", path.display()));
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let at = last_frame_offset(len, frame).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0u8; frame as usize];
    f.seek(SeekFrom::Start(at)).and_then(|_| f.read_exact(&mut buf)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(buf)
}

/// A snap request older than this is not run: whoever asked (the settings app, `vcamctl snap`) has stopped waiting
/// (15 s), and a request left by a closed app must not take a webcam picture in a later call.
pub const SNAP_REQUEST_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(20);

/// True when a snap request file last written at `modified` is too old to run at `now` (a future stamp is fresh).
pub fn snap_request_stale(modified: std::time::SystemTime, now: std::time::SystemTime) -> bool {
    now.duration_since(modified).is_ok_and(|age| age > SNAP_REQUEST_MAX_AGE)
}

/// A snap request's folder (None when it names none or a relative one, which would land under serve's working folder,
/// maybe the repo: serve then refuses it) and its (label, settings file) versions.
pub fn parse_snap_request(text: &str) -> (Option<String>, Vec<(String, String)>) {
    let (mut dir, mut versions) = (None, vec![]);
    for l in text.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        match f[..] {
            ["dir", d] if std::path::Path::new(d).is_absolute() => dir = Some(d.to_string()),
            ["dir", _] => dir = None,
            ["version", name, path] => versions.push((name.to_string(), path.to_string())),
            _ => {}
        }
    }
    (dir, versions)
}

/// RGB (row-major, 3 bytes a pixel) of an NV12 frame `w` x `h` (BT.709 full range), downscaled by 2.
fn rgb_half(f: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = vec![0u8; hw * hh * 3];
    for y in 0..hh {
        for x in 0..hw {
            let at = |xx: usize, yy: usize| f[yy * w + xx] as f32;
            let luma = (at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1)) / 4.0;
            let c = w * h + y * w + 2 * x;
            let (cb, cr) = (f[c] as f32 - 128.0, f[c + 1] as f32 - 128.0);
            let rgb = [luma + 1.5748 * cr, luma - 0.1873 * cb - 0.4681 * cr, luma + 1.8556 * cb];
            for k in 0..3 {
                out[(y * hw + x) * 3 + k] = rgb[k].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Draws `text` (upper case) in white on a black bar at (x0, y0) of an RGB image `w` wide, glyphs `scale` pixels a dot.
fn label(img: &mut [u8], w: usize, x0: usize, y0: usize, scale: usize, text: &str) {
    let chars: Vec<char> = text.chars().map(|c| c.to_ascii_uppercase()).collect();
    let (bw, bh) = ((chars.len() * 6 + 1) * scale, 9 * scale);
    let h = img.len() / (3 * w);
    for y in y0..(y0 + bh).min(h) {
        for x in x0..(x0 + bw).min(w) {
            img[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(0);
        }
    }
    for (i, &c) in chars.iter().enumerate() {
        for (r, bits) in glyph(c).iter().enumerate() {
            for col in 0..5 {
                if bits >> (4 - col) & 1 == 1 {
                    for y in y0 + (r + 1) * scale..y0 + (r + 2) * scale {
                        for x in x0 + (i * 6 + col + 1) * scale..x0 + (i * 6 + col + 2) * scale {
                            if x < w && y < h {
                                img[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(255);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The panels (label, NV12 `w` x `h`) at half size, two to a row, each labelled at its top left: (RGB, width, height).
pub fn compose(panels: &[(String, &[u8])], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let (pw, ph) = (w / 2, h / 2);
    let cols = panels.len().clamp(1, 2);
    let rows = panels.len().div_ceil(2).max(1);
    let (ow, oh) = (pw * cols, ph * rows);
    let mut img = vec![0u8; ow * oh * 3];
    for (i, (name, f)) in panels.iter().enumerate() {
        let (px, py) = ((i % 2) * pw, (i / 2) * ph);
        let rgb = rgb_half(f, w, h);
        for y in 0..ph {
            img[((py + y) * ow + px) * 3..((py + y) * ow + px + pw) * 3].copy_from_slice(&rgb[y * pw * 3..(y + 1) * pw * 3]);
        }
        label(&mut img, ow, px + 8, py + 8, 4, name);
    }
    (img, ow, oh)
}

/// A 24-bit BMP of an RGB image (rows bottom-up, BGR, padded to 4 bytes).
pub fn bmp(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let row = (w * 3).div_ceil(4) * 4;
    let size = 54 + row * h;
    let mut b = Vec::with_capacity(size);
    b.extend_from_slice(b"BM");
    for v in [size as u32, 0, 54, 40, w as u32, h as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    for v in [0u32, (row * h) as u32, 2835, 2835, 0, 0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for y in (0..h).rev() {
        let start = b.len();
        for x in 0..w {
            let p = &rgb[(y * w + x) * 3..(y * w + x) * 3 + 3];
            b.extend_from_slice(&[p[2], p[1], p[0]]);
        }
        b.resize(start + row, 0);
    }
    b
}

/// One version's numbers on a snap: `a` and `b` its outputs of two consecutive frames, `raw` the first frame as it came
/// in (all NV12 `w` x `h`, BT.709 full range), `face` the face box: face and frame L*, C*, C*/L*, b*, CIEDE2000 from
/// raw, clipped share, grain within the frame (`spatial_grain`) and between the two (`temporal_noise`).
pub fn numbers(a: &[u8], b: &[u8], raw: &[u8], w: usize, h: usize, face: Option<[usize; 4]>) -> String {
    let mut parts = vec![];
    for (name, bx) in [("face", face), ("frame", Some([0, 0, w, h]))] {
        let Some(bx) = bx else {
            parts.push(format!("{name}: none"));
            continue;
        };
        let [l, _, bb, c] = lab_means(a, w, h, bx);
        let (de, _) = distance(raw, a, w, h, bx);
        // grain within the frame: the two frames share the engine's temporal history, so their difference (kept as
        // tgrain) understates it
        let (tgrain, blotch, _) = temporal_noise(a, b, w, bx);
        let grain = spatial_grain(a, w, bx);
        parts.push(format!(
            "{name}: L* {l:.1} C* {c:.1} C*/L* {:.3} b* {bb:.1} dE00 {de:.2} grain {grain:.2} tgrain {tgrain:.2} blotch {blotch:.2}",
            c / l.max(1e-6)
        ));
    }
    let clipped = 100.0 * a[..w * h].iter().filter(|&&v| v >= 254).count() as f64 / (w * h) as f64;
    format!("{}; clipped {clipped:.2}%", parts.join("; "))
}

/// A 5x7 glyph, one row per byte (bit 4 is the left column); blank for what the font lacks.
pub fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_keys_replaces_and_appends() {
        let t = "tonemap = 0.5\n# a note\nnet = 1 # full\nsharpen = 0\n";
        assert_eq!(set_keys(t, &[("net", "0.5"), ("warmth", "1")]), "tonemap = 0.5\n# a note\nsharpen = 0\nnet = 0.5\nwarmth = 1\n");
        assert_eq!(set_keys("", &[("a", "1")]), "a = 1\n");
    }

    #[test]
    fn drop_keys_keeps_comments() {
        let t = "# top\ntonemap = 0.5 # x\nnet = 1 # full\n# net = 2\n";
        assert_eq!(drop_keys(t, &["net"]), "# top\ntonemap = 0.5 # x\n# net = 2\n");
        assert_eq!(drop_keys("net = 1\n", &["net"]), "");
        assert_eq!(drop_keys("a = 1\nnet = 1", &["net", "b"]), "a = 1\n");
    }

    #[test]
    fn render_applied_echoes_lines_and_warnings() {
        let e = render_applied("# c\ntonemap = 0.5 # x\n\nnet = 0\n", &["line 3: bad".into()]);
        assert_eq!(e, "applied tonemap = 0.5; net = 0\nignored: line 3: bad\n");
    }

    #[test]
    fn snap_request_reference() {
        let dir = if cfg!(windows) { r"C:\snaps" } else { "/snaps" };
        let take = r"C:\rec\stock.nv12";
        let r = snap_request_with_ref(dir, &[("live", "live")], Some(("stock", take)));
        assert_eq!(parse_snap_request(&r), (Some(dir.to_string()), vec![("live".into(), "live".into())]));
        assert_eq!(parse_snap_ref(&r), Some(("stock".into(), take.into())));
        assert_eq!(parse_snap_ref(&snap_request(dir, &[("live", "live")])), None);
        for bad in ["stock.nv12", r"\\.\pipe\x", r"\\h\s\x.nv12", r"C:\a.txt", r"\\.\C:\a.nv12", "/rec/a.nv12"] {
            assert_eq!(parse_snap_ref(&format!("ref\tstock\t{bad}\n")), None, "{bad}");
        }
        assert!(parse_snap_ref("ref\tstock\tD:/r/S.NV12\n").is_some());
    }

    #[test]
    fn last_frame_of_a_take() {
        let f = 1920 * 1080 * 3 / 2;
        assert_eq!(last_frame_offset(90 * f, f), Ok(89 * f));
        assert_eq!(last_frame_offset(f, f), Ok(0));
        assert!(last_frame_offset(f - 1, f).is_err());
        assert!(last_frame_offset(2 * f + 7, f).is_err());
        assert!(last_frame_offset(0, f).is_err());
        let p = std::env::temp_dir().join(format!("cv-take-{}.nv12", std::process::id()));
        let (w, h) = (4, 2);
        std::fs::write(&p, [vec![1u8; 12], vec![2u8; 12]].concat()).unwrap();
        assert_eq!(read_last_frame(&p, w, h), Ok(vec![2u8; 12]));
        std::fs::write(&p, [7u8; 13]).unwrap();
        assert!(read_last_frame(&p, w, h).is_err());
        let _ = std::fs::remove_file(&p);
        assert!(read_last_frame(&p, w, h).is_err());
        assert!(read_last_frame(&std::env::temp_dir(), w, h).is_err());
    }

    #[test]
    fn stale_snap_requests() {
        let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1000);
        assert!(!snap_request_stale(t, t + std::time::Duration::from_secs(20)));
        assert!(snap_request_stale(t, t + std::time::Duration::from_secs(21)));
        assert!(!snap_request_stale(t + std::time::Duration::from_secs(5), t));
    }

    #[test]
    fn snap_request_round_trips() {
        // absolute on the host the test runs on
        let snaps = std::env::temp_dir().join("snaps").display().to_string();
        let r = snap_request(&snaps, &[("live", "live"), ("b-w7", r"C:\p\b-w7.txt")]);
        let (dir, v) = parse_snap_request(&r);
        assert_eq!(dir, Some(snaps));
        assert_eq!(v, [("live".to_string(), "live".to_string()), ("b-w7".into(), r"C:\p\b-w7.txt".into())]);
        assert_eq!(parse_snap_request("version\tlive\tlive\n").0, None);
        assert_eq!(parse_snap_request("dir\t\n").0, None);
        assert_eq!(parse_snap_request("dir\tsnaps\n").0, None);
        assert_eq!(parse_snap_request("dir\t.\n").0, None);
    }

    #[test]
    fn write_atomic_failures_keep_the_error_and_no_temp() {
        let d = std::env::temp_dir().join(format!("cv-wa-fail-{}", std::process::id()));
        // folder missing: the create's NotFound comes back at once
        assert_eq!(write_atomic(&d.join("x.txt"), "a").unwrap_err().kind(), std::io::ErrorKind::NotFound);
        // the target is a folder: the rename fails twice and the temp file is removed
        std::fs::create_dir_all(d.join("t.txt")).unwrap();
        assert!(write_atomic(&d.join("t.txt"), "a").is_err());
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn write_atomic_two_writers() {
        let dir = std::env::temp_dir().join(format!("despudder-atomic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("settings.txt");
        let texts = ["a = 1\n".repeat(2000), "b = 2\n".repeat(3000)];
        std::thread::scope(|s| {
            for t in &texts {
                let p = &p;
                s.spawn(move || (0..50).for_each(|_| write_atomic(p, t).unwrap()));
            }
            s.spawn(|| {
                for _ in 0..200 {
                    if let Ok(r) = std::fs::read_to_string(&p) {
                        assert!(texts.contains(&r), "half a file: {} bytes", r.len());
                    }
                }
            });
        });
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "a temp file was left");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compose_and_bmp_lay_out_the_panels() {
        let (w, h) = (320, 160);
        let mut grey = vec![128u8; w * h * 3 / 2];
        grey[..w * h].fill(100);
        let (img, ow, oh) = compose(&[("RAW".into(), &grey[..]), ("A".into(), &grey[..]), ("B".into(), &grey[..])], w, h);
        assert_eq!((ow, oh), (320, 160));
        let px = |x: usize, y: usize| &img[(y * ow + x) * 3..(y * ow + x) * 3 + 3];
        // the grey shows away from the label (bottom right of the first panel); the label's bar is black, its ink white
        assert_eq!((px(150, 70), px(9, 9)), (&[100u8, 100, 100][..], &[0u8, 0, 0][..]));
        assert!((8..84).any(|x| (8..44).any(|y| px(x, y) == [255, 255, 255])));
        // the third panel's row, right half, is empty
        assert_eq!(px(200, 100), &[0, 0, 0]);
        let b = bmp(&img, ow, oh);
        assert_eq!((&b[..2], b.len()), (&b"BM"[..], 54 + ow * 3 * oh));
    }

    #[test]
    fn numbers_reads_a_flat_grey() {
        let (w, h) = (64, 64);
        let mut f = vec![128u8; w * h * 3 / 2];
        f[..w * h].fill(118);
        let n = numbers(&f, &f, &f, w, h, Some([0, 0, 32, 32]));
        assert!(n.contains("C* 0.0") && n.contains("dE00 0.00") && n.contains("grain 0.00") && n.ends_with("clipped 0.00%"), "{n}");
    }
}
