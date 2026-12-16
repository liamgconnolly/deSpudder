//! The per-frame scalar fields of a frame's JSON record.

use crate::pipeline::{BackgroundScalars, FaceInfo, Pipeline};
use std::io::{self, Write};

/// The last frame's scalars as JSON fields, each with a leading comma (nothing in the bypass): `sigma` (sigma_med),
/// `scene_p95` (the deblocked luma's p95, sRGB [0, 1]), `face_fade` (the face lift's fade for it: 1 lit, 0 in a
/// near-black scene) and `face_max_gain` (the largest face gain it leaves),
/// `deblock_sigma`, `deblock_t`, `nlf` and `rej` (8 luma bands), `face` (the `[x, y, w, h]` box of the AE primary
/// the post-chain used, or null), `face_detect` (detection ran on this frame), `faces` (every tracked face, see
/// [`faces`]), `primary` (its id) and `primary_switch`, `face_score` (the primary's detection score; null: not run,
/// or not matched), `face_median` (the primary's face-core median, linear luma), `log_gain` (its EMA'd log gain),
/// `exposure` (the EMA-smoothed linear anchor multiplier; null before the first frame), `toe_bp` (ShadowToe's black
/// point), `look` (the tunables in force: anchor target, face target and largest gain, saturation, sharpen amount and
/// the linear warmth gains), `npu_ok` (the tables come from this frame's backbone dispatch), `bias`, `gtab`/`ltab`
/// as {min, max, mean}, and while a background mode is on `background` (see [`background`]).
pub fn scalars(w: &mut impl Write, pipe: &Pipeline) -> io::Result<()> {
    let (Some(s), Some((gtab, ltab, bias))) = (pipe.scalars(), pipe.tables()) else {
        return Ok(());
    };
    write!(w, ",\"sigma\":{},\"deblock_sigma\":{},\"deblock_t\":{}", s.sigma, s.deblock_sigma, s.deblock_t)?;
    write!(w, ",\"scene_p95\":{},\"face_fade\":{},\"face_max_gain\":{}", s.scene_p95, s.face_fade, s.face_max_gain)?;
    for (key, v) in [("nlf", &s.nlf), ("rej", &s.rej)] {
        write!(w, ",\"{key}\":[{}", v[0])?;
        for x in &v[1..] {
            write!(w, ",{x}")?;
        }
        w.write_all(b"]")?;
    }
    match s.face {
        Some([x, y, fw, fh]) => write!(w, ",\"face\":[{x},{y},{fw},{fh}]")?,
        None => w.write_all(b",\"face\":null")?,
    }
    write!(w, ",\"face_detect\":{}", s.detection.is_some())?;
    faces(w, &s.faces, s.primary, s.primary_switch)?;
    let fields = [
        ("face_score", s.detection.flatten()),
        ("face_median", s.face_median),
        ("log_gain", s.primary.and_then(|p| s.post.log_gain[p])),
        ("exposure", s.post.exposure),
        ("toe_bp", s.post.bp),
    ];
    for (key, v) in fields {
        match v {
            Some(v) => write!(w, ",\"{key}\":{v}")?,
            None => write!(w, ",\"{key}\":null")?,
        }
    }
    let l = &s.look;
    write!(
        w,
        ",\"look\":{{\"anchor\":{},\"face\":{},\"face_max_gain\":{},\"saturation\":{},\"sharpen\":{},\"warmth\":[{},{},{}]}}",
        l.anchor_target,
        l.face_target,
        l.face_max_gain,
        l.saturation,
        l.sharpen_amount,
        l.warmth[0],
        l.warmth[1],
        l.warmth[2]
    )?;
    write!(w, ",\"npu_ok\":{},\"bias\":[{},{},{}]", s.npu_ok, bias[0], bias[1], bias[2])?;
    for (key, t) in [("gtab", gtab), ("ltab", ltab)] {
        let (min, max) = t.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let mean = t.iter().map(|&v| v as f64).sum::<f64>() / t.len() as f64;
        write!(w, ",\"{key}\":{{\"min\":{min},\"max\":{max},\"mean\":{mean}}}")?;
    }
    if let Some(b) = &s.background {
        background(w, b)?;
    }
    if let Some(h) = &s.hands {
        hands(w, h)?;
    }
    Ok(())
}

fn hands(w: &mut impl Write, h: &crate::pipeline::HandsScalars) -> io::Result<()> {
    write!(w, ",\"hands\":{{\"sampled\":{},\"search\":{},\"active\":{},\"tracks\":[", h.sampled, h.search, h.active)?;
    for (i, t) in h.tracks.iter().flatten().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"id\":{},\"valid\":{},\"presence\":{}}}", t.id, t.valid, t.presence)?;
    }
    w.write_all(b"],\"crops\":[")?;
    if let Some(plan) = h.plan {
        for (i, crop) in plan.crops().iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{{\"id\":{},\"coeffs\":{:?}}}", crop.id, crop.coeffs)?;
        }
    }
    w.write_all(b"],\"observed_frame\":")?;
    match h.observed_frame {
        Some(frame) => write!(w, "{frame}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"faces\":[")?;
    for (i, f) in h.faces.as_slice().iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{:?}", f.rect)?;
    }
    w.write_all(b"],\"observations\":[")?;
    for i in 0..h.observed_plan.map_or(0, |p| p.count) {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"id\":{},\"presence\":", h.observed_plan.unwrap().crops[i].id)?;
        match h.presence[i] {
            Some(v) => write!(w, "{v}")?,
            None => w.write_all(b"null")?,
        }
        w.write_all(b",\"gesture\":")?;
        match h.gesture[i] {
            Some(g) => write!(
                w,
                "\"{}\"",
                match g {
                    crate::hands::Gesture::ThumbsUp => "thumbs_up",
                    crate::hands::Gesture::ThumbsDown => "thumbs_down",
                    crate::hands::Gesture::Peace => "peace",
                    crate::hands::Gesture::Horns => "horns",
                }
            )?,
            None => w.write_all(b"null")?,
        }
        write!(w, ",\"coeffs\":{:?}}}", h.observed_plan.unwrap().crops[i].coeffs)?;
    }
    w.write_all(b"],\"event\":")?;
    match h.event {
        Some(e) => write!(w, "{{\"kind\":\"{}\",\"x\":{},\"y\":{},\"t\":{}}}", e.kind.name(), e.x, e.y, e.t)?,
        None => w.write_all(b"null")?,
    }
    for (key, value) in [("palm_ms", h.palm_ms), ("landmark0_ms", h.landmark_ms[0]), ("landmark1_ms", h.landmark_ms[1])]
    {
        match value {
            Some(v) => write!(w, ",\"{key}\":{v:.3}")?,
            None => write!(w, ",\"{key}\":null")?,
        }
    }
    w.write_all(b"}")
}

/// `,"background":{"fill":"blur","blur":0,"edge":0,"segmentation":"full","timing":"previous","mask":{"frame":N,
/// "age":1},"matte":true}`: what replaced the background (`image` once its picture is in, else `blur`), the blur and
/// edge steps, the segmentation rate and timing, the mask the frame was given (null: none) and whether the frame was
/// composited with a mask state (false: the whole frame was background).
fn background(w: &mut impl Write, b: &BackgroundScalars) -> io::Result<()> {
    write!(
        w,
        ",\"background\":{{\"fill\":\"{}\",\"blur\":{},\"edge\":{},\"segmentation\":\"{}\",\"timing\":\"{}\",\"mask\":",
        b.fill.name(),
        b.blur,
        b.edge,
        b.segmentation.name(),
        b.timing.name()
    )?;
    match b.mask {
        Some((frame, age)) => write!(w, "{{\"frame\":{frame},\"age\":{age}}}")?,
        None => w.write_all(b"null")?,
    }
    write!(w, ",\"matte\":{}}}", b.matte)
}

/// `,"faces":[{...}, ...],"primary":id,"primary_switch":bool`: the tracked faces (at most 4, by slot) with their id,
/// box, state (`tracked`, `held`, `ramping`), gain ramp, face-core median and EMA'd log gain (null: not measured), and
/// the primary's id (null: none). At most about 150 bytes per face.
fn faces(w: &mut impl Write, faces: &[Option<FaceInfo>], primary: Option<usize>, switched: bool) -> io::Result<()> {
    w.write_all(b",\"faces\":[")?;
    for (n, (slot, f)) in faces.iter().enumerate().filter_map(|(i, f)| Some((i, f.as_ref()?))).enumerate() {
        let [x, y, fw, fh] = f.rect;
        write!(
            w,
            "{}{{\"id\":{},\"slot\":{slot},\"box\":[{x},{y},{fw},{fh}],\"state\":\"{}\",\"ramp\":{}",
            if n == 0 { "" } else { "," },
            f.id,
            f.state.name(),
            f.ramp as f32
        )?;
        for (key, v) in [("median", f.median), ("log_gain", f.log_gain)] {
            match v {
                Some(v) => write!(w, ",\"{key}\":{v}")?,
                None => write!(w, ",\"{key}\":null")?,
            }
        }
        w.write_all(b"}")?;
    }
    match primary.and_then(|p| faces[p].as_ref()) {
        Some(f) => write!(w, "],\"primary\":{},\"primary_switch\":{switched}", f.id),
        None => write!(w, "],\"primary\":null,\"primary_switch\":{switched}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four faces at their longest (an f32 that decayed to a denormal prints 47 characters) add under 1 KB to a frame
    /// line.
    #[test]
    fn four_faces_stay_under_1_kb() {
        let face = |n: u32| {
            Some(FaceInfo {
                id: u32::MAX - n,
                rect: [1920, 1080, 1920, 1080],
                state: crate::face::SlotState::Ramping,
                ramp: 0.123_456_78,
                median: Some(-1e-45),
                log_gain: Some(-1e-45),
            })
        };
        let mut out = Vec::new();
        faces(&mut out, &[face(0), face(1), face(2), face(3)], Some(3), true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.len() < 1_000, "{} bytes: {text}", text.len());
        assert!(text.ends_with("\"primary\":4294967292,\"primary_switch\":true"), "{text}");
    }
}
