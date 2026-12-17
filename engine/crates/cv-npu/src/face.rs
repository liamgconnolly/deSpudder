//! YuNet's face decode: `bench/camera_probe.decode_faces` on the float outputs of the 640x640 net, ported as is
//! (float32 arithmetic where numpy's is float32, f64 where Python's is); and BlazeFace full range's
//! ([`decode_blaze`]), into the same boxes.

/// The face-detection input: the 640x360 stretched luma (`cv-pre`'s face pass), the top rows of the 640x640 net input.
pub const FACE_LUMA_LEN: usize = 640 * 360;
/// Faces returned.
pub const MAX_FACES: usize = 4;
const STRIDES: [usize; 3] = [8, 16, 32];
/// Cells per row of each stride at the 640-wide input.
const COLS: [usize; 3] = [640 / 8, 640 / 16, 640 / 32];
const FACE_THRESHOLD: f32 = 0.6;
/// Candidates kept for the NMS: the highest scores.
const SCRATCH: usize = 64;
const NMS_IOU: f64 = 0.3;
/// The frame the boxes are clipped to (640x360) and the scale to 1080p.
const FRAME: (f32, f32) = (640.0, 360.0);
const TO_1080P: f32 = 3.0;

/// One detected face: the 1080p box `[x, y, w, h]` and the cell's score.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Face {
    pub rect: [u32; 4],
    pub score: f32,
}

/// The faces of one detection, best score first: at most [`MAX_FACES`], in a fixed array (no allocation).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Faces {
    faces: [Face; MAX_FACES],
    len: usize,
}

impl Faces {
    pub fn as_slice(&self) -> &[Face] {
        &self.faces[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The best-scoring face.
    pub fn first(&self) -> Option<&Face> {
        self.as_slice().first()
    }

    fn push(&mut self, face: Face) {
        self.faces[self.len] = face;
        self.len += 1;
    }
}

/// A cell over the threshold: its score and box (centre x, y, width, height in 640x360 pixels).
#[derive(Clone, Copy, Default)]
struct Candidate {
    score: f32,
    b: [f32; 4],
}

#[derive(Clone, Copy, Default)]
struct Boxed {
    rect: [u32; 4],
    clip: [f64; 4],
    score: f32,
}

/// `_iou_over`: IoU of two clipped boxes above [`NMS_IOU`].
fn overlap_above_limit(a: &[f64; 4], b: &[f64; 4]) -> bool {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    inter / union > NMS_IOU
}

/// `_core_empty` with Python's floor division (a box cut to nothing can have a negative width).
fn core_is_empty(w: i64, h: i64) -> bool {
    w.div_euclid(5) >= (4 * w).div_euclid(5) || h.div_euclid(5) >= (4 * h).div_euclid(5)
}

/// YuNet's box of a cell (`_face_box`'s centre and size).
fn yunet_box(bbox: [&[f32]; 3], stride: usize, cell: usize) -> [f32; 4] {
    let (st, cols) = (STRIDES[stride] as f32, COLS[stride]);
    let b = &bbox[stride][4 * cell..][..4];
    [((cell % cols) as f32 + b[0]) * st, ((cell / cols) as f32 + b[1]) * st, b[2].exp() * st, b[3].exp() * st]
}

/// `_face_box` of a candidate: None when its face core is empty.
fn cell_box(c: &Candidate) -> Option<Boxed> {
    let [cx, cy, bw, bh] = c.b;
    let (x0, y0) = ((cx - bw / 2.0).max(0.0), (cy - bh / 2.0).max(0.0));
    let (x1, y1) = ((cx + bw / 2.0).min(FRAME.0), (cy + bh / 2.0).min(FRAME.1));
    // int() truncates toward zero; the products are float32 as numpy has them.
    let px = |v: f32| (v * TO_1080P) as i64;
    let (x, y, w, h) = (px(x0), px(y0), px(x1 - x0), px(y1 - y0));
    if core_is_empty(w, h) {
        return None;
    }
    let clip = [x0, y0, x1, y1].map(f64::from);
    Some(Boxed { rect: [x as u32, y as u32, w as u32, h as u32], clip, score: c.score })
}

/// The faces of YuNet's outputs, per stride 8, 16, 32: `cls` and `obj` (one value per cell) and `bbox` (four per
/// cell). Every cell scoring `sqrt(clip(cls) clip(obj)) >= 0.6` is a candidate; the [`SCRATCH`] best are kept, ordered
/// by score, then stride, then row-major cell; boxes with an empty face core go, a greedy NMS drops those whose IoU
/// with a better survivor is above [`NMS_IOU`], faces narrower than 2/5 of the widest survivor go, and the
/// [`MAX_FACES`] best remain. Fixed arrays only: no allocation.
pub fn decode(cls: [&[f32]; 3], obj: [&[f32]; 3], bbox: [&[f32]; 3]) -> Faces {
    let mut top = Top::default();
    for k in 0..3 {
        for (cell, (&c, &o)) in cls[k].iter().zip(obj[k]).enumerate() {
            top.offer((c.clamp(0.0, 1.0) * o.clamp(0.0, 1.0)).sqrt(), || yunet_box(bbox, k, cell));
        }
    }
    top.faces()
}

/// BlazeFace full range's anchors per side (stride 4 on its 192x192 input; one fixed-size anchor a cell).
const BLAZE_GRID: usize = 48;
pub const BLAZE_ANCHORS: usize = BLAZE_GRID * BLAZE_GRID;
/// The 640x360 frame letterboxed into BlazeFace's square: 640 pixels a side, 140 of them above the frame.
const BLAZE_SIDE: f32 = 640.0;
const BLAZE_TOP: f32 = 140.0;

/// The faces of BlazeFace full range's outputs (`win/prep_blazeface.py`): `reg`, 16 values per anchor (box centre
/// x, y and size w, h in 192-input pixels, then six keypoints, not read) and `logit`, one per anchor. As MediaPipe's
/// face_detection graph: score = sigmoid(clamp(logit, ±100)), at least 0.6; the box is the anchor's centre plus
/// the offset. Then as [`decode`] (its greedy NMS at IoU 0.3, where MediaPipe averages the overlapping boxes).
pub fn decode_blaze(reg: &[f32], logit: &[f32]) -> Faces {
    let mut top = Top::default();
    for (a, (r, &l)) in reg.as_chunks::<16>().0.iter().zip(logit).take(BLAZE_ANCHORS).enumerate() {
        let score = 1.0 / (1.0 + (-l.clamp(-100.0, 100.0)).exp());
        top.offer(score, || {
            let (ax, ay) = (
                ((a % BLAZE_GRID) as f32 + 0.5) / BLAZE_GRID as f32,
                ((a / BLAZE_GRID) as f32 + 0.5) / BLAZE_GRID as f32,
            );
            let s = BLAZE_SIDE / 192.0;
            [(ax * 192.0 + r[0]) * s, (ay * 192.0 + r[1]) * s - BLAZE_TOP, r[2] * s, r[3] * s]
        });
    }
    top.faces()
}

/// The [`SCRATCH`] best candidates, best first; ties keep the order offered.
struct Top {
    cands: [Candidate; SCRATCH],
    n: usize,
}

impl Default for Top {
    fn default() -> Top {
        Top { cands: [Candidate::default(); SCRATCH], n: 0 }
    }
}

impl Top {
    fn offer(&mut self, score: f32, b: impl FnOnce() -> [f32; 4]) {
        let (cands, n) = (&mut self.cands, &mut self.n);
        // Not above the worst of a full scratch: later in the order than everything in it, so out.
        if score < FACE_THRESHOLD || (*n == SCRATCH && score <= cands[SCRATCH - 1].score) {
            return;
        }
        let mut at = (*n).min(SCRATCH - 1);
        *n = (*n + 1).min(SCRATCH);
        while at > 0 && cands[at - 1].score < score {
            cands[at] = cands[at - 1];
            at -= 1;
        }
        cands[at] = Candidate { score, b: b() };
    }

    fn faces(&self) -> Faces {
        let (cands, n) = (&self.cands, self.n);
        let mut kept = [Boxed::default(); SCRATCH];
        let mut nk = 0;
        for c in &cands[..n] {
            let Some(b) = cell_box(c) else { continue };
            if !kept[..nk].iter().any(|k| overlap_above_limit(&k.clip, &b.clip)) {
                kept[nk] = b;
                nk += 1;
            }
        }
        let widest = kept[..nk].iter().map(|b| u64::from(b.rect[2])).max().unwrap_or(0);
        let mut faces = Faces::default();
        for b in kept[..nk].iter().filter(|b| 5 * u64::from(b.rect[2]) >= 2 * widest).take(MAX_FACES) {
            faces.push(Face { rect: b.rect, score: b.score });
        }
        faces
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Outputs with every cell at score 0 and box (0, 0, 0, 0).
    struct Out {
        cls: [Vec<f32>; 3],
        obj: [Vec<f32>; 3],
        bbox: [Vec<f32>; 3],
    }

    impl Out {
        fn new() -> Out {
            let cells = |k: usize| COLS[k] * COLS[k];
            Out {
                cls: std::array::from_fn(|k| vec![0.0; cells(k)]),
                obj: std::array::from_fn(|k| vec![0.0; cells(k)]),
                bbox: std::array::from_fn(|k| vec![0.0; 4 * cells(k)]),
            }
        }

        /// Cell (r, c) of stride k: score `s` (cls = obj = s), box offsets and log sizes `b`.
        fn set(&mut self, k: usize, r: usize, c: usize, s: f32, b: [f32; 4]) {
            let i = r * COLS[k] + c;
            (self.cls[k][i], self.obj[k][i]) = (s, s);
            self.bbox[k][4 * i..][..4].copy_from_slice(&b);
        }

        fn decode(&self) -> Faces {
            decode(
                std::array::from_fn(|k| &self.cls[k][..]),
                std::array::from_fn(|k| &self.obj[k][..]),
                std::array::from_fn(|k| &self.bbox[k][..]),
            )
        }
    }

    #[test]
    fn threshold_nms_width_rule_and_cap() {
        let mut out = Out::new();
        // A 4-cell (32 px at stride 8) box at cell (10, 10): centre (84, 84) in 640x360, 1080p (204, 204, 96, 96).
        let big = [0.5, 0.5, 4f32.ln(), 4f32.ln()];
        out.set(0, 10, 10, 0.9, big);
        // Overlaps it (shifted half a cell): dropped by the NMS.
        out.set(0, 10, 11, 0.8, big);
        // Just below the threshold: never a candidate.
        out.set(0, 30, 30, 0.59, big);
        // Far away and 1/4 as wide: dropped by the width rule.
        out.set(0, 30, 60, 0.7, [0.5, 0.5, 0.0, 0.0]);
        let faces = out.decode();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces.as_slice()[0].rect, [204, 204, 96, 96]);
        assert_eq!(faces.as_slice()[0].score, 0.9);
        for i in 0..6 {
            out.set(1, 2, 2 + 4 * i, 0.61 + i as f32 / 100.0, big);
        }
        let faces = out.decode();
        assert_eq!(faces.len(), MAX_FACES);
        assert_eq!(faces.as_slice()[0].score, 0.9);
    }

    #[test]
    fn blaze_anchor_box_and_threshold() {
        let (mut reg, mut logit) = (vec![0.0; 16 * BLAZE_ANCHORS], vec![-10.0; BLAZE_ANCHORS]);
        // anchor (row 20, col 20): centre 20.5 x 4 input pixels, 273.3 in the 640 square, 133.3 below the
        // frame's top; a 19.2-pixel box is 64 in 640x360, 192 at 1080p
        let a = 20 * 48 + 20;
        (logit[a], reg[16 * a + 2], reg[16 * a + 3]) = (2.0, 19.2, 19.2);
        // just under 0.6 (sigmoid(0.4) = 0.599): never a candidate
        logit[30 * 48 + 40] = 0.4;
        let faces = decode_blaze(&reg, &logit);
        assert_eq!(faces.len(), 1);
        let [x, y, w, h] = faces.as_slice()[0].rect;
        assert!(
            x.abs_diff(724) <= 1 && y.abs_diff(304) <= 1 && w.abs_diff(192) <= 1 && h.abs_diff(192) <= 1,
            "{:?}",
            faces
        );
        assert!((faces.as_slice()[0].score - 0.8808).abs() < 1e-3);
    }
}
