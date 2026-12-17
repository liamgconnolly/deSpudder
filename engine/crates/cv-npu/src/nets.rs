//! The five nets through OpenVINO: the prepared 8-bit-input models of `win/prep_models.py` (u8 NHWC input, scale and
//! layout folded into the graph), compiled once by [`Nets::open`] and run by [`Nets::run`]: each due net's input is
//! written into its request's own input tensor, every due request is started, then the frame waits for them.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use openvino::{CompiledModel, Core, DeviceType, InferRequest, RwPropertyKey, Tensor};

use crate::face::{self, FACE_LUMA_LEN, Faces};
use crate::svdlut::FEATURES;

/// The person-segmentation size (Longpipe medium): the whole frame stretched to 512x320.
pub const SEG_W: usize = 512;
pub const SEG_H: usize = 320;
/// Bytes of a segmentation input row: [`SEG_W`] pixels R, G, B, X (cv-pre's `SEG_INPUT_BYTES` layout).
pub const SEG_IN_ROW: usize = SEG_W * 4;
/// Bytes of the alpha: [`SEG_H`] rows of [`SEG_W`] u8, 255 = person.
pub const SEG_ALPHA_BYTES: usize = SEG_W * SEG_H;
pub const PALM_INPUT_BYTES: usize = 192 * 192 * 3;
pub const LANDMARK_INPUT_BYTES: usize = 224 * 224 * 3;
pub const PALM_ANCHORS: usize = 2016;
const RGB224_BYTES: usize = 224 * 224 * 3;
/// How long the frame waits for its nets before it gives up on them (ms).
const WAIT_MS: i64 = 15_000;

/// Landmark model outputs in crop coordinates and world coordinates.
#[derive(Clone, Debug)]
pub struct LandmarkOutput {
    pub points: [f32; 63],
    pub presence: f32,
    pub handedness: f32,
    pub world: [f32; 63],
}

impl Default for LandmarkOutput {
    fn default() -> Self {
        Self { points: [0.0; 63], presence: 0.0, handedness: 0.0, world: [0.0; 63] }
    }
}

/// One frame's net inputs: a net is due when its input is given.
#[derive(Clone, Copy, Default)]
pub struct Inputs<'a> {
    /// YuNet: the 640x360 stretched luma ([`FACE_LUMA_LEN`] bytes).
    pub face: Option<&'a [u8]>,
    /// SVDLUT backbone: 224x224 RGB u8 HWC.
    pub backbone: Option<&'a [u8]>,
    /// Longpipe: [`SEG_H`] rows of [`SEG_IN_ROW`] bytes RGBX (X ignored).
    pub seg: Option<&'a [u8]>,
    /// MediaPipe palm detector: 192x192 RGB u8 HWC.
    pub palm: Option<&'a [u8]>,
    /// MediaPipe hand landmarks, one per crop: 224x224 RGB u8 HWC.
    pub landmarks: [Option<&'a [u8]>; 2],
}

/// The outputs of the nets that ran in the last [`Nets::run`]; a net that was not due keeps its older values.
pub struct Outputs {
    pub faces: Faces,
    pub features: [f32; FEATURES],
    /// `round(255 clip(alpha, 0, 1))` (`bench/background.Oracle`), `[SEG_H][SEG_W]`.
    pub alpha: Box<[u8]>,
    /// The palm detector's raw box regressions and score logits (`hands::decode_palms` reads them).
    pub palm_boxes: Box<[[f32; 18]; PALM_ANCHORS]>,
    pub palm_logits: Box<[f32; PALM_ANCHORS]>,
    pub landmarks: [LandmarkOutput; 2],
}

/// One compiled net and its requests.
struct Net {
    _model: CompiledModel,
    reqs: Vec<InferRequest>,
}

/// The compiled nets of one device.
pub struct Nets {
    _core: Core,
    face: Net,
    /// BlazeFace full range, when the manifest lists it (`win/prep_blazeface.py`), and whether it runs instead of
    /// YuNet ([`Nets::set_face_blaze`]).
    blaze: Option<Net>,
    use_blaze: bool,
    backbone: Net,
    seg: Net,
    palm: Net,
    /// Two requests: up to two hand crops a frame.
    landmarks: Net,
    out: Outputs,
}

/// The prepared files, and YuNet's outputs in graph order (its keypoints, last, are not read).
const YUNET: &str = "yunet.u8.640x640.onnx";
const BLAZE: &str = "blazeface_full.u8.360x640.xml";
const BACKBONE: &str = "svdlut_ppr10k_b_backbone.u8.onnx";
const SEG: &str = "medium_matting_landscape.u8.onnx";
const PALM: &str = "palm_detection_mediapipe_2023feb.u8.onnx";
const LANDMARKS: &str = "handpose_estimation_mediapipe_2023feb.u8.onnx";
const YUNET_OUTS: [&str; 9] =
    ["cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16", "bbox_32"];

impl Nets {
    /// Compiles the prepared models listed in `<models_dir>/manifest.json` (`win/prep_models.py`) for `device`
    /// ("NPU", "CPU", ...): LATENCY hint, FP16 (f32 on the CPU, where the reference precision is wanted), compiled
    /// blobs cached in [`blob_cache_dir`](crate::blob_cache_dir). NPU_TURBO is never set (lowest power first). YuNet
    /// is the 640x640 reference variant.
    pub fn open(models_dir: &Path, device: &str) -> Result<Nets> {
        let path = models_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let manifest: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let mut core = crate::ov_core()?;
        let d = DeviceType::from(device);
        core.set_property(&d, &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
        let precision = if device == "CPU" { "f32" } else { "f16" };
        core.set_property(&d, &RwPropertyKey::HintInferencePrecision, precision)?;
        let cache = crate::blob_cache_dir(models_dir);
        core.set_property(&d, &RwPropertyKey::CacheDir, cache.to_str().context("non-UTF-8 models path")?)?;
        let mut net = |file: &str, shape: [i64; 4], outs: &[&str], reqs: usize| -> Result<Net> {
            let entry = &manifest[file];
            ensure!(entry.is_object(), "{} does not list {file}: run win/prep_models.py", path.display());
            let listed: Vec<i64> =
                entry["input"]["shape"].as_array().into_iter().flatten().filter_map(|v| v.as_i64()).collect();
            ensure!(listed == shape, "{file}: input shape {listed:?} in the manifest, expected {shape:?}");
            let p = models_dir.join(file);
            let model = core
                .compile_model_from_file(p.to_str().context("non-UTF-8 models path")?, d.to_owned())
                .with_context(|| format!("compiling {} for {device}", p.display()))?;
            // OpenVINO keeps the ONNX graph's output order (prep_models keeps it; `outs` lists it): a port's own name
            // can be an internal one ("291" for cls_8), so outputs are read by index, checked here by shape.
            for (i, o) in outs.iter().enumerate() {
                let want: Vec<i64> =
                    entry["outputs"][*o].as_array().into_iter().flatten().filter_map(|v| v.as_i64()).collect();
                let got = model.get_output_by_index(i)?.get_shape()?.get_dimensions().to_vec();
                ensure!(got == want, "{file}: output {i} is {got:?}, the manifest's {o} is {want:?}");
            }
            let reqs = (0..reqs).map(|_| model.create_infer_request()).collect::<Result<_, _>>()?;
            Ok(Net { _model: model, reqs })
        };
        let face = net(YUNET, [1, 640, 640, 1], &YUNET_OUTS, 1)?;
        let blaze_outs = ["reshaped_regressor_face_4", "reshaped_classifier_face_4"];
        let blaze = manifest[BLAZE].is_object().then(|| net(BLAZE, [1, 360, 640, 1], &blaze_outs, 1)).transpose()?;
        let backbone = net(BACKBONE, [1, 224, 224, 3], &["features"], 1)?;
        let seg = net(SEG, [1, SEG_H as i64, SEG_W as i64, 3], &["alpha"], 1)?;
        let palm = net(PALM, [1, 192, 192, 3], &["Identity", "Identity_1"], 1)?;
        let landmarks = net(LANDMARKS, [1, 224, 224, 3], &["Identity", "Identity_1", "Identity_2", "Identity_3"], 2)?;
        let out = Outputs {
            faces: Faces::default(),
            features: [0.0; FEATURES],
            alpha: vec![0; SEG_ALPHA_BYTES].into(),
            palm_boxes: Box::new([[0.0; 18]; PALM_ANCHORS]),
            palm_logits: Box::new([0.0; PALM_ANCHORS]),
            landmarks: Default::default(),
        };
        Ok(Nets { _core: core, face, blaze, use_blaze: false, backbone, seg, palm, landmarks, out })
    }

    /// Runs the due nets of `inputs` (all at once: each starts as soon as its input is written, then one wait for
    /// all) and decodes their outputs. On an error every started request has been waited for.
    pub fn run(&mut self, inputs: &Inputs) -> Result<&Outputs> {
        let lens = [FACE_LUMA_LEN, RGB224_BYTES, SEG_H * SEG_IN_ROW, PALM_INPUT_BYTES, LANDMARK_INPUT_BYTES];
        let [lm0, lm1] = inputs.landmarks;
        let given = [inputs.face, inputs.backbone, inputs.seg, inputs.palm, lm0, lm1];
        for (i, input) in given.iter().enumerate() {
            if let Some(input) = input {
                ensure!(
                    input.len() >= lens[i.min(4)],
                    "net input {i}: {} bytes, expected {}",
                    input.len(),
                    lens[i.min(4)]
                );
            }
        }
        let reqs = self.requests();
        let mut started = [false; 6];
        let mut result = Ok(());
        for (i, (req, input)) in reqs.into_iter().zip(given).enumerate() {
            let Some(input) = input else { continue };
            let mut start = || -> Result<()> {
                let mut t = req.get_input_tensor()?;
                let dst = t.get_data_mut::<u8>()?;
                match i {
                    // Rows 360..640 stay as create_infer_request zeroed them: the 640x360 image sits in the top rows
                    // (BlazeFace's input is the 640x360 image alone).
                    0 => dst[..FACE_LUMA_LEN].copy_from_slice(&input[..FACE_LUMA_LEN]),
                    // shortcut: strips X on the CPU (164 K pixels), until cv-pre's input pass writes packed RGB.
                    2 => {
                        for (d, s) in dst.as_chunks_mut::<3>().0.iter_mut().zip(input.as_chunks::<4>().0) {
                            *d = [s[0], s[1], s[2]];
                        }
                    }
                    _ => dst.copy_from_slice(&input[..dst.len()]),
                }
                req.infer_async()?;
                Ok(())
            };
            if let Err(e) = start() {
                result = Err(e);
                break;
            }
            started[i] = true;
        }
        let reqs = self.requests();
        for (req, _) in reqs.into_iter().zip(started).filter(|(_, s)| *s) {
            if let Err(e) = req.wait(WAIT_MS) {
                result = result.and(Err(e.into()));
            }
        }
        result.context("NPU inference failed")?;
        if started[0] {
            self.decode_faces()?;
        }
        if started[1] {
            let t = self.backbone.reqs[0].get_output_tensor_by_index(0)?;
            self.out.features.copy_from_slice(&t.get_data::<f32>()?[..FEATURES]);
        }
        if started[2] {
            let t = self.seg.reqs[0].get_output_tensor_by_index(0)?;
            decode_alpha(t.get_data::<f32>()?, &mut self.out.alpha);
        }
        if started[3] {
            let req = &self.palm.reqs[0];
            let boxes = req.get_output_tensor_by_index(0)?;
            for (d, s) in self.out.palm_boxes.iter_mut().zip(boxes.get_data::<f32>()?.as_chunks::<18>().0) {
                *d = *s;
            }
            let logits = req.get_output_tensor_by_index(1)?;
            self.out.palm_logits.copy_from_slice(&logits.get_data::<f32>()?[..PALM_ANCHORS]);
        }
        for (k, out) in self.out.landmarks.iter_mut().enumerate().filter(|(k, _)| started[4 + k]) {
            let req = &self.landmarks.reqs[k];
            out.points.copy_from_slice(&req.get_output_tensor_by_index(0)?.get_data::<f32>()?[..63]);
            out.presence = req.get_output_tensor_by_index(1)?.get_data::<f32>()?[0];
            out.handedness = req.get_output_tensor_by_index(2)?.get_data::<f32>()?[0];
            out.world.copy_from_slice(&req.get_output_tensor_by_index(3)?.get_data::<f32>()?[..63]);
        }
        Ok(&self.out)
    }

    /// The requests in the order of [`Inputs`]' fields.
    fn requests(&mut self) -> [&mut InferRequest; 6] {
        let [l0, l1] = &mut self.landmarks.reqs[..] else { unreachable!("two landmark requests") };
        let face = match &mut self.blaze {
            Some(b) if self.use_blaze => &mut b.reqs[0],
            _ => &mut self.face.reqs[0],
        };
        [face, &mut self.backbone.reqs[0], &mut self.seg.reqs[0], &mut self.palm.reqs[0], l0, l1]
    }

    /// BlazeFace full range finds the faces instead of YuNet (`face_model = blaze`); an error if it was not prepared.
    pub fn set_face_blaze(&mut self, on: bool) -> Result<()> {
        ensure!(!on || self.blaze.is_some(), "{BLAZE} is not in the manifest: run win/prep_blazeface.py");
        self.use_blaze = on;
        Ok(())
    }

    /// The outputs of the last [`Nets::run`].
    pub fn outputs(&self) -> &Outputs {
        &self.out
    }

    fn decode_faces(&mut self) -> Result<()> {
        if let Some(b) = self.blaze.as_ref().filter(|_| self.use_blaze) {
            let (reg, logit) = (b.reqs[0].get_output_tensor_by_index(0)?, b.reqs[0].get_output_tensor_by_index(1)?);
            self.out.faces = face::decode_blaze(reg.get_data::<f32>()?, logit.get_data::<f32>()?);
            return Ok(());
        }
        let req = &self.face.reqs[0];
        let mut t: [Option<Tensor>; 9] = Default::default();
        for (i, t) in t.iter_mut().enumerate() {
            *t = Some(req.get_output_tensor_by_index(i)?);
        }
        let mut d = [&[][..]; 9];
        for (d, t) in d.iter_mut().zip(t.iter().flatten()) {
            *d = t.get_data::<f32>()?;
        }
        self.out.faces = face::decode([d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]);
        Ok(())
    }
}

/// Longpipe's alpha as the mask: `round(255 clip(alpha, 0, 1))` in float32 (`bench/background.Oracle`).
pub fn decode_alpha(alpha: &[f32], mask: &mut [u8]) {
    for (d, &a) in mask.iter_mut().zip(alpha) {
        *d = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
}
