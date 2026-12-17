//! DN1 K5: FastDVDnet (Tassano et al. 2020, MIT) as a video denoiser of the frame's low band, at [`DN_W`] x [`DN_H`]
//! (`win/export_fastdvdnet.py`'s two stages, straight from their ONNX). Each frame runs stage 1 on the newest three
//! inputs, then stage 2 on the newest three stage-1 outputs: the result is the frame two before the newest, so the
//! caller delays its full-resolution frames by two to match.
//!
//! Or LaverNet (Zhao et al. 2026, MIT; `win/export_lavernet.py`): one recurrent step a frame on the newest input and
//! the carried state, no lookahead (always causal), no noise input (the noise map is ignored).

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use openvino::{CompiledModel, Core, DeviceType, InferRequest, RwPropertyKey};

pub const DN_W: usize = 480;
pub const DN_H: usize = 272;
/// One planar RGB frame, `[3][DN_H][DN_W]`, values in [0, 1].
pub const DN_LEN: usize = 3 * DN_W * DN_H;

struct Stage {
    _model: CompiledModel,
    req: InferRequest,
}

impl Stage {
    /// Runs on `ins` with the noise map `sigma` (`[DN_H][DN_W]`, in [0, 1] units) into `out`.
    /// `ms` gains the wall time of (copy in, infer, copy out).
    fn run(&mut self, ins: [&[f32]; 3], sigma: &[f32], out: &mut [f32], ms: &mut [f32; 3]) -> Result<()> {
        let t = std::time::Instant::now();
        for (name, x) in ["in0", "in1", "in2"].into_iter().zip(ins) {
            let mut t = self.req.get_tensor(name)?;
            t.get_data_mut::<f32>()?.copy_from_slice(x);
        }
        self.req.get_tensor("noise_map")?.get_data_mut::<f32>()?.copy_from_slice(sigma);
        let t1 = std::time::Instant::now();
        self.req.infer()?;
        let t2 = std::time::Instant::now();
        out.copy_from_slice(&self.req.get_output_tensor_by_index(0)?.get_data::<f32>()?[..DN_LEN]);
        let s = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f32() * 1e3;
        ms[0] += s(t, t1);
        ms[1] += s(t1, t2);
        ms[2] += s(t2, std::time::Instant::now());
        Ok(())
    }
}

/// LaverNet's step and its state (`[32][DN_H/2][DN_W/2]`), carried between frames.
struct Laver {
    _model: CompiledModel,
    req: InferRequest,
    state: Box<[f32]>,
    /// The next step starts the state from its own frame (a new stream).
    restart: bool,
}

impl Laver {
    fn run(&mut self, rgb: &[f32], out: &mut [f32], ms: &mut [f32; 3]) -> Result<()> {
        let t = std::time::Instant::now();
        self.req.get_tensor("rgb")?.get_data_mut::<f32>()?.copy_from_slice(rgb);
        self.req.get_tensor("state")?.get_data_mut::<f32>()?.copy_from_slice(&self.state);
        self.req.get_tensor("reset")?.get_data_mut::<f32>()?[0] = self.restart as u8 as f32;
        self.restart = false;
        let t1 = std::time::Instant::now();
        self.req.infer()?;
        let t2 = std::time::Instant::now();
        out.copy_from_slice(&self.req.get_tensor("out")?.get_data::<f32>()?[..DN_LEN]);
        self.state.copy_from_slice(self.req.get_tensor("state_out")?.get_data::<f32>()?);
        let s = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f32() * 1e3;
        ms[0] += s(t, t1);
        ms[1] += s(t1, t2);
        ms[2] += s(t2, std::time::Instant::now());
        Ok(())
    }
}

/// The two stages, the last three inputs and the last three stage-1 outputs; or LaverNet.
pub struct VideoDenoiser {
    _core: Core,
    s1: Option<Stage>,
    s2: Option<Stage>,
    laver: Option<Laver>,
    ins: VecDeque<Box<[f32]>>,
    mid: VecDeque<Box<[f32]>>,
    out: Box<[f32]>,
    /// The last push's wall times in ms, both stages: (copy in, infer, copy out).
    pub ms: [f32; 3],
    /// Causal: the result is the newest frame's, its two missing future frames mirrored from the past (as FastDVDnet
    /// pads a sequence's end): no lookahead, three stage-1 runs a frame instead of one.
    pub causal: bool,
}

impl VideoDenoiser {
    /// Compiles `fastdvdnet_s1_480x272.onnx` and `_s2_` (`laver`: `lavernet_480x272.onnx`) in `models_dir` for `device`
    /// (LATENCY, f16 off the CPU).
    pub fn open(models_dir: &Path, device: &str, laver: bool) -> Result<VideoDenoiser> {
        let mut core = crate::ov_core()?;
        let d = DeviceType::from(device);
        core.set_property(&d, &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
        core.set_property(&d, &RwPropertyKey::HintInferencePrecision, if device == "CPU" { "f32" } else { "f16" })?;
        // the cache rule keys on the prepared folder (installed: under %LOCALAPPDATA%, which users can write)
        let cache = crate::blob_cache_dir(&models_dir.join("prepared"));
        core.set_property(&d, &RwPropertyKey::CacheDir, cache.to_str().context("non-UTF-8 models path")?)?;
        let mut compile = |name: String, script: &str| -> Result<(CompiledModel, InferRequest)> {
            let p = models_dir.join(name);
            ensure!(p.exists(), "{} missing: run win/{script}", p.display());
            let model = core
                .compile_model_from_file(p.to_str().context("non-UTF-8 models path")?, d.to_owned())
                .with_context(|| format!("compiling {} for {device}", p.display()))?;
            let req = model.create_infer_request()?;
            Ok((model, req))
        };
        let (mut s1, mut s2, mut lv) = (None, None, None);
        if laver {
            let (_model, req) = compile(format!("lavernet_{DN_W}x{DN_H}.onnx"), "export_lavernet.py")?;
            lv = Some(Laver { _model, req, state: vec![0.0; 32 * (DN_W / 2) * (DN_H / 2)].into(), restart: true });
        } else {
            for (n, s) in [(1, &mut s1), (2, &mut s2)] {
                let (_model, req) = compile(format!("fastdvdnet_s{n}_{DN_W}x{DN_H}.onnx"), "export_fastdvdnet.py")?;
                *s = Some(Stage { _model, req });
            }
        }
        Ok(VideoDenoiser {
            _core: core,
            s1,
            s2,
            laver: lv,
            ins: VecDeque::new(),
            mid: VecDeque::new(),
            out: vec![0.0; DN_LEN].into(),
            ms: [0.0; 3],
            causal: laver,
        })
    }

    /// Takes the newest frame's low band (`[3][DN_H][DN_W]` RGB in [0, 1]) and its noise map (`[DN_H][DN_W]`, the noise
    /// SD in code values / 255).
    /// Returns (the input, the denoised) of the frame two before it, once five frames are in (causal: of this frame,
    /// once three are in; LaverNet: of this frame, always).
    pub fn push(&mut self, rgb: &[f32], sigma: &[f32]) -> Result<Option<(&[f32], &[f32])>> {
        ensure!(rgb.len() == DN_LEN, "denoiser input: {} floats, expected {DN_LEN}", rgb.len());
        ensure!(sigma.len() == DN_W * DN_H, "denoiser noise map: {} floats, expected {}", sigma.len(), DN_W * DN_H);
        self.ms = [0.0; 3];
        if let Some(lv) = &mut self.laver {
            let slot = match self.ins.pop_front() {
                Some(mut s) => {
                    s.copy_from_slice(rgb);
                    s
                }
                None => rgb.into(),
            };
            self.ins.push_back(slot);
            lv.run(rgb, &mut self.out, &mut self.ms)?;
            return Ok(Some((&self.ins[0], &self.out)));
        }
        let (s1, s2) = (self.s1.as_mut().unwrap(), self.s2.as_mut().unwrap());
        let mut slot = if self.ins.len() == 3 { self.ins.pop_front().unwrap() } else { vec![0.0; DN_LEN].into() };
        slot.copy_from_slice(rgb);
        self.ins.push_back(slot);
        if self.ins.len() < 3 {
            return Ok(None);
        }
        if self.causal {
            // stage-1 centres t-1, t and the mirrored t+1: (t-2, t-1, t), (t-1, t, t-1), (t, t-1, t-2)
            while self.mid.len() < 3 {
                self.mid.push_back(vec![0.0; DN_LEN].into());
            }
            let [a, b, c] = [&self.ins[0], &self.ins[1], &self.ins[2]];
            for (k, ins) in [[a, b, c], [b, c, b], [c, b, a]].into_iter().enumerate() {
                s1.run(ins.map(|x| &x[..]), sigma, &mut self.mid[k], &mut self.ms)?;
            }
            s2.run([&self.mid[0], &self.mid[1], &self.mid[2]], sigma, &mut self.out, &mut self.ms)?;
            return Ok(Some((&self.ins[2], &self.out)));
        }
        let mut m = if self.mid.len() == 3 { self.mid.pop_front().unwrap() } else { vec![0.0; DN_LEN].into() };
        s1.run([&self.ins[0], &self.ins[1], &self.ins[2]], sigma, &mut m, &mut self.ms)?;
        self.mid.push_back(m);
        if self.mid.len() < 3 {
            return Ok(None);
        }
        s2.run([&self.mid[0], &self.mid[1], &self.mid[2]], sigma, &mut self.out, &mut self.ms)?;
        // the stage-2 centre is the stage-1 output of ins t-2..t centred on t-1, less one: frame t-2 = ins[0]
        Ok(Some((&self.ins[0], &self.out)))
    }

    /// Forgets the history (a new stream).
    pub fn reset(&mut self) {
        self.ins.clear();
        self.mid.clear();
        if let Some(lv) = &mut self.laver {
            lv.restart = true;
        }
    }
}
