//! The SVDLUT, enhance_lut.SVDLUT._transform plus its relu and clamp (shaders/svdlut.glsl): a frame's tables
//! (`SvdlutTables`), the chain's histograms of its output (`SvdlutStats`), and `SvdlutApply`, its pass of its own (the
//! stage the golden tests check). The chain has no SVDLUT image: the passes that read its output apply it themselves.

use crate::tone::face_core;
use crate::{FACE_SLOTS, GTAB_LEN, LTAB_LEN, NetMix, check_size, groups, put_f32, shaders};
use anyhow::{Context, Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Hist, Image, Mem, Pipeline, Res, push_u32, spirv_words};

const LV2: usize = 33 * 33;
/// Upload layout (std430 `Tables` in the shaders): bias as a vec4, the mix as a vec4 (neutral gains r, g, b, then the
/// strength), the chroma keep as a vec4 (amount, exponent, 0, 0), ltab as `[pair][v][u]` vec4 of the three colours,
/// then gtab as given.
const LT_OFFSET: usize = 48;
const LV: usize = 33;
const GV: usize = 17;
const GT_OFFSET: usize = LT_OFFSET + 3 * LV2 * 16;
const TABLE_BYTES: usize = GT_OFFSET + GTAB_LEN * 4;

/// A frame's tables in the upload buffer the shaders read.
pub(crate) struct SvdlutTables {
    buf: Buffer,
}

impl SvdlutTables {
    pub(crate) fn new(gpu: &Gpu) -> Result<SvdlutTables> {
        Ok(SvdlutTables { buf: gpu.buffer(TABLE_BYTES, Mem::Upload)? })
    }

    /// Write the folded tables (the `PostParams` layouts) into the mapped upload buffer.
    pub(crate) fn set(&mut self, gtab: &[f32], ltab: &[f32], bias: [f32; 3], mix: NetMix) -> Result<()> {
        ensure!(gtab.len() == GTAB_LEN, "gtab has {} floats, expected {GTAB_LEN} ([3][3][17][17])", gtab.len());
        ensure!(ltab.len() == LTAB_LEN, "ltab has {} floats, expected {LTAB_LEN} ([3][3][33][33])", ltab.len());
        let gains = if mix.neutral || mix.level { net_gains(gtab, ltab, bias, mix) } else { [1.0; 3] };
        let m = self.buf.mapped_mut();
        for (i, v) in bias.into_iter().chain([0.0]).chain(gains).chain([mix.strength, mix.chroma, mix.chroma_exp, 0.0, 0.0]).enumerate() {
            put_f32(m, i, v);
        }
        let lt = &mut m[LT_OFFSET..GT_OFFSET];
        for pair in 0..3 {
            for vu in 0..LV2 {
                let o = (pair * LV2 + vu) * 4;
                for c in 0..3 {
                    put_f32(lt, o + c, ltab[(c * 3 + pair) * LV2 + vu]);
                }
                put_f32(lt, o + 3, 0.0);
            }
        }
        let gt = &mut m[GT_OFFSET..];
        for (i, &v) in gtab.iter().enumerate() {
            put_f32(gt, i, v);
        }
        Ok(())
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buf
    }
}

/// grid_sample's tap (align_corners=True, border): the lower vertex and the weight of the upper (shaders/svdlut.glsl).
fn tap(v: f32, n: usize) -> (usize, f32) {
    let p = ((v + 1.0) * 0.5 * (n - 1) as f32).clamp(0.0, (n - 1) as f32);
    let i = (p as usize).min(n - 2);
    (i, p - i as f32)
}

/// The neutral gains of a frame's tables (bench/chains.py `Model`, `neutral`): the tables on a grey ramp of 19 values
/// 0.05 .. 0.95 at grid vertex (0, 0), where every pixel but the last row and column sits; each output channel clamped
/// to [0, 1] and summed over the ramp; gain = clip(mean of the three sums / the channel's sum, 0.5, 2).
#[cfg(test)]
pub(crate) fn neutral_gains(gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> [f32; 3] {
    net_gains(gtab, ltab, bias, NetMix { strength: 1.0, neutral: true, level: false, chroma: 0.0, chroma_exp: 1.0 })
}

/// The channel gains of `mix`: `neutral_gains` (with `neutral`), then times clip(9.5 / the ramp's mean gained output
/// sum, 0.5, 2) (with `level`; 9.5 is the ramp's own sum), so a grey ramp keeps its brightness on average.
pub(crate) fn net_gains(gtab: &[f32], ltab: &[f32], bias: [f32; 3], mix: NetMix) -> [f32; 3] {
    let sum = ramp_sums(gtab, ltab, bias);
    let mean = sum.iter().sum::<f32>() / 3.0;
    let g = if mix.neutral { sum.map(|s| (mean / s.max(1e-6)).clamp(0.5, 2.0)) } else { [1.0; 3] };
    if !mix.level {
        return g;
    }
    let out = (0..3).map(|c| sum[c] * g[c]).sum::<f32>() / 3.0;
    let k = (9.5 / out.max(1e-6)).clamp(0.5, 2.0);
    g.map(|x| x * k)
}

/// The tables' output on `neutral_gains`' grey ramp, each channel clamped to [0, 1] and summed over the ramp.
fn ramp_sums(gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> [f32; 3] {
    let mut sum = [0f32; 3];
    for i in 0..19 {
        let img = (0.05 + 0.05 * i as f32) * 2.0 - 1.0;
        let (j, f) = tap(img, GV);
        let (l, fl) = tap(img, LV);
        for (c, s) in sum.iter_mut().enumerate() {
            let g = |k: usize, j: usize| gtab[((c * 3 + k) * GV + j) * GV];
            let line = |k: usize| g(k, j) * (1.0 - f) + g(k, j + 1) * f;
            let lut = |pair: usize| {
                let at = |v: usize, u: usize| ltab[((c * 3 + pair) * LV + v) * LV + u];
                (at(l, l) * (1.0 - fl) + at(l, l + 1) * fl) * (1.0 - fl) + (at(l + 1, l) * (1.0 - fl) + at(l + 1, l + 1) * fl) * fl
            };
            let o = g(0, 0) + (line(1) + line(2)) + (lut(0) + lut(1) + lut(2)) + bias[c];
            *s += o.clamp(0.0, 1.0);
        }
    }
    sum
}

/// The SVDLUT as a pass of its own, writing its output image.
pub struct SvdlutApply {
    pipe: Pipeline,
    tables: SvdlutTables,
    out: Image,
    w: u32,
    h: u32,
}

impl SvdlutApply {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<SvdlutApply> {
        Ok(SvdlutApply {
            pipe: gpu.pipeline(
                &spirv_words(shaders::SVDLUT),
                &[Bind::StorageImage, Bind::StorageImage, Bind::StorageBuffer],
                8,
            )?,
            tables: SvdlutTables::new(gpu)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
        })
    }

    /// Apply the tables (`gtab` `[c][k][v][u]`, `ltab` `[c][pair][v][u]`, see `PostParams`) to `input`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, gtab: &[f32], ltab: &[f32], bias: [f32; 3], mix: NetMix) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        self.tables.set(gtab, ltab, bias, mix)?;
        let mut cmd = gpu.begin()?;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out), Res::Buffer(self.tables.buffer())],
            push_u32(&[self.w, self.h]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
        cmd.submit_wait()?;
        Ok(&self.out)
    }
}

/// The linear-luma histograms the chain takes of the SVDLUT output, applying the tables to the pre-chain output in the
/// pass (shaders/svdlut_hist.comp): the highlight anchor's p95 over the frame at stride 8 (what `LumaPercentile::linear`
/// takes of the SVDLUT image) and each face slot's face-core median (what `FaceStat` takes).
pub(crate) struct SvdlutStats {
    pipe: Pipeline,
    anchor: Hist,
    face: [Hist; FACE_SLOTS],
    w: u32,
    h: u32,
}

impl SvdlutStats {
    pub(crate) fn new(gpu: &Gpu, w: u32, h: u32) -> Result<SvdlutStats> {
        Ok(SvdlutStats {
            pipe: gpu.pipeline(
                &spirv_words(shaders::SVDLUT_HIST),
                &[Bind::StorageImage, Bind::StorageBuffer, Bind::StorageBuffer],
                32,
            )?,
            anchor: Hist::new(gpu)?,
            face: [Hist::new(gpu)?, Hist::new(gpu)?, Hist::new(gpu)?, Hist::new(gpu)?],
            w,
            h,
        })
    }

    /// Count the box `[x0, y0, x1, y1]` (x1, y1 exclusive) of `input` with `tables` applied, every `stride` pixels.
    fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        hist: &'a Hist,
        [x0, y0, x1, y1]: [u32; 4],
        stride: u32,
        skip: f32,
    ) {
        let n = |a: u32, b: u32| groups(b.saturating_sub(a).div_ceil(stride).max(1), 16);
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(hist.buffer()), Res::Buffer(tables.buffer())],
            push_u32(&[self.w, self.h, x0, y0, x1, y1, stride, skip.to_bits()]),
            [n(x0, x1), n(y0, y1), 1],
        );
    }

    /// The anchor's histogram of `input` (the pre-chain output) under `tables`.
    pub(crate) fn record_anchor<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, tables: &'a SvdlutTables, unclipped: bool) {
        let skip = if unclipped { crate::ANCHOR_CLIP } else { f32::INFINITY };
        self.record(cmd, input, tables, &self.anchor, [0, 0, self.w, self.h], 8, skip);
    }

    /// Face slot `slot`'s histogram of the core of `face` (`[x, y, w, h]`) in `input` under `tables`.
    pub(crate) fn record_face<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        slot: usize,
        face: [u32; 4],
    ) {
        self.record(cmd, input, tables, &self.face[slot], face_core(face, self.w, self.h), 1, f32::INFINITY);
    }

    /// The anchor's histogram, for the GPU state pass (`StatePass::record_exposure`).
    pub(crate) fn anchor(&self) -> &Hist {
        &self.anchor
    }

    /// Face slot `slot`'s histogram, for the GPU state pass (`StatePass::record_face`).
    pub(crate) fn face(&self, slot: usize) -> &Hist {
        &self.face[slot]
    }

    /// The p95 of the anchor's histogram (after the submission completed); resets it.
    /// None when no sample was counted (with `unclipped`, a fully clipped frame).
    pub(crate) fn anchor_p95(&mut self) -> Option<f32> {
        self.anchor.take_quantile(0.95)
    }

    /// The median of face slot `slot`'s histogram (after the submission completed); resets it.
    pub(crate) fn face_median(&mut self, slot: usize) -> Result<f32> {
        self.face[slot].take_quantile(0.5).context("the face core is empty")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_gain_undoes_a_uniform_brightening() {
        // every grey maps to 0.6: the ramp's mean output 0.6 x 19 = 11.4 against 9.5 in
        let (g, l) = (vec![0f32; GTAB_LEN], vec![0f32; LTAB_LEN]);
        let k = net_gains(&g, &l, [0.6; 3], NetMix { strength: 1.0, neutral: false, level: true, chroma: 0.0, chroma_exp: 1.0 });
        assert!(k.iter().all(|v| (v - 9.5 / 11.4).abs() < 1e-5), "{k:?}");
    }

    #[test]
    fn neutral_gains_of_a_flat_table() {
        // Only the bias: every grey maps to it, so the gains are mean / channel (bounded to 0.5 .. 2).
        let (g, l) = (vec![0f32; GTAB_LEN], vec![0f32; LTAB_LEN]);
        let k = neutral_gains(&g, &l, [0.5, 0.25, 0.5]);
        let mean = (0.5 + 0.25 + 0.5) / 3.0;
        for (got, want) in k.iter().zip([mean / 0.5, mean / 0.25, mean / 0.5]) {
            assert!((got - want).abs() < 1e-5, "{k:?}");
        }
        assert_eq!(neutral_gains(&g, &l, [0.9, 0.1, 0.9])[1], 2.0); // bounded
        // The identity in the r-g pair table's red channel (ltab[0][0][v][u] = (u / 32)): grey in, grey out for red.
        let mut l = vec![0f32; LTAB_LEN];
        for v in 0..LV {
            for u in 0..LV {
                l[v * LV + u] = u as f32 / 32.0;
                l[((3 + 1) * LV + v) * LV + u] = u as f32 / 32.0; // green, pair rb
                l[((6 + 2) * LV + v) * LV + u] = u as f32 / 32.0; // blue, pair gb
            }
        }
        let k = neutral_gains(&g, &l, [0.0; 3]);
        assert!(k.iter().all(|v| (v - 1.0).abs() < 1e-5), "{k:?}");
        // The grid's x-line (k = 1) at vertex u = 0 only: channel c reads 0.1 (c + 1) whatever the grey; any other u
        // or k would read zeros and pin the gain to 2.
        let mut g = vec![0f32; GTAB_LEN];
        for c in 0..3 {
            for v in 0..GV {
                g[((c * 3 + 1) * GV + v) * GV] = 0.1 * (c + 1) as f32;
            }
        }
        let k = neutral_gains(&g, &vec![0f32; LTAB_LEN], [0.0; 3]);
        for (c, got) in k.iter().enumerate() {
            assert!((got - 0.2 / (0.1 * (c + 1) as f32)).abs() < 1e-5, "{k:?}");
        }
    }
}
