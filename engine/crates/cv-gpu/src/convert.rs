//! Working image -> packed output formats (YUYV, rgb24), and host transfers.
//!
//! A frame's producer can pack it in its own last pass instead (cv-post's sharpen): it writes the converter's buffer
//! through [`PackOut`] in the converter's layout, which saves this module's pass and a submission.

use crate::cmd::check_same_size;
use crate::resources::{Bind, Buffer, Fmt, Image, Mem, Pipeline, Res, push_u32, spirv_words};
use crate::{ExtNv12, Gpu, shaders};
use anyhow::{Result, ensure};
use half::f16;

fn groups(n: u32, local: u32) -> u32 {
    n.div_ceil(local)
}

/// Rgba16f image -> packed YUYV 4:2:2 (bytes Y0 U Y1 V), BT.601 limited range, into a host-readable buffer.
pub struct YuyvOut {
    pipe: Pipeline,
    out: Buffer,
    w: u32,
    h: u32,
    gpu_ms: f32,
}

impl YuyvOut {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<YuyvOut> {
        ensure!(w.is_multiple_of(2) && h > 0, "YUYV needs an even width, got {w}x{h}");
        Ok(YuyvOut {
            pipe: gpu.pipeline(&spirv_words(shaders::RGBA_TO_YUYV), &[Bind::StorageImage, Bind::StorageBuffer], 8)?,
            out: gpu.buffer(w as usize * h as usize * 2, Mem::Readback)?,
            w,
            h,
            gpu_ms: 0.0,
        })
    }

    /// Convert `img` (w x h, Rgba16f); the returned `w * h * 2` bytes are valid until the next call.
    pub fn convert(&mut self, gpu: &Gpu, img: &Image) -> Result<&[u8]> {
        ensure!(img.format() == Fmt::Rgba16f, "YuyvOut needs an Rgba16f image");
        check_same_size(img, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(img), Res::Buffer(&self.out)],
            push_u32(&[self.w, self.h]),
            [groups(self.w / 2, 16), groups(self.h, 16), 1],
        );
        cmd.timestamp("yuyv");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(self.out.mapped())
    }

    /// GPU time of the last `convert`.
    pub fn gpu_ms(&self) -> f32 {
        self.gpu_ms
    }
}

/// Rgba16f image -> rgb24 bytes, the final u8 conversion `trunc(clip(x, 0, 1) * 255 + 0.5)`.
pub struct Rgb8Out {
    pipe: Pipeline,
    out: Buffer,
    w: u32,
    h: u32,
    gpu_ms: f32,
}

impl Rgb8Out {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Rgb8Out> {
        ensure!(w.is_multiple_of(4) && h > 0, "rgb24 output needs a width that is a multiple of 4, got {w}x{h}");
        Ok(Rgb8Out {
            pipe: gpu.pipeline(&spirv_words(shaders::RGBA_TO_RGB8), &[Bind::StorageImage, Bind::StorageBuffer], 8)?,
            out: gpu.buffer(w as usize * h as usize * 3, Mem::Readback)?,
            w,
            h,
            gpu_ms: 0.0,
        })
    }

    /// Convert `img`; the returned `w * h * 3` bytes (HWC) are valid until the next call.
    pub fn convert(&mut self, gpu: &Gpu, img: &Image) -> Result<&[u8]> {
        ensure!(img.format() == Fmt::Rgba16f, "Rgb8Out needs an Rgba16f image");
        check_same_size(img, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(img), Res::Buffer(&self.out)],
            push_u32(&[self.w, self.h]),
            [groups(self.w / 4, 16), groups(self.h, 16), 1],
        );
        cmd.timestamp("rgb8");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(self.out.mapped())
    }

    pub fn gpu_ms(&self) -> f32 {
        self.gpu_ms
    }
}

/// The converter a frame ends in, for a producer that packs the frame in its own last pass: that pass writes
/// `buffer` in the converter's layout (the bytes its shader would write), and `packed` reads the frame once the
/// producer's submission completed. `convert` is the converter's own pass, for a frame no such producer made.
pub enum PackOut<'o> {
    Yuyv(&'o mut YuyvOut),
    Rgb8(&'o mut Rgb8Out),
}

impl<'o> PackOut<'o> {
    /// The frame size the converter packs.
    pub fn size(&self) -> (u32, u32) {
        match self {
            PackOut::Yuyv(c) => (c.w, c.h),
            PackOut::Rgb8(c) => (c.w, c.h),
        }
    }

    /// The host-readable buffer the frame is packed into.
    pub fn buffer(&self) -> &Buffer {
        match self {
            PackOut::Yuyv(c) => &c.out,
            PackOut::Rgb8(c) => &c.out,
        }
    }

    /// The frame a producer packed into `buffer`, after its submission completed. The converter ran no pass of its
    /// own: its `gpu_ms` is 0 until its next `convert`.
    pub fn packed(self) -> &'o [u8] {
        match self {
            PackOut::Yuyv(c) => {
                c.gpu_ms = 0.0;
                c.out.mapped()
            }
            PackOut::Rgb8(c) => {
                c.gpu_ms = 0.0;
                c.out.mapped()
            }
        }
    }

    /// Pack `img` with the converter's own pass (`YuyvOut::convert`, `Rgb8Out::convert`).
    pub fn convert(self, gpu: &Gpu, img: &Image) -> Result<&'o [u8]> {
        match self {
            PackOut::Yuyv(c) => c.convert(gpu, img),
            PackOut::Rgb8(c) => c.convert(gpu, img),
        }
    }
}

/// Rgba16f image -> NV12 (tight `w * h` Y bytes, then `w * h / 2` interleaved CbCr) in `fmt`'s matrix and range,
/// read back (`convert`) or copied into a shared D3D11 texture (`write`, win/vcam's ring).
pub struct Nv12Out {
    pipe: Pipeline,
    out: Buffer,
    fmt: Nv12Format,
    w: u32,
    h: u32,
    gpu_ms: f32,
}

impl Nv12Out {
    pub fn new(gpu: &Gpu, w: u32, h: u32, fmt: Nv12Format) -> Result<Nv12Out> {
        ensure!(w.is_multiple_of(4) && h.is_multiple_of(2), "NV12 needs w % 4 == 0 and an even height, got {w}x{h}");
        Ok(Nv12Out {
            pipe: gpu.pipeline(&spirv_words(shaders::RGBA_TO_NV12), &[Bind::StorageImage, Bind::StorageBuffer], 32)?,
            out: gpu.buffer(w as usize * h as usize * 3 / 2, Mem::Readback)?,
            fmt,
            w,
            h,
            gpu_ms: 0.0,
        })
    }

    fn pack<'a>(&'a self, cmd: &mut crate::Cmd<'a>, img: &'a Image) -> Result<()> {
        ensure!(img.format() == Fmt::Rgba16f, "Nv12Out needs an Rgba16f image");
        check_same_size(img, self.w, self.h)?;
        let (ys, yo, cs) = if self.fmt.full_range { (255.0, 0.0, 255.0) } else { (219.0, 16.0, 224.0) };
        let (kr, kb) = (self.fmt.kr, self.fmt.kb);
        let f = |v: f64| (v as f32).to_bits();
        let push = [self.w, self.h, f(ys), f(yo), f(cs), f(kr), f(kb), f(1.0 - kr - kb)];
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(img), Res::Buffer(&self.out)],
            push_u32(&push),
            [groups(self.w / 4, 16), groups(self.h / 2, 16), 1],
        );
        Ok(())
    }

    /// Convert `img`; the returned bytes are valid until the next call.
    pub fn convert(&mut self, gpu: &Gpu, img: &Image) -> Result<&[u8]> {
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        self.pack(&mut cmd, img)?;
        cmd.timestamp("nv12");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(self.out.mapped())
    }

    /// Convert `img` into `dst` and wait until the GPU is done, so the texture holds the frame when this returns
    /// (completion is our fence's, never the D3D11 side's). With a keyed texture the GPU holds its mutex (key 0)
    /// for the copy; a D3D11 holder past 1 s makes the queue's acquire fail, which may only show as a lost device or a
    /// submission that never finishes (the `Gpu` is then poisoned). `last()` then has the same bytes.
    pub fn write(&mut self, gpu: &Gpu, img: &Image, dst: &ExtNv12) -> Result<()> {
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        self.record_write(&mut cmd, img, dst)?;
        cmd.timestamp("nv12");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(())
    }

    /// `write`'s passes, recorded into `cmd` (the frame's own submission); the texture holds the frame once `cmd`
    /// completed. `gpu_ms` is not updated.
    // shortcut: packs into a buffer and copies it to the texture; writing the texture's planes directly saves the copy.
    pub fn record_write<'a>(&'a self, cmd: &mut crate::Cmd<'a>, img: &'a Image, dst: &ExtNv12) -> Result<()> {
        ensure!((dst.width(), dst.height()) == (self.w, self.h), "texture is {}x{}, converter {}x{}", dst.width(), dst.height(), self.w, self.h);
        self.pack(cmd, img)?;
        cmd.copy_buffer_to_nv12(&self.out, dst);
        Ok(())
    }

    /// The bytes the last `convert` or `write` packed.
    pub fn last(&mut self) -> &[u8] {
        self.out.mapped()
    }

    /// GPU time of the last `convert` or `write`.
    pub fn gpu_ms(&self) -> f32 {
        self.gpu_ms
    }
}

/// The camera's YCbCr: range and matrix as Media Foundation reports them (`MF_MT_VIDEO_NOMINAL_RANGE`,
/// `MF_MT_YUV_MATRIX`); bench assumes BT.601 studio range when they are not reported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nv12Format {
    pub full_range: bool,
    /// The matrix's Kr and Kb (BT.601: 0.299, 0.114; BT.709: 0.2126, 0.0722).
    pub kr: f64,
    pub kb: f64,
}

impl Nv12Format {
    pub const BT601_STUDIO: Nv12Format = Nv12Format { full_range: false, kr: 0.299, kb: 0.114 };
    pub const BT709_STUDIO: Nv12Format = Nv12Format { full_range: false, kr: 0.2126, kb: 0.0722 };
    pub const BT709_FULL: Nv12Format = Nv12Format { full_range: true, kr: 0.2126, kb: 0.0722 };

    /// The shader's constants, each rounded to f32 from the f64 numpy's float32 arithmetic rounds it from.
    fn push(&self, w: u32, h: u32) -> [u32; 10] {
        let (ys, cs) = if self.full_range { (1.0, 1.0) } else { (255.0 / 219.0, 255.0 / 224.0) };
        let f = |v: f64| (v as f32).to_bits();
        let (kr, kb) = (self.kr, self.kb);
        [w, h, self.full_range as u32, f(ys), f(cs), f(2.0 * (1.0 - kr)), f(2.0 * (1.0 - kb)), f(kr), f(kb), f(1.0 - kr - kb)]
    }
}

/// Raw NV12 camera frames (tight rows: `w * h` luma bytes, then `w * h / 2` interleaved UV) -> the Rgba16f working
/// image `Pipeline::process` takes, bit-exact with bench's conversion (win/benchwin.py `nv12_to_rgb`).
pub struct Nv12In {
    pipe: Pipeline,
    src: Buffer,
    /// The optional low-resolution correction (`set_delta`) and its size (0: none).
    delta: Buffer,
    dsize: [u32; 2],
    /// `set_gain`'s linear exposure gain (1: none).
    gain: f32,
    img: Image,
    fmt: Nv12Format,
    w: u32,
    h: u32,
}

impl Nv12In {
    pub fn new(gpu: &Gpu, w: u32, h: u32, fmt: Nv12Format) -> Result<Nv12In> {
        ensure!(w.is_multiple_of(4) && h.is_multiple_of(2), "NV12 needs w % 4 == 0 and an even height, got {w}x{h}");
        Ok(Nv12In {
            pipe: gpu.pipeline(&spirv_words(shaders::NV12_TO_RGBA), &[Bind::StorageBuffer, Bind::StorageImage, Bind::StorageBuffer], 52)?,
            src: gpu.buffer(w as usize * h as usize * 3 / 2, Mem::Upload)?,
            delta: gpu.buffer(16, Mem::Upload)?,
            dsize: [0, 0],
            gain: 1.0,
            img: gpu.image(w, h, Fmt::Rgba16f)?,
            fmt,
            w,
            h,
        })
    }

    /// Converts one frame; the image is valid until the next call. Submits and waits.
    pub fn convert(&mut self, gpu: &Gpu, nv12: &[u8]) -> Result<&Image> {
        self.load(nv12)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd);
        cmd.submit_wait()?;
        Ok(&self.img)
    }

    /// Copies one frame into the upload buffer, for `record`.
    // shortcut: a CPU copy; the capture's buffer could be imported instead.
    pub fn load(&mut self, nv12: &[u8]) -> Result<()> {
        ensure!(nv12.len() == self.src.mapped().len(), "NV12 frame of {} bytes, expected {}", nv12.len(), self.src.mapped().len());
        self.src.mapped_mut().copy_from_slice(nv12);
        Ok(())
    }

    /// An exposure gain in linear light, applied after the correction from the next `record` (1: none, the output
    /// unchanged): the engine's auto exposure eases it out after each camera exposure step.
    pub fn set_gain(&mut self, gain: f32) {
        self.gain = gain;
    }

    /// A correction added to the next conversions (until changed): planar RGB `[3][dh][dw]` floats in 8-bit code
    /// values, upsampled bilinearly to the frame; None: none. The denoiser's low-band change (clearvideo::denoise).
    pub fn set_delta(&mut self, gpu: &Gpu, delta: Option<(&[f32], u32, u32)>) -> Result<()> {
        let Some((d, dw, dh)) = delta else {
            self.dsize = [0, 0];
            return Ok(());
        };
        ensure!(dw > 0 && dh > 0 && d.len() == 3 * dw as usize * dh as usize, "correction of {} floats for {dw}x{dh}x3", d.len());
        let bytes = d.len() * 4;
        if self.delta.mapped().len() != bytes {
            self.delta = gpu.buffer(bytes, Mem::Upload)?;
        }
        for (o, v) in self.delta.mapped_mut().as_chunks_mut::<4>().0.iter_mut().zip(d) {
            *o = v.to_le_bytes();
        }
        self.dsize = [dw, dh];
        Ok(())
    }

    /// The conversion of the loaded frame into `image()`, recorded into `cmd` (the frame's own submission).
    pub fn record<'a>(&'a self, cmd: &mut crate::Cmd<'a>) {
        let p = self.fmt.push(self.w, self.h);
        let words: [u32; 13] =
            std::array::from_fn(|i| if i < 10 { p[i] } else if i < 12 { self.dsize[i - 10] } else { self.gain.to_bits() });
        cmd.dispatch(
            &self.pipe,
            &[Res::Buffer(&self.src), Res::Image(&self.img), Res::Buffer(&self.delta)],
            push_u32(&words),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
    }

    /// The working image `record` writes.
    pub fn image(&self) -> &Image {
        &self.img
    }
}

/// Upload float RGB (`w * h * 3`, row-major HWC, sRGB-encoded values, 1.0 = white) as an Rgba16f image with
/// alpha 1. For tests and golden inputs.
pub fn upload_rgb(gpu: &Gpu, rgb: &[f32], w: u32, h: u32) -> Result<Image> {
    let n = w as usize * h as usize;
    ensure!(rgb.len() == n * 3, "upload_rgb: {} floats for {w}x{h}x3", rgb.len());
    let img = gpu.image(w, h, Fmt::Rgba16f)?;
    let mut buf = gpu.buffer(n * 8, Mem::Upload)?;
    let one = f16::from_f32(1.0).to_bits();
    for (dst, src) in buf.mapped_mut().as_chunks_mut::<8>().0.iter_mut().zip(rgb.as_chunks::<3>().0) {
        for (d, v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(*src) {
            *d = f16::from_f32(v).to_bits().to_le_bytes();
        }
        dst[6..8].copy_from_slice(&one.to_le_bytes());
    }
    let mut cmd = gpu.begin()?;
    cmd.copy_buffer_to_image(&buf, &img);
    cmd.submit_wait()?;
    Ok(img)
}

/// Read an Rgba16f image back as float RGB (`w * h * 3`), the inverse of `upload_rgb`.
pub fn download_rgb(gpu: &Gpu, img: &Image) -> Result<Vec<f32>> {
    ensure!(img.format() == Fmt::Rgba16f, "download_rgb needs an Rgba16f image");
    let n = img.width() as usize * img.height() as usize;
    let mut buf = gpu.buffer(n * 8, Mem::Readback)?;
    let mut cmd = gpu.begin()?;
    cmd.copy_image_to_buffer(img, &buf);
    cmd.submit_wait()?;
    let mut out = Vec::with_capacity(n * 3);
    for px in buf.mapped().as_chunks::<8>().0 {
        for c in &px.as_chunks::<2>().0[..3] {
            out.push(f16::from_bits(u16::from_le_bytes(*c)).to_f32());
        }
    }
    Ok(out)
}
