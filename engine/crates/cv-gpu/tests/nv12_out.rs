//! The NV12 output pass: its bytes against the formula (any Vulkan device), and on Windows its write into a shared
//! D3D11 NV12 texture made like one slot of win/vcam's ring (NT handle + keyed mutex), imported by handle and by name.
//! Run with `--nocapture` for the numbers.

mod common;

use common::noise;
use cv_gpu::{Gpu, Nv12Format, Nv12Out, download_rgb, upload_rgb};

/// The formula in f64 on the image as the GPU holds it (fp16): Y per pixel, CbCr from the 2x2 mean.
fn reference(rgb: &[f32], w: usize, h: usize, f: Nv12Format) -> Vec<u8> {
    let (ys, yo, cs) = if f.full_range { (255.0, 0.0, 255.0) } else { (219.0, 16.0, 224.0) };
    let kg = 1.0 - f.kr - f.kb;
    let px = |x: usize, y: usize| -> [f64; 3] { std::array::from_fn(|c| (rgb[(y * w + x) * 3 + c] as f64).clamp(0.0, 1.0)) };
    let q = |v: f64| (v + 0.5).floor().clamp(0.0, 255.0) as u8;
    let mut out = vec![0u8; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            let [r, g, b] = px(x, y);
            out[y * w + x] = q(yo + ys * (f.kr * r + kg * g + f.kb * b));
        }
    }
    for y in 0..h / 2 {
        for x in 0..w / 2 {
            let mut m = [0.0; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = px(2 * x + dx, 2 * y + dy);
                (0..3).for_each(|c| m[c] += p[c] / 4.0);
            }
            let l = f.kr * m[0] + kg * m[1] + f.kb * m[2];
            out[w * h + y * w + 2 * x] = q(128.0 + cs * (m[2] - l) / (2.0 * (1.0 - f.kb)));
            out[w * h + y * w + 2 * x + 1] = q(128.0 + cs * (m[0] - l) / (2.0 * (1.0 - f.kr)));
        }
    }
    out
}

#[test]
fn nv12_output_matches_formula() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (64u32, 36u32);
    let full709 = Nv12Format { full_range: true, ..Nv12Format::BT709_STUDIO };
    for (seed, f) in [(1, Nv12Format::BT709_STUDIO), (2, Nv12Format::BT601_STUDIO), (3, full709)] {
        // noise() spans -0.15..1.15, so the clamp is exercised too.
        let img = upload_rgb(&gpu, &noise(w, h, seed), w, h).unwrap();
        let held = download_rgb(&gpu, &img).unwrap();
        let mut out = Nv12Out::new(&gpu, w, h, f).unwrap();
        let got = out.convert(&gpu, &img).unwrap().to_vec();
        let want = reference(&held, w as usize, h as usize, f);
        let worst = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("{f:?}: max {worst} DN, {off} of {} bytes differ", got.len());
        // f32 on the GPU vs f64 here: a value on a rounding edge may land 1 DN apart, never more.
        assert!(worst <= 1, "{f:?}: max diff {worst} DN");
        assert!(off * 100 < got.len(), "{f:?}: {off} bytes differ");
    }
}

#[cfg(windows)]
mod shared {
    use super::*;
    use cv_gpu::Shared;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::{Interface, PCWSTR};

    const W: u32 = 1920;
    const H: u32 = 1080;

    /// IDXGIKeyedMutex::AcquireSync; false on WAIT_TIMEOUT (which the generated wrapper reports as success).
    fn acquire(km: &IDXGIKeyedMutex, ms: u32) -> bool {
        let hr = unsafe { (Interface::vtable(km).AcquireSync)(km.as_raw(), 0, ms) };
        hr.ok().unwrap();
        hr.0 == 0 || hr.0 == 0x80
    }

    /// Imports the ring-like texture by NT handle and by name, writes three different frames into each through
    /// `Nv12Out::write`, and reads every one back on the D3D11 side under the keyed mutex: byte-identical to what
    /// the pass packed.
    #[test]
    fn nv12_output_writes_the_shared_texture() {
        unsafe {
            let (mut dev, mut ctx) = (None, None);
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                Default::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_1]),
                D3D11_SDK_VERSION,
                Some(&mut dev),
                None,
                Some(&mut ctx),
            )
            .unwrap();
            let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
            let desc = dev.cast::<IDXGIDevice>().unwrap().GetAdapter().unwrap().GetDesc().unwrap();
            let mut luid = [0u8; 8];
            luid[..4].copy_from_slice(&desc.AdapterLuid.LowPart.to_le_bytes());
            luid[4..].copy_from_slice(&desc.AdapterLuid.HighPart.to_le_bytes());
            let gpu = Gpu::on_adapter(luid).unwrap();
            println!("adapter {} (LUID {luid:02x?})", gpu.name());

            // As win/vcam/src/source.rs makes each ring slot.
            let mut td = D3D11_TEXTURE2D_DESC {
                Width: W,
                Height: H,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0) as u32,
            };
            let mut t = None;
            dev.CreateTexture2D(&td, None, Some(&mut t)).unwrap();
            let tex = t.unwrap();
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            td.MiscFlags = 0;
            let mut s = None;
            dev.CreateTexture2D(&td, None, Some(&mut s)).unwrap();
            let staging = s.unwrap();
            let km = tex.cast::<IDXGIKeyedMutex>().unwrap();
            let name: Vec<u16> = format!("deSpudder-nv12-test-{}", std::process::id()).encode_utf16().chain([0]).collect();
            let access = (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0;
            let handle: HANDLE =
                tex.cast::<IDXGIResource1>().unwrap().CreateSharedHandle(None, access, PCWSTR(name.as_ptr())).unwrap();

            let mut out = Nv12Out::new(&gpu, W, H, Nv12Format::BT709_STUDIO).unwrap();
            let sources = [("NT handle", Shared::Handle(handle.0 as isize)), ("name", Shared::Name(&name))];
            for (how, src) in sources {
                let ring = gpu.import_nv12(W, H, src, true).unwrap_or_else(|e| panic!("import by {how}: {e:#}"));
                for seed in 0..3 {
                    let img = upload_rgb(&gpu, &noise(W, H, 10 + seed), W, H).unwrap();
                    out.write(&gpu, &img, &ring).unwrap();
                    // The fence said done: D3D11 must get the mutex at once (0 ms: win/vcam's source waits only a
                    // few ms before it calls a slot busy) and see the whole frame.
                    let at_once = acquire(&km, 0);
                    println!("{how}, frame {seed}: mutex free when write() returned: {at_once}");
                    assert!(at_once || acquire(&km, 100), "{how}: D3D11 AcquireSync(0) timed out after the write");
                    ctx.CopyResource(&staging, &tex);
                    km.ReleaseSync(0).unwrap();
                    let mut m = D3D11_MAPPED_SUBRESOURCE::default();
                    ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut m)).unwrap();
                    let pitch = m.RowPitch as usize;
                    let base = m.pData as *const u8;
                    let want = out.last();
                    let mut off = 0usize;
                    for row in 0..(H * 3 / 2) as usize {
                        let got = std::slice::from_raw_parts(base.add(row * pitch), W as usize);
                        let w = &want[row * W as usize..(row + 1) * W as usize];
                        off += got.iter().zip(w).filter(|(a, b)| a != b).count();
                    }
                    ctx.Unmap(&staging, 0);
                    println!("{how}, frame {seed}: {off} bytes differ, pass {:.3} ms", out.gpu_ms());
                    assert_eq!(off, 0, "{how}, frame {seed}: the texture differs from the packed frame");
                }
            }
            CloseHandle(handle).unwrap();
        }
    }
}
