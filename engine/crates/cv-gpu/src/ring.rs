//! A D3D11 NV12 texture shared by NT handle or name (one slot of win/vcam's ring), imported as a Vulkan image that
//! transfer copies write. win/vkprobe v2 cases A and D proved the path on the laptop's Arc iGPU.

use crate::gpu::{Dev, Gpu};
use anyhow::{Context, Result, ensure};
use ash::vk;
use std::sync::Arc;

pub(crate) const NV12: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
const HANDLE_TYPE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;

/// Where the shared texture comes from.
pub enum Shared<'n> {
    /// An NT handle (IDXGIResource1::CreateSharedHandle). Vulkan does not take ownership: the caller closes it.
    Handle(isize),
    /// The name it was shared under, NUL-terminated UTF-16 (win/vcam's `Global\deSpudder-<suffix>-tex<i>`).
    Name(&'n [u16]),
}

pub(crate) struct ExtInner {
    pub dev: Arc<Dev>,
    pub image: vk::Image,
    pub mem: vk::DeviceMemory,
    pub w: u32,
    pub h: u32,
}

impl Drop for ExtInner {
    fn drop(&mut self) {
        // SAFETY: the `Arc` keeps the device alive; submissions writing the image completed (they are waited for).
        unsafe {
            self.dev.device.destroy_image(self.image, None);
            self.dev.device.free_memory(self.mem, None);
        }
    }
}

/// An imported NV12 texture (w x h, 8-bit 4:2:0, Y plane then interleaved CbCr). Written only by
/// `Nv12Out::write`, which takes and returns its keyed mutex with key 0 (win/vcam's key) when the texture has one.
pub struct ExtNv12 {
    pub(crate) inner: Arc<ExtInner>,
    pub(crate) keyed: bool,
}

impl ExtNv12 {
    pub fn width(&self) -> u32 {
        self.inner.w
    }
    pub fn height(&self) -> u32 {
        self.inner.h
    }
}

impl Gpu {
    /// Import a shared D3D11 NV12 texture of `w` x `h` (made with D3D11_RESOURCE_MISC_SHARED_NTHANDLE). `keyed`: it
    /// also has a keyed mutex (D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX) that every writer holds with key 0. The `Gpu`
    /// must be the one on the texture's adapter (`Gpu::on_adapter`).
    pub fn import_nv12(&self, w: u32, h: u32, src: Shared, keyed: bool) -> Result<ExtNv12> {
        let dev = &self.dev;
        let ext = dev.win32_mem.as_ref().context("the device lacks VK_KHR_external_memory_win32")?;
        ensure!(!keyed || dev.keyed_mutex, "the device lacks VK_KHR_win32_keyed_mutex");
        ensure!(w.is_multiple_of(4) && h.is_multiple_of(2), "NV12 needs w % 4 == 0 and an even height, got {w}x{h}");
        if let Shared::Name(n) = src {
            ensure!(n.last() == Some(&0), "shared texture name must be NUL-terminated");
        }
        let usage = vk::ImageUsageFlags::TRANSFER_DST;
        let mut emi = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE_TYPE);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(NV12)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut emi);
        // SAFETY: valid device and create info; on failure the image is destroyed here, on success by `ExtInner`.
        unsafe {
            let image = dev.device.create_image(&info, None)?;
            let mem = (|| -> Result<vk::DeviceMemory> {
                let req = dev.device.get_image_memory_requirements(image);
                let mut bits = req.memory_type_bits;
                if let Shared::Handle(h) = src {
                    let mut hp = vk::MemoryWin32HandlePropertiesKHR::default();
                    ext.get_memory_win32_handle_properties(HANDLE_TYPE, h, &mut hp)
                        .context("vkGetMemoryWin32HandlePropertiesKHR")?;
                    bits &= hp.memory_type_bits;
                }
                ensure!(bits != 0, "no memory type fits the shared texture");
                // By name there is no handle to ask which type D3D11 used: try each fitting type, device-local first.
                let local = |t: &u32| {
                    dev.mem_props.memory_types[*t as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                };
                let mut types: Vec<u32> = (0..32).filter(|t| bits & (1 << t) != 0).collect();
                types.sort_by_key(|t| !local(t));
                let mut last = vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
                let mut mem = None;
                for t in types {
                    let mut imp = vk::ImportMemoryWin32HandleInfoKHR::default().handle_type(HANDLE_TYPE);
                    imp = match src {
                        Shared::Handle(h) => imp.handle(h),
                        Shared::Name(n) => imp.name(n.as_ptr()),
                    };
                    let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
                    let mai = vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(t)
                        .push_next(&mut imp)
                        .push_next(&mut ded);
                    match dev.device.allocate_memory(&mai, None) {
                        Ok(m) => {
                            mem = Some(m);
                            break;
                        }
                        Err(e) => last = e,
                    }
                }
                let mem = mem.ok_or(last).context("importing the shared texture")?;
                if let Err(e) = dev.device.bind_image_memory(image, mem, 0) {
                    dev.device.free_memory(mem, None);
                    return Err(e.into());
                }
                Ok(mem)
            })();
            match mem {
                Ok(mem) => Ok(ExtNv12 { inner: Arc::new(ExtInner { dev: dev.clone(), image, mem, w, h }), keyed }),
                Err(e) => {
                    dev.device.destroy_image(image, None);
                    Err(e)
                }
            }
        }
    }

    /// Whether `import_nv12` can work here: the device imports D3D11 textures (Windows drivers).
    pub fn imports_d3d11(&self) -> bool {
        self.dev.win32_mem.is_some()
    }
}
