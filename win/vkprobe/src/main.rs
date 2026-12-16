//! Round 2 Stage 0 item 4 (plans/R2-PLAN.md): can Vulkan on this GPU use a D3D11 texture shared by NT handle?
//!
//!   vkprobe            NV12 1920x1080 first, then BGRA 1920x1080 (the fallback)
//!
//! Per format: D3D11 creates a shared texture (SHARED | SHARED_NTHANDLE) on the default hardware adapter and fills it
//! with pattern A; Vulkan, on the physical device whose LUID matches that adapter, imports it by NT handle
//! (VK_KHR_external_memory_win32, handle type D3D11_TEXTURE, dedicated allocation), reads it back (must equal A), writes
//! pattern B, and D3D11 reads that back (must equal B). Synchronisation is coarse (D3D11 event query, Vulkan fence and
//! queue-family release/acquire with VK_QUEUE_FAMILY_EXTERNAL): this checks that the memory is shared, not the cost.
//! Synthetic patterns only: no camera is opened. Exit 0 if NV12 works both ways, 2 if only BGRA does, 1 otherwise.
//!
//! v2 (win/vkprobe/src/win/v2.rs) then runs cases A-E on a texture created exactly like win/vcam's ring and prints
//! each as PASS, FAIL or NOT OFFERED. Only case A changes the exit code: 4 instead of 0 when A does not pass.

#[cfg_attr(not(windows), allow(dead_code))]
mod shaders;

#[cfg(not(windows))]
fn main() {
    eprintln!("vkprobe runs on Windows only");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    eprintln!("vkprobe built from {}", option_env!("GITHUB_SHA").unwrap_or("a local build"));
    let r = unsafe { win::run() };
    match r {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

/// Byte patterns: A for the D3D11 -> Vulkan direction, B for Vulkan -> D3D11. Plane 1 (NV12 UV) uses other strides.
/// 2 and 3: v2's compute writes (cases B and C). shaders/*.comp compute the same function.
fn pattern(which: u8, plane: u32, x: usize, y: usize) -> u8 {
    let (a, b) = COEF[which as usize];
    ((x * a + y * b + plane as usize * 61 + which as usize * 17) & 0xff) as u8
}
const COEF: [(usize, usize); 4] = [(1, 3), (7, 5), (3, 11), (5, 9)];

#[cfg(windows)]
mod win {
    mod v2;
    use super::pattern;
    use ash::vk;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    type Res<T> = Result<T, Box<dyn std::error::Error>>;
    const W: u32 = 1920;
    const H: u32 = 1080;

    struct Case {
        name: &'static str,
        dxgi: DXGI_FORMAT,
        vk: vk::Format,
        /// (aspect, width, height, bytes per texel) per plane
        planes: Vec<(vk::ImageAspectFlags, u32, u32, u32)>,
    }

    pub unsafe fn run() -> Res<i32> {
        unsafe {
            let mut dev = None;
            let mut ctx = None;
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
            )?;
            let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
            let desc = dev.cast::<IDXGIDevice>()?.GetAdapter()?.GetDesc()?;
            let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_string();
            let luid = [desc.AdapterLuid.LowPart.to_le_bytes(), desc.AdapterLuid.HighPart.to_le_bytes()].concat();
            println!("D3D11 adapter: {name} (LUID {:02x?})", luid);

            let vkx = Vk::new(&luid)?;
            let cases = [
                Case {
                    name: "NV12",
                    dxgi: DXGI_FORMAT_NV12,
                    vk: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                    planes: vec![(vk::ImageAspectFlags::PLANE_0, W, H, 1), (vk::ImageAspectFlags::PLANE_1, W / 2, H / 2, 2)],
                },
                Case {
                    name: "BGRA",
                    dxgi: DXGI_FORMAT_B8G8R8A8_UNORM,
                    vk: vk::Format::B8G8R8A8_UNORM,
                    planes: vec![(vk::ImageAspectFlags::COLOR, W, H, 4)],
                },
            ];
            let mut ok = [false; 2];
            for (k, c) in cases.iter().enumerate() {
                ok[k] = match case(&dev, &ctx, &vkx, c) {
                    Ok(v) => v,
                    Err(e) => {
                        println!("{}: FAIL ({e})", c.name);
                        false
                    }
                };
            }
            println!(
                "Stage 0 item 4: {}",
                match ok {
                    [true, _] => "PASS (NV12 imported, read and written by Vulkan)",
                    [false, true] => "NV12 FAILED, BGRA fallback PASS",
                    _ => "FAIL (neither NV12 nor BGRA)",
                }
            );
            let a = v2::run(&dev, &ctx, &vkx);
            Ok(if ok[0] { if a { 0 } else { 4 } } else if ok[1] { 2 } else { 1 })
        }
    }

    /// One format, both directions. Ok(true) only if both read-backs match exactly.
    unsafe fn case(dev: &ID3D11Device, ctx: &ID3D11DeviceContext, v: &Vk, c: &Case) -> Res<bool> {
        unsafe {
            let mut td = D3D11_TEXTURE2D_DESC {
                Width: W,
                Height: H,
                MipLevels: 1,
                ArraySize: 1,
                Format: c.dxgi,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
            };
            let mut shared = None;
            dev.CreateTexture2D(&td, None, Some(&mut shared)).map_err(|e| format!("D3D11 shared {} texture: {e}", c.name))?;
            let shared = shared.unwrap();
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0;
            td.CPUAccessFlags = (D3D11_CPU_ACCESS_READ.0 | D3D11_CPU_ACCESS_WRITE.0) as u32;
            td.MiscFlags = 0;
            let mut staging = None;
            dev.CreateTexture2D(&td, None, Some(&mut staging))?;
            let staging = staging.unwrap();

            // Pattern A into the shared texture.
            map_planes(ctx, &staging, c, D3D11_MAP_WRITE, |p, row, x, b| *b = pattern(0, p, x, row))?;
            ctx.CopyResource(&shared, &staging);
            d3d_finish(dev, ctx)?;

            let handle = shared.cast::<IDXGIResource1>()?.CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, None)?;
            let t = std::time::Instant::now();
            let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
            let img = v.import(c, handle, vk::ImageCreateFlags::empty(), usage)?;
            println!("{}: imported by NT handle in {:.2} ms ({})", c.name, t.elapsed().as_secs_f64() * 1e3, img.how);

            // Vulkan reads A.
            let got = v.read(c, &img)?;
            let mut off = 0usize;
            let mut bad_a = 0usize;
            for (p, (_, pw, ph, bpt)) in c.planes.iter().enumerate() {
                let rb = (*pw * *bpt) as usize;
                for row in 0..*ph as usize {
                    for x in 0..rb {
                        bad_a += (got[off + row * rb + x] != pattern(0, p as u32, x, row)) as usize;
                    }
                }
                off += rb * *ph as usize;
            }
            // Vulkan writes B; D3D11 reads it.
            v.write(c, &img)?;
            ctx.CopyResource(&staging, &shared);
            d3d_finish(dev, ctx)?;
            let mut bad_b = 0usize;
            map_planes(ctx, &staging, c, D3D11_MAP_READ, |p, row, x, b| bad_b += (*b != pattern(1, p, x, row)) as usize)?;
            v.free(img);
            let _ = windows::Win32::Foundation::CloseHandle(handle);
            let total = off;
            println!(
                "{}: D3D11 -> Vulkan {} of {total} bytes differ; Vulkan -> D3D11 {} of {total} bytes differ: {}",
                c.name,
                bad_a,
                bad_b,
                if bad_a == 0 && bad_b == 0 { "PASS" } else { "FAIL" }
            );
            Ok(bad_a == 0 && bad_b == 0)
        }
    }

    /// Map a staging texture and visit every byte of every plane: f(plane, row, byte in row, byte).
    unsafe fn map_planes(
        ctx: &ID3D11DeviceContext,
        tex: &ID3D11Texture2D,
        c: &Case,
        how: D3D11_MAP,
        mut f: impl FnMut(u32, usize, usize, &mut u8),
    ) -> Res<()> {
        unsafe {
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            ctx.Map(tex, 0, how, 0, Some(&mut m))?;
            let base = m.pData as *mut u8;
            let pitch = m.RowPitch as usize;
            let mut plane_off = 0usize;
            for (p, (_, pw, ph, bpt)) in c.planes.iter().enumerate() {
                for row in 0..*ph as usize {
                    let line = std::slice::from_raw_parts_mut(base.add(plane_off + row * pitch), (*pw * *bpt) as usize);
                    for (x, b) in line.iter_mut().enumerate() {
                        f(p as u32, row, x, b);
                    }
                }
                plane_off += pitch * H as usize; // NV12: the UV plane starts after Height rows of the Y plane
            }
            ctx.Unmap(tex, 0);
            Ok(())
        }
    }

    unsafe fn d3d_finish(dev: &ID3D11Device, ctx: &ID3D11DeviceContext) -> Res<()> {
        unsafe {
            let mut q = None;
            dev.CreateQuery(&D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 }, Some(&mut q))?;
            let q = q.unwrap();
            ctx.End(&q);
            ctx.Flush();
            let mut done = 0i32;
            let t = std::time::Instant::now();
            while ctx.GetData(&q, Some(&mut done as *mut i32 as *mut _), 4, 0).is_err() || done == 0 {
                if t.elapsed().as_secs() > 10 {
                    return Err("D3D11 did not finish in 10 s".into());
                }
                std::thread::yield_now();
            }
            Ok(())
        }
    }

    struct Img {
        image: vk::Image,
        mem: vk::DeviceMemory,
        how: String,
    }

    struct Vk {
        _entry: ash::Entry,
        instance: ash::Instance,
        pd: vk::PhysicalDevice,
        dev: ash::Device,
        ext: ash::khr::external_memory_win32::Device,
        queue: vk::Queue,
        qf: u32,
        pool: vk::CommandPool,
        /// VK_KHR_win32_keyed_mutex offered and enabled
        km: bool,
    }

    impl Vk {
        unsafe fn new(luid: &[u8]) -> Res<Vk> {
            unsafe {
                let entry = ash::Entry::load().map_err(|e| format!("vulkan-1.dll: {e}"))?;
                let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
                let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
                let mut found = None;
                for pd in instance.enumerate_physical_devices()? {
                    let mut id = vk::PhysicalDeviceIDProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                    instance.get_physical_device_properties2(pd, &mut p2);
                    let p = p2.properties;
                    let name = std::ffi::CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().to_string();
                    let same = id.device_luid_valid == vk::TRUE && id.device_luid[..] == luid[..];
                    println!(
                        "Vulkan device: {name}, API {}.{}.{}, driver {:#x}{}",
                        vk::api_version_major(p.api_version),
                        vk::api_version_minor(p.api_version),
                        vk::api_version_patch(p.api_version),
                        p.driver_version,
                        if same { " (same adapter as D3D11)" } else { "" }
                    );
                    if same && found.is_none() {
                        found = Some(pd);
                    }
                }
                let pd = found.ok_or("no Vulkan device has the D3D11 adapter's LUID")?;
                let exts: Vec<String> = instance
                    .enumerate_device_extension_properties(pd)?
                    .iter()
                    .map(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()).to_string_lossy().to_string())
                    .collect();
                for e in ["VK_KHR_external_memory_win32", "VK_KHR_win32_keyed_mutex", "VK_KHR_external_semaphore_win32"] {
                    println!("  {e}: {}", if exts.iter().any(|x| x == e) { "yes" } else { "no" });
                }
                if !exts.iter().any(|x| x == "VK_KHR_external_memory_win32") {
                    return Err("VK_KHR_external_memory_win32 not offered".into());
                }
                let qf = instance
                    .get_physical_device_queue_family_properties(pd)
                    .iter()
                    .position(|q| q.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER))
                    .ok_or("no queue family")? as u32;
                let mut ycbcr = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ycbcr);
                instance.get_physical_device_features2(pd, &mut f2);
                let ext_formats = f2.features.shader_storage_image_extended_formats == vk::TRUE; // r8/rg8 storage images (v2)
                println!("  shaderStorageImageExtendedFormats: {ext_formats}");
                println!("  samplerYcbcrConversion: {}", ycbcr.sampler_ycbcr_conversion == vk::TRUE);
                let mut ycbcr_on = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(ycbcr.sampler_ycbcr_conversion == vk::TRUE);
                let prio = [1.0f32];
                let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
                let km = exts.iter().any(|x| x == "VK_KHR_win32_keyed_mutex");
                let mut ext_names = vec![ash::khr::external_memory_win32::NAME.as_ptr()];
                if km {
                    ext_names.push(ash::khr::win32_keyed_mutex::NAME.as_ptr());
                }
                let feats = vk::PhysicalDeviceFeatures::default().shader_storage_image_extended_formats(ext_formats);
                let dci = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&qci)
                    .enabled_extension_names(&ext_names)
                    .enabled_features(&feats)
                    .push_next(&mut ycbcr_on);
                let dev = instance.create_device(pd, &dci, None)?;
                let queue = dev.get_device_queue(qf, 0);
                let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?;
                let ext = ash::khr::external_memory_win32::Device::new(&instance, &dev);
                Ok(Vk { _entry: entry, instance, pd, dev, ext, queue, qf, pool, km })
            }
        }

        /// vkGetPhysicalDeviceImageFormatProperties2 for an image imported from a D3D11 texture: its external memory features.
        unsafe fn query(&self, f: vk::Format, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> ash::prelude::VkResult<vk::ExternalMemoryFeatureFlags> {
            unsafe {
                let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE);
                let fi = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(f)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .flags(flags)
                    .push_next(&mut ext_info);
                let mut ext_props = vk::ExternalImageFormatProperties::default();
                let mut fp = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
                self.instance.get_physical_device_image_format_properties2(self.pd, &fi, &mut fp)?;
                Ok(ext_props.external_memory_properties.external_memory_features)
            }
        }

        unsafe fn import(&self, c: &Case, handle: HANDLE, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> Res<Img> {
            unsafe {
                let ht = vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;
                // Can this format be imported from a D3D11 texture at all?
                let feats = self.query(c.vk, flags, usage).map_err(|e| format!("{:?} with D3D11_TEXTURE handles not supported ({e})", c.vk))?;
                if !feats.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
                    return Err(format!("{:?}: D3D11_TEXTURE import not offered (features {feats:?})", c.vk).into());
                }
                let mut emi = vk::ExternalMemoryImageCreateInfo::default().handle_types(ht);
                let ici = vk::ImageCreateInfo::default()
                    .flags(flags)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(c.vk)
                    .extent(vk::Extent3D { width: W, height: H, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut emi);
                let image = self.dev.create_image(&ici, None)?;
                let mut hp = vk::MemoryWin32HandlePropertiesKHR::default();
                self.ext.get_memory_win32_handle_properties(ht, handle.0 as vk::HANDLE, &mut hp)?;
                let req = self.dev.get_image_memory_requirements(image);
                let bits = hp.memory_type_bits & req.memory_type_bits;
                if bits == 0 {
                    return Err(format!("no memory type fits (handle {:#x}, image {:#x})", hp.memory_type_bits, req.memory_type_bits).into());
                }
                let mut imp = vk::ImportMemoryWin32HandleInfoKHR::default().handle_type(ht).handle(handle.0 as vk::HANDLE);
                let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let mai = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(bits.trailing_zeros())
                    .push_next(&mut imp)
                    .push_next(&mut ded);
                let mem = self.dev.allocate_memory(&mai, None)?;
                self.dev.bind_image_memory(image, mem, 0)?;
                Ok(Img { image, mem, how: format!("features {feats:?}, {} bytes, memory type {}", req.size, bits.trailing_zeros()) })
            }
        }

        /// One-shot command buffer: record, submit, wait.
        unsafe fn submit(&self, rec: impl FnOnce(vk::CommandBuffer)) -> Res<()> {
            unsafe {
                let cb = self.dev.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )?[0];
                self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                rec(cb);
                self.dev.end_command_buffer(cb)?;
                let fence = self.dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let cbs = [cb];
                self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)?;
                self.dev.wait_for_fences(&[fence], true, 10_000_000_000)?;
                self.dev.destroy_fence(fence, None);
                self.dev.free_command_buffers(self.pool, &cbs);
                Ok(())
            }
        }

        unsafe fn barrier(&self, cb: vk::CommandBuffer, img: &Img, c: &Case, from: (vk::ImageLayout, u32), to: (vk::ImageLayout, u32)) {
            unsafe {
                let aspect = c.planes.iter().fold(vk::ImageAspectFlags::empty(), |a, p| a | p.0);
                let b = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .old_layout(from.0)
                    .new_layout(to.0)
                    .src_queue_family_index(from.1)
                    .dst_queue_family_index(to.1)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
                self.dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[b],
                );
            }
        }

        fn regions(c: &Case) -> Vec<vk::BufferImageCopy> {
            let mut off = 0u64;
            c.planes
                .iter()
                .map(|(aspect, pw, ph, bpt)| {
                    let r = vk::BufferImageCopy::default()
                        .buffer_offset(off)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: *aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: *pw, height: *ph, depth: 1 });
                    off += (*pw * *ph * *bpt) as u64;
                    r
                })
                .collect()
        }

        /// A host-visible, coherent buffer of `size` bytes, and its mapping.
        unsafe fn host_buffer(&self, size: u64) -> Res<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
            unsafe { self.host_buffer_for(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST) }
        }

        unsafe fn host_buffer_for(&self, size: u64, usage: vk::BufferUsageFlags) -> Res<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
            unsafe {
                let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
                let req = self.dev.get_buffer_memory_requirements(buf);
                let mp = self.instance.get_physical_device_memory_properties(self.pd);
                let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let ti = (0..mp.memory_type_count)
                    .find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want))
                    .ok_or("no host-visible memory")?;
                let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None)?;
                self.dev.bind_buffer_memory(buf, mem, 0)?;
                let p = self.dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty())? as *mut u8;
                Ok((buf, mem, p))
            }
        }

        fn size(c: &Case) -> u64 {
            c.planes.iter().map(|(_, w, h, b)| (*w * *h * *b) as u64).sum()
        }

        /// Acquire from the external owner (D3D11) and copy every plane into a buffer.
        unsafe fn read(&self, c: &Case, img: &Img) -> Res<Vec<u8>> {
            unsafe {
                let size = Self::size(c);
                let (buf, mem, p) = self.host_buffer(size)?;
                let ext = vk::QUEUE_FAMILY_EXTERNAL;
                self.submit(|cb| {
                    // GENERAL, not UNDEFINED: UNDEFINED lets the driver discard what D3D11 wrote.
                    self.barrier(cb, img, c, (vk::ImageLayout::GENERAL, ext), (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.qf));
                    self.dev.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &Self::regions(c));
                    self.barrier(cb, img, c, (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.qf), (vk::ImageLayout::GENERAL, ext));
                })?;
                let out = std::slice::from_raw_parts(p, size as usize).to_vec();
                self.dev.unmap_memory(mem);
                self.dev.destroy_buffer(buf, None);
                self.dev.free_memory(mem, None);
                Ok(out)
            }
        }

        /// Write pattern B into every plane and hand the image back to the external owner.
        unsafe fn write(&self, c: &Case, img: &Img) -> Res<()> {
            unsafe {
                let size = Self::size(c);
                let (buf, mem, p) = self.host_buffer(size)?;
                let mut off = 0usize;
                for (k, (_, pw, ph, bpt)) in c.planes.iter().enumerate() {
                    let rb = (*pw * *bpt) as usize;
                    for row in 0..*ph as usize {
                        for x in 0..rb {
                            *p.add(off + row * rb + x) = pattern(1, k as u32, x, row);
                        }
                    }
                    off += rb * *ph as usize;
                }
                let ext = vk::QUEUE_FAMILY_EXTERNAL;
                self.submit(|cb| {
                    self.barrier(cb, img, c, (vk::ImageLayout::GENERAL, ext), (vk::ImageLayout::TRANSFER_DST_OPTIMAL, self.qf));
                    self.dev.cmd_copy_buffer_to_image(cb, buf, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &Self::regions(c));
                    self.barrier(cb, img, c, (vk::ImageLayout::TRANSFER_DST_OPTIMAL, self.qf), (vk::ImageLayout::GENERAL, ext));
                })?;
                self.dev.unmap_memory(mem);
                self.dev.destroy_buffer(buf, None);
                self.dev.free_memory(mem, None);
                Ok(())
            }
        }

        unsafe fn free(&self, img: Img) {
            unsafe {
                self.dev.destroy_image(img.image, None);
                self.dev.free_memory(img.mem, None);
            }
        }
    }

    impl Drop for Vk {
        fn drop(&mut self) {
            unsafe {
                let _ = self.dev.device_wait_idle();
                self.dev.destroy_command_pool(self.pool, None);
                self.dev.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn patterns_differ() {
        // Every pair must differ almost everywhere, or a no-op write (or a previous case's leftovers) would pass.
        for a in 0..4u8 {
            for b in 0..a {
                for (plane, y) in [(0, 3), (1, 3), (0, 1079), (1, 539)] {
                    let same = (0..1920).filter(|&x| super::pattern(a, plane, x, y) == super::pattern(b, plane, x, y)).count();
                    assert!(same < 40, "patterns {a} and {b}, plane {plane}, row {y}: {same} of 1920 bytes equal");
                }
            }
        }
    }

    #[test]
    fn shaders_are_spirv() {
        for s in [super::shaders::WRITE, super::shaders::CHECK] {
            assert_eq!(s[0], 0x0723_0203);
            assert!(s.len() > 100);
        }
    }
}
