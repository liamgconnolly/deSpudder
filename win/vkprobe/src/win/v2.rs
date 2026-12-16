//! vkprobe v2 (efficiency spec WP0): what the engine's output path needs from a D3D11 NV12 texture made exactly like
//! one slot of win/vcam's ring (source.rs: NV12 1920x1080, DEFAULT usage, bind SHADER_RESOURCE, misc
//! SHARED_NTHANDLE | SHARED_KEYEDMUTEX; D3D11 holds the keyed mutex with key 0 around every access, as vcam does).
//! Every case prints PASS, FAIL or NOT OFFERED (with the Vulkan result code) and never stops the others:
//!   A  import, transfer copy into it (the fallback path of record), fence wait; D3D11 reads it
//!   B  per-plane STORAGE views (PLANE_0 R8, PLANE_1 RG8) of the imported image; a compute shader writes both planes
//!   C  the same compute write into Vulkan-owned R8 + RG8 images, then a copy into the NV12 planes
//!   E  per-plane SAMPLED views; a compute shader reads both planes and counts bytes that differ from the pattern
//!   D  transfer copy with VkWin32KeyedMutexAcquireReleaseInfoKHR on the submit (acquire key 0, release key 1); the
//!      CPU does not wait on the fence: D3D11 AcquireSync(1), then reads. Runs last: a stuck mutex would block the rest.
//! A, B, C and E wait on a Vulkan fence and do not use the keyed mutex on the Vulkan side.
//! Times are wall times of one single-shot probe run (import; submit to fence), not benchmarks.

use super::*;
use std::time::Instant;

const KEY: u64 = 0; // win/vcam's key
const NV12: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
const FRAME: usize = (W * H * 3 / 2) as usize;
const PLANES: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(vk::ImageAspectFlags::PLANE_0.as_raw() | vk::ImageAspectFlags::PLANE_1.as_raw());
const EXT: u32 = vk::QUEUE_FAMILY_EXTERNAL;
const NONE: u32 = vk::QUEUE_FAMILY_IGNORED;

enum Out {
    Pass(String),
    Fail(String),
    NotOffered(String),
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Keeps the Vulkan result's code name (ERROR_...), which ash's Display replaces by a description.
fn code<T>(what: &str, r: ash::prelude::VkResult<T>) -> Res<T> {
    r.map_err(|e| format!("{what}: {e:?}").into())
}

fn nv12() -> Case {
    Case {
        name: "NV12",
        dxgi: DXGI_FORMAT_NV12,
        vk: NV12,
        planes: vec![(vk::ImageAspectFlags::PLANE_0, W, H, 1), (vk::ImageAspectFlags::PLANE_1, W / 2, H / 2, 2)],
    }
}

fn verdict(bad: usize, s: String) -> Out {
    if bad == 0 { Out::Pass(s) } else { Out::Fail(format!("{bad} of {FRAME} bytes differ; {s}")) }
}

pub unsafe fn run(dev: &ID3D11Device, ctx: &ID3D11DeviceContext, v: &Vk) -> bool {
    unsafe {
        println!("vkprobe v2: one texture like win/vcam's ring (NV12 {W}x{H}, bind SHADER_RESOURCE, misc SHARED_NTHANDLE | SHARED_KEYEDMUTEX)");
        println!("  adapter LUID match: yes (the Vulkan device above was picked by the D3D11 adapter's LUID)");
        println!("  VK_KHR_win32_keyed_mutex enabled: {}", v.km);
        for (n, f) in [("NV12", NV12), ("R8", vk::Format::R8_UNORM), ("RG8", vk::Format::R8G8_UNORM)] {
            println!("  {n} optimal-tiling format features: {:?}", v.instance.get_physical_device_format_properties(v.pd, f).optimal_tiling_features);
        }
        let ring = match Ring::new(dev) {
            Ok(r) => r,
            Err(e) => {
                println!("v2: ring texture not created ({e}): A-E FAIL");
                return false;
            }
        };
        let pipes = Pipes::new(v).map_err(|e| e.to_string());
        let a = report("A ring import + transfer copy", case_a(v, dev, ctx, &ring));
        report("B compute write through STORAGE plane views", case_b(v, dev, ctx, &ring, &pipes));
        report("C compute write to R8 + RG8, copy into the planes", case_c(v, dev, ctx, &ring, &pipes));
        report("E compute read through SAMPLED plane views", case_e(v, dev, ctx, &ring, &pipes));
        report("D keyed mutex on the submit, no CPU fence wait", case_d(v, ctx, &ring, dev));
        if let Ok(p) = pipes {
            p.free(v);
        }
        a
    }
}

fn report(name: &str, r: Res<Out>) -> bool {
    match r {
        Ok(Out::Pass(s)) => {
            println!("{name}: PASS ({s})");
            return true;
        }
        Ok(Out::Fail(s)) => println!("{name}: FAIL ({s})"),
        Ok(Out::NotOffered(s)) => println!("{name}: NOT OFFERED ({s})"),
        Err(e) => println!("{name}: FAIL ({e})"),
    }
    false
}

/// The format query for exactly this import, printed; Err(NotOffered) if the driver will not import it.
unsafe fn offered(v: &Vk, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> Result<String, Out> {
    unsafe {
        let q = format!("vkGetPhysicalDeviceImageFormatProperties2(NV12, D3D11_TEXTURE, flags {flags:?}, usage {usage:?})");
        match v.query(NV12, flags, usage) {
            Ok(f) if f.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) => Ok(format!("{q}: SUCCESS, external memory features {f:?}")),
            Ok(f) => Err(Out::NotOffered(format!("{q}: SUCCESS but not IMPORTABLE (features {f:?})"))),
            Err(e) => Err(Out::NotOffered(format!("{q}: {e:?}"))),
        }
    }
}

/// Err(NotOffered) unless R8 and RG8 (optimal tiling) have `need`.
unsafe fn plane_formats(v: &Vk, need: vk::FormatFeatureFlags) -> Result<(), Out> {
    unsafe {
        for f in [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM] {
            let have = v.instance.get_physical_device_format_properties(v.pd, f).optimal_tiling_features;
            if !have.contains(need) {
                return Err(Out::NotOffered(format!("{f:?} lacks {need:?} (has {have:?})")));
            }
        }
        Ok(())
    }
}

unsafe fn import(v: &Vk, ring: &Ring, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> Res<(Img, f64)> {
    unsafe {
        let t = Instant::now();
        let img = v.import(&nv12(), ring.handle, flags, usage).map_err(|e| format!("import: {e} ({e:?})"))?;
        Ok((img, ms(t)))
    }
}

/// D3D11 side: the ring-identical texture, a CPU staging copy, its keyed mutex and NT handle.
struct Ring {
    tex: ID3D11Texture2D,
    staging: ID3D11Texture2D,
    km: IDXGIKeyedMutex,
    handle: HANDLE,
}

impl Ring {
    unsafe fn new(dev: &ID3D11Device) -> Res<Ring> {
        unsafe {
            // Same description as win/vcam/src/source.rs (Transport::create).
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
            dev.CreateTexture2D(&td, None, Some(&mut t))?;
            let tex = t.unwrap();
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0;
            td.CPUAccessFlags = (D3D11_CPU_ACCESS_READ.0 | D3D11_CPU_ACCESS_WRITE.0) as u32;
            td.MiscFlags = 0;
            let mut s = None;
            dev.CreateTexture2D(&td, None, Some(&mut s))?;
            let km = tex.cast::<IDXGIKeyedMutex>()?;
            let handle = tex.cast::<IDXGIResource1>()?.CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, None)?;
            Ok(Ring { tex, staging: s.unwrap(), km, handle })
        }
    }

    /// D3D11 writes pattern `which` under the keyed mutex (key 0) and waits until it is done.
    unsafe fn put(&self, dev: &ID3D11Device, ctx: &ID3D11DeviceContext, which: u8) -> Res<()> {
        unsafe {
            map_planes(ctx, &self.staging, &nv12(), D3D11_MAP_WRITE, |p, row, x, b| *b = pattern(which, p, x, row))?;
            if !acquire(&self.km, KEY, 1000)? {
                return Err("D3D11 AcquireSync(0) timed out (1 s) before writing".into());
            }
            ctx.CopyResource(&self.tex, &self.staging);
            let r = d3d_finish(dev, ctx);
            self.km.ReleaseSync(KEY)?;
            r
        }
    }

    /// D3D11 acquires key 0, reads the texture: bytes that differ from pattern `which`.
    unsafe fn bad(&self, ctx: &ID3D11DeviceContext, which: u8) -> Res<usize> {
        unsafe {
            if !acquire(&self.km, KEY, 1000)? {
                return Err("D3D11 AcquireSync(0) timed out (1 s) before reading".into());
            }
            self.read_held(ctx, which)
        }
    }

    /// With the keyed mutex held: copy out, release it to key 0, count bytes that differ from pattern `which`.
    unsafe fn read_held(&self, ctx: &ID3D11DeviceContext, which: u8) -> Res<usize> {
        unsafe {
            ctx.CopyResource(&self.staging, &self.tex);
            self.km.ReleaseSync(KEY)?;
            let mut bad = 0usize;
            map_planes(ctx, &self.staging, &nv12(), D3D11_MAP_READ, |p, row, x, b| bad += (*b != pattern(which, p, x, row)) as usize)?;
            Ok(bad)
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.handle) };
    }
}

/// IDXGIKeyedMutex::AcquireSync as win/vcam's keyed_acquire: Ok(false) on WAIT_TIMEOUT, which the wrapper calls success.
unsafe fn acquire(km: &IDXGIKeyedMutex, key: u64, ms: u32) -> windows::core::Result<bool> {
    let hr = unsafe { (Interface::vtable(km).AcquireSync)(km.as_raw(), key, ms) };
    hr.ok()?;
    Ok(hr.0 == 0 || hr.0 == 0x80)
}

fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

/// Layout change (and queue family transfer when the families differ) on `aspect` of `image`.
unsafe fn bar(v: &Vk, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, from: (vk::ImageLayout, u32), to: (vk::ImageLayout, u32)) {
    unsafe {
        let b = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(from.0)
            .new_layout(to.0)
            .src_queue_family_index(from.1)
            .dst_queue_family_index(to.1)
            .image(image)
            .subresource_range(range(aspect));
        v.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

unsafe fn record(v: &Vk, rec: impl FnOnce(vk::CommandBuffer)) -> Res<vk::CommandBuffer> {
    unsafe {
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(v.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cb = code("vkAllocateCommandBuffers", v.dev.allocate_command_buffers(&ai))?[0];
        code("vkBeginCommandBuffer", v.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)))?;
        rec(cb);
        code("vkEndCommandBuffer", v.dev.end_command_buffer(cb))?;
        Ok(cb)
    }
}

/// Record, submit, wait on a fence: the submit-to-fence wall time in ms.
unsafe fn go(v: &Vk, rec: impl FnOnce(vk::CommandBuffer)) -> Res<f64> {
    unsafe {
        let cbs = [record(v, rec)?];
        let fence = code("vkCreateFence", v.dev.create_fence(&vk::FenceCreateInfo::default(), None))?;
        let t = Instant::now();
        code("vkQueueSubmit", v.dev.queue_submit(v.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence))?;
        code("vkWaitForFences (10 s)", v.dev.wait_for_fences(&[fence], true, 10_000_000_000))?;
        let dt = ms(t);
        v.dev.destroy_fence(fence, None);
        v.dev.free_command_buffers(v.pool, &cbs);
        Ok(dt)
    }
}

/// [Y as R8 on PLANE_0, UV as RG8 on PLANE_1] views of an imported NV12 image (needs MUTABLE_FORMAT).
unsafe fn plane_views(v: &Vk, image: vk::Image) -> Res<[vk::ImageView; 2]> {
    unsafe {
        let mk = |f, aspect| {
            let ci = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(f).subresource_range(range(aspect));
            code(&format!("vkCreateImageView({f:?}, {aspect:?})"), v.dev.create_image_view(&ci, None))
        };
        Ok([mk(vk::Format::R8_UNORM, vk::ImageAspectFlags::PLANE_0)?, mk(vk::Format::R8G8_UNORM, vk::ImageAspectFlags::PLANE_1)?])
    }
}

/// A host buffer holding NV12 pattern `which`, planes packed (Vk::regions' layout).
unsafe fn pattern_buffer(v: &Vk, which: u8) -> Res<(vk::Buffer, vk::DeviceMemory)> {
    unsafe {
        let (buf, mem, p) = v.host_buffer(FRAME as u64)?;
        let mut off = 0usize;
        for (k, (_, pw, ph, bpt)) in nv12().planes.iter().enumerate() {
            let rb = (*pw * *bpt) as usize;
            for row in 0..*ph as usize {
                for x in 0..rb {
                    *p.add(off + row * rb + x) = pattern(which, k as u32, x, row);
                }
            }
            off += rb * *ph as usize;
        }
        v.dev.unmap_memory(mem);
        Ok((buf, mem))
    }
}

unsafe fn free_buffer(v: &Vk, (buf, mem): (vk::Buffer, vk::DeviceMemory)) {
    unsafe {
        v.dev.destroy_buffer(buf, None);
        v.dev.free_memory(mem, None);
    }
}

struct Pipe {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
}

struct Pipes {
    write: Pipe,
    check: Pipe,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
}

impl Pipes {
    unsafe fn new(v: &Vk) -> Res<Pipes> {
        unsafe {
            use vk::DescriptorType as T;
            let sizes = [
                vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: T::COMBINED_IMAGE_SAMPLER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: T::STORAGE_BUFFER, descriptor_count: 1 },
            ];
            let pool = code("vkCreateDescriptorPool", v.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(3).pool_sizes(&sizes), None))?;
            let sampler = code("vkCreateSampler", v.dev.create_sampler(&vk::SamplerCreateInfo::default(), None))?;
            Ok(Pipes {
                write: pipe(v, crate::shaders::WRITE, &[T::STORAGE_IMAGE, T::STORAGE_IMAGE])?,
                check: pipe(v, crate::shaders::CHECK, &[T::COMBINED_IMAGE_SAMPLER, T::COMBINED_IMAGE_SAMPLER, T::STORAGE_BUFFER])?,
                pool,
                sampler,
            })
        }
    }

    unsafe fn set(&self, v: &Vk, p: &Pipe) -> Res<vk::DescriptorSet> {
        unsafe {
            let l = [p.dsl];
            Ok(code("vkAllocateDescriptorSets", v.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&l)))?[0])
        }
    }

    /// A descriptor set for write.comp: the Y and UV storage views.
    unsafe fn write_set(&self, v: &Vk, views: [vk::ImageView; 2]) -> Res<vk::DescriptorSet> {
        unsafe {
            let set = self.set(v, &self.write)?;
            let info = views.map(|iv| [vk::DescriptorImageInfo::default().image_view(iv).image_layout(vk::ImageLayout::GENERAL)]);
            let w: Vec<_> = (0..2)
                .map(|i| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info[i]))
                .collect();
            v.dev.update_descriptor_sets(&w, &[]);
            Ok(set)
        }
    }

    unsafe fn free(&self, v: &Vk) {
        unsafe {
            for p in [&self.write, &self.check] {
                v.dev.destroy_pipeline(p.pipe, None);
                v.dev.destroy_pipeline_layout(p.layout, None);
                v.dev.destroy_descriptor_set_layout(p.dsl, None);
            }
            v.dev.destroy_descriptor_pool(self.pool, None);
            v.dev.destroy_sampler(self.sampler, None);
        }
    }
}

unsafe fn pipe(v: &Vk, words: &[u32], types: &[vk::DescriptorType]) -> Res<Pipe> {
    unsafe {
        let b: Vec<_> = types
            .iter()
            .enumerate()
            .map(|(i, t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*t).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let dsl = code("vkCreateDescriptorSetLayout", v.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None))?;
        let dsls = [dsl];
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(12)];
        let layout = code("vkCreatePipelineLayout", v.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pc), None))?;
        let m = code("vkCreateShaderModule", v.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
        let r = v.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
        v.dev.destroy_shader_module(m, None);
        let pipe = r.map_err(|(_, e)| format!("vkCreateComputePipelines: {e:?}"))?[0];
        Ok(Pipe { dsl, layout, pipe })
    }
}

/// Bind `p` with `set`, push pattern `which`'s coefficients (shaders' a, b, c), dispatch.
unsafe fn dispatch(v: &Vk, cb: vk::CommandBuffer, p: &Pipe, set: vk::DescriptorSet, which: u8, groups: (u32, u32)) {
    unsafe {
        let (a, b) = crate::COEF[which as usize];
        let pc: Vec<u8> = [a as u32, b as u32, which as u32 * 17].iter().flat_map(|x| x.to_ne_bytes()).collect();
        v.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
        v.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[set], &[]);
        v.dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        v.dev.cmd_dispatch(cb, groups.0, groups.1, 1);
    }
}

unsafe fn case_a(v: &Vk, dev: &ID3D11Device, ctx: &ID3D11DeviceContext, ring: &Ring) -> Res<Out> {
    unsafe {
        let (flags, usage) = (vk::ImageCreateFlags::empty(), vk::ImageUsageFlags::TRANSFER_DST);
        let q = match offered(v, flags, usage) {
            Ok(q) => q,
            Err(o) => return Ok(o),
        };
        let (img, t_imp) = import(v, ring, flags, usage)?;
        let src = pattern_buffer(v, 1)?;
        ring.put(dev, ctx, 0)?;
        let frame = go(v, |cb| {
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, EXT), (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf));
            v.dev.cmd_copy_buffer_to_image(cb, src.0, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &Vk::regions(&nv12()));
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf), (vk::ImageLayout::GENERAL, EXT));
        })?;
        let bad = ring.bad(ctx, 1)?;
        free_buffer(v, src);
        v.free(img);
        Ok(verdict(bad, format!("{q}; import {t_imp:.2} ms, one frame (submit to fence) {frame:.2} ms, single-shot")))
    }
}

unsafe fn case_b(v: &Vk, dev: &ID3D11Device, ctx: &ID3D11DeviceContext, ring: &Ring, pipes: &Result<Pipes, String>) -> Res<Out> {
    unsafe {
        let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        let usage = vk::ImageUsageFlags::STORAGE;
        let q = match offered(v, flags, usage).and_then(|q| plane_formats(v, vk::FormatFeatureFlags::STORAGE_IMAGE).map(|_| q)) {
            Ok(q) => q,
            Err(o) => return Ok(o),
        };
        let p = pipes.as_ref().map_err(|e| e.clone())?;
        let (img, t_imp) = import(v, ring, flags, usage)?;
        let views = plane_views(v, img.image)?;
        let set = p.write_set(v, views)?;
        ring.put(dev, ctx, 0)?;
        let frame = go(v, |cb| {
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, EXT), (vk::ImageLayout::GENERAL, v.qf));
            dispatch(v, cb, &p.write, set, 2, (W / 8, H / 8));
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, v.qf), (vk::ImageLayout::GENERAL, EXT));
        })?;
        let bad = ring.bad(ctx, 2)?;
        for iv in views {
            v.dev.destroy_image_view(iv, None);
        }
        v.free(img);
        Ok(verdict(bad, format!("{q}; import {t_imp:.2} ms, one frame (submit to fence) {frame:.2} ms, single-shot")))
    }
}

/// A device-local image owned by Vulkan, usage STORAGE | TRANSFER_SRC, with a view.
unsafe fn owned(v: &Vk, f: vk::Format, w: u32, h: u32) -> Res<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    unsafe {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(f)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = code("vkCreateImage", v.dev.create_image(&ci, None))?;
        let req = v.dev.get_image_memory_requirements(image);
        let mp = v.instance.get_physical_device_memory_properties(v.pd);
        let ti = (0..mp.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .ok_or("no device-local memory")?;
        let mem = code("vkAllocateMemory", v.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None))?;
        code("vkBindImageMemory", v.dev.bind_image_memory(image, mem, 0))?;
        let vc = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(f).subresource_range(range(vk::ImageAspectFlags::COLOR));
        let view = code("vkCreateImageView", v.dev.create_image_view(&vc, None))?;
        Ok((image, mem, view))
    }
}

unsafe fn case_c(v: &Vk, dev: &ID3D11Device, ctx: &ID3D11DeviceContext, ring: &Ring, pipes: &Result<Pipes, String>) -> Res<Out> {
    unsafe {
        let (flags, usage) = (vk::ImageCreateFlags::empty(), vk::ImageUsageFlags::TRANSFER_DST);
        let q = match offered(v, flags, usage).and_then(|q| plane_formats(v, vk::FormatFeatureFlags::STORAGE_IMAGE).map(|_| q)) {
            Ok(q) => q,
            Err(o) => return Ok(o),
        };
        let p = pipes.as_ref().map_err(|e| e.clone())?;
        let y = owned(v, vk::Format::R8_UNORM, W, H)?;
        let uv = owned(v, vk::Format::R8G8_UNORM, W / 2, H / 2)?;
        let set = p.write_set(v, [y.2, uv.2])?;
        let (img, t_imp) = import(v, ring, flags, usage)?;
        ring.put(dev, ctx, 0)?;
        let color = vk::ImageAspectFlags::COLOR;
        let frame = go(v, |cb| {
            for i in [y.0, uv.0] {
                bar(v, cb, i, color, (vk::ImageLayout::UNDEFINED, NONE), (vk::ImageLayout::GENERAL, NONE));
            }
            dispatch(v, cb, &p.write, set, 3, (W / 8, H / 8));
            for i in [y.0, uv.0] {
                bar(v, cb, i, color, (vk::ImageLayout::GENERAL, NONE), (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, NONE));
            }
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, EXT), (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf));
            for (src, plane, w, h) in [(y.0, vk::ImageAspectFlags::PLANE_0, W, H), (uv.0, vk::ImageAspectFlags::PLANE_1, W / 2, H / 2)] {
                let layers = |a| vk::ImageSubresourceLayers { aspect_mask: a, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                let r = vk::ImageCopy::default().src_subresource(layers(color)).dst_subresource(layers(plane)).extent(vk::Extent3D { width: w, height: h, depth: 1 });
                v.dev.cmd_copy_image(cb, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[r]);
            }
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf), (vk::ImageLayout::GENERAL, EXT));
        })?;
        let bad = ring.bad(ctx, 3)?;
        for (i, m, iv) in [y, uv] {
            v.dev.destroy_image_view(iv, None);
            v.dev.destroy_image(i, None);
            v.dev.free_memory(m, None);
        }
        v.free(img);
        Ok(verdict(bad, format!("{q}; import {t_imp:.2} ms, one frame (compute + copy, submit to fence) {frame:.2} ms, single-shot")))
    }
}

/// Per-plane byte sums of pattern `which` over the whole NV12 frame (what check.comp's sums must equal).
fn pattern_sums(which: u8) -> [u32; 2] {
    let mut s = [0u32; 2];
    for (k, (w, h)) in [(W as usize, H as usize), (W as usize, (H / 2) as usize)].into_iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                s[k] += pattern(which, k as u32, x, y) as u32;
            }
        }
    }
    s
}

unsafe fn case_e(v: &Vk, dev: &ID3D11Device, ctx: &ID3D11DeviceContext, ring: &Ring, pipes: &Result<Pipes, String>) -> Res<Out> {
    unsafe {
        let (flags, usage) = (vk::ImageCreateFlags::MUTABLE_FORMAT, vk::ImageUsageFlags::SAMPLED);
        let q = match offered(v, flags, usage).and_then(|q| plane_formats(v, vk::FormatFeatureFlags::SAMPLED_IMAGE).map(|_| q)) {
            Ok(q) => q,
            Err(o) => return Ok(o),
        };
        let p = pipes.as_ref().map_err(|e| e.clone())?;
        let (img, t_imp) = import(v, ring, flags, usage)?;
        let views = plane_views(v, img.image)?;
        let (buf, mem, out) = v.host_buffer_for(16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        std::ptr::write_bytes(out, 0, 16);
        let set = p.set(v, &p.check)?;
        let ii = views.map(|iv| [vk::DescriptorImageInfo::default().sampler(p.sampler).image_view(iv).image_layout(vk::ImageLayout::GENERAL)]);
        let bi = [vk::DescriptorBufferInfo::default().buffer(buf).range(16)];
        let w = [
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii[0]),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii[1]),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi),
        ];
        v.dev.update_descriptor_sets(&w, &[]);
        ring.put(dev, ctx, 0)?;
        let frame = go(v, |cb| {
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, EXT), (vk::ImageLayout::GENERAL, v.qf));
            dispatch(v, cb, &p.check, set, 0, (H.div_ceil(64), 1));
            let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            v.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, v.qf), (vk::ImageLayout::GENERAL, EXT));
        })?;
        let r = std::slice::from_raw_parts(out as *const u32, 4).to_vec();
        v.dev.unmap_memory(mem);
        free_buffer(v, (buf, mem));
        for iv in views {
            v.dev.destroy_image_view(iv, None);
        }
        v.free(img);
        let want = pattern_sums(0);
        let s = format!(
            "differing bytes Y {} UV {}, sums Y {} UV {} (want {} {}); {q}; import {t_imp:.2} ms, one frame (submit to fence) {frame:.2} ms, single-shot",
            r[0], r[1], r[2], r[3], want[0], want[1]
        );
        Ok(if r[0] == 0 && r[1] == 0 && r[2..] == want[..] { Out::Pass(s) } else { Out::Fail(s) })
    }
}

unsafe fn case_d(v: &Vk, ctx: &ID3D11DeviceContext, ring: &Ring, dev: &ID3D11Device) -> Res<Out> {
    unsafe {
        if !v.km {
            return Ok(Out::NotOffered("VK_KHR_win32_keyed_mutex not in the device's extensions".into()));
        }
        let (flags, usage) = (vk::ImageCreateFlags::empty(), vk::ImageUsageFlags::TRANSFER_DST);
        let q = match offered(v, flags, usage) {
            Ok(q) => q,
            Err(o) => return Ok(o),
        };
        let (img, t_imp) = import(v, ring, flags, usage)?;
        let src = pattern_buffer(v, 1)?;
        ring.put(dev, ctx, 0)?;
        let cbs = [record(v, |cb| {
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::GENERAL, EXT), (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf));
            v.dev.cmd_copy_buffer_to_image(cb, src.0, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &Vk::regions(&nv12()));
            bar(v, cb, img.image, PLANES, (vk::ImageLayout::TRANSFER_DST_OPTIMAL, v.qf), (vk::ImageLayout::GENERAL, EXT));
        })?];
        // Release with key 1, which only this submission sets: D3D11 waiting for key 1 cannot run ahead of Vulkan.
        let (mems, acq, timeout, rel) = ([img.mem], [KEY], [1000u32], [KEY + 1]);
        let mut kmi = vk::Win32KeyedMutexAcquireReleaseInfoKHR::default()
            .acquire_syncs(&mems)
            .acquire_keys(&acq)
            .acquire_timeouts(&timeout)
            .release_syncs(&mems)
            .release_keys(&rel);
        let fence = code("vkCreateFence", v.dev.create_fence(&vk::FenceCreateInfo::default(), None))?;
        let t = Instant::now();
        code("vkQueueSubmit (keyed mutex acquire 0, release 1)", v.dev.queue_submit(v.queue, &[vk::SubmitInfo::default().command_buffers(&cbs).push_next(&mut kmi)], fence))?;
        let got = acquire(&ring.km, KEY + 1, 2000)?;
        let t_acq = ms(t);
        let fence_then = code("vkGetFenceStatus", v.dev.get_fence_status(fence))?;
        let bad = if got { Some(ring.read_held(ctx, 1)?) } else { None };
        code("vkWaitForFences (10 s)", v.dev.wait_for_fences(&[fence], true, 10_000_000_000))?;
        let t_fence = ms(t);
        v.dev.destroy_fence(fence, None);
        v.dev.free_command_buffers(v.pool, &cbs);
        free_buffer(v, src);
        v.free(img);
        let s = format!(
            "{q}; import {t_imp:.2} ms; submit to D3D11 AcquireSync(1) return {t_acq:.2} ms, Vulkan fence signalled at that moment: {fence_then}; \
             submit to fence {t_fence:.2} ms (includes D3D11's read-back); single-shot"
        );
        Ok(match bad {
            None => Out::Fail(format!("D3D11 AcquireSync(1) timed out after 2 s; {s}")),
            Some(bad) => verdict(bad, format!("bytes complete when AcquireSync returned: {}; {s}", bad == 0)),
        })
    }
}
