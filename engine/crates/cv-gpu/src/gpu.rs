//! Instance, device, queue and the shared per-device state.

use anyhow::{Context, Result, bail};
use ash::{Device, Entry, Instance, vk};
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Timestamp queries per command buffer.
pub(crate) const MAX_TIMESTAMPS: u32 = 64;

/// One reusable command buffer with its own command pool, fence, query pool and scratch lists. A slot belongs
/// to one `Cmd` at a time, so recording never touches a pool another `Cmd` (on any thread) records from.
pub(crate) struct Slot {
    pub pool: vk::CommandPool,
    pub cb: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub queries: vk::QueryPool,
    pub labels: Vec<&'static str>,
    pub keep: Vec<crate::cmd::Keep>,
}

pub(crate) struct Dev {
    pub _entry: Entry,
    pub instance: Instance,
    pub device: Device,
    pub queue: Mutex<vk::Queue>,
    pub qfam: u32,
    pub push_desc: ash::khr::push_descriptor::Device,
    /// VK_KHR_external_memory_win32, when the device offers it (Windows): D3D11 texture import.
    pub win32_mem: Option<ash::khr::external_memory_win32::Device>,
    /// VK_KHR_win32_keyed_mutex is enabled.
    pub keyed_mutex: bool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub timestamp_period_ns: f64,
    pub timestamp_mask: u64,
    pub sampler: vk::Sampler,
    /// Idle slots, reused by `Gpu::begin`.
    pub slots: Mutex<Vec<Slot>>,
    /// Submissions whose fence wait timed out: kept with their resources until the device goes away, since the
    /// GPU may still be executing them.
    pub pending: Mutex<Vec<Slot>>,
    /// Set by a timed-out submission; every later `begin` and host mapping fails.
    pub poisoned: AtomicBool,
    /// Command buffers submitted so far (`Gpu::submissions`).
    pub submits: AtomicU64,
    pub name: String,
    /// The queue was created with VK_KHR_global_priority HIGH (the process holds CAP_SYS_NICE).
    pub high_priority: bool,
}

impl Dev {
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let types = &self.mem_props.memory_types[..self.mem_props.memory_type_count as usize];
        let find = |want: vk::MemoryPropertyFlags| {
            (0..types.len() as u32)
                .find(|&i| type_bits & (1 << i) != 0 && types[i as usize].property_flags.contains(want))
        };
        find(required | preferred).or_else(|| find(required))
    }

    pub fn allocate(
        &self,
        req: vk::MemoryRequirements,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory> {
        let ty = self
            .find_memory_type(req.memory_type_bits, required, preferred)
            .with_context(|| format!("no memory type with {required:?} for this resource"))?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: valid device and allocate info.
        Ok(unsafe { self.device.allocate_memory(&info, None) }?)
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn new_slot(&self) -> Result<Slot> {
        // SAFETY: valid device; on failure the objects created so far are destroyed, on success they are
        // destroyed in `Drop for Dev`.
        unsafe {
            let pool = self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(self.qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let mut slot = Slot {
                pool,
                cb: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                queries: vk::QueryPool::null(),
                labels: Vec::new(),
                keep: Vec::new(),
            };
            let made = (|| -> Result<()> {
                slot.cb = self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0];
                slot.fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
                slot.queries = self.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(MAX_TIMESTAMPS),
                    None,
                )?;
                Ok(())
            })();
            match made {
                Ok(()) => Ok(slot),
                Err(e) => {
                    self.destroy_slot(slot);
                    Err(e)
                }
            }
        }
    }

    /// Destroys a slot whose command buffer is not pending (null handles are ignored by Vulkan).
    unsafe fn destroy_slot(&self, s: Slot) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            self.device.destroy_fence(s.fence, None);
            self.device.destroy_query_pool(s.queries, None);
            self.device.destroy_command_pool(s.pool, None);
        }
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: every resource holds an `Arc<Dev>`, so nothing else uses the device now.
        unsafe {
            // A hung submission that never finishes: leak everything rather than destroy objects in use.
            if self.device.device_wait_idle().is_err() {
                return;
            }
            let idle = std::mem::take(self.slots.get_mut().unwrap());
            let pending = std::mem::take(self.pending.get_mut().unwrap());
            for s in idle.into_iter().chain(pending) {
                self.destroy_slot(s);
            }
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A Vulkan 1.3 device with one compute queue.
#[derive(Clone)]
pub struct Gpu {
    pub(crate) dev: Arc<Dev>,
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

impl Gpu {
    /// The first Vulkan 1.3 device, hardware first.
    pub fn new() -> Result<Gpu> {
        Self::open(None)
    }

    /// The Vulkan device of the adapter with this LUID (DXGI_ADAPTER_DESC::AdapterLuid as LowPart then HighPart,
    /// little-endian): the adapter whose D3D11 textures the frames come from and go to.
    pub fn on_adapter(luid: [u8; 8]) -> Result<Gpu> {
        Self::open(Some(luid))
    }

    fn open(luid: Option<[u8; 8]>) -> Result<Gpu> {
        // SAFETY: loads the system Vulkan loader.
        let entry = unsafe { Entry::load() }.context("loading libvulkan")?;
        let app = vk::ApplicationInfo::default().application_name(c"clearvideo").api_version(vk::API_VERSION_1_3);
        // SAFETY: valid create info.
        let instance =
            unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
                .context("vkCreateInstance")?;

        // A clone of `entry`: the loader must stay loaded until `destroy_instance` below (dropping the only `Entry`
        // unloads libvulkan, and the call then jumps into unmapped code: the SIGSEGV of every failed `Gpu::new`).
        match Self::with_instance(entry.clone(), instance.clone(), luid) {
            Ok(g) => Ok(g),
            Err(e) => {
                // SAFETY: no device was kept; only the instance remains.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    fn with_instance(entry: Entry, instance: Instance, luid: Option<[u8; 8]>) -> Result<Gpu> {
        // SAFETY: valid instance.
        let phys_devices = unsafe { instance.enumerate_physical_devices() }?;
        let phys = match luid {
            Some(want) => *phys_devices
                .iter()
                .find(|&&pd| {
                    let mut id = vk::PhysicalDeviceIDProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                    // SAFETY: valid physical device; Vulkan 1.1 core query.
                    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
                    let api = p2.properties.api_version;
                    api >= vk::API_VERSION_1_3 && id.device_luid_valid == vk::TRUE && id.device_luid == want
                })
                .with_context(|| format!("no Vulkan 1.3 device has adapter LUID {want:02x?}"))?,
            // Any Vulkan 1.3 device, hardware first; a CPU (software) device only when nothing else exists (tests on
            // lavapipe).
            None => {
                let kind = |pd: vk::PhysicalDevice| {
                    // SAFETY: valid physical device.
                    let p = unsafe { instance.get_physical_device_properties(pd) };
                    (p.api_version >= vk::API_VERSION_1_3).then_some(p.device_type == vk::PhysicalDeviceType::CPU)
                };
                [false, true]
                    .iter()
                    .find_map(|&cpu| phys_devices.iter().find(|&&pd| kind(pd) == Some(cpu)))
                    .copied()
                    .context("no Vulkan 1.3 device found")?
            }
        };

        // SAFETY: valid physical device.
        let (props, exts, qprops, mem_props) = unsafe {
            (
                instance.get_physical_device_properties(phys),
                instance.enumerate_device_extension_properties(phys)?,
                instance.get_physical_device_queue_family_properties(phys),
                instance.get_physical_device_memory_properties(phys),
            )
        };
        let name = props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();

        // A compute queue; prefer a family without graphics (an async compute queue).
        let usable = |q: &vk::QueueFamilyProperties| {
            q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0
        };
        let qfam = qprops
            .iter()
            .position(|q| usable(q) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| qprops.iter().position(usable))
            .context("no compute queue family with timestamp support")? as u32;
        let valid_bits = qprops[qfam as usize].timestamp_valid_bits;

        if !has_ext(&exts, ash::khr::push_descriptor::NAME) {
            bail!("the device lacks VK_KHR_push_descriptor");
        }
        let mut enabled: Vec<*const std::ffi::c_char> = vec![ash::khr::push_descriptor::NAME.as_ptr()];
        // D3D11 texture import (win/vcam's ring) and its keyed mutex, where offered (Windows drivers).
        let win32_mem = has_ext(&exts, ash::khr::external_memory_win32::NAME);
        let keyed_mutex = win32_mem && has_ext(&exts, ash::khr::win32_keyed_mutex::NAME);
        if win32_mem {
            enabled.push(ash::khr::external_memory_win32::NAME.as_ptr());
        }
        if keyed_mutex {
            enabled.push(ash::khr::win32_keyed_mutex::NAME.as_ptr());
        }

        // A HIGH global-priority queue when this process may have one, so its work wins over desktop apps' work.
        // The driver lists HIGH for the family only when the process may use it (on Linux, CAP_SYS_NICE); otherwise
        // the default (MEDIUM) queue.
        let want_high = has_ext(&exts, ash::khr::global_priority::NAME) && {
            // SAFETY: valid physical device; the extension is supported, so the chained struct is understood.
            let n = unsafe { instance.get_physical_device_queue_family_properties2_len(phys) };
            let mut gp = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); n];
            let mut q2: Vec<_> = gp.iter_mut().map(|g| vk::QueueFamilyProperties2::default().push_next(g)).collect();
            // SAFETY: as above; `q2` has the length the driver reported.
            unsafe { instance.get_physical_device_queue_family_properties2(phys, &mut q2) };
            drop(q2);
            let g = &gp[qfam as usize];
            g.priorities[..g.priority_count as usize].contains(&vk::QueueGlobalPriorityKHR::HIGH)
        };
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(true)
            .shader_storage_image_extended_formats(true)
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true);
        let prio = [1.0f32];
        let create = |high: bool| {
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(true)
                .uniform_and_storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .shader_int8(true)
                .storage_buffer8_bit_access(true)
                .uniform_and_storage_buffer8_bit_access(true);
            let mut global =
                vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(vk::QueueGlobalPriorityKHR::HIGH);
            let mut queue = vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio);
            let mut names = enabled.clone();
            if high {
                queue = queue.push_next(&mut global);
                names.push(ash::khr::global_priority::NAME.as_ptr());
            }
            let queues = [queue];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .enabled_features(&features)
                .push_next(&mut f11)
                .push_next(&mut f12);
            // SAFETY: valid physical device and create info.
            unsafe { instance.create_device(phys, &info, None) }
        };
        const NEEDS: &str =
            "vkCreateDevice (required features: fp16/int8/int16 shader arithmetic, extended storage formats)";
        let (device, high_priority) = match want_high.then(|| create(true)) {
            Some(Ok(d)) => (d, true),
            // Listed but refused (the capability went away in between): the default queue.
            Some(Err(vk::Result::ERROR_NOT_PERMITTED_KHR)) | None => (create(false).context(NEEDS)?, false),
            Some(Err(e)) => return Err(e).context(NEEDS),
        };

        // SAFETY: the device was just created; it is destroyed here if the sampler fails, else by `Dev::drop`.
        let dev = unsafe {
            let queue = device.get_device_queue(qfam, 0);
            let sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            );
            let sampler = match sampler {
                Ok(s) => s,
                Err(e) => {
                    device.destroy_device(None);
                    return Err(e.into());
                }
            };
            Dev {
                push_desc: ash::khr::push_descriptor::Device::new(&instance, &device),
                win32_mem: win32_mem.then(|| ash::khr::external_memory_win32::Device::new(&instance, &device)),
                keyed_mutex,
                _entry: entry,
                instance,
                device,
                queue: Mutex::new(queue),
                qfam,
                mem_props,
                timestamp_period_ns: props.limits.timestamp_period as f64,
                timestamp_mask: if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits) - 1 },
                sampler,
                slots: Mutex::new(Vec::new()),
                pending: Mutex::new(Vec::new()),
                poisoned: AtomicBool::new(false),
                submits: AtomicU64::new(0),
                name,
                high_priority,
            }
        };
        Ok(Gpu { dev: Arc::new(dev) })
    }

    /// Device name, as the driver reports it.
    pub fn name(&self) -> &str {
        &self.dev.name
    }

    /// Whether the compute queue runs at HIGH global priority. Needs CAP_SYS_NICE on the executable
    /// (`sudo setcap cap_sys_nice+ep <exe>`); without it the queue has the default priority.
    pub fn high_priority(&self) -> bool {
        self.dev.high_priority
    }

    /// Command buffers submitted to the queue since the device was created (each is one fence wait or more).
    pub fn submissions(&self) -> u64 {
        self.dev.submits.load(Ordering::Relaxed)
    }

    /// True once a submission timed out (see `Cmd::submit_wait`): the GPU refuses all further work for good.
    pub fn is_poisoned(&self) -> bool {
        self.dev.is_poisoned()
    }
}
