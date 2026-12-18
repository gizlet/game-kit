//! Vulkan 1.3 backend for [`crate::GfxDevice`] using `ash` dynamic loading (zero link-time
//! Vulkan SDK dependency).
//!
//! Relies on Vulkan 1.3 core `dynamic_rendering` and `synchronization2` (no legacy `VkRenderPass`
//! or `VkFramebuffer` objects), 2 frames in flight, a single global pipeline layout (set 0 = 4
//! `UNIFORM_BUFFER_DYNAMIC` slots, set 1 = 4 sampled image + sampler pairs), persistently mapped
//! per-frame UBO and vertex/index upload arenas, cached `VkSampler`s, and deferred handle cleanup.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::ptr;

use ash::khr::{surface as khr_surface, swapchain as khr_swapchain};
use ash::vk;
#[cfg(feature = "sdl")]
use ash::vk::Handle as _;

#[cfg(feature = "sdl")]
use game_kit_host::sdl::SdlWindow;

use crate::pool::SlotPool;
use crate::{
    align_up, BackendKind, Bindings, BlendFactor, BlendOp, BufferDesc, BufferId, BufferKind,
    BufferUsage, Compare, CullMode, FillMode, Filter, FrontFace, GfxCaps, IndexType, LoadOp,
    PassAction, PipelineDesc, PipelineId, Primitive, RenderTargetDesc, RenderTargetId, SamplerDesc,
    ShaderDesc, ShaderId, StoreOp, TextureDesc, TextureFormat, TextureId, VertexFormat, VertexStep,
    Wrap, MAX_TEXTURE_SLOTS, MAX_UNIFORM_SLOTS, MAX_VERTEX_BUFFERS,
};

const FRAMES_IN_FLIGHT: usize = 2;
const INITIAL_UBO_RING_BYTES: usize = 4 * 1024 * 1024;
const UBO_DYNAMIC_RANGE: usize = 16 * 1024;
const INITIAL_UPLOAD_CHUNK_BYTES: usize = 2 * 1024 * 1024;
const TEX_DESC_POOL_CAPACITY: u32 = 2048;
const RT_COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

struct MappedChunk {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    capacity: usize,
    offset: usize,
}

unsafe impl Send for MappedChunk {}

struct UploadArena {
    usage: vk::BufferUsageFlags,
    chunks: Vec<MappedChunk>,
    active: usize,
}

impl UploadArena {
    fn new(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        usage: vk::BufferUsageFlags,
        initial_cap: usize,
    ) -> Result<Self, String> {
        let first = create_mapped_chunk(instance, phys, device, usage, initial_cap)?;
        Ok(Self {
            usage,
            chunks: vec![first],
            active: 0,
        })
    }

    fn alloc(
        &mut self,
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        data: &[u8],
        align: usize,
    ) -> Result<(vk::Buffer, u64), String> {
        let aligned = align_up(self.chunks[self.active].offset, align);
        if aligned + data.len() > self.chunks[self.active].capacity {
            let next_cap = (data.len().next_power_of_two()).max(INITIAL_UPLOAD_CHUNK_BYTES);
            let chunk = create_mapped_chunk(instance, phys, device, self.usage, next_cap)?;
            self.chunks.push(chunk);
            self.active = self.chunks.len() - 1;
        }
        let c = &mut self.chunks[self.active];
        let off = align_up(c.offset, align);
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), c.ptr.add(off), data.len());
        }
        c.offset = off + data.len();
        Ok((c.buffer, off as u64))
    }

    fn reset(&mut self, device: &ash::Device) {
        while self.chunks.len() > 1 {
            if let Some(c) = self.chunks.pop() {
                destroy_mapped_chunk(device, c);
            }
        }
        self.chunks[0].offset = 0;
        self.active = 0;
    }

    fn destroy(&mut self, device: &ash::Device) {
        for c in self.chunks.drain(..) {
            destroy_mapped_chunk(device, c);
        }
    }
}

#[derive(Default)]
struct Garbage {
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    images: Vec<(vk::Image, vk::ImageView, vk::DeviceMemory)>,
    pipelines: Vec<vk::Pipeline>,
    shaders: Vec<vk::ShaderModule>,
}

impl Garbage {
    fn drain(&mut self, device: &ash::Device) {
        unsafe {
            for p in self.pipelines.drain(..) {
                device.destroy_pipeline(p, None);
            }
            for s in self.shaders.drain(..) {
                device.destroy_shader_module(s, None);
            }
            for (img, view, mem) in self.images.drain(..) {
                device.destroy_image_view(view, None);
                device.destroy_image(img, None);
                device.free_memory(mem, None);
            }
            for (buf, mem) in self.buffers.drain(..) {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
            }
        }
    }
}

struct FrameData {
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    ubo_chunk: MappedChunk,
    ubo_set: vk::DescriptorSet,
    upload: UploadArena,
    garbage: Garbage,
}

struct SwapchainState {
    surface_loader: khr_surface::Instance,
    surface: vk::SurfaceKHR,
    loader: khr_swapchain::Device,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    layouts: Vec<vk::ImageLayout>,
    depth_image: vk::Image,
    depth_view: vk::ImageView,
    depth_mem: vk::DeviceMemory,
    depth_layout: vk::ImageLayout,
    acquired_index: Option<u32>,
    dirty: bool,
}

struct DynamicBuffer {
    slots: [Option<(MappedChunk, u64)>; FRAMES_IN_FLIGHT],
    cursor: usize,
}

struct VkBufferEntry {
    kind: BufferKind,
    usage: BufferUsage,
    buffer: vk::Buffer,
    memory: Option<vk::DeviceMemory>,
    dynamic: Option<DynamicBuffer>,
    offset: u64,
}

struct VkTextureEntry {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    sampler: vk::Sampler,
    format: TextureFormat,
    vk_format: vk::Format,
    width: u32,
    height: u32,
    layout: vk::ImageLayout,
}

struct VkShaderEntry {
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    entry_vert: CString,
    entry_frag: CString,
}

struct VkPipelineEntry {
    rt_pipeline: vk::Pipeline,
    swap_pipeline: Option<vk::Pipeline>,
}

struct VkRenderTargetEntry {
    color_tex_id: TextureId,
    depth: Option<(vk::Image, vk::ImageView, vk::DeviceMemory, vk::ImageLayout)>,
    width: u32,
    height: u32,
}

struct ActivePass {
    target: Option<RenderTargetId>,
    width: u32,
    height: u32,
    has_depth: bool,
    color_store: StoreOp,
    skipped: bool,
}

pub struct VkBackend {
    _entry: ash::Entry,
    instance: ash::Instance,
    phys: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    imm_pool: vk::CommandPool,
    depth_format: vk::Format,
    ubo_align: usize,
    ubo_range: usize,
    supports_etc2: bool,
    supports_wireframe: bool,

    ubo_set_layout: vk::DescriptorSetLayout,
    tex_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    ubo_desc_pool: vk::DescriptorPool,
    tex_desc_pool: vk::DescriptorPool,
    tex_desc_cache: HashMap<[u32; MAX_TEXTURE_SLOTS], vk::DescriptorSet>,

    samplers: Vec<(SamplerDesc, vk::Sampler)>,
    dummy_tex: TextureId,

    frames: Vec<FrameData>,
    frame: usize,
    frame_seq: u64,
    frame_recording: bool,

    swapchain: Option<SwapchainState>,
    pending_width: u32,
    pending_height: u32,

    buffers: SlotPool<VkBufferEntry>,
    textures: SlotPool<VkTextureEntry>,
    shaders: SlotPool<VkShaderEntry>,
    pipelines: SlotPool<VkPipelineEntry>,
    targets: SlotPool<VkRenderTargetEntry>,

    active_pass: Option<ActivePass>,
    bound_pipeline: Option<vk::Pipeline>,
    ubo_offsets: [u32; MAX_UNIFORM_SLOTS],
    ubo_dirty: bool,
    bound_tex_key: Option<[u32; MAX_TEXTURE_SLOTS]>,
}

impl VkBackend {
    pub fn new_headless() -> Result<(Self, GfxCaps), String> {
        Self::init(None, 1, 1)
    }

    #[cfg(feature = "sdl")]
    pub fn new_with_sdl(
        win: &SdlWindow,
        width: u32,
        height: u32,
    ) -> Result<(Self, GfxCaps), String> {
        Self::init(Some(win), width.max(1), height.max(1))
    }

    #[cfg(feature = "sdl")]
    fn init(win: Option<&SdlWindow>, width: u32, height: u32) -> Result<(Self, GfxCaps), String> {
        Self::init_inner(
            win.map(|w| (w.vulkan_instance_extensions(), w)),
            width,
            height,
        )
    }

    #[cfg(not(feature = "sdl"))]
    fn init(_win: Option<()>, width: u32, height: u32) -> Result<(Self, GfxCaps), String> {
        Self::init_inner(None, width, height)
    }

    #[cfg(feature = "sdl")]
    fn init_inner(
        sdl_win: Option<(Result<Vec<CString>, String>, &SdlWindow)>,
        width: u32,
        height: u32,
    ) -> Result<(Self, GfxCaps), String> {
        let mut ext_names: Vec<CString> = Vec::new();
        let win_ref = if let Some((exts_res, w)) = sdl_win {
            ext_names.extend(exts_res?);
            Some(w)
        } else {
            None
        };
        let (entry, instance) = create_instance(&ext_names)?;
        let surface_info = if let Some(w) = win_ref {
            let surf_loader = khr_surface::Instance::new(&entry, &instance);
            let raw = unsafe { w.create_vulkan_surface(instance.handle().as_raw() as *mut _)? };
            let surf = vk::SurfaceKHR::from_raw(raw);
            Some((surf_loader, surf))
        } else {
            None
        };
        Self::finish_init(entry, instance, surface_info, width, height)
    }

    #[cfg(not(feature = "sdl"))]
    fn init_inner(
        _sdl_win: Option<()>,
        width: u32,
        height: u32,
    ) -> Result<(Self, GfxCaps), String> {
        let (entry, instance) = create_instance(&[])?;
        Self::finish_init(entry, instance, None, width, height)
    }

    fn finish_init(
        entry: ash::Entry,
        instance: ash::Instance,
        surface_info: Option<(khr_surface::Instance, vk::SurfaceKHR)>,
        width: u32,
        height: u32,
    ) -> Result<(Self, GfxCaps), String> {
        let (phys, queue_family, props, features) =
            pick_physical_device(&instance, surface_info.as_ref().map(|(l, s)| (l, *s)))?;

        let supports_etc2 = features.texture_compression_etc2 == vk::TRUE;
        let supports_wireframe = features.fill_mode_non_solid == vk::TRUE;
        let mut enabled_features = vk::PhysicalDeviceFeatures::default();
        if supports_etc2 {
            enabled_features.texture_compression_etc2 = vk::TRUE;
        }
        if supports_wireframe {
            enabled_features.fill_mode_non_solid = vk::TRUE;
        }
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        let prio = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];

        let mut dev_exts: Vec<*const std::os::raw::c_char> = Vec::new();
        if surface_info.is_some() {
            dev_exts.push(khr_swapchain::NAME.as_ptr());
        }
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&dev_exts)
            .enabled_features(&enabled_features)
            .push_next(&mut vk13);
        let device = unsafe {
            instance
                .create_device(phys, &dev_info, None)
                .map_err(|e| format!("vkCreateDevice failed: {e}"))?
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let imm_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .map_err(|e| format!("vkCreateCommandPool(imm) failed: {e}"))?
        };

        let depth_format = pick_depth_format(&instance, phys)?;
        let ubo_align = (props.limits.min_uniform_buffer_offset_alignment as usize).max(16);
        let ubo_range = UBO_DYNAMIC_RANGE.min(props.limits.max_uniform_buffer_range as usize);
        let ubo_ring_cap = INITIAL_UBO_RING_BYTES.max(ubo_range * 16);

        // Set 0: 4 UNIFORM_BUFFER_DYNAMIC bindings.
        let ubo_bindings: [vk::DescriptorSetLayoutBinding<'_>; MAX_UNIFORM_SLOTS] =
            std::array::from_fn(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS)
            });
        let ubo_set_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ubo_bindings),
                    None,
                )
                .map_err(|e| format!("create ubo layout failed: {e}"))?
        };

        // Set 1: 4 (SAMPLED_IMAGE, SAMPLER) pairs at bindings 2*i and 2*i+1.
        let mut tex_bindings = Vec::with_capacity(MAX_TEXTURE_SLOTS * 2);
        for i in 0..MAX_TEXTURE_SLOTS {
            tex_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding((i * 2) as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
            );
            tex_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding((i * 2 + 1) as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
            );
        }
        let tex_set_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&tex_bindings),
                    None,
                )
                .map_err(|e| format!("create tex layout failed: {e}"))?
        };

        let set_layouts = [ubo_set_layout, tex_set_layout];
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                    None,
                )
                .map_err(|e| format!("create pipeline layout failed: {e}"))?
        };

        let ubo_pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count((FRAMES_IN_FLIGHT * MAX_UNIFORM_SLOTS) as u32)];
        let ubo_desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(FRAMES_IN_FLIGHT as u32)
                        .pool_sizes(&ubo_pool_sizes),
                    None,
                )
                .map_err(|e| format!("create ubo descriptor pool failed: {e}"))?
        };

        let tex_pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(TEX_DESC_POOL_CAPACITY * MAX_TEXTURE_SLOTS as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(TEX_DESC_POOL_CAPACITY * MAX_TEXTURE_SLOTS as u32),
        ];
        let tex_desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(TEX_DESC_POOL_CAPACITY)
                        .pool_sizes(&tex_pool_sizes),
                    None,
                )
                .map_err(|e| format!("create tex descriptor pool failed: {e}"))?
        };

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let cmd_pool = unsafe {
                device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(queue_family)
                            .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                        None,
                    )
                    .map_err(|e| format!("create frame cmd pool failed: {e}"))?
            };
            let cmd = unsafe {
                device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(cmd_pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                    .map_err(|e| format!("alloc cmd buf failed: {e}"))?[0]
            };
            let fence = unsafe {
                device
                    .create_fence(
                        &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                        None,
                    )
                    .map_err(|e| format!("create fence failed: {e}"))?
            };
            let image_available = unsafe {
                device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .map_err(|e| format!("create semaphore failed: {e}"))?
            };
            let render_finished = unsafe {
                device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .map_err(|e| format!("create semaphore failed: {e}"))?
            };
            let ubo_chunk = create_mapped_chunk(
                &instance,
                phys,
                &device,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                ubo_ring_cap,
            )?;
            let layouts = [ubo_set_layout];
            let ubo_set = unsafe {
                device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(ubo_desc_pool)
                            .set_layouts(&layouts),
                    )
                    .map_err(|e| format!("alloc ubo descriptor set failed: {e}"))?[0]
            };
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(ubo_chunk.buffer)
                .offset(0)
                .range(ubo_range as u64)];
            let writes: [vk::WriteDescriptorSet<'_>; MAX_UNIFORM_SLOTS] =
                std::array::from_fn(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(ubo_set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(&buf_info)
                });
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
            }
            let upload = UploadArena::new(
                &instance,
                phys,
                &device,
                vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
                INITIAL_UPLOAD_CHUNK_BYTES,
            )?;
            frames.push(FrameData {
                cmd_pool,
                cmd,
                fence,
                image_available,
                render_finished,
                ubo_chunk,
                ubo_set,
                upload,
                garbage: Garbage::default(),
            });
        }

        let swapchain = if let Some((surface_loader, surface)) = surface_info {
            let loader = khr_swapchain::Device::new(&instance, &device);
            let sc = build_swapchain(
                &instance,
                phys,
                &device,
                surface_loader,
                surface,
                loader,
                depth_format,
                width,
                height,
                vk::SwapchainKHR::null(),
            )?;
            Some(sc)
        } else {
            None
        };

        let renderer_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let version_name = format!(
            "Vulkan {}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );
        let caps = GfxCaps {
            backend: BackendKind::Vulkan,
            is_gles: false,
            origin_top_left: true,
            supports_etc2,
            supports_wireframe,
            max_texture_size: props.limits.max_image_dimension2_d,
            uniform_buffer_alignment: ubo_align as u32,
            renderer_name,
            version_name,
        };

        let mut me = Self {
            _entry: entry,
            instance,
            phys,
            device,
            queue,
            imm_pool,
            depth_format,
            ubo_align,
            ubo_range,
            supports_etc2,
            supports_wireframe,
            ubo_set_layout,
            tex_set_layout,
            pipeline_layout,
            ubo_desc_pool,
            tex_desc_pool,
            tex_desc_cache: HashMap::new(),
            samplers: Vec::new(),
            dummy_tex: TextureId::INVALID,
            frames,
            frame: 0,
            frame_seq: 1,
            frame_recording: false,
            swapchain,
            pending_width: width,
            pending_height: height,
            buffers: SlotPool::new(),
            textures: SlotPool::new(),
            shaders: SlotPool::new(),
            pipelines: SlotPool::new(),
            targets: SlotPool::new(),
            active_pass: None,
            bound_pipeline: None,
            ubo_offsets: [0; MAX_UNIFORM_SLOTS],
            ubo_dirty: true,
            bound_tex_key: None,
        };
        let white = [255u8, 255, 255, 255];
        me.dummy_tex = me.create_texture(&TextureDesc {
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8,
            sampler: SamplerDesc::nearest_clamp(),
            mips: &[crate::TextureMip {
                width: 1,
                height: 1,
                data: &white,
            }],
            generate_mipmaps: false,
            label: "dummy_white",
        })?;
        Ok((me, caps))
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.pending_width = width.max(1);
        self.pending_height = height.max(1);
        if let Some(sc) = &mut self.swapchain {
            if sc.extent.width != self.pending_width || sc.extent.height != self.pending_height {
                sc.dirty = true;
            }
        }
    }

    fn ensure_frame_started(&mut self) {
        if self.frame_recording {
            return;
        }
        let f = &mut self.frames[self.frame];
        unsafe {
            let _ = self.device.wait_for_fences(&[f.fence], true, u64::MAX);
            let _ = self.device.reset_fences(&[f.fence]);
            let _ = self
                .device
                .reset_command_pool(f.cmd_pool, vk::CommandPoolResetFlags::empty());
            f.garbage.drain(&self.device);
            f.upload.reset(&self.device);
            // Zero the first UBO slot range and reserve it so unbound slots read deterministic 0s.
            ptr::write_bytes(f.ubo_chunk.ptr, 0, self.ubo_align);
            f.ubo_chunk.offset = self.ubo_align;
            let _ = self.device.begin_command_buffer(
                f.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            );
        }
        self.frame_recording = true;
        self.bound_pipeline = None;
        self.ubo_offsets = [0; MAX_UNIFORM_SLOTS];
        self.ubo_dirty = true;
        self.bound_tex_key = None;
    }

    fn recreate_swapchain_if_needed(&mut self) {
        let Some(sc) = &self.swapchain else {
            return;
        };
        if !sc.dirty {
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let old = self.swapchain.take().unwrap();
        let old_handle = old.handle;
        let old_format = old.format;
        destroy_swapchain_views_and_depth(&self.device, &old);
        match build_swapchain(
            &self.instance,
            self.phys,
            &self.device,
            old.surface_loader,
            old.surface,
            old.loader,
            self.depth_format,
            self.pending_width,
            self.pending_height,
            old_handle,
        ) {
            Ok(new_sc) => {
                unsafe {
                    new_sc.loader.destroy_swapchain(old_handle, None);
                }
                debug_assert!(old_format == new_sc.format);
                self.swapchain = Some(new_sc);
            }
            Err(_) => {
                // Keep old surface alive without crashing if minimized.
            }
        }
    }

    fn run_immediate<F>(&self, f: F) -> Result<(), String>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.imm_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc imm cmd failed: {e}"))?[0];
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin imm cmd failed: {e}"))?;
            f(&self.device, cmd);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end imm cmd failed: {e}"))?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
            self.device
                .queue_submit2(self.queue, &submits, vk::Fence::null())
                .map_err(|e| format!("queue_submit2(imm) failed: {e}"))?;
            self.device
                .queue_wait_idle(self.queue)
                .map_err(|e| format!("queue_wait_idle(imm) failed: {e}"))?;
            self.device
                .reset_command_pool(self.imm_pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset imm pool failed: {e}"))?;
        }
        Ok(())
    }

    fn get_or_create_sampler(&mut self, desc: SamplerDesc) -> Result<vk::Sampler, String> {
        if let Some((_, s)) = self.samplers.iter().find(|(d, _)| *d == desc) {
            return Ok(*s);
        }
        let info = vk::SamplerCreateInfo::default()
            .min_filter(vk_filter(desc.min_filter))
            .mag_filter(vk_filter(desc.mag_filter))
            .mipmap_mode(match desc.mip_filter.unwrap_or(Filter::Nearest) {
                Filter::Nearest => vk::SamplerMipmapMode::NEAREST,
                Filter::Linear => vk::SamplerMipmapMode::LINEAR,
            })
            .address_mode_u(vk_wrap(desc.wrap_u))
            .address_mode_v(vk_wrap(desc.wrap_v))
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(if desc.mip_filter.is_some() {
                vk::LOD_CLAMP_NONE
            } else {
                0.0
            });
        let sampler = unsafe {
            self.device
                .create_sampler(&info, None)
                .map_err(|e| format!("vkCreateSampler failed: {e}"))?
        };
        self.samplers.push((desc, sampler));
        Ok(sampler)
    }

    pub fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, String> {
        let vk_usage = match desc.kind {
            BufferKind::Vertex => vk::BufferUsageFlags::VERTEX_BUFFER,
            BufferKind::Index => vk::BufferUsageFlags::INDEX_BUFFER,
        };
        if desc.usage == BufferUsage::Stream {
            let mut buffer = vk::Buffer::null();
            let mut offset = 0u64;
            if let Some(data) = desc.data {
                if !data.is_empty() {
                    self.ensure_frame_started();
                    let (b, o) = self.frames[self.frame].upload.alloc(
                        &self.instance,
                        self.phys,
                        &self.device,
                        data,
                        16,
                    )?;
                    buffer = b;
                    offset = o;
                }
            }
            let raw = self.buffers.insert(VkBufferEntry {
                kind: desc.kind,
                usage: desc.usage,
                buffer,
                memory: None,
                dynamic: None,
                offset,
            });
            return Ok(BufferId(raw));
        }
        if desc.usage == BufferUsage::Dynamic {
            let init_len = desc.data.map_or(desc.size, |d| d.len().max(desc.size));
            let mut dynamic = DynamicBuffer {
                slots: [const { None }; FRAMES_IN_FLIGHT],
                cursor: 0,
            };
            let mut buffer = vk::Buffer::null();
            if init_len > 0 {
                let chunk = create_mapped_chunk(
                    &self.instance,
                    self.phys,
                    &self.device,
                    vk_usage,
                    init_len,
                )?;
                if let Some(data) = desc.data {
                    if !data.is_empty() {
                        unsafe {
                            ptr::copy_nonoverlapping(data.as_ptr(), chunk.ptr, data.len());
                        }
                    }
                }
                buffer = chunk.buffer;
                dynamic.slots[0] = Some((chunk, self.frame_seq));
            }
            let raw = self.buffers.insert(VkBufferEntry {
                kind: desc.kind,
                usage: desc.usage,
                buffer,
                memory: None,
                dynamic: Some(dynamic),
                offset: 0,
            });
            return Ok(BufferId(raw));
        }

        let size = desc
            .data
            .map_or(desc.size, |d| d.len().max(desc.size))
            .max(4);
        let (buffer, memory) = create_buffer_with_mem(
            &self.instance,
            self.phys,
            &self.device,
            size as u64,
            vk_usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        if let Some(data) = desc.data {
            if !data.is_empty() {
                let staging = create_mapped_chunk(
                    &self.instance,
                    self.phys,
                    &self.device,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    data.len(),
                )?;
                unsafe {
                    ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr, data.len());
                }
                let res = self.run_immediate(|dev, cmd| unsafe {
                    let region = [vk::BufferCopy::default().size(data.len() as u64)];
                    dev.cmd_copy_buffer(cmd, staging.buffer, buffer, &region);
                });
                destroy_mapped_chunk(&self.device, staging);
                if let Err(e) = res {
                    unsafe {
                        self.device.destroy_buffer(buffer, None);
                        self.device.free_memory(memory, None);
                    }
                    return Err(e);
                }
            }
        }
        let raw = self.buffers.insert(VkBufferEntry {
            kind: desc.kind,
            usage: desc.usage,
            buffer,
            memory: Some(memory),
            dynamic: None,
            offset: 0,
        });
        Ok(BufferId(raw))
    }

    pub fn update_buffer(&mut self, id: BufferId, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let Some((kind, usage)) = self.buffers.get(id.raw()).map(|b| (b.kind, b.usage)) else {
            return;
        };
        match usage {
            BufferUsage::Immutable => {}
            BufferUsage::Stream => {
                self.ensure_frame_started();
                if let Ok((buf, off)) = self.frames[self.frame].upload.alloc(
                    &self.instance,
                    self.phys,
                    &self.device,
                    data,
                    16,
                ) {
                    if let Some(entry) = self.buffers.get_mut(id.raw()) {
                        entry.buffer = buf;
                        entry.offset = off;
                    }
                }
            }
            BufferUsage::Dynamic => {
                // Ensure the current in-flight frame fence has been awaited before reusing slots.
                self.ensure_frame_started();
                let vk_usage = match kind {
                    BufferKind::Vertex => vk::BufferUsageFlags::VERTEX_BUFFER,
                    BufferKind::Index => vk::BufferUsageFlags::INDEX_BUFFER,
                };
                let frame_seq = self.frame_seq;
                let frame_idx = self.frame;
                let Some(entry) = self.buffers.get_mut(id.raw()) else {
                    return;
                };
                let Some(dyn_buf) = entry.dynamic.as_mut() else {
                    return;
                };
                let next = (dyn_buf.cursor + 1) % FRAMES_IN_FLIGHT;
                let can_reuse = dyn_buf.slots[next].as_ref().is_some_and(|(chunk, seq)| {
                    chunk.capacity >= data.len()
                        && seq.saturating_add(FRAMES_IN_FLIGHT as u64) <= frame_seq
                });
                if !can_reuse {
                    let alloc = data.len().next_power_of_two().max(256);
                    let Ok(chunk) = create_mapped_chunk(
                        &self.instance,
                        self.phys,
                        &self.device,
                        vk_usage,
                        alloc,
                    ) else {
                        return;
                    };
                    if let Some((old, _)) = dyn_buf.slots[next].replace((chunk, frame_seq)) {
                        unsafe {
                            self.device.unmap_memory(old.memory);
                        }
                        self.frames[frame_idx]
                            .garbage
                            .buffers
                            .push((old.buffer, old.memory));
                    }
                }
                if let Some((chunk, seq)) = dyn_buf.slots[next].as_mut() {
                    unsafe {
                        ptr::copy_nonoverlapping(data.as_ptr(), chunk.ptr, data.len());
                    }
                    *seq = frame_seq;
                    dyn_buf.cursor = next;
                    entry.buffer = chunk.buffer;
                    entry.offset = 0;
                }
            }
        }
    }

    pub fn destroy_buffer(&mut self, id: BufferId) {
        if let Some(b) = self.buffers.remove(id.raw()) {
            let _ = b.kind;
            if let Some(mem) = b.memory {
                self.frames[self.frame]
                    .garbage
                    .buffers
                    .push((b.buffer, mem));
            }
            if let Some(dyn_buf) = b.dynamic {
                for (chunk, _) in dyn_buf.slots.into_iter().flatten() {
                    unsafe {
                        self.device.unmap_memory(chunk.memory);
                    }
                    self.frames[self.frame]
                        .garbage
                        .buffers
                        .push((chunk.buffer, chunk.memory));
                }
            }
        }
    }

    pub fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, String> {
        self.create_texture_inner(
            desc,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )
    }

    fn create_texture_inner(
        &mut self,
        desc: &TextureDesc<'_>,
        base_usage: vk::ImageUsageFlags,
    ) -> Result<TextureId, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        if desc.format.is_compressed() && !self.supports_etc2 {
            return Err(format!("Vulkan device does not support {:?}", desc.format));
        }
        let vk_format = vk_texture_format(desc.format);
        let want_gen_mips = desc.generate_mipmaps
            && !desc.format.is_compressed()
            && desc.mips.len() == 1
            && can_blit_linear(&self.instance, self.phys, vk_format);
        let mip_levels = if want_gen_mips {
            (w.max(h) as f32).log2().floor() as u32 + 1
        } else {
            (desc.mips.len() as u32).max(1)
        };
        let mut usage = base_usage;
        if want_gen_mips {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let (image, memory, view) = create_image_2d(
            &self.instance,
            self.phys,
            &self.device,
            w,
            h,
            mip_levels,
            vk_format,
            usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        let sampler = self.get_or_create_sampler(desc.sampler)?;

        let mut layout = vk::ImageLayout::UNDEFINED;
        if !desc.mips.is_empty() {
            let total_bytes: usize = desc.mips.iter().map(|m| align_up(m.data.len(), 16)).sum();
            let staging = create_mapped_chunk(
                &self.instance,
                self.phys,
                &self.device,
                vk::BufferUsageFlags::TRANSFER_SRC,
                total_bytes.max(16),
            )?;
            let mut copies = Vec::with_capacity(desc.mips.len());
            let mut off = 0usize;
            for (level, mip) in desc.mips.iter().enumerate() {
                unsafe {
                    ptr::copy_nonoverlapping(
                        mip.data.as_ptr(),
                        staging.ptr.add(off),
                        mip.data.len(),
                    );
                }
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(off as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: mip.width.max(1),
                            height: mip.height.max(1),
                            depth: 1,
                        }),
                );
                off += align_up(mip.data.len(), 16);
            }
            let res = self.run_immediate(|dev, cmd| {
                transition_image(
                    dev,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    0,
                    mip_levels,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cmd,
                        staging.buffer,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                if want_gen_mips && mip_levels > 1 {
                    generate_mipmaps_cmd(dev, cmd, image, w, h, mip_levels);
                } else {
                    transition_image(
                        dev,
                        cmd,
                        image,
                        vk::ImageAspectFlags::COLOR,
                        0,
                        mip_levels,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                }
            });
            destroy_mapped_chunk(&self.device, staging);
            if let Err(e) = res {
                unsafe {
                    self.device.destroy_image_view(view, None);
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
            layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        } else if !base_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            let _ = self.run_immediate(|dev, cmd| {
                transition_image(
                    dev,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    0,
                    mip_levels,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            });
            layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }

        let raw = self.textures.insert(VkTextureEntry {
            image,
            view,
            memory,
            sampler,
            format: desc.format,
            vk_format,
            width: w,
            height: h,
            layout,
        });
        Ok(TextureId(raw))
    }

    pub fn update_texture_region(
        &mut self,
        id: TextureId,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        data: &[u8],
    ) {
        let Some(t) = self.textures.get(id.raw()) else {
            return;
        };
        if t.format.is_compressed() || x + width > t.width || y + height > t.height {
            return;
        }
        let image = t.image;
        let old_layout = t.layout;
        let Ok(staging) = create_mapped_chunk(
            &self.instance,
            self.phys,
            &self.device,
            vk::BufferUsageFlags::TRANSFER_SRC,
            data.len(),
        ) else {
            return;
        };
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr, data.len());
        }
        let _ = self.run_immediate(|dev, cmd| {
            transition_image(
                dev,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            }
            transition_image(
                dev,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        });
        destroy_mapped_chunk(&self.device, staging);
        if let Some(t) = self.textures.get_mut(id.raw()) {
            t.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) {
        if let Some(t) = self.textures.remove(id.raw()) {
            let _ = (t.vk_format, t.sampler);
            self.tex_desc_cache.retain(|k, _| !k.contains(&id.raw()));
            if self.bound_tex_key.is_some_and(|k| k.contains(&id.raw())) {
                self.bound_tex_key = None;
            }
            self.frames[self.frame]
                .garbage
                .images
                .push((t.image, t.view, t.memory));
        }
    }

    pub fn create_shader(&mut self, desc: &ShaderDesc<'_>) -> Result<ShaderId, String> {
        let vert_words = bytes_to_u32_le(desc.spirv_vert, "vertex SPIR-V")?;
        let frag_words = bytes_to_u32_le(desc.spirv_frag, "fragment SPIR-V")?;
        let vert = unsafe {
            self.device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                    None,
                )
                .map_err(|e| format!("create vertex shader module failed: {e}"))?
        };
        let frag = match unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_shader_module(vert, None) };
                return Err(format!("create fragment shader module failed: {e}"));
            }
        };
        let entry_vert = CString::new(if desc.entry_vert.is_empty() {
            "vs_main"
        } else {
            desc.entry_vert
        })
        .map_err(|_| "invalid entry_vert".to_string())?;
        let entry_frag = CString::new(if desc.entry_frag.is_empty() {
            "fs_main"
        } else {
            desc.entry_frag
        })
        .map_err(|_| "invalid entry_frag".to_string())?;
        let raw = self.shaders.insert(VkShaderEntry {
            vert,
            frag,
            entry_vert,
            entry_frag,
        });
        Ok(ShaderId(raw))
    }

    pub fn destroy_shader(&mut self, id: ShaderId) {
        if let Some(s) = self.shaders.remove(id.raw()) {
            self.frames[self.frame].garbage.shaders.push(s.vert);
            self.frames[self.frame].garbage.shaders.push(s.frag);
        }
    }

    pub fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, String> {
        let shader = self
            .shaders
            .get(desc.shader.raw())
            .ok_or_else(|| "invalid ShaderId in PipelineDesc".to_string())?;
        let rt_pipeline = build_graphics_pipeline(
            &self.device,
            self.pipeline_layout,
            shader,
            desc,
            RT_COLOR_FORMAT,
            self.depth_format,
            self.supports_wireframe,
        )?;
        let swap_format = self.swapchain.as_ref().map(|s| s.format);
        let swap_pipeline = if let Some(sf) = swap_format {
            if sf != RT_COLOR_FORMAT {
                match build_graphics_pipeline(
                    &self.device,
                    self.pipeline_layout,
                    shader,
                    desc,
                    sf,
                    self.depth_format,
                    self.supports_wireframe,
                ) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        unsafe { self.device.destroy_pipeline(rt_pipeline, None) };
                        return Err(e);
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let raw = self.pipelines.insert(VkPipelineEntry {
            rt_pipeline,
            swap_pipeline,
        });
        Ok(PipelineId(raw))
    }

    pub fn destroy_pipeline(&mut self, id: PipelineId) {
        if let Some(p) = self.pipelines.remove(id.raw()) {
            self.frames[self.frame]
                .garbage
                .pipelines
                .push(p.rt_pipeline);
            if let Some(sp) = p.swap_pipeline {
                self.frames[self.frame].garbage.pipelines.push(sp);
            }
        }
    }

    pub fn create_render_target(
        &mut self,
        desc: &RenderTargetDesc<'_>,
    ) -> Result<RenderTargetId, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        let color_tex_id = self.create_texture_inner(
            &TextureDesc {
                width: w,
                height: h,
                format: TextureFormat::Rgba8,
                sampler: desc.sampler,
                mips: &[],
                generate_mipmaps: false,
                label: desc.label,
            },
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let depth = if desc.with_depth {
            let (img, mem, view) = create_image_2d(
                &self.instance,
                self.phys,
                &self.device,
                w,
                h,
                1,
                self.depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )?;
            Some((img, view, mem, vk::ImageLayout::UNDEFINED))
        } else {
            None
        };
        let raw = self.targets.insert(VkRenderTargetEntry {
            color_tex_id,
            depth,
            width: w,
            height: h,
        });
        Ok(RenderTargetId(raw))
    }

    pub fn render_target_texture(&self, id: RenderTargetId) -> TextureId {
        self.targets
            .get(id.raw())
            .map_or(TextureId::INVALID, |rt| rt.color_tex_id)
    }

    pub fn destroy_render_target(&mut self, id: RenderTargetId) {
        if let Some(rt) = self.targets.remove(id.raw()) {
            if let Some((img, view, mem, _)) = rt.depth {
                self.frames[self.frame]
                    .garbage
                    .images
                    .push((img, view, mem));
            }
            self.destroy_texture(rt.color_tex_id);
        }
    }

    pub fn begin_pass(&mut self, target: Option<RenderTargetId>, action: PassAction) {
        if target.is_none() {
            if self.swapchain.is_none() {
                self.active_pass = Some(ActivePass {
                    target: None,
                    width: 1,
                    height: 1,
                    has_depth: false,
                    color_store: StoreOp::DontCare,
                    skipped: true,
                });
                return;
            }
            if !self.frame_recording {
                self.recreate_swapchain_if_needed();
            }
        }
        self.ensure_frame_started();
        let cmd = self.frames[self.frame].cmd;
        let img_avail = self.frames[self.frame].image_available;

        let (color_view, width, height, depth_view) = if let Some(rt_id) = target {
            let Some(rt) = self.targets.get(rt_id.raw()) else {
                self.active_pass = Some(ActivePass {
                    target,
                    width: 1,
                    height: 1,
                    has_depth: false,
                    color_store: StoreOp::DontCare,
                    skipped: true,
                });
                return;
            };
            let tex_id = rt.color_tex_id;
            let w = rt.width;
            let h = rt.height;
            let depth_info = rt.depth.map(|(img, view, _, lay)| (img, view, lay));

            let (c_img, c_view, c_old) = {
                let t = self.textures.get_mut(tex_id.raw()).unwrap();
                let old = t.layout;
                t.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                (t.image, t.view, old)
            };
            transition_image(
                &self.device,
                cmd,
                c_img,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                if matches!(action.color_load, LoadOp::Load) {
                    c_old
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let dv = if let Some((d_img, d_view, d_old)) = depth_info {
                transition_image(
                    &self.device,
                    cmd,
                    d_img,
                    depth_aspect(self.depth_format),
                    0,
                    1,
                    if matches!(action.depth_load, LoadOp::Load) {
                        d_old
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                );
                if let Some(rt_m) = self.targets.get_mut(rt_id.raw()) {
                    if let Some(d) = &mut rt_m.depth {
                        d.3 = vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL;
                    }
                }
                Some(d_view)
            } else {
                None
            };
            (c_view, w, h, dv)
        } else {
            let Some(sc) = &mut self.swapchain else {
                self.active_pass = Some(ActivePass {
                    target: None,
                    width: 1,
                    height: 1,
                    has_depth: false,
                    color_store: StoreOp::DontCare,
                    skipped: true,
                });
                return;
            };
            let idx = if let Some(existing) = sc.acquired_index {
                existing
            } else {
                match unsafe {
                    sc.loader
                        .acquire_next_image(sc.handle, u64::MAX, img_avail, vk::Fence::null())
                } {
                    Ok((i, sub)) => {
                        if sub {
                            sc.dirty = true;
                        }
                        sc.acquired_index = Some(i);
                        i
                    }
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                        sc.dirty = true;
                        self.active_pass = Some(ActivePass {
                            target: None,
                            width: 1,
                            height: 1,
                            has_depth: false,
                            color_store: StoreOp::DontCare,
                            skipped: true,
                        });
                        return;
                    }
                    Err(_) => {
                        self.active_pass = Some(ActivePass {
                            target: None,
                            width: 1,
                            height: 1,
                            has_depth: false,
                            color_store: StoreOp::DontCare,
                            skipped: true,
                        });
                        return;
                    }
                }
            } as usize;
            let old = sc.layouts[idx];
            transition_image(
                &self.device,
                cmd,
                sc.images[idx],
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                if matches!(action.color_load, LoadOp::Load) {
                    old
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            sc.layouts[idx] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            let d_old = sc.depth_layout;
            transition_image(
                &self.device,
                cmd,
                sc.depth_image,
                depth_aspect(self.depth_format),
                0,
                1,
                if matches!(action.depth_load, LoadOp::Load) {
                    d_old
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            );
            sc.depth_layout = vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL;
            (
                sc.views[idx],
                sc.extent.width,
                sc.extent.height,
                Some(sc.depth_view),
            )
        };

        let mut color_att = vk::RenderingAttachmentInfo::default()
            .image_view(color_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(match action.color_load {
                LoadOp::Load => vk::AttachmentLoadOp::LOAD,
                LoadOp::Clear(_) => vk::AttachmentLoadOp::CLEAR,
                LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
            })
            .store_op(match action.color_store {
                StoreOp::Store => vk::AttachmentStoreOp::STORE,
                StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
            });
        if let LoadOp::Clear(rgba) = action.color_load {
            color_att = color_att.clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: rgba },
            });
        }
        let color_atts = [color_att];
        let mut render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(&color_atts);

        let depth_att;
        if let Some(dv) = depth_view {
            let mut da = vk::RenderingAttachmentInfo::default()
                .image_view(dv)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(match action.depth_load {
                    LoadOp::Load => vk::AttachmentLoadOp::LOAD,
                    LoadOp::Clear(_) => vk::AttachmentLoadOp::CLEAR,
                    LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
                })
                .store_op(match action.depth_store {
                    StoreOp::Store => vk::AttachmentStoreOp::STORE,
                    StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
                });
            if let LoadOp::Clear(d) = action.depth_load {
                da = da.clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: d,
                        stencil: 0,
                    },
                });
            }
            depth_att = da;
            render_info = render_info.depth_attachment(&depth_att);
        }

        unsafe {
            self.device.cmd_begin_rendering(cmd, &render_info);
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            }];
            self.device.cmd_set_viewport(cmd, 0, &vp);
            self.device.cmd_set_scissor(cmd, 0, &sc);
        }
        self.active_pass = Some(ActivePass {
            target,
            width,
            height,
            has_depth: depth_view.is_some(),
            color_store: action.color_store,
            skipped: false,
        });
        self.bound_pipeline = None;
        self.ubo_dirty = true;
    }

    pub fn set_viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        if self.active_pass.as_ref().is_none_or(|p| p.skipped) {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        let vp = [vk::Viewport {
            x: x as f32,
            y: y as f32,
            width: width.max(0) as f32,
            height: height.max(0) as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        unsafe {
            self.device.cmd_set_viewport(cmd, 0, &vp);
        }
    }

    pub fn set_scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        let Some(pass) = &self.active_pass else {
            return;
        };
        if pass.skipped {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        let cx = x.max(0);
        let cy = y.max(0);
        let cw = (width.max(0) as u32).min(pass.width.saturating_sub(cx as u32));
        let ch = (height.max(0) as u32).min(pass.height.saturating_sub(cy as u32));
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: cx, y: cy },
            extent: vk::Extent2D {
                width: cw,
                height: ch,
            },
        }];
        unsafe {
            self.device.cmd_set_scissor(cmd, 0, &sc);
        }
    }

    pub fn clear_depth(&mut self, depth: f32) {
        let Some(pass) = &self.active_pass else {
            return;
        };
        if pass.skipped || !pass.has_depth {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        let att = [vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
            },
        }];
        let rect = [vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: pass.width,
                    height: pass.height,
                },
            },
            base_array_layer: 0,
            layer_count: 1,
        }];
        unsafe {
            self.device.cmd_clear_attachments(cmd, &att, &rect);
        }
    }

    pub fn set_pipeline(&mut self, id: PipelineId) {
        let Some(pass) = &self.active_pass else {
            return;
        };
        if pass.skipped {
            return;
        }
        let Some(p) = self.pipelines.get(id.raw()) else {
            return;
        };
        let handle = if pass.target.is_none() {
            p.swap_pipeline.unwrap_or(p.rt_pipeline)
        } else {
            p.rt_pipeline
        };
        if self.bound_pipeline == Some(handle) {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, handle);
        }
        self.bound_pipeline = Some(handle);
    }

    pub fn set_bindings(&mut self, bindings: &Bindings<'_>) {
        if self.active_pass.as_ref().is_none_or(|p| p.skipped) {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        if !bindings.vertex_buffers.is_empty() {
            for (i, &bid) in bindings
                .vertex_buffers
                .iter()
                .take(MAX_VERTEX_BUFFERS)
                .enumerate()
            {
                if let Some(buf) = self.buffers.get_mut(bid.raw()) {
                    if let Some(dyn_buf) = buf.dynamic.as_mut() {
                        if let Some((_, seq)) = dyn_buf.slots[dyn_buf.cursor].as_mut() {
                            *seq = self.frame_seq;
                        }
                    }
                    if buf.buffer != vk::Buffer::null() {
                        let extra = bindings.vertex_offsets.get(i).copied().unwrap_or(0) as u64;
                        let bufs = [buf.buffer];
                        let offs = [buf.offset + extra];
                        unsafe {
                            self.device
                                .cmd_bind_vertex_buffers(cmd, i as u32, &bufs, &offs);
                        }
                    }
                }
            }
        }
        if let Some((ibo_id, idx_ty, extra_off)) = bindings.index_buffer {
            if let Some(buf) = self.buffers.get_mut(ibo_id.raw()) {
                if let Some(dyn_buf) = buf.dynamic.as_mut() {
                    if let Some((_, seq)) = dyn_buf.slots[dyn_buf.cursor].as_mut() {
                        *seq = self.frame_seq;
                    }
                }
                if buf.buffer != vk::Buffer::null() {
                    let vk_ty = match idx_ty {
                        IndexType::U16 => vk::IndexType::UINT16,
                        IndexType::U32 => vk::IndexType::UINT32,
                    };
                    unsafe {
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            buf.buffer,
                            buf.offset + extra_off as u64,
                            vk_ty,
                        );
                    }
                }
            }
        }
        if !bindings.textures.is_empty() {
            let mut key = [self.dummy_tex.raw(); MAX_TEXTURE_SLOTS];
            for (i, &tid) in bindings.textures.iter().take(MAX_TEXTURE_SLOTS).enumerate() {
                if tid.is_valid() && self.textures.get(tid.raw()).is_some() {
                    key[i] = tid.raw();
                }
            }
            if self.bound_tex_key != Some(key) {
                if let Some(set) = self.get_or_alloc_tex_set(key) {
                    unsafe {
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_layout,
                            1,
                            &[set],
                            &[],
                        );
                    }
                    self.bound_tex_key = Some(key);
                }
            }
        }
    }

    fn get_or_alloc_tex_set(&mut self, key: [u32; MAX_TEXTURE_SLOTS]) -> Option<vk::DescriptorSet> {
        if let Some(&set) = self.tex_desc_cache.get(&key) {
            return Some(set);
        }
        if self.tex_desc_cache.len() >= (TEX_DESC_POOL_CAPACITY as usize).saturating_sub(16) {
            // Note: resetting while mid-frame is unsafe; caller will stay within 2048 unique sets
            // in normal usage. Avoid UB by returning None if pool is exhausted mid-frame.
            return None;
        }
        let layouts = [self.tex_set_layout];
        let set = unsafe {
            self.device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.tex_desc_pool)
                        .set_layouts(&layouts),
                )
                .ok()?[0]
        };
        let mut img_infos = [vk::DescriptorImageInfo::default(); MAX_TEXTURE_SLOTS];
        let mut samp_infos = [vk::DescriptorImageInfo::default(); MAX_TEXTURE_SLOTS];
        for i in 0..MAX_TEXTURE_SLOTS {
            let t = self
                .textures
                .get(key[i])
                .or_else(|| self.textures.get(self.dummy_tex.raw()))?;
            img_infos[i] = vk::DescriptorImageInfo::default()
                .image_view(t.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            samp_infos[i] = vk::DescriptorImageInfo::default().sampler(t.sampler);
        }
        let mut writes = Vec::with_capacity(MAX_TEXTURE_SLOTS * 2);
        for i in 0..MAX_TEXTURE_SLOTS {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding((i * 2) as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_infos[i..i + 1]),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding((i * 2 + 1) as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_infos[i..i + 1]),
            );
        }
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }
        self.tex_desc_cache.insert(key, set);
        Some(set)
    }

    pub fn set_uniforms(&mut self, slot: usize, bytes: &[u8]) {
        if self.active_pass.as_ref().is_none_or(|p| p.skipped) || bytes.len() > self.ubo_range {
            return;
        }
        let f = &mut self.frames[self.frame];
        let off = align_up(f.ubo_chunk.offset, self.ubo_align);
        if off + self.ubo_range > f.ubo_chunk.capacity {
            return;
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), f.ubo_chunk.ptr.add(off), bytes.len());
        }
        f.ubo_chunk.offset = off + align_up(bytes.len(), self.ubo_align);
        self.ubo_offsets[slot] = off as u32;
        self.ubo_dirty = true;
    }

    fn flush_descriptors(&mut self) {
        if !self.ubo_dirty {
            return;
        }
        let f = &self.frames[self.frame];
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                f.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[f.ubo_set],
                &self.ubo_offsets,
            );
        }
        self.ubo_dirty = false;
    }

    pub fn draw(&mut self, first_vertex: u32, vertex_count: u32, instance_count: u32) {
        if self.active_pass.as_ref().is_none_or(|p| p.skipped) || self.bound_pipeline.is_none() {
            return;
        }
        self.flush_descriptors();
        let cmd = self.frames[self.frame].cmd;
        unsafe {
            self.device
                .cmd_draw(cmd, vertex_count, instance_count.max(1), first_vertex, 0);
        }
    }

    pub fn draw_indexed(&mut self, first_index: u32, index_count: u32, instance_count: u32) {
        if self.active_pass.as_ref().is_none_or(|p| p.skipped) || self.bound_pipeline.is_none() {
            return;
        }
        self.flush_descriptors();
        let cmd = self.frames[self.frame].cmd;
        unsafe {
            self.device.cmd_draw_indexed(
                cmd,
                index_count,
                instance_count.max(1),
                first_index,
                0,
                0,
            );
        }
    }

    pub fn end_pass(&mut self) {
        let Some(pass) = self.active_pass.take() else {
            return;
        };
        if pass.skipped {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        unsafe {
            self.device.cmd_end_rendering(cmd);
        }
        if let Some(rt_id) = pass.target {
            if pass.color_store == StoreOp::Store {
                if let Some(rt) = self.targets.get(rt_id.raw()) {
                    if let Some(t) = self.textures.get_mut(rt.color_tex_id.raw()) {
                        transition_image(
                            &self.device,
                            cmd,
                            t.image,
                            vk::ImageAspectFlags::COLOR,
                            0,
                            1,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        );
                        t.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                    }
                }
            }
        }
    }

    pub fn read_target_rgba(&mut self, target: RenderTargetId) -> Result<Vec<u8>, String> {
        if self.frame_recording {
            self.commit();
        }
        unsafe {
            self.device
                .queue_wait_idle(self.queue)
                .map_err(|e| format!("queue_wait_idle failed: {e}"))?;
        }
        let rt = self
            .targets
            .get(target.raw())
            .ok_or_else(|| "invalid RenderTargetId".to_string())?;
        let w = rt.width;
        let h = rt.height;
        let tex_id = rt.color_tex_id;
        let (image, old_layout) = {
            let t = self.textures.get(tex_id.raw()).unwrap();
            (t.image, t.layout)
        };
        let byte_len = (w as usize) * (h as usize) * 4;
        let staging = create_mapped_chunk(
            &self.instance,
            self.phys,
            &self.device,
            vk::BufferUsageFlags::TRANSFER_DST,
            byte_len,
        )?;
        let res = self.run_immediate(|dev, cmd| {
            transition_image(
                dev,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                old_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                })];
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &region,
                );
            }
            transition_image(
                dev,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        });
        let mut out = vec![0u8; byte_len];
        if res.is_ok() {
            unsafe {
                ptr::copy_nonoverlapping(staging.ptr, out.as_mut_ptr(), byte_len);
            }
            if let Some(t) = self.textures.get_mut(tex_id.raw()) {
                t.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
        }
        destroy_mapped_chunk(&self.device, staging);
        res.map(|()| out)
    }

    pub fn commit(&mut self) {
        if !self.frame_recording {
            return;
        }
        let cmd = self.frames[self.frame].cmd;
        let fence = self.frames[self.frame].fence;
        let img_avail = self.frames[self.frame].image_available;
        let render_done = self.frames[self.frame].render_finished;

        let acquired = if let Some(sc) = &mut self.swapchain {
            if let Some(idx) = sc.acquired_index.take() {
                let i = idx as usize;
                if sc.layouts[i] != vk::ImageLayout::PRESENT_SRC_KHR {
                    transition_image(
                        &self.device,
                        cmd,
                        sc.images[i],
                        vk::ImageAspectFlags::COLOR,
                        0,
                        1,
                        sc.layouts[i],
                        vk::ImageLayout::PRESENT_SRC_KHR,
                    );
                    sc.layouts[i] = vk::ImageLayout::PRESENT_SRC_KHR;
                }
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };

        unsafe {
            let _ = self.device.end_command_buffer(cmd);
            let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let wait_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(img_avail)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
            let sig_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(render_done)
                .stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)];
            let mut submit = vk::SubmitInfo2::default().command_buffer_infos(&cmd_info);
            if acquired.is_some() {
                submit = submit
                    .wait_semaphore_infos(&wait_info)
                    .signal_semaphore_infos(&sig_info);
            }
            let _ = self.device.queue_submit2(self.queue, &[submit], fence);

            if let (Some(idx), Some(sc)) = (acquired, &mut self.swapchain) {
                let swapchains = [sc.handle];
                let indices = [idx];
                let waits = [render_done];
                let present = vk::PresentInfoKHR::default()
                    .wait_semaphores(&waits)
                    .swapchains(&swapchains)
                    .image_indices(&indices);
                match sc.loader.queue_present(self.queue, &present) {
                    Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => sc.dirty = true,
                    _ => {}
                }
            }
        }

        self.frame_recording = false;
        self.frame = (self.frame + 1) % FRAMES_IN_FLIGHT;
        self.frame_seq = self.frame_seq.wrapping_add(1);
        if self.tex_desc_cache.len() >= (TEX_DESC_POOL_CAPACITY as usize) * 3 / 4 {
            unsafe {
                let _ = self.device.device_wait_idle();
                let _ = self.device.reset_descriptor_pool(
                    self.tex_desc_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                );
            }
            self.tex_desc_cache.clear();
            self.bound_tex_key = None;
        }
    }
}

impl Drop for VkBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for p in self.pipelines.drain_all() {
                self.device.destroy_pipeline(p.rt_pipeline, None);
                if let Some(sp) = p.swap_pipeline {
                    self.device.destroy_pipeline(sp, None);
                }
            }
            for s in self.shaders.drain_all() {
                self.device.destroy_shader_module(s.vert, None);
                self.device.destroy_shader_module(s.frag, None);
            }
            for rt in self.targets.drain_all() {
                if let Some((img, view, mem, _)) = rt.depth {
                    self.device.destroy_image_view(view, None);
                    self.device.destroy_image(img, None);
                    self.device.free_memory(mem, None);
                }
            }
            for t in self.textures.drain_all() {
                self.device.destroy_image_view(t.view, None);
                self.device.destroy_image(t.image, None);
                self.device.free_memory(t.memory, None);
            }
            for b in self.buffers.drain_all() {
                if let Some(mem) = b.memory {
                    self.device.destroy_buffer(b.buffer, None);
                    self.device.free_memory(mem, None);
                }
                if let Some(dyn_buf) = b.dynamic {
                    for (chunk, _) in dyn_buf.slots.into_iter().flatten() {
                        destroy_mapped_chunk(&self.device, chunk);
                    }
                }
            }
            for (_, samp) in self.samplers.drain(..) {
                self.device.destroy_sampler(samp, None);
            }
            for mut f in self.frames.drain(..) {
                f.garbage.drain(&self.device);
                f.upload.destroy(&self.device);
                destroy_mapped_chunk(&self.device, f.ubo_chunk);
                self.device.destroy_semaphore(f.image_available, None);
                self.device.destroy_semaphore(f.render_finished, None);
                self.device.destroy_fence(f.fence, None);
                self.device.destroy_command_pool(f.cmd_pool, None);
            }
            if let Some(sc) = self.swapchain.take() {
                destroy_swapchain_views_and_depth(&self.device, &sc);
                sc.loader.destroy_swapchain(sc.handle, None);
                sc.surface_loader.destroy_surface(sc.surface, None);
            }
            self.device
                .destroy_descriptor_pool(self.ubo_desc_pool, None);
            self.device
                .destroy_descriptor_pool(self.tex_desc_pool, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.ubo_set_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.tex_set_layout, None);
            self.device.destroy_command_pool(self.imm_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_instance(extra_exts: &[CString]) -> Result<(ash::Entry, ash::Instance), String> {
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| format!("failed to load libvulkan dynamically: {e}"))?;
    let app_name = c"game-kit";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .engine_name(app_name)
        .api_version(vk::API_VERSION_1_3);
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut exts: Vec<*const std::os::raw::c_char> =
        extra_exts.iter().map(|c| c.as_ptr()).collect();
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut flags = vk::InstanceCreateFlags::empty();
    #[cfg(target_os = "macos")]
    {
        if let Ok(avail) = unsafe { entry.enumerate_instance_extension_properties(None) } {
            let port = ash::khr::portability_enumeration::NAME;
            if avail
                .iter()
                .any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == port)
            {
                exts.push(port.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
        }
    }
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .flags(flags);
    let instance = unsafe {
        entry
            .create_instance(&info, None)
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?
    };
    Ok((entry, instance))
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface: Option<(&khr_surface::Instance, vk::SurfaceKHR)>,
) -> Result<
    (
        vk::PhysicalDevice,
        u32,
        vk::PhysicalDeviceProperties,
        vk::PhysicalDeviceFeatures,
    ),
    String,
> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
    let mut best: Option<(
        u32,
        vk::PhysicalDevice,
        u32,
        vk::PhysicalDeviceProperties,
        vk::PhysicalDeviceFeatures,
    )> = None;
    for phys in devices {
        let props = unsafe { instance.get_physical_device_properties(phys) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk13);
        unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
        let feats = feats2.features;
        if vk13.dynamic_rendering != vk::TRUE || vk13.synchronization2 != vk::TRUE {
            continue;
        }
        let qprops = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let mut chosen_q = None;
        for (idx, qp) in qprops.iter().enumerate() {
            if !qp.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                continue;
            }
            if let Some((sl, surf)) = surface {
                let ok = unsafe {
                    sl.get_physical_device_surface_support(phys, idx as u32, surf)
                        .unwrap_or(false)
                };
                if !ok {
                    continue;
                }
            }
            chosen_q = Some(idx as u32);
            break;
        }
        let Some(qf) = chosen_q else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 40,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 30,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 20,
            vk::PhysicalDeviceType::CPU => 10,
            _ => 1,
        };
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, phys, qf, props, feats));
        }
    }
    best.map(|(_, p, q, pr, f)| (p, q, pr, f)).ok_or_else(|| {
        "no Vulkan 1.3 device with dynamic_rendering + synchronization2 found".into()
    })
}

fn pick_depth_format(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
) -> Result<vk::Format, String> {
    for fmt in [
        vk::Format::D32_SFLOAT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::X8_D24_UNORM_PACK32,
        vk::Format::D16_UNORM,
    ] {
        let props = unsafe { instance.get_physical_device_format_properties(phys, fmt) };
        if props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Ok(fmt);
        }
    }
    Err("no supported Vulkan depth attachment format found".into())
}

fn depth_aspect(fmt: vk::Format) -> vk::ImageAspectFlags {
    if fmt == vk::Format::D24_UNORM_S8_UINT {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

fn find_memory_type(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let props = unsafe { instance.get_physical_device_memory_properties(phys) };
    for i in 0..props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Ok(i);
        }
    }
    Err(format!(
        "no matching Vulkan memory type for flags {:#x}",
        required.as_raw()
    ))
}

fn create_buffer_with_mem(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    let buf = unsafe {
        device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("vkCreateBuffer failed: {e}"))?
    };
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_ty = match find_memory_type(instance, phys, req.memory_type_bits, props) {
        Ok(i) => i,
        Err(e) => {
            unsafe { device.destroy_buffer(buf, None) };
            return Err(e);
        }
    };
    let mem = match unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_ty),
            None,
        )
    } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_buffer(buf, None) };
            return Err(format!("vkAllocateMemory(buf) failed: {e}"));
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buf, mem, 0) } {
        unsafe {
            device.destroy_buffer(buf, None);
            device.free_memory(mem, None);
        }
        return Err(format!("vkBindBufferMemory failed: {e}"));
    }
    Ok((buf, mem))
}

fn create_mapped_chunk(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    usage: vk::BufferUsageFlags,
    capacity: usize,
) -> Result<MappedChunk, String> {
    let cap = capacity.max(256);
    let (buffer, memory) = create_buffer_with_mem(
        instance,
        phys,
        device,
        cap as u64,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let ptr = match unsafe { device.map_memory(memory, 0, cap as u64, vk::MemoryMapFlags::empty()) }
    {
        Ok(p) => p as *mut u8,
        Err(e) => {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(format!("vkMapMemory failed: {e}"));
        }
    };
    Ok(MappedChunk {
        buffer,
        memory,
        ptr,
        capacity: cap,
        offset: 0,
    })
}

fn destroy_mapped_chunk(device: &ash::Device, chunk: MappedChunk) {
    unsafe {
        device.unmap_memory(chunk.memory);
        device.destroy_buffer(chunk.buffer, None);
        device.free_memory(chunk.memory, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn create_image_2d(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let image = unsafe {
        device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mip_levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("vkCreateImage failed: {e}"))?
    };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_ty = match find_memory_type(
        instance,
        phys,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ) {
        Ok(i) => i,
        Err(e) => {
            unsafe { device.destroy_image(image, None) };
            return Err(e);
        }
    };
    let mem = match unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_ty),
            None,
        )
    } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_image(image, None) };
            return Err(format!("vkAllocateMemory(img) failed: {e}"));
        }
    };
    if let Err(e) = unsafe { device.bind_image_memory(image, mem, 0) } {
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(mem, None);
        }
        return Err(format!("vkBindImageMemory failed: {e}"));
    }
    let view = match unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    } {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(mem, None);
            }
            return Err(format!("vkCreateImageView failed: {e}"));
        }
    };
    Ok((image, mem, view))
}

#[allow(clippy::too_many_arguments)]
fn transition_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    base_mip: u32,
    level_count: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) {
    if old_layout == new_layout {
        return;
    }
    let (src_stage, src_access) = match old_layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    let (dst_stage, dst_access) = match new_layout {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::VERTEX_SHADER,
            vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::PRESENT_SRC_KHR => (
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::empty(),
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: base_mip,
            level_count,
            base_array_layer: 0,
            layer_count: 1,
        })];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

fn can_blit_linear(instance: &ash::Instance, phys: vk::PhysicalDevice, fmt: vk::Format) -> bool {
    let props = unsafe { instance.get_physical_device_format_properties(phys, fmt) };
    let need = vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags::BLIT_SRC
        | vk::FormatFeatureFlags::BLIT_DST;
    props.optimal_tiling_features.contains(need)
}

fn generate_mipmaps_cmd(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    width: u32,
    height: u32,
    mip_levels: u32,
) {
    let mut mw = width as i32;
    let mut mh = height as i32;
    for i in 1..mip_levels {
        transition_image(
            device,
            cmd,
            image,
            vk::ImageAspectFlags::COLOR,
            i - 1,
            1,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        let nw = (mw / 2).max(1);
        let nh = (mh / 2).max(1);
        let blit = [vk::ImageBlit {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i - 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D { x: mw, y: mh, z: 1 },
            ],
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D { x: nw, y: nh, z: 1 },
            ],
        }];
        unsafe {
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::LINEAR,
            );
        }
        transition_image(
            device,
            cmd,
            image,
            vk::ImageAspectFlags::COLOR,
            i - 1,
            1,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        mw = nw;
        mh = nh;
    }
    transition_image(
        device,
        cmd,
        image,
        vk::ImageAspectFlags::COLOR,
        mip_levels - 1,
        1,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
}

#[allow(clippy::too_many_arguments)]
fn build_swapchain(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    surface_loader: khr_surface::Instance,
    surface: vk::SurfaceKHR,
    loader: khr_swapchain::Device,
    depth_format: vk::Format,
    width: u32,
    height: u32,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainState, String> {
    let caps = unsafe { surface_loader.get_physical_device_surface_capabilities(phys, surface) }
        .map_err(|e| format!("surface caps failed: {e}"))?;
    let formats = unsafe { surface_loader.get_physical_device_surface_formats(phys, surface) }
        .map_err(|e| format!("surface formats failed: {e}"))?;
    let surf_fmt = formats
        .iter()
        .copied()
        .find(|f| f.format == vk::Format::R8G8B8A8_UNORM)
        .or_else(|| {
            formats
                .iter()
                .copied()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
        })
        .unwrap_or(formats[0]);
    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    let mut img_count = caps.min_image_count.max(2) + 1;
    if caps.max_image_count > 0 {
        img_count = img_count.min(caps.max_image_count);
    }
    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(img_count)
        .image_format(surf_fmt.format)
        .image_color_space(surf_fmt.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true)
        .old_swapchain(old_swapchain);
    let handle = unsafe { loader.create_swapchain(&info, None) }
        .map_err(|e| format!("vkCreateSwapchainKHR failed: {e}"))?;
    let images = unsafe { loader.get_swapchain_images(handle) }
        .map_err(|e| format!("get_swapchain_images failed: {e}"))?;
    let mut views = Vec::with_capacity(images.len());
    for &img in &images {
        let v = unsafe {
            device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(surf_fmt.format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
                .map_err(|e| format!("swapchain image view failed: {e}"))?
        };
        views.push(v);
    }
    let layouts = vec![vk::ImageLayout::UNDEFINED; images.len()];
    let (depth_image, depth_mem, depth_view) = create_image_2d(
        instance,
        phys,
        device,
        extent.width.max(1),
        extent.height.max(1),
        1,
        depth_format,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageAspectFlags::DEPTH,
    )?;
    Ok(SwapchainState {
        surface_loader,
        surface,
        loader,
        handle,
        format: surf_fmt.format,
        extent,
        images,
        views,
        layouts,
        depth_image,
        depth_view,
        depth_mem,
        depth_layout: vk::ImageLayout::UNDEFINED,
        acquired_index: None,
        dirty: false,
    })
}

fn destroy_swapchain_views_and_depth(device: &ash::Device, sc: &SwapchainState) {
    unsafe {
        device.destroy_image_view(sc.depth_view, None);
        device.destroy_image(sc.depth_image, None);
        device.free_memory(sc.depth_mem, None);
        for &v in &sc.views {
            device.destroy_image_view(v, None);
        }
    }
}

fn build_graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    shader: &VkShaderEntry,
    desc: &PipelineDesc<'_>,
    color_format: vk::Format,
    depth_format: vk::Format,
    supports_wireframe: bool,
) -> Result<vk::Pipeline, String> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader.vert)
            .name(&shader.entry_vert),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader.frag)
            .name(&shader.entry_frag),
    ];
    let mut bindings = Vec::with_capacity(desc.vertex_buffers.len());
    let mut attrs = Vec::new();
    for (slot, vb) in desc.vertex_buffers.iter().enumerate() {
        bindings.push(
            vk::VertexInputBindingDescription::default()
                .binding(slot as u32)
                .stride(vb.stride)
                .input_rate(match vb.step {
                    VertexStep::PerVertex => vk::VertexInputRate::VERTEX,
                    VertexStep::PerInstance => vk::VertexInputRate::INSTANCE,
                }),
        );
        for a in vb.attrs {
            attrs.push(
                vk::VertexInputAttributeDescription::default()
                    .binding(slot as u32)
                    .location(a.location)
                    .offset(a.offset)
                    .format(vk_vertex_format(a.format)),
            );
        }
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(match desc.primitive {
            Primitive::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            Primitive::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Primitive::Lines => vk::PrimitiveTopology::LINE_LIST,
            Primitive::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            Primitive::Points => vk::PrimitiveTopology::POINT_LIST,
        });
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(match (desc.fill, supports_wireframe) {
            (FillMode::Line, true) => vk::PolygonMode::LINE,
            _ => vk::PolygonMode::FILL,
        })
        .cull_mode(match desc.cull {
            CullMode::None => vk::CullModeFlags::NONE,
            CullMode::Front => vk::CullModeFlags::FRONT,
            CullMode::Back => vk::CullModeFlags::BACK,
        })
        .front_face(match desc.front_face {
            FrontFace::Ccw => vk::FrontFace::COUNTER_CLOCKWISE,
            FrontFace::Cw => vk::FrontFace::CLOCKWISE,
        })
        .line_width(1.0);
    if let Some(po) = desc.polygon_offset {
        raster = raster
            .depth_bias_enable(true)
            .depth_bias_slope_factor(po.factor)
            .depth_bias_constant_factor(po.units);
    }
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth.test && desc.has_depth_attachment)
        .depth_write_enable(desc.depth.write && desc.has_depth_attachment)
        .depth_compare_op(vk_compare(desc.depth.compare));
    let mut blend_att =
        vk::PipelineColorBlendAttachmentState::default().color_write_mask(if desc.color_write {
            vk::ColorComponentFlags::RGBA
        } else {
            vk::ColorComponentFlags::empty()
        });
    if let Some(b) = desc.blend {
        blend_att = blend_att
            .blend_enable(true)
            .src_color_blend_factor(vk_blend_factor(b.src_rgb))
            .dst_color_blend_factor(vk_blend_factor(b.dst_rgb))
            .color_blend_op(vk_blend_op(b.op_rgb))
            .src_alpha_blend_factor(vk_blend_factor(b.src_alpha))
            .dst_alpha_blend_factor(vk_blend_factor(b.dst_alpha))
            .alpha_blend_op(vk_blend_op(b.op_alpha));
    }
    let blend_atts = [blend_att];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [color_format];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    if desc.has_depth_attachment {
        rendering = rendering.depth_attachment_format(depth_format);
    }
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering)];
    let pipes = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines({}) failed: {e}", desc.label))?;
    Ok(pipes[0])
}

#[allow(clippy::manual_is_multiple_of)]
fn bytes_to_u32_le(bytes: &[u8], label: &str) -> Result<Vec<u32>, String> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(format!(
            "{label}: length {} is not a positive multiple of 4",
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn vk_texture_format(fmt: TextureFormat) -> vk::Format {
    match fmt {
        TextureFormat::Rgba8 => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgb565 => vk::Format::R5G6B5_UNORM_PACK16,
        TextureFormat::R8 => vk::Format::R8_UNORM,
        TextureFormat::Etc2Rgb8 => vk::Format::ETC2_R8G8B8_UNORM_BLOCK,
        TextureFormat::Etc2Rgba8 => vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK,
    }
}

fn vk_filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

fn vk_wrap(w: Wrap) -> vk::SamplerAddressMode {
    match w {
        Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
        Wrap::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        Wrap::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
    }
}

fn vk_vertex_format(f: VertexFormat) -> vk::Format {
    match f {
        VertexFormat::Float => vk::Format::R32_SFLOAT,
        VertexFormat::Float2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexFormat::UByte4Norm => vk::Format::R8G8B8A8_UNORM,
        VertexFormat::UByte4 => vk::Format::R8G8B8A8_UINT,
        VertexFormat::Short2Norm => vk::Format::R16G16_SNORM,
        VertexFormat::Short4Norm => vk::Format::R16G16B16A16_SNORM,
        VertexFormat::Int => vk::Format::R32_SINT,
        VertexFormat::Int2 => vk::Format::R32G32_SINT,
        VertexFormat::Int4 => vk::Format::R32G32B32A32_SINT,
        VertexFormat::UInt => vk::Format::R32_UINT,
    }
}

fn vk_compare(c: Compare) -> vk::CompareOp {
    match c {
        Compare::Never => vk::CompareOp::NEVER,
        Compare::Less => vk::CompareOp::LESS,
        Compare::Equal => vk::CompareOp::EQUAL,
        Compare::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        Compare::Greater => vk::CompareOp::GREATER,
        Compare::NotEqual => vk::CompareOp::NOT_EQUAL,
        Compare::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        Compare::Always => vk::CompareOp::ALWAYS,
    }
}

fn vk_blend_factor(f: BlendFactor) -> vk::BlendFactor {
    match f {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
    }
}

fn vk_blend_op(o: BlendOp) -> vk::BlendOp {
    match o {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}
