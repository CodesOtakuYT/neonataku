use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::mem;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::math::{
    Mat4, mat4_mul, mat4_perspective_infinite_reverse_z, mat4_rotation_x, mat4_rotation_y,
    mat4_translation,
};
use crate::observability::{
    FrameTelemetry, GpuObservability, PresentScanoutSample, qpc_frequency, qpc_now,
};
use crate::texture::{ProceduralTexture, generate_pbr_texture_set};

const TASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cube.task.spv"));
const MESH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cube.mesh.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cube.frag.spv"));

const FRAMES_IN_FLIGHT: usize = 2;
const CLEAR_COLOR: [f32; 4] = [0.025, 0.03, 0.055, 1.0];
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const CAMERA_Z: f32 = 2.8;
const SHADER_CACHE_DIR: &str = ".shader_cache";

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub _pad0: f32,
    pub normal: [f32; 3],
    pub _pad1: f32,
    pub tangent: [f32; 3],
    pub _pad2: f32,
    pub uv: [f32; 2],
    pub _pad3: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Meshlet {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub triangle_offset: u32,
    pub triangle_count: u32,
    pub bound_center_radius: [f32; 4],
    pub cone_axis_cutoff: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FramePushConstants {
    mvp: Mat4,
    model: Mat4,
    vertices_bda: u64,
    meshlets_bda: u64,
    tri_indices_bda: u64,
    meshlet_count: u32,
    time: f32,
    albedo_desc_idx: u32,
    arm_desc_idx: u32,
    normal_desc_idx: u32,
    sampler_desc_idx: u32,
}

/// GPU-driven indirect command sequence executed by `VK_EXT_device_generated_commands`:
///   Token 0 (`PUSH_DATA`):       updates 176 B `FramePushConstants` directly from GPU memory
///   Token 1 (`DRAW_MESH_TASKS`): dispatches `VkDrawMeshTasksIndirectCommandEXT` (Task -> Mesh -> Fragment)
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DgcMeshDrawCommand {
    push_data: FramePushConstants,
    dispatch: [u32; 3],
    _pad: u32,
}

const fn make_face(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    tangent: [f32; 3],
    color: [f32; 4],
) -> [Vertex; 4] {
    [
        Vertex {
            position: p0,
            _pad0: 0.0,
            normal,
            _pad1: 0.0,
            tangent,
            _pad2: 0.0,
            uv: [0.0, 1.0],
            _pad3: [0.0, 0.0],
            color,
        },
        Vertex {
            position: p1,
            _pad0: 0.0,
            normal,
            _pad1: 0.0,
            tangent,
            _pad2: 0.0,
            uv: [1.0, 1.0],
            _pad3: [0.0, 0.0],
            color,
        },
        Vertex {
            position: p2,
            _pad0: 0.0,
            normal,
            _pad1: 0.0,
            tangent,
            _pad2: 0.0,
            uv: [1.0, 0.0],
            _pad3: [0.0, 0.0],
            color,
        },
        Vertex {
            position: p3,
            _pad0: 0.0,
            normal,
            _pad1: 0.0,
            tangent,
            _pad2: 0.0,
            uv: [0.0, 0.0],
            _pad3: [0.0, 0.0],
            color,
        },
    ]
}

fn cube_vertices() -> [Vertex; 24] {
    const H: f32 = 0.58;
    let faces = [
        // +Z Front (coral)
        make_face(
            [-H, -H, H],
            [H, -H, H],
            [H, H, H],
            [-H, H, H],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.42, 0.52, 1.0],
        ),
        // -Z Back (mint)
        make_face(
            [H, -H, -H],
            [-H, -H, -H],
            [-H, H, -H],
            [H, H, -H],
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.24, 0.96, 0.74, 1.0],
        ),
        // +X Right (electric blue)
        make_face(
            [H, -H, H],
            [H, -H, -H],
            [H, H, -H],
            [H, H, H],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.36, 0.62, 1.0, 1.0],
        ),
        // -X Left (amber gold)
        make_face(
            [-H, -H, -H],
            [-H, -H, H],
            [-H, H, H],
            [-H, H, -H],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.80, 0.30, 1.0],
        ),
        // +Y Top (violet)
        make_face(
            [-H, H, H],
            [H, H, H],
            [H, H, -H],
            [-H, H, -H],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.78, 0.48, 1.0, 1.0],
        ),
        // -Y Bottom (cyan)
        make_face(
            [-H, -H, -H],
            [H, -H, -H],
            [H, -H, H],
            [-H, -H, H],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.22, 0.90, 1.0, 1.0],
        ),
    ];

    let mut out = [faces[0][0]; 24];
    for (f, quad) in faces.iter().enumerate() {
        out[f * 4..f * 4 + 4].copy_from_slice(quad);
    }
    out
}

/// 6 cube face meshlets with object-space centers & outward normal cones for GPU Task-shader culling.
const CUBE_MESHLETS: [Meshlet; 6] = {
    const H: f32 = 0.58;
    const R: f32 = 0.8203; // H * sqrt(2)
    const CUTOFF: f32 = -0.001; // Exact planar backface cull threshold with grazing epsilon
    [
        Meshlet {
            vertex_offset: 0,
            vertex_count: 4,
            triangle_offset: 0,
            triangle_count: 2,
            bound_center_radius: [0.0, 0.0, H, R],
            cone_axis_cutoff: [0.0, 0.0, 1.0, CUTOFF],
        },
        Meshlet {
            vertex_offset: 4,
            vertex_count: 4,
            triangle_offset: 6,
            triangle_count: 2,
            bound_center_radius: [0.0, 0.0, -H, R],
            cone_axis_cutoff: [0.0, 0.0, -1.0, CUTOFF],
        },
        Meshlet {
            vertex_offset: 8,
            vertex_count: 4,
            triangle_offset: 12,
            triangle_count: 2,
            bound_center_radius: [H, 0.0, 0.0, R],
            cone_axis_cutoff: [1.0, 0.0, 0.0, CUTOFF],
        },
        Meshlet {
            vertex_offset: 12,
            vertex_count: 4,
            triangle_offset: 18,
            triangle_count: 2,
            bound_center_radius: [-H, 0.0, 0.0, R],
            cone_axis_cutoff: [-1.0, 0.0, 0.0, CUTOFF],
        },
        Meshlet {
            vertex_offset: 16,
            vertex_count: 4,
            triangle_offset: 24,
            triangle_count: 2,
            bound_center_radius: [0.0, H, 0.0, R],
            cone_axis_cutoff: [0.0, 1.0, 0.0, CUTOFF],
        },
        Meshlet {
            vertex_offset: 20,
            vertex_count: 4,
            triangle_offset: 30,
            triangle_count: 2,
            bound_center_radius: [0.0, -H, 0.0, R],
            cone_axis_cutoff: [0.0, -1.0, 0.0, CUTOFF],
        },
    ]
};

/// Packed 8-bit meshlet-local triangle indices (3 bytes per triangle, read directly via `uint8_t*` BDA).
const CUBE_MESHLET_INDICES_U8: [u8; 36] = [
    0, 1, 2, 0, 2, 3, // Front
    0, 1, 2, 0, 2, 3, // Back
    0, 1, 2, 0, 2, 3, // Right
    0, 1, 2, 0, 2, 3, // Left
    0, 1, 2, 0, 2, 3, // Top
    0, 1, 2, 0, 2, 3, // Bottom
];

#[inline]
fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        value
    } else {
        (value + alignment - 1) & !(alignment - 1)
    }
}

fn fnv1a_hash(chunks: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in chunks {
        for &byte in *chunk {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn build_cube_push_constants(
    time: f32,
    aspect: f32,
    yaw: f32,
    pitch: f32,
    arena: &HostBdaArena,
    heaps: &DescriptorHeaps,
) -> FramePushConstants {
    let model = mat4_mul(mat4_rotation_y(yaw), mat4_rotation_x(pitch));
    let view = mat4_translation(0.0, 0.0, -CAMERA_Z);
    let proj = mat4_perspective_infinite_reverse_z(50.0f32.to_radians(), aspect, 0.1);
    let mvp = mat4_mul(proj, mat4_mul(view, model));
    FramePushConstants {
        mvp,
        model,
        vertices_bda: arena.vertices.device_address,
        meshlets_bda: arena.meshlets.device_address,
        tri_indices_bda: arena.tri_indices.device_address,
        meshlet_count: CUBE_MESHLETS.len() as u32,
        time,
        albedo_desc_idx: heaps.albedo_desc_idx,
        arm_desc_idx: heaps.arm_desc_idx,
        normal_desc_idx: heaps.normal_desc_idx,
        sampler_desc_idx: heaps.sampler_desc_idx,
    }
}

/// Core Vulkan 1.4 device functions loaded directly from the Vulkan 1.4 device table:
/// - `hostImageCopy`: `vkTransitionImageLayout`, `vkCopyMemoryToImage`, `vkCopyImageToMemory`
/// - `mapMemory2`: `vkMapMemory2`, `vkUnmapMemory2`
struct Vulkan14DeviceFn {
    transition_image_layout: vk::PFN_vkTransitionImageLayout,
    copy_memory_to_image: vk::PFN_vkCopyMemoryToImage,
    copy_image_to_memory: vk::PFN_vkCopyImageToMemory,
    map_memory2: vk::PFN_vkMapMemory2,
    unmap_memory2: vk::PFN_vkUnmapMemory2,
}

impl Vulkan14DeviceFn {
    unsafe fn load(instance: &Instance, device: &Device) -> Result<Self, String> {
        let load_fn = |name: &CStr| -> Result<*const c_void, String> {
            let ptr = unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
            let raw = unsafe { mem::transmute::<vk::PFN_vkVoidFunction, *const c_void>(ptr) };
            if raw.is_null() {
                Err(format!(
                    "Failed to load Vulkan 1.4 core function {}",
                    name.to_string_lossy()
                ))
            } else {
                Ok(raw)
            }
        };

        Ok(Self {
            transition_image_layout: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkTransitionImageLayout>(load_fn(
                    c"vkTransitionImageLayout",
                )?)
            },
            copy_memory_to_image: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkCopyMemoryToImage>(load_fn(
                    c"vkCopyMemoryToImage",
                )?)
            },
            copy_image_to_memory: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkCopyImageToMemory>(load_fn(
                    c"vkCopyImageToMemory",
                )?)
            },
            map_memory2: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkMapMemory2>(load_fn(c"vkMapMemory2")?)
            },
            unmap_memory2: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkUnmapMemory2>(load_fn(
                    c"vkUnmapMemory2",
                )?)
            },
        })
    }

    unsafe fn transition_image_layout(
        &self,
        device: &Device,
        transitions: &[vk::HostImageLayoutTransitionInfo<'_>],
    ) -> Result<(), String> {
        let res = unsafe {
            (self.transition_image_layout)(
                device.handle(),
                transitions.len() as u32,
                transitions.as_ptr(),
            )
        };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkTransitionImageLayout failed: {res:?}"))
        }
    }

    unsafe fn copy_memory_to_image(
        &self,
        device: &Device,
        info: &vk::CopyMemoryToImageInfo<'_>,
    ) -> Result<(), String> {
        let res = unsafe { (self.copy_memory_to_image)(device.handle(), info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkCopyMemoryToImage failed: {res:?}"))
        }
    }

    unsafe fn copy_image_to_memory(
        &self,
        device: &Device,
        info: &vk::CopyImageToMemoryInfo<'_>,
    ) -> Result<(), String> {
        let res = unsafe { (self.copy_image_to_memory)(device.handle(), info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkCopyImageToMemory failed: {res:?}"))
        }
    }

    unsafe fn map_memory2(
        &self,
        device: &Device,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) -> Result<*mut c_void, String> {
        let map_info = vk::MemoryMapInfo::default()
            .memory(memory)
            .offset(offset)
            .size(size);
        let mut data: *mut c_void = ptr::null_mut();
        let res = unsafe { (self.map_memory2)(device.handle(), &map_info, &mut data) };
        if res == vk::Result::SUCCESS {
            Ok(data)
        } else {
            Err(format!("vkMapMemory2 failed: {res:?}"))
        }
    }

    unsafe fn unmap_memory2(
        &self,
        device: &Device,
        memory: vk::DeviceMemory,
    ) -> Result<(), String> {
        let unmap_info = vk::MemoryUnmapInfo::default().memory(memory);
        let res = unsafe { (self.unmap_memory2)(device.handle(), &unmap_info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkUnmapMemory2 failed: {res:?}"))
        }
    }
}

struct SubBuffer {
    buffer: vk::Buffer,
    device_address: vk::DeviceAddress,
}

/// Single suballocated host-visible BDA memory arena holding raw BDA meshlet geometry
/// (`vertices`, `meshlets`, `tri_indices`), `VK_EXT_descriptor_heap` image/sampler heaps,
/// and persistently-mapped per-frame `VK_EXT_device_generated_commands` indirect command streams.
struct HostBdaArena {
    memory: vk::DeviceMemory,
    vertices: SubBuffer,
    meshlets: SubBuffer,
    tri_indices: SubBuffer,
    resource_heap: SubBuffer,
    sampler_heap: SubBuffer,
    dgc_cmds: SubBuffer,
    dgc_cmds_mapped: *mut DgcMeshDrawCommand,
}

struct DgcState {
    layout: vk::IndirectCommandsLayoutEXT,
    preprocess_buffer: vk::Buffer,
    preprocess_memory: vk::DeviceMemory,
    preprocess_address: vk::DeviceAddress,
    preprocess_size: vk::DeviceSize,
}

struct TextureEntry {
    image: vk::Image,
    format: vk::Format,
    mip_levels: u32,
}

/// Single suballocated `DEVICE_LOCAL` memory arena holding all PBR textures (albedo, ARM, normal).
struct DeviceTextureArena {
    memory: vk::DeviceMemory,
    albedo: TextureEntry,
    arm: TextureEntry,
    normal: TextureEntry,
}

struct DepthTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

struct DescriptorHeaps {
    resource_bind_range: vk::DeviceAddressRangeEXT,
    resource_reserved_offset: vk::DeviceSize,
    resource_reserved_size: vk::DeviceSize,

    sampler_bind_range: vk::DeviceAddressRangeEXT,
    sampler_reserved_offset: vk::DeviceSize,
    sampler_reserved_size: vk::DeviceSize,

    albedo_desc_idx: u32,
    arm_desc_idx: u32,
    normal_desc_idx: u32,
    sampler_desc_idx: u32,
}

struct FrameSlot {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    acquire_semaphore: vk::Semaphore,
    present_semaphore: vk::Semaphore,
    present_fence: vk::Fence,
    present_fence_in_use: bool,
    timeline_value: u64,
    timestamp_pool: vk::QueryPool,
    has_timestamps: bool,
    submit_qpc: u64,
}

struct SwapchainState {
    handle: vk::SwapchainKHR,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    compatible_modes: Vec<vk::PresentModeKHR>,
    present_id2_active: bool,
    present_wait2_active: bool,
    present_timing_active: bool,
    present_timing_stages: vk::PresentStageFlagsEXT,
    present_timing_domain: vk::TimeDomainKHR,
    present_timing_domain_id: u64,
    display_refresh_hz: Option<f64>,
    last_scanout_ts: Option<u64>,
    images: Vec<vk::Image>,
    /// Created lazily on first acquire to satisfy `VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_KHR`.
    views: Vec<Option<vk::ImageView>>,
}

impl SwapchainState {
    fn ensure_view(&mut self, device: &Device, index: usize) -> Result<vk::ImageView, String> {
        if let Some(view) = self.views[index] {
            return Ok(view);
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.images[index])
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(self.format.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None) }
            .map_err(|e| format!("create_image_view(swapchain[{index}]) failed: {e:?}"))?;
        self.views[index] = Some(view);
        Ok(view)
    }
}

pub struct VulkanRenderer {
    _entry: Entry,
    instance: Instance,
    debug_utils_messenger: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    surface_loader: khr::surface::Instance,
    surface_caps2_loader: khr::get_surface_capabilities2::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: Device,
    v14_fn: Vulkan14DeviceFn,
    shader_object: ext::shader_object::Device,
    descriptor_heap: ext::descriptor_heap::Device,
    dgc: ext::device_generated_commands::Device,
    swapchain_loader: khr::swapchain::Device,
    present_wait2_loader: Option<khr::present_wait2::Device>,
    present_timing_loader: Option<ext::present_timing::Device>,
    queue: vk::Queue,
    fifo_latest_ready_supported: bool,
    present_id2_device_enabled: bool,
    present_wait2_device_enabled: bool,
    present_timing_device_enabled: bool,
    memory_priority_enabled: bool,
    qpc_freq: f64,

    obs: GpuObservability,
    telemetry: FrameTelemetry,

    swapchain: SwapchainState,
    desired_present_mode: vk::PresentModeKHR,
    pending_dynamic_present_mode: Option<vk::PresentModeKHR>,
    present_id_counter: u64,

    depth: DepthTarget,
    texture_arena: DeviceTextureArena,
    host_arena: HostBdaArena,
    heaps: DescriptorHeaps,
    task_shader: vk::ShaderEXT,
    mesh_shader: vk::ShaderEXT,
    frag_shader: vk::ShaderEXT,
    dgc_state: DgcState,

    timeline_semaphore: vk::Semaphore,
    timeline_counter: u64,
    frames: Vec<FrameSlot>,
    frame_index: usize,
    start_time: Instant,
    pending_recreate_reason: Option<&'static str>,
}

impl VulkanRenderer {
    pub fn new(window: &Window) -> Result<Self, String> {
        let _init_span = tracing::info_span!("vulkan_init").entered();
        let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load Vulkan: {e}"))?;

        let (instance, debug_utils_enabled, debug_utils_messenger) = create_instance(&entry, true)?;
        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let surface_caps2_loader = khr::get_surface_capabilities2::Instance::new(&entry, &instance);
        let surface = create_surface(&entry, &instance, window)?;

        let gpu = pick_physical_device(&instance, Some((&surface_loader, surface)))?;

        let (device, v14_fn, shader_object, descriptor_heap, dgc) =
            create_logical_device(&instance, &gpu, true)?;

        let obs = GpuObservability::new(
            &entry,
            &instance,
            gpu.physical_device,
            &device,
            gpu.queue_family_index,
            debug_utils_enabled,
            gpu.calibrated_timestamps,
            gpu.memory_budget,
            gpu.device_fault_khr,
        );

        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);
        let present_wait2_loader =
            gpu.present_wait2.then(|| khr::present_wait2::Device::new(&instance, &device));
        let present_timing_loader =
            gpu.present_timing.then(|| ext::present_timing::Device::new(&instance, &device));
        let queue = unsafe { device.get_device_queue(gpu.queue_family_index, 0) };
        obs.set_object_name(queue, c"Main Graphics Queue");

        // Default to low-latency paced FIFO_LATEST_READY (or FIFO) instead of uncapped MAILBOX
        // to avoid burning CPU/GPU at 4,500 FPS discarding >95% of frames. Press V to toggle!
        let preferred_initial_mode = if gpu.fifo_latest_ready {
            vk::PresentModeKHR::FIFO_LATEST_READY
        } else {
            vk::PresentModeKHR::FIFO
        };

        let size = window.inner_size();
        let swapchain = create_swapchain(
            &surface_loader,
            &surface_caps2_loader,
            &swapchain_loader,
            present_timing_loader.as_ref(),
            gpu.physical_device,
            surface,
            vk::Extent2D {
                width: size.width.max(1),
                height: size.height.max(1),
            },
            preferred_initial_mode,
            gpu.fifo_latest_ready,
            gpu.present_id2,
            gpu.present_wait2,
            gpu.present_timing,
            vk::SwapchainKHR::null(),
        )?;
        obs.set_object_name(swapchain.handle, c"Main Swapchain");
        let desired_present_mode = swapchain.present_mode;

        let depth = create_depth_target(
            &instance,
            gpu.physical_device,
            &device,
            swapchain.extent,
            gpu.memory_priority,
        )?;
        obs.set_object_name(depth.image, c"Reverse-Z Depth Image (D32_SFLOAT, Dedicated)");
        obs.set_object_name(depth.view, c"Reverse-Z Depth View");

        let pbr_cpu = generate_pbr_texture_set(256);
        let texture_arena = create_pbr_texture_arena(
            &instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            &pbr_cpu.albedo,
            &pbr_cpu.arm,
            &pbr_cpu.normal,
            gpu.memory_priority,
        )?;
        obs.set_object_name(texture_arena.albedo.image, c"PBR Albedo Texture (256x256, 9 mips)");
        obs.set_object_name(texture_arena.arm.image, c"PBR ARM Texture (256x256, 9 mips)");
        obs.set_object_name(texture_arena.normal.image, c"PBR Normal Texture (256x256, 9 mips)");

        let desc_heap_instance = ext::descriptor_heap::Instance::new(&entry, &instance);
        let (host_arena, heaps) = create_host_bda_arena_and_heaps(
            &instance,
            &desc_heap_instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            &descriptor_heap,
            &texture_arena,
            gpu.zero_init_memory,
            gpu.memory_priority,
        )?;
        obs.set_object_name(host_arena.vertices.buffer, c"Meshlet Vertices (Raw BDA)");
        obs.set_object_name(host_arena.meshlets.buffer, c"Meshlet Descriptors (Raw BDA)");
        obs.set_object_name(host_arena.tri_indices.buffer, c"Meshlet 8-bit Indices (Raw BDA)");
        obs.set_object_name(
            host_arena.resource_heap.buffer,
            c"VK_EXT_descriptor_heap Image-Only Resource Heap",
        );
        obs.set_object_name(
            host_arena.sampler_heap.buffer,
            c"VK_EXT_descriptor_heap Sampler Heap",
        );
        obs.set_object_name(
            host_arena.dgc_cmds.buffer,
            c"DGC Indirect Mesh Draw Stream (Persistently Mapped)",
        );

        let (task_shader, mesh_shader, frag_shader) = create_or_load_mesh_shader_objects(
            &instance,
            gpu.physical_device,
            &shader_object,
        )?;
        obs.set_object_name(task_shader, c"Cube Task Shader Object (Cone Culling)");
        obs.set_object_name(mesh_shader, c"Cube Mesh Shader Object (BDA Meshlets)");
        obs.set_object_name(frag_shader, c"Cube MaterialX OpenPBR Fragment Shader Object");

        let dgc_state = create_dgc_state(
            &instance,
            gpu.physical_device,
            &device,
            &dgc,
            [task_shader, mesh_shader, frag_shader],
            gpu.memory_priority,
        )?;
        if dgc_state.preprocess_buffer != vk::Buffer::null() {
            obs.set_object_name(
                dgc_state.preprocess_buffer,
                c"DGC Preprocess Scratch Buffer",
            );
        }

        let timeline_semaphore = create_timeline_semaphore(&device)?;
        obs.set_object_name(timeline_semaphore, c"Frame Pacing Timeline Semaphore");

        let frames = create_frame_slots(&device, gpu.queue_family_index, &obs)?;

        let vram = obs.query_vram_budget(&instance, gpu.physical_device);
        let device_allocs = if dgc_state.preprocess_memory != vk::DeviceMemory::null() {
            4
        } else {
            3
        };
        tracing::info!(
            gpu = %gpu.name,
            extent = format_args!("{}x{}", swapchain.extent.width, swapchain.extent.height),
            format = ?swapchain.format.format,
            present_mode = ?swapchain.present_mode,
            compatible_modes = ?swapchain.compatible_modes,
            present_id2 = swapchain.present_id2_active,
            present_wait2 = swapchain.present_wait2_active,
            present_timing = swapchain.present_timing_active,
            present_timing_domain = ?swapchain.present_timing_domain,
            display_hz = swapchain
                .display_refresh_hz
                .map(|hz| format!("{hz:.2}"))
                .unwrap_or_else(|| "n/a".into()),
            depth_format = ?DEPTH_FORMAT,
            meshlets = CUBE_MESHLETS.len(),
            dgc_preprocess_bytes = dgc_state.preprocess_size,
            mips = texture_arena.albedo.mip_levels,
            device_allocs,
            vram_used_mb = vram.map(|v| format!("{:.1}", v.used_mb)).unwrap_or_else(|| "n/a".into()),
            vram_budget_mb = vram.map(|v| format!("{:.0}", v.budget_mb)).unwrap_or_else(|| "n/a".into()),
            "Vulkan 1.4 Mesh Shader + DGC + MaterialX OpenPBR initialized (press V to toggle mode)"
        );

        Ok(Self {
            _entry: entry,
            instance,
            debug_utils_messenger,
            surface_loader,
            surface_caps2_loader,
            surface,
            physical_device: gpu.physical_device,
            device,
            v14_fn,
            shader_object,
            descriptor_heap,
            dgc,
            swapchain_loader,
            present_wait2_loader,
            present_timing_loader,
            queue,
            fifo_latest_ready_supported: gpu.fifo_latest_ready,
            present_id2_device_enabled: gpu.present_id2,
            present_wait2_device_enabled: gpu.present_wait2,
            present_timing_device_enabled: gpu.present_timing,
            memory_priority_enabled: gpu.memory_priority,
            qpc_freq: qpc_frequency(),
            obs,
            telemetry: FrameTelemetry::new(),
            swapchain,
            desired_present_mode,
            pending_dynamic_present_mode: None,
            present_id_counter: 0,
            depth,
            texture_arena,
            host_arena,
            heaps,
            task_shader,
            mesh_shader,
            frag_shader,
            dgc_state,
            timeline_semaphore,
            timeline_counter: 0,
            frames,
            frame_index: 0,
            start_time: Instant::now(),
            pending_recreate_reason: None,
        })
    }

    /// Filters out no-op resize events (such as winit's initial startup `Resized(1024, 768)`)
    /// so we avoid redundant swapchain + depth buffer recreations.
    pub fn mark_resized(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if width == self.swapchain.extent.width && height == self.swapchain.extent.height {
            if self.pending_recreate_reason == Some("window_resize") {
                self.pending_recreate_reason = None;
            }
            tracing::debug!(
                width,
                height,
                "Ignoring no-op resize matching current swapchain extent"
            );
            return;
        }
        self.pending_recreate_reason = Some("window_resize");
    }

    /// Toggles between paced (`FIFO_LATEST_READY` / `FIFO`) and uncapped (`MAILBOX`) present modes.
    /// Uses `VK_KHR_swapchain_maintenance1` zero-recreate dynamic switching when compatible!
    pub fn toggle_present_mode(&mut self) {
        let paced_mode = if self.fifo_latest_ready_supported {
            vk::PresentModeKHR::FIFO_LATEST_READY
        } else {
            vk::PresentModeKHR::FIFO
        };
        let target = if self.desired_present_mode == vk::PresentModeKHR::MAILBOX {
            paced_mode
        } else {
            vk::PresentModeKHR::MAILBOX
        };

        self.desired_present_mode = target;
        if self.swapchain.compatible_modes.contains(&target) {
            self.pending_dynamic_present_mode = Some(target);
            tracing::info!(
                from = ?self.swapchain.present_mode,
                to = ?target,
                dynamic_switch = true,
                "Switching present mode dynamically via VK_KHR_swapchain_maintenance1 (no swapchain recreate)"
            );
        } else {
            self.pending_recreate_reason = Some("present_mode_toggle");
            tracing::info!(
                from = ?self.swapchain.present_mode,
                to = ?target,
                dynamic_switch = false,
                "Target present mode not in compatible set; scheduling swapchain recreate"
            );
        }
    }

    pub fn render(&mut self, window: &Window) -> Result<(), String> {
        let _frame_span = tracing::trace_span!("render_frame", frame = self.frame_index).entered();

        let inner = window.inner_size();
        if inner.width == 0 || inner.height == 0 {
            return Ok(());
        }

        if let Some(reason) = self.pending_recreate_reason.take() {
            self.recreate_swapchain(inner.width, inner.height, reason)?;
        }

        // In paced mode, bound display-pipeline latency to <= 1 frame via VK_KHR_present_wait2!
        let mut present_wait_ms = None;
        let is_paced = self.swapchain.present_mode != vk::PresentModeKHR::MAILBOX;
        if is_paced
            && self.swapchain.present_wait2_active
            && self.present_id_counter > 1
            && let Some(ref pw2) = self.present_wait2_loader
        {
            let target_id = self.present_id_counter - 1;
            let wait_info = vk::PresentWait2InfoKHR::default()
                .present_id(target_id)
                .timeout(100_000_000); // 100 ms safety cap
            let wait_start = Instant::now();
            let res = unsafe {
                (pw2.fp().wait_for_present2_khr)(
                    self.device.handle(),
                    self.swapchain.handle,
                    &wait_info,
                )
            };
            match res {
                vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => {
                    present_wait_ms = Some(wait_start.elapsed().as_secs_f64() * 1_000.0);
                }
                vk::Result::TIMEOUT => {
                    tracing::debug!(target_id, "vkWaitForPresent2KHR timed out");
                }
                vk::Result::ERROR_OUT_OF_DATE_KHR => {
                    self.recreate_swapchain(inner.width, inner.height, "present_wait2_out_of_date")?;
                    return Ok(());
                }
                other => {
                    self.obs.report_fault_if_device_lost(other);
                    tracing::warn!(?other, "vkWaitForPresent2KHR returned unexpected status");
                }
            }
        }

        let slot_idx = self.frame_index % FRAMES_IN_FLIGHT;

        // 1. Wait for this slot's prior GPU submission + present fence, then collect GPU timestamps.
        let mut completed_gpu_timing = None;
        unsafe {
            let slot = &mut self.frames[slot_idx];
            if slot.timeline_value > 0 {
                let wait_values = [slot.timeline_value];
                let wait_sems = [self.timeline_semaphore];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&wait_sems)
                    .values(&wait_values);
                if let Err(e) = self.device.wait_semaphores(&wait_info, u64::MAX) {
                    self.obs.report_fault_if_device_lost(e);
                    return Err(format!("wait_semaphores failed: {e:?}"));
                }

                if slot.has_timestamps {
                    let mut raw_ts = [0u64; 2];
                    if self
                        .device
                        .get_query_pool_results(
                            slot.timestamp_pool,
                            0,
                            &mut raw_ts,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                        .is_ok()
                    {
                        completed_gpu_timing = Some(
                            self.obs
                                .compute_timing(raw_ts[0], raw_ts[1], slot.submit_qpc),
                        );
                    }
                    slot.has_timestamps = false;
                }
            }
            if slot.present_fence_in_use {
                match self
                    .device
                    .wait_for_fences(&[slot.present_fence], true, 2_000_000_000)
                {
                    Ok(()) => {
                        self.device
                            .reset_fences(&[slot.present_fence])
                            .map_err(|e| format!("reset_fences failed: {e:?}"))?;
                        slot.present_fence_in_use = false;
                    }
                    Err(vk::Result::TIMEOUT) => {
                        tracing::warn!(slot = slot_idx, "present_fence wait timed out; recreating swapchain");
                        self.recreate_swapchain(inner.width, inner.height, "present_fence_timeout")?;
                        return Ok(());
                    }
                    Err(e) => {
                        self.obs.report_fault_if_device_lost(e);
                        return Err(format!("wait_for_fences failed: {e:?}"));
                    }
                }
            }
        }

        // 2. Acquire next swapchain image and lazily create its view.
        let acquire_semaphore = self.frames[slot_idx].acquire_semaphore;
        let (image_index, acquire_suboptimal) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                u64::MAX,
                acquire_semaphore,
                vk::Fence::null(),
            )
        } {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(inner.width, inner.height, "acquire_out_of_date")?;
                return Ok(());
            }
            Err(e) => {
                self.obs.report_fault_if_device_lost(e);
                return Err(format!("acquire_next_image failed: {e:?}"));
            }
        };

        let swapchain_image = self.swapchain.images[image_index as usize];
        let swapchain_view = self
            .swapchain
            .ensure_view(&self.device, image_index as usize)?;
        let extent = self.swapchain.extent;

        // 3. Reset slot's timestamp queries on CPU (hostQueryReset) and record frame commands.
        let cmd = self.frames[slot_idx].command_buffer;
        let pool = self.frames[slot_idx].command_pool;
        let timestamp_pool = self.frames[slot_idx].timestamp_pool;

        let elapsed = self.start_time.elapsed().as_secs_f32();
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let push_constants = build_cube_push_constants(
            elapsed,
            aspect,
            elapsed * 0.85,
            0.45 + (elapsed * 0.55).sin() * 0.35,
            &self.host_arena,
            &self.heaps,
        );
        let dgc_cmd = DgcMeshDrawCommand {
            push_data: push_constants,
            dispatch: [CUBE_MESHLETS.len().div_ceil(32) as u32, 1, 1],
            _pad: 0,
        };
        unsafe {
            ptr::write(self.host_arena.dgc_cmds_mapped.add(slot_idx), dgc_cmd);
        }
        let dgc_cmd_addr = self.host_arena.dgc_cmds.device_address
            + (slot_idx * mem::size_of::<DgcMeshDrawCommand>()) as u64;

        unsafe {
            self.device.reset_query_pool(timestamp_pool, 0, 2);

            self.device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset_command_pool failed: {e:?}"))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin_info)
                .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

            record_cube_draw(
                &self.device,
                &self.shader_object,
                &self.descriptor_heap,
                &self.dgc,
                &self.obs,
                &self.heaps,
                &self.dgc_state,
                cmd,
                swapchain_image,
                swapchain_view,
                &self.depth,
                extent,
                [self.task_shader, self.mesh_shader, self.frag_shader],
                dgc_cmd_addr,
                timestamp_pool,
                true,
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;
        }

        // 4. Submit with Synchronization2 + Timeline Semaphore + QPC submit anchor.
        self.timeline_counter += 1;
        let signal_value = self.timeline_counter;
        let present_semaphore = self.frames[slot_idx].present_semaphore;

        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(acquire_semaphore)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signal_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(present_semaphore)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_semaphore)
                .value(signal_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_infos);

        self.obs
            .queue_begin_label(self.queue, c"Cube Frame Submit", [0.30, 0.90, 0.62, 1.0]);
        let submit_qpc = qpc_now();
        let submit_res = unsafe {
            self.device
                .queue_submit2(self.queue, &[submit_info], vk::Fence::null())
        };
        self.obs.queue_end_label(self.queue);
        if let Err(e) = submit_res {
            self.obs.report_fault_if_device_lost(e);
            return Err(format!("queue_submit2 failed: {e:?}"));
        }

        self.frames[slot_idx].timeline_value = signal_value;
        self.frames[slot_idx].submit_qpc = submit_qpc;
        self.frames[slot_idx].has_timestamps = true;

        // 5. Present with swapchain_maintenance1 fence + optional dynamic present mode + present_id2 + present_timing.
        let present_fences = [self.frames[slot_idx].present_fence];
        let mut present_fence_info =
            vk::SwapchainPresentFenceInfoKHR::default().fences(&present_fences);

        let dynamic_mode_slice = [self
            .pending_dynamic_present_mode
            .unwrap_or(self.swapchain.present_mode)];
        let mut dynamic_mode_info =
            vk::SwapchainPresentModeInfoKHR::default().present_modes(&dynamic_mode_slice);

        self.present_id_counter += 1;
        let present_ids = [self.present_id_counter];
        let mut present_id2_info = vk::PresentId2KHR::default().present_ids(&present_ids);

        let timing_infos = [vk::PresentTimingInfoEXT::default()
            .time_domain_id(self.swapchain.present_timing_domain_id)
            .present_stage_queries(self.swapchain.present_timing_stages)];
        let mut present_timings_info =
            vk::PresentTimingsInfoEXT::default().timing_infos(&timing_infos);

        let wait_sems = [present_semaphore];
        let swapchains = [self.swapchain.handle];
        let image_indices = [image_index];
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices)
            .push_next(&mut present_fence_info);

        if self.pending_dynamic_present_mode.is_some() {
            present_info = present_info.push_next(&mut dynamic_mode_info);
        }
        if self.swapchain.present_id2_active {
            present_info = present_info.push_next(&mut present_id2_info);
        }
        if self.swapchain.present_timing_active {
            present_info = present_info.push_next(&mut present_timings_info);
        }

        let present_result =
            unsafe { self.swapchain_loader.queue_present(self.queue, &present_info) };
        match present_result {
            Ok(suboptimal) => {
                self.frames[slot_idx].present_fence_in_use = true;
                if let Some(new_mode) = self.pending_dynamic_present_mode.take() {
                    self.swapchain.present_mode = new_mode;
                }
                if suboptimal || acquire_suboptimal {
                    self.pending_recreate_reason = Some(if acquire_suboptimal {
                        "acquire_suboptimal"
                    } else {
                        "present_suboptimal"
                    });
                }
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.pending_dynamic_present_mode = None;
                self.recreate_swapchain(inner.width, inner.height, "present_out_of_date")?;
            }
            Err(e) => {
                self.obs.report_fault_if_device_lost(e);
                return Err(format!("queue_present failed: {e:?}"));
            }
        }

        // Poll completed hardware display scanout timestamps via VK_EXT_present_timing.
        if self.swapchain.present_timing_active
            && let Some(ref pt) = self.present_timing_loader
        {
            poll_past_present_timings(
                pt,
                &mut self.swapchain,
                &mut self.telemetry,
                self.qpc_freq,
            );
        }

        // 6. Emit structured 1-second telemetry & refresh CPU<->GPU clock calibration.
        if let Some(summary) = self
            .telemetry
            .record_frame(completed_gpu_timing, present_wait_ms)
        {
            let cal = self.obs.refresh_calibration();
            let vram = self
                .obs
                .query_vram_budget(&self.instance, self.physical_device);

            tracing::info!(
                mode = ?self.swapchain.present_mode,
                fps = format_args!("{:.1}", summary.fps),
                cpu_frame_ms = format_args!("{:.3}", summary.frame_ms),
                gpu_pass_us = format_args!("{:.1}", summary.avg_gpu_pass_us),
                queue_latency_us = summary
                    .avg_queue_latency_us
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into()),
                present_wait_ms = summary
                    .avg_present_wait_ms
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "n/a".into()),
                gpu_to_scanout_ms = summary
                    .avg_gpu_to_scanout_ms
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "n/a".into()),
                scanout_hz = summary
                    .avg_scanout_hz
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into()),
                cal_max_dev_ns = cal
                    .map(|c| c.max_deviation_ns)
                    .or(summary.cal_dev_ns)
                    .unwrap_or(0),
                vram_used_mb = vram
                    .map(|v| format!("{:.1}", v.used_mb))
                    .unwrap_or_else(|| "n/a".into()),
                vram_budget_mb = vram
                    .map(|v| format!("{:.0}", v.budget_mb))
                    .unwrap_or_else(|| "n/a".into()),
                "Frame telemetry"
            );

            let vram_str = vram
                .map(|v| format!(" | VRAM {:.0}/{:.0} MiB", v.used_mb, v.budget_mb))
                .unwrap_or_default();
            let scanout_str = summary
                .avg_gpu_to_scanout_ms
                .map(|ms| format!(" | Scanout {ms:.1} ms"))
                .unwrap_or_default();
            window.set_title(&format!(
                "Vulkan 1.4 3D Cube [{:?}] | {:.0} FPS | GPU {:.1} us{}{} | [V] Toggle Mode",
                self.swapchain.present_mode,
                summary.fps,
                summary.avg_gpu_pass_us,
                scanout_str,
                vram_str
            ));
        }

        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(())
    }

    fn recreate_swapchain(
        &mut self,
        width: u32,
        height: u32,
        reason: &'static str,
    ) -> Result<(), String> {
        let _span = tracing::info_span!("recreate_swapchain", width, height, reason).entered();
        if width == 0 || height == 0 {
            return Ok(());
        }

        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| format!("device_wait_idle failed: {e:?}"))?;
        }

        // Always retire the old swapchain before creating the replacement (we already called
        // device_wait_idle above). Passing a non-null oldSwapchain with DEFERRED_MEMORY_ALLOCATION +
        // PRESENT_TIMING_EXT / PRESENT_ID_2 triggers an NVIDIA 621.47 WSI stall/crash on resize.
        unsafe {
            for view in self.swapchain.views.drain(..).flatten() {
                self.device.destroy_image_view(view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain.handle, None);
        }

        let new_swapchain = create_swapchain(
            &self.surface_loader,
            &self.surface_caps2_loader,
            &self.swapchain_loader,
            self.present_timing_loader.as_ref(),
            self.physical_device,
            self.surface,
            vk::Extent2D { width, height },
            self.desired_present_mode,
            self.fifo_latest_ready_supported,
            self.present_id2_device_enabled,
            self.present_wait2_device_enabled,
            self.present_timing_device_enabled,
            vk::SwapchainKHR::null(),
        )?;
        self.obs
            .set_object_name(new_swapchain.handle, c"Main Swapchain");

        let new_depth = create_depth_target(
            &self.instance,
            self.physical_device,
            &self.device,
            new_swapchain.extent,
            self.memory_priority_enabled,
        )?;
        self.obs
            .set_object_name(new_depth.image, c"Reverse-Z Depth Image (D32_SFLOAT, Dedicated)");

        unsafe {
            destroy_depth_target(&self.device, &self.depth);

            // Replace present sync objects cleanly after destroying old_swapchain so we never
            // call vkResetFences on a fence that was still pending in WSI on the retired swapchain.
            for slot in &mut self.frames {
                if slot.present_fence_in_use {
                    self.device.destroy_fence(slot.present_fence, None);
                    self.device.destroy_semaphore(slot.present_semaphore, None);
                    slot.present_fence = self
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                        .map_err(|e| format!("create_fence(present) failed: {e:?}"))?;
                    slot.present_semaphore = self
                        .device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .map_err(|e| format!("create_semaphore(present) failed: {e:?}"))?;
                    slot.present_fence_in_use = false;
                }
                slot.has_timestamps = false;
            }
        }

        tracing::info!(
            extent = format_args!("{}x{}", new_swapchain.extent.width, new_swapchain.extent.height),
            present_mode = ?new_swapchain.present_mode,
            present_id2 = new_swapchain.present_id2_active,
            present_wait2 = new_swapchain.present_wait2_active,
            "Swapchain and Reverse-Z depth recreated"
        );
        self.swapchain = new_swapchain;
        self.depth = new_depth;
        self.present_id_counter = 0;
        self.pending_dynamic_present_mode = None;
        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        let _span = tracing::debug_span!("vulkan_shutdown").entered();
        unsafe {
            let _ = self.device.device_wait_idle();

            for slot in &self.frames {
                self.device.destroy_query_pool(slot.timestamp_pool, None);
                self.device.destroy_fence(slot.present_fence, None);
                self.device.destroy_semaphore(slot.present_semaphore, None);
                self.device.destroy_semaphore(slot.acquire_semaphore, None);
                self.device.destroy_command_pool(slot.command_pool, None);
            }
            self.device.destroy_semaphore(self.timeline_semaphore, None);

            destroy_dgc_state(&self.device, &self.dgc, &self.dgc_state);
            self.shader_object.destroy_shader(self.task_shader, None);
            self.shader_object.destroy_shader(self.mesh_shader, None);
            self.shader_object.destroy_shader(self.frag_shader, None);

            destroy_host_bda_arena(&self.device, &self.v14_fn, &self.host_arena);
            destroy_pbr_texture_arena(&self.device, &self.texture_arena);
            destroy_depth_target(&self.device, &self.depth);

            for view in self.swapchain.views.iter().flatten() {
                self.device.destroy_image_view(*view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain.handle, None);

            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);

            if let Some((ref loader, messenger)) = self.debug_utils_messenger {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Headless GPU self-test verifying rendering, shader binary disk caching (`VK_SHADER_CODE_TYPE_BINARY_EXT`),
/// GPU timestamps (`vkCmdWriteTimestamp2` + `hostQueryReset`), `VK_KHR_calibrated_timestamps`,
/// `VK_EXT_memory_budget`, `VK_EXT_descriptor_heap`, and `hostImageCopy` upload + readback.
pub fn run_headless_verify() -> Result<(), String> {
    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 256;
    let extent = vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    };

    let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load Vulkan: {e}"))?;
    let (instance, debug_utils_enabled, debug_utils_messenger) = create_instance(&entry, false)?;
    let gpu = pick_physical_device(&instance, None)?;
    let (device, v14_fn, shader_object, descriptor_heap, dgc) =
        create_logical_device(&instance, &gpu, false)?;
    let obs = GpuObservability::new(
        &entry,
        &instance,
        gpu.physical_device,
        &device,
        gpu.queue_family_index,
        debug_utils_enabled,
        gpu.calibrated_timestamps,
        gpu.memory_budget,
        gpu.device_fault_khr,
    );
    let queue = unsafe { device.get_device_queue(gpu.queue_family_index, 0) };
    obs.set_object_name(queue, c"Headless Verify Queue");

    let depth = create_depth_target(
        &instance,
        gpu.physical_device,
        &device,
        extent,
        gpu.memory_priority,
    )?;
    let pbr_cpu = generate_pbr_texture_set(256);
    let texture_arena = create_pbr_texture_arena(
        &instance,
        gpu.physical_device,
        &device,
        &v14_fn,
        &pbr_cpu.albedo,
        &pbr_cpu.arm,
        &pbr_cpu.normal,
        gpu.memory_priority,
    )?;

    let desc_heap_instance = ext::descriptor_heap::Instance::new(&entry, &instance);
    let (host_arena, heaps) = create_host_bda_arena_and_heaps(
        &instance,
        &desc_heap_instance,
        gpu.physical_device,
        &device,
        &v14_fn,
        &descriptor_heap,
        &texture_arena,
        gpu.zero_init_memory,
        gpu.memory_priority,
    )?;
    let (task_shader, mesh_shader, frag_shader) = create_or_load_mesh_shader_objects(
        &instance,
        gpu.physical_device,
        &shader_object,
    )?;
    let dgc_state = create_dgc_state(
        &instance,
        gpu.physical_device,
        &device,
        &dgc,
        [task_shader, mesh_shader, frag_shader],
        gpu.memory_priority,
    )?;
    let timeline_semaphore = create_timeline_semaphore(&device)?;
    let timestamp_pool = create_timestamp_query_pool(&device)?;

    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: WIDTH,
                    height: HEIGHT,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::HOST_TRANSFER)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("create_image(offscreen) failed: {e:?}"))?;

    let img_reqs = unsafe { device.get_image_memory_requirements(image) };
    let img_mem_type = find_memory_type(
        &instance,
        gpu.physical_device,
        img_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let img_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(img_reqs.size)
                .memory_type_index(img_mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory(offscreen) failed: {e:?}"))?;
    unsafe { device.bind_image_memory(image, img_memory, 0) }
        .map_err(|e| format!("bind_image_memory(offscreen) failed: {e:?}"))?;

    let image_view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }
    .map_err(|e| format!("create_image_view(offscreen) failed: {e:?}"))?;

    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(gpu.queue_family_index)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
            None,
        )
    }
    .map_err(|e| format!("create_command_pool failed: {e:?}"))?;
    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?[0];

    let push_constants =
        build_cube_push_constants(0.0, 1.0, 0.65, 0.50, &host_arena, &heaps);
    let dgc_cmd = DgcMeshDrawCommand {
        push_data: push_constants,
        dispatch: [CUBE_MESHLETS.len().div_ceil(32) as u32, 1, 1],
        _pad: 0,
    };
    unsafe {
        ptr::write(host_arena.dgc_cmds_mapped, dgc_cmd);
    }

    let submit_qpc = unsafe {
        device.reset_query_pool(timestamp_pool, 0, 2);
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

        record_cube_draw(
            &device,
            &shader_object,
            &descriptor_heap,
            &dgc,
            &obs,
            &heaps,
            &dgc_state,
            cmd,
            image,
            image_view,
            &depth,
            extent,
            [task_shader, mesh_shader, frag_shader],
            host_arena.dgc_cmds.device_address,
            timestamp_pool,
            false,
        );

        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signal_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(timeline_semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let qpc = qpc_now();
        device
            .queue_submit2(
                queue,
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&cmd_infos)
                    .signal_semaphore_infos(&signal_infos)],
                vk::Fence::null(),
            )
            .map_err(|e| format!("queue_submit2 failed: {e:?}"))?;

        let wait_sems = [timeline_semaphore];
        let wait_vals = [1u64];
        device
            .wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&wait_sems)
                    .values(&wait_vals),
                u64::MAX,
            )
            .map_err(|e| format!("wait_semaphores failed: {e:?}"))?;
        qpc
    };

    let mut raw_ts = [0u64; 2];
    unsafe {
        device
            .get_query_pool_results(
                timestamp_pool,
                0,
                &mut raw_ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
            .map_err(|e| format!("get_query_pool_results failed: {e:?}"))?;
    }
    let timing = obs.compute_timing(raw_ts[0], raw_ts[1], submit_qpc);
    let vram = obs.query_vram_budget(&instance, gpu.physical_device);

    let mut pixels = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
    let regions = [vk::ImageToMemoryCopy::default()
        .host_pointer(pixels.as_mut_ptr().cast())
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: WIDTH,
            height: HEIGHT,
            depth: 1,
        })];
    let copy_info = vk::CopyImageToMemoryInfo::default()
        .src_image(image)
        .src_image_layout(vk::ImageLayout::GENERAL)
        .regions(&regions);
    unsafe { v14_fn.copy_image_to_memory(&device, &copy_info)? };

    let sample = |x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * WIDTH + x) * 4) as usize;
        [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ]
    };
    let corner = sample(4, 4);
    let p_center = sample(WIDTH / 2, HEIGHT / 2);
    let p_top_face = sample(WIDTH / 2, HEIGHT / 2 - 36);
    let p_side_face = sample(WIDTH / 2 + 32, HEIGHT / 2 + 12);

    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_query_pool(timestamp_pool, None);
        device.destroy_command_pool(pool, None);
        device.destroy_image_view(image_view, None);
        device.destroy_image(image, None);
        device.free_memory(img_memory, None);
        device.destroy_semaphore(timeline_semaphore, None);
        destroy_dgc_state(&device, &dgc, &dgc_state);
        shader_object.destroy_shader(task_shader, None);
        shader_object.destroy_shader(mesh_shader, None);
        shader_object.destroy_shader(frag_shader, None);
        destroy_host_bda_arena(&device, &v14_fn, &host_arena);
        destroy_pbr_texture_arena(&device, &texture_arena);
        destroy_depth_target(&device, &depth);
        device.destroy_device(None);
        if let Some((ref loader, messenger)) = debug_utils_messenger {
            loader.destroy_debug_utils_messenger(messenger, None);
        }
        instance.destroy_instance(None);
    }

    tracing::info!(
        gpu = %gpu.name,
        gpu_pass_us = format_args!("{:.2}", timing.gpu_pass_us),
        queue_latency_us = timing
            .queue_latency_us
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "n/a".into()),
        cal_max_dev_ns = timing.cal_deviation_ns.unwrap_or(0),
        vram_used_mb = vram
            .map(|v| format!("{:.1}", v.used_mb))
            .unwrap_or_else(|| "n/a".into()),
        vram_budget_mb = vram
            .map(|v| format!("{:.0}", v.budget_mb))
            .unwrap_or_else(|| "n/a".into()),
        ?corner,
        ?p_center,
        ?p_top_face,
        ?p_side_face,
        "GPU Verify PASSED"
    );

    if corner[0] > 20 || corner[1] > 20 || corner[2] > 25 {
        return Err(format!("Unexpected corner background pixel: {corner:?}"));
    }
    if p_center[0] < 30 && p_center[1] < 30 && p_center[2] < 30 {
        return Err(format!(
            "Center pixel did not hit the 3D cube (got {p_center:?} — check winding/depth)"
        ));
    }
    if p_top_face == p_side_face {
        return Err(format!(
            "Top and side cube faces produced identical RGBA {p_top_face:?}"
        ));
    }
    if timing.gpu_pass_us <= 0.0 {
        return Err(format!(
            "Expected positive GPU timestamp duration, got {:.3} us",
            timing.gpu_pass_us
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_cube_draw(
    device: &Device,
    shader_object: &ext::shader_object::Device,
    descriptor_heap: &ext::descriptor_heap::Device,
    dgc: &ext::device_generated_commands::Device,
    obs: &GpuObservability,
    heaps: &DescriptorHeaps,
    dgc_state: &DgcState,
    cmd: vk::CommandBuffer,
    color_image: vk::Image,
    color_view: vk::ImageView,
    depth: &DepthTarget,
    extent: vk::Extent2D,
    shaders: [vk::ShaderEXT; 3],
    dgc_cmd_address: vk::DeviceAddress,
    timestamp_pool: vk::QueryPool,
    transition_to_present: bool,
) {
    let color_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let depth_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    obs.cmd_begin_label(cmd, c"3D Cube Render Pass", [0.22, 0.72, 1.0, 1.0]);
    unsafe {
        device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, timestamp_pool, 0);
    }

    let barriers = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(color_image)
            .subresource_range(color_range),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            )
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(depth.image)
            .subresource_range(depth_range),
    ];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        );
    }

    let color_attachments = [vk::RenderingAttachmentInfo::default()
        .image_view(color_view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: CLEAR_COLOR,
            },
        })];
    let depth_attachment = vk::RenderingAttachmentInfo::default()
        .image_view(depth.view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::DONT_CARE)
        .clear_value(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            },
        });
    let rendering_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        })
        .layer_count(1)
        .color_attachments(&color_attachments)
        .depth_attachment(&depth_attachment);

    unsafe {
        device.cmd_begin_rendering(cmd, &rendering_info);

        let res_heap_bind = vk::BindHeapInfoEXT::default()
            .heap_range(heaps.resource_bind_range)
            .reserved_range_offset(heaps.resource_reserved_offset)
            .reserved_range_size(heaps.resource_reserved_size);
        let samp_heap_bind = vk::BindHeapInfoEXT::default()
            .heap_range(heaps.sampler_bind_range)
            .reserved_range_offset(heaps.sampler_reserved_offset)
            .reserved_range_size(heaps.sampler_reserved_size);
        (descriptor_heap.fp().cmd_bind_resource_heap_ext)(cmd, &res_heap_bind);
        (descriptor_heap.fp().cmd_bind_sampler_heap_ext)(cmd, &samp_heap_bind);

        // Bind Task + Mesh + Fragment Shader Objects (clear legacy Vertex stage to null!)
        shader_object.cmd_bind_shaders(
            cmd,
            &[
                vk::ShaderStageFlags::VERTEX,
                vk::ShaderStageFlags::TASK_EXT,
                vk::ShaderStageFlags::MESH_EXT,
                vk::ShaderStageFlags::FRAGMENT,
            ],
            &[vk::ShaderEXT::null(), shaders[0], shaders[1], shaders[2]],
        );

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        shader_object.cmd_set_viewport_with_count(cmd, &[viewport]);
        shader_object.cmd_set_scissor_with_count(cmd, &[scissor]);
        shader_object.cmd_set_rasterizer_discard_enable(cmd, false);
        shader_object.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
        shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::BACK);
        shader_object.cmd_set_front_face(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
        shader_object.cmd_set_rasterization_samples(cmd, vk::SampleCountFlags::TYPE_1);
        shader_object.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[0x1]);
        shader_object.cmd_set_alpha_to_coverage_enable(cmd, false);
        shader_object.cmd_set_depth_clamp_enable(cmd, false);
        shader_object.cmd_set_depth_bias_enable(cmd, false);
        shader_object.cmd_set_depth_test_enable(cmd, true);
        shader_object.cmd_set_depth_write_enable(cmd, true);
        shader_object.cmd_set_depth_compare_op(cmd, vk::CompareOp::GREATER);
        shader_object.cmd_set_depth_bounds_test_enable(cmd, false);
        shader_object.cmd_set_stencil_test_enable(cmd, false);
        shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE]);
        shader_object.cmd_set_color_blend_equation(cmd, 0, &[vk::ColorBlendEquationEXT::default()]);
        shader_object.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::RGBA]);

        // VK_EXT_device_generated_commands: GPU reads PUSH_DATA + DRAW_MESH_TASKS directly from memory!
        let mut shader_info = vk::GeneratedCommandsShaderInfoEXT::default().shaders(&shaders);
        let gen_info = vk::GeneratedCommandsInfoEXT::default()
            .shader_stages(
                vk::ShaderStageFlags::TASK_EXT
                    | vk::ShaderStageFlags::MESH_EXT
                    | vk::ShaderStageFlags::FRAGMENT,
            )
            .indirect_commands_layout(dgc_state.layout)
            .indirect_address(dgc_cmd_address)
            .indirect_address_size(mem::size_of::<DgcMeshDrawCommand>() as vk::DeviceSize)
            .preprocess_address(dgc_state.preprocess_address)
            .preprocess_size(dgc_state.preprocess_size)
            .max_sequence_count(1)
            .max_draw_count(1)
            .push_next(&mut shader_info);
        (dgc.fp().cmd_execute_generated_commands_ext)(cmd, vk::FALSE, &gen_info);

        device.cmd_end_rendering(cmd);

        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            timestamp_pool,
            1,
        );
    }
    obs.cmd_end_label(cmd);

    if transition_to_present {
        obs.cmd_begin_label(cmd, c"Present Layout Transition", [0.85, 0.65, 0.25, 1.0]);
        let to_present = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(color_image)
            .subresource_range(color_range)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );
        }
        obs.cmd_end_label(cmd);
    }
}

fn create_timestamp_query_pool(device: &Device) -> Result<vk::QueryPool, String> {
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    unsafe { device.create_query_pool(&info, None) }
        .map_err(|e| format!("create_query_pool(TIMESTAMP) failed: {e:?}"))
}

fn create_depth_target(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    extent: vk::Extent2D,
    memory_priority_enabled: bool,
) -> Result<DepthTarget, String> {
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(DEPTH_FORMAT)
                .extent(vk::Extent3D {
                    width: extent.width.max(1),
                    height: extent.height.max(1),
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("create_image(depth) failed: {e:?}"))?;

    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    // Dedicated allocation (optimal GPU Z-compression tile layout) + max residency priority (1.0)
    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type)
        .push_next(&mut dedicated_info);
    if memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(depth) failed: {e:?}"))?;
    unsafe { device.bind_image_memory(image, memory, 0) }
        .map_err(|e| format!("bind_image_memory(depth) failed: {e:?}"))?;

    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(DEPTH_FORMAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }
    .map_err(|e| format!("create_image_view(depth) failed: {e:?}"))?;

    Ok(DepthTarget {
        image,
        memory,
        view,
    })
}

unsafe fn destroy_depth_target(device: &Device, depth: &DepthTarget) {
    unsafe {
        device.destroy_image_view(depth.view, None);
        device.destroy_image(depth.image, None);
        device.free_memory(depth.memory, None);
    }
}

fn create_instance(
    entry: &Entry,
    with_surface: bool,
) -> Result<
    (
        Instance,
        bool,
        Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    ),
    String,
> {
    let available_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("enumerate_instance_extension_properties failed: {e:?}"))?;

    let has_ext = |target: &CStr| {
        available_exts.iter().any(|ext| {
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == target
        })
    };

    let mut extensions: Vec<*const i8> = Vec::new();
    if with_surface {
        for required in [
            khr::surface::NAME,
            khr::win32_surface::NAME,
            khr::get_surface_capabilities2::NAME,
            khr::surface_maintenance1::NAME,
        ] {
            if !has_ext(required) {
                return Err(format!(
                    "Missing required instance extension: {}",
                    required.to_string_lossy()
                ));
            }
            extensions.push(required.as_ptr());
        }
    }

    let enable_debug_utils = has_ext(ext::debug_utils::NAME);
    if enable_debug_utils {
        extensions.push(ext::debug_utils::NAME.as_ptr());
    }

    let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(|e| format!("enumerate_instance_layer_properties failed: {e:?}"))?;
    let mut layers: Vec<*const i8> = Vec::new();
    if cfg!(debug_assertions) {
        let validation = c"VK_LAYER_KHRONOS_validation";
        if available_layers.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation
        }) {
            layers.push(validation.as_ptr());
        }
    }

    let app_name = CString::new("Neonataku Vulkan 1.4 3D Cube").unwrap();
    let engine_name = CString::new("Neonataku").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 5, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 0, 5, 0))
        .api_version(vk::API_VERSION_1_4);

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);

    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("create_instance failed: {e:?}"))?;

    let debug_utils_messenger = if enable_debug_utils && !layers.is_empty() {
        let loader = ext::debug_utils::Instance::new(entry, &instance);
        let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(vulkan_debug_callback));
        let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
            .map_err(|e| format!("create_debug_utils_messenger failed: {e:?}"))?;
        Some((loader, messenger))
    } else {
        None
    };

    Ok((instance, enable_debug_utils, debug_utils_messenger))
}

unsafe extern "system" fn vulkan_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            tracing::error!(?ty, "{msg}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            tracing::warn!(?ty, "{msg}");
        } else {
            tracing::info!(?ty, "{msg}");
        }
    }
    vk::FALSE
}

fn create_surface(
    entry: &Entry,
    instance: &Instance,
    window: &Window,
) -> Result<vk::SurfaceKHR, String> {
    let raw_handle = window
        .window_handle()
        .map_err(|e| format!("window_handle failed: {e}"))?
        .as_raw();

    match raw_handle {
        RawWindowHandle::Win32(win32) => {
            let win32_surface = khr::win32_surface::Instance::new(entry, instance);
            let hinstance = win32
                .hinstance
                .map(|h| h.get() as vk::HINSTANCE)
                .unwrap_or(0isize as vk::HINSTANCE);
            let create_info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(hinstance)
                .hwnd(win32.hwnd.get() as vk::HWND);
            unsafe { win32_surface.create_win32_surface(&create_info, None) }
                .map_err(|e| format!("create_win32_surface failed: {e:?}"))
        }
        other => Err(format!("Unsupported platform window handle: {other:?}")),
    }
}

struct SelectedGpu {
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    name: String,
    fifo_latest_ready: bool,
    zero_init_memory: bool,
    calibrated_timestamps: bool,
    memory_budget: bool,
    device_fault_khr: bool,
    present_id2: bool,
    present_wait2: bool,
    present_timing: bool,
    memory_priority: bool,
    pageable_device_local_memory: bool,
    dynamic_rendering_unused_attachments: bool,
    internally_synchronized_queues: bool,
    shader_maximal_reconvergence: bool,
    shader_fma: bool,
    maintenance7: bool,
    maintenance8: bool,
    maintenance9: bool,
    maintenance10: bool,
    maintenance11: bool,
}

fn pick_physical_device(
    instance: &Instance,
    surface_check: Option<(&khr::surface::Instance, vk::SurfaceKHR)>,
) -> Result<SelectedGpu, String> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?;

    let mut required_exts: Vec<&CStr> = vec![
        khr::unified_image_layouts::NAME,
        khr::shader_untyped_pointers::NAME,
        khr::device_address_commands::NAME,
        ext::shader_object::NAME,
        ext::descriptor_heap::NAME,
        ext::mesh_shader::NAME,
        ext::device_generated_commands::NAME,
    ];
    if surface_check.is_some() {
        required_exts.push(khr::swapchain::NAME);
        required_exts.push(khr::swapchain_maintenance1::NAME);
    }

    let mut best: Option<(u32, SelectedGpu)> = None;

    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_4 {
            continue;
        }

        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(|e| format!("enumerate_device_extension_properties failed: {e:?}"))?;
        let has_ext = |target: &CStr| {
            exts.iter().any(|ext| {
                let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                name == target
            })
        };
        if !required_exts.iter().all(|&req| has_ext(req)) {
            continue;
        }

        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some(q_idx) = queue_families.iter().enumerate().find_map(|(i, qf)| {
            if !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) || qf.timestamp_valid_bits == 0 {
                return None;
            }
            if let Some((loader, surface)) = surface_check {
                let supported = unsafe {
                    loader
                        .get_physical_device_surface_support(pd, i as u32, surface)
                        .unwrap_or(false)
                };
                if !supported {
                    return None;
                }
            }
            Some(i as u32)
        }) else {
            continue;
        };

        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            _ => 1,
        };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let present_id2 = has_ext(khr::present_id2::NAME);
        let present_wait2 = present_id2 && has_ext(khr::present_wait2::NAME);
        let memory_priority = has_ext(ext::memory_priority::NAME);
        let pageable_device_local_memory =
            memory_priority && has_ext(ext::pageable_device_local_memory::NAME);

        if best.as_ref().is_none_or(|(b_score, _)| score > *b_score) {
            best = Some((
                score,
                SelectedGpu {
                    physical_device: pd,
                    queue_family_index: q_idx,
                    name,
                    fifo_latest_ready: has_ext(khr::present_mode_fifo_latest_ready::NAME),
                    zero_init_memory: has_ext(ext::zero_initialize_device_memory::NAME),
                    calibrated_timestamps: has_ext(khr::calibrated_timestamps::NAME),
                    memory_budget: has_ext(ext::memory_budget::NAME),
                    device_fault_khr: has_ext(khr::device_fault::NAME),
                    present_id2,
                    present_wait2,
                    present_timing: has_ext(ext::present_timing::NAME),
                    memory_priority,
                    pageable_device_local_memory,
                    dynamic_rendering_unused_attachments: has_ext(
                        ext::dynamic_rendering_unused_attachments::NAME,
                    ),
                    internally_synchronized_queues: has_ext(
                        khr::internally_synchronized_queues::NAME,
                    ),
                    shader_maximal_reconvergence: has_ext(
                        khr::shader_maximal_reconvergence::NAME,
                    ),
                    shader_fma: has_ext(khr::shader_fma::NAME),
                    maintenance7: has_ext(khr::maintenance7::NAME),
                    maintenance8: has_ext(khr::maintenance8::NAME),
                    maintenance9: has_ext(khr::maintenance9::NAME),
                    maintenance10: has_ext(khr::maintenance10::NAME),
                    maintenance11: has_ext(khr::maintenance11::NAME),
                },
            ));
        }
    }

    best.map(|(_, gpu)| gpu).ok_or_else(|| {
        "No Vulkan 1.4 GPU supporting VK_EXT_descriptor_heap, VK_KHR_shader_untyped_pointers, VK_EXT_mesh_shader, VK_EXT_device_generated_commands, and VK_EXT_shader_object was found".to_string()
    })
}

fn create_logical_device(
    instance: &Instance,
    gpu: &SelectedGpu,
    with_swapchain: bool,
) -> Result<
    (
        Device,
        Vulkan14DeviceFn,
        ext::shader_object::Device,
        ext::descriptor_heap::Device,
        ext::device_generated_commands::Device,
    ),
    String,
> {
    let priorities = [1.0f32];
    let queue_flags = if gpu.internally_synchronized_queues {
        vk::DeviceQueueCreateFlags::INTERNALLY_SYNCHRONIZED_KHR
    } else {
        vk::DeviceQueueCreateFlags::empty()
    };
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .flags(queue_flags)
        .queue_family_index(gpu.queue_family_index)
        .queue_priorities(&priorities)];

    let mut device_extensions: Vec<*const i8> = vec![
        khr::unified_image_layouts::NAME.as_ptr(),
        khr::shader_untyped_pointers::NAME.as_ptr(),
        khr::device_address_commands::NAME.as_ptr(),
        ext::shader_object::NAME.as_ptr(),
        ext::descriptor_heap::NAME.as_ptr(),
        ext::mesh_shader::NAME.as_ptr(),
        ext::device_generated_commands::NAME.as_ptr(),
    ];
    if gpu.zero_init_memory {
        device_extensions.push(ext::zero_initialize_device_memory::NAME.as_ptr());
    }
    if gpu.calibrated_timestamps {
        device_extensions.push(khr::calibrated_timestamps::NAME.as_ptr());
    }
    if gpu.memory_budget {
        device_extensions.push(ext::memory_budget::NAME.as_ptr());
    }
    if gpu.device_fault_khr {
        device_extensions.push(khr::device_fault::NAME.as_ptr());
    }
    if gpu.memory_priority {
        device_extensions.push(ext::memory_priority::NAME.as_ptr());
    }
    if gpu.pageable_device_local_memory {
        device_extensions.push(ext::pageable_device_local_memory::NAME.as_ptr());
    }
    if gpu.dynamic_rendering_unused_attachments {
        device_extensions.push(ext::dynamic_rendering_unused_attachments::NAME.as_ptr());
    }
    if gpu.internally_synchronized_queues {
        device_extensions.push(khr::internally_synchronized_queues::NAME.as_ptr());
    }
    if gpu.shader_maximal_reconvergence {
        device_extensions.push(khr::shader_maximal_reconvergence::NAME.as_ptr());
    }
    if gpu.shader_fma {
        device_extensions.push(khr::shader_fma::NAME.as_ptr());
    }
    if gpu.maintenance7 {
        device_extensions.push(khr::maintenance7::NAME.as_ptr());
    }
    if gpu.maintenance8 {
        device_extensions.push(khr::maintenance8::NAME.as_ptr());
    }
    if gpu.maintenance9 {
        device_extensions.push(khr::maintenance9::NAME.as_ptr());
    }
    if gpu.maintenance10 {
        device_extensions.push(khr::maintenance10::NAME.as_ptr());
    }
    if gpu.maintenance11 {
        device_extensions.push(khr::maintenance11::NAME.as_ptr());
    }
    if with_swapchain {
        device_extensions.push(khr::swapchain::NAME.as_ptr());
        device_extensions.push(khr::swapchain_maintenance1::NAME.as_ptr());
        if gpu.fifo_latest_ready {
            device_extensions.push(khr::present_mode_fifo_latest_ready::NAME.as_ptr());
        }
        if gpu.present_id2 {
            device_extensions.push(khr::present_id2::NAME.as_ptr());
        }
        if gpu.present_wait2 {
            device_extensions.push(khr::present_wait2::NAME.as_ptr());
        }
        if gpu.present_timing {
            device_extensions.push(ext::present_timing::NAME.as_ptr());
        }
    }

    let core_features = vk::PhysicalDeviceFeatures::default()
        .sampler_anisotropy(true)
        .shader_int64(true);

    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .scalar_block_layout(true)
        .buffer_device_address(true)
        .host_query_reset(true)
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true);

    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .synchronization2(true)
        .dynamic_rendering(true)
        .maintenance4(true);

    let mut features14 = vk::PhysicalDeviceVulkan14Features::default()
        .host_image_copy(true)
        .index_type_uint8(true)
        .maintenance5(true)
        .maintenance6(true)
        .dynamic_rendering_local_read(true);

    let mut unified_layouts =
        vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR::default().unified_image_layouts(true);

    let mut untyped_pointers_features =
        vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR::default().shader_untyped_pointers(true);

    let mut device_address_commands_features =
        vk::PhysicalDeviceDeviceAddressCommandsFeaturesKHR::default().device_address_commands(true);

    let mut shader_object_features =
        vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);

    let mut descriptor_heap_features =
        vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default().descriptor_heap(true);

    let mut mesh_shader_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(true)
        .mesh_shader(true);

    let mut dgc_features = vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::default()
        .device_generated_commands(true)
        .dynamic_generated_pipeline_layout(true);

    let mut zero_init_features =
        vk::PhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT::default()
            .zero_initialize_device_memory(true);

    let mut device_fault_features =
        vk::PhysicalDeviceFaultFeaturesKHR::default().device_fault(true);

    let mut memory_priority_features =
        vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);

    let mut pageable_mem_features =
        vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default()
            .pageable_device_local_memory(true);

    let mut unused_attachments_features =
        vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
            .dynamic_rendering_unused_attachments(true);

    let mut sync_queues_features =
        vk::PhysicalDeviceInternallySynchronizedQueuesFeaturesKHR::default()
            .internally_synchronized_queues(true);

    let mut max_reconvergence_features =
        vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);

    let mut shader_fma_features = vk::PhysicalDeviceShaderFmaFeaturesKHR::default()
        .shader_fma_float32(true);

    let mut maint7_features =
        vk::PhysicalDeviceMaintenance7FeaturesKHR::default().maintenance7(true);
    let mut maint8_features =
        vk::PhysicalDeviceMaintenance8FeaturesKHR::default().maintenance8(true);
    let mut maint9_features =
        vk::PhysicalDeviceMaintenance9FeaturesKHR::default().maintenance9(true);
    let mut maint10_features =
        vk::PhysicalDeviceMaintenance10FeaturesKHR::default().maintenance10(true);
    let mut maint11_features =
        vk::PhysicalDeviceMaintenance11FeaturesKHR::default().maintenance11(true);

    let mut swapchain_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR::default()
        .swapchain_maintenance1(true);

    let mut fifo_latest_ready_features =
        vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR::default()
            .present_mode_fifo_latest_ready(true);

    let mut present_id2_features =
        vk::PhysicalDevicePresentId2FeaturesKHR::default().present_id2(true);

    let mut present_wait2_features =
        vk::PhysicalDevicePresentWait2FeaturesKHR::default().present_wait2(true);

    let mut present_timing_features = vk::PhysicalDevicePresentTimingFeaturesEXT::default()
        .present_timing(true)
        .present_at_relative_time(true);

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .features(core_features)
        .push_next(&mut features12)
        .push_next(&mut features13)
        .push_next(&mut features14)
        .push_next(&mut unified_layouts)
        .push_next(&mut untyped_pointers_features)
        .push_next(&mut device_address_commands_features)
        .push_next(&mut shader_object_features)
        .push_next(&mut descriptor_heap_features)
        .push_next(&mut mesh_shader_features)
        .push_next(&mut dgc_features);

    if gpu.zero_init_memory {
        features2 = features2.push_next(&mut zero_init_features);
    }
    if gpu.device_fault_khr {
        features2 = features2.push_next(&mut device_fault_features);
    }
    if gpu.memory_priority {
        features2 = features2.push_next(&mut memory_priority_features);
    }
    if gpu.pageable_device_local_memory {
        features2 = features2.push_next(&mut pageable_mem_features);
    }
    if gpu.dynamic_rendering_unused_attachments {
        features2 = features2.push_next(&mut unused_attachments_features);
    }
    if gpu.internally_synchronized_queues {
        features2 = features2.push_next(&mut sync_queues_features);
    }
    if gpu.shader_maximal_reconvergence {
        features2 = features2.push_next(&mut max_reconvergence_features);
    }
    if gpu.shader_fma {
        features2 = features2.push_next(&mut shader_fma_features);
    }
    if gpu.maintenance7 {
        features2 = features2.push_next(&mut maint7_features);
    }
    if gpu.maintenance8 {
        features2 = features2.push_next(&mut maint8_features);
    }
    if gpu.maintenance9 {
        features2 = features2.push_next(&mut maint9_features);
    }
    if gpu.maintenance10 {
        features2 = features2.push_next(&mut maint10_features);
    }
    if gpu.maintenance11 {
        features2 = features2.push_next(&mut maint11_features);
    }
    if with_swapchain {
        features2 = features2.push_next(&mut swapchain_maint1);
        if gpu.fifo_latest_ready {
            features2 = features2.push_next(&mut fifo_latest_ready_features);
        }
        if gpu.present_id2 {
            features2 = features2.push_next(&mut present_id2_features);
        }
        if gpu.present_wait2 {
            features2 = features2.push_next(&mut present_wait2_features);
        }
        if gpu.present_timing {
            features2 = features2.push_next(&mut present_timing_features);
        }
    }

    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&device_extensions)
        .push_next(&mut features2);

    let device = unsafe { instance.create_device(gpu.physical_device, &create_info, None) }
        .map_err(|e| format!("create_device failed: {e:?}"))?;

    let v14_fn = unsafe { Vulkan14DeviceFn::load(instance, &device)? };
    let shader_object = ext::shader_object::Device::new(instance, &device);
    let descriptor_heap = ext::descriptor_heap::Device::new(instance, &device);
    let dgc = ext::device_generated_commands::Device::new(instance, &device);

    Ok((device, v14_fn, shader_object, descriptor_heap, dgc))
}

#[allow(clippy::too_many_arguments)]
fn create_swapchain(
    surface_loader: &khr::surface::Instance,
    surface_caps2_loader: &khr::get_surface_capabilities2::Instance,
    swapchain_loader: &khr::swapchain::Device,
    present_timing_loader: Option<&ext::present_timing::Device>,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    desired_extent: vk::Extent2D,
    desired_present_mode: vk::PresentModeKHR,
    fifo_latest_ready_supported: bool,
    present_id2_enabled: bool,
    present_wait2_enabled: bool,
    present_timing_enabled: bool,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainState, String> {
    let formats = unsafe {
        surface_loader.get_physical_device_surface_formats(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_formats failed: {e:?}"))?;

    let format = formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
            ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .unwrap_or(formats[0]);

    let available_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_present_modes failed: {e:?}"))?;

    let present_mode = if available_modes.contains(&desired_present_mode) {
        desired_present_mode
    } else if fifo_latest_ready_supported
        && available_modes.contains(&vk::PresentModeKHR::FIFO_LATEST_READY)
    {
        vk::PresentModeKHR::FIFO_LATEST_READY
    } else if available_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    };

    // Query SurfaceCapabilities2 + PresentModeCompatibility + PresentId2/PresentWait2 + PresentTiming!
    let mut surface_present_mode =
        vk::SurfacePresentModeKHR::default().present_mode(present_mode);
    let surface_info2 = vk::PhysicalDeviceSurfaceInfo2KHR::default()
        .surface(surface)
        .push_next(&mut surface_present_mode);

    let mut compat_count_query = vk::SurfacePresentModeCompatibilityKHR::default();
    let mut pid2_caps = vk::SurfaceCapabilitiesPresentId2KHR::default();
    let mut pwait2_caps = vk::SurfaceCapabilitiesPresentWait2KHR::default();
    let mut pt_caps = vk::PresentTimingSurfaceCapabilitiesEXT::default();
    let mut caps2 = vk::SurfaceCapabilities2KHR::default()
        .push_next(&mut compat_count_query)
        .push_next(&mut pid2_caps)
        .push_next(&mut pwait2_caps)
        .push_next(&mut pt_caps);
    unsafe {
        surface_caps2_loader
            .get_physical_device_surface_capabilities2(physical_device, &surface_info2, &mut caps2)
            .map_err(|e| format!("get_physical_device_surface_capabilities2 failed: {e:?}"))?;
    }

    let caps = caps2.surface_capabilities;
    // Only enable PRESENT_ID_2 / PRESENT_WAIT_2 on paced present modes (FIFO_LATEST_READY / FIFO),
    // where vkWaitForPresent2KHR is used; MAILBOX drops unpresented frames before scanout.
    let use_present_pacing = present_mode != vk::PresentModeKHR::MAILBOX;
    let present_id2_active =
        use_present_pacing && present_id2_enabled && pid2_caps.present_id2_supported == vk::TRUE;
    let present_wait2_active = present_id2_active
        && present_wait2_enabled
        && pwait2_caps.present_wait2_supported == vk::TRUE;

    let desired_stages = vk::PresentStageFlagsEXT::QUEUE_OPERATIONS_END
        | vk::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT;
    let supported_stages = pt_caps.present_stage_queries & desired_stages;
    let mut present_timing_active = present_timing_enabled
        && present_timing_loader.is_some()
        && pt_caps.present_timing_supported == vk::TRUE
        && !supported_stages.is_empty();

    let mut compatible_modes =
        vec![present_mode; (compat_count_query.present_mode_count as usize).max(1)];
    if compat_count_query.present_mode_count > 0 {
        let mut compat_fill =
            vk::SurfacePresentModeCompatibilityKHR::default().present_modes(&mut compatible_modes);
        let mut caps2_fill = vk::SurfaceCapabilities2KHR::default().push_next(&mut compat_fill);
        let _ = unsafe {
            surface_caps2_loader.get_physical_device_surface_capabilities2(
                physical_device,
                &surface_info2,
                &mut caps2_fill,
            )
        };
    }

    // Keep only modes we actually use (FIFO_LATEST_READY, MAILBOX, FIFO) so dynamic toggling is clean.
    compatible_modes.retain(|m| {
        matches!(
            *m,
            vk::PresentModeKHR::FIFO_LATEST_READY
                | vk::PresentModeKHR::MAILBOX
                | vk::PresentModeKHR::FIFO
        )
    });
    if !compatible_modes.contains(&present_mode) {
        compatible_modes.push(present_mode);
    }

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: desired_extent
                .width
                .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: desired_extent
                .height
                .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let mut image_count = caps.min_image_count + 1;
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let mut swapchain_flags = vk::SwapchainCreateFlagsKHR::DEFERRED_MEMORY_ALLOCATION;
    if present_id2_active {
        swapchain_flags |= vk::SwapchainCreateFlagsKHR::PRESENT_ID_2;
    }
    if present_wait2_active {
        swapchain_flags |= vk::SwapchainCreateFlagsKHR::PRESENT_WAIT_2;
    }
    if present_timing_active {
        swapchain_flags |= vk::SwapchainCreateFlagsKHR::PRESENT_TIMING_EXT;
    }

    let mut present_modes_info =
        vk::SwapchainPresentModesCreateInfoKHR::default().present_modes(&compatible_modes);

    let mut create_info = vk::SwapchainCreateInfoKHR::default()
        .flags(swapchain_flags)
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);
    if compatible_modes.len() > 1 {
        create_info = create_info.push_next(&mut present_modes_info);
    }

    let handle = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
        .map_err(|e| format!("create_swapchain failed: {e:?}"))?;

    let images = unsafe { swapchain_loader.get_swapchain_images(handle) }
        .map_err(|e| format!("get_swapchain_images failed: {e:?}"))?;
    let views = vec![None; images.len()];

    let mut present_timing_domain = vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER;
    let mut present_timing_domain_id = 0u64;
    let mut display_refresh_hz = None;

    if present_timing_active && let Some(pt) = present_timing_loader {
        let q_res = unsafe {
            (pt.fp().set_swapchain_present_timing_queue_size_ext)(pt.device(), handle, 16)
        };
        if q_res != vk::Result::SUCCESS {
            tracing::warn!(?q_res, "vkSetSwapchainPresentTimingQueueSizeEXT failed");
            present_timing_active = false;
        } else {
            let mut timing_props = vk::SwapchainTimingPropertiesEXT::default();
            let mut props_counter = 0u64;
            let tp_res = unsafe {
                (pt.fp().get_swapchain_timing_properties_ext)(
                    pt.device(),
                    handle,
                    &mut timing_props,
                    &mut props_counter,
                )
            };
            if tp_res == vk::Result::SUCCESS && timing_props.refresh_duration > 0 {
                display_refresh_hz = Some(1_000_000_000.0 / timing_props.refresh_duration as f64);
            }

            let mut td_count = vk::SwapchainTimeDomainPropertiesEXT::default();
            let mut td_counter = 0u64;
            let td_res = unsafe {
                (pt.fp().get_swapchain_time_domain_properties_ext)(
                    pt.device(),
                    handle,
                    &mut td_count,
                    &mut td_counter,
                )
            };
            if td_res == vk::Result::SUCCESS && td_count.time_domain_count > 0 {
                let n = td_count.time_domain_count as usize;
                let mut domains = vec![vk::TimeDomainKHR::DEVICE; n];
                let mut domain_ids = vec![0u64; n];
                let mut td_fill = vk::SwapchainTimeDomainPropertiesEXT::default();
                td_fill.time_domain_count = n as u32;
                td_fill.p_time_domains = domains.as_mut_ptr();
                td_fill.p_time_domain_ids = domain_ids.as_mut_ptr();
                let td_res2 = unsafe {
                    (pt.fp().get_swapchain_time_domain_properties_ext)(
                        pt.device(),
                        handle,
                        &mut td_fill,
                        &mut td_counter,
                    )
                };
                if td_res2 == vk::Result::SUCCESS {
                    let chosen = domains
                        .iter()
                        .position(|&d| d == vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER)
                        .or_else(|| {
                            domains
                                .iter()
                                .position(|&d| d == vk::TimeDomainKHR::PRESENT_STAGE_LOCAL_EXT)
                        })
                        .or_else(|| {
                            domains
                                .iter()
                                .position(|&d| d == vk::TimeDomainKHR::SWAPCHAIN_LOCAL_EXT)
                        })
                        .unwrap_or(0);
                    present_timing_domain = domains[chosen];
                    present_timing_domain_id = domain_ids[chosen];
                    tracing::debug!(
                        ?domains,
                        chosen_domain = ?present_timing_domain,
                        domain_id = present_timing_domain_id,
                        stages = ?supported_stages,
                        ?display_refresh_hz,
                        "VK_EXT_present_timing configured for swapchain"
                    );
                } else {
                    present_timing_active = false;
                }
            } else {
                present_timing_active = false;
            }
        }
    }

    Ok(SwapchainState {
        handle,
        format,
        extent,
        present_mode,
        compatible_modes,
        present_id2_active,
        present_wait2_active,
        present_timing_active,
        present_timing_stages: supported_stages,
        present_timing_domain,
        present_timing_domain_id,
        display_refresh_hz,
        last_scanout_ts: None,
        images,
        views,
    })
}

fn ticks_to_ms(delta: u64, domain: vk::TimeDomainKHR, qpc_freq: f64) -> f64 {
    if domain == vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER {
        (delta as f64 / qpc_freq) * 1_000.0
    } else {
        delta as f64 / 1_000_000.0
    }
}

fn poll_past_present_timings(
    pt: &ext::present_timing::Device,
    swapchain: &mut SwapchainState,
    telemetry: &mut FrameTelemetry,
    qpc_freq: f64,
) {
    let info = vk::PastPresentationTimingInfoEXT::default().swapchain(swapchain.handle);
    let mut stage_storage = [[vk::PresentStageTimeEXT::default(); 4]; 16];
    let mut timings: [vk::PastPresentationTimingEXT<'_>; 16] = std::array::from_fn(|i| {
        let mut t = vk::PastPresentationTimingEXT::default();
        t.present_stage_count = 4;
        t.p_present_stages = stage_storage[i].as_mut_ptr();
        t
    });
    let mut props =
        vk::PastPresentationTimingPropertiesEXT::default().presentation_timings(&mut timings);

    let res = unsafe { (pt.fp().get_past_presentation_timing_ext)(pt.device(), &info, &mut props) };
    if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
        return;
    }

    let count = (props.presentation_timing_count as usize).min(timings.len());
    for i in 0..count {
        let report = &timings[i];
        if report.report_complete != vk::TRUE {
            continue;
        }
        let stage_count = (report.present_stage_count as usize).min(4);
        let mut queue_end_ts = None;
        let mut first_pixel_out_ts = None;
        for s in &stage_storage[i][..stage_count] {
            if s.stage == vk::PresentStageFlagsEXT::QUEUE_OPERATIONS_END && s.time > 0 {
                queue_end_ts = Some(s.time);
            } else if s.stage == vk::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT && s.time > 0 {
                first_pixel_out_ts = Some(s.time);
            }
        }

        let domain = report.time_domain;
        let gpu_to_scanout_ms = match (queue_end_ts, first_pixel_out_ts) {
            (Some(q), Some(f)) if f >= q => Some(ticks_to_ms(f - q, domain, qpc_freq)),
            _ => None,
        };
        let scanout_interval_ms = if let Some(f) = first_pixel_out_ts {
            let iv = swapchain
                .last_scanout_ts
                .filter(|&prev| f > prev)
                .map(|prev| ticks_to_ms(f - prev, domain, qpc_freq));
            swapchain.last_scanout_ts = Some(f);
            iv
        } else {
            None
        };

        if gpu_to_scanout_ms.is_some() || scanout_interval_ms.is_some() {
            telemetry.record_scanout(PresentScanoutSample {
                gpu_to_scanout_ms,
                scanout_interval_ms,
            });
        }
    }
}

/// Allocates a single suballocated `DEVICE_LOCAL` arena (with `VK_EXT_memory_priority`) for all 3 PBR
/// textures and uploads all 27 mipmaps directly from CPU memory via Vulkan 1.4 `hostImageCopy`.
#[allow(clippy::too_many_arguments)]
fn create_pbr_texture_arena(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    albedo_cpu: &ProceduralTexture,
    arm_cpu: &ProceduralTexture,
    normal_cpu: &ProceduralTexture,
    memory_priority_enabled: bool,
) -> Result<DeviceTextureArena, String> {
    let _span = tracing::debug_span!("pbr_texture_arena_upload").entered();

    let specs = [
        (albedo_cpu, vk::Format::R8G8B8A8_SRGB),
        (arm_cpu, vk::Format::R8G8B8A8_UNORM),
        (normal_cpu, vk::Format::R8G8B8A8_UNORM),
    ];

    let mut images = [vk::Image::null(); 3];
    let mut offsets = [0u64; 3];
    let mut total_size = 0u64;
    let mut common_type_bits = u32::MAX;

    for (i, (tex, format)) in specs.iter().enumerate() {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(*format)
            .extent(vk::Extent3D {
                width: tex.width,
                height: tex.height,
                depth: 1,
            })
            .mip_levels(tex.mips.len() as u32)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        images[i] = unsafe { device.create_image(&info, None) }
            .map_err(|e| format!("create_image(pbr[{i}]) failed: {e:?}"))?;
        let reqs = unsafe { device.get_image_memory_requirements(images[i]) };
        let offset = align_up(total_size, reqs.alignment.max(1));
        offsets[i] = offset;
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
    }

    let mem_type = find_memory_type(
        instance,
        physical_device,
        common_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.85);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(total_size)
        .memory_type_index(mem_type);
    if memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(pbr_texture_arena) failed: {e:?}"))?;

    for i in 0..3 {
        unsafe { device.bind_image_memory(images[i], memory, offsets[i]) }
            .map_err(|e| format!("bind_image_memory(pbr[{i}]) failed: {e:?}"))?;
    }

    // Batch all 3 host layout transitions into a single Vulkan 1.4 vkTransitionImageLayout call!
    let transitions: [vk::HostImageLayoutTransitionInfo<'_>; 3] = std::array::from_fn(|i| {
        vk::HostImageLayoutTransitionInfo::default()
            .image(images[i])
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: specs[i].0.mips.len() as u32,
                base_array_layer: 0,
                layer_count: 1,
            })
    });
    unsafe { v14_fn.transition_image_layout(device, &transitions)? };

    for (i, (tex, _)) in specs.iter().enumerate() {
        let regions: Vec<vk::MemoryToImageCopy<'_>> = tex
            .mips
            .iter()
            .enumerate()
            .map(|(level, mip)| {
                vk::MemoryToImageCopy::default()
                    .host_pointer(mip.rgba.as_ptr().cast())
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: mip.width,
                        height: mip.height,
                        depth: 1,
                    })
            })
            .collect();
        let copy_info = vk::CopyMemoryToImageInfo::default()
            .dst_image(images[i])
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&regions);
        unsafe { v14_fn.copy_memory_to_image(device, &copy_info)? };
    }

    tracing::debug!(
        arena_bytes = total_size,
        textures = 3,
        "Suballocated PBR texture arena uploaded via batched hostImageCopy"
    );

    Ok(DeviceTextureArena {
        memory,
        albedo: TextureEntry {
            image: images[0],
            format: specs[0].1,
            mip_levels: albedo_cpu.mips.len() as u32,
        },
        arm: TextureEntry {
            image: images[1],
            format: specs[1].1,
            mip_levels: arm_cpu.mips.len() as u32,
        },
        normal: TextureEntry {
            image: images[2],
            format: specs[2].1,
            mip_levels: normal_cpu.mips.len() as u32,
        },
    })
}

unsafe fn destroy_pbr_texture_arena(device: &Device, arena: &DeviceTextureArena) {
    unsafe {
        device.destroy_image(arena.normal.image, None);
        device.destroy_image(arena.arm.image, None);
        device.destroy_image(arena.albedo.image, None);
        device.free_memory(arena.memory, None);
    }
}

/// Allocates ONE suballocated host-visible BDA memory arena (with `VK_EXT_memory_priority = 1.0`)
/// holding:
///   0. `vertices`      (raw 64-bit `Vertex*` BDA)
///   1. `meshlets`      (raw 64-bit `Meshlet*` BDA)
///   2. `tri_indices`   (raw 64-bit packed `uint8_t*` BDA)
///   3. `resource_heap` (pure image-only `VK_EXT_descriptor_heap`, zero buffer descriptors!)
///   4. `sampler_heap`  (`VK_EXT_descriptor_heap` sampler heap)
///   5. `dgc_cmds`      (persistently mapped per-frame `DgcMeshDrawCommand` stream for DGC)
#[allow(clippy::too_many_arguments)]
fn create_host_bda_arena_and_heaps(
    instance: &Instance,
    desc_heap_instance: &ext::descriptor_heap::Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    descriptor_heap: &ext::descriptor_heap::Device,
    texture_arena: &DeviceTextureArena,
    zero_init_memory: bool,
    memory_priority_enabled: bool,
) -> Result<(HostBdaArena, DescriptorHeaps), String> {
    let mut heap_props = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut heap_props);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    let get_desc_size = |ty: vk::DescriptorType| -> u64 {
        unsafe {
            (desc_heap_instance.fp().get_physical_device_descriptor_size_ext)(physical_device, ty)
        }
    };
    let img_desc_size = get_desc_size(vk::DescriptorType::SAMPLED_IMAGE);
    let samp_desc_size = get_desc_size(vk::DescriptorType::SAMPLER);

    let img_align = heap_props.image_descriptor_alignment.max(1);
    let res_heap_align = heap_props.resource_heap_alignment.max(1);
    let samp_heap_align = heap_props.sampler_heap_alignment.max(1);

    // Pure image-only Resource Heap: [albedo (0) | arm (1) | normal (2) | driver reserved]
    // All geometry buffers are accessed directly via raw 64-bit PhysicalStorageBuffer BDA pointers!
    let img_stride = img_desc_size.max(img_align);
    let albedo_desc_offset = 0u64;
    let arm_desc_offset = img_stride;
    let normal_desc_offset = img_stride * 2;
    let resource_reserved_offset = align_up(normal_desc_offset + img_stride, res_heap_align);
    let resource_reserved_size = heap_props.min_resource_heap_reserved_range;
    let resource_heap_size = align_up(
        resource_reserved_offset + resource_reserved_size,
        res_heap_align,
    );

    let sampler_desc_offset = 0u64;
    let sampler_reserved_offset = align_up(sampler_desc_offset + samp_desc_size, samp_heap_align);
    let sampler_reserved_size = heap_props.min_sampler_heap_reserved_range;
    let sampler_heap_size = align_up(
        sampler_reserved_offset + sampler_reserved_size,
        samp_heap_align,
    );

    let albedo_desc_idx = (albedo_desc_offset / img_desc_size.max(1)) as u32;
    let arm_desc_idx = (arm_desc_offset / img_desc_size.max(1)) as u32;
    let normal_desc_idx = (normal_desc_offset / img_desc_size.max(1)) as u32;
    let sampler_desc_idx = (sampler_desc_offset / samp_desc_size.max(1)) as u32;

    let vertices = cube_vertices();
    let vertex_bytes = bytemuck::cast_slice(&vertices);
    let meshlet_bytes = bytemuck::cast_slice(&CUBE_MESHLETS);
    let dgc_cmds_bytes = (FRAMES_IN_FLIGHT * mem::size_of::<DgcMeshDrawCommand>()) as vk::DeviceSize;

    let buf_specs = [
        (
            vertex_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            meshlet_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            CUBE_MESHLET_INDICES_U8.len() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            resource_heap_size + res_heap_align,
            vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            sampler_heap_size + samp_heap_align,
            vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
        (
            dgc_cmds_bytes,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
    ];

    let mut buffers = [vk::Buffer::null(); 6];
    let mut mem_offsets = [0u64; 6];
    let mut total_size = 0u64;
    let mut common_type_bits = u32::MAX;

    for (i, &(size, usage)) in buf_specs.iter().enumerate() {
        buffers[i] = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create_buffer(arena[{i}]) failed: {e:?}"))?;
        let reqs = unsafe { device.get_buffer_memory_requirements(buffers[i]) };
        let align = reqs.alignment.max(16);
        let offset = align_up(total_size, align);
        mem_offsets[i] = offset;
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
    }

    let mem_type = find_memory_type(
        instance,
        physical_device,
        common_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .or_else(|_| {
        find_memory_type(
            instance,
            physical_device,
            common_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    })?;

    let mut alloc_flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
    if zero_init_memory {
        alloc_flags |= vk::MemoryAllocateFlags::ZERO_INITIALIZE_EXT;
    }
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(alloc_flags);
    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(total_size)
        .memory_type_index(mem_type)
        .push_next(&mut flags_info);
    if memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }

    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(host_bda_arena) failed: {e:?}"))?;

    let mut bdas = [0u64; 6];
    for i in 0..6 {
        unsafe { device.bind_buffer_memory(buffers[i], memory, mem_offsets[i]) }
            .map_err(|e| format!("bind_buffer_memory(arena[{i}]) failed: {e:?}"))?;
        bdas[i] = unsafe {
            device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffers[i]))
        };
    }

    let res_base_pad = align_up(bdas[3], res_heap_align) - bdas[3];
    let samp_base_pad = align_up(bdas[4], samp_heap_align) - bdas[4];
    let resource_bind_range = vk::DeviceAddressRangeEXT {
        address: bdas[3] + res_base_pad,
        size: resource_heap_size,
    };
    let sampler_bind_range = vk::DeviceAddressRangeEXT {
        address: bdas[4] + samp_base_pad,
        size: sampler_heap_size,
    };

    // Keep the arena persistently mapped via vkMapMemory2 so per-frame DGC stream updates are 1 memcpy!
    let dgc_cmds_mapped = unsafe {
        let arena_ptr = v14_fn.map_memory2(device, memory, 0, total_size)? as *mut u8;

        ptr::copy_nonoverlapping(
            vertex_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[0] as usize),
            vertex_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            meshlet_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[1] as usize),
            meshlet_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            CUBE_MESHLET_INDICES_U8.as_ptr(),
            arena_ptr.add(mem_offsets[2] as usize),
            CUBE_MESHLET_INDICES_U8.len(),
        );

        let res_ptr = arena_ptr.add((mem_offsets[3] + res_base_pad) as usize);
        let samp_ptr = arena_ptr.add((mem_offsets[4] + samp_base_pad) as usize);

        let make_view_info = |tex: &TextureEntry| {
            vk::ImageViewCreateInfo::default()
                .image(tex.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(tex.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: tex.mip_levels,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        let albedo_view_info = make_view_info(&texture_arena.albedo);
        let arm_view_info = make_view_info(&texture_arena.arm);
        let normal_view_info = make_view_info(&texture_arena.normal);

        let albedo_img_desc = vk::ImageDescriptorInfoEXT::default()
            .view(&albedo_view_info)
            .layout(vk::ImageLayout::GENERAL);
        let arm_img_desc = vk::ImageDescriptorInfoEXT::default()
            .view(&arm_view_info)
            .layout(vk::ImageLayout::GENERAL);
        let normal_img_desc = vk::ImageDescriptorInfoEXT::default()
            .view(&normal_view_info)
            .layout(vk::ImageLayout::GENERAL);

        let resources = [
            vk::ResourceDescriptorInfoEXT::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .data(vk::ResourceDescriptorDataEXT {
                    p_image: &albedo_img_desc,
                }),
            vk::ResourceDescriptorInfoEXT::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .data(vk::ResourceDescriptorDataEXT {
                    p_image: &arm_img_desc,
                }),
            vk::ResourceDescriptorInfoEXT::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .data(vk::ResourceDescriptorDataEXT {
                    p_image: &normal_img_desc,
                }),
        ];
        let res_dst_ranges = [
            vk::HostAddressRangeEXT {
                address: res_ptr.add(albedo_desc_offset as usize).cast(),
                size: img_desc_size as usize,
                ..Default::default()
            },
            vk::HostAddressRangeEXT {
                address: res_ptr.add(arm_desc_offset as usize).cast(),
                size: img_desc_size as usize,
                ..Default::default()
            },
            vk::HostAddressRangeEXT {
                address: res_ptr.add(normal_desc_offset as usize).cast(),
                size: img_desc_size as usize,
                ..Default::default()
            },
        ];

        let r_res = (descriptor_heap.fp().write_resource_descriptors_ext)(
            device.handle(),
            resources.len() as u32,
            resources.as_ptr(),
            res_dst_ranges.as_ptr(),
        );

        let sampler_info = [vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .anisotropy_enable(true)
            .max_anisotropy(8.0)
            .min_lod(0.0)
            .max_lod(vk::LOD_CLAMP_NONE)];
        let samp_dst_range = [vk::HostAddressRangeEXT {
            address: samp_ptr.add(sampler_desc_offset as usize).cast(),
            size: samp_desc_size as usize,
            ..Default::default()
        }];
        let s_res = (descriptor_heap.fp().write_sampler_descriptors_ext)(
            device.handle(),
            sampler_info.len() as u32,
            sampler_info.as_ptr(),
            samp_dst_range.as_ptr(),
        );

        if r_res != vk::Result::SUCCESS {
            let _ = v14_fn.unmap_memory2(device, memory);
            return Err(format!("vkWriteResourceDescriptorsEXT failed: {r_res:?}"));
        }
        if s_res != vk::Result::SUCCESS {
            let _ = v14_fn.unmap_memory2(device, memory);
            return Err(format!("vkWriteSamplerDescriptorsEXT failed: {s_res:?}"));
        }

        arena_ptr.add(mem_offsets[5] as usize).cast::<DgcMeshDrawCommand>()
    };

    tracing::debug!(
        arena_bytes = total_size,
        img_desc_size,
        samp_desc_size,
        resource_heap_size,
        sampler_heap_size,
        max_push_data_size = heap_props.max_push_data_size,
        "Suballocated host BDA arena (raw BDA meshlets + image-only resource heap + DGC stream) initialized"
    );

    let arena = HostBdaArena {
        memory,
        vertices: SubBuffer {
            buffer: buffers[0],
            device_address: bdas[0],
        },
        meshlets: SubBuffer {
            buffer: buffers[1],
            device_address: bdas[1],
        },
        tri_indices: SubBuffer {
            buffer: buffers[2],
            device_address: bdas[2],
        },
        resource_heap: SubBuffer {
            buffer: buffers[3],
            device_address: bdas[3],
        },
        sampler_heap: SubBuffer {
            buffer: buffers[4],
            device_address: bdas[4],
        },
        dgc_cmds: SubBuffer {
            buffer: buffers[5],
            device_address: bdas[5],
        },
        dgc_cmds_mapped,
    };
    let heaps = DescriptorHeaps {
        resource_bind_range,
        resource_reserved_offset,
        resource_reserved_size,
        sampler_bind_range,
        sampler_reserved_offset,
        sampler_reserved_size,
        albedo_desc_idx,
        arm_desc_idx,
        normal_desc_idx,
        sampler_desc_idx,
    };
    Ok((arena, heaps))
}

unsafe fn destroy_host_bda_arena(
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    arena: &HostBdaArena,
) {
    unsafe {
        let _ = v14_fn.unmap_memory2(device, arena.memory);
        device.destroy_buffer(arena.dgc_cmds.buffer, None);
        device.destroy_buffer(arena.sampler_heap.buffer, None);
        device.destroy_buffer(arena.resource_heap.buffer, None);
        device.destroy_buffer(arena.tri_indices.buffer, None);
        device.destroy_buffer(arena.meshlets.buffer, None);
        device.destroy_buffer(arena.vertices.buffer, None);
        device.free_memory(arena.memory, None);
    }
}

/// Creates `VK_EXT_device_generated_commands` layout (`PUSH_DATA` + `DRAW_MESH_TASKS`) and
/// device-local preprocess scratch buffer sized from `vkGetGeneratedCommandsMemoryRequirementsEXT`.
fn create_dgc_state(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    dgc: &ext::device_generated_commands::Device,
    shaders: [vk::ShaderEXT; 3],
    memory_priority_enabled: bool,
) -> Result<DgcState, String> {
    let stages = vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::MESH_EXT
        | vk::ShaderStageFlags::FRAGMENT;

    let push_data_token = vk::IndirectCommandsPushConstantTokenEXT::default().update_range(
        vk::PushConstantRange {
            stage_flags: stages,
            offset: 0,
            size: mem::size_of::<FramePushConstants>() as u32,
        },
    );
    let tokens = [
        vk::IndirectCommandsLayoutTokenEXT::default()
            .ty(vk::IndirectCommandsTokenTypeEXT::PUSH_DATA)
            .offset(0)
            .data(vk::IndirectCommandsTokenDataEXT {
                p_push_constant: &push_data_token,
            }),
        vk::IndirectCommandsLayoutTokenEXT::default()
            .ty(vk::IndirectCommandsTokenTypeEXT::DRAW_MESH_TASKS)
            .offset(mem::size_of::<FramePushConstants>() as u32),
    ];

    let layout_info = vk::IndirectCommandsLayoutCreateInfoEXT::default()
        .flags(vk::IndirectCommandsLayoutUsageFlagsEXT::empty())
        .shader_stages(stages)
        .indirect_stride(mem::size_of::<DgcMeshDrawCommand>() as u32)
        .pipeline_layout(vk::PipelineLayout::null())
        .tokens(&tokens);

    let mut layout = vk::IndirectCommandsLayoutEXT::null();
    let res = unsafe {
        (dgc.fp().create_indirect_commands_layout_ext)(
            dgc.device(),
            &layout_info,
            ptr::null(),
            &mut layout,
        )
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("vkCreateIndirectCommandsLayoutEXT failed: {res:?}"));
    }

    let mut shader_info = vk::GeneratedCommandsShaderInfoEXT::default().shaders(&shaders);
    let req_info = vk::GeneratedCommandsMemoryRequirementsInfoEXT::default()
        .indirect_commands_layout(layout)
        .max_sequence_count(1)
        .max_draw_count(1)
        .push_next(&mut shader_info);
    let mut mem_reqs2 = vk::MemoryRequirements2::default();
    unsafe {
        (dgc.fp().get_generated_commands_memory_requirements_ext)(
            dgc.device(),
            &req_info,
            &mut mem_reqs2,
        );
    }
    let reqs = mem_reqs2.memory_requirements;

    let (preprocess_buffer, preprocess_memory, preprocess_address, preprocess_size) =
        if reqs.size > 0 {
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(reqs.size)
                        .usage(
                            vk::BufferUsageFlags::INDIRECT_BUFFER
                                | vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
            }
            .map_err(|e| format!("create_buffer(dgc_preprocess) failed: {e:?}"))?;
            let buf_reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let type_bits = reqs.memory_type_bits & buf_reqs.memory_type_bits;
            let mem_type = find_memory_type(
                instance,
                physical_device,
                if type_bits != 0 {
                    type_bits
                } else {
                    buf_reqs.memory_type_bits
                },
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let mut flags_info =
                vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(buf_reqs.size.max(reqs.size))
                .memory_type_index(mem_type)
                .push_next(&mut flags_info);
            if memory_priority_enabled {
                alloc_info = alloc_info.push_next(&mut priority_info);
            }
            let memory = unsafe { device.allocate_memory(&alloc_info, None) }
                .map_err(|e| format!("allocate_memory(dgc_preprocess) failed: {e:?}"))?;
            unsafe { device.bind_buffer_memory(buffer, memory, 0) }
                .map_err(|e| format!("bind_buffer_memory(dgc_preprocess) failed: {e:?}"))?;
            let addr = unsafe {
                device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            };
            (buffer, memory, addr, reqs.size)
        } else {
            (vk::Buffer::null(), vk::DeviceMemory::null(), 0, 0)
        };

    tracing::debug!(
        preprocess_size,
        stride = mem::size_of::<DgcMeshDrawCommand>(),
        "VK_EXT_device_generated_commands layout & preprocess buffer initialized"
    );

    Ok(DgcState {
        layout,
        preprocess_buffer,
        preprocess_memory,
        preprocess_address,
        preprocess_size,
    })
}

unsafe fn destroy_dgc_state(
    device: &Device,
    dgc: &ext::device_generated_commands::Device,
    state: &DgcState,
) {
    unsafe {
        if state.preprocess_buffer != vk::Buffer::null() {
            device.destroy_buffer(state.preprocess_buffer, None);
        }
        if state.preprocess_memory != vk::DeviceMemory::null() {
            device.free_memory(state.preprocess_memory, None);
        }
        (dgc.fp().destroy_indirect_commands_layout_ext)(dgc.device(), state.layout, ptr::null());
    }
}

/// Loads pre-compiled native GPU shader binaries from `.shader_cache/` (`VK_SHADER_CODE_TYPE_BINARY_EXT`)
/// for our 3 linked stages (Task -> Mesh -> MaterialX OpenPBR Fragment), or compiles from Slang SPIR-V
/// and persists the driver binaries via `vkGetShaderBinaryDataEXT`.
fn create_or_load_mesh_shader_objects(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    shader_object: &ext::shader_object::Device,
) -> Result<(vk::ShaderEXT, vk::ShaderEXT, vk::ShaderEXT), String> {
    let start = Instant::now();

    let mut so_props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
    let core_props = {
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut so_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        props2.properties
    };

    let cache_hash = fnv1a_hash(&[
        &core_props.vendor_id.to_le_bytes(),
        &core_props.device_id.to_le_bytes(),
        &core_props.driver_version.to_le_bytes(),
        &so_props.shader_binary_uuid,
        &so_props.shader_binary_version.to_le_bytes(),
        TASK_SPV,
        MESH_SPV,
        FRAG_SPV,
    ]);

    let cache_dir = PathBuf::from(SHADER_CACHE_DIR);
    let task_cache_path = cache_dir.join(format!("cube_{cache_hash:016x}.task.bin"));
    let mesh_cache_path = cache_dir.join(format!("cube_{cache_hash:016x}.mesh.bin"));
    let frag_cache_path = cache_dir.join(format!("cube_{cache_hash:016x}.frag.bin"));

    let bin_flags = vk::ShaderCreateFlagsEXT::DESCRIPTOR_HEAP
        | vk::ShaderCreateFlagsEXT::INDIRECT_BINDABLE;

    if let (Ok(task_bin), Ok(mesh_bin), Ok(frag_bin)) = (
        fs::read(&task_cache_path),
        fs::read(&mesh_cache_path),
        fs::read(&frag_cache_path),
    ) {
        let bin_infos = [
            vk::ShaderCreateInfoEXT::default()
                .flags(bin_flags)
                .stage(vk::ShaderStageFlags::TASK_EXT)
                .next_stage(vk::ShaderStageFlags::MESH_EXT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&task_bin)
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(bin_flags)
                .stage(vk::ShaderStageFlags::MESH_EXT)
                .next_stage(vk::ShaderStageFlags::FRAGMENT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&mesh_bin)
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(bin_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&frag_bin)
                .name(c"main"),
        ];

        match unsafe { shader_object.create_shaders(&bin_infos, None) } {
            Ok(shaders) => {
                tracing::info!(
                    cache_hit = true,
                    shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
                    task_binary_bytes = task_bin.len(),
                    mesh_binary_bytes = mesh_bin.len(),
                    frag_binary_bytes = frag_bin.len(),
                    "Loaded native Task/Mesh/OpenPBR shader objects from disk cache (VK_SHADER_CODE_TYPE_BINARY_EXT)"
                );
                return Ok((shaders[0], shaders[1], shaders[2]));
            }
            Err((partial, err)) => {
                for s in partial {
                    if s != vk::ShaderEXT::null() {
                        unsafe { shader_object.destroy_shader(s, None) };
                    }
                }
                tracing::warn!(
                    ?err,
                    "Cached shader binary rejected by driver; recompiling from SPIR-V"
                );
            }
        }
    }

    let heap_flags = vk::ShaderCreateFlagsEXT::LINK_STAGE | bin_flags;
    let shader_infos = [
        vk::ShaderCreateInfoEXT::default()
            .flags(heap_flags)
            .stage(vk::ShaderStageFlags::TASK_EXT)
            .next_stage(vk::ShaderStageFlags::MESH_EXT)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(TASK_SPV)
            .name(c"main"),
        vk::ShaderCreateInfoEXT::default()
            .flags(heap_flags)
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .next_stage(vk::ShaderStageFlags::FRAGMENT)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(MESH_SPV)
            .name(c"main"),
        vk::ShaderCreateInfoEXT::default()
            .flags(heap_flags)
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .next_stage(vk::ShaderStageFlags::empty())
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(FRAG_SPV)
            .name(c"main"),
    ];

    let shaders = unsafe { shader_object.create_shaders(&shader_infos, None) }.map_err(|(_, e)| {
        format!("vkCreateShadersEXT (TASK + MESH + FRAGMENT + DESCRIPTOR_HEAP + INDIRECT_BINDABLE) failed: {e:?}")
    })?;

    let mut task_bin_len = 0usize;
    let mut mesh_bin_len = 0usize;
    let mut frag_bin_len = 0usize;
    if let (Ok(task_bin), Ok(mesh_bin), Ok(frag_bin)) = (
        unsafe { shader_object.get_shader_binary_data(shaders[0]) },
        unsafe { shader_object.get_shader_binary_data(shaders[1]) },
        unsafe { shader_object.get_shader_binary_data(shaders[2]) },
    ) {
        task_bin_len = task_bin.len();
        mesh_bin_len = mesh_bin.len();
        frag_bin_len = frag_bin.len();
        if fs::create_dir_all(&cache_dir).is_ok() {
            let _ = fs::write(&task_cache_path, &task_bin);
            let _ = fs::write(&mesh_cache_path, &mesh_bin);
            let _ = fs::write(&frag_cache_path, &frag_bin);
        }
    }

    tracing::info!(
        cache_hit = false,
        shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
        task_spv_bytes = TASK_SPV.len(),
        task_binary_bytes = task_bin_len,
        mesh_spv_bytes = MESH_SPV.len(),
        mesh_binary_bytes = mesh_bin_len,
        frag_spv_bytes = FRAG_SPV.len(),
        frag_binary_bytes = frag_bin_len,
        "Compiled Task/Mesh/OpenPBR shader objects from Slang SPIR-V and saved native binaries"
    );

    Ok((shaders[0], shaders[1], shaders[2]))
}

fn create_timeline_semaphore(device: &Device) -> Result<vk::Semaphore, String> {
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
    unsafe { device.create_semaphore(&create_info, None) }
        .map_err(|e| format!("create_semaphore(timeline) failed: {e:?}"))
}

fn create_frame_slots(
    device: &Device,
    queue_family_index: u32,
    obs: &GpuObservability,
) -> Result<Vec<FrameSlot>, String> {
    let mut slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
    for i in 0..FRAMES_IN_FLIGHT {
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(|e| format!("create_command_pool failed: {e:?}"))?;

        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?[0];

        let acquire_semaphore = unsafe {
            device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| format!("create_semaphore(acquire) failed: {e:?}"))?;

        let present_semaphore = unsafe {
            device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| format!("create_semaphore(present) failed: {e:?}"))?;

        let present_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create_fence(present) failed: {e:?}"))?;

        let timestamp_pool = create_timestamp_query_pool(device)?;
        if let Ok(name) = CString::new(format!("FrameSlot[{i}] Timestamp QueryPool")) {
            obs.set_object_name(timestamp_pool, &name);
        }

        slots.push(FrameSlot {
            command_pool: pool,
            command_buffer,
            acquire_semaphore,
            present_semaphore,
            present_fence,
            present_fence_in_use: false,
            timeline_value: 0,
            timestamp_pool,
            has_timestamps: false,
            submit_qpc: 0,
        });
    }
    Ok(slots)
}

fn find_memory_type(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    required_props: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        let supported = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(required_props);
        if supported && has_props {
            return Ok(i);
        }
    }
    Err(format!(
        "No matching Vulkan memory type for flags {required_props:?}"
    ))
}
