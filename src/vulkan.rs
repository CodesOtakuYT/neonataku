use std::f32::consts::TAU;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

use crate::camera::OrbitCamera;
use crate::gltf_loader::{LoadedScene, load_gltf_scene};
use crate::ibl::{IblAssets, generate_studio_ibl};
use crate::math::{Mat4, extract_frustum_planes_reverse_z};
use crate::mesh::{MaterialGpu, MeshAsset, Meshlet, OrbitSeed, SceneGeometry, Vertex};
use crate::observability::{
    FrameTelemetry, GpuObservability, PresentScanoutSample, qpc_frequency, qpc_now,
};
use crate::texture::{TextureSource, generate_pbr_texture_set, solid_texture_1x1};

const CULL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cull.comp.spv"));
const TASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene.task.spv"));
const MESH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene.mesh.spv"));
const FRAG_OPENPBR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cube.frag.spv"));
const FRAG_HOLO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/holo.frag.spv"));
const FRAG_DEBUG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/debug.frag.spv"));

const FRAMES_IN_FLIGHT: usize = 2;
const MAX_INSTANCES: usize = 16_384;
const DEFAULT_INSTANCES: u32 = 4_096;
const CLEAR_COLOR: [f32; 4] = [0.02, 0.024, 0.045, 1.0];
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const SHADER_CACHE_DIR: &str = ".shader_cache";

/// `VkIndirectExecutionSetEXT` shader slots (indices 0..2 populated via `pInitialShaders`):
///   0 = Task shader
///   1 = Mesh shader
///   2 = MaterialX 1.39.6 OpenPBR Surface Fragment shader
///   3 = Holographic Tech-Accent Fragment shader
///   4 = Meshlet Cluster & Normal Inspector Fragment shader
const SHADER_SLOT_OPENPBR: u32 = 2;
const SHADER_SLOT_HOLO: u32 = 3;
const SHADER_SLOT_DEBUG: u32 = 4;
const EXEC_SET_MAX_SHADERS: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DrawData {
    mvp: Mat4,
    model: Mat4,
    tint_roughness: [f32; 4],
    metal_params: [f32; 4],
    meshlet_offset: u32,
    meshlet_count: u32,
    instance_id: u32,
    _pad0: u32,
}

/// Ultra-lean 48-byte GPU-generated indirect command sequence written by `cull.comp.slang` into
/// `DEVICE_LOCAL` VRAM (15x less push-data than 240 B inline constants!):
///   Token 0 (`EXECUTION_SET`, offset 0):     binds `[FRAGMENT, TASK_EXT, MESH_EXT]` shader objects
///   Token 1 (`PUSH_DATA`, offset 16):        updates 16 B (`DrawData*`, `SceneGlobals*`) BDA pair
///   Token 2 (`DRAW_MESH_TASKS`, offset 32):  dispatches `Task -> Mesh -> Fragment` workgroups
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DgcMeshDrawCommand {
    frag_shader_idx: u32,
    task_shader_idx: u32,
    mesh_shader_idx: u32,
    _pad_exec: u32,
    draw_data_bda: u64,
    globals_bda: u64,
    dispatch: [u32; 3],
    _pad_end: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SceneGlobals {
    view_proj: Mat4,
    frustum_planes: [[f32; 4]; 6],
    camera_pos_time: [f32; 4],
    instances_bda: u64,
    meshes_bda: u64,
    out_cmds_bda: u64,
    out_draw_count_bda: u64,
    out_draw_data_bda: u64,
    materials_bda: u64,
    vertices_bda: u64,
    meshlets_bda: u64,
    meshlet_verts_bda: u64,
    meshlet_tris_bda: u64,
    instance_count: u32,
    forced_shader_idx: u32,
    debug_mode: u32,
    sampler_desc_idx: u32,
    env_cubemap_idx: u32,
    brdf_lut_idx: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CullPushConstants {
    globals_bda: u64,
    globals_bda_copy: u64,
}

// Compile-time layout guarantees matching Slang `-fvk-use-scalar-layout` byte-for-byte.
const _: () = assert!(mem::size_of::<Vertex>() == 80);
const _: () = assert!(mem::size_of::<Meshlet>() == 64);
const _: () = assert!(mem::size_of::<MeshAsset>() == 32);
const _: () = assert!(mem::size_of::<MaterialGpu>() == 64);
const _: () = assert!(mem::size_of::<OrbitSeed>() == 64);
const _: () = assert!(mem::size_of::<DrawData>() == 176);
const _: () = assert!(mem::size_of::<DgcMeshDrawCommand>() == 48);
const _: () = assert!(mem::offset_of!(DgcMeshDrawCommand, draw_data_bda) == 16);
const _: () = assert!(mem::offset_of!(DgcMeshDrawCommand, dispatch) == 32);
const _: () = assert!(mem::size_of::<SceneGlobals>() == 288);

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

fn render_mode_name(mode: u32) -> &'static str {
    match mode {
        0 => "OpenPBR + Holo (Multi-Shader DGC)",
        1 => "Meshlet Clusters (64v/124t)",
        _ => "World Normals",
    }
}

/// Deterministic hash in `[0.0, 1.0)` for procedural 16,384-object spiral galaxy layout.
#[inline]
fn hash_f32(mut x: u32) -> f32 {
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    (x as f32) / (u32::MAX as f32)
}

/// Generates `count` static `OrbitSeed`s uploaded ONCE to GPU memory; all live orbital kinematics,
/// frustum culling, and automatic LOD0/LOD1 selection run 100% on the GPU in `cull.comp.slang`!
fn generate_galaxy_seeds(count: usize) -> Vec<OrbitSeed> {
    let mut seeds = Vec::with_capacity(count);

    // 0: Central Hero Torus Knot (LOD0 always, warm titanium-gold MaterialX OpenPBR)
    seeds.push(OrbitSeed {
        orbit_params: [0.0, 0.0, 0.0, 0.0],
        transform_params: [0.0, 1.15, 0.45, 0.28],
        tint_roughness: [1.05, 0.94, 0.80, 0.70],
        material_mesh: [0.0, 0.0, 1.0, SHADER_SLOT_OPENPBR as f32],
    });

    // 1..=12: Inner orbital ring of 12 Beveled Cubes
    let cube_palette: [[f32; 3]; 6] = [
        [1.00, 0.50, 0.58],
        [0.32, 0.96, 0.78],
        [0.42, 0.68, 1.00],
        [1.00, 0.82, 0.36],
        [0.82, 0.56, 1.00],
        [0.32, 0.90, 1.00],
    ];
    for i in 0..12usize {
        if seeds.len() >= count {
            break;
        }
        let c = cube_palette[i % cube_palette.len()];
        seeds.push(OrbitSeed {
            orbit_params: [2.25, 0.28, (i as f32 / 12.0) * TAU, 0.48],
            transform_params: [0.0, 0.46, 0.75, 0.55],
            tint_roughness: [c[0], c[1], c[2], 0.65 + 0.45 * ((i % 3) as f32 / 2.0)],
            material_mesh: [0.0, 2.0, 1.0, SHADER_SLOT_OPENPBR as f32],
        });
    }

    // 13..=20: 8 Holographic Tech Rings in mid orbit
    let holo_palette: [[f32; 3]; 4] = [
        [0.20, 0.92, 1.00],
        [1.00, 0.32, 0.78],
        [0.38, 1.00, 0.62],
        [1.00, 0.68, 0.22],
    ];
    for i in 0..8usize {
        if seeds.len() >= count {
            break;
        }
        let c = holo_palette[i % holo_palette.len()];
        seeds.push(OrbitSeed {
            orbit_params: [3.05, -0.34, (i as f32 / 8.0) * TAU, 0.85],
            transform_params: [0.0, 0.66, 0.85, 0.65],
            tint_roughness: [c[0], c[1], c[2], 0.30],
            material_mesh: [0.0, 6.0, 1.0, SHADER_SLOT_HOLO as f32],
        });
    }

    // 21..count: 4-arm 3D spiral galaxy + halo spanning radius 3.8..42.0!
    while seeds.len() < count {
        let idx = seeds.len() as u32;
        let r0 = hash_f32(idx * 4 + 1);
        let r1 = hash_f32(idx * 4 + 2);
        let r2 = hash_f32(idx * 4 + 3);
        let r3 = hash_f32(idx * 4 + 4);

        let arm = (idx % 4) as f32;
        let radial_t = r0.powf(0.72);
        let radius = 3.8 + radial_t * 38.0;
        let spiral_twist = radial_t * 4.8;
        let scatter = (r1 - 0.5) * (0.55 + radial_t * 0.9);
        let angle = (arm / 4.0) * TAU + spiral_twist + scatter;

        let orbit_speed = (0.36 / (1.0 + radial_t * 3.5)) * if idx % 7 == 0 { -1.0 } else { 1.0 };
        let base_y = (r2 - 0.5) * (3.2 + radial_t * 14.0);
        let vert_amp = 0.25 + r3 * 0.75;
        let scale = 0.24 + r3 * 0.42;

        let (lod0_idx, shader_slot, tint) = if idx % 5 == 0 {
            let c = holo_palette[(idx as usize) % holo_palette.len()];
            (6.0, SHADER_SLOT_HOLO as f32, c)
        } else {
            let lod0 = match idx % 3 {
                0 => 4.0, // Geodesic Orb
                1 => 2.0, // Beveled Cube
                _ => 0.0, // Torus Knot
            };
            let hue = angle + radial_t * 2.5;
            let c = [
                0.68 + 0.32 * hue.cos(),
                0.68 + 0.32 * (hue + 2.094).cos(),
                0.76 + 0.24 * (hue + 4.188).cos(),
            ];
            (lod0, SHADER_SLOT_OPENPBR as f32, c)
        };

        seeds.push(OrbitSeed {
            orbit_params: [radius, orbit_speed, angle, vert_amp],
            transform_params: [base_y, scale, 0.35 + r1 * 0.9, 0.25 + r2 * 0.7],
            tint_roughness: [tint[0], tint[1], tint[2], 0.42 + r2 * 0.65],
            material_mesh: [0.0, lod0_idx, 1.0, shader_slot],
        });
    }

    seeds
}

fn load_scene(gltf_path: Option<&Path>) -> Result<LoadedScene, String> {
    if let Some(path) = gltf_path {
        return load_gltf_scene(path, MAX_INSTANCES, SHADER_SLOT_OPENPBR);
    }
    let pbr = generate_pbr_texture_set(256);
    let textures = vec![
        TextureSource {
            tex: pbr.albedo,
            srgb: true,
        },
        TextureSource {
            tex: pbr.arm,
            srgb: false,
        },
        TextureSource {
            tex: pbr.normal,
            srgb: false,
        },
        solid_texture_1x1([0, 0, 0, 255], false),
    ];
    let materials = vec![MaterialGpu {
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        emissive_roughness: [0.0, 0.0, 0.0, 1.0],
        metallic_coat_normal_ao: [1.0, 0.65, 1.0, 1.0],
        albedo_tex_idx: 0,
        mr_tex_idx: 1,
        normal_tex_idx: 2,
        emissive_ao_packed: 3 | (1 << 16), // emissive = black(3), ao = arm.r(1)
    }];
    Ok(LoadedScene {
        name: "16K Procedural Galaxy".into(),
        geometry: SceneGeometry::build_showcase(),
        textures,
        materials,
        seeds: generate_galaxy_seeds(MAX_INSTANCES),
        default_instances: DEFAULT_INSTANCES,
        preset_counts: [256, 1_024, 4_096, MAX_INSTANCES as u32],
        camera_distance: 5.4,
    })
}

/// Core Vulkan 1.4 device functions loaded directly from the Vulkan 1.4 device table.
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

/// Single suballocated host-visible BDA memory arena holding:
/// - Static meshletized scene geometry (`vertices`, `meshlets`, `meshlet_verts`, `meshlet_tris`, `mesh_assets`)
/// - Image-only `VK_EXT_descriptor_heap` resource + sampler heaps
/// - Persistently-mapped per-frame `SceneGlobals` & `InstanceData[]` streams read by `cull.comp.slang`
struct HostBdaArena {
    memory: vk::DeviceMemory,
    vertices: SubBuffer,
    meshlets: SubBuffer,
    meshlet_verts: SubBuffer,
    meshlet_tris: SubBuffer,
    mesh_assets: SubBuffer,
    materials: SubBuffer,
    resource_heap: SubBuffer,
    sampler_heap: SubBuffer,
    scene_globals: SubBuffer,
    seeds: SubBuffer,
    draw_count_readback: SubBuffer,
    scene_globals_mapped: *mut SceneGlobals,
    draw_count_readback_mapped: *const u32,
}

/// Single suballocated `DEVICE_LOCAL` BDA arena for GPU-generated indirect execution:
/// - `out_cmds`: per-frame DGC command stream written directly by `cull.comp.slang`
/// - `draw_count`: per-frame 16-byte-strided `u32` draw count (`sequence_count_address`)
/// - `preprocess`: driver DGC preprocess scratch buffer
struct DgcState {
    execution_set: vk::IndirectExecutionSetEXT,
    layout: vk::IndirectCommandsLayoutEXT,
    memory: vk::DeviceMemory,
    out_cmds: SubBuffer,
    draw_count: SubBuffer,
    out_draw_data: SubBuffer,
    preprocess: Vec<(SubBuffer, vk::DeviceMemory)>,
    preprocess_size: vk::DeviceSize,
    state_pool: vk::CommandPool,
    state_cmd: vk::CommandBuffer,
}

struct SceneShaders {
    cull: vk::ShaderEXT,
    task: vk::ShaderEXT,
    mesh: vk::ShaderEXT,
    frag_openpbr: vk::ShaderEXT,
    frag_holo: vk::ShaderEXT,
    frag_debug: vk::ShaderEXT,
}

struct TextureEntry {
    image: vk::Image,
    format: vk::Format,
    mip_levels: u32,
    view_type: vk::ImageViewType,
    layer_count: u32,
}

struct DeviceTextureArena {
    memory: vk::DeviceMemory,
    entries: Vec<TextureEntry>,
    env_cubemap_idx: u32,
    brdf_lut_idx: u32,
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

    sampler_desc_idx: u32,
    env_cubemap_idx: u32,
    brdf_lut_idx: u32,
}

struct FrameSlot {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    acquire_semaphore: vk::Semaphore,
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
    views: Vec<Option<vk::ImageView>>,
    present_semaphores: Vec<vk::Semaphore>,
    present_fences: Vec<vk::Fence>,
    present_fences_in_use: Vec<bool>,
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
    shaders: SceneShaders,
    dgc_state: DgcState,

    camera: OrbitCamera,
    scene_name: String,
    preset_counts: [u32; 4],
    render_mode: u32,
    active_instances: u32,
    last_gpu_visible_draws: u32,
    paused: bool,
    anim_time: f32,
    last_frame_instant: Instant,

    timeline_semaphore: vk::Semaphore,
    timeline_counter: u64,
    frames: Vec<FrameSlot>,
    frame_index: usize,
    pending_recreate_reason: Option<&'static str>,
}

impl VulkanRenderer {
    pub fn new(window: &Window, gltf_path: Option<&Path>) -> Result<Self, String> {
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
        let queue_flags = if gpu.internally_synchronized_queues {
            vk::DeviceQueueCreateFlags::INTERNALLY_SYNCHRONIZED_KHR
        } else {
            vk::DeviceQueueCreateFlags::empty()
        };
        let queue_info2 = vk::DeviceQueueInfo2::default()
            .flags(queue_flags)
            .queue_family_index(gpu.queue_family_index)
            .queue_index(0);
        let queue = unsafe { device.get_device_queue2(&queue_info2) };
        obs.set_object_name(queue, c"Main Graphics+Compute Queue");

        let preferred_initial_mode = if gpu.fifo_latest_ready {
            vk::PresentModeKHR::FIFO_LATEST_READY
        } else {
            vk::PresentModeKHR::FIFO
        };

        let size = window.inner_size();
        let swapchain = create_swapchain(
            &device,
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

        let scene = load_scene(gltf_path)?;
        let ibl = generate_studio_ibl();
        let texture_arena = create_texture_arena(
            &instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            &scene.textures,
            &ibl,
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
            &scene,
            gpu.zero_init_memory,
            gpu.memory_priority,
        )?;
        obs.set_object_name(host_arena.vertices.buffer, c"Scene Vertices (Raw BDA)");
        obs.set_object_name(host_arena.meshlets.buffer, c"Scene Meshlets (Raw BDA)");
        obs.set_object_name(host_arena.meshlet_verts.buffer, c"Meshlet Vertex Indirection (Raw BDA)");
        obs.set_object_name(host_arena.meshlet_tris.buffer, c"Meshlet 8-bit Triangles (Raw BDA)");
        obs.set_object_name(host_arena.mesh_assets.buffer, c"MeshAsset Table (Raw BDA)");
        obs.set_object_name(host_arena.materials.buffer, c"Bindless MaterialGpu[] Table (Raw BDA)");
        obs.set_object_name(host_arena.resource_heap.buffer, c"Image-Only ResourceHeapEXT");
        obs.set_object_name(host_arena.sampler_heap.buffer, c"SamplerHeapEXT");
        obs.set_object_name(host_arena.scene_globals.buffer, c"Per-Frame SceneGlobals (Raw BDA)");
        obs.set_object_name(host_arena.seeds.buffer, c"Static OrbitSeed[] (GPU Kinematics BDA)");
        obs.set_object_name(host_arena.draw_count_readback.buffer, c"Async 1-Frame-Delayed Draw Count Readback");

        let shaders = create_or_load_scene_shaders(
            &instance,
            gpu.physical_device,
            &shader_object,
        )?;
        obs.set_object_name(shaders.cull, c"Compute Frustum Cull Shader Object");
        obs.set_object_name(shaders.task, c"Scene Task Shader Object (Frustum + Cone Cull)");
        obs.set_object_name(shaders.mesh, c"Scene Mesh Shader Object (64v/124t BDA)");
        obs.set_object_name(shaders.frag_openpbr, c"MaterialX 1.39.6 OpenPBR Fragment Shader");
        obs.set_object_name(shaders.frag_holo, c"Holographic Accent Fragment Shader");
        obs.set_object_name(shaders.frag_debug, c"Meshlet & Normal Inspector Fragment Shader");

        let dgc_state = create_dgc_state(
            &instance,
            gpu.physical_device,
            &device,
            &shader_object,
            &dgc,
            gpu.queue_family_index,
            &shaders,
            gpu.memory_priority,
        )?;
        obs.set_object_name(dgc_state.out_cmds.buffer, c"GPU-Written DGC Indirect Command Stream");
        obs.set_object_name(dgc_state.draw_count.buffer, c"GPU-Written DGC Sequence Count");
        for (i, (pp, _)) in dgc_state.preprocess.iter().enumerate() {
            if let Ok(name) = CString::new(format!("DGC Preprocess Buffer [{i}]")) {
                obs.set_object_name(pp.buffer, &name);
            }
        }

        let timeline_semaphore = create_timeline_semaphore(&device)?;
        obs.set_object_name(timeline_semaphore, c"Frame Pacing Timeline Semaphore");

        let frames = create_frame_slots(&device, gpu.queue_family_index, &obs)?;

        let vram = obs.query_vram_budget(&instance, gpu.physical_device);
        let mut camera = OrbitCamera::new();
        camera.distance = scene.camera_distance;
        tracing::info!(
            gpu = %gpu.name,
            scene = %scene.name,
            extent = format_args!("{}x{}", swapchain.extent.width, swapchain.extent.height),
            format = ?swapchain.format.format,
            present_mode = ?swapchain.present_mode,
            present_timing = swapchain.present_timing_active,
            present_timing_domain = ?swapchain.present_timing_domain,
            display_hz = swapchain
                .display_refresh_hz
                .map(|hz| format!("{hz:.2}"))
                .unwrap_or_else(|| "n/a".into()),
            mesh_assets = scene.geometry.assets.len(),
            materials = scene.materials.len(),
            textures = scene.textures.len(),
            unique_meshlets = scene.geometry.meshlets.len(),
            unique_triangles = scene.geometry.total_triangles,
            active_instances = scene.default_instances,
            presets = ?scene.preset_counts,
            exec_set_shaders = EXEC_SET_MAX_SHADERS,
            dgc_preprocess_bytes = dgc_state.preprocess_size,
            vram_used_mb = vram.map(|v| format!("{:.1}", v.used_mb)).unwrap_or_else(|| "n/a".into()),
            vram_budget_mb = vram.map(|v| format!("{:.0}", v.budget_mb)).unwrap_or_else(|| "n/a".into()),
            "Neonataku Vulkan 1.4 GPU-Driven Engine initialized [1/2/3/4=Presets | Drag=Orbit | Scroll=Zoom | M=Mode | Space=Pause | V=Sync]"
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
            shaders,
            dgc_state,
            camera,
            scene_name: scene.name,
            preset_counts: scene.preset_counts,
            render_mode: 0,
            active_instances: scene.default_instances,
            last_gpu_visible_draws: 0,
            paused: false,
            anim_time: 0.0,
            last_frame_instant: Instant::now(),
            timeline_semaphore,
            timeline_counter: 0,
            frames,
            frame_index: 0,
            pending_recreate_reason: None,
        })
    }

    pub fn on_mouse_drag(&mut self, active: bool) {
        self.camera.set_dragging(active);
    }

    pub fn on_cursor_moved(&mut self, x: f64, y: f64) {
        self.camera.on_cursor_moved(x, y);
    }

    pub fn on_scroll(&mut self, delta_lines: f32) {
        self.camera.on_scroll(delta_lines);
    }

    pub fn cycle_render_mode(&mut self) {
        self.render_mode = (self.render_mode + 1) % 3;
        tracing::info!(
            mode = self.render_mode,
            name = render_mode_name(self.render_mode),
            "Switched GPU-driven render mode (via VkIndirectExecutionSetEXT)"
        );
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        tracing::info!(paused = self.paused, "Toggled scene animation");
    }

    pub fn reset_camera(&mut self) {
        self.camera.reset();
        tracing::info!("Orbit camera reset");
    }

    pub fn select_instance_preset(&mut self, preset_idx: usize) {
        let count = self.preset_counts[preset_idx.min(3)];
        self.active_instances = count.clamp(1, MAX_INSTANCES as u32);
        tracing::info!(
            scene = %self.scene_name,
            active_instances = self.active_instances,
            "Switched GPU-driven instance preset (O(1) CPU cost — zero CPU loops!)"
        );
    }

    pub fn mark_resized(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if width == self.swapchain.extent.width && height == self.swapchain.extent.height {
            if self.pending_recreate_reason == Some("window_resize") {
                self.pending_recreate_reason = None;
            }
            return;
        }
        self.pending_recreate_reason = Some("window_resize");
    }

    pub fn toggle_present_mode(&mut self) {
        let paced_mode = if self.fifo_latest_ready_supported {
            vk::PresentModeKHR::FIFO_LATEST_READY
        } else {
            vk::PresentModeKHR::FIFO
        };
        let target = if self.desired_present_mode == paced_mode {
            vk::PresentModeKHR::MAILBOX
        } else if self.desired_present_mode == vk::PresentModeKHR::MAILBOX {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            paced_mode
        };

        self.desired_present_mode = target;
        if self.swapchain.compatible_modes.contains(&target) {
            self.pending_dynamic_present_mode = Some(target);
            tracing::info!(
                from = ?self.swapchain.present_mode,
                to = ?target,
                dynamic_switch = true,
                "Switching present mode dynamically via VK_KHR_swapchain_maintenance1"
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
                .timeout(100_000_000);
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

        // 1. Wait for this slot's prior GPU submission + present fence and read split GPU timestamps.
        let mut completed_gpu_timing = None;
        unsafe {
            let slot = &mut self.frames[slot_idx];
            if slot.timeline_value > 0 {
                let wait_values = [slot.timeline_value];
                let wait_sems = [self.timeline_semaphore];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&wait_sems)
                    .values(&wait_values);
                if let Err(e) = self.device.wait_semaphores(&wait_info, 2_000_000_000) {
                    self.obs.report_fault_if_device_lost(e);
                    return Err(format!(
                        "wait_semaphores(slot={slot_idx}, val={}) failed: {e:?}",
                        slot.timeline_value
                    ));
                }

                if slot.has_timestamps {
                    let mut raw_ts = [0u64; 3];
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
                        completed_gpu_timing = Some(self.obs.compute_split_timing(
                            raw_ts[0],
                            raw_ts[1],
                            raw_ts[2],
                            slot.submit_qpc,
                        ));
                    }
                    slot.has_timestamps = false;
                    // Read back this completed slot's GPU-written visible draw count (1-frame-delayed, ZERO stall!).
                    self.last_gpu_visible_draws =
                        ptr::read(self.host_arena.draw_count_readback_mapped.add(slot_idx * 4));
                }
            }
        }

        // 2. Acquire next swapchain image and lazily create its view.
        let acquire_semaphore = self.frames[slot_idx].acquire_semaphore;
        let (image_index, acquire_suboptimal) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                2_000_000_000,
                acquire_semaphore,
                vk::Fence::null(),
            )
        } {
            Ok(pair) => pair,
            Err(vk::Result::TIMEOUT) => {
                tracing::warn!("acquire_next_image timed out; recreating swapchain");
                self.recreate_swapchain(inner.width, inner.height, "acquire_timeout")?;
                return Ok(());
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(inner.width, inner.height, "acquire_out_of_date")?;
                return Ok(());
            }
            Err(e) => {
                self.obs.report_fault_if_device_lost(e);
                return Err(format!("acquire_next_image failed: {e:?}"));
            }
        };

        let img_idx = image_index as usize;
        if self.swapchain.present_fences_in_use[img_idx] {
            let fence = self.swapchain.present_fences[img_idx];
            match unsafe { self.device.wait_for_fences(&[fence], true, 2_000_000_000) } {
                Ok(()) => {
                    unsafe { self.device.reset_fences(&[fence]) }
                        .map_err(|e| format!("reset_fences failed: {e:?}"))?;
                    self.swapchain.present_fences_in_use[img_idx] = false;
                }
                Err(vk::Result::TIMEOUT) => {
                    tracing::warn!(image = img_idx, "present_fence wait timed out; recreating swapchain");
                    self.recreate_swapchain(inner.width, inner.height, "present_fence_timeout")?;
                    return Ok(());
                }
                Err(e) => {
                    self.obs.report_fault_if_device_lost(e);
                    return Err(format!("wait_for_fences failed: {e:?}"));
                }
            }
        }

        let swapchain_image = self.swapchain.images[img_idx];
        let swapchain_view = self
            .swapchain
            .ensure_view(&self.device, img_idx)?;
        let extent = self.swapchain.extent;

        // 3. Advance scene time & upload ONLY 272 B SceneGlobals (O(1) CPU work for 256..16,384 objects!).
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame_instant).as_secs_f32().min(0.1);
        self.last_frame_instant = now;
        if !self.paused {
            self.anim_time += dt;
        }

        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let (view_proj, cam_pos) = self.camera.view_proj(aspect);
        let frustum_planes = extract_frustum_planes_reverse_z(view_proj);
        let instance_count = self.active_instances;

        let slot_globals_bda = self.host_arena.scene_globals.device_address
            + (slot_idx * mem::size_of::<SceneGlobals>()) as u64;
        let slot_dgc_cmds_bda = self.dgc_state.out_cmds.device_address
            + (slot_idx * MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>()) as u64;
        let slot_draw_count_offset = (slot_idx * 16) as vk::DeviceSize;
        let slot_draw_count_bda = self.dgc_state.draw_count.device_address + slot_draw_count_offset;

        let forced_shader_idx = if self.render_mode == 0 {
            0
        } else {
            SHADER_SLOT_DEBUG
        };
        let globals = SceneGlobals {
            view_proj,
            frustum_planes,
            camera_pos_time: [cam_pos[0], cam_pos[1], cam_pos[2], self.anim_time],
            instances_bda: self.host_arena.seeds.device_address,
            meshes_bda: self.host_arena.mesh_assets.device_address,
            out_cmds_bda: slot_dgc_cmds_bda,
            out_draw_count_bda: slot_draw_count_bda,
            out_draw_data_bda: self.dgc_state.out_draw_data.device_address
                + (slot_idx * MAX_INSTANCES * mem::size_of::<DrawData>()) as u64,
            materials_bda: self.host_arena.materials.device_address,
            vertices_bda: self.host_arena.vertices.device_address,
            meshlets_bda: self.host_arena.meshlets.device_address,
            meshlet_verts_bda: self.host_arena.meshlet_verts.device_address,
            meshlet_tris_bda: self.host_arena.meshlet_tris.device_address,
            instance_count,
            forced_shader_idx,
            debug_mode: self.render_mode,
            sampler_desc_idx: self.heaps.sampler_desc_idx,
            env_cubemap_idx: self.heaps.env_cubemap_idx,
            brdf_lut_idx: self.heaps.brdf_lut_idx,
            _pad0: 0,
            _pad1: 0,
        };

        unsafe {
            ptr::write(self.host_arena.scene_globals_mapped.add(slot_idx), globals);
        }

        // 4. Record GPU Compute Cull -> DGC Indirect Render Pass.
        let cmd = self.frames[slot_idx].command_buffer;
        let pool = self.frames[slot_idx].command_pool;
        let timestamp_pool = self.frames[slot_idx].timestamp_pool;

        unsafe {
            self.device.reset_query_pool(timestamp_pool, 0, 3);
            self.device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset_command_pool failed: {e:?}"))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin_info)
                .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

            record_gpu_driven_scene(
                &self.device,
                &self.shader_object,
                &self.descriptor_heap,
                &self.dgc,
                &self.obs,
                &self.heaps,
                &self.dgc_state,
                &self.shaders,
                cmd,
                swapchain_image,
                swapchain_view,
                &self.depth,
                extent,
                slot_globals_bda,
                slot_dgc_cmds_bda,
                slot_draw_count_offset,
                slot_draw_count_bda,
                self.host_arena.draw_count_readback.buffer,
                slot_idx,
                instance_count,
                timestamp_pool,
                true,
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;
        }

        // 5. Submit with Synchronization2 + Timeline Semaphore + QPC submit anchor.
        self.timeline_counter += 1;
        let signal_value = self.timeline_counter;
        let present_semaphore = self.swapchain.present_semaphores[img_idx];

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
            .queue_begin_label(self.queue, c"GPU-Driven Scene Submit", [0.30, 0.90, 0.62, 1.0]);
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

        // 6. Present with swapchain_maintenance1 fence + dynamic mode + present_id2 + present_timing.
        let present_fences = [self.swapchain.present_fences[img_idx]];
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
                self.swapchain.present_fences_in_use[img_idx] = true;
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

        // 7. Emit structured 1-second split GPU telemetry (`cull_us` + `render_us`).
        if let Some(summary) = self
            .telemetry
            .record_frame(completed_gpu_timing, present_wait_ms)
        {
            let cal = self.obs.refresh_calibration();
            let vram = self
                .obs
                .query_vram_budget(&self.instance, self.physical_device);

            let culled_pct = if self.active_instances > 0 {
                (1.0 - (self.last_gpu_visible_draws as f64 / self.active_instances as f64)) * 100.0
            } else {
                0.0
            };
            tracing::info!(
                mode = ?self.swapchain.present_mode,
                shading = render_mode_name(self.render_mode),
                gpu_draws = format_args!("{}/{} ({:.0}% culled)", self.last_gpu_visible_draws, self.active_instances, culled_pct),
                fps = format_args!("{:.1}", summary.fps),
                cpu_frame_ms = format_args!("{:.3}", summary.frame_ms),
                gpu_cull_us = format_args!("{:.1}", summary.avg_gpu_cull_us),
                gpu_render_us = format_args!("{:.1}", summary.avg_gpu_render_us),
                gpu_total_us = format_args!("{:.1}", summary.avg_gpu_pass_us),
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
            window.set_title(&format!(
                "Neonataku [{}] | {}/{} Draws ({:.0}% GPU-Culled) | {:.0} FPS | Cull {:.1} us + Render {:.1} us{} | [1-4] Presets [M] Mode",
                self.scene_name,
                self.last_gpu_visible_draws,
                self.active_instances,
                culled_pct,
                summary.fps,
                summary.avg_gpu_cull_us,
                summary.avg_gpu_render_us,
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

        // Always retire old swapchain cleanly before creating the replacement (avoids NVIDIA 621.47 WSI stall).
        unsafe {
            for view in self.swapchain.views.drain(..).flatten() {
                self.device.destroy_image_view(view, None);
            }
            for fence in self.swapchain.present_fences.drain(..) {
                self.device.destroy_fence(fence, None);
            }
            for sem in self.swapchain.present_semaphores.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.swapchain.present_fences_in_use.clear();
            self.swapchain_loader
                .destroy_swapchain(self.swapchain.handle, None);
        }

        let new_swapchain = create_swapchain(
            &self.device,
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

            for slot in &mut self.frames {
                slot.has_timestamps = false;
            }
        }

        tracing::info!(
            extent = format_args!("{}x{}", new_swapchain.extent.width, new_swapchain.extent.height),
            present_mode = ?new_swapchain.present_mode,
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
                self.device.destroy_semaphore(slot.acquire_semaphore, None);
                self.device.destroy_command_pool(slot.command_pool, None);
            }
            self.device.destroy_semaphore(self.timeline_semaphore, None);

            destroy_dgc_state(&self.device, &self.dgc, &self.dgc_state);
            destroy_scene_shaders(&self.shader_object, &self.shaders);

            destroy_host_bda_arena(&self.device, &self.v14_fn, &self.host_arena);
            destroy_texture_arena(&self.device, &self.texture_arena);
            destroy_depth_target(&self.device, &self.depth);

            for view in self.swapchain.views.iter().flatten() {
                self.device.destroy_image_view(*view, None);
            }
            for &fence in &self.swapchain.present_fences {
                self.device.destroy_fence(fence, None);
            }
            for &sem in &self.swapchain.present_semaphores {
                self.device.destroy_semaphore(sem, None);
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

/// Headless GPU self-test verifying the complete GPU-driven pipeline:
/// 1. Meshletizer (`<= 64v / <= 124t`) + multi-mesh scene upload
/// 2. Compute Frustum Culling (`cull.comp.slang`) writing `DgcMeshDrawCommand[]` + `sequence_count_address`
/// 3. `VkIndirectExecutionSetEXT` multi-shader execution (OpenPBR + Holo in pass 1, Meshlet Inspector in pass 2)
/// 4. Split GPU timestamps (`cull_us` + `render_us`) + `hostImageCopy` readback verification
pub fn run_headless_verify(gltf_path: Option<&Path>) -> Result<(), String> {
    const WIDTH: u32 = 384;
    const HEIGHT: u32 = 384;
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
    let queue_flags = if gpu.internally_synchronized_queues {
        vk::DeviceQueueCreateFlags::INTERNALLY_SYNCHRONIZED_KHR
    } else {
        vk::DeviceQueueCreateFlags::empty()
    };
    let queue_info2 = vk::DeviceQueueInfo2::default()
        .flags(queue_flags)
        .queue_family_index(gpu.queue_family_index)
        .queue_index(0);
    let queue = unsafe { device.get_device_queue2(&queue_info2) };
    obs.set_object_name(queue, c"Headless Verify Queue");

    let depth = create_depth_target(
        &instance,
        gpu.physical_device,
        &device,
        extent,
        gpu.memory_priority,
    )?;
    let scene = load_scene(gltf_path)?;
    let ibl = generate_studio_ibl();
    let texture_arena = create_texture_arena(
        &instance,
        gpu.physical_device,
        &device,
        &v14_fn,
        &scene.textures,
        &ibl,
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
        &scene,
        gpu.zero_init_memory,
        gpu.memory_priority,
    )?;
    let shaders = create_or_load_scene_shaders(&instance, gpu.physical_device, &shader_object)?;
    let dgc_state = create_dgc_state(
        &instance,
        gpu.physical_device,
        &device,
        &shader_object,
        &dgc,
        gpu.queue_family_index,
        &shaders,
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

    let readback_size = (16 + mem::size_of::<DgcMeshDrawCommand>()) as vk::DeviceSize;
    let readback_buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(readback_size)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(verify_readback) failed: {e:?}"))?;
    let rb_reqs = unsafe { device.get_buffer_memory_requirements(readback_buf) };
    let rb_mem_type = find_memory_type(
        &instance,
        gpu.physical_device,
        rb_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let rb_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(rb_reqs.size)
                .memory_type_index(rb_mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory(verify_readback) failed: {e:?}"))?;
    unsafe { device.bind_buffer_memory(readback_buf, rb_memory, 0) }
        .map_err(|e| format!("bind_buffer_memory(verify_readback) failed: {e:?}"))?;

    let mut camera = OrbitCamera::new();
    camera.distance = scene.camera_distance;
    let (view_proj, cam_pos) = camera.view_proj(1.0);
    let frustum_planes = extract_frustum_planes_reverse_z(view_proj);
    let instance_count = scene.default_instances;
    let stress_count = scene.preset_counts[3].min(scene.seeds.len() as u32);

    let run_pass = |slot: usize,
                    render_mode: u32,
                    count: u32,
                    tl_val: u64|
     -> Result<(Vec<u8>, [u64; 3], u64, u32, DgcMeshDrawCommand), String> {
        let forced_shader_idx = if render_mode == 0 {
            0
        } else {
            SHADER_SLOT_DEBUG
        };
        let globals = SceneGlobals {
            view_proj,
            frustum_planes,
            camera_pos_time: [cam_pos[0], cam_pos[1], cam_pos[2], 0.6],
            instances_bda: host_arena.seeds.device_address,
            meshes_bda: host_arena.mesh_assets.device_address,
            out_cmds_bda: dgc_state.out_cmds.device_address
                + (slot * MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>()) as u64,
            out_draw_count_bda: dgc_state.draw_count.device_address + (slot * 16) as u64,
            out_draw_data_bda: dgc_state.out_draw_data.device_address
                + (slot * MAX_INSTANCES * mem::size_of::<DrawData>()) as u64,
            materials_bda: host_arena.materials.device_address,
            vertices_bda: host_arena.vertices.device_address,
            meshlets_bda: host_arena.meshlets.device_address,
            meshlet_verts_bda: host_arena.meshlet_verts.device_address,
            meshlet_tris_bda: host_arena.meshlet_tris.device_address,
            instance_count: count,
            forced_shader_idx,
            debug_mode: render_mode,
            sampler_desc_idx: heaps.sampler_desc_idx,
            env_cubemap_idx: heaps.env_cubemap_idx,
            brdf_lut_idx: heaps.brdf_lut_idx,
            _pad0: 0,
            _pad1: 0,
        };
        unsafe {
            ptr::write(host_arena.scene_globals_mapped.add(slot), globals);
        }

        let submit_qpc = unsafe {
            device.reset_query_pool(timestamp_pool, 0, 3);
            device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset_command_pool failed: {e:?}"))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

            record_gpu_driven_scene(
                &device,
                &shader_object,
                &descriptor_heap,
                &dgc,
                &obs,
                &heaps,
                &dgc_state,
                &shaders,
                cmd,
                image,
                image_view,
                &depth,
                extent,
                host_arena.scene_globals.device_address + (slot * mem::size_of::<SceneGlobals>()) as u64,
                globals.out_cmds_bda,
                (slot * 16) as vk::DeviceSize,
                globals.out_draw_count_bda,
                host_arena.draw_count_readback.buffer,
                slot,
                count,
                timestamp_pool,
                false,
            );

            // Copy GPU-written draw_count + first DGC command back for verification.
            let rb_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&rb_barrier),
            );
            device.cmd_copy_buffer(
                cmd,
                dgc_state.draw_count.buffer,
                readback_buf,
                &[vk::BufferCopy {
                    src_offset: (slot * 16) as vk::DeviceSize,
                    dst_offset: 0,
                    size: 4,
                }],
            );
            device.cmd_copy_buffer(
                cmd,
                dgc_state.out_cmds.buffer,
                readback_buf,
                &[vk::BufferCopy {
                    src_offset: (slot * MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>())
                        as vk::DeviceSize,
                    dst_offset: 16,
                    size: mem::size_of::<DgcMeshDrawCommand>() as vk::DeviceSize,
                }],
            );

            device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;

            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let signal_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline_semaphore)
                .value(tl_val)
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
            let wait_vals = [tl_val];
            device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&wait_sems)
                        .values(&wait_vals),
                    u64::MAX,
                )
                .map_err(|e| {
                    obs.report_fault_if_device_lost(e);
                    format!("wait_semaphores failed: {e:?}")
                })?;
            qpc
        };

        let (gpu_draw_count, first_cmd) = unsafe {
            let ptr = v14_fn.map_memory2(&device, rb_memory, 0, readback_size)? as *const u8;
            let count = ptr::read(ptr.cast::<u32>());
            let first = ptr::read(ptr.add(16).cast::<DgcMeshDrawCommand>());
            v14_fn.unmap_memory2(&device, rb_memory)?;
            (count, first)
        };

        let mut raw_ts = [0u64; 3];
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

        Ok((pixels, raw_ts, submit_qpc, gpu_draw_count, first_cmd))
    };

    // Pass 1: Multi-Material OpenPBR + Holo at 4,096 instances
    let (pbr_pixels, pbr_ts, pbr_qpc, gpu_draw_count, first_cmd) =
        run_pass(0, 0, instance_count, 1)?;
    let timing = obs.compute_split_timing(pbr_ts[0], pbr_ts[1], pbr_ts[2], pbr_qpc);

    // Pass 2: Meshlet Cluster Inspector at 4,096 instances (GPU IndirectExecutionSetEXT -> slot 4)
    let (dbg_pixels, _dbg_ts, _dbg_qpc, dbg_draw_count, dbg_first_cmd) =
        run_pass(1, 1, instance_count, 2)?;

    // Pass 3: High-count preset stress test!
    let (_stress_pixels, stress_ts, stress_qpc, stress_draws, _stress_cmd) =
        run_pass(0, 0, stress_count, 3)?;
    let stress_timing =
        obs.compute_split_timing(stress_ts[0], stress_ts[1], stress_ts[2], stress_qpc);

    let vram = obs.query_vram_budget(&instance, gpu.physical_device);

    let bg_pixels = pbr_pixels
        .chunks_exact(4)
        .filter(|px| px[0] <= 18 && px[1] <= 18 && px[2] <= 26)
        .count();
    let non_bg_pbr = pbr_pixels.len() / 4 - bg_pixels;
    let diff_pbr_vs_debug = pbr_pixels
        .chunks_exact(4)
        .zip(dbg_pixels.chunks_exact(4))
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 12 || a[1].abs_diff(b[1]) > 12 || a[2].abs_diff(b[2]) > 12
        })
        .count();

    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_buffer(readback_buf, None);
        device.free_memory(rb_memory, None);
        device.destroy_query_pool(timestamp_pool, None);
        device.destroy_command_pool(pool, None);
        device.destroy_image_view(image_view, None);
        device.destroy_image(image, None);
        device.free_memory(img_memory, None);
        device.destroy_semaphore(timeline_semaphore, None);
        destroy_dgc_state(&device, &dgc, &dgc_state);
        destroy_scene_shaders(&shader_object, &shaders);
        destroy_host_bda_arena(&device, &v14_fn, &host_arena);
        destroy_texture_arena(&device, &texture_arena);
        destroy_depth_target(&device, &depth);
        device.destroy_device(None);
        if let Some((ref loader, messenger)) = debug_utils_messenger {
            loader.destroy_debug_utils_messenger(messenger, None);
        }
        instance.destroy_instance(None);
    }

    tracing::info!(
        gpu = %gpu.name,
        scene = %scene.name,
        instances = instance_count,
        gpu_visible_draws = gpu_draw_count,
        stress_instances = stress_count,
        stress_draws = stress_draws,
        stress_cull_us = format_args!("{:.2}", stress_timing.gpu_cull_us),
        stress_render_us = format_args!("{:.2}", stress_timing.gpu_render_us),
        first_frag_slot = first_cmd.frag_shader_idx,
        dbg_frag_slot = dbg_first_cmd.frag_shader_idx,
        unique_meshlets = scene.geometry.meshlets.len(),
        unique_triangles = scene.geometry.total_triangles,
        materials = scene.materials.len(),
        textures = scene.textures.len(),
        gpu_cull_us = format_args!("{:.2}", timing.gpu_cull_us),
        gpu_render_us = format_args!("{:.2}", timing.gpu_render_us),
        gpu_total_us = format_args!("{:.2}", timing.gpu_pass_us),
        queue_latency_us = timing
            .queue_latency_us
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "n/a".into()),
        vram_used_mb = vram
            .map(|v| format!("{:.1}", v.used_mb))
            .unwrap_or_else(|| "n/a".into()),
        bg_pixels,
        lit_pixels = non_bg_pbr,
        pbr_vs_meshlet_diff_pixels = diff_pbr_vs_debug,
        "GPU Verify PASSED (Compute Cull + DGC Explicit Preprocess + sequence_count_address + IndirectExecutionSetEXT + Mesh Shaders + OpenPBR)"
    );

    if gpu_draw_count == 0 || gpu_draw_count > instance_count || dbg_draw_count != gpu_draw_count {
        return Err(format!(
            "Unexpected GPU-written draw count: pbr={gpu_draw_count}, dbg={dbg_draw_count}, total={instance_count}"
        ));
    }

    if bg_pixels < 1_000 {
        return Err(format!("Expected clear background pixels, got only {bg_pixels}"));
    }
    if non_bg_pbr < 5_000 {
        return Err(format!(
            "Scene rendered too few lit pixels ({non_bg_pbr} — check GPU cull / DGC / winding)"
        ));
    }
    if diff_pbr_vs_debug < 3_000 {
        return Err(format!(
            "IndirectExecutionSetEXT shader swap between OpenPBR and Meshlet Debug produced too few differing pixels ({diff_pbr_vs_debug})"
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
unsafe fn record_gpu_driven_scene(
    device: &Device,
    shader_object: &ext::shader_object::Device,
    descriptor_heap: &ext::descriptor_heap::Device,
    dgc: &ext::device_generated_commands::Device,
    obs: &GpuObservability,
    heaps: &DescriptorHeaps,
    dgc_state: &DgcState,
    shaders: &SceneShaders,
    cmd: vk::CommandBuffer,
    color_image: vk::Image,
    color_view: vk::ImageView,
    depth: &DepthTarget,
    extent: vk::Extent2D,
    globals_bda: vk::DeviceAddress,
    dgc_cmds_bda: vk::DeviceAddress,
    draw_count_offset: vk::DeviceSize,
    draw_count_bda: vk::DeviceAddress,
    draw_count_readback_buf: vk::Buffer,
    slot_idx: usize,
    instance_count: u32,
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

    // --- Pass 1: GPU Compute Frustum Culling -> Device-Local DGC Command Stream + Draw Count ---
    obs.cmd_begin_label(cmd, c"GPU Compute Frustum Cull", [0.95, 0.52, 0.18, 1.0]);
    unsafe {
        device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, timestamp_pool, 0);

        // Zero this frame slot's GPU-written sequence_count_address on device.
        device.cmd_fill_buffer(cmd, dgc_state.draw_count.buffer, draw_count_offset, 4, 0);

        let fill_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&fill_barrier),
        );

        shader_object.cmd_bind_shaders(cmd, &[vk::ShaderStageFlags::COMPUTE], &[shaders.cull]);
        let cull_pc = CullPushConstants {
            globals_bda,
            globals_bda_copy: globals_bda,
        };
        let push_data_info = vk::PushDataInfoEXT::default()
            .offset(0)
            .data(vk::HostAddressRangeConstEXT::default().address(bytemuck::bytes_of(&cull_pc)));
        (descriptor_heap.fp().cmd_push_data_ext)(cmd, &push_data_info);

        device.cmd_dispatch(cmd, instance_count.div_ceil(32).max(1), 1, 1);

        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            timestamp_pool,
            1,
        );
    }
    obs.cmd_end_label(cmd);

    // --- Pass 2: Explicit DGC Preprocessing (outside render pass) + Single-Call Mesh-Shader Pass ---
    obs.cmd_begin_label(cmd, c"DGC Explicit Preprocess + Render", [0.22, 0.72, 1.0, 1.0]);
    let preprocess_addr = dgc_state
        .preprocess
        .get(slot_idx)
        .map(|(p, _)| p.device_address)
        .unwrap_or(0);
    let gen_info = vk::GeneratedCommandsInfoEXT::default()
        .shader_stages(
            vk::ShaderStageFlags::TASK_EXT
                | vk::ShaderStageFlags::MESH_EXT
                | vk::ShaderStageFlags::FRAGMENT,
        )
        .indirect_execution_set(dgc_state.execution_set)
        .indirect_commands_layout(dgc_state.layout)
        .indirect_address(dgc_cmds_bda)
        .indirect_address_size(
            (MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>()) as vk::DeviceSize,
        )
        .preprocess_address(preprocess_addr)
        .preprocess_size(dgc_state.preprocess_size)
        .sequence_count_address(draw_count_bda)
        .max_sequence_count(instance_count)
        .max_draw_count(1);

    let cull_to_preprocess = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::COMMAND_PREPROCESS_EXT
                | vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::TRANSFER,
        )
        .dst_access_mask(
            vk::AccessFlags2::COMMAND_PREPROCESS_READ_EXT
                | vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::TRANSFER_READ,
        )];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&cull_to_preprocess),
        );
        (dgc.fp().cmd_preprocess_generated_commands_ext)(cmd, &gen_info, dgc_state.state_cmd);
    }

    let dgc_mem_barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMMAND_PREPROCESS_EXT)
        .src_access_mask(vk::AccessFlags2::COMMAND_PREPROCESS_WRITE_EXT)
        .dst_stage_mask(
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMMAND_PREPROCESS_EXT,
        )
        .dst_access_mask(
            vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::COMMAND_PREPROCESS_READ_EXT,
        )];
    let img_barriers = [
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
            &vk::DependencyInfo::default()
                .memory_barriers(&dgc_mem_barriers)
                .image_memory_barriers(&img_barriers),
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

        // Bind initial Task + Mesh + Fragment Shader Objects (clear legacy Vertex stage to null).
        shader_object.cmd_bind_shaders(
            cmd,
            &[
                vk::ShaderStageFlags::VERTEX,
                vk::ShaderStageFlags::TASK_EXT,
                vk::ShaderStageFlags::MESH_EXT,
                vk::ShaderStageFlags::FRAGMENT,
            ],
            &[
                vk::ShaderEXT::null(),
                shaders.task,
                shaders.mesh,
                shaders.frag_openpbr,
            ],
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

        // Execute ALL surviving GPU-culled instances in ONE call (already preprocessed above!).
        (dgc.fp().cmd_execute_generated_commands_ext)(cmd, vk::TRUE, &gen_info);

        device.cmd_end_rendering(cmd);

        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            timestamp_pool,
            2,
        );

        // Copy 4-byte GPU-written draw count to host-visible readback slot (read 1 frame later, ZERO stall!).
        device.cmd_copy_buffer(
            cmd,
            dgc_state.draw_count.buffer,
            draw_count_readback_buf,
            &[vk::BufferCopy {
                src_offset: draw_count_offset,
                dst_offset: draw_count_offset,
                size: 4,
            }],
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
        .query_count(3);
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

    let app_name = CString::new("Neonataku Vulkan 1.4 GPU-Driven Engine").unwrap();
    let engine_name = CString::new("Neonataku").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 6, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 0, 6, 0))
        .api_version(vk::API_VERSION_1_4);

    let mut create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);

    let validation_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut validation_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&validation_enables);
    if !layers.is_empty() && has_ext(ext::validation_features::NAME) {
        extensions.push(ext::validation_features::NAME.as_ptr());
        create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .push_next(&mut validation_features);
    }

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
            let needed = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
            if !qf.queue_flags.contains(needed) || qf.timestamp_valid_bits == 0 {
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

    let mut shader_fma_features =
        vk::PhysicalDeviceShaderFmaFeaturesKHR::default().shader_fma_float32(true);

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
    device: &Device,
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
    let use_present_pacing = !matches!(
        present_mode,
        vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE
    );
    let present_id2_active =
        use_present_pacing && present_id2_enabled && pid2_caps.present_id2_supported == vk::TRUE;
    let present_wait2_active = present_id2_active
        && present_wait2_enabled
        && pwait2_caps.present_wait2_supported == vk::TRUE;

    let desired_stages = vk::PresentStageFlagsEXT::QUEUE_OPERATIONS_END
        | vk::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT;
    let supported_stages = pt_caps.present_stage_queries & desired_stages;
    let mut present_timing_active = use_present_pacing
        && present_timing_enabled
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

    compatible_modes.retain(|m| {
        matches!(
            *m,
            vk::PresentModeKHR::FIFO_LATEST_READY
                | vk::PresentModeKHR::MAILBOX
                | vk::PresentModeKHR::IMMEDIATE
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
    let mut present_semaphores = Vec::with_capacity(images.len());
    let mut present_fences = Vec::with_capacity(images.len());
    for _ in 0..images.len() {
        let sem = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
            .map_err(|e| format!("create_semaphore(present) failed: {e:?}"))?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create_fence(present) failed: {e:?}"))?;
        present_semaphores.push(sem);
        present_fences.push(fence);
    }
    let present_fences_in_use = vec![false; images.len()];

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
        present_semaphores,
        present_fences,
        present_fences_in_use,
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

#[allow(clippy::too_many_arguments)]
fn create_texture_arena(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    sources: &[TextureSource],
    ibl: &IblAssets,
    memory_priority_enabled: bool,
) -> Result<DeviceTextureArena, String> {
    let _span = tracing::debug_span!("texture_arena_upload", count = sources.len() + 2).entered();

    let total_imgs = sources.len() + 2;
    let mut images = Vec::with_capacity(total_imgs);
    let mut formats = Vec::with_capacity(total_imgs);
    let mut mips_list = Vec::with_capacity(total_imgs);
    let mut view_types = Vec::with_capacity(total_imgs);
    let mut layer_counts = Vec::with_capacity(total_imgs);
    let mut offsets = Vec::with_capacity(total_imgs);
    let mut total_size = 0u64;
    let mut common_type_bits = u32::MAX;

    for (i, src) in sources.iter().enumerate() {
        let format = if src.srgb {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: src.tex.width,
                height: src.tex.height,
                depth: 1,
            })
            .mip_levels(src.tex.mips.len() as u32)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { device.create_image(&info, None) }
            .map_err(|e| format!("create_image(tex[{i}]) failed: {e:?}"))?;
        let reqs = unsafe { device.get_image_memory_requirements(img) };
        let offset = align_up(total_size, reqs.alignment.max(1));
        offsets.push(offset);
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
        images.push(img);
        formats.push(format);
        mips_list.push(src.tex.mips.len() as u32);
        view_types.push(vk::ImageViewType::TYPE_2D);
        layer_counts.push(1);
    }

    // Append HDR Prefiltered Specular Environment Cubemap (R16G16B16A16_SFLOAT, 6 faces, 6 mips)
    let env_cubemap_idx = images.len() as u32;
    {
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .extent(vk::Extent3D {
                width: ibl.env_size,
                height: ibl.env_size,
                depth: 1,
            })
            .mip_levels(ibl.env_mips.len() as u32)
            .array_layers(6)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { device.create_image(&info, None) }
            .map_err(|e| format!("create_image(env_cubemap) failed: {e:?}"))?;
        let reqs = unsafe { device.get_image_memory_requirements(img) };
        let offset = align_up(total_size, reqs.alignment.max(1));
        offsets.push(offset);
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
        images.push(img);
        formats.push(vk::Format::R16G16B16A16_SFLOAT);
        mips_list.push(ibl.env_mips.len() as u32);
        view_types.push(vk::ImageViewType::CUBE);
        layer_counts.push(6);
    }

    // Append Split-Sum GGX BRDF Integration LUT (R16G16_SFLOAT, 64x64)
    let brdf_lut_idx = images.len() as u32;
    {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R16G16_SFLOAT)
            .extent(vk::Extent3D {
                width: ibl.brdf_size,
                height: ibl.brdf_size,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { device.create_image(&info, None) }
            .map_err(|e| format!("create_image(brdf_lut) failed: {e:?}"))?;
        let reqs = unsafe { device.get_image_memory_requirements(img) };
        let offset = align_up(total_size, reqs.alignment.max(1));
        offsets.push(offset);
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
        images.push(img);
        formats.push(vk::Format::R16G16_SFLOAT);
        mips_list.push(1);
        view_types.push(vk::ImageViewType::TYPE_2D);
        layer_counts.push(1);
    }

    let mem_type = find_memory_type(
        instance,
        physical_device,
        common_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.85);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(total_size.max(4096))
        .memory_type_index(mem_type);
    if memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(texture_arena) failed: {e:?}"))?;

    for i in 0..images.len() {
        unsafe { device.bind_image_memory(images[i], memory, offsets[i]) }
            .map_err(|e| format!("bind_image_memory(tex[{i}]) failed: {e:?}"))?;
    }

    let transitions: Vec<vk::HostImageLayoutTransitionInfo<'_>> = images
        .iter()
        .enumerate()
        .map(|(i, &img)| {
            vk::HostImageLayoutTransitionInfo::default()
                .image(img)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: mips_list[i],
                    base_array_layer: 0,
                    layer_count: layer_counts[i],
                })
        })
        .collect();
    unsafe { v14_fn.transition_image_layout(device, &transitions)? };

    // Upload 2D material textures via hostImageCopy
    for (i, src) in sources.iter().enumerate() {
        let regions: Vec<vk::MemoryToImageCopy<'_>> = src
            .tex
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

    // Upload HDR Environment Cubemap (6 faces x 6 mips) via hostImageCopy
    {
        let regions: Vec<vk::MemoryToImageCopy<'_>> = ibl
            .env_mips
            .iter()
            .enumerate()
            .map(|(level, mip)| {
                vk::MemoryToImageCopy::default()
                    .host_pointer(mip.faces_rgba16f.as_ptr().cast())
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level as u32,
                        base_array_layer: 0,
                        layer_count: 6,
                    })
                    .image_extent(vk::Extent3D {
                        width: mip.size,
                        height: mip.size,
                        depth: 1,
                    })
            })
            .collect();
        let copy_info = vk::CopyMemoryToImageInfo::default()
            .dst_image(images[env_cubemap_idx as usize])
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&regions);
        unsafe { v14_fn.copy_memory_to_image(device, &copy_info)? };
    }

    // Upload Split-Sum BRDF LUT via hostImageCopy
    {
        let regions = [vk::MemoryToImageCopy::default()
            .host_pointer(ibl.brdf_rg16f.as_ptr().cast())
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: ibl.brdf_size,
                height: ibl.brdf_size,
                depth: 1,
            })];
        let copy_info = vk::CopyMemoryToImageInfo::default()
            .dst_image(images[brdf_lut_idx as usize])
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&regions);
        unsafe { v14_fn.copy_memory_to_image(device, &copy_info)? };
    }

    let entries = images
        .into_iter()
        .enumerate()
        .map(|(i, image)| TextureEntry {
            image,
            format: formats[i],
            mip_levels: mips_list[i],
            view_type: view_types[i],
            layer_count: layer_counts[i],
        })
        .collect();

    Ok(DeviceTextureArena {
        memory,
        entries,
        env_cubemap_idx,
        brdf_lut_idx,
    })
}

unsafe fn destroy_texture_arena(device: &Device, arena: &DeviceTextureArena) {
    unsafe {
        for entry in arena.entries.iter().rev() {
            device.destroy_image(entry.image, None);
        }
        device.free_memory(arena.memory, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn create_host_bda_arena_and_heaps(
    instance: &Instance,
    desc_heap_instance: &ext::descriptor_heap::Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    descriptor_heap: &ext::descriptor_heap::Device,
    texture_arena: &DeviceTextureArena,
    scene: &LoadedScene,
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

    // Pure image-only bindless ResourceHeapEXT: [tex 0 .. tex N-1 | driver reserved]
    let img_stride = img_desc_size.max(img_align);
    let tex_count = texture_arena.entries.len() as u64;
    let resource_reserved_offset = align_up(tex_count * img_stride, res_heap_align);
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
    let sampler_desc_idx = (sampler_desc_offset / samp_desc_size.max(1)) as u32;

    let vertex_bytes: &[u8] = bytemuck::cast_slice(&scene.geometry.vertices);
    let meshlet_bytes: &[u8] = bytemuck::cast_slice(&scene.geometry.meshlets);
    let meshlet_vert_bytes: &[u8] = bytemuck::cast_slice(&scene.geometry.meshlet_vertices);
    let meshlet_tri_bytes: &[u8] = &scene.geometry.meshlet_triangles;
    let mesh_asset_bytes: &[u8] = bytemuck::cast_slice(&scene.geometry.assets);
    let material_bytes: &[u8] = bytemuck::cast_slice(&scene.materials);
    let seeds_bytes: &[u8] = bytemuck::cast_slice(&scene.seeds);

    let scene_globals_bytes = (FRAMES_IN_FLIGHT * mem::size_of::<SceneGlobals>()) as vk::DeviceSize;
    let draw_count_rb_bytes = (FRAMES_IN_FLIGHT * 16) as vk::DeviceSize;

    let bda_storage =
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let bda_heap =
        vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;

    let buf_specs = [
        (vertex_bytes.len() as vk::DeviceSize, bda_storage),       // 0: vertices
        (meshlet_bytes.len() as vk::DeviceSize, bda_storage),      // 1: meshlets
        (meshlet_vert_bytes.len() as vk::DeviceSize, bda_storage), // 2: meshlet_verts
        (meshlet_tri_bytes.len() as vk::DeviceSize, bda_storage),  // 3: meshlet_tris
        (mesh_asset_bytes.len() as vk::DeviceSize, bda_storage),   // 4: mesh_assets
        (material_bytes.len() as vk::DeviceSize, bda_storage),     // 5: materials
        (resource_heap_size + res_heap_align, bda_heap),           // 6: resource_heap
        (sampler_heap_size + samp_heap_align, bda_heap),           // 7: sampler_heap
        (scene_globals_bytes, bda_storage),                        // 8: scene_globals
        (seeds_bytes.len() as vk::DeviceSize, bda_storage),        // 9: OrbitSeed[]
        (
            draw_count_rb_bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ), // 10: async draw count readback
    ];

    let mut buffers = [vk::Buffer::null(); 11];
    let mut mem_offsets = [0u64; 11];
    let mut total_size = 0u64;
    let mut common_type_bits = u32::MAX;

    for (i, &(size, usage)) in buf_specs.iter().enumerate() {
        buffers[i] = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size.max(16))
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create_buffer(host_arena[{i}]) failed: {e:?}"))?;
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

    let mut bdas = [0u64; 11];
    for i in 0..11 {
        unsafe { device.bind_buffer_memory(buffers[i], memory, mem_offsets[i]) }
            .map_err(|e| format!("bind_buffer_memory(host_arena[{i}]) failed: {e:?}"))?;
        bdas[i] = unsafe {
            device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffers[i]))
        };
    }

    let res_base_pad = align_up(bdas[6], res_heap_align) - bdas[6];
    let samp_base_pad = align_up(bdas[7], samp_heap_align) - bdas[7];
    let resource_bind_range = vk::DeviceAddressRangeEXT {
        address: bdas[6] + res_base_pad,
        size: resource_heap_size,
    };
    let sampler_bind_range = vk::DeviceAddressRangeEXT {
        address: bdas[7] + samp_base_pad,
        size: sampler_heap_size,
    };

    let (scene_globals_mapped, draw_count_readback_mapped) = unsafe {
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
            meshlet_vert_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[2] as usize),
            meshlet_vert_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            meshlet_tri_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[3] as usize),
            meshlet_tri_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            mesh_asset_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[4] as usize),
            mesh_asset_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            material_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[5] as usize),
            material_bytes.len(),
        );
        ptr::copy_nonoverlapping(
            seeds_bytes.as_ptr(),
            arena_ptr.add(mem_offsets[9] as usize),
            seeds_bytes.len(),
        );

        let res_ptr = arena_ptr.add((mem_offsets[6] + res_base_pad) as usize);
        let samp_ptr = arena_ptr.add((mem_offsets[7] + samp_base_pad) as usize);

        let view_infos: Vec<vk::ImageViewCreateInfo<'_>> = texture_arena
            .entries
            .iter()
            .map(|tex| {
                vk::ImageViewCreateInfo::default()
                    .image(tex.image)
                    .view_type(tex.view_type)
                    .format(tex.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: tex.mip_levels,
                        base_array_layer: 0,
                        layer_count: tex.layer_count,
                    })
            })
            .collect();
        let img_descs: Vec<vk::ImageDescriptorInfoEXT<'_>> = view_infos
            .iter()
            .map(|vi| {
                vk::ImageDescriptorInfoEXT::default()
                    .view(vi)
                    .layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let resources: Vec<vk::ResourceDescriptorInfoEXT<'_>> = img_descs
            .iter()
            .map(|id| {
                vk::ResourceDescriptorInfoEXT::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .data(vk::ResourceDescriptorDataEXT { p_image: id })
            })
            .collect();
        let res_dst_ranges: Vec<vk::HostAddressRangeEXT<'_>> = (0..texture_arena.entries.len())
            .map(|i| vk::HostAddressRangeEXT {
                address: res_ptr.add((i as u64 * img_stride) as usize).cast(),
                size: img_desc_size as usize,
                ..Default::default()
            })
            .collect();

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

        (
            arena_ptr.add(mem_offsets[8] as usize).cast::<SceneGlobals>(),
            arena_ptr.add(mem_offsets[10] as usize).cast::<u32>(),
        )
    };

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
        meshlet_verts: SubBuffer {
            buffer: buffers[2],
            device_address: bdas[2],
        },
        meshlet_tris: SubBuffer {
            buffer: buffers[3],
            device_address: bdas[3],
        },
        mesh_assets: SubBuffer {
            buffer: buffers[4],
            device_address: bdas[4],
        },
        materials: SubBuffer {
            buffer: buffers[5],
            device_address: bdas[5],
        },
        resource_heap: SubBuffer {
            buffer: buffers[6],
            device_address: bdas[6],
        },
        sampler_heap: SubBuffer {
            buffer: buffers[7],
            device_address: bdas[7],
        },
        scene_globals: SubBuffer {
            buffer: buffers[8],
            device_address: bdas[8],
        },
        seeds: SubBuffer {
            buffer: buffers[9],
            device_address: bdas[9],
        },
        draw_count_readback: SubBuffer {
            buffer: buffers[10],
            device_address: bdas[10],
        },
        scene_globals_mapped,
        draw_count_readback_mapped,
    };
    let heaps = DescriptorHeaps {
        resource_bind_range,
        resource_reserved_offset,
        resource_reserved_size,
        sampler_bind_range,
        sampler_reserved_offset,
        sampler_reserved_size,
        sampler_desc_idx,
        env_cubemap_idx: texture_arena.env_cubemap_idx,
        brdf_lut_idx: texture_arena.brdf_lut_idx,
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
        device.destroy_buffer(arena.draw_count_readback.buffer, None);
        device.destroy_buffer(arena.seeds.buffer, None);
        device.destroy_buffer(arena.scene_globals.buffer, None);
        device.destroy_buffer(arena.sampler_heap.buffer, None);
        device.destroy_buffer(arena.resource_heap.buffer, None);
        device.destroy_buffer(arena.materials.buffer, None);
        device.destroy_buffer(arena.mesh_assets.buffer, None);
        device.destroy_buffer(arena.meshlet_tris.buffer, None);
        device.destroy_buffer(arena.meshlet_verts.buffer, None);
        device.destroy_buffer(arena.meshlets.buffer, None);
        device.destroy_buffer(arena.vertices.buffer, None);
        device.free_memory(arena.memory, None);
    }
}

/// Creates:
/// 1. `VkIndirectExecutionSetEXT` (`SHADER_OBJECTS`) with `[task, mesh, frag_openpbr, frag_holo, frag_debug]`
/// 2. `VkIndirectCommandsLayoutEXT` with `[EXECUTION_SET(FRAGMENT), PUSH_DATA(240B), DRAW_MESH_TASKS]`
/// 3. One suballocated `DEVICE_LOCAL` BDA arena holding `out_cmds`, `draw_count`, and `preprocess`
#[allow(clippy::too_many_arguments)]
fn create_dgc_state(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    shader_object: &ext::shader_object::Device,
    dgc: &ext::device_generated_commands::Device,
    queue_family_index: u32,
    shaders: &SceneShaders,
    memory_priority_enabled: bool,
) -> Result<DgcState, String> {
    let initial_shaders = [shaders.task, shaders.mesh, shaders.frag_openpbr];
    // Per VUID-VkIndirectExecutionSetShaderInfoEXT-pInitialShaders-11323:
    // pSetLayoutInfos MUST be NULL when shaders use VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT.
    let exec_shader_info = vk::IndirectExecutionSetShaderInfoEXT::default()
        .initial_shaders(&initial_shaders)
        .max_shader_count(EXEC_SET_MAX_SHADERS);
    let exec_set_ci = vk::IndirectExecutionSetCreateInfoEXT::default()
        .ty(vk::IndirectExecutionSetInfoTypeEXT::SHADER_OBJECTS)
        .info(vk::IndirectExecutionSetInfoEXT {
            p_shader_info: &exec_shader_info,
        });

    let mut execution_set = vk::IndirectExecutionSetEXT::null();
    let res = unsafe {
        (dgc.fp().create_indirect_execution_set_ext)(
            dgc.device(),
            &exec_set_ci,
            ptr::null(),
            &mut execution_set,
        )
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("vkCreateIndirectExecutionSetEXT failed: {res:?}"));
    }

    let shader_writes = [
        vk::WriteIndirectExecutionSetShaderEXT::default()
            .index(SHADER_SLOT_HOLO)
            .shader(shaders.frag_holo),
        vk::WriteIndirectExecutionSetShaderEXT::default()
            .index(SHADER_SLOT_DEBUG)
            .shader(shaders.frag_debug),
    ];
    unsafe {
        (dgc.fp().update_indirect_execution_set_shader_ext)(
            dgc.device(),
            execution_set,
            shader_writes.len() as u32,
            shader_writes.as_ptr(),
        );
    }

    let draw_stages = vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::MESH_EXT
        | vk::ShaderStageFlags::FRAGMENT;

    let exec_token = vk::IndirectCommandsExecutionSetTokenEXT::default()
        .ty(vk::IndirectExecutionSetInfoTypeEXT::SHADER_OBJECTS)
        .shader_stages(draw_stages);
    // Per VUID-VkIndirectCommandsLayoutTokenEXT-type-11333:
    // PUSH_DATA updateRange.stageFlags MUST be VK_SHADER_STAGE_ALL.
    // Ultra-lean 16-byte BDA pair (DrawData*, SceneGlobals*) instead of 240 B inline constants!
    let push_data_token = vk::IndirectCommandsPushConstantTokenEXT::default().update_range(
        vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 16,
        },
    );
    let tokens = [
        vk::IndirectCommandsLayoutTokenEXT::default()
            .ty(vk::IndirectCommandsTokenTypeEXT::EXECUTION_SET)
            .offset(0)
            .data(vk::IndirectCommandsTokenDataEXT {
                p_execution_set: &exec_token,
            }),
        vk::IndirectCommandsLayoutTokenEXT::default()
            .ty(vk::IndirectCommandsTokenTypeEXT::PUSH_DATA)
            .offset(mem::offset_of!(DgcMeshDrawCommand, draw_data_bda) as u32)
            .data(vk::IndirectCommandsTokenDataEXT {
                p_push_constant: &push_data_token,
            }),
        vk::IndirectCommandsLayoutTokenEXT::default()
            .ty(vk::IndirectCommandsTokenTypeEXT::DRAW_MESH_TASKS)
            .offset(mem::offset_of!(DgcMeshDrawCommand, dispatch) as u32),
    ];

    let layout_info = vk::IndirectCommandsLayoutCreateInfoEXT::default()
        .flags(vk::IndirectCommandsLayoutUsageFlagsEXT::EXPLICIT_PREPROCESS)
        .shader_stages(draw_stages)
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
        unsafe {
            (dgc.fp().destroy_indirect_execution_set_ext)(dgc.device(), execution_set, ptr::null());
        }
        return Err(format!("vkCreateIndirectCommandsLayoutEXT failed: {res:?}"));
    }

    let req_info = vk::GeneratedCommandsMemoryRequirementsInfoEXT::default()
        .indirect_execution_set(execution_set)
        .indirect_commands_layout(layout)
        .max_sequence_count(MAX_INSTANCES as u32)
        .max_draw_count(1);
    let mut mem_reqs2 = vk::MemoryRequirements2::default();
    unsafe {
        (dgc.fp().get_generated_commands_memory_requirements_ext)(
            dgc.device(),
            &req_info,
            &mut mem_reqs2,
        );
    }
    let preprocess_reqs = mem_reqs2.memory_requirements;
    let preprocess_size = preprocess_reqs.size;

    // Suballocate all 3 DEVICE_LOCAL DGC buffers inside ONE single vkAllocateMemory call!
    let out_cmds_size =
        (FRAMES_IN_FLIGHT * MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>()) as vk::DeviceSize;
    let draw_count_size = (FRAMES_IN_FLIGHT * 16) as vk::DeviceSize;
    let out_draw_data_size =
        (FRAMES_IN_FLIGHT * MAX_INSTANCES * mem::size_of::<DrawData>()) as vk::DeviceSize;

    let out_cmds_buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(out_cmds_size)
                .usage(
                    vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(dgc_out_cmds) failed: {e:?}"))?;

    let draw_count_buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(draw_count_size)
                .usage(
                    vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::INDIRECT_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(dgc_draw_count) failed: {e:?}"))?;

    let out_draw_data_buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(out_draw_data_size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(dgc_out_draw_data) failed: {e:?}"))?;

    let mut preprocess_bufs = Vec::with_capacity(FRAMES_IN_FLIGHT);
    if preprocess_size > 0 {
        for _ in 0..FRAMES_IN_FLIGHT {
            // Per VUID-VkGeneratedCommandsInfoEXT-preprocessAddress-11069:
            // each frame-in-flight slot gets its own dedicated PREPROCESS_BUFFER_EXT at offset 0.
            let mut usage2 = vk::BufferUsageFlags2CreateInfo::default().usage(
                vk::BufferUsageFlags2::PREPROCESS_BUFFER_EXT
                    | vk::BufferUsageFlags2::INDIRECT_BUFFER
                    | vk::BufferUsageFlags2::STORAGE_BUFFER
                    | vk::BufferUsageFlags2::SHADER_DEVICE_ADDRESS,
            );
            let pb = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(preprocess_size)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut usage2),
                    None,
                )
            }
            .map_err(|e| format!("create_buffer(dgc_preprocess) failed: {e:?}"))?;
            preprocess_bufs.push(pb);
        }
    }

    let req0 = unsafe { device.get_buffer_memory_requirements(out_cmds_buf) };
    let req1 = unsafe { device.get_buffer_memory_requirements(draw_count_buf) };
    let req_dd = unsafe { device.get_buffer_memory_requirements(out_draw_data_buf) };
    let mut total_size = 0u64;
    let off0 = align_up(total_size, req0.alignment.max(16));
    total_size = off0 + req0.size;
    let off1 = align_up(total_size, req1.alignment.max(16));
    total_size = off1 + req1.size;
    let off_dd = align_up(total_size, req_dd.alignment.max(16));
    total_size = off_dd + req_dd.size;
    let type_bits = req0.memory_type_bits & req1.memory_type_bits & req_dd.memory_type_bits;

    let mem_type = find_memory_type(
        instance,
        physical_device,
        type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mut flags_info =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(total_size)
        .memory_type_index(mem_type)
        .push_next(&mut flags_info);
    if memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(device_dgc_arena) failed: {e:?}"))?;

    unsafe {
        device
            .bind_buffer_memory(out_cmds_buf, memory, off0)
            .map_err(|e| format!("bind_buffer_memory(dgc_out_cmds) failed: {e:?}"))?;
        device
            .bind_buffer_memory(draw_count_buf, memory, off1)
            .map_err(|e| format!("bind_buffer_memory(dgc_draw_count) failed: {e:?}"))?;
        device
            .bind_buffer_memory(out_draw_data_buf, memory, off_dd)
            .map_err(|e| format!("bind_buffer_memory(dgc_out_draw_data) failed: {e:?}"))?;
    }

    let get_bda = |b: vk::Buffer| unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
    };

    let out_cmds = SubBuffer {
        buffer: out_cmds_buf,
        device_address: get_bda(out_cmds_buf),
    };
    let draw_count = SubBuffer {
        buffer: draw_count_buf,
        device_address: get_bda(draw_count_buf),
    };
    let out_draw_data = SubBuffer {
        buffer: out_draw_data_buf,
        device_address: get_bda(out_draw_data_buf),
    };
    let mut preprocess = Vec::with_capacity(preprocess_bufs.len());
    for pb in preprocess_bufs {
        let req2 = unsafe { device.get_buffer_memory_requirements(pb) };
        let combined = req2.memory_type_bits & preprocess_reqs.memory_type_bits;
        let pp_mem_type = find_memory_type(
            instance,
            physical_device,
            if combined != 0 {
                combined
            } else {
                req2.memory_type_bits
            },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let mut pp_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut pp_dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(pb);
        let mut pp_priority = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
        let mut pp_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req2.size.max(preprocess_size))
            .memory_type_index(pp_mem_type)
            .push_next(&mut pp_flags)
            .push_next(&mut pp_dedicated);
        if memory_priority_enabled {
            pp_alloc = pp_alloc.push_next(&mut pp_priority);
        }
        let pp_mem = unsafe { device.allocate_memory(&pp_alloc, None) }
            .map_err(|e| format!("allocate_memory(dgc_preprocess) failed: {e:?}"))?;
        unsafe { device.bind_buffer_memory(pb, pp_mem, 0) }
            .map_err(|e| format!("bind_buffer_memory(dgc_preprocess) failed: {e:?}"))?;
        preprocess.push((
            SubBuffer {
                buffer: pb,
                device_address: get_bda(pb),
            },
            pp_mem,
        ));
    }

    // Record a reusable executable state command buffer for `vkCmdPreprocessGeneratedCommandsEXT`.
    let state_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family_index),
            None,
        )
    }
    .map_err(|e| format!("create_command_pool(dgc_state) failed: {e:?}"))?;
    let state_cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(state_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| format!("allocate_command_buffers(dgc_state) failed: {e:?}"))?[0];
    unsafe {
        device
            .begin_command_buffer(state_cmd, &vk::CommandBufferBeginInfo::default())
            .map_err(|e| format!("begin_command_buffer(dgc_state) failed: {e:?}"))?;
        shader_object.cmd_bind_shaders(
            state_cmd,
            &[
                vk::ShaderStageFlags::VERTEX,
                vk::ShaderStageFlags::TASK_EXT,
                vk::ShaderStageFlags::MESH_EXT,
                vk::ShaderStageFlags::FRAGMENT,
            ],
            &[
                vk::ShaderEXT::null(),
                shaders.task,
                shaders.mesh,
                shaders.frag_openpbr,
            ],
        );
        // Intentionally left in the recording state per VUID-vkCmdPreprocessGeneratedCommandsEXT-stateCommandBuffer-11138.
    }

    tracing::debug!(
        device_dgc_arena_bytes = total_size,
        preprocess_size,
        stride = mem::size_of::<DgcMeshDrawCommand>(),
        max_sequences = MAX_INSTANCES,
        "VK_EXT_device_generated_commands ExecutionSet + ExplicitPreprocess + DeviceDgcArena initialized"
    );

    Ok(DgcState {
        execution_set,
        layout,
        memory,
        out_cmds,
        draw_count,
        out_draw_data,
        preprocess,
        preprocess_size,
        state_pool,
        state_cmd,
    })
}

unsafe fn destroy_dgc_state(
    device: &Device,
    dgc: &ext::device_generated_commands::Device,
    state: &DgcState,
) {
    unsafe {
        device.destroy_command_pool(state.state_pool, None);
        for (pp, mem) in &state.preprocess {
            device.destroy_buffer(pp.buffer, None);
            device.free_memory(*mem, None);
        }
        device.destroy_buffer(state.out_draw_data.buffer, None);
        device.destroy_buffer(state.draw_count.buffer, None);
        device.destroy_buffer(state.out_cmds.buffer, None);
        device.free_memory(state.memory, None);
        (dgc.fp().destroy_indirect_commands_layout_ext)(dgc.device(), state.layout, ptr::null());
        (dgc.fp().destroy_indirect_execution_set_ext)(
            dgc.device(),
            state.execution_set,
            ptr::null(),
        );
    }
}

/// Loads or compiles all 6 Slang SPIR-V 1.6 Shader Objects with native GPU binary disk caching:
/// - `cull` (`COMPUTE`, `DESCRIPTOR_HEAP`)
/// - `task` + `mesh` (`LINK_STAGE | DESCRIPTOR_HEAP | INDIRECT_BINDABLE`)
/// - `frag_openpbr`, `frag_holo`, `frag_debug` (independent `DESCRIPTOR_HEAP | INDIRECT_BINDABLE`
///   so `VkIndirectExecutionSetEXT` can swap fragment shaders dynamically per draw!)
fn create_or_load_scene_shaders(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    shader_object: &ext::shader_object::Device,
) -> Result<SceneShaders, String> {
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
        CULL_SPV,
        TASK_SPV,
        MESH_SPV,
        FRAG_OPENPBR_SPV,
        FRAG_HOLO_SPV,
        FRAG_DEBUG_SPV,
    ]);

    let cache_dir = PathBuf::from(SHADER_CACHE_DIR);
    let names = ["cull", "task", "mesh", "openpbr", "holo", "debug"];
    let paths: [PathBuf; 6] =
        std::array::from_fn(|i| cache_dir.join(format!("scene_{cache_hash:016x}.{}.bin", names[i])));

    let comp_flags = vk::ShaderCreateFlagsEXT::DESCRIPTOR_HEAP;
    let ind_flags =
        vk::ShaderCreateFlagsEXT::DESCRIPTOR_HEAP | vk::ShaderCreateFlagsEXT::INDIRECT_BINDABLE;

    let cached_bins: Option<Vec<Vec<u8>>> = paths.iter().map(fs::read).collect::<Result<_, _>>().ok();
    if let Some(bins) = cached_bins {
        let infos = [
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[0])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::TASK_EXT)
                .next_stage(vk::ShaderStageFlags::MESH_EXT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[1])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::MESH_EXT)
                .next_stage(vk::ShaderStageFlags::FRAGMENT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[2])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[3])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[4])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[5])
                .name(c"main"),
        ];

        match unsafe { shader_object.create_shaders(&infos, None) } {
            Ok(s) => {
                let total_bin_bytes: usize = bins.iter().map(Vec::len).sum();
                tracing::info!(
                    cache_hit = true,
                    shader_count = 6,
                    shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
                    total_binary_bytes = total_bin_bytes,
                    "Loaded 6 native Shader Objects from disk cache (VK_SHADER_CODE_TYPE_BINARY_EXT)"
                );
                return Ok(SceneShaders {
                    cull: s[0],
                    task: s[1],
                    mesh: s[2],
                    frag_openpbr: s[3],
                    frag_holo: s[4],
                    frag_debug: s[5],
                });
            }
            Err((partial, err)) => {
                for sh in partial {
                    if sh != vk::ShaderEXT::null() {
                        unsafe { shader_object.destroy_shader(sh, None) };
                    }
                }
                tracing::warn!(?err, "Cached shader binaries rejected; recompiling from Slang SPIR-V");
            }
        }
    }

    // Compile linked Task + Mesh together, and independent Compute + 3 Fragment shaders so
    // `VkIndirectExecutionSetEXT` can freely swap Fragment shaders per-draw.
    let link_ind_flags = vk::ShaderCreateFlagsEXT::LINK_STAGE | ind_flags;
    let task_mesh = unsafe {
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(link_ind_flags)
                    .stage(vk::ShaderStageFlags::TASK_EXT)
                    .next_stage(vk::ShaderStageFlags::MESH_EXT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(TASK_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(link_ind_flags)
                    .stage(vk::ShaderStageFlags::MESH_EXT)
                    .next_stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(MESH_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(TASK+MESH) failed: {e:?}"))?;

    let singles = unsafe {
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(comp_flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(CULL_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_OPENPBR_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_HOLO_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_DEBUG_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| {
        unsafe {
            shader_object.destroy_shader(task_mesh[0], None);
            shader_object.destroy_shader(task_mesh[1], None);
        }
        format!("vkCreateShadersEXT(COMPUTE+FRAGS) failed: {e:?}")
    })?;

    let out = SceneShaders {
        cull: singles[0],
        task: task_mesh[0],
        mesh: task_mesh[1],
        frag_openpbr: singles[1],
        frag_holo: singles[2],
        frag_debug: singles[3],
    };

    let all_handles = [
        out.cull,
        out.task,
        out.mesh,
        out.frag_openpbr,
        out.frag_holo,
        out.frag_debug,
    ];
    let mut total_bin_bytes = 0usize;
    if fs::create_dir_all(&cache_dir).is_ok() {
        for (i, &sh) in all_handles.iter().enumerate() {
            if let Ok(bin) = unsafe { shader_object.get_shader_binary_data(sh) } {
                total_bin_bytes += bin.len();
                let _ = fs::write(&paths[i], &bin);
            }
        }
    }

    tracing::info!(
        cache_hit = false,
        shader_count = 6,
        shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
        total_binary_bytes = total_bin_bytes,
        "Compiled 6 Slang SPIR-V 1.6 Shader Objects and saved native binaries"
    );

    Ok(out)
}

unsafe fn destroy_scene_shaders(
    shader_object: &ext::shader_object::Device,
    shaders: &SceneShaders,
) {
    unsafe {
        shader_object.destroy_shader(shaders.frag_debug, None);
        shader_object.destroy_shader(shaders.frag_holo, None);
        shader_object.destroy_shader(shaders.frag_openpbr, None);
        shader_object.destroy_shader(shaders.mesh, None);
        shader_object.destroy_shader(shaders.task, None);
        shader_object.destroy_shader(shaders.cull, None);
    }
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

        let timestamp_pool = create_timestamp_query_pool(device)?;
        if let Ok(name) = CString::new(format!("FrameSlot[{i}] Timestamp QueryPool")) {
            obs.set_object_name(timestamp_pool, &name);
        }

        slots.push(FrameSlot {
            command_pool: pool,
            command_buffer,
            acquire_semaphore,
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
