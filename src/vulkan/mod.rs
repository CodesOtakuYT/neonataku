mod descriptor_heap;
mod device;
mod dgc;
mod gpu_types;
mod memory;
mod raytracing;
mod render_graph;
mod retire;
mod shaders;
mod swapchain;
mod verify;

pub use verify::run_headless_verify;

use std::ffi::CString;
use std::mem;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use winit::window::Window;

use crate::camera::OrbitCamera;
use crate::ibl::{IblAssets, generate_studio_ibl};
use crate::math::extract_frustum_planes_reverse_z;
use crate::observability::{FrameTelemetry, GpuObservability, qpc_frequency, qpc_now};
use crate::scene::{discover_scene_catalog, load_scene, render_mode_name};
use crate::ui::{HudSnapshot, MAX_UI_QUADS, UiQuad, UiSystem};

use self::descriptor_heap::GlobalDescriptorHeaps;
use self::device::{
    Vulkan14DeviceFn, create_instance, create_logical_device, create_surface, pick_physical_device,
};
use self::dgc::{DgcState, create_dgc_state, destroy_dgc_state};
use self::gpu_types::{
    CloudPushConstants, ClusterPushConstants, CullPushConstants, DgcMeshDrawCommand, DrawData,
    MAX_POINT_LIGHTS, OceanFftPushConstants, PointLightGpu, SceneGlobals, SkyPushConstants,
    UiPushConstants,
};
use self::memory::{
    DescriptorHeaps, DeviceTextureArena, HostBdaArena, create_host_bda_arena_and_heaps,
    create_texture_arena, destroy_host_bda_arena, destroy_texture_arena, upload_ui_atlas,
};
use self::raytracing::{
    RayTracingState, build_scene_acceleration_structures, destroy_ray_tracing_state,
};
use self::render_graph::{Access, RenderGraph};
use self::retire::RetireQueue;
use self::shaders::{SceneShaders, create_or_load_scene_shaders, destroy_scene_shaders};
use self::swapchain::{
    DepthTarget, SwapchainState, create_depth_target, create_swapchain, destroy_depth_target,
    poll_past_present_timings,
};

const CULL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cull.comp.spv"));
pub(super) const CLUSTER_CULL_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/cluster_cull.comp.spv"));
pub(super) const OCEAN_FFT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ocean_fft.comp.spv"));
const TASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene.task.spv"));
const MESH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scene.mesh.spv"));
const FRAG_OPENPBR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cube.frag.spv"));
const FRAG_HOLO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/holo.frag.spv"));
const FRAG_DEBUG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/debug.frag.spv"));
pub(super) const FRAG_FOLIAGE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/foliage.frag.spv"));
pub(super) const FRAG_CLOUD_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/cloud.frag.spv"));
pub(super) const FRAG_OCEAN_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ocean.frag.spv"));
pub(super) const FRAG_TERRAIN_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/terrain.frag.spv"));
const UI_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ui.vert.spv"));
const UI_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ui.frag.spv"));
const SKY_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sky.vert.spv"));
const SKY_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv"));

const FRAMES_IN_FLIGHT: usize = 2;
pub(crate) const MAX_INSTANCES: usize = 16_384;
pub(crate) const DEFAULT_INSTANCES: u32 = 4_096;
const CLEAR_COLOR: [f32; 4] = [0.02, 0.024, 0.045, 1.0];
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const SHADER_CACHE_DIR: &str = ".shader_cache";

/// `VkIndirectExecutionSetEXT` shader slots (indices 0..2 populated via `pInitialShaders`):
///   0 = Task shader
///   1 = Mesh shader
///   2 = MaterialX 1.39.6 OpenPBR Surface Fragment shader
///   3 = Holographic Tech-Accent Fragment shader
///   4 = Meshlet Cluster & Normal Inspector Fragment shader
pub(crate) const SHADER_SLOT_OPENPBR: u32 = 2;
pub(crate) const SHADER_SLOT_HOLO: u32 = 3;
const SHADER_SLOT_DEBUG: u32 = 4;
pub(crate) const SHADER_SLOT_FOLIAGE: u32 = 5;
pub(crate) const SHADER_SLOT_OCEAN: u32 = 6;
pub(crate) const SHADER_SLOT_TERRAIN: u32 = 7;
const EXEC_SET_MAX_SHADERS: u32 = 8;

struct PendingSceneLoad {
    scene: crate::gltf_loader::LoadedScene,
    next_idx: Option<usize>,
    cam_focus: Option<[f32; 3]>,
    reuse_textures: bool,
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
    zero_init_memory: bool,
    queue_family_index: u32,
    ibl: IblAssets,
    scene_catalog: Vec<Option<PathBuf>>,
    active_scene_idx: usize,
    qpc_freq: f64,

    obs: GpuObservability,
    telemetry: FrameTelemetry,
    ui: UiSystem,
    hud_fps: f64,
    hud_cull_us: f64,
    hud_render_us: f64,

    swapchain: SwapchainState,
    desired_present_mode: vk::PresentModeKHR,
    pending_dynamic_present_mode: Option<vk::PresentModeKHR>,
    present_id_counter: u64,

    depth: DepthTarget,
    texture_arena: DeviceTextureArena,
    rt_state: RayTracingState,
    global_heaps: GlobalDescriptorHeaps,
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
    octree_focus: [f32; 3],
    last_octree_rebuild: Instant,
    pending_scene_rx: Option<std::sync::mpsc::Receiver<PendingSceneLoad>>,

    timeline_semaphore: vk::Semaphore,
    timeline_counter: u64,
    retire_queue: RetireQueue,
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

        let (scene_catalog, active_scene_idx) = discover_scene_catalog(gltf_path);
        let initial_path = scene_catalog
            .get(active_scene_idx)
            .and_then(|p| p.as_deref())
            .or(gltf_path);
        let (scene_res, ibl) = std::thread::scope(|s| {
            let ibl_handle = s.spawn(generate_studio_ibl);
            let scene_res = load_scene(initial_path);
            let ibl = ibl_handle.join().expect("IBL generator panicked");
            (scene_res, ibl)
        });
        let scene = scene_res?;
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
        let rt_state = build_scene_acceleration_structures(
            &instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            queue,
            gpu.queue_family_index,
            &scene.geometry,
            &scene.seeds,
        )?;

        let mut global_heaps = GlobalDescriptorHeaps::new(
            &instance,
            &desc_heap_instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            &descriptor_heap,
        )?;
        let (host_arena, heaps) = create_host_bda_arena_and_heaps(
            &instance,
            gpu.physical_device,
            &device,
            &v14_fn,
            &descriptor_heap,
            &mut global_heaps,
            &texture_arena,
            rt_state.tlas_bda,
            &scene,
            true,
            gpu.zero_init_memory,
            gpu.memory_priority,
        )?;
        obs.set_object_name(host_arena.vertices.buffer, c"Scene Vertices (Raw BDA)");
        obs.set_object_name(host_arena.meshlets.buffer, c"Scene Meshlets (Raw BDA)");
        obs.set_object_name(host_arena.meshlet_verts.buffer, c"Meshlet Vertex Indirection (Raw BDA)");
        obs.set_object_name(host_arena.meshlet_tris.buffer, c"Meshlet 8-bit Triangles (Raw BDA)");
        obs.set_object_name(host_arena.mesh_assets.buffer, c"MeshAsset Table (Raw BDA)");
        obs.set_object_name(host_arena.materials.buffer, c"Bindless MaterialGpu[] Table (Raw BDA)");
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
        if scene.name.contains("Sponza") {
            camera.position = [-0.55, 0.15, 0.0];
            camera.set_yaw_pitch(std::f32::consts::FRAC_PI_2, 0.08);
        } else {
            camera.set_initial_distance(scene.camera_distance);
        }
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
            zero_init_memory: gpu.zero_init_memory,
            queue_family_index: gpu.queue_family_index,
            ibl,
            scene_catalog,
            active_scene_idx,
            qpc_freq: qpc_frequency(),
            obs,
            telemetry: FrameTelemetry::new(),
            ui: UiSystem::new(),
            hud_fps: 0.0,
            hud_cull_us: 0.0,
            hud_render_us: 0.0,
            swapchain,
            desired_present_mode,
            pending_dynamic_present_mode: None,
            present_id_counter: 0,
            depth,
            texture_arena,
            rt_state,
            global_heaps,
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
            octree_focus: [86.0, 73.0, 189.0],
            last_octree_rebuild: Instant::now(),
            pending_scene_rx: None,
            timeline_semaphore,
            timeline_counter: 0,
            retire_queue: RetireQueue::new(),
            frames,
            frame_index: 0,
            pending_recreate_reason: None,
        })
    }

    pub fn on_mouse_delta(&mut self, dx: f64, dy: f64) {
        self.camera.on_mouse_delta(dx, dy);
    }

    pub fn on_move_key(&mut self, key: char, pressed: bool) {
        self.camera.set_move_key(key, pressed);
    }

    pub fn clear_camera_keys(&mut self) {
        self.camera.clear_keys();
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
        tracing::info!("Camera reset");
    }

    pub fn switch_scene(&mut self, delta: isize) -> Result<(), String> {
        if self.scene_catalog.len() <= 1 || self.pending_scene_rx.is_some() {
            return Ok(());
        }
        let len = self.scene_catalog.len() as isize;
        let next_idx = ((self.active_scene_idx as isize + delta).rem_euclid(len)) as usize;
        let target = self.scene_catalog[next_idx].clone();
        tracing::info!(
            index = next_idx,
            total = self.scene_catalog.len(),
            path = ?target,
            "Async loading scene in background thread..."
        );
        let (tx, rx) = std::sync::mpsc::channel();
        self.pending_scene_rx = Some(rx);
        std::thread::spawn(move || {
            if let Ok(scene) = load_scene(target.as_deref()) {
                let _ = tx.send(PendingSceneLoad {
                    scene,
                    next_idx: Some(next_idx),
                    cam_focus: None,
                    reuse_textures: false,
                });
            }
        });
        Ok(())
    }

    fn apply_loaded_scene(&mut self, loaded: PendingSceneLoad) -> Result<(), String> {
        let PendingSceneLoad {
            scene,
            next_idx,
            cam_focus,
            reuse_textures,
        } = loaded;

        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_dgc_state(&self.device, &self.dgc, &self.dgc_state);
            destroy_host_bda_arena(&self.device, &self.v14_fn, &self.host_arena);
            destroy_ray_tracing_state(&self.device, &self.rt_state);
            if !reuse_textures {
                destroy_texture_arena(&self.device, &self.texture_arena);
            }
        }

        if !reuse_textures {
            self.texture_arena = create_texture_arena(
                &self.instance,
                self.physical_device,
                &self.device,
                &self.v14_fn,
                &scene.textures,
                &self.ibl,
                self.memory_priority_enabled,
            )?;
        }
        let rt_state = build_scene_acceleration_structures(
            &self.instance,
            self.physical_device,
            &self.device,
            &self.v14_fn,
            self.queue,
            self.queue_family_index,
            &scene.geometry,
            &scene.seeds,
        )?;
        let (host_arena, heaps) = create_host_bda_arena_and_heaps(
            &self.instance,
            self.physical_device,
            &self.device,
            &self.v14_fn,
            &self.descriptor_heap,
            &mut self.global_heaps,
            &self.texture_arena,
            rt_state.tlas_bda,
            &scene,
            !reuse_textures,
            self.zero_init_memory,
            self.memory_priority_enabled,
        )?;
        let dgc_state = create_dgc_state(
            &self.instance,
            self.physical_device,
            &self.device,
            &self.shader_object,
            &self.dgc,
            self.queue_family_index,
            &self.shaders,
            self.memory_priority_enabled,
        )?;

        self.rt_state = rt_state;
        self.host_arena = host_arena;
        self.heaps = heaps;
        self.dgc_state = dgc_state;
        self.scene_name = scene.name;
        self.preset_counts = scene.preset_counts;
        self.active_instances = scene.default_instances;
        self.last_gpu_visible_draws = 0;
        self.ui.mark_atlas_dirty();

        if let Some(idx) = next_idx {
            self.active_scene_idx = idx;
            self.camera.clear_keys();
            if self.scene_name.contains("Sponza") {
                self.camera.position = [-0.55, 0.15, 0.0];
                self.camera.set_yaw_pitch(std::f32::consts::FRAC_PI_2, 0.08);
            } else {
                self.camera.set_initial_distance(scene.camera_distance);
            }
            self.octree_focus = self.camera.position;
        } else if let Some(focus) = cam_focus {
            self.octree_focus = focus;
        }
        self.last_octree_rebuild = Instant::now();
        Ok(())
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

    pub fn toggle_plane_mode(&mut self) {
        self.camera.toggle_plane_mode();
        tracing::info!(plane_mode = self.camera.plane_mode, "Toggled 3D Jet Flight Mode [P]");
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

        // Collect any deferred-deleted GPU resources whose timeline value has completed.
        if let Ok(completed) = unsafe { self.device.get_semaphore_counter_value(self.timeline_semaphore) } {
            unsafe { self.retire_queue.collect(&self.device, completed) };
        }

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
        self.camera.update(dt);

        // Poll async background scene / octree load completion (zero main-thread stall while building!)
        if let Some(rx) = self.pending_scene_rx.as_ref()
            && let Ok(loaded) = rx.try_recv()
        {
            self.pending_scene_rx = None;
            let _ = self.apply_loaded_scene(loaded);
        }

        // Live async adaptive Octree Planet re-subdivision + altitude-adaptive KSP flight speed!
        if self.scene_name.starts_with("Octree Planet") {
            let cp = self.camera.position;
            let cam_r = (cp[0] * cp[0] + cp[1] * cp[1] + cp[2] * cp[2]).sqrt();
            let altitude = (cam_r - crate::octree_planet::OCTREE_PLANET_RADIUS).abs();
            // Smoothly scale flight speed from ~2,400 u/s in orbit down to ~2 u/s on the ground!
            self.camera.move_speed = (altitude * 0.45).clamp(2.0, 2_800.0);

            if self.pending_scene_rx.is_none()
                && now.duration_since(self.last_octree_rebuild).as_secs_f32() > 0.30
            {
                let dx = cp[0] - self.octree_focus[0];
                let dy = cp[1] - self.octree_focus[1];
                let dz = cp[2] - self.octree_focus[2];
                let moved = (dx * dx + dy * dy + dz * dz).sqrt();
                if moved > (altitude * 0.22).max(1.5) {
                    let (tx, rx) = std::sync::mpsc::channel();
                    self.pending_scene_rx = Some(rx);
                    std::thread::spawn(move || {
                        let scene = crate::octree_planet::build_octree_planet_scene(cp);
                        let _ = tx.send(PendingSceneLoad {
                            scene,
                            next_idx: None,
                            cam_focus: Some(cp),
                            reuse_textures: true,
                        });
                    });
                }
            }
        }

        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let (view_proj, cam_pos) = self.camera.view_proj(aspect);
        let (view_mat, inv_proj) = self.camera.view_and_inv_proj(aspect);
        let frustum_planes = extract_frustum_planes_reverse_z(view_proj);
        let instance_count = self.active_instances;

        let point_lights = build_scene_point_lights(&self.scene_name, self.anim_time);
        let light_count = point_lights.len().min(MAX_POINT_LIGHTS) as u32;
        unsafe {
            ptr::copy_nonoverlapping(
                point_lights.as_ptr(),
                self.host_arena.point_lights_mapped,
                light_count as usize,
            );
        }

        let slot_globals_bda = self.host_arena.scene_globals.device_address
            + (slot_idx * mem::size_of::<SceneGlobals>()) as u64;
        let slot_dgc_cmds_bda = self.dgc_state.out_cmds.device_address
            + (slot_idx * MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>()) as u64;
        let slot_draw_count_offset = (slot_idx * 16) as vk::DeviceSize;
        let slot_draw_count_bda = self.dgc_state.draw_count.device_address + slot_draw_count_offset;

        let fwd = self.camera.forward();
        let right = self.camera.right();
        let up = self.camera.up();

        let cluster_near = 0.05_f32;
        let cluster_far = 60.0_f32;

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
            _pad0: self.heaps.tlas_desc_idx,
            _pad1: 0,
            lights_bda: self.host_arena.point_lights.device_address,
            clusters_bda: self.host_arena.clusters.device_address,
            cluster_indices_bda: self.host_arena.cluster_indices.device_address,
            light_count,
            _pad2: 0,
            screen_size_near_far: [
                extent.width as f32,
                extent.height as f32,
                cluster_near,
                cluster_far,
            ],
            cam_forward_pad: [fwd[0], fwd[1], fwd[2], 0.0],
            ocean_disp_bda: self.host_arena.ocean_disp.device_address,
            ocean_norm_bda: self.host_arena.ocean_norm.device_address,
            plane_model: self.camera.plane_model_matrix(),
        };

        let cluster_pc = ClusterPushConstants {
            view: view_mat,
            inv_proj,
            lights_bda: self.host_arena.point_lights.device_address,
            clusters_bda: self.host_arena.clusters.device_address,
            cluster_indices_bda: self.host_arena.cluster_indices.device_address,
            global_counter_bda: self.host_arena.cluster_counter.device_address,
            light_count,
            _pad0: 0,
            time: self.anim_time,
            _pad1: 0,
        };

        let space_blend: f32 = if self.scene_name.contains("Planet") {
            let r = (cam_pos[0] * cam_pos[0] + cam_pos[1] * cam_pos[1] + cam_pos[2] * cam_pos[2]).sqrt();
            ((r - 6_250.0) / 1_800.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sky_pc = SkyPushConstants {
            cam_forward: [fwd[0], fwd[1], fwd[2], (self.camera.fov_y_rad * 0.5).tan()],
            cam_right: [right[0], right[1], right[2], aspect],
            cam_up: [up[0], up[1], up[2], 0.0],
            env_cubemap_idx: self.heaps.env_cubemap_idx,
            sampler_idx: self.heaps.sampler_desc_idx,
            _pad0: space_blend.to_bits(),
            _pad1: 0,
        };

        let cloud_pc = if self.scene_name.contains("Octree Planet") {
            Some(CloudPushConstants {
                cam_forward: [fwd[0], fwd[1], fwd[2], (self.camera.fov_y_rad * 0.5).tan()],
                cam_right: [right[0], right[1], right[2], aspect],
                cam_up: [up[0], up[1], up[2], 0.0],
                cam_pos_time: [cam_pos[0], cam_pos[1], cam_pos[2], self.anim_time],
                cloud_params: [
                    crate::octree_planet::OCTREE_PLANET_RADIUS + 380.0,
                    self.camera.effective_near(),
                    0.0,
                    0.0,
                ],
            })
        } else {
            None
        };

        unsafe {
            ptr::write(self.host_arena.scene_globals_mapped.add(slot_idx), globals);
        }

        // 3b. Build Taffy + cosmic-text (English + Arabic RTL) HUD and upload dirty atlas via hostImageCopy.
        if let Some(ref timing) = completed_gpu_timing {
            self.hud_cull_us = timing.gpu_cull_us;
            self.hud_render_us = timing.gpu_render_us;
        }
        if dt > 0.0001 {
            let inst_fps = 1.0 / dt as f64;
            self.hud_fps = if self.hud_fps <= 0.0 {
                inst_fps
            } else {
                self.hud_fps * 0.92 + inst_fps * 0.08
            };
        }
        let mode_str = format!("{:?}", self.swapchain.present_mode);
        let hud = HudSnapshot {
            scene_name: &self.scene_name,
            present_mode: &mode_str,
            shading_mode: render_mode_name(self.render_mode),
            fps: self.hud_fps,
            gpu_cull_us: self.hud_cull_us,
            gpu_render_us: self.hud_render_us,
            visible_draws: self.last_gpu_visible_draws,
            total_instances: instance_count,
        };
        self.ui.build_hud(extent.width, extent.height, &hud);
        if let Some(atlas_pixels) = self.ui.take_dirty_atlas() {
            unsafe {
                upload_ui_atlas(&self.device, &self.v14_fn, &self.texture_arena, atlas_pixels)?;
            }
        }
        let ui_quads = self.ui.quads();
        let ui_quad_count = ui_quads.len().min(MAX_UI_QUADS) as u32;
        let slot_ui_quads_bda = self.host_arena.ui_quads.device_address
            + (slot_idx * MAX_UI_QUADS * mem::size_of::<UiQuad>()) as u64;
        if ui_quad_count > 0 {
            unsafe {
                ptr::copy_nonoverlapping(
                    ui_quads.as_ptr(),
                    self.host_arena.ui_quads_mapped.add(slot_idx * MAX_UI_QUADS),
                    ui_quad_count as usize,
                );
            }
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
                Some(sky_pc),
                cloud_pc,
                Some((slot_ui_quads_bda, ui_quad_count)),
                Some((cluster_pc, self.host_arena.cluster_counter.buffer)),
                if self.scene_name.contains("Planet") {
                    Some(OceanFftPushConstants {
                        ping_bda: self.host_arena.ocean_ping.device_address,
                        disp_bda: self.host_arena.ocean_disp.device_address,
                        norm_bda: self.host_arena.ocean_norm.device_address,
                        time: self.anim_time,
                        pass_idx: 0,
                    })
                } else {
                    None
                },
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
            Err(vk::Result::ERROR_PRESENT_TIMING_QUEUE_FULL_EXT) => {
                if let Some(pt) = self.present_timing_loader.as_ref() {
                    poll_past_present_timings(
                        pt,
                        &mut self.swapchain,
                        &mut self.telemetry,
                        self.qpc_freq,
                    );
                }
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
            self.retire_queue.drain_all(&self.device);

            for slot in &self.frames {
                self.device.destroy_query_pool(slot.timestamp_pool, None);
                self.device.destroy_semaphore(slot.acquire_semaphore, None);
                self.device.destroy_command_pool(slot.command_pool, None);
            }
            self.device.destroy_semaphore(self.timeline_semaphore, None);

            destroy_dgc_state(&self.device, &self.dgc, &self.dgc_state);
            destroy_scene_shaders(&self.shader_object, &self.shaders);

            destroy_host_bda_arena(&self.device, &self.v14_fn, &self.host_arena);
            self.global_heaps.destroy(&self.device, &self.v14_fn);
            destroy_ray_tracing_state(&self.device, &self.rt_state);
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
    sky_pass: Option<SkyPushConstants>,
    cloud_pass: Option<CloudPushConstants>,
    ui_pass: Option<(u64, u32)>,
    cluster_pass: Option<(ClusterPushConstants, vk::Buffer)>,
    ocean_fft_pass: Option<OceanFftPushConstants>,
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

    let mut graph = RenderGraph::new(device, obs, cmd);

    // --- Pass 1: GPU Compute Frustum Culling -> Device-Local DGC Command Stream + Draw Count ---
    unsafe {
        device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, timestamp_pool, 0);

        graph.add_pass(
            c"Zero DGC Draw Count",
            [0.60, 0.60, 0.60, 1.0],
            Access::TransferWrite,
            |c| device.cmd_fill_buffer(c, dgc_state.draw_count.buffer, draw_count_offset, 4, 0),
        );

        graph.add_pass(
            c"GPU Compute Frustum Cull",
            [0.95, 0.52, 0.18, 1.0],
            Access::ComputeReadWrite,
            |c| {
                shader_object.cmd_bind_shaders(c, &[vk::ShaderStageFlags::COMPUTE], &[shaders.cull]);
                let cull_pc = CullPushConstants {
                    globals_bda,
                    globals_bda_copy: globals_bda,
                };
                let push_data_info = vk::PushDataInfoEXT::default().offset(0).data(
                    vk::HostAddressRangeConstEXT::default().address(bytemuck::bytes_of(&cull_pc)),
                );
                (descriptor_heap.fp().cmd_push_data_ext)(c, &push_data_info);
                device.cmd_dispatch(c, instance_count.div_ceil(32).max(1), 1, 1);
            },
        );

        // --- Pass 1b: GPU Clustered Forward+ Light Culling (16x9x24 = 3,456 froxels) ---
        if let Some((cluster_pc, counter_buf)) = cluster_pass {
            graph.add_pass(
                c"Zero Cluster Counter",
                [0.60, 0.60, 0.60, 1.0],
                Access::TransferWrite,
                |c| device.cmd_fill_buffer(c, counter_buf, 0, 4, 0),
            );
            graph.add_pass(
                c"Clustered Forward+ Light Cull",
                [0.95, 0.80, 0.20, 1.0],
                Access::ComputeReadWrite,
                |c| {
                    shader_object.cmd_bind_shaders(
                        c,
                        &[vk::ShaderStageFlags::COMPUTE],
                        &[shaders.cluster_cull],
                    );
                    let cluster_push_info = vk::PushDataInfoEXT::default().offset(0).data(
                        vk::HostAddressRangeConstEXT::default()
                            .address(bytemuck::bytes_of(&cluster_pc)),
                    );
                    (descriptor_heap.fp().cmd_push_data_ext)(c, &cluster_push_info);
                    device.cmd_dispatch(c, 54, 1, 1);
                },
            );
        }

        // --- Pass 1c: 256x256 JONSWAP Spectral FFT Ocean Simulation (3 GPU Compute Passes) ---
        if let Some(mut fft_pc) = ocean_fft_pass {
            for (pass_idx, name, gx, gy) in [
                (0u32, c"Ocean FFT Pass 0 (JONSWAP + H-IFFT)", 1u32, 256u32),
                (1u32, c"Ocean FFT Pass 1 (V-IFFT Disp)", 256u32, 1u32),
                (2u32, c"Ocean FFT Pass 2 (Normals + Jacobian Foam)", 1u32, 256u32),
            ] {
                fft_pc.pass_idx = pass_idx;
                graph.add_pass(name, [0.15, 0.65, 0.95, 1.0], Access::ComputeReadWrite, |c| {
                    if pass_idx == 0 {
                        shader_object.cmd_bind_shaders(
                            c,
                            &[vk::ShaderStageFlags::COMPUTE],
                            &[shaders.ocean_fft],
                        );
                    }
                    let push_info = vk::PushDataInfoEXT::default().offset(0).data(
                        vk::HostAddressRangeConstEXT::default().address(bytemuck::bytes_of(&fft_pc)),
                    );
                    (descriptor_heap.fp().cmd_push_data_ext)(c, &push_info);
                    device.cmd_dispatch(c, gx, gy, 1);
                });
            }
        }

        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            timestamp_pool,
            1,
        );
    }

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
        shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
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

        // Optional Physical HDR Skybox pass (fullscreen triangle at Reverse-Z z=0.0, depth EQUAL => zero overdraw!).
        if let Some(sky_pc) = sky_pass {
            shader_object.cmd_bind_shaders(
                cmd,
                &[
                    vk::ShaderStageFlags::TASK_EXT,
                    vk::ShaderStageFlags::MESH_EXT,
                    vk::ShaderStageFlags::VERTEX,
                    vk::ShaderStageFlags::FRAGMENT,
                ],
                &[
                    vk::ShaderEXT::null(),
                    vk::ShaderEXT::null(),
                    shaders.sky_vert,
                    shaders.sky_frag,
                ],
            );
            shader_object.cmd_set_vertex_input(cmd, &[], &[]);
            shader_object.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
            shader_object.cmd_set_primitive_restart_enable(cmd, false);
            shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
            shader_object.cmd_set_depth_test_enable(cmd, true);
            shader_object.cmd_set_depth_write_enable(cmd, false);
            shader_object.cmd_set_depth_compare_op(cmd, vk::CompareOp::EQUAL);
            shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE]);

            let sky_pc_bytes: &[u8] = bytemuck::bytes_of(&sky_pc);
            let push_info = vk::PushDataInfoEXT::default()
                .offset(0)
                .data(vk::HostAddressRangeConstEXT::default().address(sky_pc_bytes));
            (descriptor_heap.fp().cmd_push_data_ext)(cmd, &push_info);

            device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        // Dedicated Transparent Analytical Orbital Cloud Layer (AFTER opaque DGC + Skybox, depth_write=false!).
        if let Some(cloud_pc) = cloud_pass {
            shader_object.cmd_bind_shaders(
                cmd,
                &[
                    vk::ShaderStageFlags::TASK_EXT,
                    vk::ShaderStageFlags::MESH_EXT,
                    vk::ShaderStageFlags::VERTEX,
                    vk::ShaderStageFlags::FRAGMENT,
                ],
                &[
                    vk::ShaderEXT::null(),
                    vk::ShaderEXT::null(),
                    shaders.sky_vert,
                    shaders.frag_cloud,
                ],
            );
            shader_object.cmd_set_vertex_input(cmd, &[], &[]);
            shader_object.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
            shader_object.cmd_set_primitive_restart_enable(cmd, false);
            shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
            shader_object.cmd_set_depth_test_enable(cmd, true);
            shader_object.cmd_set_depth_write_enable(cmd, false);
            shader_object.cmd_set_depth_compare_op(cmd, vk::CompareOp::GREATER);
            shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::TRUE]);
            shader_object.cmd_set_color_blend_equation(
                cmd,
                0,
                &[vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                    .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)],
            );

            let cloud_pc_bytes: &[u8] = bytemuck::bytes_of(&cloud_pc);
            let push_info = vk::PushDataInfoEXT::default()
                .offset(0)
                .data(vk::HostAddressRangeConstEXT::default().address(cloud_pc_bytes));
            (descriptor_heap.fp().cmd_push_data_ext)(cmd, &push_info);

            device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        // Optional Taffy + cosmic-text UI overlay (1 instanced draw call, zero vertex buffers!).
        if let Some((ui_quads_bda, ui_quad_count)) = ui_pass
            && ui_quad_count > 0
        {
            shader_object.cmd_bind_shaders(
                cmd,
                &[
                    vk::ShaderStageFlags::TASK_EXT,
                    vk::ShaderStageFlags::MESH_EXT,
                    vk::ShaderStageFlags::VERTEX,
                    vk::ShaderStageFlags::FRAGMENT,
                ],
                &[
                    vk::ShaderEXT::null(),
                    vk::ShaderEXT::null(),
                    shaders.ui_vert,
                    shaders.ui_frag,
                ],
            );
            shader_object.cmd_set_vertex_input(cmd, &[], &[]);
            shader_object.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
            shader_object.cmd_set_primitive_restart_enable(cmd, false);
            shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
            shader_object.cmd_set_depth_test_enable(cmd, false);
            shader_object.cmd_set_depth_write_enable(cmd, false);
            shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::TRUE]);
            shader_object.cmd_set_color_blend_equation(
                cmd,
                0,
                &[vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                    .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .alpha_blend_op(vk::BlendOp::ADD)],
            );

            let ui_pc = UiPushConstants {
                quads_bda: ui_quads_bda,
                screen_w: extent.width as f32,
                screen_h: extent.height as f32,
                atlas_tex_idx: heaps.ui_atlas_idx,
                sampler_idx: heaps.sampler_desc_idx,
            };
            let ui_pc_bytes: &[u8] = bytemuck::bytes_of(&ui_pc);
            let push_info = vk::PushDataInfoEXT::default()
                .offset(0)
                .data(vk::HostAddressRangeConstEXT::default().address(ui_pc_bytes));
            (descriptor_heap.fp().cmd_push_data_ext)(cmd, &push_info);

            device.cmd_draw(cmd, 6, ui_quad_count, 0, 0);
        }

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

pub(in crate::vulkan) fn build_scene_point_lights(scene_name: &str, time: f32) -> Vec<PointLightGpu> {
    let mut lights = Vec::with_capacity(MAX_POINT_LIGHTS);
    if scene_name.contains("Sponza") {
        // Ground-floor colonnade torches & braziers (left + right aisles)
        let xs = [-0.68_f32, -0.40, -0.12, 0.16, 0.44, 0.70];
        for (i, &x) in xs.iter().enumerate() {
            let phase = time * 5.2 + i as f32 * 1.73;
            let flicker = 0.92 + 0.08 * (phase.sin() * 0.6 + (phase * 2.3).cos() * 0.4);
            // Inner colonnade sconces (near the hanging cauldrons & curtains)
            lights.push(PointLightGpu {
                pos_radius: [x, 0.18, 0.24, 0.55],
                color_intensity: [1.0, 0.62, 0.28, 0.55 * flicker],
            });
            lights.push(PointLightGpu {
                pos_radius: [x, 0.18, -0.24, 0.55],
                color_intensity: [1.0, 0.62, 0.28, 0.55 * flicker],
            });
            // Outer walkway wall-wash lights (illuminating the deep shadowed side corridors)
            if i % 2 == 0 {
                lights.push(PointLightGpu {
                    pos_radius: [x + 0.10, 0.20, 0.44, 0.60],
                    color_intensity: [1.0, 0.68, 0.35, 0.48 * flicker],
                });
                lights.push(PointLightGpu {
                    pos_radius: [x + 0.10, 0.20, -0.44, 0.60],
                    color_intensity: [1.0, 0.68, 0.35, 0.48 * flicker],
                });
            }
        }
        // Upper-gallery warm sconces along both sides
        let upper_xs = [-0.55_f32, -0.18, 0.18, 0.55];
        for (i, &x) in upper_xs.iter().enumerate() {
            let phase = time * 4.1 + i as f32 * 2.1;
            let flicker = 0.94 + 0.06 * phase.sin();
            lights.push(PointLightGpu {
                pos_radius: [x, 0.44, 0.32, 0.60],
                color_intensity: [1.0, 0.72, 0.40, 0.45 * flicker],
            });
            lights.push(PointLightGpu {
                pos_radius: [x, 0.44, -0.32, 0.60],
                color_intensity: [1.0, 0.72, 0.40, 0.45 * flicker],
            });
        }
        // Hero lion-head alcove accent lights at both ends of the courtyard
        lights.push(PointLightGpu {
            pos_radius: [0.76, 0.20, 0.0, 0.65],
            color_intensity: [1.0, 0.74, 0.42, 0.85],
        });
        lights.push(PointLightGpu {
            pos_radius: [-0.76, 0.20, 0.0, 0.65],
            color_intensity: [1.0, 0.74, 0.42, 0.85],
        });
        // Subtle sky-bounce fill along the central courtyard
        for &x in &[-0.45_f32, 0.0, 0.45] {
            lights.push(PointLightGpu {
                pos_radius: [x, 0.26, 0.0, 0.90],
                color_intensity: [0.85, 0.92, 1.0, 0.22],
            });
        }
    } else {
        // Warm key + cool rim studio point lights for hero glTF models
        lights.push(PointLightGpu {
            pos_radius: [1.8, 1.4, 1.6, 5.0],
            color_intensity: [1.0, 0.88, 0.72, 2.2],
        });
        lights.push(PointLightGpu {
            pos_radius: [-1.8, 0.8, -1.4, 5.0],
            color_intensity: [0.55, 0.75, 1.0, 1.6],
        });
    }
    lights.truncate(MAX_POINT_LIGHTS);
    lights
}


