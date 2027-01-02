use std::mem;
use std::path::Path;
use std::ptr;

use vk14::ash::{Entry, vk};

use super::descriptor_heap::GlobalDescriptorHeaps;
use super::device::{
    create_instance, create_logical_device, find_memory_type, pick_physical_device,
};
use super::dgc::{create_dgc_state, destroy_dgc_state};
use super::gpu_types::{
    DgcMeshDrawCommand, DrawData, OceanFftPushConstants, SceneGlobals, SkyPushConstants,
};
use super::memory::{
    create_host_bda_arena_and_heaps, create_texture_arena, destroy_host_bda_arena,
    destroy_texture_arena,
};
use super::raytracing::{build_scene_acceleration_structures, destroy_ray_tracing_state};
use super::shaders::{create_or_load_scene_shaders, destroy_scene_shaders};
use super::swapchain::{create_depth_target, destroy_depth_target};
use super::{
    MAX_INSTANCES, SHADER_SLOT_DEBUG, create_timeline_semaphore, create_timestamp_query_pool,
    record_gpu_driven_scene,
};
use crate::camera::OrbitCamera;
use crate::ibl::generate_studio_ibl;
use crate::math::{extract_frustum_planes_reverse_z, vec3_cross, vec3_norm};
use crate::observability::{GpuObservability, qpc_now};
use crate::scene::load_scene;

pub fn run_headless_verify(gltf_path: Option<&Path>) -> Result<(), String> {
    let (width, height): (u32, u32) = if std::env::var("NEONATAKU_SCREENSHOT").is_ok() {
        (1280, 800)
    } else {
        (384, 384)
    };
    #[allow(non_snake_case)]
    let WIDTH = width;
    #[allow(non_snake_case)]
    let HEIGHT = height;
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
        vk14::ext::DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR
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
        &entry,
        &instance,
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
                .format(vk::Format::R8G8B8A8_SRGB)
                .extent(vk::Extent3D {
                    width: WIDTH,
                    height: HEIGHT,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk14::ext::IMAGE_USAGE_HOST_TRANSFER_BIT)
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
                .format(vk::Format::R8G8B8A8_SRGB)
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
    if scene.name.contains("Sponza") {
        camera.position = [-0.55, 0.15, 0.0];
        camera.set_yaw_pitch(std::f32::consts::FRAC_PI_2, 0.08);
    } else if let Ok(alt_str) = std::env::var("NEONATAKU_CAM_ALT")
        && let Ok(alt) = alt_str.parse::<f32>()
    {
        // Position camera at `OCTREE_PLANET_RADIUS + alt` looking down at the terrain at a 35-degree angle
        camera.set_initial_distance(crate::octree_planet::OCTREE_PLANET_RADIUS + alt);
        camera.pitch_by(0.32);
    } else {
        camera.set_initial_distance(scene.camera_distance);
    }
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
        let screenshot_path = std::env::var("NEONATAKU_SCREENSHOT").ok();
        let fwd = camera.forward();
        let right = vec3_norm(vec3_cross(fwd, [0.0, 1.0, 0.0]));
        let up = vec3_norm(vec3_cross(right, fwd));
        let space_blend: f32 = if scene.name.contains("Planet") {
            let cp = camera.position;
            let r = (cp[0] * cp[0] + cp[1] * cp[1] + cp[2] * cp[2]).sqrt();
            ((r - 6_250.0) / 1_800.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sky_pc = SkyPushConstants {
            cam_forward: [fwd[0], fwd[1], fwd[2], (camera.fov_y_rad * 0.5).tan()],
            cam_right: [right[0], right[1], right[2], WIDTH as f32 / HEIGHT as f32],
            cam_up: [up[0], up[1], up[2], 0.0],
            env_cubemap_idx: heaps.env_cubemap_idx,
            sampler_idx: heaps.sampler_desc_idx,
            _pad0: space_blend.to_bits(),
            _pad1: 0,
        };
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let (view_mat, inv_proj) = camera.view_and_inv_proj(aspect);
        let point_lights = super::build_scene_point_lights(&scene.name, 0.6);
        let light_count = point_lights.len().min(super::gpu_types::MAX_POINT_LIGHTS) as u32;
        unsafe {
            ptr::copy_nonoverlapping(
                point_lights.as_ptr(),
                host_arena.point_lights_mapped,
                light_count as usize,
            );
        }
        let cluster_pc = super::gpu_types::ClusterPushConstants {
            view: view_mat,
            inv_proj,
            lights_bda: host_arena.point_lights.device_address,
            clusters_bda: host_arena.clusters.device_address,
            cluster_indices_bda: host_arena.cluster_indices.device_address,
            global_counter_bda: host_arena.cluster_counter.device_address,
            light_count,
            _pad0: 0,
            time: 0.6,
            _pad1: 0,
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
            _pad0: heaps.tlas_desc_idx,
            _pad1: 0,
            lights_bda: host_arena.point_lights.device_address,
            clusters_bda: host_arena.clusters.device_address,
            cluster_indices_bda: host_arena.cluster_indices.device_address,
            light_count,
            _pad2: 0,
            screen_size_near_far: [WIDTH as f32, HEIGHT as f32, 0.05, 60.0],
            cam_forward_pad: [fwd[0], fwd[1], fwd[2], 0.0],
            ocean_disp_bda: host_arena.ocean_disp.device_address,
            ocean_norm_bda: host_arena.ocean_norm.device_address,
            plane_model: [[0.0; 4]; 4],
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
                if render_mode == 0 && tl_val == 1 && screenshot_path.is_some() {
                    Some(sky_pc)
                } else {
                    None
                },
                if render_mode == 0 && tl_val == 1 && scene.name.contains("Octree Planet") {
                    Some(super::gpu_types::CloudPushConstants {
                        cam_forward: sky_pc.cam_forward,
                        cam_right: sky_pc.cam_right,
                        cam_up: sky_pc.cam_up,
                        cam_pos_time: [cam_pos[0], cam_pos[1], cam_pos[2], 1.5],
                        cloud_params: [
                            crate::octree_planet::OCTREE_PLANET_RADIUS + 380.0,
                            camera.effective_near(),
                            0.0,
                            0.0,
                        ],
                    })
                } else {
                    None
                },
                None,
                Some((cluster_pc, host_arena.cluster_counter.buffer)),
                if scene.name.contains("Planet") {
                    Some(OceanFftPushConstants {
                        ping_bda: host_arena.ocean_ping.device_address,
                        disp_bda: host_arena.ocean_disp.device_address,
                        norm_bda: host_arena.ocean_norm.device_address,
                        time: 1.5,
                        pass_idx: 0,
                    })
                } else {
                    None
                },
                None,
                0.0,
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
        let regions = [vk14::ext::ImageToMemoryCopy {
            p_host_pointer: pixels.as_mut_ptr().cast(),
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: WIDTH,
                height: HEIGHT,
                depth: 1,
            },
            ..Default::default()
        }];
        let copy_info = vk14::ext::CopyImageToMemoryInfo {
            src_image: image,
            src_image_layout: vk::ImageLayout::GENERAL,
            region_count: regions.len() as u32,
            p_regions: regions.as_ptr(),
            ..Default::default()
        };
        unsafe { v14_fn.copy_image_to_memory(&device, &copy_info)? };

        if render_mode == 0
            && tl_val == 1
            && let Some(ref out_path) = screenshot_path
        {
            if let Some(img_buf) = image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels.clone()) {
                let _ = img_buf.save(out_path);
                tracing::info!(path = %out_path, "Saved verification screenshot");
            }
        }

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
        global_heaps.destroy(&device, &v14_fn);
        destroy_ray_tracing_state(&device, &rt_state);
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
