use std::mem;
use vk14::ash::{Device, ext, vk};
use crate::observability::GpuObservability;
use super::memory::DescriptorHeaps;
use super::descriptor_heap::HiZDescriptors;
use super::dgc::DgcState;
use super::gpu_types::{
    CloudPushConstants, ClusterPushConstants, CullPushConstants, DgcMeshDrawCommand,
    HiZPushConstants, MAX_POINT_LIGHTS, OceanFftPushConstants, PointLightGpu, SkyPushConstants,
    SpeedBlurPushConstants, UiPushConstants,
};
use super::hiz::HiZPyramid;
use super::render_graph::{Access, RenderGraph};
use super::shaders::SceneShaders;
use super::swapchain::DepthTarget;
use super::{CLEAR_COLOR, MAX_INSTANCES};

pub(super) unsafe fn record_gpu_driven_scene(
    device: &Device,
    shader_object: &ext::shader_object::Device,
    descriptor_heap: &vk14::ext::DescriptorHeapFn,
    dgc: &vk14::ext::DgcFn,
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
    hiz_pass: Option<(&HiZPyramid, HiZDescriptors)>,
    speed_warp: f32,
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
                let cull_bytes = bytemuck::bytes_of(&cull_pc);
                let push_data_info = vk14::ext::PushDataInfoEXT {
                    s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                    p_next: std::ptr::null(),
                    offset: 0,
                    data: vk14::ext::HostAddressRangeConstEXT {
                        address: cull_bytes.as_ptr().cast(),
                        size: cull_bytes.len(),
                    },
                };
                (descriptor_heap.cmd_push_data)(c, &push_data_info);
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
                    let cluster_bytes = bytemuck::bytes_of(&cluster_pc);
                    let cluster_push_info = vk14::ext::PushDataInfoEXT {
                        s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                        p_next: std::ptr::null(),
                        offset: 0,
                        data: vk14::ext::HostAddressRangeConstEXT {
                            address: cluster_bytes.as_ptr().cast(),
                            size: cluster_bytes.len(),
                        },
                    };
                    (descriptor_heap.cmd_push_data)(c, &cluster_push_info);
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
                    let fft_bytes = bytemuck::bytes_of(&fft_pc);
                    let push_info = vk14::ext::PushDataInfoEXT {
                        s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                        p_next: std::ptr::null(),
                        offset: 0,
                        data: vk14::ext::HostAddressRangeConstEXT {
                            address: fft_bytes.as_ptr().cast(),
                            size: fft_bytes.len(),
                        },
                    };
                    (descriptor_heap.cmd_push_data)(c, &push_info);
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
    let gen_info = vk14::ext::GeneratedCommandsInfoEXT {
        s_type: vk14::ext::STYPE_GENERATED_COMMANDS_INFO_EXT,
        p_next: std::ptr::null(),
        shader_stages: vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::FRAGMENT,
        indirect_execution_set: dgc_state.execution_set,
        indirect_commands_layout: dgc_state.layout,
        indirect_address: dgc_cmds_bda,
        indirect_address_size: (MAX_INSTANCES * mem::size_of::<DgcMeshDrawCommand>())
            as vk::DeviceSize,
        preprocess_address: preprocess_addr,
        preprocess_size: dgc_state.preprocess_size,
        max_sequence_count: instance_count,
        sequence_count_address: draw_count_bda,
        max_draw_count: 1,
    };

    let cull_to_preprocess = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::COMMAND_PREPROCESS_NV
                | vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::TRANSFER,
        )
        .dst_access_mask(
            vk::AccessFlags2::COMMAND_PREPROCESS_READ_NV
                | vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::TRANSFER_READ,
        )];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&cull_to_preprocess),
        );
        (dgc.cmd_preprocess_generated_commands)(cmd, &gen_info, dgc_state.state_cmd);
    }

    let dgc_mem_barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMMAND_PREPROCESS_NV)
        .src_access_mask(vk::AccessFlags2::COMMAND_PREPROCESS_WRITE_NV)
        .dst_stage_mask(
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMMAND_PREPROCESS_NV,
        )
        .dst_access_mask(
            vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::COMMAND_PREPROCESS_READ_NV,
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

        let res_heap_bind = vk14::ext::BindHeapInfoEXT::new(
            heaps.resource_bind_range,
            heaps.resource_reserved_offset,
            heaps.resource_reserved_size,
        );
        let samp_heap_bind = vk14::ext::BindHeapInfoEXT::new(
            heaps.sampler_bind_range,
            heaps.sampler_reserved_offset,
            heaps.sampler_reserved_size,
        );
        (descriptor_heap.cmd_bind_resource_heap)(cmd, &res_heap_bind);
        (descriptor_heap.cmd_bind_sampler_heap)(cmd, &samp_heap_bind);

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
        (dgc.cmd_execute_generated_commands)(cmd, vk::TRUE, &gen_info);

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
            let push_info = vk14::ext::PushDataInfoEXT {
                s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                p_next: std::ptr::null(),
                offset: 0,
                data: vk14::ext::HostAddressRangeConstEXT {
                    address: sky_pc_bytes.as_ptr().cast(),
                    size: sky_pc_bytes.len(),
                },
            };
            (descriptor_heap.cmd_push_data)(cmd, &push_info);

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
            let push_info = vk14::ext::PushDataInfoEXT {
                s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                p_next: std::ptr::null(),
                offset: 0,
                data: vk14::ext::HostAddressRangeConstEXT {
                    address: cloud_pc_bytes.as_ptr().cast(),
                    size: cloud_pc_bytes.len(),
                },
            };
            (descriptor_heap.cmd_push_data)(cmd, &push_info);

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
            let push_info = vk14::ext::PushDataInfoEXT {
                s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                p_next: std::ptr::null(),
                offset: 0,
                data: vk14::ext::HostAddressRangeConstEXT {
                    address: ui_pc_bytes.as_ptr().cast(),
                    size: ui_pc_bytes.len(),
                },
            };
            (descriptor_heap.cmd_push_data)(cmd, &push_info);

            device.cmd_draw(cmd, 6, ui_quad_count, 0, 0);
        }

        device.cmd_end_rendering(cmd);

        // Reverse-Z Hi-Z Occlusion Pyramid Downsample (depth -> mip 0 -> ... -> mip N-1)
        if let Some((hiz, hiz_desc)) = hiz_pass {
            obs.cmd_begin_label(cmd, c"Pass: Hi-Z Depth Pyramid", [0.45, 0.35, 0.90, 1.0]);
            let depth_to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL)
                .image(depth.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::DEPTH)
                        .level_count(1)
                        .layer_count(1),
                )];
            let hiz_to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(hiz.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(hiz.mip_levels)
                        .layer_count(1),
                )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&depth_to_read),
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&hiz_to_general),
            );

            shader_object.cmd_bind_shaders(cmd, &[vk::ShaderStageFlags::COMPUTE], &[shaders.hiz]);

            let mut src_w = extent.width;
            let mut src_h = extent.height;
            let mut dst_w = hiz.width;
            let mut dst_h = hiz.height;
            let mips = hiz.mip_levels.min(14);
            for mip in 0..mips {
                let pc = HiZPushConstants {
                    src_tex_idx: if mip == 0 {
                        hiz_desc.depth_sampled_idx
                    } else {
                        hiz_desc.mip_sampled_base + (mip - 1)
                    },
                    dst_img_idx: hiz_desc.mip_storage_base + mip,
                    src_width: src_w,
                    src_height: src_h,
                    dst_width: dst_w,
                    dst_height: dst_h,
                    sampler_idx: heaps.sampler_desc_idx,
                    _pad0: 0,
                };
                let pc_bytes: &[u8] = bytemuck::bytes_of(&pc);
                let push_info = vk14::ext::PushDataInfoEXT {
                    s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                    p_next: std::ptr::null(),
                    offset: 0,
                    data: vk14::ext::HostAddressRangeConstEXT {
                        address: pc_bytes.as_ptr().cast(),
                        size: pc_bytes.len(),
                    },
                };
                (descriptor_heap.cmd_push_data)(cmd, &push_info);
                device.cmd_dispatch(cmd, dst_w.div_ceil(8), dst_h.div_ceil(8), 1);

                let mip_bar = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(hiz.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .base_mip_level(mip)
                            .level_count(1)
                            .layer_count(1),
                    )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&mip_bar),
                );

                src_w = dst_w;
                src_h = dst_h;
                dst_w = (dst_w / 2).max(1);
                dst_h = (dst_h / 2).max(1);
            }
            obs.cmd_end_label(cmd);

            // Supersonic Radial Corner Motion-Blur Post-Processing Pass (ONLY runs when boosting: speed_warp > 0.01!)
            if speed_warp > 0.01 {
                obs.cmd_begin_label(cmd, c"Pass: Speed Corner Blur", [0.95, 0.35, 0.55, 1.0]);
                let copy_bars = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .image(color_image)
                        .subresource_range(color_range),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(hiz.post_image)
                        .subresource_range(color_range),
                ];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&copy_bars),
                );

                let copy_region = [vk::ImageCopy::default()
                    .src_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .dst_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })];
                device.cmd_copy_image(
                    cmd,
                    color_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    hiz.post_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy_region,
                );

                let post_bars = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(color_image)
                        .subresource_range(color_range),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(hiz.post_image)
                        .subresource_range(color_range),
                ];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&post_bars),
                );

                let post_color_att = [vk::RenderingAttachmentInfo::default()
                    .image_view(color_view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let post_ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&post_color_att);
                device.cmd_begin_rendering(cmd, &post_ri);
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
                        shaders.speed_blur,
                    ],
                );
                shader_object.cmd_set_depth_test_enable(cmd, false);
                shader_object.cmd_set_depth_write_enable(cmd, false);
                shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE]);
                let sb_pc = SpeedBlurPushConstants {
                    src_tex_idx: hiz_desc.post_copy_sampled_idx,
                    sampler_idx: heaps.sampler_desc_idx,
                    speed_warp,
                    aspect: extent.width as f32 / extent.height.max(1) as f32,
                };
                let sb_bytes: &[u8] = bytemuck::bytes_of(&sb_pc);
                let sb_push = vk14::ext::PushDataInfoEXT {
                    s_type: vk14::ext::STYPE_PUSH_DATA_INFO_EXT,
                    p_next: std::ptr::null(),
                    offset: 0,
                    data: vk14::ext::HostAddressRangeConstEXT {
                        address: sb_bytes.as_ptr().cast(),
                        size: sb_bytes.len(),
                    },
                };
                (descriptor_heap.cmd_push_data)(cmd, &sb_push);
                device.cmd_draw(cmd, 3, 1, 0, 0);
                device.cmd_end_rendering(cmd);
                obs.cmd_end_label(cmd);
            }
        }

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


