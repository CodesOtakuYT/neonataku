use std::mem;
use std::ptr;

use jay_ash::{Device, Instance, ext, vk};

use super::device::find_memory_type;
use super::gpu_types::{DgcMeshDrawCommand, DrawData, align_up};
use super::memory::SubBuffer;
use super::shaders::SceneShaders;
use super::{
    EXEC_SET_MAX_SHADERS, FRAMES_IN_FLIGHT, MAX_INSTANCES, SHADER_SLOT_DEBUG, SHADER_SLOT_FOLIAGE,
    SHADER_SLOT_HOLO, SHADER_SLOT_OCEAN, SHADER_SLOT_TERRAIN,
};

pub(super) struct DgcState {
    pub(super) execution_set: vk::IndirectExecutionSetEXT,
    pub(super) layout: vk::IndirectCommandsLayoutEXT,
    pub(super) memory: vk::DeviceMemory,
    pub(super) out_cmds: SubBuffer,
    pub(super) draw_count: SubBuffer,
    pub(super) out_draw_data: SubBuffer,
    pub(super) preprocess: Vec<(SubBuffer, vk::DeviceMemory)>,
    pub(super) preprocess_size: vk::DeviceSize,
    pub(super) state_pool: vk::CommandPool,
    pub(super) state_cmd: vk::CommandBuffer,
}


pub(super) fn create_dgc_state(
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
        vk::WriteIndirectExecutionSetShaderEXT::default()
            .index(SHADER_SLOT_FOLIAGE)
            .shader(shaders.frag_foliage),
        vk::WriteIndirectExecutionSetShaderEXT::default()
            .index(SHADER_SLOT_OCEAN)
            .shader(shaders.frag_ocean),
        vk::WriteIndirectExecutionSetShaderEXT::default()
            .index(SHADER_SLOT_TERRAIN)
            .shader(shaders.frag_terrain),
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

pub(super) unsafe fn destroy_dgc_state(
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
