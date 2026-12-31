//! Hardware Ray Tracing Acceleration Structures (BLAS + TLAS) for `VK_KHR_ray_query` Sun Shadows.
//!
//! Built once per loaded scene on the GPU via `VK_KHR_acceleration_structure`,
//! then bound directly into `ResourceHeapEXT` as `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`.

use std::mem;
use std::ptr;

use jay_ash::{Device, Instance, khr, vk};

use super::device::{Vulkan14DeviceFn, find_memory_type};
use super::gpu_types::align_up;
use crate::mesh::SceneGeometry;

pub(super) struct RayTracingState {
    pub(super) as_loader: khr::acceleration_structure::Device,
    pub(super) blas: vk::AccelerationStructureKHR,
    pub(super) tlas: vk::AccelerationStructureKHR,
    pub(super) tlas_bda: vk::DeviceAddress,
    as_buffer: vk::Buffer,
    as_memory: vk::DeviceMemory,
}

fn create_bda_buffer(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    mem_props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory, vk::DeviceAddress), String> {
    let buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size.max(64))
                .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(rt) failed: {e:?}"))?;

    let reqs = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_type = find_memory_type(instance, physical_device, reqs.memory_type_bits, mem_props)?;
    let mut flags_info =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type)
        .push_next(&mut flags_info);
    let mem = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(rt) failed: {e:?}"))?;
    unsafe { device.bind_buffer_memory(buf, mem, 0) }
        .map_err(|e| format!("bind_buffer_memory(rt) failed: {e:?}"))?;
    let bda = unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
    };
    Ok((buf, mem, bda))
}

pub(super) fn build_scene_acceleration_structures(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    queue: vk::Queue,
    queue_family_index: u32,
    geometry: &SceneGeometry,
    seeds: &[crate::mesh::OrbitSeed],
) -> Result<RayTracingState, String> {
    let as_loader = khr::acceleration_structure::Device::new(instance, device);

    // Reconstruct flat triangle index buffer from ONLY stationary LOD0 assets (never stack LOD1/LOD2
    // or moving orbital meshes on top of each other in the BLAS, which causes self-shadowing artifacts!).
    let mut flat_indices: Vec<u32> = Vec::with_capacity(geometry.total_triangles * 3);
    let mut included_assets = vec![false; geometry.assets.len()];
    for seed in seeds {
        if seed.orbit_params[0] != 0.0 || seed.orbit_params[3] < -0.5 {
            continue; // skip orbiting objects and instanced scatter props
        }
        let mat_id = (seed.material_mesh[0] + 0.5) as u32;
        if mat_id == 1 || mat_id == 3 {
            continue; // skip animated FFT-displaced ocean and orbital cloud shell from static RT BLAS!
        }
        let lod0_idx = (seed.material_mesh[1] + 0.5) as usize;
        if lod0_idx < included_assets.len() {
            included_assets[lod0_idx] = true;
        }
    }
    for (asset_idx, &include) in included_assets.iter().enumerate() {
        if !include {
            continue;
        }
        let asset = geometry.assets[asset_idx];
        let m_start = asset.meshlet_offset as usize;
        let m_end = m_start + asset.meshlet_count as usize;
        for m in &geometry.meshlets[m_start..m_end] {
            let v_off = m.vertex_offset as usize;
            let t_off = m.triangle_offset as usize;
            for t in 0..m.triangle_count as usize {
                let i0 = geometry.meshlet_triangles[t_off + t * 3] as usize;
                let i1 = geometry.meshlet_triangles[t_off + t * 3 + 1] as usize;
                let i2 = geometry.meshlet_triangles[t_off + t * 3 + 2] as usize;
                flat_indices.push(geometry.meshlet_vertices[v_off + i0]);
                flat_indices.push(geometry.meshlet_vertices[v_off + i1]);
                flat_indices.push(geometry.meshlet_vertices[v_off + i2]);
            }
        }
    }
    // Fallback if all seeds were orbiting (e.g. procedural galaxy): include asset 0
    if flat_indices.is_empty() && !geometry.assets.is_empty() {
        let asset = geometry.assets[0];
        let m_start = asset.meshlet_offset as usize;
        let m_end = m_start + asset.meshlet_count as usize;
        for m in &geometry.meshlets[m_start..m_end] {
            let v_off = m.vertex_offset as usize;
            let t_off = m.triangle_offset as usize;
            for t in 0..m.triangle_count as usize {
                let i0 = geometry.meshlet_triangles[t_off + t * 3] as usize;
                let i1 = geometry.meshlet_triangles[t_off + t * 3 + 1] as usize;
                let i2 = geometry.meshlet_triangles[t_off + t * 3 + 2] as usize;
                flat_indices.push(geometry.meshlet_vertices[v_off + i0]);
                flat_indices.push(geometry.meshlet_vertices[v_off + i1]);
                flat_indices.push(geometry.meshlet_vertices[v_off + i2]);
            }
        }
    }
    let tri_count = (flat_indices.len() / 3) as u32;
    let vert_count = geometry.vertices.len() as u32;

    let host_vis =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    // Upload temporary vertex + index buffers for BLAS build
    let vb_bytes: &[u8] = bytemuck::cast_slice(&geometry.vertices);
    let ib_bytes: &[u8] = bytemuck::cast_slice(&flat_indices);
    let (vb, vb_mem, vb_bda) = create_bda_buffer(
        instance,
        physical_device,
        device,
        vb_bytes.len() as u64,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        host_vis,
    )?;
    let (ib, ib_mem, ib_bda) = create_bda_buffer(
        instance,
        physical_device,
        device,
        ib_bytes.len() as u64,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        host_vis,
    )?;
    unsafe {
        let vp = v14_fn.map_memory2(device, vb_mem, 0, vb_bytes.len() as u64)? as *mut u8;
        ptr::copy_nonoverlapping(vb_bytes.as_ptr(), vp, vb_bytes.len());
        v14_fn.unmap_memory2(device, vb_mem)?;

        let ip = v14_fn.map_memory2(device, ib_mem, 0, ib_bytes.len() as u64)? as *mut u8;
        ptr::copy_nonoverlapping(ib_bytes.as_ptr(), ip, ib_bytes.len());
        v14_fn.unmap_memory2(device, ib_mem)?;
    }

    // Query BLAS sizes
    let blas_triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vb_bda,
        })
        .vertex_stride(mem::size_of::<crate::mesh::Vertex>() as u64)
        .max_vertex(vert_count.saturating_sub(1))
        .index_type(vk::IndexType::UINT32)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: ib_bda,
        });
    let blas_geom = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            triangles: blas_triangles,
        })];
    let blas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&blas_geom);
    let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        as_loader.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &blas_build_info,
            &[tri_count],
            &mut blas_sizes,
        );
    }

    // Query TLAS sizes (1 instance)
    let tlas_instances_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false);
    let tlas_geom_query = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: tlas_instances_data,
        })];
    let tlas_build_query = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&tlas_geom_query);
    let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        as_loader.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &tlas_build_query,
            &[1],
            &mut tlas_sizes,
        );
    }

    // Single DEVICE_LOCAL buffer holding both BLAS and TLAS (256-byte aligned)
    let blas_offset = 0u64;
    let tlas_offset = align_up(blas_sizes.acceleration_structure_size, 256);
    let total_as_size = tlas_offset + tlas_sizes.acceleration_structure_size;
    let (as_buffer, as_memory, _) = create_bda_buffer(
        instance,
        physical_device,
        device,
        total_as_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let blas = unsafe {
        as_loader.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(as_buffer)
                .offset(blas_offset)
                .size(blas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
            None,
        )
    }
    .map_err(|e| format!("create_acceleration_structure(BLAS) failed: {e:?}"))?;

    let blas_bda = unsafe {
        as_loader.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas),
        )
    };

    let tlas = unsafe {
        as_loader.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(as_buffer)
                .offset(tlas_offset)
                .size(tlas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
            None,
        )
    }
    .map_err(|e| format!("create_acceleration_structure(TLAS) failed: {e:?}"))?;

    let tlas_bda = unsafe {
        as_loader.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(tlas),
        )
    };

    // Instance buffer (1 identity instance pointing to BLAS)
    // Vulkan VkTransformMatrixKHR is 3x4 row-major (12 floats: [1,0,0,0, 0,1,0,0, 0,0,1,0]).
    // jay-ash stores it as [[f32; 3]; 4], so pack the 12 row-major floats across the 4x3 array:
    let identity_3x4 = vk::TransformMatrixKHR {
        matrix: [
            [1.0, 0.0, 0.0], // idx 0,1,2  -> row0[0..3]
            [0.0, 0.0, 1.0], // idx 3,4,5  -> row0[3]=0, row1[0]=0, row1[1]=1
            [0.0, 0.0, 0.0], // idx 6,7,8  -> row1[2]=0, row1[3]=0, row2[0]=0
            [0.0, 1.0, 0.0], // idx 9,10,11 -> row2[1]=0, row2[2]=1, row2[3]=0
        ],
    };
    let inst = vk::AccelerationStructureInstanceKHR {
        transform: identity_3x4,
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xFF),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: blas_bda,
        },
    };
    let inst_size = mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
    let (inst_buf, inst_mem, inst_bda) = create_bda_buffer(
        instance,
        physical_device,
        device,
        inst_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        host_vis,
    )?;
    unsafe {
        let p = v14_fn.map_memory2(device, inst_mem, 0, inst_size)? as *mut vk::AccelerationStructureInstanceKHR;
        ptr::write(p, inst);
        v14_fn.unmap_memory2(device, inst_mem)?;
    }

    // Temporary scratch buffer
    let scratch_size = blas_sizes.build_scratch_size.max(tlas_sizes.build_scratch_size);
    let (scratch_buf, scratch_mem, scratch_bda) = create_bda_buffer(
        instance,
        physical_device,
        device,
        scratch_size + 256,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let scratch_aligned = align_up(scratch_bda, 256);

    // One-shot command buffer to build BLAS -> barrier -> build TLAS
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
            None,
        )
    }
    .map_err(|e| format!("create_command_pool(rt) failed: {e:?}"))?;
    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| format!("allocate_command_buffers(rt) failed: {e:?}"))?[0];

    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_command_buffer(rt) failed: {e:?}"))?;

        let blas_build = blas_build_info
            .dst_acceleration_structure(blas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_aligned,
            });
        let blas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(tri_count)];
        as_loader.cmd_build_acceleration_structures(cmd, &[blas_build], &[&blas_range]);

        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));

        let tlas_inst = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_bda,
            });
        let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: tlas_inst,
            })];
        let tlas_build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(tlas)
            .geometries(&tlas_geom)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_aligned,
            });
        let tlas_range =
            [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
        as_loader.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&tlas_range]);

        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end_command_buffer(rt) failed: {e:?}"))?;

        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| format!("create_fence(rt) failed: {e:?}"))?;
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        device
            .queue_submit2(
                queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)],
                fence,
            )
            .map_err(|e| format!("queue_submit2(rt) failed: {e:?}"))?;
        device
            .wait_for_fences(&[fence], true, 10_000_000_000)
            .map_err(|e| format!("wait_for_fences(rt) failed: {e:?}"))?;

        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(scratch_buf, None);
        device.free_memory(scratch_mem, None);
        device.destroy_buffer(inst_buf, None);
        device.free_memory(inst_mem, None);
        device.destroy_buffer(ib, None);
        device.free_memory(ib_mem, None);
        device.destroy_buffer(vb, None);
        device.free_memory(vb_mem, None);
    }

    tracing::info!(
        triangles = tri_count,
        blas_kb = blas_sizes.acceleration_structure_size / 1024,
        tlas_bytes = tlas_sizes.acceleration_structure_size,
        "Built hardware RT BLAS + TLAS for VK_KHR_ray_query sun shadows"
    );

    Ok(RayTracingState {
        as_loader,
        blas,
        tlas,
        tlas_bda,
        as_buffer,
        as_memory,
    })
}

pub(super) unsafe fn destroy_ray_tracing_state(device: &Device, rt: &RayTracingState) {
    unsafe {
        rt.as_loader.destroy_acceleration_structure(rt.tlas, None);
        rt.as_loader.destroy_acceleration_structure(rt.blas, None);
        device.destroy_buffer(rt.as_buffer, None);
        device.free_memory(rt.as_memory, None);
    }
}
