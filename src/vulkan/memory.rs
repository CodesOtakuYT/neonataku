use std::mem;
use std::ptr;

use jay_ash::{Device, Instance, ext, vk};

use super::FRAMES_IN_FLIGHT;
use super::device::{Vulkan14DeviceFn, find_memory_type};
use super::gpu_types::{
    CLUSTER_COUNT, ClusterCell, MAX_CLUSTER_INDICES, MAX_POINT_LIGHTS, PointLightGpu, SceneGlobals,
    align_up,
};
use crate::gltf_loader::LoadedScene;
use crate::ibl::IblAssets;
use crate::texture::TextureSource;
use crate::ui::{MAX_UI_QUADS, UI_ATLAS_SIZE, UiQuad};

pub(super) struct SubBuffer {
    pub(super) buffer: vk::Buffer,
    pub(super) device_address: vk::DeviceAddress,
}

/// Single suballocated host-visible BDA memory arena holding:
/// - Static meshletized scene geometry (`vertices`, `meshlets`, `meshlet_verts`, `meshlet_tris`, `mesh_assets`)
/// - Image-only `VK_EXT_descriptor_heap` resource + sampler heaps
/// - Persistently-mapped per-frame `SceneGlobals` & `InstanceData[]` streams read by `cull.comp.slang`
pub(super) struct HostBdaArena {
    pub(super) memory: vk::DeviceMemory,
    pub(super) vertices: SubBuffer,
    pub(super) meshlets: SubBuffer,
    pub(super) meshlet_verts: SubBuffer,
    pub(super) meshlet_tris: SubBuffer,
    pub(super) mesh_assets: SubBuffer,
    pub(super) materials: SubBuffer,
    pub(super) resource_heap: SubBuffer,
    pub(super) sampler_heap: SubBuffer,
    pub(super) scene_globals: SubBuffer,
    pub(super) seeds: SubBuffer,
    pub(super) draw_count_readback: SubBuffer,
    pub(super) ui_quads: SubBuffer,
    pub(super) point_lights: SubBuffer,
    pub(super) clusters: SubBuffer,
    pub(super) cluster_indices: SubBuffer,
    pub(super) cluster_counter: SubBuffer,
    pub(super) ocean_ping: SubBuffer,
    pub(super) ocean_disp: SubBuffer,
    pub(super) ocean_norm: SubBuffer,
    pub(super) scene_globals_mapped: *mut SceneGlobals,
    pub(super) draw_count_readback_mapped: *const u32,
    pub(super) ui_quads_mapped: *mut UiQuad,
    pub(super) point_lights_mapped: *mut PointLightGpu,
}

/// Single suballocated `DEVICE_LOCAL` BDA arena for GPU-generated indirect execution:
/// - `out_cmds`: per-frame DGC command stream written directly by `cull.comp.slang`
/// - `draw_count`: per-frame 16-byte-strided `u32` draw count (`sequence_count_address`)
/// - `preprocess`: driver DGC preprocess scratch buffer

pub(super) struct TextureEntry {
    pub(super) image: vk::Image,
    pub(super) format: vk::Format,
    pub(super) mip_levels: u32,
    pub(super) view_type: vk::ImageViewType,
    pub(super) layer_count: u32,
}

pub(super) struct DeviceTextureArena {
    pub(super) memory: vk::DeviceMemory,
    pub(super) entries: Vec<TextureEntry>,
    pub(super) env_cubemap_idx: u32,
    pub(super) brdf_lut_idx: u32,
    pub(super) ui_atlas_idx: u32,
}


pub(super) struct DescriptorHeaps {
    pub(super) resource_bind_range: vk::DeviceAddressRangeEXT,
    pub(super) resource_reserved_offset: vk::DeviceSize,
    pub(super) resource_reserved_size: vk::DeviceSize,

    pub(super) sampler_bind_range: vk::DeviceAddressRangeEXT,
    pub(super) sampler_reserved_offset: vk::DeviceSize,
    pub(super) sampler_reserved_size: vk::DeviceSize,

    pub(super) sampler_desc_idx: u32,
    pub(super) env_cubemap_idx: u32,
    pub(super) brdf_lut_idx: u32,
    pub(super) ui_atlas_idx: u32,
    pub(super) tlas_desc_idx: u32,
}


pub(super) fn create_texture_arena(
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

    // Dynamic UI Glyph Atlas (R8_UNORM, updated on-demand via hostImageCopy)
    let ui_atlas_idx = images.len() as u32;
    {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8_UNORM)
            .extent(vk::Extent3D {
                width: UI_ATLAS_SIZE,
                height: UI_ATLAS_SIZE,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { device.create_image(&info, None) }
            .map_err(|e| format!("create_image(ui_atlas) failed: {e:?}"))?;
        let reqs = unsafe { device.get_image_memory_requirements(img) };
        let offset = align_up(total_size, reqs.alignment.max(1));
        offsets.push(offset);
        total_size = offset + reqs.size;
        common_type_bits &= reqs.memory_type_bits;
        images.push(img);
        formats.push(vk::Format::R8_UNORM);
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
        ui_atlas_idx,
    })
}

pub(super) unsafe fn upload_ui_atlas(
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    arena: &DeviceTextureArena,
    pixels: &[u8],
) -> Result<(), String> {
    let img = arena.entries[arena.ui_atlas_idx as usize].image;
    let regions = [vk::MemoryToImageCopy::default()
        .host_pointer(pixels.as_ptr().cast())
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: UI_ATLAS_SIZE,
            height: UI_ATLAS_SIZE,
            depth: 1,
        })];
    let copy_info = vk::CopyMemoryToImageInfo::default()
        .dst_image(img)
        .dst_image_layout(vk::ImageLayout::GENERAL)
        .regions(&regions);
    unsafe { v14_fn.copy_memory_to_image(device, &copy_info) }
}

pub(super) unsafe fn destroy_texture_arena(device: &Device, arena: &DeviceTextureArena) {
    unsafe {
        for entry in arena.entries.iter().rev() {
            device.destroy_image(entry.image, None);
        }
        device.free_memory(arena.memory, None);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_host_bda_arena_and_heaps(
    instance: &Instance,
    desc_heap_instance: &ext::descriptor_heap::Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    descriptor_heap: &ext::descriptor_heap::Device,
    texture_arena: &DeviceTextureArena,
    tlas_bda: vk::DeviceAddress,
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
    let as_desc_size = get_desc_size(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).max(8);
    let samp_desc_size = get_desc_size(vk::DescriptorType::SAMPLER);

    let img_align = heap_props.image_descriptor_alignment.max(1);
    let buf_align = heap_props.buffer_descriptor_alignment.max(1);
    let res_heap_align = heap_props.resource_heap_alignment.max(1);
    let samp_heap_align = heap_props.sampler_heap_alignment.max(1);

    // Bindless ResourceHeapEXT: [tex 0 .. tex N-1 | TLAS | driver reserved]
    let img_stride = img_desc_size.max(img_align);
    let tex_count = texture_arena.entries.len() as u64;
    let tlas_offset = align_up(tex_count * img_stride, as_desc_size.max(buf_align));
    let tlas_desc_idx = (tlas_offset / as_desc_size) as u32;
    let resource_reserved_offset = align_up(tlas_offset + as_desc_size, res_heap_align);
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
    let ui_quads_bytes = (FRAMES_IN_FLIGHT * MAX_UI_QUADS * mem::size_of::<UiQuad>()) as vk::DeviceSize;
    let lights_bytes = (FRAMES_IN_FLIGHT * MAX_POINT_LIGHTS * mem::size_of::<PointLightGpu>()) as vk::DeviceSize;
    let clusters_bytes = (FRAMES_IN_FLIGHT * CLUSTER_COUNT * mem::size_of::<ClusterCell>()) as vk::DeviceSize;
    let cluster_indices_bytes = (FRAMES_IN_FLIGHT * MAX_CLUSTER_INDICES * mem::size_of::<u32>()) as vk::DeviceSize;
    let cluster_counter_bytes = (FRAMES_IN_FLIGHT * 16) as vk::DeviceSize;

    let bda_storage =
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let bda_storage_dst = bda_storage | vk::BufferUsageFlags::TRANSFER_DST;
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
        (ui_quads_bytes, bda_storage),                             // 11: per-frame UiQuad[]
        (lights_bytes, bda_storage),                               // 12: per-frame PointLightGpu[]
        (clusters_bytes, bda_storage),                             // 13: per-frame ClusterCell[]
        (cluster_indices_bytes, bda_storage),                      // 14: per-frame cluster light indices
        (cluster_counter_bytes, bda_storage_dst),                  // 15: per-frame cluster atomic counter
        (3 * 256 * 256 * 8, bda_storage),                          // 16: ocean FFT ping (3 * 256^2 * float2)
        (256 * 256 * 16, bda_storage),                             // 17: ocean FFT disp (256^2 * float4)
        (256 * 256 * 16, bda_storage),                             // 18: ocean FFT norm+foam (256^2 * float4)
    ];

    let mut buffers = [vk::Buffer::null(); 19];
    let mut mem_offsets = [0u64; 19];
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

    let mut bdas = [0u64; 19];
    for i in 0..buffers.len() {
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

    let (scene_globals_mapped, draw_count_readback_mapped, ui_quads_mapped, point_lights_mapped) = unsafe {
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
        let tlas_addr_range = vk::DeviceAddressRangeEXT::default()
            .address(tlas_bda)
            .size(0);
        let mut resources: Vec<vk::ResourceDescriptorInfoEXT<'_>> = img_descs
            .iter()
            .map(|id| {
                vk::ResourceDescriptorInfoEXT::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .data(vk::ResourceDescriptorDataEXT { p_image: id })
            })
            .collect();
        resources.push(
            vk::ResourceDescriptorInfoEXT::default()
                .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .data(vk::ResourceDescriptorDataEXT {
                    p_address_range: &tlas_addr_range,
                }),
        );
        let mut res_dst_ranges: Vec<vk::HostAddressRangeEXT<'_>> = (0..texture_arena.entries.len())
            .map(|i| vk::HostAddressRangeEXT {
                address: res_ptr.add((i as u64 * img_stride) as usize).cast(),
                size: img_desc_size as usize,
                ..Default::default()
            })
            .collect();
        res_dst_ranges.push(vk::HostAddressRangeEXT {
            address: res_ptr.add(tlas_offset as usize).cast(),
            size: as_desc_size as usize,
            ..Default::default()
        });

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
            .max_anisotropy(16.0)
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
            arena_ptr.add(mem_offsets[11] as usize).cast::<UiQuad>(),
            arena_ptr.add(mem_offsets[12] as usize).cast::<PointLightGpu>(),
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
        ui_quads: SubBuffer {
            buffer: buffers[11],
            device_address: bdas[11],
        },
        point_lights: SubBuffer {
            buffer: buffers[12],
            device_address: bdas[12],
        },
        clusters: SubBuffer {
            buffer: buffers[13],
            device_address: bdas[13],
        },
        cluster_indices: SubBuffer {
            buffer: buffers[14],
            device_address: bdas[14],
        },
        cluster_counter: SubBuffer {
            buffer: buffers[15],
            device_address: bdas[15],
        },
        ocean_ping: SubBuffer {
            buffer: buffers[16],
            device_address: bdas[16],
        },
        ocean_disp: SubBuffer {
            buffer: buffers[17],
            device_address: bdas[17],
        },
        ocean_norm: SubBuffer {
            buffer: buffers[18],
            device_address: bdas[18],
        },
        scene_globals_mapped,
        draw_count_readback_mapped,
        ui_quads_mapped,
        point_lights_mapped,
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
        ui_atlas_idx: texture_arena.ui_atlas_idx,
        tlas_desc_idx,
    };
    Ok((arena, heaps))
}

pub(super) unsafe fn destroy_host_bda_arena(
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    arena: &HostBdaArena,
) {
    unsafe {
        let _ = v14_fn.unmap_memory2(device, arena.memory);
        device.destroy_buffer(arena.ocean_norm.buffer, None);
        device.destroy_buffer(arena.ocean_disp.buffer, None);
        device.destroy_buffer(arena.ocean_ping.buffer, None);
        device.destroy_buffer(arena.cluster_counter.buffer, None);
        device.destroy_buffer(arena.cluster_indices.buffer, None);
        device.destroy_buffer(arena.clusters.buffer, None);
        device.destroy_buffer(arena.point_lights.buffer, None);
        device.destroy_buffer(arena.ui_quads.buffer, None);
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
