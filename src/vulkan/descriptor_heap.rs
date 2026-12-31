use jay_ash::{Device, Instance, ext, vk};

use super::device::{Vulkan14DeviceFn, find_memory_type};
use super::gpu_types::align_up;
use super::memory::{DescriptorHeaps, DeviceTextureArena};

const MAX_IMAGE_DESCRIPTORS: u64 = 512;
const TLAS_RING_SLOTS: u64 = 4;

/// Engine-lifetime persistent `VK_EXT_descriptor_heap` allocation.
///
/// Allocated ONCE at startup and bound with identical reserved ranges for the entire lifetime
/// of the application — permanently eliminating `VUID-vkCmdBindResourceHeapEXT-pBindInfo-11236`
/// and `VUID-vkCmdBindSamplerHeapEXT-pBindInfo-11228` during async scene & octree streaming!
pub(super) struct GlobalDescriptorHeaps {
    memory: vk::DeviceMemory,
    resource_buf: vk::Buffer,
    sampler_buf: vk::Buffer,
    res_mapped: *mut u8,
    img_desc_size: u64,
    img_stride: u64,
    as_desc_size: u64,
    tlas_base_offset: u64,
    tlas_ring_cursor: u64,
    resource_bind_range: vk::DeviceAddressRangeEXT,
    resource_reserved_offset: vk::DeviceSize,
    resource_reserved_size: vk::DeviceSize,
    sampler_bind_range: vk::DeviceAddressRangeEXT,
    sampler_reserved_offset: vk::DeviceSize,
    sampler_reserved_size: vk::DeviceSize,
    sampler_desc_idx: u32,
}

impl GlobalDescriptorHeaps {
    pub(super) fn new(
        instance: &Instance,
        desc_heap_instance: &ext::descriptor_heap::Instance,
        physical_device: vk::PhysicalDevice,
        device: &Device,
        v14_fn: &Vulkan14DeviceFn,
        descriptor_heap: &ext::descriptor_heap::Device,
    ) -> Result<Self, String> {
        let mut heap_props = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut heap_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        let get_desc_size = |ty: vk::DescriptorType| -> u64 {
            unsafe {
                (desc_heap_instance.fp().get_physical_device_descriptor_size_ext)(
                    physical_device,
                    ty,
                )
            }
        };
        let img_desc_size = get_desc_size(vk::DescriptorType::SAMPLED_IMAGE);
        let as_desc_size = get_desc_size(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).max(8);
        let samp_desc_size = get_desc_size(vk::DescriptorType::SAMPLER);
        let img_align = heap_props.image_descriptor_alignment.max(1);
        let buf_align = heap_props.buffer_descriptor_alignment.max(1);
        let res_heap_align = heap_props.resource_heap_alignment.max(1);
        let samp_heap_align = heap_props.sampler_heap_alignment.max(1);

        let img_stride = img_desc_size.max(img_align);
        let tlas_base_offset = align_up(MAX_IMAGE_DESCRIPTORS * img_stride, as_desc_size.max(buf_align));
        let resource_reserved_offset = align_up(
            tlas_base_offset + TLAS_RING_SLOTS * as_desc_size,
            res_heap_align,
        );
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

        let bda_heap = vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let resource_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(resource_heap_size + res_heap_align)
                    .usage(bda_heap)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create_buffer(global_resource_heap) failed: {e:?}"))?;
        let sampler_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(sampler_heap_size + samp_heap_align)
                    .usage(bda_heap)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create_buffer(global_sampler_heap) failed: {e:?}"))?;

        let req_r = unsafe { device.get_buffer_memory_requirements(resource_buf) };
        let req_s = unsafe { device.get_buffer_memory_requirements(sampler_buf) };
        let off_r = 0u64;
        let off_s = align_up(req_r.size, req_s.alignment.max(16));
        let total_size = off_s + req_s.size;
        let type_bits = req_r.memory_type_bits & req_s.memory_type_bits;

        let mem_type = find_memory_type(
            instance,
            physical_device,
            type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .or_else(|_| {
            find_memory_type(
                instance,
                physical_device,
                type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        })?;

        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(total_size)
                    .memory_type_index(mem_type)
                    .push_next(&mut alloc_flags),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(global_descriptor_heaps) failed: {e:?}"))?;

        unsafe {
            device
                .bind_buffer_memory(resource_buf, memory, off_r)
                .map_err(|e| format!("bind_buffer_memory(global_resource_heap) failed: {e:?}"))?;
            device
                .bind_buffer_memory(sampler_buf, memory, off_s)
                .map_err(|e| format!("bind_buffer_memory(global_sampler_heap) failed: {e:?}"))?;
        }

        let bda_r = unsafe {
            device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(resource_buf),
            )
        };
        let bda_s = unsafe {
            device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(sampler_buf),
            )
        };

        let res_pad = align_up(bda_r, res_heap_align) - bda_r;
        let samp_pad = align_up(bda_s, samp_heap_align) - bda_s;
        let resource_bind_range = vk::DeviceAddressRangeEXT {
            address: bda_r + res_pad,
            size: resource_heap_size,
        };
        let sampler_bind_range = vk::DeviceAddressRangeEXT {
            address: bda_s + samp_pad,
            size: sampler_heap_size,
        };

        let base_ptr = unsafe { v14_fn.map_memory2(device, memory, 0, total_size)? as *mut u8 };
        let res_mapped = unsafe { base_ptr.add((off_r + res_pad) as usize) };
        let samp_mapped = unsafe { base_ptr.add((off_s + samp_pad) as usize) };

        // Write the single global 16x anisotropic linear sampler once for the entire app lifetime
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
        let samp_dst = [vk::HostAddressRangeEXT {
            address: unsafe { samp_mapped.add(sampler_desc_offset as usize).cast() },
            size: samp_desc_size as usize,
            ..Default::default()
        }];
        let s_res = unsafe {
            (descriptor_heap.fp().write_sampler_descriptors_ext)(
                device.handle(),
                sampler_info.len() as u32,
                sampler_info.as_ptr(),
                samp_dst.as_ptr(),
            )
        };
        if s_res != vk::Result::SUCCESS {
            return Err(format!("vkWriteSamplerDescriptorsEXT(global) failed: {s_res:?}"));
        }

        Ok(Self {
            memory,
            resource_buf,
            sampler_buf,
            res_mapped,
            img_desc_size,
            img_stride,
            as_desc_size,
            tlas_base_offset,
            tlas_ring_cursor: 0,
            resource_bind_range,
            resource_reserved_offset,
            resource_reserved_size,
            sampler_bind_range,
            sampler_reserved_offset,
            sampler_reserved_size,
            sampler_desc_idx,
        })
    }

    /// Writes scene textures (when `write_images == true`) and the next ring-buffered TLAS descriptor
    /// into the persistent global heap without ever moving the heap's reserved range!
    pub(super) fn update_scene(
        &mut self,
        device: &Device,
        descriptor_heap: &ext::descriptor_heap::Device,
        texture_arena: &DeviceTextureArena,
        tlas_bda: vk::DeviceAddress,
        write_images: bool,
    ) -> Result<DescriptorHeaps, String> {
        if texture_arena.entries.len() as u64 > MAX_IMAGE_DESCRIPTORS {
            return Err(format!(
                "Scene has {} textures, exceeding GlobalDescriptorHeaps capacity ({MAX_IMAGE_DESCRIPTORS})",
                texture_arena.entries.len()
            ));
        }

        let tlas_slot = self.tlas_ring_cursor % TLAS_RING_SLOTS;
        self.tlas_ring_cursor = self.tlas_ring_cursor.wrapping_add(1);
        let tlas_offset = self.tlas_base_offset + tlas_slot * self.as_desc_size;
        let tlas_desc_idx = (tlas_offset / self.as_desc_size) as u32;

        let view_infos: Vec<vk::ImageViewCreateInfo<'_>> = if write_images {
            texture_arena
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
                .collect()
        } else {
            Vec::new()
        };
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

        let mut dst_ranges: Vec<vk::HostAddressRangeEXT<'_>> = (0..img_descs.len())
            .map(|i| vk::HostAddressRangeEXT {
                address: unsafe { self.res_mapped.add((i as u64 * self.img_stride) as usize).cast() },
                size: self.img_desc_size as usize,
                ..Default::default()
            })
            .collect();
        dst_ranges.push(vk::HostAddressRangeEXT {
            address: unsafe { self.res_mapped.add(tlas_offset as usize).cast() },
            size: self.as_desc_size as usize,
            ..Default::default()
        });

        let r_res = unsafe {
            (descriptor_heap.fp().write_resource_descriptors_ext)(
                device.handle(),
                resources.len() as u32,
                resources.as_ptr(),
                dst_ranges.as_ptr(),
            )
        };
        if r_res != vk::Result::SUCCESS {
            return Err(format!("vkWriteResourceDescriptorsEXT(global) failed: {r_res:?}"));
        }

        Ok(DescriptorHeaps {
            resource_bind_range: self.resource_bind_range,
            resource_reserved_offset: self.resource_reserved_offset,
            resource_reserved_size: self.resource_reserved_size,
            sampler_bind_range: self.sampler_bind_range,
            sampler_reserved_offset: self.sampler_reserved_offset,
            sampler_reserved_size: self.sampler_reserved_size,
            sampler_desc_idx: self.sampler_desc_idx,
            env_cubemap_idx: texture_arena.env_cubemap_idx,
            brdf_lut_idx: texture_arena.brdf_lut_idx,
            ui_atlas_idx: texture_arena.ui_atlas_idx,
            tlas_desc_idx,
        })
    }

    pub(super) unsafe fn destroy(&self, device: &Device, v14_fn: &Vulkan14DeviceFn) {
        unsafe {
            let _ = v14_fn.unmap_memory2(device, self.memory);
            device.destroy_buffer(self.sampler_buf, None);
            device.destroy_buffer(self.resource_buf, None);
            device.free_memory(self.memory, None);
        }
    }
}
