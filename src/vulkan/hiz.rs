use vk14::ash::{Device, Instance, vk};

use super::device::find_memory_type;

/// Reverse-Z Hi-Z Occlusion Pyramid (`R32_SFLOAT`, full mip chain from `extent/2` down to `1x1`).
/// Built every frame after the opaque DGC pass so the next frame's `cull.comp.slang` can
/// conservatively reject occluded mountains, trees, and back-side geometry on the GPU.
#[allow(dead_code)]
pub(super) struct HiZPyramid {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) full_view: vk::ImageView,
    pub(super) mip_views: Vec<vk::ImageView>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mip_levels: u32,
    pub(super) post_image: vk::Image,
    pub(super) post_memory: vk::DeviceMemory,
}

#[allow(dead_code)]
impl HiZPyramid {
    pub(super) fn create(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        device: &Device,
        extent: vk::Extent2D,
    ) -> Result<Self, String> {
        let width = (extent.width / 2).max(1);
        let height = (extent.height / 2).max(1);
        let max_dim = width.max(height);
        let mip_levels = (32 - max_dim.leading_zeros()).max(1);

        let image_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { device.create_image(&image_ci, None) }
            .map_err(|e| format!("create_image(HiZPyramid) failed: {e:?}"))?;

        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(HiZPyramid) failed: {e:?}"))?;

        unsafe { device.bind_image_memory(image, memory, 0) }
            .map_err(|e| format!("bind_image_memory(HiZPyramid) failed: {e:?}"))?;

        let full_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .base_mip_level(0)
                            .level_count(mip_levels)
                            .base_array_layer(0)
                            .layer_count(1),
                    ),
                None,
            )
        }
        .map_err(|e| format!("create_image_view(HiZ full) failed: {e:?}"))?;

        let mut mip_views = Vec::with_capacity(mip_levels as usize);
        for mip in 0..mip_levels {
            let v = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R32_SFLOAT)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .base_mip_level(mip)
                                .level_count(1)
                                .base_array_layer(0)
                                .layer_count(1),
                        ),
                    None,
                )
            }
            .map_err(|e| format!("create_image_view(HiZ mip {mip}) failed: {e:?}"))?;
            mip_views.push(v);
        }

        // Full-res post-processing copy image (for radial corner speed-blur pass)
        let post_image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::B8G8R8A8_SRGB)
                    .extent(vk::Extent3D {
                        width: extent.width.max(1),
                        height: extent.height.max(1),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .map_err(|e| format!("create_image(post_copy) failed: {e:?}"))?;
        let post_req = unsafe { device.get_image_memory_requirements(post_image) };
        let post_mem_type = find_memory_type(
            instance,
            physical_device,
            post_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let post_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(post_req.size)
                    .memory_type_index(post_mem_type),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(post_copy) failed: {e:?}"))?;
        unsafe { device.bind_image_memory(post_image, post_memory, 0) }
            .map_err(|e| format!("bind_image_memory(post_copy) failed: {e:?}"))?;

        tracing::info!(width, height, mip_levels, "Created Reverse-Z Hi-Z Occlusion Pyramid + Post Target");

        Ok(Self {
            image,
            memory,
            full_view,
            mip_views,
            width,
            height,
            mip_levels,
            post_image,
            post_memory,
        })
    }

    pub(super) unsafe fn destroy(&self, device: &Device) {
        unsafe {
            for &v in &self.mip_views {
                device.destroy_image_view(v, None);
            }
            device.destroy_image_view(self.full_view, None);
            device.destroy_image(self.post_image, None);
            device.free_memory(self.post_memory, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}
