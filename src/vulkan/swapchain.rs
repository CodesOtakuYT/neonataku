use vk14::ash::{Device, Instance, khr, vk};

use super::DEPTH_FORMAT;
use super::device::find_memory_type;
use crate::observability::{FrameTelemetry, PresentScanoutSample};

pub(super) struct DepthTarget {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
}

pub(super) struct SwapchainState {
    pub(super) handle: vk::SwapchainKHR,
    pub(super) format: vk::SurfaceFormatKHR,
    pub(super) extent: vk::Extent2D,
    pub(super) present_mode: vk::PresentModeKHR,
    pub(super) compatible_modes: Vec<vk::PresentModeKHR>,
    pub(super) present_id2_active: bool,
    pub(super) present_wait2_active: bool,
    pub(super) swapchain_maintenance1_active: bool,
    pub(super) present_timing_active: bool,
    pub(super) display_refresh_hz: Option<f64>,
    pub(super) images: Vec<vk::Image>,
    pub(super) views: Vec<Option<vk::ImageView>>,
    pub(super) present_semaphores: Vec<vk::Semaphore>,
    pub(super) present_fences: Vec<vk::Fence>,
    pub(super) present_fences_in_use: Vec<bool>,
}

impl SwapchainState {
    pub(super) fn ensure_view(
        &mut self,
        device: &Device,
        index: usize,
    ) -> Result<vk::ImageView, String> {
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

pub(super) fn create_depth_target(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
    extent: vk::Extent2D,
    _memory_priority_enabled: bool,
) -> Result<DepthTarget, String> {
    let image_info = vk::ImageCreateInfo::default()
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
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let image = unsafe { device.create_image(&image_info, None) }
        .map_err(|e| format!("create_image(depth) failed: {e:?}"))?;
    let mem_req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        mem_req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(mem_req.size)
        .memory_type_index(mem_type)
        .push_next(&mut dedicated);
    if _memory_priority_enabled {
        alloc_info = alloc_info.push_next(&mut priority_info);
    }
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(depth) failed: {e:?}"))?;
    unsafe { device.bind_image_memory(image, memory, 0) }
        .map_err(|e| format!("bind_image_memory(depth) failed: {e:?}"))?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(DEPTH_FORMAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(|e| format!("create_image_view(depth) failed: {e:?}"))?;

    Ok(DepthTarget {
        image,
        memory,
        view,
    })
}

pub(super) fn destroy_depth_target(device: &Device, depth: &DepthTarget) {
    unsafe {
        device.destroy_image_view(depth.view, None);
        device.destroy_image(depth.image, None);
        device.free_memory(depth.memory, None);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_swapchain(
    device: &Device,
    surface_loader: &khr::surface::Instance,
    _surface_caps2_loader: &khr::get_surface_capabilities2::Instance,
    swapchain_loader: &khr::swapchain::Device,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    desired_extent: vk::Extent2D,
    desired_present_mode: vk::PresentModeKHR,
    fifo_latest_ready_supported: bool,
    present_id2_enabled: bool,
    present_wait2_enabled: bool,
    swapchain_maintenance1_enabled: bool,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainState, String> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_capabilities failed: {e:?}"))?;
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
            .map_err(|e| format!("get_physical_device_surface_formats failed: {e:?}"))?;
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_present_modes failed: {e:?}"))?;

    let fallback_fmt = *formats
        .first()
        .ok_or_else(|| "Surface reported zero formats".to_string())?;
    let format = formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_SRGB
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .unwrap_or(fallback_fmt);

    let present_mode = if present_modes.contains(&desired_present_mode) {
        desired_present_mode
    } else if fifo_latest_ready_supported
        && present_modes.contains(&vk14::ext::PRESENT_MODE_FIFO_LATEST_READY)
    {
        vk14::ext::PRESENT_MODE_FIFO_LATEST_READY
    } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    };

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

    let mut image_count = caps.min_image_count.max(3);
    if caps.max_image_count > 0 {
        image_count = image_count.min(caps.max_image_count);
    }

    let mut flags = vk::SwapchainCreateFlagsKHR::empty();
    if present_id2_enabled {
        flags |= vk14::ext::SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
    }
    if present_wait2_enabled {
        flags |= vk14::ext::SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
    }

    let ci = vk::SwapchainCreateInfoKHR::default()
        .flags(flags)
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let handle = unsafe { swapchain_loader.create_swapchain(&ci, None) }
        .map_err(|e| format!("create_swapchain failed: {e:?}"))?;
    let images = unsafe { swapchain_loader.get_swapchain_images(handle) }
        .map_err(|e| format!("get_swapchain_images failed: {e:?}"))?;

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

    Ok(SwapchainState {
        handle,
        format,
        extent,
        present_mode,
        compatible_modes: vec![present_mode],
        present_id2_active: present_id2_enabled,
        present_wait2_active: present_wait2_enabled,
        swapchain_maintenance1_active: swapchain_maintenance1_enabled,
        present_timing_active: false,
        display_refresh_hz: None,
        views: vec![None; images.len()],
        present_fences_in_use: vec![false; images.len()],
        images,
        present_semaphores,
        present_fences,
    })
}

pub(super) fn poll_past_present_timings(
    _swapchain: &mut SwapchainState,
    _telemetry: &mut FrameTelemetry,
) -> Option<PresentScanoutSample> {
    None
}
