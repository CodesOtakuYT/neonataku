use jay_ash::{Device, Instance, ext, khr, vk};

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
    pub(super) present_timing_active: bool,
    pub(super) present_timing_stages: vk::PresentStageFlagsEXT,
    pub(super) present_timing_domain: vk::TimeDomainKHR,
    pub(super) present_timing_domain_id: u64,
    pub(super) display_refresh_hz: Option<f64>,
    pub(super) last_scanout_ts: Option<u64>,
    pub(super) images: Vec<vk::Image>,
    pub(super) views: Vec<Option<vk::ImageView>>,
    pub(super) present_semaphores: Vec<vk::Semaphore>,
    pub(super) present_fences: Vec<vk::Fence>,
    pub(super) present_fences_in_use: Vec<bool>,
}

impl SwapchainState {
    pub(super) fn ensure_view(&mut self, device: &Device, index: usize) -> Result<vk::ImageView, String> {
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
                .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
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

pub(super) unsafe fn destroy_depth_target(device: &Device, depth: &DepthTarget) {
    unsafe {
        device.destroy_image_view(depth.view, None);
        device.destroy_image(depth.image, None);
        device.free_memory(depth.memory, None);
    }
}


pub(super) fn create_swapchain(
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
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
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

pub(super) fn ticks_to_ms(delta: u64, domain: vk::TimeDomainKHR, qpc_freq: f64) -> f64 {
    if domain == vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER {
        (delta as f64 / qpc_freq) * 1_000.0
    } else {
        delta as f64 / 1_000_000.0
    }
}

pub(super) fn poll_past_present_timings(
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
