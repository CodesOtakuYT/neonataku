use std::ffi::{CStr, CString, c_void};
use std::mem;
use std::ptr;

use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

pub(super) struct Vulkan14DeviceFn {
    pub(super) transition_image_layout: vk::PFN_vkTransitionImageLayout,
    pub(super) copy_memory_to_image: vk::PFN_vkCopyMemoryToImage,
    pub(super) copy_image_to_memory: vk::PFN_vkCopyImageToMemory,
    pub(super) map_memory2: vk::PFN_vkMapMemory2,
    pub(super) unmap_memory2: vk::PFN_vkUnmapMemory2,
}

impl Vulkan14DeviceFn {
    pub(super) unsafe fn load(instance: &Instance, device: &Device) -> Result<Self, String> {
        let load_fn = |name: &CStr| -> Result<*const c_void, String> {
            let ptr = unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
            let raw = unsafe { mem::transmute::<vk::PFN_vkVoidFunction, *const c_void>(ptr) };
            if raw.is_null() {
                Err(format!(
                    "Failed to load Vulkan 1.4 core function {}",
                    name.to_string_lossy()
                ))
            } else {
                Ok(raw)
            }
        };

        Ok(Self {
            transition_image_layout: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkTransitionImageLayout>(load_fn(
                    c"vkTransitionImageLayout",
                )?)
            },
            copy_memory_to_image: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkCopyMemoryToImage>(load_fn(
                    c"vkCopyMemoryToImage",
                )?)
            },
            copy_image_to_memory: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkCopyImageToMemory>(load_fn(
                    c"vkCopyImageToMemory",
                )?)
            },
            map_memory2: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkMapMemory2>(load_fn(c"vkMapMemory2")?)
            },
            unmap_memory2: unsafe {
                mem::transmute::<*const c_void, vk::PFN_vkUnmapMemory2>(load_fn(
                    c"vkUnmapMemory2",
                )?)
            },
        })
    }

    pub(super) unsafe fn transition_image_layout(
        &self,
        device: &Device,
        transitions: &[vk::HostImageLayoutTransitionInfo<'_>],
    ) -> Result<(), String> {
        let res = unsafe {
            (self.transition_image_layout)(
                device.handle(),
                transitions.len() as u32,
                transitions.as_ptr(),
            )
        };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkTransitionImageLayout failed: {res:?}"))
        }
    }

    pub(super) unsafe fn copy_memory_to_image(
        &self,
        device: &Device,
        info: &vk::CopyMemoryToImageInfo<'_>,
    ) -> Result<(), String> {
        let res = unsafe { (self.copy_memory_to_image)(device.handle(), info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkCopyMemoryToImage failed: {res:?}"))
        }
    }

    pub(super) unsafe fn copy_image_to_memory(
        &self,
        device: &Device,
        info: &vk::CopyImageToMemoryInfo<'_>,
    ) -> Result<(), String> {
        let res = unsafe { (self.copy_image_to_memory)(device.handle(), info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkCopyImageToMemory failed: {res:?}"))
        }
    }

    pub(super) unsafe fn map_memory2(
        &self,
        device: &Device,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) -> Result<*mut c_void, String> {
        let map_info = vk::MemoryMapInfo::default()
            .memory(memory)
            .offset(offset)
            .size(size);
        let mut data: *mut c_void = ptr::null_mut();
        let res = unsafe { (self.map_memory2)(device.handle(), &map_info, &mut data) };
        if res == vk::Result::SUCCESS {
            Ok(data)
        } else {
            Err(format!("vkMapMemory2 failed: {res:?}"))
        }
    }

    pub(super) unsafe fn unmap_memory2(
        &self,
        device: &Device,
        memory: vk::DeviceMemory,
    ) -> Result<(), String> {
        let unmap_info = vk::MemoryUnmapInfo::default().memory(memory);
        let res = unsafe { (self.unmap_memory2)(device.handle(), &unmap_info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkUnmapMemory2 failed: {res:?}"))
        }
    }
}


pub(super) fn create_instance(
    entry: &Entry,
    with_surface: bool,
) -> Result<
    (
        Instance,
        bool,
        Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    ),
    String,
> {
    let available_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("enumerate_instance_extension_properties failed: {e:?}"))?;

    let has_ext = |target: &CStr| {
        available_exts.iter().any(|ext| {
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == target
        })
    };

    let mut extensions: Vec<*const i8> = Vec::new();
    if with_surface {
        for required in [
            khr::surface::NAME,
            khr::win32_surface::NAME,
            khr::get_surface_capabilities2::NAME,
            khr::surface_maintenance1::NAME,
        ] {
            if !has_ext(required) {
                return Err(format!(
                    "Missing required instance extension: {}",
                    required.to_string_lossy()
                ));
            }
            extensions.push(required.as_ptr());
        }
    }

    let enable_debug_utils = has_ext(ext::debug_utils::NAME);
    if enable_debug_utils {
        extensions.push(ext::debug_utils::NAME.as_ptr());
    }

    let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(|e| format!("enumerate_instance_layer_properties failed: {e:?}"))?;
    let mut layers: Vec<*const i8> = Vec::new();
    if cfg!(debug_assertions) {
        let validation = c"VK_LAYER_KHRONOS_validation";
        if available_layers.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation
        }) {
            layers.push(validation.as_ptr());
        }
    }

    let app_name = CString::new("Neonataku Vulkan 1.4 GPU-Driven Engine").unwrap();
    let engine_name = CString::new("Neonataku").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 6, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 0, 6, 0))
        .api_version(vk::API_VERSION_1_4);

    let mut create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);

    let validation_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut validation_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&validation_enables);
    if !layers.is_empty() && has_ext(ext::validation_features::NAME) {
        extensions.push(ext::validation_features::NAME.as_ptr());
        create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .push_next(&mut validation_features);
    }

    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("create_instance failed: {e:?}"))?;

    let debug_utils_messenger = if enable_debug_utils && !layers.is_empty() {
        let loader = ext::debug_utils::Instance::new(entry, &instance);
        let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(vulkan_debug_callback));
        let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
            .map_err(|e| format!("create_debug_utils_messenger failed: {e:?}"))?;
        Some((loader, messenger))
    } else {
        None
    };

    Ok((instance, enable_debug_utils, debug_utils_messenger))
}

unsafe extern "system" fn vulkan_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            tracing::error!(?ty, "{msg}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            tracing::warn!(?ty, "{msg}");
        } else {
            tracing::info!(?ty, "{msg}");
        }
    }
    vk::FALSE
}

pub(super) fn create_surface(
    entry: &Entry,
    instance: &Instance,
    window: &Window,
) -> Result<vk::SurfaceKHR, String> {
    let raw_handle = window
        .window_handle()
        .map_err(|e| format!("window_handle failed: {e}"))?
        .as_raw();

    match raw_handle {
        RawWindowHandle::Win32(win32) => {
            let win32_surface = khr::win32_surface::Instance::new(entry, instance);
            let hinstance = win32
                .hinstance
                .map(|h| h.get() as vk::HINSTANCE)
                .unwrap_or(0isize as vk::HINSTANCE);
            let create_info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(hinstance)
                .hwnd(win32.hwnd.get() as vk::HWND);
            unsafe { win32_surface.create_win32_surface(&create_info, None) }
                .map_err(|e| format!("create_win32_surface failed: {e:?}"))
        }
        other => Err(format!("Unsupported platform window handle: {other:?}")),
    }
}

pub(super) struct SelectedGpu {
    pub(super) physical_device: vk::PhysicalDevice,
    pub(super) queue_family_index: u32,
    pub(super) name: String,
    pub(super) fifo_latest_ready: bool,
    pub(super) zero_init_memory: bool,
    pub(super) calibrated_timestamps: bool,
    pub(super) memory_budget: bool,
    pub(super) device_fault_khr: bool,
    pub(super) present_id2: bool,
    pub(super) present_wait2: bool,
    pub(super) present_timing: bool,
    pub(super) memory_priority: bool,
    pub(super) pageable_device_local_memory: bool,
    pub(super) dynamic_rendering_unused_attachments: bool,
    pub(super) internally_synchronized_queues: bool,
    pub(super) shader_maximal_reconvergence: bool,
    pub(super) shader_fma: bool,
    pub(super) maintenance7: bool,
    pub(super) maintenance8: bool,
    pub(super) maintenance9: bool,
    pub(super) maintenance10: bool,
    pub(super) maintenance11: bool,
}

pub(super) fn pick_physical_device(
    instance: &Instance,
    surface_check: Option<(&khr::surface::Instance, vk::SurfaceKHR)>,
) -> Result<SelectedGpu, String> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?;

    let mut required_exts: Vec<&CStr> = vec![
        khr::unified_image_layouts::NAME,
        khr::shader_untyped_pointers::NAME,
        khr::device_address_commands::NAME,
        ext::shader_object::NAME,
        ext::descriptor_heap::NAME,
        ext::mesh_shader::NAME,
        ext::device_generated_commands::NAME,
    ];
    if surface_check.is_some() {
        required_exts.push(khr::swapchain::NAME);
        required_exts.push(khr::swapchain_maintenance1::NAME);
    }

    let mut best: Option<(u32, SelectedGpu)> = None;

    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_4 {
            continue;
        }

        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(|e| format!("enumerate_device_extension_properties failed: {e:?}"))?;
        let has_ext = |target: &CStr| {
            exts.iter().any(|ext| {
                let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                name == target
            })
        };
        if !required_exts.iter().all(|&req| has_ext(req)) {
            continue;
        }

        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some(q_idx) = queue_families.iter().enumerate().find_map(|(i, qf)| {
            let needed = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
            if !qf.queue_flags.contains(needed) || qf.timestamp_valid_bits == 0 {
                return None;
            }
            if let Some((loader, surface)) = surface_check {
                let supported = unsafe {
                    loader
                        .get_physical_device_surface_support(pd, i as u32, surface)
                        .unwrap_or(false)
                };
                if !supported {
                    return None;
                }
            }
            Some(i as u32)
        }) else {
            continue;
        };

        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            _ => 1,
        };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let present_id2 = has_ext(khr::present_id2::NAME);
        let present_wait2 = present_id2 && has_ext(khr::present_wait2::NAME);
        let memory_priority = has_ext(ext::memory_priority::NAME);
        let pageable_device_local_memory =
            memory_priority && has_ext(ext::pageable_device_local_memory::NAME);

        if best.as_ref().is_none_or(|(b_score, _)| score > *b_score) {
            best = Some((
                score,
                SelectedGpu {
                    physical_device: pd,
                    queue_family_index: q_idx,
                    name,
                    fifo_latest_ready: has_ext(khr::present_mode_fifo_latest_ready::NAME),
                    zero_init_memory: has_ext(ext::zero_initialize_device_memory::NAME),
                    calibrated_timestamps: has_ext(khr::calibrated_timestamps::NAME),
                    memory_budget: has_ext(ext::memory_budget::NAME),
                    device_fault_khr: has_ext(khr::device_fault::NAME),
                    present_id2,
                    present_wait2,
                    present_timing: has_ext(ext::present_timing::NAME),
                    memory_priority,
                    pageable_device_local_memory,
                    dynamic_rendering_unused_attachments: has_ext(
                        ext::dynamic_rendering_unused_attachments::NAME,
                    ),
                    internally_synchronized_queues: has_ext(
                        khr::internally_synchronized_queues::NAME,
                    ),
                    shader_maximal_reconvergence: has_ext(
                        khr::shader_maximal_reconvergence::NAME,
                    ),
                    shader_fma: has_ext(khr::shader_fma::NAME),
                    maintenance7: has_ext(khr::maintenance7::NAME),
                    maintenance8: has_ext(khr::maintenance8::NAME),
                    maintenance9: has_ext(khr::maintenance9::NAME),
                    maintenance10: has_ext(khr::maintenance10::NAME),
                    maintenance11: has_ext(khr::maintenance11::NAME),
                },
            ));
        }
    }

    best.map(|(_, gpu)| gpu).ok_or_else(|| {
        "No Vulkan 1.4 GPU supporting VK_EXT_descriptor_heap, VK_KHR_shader_untyped_pointers, VK_EXT_mesh_shader, VK_EXT_device_generated_commands, and VK_EXT_shader_object was found".to_string()
    })
}

pub(super) fn create_logical_device(
    instance: &Instance,
    gpu: &SelectedGpu,
    with_swapchain: bool,
) -> Result<
    (
        Device,
        Vulkan14DeviceFn,
        ext::shader_object::Device,
        ext::descriptor_heap::Device,
        ext::device_generated_commands::Device,
    ),
    String,
> {
    let priorities = [1.0f32];
    let queue_flags = if gpu.internally_synchronized_queues {
        vk::DeviceQueueCreateFlags::INTERNALLY_SYNCHRONIZED_KHR
    } else {
        vk::DeviceQueueCreateFlags::empty()
    };
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .flags(queue_flags)
        .queue_family_index(gpu.queue_family_index)
        .queue_priorities(&priorities)];

    let mut device_extensions: Vec<*const i8> = vec![
        khr::unified_image_layouts::NAME.as_ptr(),
        khr::shader_untyped_pointers::NAME.as_ptr(),
        khr::device_address_commands::NAME.as_ptr(),
        ext::shader_object::NAME.as_ptr(),
        ext::descriptor_heap::NAME.as_ptr(),
        ext::mesh_shader::NAME.as_ptr(),
        ext::device_generated_commands::NAME.as_ptr(),
        khr::deferred_host_operations::NAME.as_ptr(),
        khr::acceleration_structure::NAME.as_ptr(),
        khr::ray_query::NAME.as_ptr(),
    ];
    if gpu.zero_init_memory {
        device_extensions.push(ext::zero_initialize_device_memory::NAME.as_ptr());
    }
    if gpu.calibrated_timestamps {
        device_extensions.push(khr::calibrated_timestamps::NAME.as_ptr());
    }
    if gpu.memory_budget {
        device_extensions.push(ext::memory_budget::NAME.as_ptr());
    }
    if gpu.device_fault_khr {
        device_extensions.push(khr::device_fault::NAME.as_ptr());
    }
    if gpu.memory_priority {
        device_extensions.push(ext::memory_priority::NAME.as_ptr());
    }
    if gpu.pageable_device_local_memory {
        device_extensions.push(ext::pageable_device_local_memory::NAME.as_ptr());
    }
    if gpu.dynamic_rendering_unused_attachments {
        device_extensions.push(ext::dynamic_rendering_unused_attachments::NAME.as_ptr());
    }
    if gpu.internally_synchronized_queues {
        device_extensions.push(khr::internally_synchronized_queues::NAME.as_ptr());
    }
    if gpu.shader_maximal_reconvergence {
        device_extensions.push(khr::shader_maximal_reconvergence::NAME.as_ptr());
    }
    if gpu.shader_fma {
        device_extensions.push(khr::shader_fma::NAME.as_ptr());
    }
    if gpu.maintenance7 {
        device_extensions.push(khr::maintenance7::NAME.as_ptr());
    }
    if gpu.maintenance8 {
        device_extensions.push(khr::maintenance8::NAME.as_ptr());
    }
    if gpu.maintenance9 {
        device_extensions.push(khr::maintenance9::NAME.as_ptr());
    }
    if gpu.maintenance10 {
        device_extensions.push(khr::maintenance10::NAME.as_ptr());
    }
    if gpu.maintenance11 {
        device_extensions.push(khr::maintenance11::NAME.as_ptr());
    }
    if with_swapchain {
        device_extensions.push(khr::swapchain::NAME.as_ptr());
        device_extensions.push(khr::swapchain_maintenance1::NAME.as_ptr());
        if gpu.fifo_latest_ready {
            device_extensions.push(khr::present_mode_fifo_latest_ready::NAME.as_ptr());
        }
        if gpu.present_id2 {
            device_extensions.push(khr::present_id2::NAME.as_ptr());
        }
        if gpu.present_wait2 {
            device_extensions.push(khr::present_wait2::NAME.as_ptr());
        }
        if gpu.present_timing {
            device_extensions.push(ext::present_timing::NAME.as_ptr());
        }
    }

    let core_features = vk::PhysicalDeviceFeatures::default()
        .sampler_anisotropy(true)
        .shader_int64(true);

    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .scalar_block_layout(true)
        .buffer_device_address(true)
        .host_query_reset(true)
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true);

    let mut features11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);

    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .synchronization2(true)
        .dynamic_rendering(true)
        .maintenance4(true)
        .shader_demote_to_helper_invocation(true);

    let mut features14 = vk::PhysicalDeviceVulkan14Features::default()
        .host_image_copy(true)
        .index_type_uint8(true)
        .maintenance5(true)
        .maintenance6(true)
        .dynamic_rendering_local_read(true);

    let mut unified_layouts =
        vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR::default().unified_image_layouts(true);

    let mut untyped_pointers_features =
        vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR::default().shader_untyped_pointers(true);

    let mut device_address_commands_features =
        vk::PhysicalDeviceDeviceAddressCommandsFeaturesKHR::default().device_address_commands(true);

    let mut shader_object_features =
        vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);

    let mut descriptor_heap_features =
        vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default().descriptor_heap(true);

    let mut mesh_shader_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(true)
        .mesh_shader(true);

    let mut dgc_features = vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::default()
        .device_generated_commands(true)
        .dynamic_generated_pipeline_layout(true);

    let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
        .acceleration_structure(true);

    let mut rq_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);

    let mut zero_init_features =
        vk::PhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT::default()
            .zero_initialize_device_memory(true);

    let mut device_fault_features =
        vk::PhysicalDeviceFaultFeaturesKHR::default().device_fault(true);

    let mut memory_priority_features =
        vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);

    let mut pageable_mem_features =
        vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default()
            .pageable_device_local_memory(true);

    let mut unused_attachments_features =
        vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
            .dynamic_rendering_unused_attachments(true);

    let mut sync_queues_features =
        vk::PhysicalDeviceInternallySynchronizedQueuesFeaturesKHR::default()
            .internally_synchronized_queues(true);

    let mut max_reconvergence_features =
        vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);

    let mut shader_fma_features =
        vk::PhysicalDeviceShaderFmaFeaturesKHR::default().shader_fma_float32(true);

    let mut maint7_features =
        vk::PhysicalDeviceMaintenance7FeaturesKHR::default().maintenance7(true);
    let mut maint8_features =
        vk::PhysicalDeviceMaintenance8FeaturesKHR::default().maintenance8(true);
    let mut maint9_features =
        vk::PhysicalDeviceMaintenance9FeaturesKHR::default().maintenance9(true);
    let mut maint10_features =
        vk::PhysicalDeviceMaintenance10FeaturesKHR::default().maintenance10(true);
    let mut maint11_features =
        vk::PhysicalDeviceMaintenance11FeaturesKHR::default().maintenance11(true);

    let mut swapchain_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR::default()
        .swapchain_maintenance1(true);

    let mut fifo_latest_ready_features =
        vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR::default()
            .present_mode_fifo_latest_ready(true);

    let mut present_id2_features =
        vk::PhysicalDevicePresentId2FeaturesKHR::default().present_id2(true);

    let mut present_wait2_features =
        vk::PhysicalDevicePresentWait2FeaturesKHR::default().present_wait2(true);

    let mut present_timing_features = vk::PhysicalDevicePresentTimingFeaturesEXT::default()
        .present_timing(true)
        .present_at_relative_time(true);

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .features(core_features)
        .push_next(&mut features12)
        .push_next(&mut features13)
        .push_next(&mut features14)
        .push_next(&mut unified_layouts)
        .push_next(&mut untyped_pointers_features)
        .push_next(&mut device_address_commands_features)
        .push_next(&mut shader_object_features)
        .push_next(&mut descriptor_heap_features)
        .push_next(&mut features11)
        .push_next(&mut mesh_shader_features)
        .push_next(&mut dgc_features)
        .push_next(&mut as_features)
        .push_next(&mut rq_features);

    if gpu.zero_init_memory {
        features2 = features2.push_next(&mut zero_init_features);
    }
    if gpu.device_fault_khr {
        features2 = features2.push_next(&mut device_fault_features);
    }
    if gpu.memory_priority {
        features2 = features2.push_next(&mut memory_priority_features);
    }
    if gpu.pageable_device_local_memory {
        features2 = features2.push_next(&mut pageable_mem_features);
    }
    if gpu.dynamic_rendering_unused_attachments {
        features2 = features2.push_next(&mut unused_attachments_features);
    }
    if gpu.internally_synchronized_queues {
        features2 = features2.push_next(&mut sync_queues_features);
    }
    if gpu.shader_maximal_reconvergence {
        features2 = features2.push_next(&mut max_reconvergence_features);
    }
    if gpu.shader_fma {
        features2 = features2.push_next(&mut shader_fma_features);
    }
    if gpu.maintenance7 {
        features2 = features2.push_next(&mut maint7_features);
    }
    if gpu.maintenance8 {
        features2 = features2.push_next(&mut maint8_features);
    }
    if gpu.maintenance9 {
        features2 = features2.push_next(&mut maint9_features);
    }
    if gpu.maintenance10 {
        features2 = features2.push_next(&mut maint10_features);
    }
    if gpu.maintenance11 {
        features2 = features2.push_next(&mut maint11_features);
    }
    if with_swapchain {
        features2 = features2.push_next(&mut swapchain_maint1);
        if gpu.fifo_latest_ready {
            features2 = features2.push_next(&mut fifo_latest_ready_features);
        }
        if gpu.present_id2 {
            features2 = features2.push_next(&mut present_id2_features);
        }
        if gpu.present_wait2 {
            features2 = features2.push_next(&mut present_wait2_features);
        }
        if gpu.present_timing {
            features2 = features2.push_next(&mut present_timing_features);
        }
    }

    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&device_extensions)
        .push_next(&mut features2);

    let device = unsafe { instance.create_device(gpu.physical_device, &create_info, None) }
        .map_err(|e| format!("create_device failed: {e:?}"))?;

    let v14_fn = unsafe { Vulkan14DeviceFn::load(instance, &device)? };
    let shader_object = ext::shader_object::Device::new(instance, &device);
    let descriptor_heap = ext::descriptor_heap::Device::new(instance, &device);
    let dgc = ext::device_generated_commands::Device::new(instance, &device);

    Ok((device, v14_fn, shader_object, descriptor_heap, dgc))
}

#[allow(clippy::too_many_arguments)]

pub(super) fn find_memory_type(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    required_props: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        let supported = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(required_props);
        if supported && has_props {
            return Ok(i);
        }
    }
    Err(format!(
        "No matching Vulkan memory type for flags {required_props:?}"
    ))
}
