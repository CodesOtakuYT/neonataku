use std::ffi::{CStr, CString, c_void};

use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use vk14::ash::{Device, Entry, Instance, ext, khr, vk};
use vk14::ext::{
    CopyImageToMemoryInfo, CopyMemoryToImageInfo, DescriptorHeapFn, DgcFn, HostImageCopyFn,
    HostImageLayoutTransitionInfo, PhysicalDeviceDescriptorHeapFeaturesEXT,
    PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT, PhysicalDeviceHostImageCopyFeatures,
    PhysicalDeviceInternallySynchronizedQueuesFeaturesKHR,
    PhysicalDeviceShaderUntypedPointersFeaturesKHR, PhysicalDeviceUnifiedImageLayoutsFeaturesKHR,
};
use vk14::vk_negotiate::{DeviceCandidate, Negotiator, QueueRequest, QueueRole, VkLayer};
use winit::window::Window;

pub(super) struct Vulkan14DeviceFn {
    hic: HostImageCopyFn,
}

impl Vulkan14DeviceFn {
    pub(super) unsafe fn load(instance: &Instance, device: &Device) -> Result<Self, String> {
        Ok(Self {
            hic: unsafe { HostImageCopyFn::load(instance, device) },
        })
    }

    pub(super) unsafe fn transition_image_layout(
        &self,
        device: &Device,
        transitions: &[HostImageLayoutTransitionInfo],
    ) -> Result<(), String> {
        let res = unsafe {
            (self.hic.transition_image_layout)(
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
        info: &CopyMemoryToImageInfo,
    ) -> Result<(), String> {
        let res = unsafe { (self.hic.copy_memory_to_image)(device.handle(), info) };
        if res == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(format!("vkCopyMemoryToImage failed: {res:?}"))
        }
    }

    pub(super) unsafe fn copy_image_to_memory(
        &self,
        device: &Device,
        info: &CopyImageToMemoryInfo,
    ) -> Result<(), String> {
        let res = unsafe { (self.hic.copy_image_to_memory)(device.handle(), info) };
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
        unsafe { device.map_memory(memory, offset, size, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map_memory failed: {e:?}"))
    }

    pub(super) unsafe fn unmap_memory2(
        &self,
        device: &Device,
        memory: vk::DeviceMemory,
    ) -> Result<(), String> {
        unsafe { device.unmap_memory(memory) };
        Ok(())
    }
}

pub(super) fn create_instance(
    entry: &Entry,
    windowed: bool,
) -> Result<(Instance, bool, Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>), String>
{
    let app_name = c"Neonataku";
    let engine_name = c"vk14";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .engine_name(engine_name)
        .api_version(vk14::ext::API_VERSION_1_4);

    let mut exts = Vec::new();
    if windowed {
        exts.push(khr::surface::NAME.as_ptr());
        exts.push(khr::win32_surface::NAME.as_ptr());
        exts.push(khr::get_surface_capabilities2::NAME.as_ptr());
    }
    let validation = cfg!(debug_assertions);
    let mut layers = Vec::new();
    if validation {
        exts.push(ext::debug_utils::NAME.as_ptr());
        layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
    }

    let ci = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .enabled_layer_names(&layers);
    let instance = unsafe { entry.create_instance(&ci, None) }
        .map_err(|e| format!("create_instance failed: {e:?}"))?;

    let messenger = if validation {
        let loader = ext::debug_utils::Instance::new(entry, &instance);
        let mci = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback));
        unsafe { loader.create_debug_utils_messenger(&mci, None) }
            .ok()
            .map(|m| (loader, m))
    } else {
        None
    };

    Ok((instance, validation, messenger))
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            tracing::error!(?ty, "{msg}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            tracing::warn!(?ty, "{msg}");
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
            let ci = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(hinstance)
                .hwnd(win32.hwnd.get() as vk::HWND);
            unsafe { win32_surface.create_win32_surface(&ci, None) }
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
    pub(super) present_id2: bool,
    pub(super) present_wait2: bool,
    pub(super) swapchain_maintenance1: bool,
    pub(super) zero_init_memory: bool,
    pub(super) calibrated_timestamps: bool,
    pub(super) memory_budget: bool,
    pub(super) device_fault_khr: bool,
    pub(super) memory_priority: bool,
    pub(super) internally_synchronized_queues: bool,
    pub(super) enabled_extensions: Vec<CString>,
}

struct NeonatakuLayer {
    windowed: bool,
}

impl VkLayer for NeonatakuLayer {
    fn name(&self) -> &'static str {
        "neonataku-vk14"
    }
    fn required_device_extensions(&self) -> &[&'static CStr] {
        if self.windowed {
            &[
                khr::swapchain::NAME,
                ext::shader_object::NAME,
                ext::mesh_shader::NAME,
                khr::deferred_host_operations::NAME,
                khr::acceleration_structure::NAME,
                khr::ray_query::NAME,
                vk14::ext::VK_EXT_DESCRIPTOR_HEAP_NAME,
                vk14::ext::VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_NAME,
                vk14::ext::VK_KHR_UNIFIED_IMAGE_LAYOUTS_NAME,
                vk14::ext::VK_EXT_DEVICE_GENERATED_COMMANDS_NAME,
                vk14::ext::VK_KHR_SHADER_UNTYPED_POINTERS_NAME,
            ]
        } else {
            &[
                ext::shader_object::NAME,
                ext::mesh_shader::NAME,
                khr::deferred_host_operations::NAME,
                khr::acceleration_structure::NAME,
                khr::ray_query::NAME,
                vk14::ext::VK_EXT_DESCRIPTOR_HEAP_NAME,
                vk14::ext::VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_NAME,
                vk14::ext::VK_KHR_UNIFIED_IMAGE_LAYOUTS_NAME,
                vk14::ext::VK_EXT_DEVICE_GENERATED_COMMANDS_NAME,
                vk14::ext::VK_KHR_SHADER_UNTYPED_POINTERS_NAME,
            ]
        }
    }
    fn optional_device_extensions(&self) -> &[&'static CStr] {
        if self.windowed {
            &[
                khr::calibrated_timestamps::NAME,
                ext::memory_budget::NAME,
                ext::memory_priority::NAME,
                ext::pageable_device_local_memory::NAME,
                vk14::ext::VK_KHR_PRESENT_MODE_FIFO_LATEST_READY_NAME,
                vk14::ext::VK_KHR_PRESENT_ID_2_NAME,
                vk14::ext::VK_KHR_PRESENT_WAIT_2_NAME,
                vk14::ext::VK_KHR_SWAPCHAIN_MAINTENANCE_1_NAME,
            ]
        } else {
            &[
                khr::calibrated_timestamps::NAME,
                ext::memory_budget::NAME,
                ext::memory_priority::NAME,
                ext::pageable_device_local_memory::NAME,
            ]
        }
    }
    fn queue_requests(&self) -> &[QueueRequest] {
        const Q: &[QueueRequest] = &[QueueRequest::graphics()];
        Q
    }
}

pub(super) fn pick_physical_device(
    instance: &Instance,
    surface: Option<(&khr::surface::Instance, vk::SurfaceKHR)>,
) -> Result<SelectedGpu, String> {
    let pds = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?;
    if pds.is_empty() {
        return Err("No Vulkan GPUs found".into());
    }

    struct Storage {
        name: String,
        ty: vk::PhysicalDeviceType,
        api: u32,
        exts: Vec<vk::ExtensionProperties>,
        qfs: Vec<vk::QueueFamilyProperties>,
    }
    let mut storages = Vec::with_capacity(pds.len());
    for &pd in &pds {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(|e| format!("enumerate_device_extension_properties failed: {e:?}"))?;
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        storages.push(Storage {
            name,
            ty: props.device_type,
            api: props.api_version,
            exts,
            qfs,
        });
    }
    let ext_cstrs: Vec<Vec<&CStr>> = storages
        .iter()
        .map(|s| {
            s.exts
                .iter()
                .map(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) })
                .collect()
        })
        .collect();
    let cands: Vec<DeviceCandidate<'_>> = storages
        .iter()
        .zip(ext_cstrs.iter())
        .map(|(s, e)| DeviceCandidate {
            name: &s.name,
            device_type: s.ty,
            api_version: s.api,
            available_device_extensions: e,
            queue_families: &s.qfs,
            supported_features: &[],
        })
        .collect();

    let negotiator = Negotiator::new().with_layer(NeonatakuLayer {
        windowed: surface.is_some(),
    });
    let (idx, plan) = negotiator
        .select_device(&[], &cands)
        .map_err(|e| format!("vk-negotiate failed: {e}"))?;
    let qf = plan
        .queue_family(QueueRole::Graphics)
        .ok_or_else(|| "No graphics queue family".to_string())?;

    let has = |n: &CStr| plan.has_device_extension(n);
    Ok(SelectedGpu {
        physical_device: pds[idx],
        queue_family_index: qf,
        name: storages[idx].name.clone(),
        fifo_latest_ready: has(vk14::ext::VK_KHR_PRESENT_MODE_FIFO_LATEST_READY_NAME),
        present_id2: has(vk14::ext::VK_KHR_PRESENT_ID_2_NAME),
        present_wait2: has(vk14::ext::VK_KHR_PRESENT_WAIT_2_NAME),
        swapchain_maintenance1: has(vk14::ext::VK_KHR_SWAPCHAIN_MAINTENANCE_1_NAME),
        zero_init_memory: false,
        calibrated_timestamps: has(khr::calibrated_timestamps::NAME),
        memory_budget: has(ext::memory_budget::NAME),
        device_fault_khr: false,
        memory_priority: has(ext::memory_priority::NAME),
        internally_synchronized_queues: true,
        enabled_extensions: plan.device_extensions,
    })
}

pub(super) fn create_logical_device(
    instance: &Instance,
    gpu: &SelectedGpu,
    _windowed: bool,
) -> Result<(Device, Vulkan14DeviceFn, ext::shader_object::Device, DescriptorHeapFn, DgcFn), String>
{
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default()
        .flags(vk14::ext::DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR)
        .queue_family_index(gpu.queue_family_index)
        .queue_priorities(&prio)];

    let mut tail_ptr: *mut std::ffi::c_void = std::ptr::null_mut();

    let mut fifo_lr_feat = vk14::ext::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR {
        present_mode_fifo_latest_ready: vk::TRUE,
        p_next: tail_ptr,
        ..Default::default()
    };
    if gpu.fifo_latest_ready {
        tail_ptr = std::ptr::from_mut(&mut fifo_lr_feat).cast();
    }

    let mut present_id2_feat = vk14::ext::PhysicalDevicePresentId2FeaturesKHR {
        present_id2: vk::TRUE,
        p_next: tail_ptr,
        ..Default::default()
    };
    if gpu.present_id2 {
        tail_ptr = std::ptr::from_mut(&mut present_id2_feat).cast();
    }

    let mut present_wait2_feat = vk14::ext::PhysicalDevicePresentWait2FeaturesKHR {
        present_wait2: vk::TRUE,
        p_next: tail_ptr,
        ..Default::default()
    };
    if gpu.present_wait2 {
        tail_ptr = std::ptr::from_mut(&mut present_wait2_feat).cast();
    }

    let mut sw_maint1_feat =
        vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default().swapchain_maintenance1(true);
    if gpu.swapchain_maintenance1 {
        sw_maint1_feat.p_next = tail_ptr;
        tail_ptr = std::ptr::from_mut(&mut sw_maint1_feat).cast();
    }

    let mut mem_prio_feat =
        vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
    if gpu.memory_priority {
        mem_prio_feat.p_next = tail_ptr;
        tail_ptr = std::ptr::from_mut(&mut mem_prio_feat).cast();
    }

    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    ray_query.p_next = tail_ptr;
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
        .acceleration_structure(true);
    accel.p_next = std::ptr::from_mut(&mut ray_query).cast();
    let mut untyped = PhysicalDeviceShaderUntypedPointersFeaturesKHR {
        shader_untyped_pointers: vk::TRUE,
        p_next: std::ptr::from_mut(&mut accel).cast(),
        ..Default::default()
    };
    let mut dgc_feat = PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT {
        device_generated_commands: vk::TRUE,
        p_next: std::ptr::from_mut(&mut untyped).cast(),
        ..Default::default()
    };
    let mut hic_feat = PhysicalDeviceHostImageCopyFeatures {
        host_image_copy: vk::TRUE,
        p_next: std::ptr::from_mut(&mut dgc_feat).cast(),
        ..Default::default()
    };
    let mut unified = PhysicalDeviceUnifiedImageLayoutsFeaturesKHR {
        unified_image_layouts: vk::TRUE,
        p_next: std::ptr::from_mut(&mut hic_feat).cast(),
        ..Default::default()
    };
    let mut sync_q = PhysicalDeviceInternallySynchronizedQueuesFeaturesKHR {
        internally_synchronized_queues: vk::TRUE,
        p_next: std::ptr::from_mut(&mut unified).cast(),
        ..Default::default()
    };
    let mut desc_heap = PhysicalDeviceDescriptorHeapFeaturesEXT {
        descriptor_heap: vk::TRUE,
        p_next: std::ptr::from_mut(&mut sync_q).cast(),
        ..Default::default()
    };
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(true)
        .mesh_shader(true);
    mesh.p_next = std::ptr::from_mut(&mut desc_heap).cast();
    let mut shader_obj = vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);
    shader_obj.p_next = std::ptr::from_mut(&mut mesh).cast();
    let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .maintenance4(true)
        .shader_demote_to_helper_invocation(true);
    vk13.p_next = std::ptr::from_mut(&mut shader_obj).cast();
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(true)
        .timeline_semaphore(true)
        .host_query_reset(true)
        .scalar_block_layout(true)
        .runtime_descriptor_array(true)
        .shader_int8(true)
        .storage_buffer8_bit_access(true);
    vk12.p_next = std::ptr::from_mut(&mut vk13).cast();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    features2.features.shader_int64 = vk::TRUE;
    features2.features.sampler_anisotropy = vk::TRUE;
    features2.p_next = std::ptr::from_mut(&mut vk12).cast();

    let ext_ptrs: Vec<*const i8> = gpu.enabled_extensions.iter().map(|e| e.as_ptr()).collect();
    let mut dci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qci)
        .enabled_extension_names(&ext_ptrs);
    dci.p_next = (&mut features2 as *mut vk::PhysicalDeviceFeatures2<'_>).cast();

    let device = unsafe { instance.create_device(gpu.physical_device, &dci, None) }
        .map_err(|e| format!("create_device failed: {e:?}"))?;

    let v14_fn = unsafe { Vulkan14DeviceFn::load(instance, &device)? };
    let shader_object = ext::shader_object::Device::new(instance, &device);
    let descriptor_heap = unsafe { DescriptorHeapFn::load(instance, &device) };
    let dgc = unsafe { DgcFn::load(instance, &device) };

    Ok((device, v14_fn, shader_object, descriptor_heap, dgc))
}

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
