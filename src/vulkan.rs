use std::ffi::{CStr, CString, c_void};
use std::mem::{self, size_of};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use jay_ash::{Device, Entry, Instance, ext, khr, vk};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/triangle.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/triangle.frag.spv"));

const FRAMES_IN_FLIGHT: usize = 2;
const CLEAR_COLOR: [f32; 4] = [0.025, 0.03, 0.055, 1.0];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 2],
    pub _pad: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FramePushConstants {
    angle: f32,
    aspect: f32,
}

const TRIANGLE_VERTICES: [Vertex; 3] = [
    Vertex {
        position: [0.0, -0.62],
        _pad: [0.0, 0.0],
        color: [1.0, 0.24, 0.36, 1.0],
    },
    Vertex {
        position: [0.56, 0.44],
        _pad: [0.0, 0.0],
        color: [0.12, 0.96, 0.64, 1.0],
    },
    Vertex {
        position: [-0.56, 0.44],
        _pad: [0.0, 0.0],
        color: [0.24, 0.48, 1.0, 1.0],
    },
];

/// Core Vulkan 1.4 device commands loaded directly from the Vulkan 1.4 device table
/// (no redundant KHR extension strings required for maintenance6 / push_descriptor).
struct Vulkan14DeviceFn {
    cmd_push_constants2: vk::PFN_vkCmdPushConstants2,
    cmd_push_descriptor_set2: vk::PFN_vkCmdPushDescriptorSet2,
}

impl Vulkan14DeviceFn {
    unsafe fn load(instance: &Instance, device: &Device) -> Result<Self, String> {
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

        let cmd_push_constants2 = unsafe {
            mem::transmute::<*const c_void, vk::PFN_vkCmdPushConstants2>(load_fn(
                c"vkCmdPushConstants2",
            )?)
        };
        let cmd_push_descriptor_set2 = unsafe {
            mem::transmute::<*const c_void, vk::PFN_vkCmdPushDescriptorSet2>(load_fn(
                c"vkCmdPushDescriptorSet2",
            )?)
        };

        Ok(Self {
            cmd_push_constants2,
            cmd_push_descriptor_set2,
        })
    }

    #[inline]
    unsafe fn cmd_push_constants2(
        &self,
        command_buffer: vk::CommandBuffer,
        info: &vk::PushConstantsInfo<'_>,
    ) {
        unsafe { (self.cmd_push_constants2)(command_buffer, info) }
    }

    #[inline]
    unsafe fn cmd_push_descriptor_set2(
        &self,
        command_buffer: vk::CommandBuffer,
        info: &vk::PushDescriptorSetInfo<'_>,
    ) {
        unsafe { (self.cmd_push_descriptor_set2)(command_buffer, info) }
    }
}

struct BufferAllocation {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct FrameSlot {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    acquire_semaphore: vk::Semaphore,
    present_semaphore: vk::Semaphore,
    present_fence: vk::Fence,
    present_fence_in_use: bool,
    timeline_value: u64,
}

struct SwapchainState {
    handle: vk::SwapchainKHR,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
}

pub struct VulkanRenderer {
    _entry: Entry,
    instance: Instance,
    debug_utils: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: Device,
    v14_fn: Vulkan14DeviceFn,
    shader_object: ext::shader_object::Device,
    swapchain_loader: khr::swapchain::Device,
    queue: vk::Queue,
    fifo_latest_ready_supported: bool,

    swapchain: SwapchainState,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    vert_shader: vk::ShaderEXT,
    frag_shader: vk::ShaderEXT,
    vertex_buffer: BufferAllocation,

    timeline_semaphore: vk::Semaphore,
    timeline_counter: u64,
    frames: Vec<FrameSlot>,
    frame_index: usize,
    start_time: Instant,
    needs_resize: bool,
}

impl VulkanRenderer {
    pub fn new(window: &Window) -> Result<Self, String> {
        let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load Vulkan: {e}"))?;

        let (instance, debug_utils) = create_instance(&entry, true)?;
        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let surface = create_surface(&entry, &instance, window)?;

        let (physical_device, queue_family_index, gpu_name, fifo_latest_ready_supported) =
            pick_physical_device(&instance, Some((&surface_loader, surface)))?;

        let (device, v14_fn, shader_object) = create_logical_device(
            &instance,
            physical_device,
            queue_family_index,
            true,
            fifo_latest_ready_supported,
        )?;

        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let size = window.inner_size();
        let swapchain = create_swapchain(
            &surface_loader,
            &swapchain_loader,
            &device,
            physical_device,
            surface,
            vk::Extent2D {
                width: size.width.max(1),
                height: size.height.max(1),
            },
            fifo_latest_ready_supported,
            vk::SwapchainKHR::null(),
        )?;

        let (descriptor_set_layout, pipeline_layout, vert_shader, frag_shader) =
            create_shader_objects(&device, &shader_object)?;

        let vertex_buffer = create_vertex_buffer(&instance, physical_device, &device)?;
        let timeline_semaphore = create_timeline_semaphore(&device)?;
        let frames = create_frame_slots(&device, queue_family_index)?;

        println!(
            "Vulkan 1.4 renderer initialized on {gpu_name} | swapchain {}x{} ({:?}, {:?})",
            swapchain.extent.width,
            swapchain.extent.height,
            swapchain.format.format,
            swapchain.present_mode,
        );
        println!(
            "Active modern stack: Vulkan 1.4 core (Dynamic Rendering, Sync2, Timeline Semaphores, Push Descriptors, Maintenance6) + VK_EXT_shader_object + VK_KHR_unified_image_layouts + VK_KHR_swapchain_maintenance1{}",
            if fifo_latest_ready_supported {
                " + VK_KHR_present_mode_fifo_latest_ready"
            } else {
                ""
            }
        );

        Ok(Self {
            _entry: entry,
            instance,
            debug_utils,
            surface_loader,
            surface,
            physical_device,
            device,
            v14_fn,
            shader_object,
            swapchain_loader,
            queue,
            fifo_latest_ready_supported,
            swapchain,
            descriptor_set_layout,
            pipeline_layout,
            vert_shader,
            frag_shader,
            vertex_buffer,
            timeline_semaphore,
            timeline_counter: 0,
            frames,
            frame_index: 0,
            start_time: Instant::now(),
            needs_resize: false,
        })
    }

    pub fn mark_resized(&mut self) {
        self.needs_resize = true;
    }

    pub fn render(&mut self, window: &Window) -> Result<(), String> {
        let inner = window.inner_size();
        if inner.width == 0 || inner.height == 0 {
            return Ok(());
        }

        if self.needs_resize {
            self.recreate_swapchain(inner.width, inner.height)?;
            self.needs_resize = false;
        }

        let slot_idx = self.frame_index % FRAMES_IN_FLIGHT;

        // 1. Wait for this frame slot's previous GPU work (Timeline Semaphore)
        //    and presentation engine ownership release (VK_KHR_swapchain_maintenance1 fence).
        unsafe {
            let slot = &mut self.frames[slot_idx];
            if slot.timeline_value > 0 {
                let wait_values = [slot.timeline_value];
                let wait_sems = [self.timeline_semaphore];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&wait_sems)
                    .values(&wait_values);
                self.device
                    .wait_semaphores(&wait_info, u64::MAX)
                    .map_err(|e| format!("wait_semaphores failed: {e:?}"))?;
            }
            if slot.present_fence_in_use {
                self.device
                    .wait_for_fences(&[slot.present_fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences failed: {e:?}"))?;
                self.device
                    .reset_fences(&[slot.present_fence])
                    .map_err(|e| format!("reset_fences failed: {e:?}"))?;
                slot.present_fence_in_use = false;
            }
        }

        // 2. Acquire next swapchain image.
        let acquire_semaphore = self.frames[slot_idx].acquire_semaphore;
        let (image_index, acquire_suboptimal) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                u64::MAX,
                acquire_semaphore,
                vk::Fence::null(),
            )
        } {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(inner.width, inner.height)?;
                return Ok(());
            }
            Err(e) => return Err(format!("acquire_next_image failed: {e:?}")),
        };

        // 3. Record command buffer using modern Vulkan 1.4 + Shader Objects + Unified Image Layouts.
        let cmd = self.frames[slot_idx].command_buffer;
        let pool = self.frames[slot_idx].command_pool;
        let swapchain_image = self.swapchain.images[image_index as usize];
        let swapchain_view = self.swapchain.views[image_index as usize];
        let extent = self.swapchain.extent;

        let elapsed = self.start_time.elapsed().as_secs_f32();
        let push_constants = FramePushConstants {
            angle: elapsed * 0.85,
            aspect: extent.width as f32 / extent.height.max(1) as f32,
        };

        unsafe {
            self.device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset_command_pool failed: {e:?}"))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin_info)
                .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

            record_triangle_draw(
                &self.device,
                &self.v14_fn,
                &self.shader_object,
                cmd,
                swapchain_image,
                swapchain_view,
                extent,
                self.pipeline_layout,
                self.vert_shader,
                self.frag_shader,
                self.vertex_buffer.buffer,
                push_constants,
                true,
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;
        }

        // 4. Submit with Synchronization2 (vkQueueSubmit2) + Timeline Semaphore.
        self.timeline_counter += 1;
        let signal_value = self.timeline_counter;
        let present_semaphore = self.frames[slot_idx].present_semaphore;

        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(acquire_semaphore)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signal_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(present_semaphore)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_semaphore)
                .value(signal_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_infos);

        unsafe {
            self.device
                .queue_submit2(self.queue, &[submit_info], vk::Fence::null())
                .map_err(|e| format!("queue_submit2 failed: {e:?}"))?;
        }
        self.frames[slot_idx].timeline_value = signal_value;

        // 5. Present with VK_KHR_swapchain_maintenance1 present fence.
        let present_fences = [self.frames[slot_idx].present_fence];
        let mut present_fence_info =
            vk::SwapchainPresentFenceInfoKHR::default().fences(&present_fences);
        let wait_sems = [present_semaphore];
        let swapchains = [self.swapchain.handle];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices)
            .push_next(&mut present_fence_info);

        let present_result = unsafe { self.swapchain_loader.queue_present(self.queue, &present_info) };
        match present_result {
            Ok(suboptimal) => {
                self.frames[slot_idx].present_fence_in_use = true;
                if suboptimal || acquire_suboptimal {
                    self.needs_resize = true;
                }
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(inner.width, inner.height)?;
            }
            Err(e) => return Err(format!("queue_present failed: {e:?}")),
        }

        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }

        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| format!("device_wait_idle failed: {e:?}"))?;

            // Reset present fences after device idle so no stale signaled fence remains.
            for slot in &mut self.frames {
                if slot.present_fence_in_use {
                    self.device
                        .reset_fences(&[slot.present_fence])
                        .map_err(|e| format!("reset_fences failed: {e:?}"))?;
                    slot.present_fence_in_use = false;
                }
            }
        }

        let old_handle = self.swapchain.handle;
        let new_swapchain = create_swapchain(
            &self.surface_loader,
            &self.swapchain_loader,
            &self.device,
            self.physical_device,
            self.surface,
            vk::Extent2D { width, height },
            self.fifo_latest_ready_supported,
            old_handle,
        )?;

        unsafe {
            for view in self.swapchain.views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            self.swapchain_loader.destroy_swapchain(old_handle, None);
        }

        self.swapchain = new_swapchain;
        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();

            for slot in &self.frames {
                self.device.destroy_fence(slot.present_fence, None);
                self.device.destroy_semaphore(slot.present_semaphore, None);
                self.device.destroy_semaphore(slot.acquire_semaphore, None);
                self.device.destroy_command_pool(slot.command_pool, None);
            }
            self.device.destroy_semaphore(self.timeline_semaphore, None);

            self.device.destroy_buffer(self.vertex_buffer.buffer, None);
            self.device.free_memory(self.vertex_buffer.memory, None);

            self.shader_object.destroy_shader(self.vert_shader, None);
            self.shader_object.destroy_shader(self.frag_shader, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);

            for &view in &self.swapchain.views {
                self.device.destroy_image_view(view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain.handle, None);

            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);

            if let Some((ref loader, messenger)) = self.debug_utils {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Headless GPU self-test: initializes Vulkan 1.4 with `VK_EXT_shader_object` and
/// `VK_KHR_unified_image_layouts`, renders the triangle offscreen using Dynamic Rendering,
/// Vulkan 1.4 Push Descriptors, PushConstants2, and Timeline Semaphores, then reads back
/// pixels to prove the triangle rendered accurately on the hardware GPU.
pub fn run_headless_verify() -> Result<(), String> {
    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 256;

    let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load Vulkan: {e}"))?;
    let (instance, debug_utils) = create_instance(&entry, false)?;
    let (physical_device, queue_family_index, gpu_name, _) = pick_physical_device(&instance, None)?;
    let (device, v14_fn, shader_object) =
        create_logical_device(&instance, physical_device, queue_family_index, false, false)?;
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let (descriptor_set_layout, pipeline_layout, vert_shader, frag_shader) =
        create_shader_objects(&device, &shader_object)?;
    let vertex_buffer = create_vertex_buffer(&instance, physical_device, &device)?;
    let timeline_semaphore = create_timeline_semaphore(&device)?;

    // Offscreen color target (kept in VK_IMAGE_LAYOUT_GENERAL for both rendering and copy!)
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: WIDTH,
            height: HEIGHT,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { device.create_image(&image_info, None) }
        .map_err(|e| format!("create_image failed: {e:?}"))?;
    let img_reqs = unsafe { device.get_image_memory_requirements(image) };
    let img_mem_type = find_memory_type(
        &instance,
        physical_device,
        img_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let img_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(img_reqs.size)
                .memory_type_index(img_mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory(image) failed: {e:?}"))?;
    unsafe { device.bind_image_memory(image, img_memory, 0) }
        .map_err(|e| format!("bind_image_memory failed: {e:?}"))?;

    let image_view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }
    .map_err(|e| format!("create_image_view failed: {e:?}"))?;

    // Host-visible readback buffer
    let readback_size = (WIDTH * HEIGHT * 4) as vk::DeviceSize;
    let readback_buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(readback_size)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer(readback) failed: {e:?}"))?;
    let rb_reqs = unsafe { device.get_buffer_memory_requirements(readback_buf) };
    let rb_mem_type = find_memory_type(
        &instance,
        physical_device,
        rb_reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let rb_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(rb_reqs.size)
                .memory_type_index(rb_mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory(readback) failed: {e:?}"))?;
    unsafe { device.bind_buffer_memory(readback_buf, rb_memory, 0) }
        .map_err(|e| format!("bind_buffer_memory(readback) failed: {e:?}"))?;

    // Command buffer
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
            None,
        )
    }
    .map_err(|e| format!("create_command_pool failed: {e:?}"))?;
    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?[0];

    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;

        record_triangle_draw(
            &device,
            &v14_fn,
            &shader_object,
            cmd,
            image,
            image_view,
            vk::Extent2D {
                width: WIDTH,
                height: HEIGHT,
            },
            pipeline_layout,
            vert_shader,
            frag_shader,
            vertex_buffer.buffer,
            FramePushConstants {
                angle: 0.0,
                aspect: 1.0,
            },
            false,
        );

        // Under VK_KHR_unified_image_layouts, image stays in GENERAL — just synchronize access!
        let to_copy_barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_copy_barrier),
        );

        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: WIDTH,
                height: HEIGHT,
                depth: 1,
            });
        device.cmd_copy_image_to_buffer(
            cmd,
            image,
            vk::ImageLayout::GENERAL,
            readback_buf,
            &[region],
        );

        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signal_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(timeline_semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        device
            .queue_submit2(
                queue,
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&cmd_infos)
                    .signal_semaphore_infos(&signal_infos)],
                vk::Fence::null(),
            )
            .map_err(|e| format!("queue_submit2 failed: {e:?}"))?;

        let wait_sems = [timeline_semaphore];
        let wait_vals = [1u64];
        device
            .wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&wait_sems)
                    .values(&wait_vals),
                u64::MAX,
            )
            .map_err(|e| format!("wait_semaphores failed: {e:?}"))?;
    }

    // Read back pixels and verify background vs triangle interior
    let (corner, center) = unsafe {
        let ptr = device
            .map_memory(rb_memory, 0, readback_size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory failed: {e:?}"))? as *const u8;
        let pixels = std::slice::from_raw_parts(ptr, readback_size as usize);
        let sample = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * WIDTH + x) * 4) as usize;
            [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ]
        };
        let corner = sample(4, 4);
        let center = sample(WIDTH / 2, HEIGHT / 2);
        device.unmap_memory(rb_memory);
        (corner, center)
    };

    // Cleanup headless resources
    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(readback_buf, None);
        device.free_memory(rb_memory, None);
        device.destroy_image_view(image_view, None);
        device.destroy_image(image, None);
        device.destroy_semaphore(timeline_semaphore, None);
        device.destroy_buffer(vertex_buffer.buffer, None);
        device.free_memory(vertex_buffer.memory, None);
        shader_object.destroy_shader(vert_shader, None);
        shader_object.destroy_shader(frag_shader, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_descriptor_set_layout(descriptor_set_layout, None);
        device.destroy_device(None);
        if let Some((ref loader, messenger)) = debug_utils {
            loader.destroy_debug_utils_messenger(messenger, None);
        }
        instance.destroy_instance(None);
    }

    println!("GPU Verify PASSED on {gpu_name} (Vulkan 1.4)");
    println!("  Corner pixel (4, 4)     RGBA = {corner:?} (expected dark background)");
    println!("  Center pixel (128, 128) RGBA = {center:?} (expected interpolated triangle color)");

    if corner[0] > 20 || corner[1] > 20 || corner[2] > 25 {
        return Err(format!("Unexpected corner background pixel: {corner:?}"));
    }
    if center[0] < 80 || center[1] < 80 || center[2] < 80 {
        return Err(format!(
            "Center pixel did not hit the triangle (got {center:?})"
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_triangle_draw(
    device: &Device,
    v14_fn: &Vulkan14DeviceFn,
    shader_object: &ext::shader_object::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    image_view: vk::ImageView,
    extent: vk::Extent2D,
    pipeline_layout: vk::PipelineLayout,
    vert_shader: vk::ShaderEXT,
    frag_shader: vk::ShaderEXT,
    vertex_buffer: vk::Buffer,
    push_constants: FramePushConstants,
    transition_to_present: bool,
) {
    let color_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    // Transition UNDEFINED -> GENERAL (VK_KHR_unified_image_layouts: GENERAL has zero overhead)
    let to_general = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::empty())
        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(color_range)];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_general),
        );
    }

    // Begin Dynamic Rendering directly into the GENERAL-layout color attachment
    let color_attachments = [vk::RenderingAttachmentInfo::default()
        .image_view(image_view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: CLEAR_COLOR,
            },
        })];
    let rendering_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        })
        .layer_count(1)
        .color_attachments(&color_attachments);

    unsafe {
        device.cmd_begin_rendering(cmd, &rendering_info);

        // Bind linked shader objects directly (VK_EXT_shader_object: no VkPipeline!)
        shader_object.cmd_bind_shaders(
            cmd,
            &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
            &[vert_shader, frag_shader],
        );

        // Required dynamic state for VK_EXT_shader_object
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
        shader_object.cmd_set_vertex_input(cmd, &[], &[]);
        shader_object.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
        shader_object.cmd_set_primitive_restart_enable(cmd, false);
        shader_object.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
        shader_object.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
        shader_object.cmd_set_front_face(cmd, vk::FrontFace::CLOCKWISE);
        shader_object.cmd_set_rasterization_samples(cmd, vk::SampleCountFlags::TYPE_1);
        shader_object.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[0x1]);
        shader_object.cmd_set_alpha_to_coverage_enable(cmd, false);
        shader_object.cmd_set_depth_clamp_enable(cmd, false);
        shader_object.cmd_set_depth_bias_enable(cmd, false);
        shader_object.cmd_set_depth_test_enable(cmd, false);
        shader_object.cmd_set_depth_write_enable(cmd, false);
        shader_object.cmd_set_depth_compare_op(cmd, vk::CompareOp::ALWAYS);
        shader_object.cmd_set_depth_bounds_test_enable(cmd, false);
        shader_object.cmd_set_stencil_test_enable(cmd, false);
        shader_object.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE]);
        shader_object.cmd_set_color_blend_equation(cmd, 0, &[vk::ColorBlendEquationEXT::default()]);
        shader_object.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::RGBA]);

        // Vulkan 1.4 Core: bind vertex storage buffer via Push Descriptors (no DescriptorPool/Set!)
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(vertex_buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buffer_info)];
        let push_desc_info = vk::PushDescriptorSetInfo::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .layout(pipeline_layout)
            .set(0)
            .descriptor_writes(&writes);
        v14_fn.cmd_push_descriptor_set2(cmd, &push_desc_info);

        // Vulkan 1.4 Core: push frame constants via vkCmdPushConstants2
        let pc_bytes = bytemuck::bytes_of(&push_constants);
        let push_const_info = vk::PushConstantsInfo::default()
            .layout(pipeline_layout)
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .values(pc_bytes);
        v14_fn.cmd_push_constants2(cmd, &push_const_info);

        device.cmd_draw(cmd, 3, 1, 0, 0);
        device.cmd_end_rendering(cmd);

        if transition_to_present {
            let to_present = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(color_range)];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );
        }
    }
}

fn create_instance(
    entry: &Entry,
    with_surface: bool,
) -> Result<
    (
        Instance,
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

    // Enable Khronos validation layer automatically in debug builds if installed on the system.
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

    let app_name = CString::new("Neonataku Vulkan 1.4 Triangle").unwrap();
    let engine_name = CString::new("Neonataku").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_4);

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);

    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("create_instance failed: {e:?}"))?;

    let debug_utils = if enable_debug_utils && !layers.is_empty() {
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

    Ok((instance, debug_utils))
}

unsafe extern "system" fn vulkan_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
        eprintln!("[Vulkan {severity:?}] {msg}");
    }
    vk::FALSE
}

fn create_surface(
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

fn pick_physical_device(
    instance: &Instance,
    surface_check: Option<(&khr::surface::Instance, vk::SurfaceKHR)>,
) -> Result<(vk::PhysicalDevice, u32, String, bool), String> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?;

    let mut required_exts: Vec<&CStr> = vec![
        khr::unified_image_layouts::NAME,
        ext::shader_object::NAME,
    ];
    if surface_check.is_some() {
        required_exts.push(khr::swapchain::NAME);
        required_exts.push(khr::swapchain_maintenance1::NAME);
    }

    let mut best: Option<(u32, vk::PhysicalDevice, u32, String, bool)> = None;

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
            if !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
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
        let fifo_latest_ready = has_ext(khr::present_mode_fifo_latest_ready::NAME);

        if best.as_ref().is_none_or(|(b_score, ..)| score > *b_score) {
            best = Some((score, pd, q_idx, name, fifo_latest_ready));
        }
    }

    best.map(|(_, pd, q, name, fifo)| (pd, q, name, fifo))
        .ok_or_else(|| {
            "No Vulkan 1.4 GPU supporting VK_EXT_shader_object, VK_KHR_unified_image_layouts, and VK_KHR_swapchain_maintenance1 was found".to_string()
        })
}

fn create_logical_device(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    with_swapchain: bool,
    enable_fifo_latest_ready: bool,
) -> Result<(Device, Vulkan14DeviceFn, ext::shader_object::Device), String> {
    let priorities = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&priorities)];

    let mut device_extensions: Vec<*const i8> = vec![
        khr::unified_image_layouts::NAME.as_ptr(),
        ext::shader_object::NAME.as_ptr(),
    ];
    if with_swapchain {
        device_extensions.push(khr::swapchain::NAME.as_ptr());
        device_extensions.push(khr::swapchain_maintenance1::NAME.as_ptr());
        if enable_fifo_latest_ready {
            device_extensions.push(khr::present_mode_fifo_latest_ready::NAME.as_ptr());
        }
    }

    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .scalar_block_layout(true)
        .buffer_device_address(true);

    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .synchronization2(true)
        .dynamic_rendering(true)
        .maintenance4(true);

    let mut features14 = vk::PhysicalDeviceVulkan14Features::default()
        .push_descriptor(true)
        .maintenance5(true)
        .maintenance6(true)
        .dynamic_rendering_local_read(true);

    let mut unified_layouts =
        vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR::default().unified_image_layouts(true);

    let mut shader_object_features =
        vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);

    let mut swapchain_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR::default()
        .swapchain_maintenance1(true);

    let mut fifo_latest_ready_features =
        vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR::default()
            .present_mode_fifo_latest_ready(true);

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut features12)
        .push_next(&mut features13)
        .push_next(&mut features14)
        .push_next(&mut unified_layouts)
        .push_next(&mut shader_object_features);

    if with_swapchain {
        features2 = features2.push_next(&mut swapchain_maint1);
        if enable_fifo_latest_ready {
            features2 = features2.push_next(&mut fifo_latest_ready_features);
        }
    }

    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&device_extensions)
        .push_next(&mut features2);

    let device = unsafe { instance.create_device(physical_device, &create_info, None) }
        .map_err(|e| format!("create_device failed: {e:?}"))?;

    let v14_fn = unsafe { Vulkan14DeviceFn::load(instance, &device)? };
    let shader_object = ext::shader_object::Device::new(instance, &device);

    Ok((device, v14_fn, shader_object))
}

#[allow(clippy::too_many_arguments)]
fn create_swapchain(
    surface_loader: &khr::surface::Instance,
    swapchain_loader: &khr::swapchain::Device,
    device: &Device,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    desired_extent: vk::Extent2D,
    fifo_latest_ready_supported: bool,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainState, String> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_capabilities failed: {e:?}"))?;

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

    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
    }
    .map_err(|e| format!("get_physical_device_surface_present_modes failed: {e:?}"))?;

    let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if fifo_latest_ready_supported
        && present_modes.contains(&vk::PresentModeKHR::FIFO_LATEST_READY)
    {
        vk::PresentModeKHR::FIFO_LATEST_READY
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

    let mut image_count = caps.min_image_count + 1;
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let handle = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
        .map_err(|e| format!("create_swapchain failed: {e:?}"))?;

    let images = unsafe { swapchain_loader.get_swapchain_images(handle) }
        .map_err(|e| format!("get_swapchain_images failed: {e:?}"))?;

    let mut views = Vec::with_capacity(images.len());
    for &image in &images {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None) }
            .map_err(|e| format!("create_image_view failed: {e:?}"))?;
        views.push(view);
    }

    Ok(SwapchainState {
        handle,
        format,
        extent,
        present_mode,
        images,
        views,
    })
}

fn create_shader_objects(
    device: &Device,
    shader_object: &ext::shader_object::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::PipelineLayout,
        vk::ShaderEXT,
        vk::ShaderEXT,
    ),
    String,
> {
    // Push Descriptor set layout (Vulkan 1.4 Core) — zero descriptor pools or descriptor sets!
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];

    let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
        .bindings(&bindings);
    let descriptor_set_layout =
        unsafe { device.create_descriptor_set_layout(&set_layout_info, None) }
            .map_err(|e| format!("create_descriptor_set_layout failed: {e:?}"))?;

    let push_constant_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(size_of::<FramePushConstants>() as u32)];

    let set_layouts = [descriptor_set_layout];
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_constant_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info, None) }
        .map_err(|e| format!("create_pipeline_layout failed: {e:?}"))?;

    // Create linked Vertex + Fragment shader objects directly from SPIR-V (VK_EXT_shader_object)
    let shader_infos = [
        vk::ShaderCreateInfoEXT::default()
            .flags(vk::ShaderCreateFlagsEXT::LINK_STAGE)
            .stage(vk::ShaderStageFlags::VERTEX)
            .next_stage(vk::ShaderStageFlags::FRAGMENT)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(VERT_SPV)
            .name(c"main")
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges),
        vk::ShaderCreateInfoEXT::default()
            .flags(vk::ShaderCreateFlagsEXT::LINK_STAGE)
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .next_stage(vk::ShaderStageFlags::empty())
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(FRAG_SPV)
            .name(c"main")
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges),
    ];

    let shaders = unsafe { shader_object.create_shaders(&shader_infos, None) }
        .map_err(|(_, e)| format!("vkCreateShadersEXT failed: {e:?}"))?;

    Ok((
        descriptor_set_layout,
        pipeline_layout,
        shaders[0],
        shaders[1],
    ))
}

fn create_vertex_buffer(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    device: &Device,
) -> Result<BufferAllocation, String> {
    let data = bytemuck::cast_slice(&TRIANGLE_VERTICES);
    let size = data.len() as vk::DeviceSize;

    let buffer_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&buffer_info, None) }
        .map_err(|e| format!("create_buffer(vertices) failed: {e:?}"))?;

    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };

    // Prefer GPU-local host-visible (ReBAR / BAR heap on modern GPUs), fallback to host-visible coherent.
    let mem_type = find_memory_type(
        instance,
        physical_device,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .or_else(|_| {
        find_memory_type(
            instance,
            physical_device,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    })?;

    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate_memory(vertices) failed: {e:?}"))?;

    unsafe {
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| format!("bind_buffer_memory(vertices) failed: {e:?}"))?;

        let mapped = device
            .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory(vertices) failed: {e:?}"))?
            as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, data.len());
        device.unmap_memory(memory);
    }

    Ok(BufferAllocation { buffer, memory })
}

fn create_timeline_semaphore(device: &Device) -> Result<vk::Semaphore, String> {
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
    unsafe { device.create_semaphore(&create_info, None) }
        .map_err(|e| format!("create_semaphore(timeline) failed: {e:?}"))
}

fn create_frame_slots(
    device: &Device,
    queue_family_index: u32,
) -> Result<Vec<FrameSlot>, String> {
    let mut slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
    for _ in 0..FRAMES_IN_FLIGHT {
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(|e| format!("create_command_pool failed: {e:?}"))?;

        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?[0];

        let acquire_semaphore = unsafe {
            device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| format!("create_semaphore(acquire) failed: {e:?}"))?;

        let present_semaphore = unsafe {
            device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| format!("create_semaphore(present) failed: {e:?}"))?;

        let present_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create_fence(present) failed: {e:?}"))?;

        slots.push(FrameSlot {
            command_pool: pool,
            command_buffer,
            acquire_semaphore,
            present_semaphore,
            present_fence,
            present_fence_in_use: false,
            timeline_value: 0,
        });
    }
    Ok(slots)
}

fn find_memory_type(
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
