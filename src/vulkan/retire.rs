use vk14::ash::{Device, vk};

use super::swapchain::{DepthTarget, destroy_depth_target};

/// Concrete Vulkan resources queued for deferred destruction once the GPU
/// timeline semaphore reaches or exceeds their retirement value.
#[allow(dead_code)]
pub(super) enum GpuGarbage {
    Buffer(vk::Buffer),
    Image(vk::Image),
    ImageView(vk::ImageView),
    Memory(vk::DeviceMemory),
    Fence(vk::Fence),
    Semaphore(vk::Semaphore),
    DepthTarget(DepthTarget),
}

/// Zero-lock-in timeline-stamped deferred deletion queue.
///
/// Active resources remain plain, concrete Vulkan handles. Whenever a resource
/// is replaced mid-flight (e.g., depth target on resize, hot-reloaded shader,
/// or swapped scene), push `(timeline_counter, GpuGarbage::...)` here and call
/// `collect(device, completed_timeline)` once per frame.
#[derive(Default)]
pub(super) struct RetireQueue {
    entries: Vec<(u64, GpuGarbage)>,
}

impl RetireQueue {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(super) fn push(&mut self, retire_at_timeline: u64, garbage: GpuGarbage) {
        self.entries.push((retire_at_timeline, garbage));
    }

    pub(super) unsafe fn collect(&mut self, device: &Device, completed_timeline: u64) {
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].0 <= completed_timeline {
                let (_, garbage) = self.entries.swap_remove(i);
                unsafe { destroy_garbage(device, garbage) };
            } else {
                i += 1;
            }
        }
    }

    pub(super) unsafe fn drain_all(&mut self, device: &Device) {
        for (_, garbage) in self.entries.drain(..) {
            unsafe { destroy_garbage(device, garbage) };
        }
    }
}

unsafe fn destroy_garbage(device: &Device, garbage: GpuGarbage) {
    unsafe {
        match garbage {
            GpuGarbage::Buffer(b) => device.destroy_buffer(b, None),
            GpuGarbage::Image(img) => device.destroy_image(img, None),
            GpuGarbage::ImageView(v) => device.destroy_image_view(v, None),
            GpuGarbage::Memory(m) => device.free_memory(m, None),
            GpuGarbage::Fence(f) => device.destroy_fence(f, None),
            GpuGarbage::Semaphore(s) => device.destroy_semaphore(s, None),
            GpuGarbage::DepthTarget(d) => destroy_depth_target(device, &d),
        }
    }
}
