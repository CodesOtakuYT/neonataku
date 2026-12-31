use std::ffi::CStr;

use jay_ash::{Device, vk};

use crate::observability::GpuObservability;

/// Declarative GPU resource usage for automatic Vulkan 1.4 `Synchronization2` barrier synthesis.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Access {
    TransferWrite,
    ComputeReadWrite,
    DgcPreprocess,
    IndirectMeshDraw,
    ColorAttachmentWrite,
    DepthAttachmentWrite,
    Present,
}

impl Access {
    fn stage_and_mask(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        match self {
            Self::TransferWrite => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            Self::ComputeReadWrite => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            ),
            Self::DgcPreprocess => (
                vk::PipelineStageFlags2::COMMAND_PREPROCESS_EXT,
                vk::AccessFlags2::COMMAND_PREPROCESS_READ_EXT
                    | vk::AccessFlags2::COMMAND_PREPROCESS_WRITE_EXT,
            ),
            Self::IndirectMeshDraw => (
                vk::PipelineStageFlags2::DRAW_INDIRECT
                    | vk::PipelineStageFlags2::TASK_SHADER_EXT
                    | vk::PipelineStageFlags2::MESH_SHADER_EXT
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ,
            ),
            Self::ColorAttachmentWrite => (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            Self::DepthAttachmentWrite => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            Self::Present => (
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::empty(),
            ),
        }
    }
}

/// Thin, zero-overhead Vulkan 1.4 Render Graph recorder.
///
/// Tracks the previous pass's pipeline stage/access and automatically synthesizes
/// `vkCmdPipelineBarrier2` memory & image-layout transitions plus RenderDoc/Nsight debug labels.
pub(super) struct RenderGraph<'a> {
    device: &'a Device,
    obs: &'a GpuObservability,
    cmd: vk::CommandBuffer,
    last_access: Option<Access>,
}

impl<'a> RenderGraph<'a> {
    pub(super) fn new(
        device: &'a Device,
        obs: &'a GpuObservability,
        cmd: vk::CommandBuffer,
    ) -> Self {
        Self {
            device,
            obs,
            cmd,
            last_access: None,
        }
    }

    /// Emits an automatic `vkCmdPipelineBarrier2` memory barrier from the previous pass to `next`.
    pub(super) unsafe fn barrier_to(&mut self, next: Access) {
        if let Some(prev) = self.last_access {
            let (src_stage, src_access) = prev.stage_and_mask();
            let (dst_stage, dst_access) = next.stage_and_mask();
            let mem_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)];
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    self.cmd,
                    &vk::DependencyInfo::default().memory_barriers(&mem_barrier),
                );
            }
        }
        self.last_access = Some(next);
    }

    /// Emits an image layout transition barrier using `Synchronization2`.
    #[allow(dead_code)]
    pub(super) unsafe fn transition_image(
        &self,
        image: vk::Image,
        aspect_mask: vk::ImageAspectFlags,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src: Access,
        dst: Access,
    ) {
        let (src_stage, src_access) = src.stage_and_mask();
        let (dst_stage, dst_access) = dst.stage_and_mask();
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            self.device.cmd_pipeline_barrier2(
                self.cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            );
        }
    }

    /// Records a labeled pass with an automatic incoming memory barrier from the previous pass.
    pub(super) unsafe fn add_pass<F>(
        &mut self,
        name: &CStr,
        color: [f32; 4],
        access: Access,
        record: F,
    ) where
        F: FnOnce(vk::CommandBuffer),
    {
        unsafe {
            self.barrier_to(access);
            self.obs.cmd_begin_label(self.cmd, name, color);
            record(self.cmd);
            self.obs.cmd_end_label(self.cmd);
        }
    }
}
