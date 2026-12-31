use std::mem;

use bytemuck::{Pod, Zeroable};

use crate::math::Mat4;
use crate::mesh::{MaterialGpu, MeshAsset, Meshlet, OrbitSeed, Vertex};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DrawData {
    pub(super) mvp: Mat4,
    pub(super) model: Mat4,
    pub(super) tint_roughness: [f32; 4],
    pub(super) metal_params: [f32; 4],
    pub(super) meshlet_offset: u32,
    pub(super) meshlet_count: u32,
    pub(super) instance_id: u32,
    pub(super) _pad0: u32,
}

/// Ultra-lean 48-byte GPU-generated indirect command sequence written by `cull.comp.slang` into
/// `DEVICE_LOCAL` VRAM (15x less push-data than 240 B inline constants!):
///   Token 0 (`EXECUTION_SET`, offset 0):     binds `[FRAGMENT, TASK_EXT, MESH_EXT]` shader objects
///   Token 1 (`PUSH_DATA`, offset 16):        updates 16 B (`DrawData*`, `SceneGlobals*`) BDA pair
///   Token 2 (`DRAW_MESH_TASKS`, offset 32):  dispatches `Task -> Mesh -> Fragment` workgroups
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DgcMeshDrawCommand {
    pub(super) frag_shader_idx: u32,
    pub(super) task_shader_idx: u32,
    pub(super) mesh_shader_idx: u32,
    pub(super) _pad_exec: u32,
    pub(super) draw_data_bda: u64,
    pub(super) globals_bda: u64,
    pub(super) dispatch: [u32; 3],
    pub(super) _pad_end: u32,
}

pub(super) const MAX_POINT_LIGHTS: usize = 64;
pub(super) const CLUSTER_COUNT: usize = 16 * 9 * 24;
pub(super) const MAX_CLUSTER_INDICES: usize = CLUSTER_COUNT * 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct PointLightGpu {
    pub(super) pos_radius: [f32; 4],
    pub(super) color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ClusterCell {
    pub(super) offset: u32,
    pub(super) count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ClusterPushConstants {
    pub(super) inv_proj: Mat4,
    pub(super) view: Mat4,
    pub(super) lights_bda: u64,
    pub(super) clusters_bda: u64,
    pub(super) cluster_indices_bda: u64,
    pub(super) global_counter_bda: u64,
    pub(super) light_count: u32,
    pub(super) time: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SceneGlobals {
    pub(super) view_proj: Mat4,
    pub(super) frustum_planes: [[f32; 4]; 6],
    pub(super) camera_pos_time: [f32; 4],
    pub(super) instances_bda: u64,
    pub(super) meshes_bda: u64,
    pub(super) out_cmds_bda: u64,
    pub(super) out_draw_count_bda: u64,
    pub(super) out_draw_data_bda: u64,
    pub(super) materials_bda: u64,
    pub(super) vertices_bda: u64,
    pub(super) meshlets_bda: u64,
    pub(super) meshlet_verts_bda: u64,
    pub(super) meshlet_tris_bda: u64,
    pub(super) instance_count: u32,
    pub(super) forced_shader_idx: u32,
    pub(super) debug_mode: u32,
    pub(super) sampler_desc_idx: u32,
    pub(super) env_cubemap_idx: u32,
    pub(super) brdf_lut_idx: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) lights_bda: u64,
    pub(super) clusters_bda: u64,
    pub(super) cluster_indices_bda: u64,
    pub(super) light_count: u32,
    pub(super) _pad2: u32,
    pub(super) screen_size_near_far: [f32; 4],
    pub(super) cam_forward_pad: [f32; 4],
    pub(super) ocean_disp_bda: u64,
    pub(super) ocean_norm_bda: u64,
    pub(super) plane_model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OceanFftPushConstants {
    pub(super) ping_bda: u64,
    pub(super) disp_bda: u64,
    pub(super) norm_bda: u64,
    pub(super) time: f32,
    pub(super) pass_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct CullPushConstants {
    pub(super) globals_bda: u64,
    pub(super) globals_bda_copy: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct UiPushConstants {
    pub(super) quads_bda: u64,
    pub(super) screen_w: f32,
    pub(super) screen_h: f32,
    pub(super) atlas_tex_idx: u32,
    pub(super) sampler_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SkyPushConstants {
    pub(super) cam_forward: [f32; 4],
    pub(super) cam_right: [f32; 4],
    pub(super) cam_up: [f32; 4],
    pub(super) env_cubemap_idx: u32,
    pub(super) sampler_idx: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CloudPushConstants {
    pub(super) cam_forward: [f32; 4],
    pub(super) cam_right: [f32; 4],
    pub(super) cam_up: [f32; 4],
    pub(super) cam_pos_time: [f32; 4],
    pub(super) cloud_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SpeedBlurPushConstants {
    pub(super) src_tex_idx: u32,
    pub(super) sampler_idx: u32,
    pub(super) speed_warp: f32,
    pub(super) aspect: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct HiZPushConstants {
    pub(super) src_tex_idx: u32,
    pub(super) dst_img_idx: u32,
    pub(super) src_width: u32,
    pub(super) src_height: u32,
    pub(super) dst_width: u32,
    pub(super) dst_height: u32,
    pub(super) sampler_idx: u32,
    pub(super) _pad0: u32,
}

// Compile-time layout guarantees matching Slang `-fvk-use-scalar-layout` byte-for-byte.
const _: () = assert!(mem::size_of::<Vertex>() == 80);
const _: () = assert!(mem::size_of::<Meshlet>() == 64);
const _: () = assert!(mem::size_of::<MeshAsset>() == 32);
const _: () = assert!(mem::size_of::<MaterialGpu>() == 64);
const _: () = assert!(mem::size_of::<OrbitSeed>() == 64);
const _: () = assert!(mem::size_of::<DrawData>() == 176);
const _: () = assert!(mem::size_of::<DgcMeshDrawCommand>() == 48);
const _: () = assert!(mem::offset_of!(DgcMeshDrawCommand, draw_data_bda) == 16);
const _: () = assert!(mem::offset_of!(DgcMeshDrawCommand, dispatch) == 32);
const _: () = assert!(mem::size_of::<SceneGlobals>() == 432);
const _: () = assert!(mem::size_of::<PointLightGpu>() == 32);
const _: () = assert!(mem::size_of::<ClusterCell>() == 8);

#[inline]
pub(super) fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        value
    } else {
        (value + alignment - 1) & !(alignment - 1)
    }
}

