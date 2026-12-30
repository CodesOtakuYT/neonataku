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
const _: () = assert!(mem::size_of::<SceneGlobals>() == 288);

#[inline]
pub(super) fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        value
    } else {
        (value + alignment - 1) & !(alignment - 1)
    }
}

