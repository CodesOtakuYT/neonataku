// Neonataku Vulkan 1.4 Shared GPU ABI (Single Source of Truth for Slang Shaders)
// Mirrors `src/vulkan/gpu_types.rs` and `src/mesh.rs` byte-for-byte (scalar layout).

#pragma once

struct Vertex
{
    float3 position;
    float _pad0;
    float3 normal;
    float _pad1;
    float3 tangent;
    float _pad2;
    float2 uv;
    float2 _pad3;
    float4 color;
};

struct Meshlet
{
    uint vertex_offset;
    uint vertex_count;
    uint triangle_offset;
    uint triangle_count;
    float4 bound_center_radius;
    float4 cone_apex_pad;
    float4 cone_axis_cutoff;
};

struct MeshAsset
{
    uint meshlet_offset;
    uint meshlet_count;
    uint _pad0;
    uint _pad1;
    float4 bound_center_radius;
};

struct MaterialGpu
{
    float4 base_color_factor;
    float4 emissive_roughness;
    float4 metallic_coat_normal_ao;
    uint albedo_tex_idx;
    uint mr_tex_idx;
    uint normal_tex_idx;
    uint emissive_ao_packed;
};

struct OrbitSeed
{
    float4 orbit_params;     // x=radius, y=orbit_speed, z=initial_angle, w=vertical_amp
    float4 transform_params; // x=base_y, y=scale, z=spin_y, w=spin_x
    float4 tint_roughness;   // rgb=albedo tint, w=roughness scale
    float4 material_mesh;    // x=material_id, y=asset_lod0_idx, z=has_lod1 (0|1), w=shader_idx (2|3)
};

struct DrawData
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 tint_roughness;
    float4 metal_params;
    uint meshlet_offset;
    uint meshlet_count;
    uint instance_id;
    uint material_id;
};

struct DgcMeshDrawCommand
{
    uint frag_shader_idx;
    uint task_shader_idx;
    uint mesh_shader_idx;
    uint _pad_exec;
    uint64_t draw_data_bda;
    uint64_t globals_bda;
    uint dispatch_x;
    uint dispatch_y;
    uint dispatch_z;
    uint _pad_end;
};

struct PointLightGpu
{
    float4 pos_radius;      // xyz = world position, w = radius
    float4 color_intensity; // rgb = linear color, w = intensity
};

struct ClusterCell
{
    uint offset;
    uint count;
};

struct SceneGlobals
{
    column_major float4x4 view_proj;
    float4 frustum_planes[6];
    float4 camera_pos_time;
    OrbitSeed* seeds;
    MeshAsset* meshes;
    DgcMeshDrawCommand* out_cmds;
    uint* out_draw_count;
    DrawData* out_draw_data;
    MaterialGpu* materials;
    Vertex* vertices;
    Meshlet* meshlets;
    uint* meshlet_verts;
    uint8_t* meshlet_tris;
    uint instance_count;
    uint forced_shader_idx;
    uint debug_mode;
    uint sampler_desc_idx;
    uint env_cubemap_idx;
    uint brdf_lut_idx;
    uint _pad0;
    uint _pad1;
    PointLightGpu* lights;
    ClusterCell* clusters;
    uint* cluster_indices;
    uint light_count;
    uint _pad2;
    float4 screen_size_near_far;
    float4 cam_forward_pad;
    float4* ocean_disp;
    float4* ocean_norm;
    column_major float4x4 plane_model;
};

struct CullPushConstants
{
    SceneGlobals* globals;
    uint64_t globals_bda;
};

struct DrawRefPushData
{
    DrawData* draw;
    SceneGlobals* globals;
};

struct TaskPayload
{
    uint meshlet_indices[32];
};

struct VertexData
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 normalWorld : NORMAL0;
    [[vk::location(1)]] float3 tangentWorld : TANGENT0;
    [[vk::location(2)]] float3 bitangentWorld : BINORMAL0;
    [[vk::location(3)]] float3 positionWorld : POSITION1;
    [[vk::location(4)]] float2 texcoord_0 : TEXCOORD0;
    [[vk::location(5)]] float3 color : COLOR0;
    [[vk::location(6)]] nointerpolation uint meshlet_id : TEXCOORD1;
    [[vk::location(7)]] nointerpolation uint instance_id : TEXCOORD2;
};

// Shared ACES Filmic Tone Mapping Curve (single source of truth across all fragment shaders)
float3 aces_tonemap(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}
