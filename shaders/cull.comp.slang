// Vulkan 1.4 GPU-Driven Compute Culling Shader — compiled natively by Slang to SPIR-V 1.6
// - Reads SceneGlobals, InstanceData[], and MeshAsset[] via raw 64-bit PhysicalStorageBuffer BDA
// - Frustum-culls every instance against 6 Reverse-Z frustum planes on the GPU
// - Performs lock-free warp ballot compaction (WavePrefixCountBits / WaveActiveCountBits +
//   one InterlockedAdd per 32-thread wave)
// - Emits complete VK_EXT_device_generated_commands sequences (EXECUTION_SET + PUSH_DATA +
//   DRAW_MESH_TASKS) directly into device-local memory AND writes sequence_count_address!

struct MeshAsset
{
    uint meshlet_offset;
    uint meshlet_count;
    uint _pad0;
    uint _pad1;
    float4 bound_center_radius;
};

struct InstanceData
{
    column_major float4x4 model;
    float4 tint_roughness;
    float4 metal_params;
    uint mesh_index;
    uint shader_index;
    uint instance_id;
    uint _pad;
};

struct DrawPushConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 camera_pos_time;
    float4 tint_roughness;
    float4 metal_params;
    uint64_t vertices_bda;
    uint64_t meshlets_bda;
    uint64_t meshlet_verts_bda;
    uint64_t meshlet_tris_bda;
    uint meshlet_offset;
    uint meshlet_count;
    uint instance_id;
    uint debug_mode;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
};

struct DgcMeshDrawCommand
{
    uint frag_shader_idx;
    uint task_shader_idx;
    uint mesh_shader_idx;
    uint _pad_exec;
    DrawPushConstants push_data;
    uint dispatch_x;
    uint dispatch_y;
    uint dispatch_z;
    uint _pad_end;
};

struct SceneGlobals
{
    column_major float4x4 view_proj;
    float4 frustum_planes[6];
    float4 camera_pos_time;
    InstanceData* instances;
    MeshAsset* meshes;
    DgcMeshDrawCommand* out_cmds;
    uint* out_draw_count;
    uint64_t vertices_bda;
    uint64_t meshlets_bda;
    uint64_t meshlet_verts_bda;
    uint64_t meshlet_tris_bda;
    uint instance_count;
    uint forced_shader_idx;
    uint debug_mode;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
    uint _pad0;
};

struct CullPushConstants
{
    SceneGlobals* globals;
    uint64_t _pad;
};

[[vk::push_constant]]
CullPushConstants pc;

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint gid : SV_DispatchThreadID)
{
    SceneGlobals g = *pc.globals;

    bool visible = false;
    InstanceData inst = (InstanceData)0;
    MeshAsset mesh = (MeshAsset)0;

    if (gid < g.instance_count)
    {
        inst = g.instances[gid];
        mesh = g.meshes[inst.mesh_index];

        // Transform object-space bounding sphere to world space (accounts for arbitrary scale).
        float3 world_center = mul(inst.model, float4(mesh.bound_center_radius.xyz, 1.0)).xyz;
        float sx = length(float3(inst.model[0][0], inst.model[1][0], inst.model[2][0]));
        float sy = length(float3(inst.model[0][1], inst.model[1][1], inst.model[2][1]));
        float sz = length(float3(inst.model[0][2], inst.model[1][2], inst.model[2][2]));
        float max_scale = max(sx, max(sy, sz));
        float world_radius = mesh.bound_center_radius.w * max_scale;

        visible = true;
        [unroll]
        for (int p = 0; p < 6; ++p)
        {
            float dist = dot(g.frustum_planes[p].xyz, world_center) + g.frustum_planes[p].w;
            if (dist < -world_radius)
            {
                visible = false;
            }
        }
    }

    // Lock-free warp ballot compaction: at most 1 atomic per 32 instances!
    uint lane_offset = WavePrefixCountBits(visible);
    uint wave_total = WaveActiveCountBits(visible);
    uint wave_base = 0;
    if (WaveIsFirstLane() && wave_total > 0)
    {
        InterlockedAdd(*g.out_draw_count, wave_total, wave_base);
    }
    wave_base = WaveReadLaneFirst(wave_base);

    if (visible)
    {
        uint out_idx = wave_base + lane_offset;

        DgcMeshDrawCommand cmd;
        // Canonical Vulkan shader stage bit order for FRAGMENT(0x10) | TASK_EXT(0x40) | MESH_EXT(0x80):
        //   [0] = FRAGMENT slot (2 = OpenPBR, 3 = Holo, 4 = Debug)
        //   [1] = TASK_EXT slot (0)
        //   [2] = MESH_EXT slot (1)
        cmd.frag_shader_idx = (g.forced_shader_idx != 0) ? g.forced_shader_idx : inst.shader_index;
        cmd.task_shader_idx = 0;
        cmd.mesh_shader_idx = 1;
        cmd._pad_exec = 0;

        cmd.push_data.mvp = mul(g.view_proj, inst.model);
        cmd.push_data.model = inst.model;
        cmd.push_data.camera_pos_time = g.camera_pos_time;
        cmd.push_data.tint_roughness = inst.tint_roughness;
        cmd.push_data.metal_params = inst.metal_params;
        cmd.push_data.vertices_bda = g.vertices_bda;
        cmd.push_data.meshlets_bda = g.meshlets_bda;
        cmd.push_data.meshlet_verts_bda = g.meshlet_verts_bda;
        cmd.push_data.meshlet_tris_bda = g.meshlet_tris_bda;
        cmd.push_data.meshlet_offset = mesh.meshlet_offset;
        cmd.push_data.meshlet_count = mesh.meshlet_count;
        cmd.push_data.instance_id = inst.instance_id;
        cmd.push_data.debug_mode = g.debug_mode;
        cmd.push_data.albedo_desc_idx = g.albedo_desc_idx;
        cmd.push_data.arm_desc_idx = g.arm_desc_idx;
        cmd.push_data.normal_desc_idx = g.normal_desc_idx;
        cmd.push_data.sampler_desc_idx = g.sampler_desc_idx;

        cmd.dispatch_x = (mesh.meshlet_count + 31u) / 32u;
        cmd.dispatch_y = 1u;
        cmd.dispatch_z = 1u;
        cmd._pad_end = 0u;

        g.out_cmds[out_idx] = cmd;
    }
}
