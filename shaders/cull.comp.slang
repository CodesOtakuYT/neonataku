// Vulkan 1.4 100% GPU-Driven Compute Kinematics + Frustum Culling + LOD Selection Shader
// - ZERO per-frame CPU instance math or buffer uploads (O(1) CPU cost from 256 to 16,384+ objects!)
// - Writes per-draw payload (`DrawData`) + ultra-lean 48-byte `DgcMeshDrawCommand` (16 B PUSH_DATA!)
//   directly into DEVICE_LOCAL VRAM using lock-free warp ballot compaction

struct MeshAsset
{
    uint meshlet_offset;
    uint meshlet_count;
    uint _pad0;
    uint _pad1;
    float4 bound_center_radius;
};

struct OrbitSeed
{
    float4 orbit_params;     // x=radius, y=orbit_speed, z=initial_angle, w=vertical_amp
    float4 transform_params; // x=base_y, y=scale, z=spin_y, w=spin_x
    float4 tint_roughness;   // rgb=albedo tint, w=roughness scale
    float4 material_mesh;    // x=metal_bias, y=coat_scale, z=mesh_family (0..3), w=shader_idx (2|3)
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
    uint _pad0;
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
    uint64_t globals_bda;
};

[[vk::push_constant]]
CullPushConstants pc;

float4x4 build_trs(float3 pos, float rx, float ry, float s)
{
    float sy = sin(ry), cy = cos(ry);
    float sx = sin(rx), cx = cos(rx);

    float3 c0 = float3(cy, 0.0, -sy) * s;
    float3 c1 = float3(sy * sx, cx, cy * sx) * s;
    float3 c2 = float3(sy * cx, -sx, cy * cx) * s;

    return float4x4(
        c0.x, c1.x, c2.x, pos.x,
        c0.y, c1.y, c2.y, pos.y,
        c0.z, c1.z, c2.z, pos.z,
        0.0,  0.0,  0.0,  1.0
    );
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint gid : SV_DispatchThreadID)
{
    SceneGlobals g = *pc.globals;

    bool visible = false;
    OrbitSeed seed = (OrbitSeed)0;
    MeshAsset mesh = (MeshAsset)0;
    float4x4 model = float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
    uint shader_idx = 2u;

    if (gid < g.instance_count)
    {
        seed = g.seeds[gid];
        float t = g.camera_pos_time.w;

        float radius = seed.orbit_params.x;
        float angle = seed.orbit_params.z + t * seed.orbit_params.y;
        float y = seed.transform_params.x + sin(angle * 2.0 + t * 0.55) * seed.orbit_params.w;
        float3 pos = float3(cos(angle) * radius, y, sin(angle) * radius);

        float scale = seed.transform_params.y;
        float ry = t * seed.transform_params.z + seed.orbit_params.z;
        float rx = 0.35 + t * seed.transform_params.w + seed.orbit_params.z * 0.7;
        model = build_trs(pos, rx, ry, scale);

        uint family = uint(seed.material_mesh.z + 0.5);
        uint lod0_idx = family * 2u;
        MeshAsset lod0 = g.meshes[lod0_idx];

        float3 world_center = mul(model, float4(lod0.bound_center_radius.xyz, 1.0)).xyz;
        float world_radius = lod0.bound_center_radius.w * scale;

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

        if (visible)
        {
            float cam_dist = length(world_center - g.camera_pos_time.xyz);
            float projected = world_radius / max(cam_dist, 0.25);
            uint chosen_mesh = (gid == 0u || projected > 0.055) ? lod0_idx : (lod0_idx + 1u);
            mesh = g.meshes[chosen_mesh];
            shader_idx = uint(seed.material_mesh.w + 0.5);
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
        if (out_idx < g.instance_count)
        {
            DrawData dd;
            dd.mvp = mul(g.view_proj, model);
            dd.model = model;
            dd.tint_roughness = seed.tint_roughness;
            dd.metal_params = float4(seed.material_mesh.x, seed.material_mesh.y, 0.0, 0.0);
            dd.meshlet_offset = mesh.meshlet_offset;
            dd.meshlet_count = mesh.meshlet_count;
            dd.instance_id = gid;
            dd._pad0 = 0u;
            g.out_draw_data[out_idx] = dd;

            DgcMeshDrawCommand cmd;
            cmd.frag_shader_idx = (g.forced_shader_idx != 0u) ? g.forced_shader_idx : shader_idx;
            cmd.task_shader_idx = 0u;
            cmd.mesh_shader_idx = 1u;
            cmd._pad_exec = 0u;
            cmd.draw_data_bda = uint64_t(&g.out_draw_data[out_idx]);
            cmd.globals_bda = pc.globals_bda;
            cmd.dispatch_x = (mesh.meshlet_count + 31u) / 32u;
            cmd.dispatch_y = 1u;
            cmd.dispatch_z = 1u;
            cmd._pad_end = 0u;

            g.out_cmds[out_idx] = cmd;
        }
    }
}
