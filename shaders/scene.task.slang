// Vulkan 1.4 Task (Amplification) Shader — 16-byte BDA PushData + Per-Meshlet Frustum & Cone Culling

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

struct SceneGlobals
{
    column_major float4x4 view_proj;
    float4 frustum_planes[6];
    float4 camera_pos_time;
    uint64_t seeds_bda;
    uint64_t meshes_bda;
    uint64_t out_cmds_bda;
    uint64_t out_draw_count_bda;
    uint64_t out_draw_data_bda;
    uint64_t vertices_bda;
    Meshlet* meshlets;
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

struct DrawRefPushData
{
    DrawData* draw;
    SceneGlobals* globals;
};

[[vk::push_constant]]
DrawRefPushData pc;

struct TaskPayload
{
    uint meshlet_indices[32];
};

groupshared TaskPayload s_payload;

bool frustum_cull_object_sphere(float4x4 mvp, float3 center, float radius)
{
    float4 r0 = float4(mvp[0][0], mvp[0][1], mvp[0][2], mvp[0][3]);
    float4 r1 = float4(mvp[1][0], mvp[1][1], mvp[1][2], mvp[1][3]);
    float4 r2 = float4(mvp[2][0], mvp[2][1], mvp[2][2], mvp[2][3]);
    float4 r3 = float4(mvp[3][0], mvp[3][1], mvp[3][2], mvp[3][3]);

    float4 planes[5] = {
        r3 + r0,
        r3 - r0,
        r3 + r1,
        r3 - r1,
        r3 - r2
    };

    [unroll]
    for (int i = 0; i < 5; ++i)
    {
        float len = length(planes[i].xyz);
        if (len > 1e-6)
        {
            float dist = (dot(planes[i].xyz, center) + planes[i].w) / len;
            if (dist < -radius)
            {
                return false;
            }
        }
    }
    return true;
}

[shader("amplification")]
[numthreads(32, 1, 1)]
void main(uint gid : SV_DispatchThreadID)
{
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;

    bool visible = false;
    uint global_meshlet_id = d.meshlet_offset + gid;

    if (gid < d.meshlet_count)
    {
        Meshlet m = g.meshlets[global_meshlet_id];
        visible = frustum_cull_object_sphere(d.mvp, m.bound_center_radius.xyz, m.bound_center_radius.w);

        if (visible && m.cone_axis_cutoff.w > -1.5)
        {
            float3 apex_world = mul(d.model, float4(m.cone_apex_pad.xyz, 1.0)).xyz;
            float3 cone_axis_world = normalize(mul((float3x3)d.model, m.cone_axis_cutoff.xyz));
            float3 to_cam = g.camera_pos_time.xyz - apex_world;
            float dist = length(to_cam);
            if (dist > 1e-5)
            {
                visible = dot(cone_axis_world, to_cam / dist) >= m.cone_axis_cutoff.w;
            }
        }
    }

    uint out_idx = WavePrefixCountBits(visible);
    if (visible)
    {
        s_payload.meshlet_indices[out_idx] = global_meshlet_id;
    }

    uint surviving = WaveActiveCountBits(visible);
    DispatchMesh(surviving, 1, 1, s_payload);
}
