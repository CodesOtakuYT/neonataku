// Vulkan 1.4 Task (Amplification) Shader — compiled natively by Slang to SPIR-V 1.6
// - Reads per-meshlet bounding spheres & normal cones directly via raw 64-bit BDA (Meshlet*)
// - Performs BOTH per-meshlet frustum culling (from pc.mvp) AND exact backface cone culling
//   using dynamic orbit camera position (pc.camera_pos_time.xyz)
// - Compacts surviving meshlets lock-free via WavePrefixCountBits / WaveActiveCountBits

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

struct DrawPushConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 camera_pos_time;
    float4 tint_roughness;
    float4 metal_params;
    uint64_t vertices_bda;
    Meshlet* meshlets;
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

[[vk::push_constant]]
DrawPushConstants pc;

struct TaskPayload
{
    uint meshlet_indices[32];
};

groupshared TaskPayload s_payload;

bool frustum_cull_object_sphere(float3 center, float radius)
{
    // Extract object-space Reverse-Z frustum planes directly from rows of pc.mvp
    float4 r0 = float4(pc.mvp[0][0], pc.mvp[0][1], pc.mvp[0][2], pc.mvp[0][3]);
    float4 r1 = float4(pc.mvp[1][0], pc.mvp[1][1], pc.mvp[1][2], pc.mvp[1][3]);
    float4 r2 = float4(pc.mvp[2][0], pc.mvp[2][1], pc.mvp[2][2], pc.mvp[2][3]);
    float4 r3 = float4(pc.mvp[3][0], pc.mvp[3][1], pc.mvp[3][2], pc.mvp[3][3]);

    float4 planes[5] = {
        r3 + r0, // Left
        r3 - r0, // Right
        r3 + r1, // Bottom
        r3 - r1, // Top
        r3 - r2  // Near (Reverse-Z: z <= w)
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
    bool visible = false;
    uint global_meshlet_id = pc.meshlet_offset + gid;

    if (gid < pc.meshlet_count)
    {
        Meshlet m = pc.meshlets[global_meshlet_id];
        visible = frustum_cull_object_sphere(m.bound_center_radius.xyz, m.bound_center_radius.w);

        if (visible && m.cone_axis_cutoff.w > -1.5)
        {
            float3 apex_world = mul(pc.model, float4(m.cone_apex_pad.xyz, 1.0)).xyz;
            float3 cone_axis_world = normalize(mul((float3x3)pc.model, m.cone_axis_cutoff.xyz));
            float3 to_cam = pc.camera_pos_time.xyz - apex_world;
            float d = length(to_cam);
            if (d > 1e-5)
            {
                visible = dot(cone_axis_world, to_cam / d) >= m.cone_axis_cutoff.w;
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
