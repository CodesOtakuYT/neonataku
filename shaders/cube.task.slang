// Vulkan 1.4 Task (Amplification) Shader — compiled natively by Slang to SPIR-V 1.6
// - Reads Meshlet metadata directly via raw 64-bit PhysicalStorageBuffer BDA pointer (Meshlet*)
// - Performs GPU backface cone-culling per meshlet before launching any Mesh Shader workgroup
// - Uses lock-free warp ballot compaction (WaveActiveCountBits / WavePrefixCountBits)

struct Meshlet
{
    uint vertex_offset;
    uint vertex_count;
    uint triangle_offset;
    uint triangle_count;
    float4 bound_center_radius;
    float4 cone_axis_cutoff;
};

struct FrameConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    uint64_t vertices_bda;
    Meshlet* meshlets;
    uint64_t tri_indices_bda;
    uint meshlet_count;
    float time;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
};

[[vk::push_constant]]
FrameConstants pc;

struct TaskPayload
{
    uint meshlet_indices[32];
};

groupshared TaskPayload s_payload;

static const float3 CAMERA_POS = float3(0.0, 0.0, 2.8);

[shader("amplification")]
[numthreads(32, 1, 1)]
void main(uint gid : SV_DispatchThreadID)
{
    bool visible = false;
    if (gid < pc.meshlet_count)
    {
        Meshlet m = pc.meshlets[gid];
        float3 center_world = mul(pc.model, float4(m.bound_center_radius.xyz, 1.0)).xyz;
        float3 cone_axis_world = normalize(mul((float3x3)pc.model, m.cone_axis_cutoff.xyz));
        float3 to_cam = normalize(CAMERA_POS - center_world);
        // Cull strictly back-facing meshlets in GPU task stage before mesh shading
        visible = dot(cone_axis_world, to_cam) >= m.cone_axis_cutoff.w;
    }

    uint out_idx = WavePrefixCountBits(visible);
    if (visible)
    {
        s_payload.meshlet_indices[out_idx] = gid;
    }

    uint surviving = WaveActiveCountBits(visible);
    DispatchMesh(surviving, 1, 1, s_payload);
}
