// Vulkan 1.4 Meshlet & Normal Inspector Fragment Shader (IndirectExecutionSetEXT slot 4)
// - Swapped dynamically by GPU Compute Culling + DGC EXECUTION_SET when user presses [M]
// - debug_mode == 1: Distinct per-meshlet cluster colors (64v/124t hardware clusters)
// - debug_mode == 2: World-space Normal & TBN inspection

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

[[vk::push_constant]]
DrawPushConstants pc;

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

float3 hash_color(uint id)
{
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float3 c = float3(
        float((h) & 255u),
        float((h >> 8u) & 255u),
        float((h >> 16u) & 255u)) / 255.0;
    // Boost saturation & avoid dark mud
    return lerp(float3(0.22, 0.24, 0.28), c, 0.82);
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    float3 N = normalize(vd.normalWorld);
    float3 V = normalize(pc.camera_pos_time.xyz - vd.positionWorld);
    float3 L = normalize(float3(0.55, 0.72, 0.82));

    if (pc.debug_mode == 2u)
    {
        // World-space normal visualization (encoded to [0, 1] linear -> sRGB output)
        float3 n_col = N * 0.5 + 0.5;
        return float4(n_col * n_col, 1.0);
    }

    // Meshlet cluster visualization: unique per-(instance, meshlet) hash with crisp half-Lambert shading
    uint key = vd.meshlet_id * 1664525u + vd.instance_id * 1013904223u + 17u;
    float3 cluster_col = hash_color(key);
    float ndotl = dot(N, L) * 0.5 + 0.5;
    float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0) * 0.25;
    float3 shaded = cluster_col * (0.28 + 0.72 * ndotl) + float3(rim);
    return float4(shaded * shaded, 1.0);
}
