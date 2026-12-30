// Vulkan 1.4 Meshlet & Normal Inspector Fragment Shader (IndirectExecutionSetEXT slot 4)

#include "common.slang"

[[vk::push_constant]]
DrawRefPushData pc;

float3 hash_color(uint id)
{
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float3 c = float3(
        float((h) & 255u),
        float((h >> 8u) & 255u),
        float((h >> 16u) & 255u)) / 255.0;
    return lerp(float3(0.22, 0.24, 0.28), c, 0.82);
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    SceneGlobals g = *pc.globals;

    float3 N = normalize(vd.normalWorld);
    float3 V = normalize(g.camera_pos_time.xyz - vd.positionWorld);
    float3 L = normalize(float3(0.55, 0.72, 0.82));

    if (g.debug_mode == 2u)
    {
        float3 n_col = N * 0.5 + 0.5;
        return float4(n_col * n_col, 1.0);
    }

    uint key = vd.meshlet_id * 1664525u + vd.instance_id * 1013904223u + 17u;
    float3 cluster_col = hash_color(key);
    float ndotl = dot(N, L) * 0.5 + 0.5;
    float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0) * 0.25;
    float3 shaded = cluster_col * (0.28 + 0.72 * ndotl) + float3(rim);
    return float4(shaded * shaded, 1.0);
}
