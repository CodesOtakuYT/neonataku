// Vulkan 1.4 Holographic Tech-Accent Fragment Shader (IndirectExecutionSetEXT slot 3)
// - Swapped dynamically per-draw on the GPU by VK_EXT_device_generated_commands without CPU loops
// - Samples normal map from bindless ResourceHeapEXT via native Slang DescriptorHandle<T>
// - Renders crisp Fresnel rim glow + animated holographic contour lines + specular highlights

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

float3 aces_filmic(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    float3 N_geom = normalize(vd.normalWorld);
    float3 T_geom = normalize(vd.tangentWorld);
    float3 B_geom = normalize(vd.bitangentWorld);

    DescriptorHandle<Texture2D> normalTex = DescriptorHandle<Texture2D>(uint2(pc.normal_desc_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(pc.sampler_desc_idx, 0));

    float3 n_sample = (*normalTex).Sample(*linearSamp, vd.texcoord_0).rgb * 2.0 - 1.0;
    float3 N = normalize(T_geom * n_sample.x + B_geom * n_sample.y + N_geom * n_sample.z);
    float3 V = normalize(pc.camera_pos_time.xyz - vd.positionWorld);

    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 2.6);

    float t = pc.camera_pos_time.w;
    float scan = 0.5 + 0.5 * sin(vd.positionWorld.y * 18.0 - t * 4.5 + float(vd.instance_id) * 1.1);
    float pulse = 0.72 + 0.28 * sin(t * 2.8 + float(vd.instance_id) * 0.8);

    float3 key_dir = normalize(float3(0.55, 0.72, 0.82));
    float3 H = normalize(key_dir + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0);

    float3 base_tint = pc.tint_roughness.rgb;
    float3 core = base_tint * (0.14 + 0.22 * max(dot(N, key_dir), 0.0));
    float3 rim = lerp(base_tint, float3(0.35, 0.96, 1.0), 0.55) * fresnel * (2.6 * pulse);
    float3 lines = base_tint * pow(scan, 6.0) * (0.55 + 0.95 * fresnel);
    float3 hdr = core + rim + lines + float3(0.85, 0.95, 1.0) * spec * 1.3;

    return float4(aces_filmic(hdr), 1.0);
}
