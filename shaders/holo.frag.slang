// Vulkan 1.4 Holographic Tech-Accent Fragment Shader (IndirectExecutionSetEXT slot 3)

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
    MaterialGpu* materials;
    uint64_t vertices_bda;
    uint64_t meshlets_bda;
    uint64_t meshlet_verts_bda;
    uint64_t meshlet_tris_bda;
    uint instance_count;
    uint forced_shader_idx;
    uint debug_mode;
    uint sampler_desc_idx;
};

struct DrawRefPushData
{
    DrawData* draw;
    SceneGlobals* globals;
};

[[vk::push_constant]]
DrawRefPushData pc;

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
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;

    float3 N_geom = normalize(vd.normalWorld);
    float3 T_geom = normalize(vd.tangentWorld);
    float3 B_geom = normalize(vd.bitangentWorld);

    MaterialGpu mat = g.materials[d.material_id];
    DescriptorHandle<Texture2D> normalTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));

    float3 n_sample = (*normalTex).Sample(*linearSamp, vd.texcoord_0).rgb * 2.0 - 1.0;
    float3 N = normalize(T_geom * n_sample.x + B_geom * n_sample.y + N_geom * n_sample.z);
    float3 V = normalize(g.camera_pos_time.xyz - vd.positionWorld);

    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 2.6);

    float t = g.camera_pos_time.w;
    float scan = 0.5 + 0.5 * sin(vd.positionWorld.y * 18.0 - t * 4.5 + float(vd.instance_id) * 1.1);
    float pulse = 0.72 + 0.28 * sin(t * 2.8 + float(vd.instance_id) * 0.8);

    float3 key_dir = normalize(float3(0.55, 0.72, 0.82));
    float3 H = normalize(key_dir + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0);

    float3 base_tint = d.tint_roughness.rgb;
    float3 core = base_tint * (0.14 + 0.22 * max(dot(N, key_dir), 0.0));
    float3 rim = lerp(base_tint, float3(0.35, 0.96, 1.0), 0.55) * fresnel * (2.6 * pulse);
    float3 lines = base_tint * pow(scan, 6.0) * (0.55 + 0.95 * fresnel);
    float3 hdr = core + rim + lines + float3(0.85, 0.95, 1.0) * spec * 1.3;

    return float4(aces_filmic(hdr), 1.0);
}
