// Vulkan 1.4 HDR Skybox Fragment Shader — Samples ResourceHeapEXT HDR TextureCube + ACES Filmic

struct SkyPushConstants
{
    float4 cam_forward;
    float4 cam_right;
    float4 cam_up;
    uint env_cubemap_idx;
    uint sampler_idx;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
SkyPushConstants pc;

struct SkyVertOut
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 ray_dir : TEXCOORD0;
};

float3 aces_tonemap(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 hash33(float3 p3)
{
    p3 = frac(p3 * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return frac((p3.xxy + p3.yxx) * p3.zyx);
}

float3 eval_space_sky(float3 dir)
{
    // Deep-space void + subtle Milky Way galactic band
    float band = exp(-abs(dot(dir, normalize(float3(0.35, 0.85, -0.38)))) * 6.5);
    float3 col = float3(0.002, 0.003, 0.007) + float3(0.012, 0.016, 0.028) * band;

    // 2-octave pinpoint 3D starfield (blue-white, pure white, and warm gold stars)
    [unroll]
    for (int layer = 0; layer < 2; ++layer)
    {
        float scale = (layer == 0) ? 160.0 : 320.0;
        float3 p = dir * scale;
        float3 cell = floor(p);
        float3 f = frac(p) - 0.5;
        float3 h = hash33(cell + float(layer) * 19.3);
        if (h.x > ((layer == 0) ? 0.965 : 0.978))
        {
            float3 off = (h - 0.5) * 0.65;
            float d = length(f - off);
            float star = smoothstep(0.14, 0.01, d) * ((layer == 0) ? 1.8 : 0.9);
            float3 tint = lerp(float3(0.75, 0.86, 1.0), float3(1.0, 0.92, 0.78), h.y);
            col += tint * star;
        }
    }

    // Blazing physical Sun disk + soft Mie solar corona aligned with planet sun_dir
    float3 sun_dir = normalize(float3(0.42, 0.82, 0.38));
    float cos_sun = max(dot(dir, sun_dir), 0.0);
    float sun_disk = smoothstep(0.9992, 0.9997, cos_sun);
    float sun_corona = pow(cos_sun, 420.0) * 1.4 + pow(cos_sun, 24.0) * 0.14;
    col += float3(1.0, 0.95, 0.84) * (sun_disk * 14.0 + sun_corona);
    return col;
}

[shader("fragment")]
float4 main(SkyVertOut input) : SV_Target0
{
    float3 dir = normalize(input.ray_dir);
    float space_blend = asfloat(pc._pad0);

    DescriptorHandle<TextureCube> env_cube =
        DescriptorHandle<TextureCube>(uint2(pc.env_cubemap_idx, 0));
    DescriptorHandle<SamplerState> samp =
        DescriptorHandle<SamplerState>(uint2(pc.sampler_idx, 0));

    float3 hdr = env_cube.SampleLevel(samp, dir, 0.0).rgb * 0.55;
    float3 space_col = eval_space_sky(dir);
    float3 final_hdr = lerp(hdr, space_col, saturate(space_blend));
    float3 mapped = aces_tonemap(final_hdr);
    return float4(mapped, 1.0);
}
