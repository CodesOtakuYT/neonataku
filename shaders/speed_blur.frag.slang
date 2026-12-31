// Vulkan 1.4 Supersonic Radial Corner Motion-Blur & Chromatic Warp Post-Processing Shader
// Runs ONLY when boosting/speeding (speed_warp > 0.01): center stays 100% razor-sharp,
// corners streak radially outward with subtle RGB chromatic fringe!

struct SpeedBlurPushConstants
{
    uint src_tex_idx;
    uint sampler_idx;
    float speed_warp; // 0.0..1.0
    float aspect;
};

[[vk::push_constant]]
SpeedBlurPushConstants pc;

struct SkyVertOut
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 ray_dir : TEXCOORD0;
};

[shader("fragment")]
float4 main(SkyVertOut input) : SV_Target0
{
    DescriptorHandle<Texture2D> srcTex = DescriptorHandle<Texture2D>(uint2(pc.src_tex_idx, 0));
    DescriptorHandle<SamplerState> samp = DescriptorHandle<SamplerState>(uint2(pc.sampler_idx, 0));

    uint tex_w, tex_h;
    srcTex.GetDimensions(tex_w, tex_h);
    float2 uv = input.SV_Position.xy / float2(tex_w, tex_h);

    float2 delta = uv - float2(0.5, 0.5);
    float r = length(delta * float2(pc.aspect, 1.0));
    // Center (r < 0.30) is 100% sharp; corners & outer edges blur radially outward!
    float corner_mask = smoothstep(0.28, 0.85, r) * pc.speed_warp;

    if (corner_mask < 0.002)
    {
        return srcTex.Sample(*samp, uv);
    }

    float2 dir = delta * (0.042 * corner_mask);
    float3 acc = float3(0.0, 0.0, 0.0);
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        float t = float(i) / 7.0;
        float2 sample_uv = saturate(uv - dir * t);
        // Subtle chromatic fringe at extreme corners
        float2 ca = dir * (0.14 * t);
        float r_ch = srcTex.Sample(*samp, saturate(sample_uv + ca)).r;
        float g_ch = srcTex.Sample(*samp, sample_uv).g;
        float b_ch = srcTex.Sample(*samp, saturate(sample_uv - ca)).b;
        acc += float3(r_ch, g_ch, b_ch);
    }
    float3 col = acc * (1.0 / 8.0);
    // Subtle aerodynamic vignette
    col *= 1.0 - corner_mask * 0.14;
    return float4(col, 1.0);
}
