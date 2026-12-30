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

[shader("fragment")]
float4 main(SkyVertOut input) : SV_Target0
{
    float3 dir = normalize(input.ray_dir);
    DescriptorHandle<TextureCube> env_cube =
        DescriptorHandle<TextureCube>(uint2(pc.env_cubemap_idx, 0));
    DescriptorHandle<SamplerState> samp =
        DescriptorHandle<SamplerState>(uint2(pc.sampler_idx, 0));

    float3 hdr = env_cube.SampleLevel(samp, dir, 0.0).rgb;
    float3 mapped = aces_tonemap(hdr * 0.95);
    return float4(mapped, 1.0);
}
