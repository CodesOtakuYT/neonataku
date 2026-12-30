// Vulkan 1.4 Fullscreen-Triangle HDR Skybox Vertex Shader (Reverse-Z z = 0.0, Zero Vertex Buffers)

struct SkyPushConstants
{
    float4 cam_forward; // xyz = forward, w = tan(fov_y * 0.5)
    float4 cam_right;   // xyz = right, w = aspect
    float4 cam_up;      // xyz = up, w = unused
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

[shader("vertex")]
SkyVertOut main(uint vid : SV_VertexID)
{
    // Fullscreen triangle in NDC (-1..3) at Reverse-Z infinite far plane (z = 0.0)
    float2 uv = float2((vid << 1) & 2, vid & 2);
    float2 ndc = uv * 2.0 - 1.0;

    float tan_half_fov = pc.cam_forward.w;
    float aspect = pc.cam_right.w;
    // Vulkan NDC +Y is down, so negate ndc.y for world +Y up
    float3 ray = pc.cam_forward.xyz
               + pc.cam_right.xyz * (ndc.x * aspect * tan_half_fov)
               - pc.cam_up.xyz * (ndc.y * tan_half_fov);

    SkyVertOut o;
    o.SV_Position = float4(ndc, 0.0, 1.0);
    o.ray_dir = ray;
    return o;
}
