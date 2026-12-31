// Vulkan 1.4 Reverse-Z Hi-Z Occlusion Pyramid Downsample Compute Shader
// Computes conservative MIN depth per 2x2 footprint (Reverse-Z: 1.0 = near, 0.0 = far).

struct HiZPushConstants
{
    uint src_tex_idx;
    uint dst_img_idx;
    uint src_width;
    uint src_height;
    uint dst_width;
    uint dst_height;
    uint sampler_idx;
    uint _pad0;
};

[[vk::push_constant]]
HiZPushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dst_width || tid.y >= pc.dst_height)
    {
        return;
    }

    DescriptorHandle<Texture2D<float>> srcTex = DescriptorHandle<Texture2D<float>>(uint2(pc.src_tex_idx, 0));
    DescriptorHandle<RWTexture2D<float>> dstImg = DescriptorHandle<RWTexture2D<float>>(uint2(pc.dst_img_idx, 0));

    uint2 base = tid.xy * 2u;
    uint2 max_c = uint2(pc.src_width - 1u, pc.src_height - 1u);
    float d00 = srcTex.Load(int3(min(base + uint2(0, 0), max_c), 0));
    float d10 = srcTex.Load(int3(min(base + uint2(1, 0), max_c), 0));
    float d01 = srcTex.Load(int3(min(base + uint2(0, 1), max_c), 0));
    float d11 = srcTex.Load(int3(min(base + uint2(1, 1), max_c), 0));

    // Conservative Reverse-Z occluder depth = minimum of 2x2 texels (farthest point in footprint)
    dstImg[tid.xy] = min(min(d00, d10), min(d01, d11));
}
