// Vulkan 1.4 UI Fragment Shader — Anti-Aliased SDF Rounded Rects + ResourceHeapEXT Glyph Atlas

struct UiQuad
{
    float4 rect;
    float4 uv_rect;
    float4 color;
    float4 border_color;
    float4 params;
};

struct UiPushConstants
{
    UiQuad* quads;
    float2 screen_size;
    uint atlas_tex_idx;
    uint sampler_idx;
};

[[vk::push_constant]]
UiPushConstants pc;

struct UiVertOut
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float2 local_px : TEXCOORD0;
    [[vk::location(1)]] float2 size_px : TEXCOORD1;
    [[vk::location(2)]] float2 uv : TEXCOORD2;
    [[vk::location(3)]] float4 color : COLOR0;
    [[vk::location(4)]] float4 border_color : COLOR1;
    [[vk::location(5)]] float4 params : TEXCOORD3;
};

float sd_rounded_box(float2 p, float2 half_size, float radius)
{
    float r = min(radius, min(half_size.x, half_size.y));
    float2 q = abs(p) - half_size + float2(r, r);
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

[shader("fragment")]
float4 main(UiVertOut input) : SV_Target0
{
    float kind = input.params.z;

    if (kind > 0.5)
    {
        // Text glyph quad: sample R8_UNORM coverage from separate ResourceHeapEXT + SamplerHeapEXT
        DescriptorHandle<Texture2D> atlas =
            DescriptorHandle<Texture2D>(uint2(pc.atlas_tex_idx, 0));
        DescriptorHandle<SamplerState> samp =
            DescriptorHandle<SamplerState>(uint2(pc.sampler_idx, 0));
        float cov = atlas.Sample(samp, input.uv).r;
        float alpha = cov * input.color.a;
        if (alpha < 0.004)
        {
            discard;
        }
        return float4(input.color.rgb, alpha);
    }

    // Anti-aliased SDF rounded rectangle + optional border
    float2 half_size = input.size_px * 0.5;
    float2 p = input.local_px - half_size;
    float dist = sd_rounded_box(p, half_size, input.params.x);
    float aa = max(fwidth(dist), 0.75);
    float outer_alpha = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, dist);
    if (outer_alpha < 0.004)
    {
        discard;
    }

    float border_w = input.params.y;
    float4 col = input.color;
    if (border_w > 0.0 && input.border_color.a > 0.0)
    {
        float border_mask = smoothstep(-border_w - aa * 0.5, -border_w + aa * 0.5, dist);
        col = lerp(input.color, input.border_color, border_mask * input.border_color.a);
    }

    return float4(col.rgb, col.a * outer_alpha);
}
