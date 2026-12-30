// Vulkan 1.4 Zero-Vertex-Buffer UI Quad Vertex Shader (Raw 64-bit BDA + Shader Objects)

struct UiQuad
{
    float4 rect;         // x, y, w, h in screen pixels (top-left origin)
    float4 uv_rect;      // u0, v0, u1, v1 in glyph atlas
    float4 color;        // RGBA fill or text color
    float4 border_color; // RGBA border color
    float4 params;       // x=corner_radius, y=border_width, z=kind (0=rect, 1=glyph), w=unused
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

static const float2 CORNERS[6] = {
    float2(0.0, 0.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 1.0),
};

[shader("vertex")]
UiVertOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    UiQuad q = pc.quads[iid];
    float2 c = CORNERS[vid];
    float2 px = q.rect.xy + c * q.rect.zw;

    // Top-left pixel space -> Vulkan NDC (-1..1, +Y down)
    float2 ndc = (px / max(pc.screen_size, float2(1.0, 1.0))) * 2.0 - 1.0;

    UiVertOut o;
    o.SV_Position = float4(ndc, 0.0, 1.0);
    o.local_px = c * q.rect.zw;
    o.size_px = q.rect.zw;
    o.uv = lerp(q.uv_rect.xy, q.uv_rect.zw, c);
    o.color = q.color;
    o.border_color = q.border_color;
    o.params = q.params;
    return o;
}
