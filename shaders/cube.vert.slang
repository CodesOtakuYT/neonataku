// Adapted from MaterialX 1.39.6 OpenPBR Slang vertex shader (materials/generated/open_pbr_cube.vert.slang)
// for Neonataku's Vulkan 1.4 architecture:
//   - Programmable vertex pulling directly from ResourceHeapEXT via native Slang DescriptorHandle<T>
//     (compiled with -capability spvDescriptorHeapEXT -> SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers)
//   - Transforms & heap indices pushed inline via vkCmdPushDataEXT (no UBO, no VkPipelineLayout, no descriptor mapping)
//   - Full world-space TBN frame (normal, tangent, bitangent) for MaterialX OpenPBR normalmap & GGX

struct Vertex
{
    float3 position;
    float _pad0;
    float3 normal;
    float _pad1;
    float3 tangent;
    float _pad2;
    float2 uv;
    float2 _pad3;
    float4 color;
};

struct FrameConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float time;
    uint vertex_desc_idx;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
FrameConstants pc;

struct VertexData
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 normalWorld : NORMAL0;
    [[vk::location(1)]] float3 tangentWorld : TANGENT0;
    [[vk::location(2)]] float3 bitangentWorld : BINORMAL0;
    [[vk::location(3)]] float3 positionWorld : POSITION1;
    [[vk::location(4)]] float2 texcoord_0 : TEXCOORD0;
    [[vk::location(5)]] float3 color : COLOR0;
};

[shader("vertex")]
VertexData main(uint vertexIndex : SV_VertexID)
{
    DescriptorHandle<StructuredBuffer<Vertex>> vertexBuf =
        DescriptorHandle<StructuredBuffer<Vertex>>(uint2(pc.vertex_desc_idx, 0));
    Vertex v = (*vertexBuf)[vertexIndex];

    float4 h_pos_world = mul(pc.model, float4(v.position, 1.0));
    float3x3 normal_mat = (float3x3)pc.model;

    VertexData out_vd;
    out_vd.SV_Position = mul(pc.mvp, float4(v.position, 1.0));
    out_vd.normalWorld = normalize(mul(normal_mat, v.normal));
    out_vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
    out_vd.bitangentWorld = cross(out_vd.normalWorld, out_vd.tangentWorld);
    out_vd.positionWorld = h_pos_world.xyz;
    out_vd.texcoord_0 = v.uv;
    out_vd.color = v.color.rgb;
    return out_vd;
}
