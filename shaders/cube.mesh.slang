// Vulkan 1.4 Mesh Shader — compiled natively by Slang to SPIR-V 1.6
// - Zero Input Assembler, zero VkBuffer index binding
// - Pulls Vertex and packed 8-bit triangle indices directly via raw 64-bit BDA pointers
// - Emits world-space TBN frame directly into MaterialX 1.39.6 OpenPBR Fragment Shader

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

struct Meshlet
{
    uint vertex_offset;
    uint vertex_count;
    uint triangle_offset;
    uint triangle_count;
    float4 bound_center_radius;
    float4 cone_axis_cutoff;
};

struct FrameConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    Vertex* vertices;
    Meshlet* meshlets;
    uint8_t* tri_indices;
    uint meshlet_count;
    float time;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
};

[[vk::push_constant]]
FrameConstants pc;

struct TaskPayload
{
    uint meshlet_indices[32];
};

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

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint group_id : SV_GroupID,
    uint tid : SV_GroupThreadID,
    in payload TaskPayload task_payload,
    OutputVertices<VertexData, 64> out_verts,
    OutputIndices<uint3, 126> out_tris)
{
    uint meshlet_id = task_payload.meshlet_indices[group_id];
    Meshlet m = pc.meshlets[meshlet_id];

    SetMeshOutputCounts(m.vertex_count, m.triangle_count);

    float3x3 normal_mat = (float3x3)pc.model;

    for (uint i = tid; i < m.vertex_count; i += 32)
    {
        Vertex v = pc.vertices[m.vertex_offset + i];
        float4 h_pos_world = mul(pc.model, float4(v.position, 1.0));

        VertexData vd;
        vd.SV_Position = mul(pc.mvp, float4(v.position, 1.0));
        vd.normalWorld = normalize(mul(normal_mat, v.normal));
        vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
        vd.bitangentWorld = cross(vd.normalWorld, vd.tangentWorld);
        vd.positionWorld = h_pos_world.xyz;
        vd.texcoord_0 = v.uv;
        vd.color = v.color.rgb;
        out_verts[i] = vd;
    }

    for (uint t = tid; t < m.triangle_count; t += 32)
    {
        uint base = m.triangle_offset + t * 3;
        uint i0 = uint(pc.tri_indices[base + 0]);
        uint i1 = uint(pc.tri_indices[base + 1]);
        uint i2 = uint(pc.tri_indices[base + 2]);
        out_tris[t] = uint3(i0, i1, i2);
    }
}
