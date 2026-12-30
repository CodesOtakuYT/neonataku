// Vulkan 1.4 Mesh Shader — compiled natively by Slang to SPIR-V 1.6
// - Zero Input Assembler, zero VkBuffer index binding
// - Pulls Vertex, uint32 meshlet vertex indirection, and packed uint8_t local triangle indices
//   directly via raw 64-bit BDA pointers (max 64 vertices / 124 triangles per meshlet)
// - Emits world-space TBN frame + flat meshlet_id / instance_id to Multi-Material Fragment Shaders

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
    float4 cone_apex_pad;
    float4 cone_axis_cutoff;
};

struct DrawPushConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 camera_pos_time;
    float4 tint_roughness;
    float4 metal_params;
    Vertex* vertices;
    Meshlet* meshlets;
    uint* meshlet_verts;
    uint8_t* meshlet_tris;
    uint meshlet_offset;
    uint meshlet_count;
    uint instance_id;
    uint debug_mode;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
};

[[vk::push_constant]]
DrawPushConstants pc;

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
    [[vk::location(6)]] nointerpolation uint meshlet_id : TEXCOORD1;
    [[vk::location(7)]] nointerpolation uint instance_id : TEXCOORD2;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint group_id : SV_GroupID,
    uint tid : SV_GroupThreadID,
    in payload TaskPayload task_payload,
    OutputVertices<VertexData, 64> out_verts,
    OutputIndices<uint3, 124> out_tris)
{
    uint meshlet_id = task_payload.meshlet_indices[group_id];
    Meshlet m = pc.meshlets[meshlet_id];

    SetMeshOutputCounts(m.vertex_count, m.triangle_count);

    float3x3 normal_mat = (float3x3)pc.model;

    for (uint i = tid; i < m.vertex_count; i += 32)
    {
        uint v_idx = pc.meshlet_verts[m.vertex_offset + i];
        Vertex v = pc.vertices[v_idx];
        float4 h_pos_world = mul(pc.model, float4(v.position, 1.0));

        VertexData vd;
        vd.SV_Position = mul(pc.mvp, float4(v.position, 1.0));
        vd.normalWorld = normalize(mul(normal_mat, v.normal));
        vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
        vd.bitangentWorld = cross(vd.normalWorld, vd.tangentWorld);
        vd.positionWorld = h_pos_world.xyz;
        vd.texcoord_0 = v.uv;
        vd.color = v.color.rgb;
        vd.meshlet_id = meshlet_id;
        vd.instance_id = pc.instance_id;
        out_verts[i] = vd;
    }

    for (uint t = tid; t < m.triangle_count; t += 32)
    {
        uint base = m.triangle_offset + t * 3;
        uint i0 = uint(pc.meshlet_tris[base + 0]);
        uint i1 = uint(pc.meshlet_tris[base + 1]);
        uint i2 = uint(pc.meshlet_tris[base + 2]);
        out_tris[t] = uint3(i0, i1, i2);
    }
}
