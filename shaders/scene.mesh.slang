// Vulkan 1.4 Mesh Shader — 16-byte BDA PushData + Raw 64-bit BDA Meshlet Vertex/8-bit Index Pulling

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

struct DrawData
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 tint_roughness;
    float4 metal_params;
    uint meshlet_offset;
    uint meshlet_count;
    uint instance_id;
    uint _pad0;
};

struct SceneGlobals
{
    column_major float4x4 view_proj;
    float4 frustum_planes[6];
    float4 camera_pos_time;
    uint64_t seeds_bda;
    uint64_t meshes_bda;
    uint64_t out_cmds_bda;
    uint64_t out_draw_count_bda;
    uint64_t out_draw_data_bda;
    Vertex* vertices;
    Meshlet* meshlets;
    uint* meshlet_verts;
    uint8_t* meshlet_tris;
    uint instance_count;
    uint forced_shader_idx;
    uint debug_mode;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
    uint _pad0;
};

struct DrawRefPushData
{
    DrawData* draw;
    SceneGlobals* globals;
};

[[vk::push_constant]]
DrawRefPushData pc;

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
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;

    uint meshlet_id = task_payload.meshlet_indices[group_id];
    Meshlet m = g.meshlets[meshlet_id];

    SetMeshOutputCounts(m.vertex_count, m.triangle_count);

    float3x3 normal_mat = (float3x3)d.model;

    for (uint i = tid; i < m.vertex_count; i += 32)
    {
        uint v_idx = g.meshlet_verts[m.vertex_offset + i];
        Vertex v = g.vertices[v_idx];
        float4 h_pos_world = mul(d.model, float4(v.position, 1.0));

        VertexData vd;
        vd.SV_Position = mul(d.mvp, float4(v.position, 1.0));
        vd.normalWorld = normalize(mul(normal_mat, v.normal));
        vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
        vd.bitangentWorld = cross(vd.normalWorld, vd.tangentWorld);
        vd.positionWorld = h_pos_world.xyz;
        vd.texcoord_0 = v.uv;
        vd.color = v.color.rgb;
        vd.meshlet_id = meshlet_id;
        vd.instance_id = d.instance_id;
        out_verts[i] = vd;
    }

    for (uint t = tid; t < m.triangle_count; t += 32)
    {
        uint base = m.triangle_offset + t * 3;
        uint i0 = uint(g.meshlet_tris[base + 0]);
        uint i1 = uint(g.meshlet_tris[base + 1]);
        uint i2 = uint(g.meshlet_tris[base + 2]);
        out_tris[t] = uint3(i0, i1, i2);
    }
}
