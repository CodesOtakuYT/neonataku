// Vulkan 1.4 Mesh Shader — 16-byte BDA PushData + Raw 64-bit BDA Meshlet Vertex/8-bit Index Pulling

#include "common.slang"

[[vk::push_constant]]
DrawRefPushData pc;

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
