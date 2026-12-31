// Vulkan 1.4 Mesh Shader — 16-byte BDA PushData + Raw 64-bit BDA Meshlet Vertex/8-bit Index Pulling

#include "common.slang"

[[vk::push_constant]]
DrawRefPushData pc;

float4 sample_fft_bilerp(float4* grid, float2 uv)
{
    float2 p = frac(uv) * 256.0;
    uint x0 = uint(floor(p.x)) & 255u;
    uint y0 = uint(floor(p.y)) & 255u;
    uint x1 = (x0 + 1u) & 255u;
    uint y1 = (y0 + 1u) & 255u;
    float2 f = frac(p);
    float4 c00 = grid[y0 * 256u + x0];
    float4 c10 = grid[y0 * 256u + x1];
    float4 c01 = grid[y1 * 256u + x0];
    float4 c11 = grid[y1 * 256u + x1];
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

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
        float3 local_pos = v.position;
        float4 h_pos_world = mul(d.model, float4(local_pos, 1.0));
        float3 world_pos = h_pos_world.xyz;
        float3 world_n = normalize(mul(normal_mat, v.normal));

        // Real 3D JONSWAP FFT Ocean Vertex Displacement (2 cascades: 140m swells + 38m chop!)
        if (d.material_id == 1u && uint64_t(g.ocean_disp) != 0u)
        {
            float cam_d = length(world_pos - g.camera_pos_time.xyz);
            float dist_fade = saturate(1.0 - cam_d / 1200.0);
            float depth_fade = saturate(v.color.r * 220.0 / 10.0);
            float disp_w = dist_fade * depth_fade;
            if (disp_w > 0.005)
            {
                float3 up_ref = (abs(world_n.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                float3 T_o = normalize(cross(up_ref, world_n));
                float3 B_o = cross(world_n, T_o);
                float3 absN = abs(world_n);
                float2 uv_w = (absN.y >= absN.x && absN.y >= absN.z)
                    ? world_pos.xz
                    : ((absN.x >= absN.z) ? world_pos.yz : world_pos.xy);
                // Snell's Law shallow-water refraction: rotate FFT wave travel direction toward the coast!
                float depth_m = v.color.r * 220.0;
                float refract_w = 1.0 - smoothstep(0.0, 45.0, depth_m);
                if (refract_w > 0.01)
                {
                    float3 s_dir = normalize(mul(normal_mat, v.tangent));
                    float2 s_2d = float2(dot(s_dir, T_o), dot(s_dir, B_o));
                    float s_len = length(s_2d);
                    if (s_len > 1e-4)
                    {
                        s_2d /= s_len;
                        float2 wind_2d = normalize(float2(0.82, 0.57));
                        float2 target_2d = normalize(lerp(wind_2d, s_2d, refract_w));
                        float ca = dot(wind_2d, target_2d);
                        float sa = wind_2d.x * target_2d.y - wind_2d.y * target_2d.x;
                        uv_w = float2(uv_w.x * ca + uv_w.y * sa, -uv_w.x * sa + uv_w.y * ca);
                    }
                }
                float3 d0 = sample_fft_bilerp(g.ocean_disp, uv_w / 140.0).xyz;
                float3 d1 = sample_fft_bilerp(g.ocean_disp, uv_w / 38.0 + float2(0.37, 0.61)).xyz * 0.35;
                float3 disp = (d0 + d1) * disp_w;
                world_pos += T_o * disp.x + world_n * disp.y + B_o * disp.z;
            }
        }

        VertexData vd;
        vd.SV_Position = mul(g.view_proj, float4(world_pos, 1.0));
        vd.normalWorld = world_n;
        vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
        vd.bitangentWorld = cross(vd.normalWorld, vd.tangentWorld);
        vd.positionWorld = world_pos;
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
