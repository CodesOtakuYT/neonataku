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

        // 2-Layer Ocean Vertex Displacement:
        // - Open Ocean (depth > 25m): 256x256 JONSWAP FFT (140m swells + 38m chop)
        // - Coastal Surf (depth 0.4..30m): Depth-driven shoaling waves parallel to the shoreline!
        if (d.material_id == 1u && uint64_t(g.ocean_disp) != 0u)
        {
            float cam_d = length(world_pos - g.camera_pos_time.xyz);
            float dist_fade = saturate(1.0 - cam_d / 1200.0);
            float depth_m = v.color.r * 220.0;
            if (dist_fade > 0.005 && depth_m > 0.2)
            {
                float3 up_ref = (abs(world_n.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                float3 T_o = normalize(cross(up_ref, world_n));
                float3 B_o = cross(world_n, T_o);
                float3 absN = abs(world_n);
                float2 uv_w = (absN.y >= absN.x && absN.y >= absN.z)
                    ? world_pos.xz
                    : ((absN.x >= absN.z) ? world_pos.yz : world_pos.xy);

                // Layer 1: Open-ocean JONSWAP FFT swells
                float open_w = smoothstep(4.0, 28.0, depth_m) * dist_fade;
                float3 d0 = sample_fft_bilerp(g.ocean_disp, uv_w / 140.0).xyz;
                float3 d1 = sample_fft_bilerp(g.ocean_disp, uv_w / 38.0 + float2(0.37, 0.61)).xyz * 0.35;
                float3 disp = (d0 + d1) * open_w;

                // Layer 2: Shore-parallel shoaling wave crests driven by scalar depth SDF
                float surf_w = smoothstep(0.4, 3.0, depth_m) * (1.0 - smoothstep(14.0, 32.0, depth_m)) * dist_fade;
                float along = sin(uv_w.x * 0.045 + cos(uv_w.y * 0.041)) * 1.4;
                float phase = pow(max(depth_m, 0.01), 0.78) * 1.65 + g.camera_pos_time.w * 2.1 + along;
                float surf_h = pow(sin(phase) * 0.5 + 0.5, 2.2) * 0.95 * surf_w;

                world_pos += T_o * disp.x + world_n * (disp.y + surf_h) + B_o * disp.z;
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
