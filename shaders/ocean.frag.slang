// Vulkan 1.4 Dedicated Ocean Fragment Shader (DGC Slot 6 — Zero Terrain/glTF Branching!)
// 3-Cascade 256x256 JONSWAP Spectral FFT + Depth-SDF Coastal Shoaling Surf + Beer-Lambert + GGX Sun + RT Shadow

#include "common.slang"

[[vk::push_constant]]
DrawRefPushData pc;

float3 aces_tonemap(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float eval_sun_visibility(SceneGlobals g, float3 pos, float3 N_geom, float3 L, float cam_dist)
{
    DescriptorHandle<RaytracingAccelerationStructure> tlas =
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
    RayDesc ray;
    ray.Origin = pos + N_geom * (0.25 + cam_dist * 0.004);
    ray.Direction = L;
    ray.TMin = 0.15;
    ray.TMax = max(250.0, cam_dist * 2.0);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(*tlas, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();
    return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.12 : 1.0;
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    SceneGlobals g = *pc.globals;
    float3 N_geom = normalize(vd.normalWorld);
    float t = g.camera_pos_time.w;
    float3 to_cam_o = g.camera_pos_time.xyz - vd.positionWorld;
    float ocean_dist = length(to_cam_o);
    float3 V = to_cam_o / max(ocean_dist, 1e-4);
    float ripple_fade = saturate(1.0 - ocean_dist / 2200.0);

    // Local tangent frame + dominant-axis planar UVs (zero sphere singularity)
    float3 up_ref = (abs(N_geom.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T_o = normalize(cross(up_ref, N_geom));
    float3 B_o = cross(N_geom, T_o);
    float3 absN_o = abs(N_geom);
    float2 uv_w = (absN_o.y >= absN_o.x && absN_o.y >= absN_o.z)
        ? vd.positionWorld.xz
        : ((absN_o.x >= absN_o.z) ? vd.positionWorld.yz : vd.positionWorld.xy);

    // 3-Cascade 256x256 JONSWAP FFT normals + Jacobian whitecaps via BDA bilerp
    float3 n_ts = float3(0.0, 1.0, 0.0);
    float jac_foam = 0.0;
    if (uint64_t(g.ocean_norm) != 0u && ripple_fade > 0.005)
    {
        float2 c_uvs[3] = {
            uv_w / 140.0,
            uv_w / 38.0 + float2(0.37, 0.61),
            uv_w / 11.0 + float2(0.73, 0.19)
        };
        float c_w[3] = {
            1.0,
            0.65 * saturate(1.0 - ocean_dist / 900.0),
            0.40 * saturate(1.0 - ocean_dist / 250.0)
        };
        float2 slope_acc = float2(0.0, 0.0);
        [unroll]
        for (int ci = 0; ci < 3; ++ci)
        {
            if (c_w[ci] > 0.01)
            {
                float2 p = frac(c_uvs[ci]) * 256.0;
                uint x0 = uint(floor(p.x)) & 255u;
                uint y0 = uint(floor(p.y)) & 255u;
                uint x1 = (x0 + 1u) & 255u;
                uint y1 = (y0 + 1u) & 255u;
                float2 f = frac(p);
                float4 s00 = g.ocean_norm[y0 * 256u + x0];
                float4 s10 = g.ocean_norm[y0 * 256u + x1];
                float4 s01 = g.ocean_norm[y1 * 256u + x0];
                float4 s11 = g.ocean_norm[y1 * 256u + x1];
                float4 sample_n = lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
                slope_acc += (sample_n.xz / max(sample_n.y, 0.25)) * c_w[ci];
                jac_foam += sample_n.w * c_w[ci];
            }
        }
        n_ts = normalize(float3(slope_acc.x * ripple_fade, 1.0, slope_acc.y * ripple_fade));
        jac_foam = saturate(jac_foam * 0.75 * ripple_fade);
    }
    float3 N = normalize(T_o * n_ts.x + N_geom * n_ts.y + B_o * n_ts.z);

    // Beer-Lambert depth absorption (exact D12 quadtree seabed depth in vd.color.r -> 0..220m)
    float depth_m = vd.color.r * 220.0;

    // Layer 2: Coastal Shoaling Surf Waves (100% parallel to curved coastlines)
    float surf_w = smoothstep(0.2, 2.5, depth_m) * (1.0 - smoothstep(14.0, 32.0, depth_m)) * ripple_fade;
    float surf_crest_foam = 0.0;
    if (surf_w > 0.01)
    {
        float3 dp_dx = ddx(vd.positionWorld);
        float3 dp_dy = ddy(vd.positionWorld);
        float dd_dx = ddx(depth_m);
        float dd_dy = ddy(depth_m);
        float3 shore_grad = dp_dx * dd_dx + dp_dy * dd_dy;
        float sg_len = length(shore_grad);
        if (sg_len > 1e-5)
        {
            float3 shore_dir = shore_grad / sg_len;
            float along = sin(uv_w.x * 0.045 + cos(uv_w.y * 0.041)) * 1.4;
            float phase = pow(max(depth_m, 0.01), 0.78) * 1.65 + t * 2.1 + along;
            float wave_s = sin(phase);
            float wave_c = cos(phase);
            N = normalize(N + shore_dir * (wave_c * 0.48 * surf_w));
            surf_crest_foam = pow(saturate(wave_s), 4.0) * (0.45 + 0.55 * jac_foam) * surf_w;
        }
    }

    float3 beer = exp(-float3(0.052, 0.018, 0.007) * depth_m);
    float3 water_body = lerp(float3(0.005, 0.032, 0.095), float3(0.04, 0.42, 0.46), beer);

    float3 L = normalize(float3(0.42, 0.82, 0.38));
    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.001);
    float fres = pow(1.0 - ndotv, 4.5);

    float sss_factor = pow(saturate(dot(-V, L + N * 0.45)), 4.0) * saturate(jac_foam * 1.5 + surf_crest_foam + 0.25);
    float3 sss_glow = float3(0.03, 0.44, 0.40) * sss_factor * 0.55 * ripple_fade;

    float shore_fade = saturate(1.0 - ocean_dist / 900.0);
    float shore_foam = saturate(1.0 - depth_m / 2.8) * (0.40 + 0.60 * jac_foam) * shore_fade;
    float foam = saturate(jac_foam * 0.80 + surf_crest_foam * 0.85 + shore_foam * 0.70);

    float3 base_color = lerp(water_body + sss_glow, float3(0.03, 0.16, 0.30), fres * 0.42);
    base_color = lerp(base_color, float3(0.90, 0.94, 0.98), foam);
    float roughness = lerp(lerp(0.14, 0.22, ripple_fade * 0.5), 0.76, foam);

    // Lean GGX Sun Specular + Sky Reflection + Inline RT Sun Shadow
    float shadow = eval_sun_visibility(g, vd.positionWorld, N_geom, L, ocean_dist);
    float3 H = normalize(L + V);
    float ndoth = max(dot(N, H), 0.0);
    float a2 = roughness * roughness * roughness * roughness;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float F = 0.02 + 0.98 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * F * 0.25 * (1.0 - foam * 0.85);

    float3 sun_col = float3(3.1, 2.95, 2.75);
    float3 sky_amb = lerp(float3(0.03, 0.06, 0.12), float3(0.16, 0.28, 0.46), saturate(dot(N, N_geom) * 0.5 + 0.5));
    float3 sky_refl = lerp(float3(0.06, 0.14, 0.26), float3(0.32, 0.52, 0.78), saturate(reflect(-V, N).y * 0.5 + 0.5));

    float3 direct = (base_color / 3.14159265 + spec) * sun_col * ndotl * shadow;
    float3 ambient = base_color * sky_amb * 0.65 + sky_refl * fres * (1.0 - roughness) * 0.55;

    return float4(aces_tonemap((direct + ambient) * 0.85), 1.0);
}
