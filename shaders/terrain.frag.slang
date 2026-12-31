// Vulkan 1.4 Dedicated Planetary Terrain Fragment Shader (DGC Slot 7 — Zero glTF/Ocean Branching!)
// 4-Way 1K Poly Haven Tri-Planar PBR Splatting (Rock/Grass/Sand/Snow) + Voronoi Cliff Fractures +
// Geological Strata + Wet Shoreline Sand + Inline RT Sun Shadow + Atmospheric Horizon Scattering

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

float4 sample_triplanar(Texture2D tex, SamplerState samp, float3 p, float3 n)
{
    float3 w = pow(abs(n), 4.0);
    w /= max(w.x + w.y + w.z, 1e-5);
    float4 x = tex.Sample(samp, p.zy);
    float4 y = tex.Sample(samp, p.xz);
    float4 z = tex.Sample(samp, p.xy);
    return x * w.x + y * w.y + z * w.z;
}

float eval_sun_visibility(SceneGlobals g, float3 pos, float3 N_geom, float3 L, float cam_dist)
{
    DescriptorHandle<RaytracingAccelerationStructure> tlas =
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
    RayDesc ray;
    ray.Origin = pos + N_geom * (0.15 + cam_dist * 0.005);
    ray.Direction = L;
    ray.TMin = 0.08;
    ray.TMax = max(250.0, cam_dist * 2.0);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(*tlas, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();
    return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.14 : 1.0;
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;
    MaterialGpu mat = g.materials[d.material_id];

    float3 N_geom = normalize(vd.normalWorld);
    float3 to_cam = g.camera_pos_time.xyz - vd.positionWorld;
    float frag_dist = length(to_cam);
    float3 V = to_cam / max(frag_dist, 1e-4);

    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));
    DescriptorHandle<Texture2D> rockAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx, 0));
    DescriptorHandle<Texture2D> rockMrTex = DescriptorHandle<Texture2D>(uint2(mat.mr_tex_idx, 0));
    DescriptorHandle<Texture2D> rockNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx, 0));

    float tp_scale = (frag_dist > 400.0) ? 0.0028 : ((frag_dist > 40.0) ? 0.025 : 0.14);
    float3 tp_pos = vd.positionWorld * tp_scale;

    float3 rock_alb = sample_triplanar(*rockAlbTex, *linearSamp, tp_pos, N_geom).rgb;
    float rock_rough = sample_triplanar(*rockMrTex, *linearSamp, tp_pos, N_geom).g;
    float3 rock_nor = sample_triplanar(*rockNorTex, *linearSamp, tp_pos, N_geom).rgb * 2.0 - 1.0;

    float3 radial_up = normalize(vd.positionWorld);
    float up_slope = saturate(dot(N_geom, radial_up));
    float3 absN = abs(N_geom);
    float2 dom_uv = (absN.y >= absN.x && absN.y >= absN.z)
        ? vd.positionWorld.xz
        : ((absN.x >= absN.z) ? vd.positionWorld.yz : vd.positionWorld.xy);
    float b_jit = (sin(dom_uv.x * 0.08 + cos(dom_uv.y * 0.07))
        + 0.5 * sin(dom_uv.x * 0.31 - sin(dom_uv.y * 0.29))) * 0.14;
    float is_snow = smoothstep(0.66, 0.86, min(vd.color.r, min(vd.color.g, vd.color.b)) + b_jit * 0.5);
    float is_green = saturate((vd.color.g - max(vd.color.r, vd.color.b) + b_jit * 0.35) * 4.5) * (1.0 - is_snow);
    float is_sand = smoothstep(0.10, 0.34, vd.color.r - vd.color.b + b_jit * 0.4) * (1.0 - is_green) * (1.0 - is_snow);

    float3 splat_alb = rock_alb;
    float3 splat_nor = rock_nor;
    float splat_rough = rock_rough;
    float h_rock = dot(rock_alb, float3(0.3, 0.59, 0.11));

    // Grass (+3)
    float grass_w = smoothstep(0.54, 0.82, up_slope) * is_green;
    if (grass_w > 0.02)
    {
        DescriptorHandle<Texture2D> grassAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 3u, 0));
        DescriptorHandle<Texture2D> grassNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 3u, 0));
        float3 grass_alb = sample_triplanar(*grassAlbTex, *linearSamp, tp_pos * 1.15, N_geom).rgb;
        float3 grass_nor = sample_triplanar(*grassNorTex, *linearSamp, tp_pos * 1.15, N_geom).rgb * 2.0 - 1.0;
        float h_grass = dot(grass_alb, float3(0.3, 0.59, 0.11));
        float hb = saturate((grass_w + (h_grass - h_rock) * 0.85 - 0.30) * 2.8);
        splat_alb = lerp(splat_alb, grass_alb, hb);
        splat_nor = lerp(splat_nor, grass_nor, hb);
        splat_rough = lerp(splat_rough, 0.88, hb);
    }

    // Sand (+6)
    float sand_w = smoothstep(0.50, 0.80, up_slope) * is_sand;
    if (sand_w > 0.02)
    {
        DescriptorHandle<Texture2D> sandAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 6u, 0));
        DescriptorHandle<Texture2D> sandNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 6u, 0));
        float3 sand_alb = sample_triplanar(*sandAlbTex, *linearSamp, tp_pos * 1.05, N_geom).rgb;
        float3 sand_nor = sample_triplanar(*sandNorTex, *linearSamp, tp_pos * 1.05, N_geom).rgb * 2.0 - 1.0;
        float h_sand = dot(sand_alb, float3(0.3, 0.59, 0.11));
        float hb = saturate((sand_w + (h_sand - h_rock) * 0.70 - 0.28) * 2.6);
        splat_alb = lerp(splat_alb, sand_alb, hb);
        splat_nor = lerp(splat_nor, sand_nor, hb);
        splat_rough = lerp(splat_rough, 0.82, hb);
    }

    // Snow (+9)
    float snow_w = smoothstep(0.45, 0.76, up_slope) * is_snow;
    if (snow_w > 0.02)
    {
        DescriptorHandle<Texture2D> snowAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 9u, 0));
        DescriptorHandle<Texture2D> snowNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 9u, 0));
        float3 snow_alb = sample_triplanar(*snowAlbTex, *linearSamp, tp_pos * 0.95, N_geom).rgb;
        float3 snow_nor = sample_triplanar(*snowNorTex, *linearSamp, tp_pos * 0.95, N_geom).rgb * 2.0 - 1.0;
        float h_snow = dot(snow_alb, float3(0.3, 0.59, 0.11));
        float hb = saturate((snow_w + (h_snow - h_rock) * 0.65 - 0.25) * 2.8);
        splat_alb = lerp(splat_alb, snow_alb, hb);
        splat_nor = lerp(splat_nor, snow_nor, hb);
        splat_rough = lerp(splat_rough, 0.42, hb);
    }

    // Domain-warped Voronoi cliff fractures + sedimentary strata
    float2 warp = float2(
        sin(dom_uv.y * tp_scale * 4.7 + cos(dom_uv.x * tp_scale * 3.1)),
        cos(dom_uv.x * tp_scale * 4.3 + sin(dom_uv.y * tp_scale * 2.9))
    ) * 0.42;
    float2 vor_p = dom_uv * (tp_scale * 2.4) + warp;
    float2 vor_i = floor(vor_p);
    float2 vor_f = frac(vor_p);
    float f1 = 8.0, f2 = 8.0;
    [unroll]
    for (int vy = -1; vy <= 1; ++vy)
    {
        [unroll]
        for (int vx = -1; vx <= 1; ++vx)
        {
            float2 nb = float2(vx, vy);
            float2 cell = vor_i + nb;
            float2 h2 = frac(sin(float2(dot(cell, float2(127.1, 311.7)), dot(cell, float2(269.5, 183.3)))) * 43758.5453);
            float2 diff = nb + (0.15 + 0.70 * h2) - vor_f;
            float d2 = dot(diff, diff);
            if (d2 < f1) { f2 = f1; f1 = d2; }
            else if (d2 < f2) { f2 = d2; }
        }
    }
    float vor_edge = smoothstep(0.015, 0.14, sqrt(f2) - sqrt(f1));
    float rock_mask = smoothstep(0.55, 0.92, 1.0 - max(grass_w, max(sand_w, snow_w)));
    float macro_wave = sin(dom_uv.x * tp_scale * 1.3 + sin(dom_uv.y * tp_scale * 0.9))
        * cos(dom_uv.y * tp_scale * 1.1 - cos(dom_uv.x * tp_scale * 0.7));
    float dapple = 1.0 + macro_wave * 0.09;
    float strata = 0.91 + 0.18 * sin(length(vd.positionWorld) * 0.28 + warp.x * 2.5);
    float crack_ao = lerp(1.0, lerp(0.82, 1.0, vor_edge), rock_mask);

    splat_nor = normalize(splat_nor);
    float luma = dot(splat_alb, float3(0.299, 0.587, 0.114));
    float detail_mod = lerp(0.50, 1.50, saturate(luma * 2.0));
    float3 base_color = lerp(vd.color * detail_mod, splat_alb * vd.color * 1.65, 0.62)
        * lerp(1.0, strata, rock_mask * 0.70) * crack_ao * dapple;
    float roughness = clamp((splat_rough + (1.0 - vor_edge) * 0.14 * rock_mask) * mat.emissive_roughness.w, 0.20, 0.98);

    // Wet glossy shoreline sand
    float alt_m = length(vd.positionWorld) - 6000.0;
    if (alt_m > -0.5 && alt_m < 3.0 && frag_dist < 1400.0)
    {
        float surf_fade = saturate(1.0 - frag_dist / 1400.0);
        float wet_t = (1.0 - smoothstep(0.0, 2.4, alt_m)) * surf_fade;
        base_color *= lerp(1.0, 0.56, wet_t);
        roughness = lerp(roughness, 0.14, wet_t * 0.80);
    }

    float3 up_ref = (abs(N_geom.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T_tp = normalize(cross(up_ref, N_geom));
    float3 B_tp = cross(N_geom, T_tp);
    float3 N = normalize(T_tp * (splat_nor.x * 0.95) + B_tp * (splat_nor.y * 0.95) + N_geom * max(splat_nor.z, 0.20));

    // Sun PBR + Inline RT Shadow + Rayleigh Hemisphere Ambient
    float3 L = normalize(float3(0.42, 0.82, 0.38));
    float ndotl = max(dot(N, L), 0.0);
    float shadow = (ndotl > 0.001) ? eval_sun_visibility(g, vd.positionWorld, N_geom, L, frag_dist) : 0.14;
    float3 H = normalize(L + V);
    float ndoth = max(dot(N, H), 0.0);
    float a2 = roughness * roughness * roughness * roughness;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * F * 0.20;

    float3 sun_col = float3(3.0, 2.85, 2.65);
    float3 sky_amb = lerp(float3(0.04, 0.06, 0.10), float3(0.24, 0.36, 0.56), saturate(dot(N, radial_up) * 0.5 + 0.5));
    float3 color = (base_color / 3.14159265 + spec) * sun_col * ndotl * shadow + base_color * sky_amb * 0.55;

    return float4(aces_tonemap(color * 0.88), 1.0);
}
