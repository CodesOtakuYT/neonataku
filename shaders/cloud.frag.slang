// Vulkan 1.4 Swirling Orbital Cloud Layer Fragment Shader (DGC Slot 6)
// Domain-warped 3D FBM jet-stream & cyclone weather bands with sunlit tops, cool undersides,
// and altitude-adaptive fade so you fly smoothly through the cloud deck from orbit to surface!

#include "common.slang"

[[vk::push_constant]]
DrawRefPushData pc;

float hash31(float3 p)
{
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float vnoise3(float3 p)
{
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float c000 = hash31(i + float3(0, 0, 0));
    float c100 = hash31(i + float3(1, 0, 0));
    float c010 = hash31(i + float3(0, 1, 0));
    float c110 = hash31(i + float3(1, 1, 0));
    float c001 = hash31(i + float3(0, 0, 1));
    float c101 = hash31(i + float3(1, 0, 1));
    float c011 = hash31(i + float3(0, 1, 1));
    float c111 = hash31(i + float3(1, 1, 1));
    float x00 = lerp(c000, c100, f.x);
    float x10 = lerp(c010, c110, f.x);
    float x01 = lerp(c001, c101, f.x);
    float x11 = lerp(c011, c111, f.x);
    return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
}

float fbm_cloud(float3 p)
{
    float sum = 0.0;
    float amp = 0.5;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        sum += amp * vnoise3(p);
        p = p * 2.08 + float3(1.7, -2.3, 0.9);
        amp *= 0.5;
    }
    return sum;
}

float3 aces_tonemap(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[shader("fragment")]
float4 main(VertexData vd) : SV_Target0
{
    SceneGlobals g = *pc.globals;
    float t = g.camera_pos_time.w;
    float3 dir = normalize(vd.positionWorld);

    // Slow atmospheric wind rotation around planet Y-axis
    float rot = t * 0.008;
    float cr = cos(rot), sr = sin(rot);
    float3 rdir = float3(dir.x * cr - dir.z * sr, dir.y, dir.x * sr + dir.z * cr);

    // Domain-warped jet-stream & cyclone cloud bands
    float3 q = float3(
        fbm_cloud(rdir * 3.2 + float3(1.2, 0.0, 2.4)),
        fbm_cloud(rdir * 3.2 + float3(-2.1, 1.5, -0.8)),
        fbm_cloud(rdir * 3.2 + float3(0.5, -1.9, 3.1))
    );
    // Stretch slightly along latitude for realistic Earth-like trade winds
    float3 band_p = float3(rdir.x * 4.5, rdir.y * 7.2, rdir.z * 4.5) + (q - 0.5) * 1.85;
    float density = fbm_cloud(band_p);
    float cloud = smoothstep(0.50, 0.72, density);

    // Fade clouds out smoothly if camera is very close to the shell so you never clip harshly
    float cam_d = length(g.camera_pos_time.xyz - vd.positionWorld);
    float near_fade = smoothstep(80.0, 320.0, cam_d);
    float alpha = cloud * 0.88 * near_fade;
    if (alpha < 0.03)
    {
        discard;
    }

    // Sunlit warm-white cloud tops + Rayleigh-tinted blue-grey undersides + sunset terminator
    float3 sun_dir = normalize(float3(0.42, 0.82, 0.38));
    float ndotl = dot(dir, sun_dir);
    float sun_lit = smoothstep(-0.18, 0.45, ndotl);
    float sunset = exp(-abs(ndotl) * 8.0) * 0.45;
    float3 cloud_day = lerp(float3(0.52, 0.62, 0.76), float3(1.05, 1.03, 0.99), smoothstep(0.50, 0.78, density));
    float3 cloud_night = float3(0.04, 0.06, 0.11);
    float3 col = lerp(cloud_night, cloud_day, sun_lit) + float3(1.0, 0.42, 0.18) * sunset;

    return float4(aces_tonemap(col * 0.90), alpha);
}
