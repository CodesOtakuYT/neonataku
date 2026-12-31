// Vulkan 1.4 Dedicated Lean Foliage & Impostor Fragment Shader (DGC Slot 5)
// Zero tri-planar/ocean/OpenPBR register bloat — fast vertex-colored PBR + inline RT sun shadow
// + low-altitude Rayleigh aerial perspective for thousands of GPU-scattered trees & grass tufts!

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

[shader("fragment")]
float4 main(VertexData vd, bool is_front_face : SV_IsFrontFace) : SV_Target0
{
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;

    float3 N = normalize(vd.normalWorld);
    if (!is_front_face)
    {
        N = -N;
    }

    float3 to_cam = g.camera_pos_time.xyz - vd.positionWorld;
    float cam_dist = length(to_cam);
    float3 V = to_cam / max(cam_dist, 1e-5);
    float3 sun_dir = normalize(float3(0.42, 0.82, 0.38));

    // Inline Hardware RT Sun Shadow (VK_KHR_ray_query)
    float NdotL = max(dot(N, sun_dir), 0.0);
    float sun_vis = 0.0;
    if (NdotL > 0.0)
    {
        DescriptorHandle<RaytracingAccelerationStructure> tlas =
            DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
        RayDesc sun_ray;
        sun_ray.Origin = vd.positionWorld + N * (0.05 + cam_dist * 0.008);
        sun_ray.Direction = sun_dir;
        sun_ray.TMin = 0.005;
        sun_ray.TMax = max(60.0, cam_dist * 2.0);
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q_sun;
        q_sun.TraceRayInline(*tlas, 0, 0xFF, sun_ray);
        q_sun.Proceed();
        sun_vis = (q_sun.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0 : 1.0;
    }

    float3 base_color = vd.color * d.tint_roughness.rgb;
    float3 sun_col = float3(1.0, 0.96, 0.88) * 3.1;

    // Diffuse + soft backlit foliage translucency + subtle hemisphere sky ambient
    float backlit = pow(saturate(dot(-V, sun_dir)), 3.0) * 0.28 * sun_vis;
    float3 direct = base_color * sun_col * (NdotL * sun_vis + backlit) * (1.0 / 3.14159265);
    float up_hemi = saturate(dot(N, normalize(vd.positionWorld)) * 0.5 + 0.5);
    float3 ambient = base_color * lerp(float3(0.10, 0.14, 0.12), float3(0.28, 0.42, 0.62), up_hemi) * 0.65;

    float3 color = direct + ambient;

    // Subtle aerial perspective matching terrain shader
    float aerial = saturate((cam_dist - 180.0) / 2800.0) * 0.45;
    color = lerp(color, float3(0.32, 0.54, 0.82), aerial);

    return float4(aces_tonemap(color * 0.85), 1.0);
}
