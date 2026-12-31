// Shared Inline Hardware Ray-Query Sun Shadow Helper (VK_KHR_ray_query)
// Included by fragment shaders compiled with -capability spvRayQueryKHR.

float eval_sun_visibility(
    SceneGlobals g,
    float3 pos,
    float3 N_geom,
    float3 L,
    float cam_dist,
    float bias_base,
    float bias_slope,
    float min_shadow)
{
    DescriptorHandle<RaytracingAccelerationStructure> tlas =
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
    RayDesc ray;
    ray.Origin = pos + N_geom * (bias_base + cam_dist * bias_slope);
    ray.Direction = L;
    ray.TMin = 0.05;
    ray.TMax = max(250.0, cam_dist * 2.0);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(*tlas, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();
    return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? min_shadow : 1.0;
}
