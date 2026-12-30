// Vulkan 1.4 GPU-Driven Clustered Forward+ Froxel Light Culling Compute Shader
// Divides view frustum into 16 x 9 x 24 = 3,456 3D clusters, tests PointLightGpu[] spheres
// against each cluster's view-space AABB, and compacts overlapping light indices via BDA.

#include "common.slang"

static const uint CLUSTER_X = 16u;
static const uint CLUSTER_Y = 9u;
static const uint CLUSTER_Z = 24u;
static const uint MAX_LIGHTS_PER_CLUSTER = 64u;
static const float CLUSTER_Z_NEAR = 0.05;
static const float CLUSTER_Z_FAR = 60.0;
static const uint MAX_CLUSTER_INDICES = 55296u;

struct ClusterPushConstants
{
    column_major float4x4 inv_proj;
    column_major float4x4 view;
    PointLightGpu* lights;
    ClusterCell* clusters;
    uint* cluster_indices;
    uint* global_counter;
    uint light_count;
    float time;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ClusterPushConstants pc;

float3 unproject_ndc_to_view(float2 ndc, float view_z)
{
    // Reconstruct view-space point at linear depth -view_z using inv_proj
    float4 clip = float4(ndc, 0.5, 1.0);
    float4 view_dir = mul(pc.inv_proj, clip);
    view_dir.xyz /= max(abs(view_dir.w), 1e-6);
    float scale = (-view_z) / min(view_dir.z, -1e-5);
    return view_dir.xyz * scale;
}

float sq_dist_point_aabb(float3 p, float3 bmin, float3 bmax)
{
    float3 q = clamp(p, bmin, bmax) - p;
    return dot(q, q);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint cluster_idx = dtid.x;
    uint total_clusters = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
    if (cluster_idx >= total_clusters)
    {
        return;
    }

    uint cx = cluster_idx % CLUSTER_X;
    uint cy = (cluster_idx / CLUSTER_X) % CLUSTER_Y;
    uint cz = cluster_idx / (CLUSTER_X * CLUSTER_Y);

    // Logarithmic depth slice bounds (positive distance from camera)
    float z_near = CLUSTER_Z_NEAR * pow(CLUSTER_Z_FAR / CLUSTER_Z_NEAR, float(cz) / float(CLUSTER_Z));
    float z_far = CLUSTER_Z_NEAR * pow(CLUSTER_Z_FAR / CLUSTER_Z_NEAR, float(cz + 1u) / float(CLUSTER_Z));

    // NDC tile bounds (Vulkan NDC: x in [-1,1], y in [-1,1] top-to-bottom)
    float2 ndc_min = (float2(cx, cy) / float2(CLUSTER_X, CLUSTER_Y)) * 2.0 - 1.0;
    float2 ndc_max = (float2(cx + 1u, cy + 1u) / float2(CLUSTER_X, CLUSTER_Y)) * 2.0 - 1.0;

    float3 corners[8];
    corners[0] = unproject_ndc_to_view(float2(ndc_min.x, ndc_min.y), z_near);
    corners[1] = unproject_ndc_to_view(float2(ndc_max.x, ndc_min.y), z_near);
    corners[2] = unproject_ndc_to_view(float2(ndc_min.x, ndc_max.y), z_near);
    corners[3] = unproject_ndc_to_view(float2(ndc_max.x, ndc_max.y), z_near);
    corners[4] = unproject_ndc_to_view(float2(ndc_min.x, ndc_min.y), z_far);
    corners[5] = unproject_ndc_to_view(float2(ndc_max.x, ndc_min.y), z_far);
    corners[6] = unproject_ndc_to_view(float2(ndc_min.x, ndc_max.y), z_far);
    corners[7] = unproject_ndc_to_view(float2(ndc_max.x, ndc_max.y), z_far);

    float3 aabb_min = corners[0];
    float3 aabb_max = corners[0];
    for (uint i = 1u; i < 8u; ++i)
    {
        aabb_min = min(aabb_min, corners[i]);
        aabb_max = max(aabb_max, corners[i]);
    }

    uint local_lights[MAX_LIGHTS_PER_CLUSTER];
    uint count = 0u;

    for (uint li = 0u; li < pc.light_count; ++li)
    {
        PointLightGpu light = pc.lights[li];
        float3 view_pos = mul(pc.view, float4(light.pos_radius.xyz, 1.0)).xyz;
        float r = light.pos_radius.w;
        if (sq_dist_point_aabb(view_pos, aabb_min, aabb_max) <= r * r)
        {
            if (count < MAX_LIGHTS_PER_CLUSTER)
            {
                local_lights[count++] = li;
            }
        }
    }

    uint offset = 0u;
    if (count > 0u)
    {
        InterlockedAdd(pc.global_counter[0], count, offset);
        if (offset + count <= MAX_CLUSTER_INDICES)
        {
            for (uint i = 0u; i < count; ++i)
            {
                pc.cluster_indices[offset + i] = local_lights[i];
            }
        }
        else
        {
            count = 0u;
        }
    }

    ClusterCell cell;
    cell.offset = offset;
    cell.count = count;
    pc.clusters[cluster_idx] = cell;
}
