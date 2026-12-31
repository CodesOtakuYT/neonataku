// Vulkan 1.4 100% GPU-Driven Compute Kinematics + Frustum Culling + LOD Selection Shader
// Supports both glTF 2.0/2.1 multi-material scenes and 16K procedural galaxy scenes!

#include "common.slang"

[[vk::push_constant]]
CullPushConstants pc;

float4x4 build_trs(float3 pos, float rx, float ry, float s)
{
    float sy = sin(ry), cy = cos(ry);
    float sx = sin(rx), cx = cos(rx);

    float3 c0 = float3(cy, 0.0, -sy) * s;
    float3 c1 = float3(sy * sx, cx, cy * sx) * s;
    float3 c2 = float3(sy * cx, -sx, cy * cx) * s;

    return float4x4(
        c0.x, c1.x, c2.x, pos.x,
        c0.y, c1.y, c2.y, pos.y,
        c0.z, c1.z, c2.z, pos.z,
        0.0,  0.0,  0.0,  1.0
    );
}

/// Builds a surface-aligned TRS matrix on a spherical planet where local +Y = normalize(pos).
float4x4 build_surface_trs(float3 pos, float yaw, float s)
{
    float3 up = normalize(pos);
    float3 ref_v = (abs(up.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 r0 = normalize(cross(ref_v, up));
    float3 f0 = cross(r0, up);
    float cy = cos(yaw), sy = sin(yaw);
    float3 right = (r0 * cy + f0 * sy) * s;
    float3 fwd   = (-r0 * sy + f0 * cy) * s;
    float3 u_s   = up * s;

    return float4x4(
        right.x, u_s.x, fwd.x, pos.x,
        right.y, u_s.y, fwd.y, pos.y,
        right.z, u_s.z, fwd.z, pos.z,
        0.0,     0.0,   0.0,   1.0
    );
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint gid : SV_DispatchThreadID)
{
    SceneGlobals g = *pc.globals;

    bool visible = false;
    OrbitSeed seed = (OrbitSeed)0;
    MeshAsset mesh = (MeshAsset)0;
    float4x4 model = float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
    uint shader_idx = 2u;
    uint material_id = 0u;

    if (gid < g.instance_count)
    {
        seed = g.seeds[gid];
        float t = g.camera_pos_time.w;
        float scale = seed.transform_params.y;
        bool distance_culled = false;

        if (seed.orbit_params.w < -1.5)
        {
            // Live playable 3D Jet/Spaceplane transform updated every frame in SceneGlobals!
            model = g.plane_model;
            scale = length(float3(model[0][0], model[1][0], model[2][0]));
            if (scale < 0.01)
            {
                distance_culled = true;
            }
        }
        else if (seed.orbit_params.w < -0.5)
        {
            // GPU-Driven Surface-Aligned Instanced Scatter (trees, boulders, flora)
            float3 pos = seed.orbit_params.xyz;
            float yaw = seed.transform_params.x;
            float max_dist = seed.transform_params.z;
            float d = length(pos - g.camera_pos_time.xyz);
            if (max_dist > 0.0 && d >= max_dist)
            {
                distance_culled = true;
            }
            else
            {
                // Smooth scale fade-out over the last 18% of draw distance (zero harsh popping!)
                float fade = (max_dist > 0.0)
                    ? saturate((max_dist - d) / (max_dist * 0.18))
                    : 1.0;
                scale *= fade;
                model = build_surface_trs(pos, yaw, scale);
            }
        }
        else
        {
            float radius = seed.orbit_params.x;
            float angle = seed.orbit_params.z + t * seed.orbit_params.y;
            float y = seed.transform_params.x + sin(angle * 2.0 + t * 0.55) * seed.orbit_params.w;
            float3 pos = float3(cos(angle) * radius, y, sin(angle) * radius);

            float ry = t * seed.transform_params.z + seed.orbit_params.z;
            float rx = (seed.transform_params.w != 0.0)
                ? (0.35 + t * seed.transform_params.w + seed.orbit_params.z * 0.7)
                : 0.0;
            model = build_trs(pos, rx, ry, scale);
        }

        material_id = uint(seed.material_mesh.x + 0.5);
        uint lod0_idx = uint(seed.material_mesh.y + 0.5);
        uint lod_levels = uint(seed.material_mesh.z + 0.5);
        MeshAsset lod0 = g.meshes[lod0_idx];

        float3 world_center = mul(model, float4(lod0.bound_center_radius.xyz, 1.0)).xyz;
        float world_radius = lod0.bound_center_radius.w * scale;

        visible = !distance_culled;
        [unroll]
        for (int p = 0; p < 6; ++p)
        {
            float dist = dot(g.frustum_planes[p].xyz, world_center) + g.frustum_planes[p].w;
            if (dist < -world_radius)
            {
                visible = false;
            }
        }

        // Conservative Reverse-Z Hi-Z Occlusion Culling (culls trees/props/rooms behind mountains & walls!)
        if (visible && g._pad1 != 0xFFFFFFFFu && world_radius < 120.0)
        {
            float3 to_obj = world_center - g.camera_pos_time.xyz;
            float dist_cam = length(to_obj);
            if (dist_cam > world_radius * 2.5)
            {
                float3 near_pt = world_center - (to_obj / dist_cam) * world_radius;
                float4 clip = mul(g.view_proj, float4(near_pt, 1.0));
                if (clip.w > 0.001)
                {
                    float3 ndc = clip.xyz / clip.w;
                    float2 uv = ndc.xy * 0.5 + 0.5;
                    if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0)
                    {
                        float2 hiz_size = max(g.screen_size_near_far.xy * 0.5, float2(1.0, 1.0));
                        float px_rad = (world_radius / dist_cam) * hiz_size.y;
                        float mip = clamp(ceil(log2(max(px_rad * 2.0, 1.0))), 0.0, 8.0);
                        DescriptorHandle<Texture2D<float>> hizTex =
                            DescriptorHandle<Texture2D<float>>(uint2(g._pad1, 0));
                        DescriptorHandle<SamplerState> samp =
                            DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));
                        float occ_z = hizTex.SampleLevel(*samp, uv, mip);
                        if (ndc.z < occ_z - 0.0005)
                        {
                            visible = false;
                        }
                    }
                }
            }
        }

        if (visible)
        {
            float cam_dist = length(world_center - g.camera_pos_time.xyz);
            float projected = world_radius / max(cam_dist, 0.25);
            uint chosen_mesh = lod0_idx;
            if (lod_levels == 1u)
            {
                chosen_mesh = (gid == 0u || projected > 0.055) ? lod0_idx : (lod0_idx + 1u);
            }
            else if (lod_levels >= 2u)
            {
                // 3-tier GPU distance-adaptive tessellation (LOD0 close -> LOD1 mid -> LOD2 orbit)
                if (projected > 0.16)
                {
                    chosen_mesh = lod0_idx;
                }
                else if (projected > 0.085)
                {
                    chosen_mesh = lod0_idx + 1u;
                }
                else
                {
                    chosen_mesh = lod0_idx + 2u;
                }
            }
            mesh = g.meshes[chosen_mesh];
            shader_idx = uint(seed.material_mesh.w + 0.5);
        }
    }

    uint lane_offset = WavePrefixCountBits(visible);
    uint wave_total = WaveActiveCountBits(visible);
    uint wave_base = 0;
    if (WaveIsFirstLane() && wave_total > 0)
    {
        InterlockedAdd(*g.out_draw_count, wave_total, wave_base);
    }
    wave_base = WaveReadLaneFirst(wave_base);

    if (visible)
    {
        uint out_idx = wave_base + lane_offset;
        if (out_idx < g.instance_count)
        {
            DrawData dd;
            dd.mvp = mul(g.view_proj, model);
            dd.model = model;
            dd.tint_roughness = seed.tint_roughness;
            dd.metal_params = float4(0.0, 1.0, 0.0, 0.0);
            dd.meshlet_offset = mesh.meshlet_offset;
            dd.meshlet_count = mesh.meshlet_count;
            dd.instance_id = gid;
            dd.material_id = material_id;
            g.out_draw_data[out_idx] = dd;

            DgcMeshDrawCommand cmd;
            cmd.frag_shader_idx = (g.forced_shader_idx != 0u) ? g.forced_shader_idx : shader_idx;
            cmd.task_shader_idx = 0u;
            cmd.mesh_shader_idx = 1u;
            cmd._pad_exec = 0u;
            cmd.draw_data_bda = uint64_t(&g.out_draw_data[out_idx]);
            cmd.globals_bda = pc.globals_bda;
            cmd.dispatch_x = (mesh.meshlet_count + 31u) / 32u;
            cmd.dispatch_y = 1u;
            cmd.dispatch_z = 1u;
            cmd._pad_end = 0u;

            g.out_cmds[out_idx] = cmd;
        }
    }
}
