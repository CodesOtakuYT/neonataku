use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};

use crate::math::{Vec3, vec3_add, vec3_cross, vec3_dot, vec3_len, vec3_norm, vec3_scale, vec3_sub};

/// Hardware-optimal meshlet budgets for NVIDIA Ampere/Turing `VK_EXT_mesh_shader`.
pub const MAX_MESHLET_VERTS: usize = 64;
pub const MAX_MESHLET_TRIS: usize = 124;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub _pad0: f32,
    pub normal: [f32; 3],
    pub _pad1: f32,
    pub tangent: [f32; 3],
    pub _pad2: f32,
    pub uv: [f32; 2],
    pub _pad3: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Meshlet {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub triangle_offset: u32,
    pub triangle_count: u32,
    /// `xyz` = object-space bounding sphere center, `w` = bounding sphere radius.
    pub bound_center_radius: [f32; 4],
    /// `xyz` = object-space backface cone apex, `w` = unused.
    pub cone_apex_pad: [f32; 4],
    /// `xyz` = normalized outward cone axis, `w` = `-sin(half_angle) - eps` (or `-2.0` if uncullable).
    pub cone_axis_cutoff: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshAsset {
    pub meshlet_offset: u32,
    pub meshlet_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    /// Object-space bounding sphere of the full mesh (`xyz` = center, `w` = radius).
    pub bound_center_radius: [f32; 4],
}

/// Bindless PBR material entry stored in `HostBdaArena` (`MaterialGpu*`) and indexed per draw.
/// Supports both glTF 2.0/2.1 Metallic-Roughness + Emissive + AO + Normal maps and procedural PBR.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MaterialGpu {
    pub base_color_factor: [f32; 4],
    /// `xyz` = emissive factor, `w` = roughness factor.
    pub emissive_roughness: [f32; 4],
    /// `x` = metallic factor, `y` = coat weight, `z` = normal scale, `w` = occlusion strength.
    pub metallic_coat_normal_ao: [f32; 4],
    /// Bindless `ResourceHeapEXT` index for albedo/baseColor texture.
    pub albedo_tex_idx: u32,
    /// Bindless `ResourceHeapEXT` index for metallic-roughness (G=rough, B=metal) texture.
    pub mr_tex_idx: u32,
    /// Bindless `ResourceHeapEXT` index for tangent-space normal map.
    pub normal_tex_idx: u32,
    /// Low 16 bits = `emissive_tex_idx`, high 16 bits = `ao_tex_idx` (both bindless `ResourceHeapEXT`).
    pub emissive_ao_packed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct OrbitSeed {
    /// `x` = orbit_radius, `y` = orbit_speed, `z` = initial_angle, `w` = vertical_amp
    pub orbit_params: [f32; 4],
    /// `x` = base_y, `y` = scale, `z` = spin_speed_y, `w` = spin_speed_x
    pub transform_params: [f32; 4],
    /// `rgb` = albedo tint multiplier, `w` = roughness scale
    pub tint_roughness: [f32; 4],
    /// `x` = material_id (u32 as f32), `y` = asset_lod0_idx (u32 as f32), `z` = has_lod1 (0 or 1), `w` = shader_index (2 or 3)
    pub material_mesh: [f32; 4],
}

/// Complete meshletized scene geometry library packed into global BDA buffers.
pub struct SceneGeometry {
    pub vertices: Vec<Vertex>,
    pub meshlets: Vec<Meshlet>,
    pub meshlet_vertices: Vec<u32>,
    pub meshlet_triangles: Vec<u8>,
    pub assets: Vec<MeshAsset>,
    pub total_triangles: usize,
}

impl SceneGeometry {
    pub fn build_showcase() -> Self {
        let mut geom = Self {
            vertices: Vec::new(),
            meshlets: Vec::new(),
            meshlet_vertices: Vec::new(),
            meshlet_triangles: Vec::new(),
            assets: Vec::new(),
            total_triangles: 0,
        };

        // 4 mesh families x 2 LODs each (LOD0 = high-detail close-up, LOD1 = fast mid/far):
        //   Family 0 (indices 0, 1): Torus Knot (2,3)
        //   Family 1 (indices 2, 3): Beveled Cube
        //   Family 2 (indices 4, 5): Geodesic UV Orb
        //   Family 3 (indices 6, 7): Holographic Tech Ring
        let (knot0_v, knot0_i) = generate_torus_knot(96, 20, 0.72, 0.24, 2, 3);
        geom.append_mesh(&knot0_v, &knot0_i);
        let (knot1_v, knot1_i) = generate_torus_knot(36, 10, 0.72, 0.24, 2, 3);
        geom.append_mesh(&knot1_v, &knot1_i);

        let (cube0_v, cube0_i) = generate_beveled_cube(0.56, 0.11, 5);
        geom.append_mesh(&cube0_v, &cube0_i);
        let (cube1_v, cube1_i) = generate_beveled_cube(0.56, 0.11, 2);
        geom.append_mesh(&cube1_v, &cube1_i);

        let (orb0_v, orb0_i) = generate_uv_sphere(0.46, 32, 20);
        geom.append_mesh(&orb0_v, &orb0_i);
        let (orb1_v, orb1_i) = generate_uv_sphere(0.46, 12, 8);
        geom.append_mesh(&orb1_v, &orb1_i);

        let (ring0_v, ring0_i) = generate_torus(0.44, 0.12, 32, 16);
        geom.append_mesh(&ring0_v, &ring0_i);
        let (ring1_v, ring1_i) = generate_torus(0.44, 0.12, 14, 8);
        geom.append_mesh(&ring1_v, &ring1_i);

        geom
    }

    pub fn new_empty() -> Self {
        Self {
            vertices: Vec::new(),
            meshlets: Vec::new(),
            meshlet_vertices: Vec::new(),
            meshlet_triangles: Vec::new(),
            assets: Vec::new(),
            total_triangles: 0,
        }
    }

    pub fn append_mesh(&mut self, verts: &[Vertex], indices: &[u32]) -> u32 {
        let asset_idx = self.assets.len() as u32;
        let base_vertex = self.vertices.len() as u32;
        self.vertices.extend_from_slice(verts);

        let meshlet_offset = self.meshlets.len() as u32;
        let mesh_bound = compute_bounding_sphere(verts);

        meshletize_into(
            verts,
            indices,
            base_vertex,
            &mut self.meshlets,
            &mut self.meshlet_vertices,
            &mut self.meshlet_triangles,
        );

        let meshlet_count = self.meshlets.len() as u32 - meshlet_offset;
        self.total_triangles += indices.len() / 3;
        self.assets.push(MeshAsset {
            meshlet_offset,
            meshlet_count,
            _pad0: 0,
            _pad1: 0,
            bound_center_radius: mesh_bound,
        });
        asset_idx
    }
}

/// Pure-Rust greedy spatial meshletizer:
/// - Packs triangles into hardware-optimal meshlets (`<= 64` vertices, `<= 124` triangles)
/// - Grows each cluster from an unvisited triangle using vertex-sharing adjacency so meshlets
///   stay spatially compact with tight bounding spheres and narrow normal cones
/// - Computes exact conservative backface culling cones (apex + axis + `-sin(alpha)`)
fn meshletize_into(
    verts: &[Vertex],
    indices: &[u32],
    base_vertex: u32,
    out_meshlets: &mut Vec<Meshlet>,
    out_meshlet_verts: &mut Vec<u32>,
    out_meshlet_tris: &mut Vec<u8>,
) {
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return;
    }

    // Build vertex -> incident triangles adjacency list for spatially coherent cluster growth.
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    let mut tri_centroids: Vec<Vec3> = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        vert_tris[i0].push(t);
        vert_tris[i1].push(t);
        vert_tris[i2].push(t);
        let p0 = verts[i0].position;
        let p1 = verts[i1].position;
        let p2 = verts[i2].position;
        tri_centroids.push([
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ]);
    }

    let mut emitted = vec![false; tri_count];
    let mut remaining = tri_count;
    let mut seed_cursor = 0usize;

    // Reusable scratch per meshlet
    let mut vert_to_local = vec![u8::MAX; verts.len()];
    let mut local_verts: Vec<u32> = Vec::with_capacity(MAX_MESHLET_VERTS);
    let mut local_tris: Vec<[u8; 3]> = Vec::with_capacity(MAX_MESHLET_TRIS);
    let mut cluster_tri_ids: Vec<usize> = Vec::with_capacity(MAX_MESHLET_TRIS);
    let mut frontier: Vec<usize> = Vec::new();
    let mut in_frontier = vec![false; tri_count];

    while remaining > 0 {
        while seed_cursor < tri_count && emitted[seed_cursor] {
            seed_cursor += 1;
        }
        if seed_cursor >= tri_count {
            break;
        }

        local_verts.clear();
        local_tris.clear();
        cluster_tri_ids.clear();
        frontier.clear();

        let seed = seed_cursor;
        let mut cluster_centroid = tri_centroids[seed];

        let add_tri = |t: usize,
                           local_verts: &mut Vec<u32>,
                           local_tris: &mut Vec<[u8; 3]>,
                           cluster_tri_ids: &mut Vec<usize>,
                           vert_to_local: &mut [u8],
                           frontier: &mut Vec<usize>,
                           in_frontier: &mut [bool],
                           emitted: &mut [bool]| {
            let tri = [
                indices[t * 3] as usize,
                indices[t * 3 + 1] as usize,
                indices[t * 3 + 2] as usize,
            ];
            let mut local = [0u8; 3];
            for (k, &v) in tri.iter().enumerate() {
                if vert_to_local[v] == u8::MAX {
                    let idx = local_verts.len() as u8;
                    vert_to_local[v] = idx;
                    local_verts.push(v as u32);
                    for &nt in &vert_tris[v] {
                        if !emitted[nt] && !in_frontier[nt] && nt != t {
                            in_frontier[nt] = true;
                            frontier.push(nt);
                        }
                    }
                }
                local[k] = vert_to_local[v];
            }
            emitted[t] = true;
            local_tris.push(local);
            cluster_tri_ids.push(t);
        };

        add_tri(
            seed,
            &mut local_verts,
            &mut local_tris,
            &mut cluster_tri_ids,
            &mut vert_to_local,
            &mut frontier,
            &mut in_frontier,
            &mut emitted,
        );
        remaining -= 1;

        while local_tris.len() < MAX_MESHLET_TRIS && !frontier.is_empty() {
            // Pick best frontier triangle: maximize shared vertices, break ties by closeness to cluster centroid.
            let mut best_pos: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;

            let mut idx = 0;
            while idx < frontier.len() {
                let t = frontier[idx];
                if emitted[t] {
                    frontier.swap_remove(idx);
                    continue;
                }
                let i0 = indices[t * 3] as usize;
                let i1 = indices[t * 3 + 1] as usize;
                let i2 = indices[t * 3 + 2] as usize;
                let new_verts = usize::from(vert_to_local[i0] == u8::MAX)
                    + usize::from(vert_to_local[i1] == u8::MAX)
                    + usize::from(vert_to_local[i2] == u8::MAX);
                if local_verts.len() + new_verts <= MAX_MESHLET_VERTS {
                    let shared = 3 - new_verts;
                    let d = vec3_sub(tri_centroids[t], cluster_centroid);
                    let dist2 = vec3_dot(d, d);
                    let score = (shared as f32) * 10.0 - dist2;
                    if score > best_score {
                        best_score = score;
                        best_pos = Some(idx);
                    }
                }
                idx += 1;
            }

            let Some(pos) = best_pos else {
                break;
            };
            let next_t = frontier.swap_remove(pos);
            in_frontier[next_t] = false;

            add_tri(
                next_t,
                &mut local_verts,
                &mut local_tris,
                &mut cluster_tri_ids,
                &mut vert_to_local,
                &mut frontier,
                &mut in_frontier,
                &mut emitted,
            );
            remaining -= 1;

            let n = local_tris.len() as f32;
            let c = tri_centroids[next_t];
            cluster_centroid = [
                cluster_centroid[0] + (c[0] - cluster_centroid[0]) / n,
                cluster_centroid[1] + (c[1] - cluster_centroid[1]) / n,
                cluster_centroid[2] + (c[2] - cluster_centroid[2]) / n,
            ];
        }

        // Clear frontier flags and vertex lookup for next meshlet.
        for &ft in &frontier {
            in_frontier[ft] = false;
        }
        for &v in &local_verts {
            vert_to_local[v as usize] = u8::MAX;
        }

        // Compute tight bounding sphere + exact conservative backface culling cone.
        let (bound_center_radius, cone_apex, cone_axis_cutoff) =
            compute_meshlet_bounds(verts, indices, &local_verts, &cluster_tri_ids);

        let vertex_offset = out_meshlet_verts.len() as u32;
        let triangle_offset = out_meshlet_tris.len() as u32;

        for &v in &local_verts {
            out_meshlet_verts.push(base_vertex + v);
        }
        for tri in &local_tris {
            out_meshlet_tris.push(tri[0]);
            out_meshlet_tris.push(tri[1]);
            out_meshlet_tris.push(tri[2]);
        }

        out_meshlets.push(Meshlet {
            vertex_offset,
            vertex_count: local_verts.len() as u32,
            triangle_offset,
            triangle_count: local_tris.len() as u32,
            bound_center_radius,
            cone_apex_pad: [cone_apex[0], cone_apex[1], cone_apex[2], 0.0],
            cone_axis_cutoff,
        });
    }
}

fn compute_bounding_sphere(verts: &[Vertex]) -> [f32; 4] {
    if verts.is_empty() {
        return [0.0; 4];
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            min_p[k] = min_p[k].min(v.position[k]);
            max_p[k] = max_p[k].max(v.position[k]);
        }
    }
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let mut r2 = 0.0f32;
    for v in verts {
        let d = vec3_sub(v.position, center);
        r2 = r2.max(vec3_dot(d, d));
    }
    [center[0], center[1], center[2], r2.sqrt()]
}

fn compute_meshlet_bounds(
    verts: &[Vertex],
    indices: &[u32],
    local_verts: &[u32],
    tri_ids: &[usize],
) -> ([f32; 4], Vec3, [f32; 4]) {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for &vi in local_verts {
        let p = verts[vi as usize].position;
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let mut r2 = 0.0f32;
    for &vi in local_verts {
        let d = vec3_sub(verts[vi as usize].position, center);
        r2 = r2.max(vec3_dot(d, d));
    }
    let radius = r2.sqrt();

    // Compute per-triangle geometric normals and average axis.
    let mut normals: Vec<(Vec3, Vec3)> = Vec::with_capacity(tri_ids.len());
    let mut axis_sum = [0.0f32; 3];
    for &t in tri_ids {
        let p0 = verts[indices[t * 3] as usize].position;
        let p1 = verts[indices[t * 3 + 1] as usize].position;
        let p2 = verts[indices[t * 3 + 2] as usize].position;
        let cross = vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0));
        let len = vec3_len(cross);
        if len > 1e-8 {
            let n = vec3_scale(cross, 1.0 / len);
            axis_sum = vec3_add(axis_sum, n);
            normals.push((n, p0));
        }
    }

    let axis_len = vec3_len(axis_sum);
    if axis_len < 1e-6 || normals.is_empty() {
        return (
            [center[0], center[1], center[2], radius],
            center,
            [0.0, 1.0, 0.0, -2.0],
        );
    }

    let axis = vec3_scale(axis_sum, 1.0 / axis_len);
    let mut min_dot = 1.0f32;
    for &(n, _) in &normals {
        min_dot = min_dot.min(vec3_dot(n, axis));
    }

    // If normal spread >= ~84 deg, disable cone culling (cutoff = -2.0 -> always visible).
    if min_dot <= 0.1 {
        return (
            [center[0], center[1], center[2], radius],
            center,
            [axis[0], axis[1], axis[2], -2.0],
        );
    }

    // Place cone apex behind all triangle planes along -axis:
    // (apex - p0) . n <= 0  for all triangles in the meshlet.
    let mut max_t = 0.0f32;
    for &(n, p0) in &normals {
        let denom = vec3_dot(axis, n).max(1e-4);
        let t = vec3_dot(vec3_sub(center, p0), n) / denom;
        max_t = max_t.max(t);
    }
    let apex = vec3_sub(center, vec3_scale(axis, max_t));
    let sin_alpha = (1.0 - min_dot * min_dot).max(0.0).sqrt();
    let cutoff = -sin_alpha - 0.002; // conservative epsilon

    (
        [center[0], center[1], center[2], radius],
        apex,
        [axis[0], axis[1], axis[2], cutoff],
    )
}

/// Generates a smooth parametric `(p, q)` Torus Knot with analytical Frenet frame, UVs, and color gradient.
fn generate_torus_knot(
    tubular_segs: usize,
    radial_segs: usize,
    radius: f32,
    tube: f32,
    p: i32,
    q: i32,
) -> (Vec<Vertex>, Vec<u32>) {
    let knot_pos = |t: f32| -> Vec3 {
        let pf = p as f32;
        let qf = q as f32;
        let cos_qt = (qf * t).cos();
        let sin_qt = (qf * t).sin();
        let cos_pt = (pf * t).cos();
        let sin_pt = (pf * t).sin();
        let r = radius * (0.62 + 0.34 * cos_qt);
        [r * cos_pt, radius * 0.42 * sin_qt, r * sin_pt]
    };

    let mut verts = Vec::with_capacity((tubular_segs + 1) * (radial_segs + 1));
    let mut indices = Vec::with_capacity(tubular_segs * radial_segs * 6);

    for i in 0..=tubular_segs {
        let u = i as f32 / tubular_segs as f32;
        let t = u * TAU;
        let center = knot_pos(t);
        let dt = 0.001;
        let tangent = vec3_norm(vec3_sub(knot_pos(t + dt), knot_pos(t - dt)));
        let next_t = vec3_norm(vec3_sub(knot_pos(t + 2.0 * dt), knot_pos(t)));
        let mut normal_frame = vec3_cross(tangent, next_t);
        if vec3_len(normal_frame) < 1e-4 {
            normal_frame = vec3_cross(tangent, [0.0, 1.0, 0.0]);
        }
        let binormal = vec3_norm(normal_frame);
        let normal_axis = vec3_norm(vec3_cross(binormal, tangent));

        // Subtle iridescent palette gradient along the knot
        let hue = u * TAU;
        let color = [
            0.78 + 0.22 * hue.cos(),
            0.74 + 0.24 * (hue + 2.094).cos(),
            0.84 + 0.16 * (hue + 4.188).cos(),
            1.0,
        ];

        for j in 0..=radial_segs {
            let v = j as f32 / radial_segs as f32;
            let phi = v * TAU;
            let (s, c) = phi.sin_cos();

            let radial_n = vec3_norm(vec3_add(
                vec3_scale(normal_axis, c),
                vec3_scale(binormal, s),
            ));
            let pos = vec3_add(center, vec3_scale(radial_n, tube));

            verts.push(Vertex {
                position: pos,
                _pad0: 0.0,
                normal: radial_n,
                _pad1: 0.0,
                tangent,
                _pad2: 0.0,
                uv: [u * 12.0, v * 2.0],
                _pad3: [0.0, 0.0],
                color,
            });
        }
    }

    let stride = (radial_segs + 1) as u32;
    for i in 0..tubular_segs as u32 {
        for j in 0..radial_segs as u32 {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }

    (verts, indices)
}

/// Generates a subdivided beveled (rounded) cube via SDF projection onto a rounded box surface.
fn generate_beveled_cube(half_extent: f32, bevel_radius: f32, subdiv: usize) -> (Vec<Vertex>, Vec<u32>) {
    let inner = (half_extent - bevel_radius).max(0.05);
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // 6 cube face frames: (normal, u_axis, v_axis, face_tint)
    let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 4]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.56, 0.62, 1.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.38, 0.96, 0.78, 1.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.46, 0.70, 1.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.84, 0.42, 1.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.82, 0.58, 1.0, 1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.36, 0.92, 1.0, 1.0]),
    ];

    for &(fnorm, u_axis, v_axis, color) in &faces {
        let base = verts.len() as u32;
        for y in 0..=subdiv {
            let fy = y as f32 / subdiv as f32;
            let sy = fy * 2.0 - 1.0;
            for x in 0..=subdiv {
                let fx = x as f32 / subdiv as f32;
                let sx = fx * 2.0 - 1.0;

                // Point on outer cube surface
                let cube_p = vec3_add(
                    vec3_scale(fnorm, half_extent),
                    vec3_add(
                        vec3_scale(u_axis, sx * half_extent),
                        vec3_scale(v_axis, sy * half_extent),
                    ),
                );
                // Clamp to inner box and push outward along normalized delta by bevel_radius!
                let clamped = [
                    cube_p[0].clamp(-inner, inner),
                    cube_p[1].clamp(-inner, inner),
                    cube_p[2].clamp(-inner, inner),
                ];
                let delta = vec3_sub(cube_p, clamped);
                let normal = if vec3_len(delta) > 1e-6 {
                    vec3_norm(delta)
                } else {
                    fnorm
                };
                let pos = vec3_add(clamped, vec3_scale(normal, bevel_radius));

                // Gram-Schmidt orthogonalized tangent matching face U direction
                let t_raw = vec3_sub(u_axis, vec3_scale(normal, vec3_dot(u_axis, normal)));
                let tangent = if vec3_len(t_raw) > 1e-5 {
                    vec3_norm(t_raw)
                } else {
                    u_axis
                };

                verts.push(Vertex {
                    position: pos,
                    _pad0: 0.0,
                    normal,
                    _pad1: 0.0,
                    tangent,
                    _pad2: 0.0,
                    uv: [fx, 1.0 - fy],
                    _pad3: [0.0, 0.0],
                    color,
                });
            }
        }

        let row = (subdiv + 1) as u32;
        for y in 0..subdiv as u32 {
            for x in 0..subdiv as u32 {
                let a = base + y * row + x;
                let b = base + y * row + (x + 1);
                let c = base + (y + 1) * row + (x + 1);
                let d = base + (y + 1) * row + x;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }

    (verts, indices)
}

/// Generates a smooth UV sphere with analytical normals & tangents.
pub fn generate_uv_sphere(radius: f32, slices: usize, stacks: usize) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity((slices + 1) * (stacks + 1));
    let mut indices = Vec::with_capacity(slices * stacks * 6);

    for st in 0..=stacks {
        let v = st as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = theta.sin_cos();

        for sl in 0..=slices {
            let u = sl as f32 / slices as f32;
            let phi = u * TAU;
            let (sin_p, cos_p) = phi.sin_cos();

            let normal = [sin_t * cos_p, cos_t, sin_t * sin_p];
            let tangent = [-sin_p, 0.0, cos_p];
            let pos = vec3_scale(normal, radius);
            let color = [0.85, 0.90, 1.0, 1.0];

            verts.push(Vertex {
                position: pos,
                _pad0: 0.0,
                normal,
                _pad1: 0.0,
                tangent,
                _pad2: 0.0,
                uv: [u * 3.0, v * 2.0],
                _pad3: [0.0, 0.0],
                color,
            });
        }
    }

    let row = (slices + 1) as u32;
    for st in 0..stacks as u32 {
        for sl in 0..slices as u32 {
            let a = st * row + sl;
            let b = (st + 1) * row + sl;
            let c = (st + 1) * row + (sl + 1);
            let d = st * row + (sl + 1);
            if st > 0 {
                indices.extend_from_slice(&[a, d, b]);
            }
            if st + 1 < stacks as u32 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }

    (verts, indices)
}

/// Generates a sleek parametric torus ring (used for holographic orbital satellites).
fn generate_torus(major_r: f32, minor_r: f32, segs_u: usize, segs_v: usize) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity((segs_u + 1) * (segs_v + 1));
    let mut indices = Vec::with_capacity(segs_u * segs_v * 6);

    for i in 0..=segs_u {
        let u = i as f32 / segs_u as f32;
        let phi = u * TAU;
        let (sin_p, cos_p) = phi.sin_cos();
        let tangent = [-sin_p, 0.0, cos_p];

        for j in 0..=segs_v {
            let v = j as f32 / segs_v as f32;
            let theta = v * TAU;
            let (sin_t, cos_t) = theta.sin_cos();

            let r = major_r + minor_r * cos_t;
            let pos = [r * cos_p, minor_r * sin_t, r * sin_p];
            let normal = [cos_t * cos_p, sin_t, cos_t * sin_p];

            verts.push(Vertex {
                position: pos,
                _pad0: 0.0,
                normal,
                _pad1: 0.0,
                tangent,
                _pad2: 0.0,
                uv: [u * 6.0, v * 2.0],
                _pad3: [0.0, 0.0],
                color: [0.35, 0.92, 1.0, 1.0],
            });
        }
    }

    let stride = (segs_v + 1) as u32;
    for i in 0..segs_u as u32 {
        for j in 0..segs_v as u32 {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }

    (verts, indices)
}
