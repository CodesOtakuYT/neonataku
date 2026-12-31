use crate::gltf_loader::LoadedScene;
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry, Vertex, generate_uv_sphere};
use crate::texture::solid_texture_1x1;
use crate::vulkan::SHADER_SLOT_OPENPBR;

/// Planetary scale: ~240 world units diameter (120-unit sea-level radius)!
pub const OCTREE_PLANET_RADIUS: f32 = 120.0;
const ROOT_HALF: f32 = 160.0;
const MIN_DEPTH: u32 = 2;
const MAX_DEPTH: u32 = 5;
const LEAF_CELLS: usize = 10; // 10x10x10 Surface Nets cells per octree leaf
const MAX_LEAVES: usize = 260;

#[inline]
fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ (z as u32).wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) as f32) / (u32::MAX as f32)
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_3d(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smoothstep(x - ix as f32);
    let fy = smoothstep(y - iy as f32);
    let fz = smoothstep(z - iz as f32);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

fn fbm3(x: f32, y: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * value_noise_3d(x * freq, y * freq, z * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.04;
    }
    sum / norm
}

/// Analytical 3D Planet SDF in world coordinates: negative = solid rock, positive = air/space.
/// Evaluates continents, ridged mountain ranges, fine alpine crags, and 3D overhangs at any scale!
#[inline]
fn eval_planet_sdf(wx: f32, wy: f32, wz: f32) -> f32 {
    let dist = (wx * wx + wy * wy + wz * wz).sqrt();
    if dist < OCTREE_PLANET_RADIUS - 22.0 {
        return dist - (OCTREE_PLANET_RADIUS - 18.0);
    }
    if dist > OCTREE_PLANET_RADIUS + 26.0 {
        return dist - (OCTREE_PLANET_RADIUS + 22.0);
    }

    let inv_d = 1.0 / dist.max(1e-4);
    let nx = wx * inv_d;
    let ny = wy * inv_d;
    let nz = wz * inv_d;

    // Multi-scale continents + ridged mountain chains + fine surface detail
    let continent = fbm3(nx * 2.5 + 3.1, ny * 2.5 - 1.7, nz * 2.5 + 4.9, 4);
    let ridge_raw = fbm3(nx * 5.6 - 2.3, ny * 5.6 + 4.1, nz * 5.6 - 3.4, 3);
    let ridge = (1.0 - (ridge_raw * 2.0 - 1.0).abs()).powi(2);
    let micro = (value_noise_3d(nx * 24.0, ny * 24.0, nz * 24.0) - 0.5) * 2.4;

    let elevation = (continent - 0.52) * 32.0 + ridge * 11.0 + micro;
    let surface_r = OCTREE_PLANET_RADIUS + elevation;
    let mut sdf = dist - surface_r;

    // 3D volumetric overhangs & cliff caves
    if dist > OCTREE_PLANET_RADIUS + 2.0 && dist < OCTREE_PLANET_RADIUS + 18.0 {
        let cave = (fbm3(wx * 0.045 + 1.5, wy * 0.045 - 2.2, wz * 0.045 + 3.7, 2) - 0.5) * 6.5;
        let w = ((dist - (OCTREE_PLANET_RADIUS + 2.0)) / 8.0).clamp(0.0, 1.0);
        sdf += cave * w;
    }

    sdf
}

fn sdf_gradient_normal(wx: f32, wy: f32, wz: f32, eps: f32) -> [f32; 3] {
    let dx = eval_planet_sdf(wx + eps, wy, wz) - eval_planet_sdf(wx - eps, wy, wz);
    let dy = eval_planet_sdf(wx, wy + eps, wz) - eval_planet_sdf(wx, wy - eps, wz);
    let dz = eval_planet_sdf(wx, wy, wz + eps) - eval_planet_sdf(wx, wy, wz - eps);
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
    [dx / len, dy / len, dz / len]
}

fn biome_color(wx: f32, wy: f32, wz: f32, n: [f32; 3], cell_size: f32) -> [f32; 4] {
    // Cheap 2-tap volumetric SDF AO along outward normal
    let mut ao = 1.0_f32;
    for &(mult, weight) in &[(1.4_f32, 0.22_f32), (3.2, 0.16)] {
        let step = cell_size * mult;
        let d = eval_planet_sdf(wx + n[0] * step, wy + n[1] * step, wz + n[2] * step);
        ao -= (1.0 - (d / step).clamp(0.0, 1.0)) * weight;
    }
    ao = ao.clamp(0.40, 1.0);

    let r = (wx * wx + wy * wy + wz * wz).sqrt().max(1e-4);
    let up = [wx / r, wy / r, wz / r];
    let lat = up[1].abs();
    let slope = (n[0] * up[0] + n[1] * up[1] + n[2] * up[2]).clamp(0.0, 1.0);
    let alt = r - OCTREE_PLANET_RADIUS;

    let moisture = value_noise_3d(up[0] * 4.2 + 7.1, up[1] * 4.2 - 3.3, up[2] * 4.2 + 1.9);
    let detail = value_noise_3d(wx * 0.12, wy * 0.12, wz * 0.12);

    let seabed = [0.20, 0.24, 0.22];
    let sand = [0.80, 0.71, 0.48];
    let grass = [0.19, 0.47, 0.17];
    let forest = [0.10, 0.29, 0.12];
    let rock = [0.27, 0.25, 0.24];
    let snow = [0.93, 0.96, 1.00];

    let mut col = if alt < -1.0 {
        seabed
    } else if alt < 2.2 {
        let t = ((alt + 1.0) / 3.2).clamp(0.0, 1.0);
        [
            sand[0] * (1.0 - t) + grass[0] * t,
            sand[1] * (1.0 - t) + grass[1] * t,
            sand[2] * (1.0 - t) + grass[2] * t,
        ]
    } else if lat > 0.76 + (moisture - 0.5) * 0.14 || alt > 12.5 + (detail - 0.5) * 3.0 {
        snow
    } else if moisture < 0.34 && lat < 0.42 {
        sand
    } else {
        let t = ((moisture - 0.34) / 0.45).clamp(0.0, 1.0);
        [
            grass[0] * (1.0 - t) + forest[0] * t,
            grass[1] * (1.0 - t) + forest[1] * t,
            grass[2] * (1.0 - t) + forest[2] * t,
        ]
    };

    let rock_blend = (1.0 - ((slope - 0.45) / 0.30).clamp(0.0, 1.0)).powf(1.2);
    col = [
        col[0] * (1.0 - rock_blend) + rock[0] * rock_blend,
        col[1] * (1.0 - rock_blend) + rock[1] * rock_blend,
        col[2] * (1.0 - rock_blend) + rock[2] * rock_blend,
    ];

    let v_jit = 0.92 + detail * 0.16;
    [
        (col[0] * v_jit * ao).clamp(0.0, 1.0),
        (col[1] * v_jit * ao).clamp(0.0, 1.0),
        (col[2] * v_jit * ao).clamp(0.0, 1.0),
        1.0,
    ]
}

#[derive(Clone, Copy)]
struct OctreeNode {
    center: [f32; 3],
    half_size: f32,
    depth: u32,
}

impl OctreeNode {
    /// Returns true if this node's bounding volume can possibly intersect the planet surface shell.
    fn intersects_surface(&self) -> bool {
        let r = (self.center[0] * self.center[0]
            + self.center[1] * self.center[1]
            + self.center[2] * self.center[2])
            .sqrt();
        let bound_r = self.half_size * 1.7320508; // sqrt(3)
        let min_r = OCTREE_PLANET_RADIUS - 20.0;
        let max_r = OCTREE_PLANET_RADIUS + 24.0;
        (r + bound_r >= min_r) && (r - bound_r <= max_r)
    }

    fn dist_to(&self, p: [f32; 3]) -> f32 {
        let dx = (self.center[0] - p[0]).abs() - self.half_size;
        let dy = (self.center[1] - p[1]).abs() - self.half_size;
        let dz = (self.center[2] - p[2]).abs() - self.half_size;
        let ox = dx.max(0.0);
        let oy = dy.max(0.0);
        let oz = dz.max(0.0);
        (ox * ox + oy * oy + oz * oz).sqrt()
    }
}

/// Recursively subdivides the 3D octree around `cam_pos`, pruning empty space and deep solid core.
fn collect_octree_leaves(cam_pos: [f32; 3]) -> Vec<OctreeNode> {
    let mut leaves = Vec::with_capacity(MAX_LEAVES);
    let mut stack = vec![OctreeNode {
        center: [0.0, 0.0, 0.0],
        half_size: ROOT_HALF,
        depth: 0,
    }];

    while let Some(node) = stack.pop() {
        if !node.intersects_surface() {
            continue;
        }
        let dist = node.dist_to(cam_pos);
        let node_size = node.half_size * 2.0;
        let should_split = node.depth < MIN_DEPTH
            || (node.depth < MAX_DEPTH
                && leaves.len() + stack.len() < MAX_LEAVES
                && (node_size / dist.max(1.0)) > 0.72);

        if should_split {
            let child_half = node.half_size * 0.5;
            for oz in [-1.0_f32, 1.0] {
                for oy in [-1.0_f32, 1.0] {
                    for ox in [-1.0_f32, 1.0] {
                        stack.push(OctreeNode {
                            center: [
                                node.center[0] + ox * child_half,
                                node.center[1] + oy * child_half,
                                node.center[2] + oz * child_half,
                            ],
                            half_size: child_half,
                            depth: node.depth + 1,
                        });
                    }
                }
            }
        } else {
            leaves.push(node);
        }
    }

    leaves
}

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Extracts a local `LEAF_CELLS^3` Surface Nets mesh for a single octree leaf node.
fn mesh_octree_leaf(node: OctreeNode) -> (Vec<Vertex>, Vec<u32>) {
    // Pad by 1 cell on both ends so edge quads at the leaf boundary have valid dual vertices
    let grid_n = LEAF_CELLS + 3; // sample points: 0..=LEAF_CELLS+2
    let cell_n = grid_n - 1; // cells: 0..LEAF_CELLS+2
    let cell_size = (node.half_size * 2.0) / LEAF_CELLS as f32;
    let origin = [
        node.center[0] - node.half_size - cell_size,
        node.center[1] - node.half_size - cell_size,
        node.center[2] - node.half_size - cell_size,
    ];

    let gidx = |x: usize, y: usize, z: usize| (z * grid_n + y) * grid_n + x;
    let mut field = vec![0.0_f32; grid_n * grid_n * grid_n];
    let mut has_neg = false;
    let mut has_pos = false;

    for z in 0..grid_n {
        let wz = origin[2] + z as f32 * cell_size;
        for y in 0..grid_n {
            let wy = origin[1] + y as f32 * cell_size;
            for x in 0..grid_n {
                let wx = origin[0] + x as f32 * cell_size;
                let v = eval_planet_sdf(wx, wy, wz);
                field[gidx(x, y, z)] = v;
                if v < 0.0 {
                    has_neg = true;
                } else {
                    has_pos = true;
                }
            }
        }
    }
    if !has_neg || !has_pos {
        return (Vec::new(), Vec::new());
    }

    let cidx = |x: usize, y: usize, z: usize| (z * cell_n + y) * cell_n + x;
    let mut cell_vert: Vec<Option<Vertex>> = vec![None; cell_n * cell_n * cell_n];

    for z in 0..cell_n {
        for y in 0..cell_n {
            for x in 0..cell_n {
                let vals = [
                    field[gidx(x, y, z)],
                    field[gidx(x + 1, y, z)],
                    field[gidx(x, y + 1, z)],
                    field[gidx(x + 1, y + 1, z)],
                    field[gidx(x, y, z + 1)],
                    field[gidx(x + 1, y, z + 1)],
                    field[gidx(x, y + 1, z + 1)],
                    field[gidx(x + 1, y + 1, z + 1)],
                ];
                let mut mask = 0u8;
                for (i, &v) in vals.iter().enumerate() {
                    if v < 0.0 {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum = [0.0_f32; 3];
                let mut crossings = 0.0_f32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ax = (a & 1) as f32;
                        let ay = ((a >> 1) & 1) as f32;
                        let az = ((a >> 2) & 1) as f32;
                        let bx = (b & 1) as f32;
                        let by = ((b >> 1) & 1) as f32;
                        let bz = ((b >> 2) & 1) as f32;
                        sum[0] += ax + (bx - ax) * t;
                        sum[1] += ay + (by - ay) * t;
                        sum[2] += az + (bz - az) * t;
                        crossings += 1.0;
                    }
                }
                if crossings == 0.0 {
                    continue;
                }

                let wx = origin[0] + (x as f32 + sum[0] / crossings) * cell_size;
                let wy = origin[1] + (y as f32 + sum[1] / crossings) * cell_size;
                let wz = origin[2] + (z as f32 + sum[2] / crossings) * cell_size;
                let n = sdf_gradient_normal(wx, wy, wz, cell_size * 0.45);
                let tangent = if n[1].abs() < 0.9 {
                    let tx = -n[2];
                    let tz = n[0];
                    let l = (tx * tx + tz * tz).sqrt().max(1e-5);
                    [tx / l, 0.0, tz / l]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let color = biome_color(wx, wy, wz, n, cell_size);

                cell_vert[cidx(x, y, z)] = Some(Vertex {
                    position: [wx, wy, wz],
                    _pad0: 0.0,
                    normal: n,
                    _pad1: 0.0,
                    tangent,
                    _pad2: 0.0,
                    uv: [wx * 0.05, wz * 0.05],
                    _pad3: [0.0, 0.0],
                    color,
                });
            }
        }
    }

    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let mut emit_quad = |c0: usize, c1: usize, c2: usize, c3: usize, is_border: bool| {
        if let (Some(v0), Some(v1), Some(v2), Some(v3)) =
            (cell_vert[c0], cell_vert[c1], cell_vert[c2], cell_vert[c3])
        {
            let base = verts.len() as u32;
            verts.push(v0);
            verts.push(v1);
            verts.push(v2);
            verts.push(v3);
            let e1 = [
                v1.position[0] - v0.position[0],
                v1.position[1] - v0.position[1],
                v1.position[2] - v0.position[2],
            ];
            let e2 = [
                v2.position[0] - v0.position[0],
                v2.position[1] - v0.position[1],
                v2.position[2] - v0.position[2],
            ];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let flip = (cx * v0.normal[0] + cy * v0.normal[1] + cz * v0.normal[2]) < 0.0;
            if flip {
                indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
            } else {
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }

            // Inward skirt ONLY on leaf border quads to seal octree depth transitions cleanly!
            if is_border {
                let skirt_depth = cell_size * 0.9;
                let drop_inward = |mut v: Vertex| -> Vertex {
                    let len = (v.position[0] * v.position[0]
                        + v.position[1] * v.position[1]
                        + v.position[2] * v.position[2])
                        .sqrt()
                        .max(1e-4);
                    v.position[0] -= (v.position[0] / len) * skirt_depth;
                    v.position[1] -= (v.position[1] / len) * skirt_depth;
                    v.position[2] -= (v.position[2] / len) * skirt_depth;
                    v
                };
                let sbase = verts.len() as u32;
                verts.push(drop_inward(v0));
                verts.push(drop_inward(v1));
                verts.push(drop_inward(v2));
                verts.push(drop_inward(v3));
                for &(a, b) in &[(0u32, 1u32), (1, 2), (2, 3), (3, 0)] {
                    indices.extend_from_slice(&[
                        base + a,
                        base + b,
                        sbase + b,
                        base + a,
                        sbase + b,
                        sbase + a,
                    ]);
                }
            }
        }
    };

    // Strict half-open interior [1 ..= LEAF_CELLS] so adjacent same-depth leaves share zero duplicate quads
    let start = 1usize;
    let end = LEAF_CELLS + 1;
    for z in start..end {
        for y in start..end {
            for x in start..end {
                let v0 = field[gidx(x, y, z)] < 0.0;
                let is_border = x == start
                    || x + 1 == end
                    || y == start
                    || y + 1 == end
                    || z == start
                    || z + 1 == end;
                if v0 != (field[gidx(x + 1, y, z)] < 0.0) {
                    emit_quad(
                        cidx(x, y - 1, z - 1),
                        cidx(x, y, z - 1),
                        cidx(x, y, z),
                        cidx(x, y - 1, z),
                        is_border,
                    );
                }
                if v0 != (field[gidx(x, y + 1, z)] < 0.0) {
                    emit_quad(
                        cidx(x - 1, y, z - 1),
                        cidx(x - 1, y, z),
                        cidx(x, y, z),
                        cidx(x, y, z - 1),
                        is_border,
                    );
                }
                if v0 != (field[gidx(x, y, z + 1)] < 0.0) {
                    emit_quad(
                        cidx(x - 1, y - 1, z),
                        cidx(x, y - 1, z),
                        cidx(x, y, z),
                        cidx(x - 1, y, z),
                        is_border,
                    );
                }
            }
        }
    }

    (verts, indices)
}

pub fn build_octree_planet_scene(cam_pos: [f32; 3]) -> LoadedScene {
    let _span = tracing::info_span!("build_octree_planet").entered();

    let leaves = collect_octree_leaves(cam_pos);
    let max_depth = leaves.iter().map(|n| n.depth).max().unwrap_or(0);

    // Mesh all active octree leaf nodes in parallel across CPU cores
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let per_thread = leaves.len().div_ceil(num_threads).max(1);
    let mut leaf_meshes: Vec<(Vec<Vertex>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); leaves.len()];

    std::thread::scope(|s| {
        for (ti, out_chunk) in leaf_meshes.chunks_mut(per_thread).enumerate() {
            let start = ti * per_thread;
            let in_slice = &leaves[start..(start + out_chunk.len())];
            s.spawn(move || {
                for (dst, &node) in out_chunk.iter_mut().zip(in_slice.iter()) {
                    *dst = mesh_octree_leaf(node);
                }
            });
        }
    });

    let mut geometry = SceneGeometry {
        vertices: Vec::new(),
        meshlets: Vec::new(),
        meshlet_vertices: Vec::new(),
        meshlet_triangles: Vec::new(),
        assets: Vec::new(),
        total_triangles: 0,
    };
    let mut seeds = Vec::new();
    let mut active_leaves = 0usize;

    for (v, i) in leaf_meshes {
        if i.is_empty() {
            continue;
        }
        let asset_idx = geometry.assets.len() as u32;
        geometry.append_mesh(&v, &i);
        seeds.push(OrbitSeed {
            orbit_params: [0.0, 0.0, 0.0, 0.0],
            transform_params: [0.0, 1.0, 0.0, 0.0],
            tint_roughness: [1.0, 1.0, 1.0, 1.0],
            material_mesh: [0.0, asset_idx as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
        });
        active_leaves += 1;
    }

    // Glossy spherical ocean shell at OCTREE_PLANET_RADIUS (120.0 world units!)
    let (mut ocean_v, ocean_i) = generate_uv_sphere(OCTREE_PLANET_RADIUS, 96, 64);
    for v in &mut ocean_v {
        v.color = [0.04, 0.24, 0.48, 1.0];
    }
    let ocean_asset = geometry.assets.len() as u32;
    geometry.append_mesh(&ocean_v, &ocean_i);
    seeds.push(OrbitSeed {
        orbit_params: [0.0, 0.0, 0.0, 0.0],
        transform_params: [0.0, 1.0, 0.0, 0.0],
        tint_roughness: [1.0, 1.0, 1.0, 1.0],
        material_mesh: [1.0, ocean_asset as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
    });

    // Orbiting moon high above the 240-unit planet
    let (mut moon_v, moon_i) = generate_uv_sphere(16.0, 48, 32);
    for v in &mut moon_v {
        let n = fbm3(v.position[0] * 0.14, v.position[1] * 0.14, v.position[2] * 0.14, 3);
        let c = 0.42 + n * 0.28;
        v.color = [c, c, c * 1.03, 1.0];
    }
    let moon_asset = geometry.assets.len() as u32;
    geometry.append_mesh(&moon_v, &moon_i);
    seeds.push(OrbitSeed {
        orbit_params: [195.0, 0.08, 0.65, 14.0],
        transform_params: [20.0, 1.0, 0.14, 0.03],
        tint_roughness: [1.0, 1.0, 1.0, 1.0],
        material_mesh: [0.0, moon_asset as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
    });

    let textures = vec![
        solid_texture_1x1([255, 255, 255, 255], true),
        solid_texture_1x1([255, 255, 255, 255], false),
        solid_texture_1x1([128, 128, 255, 255], false),
        solid_texture_1x1([0, 0, 0, 255], false),
    ];
    let materials = vec![
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.85],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.09],
            metallic_coat_normal_ao: [0.06, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
    ];

    let total_draws = seeds.len() as u32;
    tracing::info!(
        active_leaves,
        max_depth,
        draws = total_draws,
        meshlets = geometry.meshlets.len(),
        triangles = geometry.total_triangles,
        "Generated Adaptive 3D SDF Octree Planet (240-unit diameter, Surface Nets)"
    );

    LoadedScene {
        name: format!("Octree Planet ({active_leaves} leaves, D{max_depth})"),
        geometry,
        textures,
        materials,
        seeds,
        default_instances: total_draws,
        preset_counts: [total_draws, total_draws, total_draws, total_draws],
        camera_distance: 220.0,
    }
}
