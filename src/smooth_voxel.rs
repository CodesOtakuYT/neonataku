use crate::gltf_loader::LoadedScene;
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry, Vertex, generate_uv_sphere};
use crate::texture::solid_texture_1x1;
use crate::vulkan::SHADER_SLOT_OPENPBR;

const N: usize = 128;
const CHUNK: usize = 16;
const HALF: f32 = N as f32 * 0.5;
/// Colossal spherical planet: ~116 world units diameter (4.5x larger than before!)
const CELL_SIZE: f32 = 1.0;
const SEA_RADIUS_CELLS: f32 = 50.0;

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
        freq *= 2.03;
    }
    sum / norm
}

/// Spherical 3D Planet SDF: negative = solid rock/continent, positive = air/space.
fn eval_planet_sdf(gx: f32, gy: f32, gz: f32) -> f32 {
    let dx = gx - HALF;
    let dy = gy - HALF;
    let dz = gz - HALF;
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();

    if dist < 35.0 {
        return dist - 39.0;
    }
    if dist > 63.0 {
        return dist - 59.0;
    }

    let inv_d = 1.0 / dist.max(1e-4);
    let nx = dx * inv_d;
    let ny = dy * inv_d;
    let nz = dz * inv_d;

    let continent = fbm3(nx * 2.4 + 3.1, ny * 2.4 - 1.7, nz * 2.4 + 4.9, 4);
    let ridge_raw = fbm3(nx * 5.2 - 2.3, ny * 5.2 + 4.1, nz * 5.2 - 3.4, 3);
    let ridge = (1.0 - (ridge_raw * 2.0 - 1.0).abs()).powi(2);

    let elevation = (continent - 0.525) * 16.0 + ridge * 4.5;
    let surface_r = SEA_RADIUS_CELLS + elevation;
    let mut sdf = dist - surface_r;

    if dist > SEA_RADIUS_CELLS + 1.0 && dist < SEA_RADIUS_CELLS + 9.0 {
        let cave = (fbm3(gx * 0.085 + 1.5, gy * 0.085 - 2.2, gz * 0.085 + 3.7, 3) - 0.5) * 4.5;
        let w = ((dist - (SEA_RADIUS_CELLS + 1.0)) / 4.0).clamp(0.0, 1.0);
        sdf += cave * w;
    }

    sdf
}

#[inline]
fn idx3(x: usize, y: usize, z: usize) -> usize {
    (z * N + y) * N + x
}

#[inline]
fn sample_sdf(field: &[f32], x: f32, y: f32, z: f32) -> f32 {
    let x = x.clamp(0.0, (N - 2) as f32);
    let y = y.clamp(0.0, (N - 2) as f32);
    let z = z.clamp(0.0, (N - 2) as f32);
    let ix = x.floor() as usize;
    let iy = y.floor() as usize;
    let iz = z.floor() as usize;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let fz = z - iz as f32;

    let c000 = field[idx3(ix, iy, iz)];
    let c100 = field[idx3(ix + 1, iy, iz)];
    let c010 = field[idx3(ix, iy + 1, iz)];
    let c110 = field[idx3(ix + 1, iy + 1, iz)];
    let c001 = field[idx3(ix, iy, iz + 1)];
    let c101 = field[idx3(ix + 1, iy, iz + 1)];
    let c011 = field[idx3(ix, iy + 1, iz + 1)];
    let c111 = field[idx3(ix + 1, iy + 1, iz + 1)];

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

fn sdf_gradient_normal(field: &[f32], x: f32, y: f32, z: f32) -> [f32; 3] {
    let e = 0.75;
    let dx = sample_sdf(field, x + e, y, z) - sample_sdf(field, x - e, y, z);
    let dy = sample_sdf(field, x, y + e, z) - sample_sdf(field, x, y - e, z);
    let dz = sample_sdf(field, x, y, z + e) - sample_sdf(field, x, y, z - e);
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
    [dx / len, dy / len, dz / len]
}

fn planet_biome_color_and_ao(field: &[f32], gx: f32, gy: f32, gz: f32, n: [f32; 3]) -> [f32; 4] {
    let mut ao = 1.0_f32;
    for &(step, weight) in &[(1.2_f32, 0.24_f32), (2.6, 0.18), (4.6, 0.14)] {
        let d = sample_sdf(field, gx + n[0] * step, gy + n[1] * step, gz + n[2] * step);
        let occ = (1.0 - (d / step).clamp(0.0, 1.0)) * weight;
        ao -= occ;
    }
    ao = ao.clamp(0.35, 1.0);

    let dx = gx - HALF;
    let dy = gy - HALF;
    let dz = gz - HALF;
    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
    let up = [dx / r, dy / r, dz / r];
    let lat = up[1].abs();
    let slope = (n[0] * up[0] + n[1] * up[1] + n[2] * up[2]).clamp(0.0, 1.0);
    let alt = r - SEA_RADIUS_CELLS;

    let moisture = value_noise_3d(up[0] * 4.2 + 7.1, up[1] * 4.2 - 3.3, up[2] * 4.2 + 1.9);
    let detail = value_noise_3d(gx * 0.22, gy * 0.22, gz * 0.22);

    let seabed = [0.22, 0.26, 0.24];
    let sand = [0.80, 0.71, 0.48];
    let grass = [0.20, 0.48, 0.18];
    let forest = [0.11, 0.30, 0.13];
    let rock = [0.28, 0.26, 0.25];
    let snow = [0.93, 0.96, 1.00];

    let mut col = if alt < -0.6 {
        seabed
    } else if alt < 1.1 {
        let t = ((alt + 0.6) / 1.7).clamp(0.0, 1.0);
        [
            sand[0] * (1.0 - t) + grass[0] * t,
            sand[1] * (1.0 - t) + grass[1] * t,
            sand[2] * (1.0 - t) + grass[2] * t,
        ]
    } else if lat > 0.76 + (moisture - 0.5) * 0.14 || alt > 6.2 + (detail - 0.5) * 1.6 {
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

/// Builds a Surface Nets dual-vertex grid at `stride` (1 = 128^3 LOD0, 2 = 64^3 LOD1, 4 = 32^3 LOD2).
fn build_dual_vertices_lod(field: &[f32], stride: usize, num_threads: usize) -> (usize, Vec<Option<Vertex>>) {
    let dim = (N - 1) / stride;
    let mut cell_vert: Vec<Option<Vertex>> = vec![None; dim * dim * dim];
    let c_slices = dim.div_ceil(num_threads);

    std::thread::scope(|s| {
        for (ti, chunk) in cell_vert.chunks_mut(c_slices * dim * dim).enumerate() {
            let z_start = ti * c_slices;
            s.spawn(move || {
                let z_count = chunk.len() / (dim * dim);
                for dz in 0..z_count {
                    let cz = z_start + dz;
                    let gz0 = cz * stride;
                    for cy in 0..dim {
                        let gy0 = cy * stride;
                        let row_off = (dz * dim + cy) * dim;
                        for cx in 0..dim {
                            let gx0 = cx * stride;
                            let vals = [
                                field[idx3(gx0, gy0, gz0)],
                                field[idx3(gx0 + stride, gy0, gz0)],
                                field[idx3(gx0, gy0 + stride, gz0)],
                                field[idx3(gx0 + stride, gy0 + stride, gz0)],
                                field[idx3(gx0, gy0, gz0 + stride)],
                                field[idx3(gx0 + stride, gy0, gz0 + stride)],
                                field[idx3(gx0, gy0 + stride, gz0 + stride)],
                                field[idx3(gx0 + stride, gy0 + stride, gz0 + stride)],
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
                            let gx = gx0 as f32 + (sum[0] / crossings) * stride as f32;
                            let gy = gy0 as f32 + (sum[1] / crossings) * stride as f32;
                            let gz = gz0 as f32 + (sum[2] / crossings) * stride as f32;

                            let n = sdf_gradient_normal(field, gx, gy, gz);
                            let tangent = if n[1].abs() < 0.9 {
                                let tx = -n[2];
                                let tz = n[0];
                                let l = (tx * tx + tz * tz).sqrt().max(1e-5);
                                [tx / l, 0.0, tz / l]
                            } else {
                                [1.0, 0.0, 0.0]
                            };
                            let color = planet_biome_color_and_ao(field, gx, gy, gz, n);

                            chunk[row_off + cx] = Some(Vertex {
                                position: [
                                    (gx - HALF) * CELL_SIZE,
                                    (gy - HALF) * CELL_SIZE,
                                    (gz - HALF) * CELL_SIZE,
                                ],
                                _pad0: 0.0,
                                normal: n,
                                _pad1: 0.0,
                                tangent,
                                _pad2: 0.0,
                                uv: [gx * 0.08, gz * 0.08],
                                _pad3: [0.0, 0.0],
                                color,
                            });
                        }
                    }
                }
            });
        }
    });

    (dim, cell_vert)
}

/// Extracts Surface Nets quads for one spatial chunk `(chx, chy, chz)` at the given `stride` LOD.
fn extract_chunk_lod(
    field: &[f32],
    dim: usize,
    cell_vert: &[Option<Vertex>],
    stride: usize,
    chx: usize,
    chy: usize,
    chz: usize,
) -> (Vec<Vertex>, Vec<u32>) {
    let chunk_cells = CHUNK / stride;
    let x0 = (chx * chunk_cells).max(1);
    let x1 = ((chx + 1) * chunk_cells).min(dim);
    let y0 = (chy * chunk_cells).max(1);
    let y1 = ((chy + 1) * chunk_cells).min(dim);
    let z0 = (chz * chunk_cells).max(1);
    let z1 = ((chz + 1) * chunk_cells).min(dim);

    let cell_idx = |x: usize, y: usize, z: usize| (z * dim + y) * dim + x;
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let mut emit_quad = |c0: usize, c1: usize, c2: usize, c3: usize| {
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
            // For coarse LOD1/LOD2 chunks, drop a small inward skirt toward planet center on border
            // quads to seal T-junction cracks against finer LOD0/LOD1 neighbors with ZERO Z-fighting!
            if stride > 1 {
                let skirt_depth = 1.15 * stride as f32 * CELL_SIZE;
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
                // Connect the 4 outer edges of the border quad to their inward skirt vertices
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

    for z in z0..z1 {
        let gz = z * stride;
        for y in y0..y1 {
            let gy = y * stride;
            for x in x0..x1 {
                let gx = x * stride;
                let v0 = field[idx3(gx, gy, gz)] < 0.0;
                if gx + stride < N && v0 != (field[idx3(gx + stride, gy, gz)] < 0.0) {
                    emit_quad(
                        cell_idx(x, y - 1, z - 1),
                        cell_idx(x, y, z - 1),
                        cell_idx(x, y, z),
                        cell_idx(x, y - 1, z),
                    );
                }
                if gy + stride < N && v0 != (field[idx3(gx, gy + stride, gz)] < 0.0) {
                    emit_quad(
                        cell_idx(x - 1, y, z - 1),
                        cell_idx(x - 1, y, z),
                        cell_idx(x, y, z),
                        cell_idx(x, y, z - 1),
                    );
                }
                if gz + stride < N && v0 != (field[idx3(gx, gy, gz + stride)] < 0.0) {
                    emit_quad(
                        cell_idx(x - 1, y - 1, z),
                        cell_idx(x, y - 1, z),
                        cell_idx(x, y, z),
                        cell_idx(x - 1, y, z),
                    );
                }
            }
        }
    }

    (verts, indices)
}

pub fn build_smooth_voxel_scene() -> LoadedScene {
    let _span = tracing::info_span!("build_smooth_voxel_planet_lod").entered();

    // 1. Evaluate 128^3 Spherical Planet SDF in parallel
    let mut field = vec![0.0_f32; N * N * N];
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let slices_per_thread = N.div_ceil(num_threads);
    std::thread::scope(|s| {
        for (ti, chunk) in field.chunks_mut(slices_per_thread * N * N).enumerate() {
            let z_start = ti * slices_per_thread;
            s.spawn(move || {
                let z_count = chunk.len() / (N * N);
                for dz in 0..z_count {
                    let z = z_start + dz;
                    let zf = z as f32;
                    for y in 0..N {
                        let yf = y as f32;
                        let row_off = (dz * N + y) * N;
                        for x in 0..N {
                            chunk[row_off + x] = eval_planet_sdf(x as f32, yf, zf);
                        }
                    }
                }
            });
        }
    });

    // 2. Build 3 distance-adaptive Surface Nets LOD pyramids: LOD0 (128^3), LOD1 (64^3), LOD2 (32^3)
    let (dim0, cv0) = build_dual_vertices_lod(&field, 1, num_threads);
    let (dim1, cv1) = build_dual_vertices_lod(&field, 2, num_threads);
    let (dim2, cv2) = build_dual_vertices_lod(&field, 4, num_threads);

    // 3. Emit 8x8x8 spatial chunks with 3 consecutive LOD MeshAssets per active chunk!
    let mut geometry = SceneGeometry {
        vertices: Vec::new(),
        meshlets: Vec::new(),
        meshlet_vertices: Vec::new(),
        meshlet_triangles: Vec::new(),
        assets: Vec::new(),
        total_triangles: 0,
    };
    let mut seeds = Vec::new();
    let chunks_per_axis = N / CHUNK; // 8

    for chz in 0..chunks_per_axis {
        for chy in 0..chunks_per_axis {
            for chx in 0..chunks_per_axis {
                let (v0, i0) = extract_chunk_lod(&field, dim0, &cv0, 1, chx, chy, chz);
                if i0.is_empty() {
                    continue;
                }
                let (v1, i1) = extract_chunk_lod(&field, dim1, &cv1, 2, chx, chy, chz);
                let (v2, i2) = extract_chunk_lod(&field, dim2, &cv2, 4, chx, chy, chz);

                let lod0_idx = geometry.assets.len() as u32;
                geometry.append_mesh(&v0, &i0);
                if !i1.is_empty() && !i2.is_empty() {
                    geometry.append_mesh(&v1, &i1);
                    geometry.append_mesh(&v2, &i2);
                    seeds.push(OrbitSeed {
                        orbit_params: [0.0, 0.0, 0.0, 0.0],
                        transform_params: [0.0, 1.0, 0.0, 0.0],
                        tint_roughness: [1.0, 1.0, 1.0, 1.0],
                        // material_mesh.z = 2.0 -> 3-tier GPU distance-adaptive tessellation!
                        material_mesh: [0.0, lod0_idx as f32, 2.0, SHADER_SLOT_OPENPBR as f32],
                    });
                } else {
                    seeds.push(OrbitSeed {
                        orbit_params: [0.0, 0.0, 0.0, 0.0],
                        transform_params: [0.0, 1.0, 0.0, 0.0],
                        tint_roughness: [1.0, 1.0, 1.0, 1.0],
                        material_mesh: [0.0, lod0_idx as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
                    });
                }
            }
        }
    }

    // 4. Glossy spherical ocean shell (radius = 50.0 world units)
    let ocean_radius = SEA_RADIUS_CELLS * CELL_SIZE;
    let (mut ocean_v, ocean_i) = generate_uv_sphere(ocean_radius, 96, 64);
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

    // 5. Orbiting smooth moon high above the colossal planet
    let (mut moon_v, moon_i) = generate_uv_sphere(9.0, 48, 32);
    for v in &mut moon_v {
        let n = fbm3(v.position[0] * 0.25, v.position[1] * 0.25, v.position[2] * 0.25, 3);
        let c = 0.42 + n * 0.28;
        v.color = [c, c, c * 1.03, 1.0];
    }
    let moon_asset = geometry.assets.len() as u32;
    geometry.append_mesh(&moon_v, &moon_i);
    seeds.push(OrbitSeed {
        orbit_params: [86.0, 0.10, 0.65, 8.0],
        transform_params: [12.0, 1.0, 0.18, 0.04],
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
        lod_meshes = geometry.assets.len(),
        chunks = total_draws,
        meshlets = geometry.meshlets.len(),
        triangles = geometry.total_triangles,
        "Generated Colossal 116-unit Smooth Voxel Planet (3-LOD GPU Distance Tessellation)"
    );

    LoadedScene {
        name: "Colossal Smooth Planet (3-LOD)".into(),
        geometry,
        textures,
        materials,
        seeds,
        default_instances: total_draws,
        preset_counts: [total_draws, total_draws, total_draws, total_draws],
        camera_distance: 98.0,
    }
}
