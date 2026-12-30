use crate::gltf_loader::LoadedScene;
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry, Vertex};
use crate::texture::solid_texture_1x1;
use crate::vulkan::SHADER_SLOT_OPENPBR;

const NX: usize = 96;
const NY: usize = 48;
const NZ: usize = 96;
const CHUNK: usize = 16;
const CELL_SIZE: f32 = 4.8 / NX as f32; // ~4.8 x 2.4 x 4.8 world units
const SEA_LEVEL_Y: f32 = 13.5;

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
        freq *= 2.02;
    }
    sum / norm
}

/// Volumetric 3D terrain SDF: negative = solid rock/soil, positive = air.
/// Combines alpine peaks, a central river valley, natural stone arches/overhangs, and caves.
fn eval_terrain_sdf(gx: f32, gy: f32, gz: f32) -> f32 {
    // Normalized coordinates in [-1, 1]
    let ux = (gx / NX as f32) * 2.0 - 1.0;
    let uz = (gz / NZ as f32) * 2.0 - 1.0;

    // Gentle island falloff near borders so edges drop cleanly into the sea
    let edge_r = (ux * ux + uz * uz).sqrt();
    let island_mask = (1.0 - ((edge_r - 0.62).max(0.0) / 0.38).powi(2)).clamp(0.0, 1.0);

    // Multi-octave hills + ridged mountain peaks
    let base_h = fbm3(gx * 0.032 + 4.1, 0.0, gz * 0.032 - 2.7, 4);
    let ridge_n = fbm3(gx * 0.055 - 1.8, 0.0, gz * 0.055 + 6.3, 3);
    let ridge = (1.0 - (ridge_n * 2.0 - 1.0).abs()).powi(2);

    // Carve a winding central river valley along Z
    let river_center_x = 0.12 * (uz * 3.8).sin();
    let river_dist = (ux - river_center_x).abs();
    let river_cut = (1.0 - (river_dist / 0.24).min(1.0)).powi(2) * 10.0;

    let terrain_height = (6.0 + base_h * 22.0 + ridge * 13.0 - river_cut) * island_mask + 4.0;
    let mut sdf = gy - terrain_height;

    // 3D volumetric overhangs & cliff-side caves (true 3D SDF!)
    let overhang = (fbm3(gx * 0.065 + 2.0, gy * 0.085, gz * 0.065 - 3.0, 3) - 0.5) * 9.5;
    let overhang_weight = ((gy - 10.0) / 16.0).clamp(0.0, 1.0) * island_mask;
    sdf += overhang * overhang_weight;

    // Dramatic natural stone arch spanning the river valley near the center
    let arch_x = (gx - NX as f32 * 0.5) * 0.085;
    let arch_y = (gy - 18.0) * 0.10;
    let arch_z = (gz - NZ as f32 * 0.48) * 0.18;
    let arch_ring = ((arch_x * arch_x + arch_y * arch_y).sqrt() - 1.35).abs();
    let arch_sdf = (arch_ring * arch_ring + arch_z * arch_z).sqrt() - 0.36;
    if gy > 13.0 {
        // Smooth union (smin) of arch with terrain
        let k = 0.35;
        let a = sdf * 0.12;
        let b = arch_sdf;
        let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
        let blended = b * (1.0 - h) + a * h - k * h * (1.0 - h);
        sdf = blended / 0.12;
    }

    // Keep bottom solid & top open air
    if gy < 2.0 {
        sdf = sdf.min(gy - 2.0);
    }
    if gy > (NY - 2) as f32 {
        sdf = sdf.max(gy - (NY - 2) as f32);
    }
    sdf
}

#[inline]
fn idx3(x: usize, y: usize, z: usize) -> usize {
    (z * NY + y) * NX + x
}

#[inline]
fn sample_sdf(field: &[f32], x: f32, y: f32, z: f32) -> f32 {
    let x = x.clamp(0.0, (NX - 2) as f32);
    let y = y.clamp(0.0, (NY - 2) as f32);
    let z = z.clamp(0.0, (NZ - 2) as f32);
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

fn biome_color_and_ao(field: &[f32], gx: f32, gy: f32, gz: f32, n: [f32; 3]) -> [f32; 4] {
    // Volumetric SDF ambient occlusion along normal
    let mut ao = 1.0_f32;
    for &(step, weight) in &[(1.2_f32, 0.25_f32), (2.6, 0.20), (4.8, 0.15)] {
        let d = sample_sdf(field, gx + n[0] * step, gy + n[1] * step, gz + n[2] * step);
        let occ = (1.0 - (d / step).clamp(0.0, 1.0)) * weight;
        ao -= occ;
    }
    ao = ao.clamp(0.32, 1.0);

    // Slope + altitude biome blending
    let slope = n[1].clamp(0.0, 1.0);
    let noise_var = value_noise_3d(gx * 0.18, gy * 0.18, gz * 0.18);

    let sand = [0.76, 0.67, 0.46];
    let grass = [0.18, 0.46, 0.16];
    let forest = [0.10, 0.29, 0.12];
    let rock = [0.24, 0.23, 0.22];
    let snow = [0.92, 0.95, 0.99];

    let mut col = if gy < SEA_LEVEL_Y + 1.6 {
        let t = ((gy - (SEA_LEVEL_Y - 0.5)) / 2.1).clamp(0.0, 1.0);
        [
            sand[0] * (1.0 - t) + grass[0] * t,
            sand[1] * (1.0 - t) + grass[1] * t,
            sand[2] * (1.0 - t) + grass[2] * t,
        ]
    } else if gy > 33.5 + (noise_var - 0.5) * 3.5 {
        snow
    } else {
        let t = (noise_var * 1.4 - 0.2).clamp(0.0, 1.0);
        [
            grass[0] * (1.0 - t) + forest[0] * t,
            grass[1] * (1.0 - t) + forest[1] * t,
            grass[2] * (1.0 - t) + forest[2] * t,
        ]
    };

    // Steep cliffs & undersides become exposed granite rock
    let rock_blend = (1.0 - ((slope - 0.42) / 0.28).clamp(0.0, 1.0)).powf(1.2);
    col = [
        col[0] * (1.0 - rock_blend) + rock[0] * rock_blend,
        col[1] * (1.0 - rock_blend) + rock[1] * rock_blend,
        col[2] * (1.0 - rock_blend) + rock[2] * rock_blend,
    ];

    let v_jit = 0.92 + noise_var * 0.16;
    [
        (col[0] * v_jit * ao).clamp(0.0, 1.0),
        (col[1] * v_jit * ao).clamp(0.0, 1.0),
        (col[2] * v_jit * ao).clamp(0.0, 1.0),
        1.0,
    ]
}

/// 12 cube edges as pairs of corner indices in [0..8] where bit0=x, bit1=y, bit2=z.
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

pub fn build_smooth_voxel_scene() -> LoadedScene {
    let _span = tracing::info_span!("build_smooth_voxel_terrain").entered();

    // 1. Evaluate 96 x 48 x 96 3D scalar SDF field
    let mut field = vec![0.0_f32; NX * NY * NZ];
    for z in 0..NZ {
        for y in 0..NY {
            for x in 0..NX {
                field[idx3(x, y, z)] = eval_terrain_sdf(x as f32, y as f32, z as f32);
            }
        }
    }

    // 2. Surface Nets: compute one smooth dual vertex per sign-change cell
    let cx_dim = NX - 1;
    let cy_dim = NY - 1;
    let cz_dim = NZ - 1;
    let mut cell_vert: Vec<Option<Vertex>> = vec![None; cx_dim * cy_dim * cz_dim];
    let cell_idx = |x: usize, y: usize, z: usize| (z * cy_dim + y) * cx_dim + x;

    let half_x = NX as f32 * 0.5;
    let half_y = NY as f32 * 0.35;
    let half_z = NZ as f32 * 0.5;

    for z in 0..cz_dim {
        for y in 0..cy_dim {
            for x in 0..cx_dim {
                let vals = [
                    field[idx3(x, y, z)],
                    field[idx3(x + 1, y, z)],
                    field[idx3(x, y + 1, z)],
                    field[idx3(x + 1, y + 1, z)],
                    field[idx3(x, y, z + 1)],
                    field[idx3(x + 1, y, z + 1)],
                    field[idx3(x, y + 1, z + 1)],
                    field[idx3(x + 1, y + 1, z + 1)],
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

                // Average zero-crossing points across all sign-change edges of this cell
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
                let gx = x as f32 + sum[0] / crossings;
                let gy = y as f32 + sum[1] / crossings;
                let gz = z as f32 + sum[2] / crossings;

                let n = sdf_gradient_normal(&field, gx, gy, gz);
                let tangent = if n[1].abs() < 0.9 {
                    let tx = -n[2];
                    let tz = n[0];
                    let l = (tx * tx + tz * tz).sqrt().max(1e-5);
                    [tx / l, 0.0, tz / l]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let color = biome_color_and_ao(&field, gx, gy, gz, n);

                cell_vert[cell_idx(x, y, z)] = Some(Vertex {
                    position: [
                        (gx - half_x) * CELL_SIZE,
                        (gy - half_y) * CELL_SIZE,
                        (gz - half_z) * CELL_SIZE,
                    ],
                    _pad0: 0.0,
                    normal: n,
                    _pad1: 0.0,
                    tangent,
                    _pad2: 0.0,
                    uv: [gx * 0.1, gz * 0.1],
                    _pad3: [0.0, 0.0],
                    color,
                });
            }
        }
    }

    // 3. Emit chunked quads (16x16x16 spatial chunks) for GPU Compute Frustum Culling + DGC
    let mut geometry = SceneGeometry {
        vertices: Vec::new(),
        meshlets: Vec::new(),
        meshlet_vertices: Vec::new(),
        meshlet_triangles: Vec::new(),
        assets: Vec::new(),
        total_triangles: 0,
    };
    let mut seeds = Vec::new();

    let chunks_x = cx_dim.div_ceil(CHUNK);
    let chunks_y = cy_dim.div_ceil(CHUNK);
    let chunks_z = cz_dim.div_ceil(CHUNK);

    for chz in 0..chunks_z {
        for chy in 0..chunks_y {
            for chx in 0..chunks_x {
                let x0 = (chx * CHUNK).max(1);
                let x1 = ((chx + 1) * CHUNK).min(cx_dim);
                let y0 = (chy * CHUNK).max(1);
                let y1 = ((chy + 1) * CHUNK).min(cy_dim);
                let z0 = (chz * CHUNK).max(1);
                let z1 = ((chz + 1) * CHUNK).min(cz_dim);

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
                        // Guarantee outward CCW winding using the exact SDF gradient normal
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
                            indices.extend_from_slice(&[
                                base,
                                base + 2,
                                base + 1,
                                base,
                                base + 3,
                                base + 2,
                            ]);
                        } else {
                            indices.extend_from_slice(&[
                                base,
                                base + 1,
                                base + 2,
                                base,
                                base + 2,
                                base + 3,
                            ]);
                        }
                    }
                };

                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let v0 = field[idx3(x, y, z)] < 0.0;
                            if x + 1 < NX && v0 != (field[idx3(x + 1, y, z)] < 0.0) {
                                emit_quad(
                                    cell_idx(x, y - 1, z - 1),
                                    cell_idx(x, y, z - 1),
                                    cell_idx(x, y, z),
                                    cell_idx(x, y - 1, z),
                                );
                            }
                            if y + 1 < NY && v0 != (field[idx3(x, y + 1, z)] < 0.0) {
                                emit_quad(
                                    cell_idx(x - 1, y, z - 1),
                                    cell_idx(x - 1, y, z),
                                    cell_idx(x, y, z),
                                    cell_idx(x, y, z - 1),
                                );
                            }
                            if z + 1 < NZ && v0 != (field[idx3(x, y, z + 1)] < 0.0) {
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

                if indices.is_empty() {
                    continue;
                }
                let asset_idx = geometry.assets.len() as u32;
                geometry.append_mesh(&verts, &indices);
                seeds.push(OrbitSeed {
                    orbit_params: [0.0, 0.0, 0.0, 0.0],
                    transform_params: [0.0, 1.0, 0.0, 0.0],
                    tint_roughness: [1.0, 1.0, 1.0, 1.0],
                    material_mesh: [0.0, asset_idx as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
                });
            }
        }
    }

    // 4. Add a glossy turquoise water plane at SEA_LEVEL_Y
    let wy = (SEA_LEVEL_Y - half_y) * CELL_SIZE;
    let w_ext = NX as f32 * 0.5 * CELL_SIZE;
    let water_verts = vec![
        Vertex {
            position: [-w_ext, wy, -w_ext],
            _pad0: 0.0,
            normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            tangent: [1.0, 0.0, 0.0],
            _pad2: 0.0,
            uv: [0.0, 0.0],
            _pad3: [0.0, 0.0],
            color: [0.06, 0.34, 0.52, 1.0],
        },
        Vertex {
            position: [-w_ext, wy, w_ext],
            _pad0: 0.0,
            normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            tangent: [1.0, 0.0, 0.0],
            _pad2: 0.0,
            uv: [0.0, 1.0],
            _pad3: [0.0, 0.0],
            color: [0.06, 0.34, 0.52, 1.0],
        },
        Vertex {
            position: [w_ext, wy, w_ext],
            _pad0: 0.0,
            normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            tangent: [1.0, 0.0, 0.0],
            _pad2: 0.0,
            uv: [1.0, 1.0],
            _pad3: [0.0, 0.0],
            color: [0.06, 0.34, 0.52, 1.0],
        },
        Vertex {
            position: [w_ext, wy, -w_ext],
            _pad0: 0.0,
            normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            tangent: [1.0, 0.0, 0.0],
            _pad2: 0.0,
            uv: [1.0, 0.0],
            _pad3: [0.0, 0.0],
            color: [0.06, 0.34, 0.52, 1.0],
        },
    ];
    let water_asset = geometry.assets.len() as u32;
    geometry.append_mesh(&water_verts, &[0, 1, 2, 0, 2, 3]);
    seeds.push(OrbitSeed {
        orbit_params: [0.0, 0.0, 0.0, 0.0],
        transform_params: [0.0, 1.0, 0.0, 0.0],
        tint_roughness: [1.0, 1.0, 1.0, 1.0],
        material_mesh: [1.0, water_asset as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
    });

    // 5. Bindless 1x1 PBR textures & 2 materials (Smooth Terrain + Glossy Water)
    let textures = vec![
        solid_texture_1x1([255, 255, 255, 255], true),
        solid_texture_1x1([255, 255, 255, 255], false),
        solid_texture_1x1([128, 128, 255, 255], false),
        solid_texture_1x1([0, 0, 0, 255], false),
    ];
    let materials = vec![
        // 0: Smooth Terrain (matte grass/rock/snow)
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.84],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
        // 1: Reflective Turquoise Water
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.10],
            metallic_coat_normal_ao: [0.06, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
    ];

    let total_draws = seeds.len() as u32;
    tracing::info!(
        chunks = geometry.assets.len(),
        draws = total_draws,
        meshlets = geometry.meshlets.len(),
        triangles = geometry.total_triangles,
        "Generated Surface Nets Smooth Voxel Terrain (96x48x96 + stone arch + water)"
    );

    LoadedScene {
        name: "Smooth Voxel Terrain".into(),
        geometry,
        textures,
        materials,
        seeds,
        default_instances: total_draws,
        preset_counts: [total_draws, total_draws, total_draws, total_draws],
        camera_distance: 4.6,
    }
}
