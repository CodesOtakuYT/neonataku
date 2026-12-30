use std::f32::consts::TAU;

use crate::gltf_loader::LoadedScene;
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry, Vertex};
use crate::texture::solid_texture_1x1;
use crate::vulkan::SHADER_SLOT_OPENPBR;

const GRID: usize = 80;
const CHUNK: usize = 16;
const CHUNKS_PER_AXIS: usize = GRID / CHUNK; // 5x5x5 = 125 spatial chunks
const HALF: f32 = GRID as f32 * 0.5;
const VOXEL_SIZE: f32 = 2.6 / GRID as f32; // Planet diameter ~2.4 world units

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Voxel {
    Air = 0,
    DeepWater = 1,
    ShallowWater = 2,
    Sand = 3,
    Grass = 4,
    Forest = 5,
    Rock = 6,
    Snow = 7,
    Wood = 8,
    Leaves = 9,
    Magma = 10,
    Ice = 11,
    MoonRock = 12,
    Cloud = 13,
}

impl Voxel {
    #[inline]
    fn is_solid(self) -> bool {
        !matches!(self, Voxel::Air)
    }

    /// Material bucket: 0 = Terrain (matte), 1 = Water/Ice (glossy), 2 = Magma (emissive), 3 = Cloud, 4 = Moon
    #[inline]
    fn mat_bucket(self) -> usize {
        match self {
            Voxel::DeepWater | Voxel::ShallowWater | Voxel::Ice => 1,
            Voxel::Magma => 2,
            Voxel::Cloud => 3,
            Voxel::MoonRock => 4,
            _ => 0,
        }
    }

    #[inline]
    fn base_color(self, jitter: f32) -> [f32; 3] {
        let j = 1.0 + (jitter - 0.5) * 0.14;
        let c = match self {
            Voxel::Air => [0.0, 0.0, 0.0],
            Voxel::DeepWater => [0.04, 0.16, 0.42],
            Voxel::ShallowWater => [0.08, 0.44, 0.62],
            Voxel::Sand => [0.84, 0.74, 0.50],
            Voxel::Grass => [0.24, 0.58, 0.22],
            Voxel::Forest => [0.13, 0.36, 0.16],
            Voxel::Rock => [0.42, 0.40, 0.38],
            Voxel::Snow => [0.92, 0.95, 0.99],
            Voxel::Wood => [0.36, 0.22, 0.12],
            Voxel::Leaves => [0.18, 0.48, 0.18],
            Voxel::Magma => [1.00, 0.34, 0.06],
            Voxel::Ice => [0.70, 0.88, 0.98],
            Voxel::MoonRock => [0.58, 0.58, 0.60],
            Voxel::Cloud => [0.97, 0.98, 1.00],
        };
        [
            (c[0] * j).clamp(0.0, 1.0),
            (c[1] * j).clamp(0.0, 1.0),
            (c[2] * j).clamp(0.0, 1.0),
        ]
    }
}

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

#[inline]
fn idx3(x: usize, y: usize, z: usize, size: usize) -> usize {
    (z * size + y) * size + x
}

#[inline]
fn sample_grid(grid: &[Voxel], size: usize, x: i32, y: i32, z: i32) -> Voxel {
    if x < 0 || y < 0 || z < 0 || x >= size as i32 || y >= size as i32 || z >= size as i32 {
        return Voxel::Air;
    }
    grid[idx3(x as usize, y as usize, z as usize, size)]
}

/// 6 cube face definitions: (normal, tangent, 4 corner offsets in unit cube [0..1]^3, u_axis, v_axis)
struct FaceDef {
    dir: [i32; 3],
    normal: [f32; 3],
    tangent: [f32; 3],
    corners: [[f32; 3]; 4],
    /// For each corner, the 2 tangent-plane neighbor offsets for baked voxel AO
    ao_u: [i32; 3],
    ao_v: [i32; 3],
    corner_signs: [[i32; 2]; 4],
}

const FACES: [FaceDef; 6] = [
    // +X
    FaceDef {
        dir: [1, 0, 0],
        normal: [1.0, 0.0, 0.0],
        tangent: [0.0, 0.0, -1.0],
        corners: [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
        ao_u: [0, 1, 0],
        ao_v: [0, 0, 1],
        corner_signs: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    },
    // -X
    FaceDef {
        dir: [-1, 0, 0],
        normal: [-1.0, 0.0, 0.0],
        tangent: [0.0, 0.0, 1.0],
        corners: [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ao_u: [0, 1, 0],
        ao_v: [0, 0, 1],
        corner_signs: [[-1, 1], [1, 1], [1, -1], [-1, -1]],
    },
    // +Y
    FaceDef {
        dir: [0, 1, 0],
        normal: [0.0, 1.0, 0.0],
        tangent: [1.0, 0.0, 0.0],
        corners: [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
        ao_u: [1, 0, 0],
        ao_v: [0, 0, 1],
        corner_signs: [[-1, -1], [-1, 1], [1, 1], [1, -1]],
    },
    // -Y
    FaceDef {
        dir: [0, -1, 0],
        normal: [0.0, -1.0, 0.0],
        tangent: [1.0, 0.0, 0.0],
        corners: [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
        ao_u: [1, 0, 0],
        ao_v: [0, 0, 1],
        corner_signs: [[-1, 1], [-1, -1], [1, -1], [1, 1]],
    },
    // +Z
    FaceDef {
        dir: [0, 0, 1],
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        corners: [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        ao_u: [1, 0, 0],
        ao_v: [0, 1, 0],
        corner_signs: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    },
    // -Z
    FaceDef {
        dir: [0, 0, -1],
        normal: [0.0, 0.0, -1.0],
        tangent: [-1.0, 0.0, 0.0],
        corners: [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        ao_u: [1, 0, 0],
        ao_v: [0, 1, 0],
        corner_signs: [[1, -1], [-1, -1], [-1, 1], [1, 1]],
    },
];

const CORNER_UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

fn emit_voxel_region(
    grid: &[Voxel],
    size: usize,
    half: f32,
    voxel_size: f32,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    z0: usize,
    z1: usize,
    bucket_filter: usize,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    for z in z0..z1 {
        for y in y0..y1 {
            for x in x0..x1 {
                let v = grid[idx3(x, y, z, size)];
                if !v.is_solid() || v.mat_bucket() != bucket_filter {
                    continue;
                }
                let jitter = hash3(x as i32, y as i32, z as i32);
                let col = v.base_color(jitter);
                let ix = x as i32;
                let iy = y as i32;
                let iz = z as i32;

                for face in &FACES {
                    let nx = ix + face.dir[0];
                    let ny = iy + face.dir[1];
                    let nz = iz + face.dir[2];
                    if sample_grid(grid, size, nx, ny, nz).is_solid() {
                        continue;
                    }

                    let base = verts.len() as u32;
                    let mut ao_vals = [1.0_f32; 4];

                    for c in 0..4 {
                        let su = face.corner_signs[c][0];
                        let sv = face.corner_signs[c][1];
                        let s1 = sample_grid(
                            grid,
                            size,
                            nx + face.ao_u[0] * su,
                            ny + face.ao_u[1] * su,
                            nz + face.ao_u[2] * su,
                        )
                        .is_solid() as u32;
                        let s2 = sample_grid(
                            grid,
                            size,
                            nx + face.ao_v[0] * sv,
                            ny + face.ao_v[1] * sv,
                            nz + face.ao_v[2] * sv,
                        )
                        .is_solid() as u32;
                        let corner = if s1 == 1 && s2 == 1 {
                            1
                        } else {
                            sample_grid(
                                grid,
                                size,
                                nx + face.ao_u[0] * su + face.ao_v[0] * sv,
                                ny + face.ao_u[1] * su + face.ao_v[1] * sv,
                                nz + face.ao_u[2] * su + face.ao_v[2] * sv,
                            )
                            .is_solid() as u32
                        };
                        let occ = s1 + s2 + corner; // 0..3
                        let ao = match occ {
                            0 => 1.00,
                            1 => 0.78,
                            2 => 0.58,
                            _ => 0.40,
                        };
                        ao_vals[c] = ao;

                        let px = (x as f32 + face.corners[c][0] - half) * voxel_size;
                        let py = (y as f32 + face.corners[c][1] - half) * voxel_size;
                        let pz = (z as f32 + face.corners[c][2] - half) * voxel_size;
                        verts.push(Vertex {
                            position: [px, py, pz],
                            _pad0: 0.0,
                            normal: face.normal,
                            _pad1: 0.0,
                            tangent: face.tangent,
                            _pad2: 0.0,
                            uv: CORNER_UVS[c],
                            _pad3: [0.0, 0.0],
                            color: [col[0] * ao, col[1] * ao, col[2] * ao, 1.0],
                        });
                    }

                    // Flip quad diagonal to prevent AO interpolation anisotropy
                    if ao_vals[0] + ao_vals[2] > ao_vals[1] + ao_vals[3] {
                        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                    } else {
                        indices.extend_from_slice(&[
                            base + 1,
                            base + 2,
                            base + 3,
                            base + 1,
                            base + 3,
                            base,
                        ]);
                    }
                }
            }
        }
    }

    (verts, indices)
}

pub fn build_voxel_planet_scene() -> LoadedScene {
    let _span = tracing::info_span!("build_voxel_planet").entered();

    // 1. Generate 80^3 voxel planet with continents, mountains, oceans, poles, magma vents & trees
    let mut grid = vec![Voxel::Air; GRID * GRID * GRID];
    let sea_radius = 29.0_f32;

    for z in 0..GRID {
        for y in 0..GRID {
            for x in 0..GRID {
                let dx = x as f32 + 0.5 - HALF;
                let dy = y as f32 + 0.5 - HALF;
                let dz = z as f32 + 0.5 - HALF;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > 38.5 {
                    continue;
                }
                let inv_d = if dist > 1e-4 { 1.0 / dist } else { 0.0 };
                let nx = dx * inv_d;
                let ny = dy * inv_d;
                let nz = dz * inv_d;

                // Continents + ridged mountains (balanced ~50% ocean / ~50% lush continents)
                let continent = fbm3(nx * 2.2 + 3.7, ny * 2.2 - 1.3, nz * 2.2 + 5.2, 4);
                let ridge_raw = fbm3(nx * 4.8 - 2.1, ny * 4.8 + 4.4, nz * 4.8 - 3.6, 3);
                let ridge = (1.0 - (ridge_raw * 2.0 - 1.0).abs()).powi(2);
                let moisture = fbm3(nx * 3.0 + 9.1, ny * 3.0 + 2.4, nz * 3.0 - 7.3, 3);

                let land_elevation = (continent - 0.50) * 14.0 + ridge * 3.6;
                let surface_r = sea_radius + land_elevation;

                let lat = ny.abs();
                let v = if dist <= surface_r {
                    let depth_below_surface = surface_r - dist;
                    if depth_below_surface > 2.5 {
                        Voxel::Rock
                    } else if surface_r < sea_radius - 0.4 {
                        Voxel::Sand
                    } else if lat > 0.78 + (continent - 0.5) * 0.14 {
                        Voxel::Snow
                    } else if surface_r > sea_radius + 5.2 {
                        Voxel::Snow
                    } else if surface_r > sea_radius + 3.2 {
                        // Volcanic magma pockets on select high peaks
                        if ridge > 0.70 && continent > 0.56 {
                            Voxel::Magma
                        } else {
                            Voxel::Rock
                        }
                    } else if surface_r < sea_radius + 1.1 {
                        Voxel::Sand
                    } else if moisture < 0.36 && lat < 0.40 {
                        Voxel::Sand
                    } else if moisture > 0.55 {
                        Voxel::Forest
                    } else {
                        Voxel::Grass
                    }
                } else if dist <= sea_radius {
                    if lat > 0.82 {
                        Voxel::Ice
                    } else if dist > sea_radius - 1.6 && surface_r > sea_radius - 2.8 {
                        Voxel::ShallowWater
                    } else {
                        Voxel::DeepWater
                    }
                } else {
                    Voxel::Air
                };

                grid[idx3(x, y, z, GRID)] = v;
            }
        }
    }

    // 1b. Scatter miniature voxel trees on Grass/Forest surface voxels
    let mut tree_voxels: Vec<(usize, usize, usize, Voxel)> = Vec::new();
    for z in 2..GRID - 2 {
        for y in 2..GRID - 2 {
            for x in 2..GRID - 2 {
                let v = grid[idx3(x, y, z, GRID)];
                if !matches!(v, Voxel::Grass | Voxel::Forest) {
                    continue;
                }
                let h = hash3(x as i32 * 7 + 13, y as i32 * 11, z as i32 * 17);
                let threshold = if v == Voxel::Forest { 0.945 } else { 0.982 };
                if h < threshold {
                    continue;
                }
                let dx = x as f32 + 0.5 - HALF;
                let dy = y as f32 + 0.5 - HALF;
                let dz = z as f32 + 0.5 - HALF;
                let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
                let ux = dx / len;
                let uy = dy / len;
                let uz = dz / len;
                let tx = (x as f32 + ux * 1.2).round() as i32;
                let ty = (y as f32 + uy * 1.2).round() as i32;
                let tz = (z as f32 + uz * 1.2).round() as i32;
                if sample_grid(&grid, GRID, tx, ty, tz) == Voxel::Air {
                    tree_voxels.push((tx as usize, ty as usize, tz as usize, Voxel::Wood));
                    let cx = (x as f32 + ux * 2.2).round() as i32;
                    let cy = (y as f32 + uy * 2.2).round() as i32;
                    let cz = (z as f32 + uz * 2.2).round() as i32;
                    for oz in -1..=1 {
                        for oy in -1..=1 {
                            for ox in -1..=1 {
                                if (ox as i32).abs() + (oy as i32).abs() + (oz as i32).abs() <= 1 {
                                    let lx = cx + ox;
                                    let ly = cy + oy;
                                    let lz = cz + oz;
                                    if lx >= 1
                                        && ly >= 1
                                        && lz >= 1
                                        && lx < (GRID - 1) as i32
                                        && ly < (GRID - 1) as i32
                                        && lz < (GRID - 1) as i32
                                        && sample_grid(&grid, GRID, lx, ly, lz) == Voxel::Air
                                    {
                                        tree_voxels.push((
                                            lx as usize,
                                            ly as usize,
                                            lz as usize,
                                            Voxel::Leaves,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (x, y, z, v) in tree_voxels {
        grid[idx3(x, y, z, GRID)] = v;
    }

    // 2. Mesh the 4x4x4 spatial chunks split into 3 material buckets (Terrain, Water, Magma)
    let mut geometry = SceneGeometry {
        vertices: Vec::new(),
        meshlets: Vec::new(),
        meshlet_vertices: Vec::new(),
        meshlet_triangles: Vec::new(),
        assets: Vec::new(),
        total_triangles: 0,
    };
    let mut seeds = Vec::new();

    for cz in 0..CHUNKS_PER_AXIS {
        for cy in 0..CHUNKS_PER_AXIS {
            for cx in 0..CHUNKS_PER_AXIS {
                for bucket in 0..3usize {
                    let (verts, indices) = emit_voxel_region(
                        &grid,
                        GRID,
                        HALF,
                        VOXEL_SIZE,
                        cx * CHUNK,
                        (cx + 1) * CHUNK,
                        cy * CHUNK,
                        (cy + 1) * CHUNK,
                        cz * CHUNK,
                        (cz + 1) * CHUNK,
                        bucket,
                    );
                    if indices.is_empty() {
                        continue;
                    }
                    let asset_idx = geometry.assets.len() as u32;
                    geometry.append_mesh(&verts, &indices);
                    seeds.push(OrbitSeed {
                        orbit_params: [0.0, 0.0, 0.0, 0.0],
                        transform_params: [0.0, 1.0, 0.0, 0.0],
                        tint_roughness: [1.0, 1.0, 1.0, 1.0],
                        material_mesh: [
                            bucket as f32,
                            asset_idx as f32,
                            0.0,
                            SHADER_SLOT_OPENPBR as f32,
                        ],
                    });
                }
            }
        }
    }

    // 3. Build an orbiting Voxel Cloud cluster (small 8x4x8 cloud puffs orbiting the planet)
    let cloud_size = 10usize;
    let mut cloud_grid = vec![Voxel::Air; cloud_size * cloud_size * cloud_size];
    for z in 1..cloud_size - 1 {
        for y in 3..6 {
            for x in 1..cloud_size - 1 {
                let dx = (x as f32 - 4.5) / 3.8;
                let dy = (y as f32 - 4.2) / 1.4;
                let dz = (z as f32 - 4.5) / 2.8;
                if dx * dx + dy * dy + dz * dz < 0.85 {
                    cloud_grid[idx3(x, y, z, cloud_size)] = Voxel::Cloud;
                }
            }
        }
    }
    let (cloud_v, cloud_i) = emit_voxel_region(
        &cloud_grid,
        cloud_size,
        cloud_size as f32 * 0.5,
        VOXEL_SIZE * 0.85,
        0,
        cloud_size,
        0,
        cloud_size,
        0,
        cloud_size,
        3,
    );
    if !cloud_i.is_empty() {
        let cloud_asset = geometry.assets.len() as u32;
        geometry.append_mesh(&cloud_v, &cloud_i);
        for i in 0..10usize {
            let angle = (i as f32 / 10.0) * TAU;
            let lat_y = ((i as f32 * 1.618).sin()) * 0.72;
            let orbit_r = (1.55_f32 * 1.55 - lat_y * lat_y).max(0.5).sqrt();
            seeds.push(OrbitSeed {
                orbit_params: [orbit_r, 0.14 + (i % 3) as f32 * 0.03, angle, 0.04],
                transform_params: [lat_y, 0.75 + (i % 3) as f32 * 0.18, 0.08, 0.0],
                tint_roughness: [1.0, 1.0, 1.0, 1.0],
                material_mesh: [3.0, cloud_asset as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
            });
        }
    }

    // 4. Build an orbiting Cratered Voxel Moon (16^3 voxel sphere)
    let moon_size = 16usize;
    let moon_half = moon_size as f32 * 0.5;
    let mut moon_grid = vec![Voxel::Air; moon_size * moon_size * moon_size];
    for z in 0..moon_size {
        for y in 0..moon_size {
            for x in 0..moon_size {
                let dx = x as f32 + 0.5 - moon_half;
                let dy = y as f32 + 0.5 - moon_half;
                let dz = z as f32 + 0.5 - moon_half;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let n = fbm3(dx * 0.28 + 1.1, dy * 0.28 - 2.3, dz * 0.28 + 0.7, 3);
                if d <= 6.2 + (n - 0.5) * 1.6 {
                    moon_grid[idx3(x, y, z, moon_size)] = Voxel::MoonRock;
                }
            }
        }
    }
    let (moon_v, moon_i) = emit_voxel_region(
        &moon_grid,
        moon_size,
        moon_half,
        VOXEL_SIZE * 0.9,
        0,
        moon_size,
        0,
        moon_size,
        0,
        moon_size,
        4,
    );
    if !moon_i.is_empty() {
        let moon_asset = geometry.assets.len() as u32;
        geometry.append_mesh(&moon_v, &moon_i);
        seeds.push(OrbitSeed {
            orbit_params: [2.35, 0.22, 0.75, 0.25],
            transform_params: [0.35, 1.0, 0.35, 0.12],
            tint_roughness: [1.0, 1.0, 1.0, 1.0],
            material_mesh: [4.0, moon_asset as f32, 0.0, SHADER_SLOT_OPENPBR as f32],
        });
    }

    // 5. Bindless 1x1 PBR textures & 5 biome materials
    let textures = vec![
        solid_texture_1x1([255, 255, 255, 255], true),  // 0: white albedo
        solid_texture_1x1([255, 255, 255, 255], false), // 1: neutral MR/AO (1.0)
        solid_texture_1x1([128, 128, 255, 255], false), // 2: flat normal
        solid_texture_1x1([0, 0, 0, 255], false),       // 3: black emissive
    ];
    let materials = vec![
        // 0: Terrain (matte rock/grass/sand/snow)
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.85],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
        // 1: Ocean Water & Polar Ice (smooth reflective)
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.14],
            metallic_coat_normal_ao: [0.05, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 3 | (1 << 16),
        },
        // 2: Volcanic Magma (emissive glow!)
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [3.2, 0.95, 0.18, 0.40],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 0 | (1 << 16),
        },
        // 3: Fluffy Voxel Clouds
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.04, 0.04, 0.05, 0.95],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 1,
            normal_tex_idx: 2,
            emissive_ao_packed: 0 | (1 << 16),
        },
        // 4: Cratered Voxel Moon
        MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.92],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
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
        "Generated procedural Voxel Planet (64^3 + clouds + orbiting moon)"
    );

    LoadedScene {
        name: "Voxel Planet".into(),
        geometry,
        textures,
        materials,
        seeds,
        default_instances: total_draws,
        preset_counts: [total_draws, total_draws, total_draws, total_draws],
        camera_distance: 3.8,
    }
}
