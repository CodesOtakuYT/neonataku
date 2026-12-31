use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

pub fn discover_scene_catalog(initial: Option<&Path>) -> (Vec<Option<PathBuf>>, usize) {
    let mut catalog: Vec<Option<PathBuf>> = Vec::new();
    catalog.push(Some(PathBuf::from("builtin:octree-planet")));
    catalog.push(Some(PathBuf::from("builtin:smooth-voxel")));
    catalog.push(Some(PathBuf::from("builtin:voxel-planet")));
    let sponza = PathBuf::from("assets/Sponza/Sponza.gltf");
    if sponza.is_file() {
        catalog.push(Some(sponza));
    }
    if let Ok(entries) = std::fs::read_dir("assets") {
        let mut glbs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("glb"))
            .collect();
        glbs.sort();
        for p in glbs {
            catalog.push(Some(p));
        }
    }
    // Always include the 16K Procedural Galaxy stress-test scene at the end!
    catalog.push(None);

    let active_idx = match initial {
        Some(init_p) => {
            let init_name = init_p.file_name();
            catalog
                .iter()
                .position(|entry| {
                    entry
                        .as_deref()
                        .and_then(Path::file_name)
                        == init_name
                })
                .unwrap_or(0)
        }
        None => catalog.len().saturating_sub(1),
    };
    (catalog, active_idx)
}

use crate::gltf_loader::{LoadedScene, load_gltf_scene};
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry};
use crate::texture::{TextureSource, generate_pbr_texture_set, solid_texture_1x1};
use crate::vulkan::{DEFAULT_INSTANCES, MAX_INSTANCES, SHADER_SLOT_HOLO, SHADER_SLOT_OPENPBR};

pub fn render_mode_name(mode: u32) -> &'static str {
    match mode {
        0 => "OpenPBR + Holo (Multi-Shader DGC)",
        1 => "Meshlet Clusters (64v/124t)",
        _ => "World Normals",
    }
}

/// Deterministic hash in `[0.0, 1.0)` for procedural 16,384-object spiral galaxy layout.
#[inline]
fn hash_f32(mut x: u32) -> f32 {
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    (x as f32) / (u32::MAX as f32)
}

/// Generates `count` static `OrbitSeed`s uploaded ONCE to GPU memory; all live orbital kinematics,
/// frustum culling, and automatic LOD0/LOD1 selection run 100% on the GPU in `cull.comp.slang`!
pub fn generate_galaxy_seeds(count: usize) -> Vec<OrbitSeed> {
    let mut seeds = Vec::with_capacity(count);

    // 0: Central Hero Torus Knot (LOD0 always, warm titanium-gold MaterialX OpenPBR)
    seeds.push(OrbitSeed {
        orbit_params: [0.0, 0.0, 0.0, 0.0],
        transform_params: [0.0, 1.15, 0.45, 0.28],
        tint_roughness: [1.05, 0.94, 0.80, 0.70],
        material_mesh: [0.0, 0.0, 1.0, SHADER_SLOT_OPENPBR as f32],
    });

    // 1..=12: Inner orbital ring of 12 Beveled Cubes
    let cube_palette: [[f32; 3]; 6] = [
        [1.00, 0.50, 0.58],
        [0.32, 0.96, 0.78],
        [0.42, 0.68, 1.00],
        [1.00, 0.82, 0.36],
        [0.82, 0.56, 1.00],
        [0.32, 0.90, 1.00],
    ];
    for i in 0..12usize {
        if seeds.len() >= count {
            break;
        }
        let c = cube_palette[i % cube_palette.len()];
        seeds.push(OrbitSeed {
            orbit_params: [2.25, 0.28, (i as f32 / 12.0) * TAU, 0.48],
            transform_params: [0.0, 0.46, 0.75, 0.55],
            tint_roughness: [c[0], c[1], c[2], 0.65 + 0.45 * ((i % 3) as f32 / 2.0)],
            material_mesh: [0.0, 2.0, 1.0, SHADER_SLOT_OPENPBR as f32],
        });
    }

    // 13..=20: 8 Holographic Tech Rings in mid orbit
    let holo_palette: [[f32; 3]; 4] = [
        [0.20, 0.92, 1.00],
        [1.00, 0.32, 0.78],
        [0.38, 1.00, 0.62],
        [1.00, 0.68, 0.22],
    ];
    for i in 0..8usize {
        if seeds.len() >= count {
            break;
        }
        let c = holo_palette[i % holo_palette.len()];
        seeds.push(OrbitSeed {
            orbit_params: [3.05, -0.34, (i as f32 / 8.0) * TAU, 0.85],
            transform_params: [0.0, 0.66, 0.85, 0.65],
            tint_roughness: [c[0], c[1], c[2], 0.30],
            material_mesh: [0.0, 6.0, 1.0, SHADER_SLOT_HOLO as f32],
        });
    }

    // 21..count: 4-arm 3D spiral galaxy + halo spanning radius 3.8..42.0!
    while seeds.len() < count {
        let idx = seeds.len() as u32;
        let r0 = hash_f32(idx * 4 + 1);
        let r1 = hash_f32(idx * 4 + 2);
        let r2 = hash_f32(idx * 4 + 3);
        let r3 = hash_f32(idx * 4 + 4);

        let arm = (idx % 4) as f32;
        let radial_t = r0.powf(0.72);
        let radius = 3.8 + radial_t * 38.0;
        let spiral_twist = radial_t * 4.8;
        let scatter = (r1 - 0.5) * (0.55 + radial_t * 0.9);
        let angle = (arm / 4.0) * TAU + spiral_twist + scatter;

        let orbit_speed = (0.36 / (1.0 + radial_t * 3.5)) * if idx % 7 == 0 { -1.0 } else { 1.0 };
        let base_y = (r2 - 0.5) * (3.2 + radial_t * 14.0);
        let vert_amp = 0.25 + r3 * 0.75;
        let scale = 0.24 + r3 * 0.42;

        let (lod0_idx, shader_slot, tint) = if idx % 5 == 0 {
            let c = holo_palette[(idx as usize) % holo_palette.len()];
            (6.0, SHADER_SLOT_HOLO as f32, c)
        } else {
            let lod0 = match idx % 3 {
                0 => 4.0, // Geodesic Orb
                1 => 2.0, // Beveled Cube
                _ => 0.0, // Torus Knot
            };
            let hue = angle + radial_t * 2.5;
            let c = [
                0.68 + 0.32 * hue.cos(),
                0.68 + 0.32 * (hue + 2.094).cos(),
                0.76 + 0.24 * (hue + 4.188).cos(),
            ];
            (lod0, SHADER_SLOT_OPENPBR as f32, c)
        };

        seeds.push(OrbitSeed {
            orbit_params: [radius, orbit_speed, angle, vert_amp],
            transform_params: [base_y, scale, 0.35 + r1 * 0.9, 0.25 + r2 * 0.7],
            tint_roughness: [tint[0], tint[1], tint[2], 0.42 + r2 * 0.65],
            material_mesh: [0.0, lod0_idx, 1.0, shader_slot],
        });
    }

    seeds
}

pub fn load_scene(gltf_path: Option<&Path>) -> Result<LoadedScene, String> {
    if gltf_path == Some(Path::new("builtin:octree-planet")) {
        let dist = std::env::var("NEONATAKU_CAM_ALT")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .map(|alt| crate::octree_planet::OCTREE_PLANET_RADIUS + alt)
            .unwrap_or(11_200.0);
        let d = crate::math::vec3_norm([0.39, 0.33, 0.86]);
        return Ok(crate::octree_planet::build_octree_planet_scene([
            d[0] * dist,
            d[1] * dist,
            d[2] * dist,
        ]));
    }
    if gltf_path == Some(Path::new("builtin:smooth-voxel")) {
        return Ok(crate::smooth_voxel::build_smooth_voxel_scene());
    }
    if gltf_path == Some(Path::new("builtin:voxel-planet")) {
        return Ok(crate::voxel_planet::build_voxel_planet_scene());
    }
    if let Some(path) = gltf_path {
        return load_gltf_scene(path, MAX_INSTANCES, SHADER_SLOT_OPENPBR);
    }
    let pbr = generate_pbr_texture_set(256);
    let textures = vec![
        TextureSource {
            tex: pbr.albedo,
            srgb: true,
        },
        TextureSource {
            tex: pbr.arm,
            srgb: false,
        },
        TextureSource {
            tex: pbr.normal,
            srgb: false,
        },
        solid_texture_1x1([0, 0, 0, 255], false),
    ];
    let materials = vec![MaterialGpu {
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        emissive_roughness: [0.0, 0.0, 0.0, 1.0],
        metallic_coat_normal_ao: [1.0, 0.65, 1.0, 1.0],
        albedo_tex_idx: 0,
        mr_tex_idx: 1,
        normal_tex_idx: 2,
        emissive_ao_packed: 3 | (1 << 16), // emissive = black(3), ao = arm.r(1)
    }];
    Ok(LoadedScene {
        name: "16K Procedural Galaxy".into(),
        geometry: SceneGeometry::build_showcase(),
        textures,
        materials,
        seeds: generate_galaxy_seeds(MAX_INSTANCES),
        default_instances: DEFAULT_INSTANCES,
        preset_counts: [256, 1_024, 4_096, MAX_INSTANCES as u32],
        camera_distance: 5.4,
    })
}
