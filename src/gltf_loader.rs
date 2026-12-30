use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::Path;

use crate::math::{Mat4, Vec3, mat4_mul, vec3_add, vec3_cross, vec3_dot, vec3_len, vec3_norm, vec3_scale, vec3_sub};
use crate::mesh::{MaterialGpu, OrbitSeed, SceneGeometry, Vertex};
use crate::texture::{MipMode, TextureSource, build_mip_chain, solid_texture_1x1};

pub struct LoadedScene {
    pub name: String,
    pub geometry: SceneGeometry,
    pub textures: Vec<TextureSource>,
    pub materials: Vec<MaterialGpu>,
    pub seeds: Vec<OrbitSeed>,
    pub default_instances: u32,
    pub preset_counts: [u32; 4],
    pub camera_distance: f32,
}

fn transform_point(m: Mat4, p: Vec3) -> Vec3 {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn transform_dir(m: Mat4, v: Vec3) -> Vec3 {
    vec3_norm([
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ])
}

fn compute_missing_tangents(verts: &mut [Vertex], indices: &[u32]) {
    let mut tan_acc = vec![[0.0f32; 3]; verts.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = verts[i0].position;
        let p1 = verts[i1].position;
        let p2 = verts[i2].position;
        let uv0 = verts[i0].uv;
        let uv1 = verts[i1].uv;
        let uv2 = verts[i2].uv;

        let e1 = vec3_sub(p1, p0);
        let e2 = vec3_sub(p2, p0);
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            let t = [
                inv * (dv2 * e1[0] - dv1 * e2[0]),
                inv * (dv2 * e1[1] - dv1 * e2[1]),
                inv * (dv2 * e1[2] - dv1 * e2[2]),
            ];
            tan_acc[i0] = vec3_add(tan_acc[i0], t);
            tan_acc[i1] = vec3_add(tan_acc[i1], t);
            tan_acc[i2] = vec3_add(tan_acc[i2], t);
        }
    }

    for (v, &t_sum) in verts.iter_mut().zip(tan_acc.iter()) {
        let n = v.normal;
        let ortho = vec3_sub(t_sum, vec3_scale(n, vec3_dot(n, t_sum)));
        v.tangent = if vec3_len(ortho) > 1e-5 {
            vec3_norm(ortho)
        } else {
            let up = if n[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            vec3_norm(vec3_cross(up, n))
        };
    }
}

fn decode_gltf_image(img: &gltf::image::Data, mode: MipMode) -> TextureSource {
    let w = img.width;
    let h = img.height;
    let rgba: Vec<u8> = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for rgb in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for rg in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[rg[0], rg[1], 0, 255]);
            }
            out
        }
        _ => {
            // Fallback for 16-bit/float formats: convert to white if unsupported
            vec![255u8; (w * h * 4) as usize]
        }
    };
    let srgb = matches!(mode, MipMode::Srgb);
    TextureSource {
        tex: build_mip_chain(w, h, rgba, mode),
        srgb,
    }
}

/// Loads any `.glb` or `.gltf` file into Neonataku's bindless `ResourceHeapEXT` + BDA meshlet format.
pub fn load_gltf_scene(path: &Path, max_instances: usize, openpbr_slot: u32) -> Result<LoadedScene, String> {
    let _span = tracing::info_span!("load_gltf", path = %path.display()).entered();
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("Failed to import glTF '{}': {e}", path.display()))?;

    // Reserved bindless fallback textures:
    //   0 = 1x1 white sRGB (albedo / MR / AO default)
    //   1 = 1x1 flat normal (128, 128, 255) linear
    //   2 = 1x1 black linear (emissive default)
    let mut textures = vec![
        solid_texture_1x1([255, 255, 255, 255], true),
        solid_texture_1x1([128, 128, 255, 255], false),
        solid_texture_1x1([0, 0, 0, 255], false),
    ];

    // Deduplicate texture jobs by (image_index, mip_mode_tag); decode + mipgen in parallel below!
    let mut tex_cache: HashMap<(usize, u8), u32> = HashMap::new();
    let mut pending_tex_jobs: Vec<(usize, MipMode)> = Vec::new();
    let base_tex_count = textures.len() as u32;
    let mut get_tex = |img_idx: usize, mode: MipMode| -> u32 {
        let tag = match mode {
            MipMode::Srgb => 0,
            MipMode::Linear => 1,
            MipMode::NormalMap => 2,
        };
        if let Some(&slot) = tex_cache.get(&(img_idx, tag)) {
            return slot;
        }
        let slot = base_tex_count + pending_tex_jobs.len() as u32;
        pending_tex_jobs.push((img_idx, mode));
        tex_cache.insert((img_idx, tag), slot);
        slot
    };

    // Build bindless MaterialGpu[] table (slot 0 = default PBR material).
    let mut materials = Vec::new();
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let base_color_factor = pbr.base_color_factor();
        let albedo_tex_idx = pbr
            .base_color_texture()
            .map(|t| get_tex(t.texture().source().index(), MipMode::Srgb))
            .unwrap_or(0);
        let mr_tex_idx = pbr
            .metallic_roughness_texture()
            .map(|t| get_tex(t.texture().source().index(), MipMode::Linear))
            .unwrap_or(0);
        let (normal_tex_idx, normal_scale) = mat
            .normal_texture()
            .map(|t| (get_tex(t.texture().source().index(), MipMode::NormalMap), t.scale()))
            .unwrap_or((1, 1.0));
        let (ao_tex_idx, ao_strength) = mat
            .occlusion_texture()
            .map(|t| (get_tex(t.texture().source().index(), MipMode::Linear), t.strength()))
            .unwrap_or((0, 1.0));
        let emissive_factor = mat.emissive_factor();
        let emissive_tex_idx = mat
            .emissive_texture()
            .map(|t| get_tex(t.texture().source().index(), MipMode::Srgb))
            .unwrap_or(if emissive_factor.iter().any(|&c| c > 0.0) { 0 } else { 2 });

        let alpha_cutoff = match mat.alpha_mode() {
            gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
            _ => 0.0,
        };
        materials.push(MaterialGpu {
            base_color_factor: [
                base_color_factor[0],
                base_color_factor[1],
                base_color_factor[2],
                alpha_cutoff,
            ],
            emissive_roughness: [
                emissive_factor[0],
                emissive_factor[1],
                emissive_factor[2],
                pbr.roughness_factor(),
            ],
            metallic_coat_normal_ao: [pbr.metallic_factor(), 0.0, normal_scale, ao_strength],
            albedo_tex_idx,
            mr_tex_idx,
            normal_tex_idx,
            emissive_ao_packed: (emissive_tex_idx & 0xFFFF) | ((ao_tex_idx & 0xFFFF) << 16),
        });
    }
    if materials.is_empty() {
        materials.push(MaterialGpu {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_roughness: [0.0, 0.0, 0.0, 0.5],
            metallic_coat_normal_ao: [0.0, 0.0, 1.0, 1.0],
            albedo_tex_idx: 0,
            mr_tex_idx: 0,
            normal_tex_idx: 1,
            emissive_ao_packed: 2,
        });
    }

    // Walk scene node hierarchy and collect world-transformed primitives.
    let mut raw_prims: Vec<(Vec<Vertex>, Vec<u32>, u32)> = Vec::new();
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];

    fn visit_node(
        node: &gltf::Node<'_>,
        parent_xf: Mat4,
        buffers: &[gltf::buffer::Data],
        raw_prims: &mut Vec<(Vec<Vertex>, Vec<u32>, u32)>,
        min_p: &mut [f32; 3],
        max_p: &mut [f32; 3],
    ) {
        let local: Mat4 = node.transform().matrix();
        let world = mat4_mul(parent_xf, local);

        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(pos_iter) = reader.read_positions() else {
                    continue;
                };
                let positions: Vec<[f32; 3]> = pos_iter.collect();
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                let tangents: Option<Vec<[f32; 4]>> =
                    reader.read_tangents().map(|it| it.collect());
                let colors: Vec<[f32; 4]> = reader
                    .read_colors(0)
                    .map(|c| c.into_rgba_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());

                let mut verts = Vec::with_capacity(positions.len());
                for i in 0..positions.len() {
                    let wp = transform_point(world, positions[i]);
                    for k in 0..3 {
                        min_p[k] = min_p[k].min(wp[k]);
                        max_p[k] = max_p[k].max(wp[k]);
                    }
                    let wn = transform_dir(world, normals[i]);
                    let wt = tangents
                        .as_ref()
                        .map(|ts| transform_dir(world, [ts[i][0], ts[i][1], ts[i][2]]))
                        .unwrap_or([1.0, 0.0, 0.0]);
                    verts.push(Vertex {
                        position: wp,
                        _pad0: 0.0,
                        normal: wn,
                        _pad1: 0.0,
                        tangent: wt,
                        _pad2: 0.0,
                        uv: uvs[i],
                        _pad3: [0.0, 0.0],
                        color: colors[i],
                    });
                }
                if tangents.is_none() {
                    compute_missing_tangents(&mut verts, &indices);
                }

                let mat_idx = prim.material().index().unwrap_or(0) as u32;
                raw_prims.push((verts, indices, mat_idx));
            }
        }

        for child in node.children() {
            visit_node(&child, world, buffers, raw_prims, min_p, max_p);
        }
    }

    let identity: Mat4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            visit_node(&node, identity, &buffers, &mut raw_prims, &mut min_p, &mut max_p);
        }
    }

    if raw_prims.is_empty() {
        return Err(format!("glTF '{}' contained no triangle primitives", path.display()));
    }

    // Center & normalize the model to radius ~1.25 so any glTF frames cleanly in our orbit camera.
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let extent = [
        max_p[0] - min_p[0],
        max_p[1] - min_p[1],
        max_p[2] - min_p[2],
    ];
    let max_dim = extent[0].max(extent[1]).max(extent[2]).max(1e-4);
    let norm_scale = 2.4 / max_dim;

    // Run all texture mipmap chains + meshletization in parallel across CPU cores!
    let (decoded_textures, geometry, prim_assets) = std::thread::scope(|s| {
        let tex_handles: Vec<_> = pending_tex_jobs
            .iter()
            .map(|&(img_idx, mode)| {
                let img = &images[img_idx];
                s.spawn(move || decode_gltf_image(img, mode))
            })
            .collect();

        let mut geometry = SceneGeometry::new_empty();
        let mut prim_assets: Vec<(u32, u32)> = Vec::with_capacity(raw_prims.len());
        for (mut verts, indices, mat_idx) in raw_prims {
            for v in &mut verts {
                v.position = [
                    (v.position[0] - center[0]) * norm_scale,
                    (v.position[1] - center[1]) * norm_scale,
                    (v.position[2] - center[2]) * norm_scale,
                ];
            }
            let asset_idx = geometry.append_mesh(&verts, &indices);
            prim_assets.push((asset_idx, mat_idx));
        }

        let decoded: Vec<TextureSource> = tex_handles
            .into_iter()
            .map(|h| h.join().expect("texture decode worker panicked"))
            .collect();
        (decoded, geometry, prim_assets)
    });
    textures.extend(decoded_textures);

    // Build GPU OrbitSeed[] table:
    //   - First `prim_assets.len()` seeds: Hero glTF model at origin (gentle turntable rotation)
    //   - Additional copies in concentric orbital rings when user presses [2]/[3]/[4]!
    let prim_count = prim_assets.len();
    let mut seeds = Vec::with_capacity(max_instances);

    // Copy 0: Hero centered at origin
    for &(asset_idx, mat_idx) in &prim_assets {
        if seeds.len() >= max_instances {
            break;
        }
        seeds.push(OrbitSeed {
            orbit_params: [0.0, 0.0, 0.0, 0.0],
            transform_params: [0.0, 1.0, 0.0, 0.0],
            tint_roughness: [1.0, 1.0, 1.0, 1.0],
            material_mesh: [mat_idx as f32, asset_idx as f32, 0.0, openpbr_slot as f32],
        });
    }

    // Copies 1..: Orbital gallery rings so pressing 2/3/4 stress-tests instancing of the real glTF!
    let mut copy_idx = 1u32;
    while seeds.len() + prim_count <= max_instances {
        let ring = ((copy_idx - 1) / 8) as f32 + 1.0;
        let slot_in_ring = ((copy_idx - 1) % 8) as f32;
        let radius = 3.2 * ring;
        let angle = (slot_in_ring / 8.0) * TAU + ring * 0.45;
        let speed = 0.22 / ring * if copy_idx % 2 == 0 { 1.0 } else { -1.0 };
        let base_y = ((copy_idx as f32) * 1.7).sin() * (0.4 * ring);
        for &(asset_idx, mat_idx) in &prim_assets {
            seeds.push(OrbitSeed {
                orbit_params: [radius, speed, angle, 0.25],
                transform_params: [base_y, 0.72, 0.45, 0.0],
                tint_roughness: [1.0, 1.0, 1.0, 1.0],
                material_mesh: [mat_idx as f32, asset_idx as f32, 0.0, openpbr_slot as f32],
            });
        }
        copy_idx += 1;
    }

    let model_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "glTF".into());

    tracing::info!(
        model = %model_name,
        primitives = prim_count,
        materials = materials.len(),
        textures = textures.len(),
        meshlets = geometry.meshlets.len(),
        triangles = geometry.total_triangles,
        "Loaded & meshletized glTF 2.0/2.1 scene into bindless ResourceHeapEXT format"
    );

    let p = prim_count as u32;
    Ok(LoadedScene {
        name: model_name,
        geometry,
        textures,
        materials,
        seeds,
        default_instances: p,
        preset_counts: [p, p * 9, p * 33, (p * 129).min(max_instances as u32)],
        camera_distance: 3.4,
    })
}
