/// A CPU-side RGBA8 texture with a complete precomputed mipmap chain ready for
/// direct upload via Vulkan 1.4 `vkCopyMemoryToImage` (`hostImageCopy`).
pub struct ProceduralTexture {
    pub width: u32,
    pub height: u32,
    pub mips: Vec<MipLevel>,
}

pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct PbrTextureSet {
    pub albedo: ProceduralTexture,
    pub arm: ProceduralTexture,
    pub normal: ProceduralTexture,
}

pub struct TextureSource {
    pub tex: ProceduralTexture,
    pub srgb: bool,
}

#[derive(Clone, Copy)]
pub enum MipMode {
    Srgb,
    Linear,
    NormalMap,
}

pub fn solid_texture_1x1(rgba: [u8; 4], srgb: bool) -> TextureSource {
    TextureSource {
        tex: ProceduralTexture {
            width: 1,
            height: 1,
            mips: vec![MipLevel {
                width: 1,
                height: 1,
                rgba: rgba.to_vec(),
            }],
        },
        srgb,
    }
}

/// Generates a cohesive procedural PBR material set (Albedo + ARM + Tangent-Space Normal)
/// designed to showcase MaterialX OpenPBR Surface:
/// - Brushed metallic frame/rings (`metalness = 1.0`, low roughness)
/// - Painted satin ceramic inner panels (`metalness = 0.0`, medium roughness, glossy clearcoat on top)
/// - Recessed bevel seams & corner rivets (heightfield-derived tangent-space normals + cavity AO)
pub fn generate_pbr_texture_set(size: u32) -> PbrTextureSet {
    let n = (size * size) as usize;
    let mut height = vec![0.0f32; n];
    let mut albedo = vec![0u8; n * 4];
    let mut arm = vec![0u8; n * 4];

    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let v = (y as f32 + 0.5) / size as f32;

            // 4x4 geometric tech-panel tiling
            let gx = (u * 4.0).fract();
            let gy = (v * 4.0).fract();
            let edge_dist = gx.min(1.0 - gx).min(gy.min(1.0 - gy));

            // Smooth beveled panel profile (0.0 in seam groove -> 1.0 on flat panel top)
            let bevel = smoothstep(0.035, 0.095, edge_dist);

            // Center concentric metallic ring emblem
            let cx = u - 0.5;
            let cy = v - 0.5;
            let r_center = (cx * cx + cy * cy).sqrt();
            let ring_band = 1.0 - smoothstep(0.025, 0.05, (r_center - 0.28).abs());
            let inner_hub = 1.0 - smoothstep(0.09, 0.115, r_center);

            // Fine horizontal brushed-metal micro-grain
            let brush = ((v * 240.0).sin() * 0.5 + (u * 48.0 + v * 120.0).cos() * 0.5) * 0.5 + 0.5;

            // Subtle raised corner rivets inside each panel
            let rvx = (gx - 0.5).abs() - 0.34;
            let rvy = (gy - 0.5).abs() - 0.34;
            let rivet_d = (rvx * rvx + rvy * rvy).sqrt();
            let rivet = 1.0 - smoothstep(0.025, 0.045, rivet_d);

            let h = (bevel * 0.72 + ring_band * 0.22 + inner_hub * 0.18 + rivet * 0.16 + brush * 0.02)
                .clamp(0.0, 1.0);
            let idx = (y * size + x) as usize;
            height[idx] = h;

            // Metalness mask: outer frame border, concentric ring, hub, and rivets are bare metal
            let outer_frame = 1.0 - smoothstep(0.05, 0.08, u.min(1.0 - u).min(v.min(1.0 - v)));
            let is_metal = outer_frame.max(ring_band).max(inner_hub).max(rivet).clamp(0.0, 1.0);

            // Albedo: warm titanium/gold metal vs. rich slate-teal ceramic panels
            let tile_id = (((u * 4.0).floor() as i32) ^ ((v * 4.0).floor() as i32)) & 1;
            let ceramic_col = if tile_id == 0 {
                [0.20, 0.48, 0.66]
            } else {
                [0.36, 0.26, 0.56]
            };
            let metal_col = [0.92, 0.80, 0.58];

            let mut r = lerp(ceramic_col[0], metal_col[0], is_metal);
            let mut g = lerp(ceramic_col[1], metal_col[1], is_metal);
            let mut b = lerp(ceramic_col[2], metal_col[2], is_metal);

            // Subtle dark seam tint + micro brush variation
            let seam_mul = lerp(0.32, 1.0, bevel);
            let grain_mul = lerp(0.92, 1.06, brush);
            r = (r * seam_mul * grain_mul).clamp(0.0, 1.0);
            g = (g * seam_mul * grain_mul).clamp(0.0, 1.0);
            b = (b * seam_mul * grain_mul).clamp(0.0, 1.0);

            let ao = lerp(0.30, 1.0, bevel).clamp(0.0, 1.0);
            let roughness = lerp(
                lerp(0.46, 0.22, is_metal) + (brush - 0.5) * 0.08,
                0.78,
                1.0 - bevel,
            )
            .clamp(0.06, 0.95);

            let p = idx * 4;
            albedo[p] = linear_to_srgb_u8(r);
            albedo[p + 1] = linear_to_srgb_u8(g);
            albedo[p + 2] = linear_to_srgb_u8(b);
            albedo[p + 3] = 255;

            arm[p] = (ao * 255.0).round() as u8;
            arm[p + 1] = (roughness * 255.0).round() as u8;
            arm[p + 2] = (is_metal * 255.0).round() as u8;
            arm[p + 3] = 255;
        }
    }

    // Derive tangent-space normal map from the heightfield via central differences
    let mut normal = vec![0u8; n * 4];
    let strength = 6.5f32;
    for y in 0..size {
        let ym = (y + size - 1) % size;
        let yp = (y + 1) % size;
        for x in 0..size {
            let xm = (x + size - 1) % size;
            let xp = (x + 1) % size;

            let hl = height[(y * size + xm) as usize];
            let hr = height[(y * size + xp) as usize];
            let hu = height[(ym * size + x) as usize];
            let hd = height[(yp * size + x) as usize];

            let dx = (hl - hr) * strength;
            let dy = (hu - hd) * strength;
            let dz = 1.0f32;
            let inv_len = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();

            let nx = dx * inv_len * 0.5 + 0.5;
            let ny = dy * inv_len * 0.5 + 0.5;
            let nz = dz * inv_len * 0.5 + 0.5;

            let p = ((y * size + x) * 4) as usize;
            normal[p] = (nx.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 1] = (ny.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 2] = (nz.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 3] = 255;
        }
    }

    PbrTextureSet {
        albedo: build_mip_chain(size, size, albedo, MipMode::Srgb),
        arm: build_mip_chain(size, size, arm, MipMode::Linear),
        normal: build_mip_chain(size, size, normal, MipMode::NormalMap),
    }
}

pub fn build_mip_chain(
    width: u32,
    height: u32,
    base_rgba: Vec<u8>,
    mode: MipMode,
) -> ProceduralTexture {
    let mut mips = vec![MipLevel {
        width,
        height,
        rgba: base_rgba,
    }];

    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &mips.last().unwrap().rgba;
        let mut next = vec![0u8; (next_w * next_h * 4) as usize];

        for y in 0..next_h {
            for x in 0..next_w {
                let mut acc = [0.0f32; 4];
                let mut count = 0.0f32;
                for dy in 0..2 {
                    let sy = (y * 2 + dy).min(cur_h - 1);
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(cur_w - 1);
                        let sidx = ((sy * cur_w + sx) * 4) as usize;
                        match mode {
                            MipMode::Srgb => {
                                for c in 0..3 {
                                    acc[c] += srgb_to_linear(prev[sidx + c] as f32 / 255.0);
                                }
                            }
                            MipMode::Linear => {
                                for c in 0..3 {
                                    acc[c] += prev[sidx + c] as f32 / 255.0;
                                }
                            }
                            MipMode::NormalMap => {
                                for c in 0..3 {
                                    acc[c] += (prev[sidx + c] as f32 / 255.0) * 2.0 - 1.0;
                                }
                            }
                        }
                        acc[3] += prev[sidx + 3] as f32 / 255.0;
                        count += 1.0;
                    }
                }

                let didx = ((y * next_w + x) * 4) as usize;
                match mode {
                    MipMode::Srgb => {
                        for c in 0..3 {
                            next[didx + c] = linear_to_srgb_u8(acc[c] / count);
                        }
                    }
                    MipMode::Linear => {
                        for c in 0..3 {
                            next[didx + c] = ((acc[c] / count).clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                    MipMode::NormalMap => {
                        let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2])
                            .sqrt()
                            .max(1e-5);
                        for c in 0..3 {
                            let v = (acc[c] / len) * 0.5 + 0.5;
                            next[didx + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
                next[didx + 3] = ((acc[3] / count).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }

        mips.push(MipLevel {
            width: next_w,
            height: next_h,
            rgba: next,
        });
        cur_w = next_w;
        cur_h = next_h;
    }

    ProceduralTexture {
        width,
        height,
        mips,
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}
