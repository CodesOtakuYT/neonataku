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

/// Primary vibrant geometric albedo texture (sRGB) with concentric rings and neon grid tiles.
pub fn generate_albedo_texture(size: u32) -> ProceduralTexture {
    let mut base = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let v = (y as f32 + 0.5) / size as f32;

            let cx = u - 0.5;
            let cy = v - 0.5;
            let dist = (cx * cx + cy * cy).sqrt();

            // 8x8 tile checker
            let tile_x = ((u * 8.0).floor() as i32) & 1;
            let tile_y = ((v * 8.0).floor() as i32) & 1;
            let checker = if (tile_x ^ tile_y) == 0 { 1.0f32 } else { 0.45 };

            // Crisp neon grid lines
            let gx = (u * 8.0).fract();
            let gy = (v * 8.0).fract();
            let grid_line = if gx < 0.06 || gx > 0.94 || gy < 0.06 || gy > 0.94 {
                1.0f32
            } else {
                0.0
            };

            // Concentric pulse rings around center
            let ring = ((dist * 28.0).cos() * 0.5 + 0.5).powf(4.0);

            let r = (0.35 + 0.55 * checker + 0.35 * ring + 0.25 * grid_line).clamp(0.0, 1.0);
            let g = (0.30 + 0.50 * (1.0 - dist * 1.4).clamp(0.0, 1.0) * checker
                + 0.35 * grid_line)
                .clamp(0.0, 1.0);
            let b = (0.45 + 0.45 * checker + 0.45 * ring).clamp(0.0, 1.0);

            let idx = ((y * size + x) * 4) as usize;
            base[idx] = linear_to_srgb_u8(r);
            base[idx + 1] = linear_to_srgb_u8(g);
            base[idx + 2] = linear_to_srgb_u8(b);
            base[idx + 3] = 255;
        }
    }

    build_mip_chain(size, size, base, true)
}

/// Secondary linear micro-detail texture (diagonal holographic chevrons + subtle shimmer).
pub fn generate_detail_texture(size: u32) -> ProceduralTexture {
    let mut base = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let v = (y as f32 + 0.5) / size as f32;

            // Seamless diagonal chevron stripes
            let diag1 = ((u + v) * std::f32::consts::TAU * 6.0).sin() * 0.5 + 0.5;
            let diag2 = ((u - v) * std::f32::consts::TAU * 6.0).cos() * 0.5 + 0.5;
            let weave = (diag1 * 0.6 + diag2 * 0.4).powf(1.5);

            let r = (0.45 + 0.55 * weave).clamp(0.0, 1.0);
            let g = (0.55 + 0.45 * diag2).clamp(0.0, 1.0);
            let b = (0.65 + 0.35 * diag1).clamp(0.0, 1.0);

            let idx = ((y * size + x) * 4) as usize;
            base[idx] = (r * 255.0).round() as u8;
            base[idx + 1] = (g * 255.0).round() as u8;
            base[idx + 2] = (b * 255.0).round() as u8;
            base[idx + 3] = 255;
        }
    }

    build_mip_chain(size, size, base, false)
}

fn build_mip_chain(width: u32, height: u32, base_rgba: Vec<u8>, is_srgb: bool) -> ProceduralTexture {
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
                        for c in 0..3 {
                            let val = prev[sidx + c] as f32 / 255.0;
                            acc[c] += if is_srgb { srgb_to_linear(val) } else { val };
                        }
                        acc[3] += prev[sidx + 3] as f32 / 255.0;
                        count += 1.0;
                    }
                }
                let didx = ((y * next_w + x) * 4) as usize;
                for c in 0..3 {
                    let avg = acc[c] / count;
                    next[didx + c] = if is_srgb {
                        linear_to_srgb_u8(avg)
                    } else {
                        (avg.clamp(0.0, 1.0) * 255.0).round() as u8
                    };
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
