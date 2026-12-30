use std::f32::consts::PI;

use crate::math::{Vec3, vec3_dot, vec3_norm};

/// Precomputed HDR IBL assets ready for direct Vulkan 1.4 `hostImageCopy` upload:
/// - `env_mips`: 6-mip prefiltered GGX specular cubemap (`R16G16B16A16_SFLOAT`, 6 faces per mip)
/// - `brdf_lut`: 64x64 split-sum GGX BRDF integration LUT (`R16G16_SFLOAT`)
pub struct IblAssets {
    pub env_size: u32,
    pub env_mips: Vec<CubeMip>,
    pub brdf_size: u32,
    pub brdf_rg16f: Vec<u16>,
}

pub struct CubeMip {
    pub size: u32,
    /// 6 faces packed tightly (+X, -X, +Y, -Y, +Z, -Z), 4 `f16` (as `u16`) per texel.
    pub faces_rgba16f: Vec<u16>,
}

/// Converts IEEE-754 `f32` to IEEE-754 `f16` bits (`R16G16B16A16_SFLOAT` / `R16G16_SFLOAT`).
#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;

    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    } else if exp >= 31 {
        return sign | 0x7BFF; // clamp to finite max (~65504) to avoid NaN/Inf in IBL
    }
    sign | ((exp as u16) << 10) | ((mant + 0x1000) >> 13) as u16
}

/// Maps cubemap face `(0..6)` and normalized `(u, v) in [-1, 1]` to a unit 3D direction.
#[inline]
fn cube_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let d = match face {
        0 => [1.0, -v, -u],  // +X
        1 => [-1.0, -v, u],  // -X
        2 => [u, 1.0, v],    // +Y
        3 => [u, -1.0, -v],  // -Y
        4 => [u, -v, 1.0],   // +Z
        _ => [-u, -v, -1.0], // -Z
    };
    vec3_norm(d)
}

/// Procedural HDR studio lighting environment with crisp overhead softbox, warm key panel,
/// cool cyan/indigo rim strip, and grounded dark floor bounce — designed to showcase
/// MaterialX OpenPBR metallic & clearcoat reflections.
fn eval_hdr_studio_env(dir: Vec3, roughness: f32) -> [f32; 3] {
    let up = (dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let ground = [0.035, 0.042, 0.065];
    let horizon = [0.16, 0.20, 0.30];
    let zenith = [0.28, 0.40, 0.66];

    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let sky0 = lerp3(ground, horizon, smoothstep(0.0, 0.52, up));
    let mut col = lerp3(sky0, zenith, smoothstep(0.48, 1.0, up));

    // Roughness blurs the studio softboxes via wider lobe exponents & energy-conserving amplitude.
    let r = roughness.clamp(0.0, 1.0);
    let exp_hi = 64.0 * (1.0 - r).powi(2) + 2.5;
    let exp_mid = 28.0 * (1.0 - r).powi(2) + 1.8;
    let gain_hi = 2.8 * (1.0 - 0.72 * r);
    let gain_mid = 1.9 * (1.0 - 0.65 * r);

    // 1. Warm overhead studio key softbox
    let key_dir = vec3_norm([0.42, 0.78, 0.46]);
    let key = vec3_dot(dir, key_dir).max(0.0).powf(exp_hi) * gain_hi;
    col[0] += 1.25 * key;
    col[1] += 1.12 * key;
    col[2] += 0.96 * key;

    // 2. Cool electric-blue side rim strip
    let rim_dir = vec3_norm([-0.78, 0.24, 0.58]);
    let rim = vec3_dot(dir, rim_dir).max(0.0).powf(exp_mid) * gain_mid;
    col[0] += 0.36 * rim;
    col[1] += 0.74 * rim;
    col[2] += 1.35 * rim;

    // 3. Subtle warm amber back-kicker
    let back_dir = vec3_norm([0.25, 0.18, -0.95]);
    let back = vec3_dot(dir, back_dir).max(0.0).powf(exp_mid) * (gain_mid * 0.7);
    col[0] += 1.15 * back;
    col[1] += 0.68 * back;
    col[2] += 0.32 * back;

    col
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

fn integrate_brdf_ggx(n_dot_v: f32, roughness: f32) -> (f32, f32) {
    let v = [(1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v];
    let a = roughness * roughness;
    let k = (a) * 0.5;

    let g_schlick = |ndotx: f32| -> f32 { ndotx / (ndotx * (1.0 - k) + k).max(1e-5) };

    const SAMPLES: u32 = 64;
    let mut scale = 0.0f32;
    let mut bias = 0.0f32;

    for i in 0..SAMPLES {
        let xi1 = i as f32 / SAMPLES as f32;
        let xi2 = radical_inverse_vdc(i);

        let phi = 2.0 * PI * xi1;
        let cos_theta = ((1.0 - xi2) / (1.0 + (a * a - 1.0) * xi2)).max(0.0).sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let h = [phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta];

        let v_dot_h = (v[0] * h[0] + v[1] * h[1] + v[2] * h[2]).max(0.0);
        let l_z = 2.0 * v_dot_h * h[2] - v[2];
        if l_z > 0.0 {
            let g = g_schlick(n_dot_v) * g_schlick(l_z);
            let g_vis = (g * v_dot_h) / (h[2] * n_dot_v).max(1e-5);
            let fc = (1.0 - v_dot_h).powi(5);
            scale += (1.0 - fc) * g_vis;
            bias += fc * g_vis;
        }
    }

    (scale / SAMPLES as f32, bias / SAMPLES as f32)
}

pub fn generate_studio_ibl() -> IblAssets {
    let _span = tracing::debug_span!("generate_studio_ibl").entered();
    const ENV_SIZE: u32 = 64;
    const MIP_COUNT: u32 = 6; // 64, 32, 16, 8, 4, 2
    const BRDF_SIZE: u32 = 64;

    let mut env_mips = Vec::with_capacity(MIP_COUNT as usize);
    for mip in 0..MIP_COUNT {
        let size = (ENV_SIZE >> mip).max(1);
        let roughness = mip as f32 / (MIP_COUNT - 1) as f32;
        let mut faces_rgba16f = Vec::with_capacity((6 * size * size * 4) as usize);

        for face in 0..6 {
            for y in 0..size {
                let v = ((y as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                for x in 0..size {
                    let u = ((x as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                    let dir = cube_dir(face, u, v);
                    let rgb = eval_hdr_studio_env(dir, roughness);
                    faces_rgba16f.push(f32_to_f16(rgb[0]));
                    faces_rgba16f.push(f32_to_f16(rgb[1]));
                    faces_rgba16f.push(f32_to_f16(rgb[2]));
                    faces_rgba16f.push(f32_to_f16(1.0));
                }
            }
        }
        env_mips.push(CubeMip {
            size,
            faces_rgba16f,
        });
    }

    let mut brdf_rg16f = Vec::with_capacity((BRDF_SIZE * BRDF_SIZE * 2) as usize);
    for y in 0..BRDF_SIZE {
        let roughness = ((y as f32 + 0.5) / BRDF_SIZE as f32).max(0.02);
        for x in 0..BRDF_SIZE {
            let n_dot_v = ((x as f32 + 0.5) / BRDF_SIZE as f32).max(0.01);
            let (s, b) = integrate_brdf_ggx(n_dot_v, roughness);
            brdf_rg16f.push(f32_to_f16(s));
            brdf_rg16f.push(f32_to_f16(b));
        }
    }

    IblAssets {
        env_size: ENV_SIZE,
        env_mips,
        brdf_size: BRDF_SIZE,
        brdf_rg16f,
    }
}
