//! Procedural Physical HDR Sky + Prefiltered GGX Specular Cubemap + Split-Sum BRDF LUT
//!
//! Generates a physically inspired Rayleigh + Mie HDR sky dome with a crisp sun disk
//! and warm ground bounce, then prefilters it into a 7-mip GGX cubemap (128x128 base)
//! in parallel across CPU cores so the visible skybox and MaterialX OpenPBR reflections
//! match 100% physically.

use std::f32::consts::PI;
use std::path::Path;

pub const ENV_BASE_SIZE: u32 = 256;
pub const ENV_MIP_LEVELS: u32 = 8; // 256, 128, 64, 32, 16, 8, 4, 2
pub const BRDF_LUT_SIZE: u32 = 64;

struct EquirectHdr {
    width: u32,
    height: u32,
    rgb: Vec<f32>,
}

impl EquirectHdr {
    fn load(path: &Path) -> Option<Self> {
        let img = image::open(path).ok()?.into_rgb32f();
        let (width, height) = img.dimensions();
        tracing::info!(path = %path.display(), width, height, "Loaded real Radiance .hdr sky environment");
        Some(Self {
            width,
            height,
            rgb: img.into_raw(),
        })
    }

    #[inline]
    fn sample(&self, dir: [f32; 3]) -> [f32; 3] {
        let d = norm3(dir);
        let u = (d[2].atan2(d[0]) / (2.0 * PI) + 0.5).rem_euclid(1.0);
        let v = (d[1].clamp(-1.0, 1.0).acos() / PI).clamp(0.0, 1.0);

        let fx = u * (self.width - 1) as f32;
        let fy = v * (self.height - 1) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let fetch = |x: u32, y: u32| -> [f32; 3] {
            let i = ((y * self.width + x) * 3) as usize;
            // Clamp extreme sun fireflies to keep f16 prefiltering artifact-free
            [
                self.rgb[i].min(64.0),
                self.rgb[i + 1].min(64.0),
                self.rgb[i + 2].min(64.0),
            ]
        };

        let c00 = fetch(x0, y0);
        let c10 = fetch(x1, y0);
        let c01 = fetch(x0, y1);
        let c11 = fetch(x1, y1);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }
}

pub struct EnvMipLevel {
    pub size: u32,
    /// 6 cubemap faces (+X, -X, +Y, -Y, +Z, -Z) tightly packed, RGBA16F (4 * u16 per texel).
    pub faces_rgba16f: Vec<u16>,
}

pub struct IblAssets {
    pub env_mips: Vec<EnvMipLevel>,
    pub env_size: u32,
    /// 64x64 RG16F split-sum GGX BRDF integration LUT (2 * u16 per texel).
    pub brdf_rg16f: Vec<u16>,
    pub brdf_size: u32,
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mant = (frac + 0x1000) >> 13;
    sign | (((exp as u16) << 10).wrapping_add(mant as u16))
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluates our physical Rayleigh + Mie HDR sky dome + golden-afternoon sun disk.
#[inline]
fn sample_hdr_sky(dir: [f32; 3]) -> [f32; 3] {
    let d = norm3(dir);
    let y = d[1];

    // Sun direction (elevated golden afternoon light matching Sponza courtyard)
    let sun_dir = norm3([0.48, 0.52, 0.70]);
    let cos_theta = dot3(d, sun_dir).clamp(-1.0, 1.0);

    // Rayleigh zenith-to-horizon atmospheric gradient
    let h = y.clamp(0.0, 1.0);
    let horizon_t = (1.0 - h).powf(3.2);
    let zenith_col = [0.09, 0.24, 0.62];
    let mid_col = [0.28, 0.52, 0.88];
    let horizon_col = [0.95, 0.82, 0.68];

    let sky_base = [
        zenith_col[0] * (1.0 - horizon_t) + mid_col[0] * horizon_t,
        zenith_col[1] * (1.0 - horizon_t) + mid_col[1] * horizon_t,
        zenith_col[2] * (1.0 - horizon_t) + mid_col[2] * horizon_t,
    ];
    let h_glow = (1.0 - h).powf(6.0);
    let mut col = [
        (sky_base[0] * (1.0 - h_glow) + horizon_col[0] * h_glow) * 1.45,
        (sky_base[1] * (1.0 - h_glow) + horizon_col[1] * h_glow) * 1.45,
        (sky_base[2] * (1.0 - h_glow) + horizon_col[2] * h_glow) * 1.45,
    ];

    // Mie forward scattering (Henyey-Greenstein phase approximation)
    let g = 0.78f32;
    let mie_denom = (1.0 + g * g - 2.0 * g * cos_theta).max(1e-4);
    let mie = ((1.0 - g * g) / (4.0 * PI * mie_denom.powf(1.5))) * 0.55;
    col[0] += mie * 1.25;
    col[1] += mie * 0.96;
    col[2] += mie * 0.68;

    // Crisp HDR solar disk + corona
    let sun_disk = ((cos_theta - 0.9988) / 0.0010).clamp(0.0, 1.0);
    let sun_halo = cos_theta.max(0.0).powf(96.0) * 1.8;
    let sun_energy = sun_disk * sun_disk * 24.0 + sun_halo;
    col[0] += sun_energy * 1.15;
    col[1] += sun_energy * 0.98;
    col[2] += sun_energy * 0.80;

    // Subtle high-altitude cirrus streaks
    if y > 0.02 {
        let u = d[0] / (y + 0.18);
        let v = d[2] / (y + 0.18);
        let wave = ((u * 2.1 + v * 0.7).sin() * (v * 1.7 - u * 0.5).cos()).max(0.0);
        let cirrus = wave.powf(2.0) * (1.0 - h).powf(1.5) * 0.22;
        col[0] += cirrus * 1.05;
        col[1] += cirrus * 0.98;
        col[2] += cirrus * 0.92;
    }

    // Warm stone/earth ground bounce below horizon
    if y < 0.0 {
        let ground_t = (-y * 5.0).clamp(0.0, 1.0);
        let ground_col = [0.20, 0.17, 0.14];
        col[0] = col[0] * (1.0 - ground_t) + ground_col[0] * ground_t;
        col[1] = col[1] * (1.0 - ground_t) + ground_col[1] * ground_t;
        col[2] = col[2] * (1.0 - ground_t) + ground_col[2] * ground_t;
    }

    col
}

#[inline]
fn cubemap_dir(face: u32, u: f32, v: f32) -> [f32; 3] {
    let raw = match face {
        0 => [1.0, -v, -u],  // +X
        1 => [-1.0, -v, u],  // -X
        2 => [u, 1.0, v],    // +Y
        3 => [u, -1.0, -v],  // -Y
        4 => [u, -v, 1.0],   // +Z
        _ => [-u, -v, -1.0], // -Z
    };
    norm3(raw)
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xaaaa_aaaa) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xcccc_cccc) >> 2);
    bits = ((bits & 0x0f0f_0f0f) << 4) | ((bits & 0xf0f0_f0f0) >> 4);
    bits = ((bits & 0x00ff_00ff) << 8) | ((bits & 0xff00_ff00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

#[inline]
fn importance_sample_ggx(xi_x: f32, xi_y: f32, n: [f32; 3], roughness: f32) -> [f32; 3] {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi_x;
    let cos_theta = ((1.0 - xi_y) / (1.0 + (a * a - 1.0) * xi_y)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let h_tan = [phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta];
    let up = if n[2].abs() < 0.999 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let tangent = norm3(cross3(up, n));
    let bitangent = cross3(n, tangent);
    norm3([
        tangent[0] * h_tan[0] + bitangent[0] * h_tan[1] + n[0] * h_tan[2],
        tangent[1] * h_tan[0] + bitangent[1] * h_tan[1] + n[1] * h_tan[2],
        tangent[2] * h_tan[0] + bitangent[2] * h_tan[1] + n[2] * h_tan[2],
    ])
}

#[inline]
fn g_smith_ibl(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    let gv = n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-5);
    let gl = n_dot_l / (n_dot_l * (1.0 - k) + k).max(1e-5);
    gv * gl
}

fn integrate_brdf(n_dot_v: f32, roughness: f32) -> (f32, f32) {
    let v = [(1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v];
    let n = [0.0, 0.0, 1.0];
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    const SAMPLES: u32 = 64;
    for i in 0..SAMPLES {
        let xi_x = i as f32 / SAMPLES as f32;
        let xi_y = radical_inverse_vdc(i);
        let h = importance_sample_ggx(xi_x, xi_y, n, roughness);
        let v_dot_h = dot3(v, h).max(0.0);
        let l = [2.0 * v_dot_h * h[0] - v[0], 2.0 * v_dot_h * h[1] - v[1], 2.0 * v_dot_h * h[2] - v[2]];
        let n_dot_l = l[2].max(0.0);
        let n_dot_h = h[2].max(0.0);
        if n_dot_l > 0.0 {
            let g = g_smith_ibl(n_dot_v, n_dot_l, roughness);
            let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-5);
            let fc = (1.0 - v_dot_h).powi(5);
            a += (1.0 - fc) * g_vis;
            b += fc * g_vis;
        }
    }
    (a / SAMPLES as f32, b / SAMPLES as f32)
}

fn generate_env_mip(mip: u32, hdr: Option<&EquirectHdr>) -> EnvMipLevel {
    let size = (ENV_BASE_SIZE >> mip).max(1);
    let roughness = mip as f32 / (ENV_MIP_LEVELS - 1) as f32;
    let samples: u32 = if mip == 0 { 1 } else { 32 };
    let sample_env = |dir: [f32; 3]| -> [f32; 3] {
        if let Some(h) = hdr {
            h.sample(dir)
        } else {
            sample_hdr_sky(dir)
        }
    };
    let mut faces = vec![0u16; (6 * size * size * 4) as usize];
    for face in 0..6u32 {
        for y in 0..size {
            let v = ((y as f32 + 0.5) / size as f32) * 2.0 - 1.0;
            for x in 0..size {
                let u = ((x as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                let n = cubemap_dir(face, u, v);
                let col = if samples == 1 {
                    sample_env(n)
                } else {
                    let mut acc = [0.0f32; 3];
                    let mut total_w = 0.0f32;
                    for i in 0..samples {
                        let xi_x = i as f32 / samples as f32;
                        let xi_y = radical_inverse_vdc(i);
                        let h = importance_sample_ggx(xi_x, xi_y, n, roughness);
                        let n_dot_h = dot3(n, h);
                        let l = norm3([
                            2.0 * n_dot_h * h[0] - n[0],
                            2.0 * n_dot_h * h[1] - n[1],
                            2.0 * n_dot_h * h[2] - n[2],
                        ]);
                        let w = dot3(n, l).max(0.0);
                        if w > 0.0 {
                            let c = sample_env(l);
                            acc[0] += c[0] * w;
                            acc[1] += c[1] * w;
                            acc[2] += c[2] * w;
                            total_w += w;
                        }
                    }
                    let inv = 1.0 / total_w.max(1e-5);
                    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                };
                let idx = (((face * size + y) * size + x) * 4) as usize;
                faces[idx] = f32_to_f16(col[0]);
                faces[idx + 1] = f32_to_f16(col[1]);
                faces[idx + 2] = f32_to_f16(col[2]);
                faces[idx + 3] = f32_to_f16(1.0);
            }
        }
    }
    EnvMipLevel {
        size,
        faces_rgba16f: faces,
    }
}

pub fn generate_studio_ibl() -> IblAssets {
    let hdr = EquirectHdr::load(Path::new("assets/sky.hdr"));
    let hdr_ref = hdr.as_ref();
    std::thread::scope(|s| {
        let mip_handles: Vec<_> = (0..ENV_MIP_LEVELS)
            .map(|mip| s.spawn(move || generate_env_mip(mip, hdr_ref)))
            .collect();

        let brdf_handle = s.spawn(|| {
            let mut brdf_rg16f = vec![0u16; (BRDF_LUT_SIZE * BRDF_LUT_SIZE * 2) as usize];
            for y in 0..BRDF_LUT_SIZE {
                let roughness = ((y as f32 + 0.5) / BRDF_LUT_SIZE as f32).max(0.02);
                for x in 0..BRDF_LUT_SIZE {
                    let n_dot_v = ((x as f32 + 0.5) / BRDF_LUT_SIZE as f32).max(0.01);
                    let (scale, bias) = integrate_brdf(n_dot_v, roughness);
                    let idx = ((y * BRDF_LUT_SIZE + x) * 2) as usize;
                    brdf_rg16f[idx] = f32_to_f16(scale);
                    brdf_rg16f[idx + 1] = f32_to_f16(bias);
                }
            }
            brdf_rg16f
        });

        let env_mips = mip_handles
            .into_iter()
            .map(|h| h.join().expect("IBL mip worker panicked"))
            .collect();
        let brdf_rg16f = brdf_handle.join().expect("BRDF LUT worker panicked");

        IblAssets {
            env_mips,
            env_size: ENV_BASE_SIZE,
            brdf_rg16f,
            brdf_size: BRDF_LUT_SIZE,
        }
    })
}
