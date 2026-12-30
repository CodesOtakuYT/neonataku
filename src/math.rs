#![allow(dead_code)]
/// Column-major 4x4 matrix matching Slang `column_major float4x4` memory layout.
pub type Mat4 = [[f32; 4]; 4];
pub type Vec3 = [f32; 3];

#[inline]
pub fn vec3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn vec3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn vec3_scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn vec3_len(a: Vec3) -> f32 {
    vec3_dot(a, a).sqrt()
}

#[inline]
pub fn vec3_norm(a: Vec3) -> Vec3 {
    let l = vec3_len(a);
    if l > 1e-8 {
        vec3_scale(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

pub fn mat4_scale(s: f32) -> Mat4 {
    [
        [s, 0.0, 0.0, 0.0],
        [0.0, s, 0.0, 0.0],
        [0.0, 0.0, s, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn mat4_rotation_x(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, s, 0.0],
        [0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn mat4_rotation_y(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn mat4_rotation_z(radians: f32) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        [c, s, 0.0, 0.0],
        [-s, c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn mat4_translation(x: f32, y: f32, z: f32) -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [x, y, z, 1.0],
    ]
}

/// Right-handed look-at view matrix.
pub fn mat4_look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = vec3_norm(vec3_sub(target, eye));
    let s = vec3_norm(vec3_cross(f, up));
    let u = vec3_cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-vec3_dot(s, eye), -vec3_dot(u, eye), vec3_dot(f, eye), 1.0],
    ]
}

/// Infinite Reverse-Z right-handed perspective matrix for Vulkan NDC:
/// - `Y` flipped for Vulkan clip space (`-Y` up, `+Y` down)
/// - `z_ndc = 1.0` at `near`, `z_ndc -> 0.0` as `-z_view -> infinity`
/// Pairs with `D32_SFLOAT`, clear depth `0.0`, and `CompareOp::GREATER`.
pub fn mat4_perspective_infinite_reverse_z(fov_y_radians: f32, aspect: f32, near: f32) -> Mat4 {
    let f = 1.0 / (fov_y_radians * 0.5).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, -f, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, near, 0.0],
    ]
}

/// Extracts 6 normalized Gribb-Hartmann frustum planes (`dot(plane.xyz, p) + plane.w >= 0` is inside)
/// for Vulkan Reverse-Z clip space (`-w <= x, y <= w`, `0 <= z <= w`).
/// Note: For infinite Reverse-Z, `z <= w` is the near plane (`row3 - row2`) and `z >= 0` is the far
/// plane (`row2`), which is always satisfied for positive depth.
pub fn extract_frustum_planes_reverse_z(vp: Mat4) -> [[f32; 4]; 6] {
    let row = |r: usize| -> [f32; 4] { [vp[0][r], vp[1][r], vp[2][r], vp[3][r]] };
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);

    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let norm = |p: [f32; 4]| -> [f32; 4] {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-8 {
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        } else {
            [0.0, 0.0, 0.0, 1.0] // degenerate plane -> always inside
        }
    };

    [
        norm(add(r3, r0)), // Left:   x >= -w
        norm(sub(r3, r0)), // Right:  x <=  w
        norm(add(r3, r1)), // Bottom: y >= -w
        norm(sub(r3, r1)), // Top:    y <=  w
        norm(sub(r3, r2)), // Near:   z <=  w (Reverse-Z near plane!)
        norm(r2),          // Far:    z >=  0 (Reverse-Z far plane; (0,0,0,near) -> always inside)
    ]
}
