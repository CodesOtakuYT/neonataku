/// Column-major 4x4 matrix matching GLSL `mat4` memory layout.
pub type Mat4 = [[f32; 4]; 4];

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

pub fn mat4_translation(x: f32, y: f32, z: f32) -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [x, y, z, 1.0],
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
