use crate::math::{
    Mat4, Vec3, mat4_look_at, mat4_mul, mat4_perspective_infinite_reverse_z, vec3_add, vec3_cross,
    vec3_norm, vec3_scale,
};

type Quat = [f32; 4]; // [x, y, z, w]

#[inline]
fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn quat_normalize(q: Quat) -> Quat {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-8 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline]
fn quat_mul(a: Quat, b: Quat) -> Quat {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    let (s, c) = (angle * 0.5).sin_cos();
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}

#[inline]
fn quat_rotate_vec3(q: Quat, v: Vec3) -> Vec3 {
    let qv = [q[0], q[1], q[2]];
    let t = vec3_scale(vec3_cross(qv, v), 2.0);
    let u = vec3_cross(qv, t);
    [
        v[0] + q[3] * t[0] + u[0],
        v[1] + q[3] * t[1] + u[1],
        v[2] + q[3] * t[2] + u[2],
    ]
}

/// Shortest-arc quaternion rotating unit vector `from` to unit vector `to`.
#[inline]
fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
    let d = vec3_dot(from, to).clamp(-1.0, 1.0);
    if d > 0.999_999 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if d < -0.999_999 {
        let ortho = if from[0].abs() < 0.9 {
            vec3_norm(vec3_cross([1.0, 0.0, 0.0], from))
        } else {
            vec3_norm(vec3_cross([0.0, 1.0, 0.0], from))
        };
        return [ortho[0], ortho[1], ortho[2], 0.0];
    }
    let c = vec3_cross(from, to);
    quat_normalize([c[0], c[1], c[2], 1.0 + d])
}

/// Builds a unit quaternion whose local `-Z` points along `fwd` and `+Y` aligns with `up`.
fn quat_look_at(fwd: Vec3, up_hint: Vec3) -> Quat {
    let f = vec3_norm(fwd);
    let r = vec3_norm(vec3_cross(f, up_hint));
    let u = vec3_cross(r, f);
    // Rotation matrix columns: [r, u, -f]
    let m00 = r[0];
    let m01 = u[0];
    let m02 = -f[0];
    let m10 = r[1];
    let m11 = u[1];
    let m12 = -f[1];
    let m20 = r[2];
    let m21 = u[2];
    let m22 = -f[2];
    let trace = m00 + m11 + m22;
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        quat_normalize([(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s])
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        quat_normalize([0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s])
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        quat_normalize([(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s])
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        quat_normalize([(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s])
    }
}

/// Quaternion-driven planetary & FPS free-fly camera (zero gimbal lock at planet poles!).
pub struct OrbitCamera {
    pub position: Vec3,
    pub orientation: Quat,
    pub move_speed: f32,
    pub fov_y_rad: f32,
    pub near: f32,
    key_w: bool,
    key_s: bool,
    key_a: bool,
    key_d: bool,
    key_e: bool,
    key_q: bool,
    key_shift: bool,
}

impl OrbitCamera {
    pub fn new() -> Self {
        let mut cam = Self {
            position: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            move_speed: 2.5,
            fov_y_rad: 55.0f32.to_radians(),
            near: 0.05,
            key_w: false,
            key_s: false,
            key_a: false,
            key_d: false,
            key_e: false,
            key_q: false,
            key_shift: false,
        };
        cam.reset();
        cam
    }

    pub fn reset(&mut self) {
        self.set_initial_distance(5.4);
        self.move_speed = 2.5;
    }

    pub fn set_initial_distance(&mut self, distance: f32) {
        let dir = vec3_norm([0.39, 0.33, 0.86]);
        self.position = vec3_scale(dir, distance);
        let to_origin = vec3_scale(dir, -1.0);
        if distance > 3_000.0 {
            // Planet-aligned local horizon looking down at the planet from orbit
            let up_ref = if dir[1].abs() < 0.95 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let east = vec3_norm(vec3_cross(up_ref, dir));
            let north = vec3_cross(dir, east);
            // Slightly pitched off straight-down so horizon & clouds frame cleanly
            let fwd = vec3_norm(vec3_add(vec3_scale(to_origin, 0.996), vec3_scale(north, 0.09)));
            self.orientation = quat_look_at(fwd, north);
        } else {
            self.orientation = quat_look_at(to_origin, [0.0, 1.0, 0.0]);
        }
        self.move_speed = (distance * 0.28).clamp(1.2, 40.0);
    }

    pub fn set_yaw_pitch(&mut self, yaw: f32, pitch: f32) {
        let (sin_p, cos_p) = pitch.sin_cos();
        let (sin_y, cos_y) = yaw.sin_cos();
        let fwd = vec3_norm([sin_y * cos_p, sin_p, cos_y * cos_p]);
        self.orientation = quat_look_at(fwd, self.local_up());
    }

    pub fn pitch_by(&mut self, delta: f32) {
        let right = self.right();
        let q_pitch = quat_from_axis_angle(right, delta);
        self.orientation = quat_normalize(quat_mul(q_pitch, self.orientation));
    }

    pub fn clear_keys(&mut self) {
        self.key_w = false;
        self.key_s = false;
        self.key_a = false;
        self.key_d = false;
        self.key_e = false;
        self.key_q = false;
        self.key_shift = false;
    }

    pub fn set_move_key(&mut self, key: char, pressed: bool) {
        match key {
            'w' => self.key_w = pressed,
            's' => self.key_s = pressed,
            'a' => self.key_a = pressed,
            'd' => self.key_d = pressed,
            'e' => self.key_e = pressed,
            'q' => self.key_q = pressed,
            '^' => self.key_shift = pressed,
            _ => {}
        }
    }

    pub fn on_mouse_delta(&mut self, dx: f64, dy: f64) {
        const SENSITIVITY: f32 = 0.0022;
        let up = self.local_up();
        let q_yaw = quat_from_axis_angle(up, -(dx as f32) * SENSITIVITY);
        self.orientation = quat_normalize(quat_mul(q_yaw, self.orientation));

        let right = self.right();
        let q_pitch = quat_from_axis_angle(right, -(dy as f32) * SENSITIVITY);
        let candidate = quat_normalize(quat_mul(q_pitch, self.orientation));
        let cand_fwd = vec3_norm(quat_rotate_vec3(candidate, [0.0, 0.0, -1.0]));
        // Prevent flipping past straight-up/straight-down relative to local horizon
        if vec3_dot(cand_fwd, up).abs() < 0.996 {
            self.orientation = candidate;
        }
    }

    pub fn on_scroll(&mut self, delta_lines: f32) {
        let factor = (1.0 + delta_lines * 0.12).clamp(0.75, 1.35);
        self.move_speed = (self.move_speed * factor).clamp(0.25, 25.0);
    }

    /// Returns the local "up" vector: radial outward on the 12km planet, world +Y on flat scenes.
    pub fn local_up(&self) -> Vec3 {
        let r = (self.position[0] * self.position[0]
            + self.position[1] * self.position[1]
            + self.position[2] * self.position[2])
            .sqrt();
        if r > 3_000.0 {
            [self.position[0] / r, self.position[1] / r, self.position[2] / r]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    pub fn forward(&self) -> Vec3 {
        vec3_norm(quat_rotate_vec3(self.orientation, [0.0, 0.0, -1.0]))
    }

    pub fn right(&self) -> Vec3 {
        vec3_norm(quat_rotate_vec3(self.orientation, [1.0, 0.0, 0.0]))
    }

    pub fn up(&self) -> Vec3 {
        vec3_norm(quat_rotate_vec3(self.orientation, [0.0, 1.0, 0.0]))
    }

    pub fn update(&mut self, dt: f32) {
        let old_up = self.local_up();
        let fwd = self.forward();
        let right = self.right();

        let mut dir = [0.0f32; 3];
        if self.key_w {
            dir = vec3_add(dir, fwd);
        }
        if self.key_s {
            dir = vec3_add(dir, vec3_scale(fwd, -1.0));
        }
        if self.key_d {
            dir = vec3_add(dir, right);
        }
        if self.key_a {
            dir = vec3_add(dir, vec3_scale(right, -1.0));
        }
        if self.key_e {
            dir = vec3_add(dir, old_up);
        }
        if self.key_q {
            dir = vec3_add(dir, vec3_scale(old_up, -1.0));
        }

        let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if len_sq > 1e-6 {
            let speed = self.move_speed * if self.key_shift { 3.0 } else { 1.0 };
            let step = vec3_scale(vec3_norm(dir), speed * dt);
            self.position = vec3_add(self.position, step);

            // Parallel-transport camera orientation along the curved planet surface (zero pole gimbal lock!)
            let new_up = self.local_up();
            let align = quat_from_to(old_up, new_up);
            self.orientation = quat_normalize(quat_mul(align, self.orientation));
        }
    }

    /// Adaptive Reverse-Z near plane: stays 0.05m near the surface and scales up to 50m in deep space
    /// so zooming far out from the 12km planet keeps 1,000x better depth precision with zero z-fighting!
    pub fn effective_near(&self) -> f32 {
        let dist = (self.position[0] * self.position[0]
            + self.position[1] * self.position[1]
            + self.position[2] * self.position[2])
            .sqrt();
        if dist > 3_000.0 {
            let alt = (dist - 6_000.0).max(0.0);
            (alt * 0.002).clamp(self.near, 50.0)
        } else {
            self.near
        }
    }

    pub fn view_proj(&self, aspect: f32) -> (Mat4, Vec3) {
        let fwd = self.forward();
        let up = self.up();
        let target = vec3_add(self.position, fwd);
        let view = mat4_look_at(self.position, target, up);
        let proj = mat4_perspective_infinite_reverse_z(self.fov_y_rad, aspect, self.effective_near());
        (mat4_mul(proj, view), self.position)
    }

    pub fn view_and_inv_proj(&self, aspect: f32) -> (Mat4, Mat4) {
        let fwd = self.forward();
        let up = self.up();
        let target = vec3_add(self.position, fwd);
        let view = mat4_look_at(self.position, target, up);
        let near = self.effective_near();
        // Analytical inverse of infinite Reverse-Z perspective matrix (Vulkan +Y down)
        let f = 1.0 / (self.fov_y_rad * 0.5).tan();
        let inv_proj: Mat4 = [
            [aspect / f, 0.0, 0.0, 0.0],
            [0.0, -1.0 / f, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / near],
            [0.0, 0.0, -1.0, 0.0],
        ];
        (view, inv_proj)
    }
}
