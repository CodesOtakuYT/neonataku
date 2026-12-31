use crate::math::{
    Mat4, Vec3, mat4_look_at, mat4_mul, mat4_perspective_infinite_reverse_z, vec3_add, vec3_cross,
    vec3_norm, vec3_scale,
};

/// Locked-mouse FPS free-fly camera (WASD + Q/E + Shift sprint + raw mouse look).
pub struct OrbitCamera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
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
            yaw: 0.0,
            pitch: 0.0,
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
        if distance > 3_000.0 {
            // Planet-aligned local horizon: pitch = -1.48 looks down toward the planet center!
            self.yaw = 0.0;
            self.pitch = -1.48;
        } else {
            let to_origin = vec3_scale(dir, -1.0);
            self.yaw = to_origin[0].atan2(to_origin[2]);
            self.pitch = to_origin[1].clamp(-1.0, 1.0).asin();
        }
        self.move_speed = (distance * 0.28).clamp(1.2, 40.0);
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
        self.yaw += dx as f32 * SENSITIVITY;
        self.pitch = (self.pitch - dy as f32 * SENSITIVITY).clamp(-1.52, 1.52);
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
        let up = self.local_up();
        let ref_v = if up[1].abs() < 0.95 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let east = vec3_norm(vec3_cross(ref_v, up));
        let north = vec3_cross(up, east);
        let (sin_p, cos_p) = self.pitch.sin_cos();
        let (sin_y, cos_y) = self.yaw.sin_cos();
        vec3_norm([
            (east[0] * sin_y + north[0] * cos_y) * cos_p + up[0] * sin_p,
            (east[1] * sin_y + north[1] * cos_y) * cos_p + up[1] * sin_p,
            (east[2] * sin_y + north[2] * cos_y) * cos_p + up[2] * sin_p,
        ])
    }

    pub fn update(&mut self, dt: f32) {
        let up = self.local_up();
        let fwd = self.forward();
        let right = vec3_norm(vec3_cross(fwd, up));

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
            dir = vec3_add(dir, up);
        }
        if self.key_q {
            dir = vec3_add(dir, vec3_scale(up, -1.0));
        }

        let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if len_sq > 1e-6 {
            let speed = self.move_speed * if self.key_shift { 3.0 } else { 1.0 };
            let step = vec3_scale(vec3_norm(dir), speed * dt);
            self.position = vec3_add(self.position, step);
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
        let up = self.local_up();
        let fwd = self.forward();
        let target = vec3_add(self.position, fwd);
        let view = mat4_look_at(self.position, target, up);
        let proj = mat4_perspective_infinite_reverse_z(self.fov_y_rad, aspect, self.effective_near());
        (mat4_mul(proj, view), self.position)
    }

    pub fn view_and_inv_proj(&self, aspect: f32) -> (Mat4, Mat4) {
        let up = self.local_up();
        let fwd = self.forward();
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
