use crate::math::{Mat4, Vec3, mat4_look_at, mat4_mul, mat4_perspective_infinite_reverse_z};

/// Interactive spherical orbit camera with smooth damping-ready state and keyboard/mouse controls.
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_rad: f32,
    pub near: f32,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
}

impl OrbitCamera {
    pub fn new() -> Self {
        Self {
            yaw: 0.42,
            pitch: 0.34,
            distance: 5.4,
            target: [0.0, 0.0, 0.0],
            fov_y_rad: 50.0f32.to_radians(),
            near: 0.1,
            dragging: false,
            last_cursor: None,
        }
    }

    pub fn reset(&mut self) {
        self.yaw = 0.42;
        self.pitch = 0.34;
        self.distance = 5.4;
        self.target = [0.0, 0.0, 0.0];
    }

    pub fn set_dragging(&mut self, active: bool) {
        self.dragging = active;
        if !active {
            self.last_cursor = None;
        }
    }

    pub fn on_cursor_moved(&mut self, x: f64, y: f64) {
        if !self.dragging {
            self.last_cursor = Some((x, y));
            return;
        }
        if let Some((lx, ly)) = self.last_cursor {
            let dx = (x - lx) as f32;
            let dy = (y - ly) as f32;
            self.yaw -= dx * 0.0065;
            self.pitch = (self.pitch + dy * 0.0065).clamp(-1.42, 1.42);
        }
        self.last_cursor = Some((x, y));
    }

    pub fn on_scroll(&mut self, delta_lines: f32) {
        let factor = (1.0 - delta_lines * 0.10).clamp(0.75, 1.35);
        self.distance = (self.distance * factor).clamp(1.6, 20.0);
    }

    pub fn eye_position(&self) -> Vec3 {
        let (sin_p, cos_p) = self.pitch.sin_cos();
        let (sin_y, cos_y) = self.yaw.sin_cos();
        [
            self.target[0] + self.distance * cos_p * sin_y,
            self.target[1] + self.distance * sin_p,
            self.target[2] + self.distance * cos_p * cos_y,
        ]
    }

    pub fn view_proj(&self, aspect: f32) -> (Mat4, Vec3) {
        let eye = self.eye_position();
        let view = mat4_look_at(eye, self.target, [0.0, 1.0, 0.0]);
        let proj = mat4_perspective_infinite_reverse_z(self.fov_y_rad, aspect, self.near);
        (mat4_mul(proj, view), eye)
    }
}
