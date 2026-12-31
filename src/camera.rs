use crate::math::{
    Mat4, Vec3, mat4_mul, mat4_perspective_infinite_reverse_z, vec3_add, vec3_cross, vec3_norm,
    vec3_scale,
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

/// Quaternion-driven planetary & FPS free-fly camera + playable 3D Jet Flight controller!
pub struct OrbitCamera {
    pub position: Vec3,
    pub orientation: Quat,
    pub move_speed: f32,
    pub fov_y_rad: f32,
    pub speed_warp: f32,
    pub near: f32,
    pub plane_mode: bool,
    pub plane_pos: Vec3,
    pub plane_orientation: Quat,
    pub plane_speed: f32,
    pub plane_bank: f32,
    plane_horizon_up: Vec3,
    mouse_dx_accum: f32,
    mouse_dy_accum: f32,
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
            speed_warp: 0.0,
            near: 0.05,
            plane_mode: false,
            plane_pos: [0.0, 6_500.0, 0.0],
            plane_orientation: [0.0, 0.0, 0.0, 1.0],
            plane_speed: 95.0,
            plane_bank: 0.0,
            plane_horizon_up: [0.0, 1.0, 0.0],
            mouse_dx_accum: 0.0,
            mouse_dy_accum: 0.0,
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

    pub fn toggle_plane_mode(&mut self) {
        self.plane_mode = !self.plane_mode;
        if self.plane_mode {
            let up = self.local_up();
            // Spawn the jet right ahead of the camera, level with the planet's horizon
            let fwd_raw = self.forward();
            let mut fwd = vec3_add(fwd_raw, vec3_scale(up, -vec3_dot(fwd_raw, up)));
            if vec3_dot(fwd, fwd) < 1e-4 {
                let ref_v = if up[1].abs() < 0.95 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                fwd = vec3_norm(vec3_cross(ref_v, up));
            } else {
                fwd = vec3_norm(fwd);
            }
            self.plane_pos = vec3_add(self.position, vec3_scale(fwd, 14.0));
            self.plane_orientation = quat_look_at(fwd, up);
            self.plane_speed = 95.0;
            self.plane_bank = 0.0;
            self.plane_horizon_up = up;
        } else {
            self.level_horizon();
        }
    }

    /// Re-levels the camera's roll so its `right` vector is strictly perpendicular to `local_up()`.
    pub fn level_horizon(&mut self) {
        let up = self.local_up();
        let fwd = self.forward();
        if vec3_dot(fwd, up).abs() < 0.995 {
            self.orientation = quat_look_at(fwd, up);
        }
    }

    /// Returns the 4x4 column-major model matrix for the playable 3D jet (or zero-scale when hidden).
    pub fn plane_model_matrix(&self) -> Mat4 {
        if !self.plane_mode {
            return [[0.0; 4]; 4];
        }
        let fwd = vec3_norm(quat_rotate_vec3(self.plane_orientation, [0.0, 0.0, -1.0]));
        let up = vec3_norm(quat_rotate_vec3(self.plane_orientation, [0.0, 1.0, 0.0]));
        let right = vec3_norm(quat_rotate_vec3(self.plane_orientation, [1.0, 0.0, 0.0]));
        // Local mesh: +Z = forward nose, +Y = up, +X = right
        [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [fwd[0], fwd[1], fwd[2], 0.0],
            [self.plane_pos[0], self.plane_pos[1], self.plane_pos[2], 1.0],
        ]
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
        // Guard against OS/winit cursor-grab spikes
        let dx = (dx as f32).clamp(-120.0, 120.0);
        let dy = (dy as f32).clamp(-120.0, 120.0);
        if self.plane_mode {
            self.mouse_dx_accum += dx;
            self.mouse_dy_accum += dy;
            return;
        }
        const SENSITIVITY: f32 = 0.0022;
        let up = self.local_up();
        let q_yaw = quat_from_axis_angle(up, -dx * SENSITIVITY);
        self.orientation = quat_normalize(quat_mul(q_yaw, self.orientation));

        let right = self.right();
        let q_pitch = quat_from_axis_angle(right, -dy * SENSITIVITY);
        let candidate = quat_normalize(quat_mul(q_pitch, self.orientation));
        let cand_fwd = vec3_norm(quat_rotate_vec3(candidate, [0.0, 0.0, -1.0]));
        // Prevent flipping past straight-up/straight-down relative to local horizon
        if vec3_dot(cand_fwd, up).abs() < 0.996 {
            self.orientation = candidate;
        }
        self.level_horizon();
    }

    pub fn on_scroll(&mut self, delta_lines: f32) {
        let factor = (1.0 + delta_lines * 0.12).clamp(0.75, 1.35);
        self.move_speed = (self.move_speed * factor).clamp(0.25, 25.0);
    }

    /// Returns the local "up" vector: radial outward from the NEAREST planet in the solar system,
    /// or world +Y on non-planetary scenes.
    pub fn local_up(&self) -> Vec3 {
        let r_origin = (self.position[0] * self.position[0]
            + self.position[1] * self.position[1]
            + self.position[2] * self.position[2])
            .sqrt();
        if r_origin > 3_000.0 {
            let (body, _) = crate::octree_planet::nearest_planet(self.position);
            vec3_norm([
                self.position[0] - body.center[0],
                self.position[1] - body.center[1],
                self.position[2] - body.center[2],
            ])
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
        if self.plane_mode {
            let dt = dt.clamp(0.0001, 0.05);
            let (body, alt_now) = crate::octree_planet::nearest_planet(self.plane_pos);
            let rel_p = [
                self.plane_pos[0] - body.center[0],
                self.plane_pos[1] - body.center[1],
                self.plane_pos[2] - body.center[2],
            ];
            let old_up = vec3_norm(rel_p);

            // Ship speed is dynamically relative to altitude above the CURRENT nearest planet,
            // with an automatic orbital approach brake so interplanetary warp drops you cleanly into high orbit!
            let alt_clamped = alt_now.max(0.0);
            let alt_scale = (1.0 + alt_clamped * 0.0014).clamp(1.0, 16.0);
            let target_speed = if self.key_shift {
                (alt_clamped * 0.75).clamp(450.0, 15_000.0)
            } else if self.key_w {
                (260.0 * alt_scale).min(3_500.0)
            } else if self.key_s {
                (35.0 * (1.0 + alt_clamped * 0.0003)).min(300.0)
            } else {
                (105.0 * alt_scale).min(1_500.0)
            };
            let max_safe_speed = (alt_clamped * 1.2).max(280.0);
            let lerp_rate = if target_speed < self.plane_speed { 9.0 } else { 3.0 };
            self.plane_speed += (target_speed - self.plane_speed) * (dt * lerp_rate).min(1.0);
            self.plane_speed = self.plane_speed.min(max_safe_speed);
            let target_warp = if self.key_shift {
                0.95
            } else if self.key_w {
                0.35
            } else {
                0.0
            };
            self.speed_warp += (target_warp - self.speed_warp) * (dt * 5.0).min(1.0);

            // Steering input (keys + smooth mouse)
            let mut turn_in = 0.0_f32;
            if self.key_a { turn_in -= 1.0; }
            if self.key_d { turn_in += 1.0; }
            turn_in = (turn_in + self.mouse_dx_accum * 0.015).clamp(-1.5, 1.5);
            self.mouse_dx_accum *= (1.0 - dt * 12.0).max(0.0);

            let mut pitch_in = 0.0_f32;
            if self.key_e { pitch_in += 1.0; }
            if self.key_q { pitch_in -= 1.0; }
            pitch_in = (pitch_in - self.mouse_dy_accum * 0.015).clamp(-1.5, 1.5);
            self.mouse_dy_accum *= (1.0 - dt * 12.0).max(0.0);

            // Smooth bank angle into turns (auto-levels when flying straight!)
            let target_bank = -turn_in * 0.85;
            self.plane_bank += (target_bank - self.plane_bank) * (dt * 6.0).min(1.0);

            // Extract level forward direction from plane_orientation
            let mut fwd = vec3_norm(quat_rotate_vec3(self.plane_orientation, [0.0, 0.0, -1.0]));
            let yaw_q = quat_from_axis_angle(old_up, -turn_in * 1.15 * dt);
            fwd = vec3_norm(quat_rotate_vec3(yaw_q, fwd));
            let level_right = vec3_norm(vec3_cross(fwd, old_up));
            let pitch_q = quat_from_axis_angle(level_right, pitch_in * 1.15 * dt);
            let cand_fwd = vec3_norm(quat_rotate_vec3(pitch_q, fwd));
            if vec3_dot(cand_fwd, old_up).abs() < 0.96 {
                fwd = cand_fwd;
            }

            // Advance jet along forward vector & keep safely above the nearest planet's surface
            self.plane_pos = vec3_add(self.plane_pos, vec3_scale(fwd, self.plane_speed * dt));
            let (new_body, _) = crate::octree_planet::nearest_planet(self.plane_pos);
            let new_rel = [
                self.plane_pos[0] - new_body.center[0],
                self.plane_pos[1] - new_body.center[1],
                self.plane_pos[2] - new_body.center[2],
            ];
            let nr = (new_rel[0] * new_rel[0] + new_rel[1] * new_rel[1] + new_rel[2] * new_rel[2])
                .sqrt()
                .max(1.0);
            let min_clearance = if new_body.name == "Terra" { 15.0 } else { 320.0 };
            let min_r = new_body.radius + min_clearance;
            if nr < min_r {
                let s = min_r / nr;
                self.plane_pos = [
                    new_body.center[0] + new_rel[0] * s,
                    new_body.center[1] + new_rel[1] * s,
                    new_body.center[2] + new_rel[2] * s,
                ];
            }
            let new_up = vec3_norm([
                self.plane_pos[0] - new_body.center[0],
                self.plane_pos[1] - new_body.center[1],
                self.plane_pos[2] - new_body.center[2],
            ]);
            // Only parallel-transport `fwd` when staying in the SAME planet's gravity well!
            // Crossing between two planets keeps `fwd` 100% continuous (zero 180-deg oscillation!).
            if new_body.name == body.name {
                let align = quat_from_to(old_up, new_up);
                fwd = vec3_norm(quat_rotate_vec3(align, fwd));
            }
            // Smoothly blend unbanked horizon-up toward the nearest planet's radial up (zero bank feedback!)
            let k = (dt * 2.5).min(1.0);
            self.plane_horizon_up = vec3_norm([
                self.plane_horizon_up[0] + (new_up[0] - self.plane_horizon_up[0]) * k,
                self.plane_horizon_up[1] + (new_up[1] - self.plane_horizon_up[1]) * k,
                self.plane_horizon_up[2] + (new_up[2] - self.plane_horizon_up[2]) * k,
            ]);
            let blend_up = self.plane_horizon_up;

            // Build level basis + apply aerodynamic bank roll around forward axis
            let base_q = quat_look_at(fwd, blend_up);
            let bank_q = quat_from_axis_angle(fwd, self.plane_bank);
            self.plane_orientation = quat_normalize(quat_mul(bank_q, base_q));

            // 3rd-person chase camera trailing smoothly behind & above the jet
            let chase_pos = vec3_add(
                vec3_add(self.plane_pos, vec3_scale(fwd, -15.0)),
                vec3_scale(blend_up, 4.2),
            );
            self.position = chase_pos;
            let look_target = vec3_add(self.plane_pos, vec3_scale(fwd, 25.0));
            let cam_fwd = vec3_norm(vec3_add(look_target, vec3_scale(chase_pos, -1.0)));
            let cam_base = quat_look_at(cam_fwd, blend_up);
            let cam_bank = quat_from_axis_angle(cam_fwd, self.plane_bank * 0.25);
            self.orientation = quat_normalize(quat_mul(cam_bank, cam_base));
            return;
        }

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
        let target_warp = if len_sq > 1e-6 && self.key_shift { 0.85 } else { 0.0 };
        self.speed_warp += (target_warp - self.speed_warp) * (dt * 5.0).min(1.0);
        if len_sq > 1e-6 {
            let speed = self.move_speed * if self.key_shift { 3.0 } else { 1.0 };
            let step = vec3_scale(vec3_norm(dir), speed * dt);
            self.position = vec3_add(self.position, step);

            // Parallel-transport camera orientation along the curved planet surface (100% singularity-free!)
            let new_up = self.local_up();
            let align = quat_from_to(old_up, new_up);
            self.orientation = quat_normalize(quat_mul(align, self.orientation));
        }
    }

    /// Adaptive Reverse-Z near plane relative to the nearest planet's surface altitude!
    /// Capped at 1.5m in Jet Mode so the 3D jet 15m ahead of the chase camera is never clipped!
    pub fn effective_near(&self) -> f32 {
        if self.plane_mode {
            return 1.5;
        }
        let dist = (self.position[0] * self.position[0]
            + self.position[1] * self.position[1]
            + self.position[2] * self.position[2])
            .sqrt();
        if dist > 3_000.0 {
            let (_, alt) = crate::octree_planet::nearest_planet(self.position);
            (alt.max(0.0) * 0.002).clamp(self.near, 50.0)
        } else {
            self.near
        }
    }

    /// Exact view matrix built directly from the orthonormal quaternion basis `(right, up, fwd)`.
    /// Avoids `mat4_look_at(pos, pos + fwd, up)` which suffers catastrophic `f32` cancellation in deep space!
    fn view_matrix(&self) -> Mat4 {
        let r = self.right();
        let u = self.up();
        let f = self.forward();
        let p = self.position;
        [
            [r[0], u[0], -f[0], 0.0],
            [r[1], u[1], -f[1], 0.0],
            [r[2], u[2], -f[2], 0.0],
            [-vec3_dot(r, p), -vec3_dot(u, p), vec3_dot(f, p), 1.0],
        ]
    }

    /// Dynamic FOV that smoothly widens from 55 deg to ~77 deg when boosting / flying supersonic!
    pub fn effective_fov_y_rad(&self) -> f32 {
        self.fov_y_rad + self.speed_warp * 22.0f32.to_radians()
    }

    pub fn view_proj(&self, aspect: f32) -> (Mat4, Vec3) {
        let view = self.view_matrix();
        let proj = mat4_perspective_infinite_reverse_z(
            self.effective_fov_y_rad(),
            aspect,
            self.effective_near(),
        );
        (mat4_mul(proj, view), self.position)
    }

    pub fn view_and_inv_proj(&self, aspect: f32) -> (Mat4, Mat4) {
        let view = self.view_matrix();
        let near = self.effective_near();
        // Analytical inverse of infinite Reverse-Z perspective matrix (Vulkan +Y down)
        let f = 1.0 / (self.effective_fov_y_rad() * 0.5).tan();
        let inv_proj: Mat4 = [
            [aspect / f, 0.0, 0.0, 0.0],
            [0.0, -1.0 / f, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / near],
            [0.0, 0.0, -1.0, 0.0],
        ];
        (view, inv_proj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_yaw_rotation_has_no_flips() {
        let mut cam = OrbitCamera::new();
        cam.set_initial_distance(9_000.0);
        let mut prev_fwd = cam.forward();
        let mut prev_up = cam.up();
        for step in 0..600 {
            cam.on_mouse_delta(10.0, 0.0);
            let fwd = cam.forward();
            let up = cam.up();
            let df = vec3_dot(prev_fwd, fwd);
            let du = vec3_dot(prev_up, up);
            assert!(df > 0.99, "forward flipped at step {step}: dot={df}");
            assert!(du > 0.99, "up flipped at step {step}: dot={du}");
            prev_fwd = fwd;
            prev_up = up;
        }
    }

    #[test]
    fn strafing_in_space_has_no_180_flip() {
        let mut cam = OrbitCamera::new();
        cam.set_initial_distance(9_000.0);
        cam.move_speed = 1_200.0;
        cam.set_move_key('s', true);
        cam.set_move_key('a', true);
        let mut prev_up = cam.up();
        for step in 0..400 {
            cam.update(0.016);
            let up = cam.up();
            let du = vec3_dot(prev_up, up);
            assert!(du > 0.98, "camera up flipped at step {step}: dot={du}");
            prev_up = up;
        }
    }
}
