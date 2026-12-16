use glam::{Mat4, Vec3};

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_degrees: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.75,
            pitch: 0.35,
            distance: 7.4,
            fov_degrees: 45.0,
        }
    }
}

impl OrbitCamera {
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.distance * self.yaw.sin() * self.pitch.cos(),
            self.distance * self.pitch.sin(),
            self.distance * self.yaw.cos() * self.pitch.cos(),
        )
    }

    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.yaw -= dx as f32 * 0.008;

        self.pitch = (self.pitch + dy as f32 * 0.008).clamp(-1.45, 1.45);
    }

    /// Advances the camera around the target from its current position.
    /// Calling this only while auto-rotation is enabled means pausing keeps
    /// the exact camera position, and resuming continues from there.
    pub fn rotate_automatically(&mut self, delta_seconds: f32) {
        const ORBIT_SPEED: f32 = 0.35;

        let delta = delta_seconds.max(0.0) * ORBIT_SPEED;
        self.yaw = (self.yaw + delta).rem_euclid(std::f32::consts::TAU);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (-delta * 0.12).exp()).clamp(2.5, 25.0);
    }

    pub fn view_projection(&self, aspect_ratio: f32) -> (Mat4, Vec3) {
        let eye = self.position();

        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);

        let projection = Mat4::perspective_rh(
            self.fov_degrees.to_radians(),
            aspect_ratio.max(0.01),
            0.1,
            100.0,
        );

        (projection * view, eye)
    }
}
