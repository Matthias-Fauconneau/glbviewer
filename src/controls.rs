//! Mouse and keyboard controls.

use std::f32::consts::FRAC_PI_2;

use glam::{EulerRot, Quat, Vec2, Vec3};

use glbviewer::{
    camera::{self, Projection, ScalingMode, Transform, Zoom},
    cli::{CliOptions, RenderMode, ViewControl},
    model::ModelBounds,
};

/// Radians of rotation per pixel of mouse movement.
const ROTATE_SPEED: f32 = 0.01;

/// Magnification change per line scrolled (one notch of a typical wheel).
const ZOOM_PER_LINE: f32 = 1.01;

#[cfg(test)]
const PIXELS_PER_LINE: f32 = 100.0;

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseScrollUnit {
    Line,
    Pixel,
}

/// Yaw and pitch angles (radians) used in turntable mode so the camera's
/// horizon never rolls.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct TurntableAngles {
    pub yaw: f32,
    pub pitch: f32,
}

impl TurntableAngles {
    pub fn rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch)
    }

    pub fn from_rotation(rotation: Quat) -> Self {
        let (yaw, neg_pitch, _) = rotation.to_euler(EulerRot::YXZ);
        Self {
            yaw,
            pitch: (-neg_pitch).clamp(-FRAC_PI_2, FRAC_PI_2),
        }
    }
}

/// World-space offset applied to the camera and orbit target by panning.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PanOffset(pub Vec3);

#[derive(Debug, Clone)]
pub struct ViewerState {
    pub transform: Transform,
    pub projection: Projection,
    pub zoom: Zoom,
    pub view_control: ViewControl,
    pub turntable: TurntableAngles,
    pub pan: PanOffset,
    pub mode: RenderMode,
    pub wireframe: bool,
    pub show_helpers: bool,
    pub selected_parts: Vec<usize>,
    pub bounds: Option<ModelBounds>,
    pub options: CliOptions,
    pub shift_held: bool,
}

impl ViewerState {
    pub fn new(options: CliOptions, bounds: Option<ModelBounds>, selected_parts: Vec<usize>) -> Self {
        let (mut transform, mut projection, mut zoom) = camera::initial_camera(Some(&options));
        if let Some(b) = bounds {
            camera::frame_model(&b, &mut transform, &mut projection, &mut zoom, Some(&options));
        }
        let turntable = TurntableAngles {
            yaw: options.view.yaw_deg.to_radians(),
            pitch: options
                .view
                .pitch_deg
                .to_radians()
                .clamp(-FRAC_PI_2, FRAC_PI_2),
        };
        Self {
            transform,
            projection,
            zoom,
            view_control: options.view_control,
            turntable,
            pan: PanOffset::default(),
            mode: options.mode,
            wireframe: options.wireframe,
            show_helpers: options.helpers,
            selected_parts,
            bounds,
            options,
            shift_held: false,
        }
    }

    pub fn orbit_target(&self) -> Vec3 {
        let base = self
            .options
            .target
            .unwrap_or_else(|| self.bounds.map_or(Vec3::ZERO, |b| b.center));
        base + self.pan.0
    }

    /// Re-centers the camera and orbit target on `bounds` while preserving orientation and distance.
    pub fn center_on_bounds(&mut self, bounds: Option<ModelBounds>) {
        let old_target = self.orbit_target();
        self.bounds = bounds;
        self.options.target = None;
        self.pan = PanOffset::default();
        let new_target = self.orbit_target();
        self.transform.translation += new_target - old_target;
    }

    pub fn orbit(&mut self, delta_px: Vec2) {
        if delta_px == Vec2::ZERO {
            return;
        }
        let delta = delta_px * ROTATE_SPEED;
        let rotation = match self.view_control {
            ViewControl::Turntable => {
                self.turntable.yaw -= delta.x;
                self.turntable.pitch =
                    (self.turntable.pitch + delta.y).clamp(-FRAC_PI_2, FRAC_PI_2);
                self.turntable.rotation()
            }
            ViewControl::Orbital => {
                self.transform.rotation
                    * Quat::from_rotation_x(-delta.y)
                    * Quat::from_rotation_y(-delta.x)
            }
        };
        let target = self.orbit_target();
        let distance = (self.transform.translation - target).length();
        self.transform.rotation = rotation;
        self.transform.translation = target + rotation * Vec3::new(0.0, 0.0, distance);
    }

    pub fn pan_view(&mut self, delta_px: Vec2, viewport_size: Vec2) {
        if delta_px == Vec2::ZERO {
            return;
        }
        let target = self.orbit_target();
        let distance = (self.transform.translation - target).length();
        let Some(world_height) = world_height_at_target(&self.projection, distance, viewport_size)
        else {
            return;
        };
        let world_per_pixel = world_height / viewport_size.y;
        let delta = (-self.transform.right() * delta_px.x + self.transform.up() * delta_px.y)
            * world_per_pixel;
        self.transform.translation += delta;
        self.pan.0 += delta;
    }

    pub fn zoom_lines(&mut self, lines: f32) {
        if lines != 0.0 {
            self.zoom.zoom_by(ZOOM_PER_LINE.powf(lines));
            camera::apply_zoom(self.zoom, &mut self.projection, Some(&self.options));
        }
    }

    pub fn reset_zoom(&mut self) {
        self.zoom.reset();
        camera::apply_zoom(self.zoom, &mut self.projection, Some(&self.options));
    }

    pub fn toggle_view_control(&mut self) {
        self.view_control = match self.view_control {
            ViewControl::Turntable => ViewControl::Orbital,
            ViewControl::Orbital => {
                self.turntable = TurntableAngles::from_rotation(self.transform.rotation);
                let rotation = self.turntable.rotation();
                let target = self.orbit_target();
                let distance = (self.transform.translation - target).length();
                self.transform.rotation = rotation;
                self.transform.translation = target + rotation * Vec3::new(0.0, 0.0, distance);
                ViewControl::Turntable
            }
        };
    }

    /// Formats the current camera view as copy-pastable CLI arguments.
    pub fn format_view_cli_args(&self) -> String {
        let (yaw_deg, pitch_deg, roll_deg) = match self.view_control {
            ViewControl::Turntable => (
                self.turntable.yaw.to_degrees(),
                self.turntable.pitch.to_degrees(),
                0.0,
            ),
            ViewControl::Orbital => {
                let (yaw, negative_pitch, roll) = self.transform.rotation.to_euler(EulerRot::YXZ);
                (
                    yaw.to_degrees(),
                    (-negative_pitch).to_degrees(),
                    roll.to_degrees(),
                )
            }
        };

        let yaw_deg = round_tiny_to_zero(yaw_deg, 0.005);
        let pitch_deg = round_tiny_to_zero(pitch_deg, 0.005);
        let roll_deg = round_tiny_to_zero(roll_deg, 0.005);

        let mut arguments = if roll_deg != 0.0 {
            format!("--view {yaw_deg:.2},{pitch_deg:.2},{roll_deg:.2}")
        } else {
            format!("--view {yaw_deg:.2},{pitch_deg:.2}")
        };

        let default_target = self.bounds.map_or(Vec3::ZERO, |bounds| bounds.center);
        let target = self.orbit_target();
        if !target.abs_diff_eq(default_target, 1e-4) {
            let target_x = round_tiny_to_zero(target.x, 5e-5);
            let target_y = round_tiny_to_zero(target.y, 5e-5);
            let target_z = round_tiny_to_zero(target.z, 5e-5);
            arguments.push_str(&format!(" --target {target_x:.4},{target_y:.4},{target_z:.4}"));
        }

        if (self.zoom.0 - 1.0).abs() > 1e-3 {
            arguments.push_str(&format!(" --zoom {:.3}", self.zoom.0));
        }

        arguments
    }

    pub fn handle_key(&mut self, key: char) -> bool {
        match key {
            'u' => self.mode.toggle(RenderMode::UvGrid),
            'n' => self.mode.toggle(RenderMode::Normals),
            'v' => self.mode.toggle(RenderMode::ViewNormals),
            'y' => self.mode.toggle(RenderMode::WorldY),
            'a' => self.mode.toggle(RenderMode::Albedo),
            's' => self.mode.toggle(RenderMode::Shadow),
            'k' => self.mode.toggle(RenderMode::Clay),
            'd' => self.mode.toggle(RenderMode::Depth),
            'w' => self.wireframe = !self.wireframe,
            't' => self.toggle_view_control(),
            'h' => self.show_helpers = !self.show_helpers,
            '⌫' => self.reset_zoom(),
            'c' => self.selected_parts.clear(),
            _ => return false,
        }
        true
    }
}

fn round_tiny_to_zero(value: f32, epsilon: f32) -> f32 {
    if value.abs() < epsilon { 0.0 } else { value }
}

pub fn world_height_at_target(
    projection: &Projection,
    distance: f32,
    viewport_size: Vec2,
) -> Option<f32> {
    if viewport_size.x <= 0.0 || viewport_size.y <= 0.0 {
        return None;
    }
    match projection {
        Projection::Perspective(perspective) => {
            Some(2.0 * distance * (perspective.fov / 2.0).tan())
        }
        Projection::Orthographic(orthographic) => {
            let aspect = viewport_size.x / viewport_size.y;
            let base_height = match orthographic.scaling_mode {
                ScalingMode::AutoMin {
                    min_width,
                    min_height,
                } => min_height.max(min_width / aspect),
                ScalingMode::Fixed { height, .. } => height,
            };
            Some(base_height * orthographic.scale)
        }
    }
}

#[cfg(test)]
pub fn scroll_lines(unit: MouseScrollUnit, delta: f32) -> f32 {
    match unit {
        MouseScrollUnit::Line => delta,
        MouseScrollUnit::Pixel => delta / PIXELS_PER_LINE,
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use super::*;
    use glbviewer::cli::{Ktx2Options, ModelPath, RenderSize, ViewAngle};

    fn test_options() -> CliOptions {
        CliOptions {
            model: ModelPath {
                dir: ".".into(),
                file: "model.glb".into(),
            },
            output: None,
            overwrite: false,
            size: RenderSize::default(),
            resolution: None,
            view: ViewAngle::default(),
            light: None,
            lighting: glbviewer::lighting::LightingSettings::default(),
            view_control: ViewControl::default(),
            mode: RenderMode::default(),
            wireframe: false,
            sheet: false,
            ortho: false,
            fov: None,
            scale: None,
            target: None,
            zoom: None,
            msaa: None,
            parts: Vec::new(),
            frame_parts: Vec::new(),
            hide_parts: Vec::new(),
            only_parts: Vec::new(),
            helpers: false,
            list_parts: false,
            list_joints: false,
            poses: Vec::new(),
            ktx2: Ktx2Options::default(),
            passes: Vec::new(),
        }
    }

    fn test_state() -> ViewerState {
        ViewerState::new(
            test_options(),
            Some(ModelBounds {
                center: Vec3::ZERO,
                radius: 1.0,
            }),
            Vec::new(),
        )
    }

    #[test]
    fn pixels_are_converted_to_lines() {
        assert!((scroll_lines(MouseScrollUnit::Pixel, 100.0) - 1.0).abs() < 1e-6);
        assert!((scroll_lines(MouseScrollUnit::Line, 1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn turntable_is_default_and_keeps_horizon_level() {
        let mut state = test_state();
        assert_eq!(state.view_control, ViewControl::Turntable);

        state.orbit(Vec2::new(80.0, 50.0));
        state.orbit(Vec2::new(-30.0, 40.0));
        // Right vector has zero Y component -> level horizon.
        assert!(state.transform.right().y.abs() < 1e-5);
    }

    #[test]
    fn orbital_mode_rotates_around_camera_axes_and_t_key_toggles() {
        let mut state = test_state();
        state.handle_key('t');
        assert_eq!(state.view_control, ViewControl::Orbital);

        state.orbit(Vec2::new(80.0, 50.0));
        // Switching back to turntable re-levels the horizon.
        state.handle_key('t');
        assert_eq!(state.view_control, ViewControl::Turntable);
        assert!(state.transform.right().y.abs() < 1e-5);
    }

    #[test]
    fn wheel_zooms_and_backspace_resets() {
        let mut state = test_state();
        state.zoom_lines(2.0);
        let Projection::Perspective(p) = state.projection else {
            panic!();
        };
        assert!(p.fov < FRAC_PI_4);

        state.handle_key('⌫');
        let Projection::Perspective(p) = state.projection else {
            panic!();
        };
        assert!((p.fov - FRAC_PI_4).abs() < 1e-6);
    }

    #[test]
    fn ortho_wheel_zooms_and_backspace_resets() {
        let mut opts = test_options();
        opts.ortho = true;
        let mut state = ViewerState::new(
            opts,
            Some(ModelBounds {
                center: Vec3::ZERO,
                radius: 1.0,
            }),
            Vec::new(),
        );
        state.zoom_lines(2.0);
        let Projection::Orthographic(o) = state.projection else {
            panic!();
        };
        assert!(o.scale < 1.0);

        state.handle_key('⌫');
        let Projection::Orthographic(o) = state.projection else {
            panic!();
        };
        assert!((o.scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn right_and_middle_drag_pan_view_and_shift_orbit_target() {
        let mut state = test_state();
        let before = state.transform.translation;
        state.pan_view(Vec2::new(20.0, 10.0), Vec2::new(512.0, 384.0));
        assert!(state.transform.translation.x < before.x);
        assert!(state.transform.translation.y > before.y);
        assert_ne!(state.orbit_target(), Vec3::ZERO);
    }

    #[test]
    fn ortho_pan_scales_with_zoom() {
        let mut opts = test_options();
        opts.ortho = true;
        let mut state = ViewerState::new(
            opts,
            Some(ModelBounds {
                center: Vec3::ZERO,
                radius: 1.0,
            }),
            Vec::new(),
        );
        let t0 = state.transform.translation;
        state.pan_view(Vec2::new(20.0, 0.0), Vec2::new(512.0, 384.0));
        let delta_unzoomed = (state.transform.translation - t0).length();

        state.zoom_lines(5.0);
        let t1 = state.transform.translation;
        state.pan_view(Vec2::new(20.0, 0.0), Vec2::new(512.0, 384.0));
        let delta_zoomed = (state.transform.translation - t1).length();
        assert!(delta_zoomed < delta_unzoomed);
    }

    #[test]
    fn mode_keys_toggle_and_switch_render_mode() {
        let mut state = test_state();
        assert_eq!(state.mode, RenderMode::Lit);
        state.handle_key('u');
        assert_eq!(state.mode, RenderMode::UvGrid);
        state.handle_key('u');
        assert_eq!(state.mode, RenderMode::Lit);
        state.handle_key('n');
        assert_eq!(state.mode, RenderMode::Normals);
        state.handle_key('y');
        assert_eq!(state.mode, RenderMode::WorldY);
        state.handle_key('a');
        assert_eq!(state.mode, RenderMode::Albedo);
        state.handle_key('s');
        assert_eq!(state.mode, RenderMode::Shadow);
    }

    #[test]
    fn center_on_bounds_shifts_camera_and_orbit_target_preserving_distance() {
        let mut opts = test_options();
        opts.target = Some(Vec3::new(1.0, 0.0, 0.0));
        let mut state = ViewerState::new(
            opts,
            Some(ModelBounds {
                center: Vec3::ZERO,
                radius: 1.0,
            }),
            Vec::new(),
        );
        state.pan_view(Vec2::new(20.0, 10.0), Vec2::new(512.0, 384.0));
        let old_offset = state.transform.translation - state.orbit_target();
        let old_rotation = state.transform.rotation;

        let part_bounds = ModelBounds {
            center: Vec3::new(4.0, 2.0, -3.0),
            radius: 0.5,
        };
        state.center_on_bounds(Some(part_bounds));

        assert!(state.orbit_target().abs_diff_eq(part_bounds.center, 1e-6));
        assert_eq!(state.pan.0, Vec3::ZERO);
        assert_eq!(state.transform.rotation, old_rotation);
        assert!((state.transform.translation - state.orbit_target()).abs_diff_eq(old_offset, 1e-5));
    }

    #[test]
    fn format_view_cli_args_default_omits_target_and_zoom() {
        let state = test_state();
        assert_eq!(state.format_view_cli_args(), "--view 0.00,0.00");
    }

    #[test]
    fn format_view_cli_args_includes_target_and_zoom_when_changed() {
        let mut state = test_state();
        state.orbit(Vec2::new(40.0, 30.0));
        state.pan_view(Vec2::new(20.0, 10.0), Vec2::new(512.0, 384.0));
        state.zoom_lines(10.0);

        let formatted = state.format_view_cli_args();
        assert!(formatted.starts_with("--view "), "{formatted}");
        assert!(formatted.contains(" --target "), "{formatted}");
        assert!(formatted.contains(" --zoom "), "{formatted}");

        let mut args: Vec<std::ffi::OsString> =
            formatted.split_whitespace().map(Into::into).collect();
        args.push("examples/cube.gltf".into());
        let parsed = glbviewer::cli::parse(args).expect("printed args should parse");
        assert!(parsed.target.is_some());
        assert!(parsed.zoom.is_some());
    }

    #[test]
    fn format_view_cli_args_includes_roll_in_orbital_mode() {
        let mut state = test_state();
        state.handle_key('t');
        state.orbit(Vec2::new(80.0, 50.0));
        state.orbit(Vec2::new(-30.0, 40.0));

        let formatted = state.format_view_cli_args();
        let view_value = formatted
            .strip_prefix("--view ")
            .expect("should start with --view ");
        let components: Vec<&str> = view_value.split(',').collect();
        assert_eq!(components.len(), 3, "expected yaw,pitch,roll: {formatted}");
    }
}
