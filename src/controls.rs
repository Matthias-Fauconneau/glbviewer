//! Mouse and keyboard controls.

use std::f32::consts::FRAC_PI_2;

use bevy::{
    camera::ScalingMode,
    input::mouse::{AccumulatedMouseMotion, MouseScrollUnit, MouseWheel},
    pbr::wireframe::WireframeConfig,
    prelude::*,
    window::PrimaryWindow,
};

use crate::{
    camera::{self, Zoom},
    cli::{CliOptions, RenderMode, RenderSize, ViewControl},
    model::ModelBounds,
};

/// Radians of rotation per pixel of mouse movement.
const ROTATE_SPEED: f32 = 0.01;

/// Magnification change per line scrolled (one notch of a typical wheel).
const ZOOM_PER_LINE: f32 = 1.1;

/// Scroll distance treated as one line when the device reports pixels, as
/// trackpads generally do.
const PIXELS_PER_LINE: f32 = 100.0;

pub struct ControlsPlugin;

impl Plugin for ControlsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ViewControl>()
            .init_resource::<TurntableAngles>()
            .init_resource::<PanOffset>()
            .add_systems(Startup, init_controls)
            .add_systems(
                Update,
                (
                    toggle_view_control,
                    orbit_camera.after(toggle_view_control),
                    pan_camera.after(toggle_view_control),
                    zoom_view.before(camera::apply_zoom),
                    toggle_render_mode,
                    toggle_wireframe,
                    close_on_escape,
                ),
            );
    }
}

/// Yaw and pitch angles (radians) used in turntable mode so the camera's
/// horizon never rolls.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq)]
struct TurntableAngles {
    yaw: f32,
    pitch: f32,
}

impl TurntableAngles {
    fn rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch)
    }

    fn from_rotation(rotation: Quat) -> Self {
        let (yaw, neg_pitch, _) = rotation.to_euler(EulerRot::YXZ);
        Self {
            yaw,
            pitch: (-neg_pitch).clamp(-FRAC_PI_2, FRAC_PI_2),
        }
    }
}

fn init_controls(
    options: Option<Res<CliOptions>>,
    mut view_control: ResMut<ViewControl>,
    mut turntable: ResMut<TurntableAngles>,
) {
    let Some(options) = options else {
        return;
    };
    *view_control = options.view_control;
    turntable.yaw = options.view.yaw_deg.to_radians();
    turntable.pitch = options
        .view
        .pitch_deg
        .to_radians()
        .clamp(-FRAC_PI_2, FRAC_PI_2);
}

/// World-space offset applied to the camera and orbit target by panning.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq)]
struct PanOffset(Vec3);

fn orbit_target(
    options: Option<&CliOptions>,
    bounds: Option<&ModelBounds>,
    pan: PanOffset,
) -> Vec3 {
    let base = options
        .and_then(|o| o.target)
        .unwrap_or_else(|| bounds.map_or(Vec3::ZERO, |bounds| bounds.center));
    base + pan.0
}

fn shift_pressed(keys: &ButtonInput<KeyCode>) -> bool {
    keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight)
}

fn is_panning(buttons: &ButtonInput<MouseButton>, keys: &ButtonInput<KeyCode>) -> bool {
    buttons.pressed(MouseButton::Right)
        || buttons.pressed(MouseButton::Middle)
        || (buttons.pressed(MouseButton::Left) && shift_pressed(keys))
}

fn world_height_at_target(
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
                ScalingMode::WindowSize => viewport_size.y,
                _ => orthographic.area.height(),
            };
            Some(base_height * orthographic.scale)
        }
        _ => None,
    }
}

/// Left-drag orbits the camera around the target using the active [`ViewControl`] mode:
/// - Turntable (default): horizontal motion orbits around the world vertical
///   axis (yaw) and vertical motion tilts around the camera's horizontal axis
///   (pitch, clamped to ±90°), keeping the horizon level without roll.
/// - Orbital: both horizontal and vertical motion orbit around the camera's
///   local Y and X axes relative to the current orientation.
#[allow(clippy::too_many_arguments)]
fn orbit_camera(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    view_control: Res<ViewControl>,
    bounds: Option<Res<ModelBounds>>,
    options: Option<Res<crate::cli::CliOptions>>,
    pan: Res<PanOffset>,
    mut turntable: ResMut<TurntableAngles>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    if !buttons.pressed(MouseButton::Left)
        || is_panning(&buttons, &keys)
        || motion.delta == Vec2::ZERO
    {
        return;
    }
    let delta = motion.delta * ROTATE_SPEED;
    let rotation = match *view_control {
        ViewControl::Turntable => {
            turntable.yaw -= delta.x;
            turntable.pitch = (turntable.pitch + delta.y).clamp(-FRAC_PI_2, FRAC_PI_2);
            turntable.rotation()
        }
        ViewControl::Orbital => {
            camera.rotation * Quat::from_rotation_x(-delta.y) * Quat::from_rotation_y(-delta.x)
        }
    };
    let target = orbit_target(options.as_deref(), bounds.as_deref(), *pan);
    let distance = (camera.translation - target).length();
    camera.rotation = rotation;
    camera.translation = target + rotation * Vec3::new(0.0, 0.0, distance);
}

/// Right-drag, middle-drag, or Shift+left-drag pans the camera and orbit target
/// across the camera's view plane.
#[allow(clippy::too_many_arguments)]
fn pan_camera(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    bounds: Option<Res<ModelBounds>>,
    options: Option<Res<CliOptions>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    mut pan: ResMut<PanOffset>,
    mut camera: Single<(&mut Transform, &Projection), With<Camera3d>>,
) {
    if !is_panning(&buttons, &keys) || motion.delta == Vec2::ZERO {
        return;
    }
    let viewport_size = window.as_ref().map_or_else(
        || {
            let size = options
                .as_deref()
                .map_or_else(RenderSize::default, |o| o.size);
            Vec2::new(size.width as f32, size.height as f32)
        },
        |w| w.size(),
    );
    let (transform, projection) = &mut *camera;
    let target = orbit_target(options.as_deref(), bounds.as_deref(), *pan);
    let distance = (transform.translation - target).length();
    let Some(world_height) = world_height_at_target(projection, distance, viewport_size) else {
        return;
    };
    let world_per_pixel = world_height / viewport_size.y;
    let delta = (-transform.right() * motion.delta.x + transform.up() * motion.delta.y)
        * world_per_pixel;
    transform.translation += delta;
    pan.0 += delta;
}

/// Scrolling up zooms in and scrolling down zooms out; Backspace resets the
/// zoom.
fn zoom_view(
    keys: Res<ButtonInput<KeyCode>>,
    mut wheel: MessageReader<MouseWheel>,
    mut zoom: ResMut<Zoom>,
) {
    // Converted event by event, as a mouse and a trackpad scrolled in the
    // same frame report in different units.
    let lines: f32 = wheel
        .read()
        .map(|event| scroll_lines(event.unit, event.y))
        .sum();

    if keys.just_pressed(KeyCode::Backspace) {
        zoom.reset();
    } else if lines != 0.0 {
        // Exponential, so that scrolling back the same amount undoes the zoom.
        zoom.zoom_by(ZOOM_PER_LINE.powf(lines));
    }
}

/// Pressing U, N, Y, A, or S toggles UV grid, normals, world-Y, albedo, or shadow mode.
fn toggle_render_mode(keys: Res<ButtonInput<KeyCode>>, mode: Option<ResMut<RenderMode>>) {
    let Some(mut mode) = mode else {
        return;
    };
    const BINDINGS: [(KeyCode, RenderMode); 5] = [
        (KeyCode::KeyU, RenderMode::UvGrid),
        (KeyCode::KeyN, RenderMode::Normals),
        (KeyCode::KeyY, RenderMode::WorldY),
        (KeyCode::KeyA, RenderMode::Albedo),
        (KeyCode::KeyS, RenderMode::Shadow),
    ];
    for (key, target) in BINDINGS {
        if keys.just_pressed(key) {
            mode.toggle(target);
        }
    }
}

/// Pressing W toggles the global wireframe overlay.
fn toggle_wireframe(
    keys: Res<ButtonInput<KeyCode>>,
    wireframe: Option<ResMut<WireframeConfig>>,
) {
    if keys.just_pressed(KeyCode::KeyW)
        && let Some(mut wf) = wireframe
    {
        wf.global = !wf.global;
    }
}

/// Pressing Esc closes the window.
fn close_on_escape(keys: Res<ButtonInput<KeyCode>>, mut exit: MessageWriter<AppExit>) {
    if keys.just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
    }
}

/// Pressing T toggles between turntable and orbital view control.
fn toggle_view_control(
    keys: Res<ButtonInput<KeyCode>>,
    bounds: Option<Res<ModelBounds>>,
    options: Option<Res<crate::cli::CliOptions>>,
    pan: Res<PanOffset>,
    mut view_control: ResMut<ViewControl>,
    mut turntable: ResMut<TurntableAngles>,
    mut camera: Option<Single<&mut Transform, With<Camera3d>>>,
) {
    if !keys.just_pressed(KeyCode::KeyT) {
        return;
    }
    *view_control = match *view_control {
        ViewControl::Turntable => ViewControl::Orbital,
        ViewControl::Orbital => {
            if let Some(camera) = camera.as_deref_mut() {
                *turntable = TurntableAngles::from_rotation(camera.rotation);
                let rotation = turntable.rotation();
                let target = orbit_target(options.as_deref(), bounds.as_deref(), *pan);
                let distance = (camera.translation - target).length();
                camera.rotation = rotation;
                camera.translation = target + rotation * Vec3::new(0.0, 0.0, distance);
            }
            ViewControl::Turntable
        }
    };
}

/// A scroll of `delta` in the given `unit`, in lines.
fn scroll_lines(unit: MouseScrollUnit, delta: f32) -> f32 {
    match unit {
        MouseScrollUnit::Line => delta,
        MouseScrollUnit::Pixel => delta / PIXELS_PER_LINE,
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use bevy::input::{
        ButtonState, InputPlugin,
        keyboard::{Key, KeyboardInput},
        mouse::{MouseButtonInput, MouseMotion},
        touch::TouchPhase,
    };

    use super::*;

    /// An app with just the camera and controls, updated once.
    fn app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            InputPlugin,
            camera::CameraPlugin,
            ControlsPlugin,
        ));
        app.update();
        app
    }

    /// Height of the camera's view per unit of distance from it; inversely
    /// proportional to how large things appear.
    fn view_height(app: &mut App) -> f32 {
        let mut camera = app
            .world_mut()
            .query_filtered::<&Projection, With<Camera3d>>();
        let Projection::Perspective(perspective) = camera.single(app.world()).unwrap() else {
            panic!("camera is not perspective");
        };
        2.0 * (perspective.fov / 2.0).tan()
    }

    fn scroll(app: &mut App, unit: MouseScrollUnit, y: f32) {
        app.world_mut().write_message(MouseWheel {
            unit,
            x: 0.0,
            y,
            window: Entity::PLACEHOLDER,
            phase: TouchPhase::Moved,
        });
    }

    #[test]
    fn wheel_zooms_and_backspace_resets() {
        let mut app = app();
        let unzoomed = view_height(&mut app);

        scroll(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        let zoomed_in = view_height(&mut app);
        assert!((zoomed_in - unzoomed / ZOOM_PER_LINE).abs() < 1e-5);

        // The zoom holds while nothing is scrolled.
        app.update();
        assert_eq!(view_height(&mut app), zoomed_in);

        scroll(&mut app, MouseScrollUnit::Line, -3.0);
        app.update();
        assert!(view_height(&mut app) > unzoomed);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Backspace,
            logical_key: Key::Backspace,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!((view_height(&mut app) - unzoomed).abs() < 1e-5);
    }

    #[test]
    fn scrolls_in_different_units_in_one_frame_all_count() {
        let mut app = app();
        let unzoomed = view_height(&mut app);

        scroll(&mut app, MouseScrollUnit::Line, 1.0);
        scroll(&mut app, MouseScrollUnit::Pixel, PIXELS_PER_LINE);
        app.update();
        let expected = unzoomed / ZOOM_PER_LINE.powi(2);
        assert!((view_height(&mut app) - expected).abs() < 1e-5);
    }

    #[test]
    fn pixels_are_converted_to_lines() {
        assert_eq!(scroll_lines(MouseScrollUnit::Line, -2.0), -2.0);
        assert_eq!(
            scroll_lines(MouseScrollUnit::Pixel, 2.5 * PIXELS_PER_LINE),
            2.5
        );
    }

    #[test]
    fn mode_keys_toggle_and_switch_render_mode() {
        let mut app = app();
        app.init_resource::<RenderMode>();
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::Lit);

        let press_and_release = |app: &mut App, key_code: KeyCode, ch: &str| {
            app.world_mut().write_message(KeyboardInput {
                key_code,
                logical_key: Key::Character(ch.into()),
                state: ButtonState::Pressed,
                text: None,
                repeat: false,
                window: Entity::PLACEHOLDER,
            });
            app.update();
            app.world_mut().write_message(KeyboardInput {
                key_code,
                logical_key: Key::Character(ch.into()),
                state: ButtonState::Released,
                text: None,
                repeat: false,
                window: Entity::PLACEHOLDER,
            });
            app.update();
        };

        press_and_release(&mut app, KeyCode::KeyU, "u");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::UvGrid);

        press_and_release(&mut app, KeyCode::KeyN, "n");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::Normals);

        press_and_release(&mut app, KeyCode::KeyY, "y");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::WorldY);

        press_and_release(&mut app, KeyCode::KeyA, "a");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::Albedo);

        press_and_release(&mut app, KeyCode::KeyS, "s");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::Shadow);

        // Pressing the active mode key again returns to Lit.
        press_and_release(&mut app, KeyCode::KeyS, "s");
        assert_eq!(*app.world().resource::<RenderMode>(), RenderMode::Lit);
    }

    fn drag_left(app: &mut App, delta: Vec2) {
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: Entity::PLACEHOLDER,
        });
        app.world_mut().write_message(MouseMotion { delta });
        app.update();
    }

    fn press_key(app: &mut App, key_code: KeyCode, ch: &str) {
        app.world_mut().write_message(KeyboardInput {
            key_code,
            logical_key: Key::Character(ch.into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        app.world_mut().write_message(KeyboardInput {
            key_code,
            logical_key: Key::Character(ch.into()),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
    }

    fn camera_rotation(app: &mut App) -> Quat {
        let mut query = app.world_mut().query_filtered::<&Transform, With<Camera3d>>();
        query.single(app.world()).unwrap().rotation
    }

    #[test]
    fn turntable_is_default_and_keeps_horizon_level() {
        let mut app = app();
        assert_eq!(
            *app.world().resource::<ViewControl>(),
            ViewControl::Turntable
        );

        // Pitch down 45 deg, then yaw right 90 deg.
        drag_left(&mut app, Vec2::new(0.0, FRAC_PI_4 / ROTATE_SPEED));
        drag_left(&mut app, Vec2::new(FRAC_PI_2 / ROTATE_SPEED, 0.0));

        let rot = camera_rotation(&mut app);
        let right = rot * Vec3::X;
        assert!(right.y.abs() < 1e-5, "expected no roll, got right={right:?}");

        // Pitch is clamped to [-PI/2, PI/2].
        drag_left(&mut app, Vec2::new(0.0, 10.0 / ROTATE_SPEED));
        assert!((app.world().resource::<TurntableAngles>().pitch - FRAC_PI_2).abs() < 1e-5);
    }

    #[test]
    fn orbital_mode_rotates_around_camera_axes_and_t_key_toggles() {
        let mut app = app();

        press_key(&mut app, KeyCode::KeyT, "t");
        assert_eq!(*app.world().resource::<ViewControl>(), ViewControl::Orbital);

        // Pitch 45 deg then yaw 90 deg around camera axes rolls the camera's right axis.
        drag_left(&mut app, Vec2::new(0.0, FRAC_PI_4 / ROTATE_SPEED));
        drag_left(&mut app, Vec2::new(FRAC_PI_2 / ROTATE_SPEED, 0.0));

        let orbital_right = camera_rotation(&mut app) * Vec3::X;
        assert!(
            orbital_right.y.abs() > 0.5,
            "expected orbital rotation to roll camera right into Y, got {orbital_right:?}"
        );

        // Toggling back to turntable removes roll.
        press_key(&mut app, KeyCode::KeyT, "t");
        assert_eq!(
            *app.world().resource::<ViewControl>(),
            ViewControl::Turntable
        );
        let turntable_right = camera_rotation(&mut app) * Vec3::X;
        assert!(
            turntable_right.y.abs() < 1e-5,
            "expected turntable toggle to clear roll, got {turntable_right:?}"
        );
    }

    fn ortho_app() -> App {
        use crate::cli::{ModelPath, RenderSize, ViewAngle};

        let mut app = App::new();
        app.insert_resource(CliOptions {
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
            view_control: ViewControl::default(),
            mode: RenderMode::default(),
            wireframe: false,
            sheet: false,
            ortho: true,
            fov: None,
            scale: None,
            target: None,
            zoom: None,
            msaa: None,
            parts: Vec::new(),
            helpers: false,
            list_parts: false,
            list_joints: false,
            poses: Vec::new(),
            ktx2: crate::cli::Ktx2Options::default(),
            passes: Vec::new(),
        })
        .add_plugins((
            MinimalPlugins,
            InputPlugin,
            camera::CameraPlugin,
            ControlsPlugin,
        ));
        app.update();
        app
    }

    #[test]
    fn ortho_wheel_zooms_and_backspace_resets() {
        let mut app = ortho_app();

        let ortho_scale = |app: &mut App| -> f32 {
            let mut camera = app
                .world_mut()
                .query_filtered::<&Projection, With<Camera3d>>();
            let Projection::Orthographic(ortho) = camera.single(app.world()).unwrap() else {
                panic!("camera is not orthographic");
            };
            ortho.scale
        };

        assert_eq!(ortho_scale(&mut app), 1.0);

        scroll(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        assert!((ortho_scale(&mut app) - 1.0 / ZOOM_PER_LINE).abs() < 1e-5);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Backspace,
            logical_key: Key::Backspace,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!((ortho_scale(&mut app) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn escape_closes_window() {
        let mut app = app();
        assert!(app.should_exit().is_none());

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Escape,
            logical_key: Key::Escape,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert_eq!(app.should_exit(), Some(AppExit::Success));
    }

    fn drag_button(app: &mut App, button: MouseButton, delta: Vec2) {
        app.world_mut().write_message(MouseButtonInput {
            button,
            state: ButtonState::Pressed,
            window: Entity::PLACEHOLDER,
        });
        app.world_mut().write_message(MouseMotion { delta });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button,
            state: ButtonState::Released,
            window: Entity::PLACEHOLDER,
        });
        app.update();
    }

    fn camera_translation(app: &mut App) -> Vec3 {
        let mut query = app.world_mut().query_filtered::<&Transform, With<Camera3d>>();
        query.single(app.world()).unwrap().translation
    }

    #[test]
    fn right_and_middle_drag_pan_view_and_shift_orbit_target() {
        let mut app = app();
        let initial_pos = camera_translation(&mut app);
        let initial_rot = camera_rotation(&mut app);

        // Drag right by 100 px with right mouse button: camera moves left (-X).
        drag_button(&mut app, MouseButton::Right, Vec2::new(100.0, 0.0));
        let after_right = camera_translation(&mut app);
        assert!(after_right.x < initial_pos.x - 0.1);
        assert!((after_right.y - initial_pos.y).abs() < 1e-5);
        assert!((after_right.z - initial_pos.z).abs() < 1e-5);
        assert_eq!(camera_rotation(&mut app), initial_rot);

        // Drag down by 100 px with middle mouse button: camera moves up (+Y).
        drag_button(&mut app, MouseButton::Middle, Vec2::new(0.0, 100.0));
        let after_middle = camera_translation(&mut app);
        assert!((after_middle.x - after_right.x).abs() < 1e-5);
        assert!(after_middle.y > after_right.y + 0.1);
        assert!((after_middle.z - after_right.z).abs() < 1e-5);

        let pan = app.world().resource::<PanOffset>().0;
        assert!((pan - (after_middle - initial_pos)).length() < 1e-5);

        // Orbiting afterwards rotates around the panned target, keeping distance constant.
        let dist_before = (after_middle - pan).length();
        drag_left(&mut app, Vec2::new(FRAC_PI_2 / ROTATE_SPEED, 0.0));
        let after_orbit = camera_translation(&mut app);
        let dist_after = (after_orbit - pan).length();
        assert!((dist_after - dist_before).abs() < 1e-4);
        assert!((after_orbit.y - pan.y).abs() < 1e-4);
    }

    #[test]
    fn shift_left_drag_pans_without_orbiting() {
        let mut app = app();
        let initial_pos = camera_translation(&mut app);
        let initial_rot = camera_rotation(&mut app);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::ShiftLeft,
            logical_key: Key::Shift,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        drag_button(&mut app, MouseButton::Left, Vec2::new(50.0, -50.0));

        let pos = camera_translation(&mut app);
        assert!(pos.x < initial_pos.x - 0.05);
        assert!(pos.y < initial_pos.y - 0.05);
        assert_eq!(camera_rotation(&mut app), initial_rot);
    }

    #[test]
    fn ortho_pan_scales_with_zoom() {
        let mut app = ortho_app();

        let pos0 = camera_translation(&mut app);
        drag_button(&mut app, MouseButton::Right, Vec2::new(100.0, 0.0));
        let step_unzoomed = (camera_translation(&mut app) - pos0).length();

        scroll(&mut app, MouseScrollUnit::Line, 1.0);
        app.update();
        let pos1 = camera_translation(&mut app);
        drag_button(&mut app, MouseButton::Right, Vec2::new(100.0, 0.0));
        let step_zoomed = (camera_translation(&mut app) - pos1).length();

        assert!((step_zoomed - step_unzoomed / ZOOM_PER_LINE).abs() < 1e-4);
    }
}
