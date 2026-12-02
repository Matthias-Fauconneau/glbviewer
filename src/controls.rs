//! Mouse and keyboard controls.

use std::f32::consts::FRAC_PI_2;

use bevy::{
    input::mouse::{AccumulatedMouseMotion, MouseScrollUnit, MouseWheel},
    prelude::*,
};

use crate::{
    albedo::AlbedoMode,
    camera::{self, Zoom},
    cli::{CliOptions, ViewControl},
    model::ModelBounds,
    normals::NormalsMode,
    uv_grid::UvGridMode,
    world_y::WorldYMode,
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
            .add_systems(Startup, init_controls)
            .add_systems(
                Update,
                (
                    toggle_view_control,
                    orbit_camera.after(toggle_view_control),
                    zoom_view.before(camera::apply_zoom),
                    toggle_uv_grid,
                    toggle_normals,
                    toggle_world_y,
                    toggle_albedo,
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

/// Left-drag orbits the camera around the origin using the active [`ViewControl`] mode:
/// - Turntable (default): horizontal motion orbits around the world vertical
///   axis (yaw) and vertical motion tilts around the camera's horizontal axis
///   (pitch, clamped to ±90°), keeping the horizon level without roll.
/// - Orbital: both horizontal and vertical motion orbit around the camera's
///   local Y and X axes relative to the current orientation.
fn orbit_camera(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    view_control: Res<ViewControl>,
    bounds: Option<Res<ModelBounds>>,
    mut turntable: ResMut<TurntableAngles>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    if !buttons.pressed(MouseButton::Left) || motion.delta == Vec2::ZERO {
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
    let target = bounds.map_or(Vec3::ZERO, |bounds| bounds.center);
    let distance = (camera.translation - target).length();
    camera.rotation = rotation;
    camera.translation = target + rotation * Vec3::new(0.0, 0.0, distance);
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

/// Pressing U toggles the UV test/debug grid mode.
fn toggle_uv_grid(
    keys: Res<ButtonInput<KeyCode>>,
    uv_grid: Option<ResMut<UvGridMode>>,
    normals: Option<ResMut<NormalsMode>>,
    world_y: Option<ResMut<WorldYMode>>,
    albedo: Option<ResMut<AlbedoMode>>,
) {
    if keys.just_pressed(KeyCode::KeyU)
        && let Some(mut uv_grid) = uv_grid
    {
        uv_grid.toggle();
        if uv_grid.enabled {
            if let Some(mut normals) = normals {
                normals.enabled = false;
            }
            if let Some(mut world_y) = world_y {
                world_y.enabled = false;
            }
            if let Some(mut albedo) = albedo {
                albedo.enabled = false;
            }
        }
    }
}

/// Pressing N toggles the world-space surface normals mode.
fn toggle_normals(
    keys: Res<ButtonInput<KeyCode>>,
    normals: Option<ResMut<NormalsMode>>,
    uv_grid: Option<ResMut<UvGridMode>>,
    world_y: Option<ResMut<WorldYMode>>,
    albedo: Option<ResMut<AlbedoMode>>,
) {
    if keys.just_pressed(KeyCode::KeyN)
        && let Some(mut normals) = normals
    {
        normals.toggle();
        if normals.enabled {
            if let Some(mut uv_grid) = uv_grid {
                uv_grid.enabled = false;
            }
            if let Some(mut world_y) = world_y {
                world_y.enabled = false;
            }
            if let Some(mut albedo) = albedo {
                albedo.enabled = false;
            }
        }
    }
}

/// Pressing Y toggles the world-space Y height mode.
fn toggle_world_y(
    keys: Res<ButtonInput<KeyCode>>,
    world_y: Option<ResMut<WorldYMode>>,
    uv_grid: Option<ResMut<UvGridMode>>,
    normals: Option<ResMut<NormalsMode>>,
    albedo: Option<ResMut<AlbedoMode>>,
) {
    if keys.just_pressed(KeyCode::KeyY)
        && let Some(mut world_y) = world_y
    {
        world_y.toggle();
        if world_y.enabled {
            if let Some(mut uv_grid) = uv_grid {
                uv_grid.enabled = false;
            }
            if let Some(mut normals) = normals {
                normals.enabled = false;
            }
            if let Some(mut albedo) = albedo {
                albedo.enabled = false;
            }
        }
    }
}

/// Pressing A toggles the unlit albedo (base color) mode.
fn toggle_albedo(
    keys: Res<ButtonInput<KeyCode>>,
    albedo: Option<ResMut<AlbedoMode>>,
    uv_grid: Option<ResMut<UvGridMode>>,
    normals: Option<ResMut<NormalsMode>>,
    world_y: Option<ResMut<WorldYMode>>,
) {
    if keys.just_pressed(KeyCode::KeyA)
        && let Some(mut albedo) = albedo
    {
        albedo.toggle();
        if albedo.enabled {
            if let Some(mut uv_grid) = uv_grid {
                uv_grid.enabled = false;
            }
            if let Some(mut normals) = normals {
                normals.enabled = false;
            }
            if let Some(mut world_y) = world_y {
                world_y.enabled = false;
            }
        }
    }
}

/// Pressing T toggles between turntable and orbital view control.
fn toggle_view_control(
    keys: Res<ButtonInput<KeyCode>>,
    bounds: Option<Res<ModelBounds>>,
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
                let target = bounds.map_or(Vec3::ZERO, |bounds| bounds.center);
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
    fn u_key_toggles_uv_grid_mode() {
        let mut app = app();
        app.init_resource::<UvGridMode>();
        assert!(!app.world().resource::<UvGridMode>().enabled);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyU,
            logical_key: Key::Character("u".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(app.world().resource::<UvGridMode>().enabled);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyU,
            logical_key: Key::Character("u".into()),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyU,
            logical_key: Key::Character("u".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(!app.world().resource::<UvGridMode>().enabled);
    }

    #[test]
    fn n_key_toggles_normals_mode_and_disables_uv_grid() {
        let mut app = app();
        app.init_resource::<NormalsMode>()
            .init_resource::<UvGridMode>();
        app.world_mut().resource_mut::<UvGridMode>().enabled = true;

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyN,
            logical_key: Key::Character("n".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(app.world().resource::<NormalsMode>().enabled);
        assert!(!app.world().resource::<UvGridMode>().enabled);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyN,
            logical_key: Key::Character("n".into()),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyN,
            logical_key: Key::Character("n".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(!app.world().resource::<NormalsMode>().enabled);
    }

    #[test]
    fn y_key_toggles_world_y_mode_and_disables_other_modes() {
        let mut app = app();
        app.init_resource::<WorldYMode>()
            .init_resource::<NormalsMode>()
            .init_resource::<UvGridMode>();
        app.world_mut().resource_mut::<NormalsMode>().enabled = true;

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyY,
            logical_key: Key::Character("y".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(app.world().resource::<WorldYMode>().enabled);
        assert!(!app.world().resource::<NormalsMode>().enabled);
        assert!(!app.world().resource::<UvGridMode>().enabled);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyY,
            logical_key: Key::Character("y".into()),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyY,
            logical_key: Key::Character("y".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(!app.world().resource::<WorldYMode>().enabled);
    }

    #[test]
    fn a_key_toggles_albedo_mode_and_disables_other_modes() {
        let mut app = app();
        app.init_resource::<AlbedoMode>()
            .init_resource::<WorldYMode>()
            .init_resource::<NormalsMode>()
            .init_resource::<UvGridMode>();
        app.world_mut().resource_mut::<NormalsMode>().enabled = true;

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyA,
            logical_key: Key::Character("a".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(app.world().resource::<AlbedoMode>().enabled);
        assert!(!app.world().resource::<NormalsMode>().enabled);
        assert!(!app.world().resource::<WorldYMode>().enabled);
        assert!(!app.world().resource::<UvGridMode>().enabled);

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyA,
            logical_key: Key::Character("a".into()),
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();

        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyA,
            logical_key: Key::Character("a".into()),
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        assert!(!app.world().resource::<AlbedoMode>().enabled);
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

    #[test]
    fn ortho_wheel_zooms_and_backspace_resets() {
        use crate::cli::{ModelPath, RenderSize, ViewAngle};

        let mut app = App::new();
        app.insert_resource(CliOptions {
            model: ModelPath {
                dir: ".".into(),
                file: "model.glb".into(),
            },
            output: None,
            size: RenderSize::default(),
            view: ViewAngle::default(),
            light: None,
            view_control: ViewControl::default(),
            uv_grid: false,
            normals: false,
            world_y: false,
            albedo: false,
            ortho: true,
            scale: None,
        })
        .add_plugins((
            MinimalPlugins,
            InputPlugin,
            camera::CameraPlugin,
            ControlsPlugin,
        ));
        app.update();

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
}
