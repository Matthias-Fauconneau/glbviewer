//! A single shadow-casting "sun" plus a little ambient fill.

use bevy::{
    light::{CascadeShadowConfigBuilder, light_consts::lux},
    prelude::*,
};

use crate::{
    camera,
    cli::{CliOptions, LightAngle},
    model::ModelBounds,
};

pub struct LightingPlugin;

impl Plugin for LightingPlugin {
    fn build(&self, app: &mut App) {
        // Low ambient fill so faces in shadow aren't pure black.
        app.insert_resource(GlobalAmbientLight {
            brightness: 200.0,
            ..default()
        })
        .add_systems(Startup, spawn_sun)
        .add_systems(
            Update,
            fit_shadows
                .run_if(resource_added::<ModelBounds>)
                .after(camera::frame_model),
        );
    }
}

/// Returns the world-space sun [`Transform`] for `light`, or the default angled
/// overhead sun when `None`.
pub fn sun_transform(light: Option<LightAngle>) -> Transform {
    if let Some(light) = light {
        Transform::from_rotation(light.rotation())
    } else {
        Transform::from_xyz(2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y)
    }
}

/// The sun: when `--light` is given, shines from that angle in world/scene
/// space. Otherwise it defaults to high and off to one side in world space,
/// staying fixed while the camera orbits around the model.
fn spawn_sun(mut commands: Commands, options: Option<Res<CliOptions>>) {
    let sun = DirectionalLight {
        illuminance: lux::AMBIENT_DAYLIGHT,
        shadow_maps_enabled: true,
        ..default()
    };
    let light = options.and_then(|options| options.light);
    commands.spawn((sun, sun_transform(light)));
}

/// The default shadow cascades are sized for large outdoor scenes; fit a
/// single cascade tightly around the model for crisp shadows at any scale.
pub fn fit_shadows(
    mut commands: Commands,
    bounds: Res<ModelBounds>,
    sun: Single<Entity, With<DirectionalLight>>,
    camera: Single<&Transform, With<Camera3d>>,
) {
    // Cascade distances are measured from the camera, which looks at the
    // model's centre.
    let distance = (camera.translation - bounds.center).length();
    let reach = bounds.radius * 1.5;
    commands.entity(*sun).insert(
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            minimum_distance: (distance - reach).max(1e-3),
            maximum_distance: distance + reach,
            first_cascade_far_bound: distance + reach,
            ..default()
        }
        .build(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{LightAngle, ModelPath, RenderSize, ViewAngle, ViewControl};

    #[test]
    fn spawn_sun_uses_light_option_in_world_space() {
        let mut app = App::new();
        let view = ViewAngle {
            yaw_deg: 180.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
        };
        let light = LightAngle {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        };
        app.insert_resource(CliOptions {
            model: ModelPath {
                dir: ".".into(),
                file: "model.glb".into(),
            },
            output: None,
            overwrite: false,
            size: RenderSize::default(),
            resolution: None,
            view,
            light: Some(light),
            view_control: ViewControl::default(),
            mode: crate::cli::RenderMode::default(),
            wireframe: false,
            sheet: false,
            ortho: false,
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
        .add_plugins(TransformPlugin)
        .add_systems(Startup, spawn_sun);

        app.update();

        let mut query = app
            .world_mut()
            .query_filtered::<(Option<&ChildOf>, &Transform), With<DirectionalLight>>();
        let (child_of, transform) = query.single(app.world()).unwrap();
        assert!(child_of.is_none());
        // Front light (0, 0) shines from +Z toward -Z in world space, regardless of --view.
        assert!(transform.forward().as_vec3().abs_diff_eq(Vec3::NEG_Z, 1e-5));
    }

    #[test]
    fn spawn_sun_defaults_to_world_space_without_light_option() {
        let mut app = App::new();
        app.add_systems(Startup, spawn_sun);

        app.update();

        let mut query = app
            .world_mut()
            .query_filtered::<(Option<&ChildOf>, &Transform), With<DirectionalLight>>();
        let (child_of, transform) = query.single(app.world()).unwrap();
        assert!(child_of.is_none());
        let expected = Transform::from_xyz(2.0, 4.0, 3.0)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .forward();
        assert!(transform.forward().as_vec3().abs_diff_eq(expected.as_vec3(), 1e-5));
    }
}
