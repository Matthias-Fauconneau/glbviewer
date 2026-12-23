//! A single shadow-casting "sun" plus a little ambient fill.

use glam::{Mat4, Quat, Vec3};

use crate::{
    camera::Transform,
    cli::{LightAngle, LightPreset},
    model::ModelBounds,
};

/// Resolved lighting parameters applied to the lit shading pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightingSettings {
    /// Directional key-light radiance multiplier (default: `10.0`).
    pub key_intensity: f32,
    /// Constant ambient fill intensity (default: `0.20`).
    pub ambient_intensity: f32,
    /// Pre-tonemap exposure multiplier (default: `1.0`).
    pub exposure: f32,
    /// Optional default light angle used when `--light` is not explicitly specified.
    pub default_light_angle: Option<LightAngle>,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self::from_preset(LightPreset::Studio)
    }
}

impl LightingSettings {
    /// Returns the base lighting configuration for `preset`.
    pub fn from_preset(preset: LightPreset) -> Self {
        match preset {
            LightPreset::Studio => Self {
                key_intensity: 7.5,
                ambient_intensity: 0.28,
                exposure: 1.0,
                default_light_angle: Some(LightAngle {
                    yaw_deg: 35.0,
                    pitch_deg: 45.0,
                }),
            },
            LightPreset::Outdoor => Self {
                key_intensity: 14.0,
                ambient_intensity: 0.30,
                exposure: 1.0,
                default_light_angle: Some(LightAngle {
                    yaw_deg: 35.0,
                    pitch_deg: 55.0,
                }),
            },
            LightPreset::Neutral => Self {
                key_intensity: 8.0,
                ambient_intensity: 0.45,
                exposure: 1.0,
                default_light_angle: Some(LightAngle {
                    yaw_deg: 20.0,
                    pitch_deg: 35.0,
                }),
            },
        }
    }

    /// Applies optional explicit CLI overrides on top of this preset.
    pub fn with_overrides(
        mut self,
        key_intensity: Option<f32>,
        ambient_intensity: Option<f32>,
        exposure: Option<f32>,
    ) -> Self {
        if let Some(value) = key_intensity {
            self.key_intensity = value;
        }
        if let Some(value) = ambient_intensity {
            self.ambient_intensity = value;
        }
        if let Some(value) = exposure {
            self.exposure = value;
        }
        self
    }
}

/// Returns the world-space sun [`Transform`] for `light`, or the default angled
/// overhead sun when `None`.
pub fn sun_transform(light: Option<LightAngle>) -> Transform {
    sun_transform_for_camera(light, Quat::IDENTITY, true)
}

/// Returns the sun [`Transform`] for `light`, rotated by `camera_rotation` when
/// `world_light` is `false` (view-relative by default), or in world/scene space
/// when `world_light` is `true`.
pub fn sun_transform_for_camera(
    light: Option<LightAngle>,
    camera_rotation: Quat,
    world_light: bool,
) -> Transform {
    let local_rotation = if let Some(light) = light {
        light.rotation()
    } else {
        Transform::from_xyz(2.0, 4.0, 3.0)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .rotation
    };
    let rotation = if world_light {
        local_rotation
    } else {
        camera_rotation * local_rotation
    };
    Transform::from_rotation(rotation)
}

/// Returns the normalized direction the directional sun shines *toward* in world space.
pub fn sun_direction(light: Option<LightAngle>) -> Vec3 {
    sun_transform(light).forward().normalize_or_zero()
}

/// Returns the normalized direction the directional sun shines *toward* in world space,
/// respecting view-relative vs world-space lighting.
pub fn sun_direction_for_camera(
    light: Option<LightAngle>,
    camera_rotation: Quat,
    world_light: bool,
) -> Vec3 {
    sun_transform_for_camera(light, camera_rotation, world_light)
        .forward()
        .normalize_or_zero()
}

/// Returns a tight orthographic light-space view-projection matrix covering `bounds`
/// in Vulkan `[0, 1]` depth / Y-down clip space.
pub fn sun_view_proj(light: Option<LightAngle>, bounds: &ModelBounds) -> Mat4 {
    sun_view_proj_for_camera(light, Quat::IDENTITY, true, bounds)
}

/// Returns a tight orthographic light-space view-projection matrix covering `bounds`
/// in Vulkan `[0, 1]` depth / Y-down clip space, respecting view-relative vs world-space lighting.
pub fn sun_view_proj_for_camera(
    light: Option<LightAngle>,
    camera_rotation: Quat,
    world_light: bool,
    bounds: &ModelBounds,
) -> Mat4 {
    let tf = sun_transform_for_camera(light, camera_rotation, world_light);
    let r = (bounds.radius * 1.1).max(0.1);
    let light_pos = bounds.center - tf.forward() * (r * 2.0);
    let light_tf = Transform::from_translation(light_pos).with_rotation(tf.rotation);
    let view = light_tf.view_matrix();
    let proj = glam::camera::rh::proj::directx::orthographic(-r, r, -r, r, 0.01, r * 4.0);
    proj * view
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_sun_uses_light_option_in_world_space() {
        let light = LightAngle {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        };
        let transform = sun_transform(Some(light));
        // Front light (0, 0) shines from +Z toward -Z in world space.
        assert!(transform.forward().abs_diff_eq(Vec3::NEG_Z, 1e-5));
    }

    #[test]
    fn spawn_sun_defaults_to_world_space_without_light_option() {
        let transform = sun_transform(None);
        let expected = Transform::from_xyz(2.0, 4.0, 3.0)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .forward();
        assert!(transform.forward().abs_diff_eq(expected, 1e-5));
    }

    #[test]
    fn view_relative_light_follows_camera_rotation() {
        let light = LightAngle {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        };
        let right_camera = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);

        // View-relative (world_light = false): front light (0,0) shines from camera (+X) toward -X.
        let view_relative = sun_direction_for_camera(Some(light), right_camera, false);
        assert!(view_relative.abs_diff_eq(Vec3::NEG_X, 1e-5));

        // World-space (world_light = true): front light (0,0) still shines from +Z toward -Z.
        let world_space = sun_direction_for_camera(Some(light), right_camera, true);
        assert!(world_space.abs_diff_eq(Vec3::NEG_Z, 1e-5));
    }

    #[test]
    fn lighting_presets_and_overrides_behave_as_expected() {
        let studio = LightingSettings::from_preset(LightPreset::Studio);
        assert_eq!(studio.key_intensity, 7.5);
        assert_eq!(studio.ambient_intensity, 0.28);
        assert_eq!(studio.exposure, 1.0);
        assert_eq!(
            studio.default_light_angle,
            Some(LightAngle {
                yaw_deg: 35.0,
                pitch_deg: 45.0,
            })
        );

        let outdoor = LightingSettings::from_preset(LightPreset::Outdoor);
        assert!(outdoor.key_intensity > studio.key_intensity);
        assert!(outdoor.default_light_angle.is_some());

        let neutral = LightingSettings::from_preset(LightPreset::Neutral);
        assert!(neutral.ambient_intensity > outdoor.ambient_intensity);
        assert!(neutral.default_light_angle.is_some());

        let overridden = outdoor.with_overrides(Some(6.0), Some(0.15), Some(1.5));
        assert_eq!(overridden.key_intensity, 6.0);
        assert_eq!(overridden.ambient_intensity, 0.15);
        assert_eq!(overridden.exposure, 1.5);
        assert_eq!(overridden.default_light_angle, outdoor.default_light_angle);
    }
}
