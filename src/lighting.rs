//! A single shadow-casting "sun" plus a little ambient fill.

use glam::{Mat4, Vec3};

use crate::{
    camera::Transform,
    cli::LightAngle,
    model::ModelBounds,
};

/// Returns the world-space sun [`Transform`] for `light`, or the default angled
/// overhead sun when `None`.
pub fn sun_transform(light: Option<LightAngle>) -> Transform {
    if let Some(light) = light {
        Transform::from_rotation(light.rotation())
    } else {
        Transform::from_xyz(2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y)
    }
}

/// Returns the normalized direction the directional sun shines *toward* in world space.
pub fn sun_direction(light: Option<LightAngle>) -> Vec3 {
    sun_transform(light).forward().normalize_or_zero()
}

/// Returns a tight orthographic light-space view-projection matrix covering `bounds`
/// in Vulkan `[0, 1]` depth / Y-down clip space.
pub fn sun_view_proj(light: Option<LightAngle>, bounds: &ModelBounds) -> Mat4 {
    let tf = sun_transform(light);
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
}
