//! The viewing camera, moved back to fit the model once it is measured, and
//! its zoom.

use std::f32::consts::FRAC_PI_4;

use glam::{Mat4, Quat, Vec2, Vec3};
use vulkano::format::Format;

use crate::{
    cli::{CliOptions, Msaa, RenderMode, RenderSize, ViewAngle},
    model::ModelBounds,
};

/// Extra space around the model's bounding sphere when framing it.
const FRAME_MARGIN: f32 = 1.;

/// Vertical field of view (radians) when not zoomed.
const FOV: f32 = FRAC_PI_4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        }
    }
}

impl Transform {
    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
        }
    }

    pub fn from_rotation(rotation: Quat) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation,
        }
    }

    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_translation(Vec3::new(x, y, z))
    }

    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    pub fn looking_at(mut self, target: Vec3, up: Vec3) -> Self {
        let forward = (target - self.translation).normalize_or_zero();
        if forward.length_squared() > 0.0 {
            let right = forward.cross(up).normalize_or_zero();
            let corrected_up = right.cross(forward);
            let rot_mat = glam::Mat3::from_cols(right, corrected_up, -forward);
            self.rotation = Quat::from_mat3(&rot_mat);
        }
        self
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.translation)
    }

    pub fn view_matrix(&self) -> Mat4 {
        self.to_mat4().inverse()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalingMode {
    Fixed { width: f32, height: f32 },
    AutoMin { min_width: f32, min_height: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerspectiveProjection {
    pub fov: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for PerspectiveProjection {
    fn default() -> Self {
        Self {
            fov: FOV,
            near: 0.1,
            far: 1000.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthographicProjection {
    pub scale: f32,
    pub near: f32,
    pub far: f32,
    pub scaling_mode: ScalingMode,
}

impl Default for OrthographicProjection {
    fn default() -> Self {
        Self {
            scale: 1.0,
            near: 0.0,
            far: 1000.0,
            scaling_mode: ScalingMode::AutoMin {
                min_width: 2.0,
                min_height: 2.0,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    Perspective(PerspectiveProjection),
    Orthographic(OrthographicProjection),
}

impl Projection {
    /// Returns the Vulkan clip-space projection matrix (depth `[0, 1]`, Y-down).
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        let proj = match *self {
            Self::Perspective(p) => {
                glam::camera::rh::proj::directx::perspective(
                    p.fov,
                    aspect.max(1e-4),
                    p.near.max(1e-5),
                    p.far,
                )
            }
            Self::Orthographic(o) => {
                let (w, h) = match o.scaling_mode {
                    ScalingMode::Fixed { width, height } => (width, height),
                    ScalingMode::AutoMin {
                        min_width,
                        min_height,
                    } => {
                        if aspect >= min_width / min_height.max(1e-6) {
                            (min_height * aspect, min_height)
                        } else {
                            (min_width, min_width / aspect.max(1e-6))
                        }
                    }
                };
                let hw = 0.5 * w * o.scale;
                let hh = 0.5 * h * o.scale;
                glam::camera::rh::proj::directx::orthographic(-hw, hw, -hh, hh, o.near, o.far)
            }
        };
        proj
    }
}

/// Returns the offscreen render target [`Format`] for `mode`.
pub fn target_format(mode: RenderMode) -> Format {
    if matches!(mode, RenderMode::Normals | RenderMode::ViewNormals | RenderMode::WorldY | RenderMode::Depth) {
        Format::R16G16B16A16_SFLOAT
    } else {
        Format::R8G8B8A8_SRGB
    }
}

/// Returns the background clear color for `mode` (linear RGBA).
pub fn clear_color_for_mode(mode: RenderMode) -> [f32; 4] {
    if matches!(mode, RenderMode::WorldY | RenderMode::Depth) {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        // sRGB (0.15, 0.15, 0.18) in linear ~ 0.0194, 0.0194, 0.0273
        [0.019_38, 0.019_38, 0.027_32, 0.0]
    }
}

/// Returns the effective MSAA sample count for `mode` given `--msaa`.
pub fn effective_msaa(mode: RenderMode, override_msaa: Option<Msaa>) -> Msaa {
    if let Some(msaa) = override_msaa {
        return msaa;
    }
    if uses_single_sample_default(mode) {
        Msaa::Off
    } else {
        Msaa::Sample4
    }
}

pub fn uses_single_sample_default(mode: RenderMode) -> bool {
    matches!(
        mode,
        RenderMode::Normals
            | RenderMode::ViewNormals
            | RenderMode::WorldY
            | RenderMode::Depth
            | RenderMode::Albedo
            | RenderMode::Winding
    )
}

/// How much the view is magnified: at 1 the model just fits the window, at 2
/// it appears twice as large, and so on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Zoom(pub f32);

impl Zoom {
    pub const MIN: f32 = 0.1;
    pub const MAX: f32 = 20.0;

    pub fn zoom_by(&mut self, factor: f32) {
        self.0 = (self.0 * factor).clamp(Self::MIN, Self::MAX);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

impl Default for Zoom {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Returns the configured vertical field of view in radians, defaulting to [`FOV`].
pub fn base_fov(options: Option<&CliOptions>) -> f32 {
    base_fov_from_deg(options.and_then(|options| options.fov))
}

/// Returns the vertical field of view in radians for an optional degree value, defaulting to [`FOV`].
pub fn base_fov_from_deg(fov_deg: Option<f32>) -> f32 {
    fov_deg.map(f32::to_radians).unwrap_or(FOV)
}

pub fn initial_camera(options: Option<&CliOptions>) -> (Transform, Projection, Zoom) {
    let ortho = options.is_some_and(|o| o.ortho);
    let init_fov = base_fov(options);
    let projection = if ortho {
        Projection::Orthographic(OrthographicProjection::default())
    } else {
        Projection::Perspective(PerspectiveProjection {
            fov: init_fov,
            ..Default::default()
        })
    };
    let rotation = options
        .map_or_else(ViewAngle::default, |o| o.view)
        .camera_rotation();
    let transform =
        Transform::from_translation(rotation * Vec3::new(0.0, 0.0, 5.0)).with_rotation(rotation);
    let mut zoom = Zoom::default();
    if let Some(z) = options.and_then(|o| o.zoom) {
        zoom.0 = z.clamp(Zoom::MIN, Zoom::MAX);
    }
    (transform, projection, zoom)
}

pub fn frame_model(
    bounds: &ModelBounds,
    transform: &mut Transform,
    projection: &mut Projection,
    zoom: &mut Zoom,
    options: Option<&CliOptions>,
) {
    let size = options.map_or_else(RenderSize::default, |o| o.size);
    let scale = options.and_then(|o| o.scale);
    let target = options.and_then(|o| o.target);
    let initial_zoom = options.and_then(|o| o.zoom);
    let rotation = transform.rotation;
    frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
    if let Some(target_pos) = target {
        transform.translation += target_pos - bounds.center;
    }
    if let Some(z) = initial_zoom {
        zoom.0 = z.clamp(Zoom::MIN, Zoom::MAX);
    }
    apply_zoom(*zoom, projection, options);
}

pub fn apply_target_and_zoom(
    bounds: &ModelBounds,
    transform: &mut Transform,
    projection: &mut Projection,
    target: Option<Vec3>,
    zoom: Option<f32>,
    base_fov_rad: f32,
) {
    if let Some(target_pos) = target {
        transform.translation += target_pos - bounds.center;
    }
    if let Some(z) = zoom {
        let z = z.clamp(Zoom::MIN, Zoom::MAX);
        match projection {
            Projection::Perspective(perspective) => {
                perspective.fov = zoomed_fov(base_fov_rad, z);
            }
            Projection::Orthographic(orthographic) => {
                orthographic.scale = 1.0 / z;
            }
        }
    }
}

pub fn reset_projection_zoom(projection: &mut Projection, base_fov_rad: f32) {
    match projection {
        Projection::Perspective(perspective) => perspective.fov = base_fov_rad,
        Projection::Orthographic(orthographic) => orthographic.scale = 1.0,
    }
}

pub fn frame_camera_for_rotation(
    bounds: &ModelBounds,
    transform: &mut Transform,
    projection: &mut Projection,
    rotation: Quat,
    size: RenderSize,
    scale: Option<f32>,
) {
    let aspect = size.width as f32 / size.height as f32;
    let fit_dist = fit_distance(bounds.radius, FOV, aspect);
    let is_ortho = matches!(*projection, Projection::Orthographic(_));
    let distance = match (scale, is_ortho) {
        (Some(_), true) | (None, _) => fit_dist,
        (Some(scale), false) => fit_distance(0.5 / scale, FOV, aspect),
    };
    *transform =
        Transform::from_translation(bounds.center + rotation * Vec3::new(0.0, 0.0, distance))
            .with_rotation(rotation);
    if let Projection::Orthographic(orthographic) = projection {
        let diameter = scale.map_or(2.0 * bounds.radius * FRAME_MARGIN, |scale| 1.0 / scale);
        orthographic.scaling_mode = ScalingMode::AutoMin {
            min_width: diameter,
            min_height: diameter,
        };
        orthographic.far = (distance + bounds.radius * 2.0).max(1000.0);
    }
}

pub fn frame_camera_tight_fit(
    bounds: &ModelBounds,
    points: &[Vec3],
    transform: &mut Transform,
    projection: &mut Projection,
    rotation: Quat,
    size: RenderSize,
    scale: Option<f32>,
) -> bool {
    if scale.is_some() || points.is_empty() || size.width == 0 || size.height == 0 {
        frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
        return false;
    }
    if let Projection::Perspective(perspective) = &*projection
        && !(perspective.fov > 0. && perspective.fov < std::f32::consts::PI)
    {
        frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
        return false;
    }

    let inv_rot = rotation.inverse();
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &point in points {
        if !(point.x.is_finite() && point.y.is_finite() && point.z.is_finite()) {
            continue;
        }
        let v = inv_rot * point;
        min = min.min(v);
        max = max.max(v);
    }
    let finite = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
    if !finite(min) || !finite(max) {
        frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
        return false;
    }
    let fit = max - min;
    let diagonal = fit.length();
    if !(diagonal > 1e-6) {
        frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
        return false;
    }

    let inset_w = size.width.saturating_sub(2).max(1) as f32;
    let inset_h = size.height.saturating_sub(2).max(1) as f32;
    let aspect = size.width as f32 / size.height as f32;
    let center = 0.5 * (min + max);

    match projection {
        Projection::Orthographic(orthographic) => {
            let ppu_x = if fit.x > 1e-6 { inset_w / fit.x } else { f32::INFINITY };
            let ppu_y = if fit.y > 1e-6 { inset_h / fit.y } else { f32::INFINITY };
            let ppu = ppu_x.min(ppu_y);
            if !ppu.is_finite() || ppu <= 0. {
                frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
                return false;
            }
            let distance = fit_distance(bounds.radius, FOV, aspect);
            let target_vz = (inv_rot * bounds.center).z;
            let target = Vec3::new(center.x, center.y, target_vz);
            *transform = Transform::from_translation(
                rotation * target + rotation * Vec3::new(0., 0., distance),
            )
            .with_rotation(rotation);
            orthographic.scaling_mode = ScalingMode::Fixed {
                width: size.width as f32 / ppu,
                height: size.height as f32 / ppu,
            };
            orthographic.far = (distance + bounds.radius * 2.).max(1000.);
        }
        Projection::Perspective(perspective) => {
            let tan_v = (perspective.fov / 2.).tan();
            let tan_h = tan_v * aspect;
            let limit_x = inset_w / size.width as f32;
            let limit_y = inset_h / size.height as f32;
            let mut target = center;
            let mut fit_result = None;
            for _ in 0..8 {
                let Some(result) =
                    perspective_tight_fit(points, inv_rot, target, tan_h, tan_v, limit_x, limit_y)
                else {
                    frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
                    return false;
                };
                fit_result = Some(result);
                let (distance, _, ndc_min, ndc_max) = result;
                let offset = 0.5 * (ndc_min + ndc_max);
                let shift = Vec2::new(offset.x * distance * tan_h, offset.y * distance * tan_v);
                if shift.length() <= diagonal * 1e-4 {
                    break;
                }
                target.x += shift.x;
                target.y += shift.y;
            }
            if fit_result.is_none() {
                frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
                return false;
            }
            let Some(result) =
                perspective_tight_fit(points, inv_rot, target, tan_h, tan_v, limit_x, limit_y)
            else {
                frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
                return false;
            };
            let (mut distance, max_rz, _, _) = result;
            if distance - max_rz <= diagonal * 0.01 {
                distance = max_rz + diagonal * 0.01;
            }
            *transform = Transform::from_translation(
                rotation * target + rotation * Vec3::new(0., 0., distance),
            )
            .with_rotation(rotation);
            let min_depth = distance - max_rz;
            if perspective.near >= min_depth {
                perspective.near = (min_depth * 0.25).max(diagonal * 1e-9);
            }
        }
    }
    true
}

fn perspective_tight_fit(
    points: &[Vec3],
    inv_rot: Quat,
    target: Vec3,
    tan_h: f32,
    tan_v: f32,
    limit_x: f32,
    limit_y: f32,
) -> Option<(f32, f32, Vec2, Vec2)> {
    let mut distance = f32::NEG_INFINITY;
    let mut max_rz = f32::NEG_INFINITY;
    for &point in points {
        if !(point.x.is_finite() && point.y.is_finite() && point.z.is_finite()) {
            continue;
        }
        let r = inv_rot * point - target;
        max_rz = max_rz.max(r.z);
        let needed = r.z + (r.x.abs() / (limit_x * tan_h)).max(r.y.abs() / (limit_y * tan_v));
        distance = distance.max(needed);
    }
    if !distance.is_finite() || !max_rz.is_finite() {
        return None;
    }
    let mut ndc_min = Vec2::splat(f32::INFINITY);
    let mut ndc_max = Vec2::splat(f32::NEG_INFINITY);
    for &point in points {
        if !(point.x.is_finite() && point.y.is_finite() && point.z.is_finite()) {
            continue;
        }
        let r = inv_rot * point - target;
        let depth = distance - r.z;
        if depth <= 0. {
            return None;
        }
        let ndc = Vec2::new(r.x / (depth * tan_h), r.y / (depth * tan_v));
        ndc_min = ndc_min.min(ndc);
        ndc_max = ndc_max.max(ndc);
    }
    if !(ndc_min.x.is_finite() && ndc_min.y.is_finite())
        || !(ndc_max.x.is_finite() && ndc_max.y.is_finite())
    {
        return None;
    }
    Some((distance, max_rz, ndc_min, ndc_max))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthoFit {
    pub width: u32,
    pub height: u32,
    pub base_resolution: u32,
    pub center_offset_px: [f32; 2],
    pub exact_world_width: f32,
    pub exact_world_height: f32,
    pub center_vx: f32,
    pub center_vy: f32,
}

pub fn compute_ortho_fit(
    points: &[Vec3],
    rotation: Quat,
    base_resolution: u32,
    scale: Option<f32>,
) -> OrthoFit {
    let inv_rot = rotation.inverse();
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &p in points {
        let v = inv_rot * p;
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    if !min_x.is_finite() {
        min_x = -0.5;
        max_x = 0.5;
        min_y = -0.5;
        max_y = 0.5;
    }

    let (fit_min_x, fit_max_x, fit_min_y, fit_max_y, ppu) = if let Some(s) = scale {
        let nom_half = 0.5 / s;
        (
            (-nom_half).min(min_x),
            nom_half.max(max_x),
            (-nom_half).min(min_y),
            nom_half.max(max_y),
            (base_resolution as f32) * s,
        )
    } else {
        let fit_w = (max_x - min_x).max(1e-3);
        let fit_h = (max_y - min_y).max(1e-3);
        (
            min_x,
            max_x,
            min_y,
            max_y,
            (base_resolution as f32) / fit_w.min(fit_h),
        )
    };

    let width = ((fit_max_x - fit_min_x) * ppu).ceil().max(1.0) as u32;
    let height = ((fit_max_y - fit_min_y) * ppu).ceil().max(1.0) as u32;
    let exact_world_width = (width as f32) / ppu;
    let exact_world_height = (height as f32) / ppu;
    let center_vx = 0.5 * (fit_min_x + fit_max_x);
    let center_vy = 0.5 * (fit_min_y + fit_max_y);

    OrthoFit {
        width,
        height,
        base_resolution,
        center_offset_px: [center_vx * ppu, -center_vy * ppu],
        exact_world_width,
        exact_world_height,
        center_vx,
        center_vy,
    }
}

pub fn frame_camera_for_ortho_fit(
    bounds: &ModelBounds,
    transform: &mut Transform,
    projection: &mut Projection,
    rotation: Quat,
    fit: &OrthoFit,
) {
    let aspect = fit.width as f32 / fit.height as f32;
    let distance = fit_distance(bounds.radius, FOV, aspect);
    let center_vz = (rotation.inverse() * bounds.center).z;
    let target = rotation * Vec3::new(fit.center_vx, fit.center_vy, center_vz);
    *transform = Transform::from_translation(target + rotation * Vec3::new(0.0, 0.0, distance))
        .with_rotation(rotation);
    if let Projection::Orthographic(orthographic) = projection {
        orthographic.scaling_mode = ScalingMode::Fixed {
            width: fit.exact_world_width,
            height: fit.exact_world_height,
        };
        orthographic.far = (distance + bounds.radius * 2.0).max(1000.0);
    }
}

pub fn apply_zoom(zoom: Zoom, projection: &mut Projection, options: Option<&CliOptions>) {
    let fov = base_fov(options);
    match projection {
        Projection::Perspective(perspective) => {
            perspective.fov = zoomed_fov(fov, zoom.0);
        }
        Projection::Orthographic(orthographic) => {
            orthographic.scale = 1.0 / zoom.0;
        }
    }
}

pub fn fit_distance(radius: f32, fov: f32, aspect: f32) -> f32 {
    let horizontal_fov = 2.0 * ((fov / 2.0).tan() * aspect).atan();
    let limiting_fov = fov.min(horizontal_fov);
    radius / (limiting_fov / 2.0).sin() * FRAME_MARGIN
}

pub fn zoomed_fov(fov: f32, magnification: f32) -> f32 {
    2.0 * ((fov / 2.0).tan() / magnification).atan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_fits_view() {
        let distance = fit_distance(1.0, std::f32::consts::FRAC_PI_2, 16.0 / 9.0);
        assert!((distance - 2f32.sqrt() * FRAME_MARGIN).abs() < 1e-5);
    }

    #[test]
    fn scales_with_radius() {
        let a = fit_distance(1.0, FOV, 16.0 / 9.0);
        let b = fit_distance(4.0, FOV, 16.0 / 9.0);
        assert!((b - 4.0 * a).abs() < 1e-5);
    }

    #[test]
    fn portrait_aspect_fits_the_horizontal_view() {
        let landscape = fit_distance(1.0, FOV, 16.0 / 9.0);
        let portrait = fit_distance(1.0, FOV, 9.0 / 16.0);
        assert!(portrait > landscape);
    }

    #[test]
    fn zoom_multiplies_and_resets() {
        let mut zoom = Zoom::default();
        zoom.zoom_by(2.0);
        zoom.zoom_by(0.5);
        assert!((zoom.0 - 1.0).abs() < 1e-6);
        zoom.zoom_by(3.0);
        zoom.reset();
        assert_eq!(zoom.0, 1.0);
    }

    #[test]
    fn zoom_is_limited() {
        let mut zoom = Zoom::default();
        zoom.zoom_by(1000.0);
        assert_eq!(zoom.0, Zoom::MAX);
        zoom.zoom_by(0.0001);
        assert_eq!(zoom.0, Zoom::MIN);
    }

    #[test]
    fn unzoomed_fov_is_unchanged() {
        assert!((zoomed_fov(FOV, 1.0) - FOV).abs() < 1e-6);
    }

    #[test]
    fn zoomed_fov_magnifies_the_view() {
        let half = zoomed_fov(FOV, 2.0);
        assert!(((FOV / 2.0).tan() / (half / 2.0).tan() - 2.0).abs() < 1e-5);
    }

    #[test]
    fn zoomed_fov_stays_valid_at_the_limits() {
        for zoom in [Zoom::MIN, Zoom::MAX] {
            let fov = zoomed_fov(FOV, zoom);
            assert!(fov > 0.0 && fov < std::f32::consts::PI);
        }
    }

    #[test]
    fn ortho_frames_model_and_zooms_by_inverse_scale() {
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 2.0,
        };
        let mut transform = Transform::default();
        let mut projection = Projection::Orthographic(OrthographicProjection::default());
        let mut zoom = Zoom::default();
        frame_model(&bounds, &mut transform, &mut projection, &mut zoom, None);

        let Projection::Orthographic(ortho) = projection else {
            panic!("expected orthographic projection");
        };
        assert_eq!(
            ortho.scaling_mode,
            ScalingMode::AutoMin {
                min_width: 4.0 * FRAME_MARGIN,
                min_height: 4.0 * FRAME_MARGIN,
            }
        );
        assert!((ortho.scale - 1.0).abs() < 1e-6);

        zoom.zoom_by(2.0);
        apply_zoom(zoom, &mut projection, None);
        let Projection::Orthographic(ortho) = projection else {
            panic!("expected orthographic projection");
        };
        assert!((ortho.scale - 0.5).abs() < 1e-6);
    }

    #[test]
    fn scale_disables_autofit_for_ortho_and_perspective() {
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 2.0,
        };
        let scale = 1.0 / 6.0;

        let mut ortho_tf = Transform::default();
        let mut ortho_proj = Projection::Orthographic(OrthographicProjection::default());
        frame_camera_for_rotation(
            &bounds,
            &mut ortho_tf,
            &mut ortho_proj,
            Quat::IDENTITY,
            RenderSize::default(),
            Some(scale),
        );
        let Projection::Orthographic(ortho) = ortho_proj else {
            panic!("expected orthographic projection");
        };
        assert_eq!(
            ortho.scaling_mode,
            ScalingMode::AutoMin {
                min_width: 6.0,
                min_height: 6.0,
            }
        );

        let mut persp_tf = Transform::default();
        let mut persp_proj = Projection::Perspective(PerspectiveProjection::default());
        frame_camera_for_rotation(
            &bounds,
            &mut persp_tf,
            &mut persp_proj,
            Quat::IDENTITY,
            RenderSize::default(),
            Some(scale),
        );
        let expected_dist = fit_distance(3.0, FOV, 512.0 / 384.0);
        assert!((persp_tf.translation.z - expected_dist).abs() < 1e-4);
    }

    #[test]
    fn normals_and_world_y_use_single_sample_msaa_and_restore_on_exit() {
        assert_eq!(effective_msaa(RenderMode::Lit, None), Msaa::Sample4);
        assert_eq!(effective_msaa(RenderMode::Normals, None), Msaa::Off);
        assert_eq!(effective_msaa(RenderMode::WorldY, None), Msaa::Off);
        assert_eq!(effective_msaa(RenderMode::Albedo, None), Msaa::Off);
        assert_eq!(effective_msaa(RenderMode::UvGrid, None), Msaa::Sample4);
        assert_eq!(effective_msaa(RenderMode::Shadow, None), Msaa::Sample4);
    }

    #[test]
    fn explicit_msaa_option_overrides_mode_defaults() {
        assert_eq!(
            effective_msaa(RenderMode::Normals, Some(Msaa::Sample4)),
            Msaa::Sample4
        );
        assert_eq!(
            effective_msaa(RenderMode::Lit, Some(Msaa::Off)),
            Msaa::Off
        );
    }

    fn box_points(min: Vec3, max: Vec3) -> Vec<Vec3> {
        let mut pts = Vec::with_capacity(8);
        for ix in [min.x, max.x] {
            for iy in [min.y, max.y] {
                for iz in [min.z, max.z] {
                    pts.push(Vec3::new(ix, iy, iz));
                }
            }
        }
        pts
    }

    #[test]
    fn perspective_tight_fit_fills_frame_on_limiting_axis_and_centres() {
        let points = box_points(Vec3::new(-4.0, -0.5, -0.5), Vec3::new(4.0, 0.5, 0.5));
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 4.1,
        };
        let mut tf = Transform::default();
        let mut proj = Projection::Perspective(PerspectiveProjection::default());
        let size = RenderSize {
            width: 320,
            height: 240,
        };
        assert!(frame_camera_tight_fit(
            &bounds,
            &points,
            &mut tf,
            &mut proj,
            Quat::IDENTITY,
            size,
            None
        ));
        let Projection::Perspective(persp) = proj else {
            panic!();
        };
        let tan_v = (persp.fov / 2.0).tan();
        let tan_h = tan_v * (size.width as f32 / size.height as f32);
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        for p in &points {
            let rel = *p - tf.translation;
            let depth = -rel.z;
            let ndc_x = rel.x / (depth * tan_h);
            min_x = min_x.min(ndc_x);
            max_x = max_x.max(ndc_x);
        }
        assert!((min_x + max_x).abs() < 1e-3);
        assert!(max_x > 0.98 && max_x < 1.0);
    }

    #[test]
    fn ortho_tight_fit_fills_frame_on_limiting_axis_and_centres() {
        let points = box_points(Vec3::new(-0.5, -4.0, -0.5), Vec3::new(0.5, 4.0, 0.5));
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 4.1,
        };
        let mut tf = Transform::default();
        let mut proj = Projection::Orthographic(OrthographicProjection::default());
        let size = RenderSize {
            width: 320,
            height: 240,
        };
        assert!(frame_camera_tight_fit(
            &bounds,
            &points,
            &mut tf,
            &mut proj,
            Quat::IDENTITY,
            size,
            None
        ));
        let Projection::Orthographic(ortho) = proj else {
            panic!();
        };
        let ScalingMode::Fixed { width, height } = ortho.scaling_mode else {
            panic!();
        };
        assert!((width / height - 320.0 / 240.0).abs() < 1e-5);
        assert!(height > 8.0 && height < 8.1);
    }

    #[test]
    fn tight_fit_falls_back_when_scale_disables_autofit() {
        let points = box_points(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 1.75,
        };
        let mut tf = Transform::default();
        let mut proj = Projection::Orthographic(OrthographicProjection::default());
        assert!(!frame_camera_tight_fit(
            &bounds,
            &points,
            &mut tf,
            &mut proj,
            Quat::IDENTITY,
            RenderSize::default(),
            Some(0.25)
        ));
    }

    #[test]
    fn ortho_fit_expands_only_around_nominal_scale_box_and_tracks_offset() {
        let points = box_points(Vec3::new(-1.0, 0.0, -1.0), Vec3::new(5.0, 2.0, 1.0));
        let fit = compute_ortho_fit(&points, Quat::IDENTITY, 128, Some(1.0 / 6.0));
        // Nominal half-box is [-3, 3]; X extends to 5 so fit X is [-3, 5] (width 8).
        // Y is within [-3, 3] so fit Y is [-3, 3] (height 6).
        // Center is (1, 0), ppu = 128 / 6.
        assert_eq!(fit.base_resolution, 128);
        assert!((fit.exact_world_width - 8.0).abs() < 0.1);
        assert!((fit.exact_world_height - 6.0).abs() < 0.1);
        assert!((fit.center_vx - 1.0).abs() < 1e-5);
        assert!(fit.center_vy.abs() < 1e-5);
    }
}
