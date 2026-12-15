//! The viewing camera, moved back to fit the model once it is measured, and
//! its zoom.

use std::f32::consts::FRAC_PI_4;

use bevy::{
    camera::{RenderTarget, ScalingMode},
    image::Image,
    prelude::*,
    render::render_resource::TextureFormat,
};

use crate::{
    cli::{CliOptions, RenderMode, RenderSize, ViewAngle},
    model::ModelBounds,
};

/// Extra space around the model's bounding sphere when framing it.
const FRAME_MARGIN: f32 = 1.;

/// Vertical field of view (radians) when not zoomed.
const FOV: f32 = FRAC_PI_4;

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.15, 0.15, 0.18)))
            .init_resource::<Zoom>()
            .init_resource::<RenderMode>()
            .add_systems(Startup, spawn_camera)
            .add_systems(
                Update,
                (
                    frame_model.run_if(resource_added::<ModelBounds>),
                    apply_zoom.run_if(resource_changed::<Zoom>),
                    sync_camera_msaa.in_set(CameraSyncSet),
                ),
            );
    }
}

/// System set for camera-mode synchronization (e.g. per-mode MSAA).
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct CameraSyncSet;

/// Offscreen images used by the multi-pass capture path, keyed by target format.
#[derive(Resource, Default)]
pub struct CaptureTargets {
    pub rgba8: Option<Handle<Image>>,
    pub rgba16f: Option<Handle<Image>>,
}

impl CaptureTargets {
    /// Returns the offscreen render target handle matching `mode`.
    pub fn for_mode(&self, mode: RenderMode) -> Option<Handle<Image>> {
        match target_format(mode) {
            TextureFormat::Rgba16Float => self.rgba16f.clone(),
            _ => self.rgba8.clone(),
        }
    }

    /// Returns an offscreen render target for `mode` with exact `(width, height)`
    /// dimensions, recreating the backing image if the size changed.
    pub fn ensure_target(
        &mut self,
        images: &mut Assets<Image>,
        mode: RenderMode,
        width: u32,
        height: u32,
    ) -> Handle<Image> {
        let fmt = target_format(mode);
        let slot = match fmt {
            TextureFormat::Rgba16Float => &mut self.rgba16f,
            _ => &mut self.rgba8,
        };
        if let Some(handle) = slot.as_ref()
            && let Some(img) = images.get(handle)
            && img.width() == width
            && img.height() == height
        {
            return handle.clone();
        }
        let handle = images.add(Image::new_target_texture(width, height, fmt, None));
        *slot = Some(handle.clone());
        handle
    }
}

/// Returns the offscreen render target [`TextureFormat`] for `mode`.
pub fn target_format(mode: RenderMode) -> TextureFormat {
    if matches!(mode, RenderMode::Normals | RenderMode::WorldY) {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8UnormSrgb
    }
}

/// Returns the background clear color for `mode`.
pub fn clear_color_for_mode(mode: RenderMode) -> Color {
    if mode == RenderMode::WorldY {
        Color::srgba(0.0, 0.0, 0.0, 0.0)
    } else {
        Color::srgba(0.15, 0.15, 0.18, 0.0)
    }
}

/// Stores a camera's original [`Msaa`] while a 1-sample data mode (`Normals` or
/// `WorldY`) is active so multisampling can be restored when leaving it.
#[derive(Component)]
struct OriginalMsaa(Msaa);

/// How much the view is magnified: at 1 the model just fits the window, at 2
/// it appears twice as large, and so on.
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct Zoom(f32);

impl Zoom {
    const MIN: f32 = 0.1;
    const MAX: f32 = 20.0;

    /// Multiplies the magnification by `factor`, within the allowed range.
    pub fn zoom_by(&mut self, factor: f32) {
        self.0 = (self.0 * factor).clamp(Self::MIN, Self::MAX);
    }

    /// Returns to the view in which the model just fits the window.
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
    options
        .and_then(|options| options.fov)
        .map(f32::to_radians)
        .unwrap_or(FOV)
}

fn spawn_camera(
    mut commands: Commands,
    mut images: Option<ResMut<Assets<Image>>>,
    options: Option<Res<CliOptions>>,
) {
    let ortho = options.as_ref().is_some_and(|options| options.ortho);
    let init_fov = base_fov(options.as_deref());
    let projection = if ortho {
        Projection::Orthographic(OrthographicProjection::default_3d())
    } else {
        Projection::Perspective(PerspectiveProjection {
            fov: init_fov,
            ..default()
        })
    };
    let rotation = options
        .as_ref()
        .map_or_else(ViewAngle::default, |options| options.view)
        .camera_rotation();
    let transform =
        Transform::from_translation(rotation * Vec3::new(0.0, 0.0, 5.0)).with_rotation(rotation);

    if let Some(options) = options.as_ref().filter(|options| !options.passes.is_empty()) {
        let Some(images) = images.as_mut() else {
            error!("offscreen rendering requires Bevy's image assets");
            return;
        };
        let init_w = options.resolution.unwrap_or(options.size.width);
        let init_h = options.resolution.unwrap_or(options.size.height);
        let needs_rgba8 = options
            .passes
            .iter()
            .any(|pass| target_format(pass.mode) == TextureFormat::Rgba8UnormSrgb);
        let needs_rgba16f = options
            .passes
            .iter()
            .any(|pass| target_format(pass.mode) == TextureFormat::Rgba16Float);
        let targets = CaptureTargets {
            rgba8: needs_rgba8.then(|| {
                images.add(Image::new_target_texture(
                    init_w,
                    init_h,
                    TextureFormat::Rgba8UnormSrgb,
                    None,
                ))
            }),
            rgba16f: needs_rgba16f.then(|| {
                images.add(Image::new_target_texture(
                    init_w,
                    init_h,
                    TextureFormat::Rgba16Float,
                    None,
                ))
            }),
        };
        let first_pass = &options.passes[0];
        let clear_color = clear_color_for_mode(first_pass.mode);
        let msaa = options.msaa.unwrap_or_else(|| {
            if uses_single_sample_default(first_pass.mode) {
                Msaa::Off
            } else {
                Msaa::default()
            }
        });
        let target = targets
            .for_mode(first_pass.mode)
            .expect("allocated target for first pass");
        commands.insert_resource(targets);
        commands.spawn((
            Camera3d::default(),
            msaa,
            Camera {
                clear_color: ClearColorConfig::Custom(clear_color),
                ..default()
            },
            RenderTarget::Image(target.into()),
            projection,
            transform,
        ));
    } else {
        let msaa = options
            .as_ref()
            .and_then(|options| options.msaa)
            .unwrap_or_default();
        commands.spawn((Camera3d::default(), msaa, projection, transform));
    }
}

fn uses_single_sample_default(mode: RenderMode) -> bool {
    matches!(
        mode,
        RenderMode::Albedo | RenderMode::Normals | RenderMode::WorldY
    )
}

/// Applies the configured `--msaa` sample count if set, or disables MSAA
/// (1-sample) for data modes (`Albedo`, `Normals`, `WorldY`) so edge pixels are
/// not blended across surfaces or with the background, restoring the original
/// [`Msaa`] setting when switching back to other modes.
fn sync_camera_msaa(
    mut commands: Commands,
    mode: Res<RenderMode>,
    options: Option<Res<CliOptions>>,
    mut active: Query<(Entity, Option<&mut Msaa>), (With<Camera3d>, Without<OriginalMsaa>)>,
    mut saved: Query<(Entity, &mut Msaa, &OriginalMsaa), With<Camera3d>>,
) {
    if let Some(configured) = options.as_deref().and_then(|o| o.msaa) {
        for (entity, msaa) in &mut active {
            if let Some(mut msaa) = msaa {
                *msaa = configured;
            } else {
                commands.entity(entity).insert(configured);
            }
        }
        for (entity, mut msaa, _) in &mut saved {
            *msaa = configured;
            commands.entity(entity).remove::<OriginalMsaa>();
        }
        return;
    }

    if uses_single_sample_default(*mode) {
        for (entity, msaa) in &mut active {
            if let Some(mut msaa) = msaa {
                let orig = *msaa;
                *msaa = Msaa::Off;
                commands.entity(entity).insert(OriginalMsaa(orig));
            } else {
                commands
                    .entity(entity)
                    .insert((OriginalMsaa(Msaa::default()), Msaa::Off));
            }
        }
    } else {
        for (entity, mut msaa, original) in &mut saved {
            *msaa = original.0;
            commands.entity(entity).remove::<OriginalMsaa>();
        }
    }
}

/// Moves the camera along +Z from the model's centre (or `--target`) until the
/// model fits the unzoomed view, or uses `--scale` directly when specified, and
/// applies `--zoom` if provided.
pub fn frame_model(
    bounds: Res<ModelBounds>,
    mut camera: Single<(&mut Transform, &mut Projection), With<Camera3d>>,
    mut zoom: ResMut<Zoom>,
    options: Option<Res<CliOptions>>,
) {
    let size = options
        .as_deref()
        .map_or_else(RenderSize::default, |options| options.size);
    let scale = options.as_deref().and_then(|options| options.scale);
    let target = options.as_deref().and_then(|options| options.target);
    let initial_zoom = options.as_deref().and_then(|options| options.zoom);
    let (transform, projection) = &mut *camera;
    let rotation = transform.rotation;
    frame_camera_for_rotation(&bounds, transform, projection, rotation, size, scale);
    if let Some(target_pos) = target {
        transform.translation += target_pos - bounds.center;
    }
    if let Some(z) = initial_zoom {
        zoom.0 = z.clamp(Zoom::MIN, Zoom::MAX);
    }
}

/// Applies an optional `--target` offset (relative to `bounds.center`) and
/// `--zoom` magnification to a framed camera.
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
            _ => {}
        }
    }
}

/// Resets projection zoom back to `1.0` before a fresh headless pass fit.
pub fn reset_projection_zoom(projection: &mut Projection, base_fov_rad: f32) {
    match projection {
        Projection::Perspective(perspective) => perspective.fov = base_fov_rad,
        Projection::Orthographic(orthographic) => orthographic.scale = 1.0,
        _ => {}
    }
}

/// Positions and scales a camera looking at `bounds` from `rotation`.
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
        // In orthographic projection, distance doesn't affect apparent size;
        // keep the camera outside the model's bounding sphere so it isn't clipped.
        (Some(_), true) | (None, _) => fit_dist,
        // In perspective projection with an explicit scale, frame a unit
        // diameter (1 / scale) rather than autofitting to `bounds.radius`.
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

/// Positions and scales a headless camera so the model's projected vertices
/// tightly fill a render of `size` (leaving a 1px inset per side, which the
/// post-render trim removes). Unlike [`frame_camera_for_rotation`], the fit
/// uses the view-space bounding box of the actual points rather than a
/// bounding sphere, so elongated or flat models fill the frame.
///
/// Returns `true` when the tight fit was applied. Falls back to
/// [`frame_camera_for_rotation`] (returning `false`) when an explicit
/// `--scale` disables auto-fit, when there are no usable points, or when the
/// projection is neither perspective nor orthographic.
pub fn frame_camera_tight_fit(
    bounds: &ModelBounds,
    points: &[Vec3],
    transform: &mut Transform,
    projection: &mut Projection,
    rotation: Quat,
    size: RenderSize,
    scale: Option<f32>,
) -> bool {
    if scale.is_some()
        || points.is_empty()
        || size.width == 0
        || size.height == 0
        || !(matches!(*projection, Projection::Perspective(_) | Projection::Orthographic(_)))
    {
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

    // Reserve a 1px inset on each side so no vertex is clipped exactly on
    // the image edge; trimming removes the resulting hairline border.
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
            *transform =
                Transform::from_translation(rotation * target + rotation * Vec3::new(0., 0., distance)).with_rotation(rotation);
            orthographic.scaling_mode = ScalingMode::Fixed {
                width: size.width as f32 / ppu,
                height: size.height as f32 / ppu,
            };
            orthographic.far = (distance + bounds.radius * 2.).max(1000.);
        },
        Projection::Perspective(perspective) => {
            let tan_v = (perspective.fov / 2.).tan();
            let tan_h = tan_v * aspect;
            let limit_x = inset_w / size.width as f32;
            let limit_y = inset_h / size.height as f32;
            let mut target = center;
            let mut fit_result = None;
            // Recentring on the projected bounding box converges quickly;
            // points at different depths project asymmetrically around the
            // view-space centre.
            for _ in 0..8 {
                let Some(result) = perspective_tight_fit(points, inv_rot, target, tan_h, tan_v, limit_x, limit_y) else {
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
            // Recompute against the final (recentred) target.
            let Some(result) = perspective_tight_fit(points, inv_rot, target, tan_h, tan_v, limit_x, limit_y) else {
                frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
                return false;
            };
            let (mut distance, max_rz, _, _) = result;
            if distance - max_rz <= diagonal * 0.01 {
                distance = max_rz + diagonal * 0.01;
            }
            *transform =
                Transform::from_translation(rotation * target + rotation * Vec3::new(0., 0., distance)).with_rotation(rotation);
            // Keep the nearest tight geometry in front of the near plane.
            let min_depth = distance - max_rz;
            if perspective.near >= min_depth {
                perspective.near = (min_depth * 0.25).max(diagonal * 1e-9);
            }
        },
        _ => {
            frame_camera_for_rotation(bounds, transform, projection, rotation, size, scale);
            return false;
        },
    }
    true
}

/// Minimal camera distance, furthest view-space `z`, and projected NDC
/// bounds for `points` seen from `target` looking along `-Z`.
/// `distance` is measured from `target` along `+Z` in view space.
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
    if !(ndc_min.x.is_finite() && ndc_min.y.is_finite()) || !(ndc_max.x.is_finite() && ndc_max.y.is_finite()) {
        return None;
    }
    Some((distance, max_rz, ndc_min, ndc_max))
}

/// Fitted orthographic view parameters for `--resolution`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthoFit {
    pub width: u32,
    pub height: u32,
    pub base_resolution: u32,
    /// Offset of the rendered image center from the world origin `(0, 0, 0)`
    /// in screen-space pixels (`+X` right, `+Y` down).
    pub center_offset_px: [f32; 2],
    pub exact_world_width: f32,
    pub exact_world_height: f32,
    pub center_vx: f32,
    pub center_vy: f32,
}

/// Computes an orthographic view frustum and pixel dimensions from `points`
/// in pivot space so the mesh is unclipped without lowering resolution.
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

/// Positions and scales an orthographic camera to match `fit`.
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

/// Zooms by narrowing the perspective field of view or scaling the
/// orthographic projection, so that zooming in never moves the camera inside
/// the model.
pub fn apply_zoom(
    zoom: Res<Zoom>,
    mut projection: Single<&mut Projection, With<Camera3d>>,
    options: Option<Res<CliOptions>>,
) {
    let fov = base_fov(options.as_deref());
    match &mut **projection {
        Projection::Perspective(perspective) => {
            perspective.fov = zoomed_fov(fov, zoom.0);
        }
        Projection::Orthographic(orthographic) => {
            orthographic.scale = 1.0 / zoom.0;
        }
        _ => {}
    }
}

/// Distance at which a sphere of `radius` fills a perspective view with
/// vertical field of view `fov` (radians), plus [`FRAME_MARGIN`].
fn fit_distance(radius: f32, fov: f32, aspect: f32) -> f32 {
    let horizontal_fov = 2.0 * ((fov / 2.0).tan() * aspect).atan();
    let limiting_fov = fov.min(horizontal_fov);
    radius / (limiting_fov / 2.0).sin() * FRAME_MARGIN
}

/// Field of view (radians) in which everything appears `magnification` times
/// the size it does with a field of view of `fov`.
fn zoomed_fov(fov: f32, magnification: f32) -> f32 {
    // On-screen size is inversely proportional to tan(fov / 2).
    2.0 * ((fov / 2.0).tan() / magnification).atan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_fits_view() {
        // With a 90° FOV, a unit sphere just touches the frustum at sqrt(2).
        let distance = fit_distance(1.0, std::f32::consts::FRAC_PI_2, 16.0 / 9.0);
        assert!((distance - 2f32.sqrt() * FRAME_MARGIN).abs() < 1e-5);
    }

    #[test]
    fn scales_with_radius() {
        let fov = 0.8;
        assert!(
            (fit_distance(10.0, fov, 16.0 / 9.0) - 10.0 * fit_distance(1.0, fov, 16.0 / 9.0)).abs()
                < 1e-4
        );
    }

    #[test]
    fn portrait_aspect_fits_the_horizontal_view() {
        let fov = 0.8;
        let distance = fit_distance(1.0, fov, 0.5);
        let horizontal_fov = 2.0 * ((fov / 2.0).tan() * 0.5).atan();
        assert!((distance - (1.0 / (horizontal_fov / 2.0).sin() * FRAME_MARGIN)).abs() < 1e-5);
    }

    #[test]
    fn zoom_multiplies_and_resets() {
        let mut zoom = Zoom::default();
        zoom.zoom_by(2.0);
        zoom.zoom_by(1.5);
        assert_eq!(zoom, Zoom(3.0));
        zoom.reset();
        assert_eq!(zoom, Zoom(1.0));
    }

    #[test]
    fn zoom_is_limited() {
        let mut zoom = Zoom::default();
        zoom.zoom_by(1e6);
        assert_eq!(zoom, Zoom(Zoom::MAX));
        zoom.zoom_by(1e-9);
        assert_eq!(zoom, Zoom(Zoom::MIN));
    }

    #[test]
    fn unzoomed_fov_is_unchanged() {
        assert!((zoomed_fov(FOV, 1.0) - FOV).abs() < 1e-6);
    }

    #[test]
    fn zoomed_fov_magnifies_the_view() {
        // A 90° view shows a height of 2 per unit of distance; magnified
        // four times it shows a height of 0.5.
        let fov = zoomed_fov(std::f32::consts::FRAC_PI_2, 4.0);
        assert!((2.0 * (fov / 2.0).tan() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn zoomed_fov_stays_valid_at_the_limits() {
        for magnification in [Zoom::MIN, Zoom::MAX] {
            let fov = zoomed_fov(FOV, magnification);
            assert!(fov > 0.0 && fov < std::f32::consts::PI);
        }
    }

    #[test]
    fn ortho_frames_model_and_zooms_by_inverse_scale() {
        use crate::cli::{ModelPath, ViewAngle, ViewControl};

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
        .add_plugins((MinimalPlugins, CameraPlugin));

        app.update();
        app.insert_resource(ModelBounds {
            center: Vec3::ZERO,
            radius: 500.0,
        });
        app.update();

        let mut query = app
            .world_mut()
            .query_filtered::<(&Transform, &Projection), With<Camera3d>>();
        let (transform, projection) = query.single(app.world()).unwrap();
        let Projection::Orthographic(ortho) = projection else {
            panic!("camera is not orthographic");
        };
        let expected_diameter = 2.0 * 500.0 * FRAME_MARGIN;
        assert!(matches!(
            ortho.scaling_mode,
            ScalingMode::AutoMin {
                min_width,
                min_height,
            } if (min_width - expected_diameter).abs() < 1e-4
                && (min_height - expected_diameter).abs() < 1e-4
        ));
        assert!(ortho.far >= transform.translation.z + 500.0);
        assert_eq!(ortho.scale, 1.0);

        app.world_mut().resource_mut::<Zoom>().zoom_by(4.0);
        app.update();
        let (_, projection) = query.single(app.world()).unwrap();
        let Projection::Orthographic(ortho) = projection else {
            panic!("camera is not orthographic");
        };
        assert!((ortho.scale - 0.25).abs() < 1e-6);
    }

    #[test]
    fn scale_disables_autofit_for_ortho_and_perspective() {
        use crate::cli::{ModelPath, ViewAngle, ViewControl};

        let make_options = |ortho: bool, scale: f32| CliOptions {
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
            ortho,
            fov: None,
            scale: Some(scale),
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
        };

        // Orthographic: scaling mode uses 1 / scale regardless of model radius.
        for radius in [1.0, 500.0] {
            let mut app = App::new();
            app.insert_resource(make_options(true, 1.0 / 6.0))
                .add_plugins((MinimalPlugins, CameraPlugin));
            app.update();
            app.insert_resource(ModelBounds {
                center: Vec3::ZERO,
                radius,
            });
            app.update();

            let mut query = app
                .world_mut()
                .query_filtered::<&Projection, With<Camera3d>>();
            let Projection::Orthographic(ortho) = query.single(app.world()).unwrap() else {
                panic!("camera is not orthographic");
            };
            assert!(matches!(
                ortho.scaling_mode,
                ScalingMode::AutoMin {
                    min_width,
                    min_height,
                } if (min_width - 6.0).abs() < 1e-4 && (min_height - 6.0).abs() < 1e-4
            ));
        }

        // Perspective: camera distance depends on scale, not model radius.
        let mut distances = Vec::new();
        for radius in [1.0, 500.0] {
            let mut app = App::new();
            app.insert_resource(make_options(false, 1.0 / 6.0))
                .add_plugins((MinimalPlugins, CameraPlugin));
            app.update();
            app.insert_resource(ModelBounds {
                center: Vec3::ZERO,
                radius,
            });
            app.update();

            let mut query = app
                .world_mut()
                .query_filtered::<&Transform, With<Camera3d>>();
            let transform = query.single(app.world()).unwrap();
            distances.push(transform.translation.z);
        }
        assert!((distances[0] - distances[1]).abs() < 1e-6);
        let default = RenderSize::default();
        let expected_distance =
            fit_distance(3.0, FOV, default.width as f32 / default.height as f32);
        assert!((distances[0] - expected_distance).abs() < 1e-4);
    }

    #[test]
    fn normals_and_world_y_use_single_sample_msaa_and_restore_on_exit() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, CameraPlugin));
        app.update();

        let mut query = app
            .world_mut()
            .query_filtered::<Option<&Msaa>, With<Camera3d>>();
        assert_ne!(
            query.single(app.world()).unwrap().copied(),
            Some(Msaa::Off)
        );

        // Normals mode switches to 1-sample (Msaa::Off).
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Normals;
        app.update();
        let mut query = app.world_mut().query_filtered::<&Msaa, With<Camera3d>>();
        assert_eq!(*query.single(app.world()).unwrap(), Msaa::Off);

        // Switching directly to WorldY keeps Msaa::Off without overwriting OriginalMsaa.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::WorldY;
        app.update();
        let mut query = app.world_mut().query_filtered::<&Msaa, With<Camera3d>>();
        assert_eq!(*query.single(app.world()).unwrap(), Msaa::Off);

        // Switching directly to Albedo keeps Msaa::Off without overwriting OriginalMsaa.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Albedo;
        app.update();
        let mut query = app.world_mut().query_filtered::<&Msaa, With<Camera3d>>();
        assert_eq!(*query.single(app.world()).unwrap(), Msaa::Off);

        // Returning to Lit restores the original Msaa::Sample4.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Lit;
        app.update();
        let mut query = app
            .world_mut()
            .query_filtered::<Option<&Msaa>, With<Camera3d>>();
        assert_ne!(
            query.single(app.world()).unwrap().copied(),
            Some(Msaa::Off)
        );

        // Other modes keep Msaa::Sample4.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::UvGrid;
        app.update();
        let mut query = app
            .world_mut()
            .query_filtered::<Option<&Msaa>, With<Camera3d>>();
        assert_ne!(
            query.single(app.world()).unwrap().copied(),
            Some(Msaa::Off)
        );
    }

    #[test]
    fn explicit_msaa_option_overrides_mode_defaults() {
        use crate::cli::{ModelPath, ViewAngle, ViewControl};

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
            mode: RenderMode::Normals,
            wireframe: false,
            sheet: false,
            ortho: false,
            fov: None,
            scale: None,
            target: None,
            zoom: None,
            msaa: Some(Msaa::Sample8),
            parts: Vec::new(),
            helpers: false,
            list_parts: false,
            list_joints: false,
            poses: Vec::new(),
            ktx2: crate::cli::Ktx2Options::default(),
            passes: Vec::new(),
        })
        .add_plugins((MinimalPlugins, CameraPlugin));
        app.update();

        let mut query = app.world_mut().query_filtered::<&Msaa, With<Camera3d>>();
        assert_eq!(*query.single(app.world()).unwrap(), Msaa::Sample8);

        // Switching modes preserves the explicit --msaa setting.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Albedo;
        app.update();
        let mut query = app.world_mut().query_filtered::<&Msaa, With<Camera3d>>();
        assert_eq!(*query.single(app.world()).unwrap(), Msaa::Sample8);
    }

    fn box_points(min: Vec3, max: Vec3) -> Vec<Vec3> {
        (0..8)
            .map(|i| {
                Vec3::new(
                    if i & 1 == 0 { min.x } else { max.x },
                    if i & 2 == 0 { min.y } else { max.y },
                    if i & 4 == 0 { min.z } else { max.z },
                )
            })
            .collect()
    }

    #[test]
    fn perspective_tight_fit_fills_frame_on_limiting_axis_and_centres() {
        // 4 wide (x), 2 tall (y), 1 deep (z), offset from the origin and
        // with closer (+z) corners, which project asymmetrically.
        let points = box_points(Vec3::new(-1., -2., -2.), Vec3::new(3., 0., 2.));
        let bounds = ModelBounds {
            center: Vec3::new(1., -1., 0.),
            radius: 3.,
        };
        let size = RenderSize { width: 512, height: 384 };
        let mut transform = Transform::IDENTITY;
        let mut projection = Projection::Perspective(PerspectiveProjection { fov: FOV, ..default() });
        assert!(frame_camera_tight_fit(
            &bounds,
            &points,
            &mut transform,
            &mut projection,
            Quat::IDENTITY,
            size,
            None,
        ));

        let cam = transform.translation;
        let tan_v = (FOV / 2.).tan();
        let tan_h = tan_v * size.width as f32 / size.height as f32;
        let mut ndc_min = Vec2::splat(f32::INFINITY);
        let mut ndc_max = Vec2::splat(f32::NEG_INFINITY);
        for p in &points {
            let depth = cam.z - p.z;
            assert!(depth > 0., "point behind camera");
            let ndc = Vec2::new((p.x - cam.x) / (depth * tan_h), (p.y - cam.y) / (depth * tan_v));
            ndc_min = ndc_min.min(ndc);
            ndc_max = ndc_max.max(ndc);
        }
        // Inside the frame (with the 1px inset) ...
        assert!(ndc_min.x >= -1. && ndc_max.x <= 1., "{ndc_min}..{ndc_max}");
        assert!(ndc_min.y >= -1. && ndc_max.y <= 1., "{ndc_min}..{ndc_max}");
        // ... touching on at least one axis (within the inset) ...
        let extent = ndc_max - ndc_min;
        assert!(extent.x > 1.98 || extent.y > 1.98, "extent {extent} does not fill the frame");
        // ... and centred.
        let centre = 0.5 * (ndc_min + ndc_max);
        assert!(centre.abs().max_element() < 0.02, "off-centre by {centre}");
    }

    #[test]
    fn ortho_tight_fit_fills_frame_on_limiting_axis_and_centres() {
        let points = box_points(Vec3::new(-2., -1., -0.5), Vec3::new(2., 1., 0.5));
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 2.5,
        };
        let size = RenderSize { width: 400, height: 400 };
        let mut transform = Transform::IDENTITY;
        let mut projection = Projection::Orthographic(OrthographicProjection::default_3d());
        assert!(frame_camera_tight_fit(
            &bounds,
            &points,
            &mut transform,
            &mut projection,
            Quat::IDENTITY,
            size,
            None,
        ));
        let Projection::Orthographic(ortho) = projection else {
            panic!("camera is not orthographic");
        };
        let ScalingMode::Fixed { width, height } = ortho.scaling_mode else {
            panic!("expected fixed scaling, got {:?}", ortho.scaling_mode);
        };
        // Square canvas, 4x2 box: width is limiting, so the visible width
        // is the box width plus the 1px inset on each side, and the
        // visible height follows the canvas aspect (1:1).
        assert!((width - 4. * 400. / 398.).abs() < 1e-3, "width {width}");
        assert!((width - height).abs() < 1e-4, "width {width} height {height}");
        // Centre of the view sits on the box centre (the origin here).
        assert!(transform.translation.x.abs() < 1e-4);
        assert!(transform.translation.y.abs() < 1e-4);
    }

    #[test]
    fn tight_fit_falls_back_when_scale_disables_autofit() {
        let points = box_points(Vec3::new(-1., -1., -1.), Vec3::ONE);
        let bounds = ModelBounds {
            center: Vec3::ZERO,
            radius: 1.,
        };
        let size = RenderSize { width: 512, height: 384 };
        let (mut tight_transform, mut tight_projection) = (
            Transform::IDENTITY,
            Projection::Perspective(PerspectiveProjection { fov: FOV, ..default() }),
        );
        assert!(!frame_camera_tight_fit(
            &bounds,
            &points,
            &mut tight_transform,
            &mut tight_projection,
            Quat::IDENTITY,
            size,
            Some(1. / 6.),
        ));
        let (mut sphere_transform, mut sphere_projection) = (
            Transform::IDENTITY,
            Projection::Perspective(PerspectiveProjection { fov: FOV, ..default() }),
        );
        frame_camera_for_rotation(
            &bounds,
            &mut sphere_transform,
            &mut sphere_projection,
            Quat::IDENTITY,
            size,
            Some(1. / 6.),
        );
        assert_eq!(tight_transform.translation, sphere_transform.translation);
    }

    #[test]
    fn ortho_fit_expands_only_around_nominal_scale_box_and_tracks_offset() {
        // Nominal box with scale = 1/12 is [-6, 6] x [-6, 6], base_res = 512 => ppu = 512/12.
        // Mesh extends up to y = +9 (3 units past +6) and stays within [-4, 4] on X.
        let points = vec![
            Vec3::new(-4.0, -3.0, 0.0),
            Vec3::new(4.0, 9.0, 0.0),
        ];
        let fit = compute_ortho_fit(&points, Quat::IDENTITY, 512, Some(1.0 / 12.0));
        // X stays at nominal 12 units -> 512 px, centered at 0.
        assert_eq!(fit.width, 512);
        // Y expands from [-6, 6] to [-6, 9] = 15 units -> 15/12 * 512 = 640 px.
        assert_eq!(fit.height, 640);
        // Center is at vy = +1.5 -> screen offset is -1.5 * (512/12) = -64 px.
        assert!((fit.center_offset_px[0]).abs() < 1e-4);
        assert!((fit.center_offset_px[1] + 64.0).abs() < 1e-4);
    }
}
