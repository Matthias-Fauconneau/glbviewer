//! One-shot offscreen rendering and PNG/KTX2 output.

use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use bevy::{
    app::AppExit,
    camera::RenderTarget,
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        render_resource::{PipelineCache, TextureFormat},
        view::window::screenshot::{Screenshot, ScreenshotCaptured},
    },
};

use crate::{
    albedo::AlbedoSyncSet,
    camera::{self, CameraSyncSet, CaptureTargets},
    cli::{CliOptions, Ktx2MipmapFilter, Ktx2Options, RenderMode},
    lighting,
    model::{ModelAssetsLoaded, ModelBounds, ModelPoints},
    normals::NormalsSyncSet,
    shadow::ShadowSyncSet,
    world_y::WorldYSyncSet,
};

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        let readiness = CaptureReadiness::default();
        app.init_resource::<RenderMode>()
            .init_resource::<PassGeneration>()
            .init_resource::<CaptureState>()
            .init_resource::<SavePool>()
            .insert_resource(readiness.clone())
            .add_systems(
                Update,
                (
                    prepare_capture_pass
                        .after(camera::frame_model)
                        .before(CameraSyncSet)
                        .before(NormalsSyncSet)
                        .before(WorldYSyncSet)
                        .before(AlbedoSyncSet)
                        .before(ShadowSyncSet),
                    request_capture
                        .after(prepare_capture_pass)
                        .after(CameraSyncSet)
                        .after(lighting::fit_shadows)
                        .after(NormalsSyncSet)
                        .after(WorldYSyncSet)
                        .after(AlbedoSyncSet)
                        .after(ShadowSyncSet),
                    finish_capture_saves.after(request_capture),
                ),
            );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(readiness)
                .init_resource::<ExtractedPassGeneration>()
                .add_systems(ExtractSchedule, extract_pass_generation)
                .add_systems(Render, check_pipelines_ready.in_set(RenderSystems::Cleanup));
        }
    }
}

/// Monotonically increasing pass generation set by the main world when a pass
/// is prepared, and extracted into the render world at `ExtractSchedule`.
#[derive(Resource, Default)]
struct PassGeneration(u64);

#[derive(Resource, Default)]
struct ExtractedPassGeneration(u64);

/// Shared readiness counter between the main world and the render world.
#[derive(Resource, Default, Clone)]
struct CaptureReadiness {
    /// Highest pass generation whose render pipelines have all finished
    /// compiling in the render world.
    ready_gen: Arc<AtomicU64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CapturePhase {
    #[default]
    NeedsPrepare,
    WaitingForPipelines {
        generation: u64,
    },
    WaitingForScreenshot,
    WaitingForSaves,
}

struct SaveJob {
    image: Image,
    output: PathBuf,
    overwrite: bool,
    mode: RenderMode,
    ktx2: Ktx2Options,
    meta: Option<RenderMetadata>,
    skip_trim: bool,
}

#[derive(Resource)]
struct SavePool {
    tx: Option<mpsc::Sender<SaveJob>>,
    in_flight: Arc<AtomicUsize>,
    errors: Arc<Mutex<Vec<String>>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl Default for SavePool {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel::<SaveJob>();
        let rx = Arc::new(Mutex::new(rx));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let errors = Arc::new(Mutex::new(Vec::new()));
        let count = thread::available_parallelism()
            .map_or(4, |n| n.get().clamp(1, 8));
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let rx = Arc::clone(&rx);
            let in_flight = Arc::clone(&in_flight);
            let errors = Arc::clone(&errors);
            workers.push(thread::spawn(move || {
                loop {
                    let job = {
                        let Ok(guard) = rx.lock() else {
                            break;
                        };
                        guard.recv()
                    };
                    let Ok(job) = job else {
                        break;
                    };
                    let save_res = save_pass_output(&job);
                    if let Err(err) = save_res {
                        if let Ok(mut errs) = errors.lock() {
                            errs.push(format!(
                                "error: cannot save render to {}: {err}",
                                job.output.display()
                            ));
                        }
                    } else {
                        info!("Saved render to {}", job.output.display());
                    }
                    in_flight.fetch_sub(1, Ordering::Release);
                }
            }));
        }
        Self {
            tx: Some(tx),
            in_flight,
            errors,
            workers,
        }
    }
}

impl Drop for SavePool {
    fn drop(&mut self) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl SavePool {
    fn submit(&self, job: SaveJob) {
        self.in_flight.fetch_add(1, Ordering::Release);
        if let Some(tx) = &self.tx
            && tx.send(job).is_err()
        {
            self.in_flight.fetch_sub(1, Ordering::Release);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RenderMetadata {
    width: u32,
    height: u32,
    base_resolution: u32,
    center_offset_px: [f32; 2],
}

#[derive(Resource, Default)]
struct CaptureState {
    index: usize,
    phase: CapturePhase,
    current_meta: Option<RenderMetadata>,
    sheet_images: Vec<Image>,
}

fn extract_pass_generation(
    main_gen: Extract<Res<PassGeneration>>,
    mut extracted: ResMut<ExtractedPassGeneration>,
) {
    extracted.0 = main_gen.0;
}

fn check_pipelines_ready(
    extracted: Res<ExtractedPassGeneration>,
    pipeline_cache: Res<PipelineCache>,
    readiness: Res<CaptureReadiness>,
) {
    if extracted.0 > 0 && pipeline_cache.waiting_pipelines().next().is_none() {
        readiness.ready_gen.store(extracted.0, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_capture_pass(
    options: Res<CliOptions>,
    mut targets: Option<ResMut<CaptureTargets>>,
    mut images: Option<ResMut<Assets<Image>>>,
    bounds: Option<Res<ModelBounds>>,
    points: Option<Res<ModelPoints>>,
    assets_loaded: Option<Res<ModelAssetsLoaded>>,
    mut render_mode: ResMut<RenderMode>,
    mut pass_gen: ResMut<PassGeneration>,
    mut state: ResMut<CaptureState>,
    camera: Option<Single<(&mut Transform, &mut Projection, &mut Camera, &mut RenderTarget), With<Camera3d>>>,
    sun: Option<Single<&mut Transform, (With<DirectionalLight>, Without<Camera3d>)>>,
) {
    if state.phase != CapturePhase::NeedsPrepare {
        return;
    }
    let Some(pass) = options.passes.get(state.index) else {
        return;
    };
    let (Some(targets), Some(bounds), Some(_)) = (targets.as_deref_mut(), bounds, assets_loaded)
    else {
        return;
    };
    if options.resolution.is_some() && points.is_none() {
        return;
    }

    *render_mode = pass.mode;
    if let Some(mut camera) = camera {
        let (ref mut transform, ref mut projection, ref mut cam, ref mut render_target) = *camera;
        if let Some(base_res) = options.resolution {
            let Some(images) = images.as_deref_mut() else {
                return;
            };
            let pts = points.as_ref().expect("checked above");
            let fit = camera::compute_ortho_fit(
                &pts.0,
                pass.view.camera_rotation(),
                base_res,
                options.scale,
            );
            camera::frame_camera_for_ortho_fit(
                &bounds,
                transform,
                projection,
                pass.view.camera_rotation(),
                &fit,
            );
            let target = targets.ensure_target(images, pass.mode, fit.width, fit.height);
            **render_target = RenderTarget::Image(target.into());
            state.current_meta = Some(RenderMetadata {
                width: fit.width,
                height: fit.height,
                base_resolution: fit.base_resolution,
                center_offset_px: fit.center_offset_px,
            });
        } else {
            let base_fov = camera::base_fov(Some(&options));
            camera::reset_projection_zoom(projection, base_fov);
            // Tight projected fit; falls back to the bounding-sphere fit
            // when `--scale` or `--target` is set, or there are no usable points.
            // Empty borders left by the silhouette are trimmed on save.
            if let Some(pts) = points.as_ref().filter(|_| options.target.is_none()) {
                camera::frame_camera_tight_fit(
                    &bounds,
                    &pts.0,
                    transform,
                    projection,
                    pass.view.camera_rotation(),
                    options.size,
                    options.scale,
                );
            } else {
                camera::frame_camera_for_rotation(
                    &bounds,
                    transform,
                    projection,
                    pass.view.camera_rotation(),
                    options.size,
                    options.scale,
                );
            }
            camera::apply_target_and_zoom(
                &bounds,
                transform,
                projection,
                options.target,
                options.zoom,
                base_fov,
            );
            if let Some(target) = targets.for_mode(pass.mode) {
                **render_target = RenderTarget::Image(target.into());
            }
            state.current_meta = None;
        }
        cam.clear_color = ClearColorConfig::Custom(camera::clear_color_for_mode(pass.mode));
    }
    if let Some(mut sun_transform) = sun {
        **sun_transform = lighting::sun_transform(pass.light);
    }

    pass_gen.0 += 1;
    state.phase = CapturePhase::WaitingForPipelines {
        generation: pass_gen.0,
    };
}

fn request_capture(
    mut commands: Commands,
    options: Res<CliOptions>,
    targets: Option<Res<CaptureTargets>>,
    readiness: Res<CaptureReadiness>,
    mut state: ResMut<CaptureState>,
) {
    let CapturePhase::WaitingForPipelines { generation } = state.phase else {
        return;
    };
    if readiness.ready_gen.load(Ordering::Acquire) < generation {
        return;
    }
    let Some(pass) = options.passes.get(state.index).cloned() else {
        return;
    };
    let Some(target) = targets.and_then(|targets| targets.for_mode(pass.mode)) else {
        return;
    };

    state.phase = CapturePhase::WaitingForScreenshot;
    let total_passes = options.passes.len();
    let pass_index = state.index;
    let current_meta = state.current_meta;
    let ktx2 = options.ktx2.clone();
    let is_sheet = options.sheet;
    let sheet_output = options.output.clone();
    let overwrite = options.overwrite;
    commands
        .spawn(Screenshot::image(target))
        .observe(
            move |event: On<ScreenshotCaptured>,
                  mut state: ResMut<CaptureState>,
                  pool: Res<SavePool>| {
                if is_sheet {
                    let (mut trimmed, _) = trim_image(&event.image, current_meta);
                    fill_transparent_pixels(&mut trimmed);
                    state.sheet_images.push(trimmed);
                    if pass_index + 1 < total_passes {
                        state.index = pass_index + 1;
                        state.phase = CapturePhase::NeedsPrepare;
                    } else {
                        let sheet = compose_contact_sheet(&state.sheet_images);
                        if let Some(out) = &sheet_output {
                            pool.submit(SaveJob {
                                image: sheet,
                                output: out.clone(),
                                overwrite,
                                mode: RenderMode::Lit,
                                ktx2: ktx2.clone(),
                                meta: None,
                                skip_trim: true,
                            });
                        }
                        state.phase = CapturePhase::WaitingForSaves;
                    }
                } else {
                    pool.submit(SaveJob {
                        image: event.image.clone(),
                        output: pass.output.clone(),
                        overwrite,
                        mode: pass.mode,
                        ktx2: ktx2.clone(),
                        meta: current_meta,
                        skip_trim: false,
                    });
                    if pass_index + 1 < total_passes {
                        state.index = pass_index + 1;
                        state.phase = CapturePhase::NeedsPrepare;
                    } else {
                        state.phase = CapturePhase::WaitingForSaves;
                    }
                }
            },
        );
}

fn finish_capture_saves(
    state: Res<CaptureState>,
    pool: Res<SavePool>,
    mut exit: MessageWriter<AppExit>,
) {
    if state.phase != CapturePhase::WaitingForSaves {
        return;
    }
    if pool.in_flight.load(Ordering::Acquire) > 0 {
        return;
    }
    if let Ok(mut errs) = pool.errors.lock()
        && !errs.is_empty()
    {
        for err in errs.drain(..) {
            eprintln!("{err}");
        }
        exit.write(AppExit::error());
        return;
    }
    exit.write(AppExit::Success);
}

/// Bounds `(x, y, width, height)` of the non-transparent pixels in a captured
/// image, or `None` when it has no pixel data, an unsupported format, or no
/// visible pixels. Detection uses alpha only, so e.g. a world-Y pixel of
/// height zero (black but opaque) still counts as content.
fn content_bounds(image: &Image) -> Option<(u32, u32, u32, u32)> {
    let (width, height) = (image.width(), image.height());
    let data = image.data.as_deref()?;
    let is_opaque = |pixel: &[u8]| -> bool {
        if image.texture_descriptor.format == TextureFormat::Rgba16Float {
            pixel.len() == 8 && f16_bytes_to_u16(&pixel[6..8]) > 0
        } else {
            pixel.len() == 4 && pixel[3] > 0
        }
    };
    let bytes_per_pixel = if image.texture_descriptor.format == TextureFormat::Rgba16Float {
        8
    } else {
        4
    };
    if width == 0 || height == 0 || data.len() != (width as usize) * (height as usize) * bytes_per_pixel {
        return None;
    }
    let (mut min_x, mut min_y) = (width, height);
    let (mut max_x, mut max_y) = (0u32, 0u32);
    let mut found = false;
    for y in 0..height {
        for x in 0..width {
            let start = ((y * width + x) as usize) * bytes_per_pixel;
            if is_opaque(&data[start..start + bytes_per_pixel]) {
                found = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    found.then(|| (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1))
}

/// Crops `image` to its [`content_bounds`], adjusting any `--resolution`
/// metadata so it still describes the (smaller) image geometry. Images with
/// no visible pixels, no data, or no empty border are returned unchanged.
fn trim_image(image: &Image, meta: Option<RenderMetadata>) -> (Image, Option<RenderMetadata>) {
    let Some((x, y, width, height)) = content_bounds(image) else {
        return (image.clone(), meta);
    };
    if x == 0 && y == 0 && width == image.width() && height == image.height() {
        return (image.clone(), meta);
    }
    let bytes_per_pixel = if image.texture_descriptor.format == TextureFormat::Rgba16Float {
        8
    } else {
        4
    };
    let Some(data) = image.data.as_deref() else {
        return (image.clone(), meta);
    };
    let mut cropped_data = Vec::with_capacity((width * height) as usize * bytes_per_pixel);
    for row in y..y + height {
        let start = ((row * image.width() + x) as usize) * bytes_per_pixel;
        cropped_data.extend_from_slice(&data[start..start + (width as usize) * bytes_per_pixel]);
    }
    let mut cropped = Image::new_target_texture(width, height, image.texture_descriptor.format, None);
    cropped.data = Some(cropped_data);
    let meta = meta.map(|meta| {
        let mut meta = meta;
        meta.center_offset_px[0] += x as f32 + width as f32 / 2. - image.width() as f32 / 2.;
        meta.center_offset_px[1] += y as f32 + height as f32 / 2. - image.height() as f32 / 2.;
        meta.width = width;
        meta.height = height;
        meta
    });
    (cropped, meta)
}

/// Candidate colours for the hidden RGB value of fully transparent pixels,
/// in priority order for ties (magenta first, as it contrasts with most
/// natural colours and with grayscale data). Components are restricted to
/// `0.0`, `0.5`, and `1.0`, which are exactly representable in both 8-bit
/// and f16 storage.
const FILL_CANDIDATES: [[f32; 3]; 14] = [
    [1.0, 0.0, 1.0], // magenta
    [0.0, 1.0, 1.0], // cyan
    [1.0, 1.0, 0.0], // yellow
    [0.0, 1.0, 0.0], // green
    [0.0, 0.0, 1.0], // blue
    [1.0, 0.0, 0.0], // red
    [1.0, 0.5, 0.0], // orange
    [0.5, 0.0, 1.0], // violet
    [0.0, 1.0, 0.5], // spring green
    [1.0, 0.0, 0.5], // rose
    [0.0, 0.5, 1.0], // azure
    [0.5, 1.0, 0.0], // chartreuse
    [1.0, 1.0, 1.0], // white
    [0.0, 0.0, 0.0], // black
];

/// Weight of silhouette-edge pixels relative to all visible pixels when
/// choosing a fill colour. The background is only ever adjacent to edge
/// pixels, so they dominate the choice; the remaining weight keeps the fill
/// away from the model's dominant interior colours.
const FILL_EDGE_WEIGHT: f32 = 0.7;

/// Sets the hidden RGB value of every fully transparent pixel (alpha
/// exactly zero) to a colour chosen from [`FILL_CANDIDATES`] to contrast
/// with this render's visible pixels, weighted towards the silhouette
/// edge. Alpha remains zero, so the pixels stay transparent for every
/// consumer that honours it (trimming, alpha masks, compositing); only
/// tools that drop the alpha channel — notably VLMs reading saved renders,
/// where transparency otherwise reads as black or white and can merge with
/// dark or light parts of the model — see the contrasting colour instead
/// of the clear colour's near-black RGB. Applied after trimming and before
/// encoding, so PNG and KTX2 outputs are filled alike; the single-channel
/// world-Y encoders still map transparent pixels to luma 0 as before,
/// discarding the hidden value. Partially transparent pixels are left
/// untouched. Unsupported formats and images without pixel data are left
/// unchanged.
fn fill_transparent_pixels(image: &mut Image) {
    let (width, height) = (image.width(), image.height());
    let is16 = image.texture_descriptor.format == TextureFormat::Rgba16Float;
    let bytes_per_pixel = match image.texture_descriptor.format {
        TextureFormat::Rgba16Float => 8,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm => 4,
        _ => return,
    };
    if width == 0 || height == 0 {
        return;
    }
    let pixel_count = (width as usize) * (height as usize);
    // Normalised RGBA for a pixel index, clamped to [0, 1] per channel. For
    // f16 storage this reuses the quantised conversion of the encoders, so
    // "fully transparent" here matches what trimming and saving consider
    // transparent.
    let pixel_rgba = |data: &[u8], index: usize| -> [f32; 4] {
        let start = index * bytes_per_pixel;
        let pixel = &data[start..start + bytes_per_pixel];
        if is16 {
            [
                f16_bytes_to_u16(&pixel[0..2]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[2..4]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[4..6]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[6..8]) as f32 / 65535.0,
            ]
        } else {
            [
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
                pixel[3] as f32 / 255.0,
            ]
        }
    };
    let fill = {
        let Some(data) = image.data.as_deref() else {
            return;
        };
        if data.len() != pixel_count * bytes_per_pixel {
            return;
        }
        let transparent: Vec<bool> = (0..pixel_count)
            .map(|index| pixel_rgba(data, index)[3] == 0.0)
            .collect();
        let any_transparent = transparent.iter().any(|&is_transparent| is_transparent);
        if !any_transparent {
            return;
        }
        let is_edge = |x: u32, y: u32| -> bool {
            let index = (y * width + x) as usize;
            let w = width as usize;
            (y > 0 && transparent[index - w])
                || (y + 1 < height && transparent[index + w])
                || (x > 0 && transparent[index - 1])
                || (x + 1 < width && transparent[index + 1])
        };
        let mut dist_all = [0.0f32; FILL_CANDIDATES.len()];
        let mut dist_edge = [0.0f32; FILL_CANDIDATES.len()];
        let (mut visible, mut edge) = (0usize, 0usize);
        for y in 0..height {
            for x in 0..width {
                let index = (y * width + x) as usize;
                if transparent[index] {
                    continue;
                }
                let [r, g, b, _] = pixel_rgba(data, index);
                visible += 1;
                let on_edge = is_edge(x, y);
                if on_edge {
                    edge += 1;
                }
                for (candidate_index, candidate) in FILL_CANDIDATES.iter().enumerate() {
                    let distance = ((r - candidate[0]).powi(2)
                        + (g - candidate[1]).powi(2)
                        + (b - candidate[2]).powi(2))
                    .sqrt();
                    dist_all[candidate_index] += distance;
                    if on_edge {
                        dist_edge[candidate_index] += distance;
                    }
                }
            }
        }
        if visible == 0 {
            // Nothing to contrast with (e.g. an empty model): magenta.
            FILL_CANDIDATES[0]
        } else {
            let mut best = FILL_CANDIDATES[0];
            let mut best_score = f32::NEG_INFINITY;
            for (candidate_index, candidate) in FILL_CANDIDATES.iter().enumerate() {
                let mean_all = dist_all[candidate_index] / visible as f32;
                let mean_edge = if edge > 0 {
                    dist_edge[candidate_index] / edge as f32
                } else {
                    mean_all
                };
                let score = FILL_EDGE_WEIGHT * mean_edge + (1.0 - FILL_EDGE_WEIGHT) * mean_all;
                // Strictly greater, with a tolerance absorbing pixel
                // quantisation (1/255 steps in 8-bit data shift distances
                // by ~0.005), so near-ties keep the earlier candidate.
                if score > best_score + 0.01 {
                    best_score = score;
                    best = *candidate;
                }
            }
            best
        }
    };
    // Alpha stays zero: only the hidden RGB value changes.
    let mut fill_pixel = [0u8; 8];
    if is16 {
        for (index, component) in fill.iter().chain([&0.0]).enumerate() {
            fill_pixel[index * 2..index * 2 + 2]
                .copy_from_slice(&fill_component_to_f16_bits(*component).to_le_bytes());
        }
    } else {
        fill_pixel[0] = (fill[0] * 255.0).round() as u8;
        fill_pixel[1] = (fill[1] * 255.0).round() as u8;
        fill_pixel[2] = (fill[2] * 255.0).round() as u8;
        fill_pixel[3] = 0;
    }
    let Some(data) = image.data.as_deref_mut() else {
        return;
    };
    for pixel in data.chunks_exact_mut(bytes_per_pixel) {
        let alpha_is_zero = if is16 {
            f16_bytes_to_u16(&pixel[6..8]) == 0
        } else {
            pixel[3] == 0
        };
        if alpha_is_zero {
            pixel.copy_from_slice(&fill_pixel[..bytes_per_pixel]);
        }
    }
}

/// Converts a [`FILL_CANDIDATES`] component to f16 bits. Only the exactly
/// representable palette values are supported.
fn fill_component_to_f16_bits(value: f32) -> u16 {
    match value {
        0.0 => 0x0000,
        0.5 => 0x3800,
        1.0 => 0x3C00,
        _ => panic!("fill component {value} is not an exactly representable f16 value"),
    }
}

fn compose_contact_sheet(images: &[Image]) -> Image {
    let n = images.len();
    if n == 0 {
        return Image::new_fill(
            bevy::render::render_resource::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            &[0, 0, 0, 0],
            TextureFormat::Rgba8UnormSrgb,
            bevy::asset::RenderAssetUsages::default(),
        );
    }
    let cols = (n as f32).sqrt().ceil() as u32;
    let rows = (n as u32).div_ceil(cols);
    let cell_w = images.iter().map(Image::width).max().unwrap_or(1);
    let cell_h = images.iter().map(Image::height).max().unwrap_or(1);
    let pad = 8u32;
    let total_w = cols * cell_w + (cols + 1) * pad;
    let total_h = rows * cell_h + (rows + 1) * pad;
    let mut canvas = vec![0u8; (total_w as usize) * (total_h as usize) * 4];

    for (idx, img) in images.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let dst_x0 = pad + col * (cell_w + pad) + (cell_w - img.width()) / 2;
        let dst_y0 = pad + row * (cell_h + pad) + (cell_h - img.height()) / 2;
        let Some(src) = img.data.as_ref() else {
            continue;
        };
        let is_f16 = img.texture_descriptor.format == TextureFormat::Rgba16Float;
        let bpp = if is_f16 { 8 } else { 4 };
        for y in 0..img.height() {
            for x in 0..img.width() {
                let si = ((y * img.width() + x) as usize) * bpp;
                let di = (((dst_y0 + y) * total_w + (dst_x0 + x)) as usize) * 4;
                if is_f16 {
                    let to_u8 = |b: &[u8]| -> u8 {
                        let bits = u16::from_le_bytes([b[0], b[1]]);
                        let v = (f16_bytes_to_u16(&bits.to_le_bytes()) as f32) / 65535.0;
                        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    };
                    canvas[di] = to_u8(&src[si..si + 2]);
                    canvas[di + 1] = to_u8(&src[si + 2..si + 4]);
                    canvas[di + 2] = to_u8(&src[si + 4..si + 6]);
                    canvas[di + 3] = to_u8(&src[si + 6..si + 8]);
                } else {
                    canvas[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
        }
    }

    Image::new(
        bevy::render::render_resource::Extent3d {
            width: total_w,
            height: total_h,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        canvas,
        TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    )
}

fn open_output_file(path: &Path, overwrite: bool) -> Result<fs::File, std::io::Error> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    if overwrite {
        opts.create(true).truncate(true);
    } else {
        opts.create_new(true);
    }
    opts.open(path)
}

fn save_pass_output(job: &SaveJob) -> Result<(), Box<dyn std::error::Error>> {
    let is_ktx2 = job
        .output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ktx2"));
    let (mut image, meta) = if job.skip_trim {
        (job.image.clone(), job.meta)
    } else {
        trim_image(&job.image, job.meta)
    };
    fill_transparent_pixels(&mut image);
    if is_ktx2 {
        save_ktx2(&image, &job.output, job.overwrite, job.mode, &job.ktx2)?;
    } else {
        save_png(&image, &job.output, job.overwrite, job.mode == RenderMode::WorldY)?;
    }
    if let Some(meta) = meta {
        save_metadata(&meta, &job.output.with_extension("json"), job.overwrite)?;
    }
    Ok(())
}

fn save_metadata(
    meta: &RenderMetadata,
    path: &Path,
    overwrite: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::json!({
        "width": meta.width,
        "height": meta.height,
        "base_resolution": meta.base_resolution,
        "center_offset_px": meta.center_offset_px,
    });
    let mut file = open_output_file(path, overwrite)?;
    serde_json::to_writer_pretty(&mut file, &json)?;
    Ok(())
}

fn save_ktx2(
    image: &Image,
    path: &Path,
    overwrite: bool,
    mode: RenderMode,
    ktx2_opts: &Ktx2Options,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = image.width();
    let height = image.height();
    let (owned_bytes, format, color_space, alpha, stride) =
        if image.texture_descriptor.format == TextureFormat::Rgba16Float {
            let data = rgba16float_data(image)?;
            if mode == RenderMode::WorldY {
                let mut bytes = Vec::with_capacity((width as usize) * (height as usize) * 2);
                for pixel in data.chunks_exact(8) {
                    let alpha_u16 = f16_bytes_to_u16(&pixel[6..8]);
                    let luma = if alpha_u16 == 0 {
                        0
                    } else {
                        f16_bytes_to_u16(&pixel[0..2])
                    };
                    bytes.extend_from_slice(&luma.to_le_bytes());
                }
                (
                    bytes,
                    ctt::Format::R16_UNORM,
                    ctt::ColorSpace::Linear,
                    ctt::AlphaMode::Opaque,
                    (width as u32) * 2,
                )
            } else {
                let mut bytes = Vec::with_capacity((width as usize) * (height as usize) * 8);
                for chunk in data.chunks_exact(2) {
                    bytes.extend_from_slice(&f16_bytes_to_u16(chunk).to_le_bytes());
                }
                (
                    bytes,
                    ctt::Format::R16G16B16A16_UNORM,
                    ctt::ColorSpace::Linear,
                    ctt::AlphaMode::Straight,
                    (width as u32) * 8,
                )
            }
        } else {
            let data = image
                .data
                .as_deref()
                .ok_or("captured image has no pixel data")?;
            let is_srgb = !matches!(
                mode,
                RenderMode::Normals | RenderMode::WorldY | RenderMode::Shadow
            );
            (
                data.to_vec(),
                if is_srgb {
                    ctt::Format::R8G8B8A8_SRGB
                } else {
                    ctt::Format::R8G8B8A8_UNORM
                },
                if is_srgb {
                    ctt::ColorSpace::Srgb
                } else {
                    ctt::ColorSpace::Linear
                },
                ctt::AlphaMode::Straight,
                (width as u32) * 4,
            )
        };

    let format_str = ktx2_opts.format.as_deref().unwrap_or(match mode {
        RenderMode::Albedo | RenderMode::Lit | RenderMode::UvGrid => "intel_bc7",
        RenderMode::Normals => "bc5",
        RenderMode::WorldY | RenderMode::Shadow => "bc4",
    });
    let target_format = {
        use ctt::FormatExt as _;
        match ctt::parse_format(format_str)? {
            ctt::TargetFormat::Compressed { format: f, encoder } => {
                ctt::TargetFormat::Compressed {
                    format: f.with_color_space(color_space),
                    encoder,
                }
            }
            ctt::TargetFormat::Uncompressed(f) => {
                ctt::TargetFormat::Uncompressed(f.with_color_space(color_space))
            }
        }
    };
    let container = if ktx2_opts.zstd {
        ctt::Container::ktx2_zstd(0)
    } else {
        ctt::Container::ktx2()
    };
    let mipmap_filter = match ktx2_opts.mipmap_filter {
        Ktx2MipmapFilter::Nearest => ctt::MipmapFilter::Nearest,
        Ktx2MipmapFilter::Triangle => ctt::MipmapFilter::Triangle,
        Ktx2MipmapFilter::CatmullRom => ctt::MipmapFilter::CatmullRom,
        Ktx2MipmapFilter::Gaussian => ctt::MipmapFilter::Gaussian,
        Ktx2MipmapFilter::Lanczos3 => ctt::MipmapFilter::Lanczos3,
    };

    let surface = ctt::SurfaceRef {
        data: &owned_bytes,
        width,
        height,
        depth: 1,
        stride,
        slice_stride: 0,
    };
    let ctt_image = ctt::ImageRef {
        surfaces: vec![vec![surface]],
        kind: ctt::TextureKind::Texture2D,
        desc: ctt::FormatDesc {
            format,
            color_space,
            alpha,
        },
    };
    let generate_mips = ktx2_opts.mipmap
        && (ktx2_opts.mipmap_modes.is_empty() || ktx2_opts.mipmap_modes.contains(&mode));
    let output = ctt::convert(
        ctt_image,
        ctt::ConvertSettings {
            format: Some(target_format),
            container,
            allow_discarding_alpha: true,
            mipmap: generate_mips,
            mipmap_count: generate_mips.then_some(ktx2_opts.mipmap_count).flatten(),
            mipmap_filter,
            ..Default::default()
        },
    )?;
    let ctt::PipelineOutput::Encoded(bytes) = output else {
        return Err("ctt did not produce encoded KTX2 bytes".into());
    };

    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut file = open_output_file(path, overwrite)?;
    if let Err(err) = file.write_all(&bytes) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(Box::new(err));
    }
    Ok(())
}

fn save_png(
    image: &Image,
    path: &Path,
    overwrite: bool,
    grayscale_16: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let dynamic = if image.texture_descriptor.format == TextureFormat::Rgba16Float {
        if grayscale_16 {
            rgba16float_to_luma16_dynamic(image)?
        } else {
            rgba16float_to_dynamic(image)?
        }
    } else {
        image.clone().try_into_dynamic()?
    };
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut file = open_output_file(path, overwrite)?;
    if let Err(err) = dynamic.write_to(&mut file, image::ImageFormat::Png) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(Box::new(err));
    }
    Ok(())
}

fn rgba16float_data(image: &Image) -> Result<&[u8], Box<dyn std::error::Error>> {
    let width = image.width();
    let height = image.height();
    let data = image
        .data
        .as_deref()
        .ok_or("captured image has no pixel data")?;
    let expected_bytes = (width as usize) * (height as usize) * 8;
    if data.len() != expected_bytes {
        return Err(format!(
            "unexpected Rgba16Float byte length: got {}, expected {expected_bytes}",
            data.len()
        )
        .into());
    }
    Ok(data)
}

fn f16_bytes_to_u16(chunk: &[u8]) -> u16 {
    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
    let value = f16_to_f32(bits);
    let normalized = if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    };
    (normalized * 65535.0).round() as u16
}

fn rgba16float_to_dynamic(image: &Image) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let width = image.width();
    let height = image.height();
    let data = rgba16float_data(image)?;
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for chunk in data.chunks_exact(2) {
        pixels.push(f16_bytes_to_u16(chunk));
    }
    let buffer =
        image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_raw(width, height, pixels)
            .ok_or("failed to build 16-bit RGBA image buffer")?;
    Ok(image::DynamicImage::ImageRgba16(buffer))
}

fn rgba16float_to_luma16_dynamic(
    image: &Image,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let width = image.width();
    let height = image.height();
    let data = rgba16float_data(image)?;
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for pixel in data.chunks_exact(8) {
        let alpha = f16_bytes_to_u16(&pixel[6..8]);
        let luma = if alpha == 0 {
            0
        } else {
            f16_bytes_to_u16(&pixel[0..2])
        };
        pixels.push(luma);
    }
    let buffer =
        image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(width, height, pixels)
            .ok_or("failed to build 16-bit grayscale image buffer")?;
    Ok(image::DynamicImage::ImageLuma16(buffer))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign << 31)
        } else {
            let value = (frac as f32) * (1.0 / (16384.0 * 1024.0));
            if sign != 0 { -value } else { value }
        }
    } else if exp == 0x1f {
        if frac == 0 {
            if sign != 0 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use bevy::render::render_resource::TextureFormat;

    use super::*;

    #[test]
    fn saves_transparent_png_and_refuses_to_overwrite() {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "glbviewer-{}-{}.png",
            std::process::id(),
            now.as_nanos()
        ));
        let mut image = Image::new_target_texture(1, 1, TextureFormat::Rgba8UnormSrgb, None);
        image
            .data
            .as_mut()
            .unwrap()
            .copy_from_slice(&[10, 20, 30, 0]);

        save_png(&image, &path, false, false).unwrap();
        let saved = image::open(&path).unwrap().to_rgba8();
        assert_eq!(saved.get_pixel(0, 0).0, [10, 20, 30, 0]);
        assert!(save_png(&image, &path, false, false).is_err());
        save_png(&image, &path, true, false).unwrap();

        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_16bit_png_from_rgba16float() {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "glbviewer-16bit-{}-{}.png",
            std::process::id(),
            now.as_nanos()
        ));
        let mut image = Image::new_target_texture(1, 1, TextureFormat::Rgba16Float, None);
        // f16 values: 0.0 (0x0000), 0.5 (0x3800), 1.0 (0x3C00), 1.0 (0x3C00)
        let bytes: Vec<u8> = [0x0000u16, 0x3800u16, 0x3C00u16, 0x3C00u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        image.data.as_mut().unwrap().copy_from_slice(&bytes);

        save_png(&image, &path, false, false).unwrap();
        let decoded = image::open(&path).unwrap();
        assert_eq!(decoded.color(), image::ColorType::Rgba16);
        let rgba16 = decoded.to_rgba16();
        assert_eq!(rgba16.get_pixel(0, 0).0, [0, 32768, 65535, 65535]);

        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_16bit_grayscale_png_from_rgba16float() {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "glbviewer-luma16-{}-{}.png",
            std::process::id(),
            now.as_nanos()
        ));
        let mut image = Image::new_target_texture(2, 1, TextureFormat::Rgba16Float, None);
        // Pixel 0: opaque height 0.5 (0x3800); Pixel 1: transparent background (alpha 0.0).
        let bytes: Vec<u8> = [
            0x3800u16, 0x3800u16, 0x3800u16, 0x3C00u16, 0x3C00u16, 0x3C00u16, 0x3C00u16, 0x0000u16,
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
        image.data.as_mut().unwrap().copy_from_slice(&bytes);

        save_png(&image, &path, false, true).unwrap();
        let decoded = image::open(&path).unwrap();
        assert_eq!(decoded.color(), image::ColorType::L16);
        let luma16 = decoded.to_luma16();
        assert_eq!(luma16.get_pixel(0, 0).0, [32768]);
        assert_eq!(luma16.get_pixel(1, 0).0, [0]);

        fs::remove_file(path).unwrap();
    }

    #[test]
    fn trim_crops_transparent_borders_and_adjusts_metadata() {
        // 4x3 RGBA8, content (alpha > 0) only at (2, 1); the pixel at
        // (0, 0) has colour but zero alpha and must not count as content.
        let mut image = Image::new_target_texture(4, 3, TextureFormat::Rgba8UnormSrgb, None);
        let data = image.data.as_mut().unwrap();
        data[0..4].copy_from_slice(&[10, 20, 30, 0]);
        let at = (1 * 4 + 2) * 4;
        data[at..at + 4].copy_from_slice(&[200, 100, 50, 255]);

        let meta = RenderMetadata {
            width: 4,
            height: 3,
            base_resolution: 512,
            center_offset_px: [0., 0.],
        };
        let (cropped, meta) = trim_image(&image, Some(meta));
        assert_eq!((cropped.width(), cropped.height()), (1, 1));
        assert_eq!(cropped.data.as_deref(), Some(&[200, 100, 50, 255][..]));
        let meta = meta.unwrap();
        assert_eq!((meta.width, meta.height), (1, 1));
        // Centre moved from (2, 1.5) to (2.5, 1.5) in original pixel coords.
        assert_eq!(meta.center_offset_px, [0.5, 0.]);
    }

    #[test]
    fn trim_uses_alpha_for_rgba16float() {
        // 3x1 Rgba16Float: transparent-but-nonblack, opaque black (a
        // world-Y height of zero), transparent. Only the middle pixel is
        // content, even though it converts to a zero luma.
        let pixel = |rgb: u16, alpha: u16| [rgb, rgb, rgb, alpha];
        let bytes: Vec<u8> = [pixel(0x3C00, 0x0000), pixel(0x0000, 0x3C00), pixel(0x0000, 0x0000)]
            .into_iter()
            .flat_map(|px| px.into_iter().flat_map(u16::to_le_bytes))
            .collect();
        let mut image = Image::new_target_texture(3, 1, TextureFormat::Rgba16Float, None);
        image.data.as_mut().unwrap().copy_from_slice(&bytes);

        let (cropped, _) = trim_image(&image, None);
        assert_eq!((cropped.width(), cropped.height()), (1, 1));
        let expected: Vec<u8> = pixel(0x0000, 0x3C00).into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(cropped.data.as_deref(), Some(&expected[..]));

        // A fully transparent image is left unchanged.
        let empty = Image::new_target_texture(3, 1, TextureFormat::Rgba16Float, None);
        let (cropped, _) = trim_image(&empty, None);
        assert_eq!((cropped.width(), cropped.height()), (3, 1));
    }

    #[test]
    fn fill_contrasts_with_black_and_white_models() {
        // Black model: white is the unique farthest candidate. Alpha stays 0.
        let mut image = Image::new_target_texture(2, 1, TextureFormat::Rgba8UnormSrgb, None);
        image
            .data
            .as_mut()
            .unwrap()
            .copy_from_slice(&[0, 0, 0, 255, 9, 9, 9, 0]);
        fill_transparent_pixels(&mut image);
        assert_eq!(image.data.as_deref(), Some(&[0, 0, 0, 255, 255, 255, 255, 0][..]));

        // White model: black is the unique farthest candidate.
        let mut image = Image::new_target_texture(2, 1, TextureFormat::Rgba8UnormSrgb, None);
        image
            .data
            .as_mut()
            .unwrap()
            .copy_from_slice(&[255, 255, 255, 255, 9, 9, 9, 0]);
        fill_transparent_pixels(&mut image);
        assert_eq!(
            image.data.as_deref(),
            Some(&[255, 255, 255, 255, 0, 0, 0, 0][..])
        );
    }

    #[test]
    fn fill_weights_silhouette_edge_over_interior() {
        // 5x2: transparent column, black edge column, magenta interior.
        // By mean colour alone green (farthest from the magenta majority)
        // would win, but the transparent pixels only abut the black edge,
        // so the hidden value must contrast with black: white.
        let mut image = Image::new_target_texture(5, 2, TextureFormat::Rgba8UnormSrgb, None);
        let row: [[u8; 4]; 5] = [
            [7, 7, 7, 0],
            [0, 0, 0, 255],
            [255, 0, 255, 255],
            [255, 0, 255, 255],
            [255, 0, 255, 255],
        ];
        let data: Vec<u8> = row.repeat(2).into_iter().flatten().collect();
        image.data.as_mut().unwrap().copy_from_slice(&data);
        fill_transparent_pixels(&mut image);
        let expected_row: [[u8; 4]; 5] = [
            [255, 255, 255, 0],
            [0, 0, 0, 255],
            [255, 0, 255, 255],
            [255, 0, 255, 255],
            [255, 0, 255, 255],
        ];
        let expected: Vec<u8> = expected_row.repeat(2).into_iter().flatten().collect();
        assert_eq!(image.data.as_deref(), Some(&expected[..]));
    }

    #[test]
    fn fill_leaves_partial_alpha_and_opaque_images_untouched() {
        // Partially transparent pixels are not fully transparent: untouched,
        // while the fully transparent pixel gets a hidden value (white vs
        // the black model) and stays transparent.
        let mut image = Image::new_target_texture(3, 1, TextureFormat::Rgba8UnormSrgb, None);
        image.data.as_mut().unwrap().copy_from_slice(&[
            0, 0, 0, 255, // opaque black model
            10, 20, 30, 128, // partial alpha: untouched
            10, 20, 30, 0, // fully transparent: hidden value filled
        ]);
        fill_transparent_pixels(&mut image);
        assert_eq!(
            image.data.as_deref(),
            Some(&[0, 0, 0, 255, 10, 20, 30, 128, 255, 255, 255, 0][..])
        );

        // No transparent pixels at all: unchanged.
        let mut image = Image::new_target_texture(1, 1, TextureFormat::Rgba8UnormSrgb, None);
        image
            .data
            .as_mut()
            .unwrap()
            .copy_from_slice(&[10, 20, 30, 255]);
        fill_transparent_pixels(&mut image);
        assert_eq!(image.data.as_deref(), Some(&[10, 20, 30, 255][..]));
    }

    #[test]
    fn fill_all_transparent_image_with_magenta() {
        let mut image = Image::new_target_texture(1, 1, TextureFormat::Rgba8UnormSrgb, None);
        fill_transparent_pixels(&mut image);
        assert_eq!(image.data.as_deref(), Some(&[255, 0, 255, 0][..]));
    }

    #[test]
    fn fill_tie_on_mid_gray_prefers_magenta_in_rgba16float() {
        // Every candidate is equidistant from mid-gray, so the first
        // candidate (magenta) wins. Also covers f16 writing; alpha stays 0.
        for candidate in FILL_CANDIDATES {
            for component in candidate {
                assert!(
                    matches!(component, 0.0 | 0.5 | 1.0),
                    "palette component {component} not exactly representable in f16"
                );
            }
        }
        let gray = [0x3800u16, 0x3800, 0x3800, 0x3C00];
        let transparent = [0x0000u16, 0x0000, 0x0000, 0x0000];
        let bytes: Vec<u8> = [gray, transparent]
            .into_iter()
            .flatten()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut image = Image::new_target_texture(2, 1, TextureFormat::Rgba16Float, None);
        image.data.as_mut().unwrap().copy_from_slice(&bytes);
        fill_transparent_pixels(&mut image);
        let expected: Vec<u8> = [gray, [0x3C00u16, 0x0000, 0x3C00, 0x0000]]
            .into_iter()
            .flatten()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(image.data.as_deref(), Some(&expected[..]));
    }

    #[test]
    fn capture_waits_for_assets_bounds_and_pipelines() {
        use std::path::PathBuf;

        use crate::cli::{ModelPath, RenderPass, RenderSize, ViewAngle, ViewControl};

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>()
            .insert_resource(CliOptions {
                model: ModelPath {
                    dir: ".".into(),
                    file: "model.glb".into(),
                },
                output: Some(PathBuf::from("out.png")),
                overwrite: false,
                size: RenderSize::default(),
                resolution: None,
                view: ViewAngle::default(),
                light: None,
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
                helpers: false,
                list_parts: false,
                list_joints: false,
                poses: Vec::new(),
                ktx2: Ktx2Options::default(),
                passes: vec![RenderPass {
                    view: ViewAngle::default(),
                    light: None,
                    mode: RenderMode::Lit,
                    output: PathBuf::from("out.png"),
                }],
            })
            .add_plugins(CapturePlugin);

        let target = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::new_target_texture(
                1,
                1,
                TextureFormat::Rgba8UnormSrgb,
                None,
            ));
        app.insert_resource(CaptureTargets {
            rgba8: Some(target),
            rgba16f: None,
        });

        let mut screenshots = app.world_mut().query::<&Screenshot>();

        // Without ModelBounds and ModelAssetsLoaded, nothing is signalled or spawned.
        app.update();
        assert_eq!(app.world().resource::<PassGeneration>().0, 0);
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // With ModelBounds alone, still waits for ModelAssetsLoaded.
        app.insert_resource(ModelBounds {
            center: Vec3::ZERO,
            radius: 1.0,
        });
        app.update();
        assert_eq!(app.world().resource::<PassGeneration>().0, 0);
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // Once ModelAssetsLoaded is also present, PassGeneration advances, but still waits for pipelines.
        app.insert_resource(ModelAssetsLoaded);
        app.update();
        assert_eq!(app.world().resource::<PassGeneration>().0, 1);
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // Once ready_gen catches up, a single Screenshot entity is spawned.
        app.world()
            .resource::<CaptureReadiness>()
            .ready_gen
            .store(1, Ordering::Release);
        app.update();
        assert_eq!(screenshots.iter(app.world()).count(), 1);

        // Subsequent updates do not spawn duplicate Screenshot entities.
        app.update();
        assert_eq!(screenshots.iter(app.world()).count(), 1);
    }
}
