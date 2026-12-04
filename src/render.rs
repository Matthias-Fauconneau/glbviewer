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
    mode: RenderMode,
    ktx2: Ktx2Options,
    meta: Option<RenderMetadata>,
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
            camera::frame_camera_for_rotation(
                &bounds,
                transform,
                projection,
                pass.view.camera_rotation(),
                options.size,
                options.scale,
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
    commands
        .spawn(Screenshot::image(target))
        .observe(
            move |event: On<ScreenshotCaptured>,
                  mut state: ResMut<CaptureState>,
                  pool: Res<SavePool>| {
                pool.submit(SaveJob {
                    image: event.image.clone(),
                    output: pass.output.clone(),
                    mode: pass.mode,
                    ktx2: ktx2.clone(),
                    meta: current_meta,
                });
                if pass_index + 1 < total_passes {
                    state.index = pass_index + 1;
                    state.phase = CapturePhase::NeedsPrepare;
                } else {
                    state.phase = CapturePhase::WaitingForSaves;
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

fn save_pass_output(job: &SaveJob) -> Result<(), Box<dyn std::error::Error>> {
    let is_ktx2 = job
        .output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ktx2"));
    if is_ktx2 {
        save_ktx2(&job.image, &job.output, job.mode, &job.ktx2)?;
    } else {
        save_png(&job.image, &job.output, job.mode == RenderMode::WorldY)?;
    }
    if let Some(meta) = job.meta {
        save_metadata(&meta, &job.output.with_extension("json"))?;
    }
    Ok(())
}

fn save_metadata(
    meta: &RenderMetadata,
    path: &Path,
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
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, &json)?;
    Ok(())
}

fn save_ktx2(
    image: &Image,
    path: &Path,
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
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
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
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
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

        save_png(&image, &path, false).unwrap();
        let saved = image::open(&path).unwrap().to_rgba8();
        assert_eq!(saved.get_pixel(0, 0).0, [10, 20, 30, 0]);
        assert!(save_png(&image, &path, false).is_err());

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

        save_png(&image, &path, false).unwrap();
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

        save_png(&image, &path, true).unwrap();
        let decoded = image::open(&path).unwrap();
        assert_eq!(decoded.color(), image::ColorType::L16);
        let luma16 = decoded.to_luma16();
        assert_eq!(luma16.get_pixel(0, 0).0, [32768]);
        assert_eq!(luma16.get_pixel(1, 0).0, [0]);

        fs::remove_file(path).unwrap();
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
                size: RenderSize::default(),
                resolution: None,
                view: ViewAngle::default(),
                light: None,
                view_control: ViewControl::default(),
                mode: RenderMode::default(),
                ortho: false,
                scale: None,
                msaa: None,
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
