//! One-shot offscreen rendering and PNG output.

use std::{
    fs::{self, OpenOptions},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use bevy::{
    app::AppExit,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        render_resource::{PipelineCache, TextureFormat},
        view::window::screenshot::{Screenshot, ScreenshotCaptured},
    },
};

use crate::{
    albedo::AlbedoSyncSet,
    camera::{self, CameraSyncSet, CaptureTarget},
    cli::CliOptions,
    lighting,
    model::{ModelAssetsLoaded, ModelBounds},
    normals::NormalsSyncSet,
    shadow::ShadowSyncSet,
    world_y::WorldYSyncSet,
};

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        let readiness = CaptureReadiness::default();
        app.insert_resource(readiness.clone()).add_systems(
            Update,
            request_capture
                .after(camera::frame_model)
                .after(CameraSyncSet)
                .after(lighting::fit_shadows)
                .after(NormalsSyncSet)
                .after(WorldYSyncSet)
                .after(AlbedoSyncSet)
                .after(ShadowSyncSet),
        );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(readiness)
                .add_systems(Render, check_pipelines_ready.in_set(RenderSystems::Cleanup));
        }
    }
}

/// Shared readiness flags between the main world and the render world.
#[derive(Resource, Default, Clone)]
struct CaptureReadiness {
    /// Set by the main world once assets, bounds, camera framing, and lighting
    /// are ready for extraction.
    model_ready: Arc<AtomicBool>,
    /// Set by the render world once all queued pipelines have finished compiling
    /// after `model_ready` became true.
    pipelines_ready: Arc<AtomicBool>,
}

fn check_pipelines_ready(pipeline_cache: Res<PipelineCache>, readiness: Res<CaptureReadiness>) {
    if readiness.model_ready.load(Ordering::Acquire)
        && pipeline_cache.waiting_pipelines().next().is_none()
    {
        readiness.pipelines_ready.store(true, Ordering::Release);
    }
}

fn request_capture(
    mut commands: Commands,
    options: Res<CliOptions>,
    target: Option<Res<CaptureTarget>>,
    bounds: Option<Res<ModelBounds>>,
    assets_loaded: Option<Res<ModelAssetsLoaded>>,
    readiness: Res<CaptureReadiness>,
    mut requested: Local<bool>,
) {
    if *requested
        || options.output.is_none()
        || target.is_none()
        || bounds.is_none()
        || assets_loaded.is_none()
    {
        return;
    }

    // Signal the render world that the framed model and all its asset
    // dependencies are ready to be extracted.
    readiness.model_ready.store(true, Ordering::Release);

    // Wait until the render world confirms all pipelines for the extracted
    // scene have finished compiling.
    if !readiness.pipelines_ready.load(Ordering::Acquire) {
        return;
    }
    *requested = true;

    let path = options.output.clone().expect("checked above");
    let grayscale_16 = options.mode == crate::cli::RenderMode::WorldY;
    commands
        .spawn(Screenshot::image(target.expect("checked above").0.clone()))
        .observe(
            move |event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| match save_png(
                &event.image,
                &path,
                grayscale_16,
            ) {
                Ok(()) => {
                    info!("Saved render to {}", path.display());
                    exit.write(AppExit::Success);
                }
                Err(err) => {
                    eprintln!("error: cannot save render to {}: {err}", path.display());
                    exit.write(AppExit::error());
                }
            },
        );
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

        use crate::cli::{ModelPath, RenderSize, ViewAngle, ViewControl};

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
                view: ViewAngle::default(),
                light: None,
                view_control: ViewControl::default(),
                mode: crate::cli::RenderMode::default(),
                ortho: false,
                scale: None,
                msaa: None,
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
        app.insert_resource(CaptureTarget(target));

        let mut screenshots = app.world_mut().query::<&Screenshot>();

        // Without ModelBounds and ModelAssetsLoaded, nothing is signalled or spawned.
        app.update();
        assert!(!app.world().resource::<CaptureReadiness>().model_ready.load(Ordering::Acquire));
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // With ModelBounds alone, still waits for ModelAssetsLoaded.
        app.insert_resource(ModelBounds {
            center: Vec3::ZERO,
            radius: 1.0,
        });
        app.update();
        assert!(!app.world().resource::<CaptureReadiness>().model_ready.load(Ordering::Acquire));
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // Once ModelAssetsLoaded is also present, model_ready is set, but still waits for pipelines.
        app.insert_resource(ModelAssetsLoaded);
        app.update();
        assert!(app.world().resource::<CaptureReadiness>().model_ready.load(Ordering::Acquire));
        assert_eq!(screenshots.iter(app.world()).count(), 0);

        // Once pipelines_ready is set, a single Screenshot entity is spawned.
        app.world()
            .resource::<CaptureReadiness>()
            .pipelines_ready
            .store(true, Ordering::Release);
        app.update();
        assert_eq!(screenshots.iter(app.world()).count(), 1);

        // Subsequent updates do not spawn duplicate Screenshot entities.
        app.update();
        assert_eq!(screenshots.iter(app.world()).count(), 1);
    }
}
