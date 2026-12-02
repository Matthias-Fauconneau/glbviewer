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
        render_resource::PipelineCache,
        view::window::screenshot::{Screenshot, ScreenshotCaptured},
    },
};

use crate::{
    camera::{self, CaptureTarget},
    cli::CliOptions,
    lighting,
    model::{ModelAssetsLoaded, ModelBounds},
};

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        let readiness = CaptureReadiness::default();
        app.insert_resource(readiness.clone()).add_systems(
            Update,
            request_capture
                .after(camera::frame_model)
                .after(lighting::fit_shadows),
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
    commands
        .spawn(Screenshot::image(target.expect("checked above").0.clone()))
        .observe(
            move |event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| match save_png(
                &event.image,
                &path,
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

fn save_png(image: &Image, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let dynamic = image.clone().try_into_dynamic()?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    if let Err(err) = dynamic.write_to(&mut file, image::ImageFormat::Png) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(Box::new(err));
    }
    Ok(())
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

        save_png(&image, &path).unwrap();
        let saved = image::open(&path).unwrap().to_rgba8();
        assert_eq!(saved.get_pixel(0, 0).0, [10, 20, 30, 0]);
        assert!(save_png(&image, &path).is_err());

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
                view_control: ViewControl::default(),
                uv_grid: false,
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
        app.insert_resource(ModelBounds { radius: 1.0 });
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
