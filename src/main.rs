//! A minimal glTF/GLB viewer: `glbviewer <path/to/model.glb>`.

use std::time::Duration;

mod albedo;
mod camera;
mod cli;
mod controls;
mod lighting;
mod metadata;
mod model;
mod normals;
mod render;
mod shadow;
mod texture_ext;
mod uv_grid;
mod world_y;

use bevy::{
    app::ScheduleRunnerPlugin,
    asset::io::AssetSourceId,
    pbr::wireframe::{WireframeConfig, WireframePlugin},
    prelude::*,
    render::{
        RenderPlugin,
        settings::{Backends, RenderCreation, WgpuSettings},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

fn main() -> AppExit {
    let options = match cli::parse(std::env::args_os().skip(1)) {
        Ok(options) => options,
        Err(err) => {
            match &err {
                cli::CliError::Clap(clap_err) => {
                    let _ = clap_err.print();
                }
                _ => eprintln!("{err}"),
            }
            return AppExit::from_code(err.exit_code());
        }
    };

    let save_render = options.output.is_some() || options.list_parts || options.list_joints;
    if save_render && std::env::var_os("XDG_RUNTIME_DIR").is_none() {
        // SAFETY: Called at the start of `main()` while the process is still
        // single-threaded, before `App::new()` or Bevy's thread pools start.
        unsafe {
            std::env::set_var("XDG_RUNTIME_DIR", std::env::temp_dir());
        }
    }
    let wireframe_enabled = options.wireframe;
    let model_dir = options.model.dir.clone();
    let model_file = options.model.file.clone();
    let mut app = App::new();
    app.insert_resource(options.mode)
        .insert_resource(options)
        // Must come before `AssetPlugin` (in `DefaultPlugins`) to replace its
        // default file reader.
        .register_asset_source(
            AssetSourceId::Default,
            texture_ext::asset_source(model_dir.clone()),
        );

    let default_plugins = DefaultPlugins
        .set(AssetPlugin {
            file_path: model_dir,
            watch_for_changes_override: Some(!save_render),
            ..default()
        })
        .set(RenderPlugin {
            render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                backends: Some(Backends::VULKAN),
                ..default()
            })),
            ..default()
        });
    if save_render {
        app.add_plugins(
            default_plugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
        app.add_plugins(render::CapturePlugin);
    } else {
        app.add_plugins(default_plugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: format!("glbviewer - {model_file}"),
                ..default()
            }),
            ..default()
        }));
    }
    app.add_plugins(WireframePlugin::default())
        .insert_resource(WireframeConfig {
            global: wireframe_enabled,
            default_color: Color::srgba(0.0, 0.0, 0.0, 0.55).into(),
            ..default()
        });

    app.add_plugins((
        model::ModelPlugin { file: model_file },
        metadata::MetadataPlugin,
        camera::CameraPlugin,
        lighting::LightingPlugin,
        controls::ControlsPlugin,
        normals::NormalsPlugin,
        uv_grid::UvGridPlugin,
        world_y::WorldYPlugin,
        albedo::AlbedoPlugin,
        shadow::ShadowPlugin,
    ));
    app.run()
}
