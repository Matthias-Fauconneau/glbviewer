//! A minimal glTF/GLB viewer: `glbviewer <path/to/model.glb>`.

use std::{
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, mpsc},
    time::Duration,
};

use glam::Vec2;
use notify::{EventKind, RecursiveMode, Watcher};
use ui::{
    Commands, Context, Event, EventContext, ImageView, Result as UiResult, Widget, int2, size,
};

mod controls;

use controls::ViewerState;
use glbviewer::{
    camera, cli, metadata,
    model::{self, LoadOptions},
    render,
    renderer::{LineVertex, VulkanRenderer},
};

struct ViewerWidget {
    renderer: VulkanRenderer,
    state: ViewerState,
    model_path: PathBuf,
    last_pointer: Option<int2>,
    press_pos: Option<int2>,
    reload_rx: mpsc::Receiver<()>,
    _watcher: Option<notify::RecommendedWatcher>,
}

impl ViewerWidget {
    fn center_camera_on_selection(&mut self) {
        let bounds = model::bounds_for_selection(
            &self.renderer.model().primitives,
            &self.state.selected_parts,
        );
        self.state.center_on_bounds(bounds);
    }

    fn build_helper_lines(&self) -> Vec<LineVertex> {
        if !self.state.show_helpers {
            return Vec::new();
        }
        let mut lines = Vec::new();
        let mut push_line = |a: [f32; 3], b: [f32; 3], color: [f32; 4]| {
            lines.push(LineVertex { position: a, color });
            lines.push(LineVertex { position: b, color });
        };

        // Coordinate axes (X=red, Y=green, Z=blue).
        let axis_len = self
            .state
            .bounds
            .map_or(1.0, |b| (b.radius * 0.6).max(0.25));
        push_line([0.0, 0.0, 0.0], [axis_len, 0.0, 0.0], [1.0, 0.2, 0.2, 1.0]);
        push_line([0.0, 0.0, 0.0], [0.0, axis_len, 0.0], [0.2, 1.0, 0.2, 1.0]);
        push_line([0.0, 0.0, 0.0], [0.0, 0.0, axis_len], [0.2, 0.5, 1.0, 1.0]);

        if let Some(meta) = &self.renderer.model().metadata {
            for (a, b) in metadata::box_edges(meta.bounds.min, meta.bounds.max) {
                push_line(a, b, [0.4, 0.8, 1.0, 1.0]);
            }
            for &idx in &self.state.selected_parts {
                if let Some(sm) = meta.submeshes.get(idx) {
                    for (a, b) in metadata::box_edges(sm.bounds.min, sm.bounds.max) {
                        push_line(a, b, [1.0, 0.8, 0.2, 1.0]);
                    }
                }
            }
        }
        lines
    }
}

impl Widget for ViewerWidget {
    fn paint(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        size: size,
        _offset: int2,
    ) -> UiResult {
        if size.x == 0 || size.y == 0 {
            return Ok(());
        }
        let aspect = size.x as f32 / size.y as f32;
        let view_mat = self.state.transform.view_matrix();
        let view_proj = self.state.projection.matrix(aspect) * view_mat;
        let msaa = camera::effective_msaa(self.state.mode, self.state.options.msaa);
        let clear_color = camera::clear_color_for_mode(self.state.mode);
        let world_y_scale = self.state.options.scale.unwrap_or(1.0);
        let helper_lines = self.build_helper_lines();

        self.renderer.render_to_view(
            context,
            commands,
            target,
            size.x,
            size.y,
            msaa,
            clear_color,
            self.state.mode,
            view_proj,
            view_mat,
            self.state.transform.translation,
            self.state.transform.rotation,
            self.state.options.light,
            self.state.options.world_light,
            self.state.options.lighting,
            world_y_scale,
            &self.state.selected_parts,
            self.state.wireframe,
            &helper_lines,
        )?;
        Ok(())
    }

    fn event(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        size: size,
        _event_context: &mut EventContext,
        event: &Event,
    ) -> UiResult<bool> {
        let mut need_paint = false;

        match event {
            Event::Trigger => {
                let mut changed = false;
                while self.reload_rx.try_recv().is_ok() {
                    changed = true;
                }
                if changed {
                    let load_options = LoadOptions::from(&self.state.options);
                    match model::load_model(&self.model_path, &load_options) {
                        Ok(loaded) => {
                            self.state.bounds = loaded.bounds;
                            self.state.selected_parts = loaded.selected_parts.clone();
                            self.renderer.upload_model(context, commands, loaded)?;
                            if let Some(b) = self.state.bounds {
                                camera::frame_model(
                                    &b,
                                    &mut self.state.transform,
                                    &mut self.state.projection,
                                    &mut self.state.zoom,
                                    Some(&self.state.options),
                                );
                            }
                            need_paint = true;
                        }
                        Err(err) => eprintln!("warning: reload failed: {err}"),
                    }
                }
            }
            Event::Key(ch) => {
                if *ch == '⇧' {
                    self.state.shift_held = !self.state.shift_held;
                } else if *ch == 'p' {
                    println!("{}", self.state.format_view_cli_args());
                } else {
                    let had_selection = !self.state.selected_parts.is_empty();
                    if self.state.handle_key(*ch) {
                        if had_selection && self.state.selected_parts.is_empty() {
                            self.center_camera_on_selection();
                        }
                        need_paint = true;
                    }
                }
            }
            Event::Button {
                position,
                button,
                state,
            } => {
                if *button == 0 {
                    if *state != 0 {
                        self.press_pos = Some(*position);
                        self.last_pointer = Some(*position);
                    } else {
                        if let Some(down) = self.press_pos.take() {
                            let dx = (position.x - down.x) as f32;
                            let dy = (position.y - down.y) as f32;
                            if dx * dx + dy * dy <= 9.0 && size.x > 0 && size.y > 0 {
                                // Click without drag: pick part under cursor.
                                let ndc_x = (position.x as f32 / size.x as f32) * 2.0 - 1.0;
                                let ndc_y = 1.0 - (position.y as f32 / size.y as f32) * 2.0;
                                let aspect = size.x as f32 / size.y as f32;
                                let inv_vp = (self.state.projection.matrix(aspect)
                                    * self.state.transform.view_matrix())
                                .inverse();
                                let near = inv_vp.project_point3(glam::Vec3::new(ndc_x, ndc_y, 0.0));
                                let far = inv_vp.project_point3(glam::Vec3::new(ndc_x, ndc_y, 1.0));
                                let dir = (far - near).normalize_or_zero();
                                if let Some(hit_idx) = metadata::pick_submesh(
                                    near,
                                    dir,
                                    &self.renderer.model().primitives,
                                ) {
                                    if self.state.selected_parts.contains(&hit_idx) {
                                        self.state.selected_parts.retain(|&i| i != hit_idx);
                                    } else {
                                        if !self.state.shift_held {
                                            self.state.selected_parts.clear();
                                        }
                                        self.state.selected_parts.push(hit_idx);
                                    }
                                    self.center_camera_on_selection();
                                    if let Some(meta) = &self.renderer.model().metadata
                                        && let Some(sm) = meta.submeshes.get(hit_idx)
                                    {
                                        metadata::print_submesh_line(sm);
                                    }
                                    need_paint = true;
                                }
                            }
                        }
                        self.last_pointer = None;
                    }
                } else if *state != 0 {
                    self.last_pointer = Some(*position);
                } else {
                    self.last_pointer = None;
                }
            }
            Event::Motion { position, buttons } => {
                let prev = self.last_pointer.replace(*position);
                if let Some(prev) = prev {
                    let delta = Vec2::new(
                        (position.x - prev.x) as f32,
                        (position.y - prev.y) as f32,
                    );
                    let left = (buttons & 1) != 0;
                    let right = (buttons & 2) != 0;
                    let middle = (buttons & 4) != 0;
                    let panning = right || middle || (left && self.state.shift_held);
                    if panning {
                        self.state
                            .pan_view(delta, Vec2::new(size.x as f32, size.y as f32));
                        need_paint = true;
                    } else if left {
                        self.state.orbit(delta);
                        need_paint = true;
                    }
                }
            }
            Event::Scroll(delta) => {
                // Wayland pointer::axis is negative when scrolling up.
                let lines = -(*delta as f32);
                if lines != 0.0 {
                    self.state.zoom_lines(lines);
                    need_paint = true;
                }
            }
            Event::Stale => need_paint = true,
            _ => {}
        }

        Ok(need_paint)
    }
}

fn run_worker() -> ExitCode {
    use std::io::{BufRead, Write};

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut renderer: Option<glbviewer::render::HeadlessRenderer> = None;

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(err) => {
                eprintln!("worker stdin error: {err}");
                return ExitCode::from(1);
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = (|| -> Result<usize, Box<dyn std::error::Error>> {
            let value: serde_json::Value = serde_json::from_str(trimmed)?;
            if value.get("quit").and_then(|v| v.as_bool()) == Some(true) {
                return Ok(usize::MAX);
            }
            let batches = value
                .get("batches")
                .and_then(|v| v.as_array())
                .ok_or("worker request missing 'batches' array")?;
            let mut count = 0usize;
            for batch in batches {
                let args = batch
                    .as_array()
                    .ok_or("each entry in 'batches' must be an array of strings")?;
                let os_args: Vec<std::ffi::OsString> = args
                    .iter()
                    .map(|item| {
                        item.as_str()
                            .map(std::ffi::OsString::from)
                            .ok_or("batch argument must be a string")
                    })
                    .collect::<Result<_, _>>()?;
                let options = cli::parse(os_args)?;
                let model_path = PathBuf::from(&options.model.dir).join(&options.model.file);
                let load_options = LoadOptions::from(&options);
                if let Some(ref mut hr) = renderer {
                    if count == 0 {
                        hr.reload(&model_path, &load_options)?;
                    }
                } else {
                    renderer = Some(glbviewer::render::HeadlessRenderer::load(
                        &model_path,
                        &load_options,
                    )?);
                }
                if let Some(ref mut hr) = renderer {
                    glbviewer::render::run_headless_on(hr, &options)?;
                }
                count += 1;
            }
            Ok(count)
        })();
        match resp {
            Ok(usize::MAX) => {
                let _ = writeln!(out, r#"{{"ok":true,"quit":true}}"#);
                let _ = out.flush();
                return ExitCode::SUCCESS;
            }
            Ok(count) => {
                let _ = writeln!(out, r#"{{"ok":true,"batches":{count}}}"#);
                let _ = out.flush();
            }
            Err(err) => {
                let msg = serde_json::json!({ "ok": false, "error": err.to_string() });
                let _ = writeln!(out, "{msg}");
                let _ = out.flush();
            }
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--worker")) {
        return run_worker();
    }
    let options = match cli::parse(std::env::args_os().skip(1)) {
        Ok(options) => options,
        Err(err) => {
            match &err {
                cli::CliError::Clap(clap_err) => {
                    let _ = clap_err.print();
                }
                _ => eprintln!("{err}"),
            }
            return ExitCode::from(err.exit_code());
        }
    };

    let save_render = !options.outputs.is_empty() || options.list_parts || options.list_joints;
    if save_render {
        if let Err(err) = render::run_headless(&options) {
            eprintln!("{err}");
            return ExitCode::from(1);
        }
        return ExitCode::SUCCESS;
    }

    let model_path = PathBuf::from(&options.model.dir).join(&options.model.file);
    let title = format!("glbviewer - {}", options.model.file);
    let trigger = match ui::new_trigger() {
        Ok(fd) => fd,
        Err(err) => {
            eprintln!("failed to create event trigger: {err}");
            return ExitCode::from(1);
        }
    };
    let trigger_clone = trigger
        .try_clone()
        .expect("clone eventfd trigger for file watcher");

    let (tx, rx) = mpsc::channel();
    let watch_path = model_path.clone();
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        if let Ok(ev) = res
            && matches!(ev.kind, EventKind::Modify(_) | EventKind::Create(_))
        {
            let _ = tx.send(());
            let _ = ui::trigger(&trigger_clone);
        }
    })
    .ok();
    if let Some(w) = watcher.as_mut() {
        let _ = w.watch(&watch_path, RecursiveMode::NonRecursive);
    }

    let res = ui::run_with_trigger(
        trigger,
        &title,
        Box::new(move |context, commands| {
            let load_options = LoadOptions::from(&options);
            let loaded = model::load_model(&model_path, &load_options)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            let state = ViewerState::new(
                options,
                loaded.bounds,
                loaded.selected_parts.clone(),
            );
            let renderer = VulkanRenderer::new(context, commands, loaded)?;
            // Give notify a tiny moment if needed; watcher stays alive inside widget.
            let _ = Duration::from_millis(0);
            Ok(Box::new(ViewerWidget {
                renderer,
                state,
                model_path,
                last_pointer: None,
                press_pos: None,
                reload_rx: rx,
                _watcher: watcher,
            }))
        }),
    );

    if let Err(err) = res {
        eprintln!("{err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
