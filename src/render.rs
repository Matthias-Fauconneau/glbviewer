//! Offscreen rendering, image trimming, contrasting transparent fill, contact sheet
//! composition, and PNG / KTX2 / metadata file saving.

use std::{
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
};

use glam::Vec3;
use ui::vulkan::Context;
use vulkano::{
    command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage},
    sync::{self, GpuFuture},
};

use crate::{
    camera::{self, OrthographicProjection, PerspectiveProjection, Projection, Transform},
    cli::{CliOptions, LightAngle, Msaa, RenderMode, RenderSize, ViewAngle},
    metadata,
    model::{self, LoadOptions, LoadedModel, ModelBounds},
    renderer::{self, VulkanRenderer},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureFormat {
    Rgba8UnormSrgb,
    Rgba16Float,
    Rgba32Float,
}

#[derive(Debug, Clone)]
pub struct CapturedImage {
    pub width: u32,
    pub height: u32,
    pub format: CaptureFormat,
    pub data: Vec<u8>,
}

impl CapturedImage {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn bytes_per_pixel(&self) -> usize {
        match self.format {
            CaptureFormat::Rgba32Float => 16,
            CaptureFormat::Rgba16Float => 8,
            CaptureFormat::Rgba8UnormSrgb => 4,
        }
    }
}

pub struct SaveJob {
    pub image: CapturedImage,
    pub output: PathBuf,
    pub overwrite: bool,
    pub mode: RenderMode,
    pub skip_trim: bool,
}

/// Per-render camera, lighting, and shading options for [`HeadlessRenderer::render`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RenderOptions {
    pub size: RenderSize,
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub world_light: bool,
    pub lighting: crate::lighting::LightingSettings,
    pub mode: RenderMode,
    pub wireframe: bool,
    pub ortho: bool,
    pub ortho_grid: bool,
    pub fov: Option<f32>,
    pub scale: Option<f32>,
    pub target: Option<Vec3>,
    pub zoom: Option<f32>,
    pub msaa: Option<Msaa>,
    pub shared_view_scale: Option<camera::SharedViewScale>,
}

/// Result of a single [`HeadlessRenderer::render`] call.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub image: CapturedImage,
}

/// Stateful offscreen Vulkan renderer that keeps a model uploaded on the GPU
/// so callers can render multiple views, lighting angles, and modes without
/// reloading the model or recreating the Vulkan context.
pub struct HeadlessRenderer {
    context: Context,
    renderer: VulkanRenderer,
}

impl HeadlessRenderer {
    /// Loads a glTF/GLB model from `path` and uploads it to a new headless Vulkan context.
    pub fn load(
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let loaded = model::load_model(path.as_ref(), options)?;
        Self::from_loaded(loaded)
    }

    /// Uploads an already-loaded [`LoadedModel`] to a new headless Vulkan context.
    pub fn from_loaded(loaded: LoadedModel) -> Result<Self, Box<dyn std::error::Error>> {
        let (context, mut commands) = renderer::create_headless_context()?;
        let renderer = VulkanRenderer::new(&context, &mut commands, loaded)?;
        let init_cmd = commands.build()?;
        sync::now(context.device.clone())
            .then_execute(context.queue.clone(), init_cmd)?
            .then_signal_fence_and_flush()?
            .wait(None)?;
        Ok(Self { context, renderer })
    }

    /// Replaces the currently loaded model on the existing Vulkan context.
    pub fn upload_model(&mut self, loaded: LoadedModel) -> Result<(), Box<dyn std::error::Error>> {
        let mut commands = AutoCommandBufferBuilder::primary(
            self.context.command_buffer_allocator.clone(),
            self.context.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )?;
        self.renderer.upload_model(&self.context, &mut commands, loaded)?;
        let upload_cmd = commands.build()?;
        sync::now(self.context.device.clone())
            .then_execute(self.context.queue.clone(), upload_cmd)?
            .then_signal_fence_and_flush()?
            .wait(None)?;
        Ok(())
    }

    /// Loads a glTF/GLB model from `path` and replaces the model on the existing Vulkan context.
    pub fn reload(
        &mut self,
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let loaded = model::load_model(path.as_ref(), options)?;
        self.upload_model(loaded)
    }

    /// Returns the currently uploaded [`LoadedModel`].
    pub fn model(&self) -> &LoadedModel {
        self.renderer.model()
    }

    /// Returns the underlying headless Vulkan [`Context`].
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// Returns a mutable reference to the underlying [`VulkanRenderer`].
    pub fn renderer_mut(&mut self) -> &mut VulkanRenderer {
        &mut self.renderer
    }

    /// Renders the currently loaded model with the given camera, lighting, and shading options.
    pub fn render(
        &mut self,
        options: &RenderOptions,
    ) -> Result<RenderOutput, Box<dyn std::error::Error>> {
        let bounds = self.renderer.model().bounds.unwrap_or(ModelBounds {
            center: Vec3::ZERO,
            radius: 1.0,
        });
        let points = &self.renderer.model().points.0;
        let selected_parts = self.renderer.model().selected_parts.clone();
        let world_y_scale = options.scale.unwrap_or(1.0);
        let base_fov = camera::base_fov_from_deg(options.fov);

        let mut transform = Transform::default();
        let mut projection = if options.ortho {
            Projection::Orthographic(OrthographicProjection::default())
        } else {
            Projection::Perspective(PerspectiveProjection {
                fov: base_fov,
                ..Default::default()
            })
        };

        camera::reset_projection_zoom(&mut projection, base_fov);
        if !points.is_empty() && options.target.is_none() {
            camera::frame_camera_tight_fit_with_shared_scale(
                &bounds,
                points,
                &mut transform,
                &mut projection,
                options.view.camera_rotation(),
                options.size,
                options.scale,
                options.shared_view_scale,
            );
        } else {
            camera::frame_camera_for_rotation(
                &bounds,
                &mut transform,
                &mut projection,
                options.view.camera_rotation(),
                options.size,
                options.scale,
            );
        }
        camera::apply_target_and_zoom(
            &bounds,
            &mut transform,
            &mut projection,
            options.target,
            options.zoom,
            base_fov,
        );
        let (width, height) = (options.size.width, options.size.height);

        let aspect = width as f32 / height.max(1) as f32;
        let view_mat = transform.view_matrix();
        let view_proj = projection.matrix(aspect) * view_mat;
        let msaa = camera::effective_msaa(options.mode, options.msaa);

        let mut image = self.renderer.render_offscreen(
            &self.context,
            width,
            height,
            msaa,
            options.mode,
            view_proj,
            view_mat,
            transform.translation,
            transform.rotation,
            options.light,
            options.world_light,
            options.lighting,
            world_y_scale,
            &selected_parts,
            options.wireframe,
            &[],
        )?;

        if options.ortho && options.ortho_grid && image.format == CaptureFormat::Rgba8UnormSrgb {
            draw_ortho_grid_overlay(&mut image, &view_proj, &bounds, options.view);
        }

        Ok(RenderOutput { image })
    }
}

pub fn run_headless(options: &CliOptions) -> Result<(), Box<dyn std::error::Error>> {
    let model_path = PathBuf::from(&options.model.dir).join(&options.model.file);
    let load_options = LoadOptions::from(options);
    let loaded = model::load_model(&model_path, &load_options)?;

    if options.list_parts {
        if let Some(meta) = &loaded.metadata {
            metadata::print_metadata_summary(meta);
        } else {
            println!("No embedded ulam metadata found in this GLB.");
        }
        if options.outputs.is_empty() {
            return Ok(());
        }
    }

    if options.list_joints {
        if loaded.joints.is_empty() {
            println!("No skeleton joints found in this GLB.");
        } else {
            println!("Joints ({}):", loaded.joints.len());
            for (idx, j) in loaded.joints.iter().enumerate() {
                println!(
                    "  [{idx}] {} (parent: {})",
                    j.name.as_deref().unwrap_or("joint"),
                    j.parent_label
                );
            }
        }
        if options.outputs.is_empty() {
            return Ok(());
        }
    }

    let mut headless = HeadlessRenderer::from_loaded(loaded)?;
    run_headless_on(&mut headless, options)
}

/// Renders all passes described by `options` using an already-initialized [`HeadlessRenderer`].
/// Reused by both [`run_headless`] and persistent `--worker` mode.
pub fn run_headless_on(
    headless: &mut HeadlessRenderer,
    options: &CliOptions,
) -> Result<(), Box<dyn std::error::Error>> {

    let shared_view_scale = if options.scale.is_none() && options.target.is_none() {
        let mut rotations = Vec::new();
        for pass in &options.passes {
            let rotation = pass.view.camera_rotation();
            if !rotations.iter().any(|existing: &glam::Quat| existing.abs_diff_eq(rotation, 1e-5)) {
                rotations.push(rotation);
            }
        }
        let base_fov = camera::base_fov_from_deg(options.fov);
        camera::compute_shared_view_scale(
            &headless.model().points.0,
            &rotations,
            options.size,
            options.ortho,
            base_fov,
        )
    } else {
        None
    };

    let mut sheet_images: Vec<CapturedImage> = Vec::new();
    for pass in &options.passes {
        let render_opts = RenderOptions {
            size: options.size,
            view: pass.view,
            light: pass.light,
            world_light: options.world_light,
            lighting: options.lighting,
            mode: pass.mode,
            wireframe: options.wireframe,
            ortho: options.ortho,
            ortho_grid: options.ortho_grid,
            fov: options.fov,
            scale: options.scale,
            target: options.target,
            zoom: options.zoom,
            msaa: options.msaa,
            shared_view_scale,
        };
        let RenderOutput { image: captured } = headless.render(&render_opts)?;

        if options.sheet {
            let mut trimmed = trim_image(&captured);
            fill_transparent_pixels(&mut trimmed);
            sheet_images.push(trimmed);
        } else {
            for output in &pass.outputs {
                save_pass_output(&SaveJob {
                    image: captured.clone(),
                    output: output.clone(),
                    overwrite: options.overwrite,
                    mode: pass.mode,
                    skip_trim: options.no_trim,
                })?;
            }
        }
    }

    if options.sheet && !options.outputs.is_empty() {
        let sheet = compose_contact_sheet(&sheet_images);
        for output in &options.outputs {
            save_pass_output(&SaveJob {
                image: sheet.clone(),
                output: output.clone(),
                overwrite: options.overwrite,
                mode: RenderMode::Lit,
                skip_trim: true,
            })?;
        }
    }

    Ok(())
}

/// Draws a subtle 0.1-unit world-space grid with numeric labels onto an orthographic
/// `Rgba8UnormSrgb` capture using the exact camera `view_proj` matrix.
fn draw_ortho_grid_overlay(
    image: &mut CapturedImage,
    view_proj: &glam::Mat4,
    bounds: &ModelBounds,
    view: ViewAngle,
) {
    let w = image.width as i32;
    let h = image.height as i32;
    if w <= 0 || h <= 0 {
        return;
    }
    let step = 0.1_f32;
    let min = bounds.center - Vec3::splat(bounds.radius);
    let max = bounds.center + Vec3::splat(bounds.radius);
    let pad = 0.25_f32;

    let project = |p: Vec3| -> (f32, f32) {
        let clip = *view_proj * p.extend(1.0);
        let nx = clip.x / clip.w.max(1e-6);
        let ny = clip.y / clip.w.max(1e-6);
        ((nx * 0.5 + 0.5) * w as f32, (0.5 - ny * 0.5) * h as f32)
    };

    let blend_px = |img: &mut CapturedImage, x: i32, y: i32, r: u8, g: u8, b: u8, a: f32| {
        if x < 0 || y < 0 || x >= img.width as i32 || y >= img.height as i32 {
            return;
        }
        let idx = ((y as u32 * img.width + x as u32) * 4) as usize;
        let dst_a = img.data[idx + 3] as f32 / 255.0;
        let out_a = a + dst_a * (1.0 - a);
        if out_a <= 1e-6 {
            return;
        }
        let mix = |dst: u8, src: u8| -> u8 {
            ((src as f32 * a + dst as f32 * dst_a * (1.0 - a)) / out_a)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        img.data[idx] = mix(img.data[idx], r);
        img.data[idx + 1] = mix(img.data[idx + 1], g);
        img.data[idx + 2] = mix(img.data[idx + 2], b);
        img.data[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    };

    let draw_line = |img: &mut CapturedImage, p0: (f32, f32), p1: (f32, f32), is_axis: bool| {
        let (r, g, b, a) = if is_axis {
            (220, 70, 50, 0.72)
        } else {
            (90, 110, 130, 0.42)
        };
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        if steps <= 0 {
            return;
        }
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = (p0.0 + dx * t).round() as i32;
            let y = (p0.1 + dy * t).round() as i32;
            blend_px(img, x, y, r, g, b, a);
        }
    };

    let draw_label = |img: &mut CapturedImage, x0: i32, y0: i32, text: &str| {
        let mut cursor = x0;
        for ch in text.chars() {
            let glyph = bitmap_glyph_5x7(ch);
            for (row_idx, row) in glyph.iter().enumerate() {
                for col_idx in 0..5 {
                    if (row >> (4 - col_idx)) & 1 == 1 {
                        blend_px(img, cursor + col_idx, y0 + row_idx as i32, 24, 32, 42, 0.90);
                    }
                }
            }
            cursor += 6;
        }
    };

    let range_steps = |lo: f32, hi: f32| -> Vec<f32> {
        let start = ((lo - pad) / step).floor() as i32;
        let end = ((hi + pad) / step).ceil() as i32;
        (start..=end).map(|i| i as f32 * step).collect()
    };

    let forward = view.camera_rotation() * Vec3::NEG_Z;
    let use_z_horiz = forward.x.abs() >= forward.z.abs();

    // Horizontal lines (world Y ticks).
    for y in range_steps(min.y, max.y) {
        let p0 = if use_z_horiz {
            Vec3::new(bounds.center.x, y, min.z - pad)
        } else {
            Vec3::new(min.x - pad, y, bounds.center.z)
        };
        let p1 = if use_z_horiz {
            Vec3::new(bounds.center.x, y, max.z + pad)
        } else {
            Vec3::new(max.x + pad, y, bounds.center.z)
        };
        let s0 = project(p0);
        let s1 = project(p1);
        draw_line(image, s0, s1, y.abs() < 1e-4);
        let ly = s0.1.round() as i32 - 3;
        if ly >= 2 && ly + 8 < h {
            draw_label(image, 4, ly, &format!("{y:.1}"));
        }
    }

    // Vertical lines (world X or Z ticks depending on view orientation).
    if use_z_horiz {
        for z in range_steps(min.z, max.z) {
            let s0 = project(Vec3::new(bounds.center.x, min.y - pad, z));
            let s1 = project(Vec3::new(bounds.center.x, max.y + pad, z));
            draw_line(image, s0, s1, z.abs() < 1e-4);
            let lx = s0.0.round() as i32 - 12;
            if lx >= 32 && lx + 28 < w {
                draw_label(image, lx, h - 11, &format!("{z:.1}"));
            }
        }
    } else {
        for x in range_steps(min.x, max.x) {
            let s0 = project(Vec3::new(x, min.y - pad, bounds.center.z));
            let s1 = project(Vec3::new(x, max.y + pad, bounds.center.z));
            draw_line(image, s0, s1, x.abs() < 1e-4);
            let lx = s0.0.round() as i32 - 12;
            if lx >= 32 && lx + 28 < w {
                draw_label(image, lx, h - 11, &format!("{x:.1}"));
            }
        }
    }
}

fn bitmap_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        _ => [0; 7],
    }
}

/// Bounds `(x, y, width, height)` of the non-transparent pixels in a captured
/// image, or `None` when it has no visible pixels or invalid dimensions.
pub fn content_bounds(image: &CapturedImage) -> Option<(u32, u32, u32, u32)> {
    let (width, height) = (image.width, image.height);
    let data = image.data.as_slice();
    let is_opaque = |pixel: &[u8]| -> bool {
        match image.format {
            CaptureFormat::Rgba32Float => {
                pixel.len() == 16 && f32_bytes_to_f32(&pixel[12..16]) > 0.0
            }
            CaptureFormat::Rgba16Float => pixel.len() == 8 && f16_bytes_to_u16(&pixel[6..8]) > 0,
            CaptureFormat::Rgba8UnormSrgb => pixel.len() == 4 && pixel[3] > 0,
        }
    };
    let bytes_per_pixel = image.bytes_per_pixel();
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

/// Crops `image` to its [`content_bounds`].
pub fn trim_image(image: &CapturedImage) -> CapturedImage {
    let Some((x, y, width, height)) = content_bounds(image) else {
        return image.clone();
    };
    if x == 0 && y == 0 && width == image.width && height == image.height {
        return image.clone();
    }
    let bytes_per_pixel = image.bytes_per_pixel();
    let data = image.data.as_slice();
    let mut cropped_data = Vec::with_capacity((width * height) as usize * bytes_per_pixel);
    for row in y..y + height {
        let start = ((row * image.width + x) as usize) * bytes_per_pixel;
        cropped_data.extend_from_slice(&data[start..start + (width as usize) * bytes_per_pixel]);
    }
    CapturedImage {
        width,
        height,
        format: image.format,
        data: cropped_data,
    }
}

const FILL_CANDIDATES: [[f32; 3]; 14] = [
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [1.0, 0.5, 0.0],
    [0.5, 0.0, 1.0],
    [0.0, 1.0, 0.5],
    [1.0, 0.0, 0.5],
    [0.0, 0.5, 1.0],
    [0.5, 1.0, 0.0],
    [1.0, 1.0, 1.0],
    [0.0, 0.0, 0.0],
];

const FILL_EDGE_WEIGHT: f32 = 0.7;

pub fn fill_transparent_pixels(image: &mut CapturedImage) {
    let (width, height) = (image.width, image.height);
    let format = image.format;
    let bytes_per_pixel = image.bytes_per_pixel();
    if width == 0 || height == 0 {
        return;
    }
    let pixel_count = (width as usize) * (height as usize);
    let pixel_rgba = |data: &[u8], index: usize| -> [f32; 4] {
        let start = index * bytes_per_pixel;
        let pixel = &data[start..start + bytes_per_pixel];
        match format {
            CaptureFormat::Rgba32Float => [
                f32_bytes_to_f32(&pixel[0..4]),
                f32_bytes_to_f32(&pixel[4..8]),
                f32_bytes_to_f32(&pixel[8..12]),
                f32_bytes_to_f32(&pixel[12..16]),
            ],
            CaptureFormat::Rgba16Float => [
                f16_bytes_to_u16(&pixel[0..2]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[2..4]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[4..6]) as f32 / 65535.0,
                f16_bytes_to_u16(&pixel[6..8]) as f32 / 65535.0,
            ],
            CaptureFormat::Rgba8UnormSrgb => [
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
                pixel[3] as f32 / 255.0,
            ],
        }
    };
    let fill = {
        let data = image.data.as_slice();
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
                if score > best_score + 0.01 {
                    best_score = score;
                    best = *candidate;
                }
            }
            best
        }
    };
    let mut fill_pixel = [0u8; 16];
    match format {
        CaptureFormat::Rgba32Float => {
            for (index, component) in fill.iter().chain([&0.0]).enumerate() {
                fill_pixel[index * 4..index * 4 + 4].copy_from_slice(&component.to_le_bytes());
            }
        }
        CaptureFormat::Rgba16Float => {
            for (index, component) in fill.iter().chain([&0.0]).enumerate() {
                fill_pixel[index * 2..index * 2 + 2]
                    .copy_from_slice(&fill_component_to_f16_bits(*component).to_le_bytes());
            }
        }
        CaptureFormat::Rgba8UnormSrgb => {
            fill_pixel[0] = (fill[0] * 255.0).round() as u8;
            fill_pixel[1] = (fill[1] * 255.0).round() as u8;
            fill_pixel[2] = (fill[2] * 255.0).round() as u8;
            fill_pixel[3] = 0;
        }
    }
    for pixel in image.data.chunks_exact_mut(bytes_per_pixel) {
        let alpha_is_zero = match format {
            CaptureFormat::Rgba32Float => f32_bytes_to_f32(&pixel[12..16]) == 0.0,
            CaptureFormat::Rgba16Float => f16_bytes_to_u16(&pixel[6..8]) == 0,
            CaptureFormat::Rgba8UnormSrgb => pixel[3] == 0,
        };
        if alpha_is_zero {
            pixel.copy_from_slice(&fill_pixel[..bytes_per_pixel]);
        }
    }
}

fn fill_component_to_f16_bits(value: f32) -> u16 {
    match value {
        0.0 => 0x0000,
        0.5 => 0x3800,
        1.0 => 0x3C00,
        _ => panic!("fill component {value} is not an exactly representable f16 value"),
    }
}

pub fn compose_contact_sheet(images: &[CapturedImage]) -> CapturedImage {
    let n = images.len();
    if n == 0 {
        return CapturedImage {
            width: 1,
            height: 1,
            format: CaptureFormat::Rgba8UnormSrgb,
            data: vec![0, 0, 0, 0],
        };
    }
    let cols = (n as f32).sqrt().ceil() as u32;
    let rows = (n as u32).div_ceil(cols);
    let cell_w = images.iter().map(CapturedImage::width).max().unwrap_or(1);
    let cell_h = images.iter().map(CapturedImage::height).max().unwrap_or(1);
    let pad = 8u32;
    let total_w = cols * cell_w + (cols + 1) * pad;
    let total_h = rows * cell_h + (rows + 1) * pad;
    let mut canvas = vec![0u8; (total_w as usize) * (total_h as usize) * 4];

    for (idx, img) in images.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let dst_x0 = pad + col * (cell_w + pad) + (cell_w - img.width) / 2;
        let dst_y0 = pad + row * (cell_h + pad) + (cell_h - img.height) / 2;
        let src = img.data.as_slice();
        let bpp = img.bytes_per_pixel();
        for y in 0..img.height {
            for x in 0..img.width {
                let si = ((y * img.width + x) as usize) * bpp;
                let di = (((dst_y0 + y) * total_w + (dst_x0 + x)) as usize) * 4;
                match img.format {
                    CaptureFormat::Rgba32Float => {
                        let to_u8 = |b: &[u8]| -> u8 {
                            (f32_bytes_to_f32(b).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                        };
                        canvas[di] = to_u8(&src[si..si + 4]);
                        canvas[di + 1] = to_u8(&src[si + 4..si + 8]);
                        canvas[di + 2] = to_u8(&src[si + 8..si + 12]);
                        canvas[di + 3] = to_u8(&src[si + 12..si + 16]);
                    }
                    CaptureFormat::Rgba16Float => {
                        let to_u8 = |b: &[u8]| -> u8 {
                            let bits = u16::from_le_bytes([b[0], b[1]]);
                            let v = (f16_bytes_to_u16(&bits.to_le_bytes()) as f32) / 65535.0;
                            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                        };
                        canvas[di] = to_u8(&src[si..si + 2]);
                        canvas[di + 1] = to_u8(&src[si + 2..si + 4]);
                        canvas[di + 2] = to_u8(&src[si + 4..si + 6]);
                        canvas[di + 3] = to_u8(&src[si + 6..si + 8]);
                    }
                    CaptureFormat::Rgba8UnormSrgb => {
                        canvas[di..di + 4].copy_from_slice(&src[si..si + 4]);
                    }
                }
            }
        }
    }

    CapturedImage {
        width: total_w,
        height: total_h,
        format: CaptureFormat::Rgba8UnormSrgb,
        data: canvas,
    }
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

pub fn save_pass_output(job: &SaveJob) -> Result<(), Box<dyn std::error::Error>> {
    let mut image = if job.skip_trim {
        job.image.clone()
    } else {
        trim_image(&job.image)
    };
    let autolevel_depth = matches!(job.mode, RenderMode::Depth);
    if !autolevel_depth {
        fill_transparent_pixels(&mut image);
    }
    save_png(&image, &job.output, job.overwrite, autolevel_depth)?;
    Ok(())
}

fn save_png(
    image: &CapturedImage,
    path: &Path,
    overwrite: bool,
    autolevel_luma_alpha_8: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let dynamic = match image.format {
        CaptureFormat::Rgba32Float => {
            if autolevel_luma_alpha_8 {
                rgba32float_to_autolevel_luma_alpha8_dynamic(image)?
            } else {
                return Err("non-autolevel Rgba32Float PNG export is not supported".into());
            }
        }
        CaptureFormat::Rgba16Float => {
            if autolevel_luma_alpha_8 {
                rgba16float_to_autolevel_luma_alpha8_dynamic(image)?
            } else {
                rgba16float_to_dynamic(image)?
            }
        }
        CaptureFormat::Rgba8UnormSrgb => {
            let buf = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(
                image.width,
                image.height,
                image.data.clone(),
            )
            .ok_or("failed to build 8-bit RGBA image buffer")?;
            image::DynamicImage::ImageRgba8(buf)
        }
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

fn f32_bytes_to_f32(chunk: &[u8]) -> f32 {
    let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    if value.is_finite() { value } else { 0.0 }
}

fn rgba32float_data(image: &CapturedImage) -> Result<&[u8], Box<dyn std::error::Error>> {
    let expected_bytes = (image.width as usize) * (image.height as usize) * 16;
    if image.data.len() != expected_bytes {
        return Err(format!(
            "unexpected Rgba32Float byte length: got {}, expected {expected_bytes}",
            image.data.len()
        )
        .into());
    }
    Ok(&image.data)
}

fn rgba32float_to_autolevel_luma_alpha8_dynamic(
    image: &CapturedImage,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let data = rgba32float_data(image)?;
    let mut min_distance = f32::INFINITY;
    let mut max_distance = f32::NEG_INFINITY;

    for pixel in data.chunks_exact(16) {
        let alpha = f32_bytes_to_f32(&pixel[12..16]).clamp(0.0, 1.0);
        if (alpha * 255.0).round() as u8 == 0 {
            continue;
        }
        let distance = f32_bytes_to_f32(&pixel[0..4]);
        min_distance = min_distance.min(distance);
        max_distance = max_distance.max(distance);
    }

    let distance_range = max_distance - min_distance;
    let mut pixels = Vec::with_capacity((image.width as usize) * (image.height as usize) * 2);
    for pixel in data.chunks_exact(16) {
        let alpha = (f32_bytes_to_f32(&pixel[12..16]).clamp(0.0, 1.0) * 255.0).round() as u8;
        if alpha == 0 {
            pixels.push(0);
            pixels.push(0);
            continue;
        }
        let distance = f32_bytes_to_f32(&pixel[0..4]);
        let normalized = if distance_range > 0.0 {
            // Invert view-space distance so near maps to 255 and far maps to 0.
            ((max_distance - distance) / distance_range).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let luminance = (normalized * 255.0).round() as u8;
        pixels.push(luminance);
        pixels.push(alpha);
    }

    let buffer = image::ImageBuffer::<image::LumaA<u8>, Vec<u8>>::from_raw(
        image.width,
        image.height,
        pixels,
    )
    .ok_or("failed to build 8-bit grayscale+alpha image buffer")?;
    Ok(image::DynamicImage::ImageLumaA8(buffer))
}

fn rgba16float_data(image: &CapturedImage) -> Result<&[u8], Box<dyn std::error::Error>> {
    let expected_bytes = (image.width as usize) * (image.height as usize) * 8;
    if image.data.len() != expected_bytes {
        return Err(format!(
            "unexpected Rgba16Float byte length: got {}, expected {expected_bytes}",
            image.data.len()
        )
        .into());
    }
    Ok(&image.data)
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

fn rgba16float_to_dynamic(
    image: &CapturedImage,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let data = rgba16float_data(image)?;
    let mut pixels = Vec::with_capacity((image.width as usize) * (image.height as usize) * 4);
    for chunk in data.chunks_exact(2) {
        pixels.push(f16_bytes_to_u16(chunk));
    }
    let buffer =
        image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_raw(image.width, image.height, pixels)
            .ok_or("failed to build 16-bit RGBA image buffer")?;
    Ok(image::DynamicImage::ImageRgba16(buffer))
}

fn f16_bytes_to_f32(chunk: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
    let value = f16_to_f32(bits);
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn rgba16float_to_autolevel_luma_alpha8_dynamic(
    image: &CapturedImage,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let data = rgba16float_data(image)?;
    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;

    for pixel in data.chunks_exact(8) {
        let alpha = f16_bytes_to_f32(&pixel[6..8]);
        if (alpha * 255.0).round() as u8 == 0 {
            continue;
        }
        let depth = f16_bytes_to_f32(&pixel[0..2]);
        min_depth = min_depth.min(depth);
        max_depth = max_depth.max(depth);
    }

    let depth_range = max_depth - min_depth;
    let mut pixels = Vec::with_capacity((image.width as usize) * (image.height as usize) * 2);
    for pixel in data.chunks_exact(8) {
        let alpha = (f16_bytes_to_f32(&pixel[6..8]) * 255.0).round() as u8;
        if alpha == 0 {
            pixels.push(0);
            pixels.push(0);
            continue;
        }
        let depth = f16_bytes_to_f32(&pixel[0..2]);
        let normalized = if depth_range > 0.0 {
            ((depth - min_depth) / depth_range).clamp(0.0, 1.0)
        } else {
            depth
        };
        let luminance = (normalized * 255.0).round() as u8;
        pixels.push(luminance);
        pixels.push(alpha);
    }

    let buffer = image::ImageBuffer::<image::LumaA<u8>, Vec<u8>>::from_raw(
        image.width,
        image.height,
        pixels,
    )
    .ok_or("failed to build 8-bit grayscale+alpha image buffer")?;
    Ok(image::DynamicImage::ImageLumaA8(buffer))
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
        let f_exp = exp + 112;
        f32::from_bits((sign << 31) | (f_exp << 23) | (frac << 13))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        std::env::temp_dir().join(format!(
            "glbviewer-test-{name}-{}-{}.png",
            std::process::id(),
            now.as_nanos()
        ))
    }

    #[test]
    fn saves_transparent_png_and_refuses_to_overwrite() {
        let path = temp_path("save");
        let image = CapturedImage {
            width: 2,
            height: 2,
            format: CaptureFormat::Rgba8UnormSrgb,
            data: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0,
            ],
        };
        save_png(&image, &path, false, false).unwrap();
        assert!(path.exists());
        assert!(save_png(&image, &path, false, false).is_err());
        save_png(&image, &path, true, false).unwrap();
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_16bit_png_from_rgba16float() {
        let path = temp_path("save16");
        // (1.0, 0.5, 0.0, 1.0) in f16 LE: 0x3C00, 0x3800, 0x0000, 0x3C00
        let mut data = Vec::new();
        for bits in [0x3C00u16, 0x3800u16, 0x0000u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        let image = CapturedImage {
            width: 1,
            height: 1,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        save_png(&image, &path, false, false).unwrap();
        let decoded = image::open(&path).unwrap().to_rgba16();
        let px = decoded.get_pixel(0, 0).0;
        assert_eq!(px[0], 65535);
        assert!((px[1] as i32 - 32768).abs() <= 1);
        assert_eq!(px[2], 0);
        assert_eq!(px[3], 65535);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_autoleveled_8bit_luma_alpha_png_from_rgba16float() {
        let path = temp_path("depth-autolevel-luma-alpha8");
        let mut data = Vec::new();
        // Pixel 0: depth 0.25 (0x3400), alpha 1.0 (0x3C00) -> autoleveled to 0, alpha 255
        for bits in [0x3400u16, 0x3400u16, 0x3400u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        // Pixel 1: depth 0.50 (0x3800), alpha 1.0 (0x3C00) -> autoleveled to 128, alpha 255
        for bits in [0x3800u16, 0x3800u16, 0x3800u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        // Pixel 2: depth 0.75 (0x3A00), alpha 1.0 (0x3C00) -> autoleveled to 255, alpha 255
        for bits in [0x3A00u16, 0x3A00u16, 0x3A00u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        // Pixel 3: depth 1.0 (0x3C00), alpha 0.0 (0x0000) -> ignored for range, saved as [0, 0]
        for bits in [0x3C00u16, 0x3C00u16, 0x3C00u16, 0x0000u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        let image = CapturedImage {
            width: 4,
            height: 1,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        save_png(&image, &path, false, true).unwrap();
        let decoded = image::open(&path).unwrap().to_luma_alpha8();
        assert_eq!(decoded.get_pixel(0, 0).0, [0, 255]);
        assert_eq!(decoded.get_pixel(1, 0).0, [128, 255]);
        assert_eq!(decoded.get_pixel(2, 0).0, [255, 255]);
        assert_eq!(decoded.get_pixel(3, 0).0, [0, 0]);
        assert_eq!(
            image::open(&path).unwrap().color(),
            image::ColorType::La8
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_autoleveled_8bit_luma_alpha_png_from_rgba32float_distance() {
        let path = temp_path("depth-autolevel-rgba32float");
        let mut data = Vec::new();
        // Pixel 0: near distance 2.0, alpha 1.0 -> autoleveled to 255, alpha 255
        for value in [2.0f32, 2.0, 2.0, 1.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        // Pixel 1: mid distance 3.0, alpha 1.0 -> autoleveled to 128, alpha 255
        for value in [3.0f32, 3.0, 3.0, 1.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        // Pixel 2: far distance 4.0, alpha 1.0 -> autoleveled to 0, alpha 255
        for value in [4.0f32, 4.0, 4.0, 1.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        // Pixel 3: transparent pixel -> ignored for range, saved as [0, 0]
        for value in [100.0f32, 100.0, 100.0, 0.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let image = CapturedImage {
            width: 4,
            height: 1,
            format: CaptureFormat::Rgba32Float,
            data,
        };
        save_png(&image, &path, false, true).unwrap();
        let decoded = image::open(&path).unwrap().to_luma_alpha8();
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 255]);
        assert_eq!(decoded.get_pixel(1, 0).0, [128, 255]);
        assert_eq!(decoded.get_pixel(2, 0).0, [0, 255]);
        assert_eq!(decoded.get_pixel(3, 0).0, [0, 0]);
        assert_eq!(
            image::open(&path).unwrap().color(),
            image::ColorType::La8
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn autolevel_depth_handles_uniform_visible_depth() {
        let path = temp_path("depth-uniform-luma-alpha8");
        let mut data = Vec::new();
        // Both visible pixels have depth 0.50 (0x3800), alpha 1.0 (0x3C00)
        for _ in 0..2 {
            for bits in [0x3800u16, 0x3800u16, 0x3800u16, 0x3C00u16] {
                data.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let image = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        save_png(&image, &path, false, true).unwrap();
        let decoded = image::open(&path).unwrap().to_luma_alpha8();
        assert_eq!(decoded.get_pixel(0, 0).0, [128, 255]);
        assert_eq!(decoded.get_pixel(1, 0).0, [128, 255]);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn trim_crops_transparent_borders_and_adjusts_metadata() {
        let mut data = vec![0u8; 4 * 4 * 4];
        // Opaque pixel at (2, 1)
        let idx = (1 * 4 + 2) * 4;
        data[idx..idx + 4].copy_from_slice(&[255, 255, 255, 255]);
        let image = CapturedImage {
            width: 4,
            height: 4,
            format: CaptureFormat::Rgba8UnormSrgb,
            data,
        };
        let cropped = trim_image(&image);
        assert_eq!((cropped.width, cropped.height), (1, 1));
    }

    #[test]
    fn trim_uses_alpha_for_rgba16float() {
        let mut data = vec![0u8; 2 * 2 * 8];
        // Pixel (1, 1) has alpha = 1.0 (0x3C00)
        let idx = (1 * 2 + 1) * 8 + 6;
        data[idx..idx + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        let image = CapturedImage {
            width: 2,
            height: 2,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        let cropped = trim_image(&image);
        assert_eq!((cropped.width, cropped.height), (1, 1));
    }

    #[test]
    fn fill_contrasts_with_black_and_white_models() {
        // White visible pixel + transparent pixel -> should not pick white
        let mut white_img = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba8UnormSrgb,
            data: vec![255, 255, 255, 255, 0, 0, 0, 0],
        };
        fill_transparent_pixels(&mut white_img);
        assert_ne!(&white_img.data[4..7], &[255, 255, 255]);
        assert_eq!(white_img.data[7], 0);

        // Black visible pixel + transparent pixel -> should not pick black
        let mut black_img = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba8UnormSrgb,
            data: vec![0, 0, 0, 255, 0, 0, 0, 0],
        };
        fill_transparent_pixels(&mut black_img);
        assert_ne!(&black_img.data[4..7], &[0, 0, 0]);
        assert_eq!(black_img.data[7], 0);
    }

    #[test]
    fn fill_all_transparent_image_with_magenta() {
        let mut img = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba8UnormSrgb,
            data: vec![0, 0, 0, 0, 0, 0, 0, 0],
        };
        fill_transparent_pixels(&mut img);
        assert_eq!(&img.data[0..4], &[255, 0, 255, 0]);
    }

    #[test]
    fn fill_tie_on_mid_gray_prefers_magenta_in_rgba16float() {
        let mut data = Vec::new();
        // (0.5, 0.5, 0.5, 1.0)
        for bits in [0x3800u16, 0x3800u16, 0x3800u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        // transparent pixel
        data.extend_from_slice(&[0u8; 8]);
        let mut img = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        fill_transparent_pixels(&mut img);
        let r = u16::from_le_bytes([img.data[8], img.data[9]]);
        let g = u16::from_le_bytes([img.data[10], img.data[11]]);
        let b = u16::from_le_bytes([img.data[12], img.data[13]]);
        let a = u16::from_le_bytes([img.data[14], img.data[15]]);
        assert_eq!((r, g, b, a), (0x3C00, 0x0000, 0x3C00, 0x0000));
    }
}
