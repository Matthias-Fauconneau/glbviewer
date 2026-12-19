//! Offscreen rendering, image trimming, contrasting transparent fill, contact sheet
//! composition, and PNG / KTX2 / metadata file saving.

use std::{
    fs::{self, OpenOptions},
    io::Write,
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
    cli::{
        CliOptions, Ktx2MipmapFilter, Ktx2Options, LightAngle, Msaa, RenderMode, RenderSize,
        ViewAngle,
    },
    metadata,
    model::{self, LoadOptions, LoadedModel, ModelBounds},
    renderer::{self, VulkanRenderer},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureFormat {
    Rgba8UnormSrgb,
    Rgba16Float,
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
            CaptureFormat::Rgba16Float => 8,
            CaptureFormat::Rgba8UnormSrgb => 4,
        }
    }
}

/// Camera geometry metadata written as JSON alongside `--resolution` renders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderMetadata {
    pub width: u32,
    pub height: u32,
    pub base_resolution: u32,
    pub center_offset_px: [f32; 2],
}

pub struct SaveJob {
    pub image: CapturedImage,
    pub output: PathBuf,
    pub overwrite: bool,
    pub mode: RenderMode,
    pub ktx2: Ktx2Options,
    pub meta: Option<RenderMetadata>,
    pub skip_trim: bool,
}

/// Per-render camera, lighting, and shading options for [`HeadlessRenderer::render`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RenderOptions {
    pub size: RenderSize,
    pub resolution: Option<u32>,
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub lighting: crate::lighting::LightingSettings,
    pub mode: RenderMode,
    pub wireframe: bool,
    pub ortho: bool,
    pub fov: Option<f32>,
    pub scale: Option<f32>,
    pub target: Option<Vec3>,
    pub zoom: Option<f32>,
    pub msaa: Option<Msaa>,
}

/// Result of a single [`HeadlessRenderer::render`] call.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub image: CapturedImage,
    pub metadata: Option<RenderMetadata>,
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

        let (width, height, metadata) = if let Some(base_res) = options.resolution {
            let fit = camera::compute_ortho_fit(
                points,
                options.view.camera_rotation(),
                base_res,
                options.scale,
            );
            camera::frame_camera_for_ortho_fit(
                &bounds,
                &mut transform,
                &mut projection,
                options.view.camera_rotation(),
                &fit,
            );
            (
                fit.width,
                fit.height,
                Some(RenderMetadata {
                    width: fit.width,
                    height: fit.height,
                    base_resolution: fit.base_resolution,
                    center_offset_px: fit.center_offset_px,
                }),
            )
        } else {
            camera::reset_projection_zoom(&mut projection, base_fov);
            if !points.is_empty() && options.target.is_none() {
                camera::frame_camera_tight_fit(
                    &bounds,
                    points,
                    &mut transform,
                    &mut projection,
                    options.view.camera_rotation(),
                    options.size,
                    options.scale,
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
            (options.size.width, options.size.height, None)
        };

        let aspect = width as f32 / height.max(1) as f32;
        let view_mat = transform.view_matrix();
        let view_proj = projection.matrix(aspect) * view_mat;
        let msaa = camera::effective_msaa(options.mode, options.msaa);

        let image = self.renderer.render_offscreen(
            &self.context,
            width,
            height,
            msaa,
            options.mode,
            view_proj,
            view_mat,
            transform.translation,
            options.light,
            options.lighting,
            world_y_scale,
            &selected_parts,
            options.wireframe,
            &[],
        )?;

        Ok(RenderOutput { image, metadata })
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
        if options.output.is_none() {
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
        if options.output.is_none() {
            return Ok(());
        }
    }

    let mut headless = HeadlessRenderer::from_loaded(loaded)?;

    let mut sheet_images: Vec<CapturedImage> = Vec::new();
    for pass in &options.passes {
        let render_opts = RenderOptions {
            size: options.size,
            resolution: options.resolution,
            view: pass.view,
            light: pass.light,
            lighting: options.lighting,
            mode: pass.mode,
            wireframe: options.wireframe,
            ortho: options.ortho,
            fov: options.fov,
            scale: options.scale,
            target: options.target,
            zoom: options.zoom,
            msaa: options.msaa,
        };
        let RenderOutput {
            image: captured,
            metadata: current_meta,
        } = headless.render(&render_opts)?;

        if options.sheet {
            let (mut trimmed, _) = trim_image(&captured, current_meta);
            fill_transparent_pixels(&mut trimmed);
            sheet_images.push(trimmed);
        } else {
            save_pass_output(&SaveJob {
                image: captured,
                output: pass.output.clone(),
                overwrite: options.overwrite,
                mode: pass.mode,
                ktx2: options.ktx2.clone(),
                meta: current_meta,
                skip_trim: false,
            })?;
        }
    }

    if options.sheet
        && let Some(out) = &options.output
    {
        let sheet = compose_contact_sheet(&sheet_images);
        save_pass_output(&SaveJob {
            image: sheet,
            output: out.clone(),
            overwrite: options.overwrite,
            mode: RenderMode::Lit,
            ktx2: options.ktx2.clone(),
            meta: None,
            skip_trim: true,
        })?;
    }

    Ok(())
}

/// Bounds `(x, y, width, height)` of the non-transparent pixels in a captured
/// image, or `None` when it has no visible pixels or invalid dimensions.
pub fn content_bounds(image: &CapturedImage) -> Option<(u32, u32, u32, u32)> {
    let (width, height) = (image.width, image.height);
    let data = image.data.as_slice();
    let is_opaque = |pixel: &[u8]| -> bool {
        if image.format == CaptureFormat::Rgba16Float {
            pixel.len() == 8 && f16_bytes_to_u16(&pixel[6..8]) > 0
        } else {
            pixel.len() == 4 && pixel[3] > 0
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

/// Crops `image` to its [`content_bounds`], adjusting any `--resolution`
/// metadata so it still describes the (smaller) image geometry.
pub fn trim_image(
    image: &CapturedImage,
    meta: Option<RenderMetadata>,
) -> (CapturedImage, Option<RenderMetadata>) {
    let Some((x, y, width, height)) = content_bounds(image) else {
        return (image.clone(), meta);
    };
    if x == 0 && y == 0 && width == image.width && height == image.height {
        return (image.clone(), meta);
    }
    let bytes_per_pixel = image.bytes_per_pixel();
    let data = image.data.as_slice();
    let mut cropped_data = Vec::with_capacity((width * height) as usize * bytes_per_pixel);
    for row in y..y + height {
        let start = ((row * image.width + x) as usize) * bytes_per_pixel;
        cropped_data.extend_from_slice(&data[start..start + (width as usize) * bytes_per_pixel]);
    }
    let cropped = CapturedImage {
        width,
        height,
        format: image.format,
        data: cropped_data,
    };
    let meta = meta.map(|mut meta| {
        meta.center_offset_px[0] += x as f32 + width as f32 / 2. - image.width as f32 / 2.;
        meta.center_offset_px[1] += y as f32 + height as f32 / 2. - image.height as f32 / 2.;
        meta.width = width;
        meta.height = height;
        meta
    });
    (cropped, meta)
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
    let is16 = image.format == CaptureFormat::Rgba16Float;
    let bytes_per_pixel = image.bytes_per_pixel();
    if width == 0 || height == 0 {
        return;
    }
    let pixel_count = (width as usize) * (height as usize);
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
    for pixel in image.data.chunks_exact_mut(bytes_per_pixel) {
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
        let is_f16 = img.format == CaptureFormat::Rgba16Float;
        let bpp = img.bytes_per_pixel();
        for y in 0..img.height {
            for x in 0..img.width {
                let si = ((y * img.width + x) as usize) * bpp;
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
        save_png(&image, &job.output, job.overwrite, matches!(job.mode, RenderMode::WorldY | RenderMode::Depth))?;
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
    image: &CapturedImage,
    path: &Path,
    overwrite: bool,
    mode: RenderMode,
    ktx2_opts: &Ktx2Options,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = image.width;
    let height = image.height;
    let (owned_bytes, format, color_space, alpha, stride) =
        if image.format == CaptureFormat::Rgba16Float {
            let data = rgba16float_data(image)?;
            if matches!(mode, RenderMode::WorldY | RenderMode::Depth) {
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
                    width * 2,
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
                    width * 8,
                )
            }
        } else {
            let is_srgb = !matches!(
                mode,
                RenderMode::Normals | RenderMode::ViewNormals | RenderMode::WorldY | RenderMode::Depth | RenderMode::Shadow
            );
            (
                image.data.clone(),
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
                width * 4,
            )
        };

    let format_str = ktx2_opts.format.as_deref().unwrap_or(match mode {
        RenderMode::Albedo | RenderMode::Lit | RenderMode::UvGrid | RenderMode::Clay => "intel_bc7",
        RenderMode::Normals | RenderMode::ViewNormals => "bc5",
        RenderMode::WorldY | RenderMode::Depth | RenderMode::Shadow => "bc4",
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
    image: &CapturedImage,
    path: &Path,
    overwrite: bool,
    grayscale_16: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let dynamic = if image.format == CaptureFormat::Rgba16Float {
        if grayscale_16 {
            rgba16float_to_luma16_dynamic(image)?
        } else {
            rgba16float_to_dynamic(image)?
        }
    } else {
        let buf = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(
            image.width,
            image.height,
            image.data.clone(),
        )
        .ok_or("failed to build 8-bit RGBA image buffer")?;
        image::DynamicImage::ImageRgba8(buf)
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

fn rgba16float_to_luma16_dynamic(
    image: &CapturedImage,
) -> Result<image::DynamicImage, Box<dyn std::error::Error>> {
    let data = rgba16float_data(image)?;
    let mut pixels = Vec::with_capacity((image.width as usize) * (image.height as usize));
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
        image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(image.width, image.height, pixels)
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
    fn saves_16bit_grayscale_png_from_rgba16float() {
        let path = temp_path("gray16");
        let mut data = Vec::new();
        for bits in [0x3800u16, 0x3800u16, 0x3800u16, 0x3C00u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        for bits in [0x3C00u16, 0x3C00u16, 0x3C00u16, 0x0000u16] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        let image = CapturedImage {
            width: 2,
            height: 1,
            format: CaptureFormat::Rgba16Float,
            data,
        };
        save_png(&image, &path, false, true).unwrap();
        let decoded = image::open(&path).unwrap().to_luma16();
        assert!((decoded.get_pixel(0, 0).0[0] as i32 - 32768).abs() <= 1);
        assert_eq!(decoded.get_pixel(1, 0).0[0], 0);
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
        let meta = RenderMetadata {
            width: 4,
            height: 4,
            base_resolution: 4,
            center_offset_px: [0.0, 0.0],
        };
        let (cropped, meta) = trim_image(&image, Some(meta));
        assert_eq!((cropped.width, cropped.height), (1, 1));
        let meta = meta.unwrap();
        assert_eq!((meta.width, meta.height), (1, 1));
        assert!((meta.center_offset_px[0] - 0.5).abs() < 1e-5);
        assert!((meta.center_offset_px[1] - (-0.5)).abs() < 1e-5);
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
        let (cropped, _) = trim_image(&image, None);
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
