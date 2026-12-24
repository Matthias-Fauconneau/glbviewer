//! Vulkano rendering pipelines, GPU resource management, and offscreen/onscreen drawing.

use std::{collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use ui::vulkan::{
    BufferContents, BufferUsage, Commands, Context, DescriptorBufferInfo, DescriptorImageInfo,
    Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView, Subbuffer, Vertex,
    WriteDescriptorSet, default, from_iter, from_slice,
};
use vulkano::{
    VulkanLibrary,
    buffer::{Buffer, BufferCreateInfo, IndexBuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferToImageInfo, CopyImageToBufferInfo,
        RenderingAttachmentInfo, RenderingAttachmentResolveInfo, RenderingInfo,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet,
        allocator::StandardDescriptorSetAllocator,
    },
    device::{
        Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags,
        physical::PhysicalDeviceType,
    },
    image::{
        ImageAspects, ImageLayout, ImageSubresourceRange, SampleCount,
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode},
        view::ImageViewCreateInfo,
    },
    instance::{Instance, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        DynamicState, GraphicsPipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{
                AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState,
            },
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::{InputAssemblyState, PrimitiveTopology},
            multisample::MultisampleState,
            rasterization::{CullMode, DepthBiasState, FrontFace, PolygonMode, RasterizationState},
            subpass::PipelineRenderingCreateInfo,
            vertex_input::{VertexDefinition, VertexInputState},
            viewport::Viewport,
        },
    },
    render_pass::{AttachmentLoadOp, AttachmentStoreOp},
    shader::ShaderModule,
    sync::{self, GpuFuture},
};

use crate::{
    camera,
    cli::{LightAngle, Msaa, RenderMode},
    lighting,
    model::{AlphaMode, LoadedModel, TextureData},
    render::{CaptureFormat, CapturedImage},
    uv_grid::{UV_GRID_SIZE, generate_uv_grid_pixels},
};

const SHADOW_MAP_SIZE: u32 = 2048;

macro_rules! shader {
    ($name:ident) => {
        pub mod $name {
            use std::sync::Arc;
            use vulkano::{
                VulkanError,
                device::Device,
                shader::ShaderModule,
            };
            vulkano_spirv::shader!($name);

            pub fn load(device: &Arc<Device>) -> Result<Arc<ShaderModule>, VulkanError> {
                unsafe extern "C" {
                    #[link_name = concat!(concat!("_binary_", stringify!($name)), "_spv_start")]
                    static START: [u8; 1];
                    #[link_name = concat!(concat!("_binary_", stringify!($name)), "_spv_end")]
                    static END: [u8; 1];
                }
                unsafe {
                    let words: Vec<u32> = bytemuck::allocation::pod_collect_to_vec(
                        std::slice::from_ptr_range(&START..&END),
                    );
                    ShaderModule::new(device, &vulkano::shader::ShaderModuleCreateInfo::new(&words))
                }
            }
        }
    };
}

shader!(shadow);
shader!(mesh);
shader!(lines);
shader!(bloom);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BloomUniforms {
    texel_size_and_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct MeshVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
    #[format(R32G32B32_SFLOAT)]
    pub normal: [f32; 3],
    #[format(R32G32_SFLOAT)]
    pub uv: [f32; 2],
    #[format(R32G32B32A32_SFLOAT)]
    pub color: [f32; 4],
    #[format(R32G32B32A32_SFLOAT)]
    pub tangent: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct LineVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
    #[format(R32G32B32A32_SFLOAT)]
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowUniforms {
    light_vp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    mask_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    light_vp: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive_and_cutoff: [f32; 4],
    light_dir_and_ambient: [f32; 4],
    camera_pos_and_y_scale: [f32; 4],
    pbr_params: [f32; 4],
    sheen_params: [f32; 4],
    anisotropy_params: [f32; 4],
    optical_params: [f32; 4],
    attenuation_params: [f32; 4],
    iridescence_params: [f32; 4],
    lighting_params: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
}

pub fn create_headless_context() -> Result<(Context, Commands), Box<dyn std::error::Error>> {
    let vulkan = unsafe { VulkanLibrary::new() }?;
    let instance = Instance::new(
        &vulkan,
        &InstanceCreateInfo {
            enabled_layers: if cfg!(debug_assertions) {
                &["VK_LAYER_KHRONOS_validation"]
            } else {
                &[]
            },
            ..default()
        },
    )?;

    let mut candidates: Vec<_> = instance
        .enumerate_physical_devices()?
        .into_iter()
        .filter_map(|p| {
            let priority = match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                _ => 4,
            };
            let (i, _) = p
                .queue_family_properties()
                .iter()
                .enumerate()
                .find(|&(_, q)| q.queue_flags.intersects(QueueFlags::GRAPHICS))?;
            Some((priority, p, i as u32))
        })
        .collect();
    candidates.sort_by_key(|(priority, _, _)| *priority);
    let (_, physical_device, queue_family_index) = candidates
        .into_iter()
        .next()
        .ok_or("No suitable Vulkan graphics device found")?;

    let supported = physical_device.supported_features();
    let (device, queues) = Device::new(
        &physical_device,
        &DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo {
                queue_family_index,
                ..default()
            }],
            enabled_features: &DeviceFeatures {
                dynamic_rendering: true,
                fill_mode_non_solid: supported.fill_mode_non_solid,
                alpha_to_one: supported.alpha_to_one,
                ..default()
            },
            ..default()
        },
    )?;
    let [queue] = queues.try_into().unwrap();

    let context = Context {
        memory_allocator: Arc::new(StandardMemoryAllocator::new(&device, &default())),
        command_buffer_allocator: Arc::new(StandardCommandBufferAllocator::new(&device, &default())),
        descriptor_set_allocator: Arc::new(StandardDescriptorSetAllocator::new(&device, &default())),
        device,
        queue: queue.clone(),
        format: Format::R8G8B8A8_SRGB,
    };
    let commands = AutoCommandBufferBuilder::primary(
        context.command_buffer_allocator.clone(),
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )?;
    Ok((context, commands))
}

struct GpuPrimitive {
    vertex_buffer: Subbuffer<[MeshVertex]>,
    index_buffer: Subbuffer<[u32]>,
    index_count: u32,
    transform: Mat4,
    world_center: Vec3,
    material_index: usize,
    submesh_index: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MeshPipelineKey {
    format: Format,
    samples: SampleCount,
    double_sided: bool,
    blend: bool,
    alpha_to_coverage: bool,
    wireframe: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LinesPipelineKey {
    format: Format,
    samples: SampleCount,
}

pub struct VulkanRenderer {
    mesh_shader: Arc<ShaderModule>,
    lines_shader: Arc<ShaderModule>,
    bloom_shader: Arc<ShaderModule>,
    shadow_pipeline: Arc<GraphicsPipeline>,
    mesh_pipelines: HashMap<MeshPipelineKey, Arc<GraphicsPipeline>>,
    lines_pipelines: HashMap<LinesPipelineKey, Arc<GraphicsPipeline>>,
    bloom_pipelines: HashMap<Format, Arc<GraphicsPipeline>>,
    shadow_image_view: Arc<ImageView>,
    tex_sampler: Arc<Sampler>,
    shadow_sampler: Arc<Sampler>,
    tonemap_lut_view: Arc<ImageView>,
    tonemap_lut_sampler: Arc<Sampler>,
    uv_grid_view: Arc<ImageView>,
    white_view: Arc<ImageView>,
    flat_normal_view: Arc<ImageView>,
    textures: Vec<Arc<ImageView>>,
    primitives: Vec<GpuPrimitive>,
    model_data: LoadedModel,
    msaa_cache: HashMap<(u32, u32, Format, SampleCount), (Arc<ImageView>, Arc<ImageView>)>,
    bloom_cache: HashMap<(u32, u32, Format), Arc<ImageView>>,
    depth_cache: HashMap<(u32, u32, SampleCount), Arc<ImageView>>,
    fill_mode_non_solid: bool,
    alpha_to_one: bool,
}

impl VulkanRenderer {
    pub fn new(
        context: &Context,
        commands: &mut Commands,
        model: LoadedModel,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let shadow_shader = shadow::load(&context.device)?;
        let mesh_shader = mesh::load(&context.device)?;
        let lines_shader = lines::load(&context.device)?;
        let bloom_shader = bloom::load(&context.device)?;

        let shadow_pipeline = build_shadow_pipeline(context, &shadow_shader)?;

        let shadow_image = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                ..default()
            },
            &default(),
        )?;
        let shadow_image_view = ImageView::new(
            &shadow_image,
            &ImageViewCreateInfo {
                subresource_range: ImageSubresourceRange {
                    aspects: ImageAspects::DEPTH,
                    base_mip_level: 0,
                    level_count: Some(1),
                    base_array_layer: 0,
                    layer_count: Some(1),
                },
                ..ImageViewCreateInfo::from_image(&shadow_image)
            },
        )?;

        let tex_sampler = Sampler::new(
            &context.device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Linear,
                address_mode: [SamplerAddressMode::Repeat; 3],
                ..default()
            },
        )?;
        let shadow_sampler = Sampler::new(
            &context.device,
            &SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;
        let tonemap_lut_sampler = Sampler::new(
            &context.device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;
        let tonemap_lut_view = upload_tony_mc_mapface_lut(context, commands)?;

        let uv_pixels = generate_uv_grid_pixels(UV_GRID_SIZE);
        let uv_grid_view = upload_rgba8_texture(
            context,
            commands,
            UV_GRID_SIZE,
            UV_GRID_SIZE,
            &uv_pixels,
            Format::R8G8B8A8_SRGB,
        )?;
        let white_view = upload_rgba8_texture(
            context,
            commands,
            1,
            1,
            &[255, 255, 255, 255],
            Format::R8G8B8A8_UNORM,
        )?;
        let flat_normal_view = upload_rgba8_texture(
            context,
            commands,
            1,
            1,
            &[128, 128, 255, 255],
            Format::R8G8B8A8_UNORM,
        )?;

        let mut renderer = Self {
            mesh_shader,
            lines_shader,
            bloom_shader,
            shadow_pipeline,
            mesh_pipelines: HashMap::new(),
            lines_pipelines: HashMap::new(),
            bloom_pipelines: HashMap::new(),
            shadow_image_view,
            tex_sampler,
            shadow_sampler,
            tonemap_lut_view,
            tonemap_lut_sampler,
            uv_grid_view,
            white_view,
            flat_normal_view,
            textures: Vec::new(),
            primitives: Vec::new(),
            model_data: model.clone(),
            msaa_cache: HashMap::new(),
            bloom_cache: HashMap::new(),
            depth_cache: HashMap::new(),
            fill_mode_non_solid: context.device.enabled_features().fill_mode_non_solid,
            alpha_to_one: context.device.enabled_features().alpha_to_one,
        };
        renderer.upload_model(context, commands, model)?;
        Ok(renderer)
    }

    pub fn model(&self) -> &LoadedModel {
        &self.model_data
    }

    pub fn upload_model(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        model: LoadedModel,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut mask_mip_modes: Vec<MaskMipMode> = vec![MaskMipMode::None; model.textures.len()];
        for mat in &model.materials {
            if mat.alpha_mode == AlphaMode::Mask
                && let Some(tex_idx) = mat.base_color_texture
                && let Some(slot) = mask_mip_modes.get_mut(tex_idx)
            {
                *slot = match *slot {
                    MaskMipMode::None => MaskMipMode::Single(mat.alpha_cutoff),
                    MaskMipMode::Single(existing)
                        if (existing - mat.alpha_cutoff).abs() <= 1e-4 =>
                    {
                        MaskMipMode::Single(existing)
                    },
                    MaskMipMode::Single(_) | MaskMipMode::Conflicting => MaskMipMode::Conflicting,
                };
            }
        }
        let mut gpu_textures = Vec::with_capacity(model.textures.len());
        for (tex_idx, tex) in model.textures.iter().enumerate() {
            let fmt = if tex.srgb {
                Format::R8G8B8A8_SRGB
            } else {
                Format::R8G8B8A8_UNORM
            };
            gpu_textures.push(upload_texture_data(
                context,
                commands,
                tex,
                fmt,
                mask_mip_modes[tex_idx],
            )?);
        }

        let mut gpu_prims = Vec::with_capacity(model.primitives.len());
        for prim in &model.primitives {
            let verts: Vec<MeshVertex> = (0..prim.positions.len())
                .map(|i| MeshVertex {
                    position: prim.positions[i],
                    normal: prim.normals[i],
                    uv: prim.uvs[i],
                    color: prim.colors[i],
                    tangent: prim.tangents[i],
                })
                .collect();
            let vertex_buffer = from_iter(context, BufferUsage::VERTEX_BUFFER, verts)?;
            let index_buffer = from_iter(
                context,
                BufferUsage::INDEX_BUFFER,
                prim.indices.iter().copied(),
            )?;
            let center_local = if prim.positions.is_empty() {
                Vec3::ZERO
            } else {
                let mut sum = Vec3::ZERO;
                for p in &prim.positions {
                    sum += Vec3::from_array(*p);
                }
                sum / prim.positions.len() as f32
            };
            let world_center = prim.transform.transform_point3(center_local);
            gpu_prims.push(GpuPrimitive {
                vertex_buffer,
                index_buffer,
                index_count: prim.indices.len() as u32,
                transform: prim.transform,
                world_center,
                material_index: prim.material_index,
                submesh_index: prim.submesh_index,
            });
        }

        self.textures = gpu_textures;
        self.primitives = gpu_prims;
        self.model_data = model;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        width: u32,
        height: u32,
        msaa: Msaa,
        clear_color: [f32; 4],
        mode: RenderMode,
        view_proj: Mat4,
        view: Mat4,
        camera_pos: Vec3,
        camera_rotation: glam::Quat,
        light: Option<LightAngle>,
        world_light: bool,
        lighting_settings: lighting::LightingSettings,
        world_y_scale: f32,
        selected_parts: &[usize],
        wireframe: bool,
        helper_lines: &[LineVertex],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let bounds = self.model_data.bounds.unwrap_or(crate::model::ModelBounds {
            center: Vec3::ZERO,
            radius: 1.0,
        });
        let effective_light = light.or(lighting_settings.default_light_angle);
        let light_vp =
            lighting::sun_view_proj_for_camera(effective_light, camera_rotation, world_light, &bounds);
        let light_dir =
            -lighting::sun_direction_for_camera(effective_light, camera_rotation, world_light);

        // 1. Directional shadow map pass.
        if matches!(mode, RenderMode::Lit | RenderMode::Shadow | RenderMode::UvGrid | RenderMode::Clay) {
            self.record_shadow_pass(context, commands, light_vp)?;
        }

        let target_format = target.format();
        let samples = sample_count_for(msaa);
        let use_bloom = matches!(mode, RenderMode::Lit);
        let scene_target = if use_bloom {
            self.ensure_bloom_target(context, width, height, target_format)?
        } else {
            target.clone()
        };

        // 2. Main color/depth pass.
        let (color_view, resolve_view, depth_view) = if samples != SampleCount::Sample1 {
            let (msaa_color, msaa_depth) =
                self.ensure_msaa_targets(context, width, height, target_format, samples)?;
            (msaa_color, Some(scene_target.clone()), msaa_depth)
        } else {
            let depth = self.ensure_depth_target(context, width, height, SampleCount::Sample1)?;
            (scene_target.clone(), None, depth)
        };

        commands
            .begin_rendering(RenderingInfo {
                color_attachments: vec![Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: if resolve_view.is_some() {
                        AttachmentStoreOp::DontCare
                    } else {
                        AttachmentStoreOp::Store
                    },
                    clear_value: Some(clear_color.into()),
                    resolve_info: resolve_view.map(RenderingAttachmentResolveInfo::new),
                    ..RenderingAttachmentInfo::new(color_view)
                })],
                depth_attachment: Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::DontCare,
                    clear_value: Some(1.0_f32.into()),
                    ..RenderingAttachmentInfo::new(depth_view)
                }),
                ..default()
            })?
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, height as f32],
                    extent: [width as f32, -(height as f32)],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }]
                .into_iter()
                .collect(),
            )?;

        let mode_id = match mode {
            RenderMode::Lit => 0u32,
            RenderMode::Albedo => 1u32,
            RenderMode::Normals => 2u32,
            RenderMode::UvGrid => 4u32,
            RenderMode::Shadow => 5u32,
            RenderMode::Clay => 6u32,
            RenderMode::Depth => 7u32,
            RenderMode::ViewNormals => 8u32,
            RenderMode::Winding => 9u32,
        };

        let use_wireframe = wireframe && self.fill_mode_non_solid;

        // Draw opaque/mask first, then alpha-blended sorted back-to-front (preserving
        // authored inner-to-outer order when centers coincide, e.g. concentric shells).
        for pass_blend in [false, true] {
            let mut order: Vec<usize> = (0..self.primitives.len())
                .filter(|&prim_idx| {
                    let mat_idx = self.primitives[prim_idx].material_index;
                    let is_blend = self.model_data.materials[mat_idx].alpha_mode == AlphaMode::Blend;
                    is_blend == pass_blend
                })
                .collect();
            if pass_blend && order.len() > 1 {
                order.sort_by(|&a, &b| {
                    let da = self.primitives[a].world_center.distance_squared(camera_pos);
                    let db = self.primitives[b].world_center.distance_squared(camera_pos);
                    const CENTER_EPS_SQ: f32 = 1e-4;
                    if (da - db).abs() <= CENTER_EPS_SQ {
                        a.cmp(&b)
                    } else {
                        db.total_cmp(&da)
                    }
                });
            }
            for prim_idx in order {
                let mat_idx = self.primitives[prim_idx].material_index;
                let mat = &self.model_data.materials[mat_idx];
                let is_blend = mat.alpha_mode == AlphaMode::Blend;
                let alpha_to_coverage = mat.alpha_mode == AlphaMode::Mask
                    && samples != SampleCount::Sample1
                    && !use_wireframe;
                let double_sided = mat.double_sided || use_wireframe;
                let key = MeshPipelineKey {
                    format: target_format,
                    samples,
                    double_sided,
                    blend: is_blend,
                    alpha_to_coverage,
                    wireframe: use_wireframe,
                };
                let pipeline = self.get_or_create_mesh_pipeline(context, key)?;
                self.draw_primitive(
                    context,
                    commands,
                    &pipeline,
                    prim_idx,
                    mode_id,
                    view_proj,
                    view,
                    light_vp,
                    light_dir,
                    lighting_settings,
                    camera_pos,
                    world_y_scale,
                    selected_parts.contains(&self.primitives[prim_idx].submesh_index),
                    alpha_to_coverage,
                )?;
            }
        }

        // Optional helper lines.
        if !helper_lines.is_empty() {
            let line_pipeline = self.get_or_create_lines_pipeline(
                context,
                LinesPipelineKey {
                    format: target_format,
                    samples,
                },
            )?;
            let layout = &line_pipeline.layout().set_layouts()[0];
            let ubo = from_slice(
                context,
                BufferUsage::UNIFORM_BUFFER,
                &[LineUniforms {
                    view_proj: view_proj.to_cols_array_2d(),
                }],
            )?;
            let buf_info = DescriptorBufferInfo {
                buffer: Some(ubo.buffer()),
                offset: ubo.offset(),
                range: None,
            };
            let set = DescriptorSet::new(
                &context.descriptor_set_allocator,
                layout,
                &[WriteDescriptorSet::buffer(0, &buf_info)],
                &[],
            )?;
            let vbuf = from_iter(context, BufferUsage::VERTEX_BUFFER, helper_lines.iter().copied())?;
            commands
                .bind_pipeline_graphics(line_pipeline.clone())?
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    line_pipeline.layout().clone(),
                    0,
                    set,
                )?
                .bind_vertex_buffers(0, vbuf)?;
            unsafe {
                commands.draw(helper_lines.len() as u32, 1, 0, 0)?;
            }
        }

        commands.end_rendering()?;

        // 3. Shared highlight/emissive bloom pass for both headless and interactive Lit views.
        if use_bloom {
            let bloom_pipeline = self.get_or_create_bloom_pipeline(context, target_format)?;
            let layout = &bloom_pipeline.layout().set_layouts()[0];
            let ubo = from_slice(
                context,
                BufferUsage::UNIFORM_BUFFER,
                &[BloomUniforms {
                    texel_size_and_params: [
                        1.0 / width.max(1) as f32,
                        1.0 / height.max(1) as f32,
                        0.78,
                        0.28,
                    ],
                }],
            )?;
            let img_info = DescriptorImageInfo {
                image_view: Some(&scene_target),
                image_layout: ImageLayout::ShaderReadOnlyOptimal,
                ..default()
            };
            let samp_info = DescriptorImageInfo {
                sampler: Some(&self.tonemap_lut_sampler),
                ..default()
            };
            let buf_info = DescriptorBufferInfo {
                buffer: Some(ubo.buffer()),
                offset: ubo.offset(),
                range: None,
            };
            let set = DescriptorSet::new(
                &context.descriptor_set_allocator,
                layout,
                &[
                    WriteDescriptorSet::image(0, &img_info),
                    WriteDescriptorSet::image(1, &samp_info),
                    WriteDescriptorSet::buffer(2, &buf_info),
                ],
                &[],
            )?;
            commands
                .begin_rendering(RenderingInfo {
                    color_attachments: vec![Some(RenderingAttachmentInfo {
                        load_op: AttachmentLoadOp::DontCare,
                        store_op: AttachmentStoreOp::Store,
                        ..RenderingAttachmentInfo::new(target)
                    })],
                    ..default()
                })?
                .set_viewport(
                    0,
                    [Viewport {
                        offset: [0.0, 0.0],
                        extent: [width as f32, height as f32],
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }]
                    .into_iter()
                    .collect(),
                )?
                .bind_pipeline_graphics(bloom_pipeline.clone())?
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    bloom_pipeline.layout().clone(),
                    0,
                    set,
                )?;
            unsafe {
                commands.draw(3, 1, 0, 0)?;
            }
            commands.end_rendering()?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_primitive(
        &self,
        context: &Context,
        commands: &mut Commands,
        pipeline: &Arc<GraphicsPipeline>,
        prim_idx: usize,
        mode_id: u32,
        view_proj: Mat4,
        view: Mat4,
        light_vp: Mat4,
        light_dir: Vec3,
        lighting_settings: lighting::LightingSettings,
        camera_pos: Vec3,
        world_y_scale: f32,
        selected: bool,
        alpha_to_coverage: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let prim = &self.primitives[prim_idx];
        let mat = &self.model_data.materials[prim.material_index];
        let mut tex_flags = 0u32;
        if mat.base_color_texture.is_some() {
            tex_flags |= 1;
        }
        if mat.metallic_roughness_texture.is_some() {
            tex_flags |= 2;
        }
        if mat.normal_texture.is_some() {
            tex_flags |= 4;
        }
        if mat.emissive_texture.is_some() {
            tex_flags |= 8;
        }
        if mat.occlusion_texture.is_some() {
            tex_flags |= 16;
        }
        if alpha_to_coverage {
            tex_flags |= 32;
        }
        if mat.transferred_normals {
            tex_flags |= 64;
        }
        let alpha_mode_id = match mat.alpha_mode {
            AlphaMode::Opaque => 0u32,
            AlphaMode::Mask => 1u32,
            AlphaMode::Blend => 2u32,
        };
        let normal_mat = prim.transform.inverse().transpose();
        let ubo_data = MeshUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            model: prim.transform.to_cols_array_2d(),
            normal_mat: normal_mat.to_cols_array_2d(),
            light_vp: light_vp.to_cols_array_2d(),
            base_color: if mode_id == 1 && selected {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                mat.base_color
            },
            emissive_and_cutoff: [
                mat.emissive[0],
                mat.emissive[1],
                mat.emissive[2],
                mat.alpha_cutoff,
            ],
            light_dir_and_ambient: [
                light_dir.x,
                light_dir.y,
                light_dir.z,
                lighting_settings.ambient_intensity,
            ],
            camera_pos_and_y_scale: [camera_pos.x, camera_pos.y, camera_pos.z, world_y_scale],
            pbr_params: [
                mat.metallic,
                mat.roughness,
                mat.normal_scale,
                mat.occlusion_strength,
            ],
            sheen_params: [
                mat.sheen_color[0],
                mat.sheen_color[1],
                mat.sheen_color[2],
                mat.sheen_roughness,
            ],
            anisotropy_params: [
                mat.anisotropy_strength,
                mat.anisotropy_rotation,
                mat.clearcoat,
                mat.clearcoat_roughness,
            ],
            optical_params: [
                mat.transmission,
                mat.ior,
                mat.thickness,
                mat.attenuation_distance,
            ],
            attenuation_params: [
                mat.attenuation_color[0],
                mat.attenuation_color[1],
                mat.attenuation_color[2],
                0.0,
            ],
            iridescence_params: [
                mat.iridescence,
                mat.iridescence_ior,
                0.0,
                0.0,
            ],
            lighting_params: [
                lighting_settings.key_intensity,
                lighting_settings.exposure,
                0.0,
                0.0,
            ],
            flags: [mode_id, alpha_mode_id, tex_flags, u32::from(selected)],
        };
        let ubo = Buffer::from_data(
            &context.memory_allocator,
            &BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..default()
            },
            ubo_data,
        )?;
        let tex_or_white = |idx: Option<usize>| -> Arc<ImageView> {
            idx.and_then(|i| self.textures.get(i).cloned())
                .unwrap_or_else(|| self.white_view.clone())
        };
        let base_view = tex_or_white(mat.base_color_texture);
        let mr_view = tex_or_white(mat.metallic_roughness_texture);
        let normal_view = mat
            .normal_texture
            .and_then(|i| self.textures.get(i).cloned())
            .unwrap_or_else(|| self.flat_normal_view.clone());
        let emissive_view = tex_or_white(mat.emissive_texture);
        let occ_view = tex_or_white(mat.occlusion_texture);

        let buf_info = DescriptorBufferInfo {
            buffer: Some(ubo.buffer()),
            offset: ubo.offset(),
            range: None,
        };
        fn img_info(v: &Arc<ImageView>) -> DescriptorImageInfo<'_> {
            DescriptorImageInfo {
                image_view: Some(v),
                ..default()
            }
        }
        fn samp_info(s: &Arc<Sampler>) -> DescriptorImageInfo<'_> {
            DescriptorImageInfo {
                sampler: Some(s),
                ..default()
            }
        }

        let layout = &pipeline.layout().set_layouts()[0];
        let set = DescriptorSet::new(
            &context.descriptor_set_allocator,
            layout,
            &[
                WriteDescriptorSet::buffer(0, &buf_info),
                WriteDescriptorSet::image(1, &img_info(&base_view)),
                WriteDescriptorSet::image(2, &img_info(&mr_view)),
                WriteDescriptorSet::image(3, &img_info(&normal_view)),
                WriteDescriptorSet::image(4, &img_info(&emissive_view)),
                WriteDescriptorSet::image(5, &img_info(&occ_view)),
                WriteDescriptorSet::image(6, &img_info(&self.shadow_image_view)),
                WriteDescriptorSet::image(7, &img_info(&self.uv_grid_view)),
                WriteDescriptorSet::image(8, &samp_info(&self.tex_sampler)),
                WriteDescriptorSet::image(9, &samp_info(&self.shadow_sampler)),
                WriteDescriptorSet::image(10, &img_info(&self.tonemap_lut_view)),
                WriteDescriptorSet::image(11, &samp_info(&self.tonemap_lut_sampler)),
            ],
            &[],
        )?;

        commands
            .bind_pipeline_graphics(pipeline.clone())?
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                pipeline.layout().clone(),
                0,
                set,
            )?
            .bind_vertex_buffers(0, prim.vertex_buffer.clone())?
            .bind_index_buffer(IndexBuffer::U32(prim.index_buffer.clone()))?;
        unsafe {
            commands.draw_indexed(prim.index_count, 1, 0, 0, 0)?;
        }
        Ok(())
    }

    fn record_shadow_pass(
        &self,
        context: &Context,
        commands: &mut Commands,
        light_vp: Mat4,
    ) -> Result<(), Box<dyn std::error::Error>> {
        commands
            .begin_rendering(RenderingInfo {
                depth_attachment: Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some(1.0_f32.into()),
                    ..RenderingAttachmentInfo::new(self.shadow_image_view.clone())
                }),
                ..default()
            })?
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, SHADOW_MAP_SIZE as f32],
                    extent: [SHADOW_MAP_SIZE as f32, -(SHADOW_MAP_SIZE as f32)],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }]
                .into_iter()
                .collect(),
            )?;

        let layout = &self.shadow_pipeline.layout().set_layouts()[0];
        for prim in &self.primitives {
            let mat = &self.model_data.materials[prim.material_index];
            if mat.alpha_mode == AlphaMode::Blend {
                continue;
            }
            let is_mask = if mat.alpha_mode == AlphaMode::Mask { 1.0 } else { 0.0 };
            let base_view = mat
                .base_color_texture
                .and_then(|idx| self.textures.get(idx))
                .cloned()
                .unwrap_or_else(|| self.white_view.clone());
            let ubo = Buffer::from_data(
                &context.memory_allocator,
                &BufferCreateInfo {
                    usage: BufferUsage::UNIFORM_BUFFER,
                    ..default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..default()
                },
                ShadowUniforms {
                    light_vp: light_vp.to_cols_array_2d(),
                    model: prim.transform.to_cols_array_2d(),
                    mask_params: [mat.alpha_cutoff, is_mask, 0.0, 0.0],
                },
            )?;
            let buf_info = DescriptorBufferInfo {
                buffer: Some(ubo.buffer()),
                offset: ubo.offset(),
                range: None,
            };
            let img_info = DescriptorImageInfo {
                image_view: Some(&base_view),
                ..default()
            };
            let samp_info = DescriptorImageInfo {
                sampler: Some(&self.tex_sampler),
                ..default()
            };
            let set = DescriptorSet::new(
                &context.descriptor_set_allocator,
                layout,
                &[
                    WriteDescriptorSet::buffer(0, &buf_info),
                    WriteDescriptorSet::image(1, &img_info),
                    WriteDescriptorSet::image(2, &samp_info),
                ],
                &[],
            )?;
            commands
                .bind_pipeline_graphics(self.shadow_pipeline.clone())?
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    self.shadow_pipeline.layout().clone(),
                    0,
                    set,
                )?
                .bind_vertex_buffers(0, prim.vertex_buffer.clone())?
                .bind_index_buffer(IndexBuffer::U32(prim.index_buffer.clone()))?;
            unsafe {
                commands.draw_indexed(prim.index_count, 1, 0, 0, 0)?;
            }
        }
        commands.end_rendering()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_offscreen(
        &mut self,
        context: &Context,
        width: u32,
        height: u32,
        msaa: Msaa,
        mode: RenderMode,
        view_proj: Mat4,
        view: Mat4,
        camera_pos: Vec3,
        camera_rotation: glam::Quat,
        light: Option<LightAngle>,
        world_light: bool,
        lighting_settings: lighting::LightingSettings,
        world_y_scale: f32,
        selected_parts: &[usize],
        wireframe: bool,
        helper_lines: &[LineVertex],
    ) -> Result<CapturedImage, Box<dyn std::error::Error>> {
        let vk_format = camera::target_format(mode);
        let cap_format = match vk_format {
            Format::R32G32B32A32_SFLOAT => CaptureFormat::Rgba32Float,
            Format::R16G16B16A16_SFLOAT => CaptureFormat::Rgba16Float,
            _ => CaptureFormat::Rgba8UnormSrgb,
        };
        let bpp = match cap_format {
            CaptureFormat::Rgba32Float => 16u64,
            CaptureFormat::Rgba16Float => 8u64,
            CaptureFormat::Rgba8UnormSrgb => 4u64,
        };

        let target_image = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: vk_format,
                extent: [width, height, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                ..default()
            },
            &default(),
        )?;
        let target_view = ImageView::new_default(&target_image)?;

        let readback_buf = Buffer::new_slice::<u8>(
            &context.memory_allocator,
            &BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..default()
            },
            (width as u64) * (height as u64) * bpp,
        )?;

        let mut commands = AutoCommandBufferBuilder::primary(
            context.command_buffer_allocator.clone(),
            context.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )?;
        self.render_to_view(
            context,
            &mut commands,
            target_view,
            width,
            height,
            msaa,
            // Clear offscreen targets to transparent black so translucent/MSAA edge pixels
            // remain uncontaminated before straight-alpha un-premultiplication.
            [0.0, 0.0, 0.0, 0.0],
            mode,
            view_proj,
            view,
            camera_pos,
            camera_rotation,
            light,
            world_light,
            lighting_settings,
            world_y_scale,
            selected_parts,
            wireframe,
            helper_lines,
        )?;
        commands.copy_image_to_buffer(CopyImageToBufferInfo::new(
            target_image,
            readback_buf.clone(),
        ))?;
        let cmd = commands.build()?;
        sync::now(context.device.clone())
            .then_execute(context.queue.clone(), cmd)?
            .then_signal_fence_and_flush()?
            .wait(None)?;

        let mut data = readback_buf.read()?.to_vec();
        if cap_format == CaptureFormat::Rgba8UnormSrgb {
            unpremultiply_rgba8_srgb(&mut data);
        }
        Ok(CapturedImage {
            width,
            height,
            format: cap_format,
            data,
        })
    }

    fn ensure_depth_target(
        &mut self,
        context: &Context,
        width: u32,
        height: u32,
        samples: SampleCount,
    ) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
        let key = (width, height, samples);
        if let Some(view) = self.depth_cache.get(&key) {
            return Ok(view.clone());
        }
        let image = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [width, height, 1],
                samples,
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                ..default()
            },
            &default(),
        )?;
        let view = ImageView::new_default(&image)?;
        self.depth_cache.insert(key, view.clone());
        Ok(view)
    }

    fn ensure_msaa_targets(
        &mut self,
        context: &Context,
        width: u32,
        height: u32,
        format: Format,
        samples: SampleCount,
    ) -> Result<(Arc<ImageView>, Arc<ImageView>), Box<dyn std::error::Error>> {
        let key = (width, height, format, samples);
        if let Some(pair) = self.msaa_cache.get(&key) {
            return Ok(pair.clone());
        }
        let color_img = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format,
                extent: [width, height, 1],
                samples,
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSIENT_ATTACHMENT,
                ..default()
            },
            &default(),
        )?;
        let color_view = ImageView::new_default(&color_img)?;
        let depth_view = self.ensure_depth_target(context, width, height, samples)?;
        self.msaa_cache
            .insert(key, (color_view.clone(), depth_view.clone()));
        Ok((color_view, depth_view))
    }

    fn ensure_bloom_target(
        &mut self,
        context: &Context,
        width: u32,
        height: u32,
        format: Format,
    ) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
        let key = (width, height, format);
        if let Some(view) = self.bloom_cache.get(&key) {
            return Ok(view.clone());
        }
        let image = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format,
                extent: [width, height, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
                ..default()
            },
            &default(),
        )?;
        let view = ImageView::new_default(&image)?;
        self.bloom_cache.insert(key, view.clone());
        Ok(view)
    }

    fn get_or_create_bloom_pipeline(
        &mut self,
        context: &Context,
        format: Format,
    ) -> Result<Arc<GraphicsPipeline>, Box<dyn std::error::Error>> {
        if let Some(p) = self.bloom_pipelines.get(&format) {
            return Ok(p.clone());
        }
        let vert = self.bloom_shader.entry_point("vertex").unwrap();
        let frag = self.bloom_shader.entry_point("fragment").unwrap();
        let stages = [&vert, &frag].map(PipelineShaderStageCreateInfo::new);
        let layout = PipelineLayout::from_stages(&context.device, &stages)?;
        let pipeline = GraphicsPipeline::new(
            &context.device,
            None,
            &GraphicsPipelineCreateInfo {
                stages: &stages,
                vertex_input_state: Some(&VertexInputState::default()),
                input_assembly_state: Some(&InputAssemblyState::default()),
                viewport_state: Some(&default()),
                rasterization_state: Some(&RasterizationState::default()),
                multisample_state: Some(&MultisampleState::default()),
                color_blend_state: Some(&ColorBlendState {
                    attachments: &[ColorBlendAttachmentState::default()],
                    ..default()
                }),
                dynamic_state: &[DynamicState::Viewport],
                subpass: Some(
                    (&PipelineRenderingCreateInfo {
                        color_attachment_formats: &[Some(format)],
                        ..default()
                    })
                        .into(),
                ),
                ..GraphicsPipelineCreateInfo::new(&layout)
            },
        )?;
        self.bloom_pipelines.insert(format, pipeline.clone());
        Ok(pipeline)
    }

    fn get_or_create_mesh_pipeline(
        &mut self,
        context: &Context,
        key: MeshPipelineKey,
    ) -> Result<Arc<GraphicsPipeline>, Box<dyn std::error::Error>> {
        if let Some(p) = self.mesh_pipelines.get(&key) {
            return Ok(p.clone());
        }
        let vert = self.mesh_shader.entry_point("vertex").unwrap();
        let frag = self.mesh_shader.entry_point("fragment").unwrap();
        let vertex_input_state = MeshVertex::per_vertex().definition(&vert)?;
        let stages = [&vert, &frag].map(PipelineShaderStageCreateInfo::new);
        let layout = PipelineLayout::from_stages(&context.device, &stages)?;
        let blend_state = if key.blend {
            Some(AttachmentBlend {
                color_blend_op: BlendOp::Add,
                src_color_blend_factor: BlendFactor::SrcAlpha,
                dst_color_blend_factor: BlendFactor::OneMinusSrcAlpha,
                alpha_blend_op: BlendOp::Add,
                src_alpha_blend_factor: BlendFactor::One,
                dst_alpha_blend_factor: BlendFactor::OneMinusSrcAlpha,
            })
        } else if key.alpha_to_coverage {
            // Preserve opaque dst alpha behind A2C cutouts so inner layers never leak background on resolve.
            Some(AttachmentBlend {
                color_blend_op: BlendOp::Add,
                src_color_blend_factor: BlendFactor::One,
                dst_color_blend_factor: BlendFactor::Zero,
                alpha_blend_op: BlendOp::Max,
                src_alpha_blend_factor: BlendFactor::One,
                dst_alpha_blend_factor: BlendFactor::One,
            })
        } else {
            None
        };
        let pipeline = GraphicsPipeline::new(
            &context.device,
            None,
            &GraphicsPipelineCreateInfo {
                stages: &stages,
                vertex_input_state: Some(&vertex_input_state),
                input_assembly_state: Some(&InputAssemblyState::default()),
                viewport_state: Some(&default()),
                rasterization_state: Some(&RasterizationState {
                    cull_mode: if key.double_sided {
                        CullMode::None
                    } else {
                        CullMode::Back
                    },
                    front_face: FrontFace::CounterClockwise,
                    polygon_mode: if key.wireframe {
                        PolygonMode::Line
                    } else {
                        PolygonMode::Fill
                    },
                    ..default()
                }),
                depth_stencil_state: Some(&DepthStencilState {
                    depth: Some(DepthState {
                        write_enable: !key.blend,
                        compare_op: CompareOp::LessOrEqual,
                    }),
                    ..default()
                }),
                multisample_state: Some(&MultisampleState {
                    rasterization_samples: key.samples,
                    alpha_to_coverage_enable: key.alpha_to_coverage,
                    alpha_to_one_enable: key.alpha_to_coverage && self.alpha_to_one,
                    ..default()
                }),
                color_blend_state: Some(&ColorBlendState {
                    attachments: &[ColorBlendAttachmentState {
                        blend: blend_state,
                        ..default()
                    }],
                    ..default()
                }),
                dynamic_state: &[DynamicState::Viewport],
                subpass: Some(
                    (&PipelineRenderingCreateInfo {
                        color_attachment_formats: &[Some(key.format)],
                        depth_attachment_format: Some(Format::D32_SFLOAT),
                        ..default()
                    })
                        .into(),
                ),
                ..GraphicsPipelineCreateInfo::new(&layout)
            },
        )?;
        self.mesh_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    fn get_or_create_lines_pipeline(
        &mut self,
        context: &Context,
        key: LinesPipelineKey,
    ) -> Result<Arc<GraphicsPipeline>, Box<dyn std::error::Error>> {
        if let Some(p) = self.lines_pipelines.get(&key) {
            return Ok(p.clone());
        }
        let vert = self.lines_shader.entry_point("vertex").unwrap();
        let frag = self.lines_shader.entry_point("fragment").unwrap();
        let vertex_input_state = LineVertex::per_vertex().definition(&vert)?;
        let stages = [&vert, &frag].map(PipelineShaderStageCreateInfo::new);
        let layout = PipelineLayout::from_stages(&context.device, &stages)?;
        let pipeline = GraphicsPipeline::new(
            &context.device,
            None,
            &GraphicsPipelineCreateInfo {
                stages: &stages,
                vertex_input_state: Some(&vertex_input_state),
                input_assembly_state: Some(&InputAssemblyState {
                    topology: PrimitiveTopology::LineList,
                    ..default()
                }),
                viewport_state: Some(&default()),
                rasterization_state: Some(&RasterizationState::default()),
                depth_stencil_state: Some(&DepthStencilState {
                    depth: Some(DepthState {
                        write_enable: false,
                        compare_op: CompareOp::LessOrEqual,
                    }),
                    ..default()
                }),
                multisample_state: Some(&MultisampleState {
                    rasterization_samples: key.samples,
                    ..default()
                }),
                color_blend_state: Some(&ColorBlendState {
                    attachments: &[ColorBlendAttachmentState::default()],
                    ..default()
                }),
                dynamic_state: &[DynamicState::Viewport],
                subpass: Some(
                    (&PipelineRenderingCreateInfo {
                        color_attachment_formats: &[Some(key.format)],
                        depth_attachment_format: Some(Format::D32_SFLOAT),
                        ..default()
                    })
                        .into(),
                ),
                ..GraphicsPipelineCreateInfo::new(&layout)
            },
        )?;
        self.lines_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts premultiplied RGBA8 sRGB (produced by linear blending / MSAA resolve against
/// transparent black) back to straight-alpha RGBA8 sRGB for PNG/KTX2 export.
fn unpremultiply_rgba8_srgb(data: &mut [u8]) {
    for px in data.chunks_exact_mut(4) {
        let a = px[3];
        if a == 0 || a == 255 {
            continue;
        }
        let inv_a = 255.0 / a as f32;
        for ch in &mut px[..3] {
            let lin = srgb_to_linear(*ch as f32 / 255.0) * inv_a;
            *ch = (linear_to_srgb(lin) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn sample_count_for(msaa: Msaa) -> SampleCount {
    match msaa {
        Msaa::Off => SampleCount::Sample1,
        Msaa::Sample2 => SampleCount::Sample2,
        Msaa::Sample4 => SampleCount::Sample4,
        Msaa::Sample8 => SampleCount::Sample8,
    }
}

fn build_shadow_pipeline(
    context: &Context,
    shader: &Arc<ShaderModule>,
) -> Result<Arc<GraphicsPipeline>, Box<dyn std::error::Error>> {
    let vert = shader.entry_point("vertex").unwrap();
    let frag = shader.entry_point("fragment").unwrap();
    let vertex_input_state = MeshVertex::per_vertex().definition(&vert)?;
    let stages = [&vert, &frag].map(PipelineShaderStageCreateInfo::new);
    let layout = PipelineLayout::from_stages(&context.device, &stages)?;
    let pipeline = GraphicsPipeline::new(
        &context.device,
        None,
        &GraphicsPipelineCreateInfo {
            stages: &stages,
            vertex_input_state: Some(&vertex_input_state),
            input_assembly_state: Some(&InputAssemblyState::default()),
            viewport_state: Some(&default()),
            rasterization_state: Some(&RasterizationState {
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_bias: Some(DepthBiasState {
                    constant_factor: 1.5,
                    clamp: 0.0,
                    slope_factor: 2.0,
                }),
                ..default()
            }),
            depth_stencil_state: Some(&DepthStencilState {
                depth: Some(DepthState::simple()),
                ..default()
            }),
            multisample_state: Some(&MultisampleState::default()),
            dynamic_state: &[DynamicState::Viewport],
            subpass: Some(
                (&PipelineRenderingCreateInfo {
                    depth_attachment_format: Some(Format::D32_SFLOAT),
                    ..default()
                })
                    .into(),
            ),
            ..GraphicsPipelineCreateInfo::new(&layout)
        },
    )?;
    Ok(pipeline)
}

fn upload_tony_mc_mapface_lut(
    context: &Context,
    commands: &mut Commands,
) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
    const LUT_KTX2: &[u8] = include_bytes!("../assets/tony_mc_mapface.ktx2");
    let reader = ktx2::Reader::new(LUT_KTX2)?;
    let header = reader.header();
    let level = reader
        .levels()
        .next()
        .ok_or("tony_mc_mapface.ktx2 has no mip levels")?;
    let bytes = match header.supercompression_scheme {
        None => level.data.to_vec(),
        Some(ktx2::SupercompressionScheme::Zstandard) => zstd::decode_all(level.data)?,
        Some(other) => {
            return Err(format!("unsupported KTX2 supercompression: {other:?}").into());
        }
    };
    let image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim3d,
            format: Format::E5B9G9R9_UFLOAT_PACK32,
            extent: [
                header.pixel_width.max(1),
                header.pixel_height.max(1),
                header.pixel_depth.max(1),
            ],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..default()
        },
        &default(),
    )?;
    let buf = from_iter(context, BufferUsage::TRANSFER_SRC, bytes)?;
    let mut copy = CopyBufferToImageInfo::new(buf, image.clone());
    copy.regions[0].image_subresource.layer_count = Some(1);
    commands.copy_buffer_to_image(copy)?;
    Ok(ImageView::new_default(&image)?)
}

#[derive(Clone, Copy)]
enum MaskMipMode {
    None,
    Single(f32),
    Conflicting,
}

fn upload_texture_data(
    context: &Context,
    commands: &mut Commands,
    tex: &TextureData,
    format: Format,
    mask_mip_mode: MaskMipMode,
) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
    upload_rgba8_texture_with_mips(
        context,
        commands,
        tex.width,
        tex.height,
        &tex.rgba8,
        format,
        mask_mip_mode,
    )
}

fn upload_rgba8_texture(
    context: &Context,
    commands: &mut Commands,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: Format,
) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
    upload_rgba8_texture_with_mips(
        context,
        commands,
        width,
        height,
        rgba8,
        format,
        MaskMipMode::None,
    )
}

fn compute_alpha_coverage(rgba: &[u8], cutoff_u8: f32) -> f32 {
    let mut covered = 0u64;
    let total = (rgba.len() / 4).max(1) as u64;
    for px in rgba.chunks_exact(4) {
        if (px[3] as f32) >= cutoff_u8 {
            covered += 1;
        }
    }
    covered as f32 / total as f32
}

/// Scales alpha in `rgba` so the fraction of texels `>= cutoff` matches `target_coverage`.
fn preserve_alpha_coverage(rgba: &mut [u8], cutoff: f32, target_coverage: f32) {
    let cutoff_u8 = (cutoff.clamp(0.0, 1.0) * 255.0).clamp(1.0, 254.0);
    if target_coverage <= 0.0 || target_coverage >= 1.0 {
        return;
    }
    let mut lo = 0.25f32;
    let mut hi = 4.0f32;
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        let mut covered = 0u64;
        for px in rgba.chunks_exact(4) {
            if ((px[3] as f32) * mid).min(255.0) >= cutoff_u8 {
                covered += 1;
            }
        }
        let cov = covered as f32 / (rgba.len() / 4).max(1) as f32;
        if cov < target_coverage {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = 0.5 * (lo + hi);
    for px in rgba.chunks_exact_mut(4) {
        px[3] = ((px[3] as f32) * scale).round().clamp(0.0, 255.0) as u8;
    }
}

fn downsample_rgba8_mip(src: &[u8], src_w: u32, src_h: u32, is_srgb: bool, alpha_weight: bool) -> (u32, u32, Vec<u8>) {
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let mut rgb = [0.0f32; 3];
            let mut a_sum = 0.0f32;
            let mut w_sum = 0.0f32;
            let mut count = 0.0f32;
            for oy in 0..2 {
                for ox in 0..2 {
                    let sx = (dx * 2 + ox).min(src_w - 1);
                    let sy = (dy * 2 + oy).min(src_h - 1);
                    let si = ((sy * src_w + sx) as usize) * 4;
                    let a = src[si + 3] as f32 / 255.0;
                    let w = if alpha_weight { a } else { 1.0 };
                    for c in 0..3 {
                        let v = src[si + c] as f32 / 255.0;
                        let lin = if is_srgb { srgb_to_linear(v) } else { v };
                        rgb[c] += lin * w;
                    }
                    a_sum += a;
                    w_sum += w;
                    count += 1.0;
                }
            }
            let di = ((dy * dst_w + dx) as usize) * 4;
            let inv_w = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            for c in 0..3 {
                let avg = if w_sum > 1e-6 { rgb[c] * inv_w } else { 0.0 };
                let out = if is_srgb { linear_to_srgb(avg) } else { avg };
                dst[di + c] = (out * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            dst[di + 3] = ((a_sum / count) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    (dst_w, dst_h, dst)
}

fn upload_rgba8_texture_with_mips(
    context: &Context,
    commands: &mut Commands,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: Format,
    mask_mip_mode: MaskMipMode,
) -> Result<Arc<ImageView>, Box<dyn std::error::Error>> {
    let w0 = width.max(1);
    let h0 = height.max(1);
    let is_srgb = matches!(format, Format::R8G8B8A8_SRGB);
    let alpha_weight = !matches!(mask_mip_mode, MaskMipMode::None);
    let coverage_cutoff = match mask_mip_mode {
        MaskMipMode::Single(cutoff) => Some(cutoff),
        MaskMipMode::None | MaskMipMode::Conflicting => None,
    };
    let target_cov = coverage_cutoff.map(|c| compute_alpha_coverage(rgba8, c.clamp(0.0, 1.0) * 255.0));

    let mut mips: Vec<(u32, u32, Vec<u8>)> = vec![(w0, h0, rgba8.to_vec())];
    while let Some(&(mw, mh, _)) = mips.last() {
        if mw <= 1 && mh <= 1 {
            break;
        }
        let prev = mips.last().unwrap();
        let (nw, nh, mut next) = downsample_rgba8_mip(&prev.2, prev.0, prev.1, is_srgb, alpha_weight);
        if let (Some(cutoff), Some(cov)) = (coverage_cutoff, target_cov) {
            preserve_alpha_coverage(&mut next, cutoff, cov);
        }
        mips.push((nw, nh, next));
    }

    let image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [w0, h0, 1],
            mip_levels: mips.len() as u32,
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..default()
        },
        &default(),
    )?;
    for (level, (mw, mh, data)) in mips.into_iter().enumerate() {
        let buf = from_iter(context, BufferUsage::TRANSFER_SRC, data)?;
        let mut copy = CopyBufferToImageInfo::new(buf, image.clone());
        copy.regions[0].image_subresource.mip_level = level as u32;
        copy.regions[0].image_subresource.layer_count = Some(1);
        copy.regions[0].image_extent = [mw, mh, 1];
        commands.copy_buffer_to_image(copy)?;
    }
    Ok(ImageView::new_default(&image)?)
}
