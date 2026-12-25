//! Loading glTF/GLB files, resolving buffers/textures, applying joint poses,
//! and measuring model bounds.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

use base64::Engine;
use glam::{Mat3, Mat4, Quat, Vec3};

use crate::{
    cli::{CliOptions, JointPose},
    metadata::{self, UlamMetadata},
    texture_ext,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub center: Vec3,
    pub half_extents: Vec3,
}

impl Aabb {
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self {
            center: (min + max) * 0.5,
            half_extents: (max - min) * 0.5,
        }
    }
}

/// Bounding sphere of the model in pivot space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelBounds {
    pub center: Vec3,
    pub radius: f32,
}

/// Pivot-space mesh vertices of the loaded model for exact view-space bounds.
#[derive(Debug, Clone, Default)]
pub struct ModelPoints(pub Vec<Vec3>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

#[derive(Debug, Clone)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub srgb: bool,
}

#[derive(Debug, Clone)]
pub struct MaterialData {
    pub base_color: [f32; 4],
    pub base_color_texture: Option<usize>,
    pub metallic: f32,
    pub roughness: f32,
    pub metallic_roughness_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub emissive: [f32; 3],
    pub emissive_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    pub occlusion_strength: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub sheen_color: [f32; 3],
    pub sheen_roughness: f32,
    pub anisotropy_strength: f32,
    pub anisotropy_rotation: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub transmission: f32,
    pub ior: f32,
    pub thickness: f32,
    pub attenuation_color: [f32; 3],
    pub attenuation_distance: f32,
    pub iridescence: f32,
    pub iridescence_ior: f32,
    pub transferred_normals: bool,
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic: 1.0,
            roughness: 1.0,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            emissive: [0.0, 0.0, 0.0],
            emissive_texture: None,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            anisotropy_strength: 0.0,
            anisotropy_rotation: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 1000.0,
            iridescence: 0.0,
            iridescence_ior: 1.3,
            transferred_normals: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadedPrimitive {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub tangents: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub transform: Mat4,
    pub local_aabb: Aabb,
    pub material_index: usize,
    pub submesh_index: usize,
}

#[derive(Debug, Clone)]
pub struct JointInfo {
    pub name: Option<String>,
    pub parent_label: String,
}

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub primitives: Vec<LoadedPrimitive>,
    pub materials: Vec<MaterialData>,
    pub textures: Vec<TextureData>,
    pub bounds: Option<ModelBounds>,
    pub points: ModelPoints,
    pub metadata: Option<UlamMetadata>,
    pub joints: Vec<JointInfo>,
    pub selected_parts: Vec<usize>,
}

/// Options controlling how a glTF/GLB model is loaded and prepared.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LoadOptions {
    pub poses: Vec<JointPose>,
    pub highlights: Vec<String>,
    pub frame_targets: Vec<String>,
    pub hide_targets: Vec<String>,
    pub only_targets: Vec<String>,
    pub keep_full_bounds: bool,
}

impl From<&CliOptions> for LoadOptions {
    fn from(options: &CliOptions) -> Self {
        Self {
            poses: options.poses.clone(),
            highlights: options.highlights.clone(),
            frame_targets: options.frame_targets.clone(),
            hide_targets: options.hide_targets.clone(),
            only_targets: options.only_targets.clone(),
            keep_full_bounds: options.keep_full_bounds,
        }
    }
}

pub fn load_model(path: &Path, options: &LoadOptions) -> Result<LoadedModel, String> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ulam"))
    {
        return load_ulam_scene(path, options);
    }
    let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let patched = texture_ext::patch_gltf_bytes(path, raw);
    load_model_from_bytes(path, &patched, options)
}

#[cfg(feature = "ulam")]
fn load_ulam_scene(path: &Path, options: &LoadOptions) -> Result<LoadedModel, String> {
    let placements = ulam::resolve_scene(path, None)
        .map_err(|e| format!("failed to resolve ulam scene {}: {e}", path.display()))?;
    if placements.is_empty() {
        return Err(format!(
            "ulam scene {} produced no @asset placements (did you run `ulam --export-assets` and mark assets with `@asset`?)",
            path.display()
        ));
    }

    let mut raw_cache: HashMap<std::path::PathBuf, Vec<u8>> = HashMap::new();
    let mut primitives: Vec<LoadedPrimitive> = Vec::new();
    let mut materials: Vec<MaterialData> = Vec::new();
    let mut textures: Vec<TextureData> = Vec::new();
    let mut joints: Vec<JointInfo> = Vec::new();
    let mut submesh_offset = 0usize;

    for placement in &placements {
        let patched = match raw_cache.get(&placement.path) {
            Some(bytes) => bytes.as_slice(),
            None => {
                if !placement.path.exists() {
                    return Err(format!(
                        "missing exported asset '{}' for `{}` — run `ulam --export-assets {}` first",
                        placement.path.display(),
                        placement.key,
                        path.display()
                    ));
                }
                let raw = fs::read(&placement.path).map_err(|e| {
                    format!("failed to read asset {}: {e}", placement.path.display())
                })?;
                let patched = texture_ext::patch_gltf_bytes(&placement.path, raw);
                raw_cache.insert(placement.path.clone(), patched);
                raw_cache.get(&placement.path).unwrap().as_slice()
            }
        };

        let mut resolved_poses = placement.poses.clone();
        if !placement.ik_targets.is_empty() {
            let joint_defs = extract_joint_defs_from_glb(patched);
            if !joint_defs.is_empty() {
                for ik_target in &placement.ik_targets {
                    let overrides =
                        ulam::surface::solve_two_bone_ik(&joint_defs, &resolved_poses, ik_target);
                    resolved_poses.extend(overrides);
                }
            }
        }

        let mut placement_poses: Vec<JointPose> = resolved_poses
            .iter()
            .map(|p| JointPose {
                joint: p.joint.clone(),
                rotation: glam::Quat::from_euler(
                    glam::EulerRot::YXZ,
                    p.yaw_deg.to_radians(),
                    p.pitch_deg.to_radians(),
                    p.roll_deg.to_radians(),
                ),
            })
            .collect();
        let placement_key_lower = placement.key.to_ascii_lowercase();
        for cli_pose in &options.poses {
            let raw_name = cli_pose.joint.to_ascii_lowercase();
            if let Some((scope, joint)) = raw_name.split_once('/') {
                if scope == placement_key_lower {
                    placement_poses.push(JointPose {
                        joint: joint.to_string(),
                        rotation: cli_pose.rotation,
                    });
                }
            } else {
                placement_poses.push(cli_pose.clone());
            }
        }

        let part_options = LoadOptions {
            poses: placement_poses,
            highlights: Vec::new(),
            frame_targets: Vec::new(),
            hide_targets: options.hide_targets.clone(),
            only_targets: options.only_targets.clone(),
            keep_full_bounds: options.keep_full_bounds,
        };

        let loaded = load_model_from_bytes(&placement.path, patched, &part_options)?;
        let placement_mat = Mat4::from_cols_array(&placement.transform.0).transpose();

        let tex_offset = textures.len();
        let mat_offset = materials.len();
        textures.extend(loaded.textures);
        for mut mat in loaded.materials {
            mat.base_color_texture = mat.base_color_texture.map(|i| i + tex_offset);
            mat.metallic_roughness_texture = mat.metallic_roughness_texture.map(|i| i + tex_offset);
            mat.normal_texture = mat.normal_texture.map(|i| i + tex_offset);
            mat.emissive_texture = mat.emissive_texture.map(|i| i + tex_offset);
            mat.occlusion_texture = mat.occlusion_texture.map(|i| i + tex_offset);
            materials.push(mat);
        }
        let mut max_submesh_in_part = 0usize;
        for mut prim in loaded.primitives {
            prim.transform = placement_mat * prim.transform;
            prim.material_index += mat_offset;
            max_submesh_in_part = max_submesh_in_part.max(prim.submesh_index + 1);
            prim.submesh_index += submesh_offset;
            primitives.push(prim);
        }
        submesh_offset += max_submesh_in_part;
        for j in loaded.joints {
            joints.push(JointInfo {
                name: j.name.map(|n| format!("{}/{n}", placement.key)),
                parent_label: j.parent_label,
            });
        }
    }

    let (bounds, points) = measure_primitives(&primitives, &[]);
    Ok(LoadedModel {
        primitives,
        materials,
        textures,
        bounds,
        points,
        metadata: None,
        joints,
        selected_parts: Vec::new(),
    })
}

#[cfg(not(feature = "ulam"))]
fn load_ulam_scene(path: &Path, _options: &LoadOptions) -> Result<LoadedModel, String> {
    Err(format!(
        "cannot load {}: .ulam scene support requires building glbviewer with `--features ulam`",
        path.display()
    ))
}

#[cfg(feature = "ulam")]
fn extract_joint_defs_from_glb(patched: &[u8]) -> Vec<ulam::surface::JointDef> {
    let Ok(gltf) = gltf::Gltf::from_slice(patched) else {
        return Vec::new();
    };
    let Some(skin) = gltf.skins().next() else {
        return Vec::new();
    };
    let skin_nodes: Vec<gltf::Node> = skin.joints().collect();
    if skin_nodes.is_empty() {
        return Vec::new();
    }
    let mut node_to_joint = std::collections::HashMap::with_capacity(skin_nodes.len());
    for (idx, node) in skin_nodes.iter().enumerate() {
        node_to_joint.insert(node.index(), idx as i32);
    }
    let mut parent_of = vec![-1i32; skin_nodes.len()];
    for node in &skin_nodes {
        let p_idx = node_to_joint[&node.index()];
        for child in node.children() {
            if let Some(&c_idx) = node_to_joint.get(&child.index()) {
                parent_of[c_idx as usize] = p_idx;
            }
        }
    }
    let local_pos: Vec<[f32; 3]> = skin_nodes
        .iter()
        .map(|node| node.transform().decomposed().0)
        .collect();
    let mut world_pos = vec![[0.0f32; 3]; skin_nodes.len()];
    let mut computed = vec![false; skin_nodes.len()];
    for _ in 0..skin_nodes.len() {
        let mut progressed = false;
        for i in 0..skin_nodes.len() {
            if computed[i] {
                continue;
            }
            let p = parent_of[i];
            if p < 0 {
                world_pos[i] = local_pos[i];
                computed[i] = true;
                progressed = true;
            } else if computed[p as usize] {
                let pp = world_pos[p as usize];
                world_pos[i] = [
                    pp[0] + local_pos[i][0],
                    pp[1] + local_pos[i][1],
                    pp[2] + local_pos[i][2],
                ];
                computed[i] = true;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    skin_nodes
        .iter()
        .enumerate()
        .map(|(i, node)| ulam::surface::JointDef {
            name: node.name().unwrap_or("").to_string(),
            parent: parent_of[i],
            position: world_pos[i],
            radius: 0.1,
        })
        .collect()
}

fn load_model_from_bytes(
    path: &Path,
    patched: &[u8],
    options: &LoadOptions,
) -> Result<LoadedModel, String> {
    let gltf = gltf::Gltf::from_slice(patched)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;

    let dir = path.parent().unwrap_or(Path::new(""));
    let buffers = load_buffers(&gltf, dir)?;

    let scene = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .ok_or_else(|| "file contains no scenes".to_string())?;

    // Collect skeleton joints across all skins in the glTF, tracking each joint's owning skin name.
    let mut joint_nodes: Vec<usize> = Vec::new();
    let mut joint_skin_names: HashMap<usize, Vec<String>> = HashMap::new();
    let mut skin_node_names: HashMap<usize, String> = HashMap::new();
    for node in gltf.nodes() {
        if let (Some(skin), Some(name)) = (node.skin(), node.name()) {
            skin_node_names
                .entry(skin.index())
                .or_insert_with(|| name.to_ascii_lowercase());
        }
    }
    for skin in gltf.skins() {
        let skin_label = skin
            .name()
            .map(str::to_ascii_lowercase)
            .or_else(|| skin_node_names.get(&skin.index()).cloned());
        for joint in skin.joints() {
            if !joint_nodes.contains(&joint.index()) {
                joint_nodes.push(joint.index());
            }
            if let Some(ref label) = skin_label {
                joint_skin_names
                    .entry(joint.index())
                    .or_default()
                    .push(label.clone());
            }
        }
    }

    // Build parent map for joints.
    let mut node_parent: HashMap<usize, usize> = HashMap::new();
    for node in gltf.nodes() {
        for child in node.children() {
            node_parent.insert(child.index(), node.index());
        }
    }

    let joint_names: Vec<String> = joint_nodes
        .iter()
        .enumerate()
        .map(|(idx, &ni)| {
            gltf.nodes()
                .nth(ni)
                .and_then(|n| n.name().map(str::to_owned))
                .unwrap_or_else(|| format!("joint_{idx}"))
        })
        .collect();

    let joints: Vec<JointInfo> = joint_nodes
        .iter()
        .enumerate()
        .map(|(idx, &ni)| {
            let parent_label = node_parent
                .get(&ni)
                .and_then(|pi| joint_nodes.iter().position(|&j| j == *pi))
                .map(|pi| format!("{} ({pi})", joint_names[pi]))
                .unwrap_or_else(|| "-".to_string());
            JointInfo {
                name: Some(joint_names[idx].clone()),
                parent_label,
            }
        })
        .collect();

    // Compute pose overrides per node index (supports optional `<skin_or_node>/<joint>` scoping).
    let mut pose_rotations: HashMap<usize, Quat> = HashMap::new();
    for pose in &options.poses {
        let matched_nodes =
            matching_joint_nodes(&gltf, &joint_nodes, &joint_skin_names, &pose.joint);
        if matched_nodes.is_empty() {
            return Err(format!(
                "--pose joint '{}' not found in skeleton\n{}",
                pose.joint,
                format_available_joints(&joints)
            ));
        }
        for ni in matched_nodes {
            pose_rotations
                .entry(ni)
                .and_modify(|q| *q *= pose.rotation)
                .or_insert(pose.rotation);
        }
    }

    // Compute world transforms for every node in the scene.
    let mut node_world: HashMap<usize, Mat4> = HashMap::new();
    for root in scene.nodes() {
        compute_node_transforms(&root, Mat4::IDENTITY, &pose_rotations, &mut node_world);
    }

    // Extract metadata from any node in the scene.
    let mut parsed_meta: Option<UlamMetadata> = None;
    for node in gltf.nodes() {
        if parsed_meta.is_none()
            && let Some(extras) = node.extras()
        {
            parsed_meta = metadata::parse_ulam_metadata(
                node.name().map(str::to_owned),
                extras.get(),
            );
        }
    }

    // Load materials & textures.
    let mut textures: Vec<TextureData> = Vec::new();
    let mut tex_cache: HashMap<(usize, bool), usize> = HashMap::new();
    let mut decode_tex = |tex: gltf::Texture<'_>, srgb: bool| -> Option<usize> {
        let img = tex.source();
        let key = (img.index(), srgb);
        if let Some(&idx) = tex_cache.get(&key) {
            return Some(idx);
        }
        let (bytes, mime) = resolve_image_bytes(&img, &buffers, dir)?;
        match texture_ext::decode_image_bytes(&bytes, mime.as_deref()) {
            Ok((width, height, rgba8)) => {
                let idx = textures.len();
                textures.push(TextureData {
                    width,
                    height,
                    rgba8,
                    srgb,
                });
                tex_cache.insert(key, idx);
                Some(idx)
            }
            Err(err) => {
                eprintln!("warning: failed to decode texture {}: {err}", img.index());
                None
            }
        }
    };

    let material_extensions = parse_material_extensions(&patched);

    let mut materials: Vec<MaterialData> = gltf
        .materials()
        .enumerate()
        .map(|(mat_idx, mat)| {
            let pbr = mat.pbr_metallic_roughness();
            let base_color_texture = pbr
                .base_color_texture()
                .and_then(|info| decode_tex(info.texture(), true));
            let metallic_roughness_texture = pbr
                .metallic_roughness_texture()
                .and_then(|info| decode_tex(info.texture(), false));
            let normal_texture = mat
                .normal_texture()
                .and_then(|info| decode_tex(info.texture(), false));
            let emissive_texture = mat
                .emissive_texture()
                .and_then(|info| decode_tex(info.texture(), true));
            let occlusion_texture = mat
                .occlusion_texture()
                .and_then(|info| decode_tex(info.texture(), false));
            let ext = material_extensions.get(&mat_idx).copied().unwrap_or_default();
            let transferred_normals = mat
                .extras()
                .as_ref()
                .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok())
                .and_then(|value| value.get("transferred_normals")?.as_bool())
                .unwrap_or(false);

            MaterialData {
                base_color: pbr.base_color_factor(),
                base_color_texture,
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                metallic_roughness_texture,
                normal_texture,
                normal_scale: mat.normal_texture().map_or(1.0, |n| n.scale()),
                emissive: mat.emissive_factor(),
                emissive_texture,
                occlusion_texture,
                occlusion_strength: mat.occlusion_texture().map_or(1.0, |o| o.strength()),
                alpha_mode: match mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                    gltf::material::AlphaMode::Mask => AlphaMode::Mask,
                    gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                },
                alpha_cutoff: mat.alpha_cutoff().unwrap_or(0.5),
                double_sided: mat.double_sided(),
                sheen_color: ext.sheen_color,
                sheen_roughness: ext.sheen_roughness,
                anisotropy_strength: ext.anisotropy_strength,
                anisotropy_rotation: ext.anisotropy_rotation,
                clearcoat: ext.clearcoat,
                clearcoat_roughness: ext.clearcoat_roughness,
                transmission: ext.transmission,
                ior: ext.ior,
                thickness: ext.thickness,
                attenuation_color: ext.attenuation_color,
                attenuation_distance: ext.attenuation_distance,
                iridescence: ext.iridescence,
                iridescence_ior: ext.iridescence_ior,
                transferred_normals,
            }
        })
        .collect();
    // Default material at the end for primitives without a material.
    let default_mat_idx = materials.len();
    materials.push(MaterialData::default());

    // Parse optional `EXT_mesh_gpu_instancing` node extensions directly from the GLB JSON chunk.
    let gpu_instances = parse_gpu_instancing(&patched, &buffers);

    // Pre-resolve any `--frame` targets that reference joints so we can collect
    // their skinned vertex positions during primitive extraction.
    let mut frame_target_joint_nodes: HashSet<usize> = HashSet::new();
    if !options.frame_targets.is_empty() {
        for name in &options.frame_targets {
            for ni in matching_joint_nodes(&gltf, &joint_nodes, &joint_skin_names, name) {
                frame_target_joint_nodes.insert(ni);
            }
        }
    }

    // Extract primitives in scene traversal order.
    let mut primitives = Vec::new();
    let mut joint_vertex_positions: HashMap<usize, Vec<Vec3>> = HashMap::new();
    for root in scene.nodes() {
        collect_primitives(
            &root,
            &node_world,
            &buffers,
            default_mat_idx,
            &gpu_instances,
            &frame_target_joint_nodes,
            &mut joint_vertex_positions,
            &mut primitives,
        );
    }

    let full_bounds_before_part_filter = measure_primitives(&primitives, &[]);

    // Validate and resolve `--frame` targets (submeshes, zones, and joints).
    let mut frame_submeshes: HashSet<usize> = HashSet::new();
    let mut frame_zone_ranges: HashMap<usize, Vec<[usize; 2]>> = HashMap::new();
    let mut frame_zone_points: Vec<Vec3> = Vec::new();
    if !options.frame_targets.is_empty() {
        let mut missing_frame_targets = Vec::new();
        for name in &options.frame_targets {
            let single = std::slice::from_ref(name);
            let matched_submeshes = parsed_meta
                .as_ref()
                .map(|meta| metadata::matching_submesh_indices(meta, single))
                .unwrap_or_default();
            let matched_zones = parsed_meta
                .as_ref()
                .map(|meta| metadata::matching_zone_ranges(meta, single))
                .unwrap_or_default();
            let matched_joints =
                matching_joint_nodes(&gltf, &joint_nodes, &joint_skin_names, name);
            if matched_submeshes.is_empty() && matched_zones.is_empty() && matched_joints.is_empty()
            {
                missing_frame_targets.push(name.as_str());
            } else {
                frame_submeshes.extend(matched_submeshes);
                for (sm_idx, ranges) in matched_zones {
                    frame_zone_ranges
                        .entry(sm_idx)
                        .or_default()
                        .extend_from_slice(&ranges);
                }
            }
        }
        if !missing_frame_targets.is_empty() {
            return Err(format!(
                "--frame target(s) not found: {}\n{}\n{}",
                missing_frame_targets.join(", "),
                metadata::format_available_parts_and_zones(parsed_meta.as_ref()),
                format_available_joints(&joints)
            ));
        }
        if !frame_zone_ranges.is_empty() {
            for prim in &primitives {
                if let Some(ranges) = frame_zone_ranges.get(&prim.submesh_index) {
                    collect_zone_points(prim, ranges, &mut frame_zone_points);
                }
            }
        }
    }

    if !options.only_targets.is_empty() {
        let Some(meta) = &parsed_meta else {
            return Err(format!(
                "--only target(s) not found: {}\n{}",
                options.only_targets.join(", "),
                metadata::format_available_parts_and_zones(None)
            ));
        };
        let mut missing = Vec::new();
        for name in &options.only_targets {
            let single = std::slice::from_ref(name);
            let submeshes = metadata::matching_submesh_indices(meta, single);
            let zones = metadata::matching_zone_ranges(meta, single);
            if submeshes.is_empty() && zones.is_empty() {
                missing.push(name.as_str());
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "--only target(s) not found: {}\n{}",
                missing.join(", "),
                metadata::format_available_parts_and_zones(Some(meta))
            ));
        }
        let kept_submeshes = metadata::matching_submesh_indices(meta, &options.only_targets);
        let kept_zones = metadata::matching_zone_ranges(meta, &options.only_targets);
        primitives.retain_mut(|p| {
            if kept_submeshes.contains(&p.submesh_index) {
                true
            } else if let Some(ranges) = kept_zones.get(&p.submesh_index) {
                let mut filtered = Vec::new();
                let tri_count = p.indices.len() / 3;
                for &[start, end] in ranges {
                    let s = start.min(tri_count);
                    let e = end.min(tri_count);
                    if e > s {
                        filtered.extend_from_slice(&p.indices[s * 3..e * 3]);
                    }
                }
                p.indices = filtered;
                !p.indices.is_empty()
            } else {
                false
            }
        });
    }

    if !options.hide_targets.is_empty() {
        let Some(meta) = &parsed_meta else {
            return Err(format!(
                "--hide target(s) not found: {}\n{}",
                options.hide_targets.join(", "),
                metadata::format_available_parts_and_zones(None)
            ));
        };
        let mut missing = Vec::new();
        for name in &options.hide_targets {
            let single = std::slice::from_ref(name);
            let submeshes = metadata::matching_submesh_indices(meta, single);
            let zones = metadata::matching_zone_ranges(meta, single);
            if submeshes.is_empty() && zones.is_empty() {
                missing.push(name.as_str());
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "--hide target(s) not found: {}\n{}",
                missing.join(", "),
                metadata::format_available_parts_and_zones(Some(meta))
            ));
        }
        let hidden_submeshes = metadata::matching_submesh_indices(meta, &options.hide_targets);
        let hidden_zones = metadata::matching_zone_ranges(meta, &options.hide_targets);
        primitives.retain_mut(|p| {
            if hidden_submeshes.contains(&p.submesh_index) {
                return false;
            }
            if let Some(ranges) = hidden_zones.get(&p.submesh_index) {
                let tri_count = p.indices.len() / 3;
                let mut filtered = Vec::with_capacity(p.indices.len());
                for tri in 0..tri_count {
                    let is_hidden = ranges.iter().any(|&[s, e]| tri >= s && tri < e);
                    if !is_hidden {
                        filtered.extend_from_slice(&p.indices[tri * 3..tri * 3 + 3]);
                    }
                }
                p.indices = filtered;
                return !p.indices.is_empty();
            }
            true
        });
    }

    let selected_parts = if !options.highlights.is_empty() {
        let Some(meta) = &parsed_meta else {
            return Err(format!(
                "--highlight target(s) not found: {}\n{}",
                options.highlights.join(", "),
                metadata::format_available_parts_and_zones(None)
            ));
        };
        let mut missing = Vec::new();
        for name in &options.highlights {
            let single = std::slice::from_ref(name);
            if metadata::matching_submesh_indices(meta, single).is_empty() {
                missing.push(name.as_str());
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "--highlight target(s) not found: {}\n{}",
                missing.join(", "),
                metadata::format_available_parts_and_zones(Some(meta))
            ));
        }
        let matching = metadata::matching_submesh_indices(meta, &options.highlights);
        meta.submeshes
            .iter()
            .filter(|sm| matching.contains(&sm.index))
            .map(|sm| sm.index)
            .collect()
    } else {
        Vec::new()
    };

    let (bounds, points) = if options.keep_full_bounds {
        full_bounds_before_part_filter
    } else if !options.frame_targets.is_empty() {
        let mut frame_points = Vec::new();
        if !frame_submeshes.is_empty() {
            for prim in primitives
                .iter()
                .filter(|p| frame_submeshes.contains(&p.submesh_index))
            {
                frame_points.reserve(prim.positions.len());
                for &p in &prim.positions {
                    frame_points.push(prim.transform.transform_point3(Vec3::from(p)));
                }
            }
        }
        frame_points.extend(frame_zone_points);
        for &node_index in &frame_target_joint_nodes {
            if let Some(verts) = joint_vertex_positions.get(&node_index)
                && !verts.is_empty()
            {
                frame_points.extend_from_slice(verts);
            } else if let Some(world) = node_world.get(&node_index) {
                frame_points.push(world.transform_point3(Vec3::ZERO));
            }
        }
        if frame_points.is_empty() {
            measure_primitives(&primitives, &[])
        } else {
            measure_points(frame_points)
        }
    } else {
        measure_primitives(&primitives, &selected_parts)
    };

    Ok(LoadedModel {
        primitives,
        materials,
        textures,
        bounds,
        points,
        metadata: parsed_meta,
        joints,
        selected_parts,
    })
}

fn load_buffers(gltf: &gltf::Gltf, dir: &Path) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for buffer in gltf.buffers() {
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => gltf
                .blob
                .clone()
                .ok_or_else(|| "missing GLB binary chunk".to_string())?,
            gltf::buffer::Source::Uri(uri) => resolve_uri_bytes(uri, dir)
                .ok_or_else(|| format!("failed to load buffer URI: {uri}"))?,
        };
        out.push(data);
    }
    Ok(out)
}

fn resolve_image_bytes(
    image: &gltf::Image<'_>,
    buffers: &[Vec<u8>],
    dir: &Path,
) -> Option<(Cow<'static, [u8]>, Option<String>)> {
    match image.source() {
        gltf::image::Source::View { view, mime_type } => {
            let buf = buffers.get(view.buffer().index())?;
            let start = view.offset();
            let end = start.checked_add(view.length())?;
            let slice = buf.get(start..end)?.to_vec();
            Some((Cow::Owned(slice), Some(mime_type.to_string())))
        }
        gltf::image::Source::Uri { uri, mime_type } => {
            let bytes = resolve_uri_bytes(uri, dir)?;
            Some((Cow::Owned(bytes), mime_type.map(str::to_owned)))
        }
    }
}

fn resolve_uri_bytes(uri: &str, dir: &Path) -> Option<Vec<u8>> {
    if let Some(data) = uri.strip_prefix("data:") {
        let (params, payload) = data.split_once(',')?;
        return if params.ends_with(";base64") {
            base64::engine::general_purpose::STANDARD
                .decode(payload)
                .ok()
        } else {
            Some(percent_encoding::percent_decode_str(payload).collect())
        };
    }
    let decoded = percent_encoding::percent_decode_str(uri)
        .decode_utf8()
        .ok()?;
    fs::read(dir.join(decoded.as_ref())).ok()
}

fn compute_node_transforms(
    node: &gltf::Node<'_>,
    parent_world: Mat4,
    pose_rotations: &HashMap<usize, Quat>,
    out: &mut HashMap<usize, Mat4>,
) {
    let (t, mut r, s) = node.transform().decomposed();
    if let Some(&pose_rot) = pose_rotations.get(&node.index()) {
        r = (Quat::from_array(r) * pose_rot).to_array();
    }
    let local = Mat4::from_scale_rotation_translation(
        Vec3::from(s),
        Quat::from_array(r),
        Vec3::from(t),
    );
    let world = parent_world * local;
    out.insert(node.index(), world);
    for child in node.children() {
        compute_node_transforms(&child, world, pose_rotations, out);
    }
}

#[derive(Clone, Copy)]
struct MaterialExtensionData {
    sheen_color: [f32; 3],
    sheen_roughness: f32,
    anisotropy_strength: f32,
    anisotropy_rotation: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    transmission: f32,
    ior: f32,
    thickness: f32,
    attenuation_color: [f32; 3],
    attenuation_distance: f32,
    iridescence: f32,
    iridescence_ior: f32,
}

impl Default for MaterialExtensionData {
    fn default() -> Self {
        Self {
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            anisotropy_strength: 0.0,
            anisotropy_rotation: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 1000.0,
            iridescence: 0.0,
            iridescence_ior: 1.3,
        }
    }
}

/// Parses `KHR_materials_sheen`, `KHR_materials_anisotropy`, `KHR_materials_clearcoat`,
/// `KHR_materials_transmission`, `KHR_materials_ior`, `KHR_materials_volume`, and
/// `KHR_materials_iridescence` factors directly from a GLB JSON chunk.
fn parse_material_extensions(glb_bytes: &[u8]) -> HashMap<usize, MaterialExtensionData> {
    let mut result = HashMap::new();
    if glb_bytes.len() < 20 || &glb_bytes[0..4] != b"glTF" {
        return result;
    }
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    if 20 + json_len > glb_bytes.len() {
        return result;
    }
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&glb_bytes[20..20 + json_len]) else {
        return result;
    };
    let Some(materials) = root.get("materials").and_then(|v| v.as_array()) else {
        return result;
    };
    for (mat_idx, mat) in materials.iter().enumerate() {
        let Some(exts) = mat.get("extensions").and_then(|v| v.as_object()) else {
            continue;
        };
        let mut data = MaterialExtensionData::default();
        let mut found = false;
        if let Some(sheen) = exts.get("KHR_materials_sheen").and_then(|v| v.as_object()) {
            found = true;
            if let Some(arr) = sheen.get("sheenColorFactor").and_then(|v| v.as_array())
                && arr.len() >= 3
                && let (Some(r), Some(g), Some(b)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
            {
                data.sheen_color = [r as f32, g as f32, b as f32];
            }
            if let Some(sr) = sheen.get("sheenRoughnessFactor").and_then(|v| v.as_f64()) {
                data.sheen_roughness = sr as f32;
            }
        }
        if let Some(aniso) = exts.get("KHR_materials_anisotropy").and_then(|v| v.as_object()) {
            found = true;
            if let Some(strength) = aniso.get("anisotropyStrength").and_then(|v| v.as_f64()) {
                data.anisotropy_strength = (strength as f32).clamp(0.0, 1.0);
            }
            if let Some(rotation) = aniso.get("anisotropyRotation").and_then(|v| v.as_f64()) {
                data.anisotropy_rotation = rotation as f32;
            }
        }
        if let Some(cc) = exts.get("KHR_materials_clearcoat").and_then(|v| v.as_object()) {
            found = true;
            if let Some(factor) = cc.get("clearcoatFactor").and_then(|v| v.as_f64()) {
                data.clearcoat = (factor as f32).clamp(0.0, 1.0);
            }
            if let Some(rough) = cc.get("clearcoatRoughnessFactor").and_then(|v| v.as_f64()) {
                data.clearcoat_roughness = (rough as f32).clamp(0.0, 1.0);
            }
        }
        if let Some(tr) = exts.get("KHR_materials_transmission").and_then(|v| v.as_object()) {
            found = true;
            if let Some(factor) = tr.get("transmissionFactor").and_then(|v| v.as_f64()) {
                data.transmission = (factor as f32).clamp(0.0, 1.0);
            }
        }
        if let Some(ior_ext) = exts.get("KHR_materials_ior").and_then(|v| v.as_object()) {
            found = true;
            if let Some(ior_val) = ior_ext.get("ior").and_then(|v| v.as_f64()) {
                data.ior = (ior_val as f32).max(1.0);
            }
        }
        if let Some(vol) = exts.get("KHR_materials_volume").and_then(|v| v.as_object()) {
            found = true;
            if let Some(thick) = vol.get("thicknessFactor").and_then(|v| v.as_f64()) {
                data.thickness = (thick as f32).max(0.0);
            }
            if let Some(arr) = vol.get("attenuationColor").and_then(|v| v.as_array())
                && arr.len() >= 3
                && let (Some(r), Some(g), Some(b)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
            {
                data.attenuation_color = [r as f32, g as f32, b as f32];
            }
            if let Some(dist) = vol.get("attenuationDistance").and_then(|v| v.as_f64()) {
                data.attenuation_distance = (dist as f32).max(1e-4);
            }
        }
        if let Some(irid) = exts.get("KHR_materials_iridescence").and_then(|v| v.as_object()) {
            found = true;
            if let Some(factor) = irid.get("iridescenceFactor").and_then(|v| v.as_f64()) {
                data.iridescence = (factor as f32).clamp(0.0, 1.0);
            }
            if let Some(ior_val) = irid.get("iridescenceIor").and_then(|v| v.as_f64()) {
                data.iridescence_ior = (ior_val as f32).max(1.0);
            }
        }
        if found {
            result.insert(mat_idx, data);
        }
    }
    result
}

struct GpuInstance {
    matrix: Mat4,
    color: Option<[f32; 3]>,
    normal: Option<[f32; 3]>,
    joints: Option<[u16; 4]>,
    weights: Option<[f32; 4]>,
}

/// Parses `EXT_mesh_gpu_instancing` attributes (`TRANSLATION`, `ROTATION`, `SCALE`, `_COLOR_0`,
/// `_NORMAL_0`, `_JOINTS_0`, `_WEIGHTS_0`) directly from a GLB JSON chunk.
fn parse_gpu_instancing(
    glb_bytes: &[u8],
    buffers: &[Vec<u8>],
) -> HashMap<usize, Vec<GpuInstance>> {
    let mut result = HashMap::new();
    if glb_bytes.len() < 20 || &glb_bytes[0..4] != b"glTF" {
        return result;
    }
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    if 20 + json_len > glb_bytes.len() {
        return result;
    }
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&glb_bytes[20..20 + json_len]) else {
        return result;
    };
    let Some(nodes) = root.get("nodes").and_then(|v| v.as_array()) else {
        return result;
    };
    let accessors = root.get("accessors").and_then(|v| v.as_array());
    let buffer_views = root.get("bufferViews").and_then(|v| v.as_array());
    let (Some(accessors), Some(buffer_views)) = (accessors, buffer_views) else {
        return result;
    };

    let read_vec3_acc = |acc_idx: usize| -> Option<Vec<[f32; 3]>> {
        let acc = accessors.get(acc_idx)?;
        if acc.get("componentType")?.as_u64()? != 5126 || acc.get("type")?.as_str()? != "VEC3" {
            return None;
        }
        let count = acc.get("count")?.as_u64()? as usize;
        let acc_offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bv = buffer_views.get(acc.get("bufferView")?.as_u64()? as usize)?;
        let buf_idx = bv.get("buffer")?.as_u64()? as usize;
        let bv_offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
        let buf = buffers.get(buf_idx)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = bv_offset + acc_offset + i * stride;
            if base + 12 > buf.len() {
                return None;
            }
            out.push([
                f32::from_le_bytes(buf[base..base + 4].try_into().unwrap()),
                f32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap()),
                f32::from_le_bytes(buf[base + 8..base + 12].try_into().unwrap()),
            ]);
        }
        Some(out)
    };
    let read_vec4_acc = |acc_idx: usize| -> Option<Vec<[f32; 4]>> {
        let acc = accessors.get(acc_idx)?;
        if acc.get("componentType")?.as_u64()? != 5126 || acc.get("type")?.as_str()? != "VEC4" {
            return None;
        }
        let count = acc.get("count")?.as_u64()? as usize;
        let acc_offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bv = buffer_views.get(acc.get("bufferView")?.as_u64()? as usize)?;
        let buf_idx = bv.get("buffer")?.as_u64()? as usize;
        let bv_offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
        let buf = buffers.get(buf_idx)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = bv_offset + acc_offset + i * stride;
            if base + 16 > buf.len() {
                return None;
            }
            out.push([
                f32::from_le_bytes(buf[base..base + 4].try_into().unwrap()),
                f32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap()),
                f32::from_le_bytes(buf[base + 8..base + 12].try_into().unwrap()),
                f32::from_le_bytes(buf[base + 12..base + 16].try_into().unwrap()),
            ]);
        }
        Some(out)
    };

    let read_u16_vec4_acc = |acc_idx: usize| -> Option<Vec<[u16; 4]>> {
        let acc = accessors.get(acc_idx)?;
        if acc.get("componentType")?.as_u64()? != 5123 || acc.get("type")?.as_str()? != "VEC4" {
            return None;
        }
        let count = acc.get("count")?.as_u64()? as usize;
        let acc_offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bv = buffer_views.get(acc.get("bufferView")?.as_u64()? as usize)?;
        let buf_idx = bv.get("buffer")?.as_u64()? as usize;
        let bv_offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let buf = buffers.get(buf_idx)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = bv_offset + acc_offset + i * stride;
            if base + 8 > buf.len() {
                return None;
            }
            out.push([
                u16::from_le_bytes(buf[base..base + 2].try_into().unwrap()),
                u16::from_le_bytes(buf[base + 2..base + 4].try_into().unwrap()),
                u16::from_le_bytes(buf[base + 4..base + 6].try_into().unwrap()),
                u16::from_le_bytes(buf[base + 6..base + 8].try_into().unwrap()),
            ]);
        }
        Some(out)
    };

    for (node_idx, node) in nodes.iter().enumerate() {
        let Some(attrs) = node
            .get("extensions")
            .and_then(|e| e.get("EXT_mesh_gpu_instancing"))
            .and_then(|g| g.get("attributes"))
            .and_then(|a| a.as_object())
        else {
            continue;
        };
        let translations = attrs
            .get("TRANSLATION")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec3_acc(i as usize));
        let rotations = attrs
            .get("ROTATION")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec4_acc(i as usize));
        let scales = attrs
            .get("SCALE")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec3_acc(i as usize));
        let colors = attrs
            .get("_COLOR_0")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec3_acc(i as usize));
        let normals = attrs
            .get("_NORMAL_0")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec3_acc(i as usize));
        let joints = attrs
            .get("_JOINTS_0")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_u16_vec4_acc(i as usize));
        let weights = attrs
            .get("_WEIGHTS_0")
            .and_then(|v| v.as_u64())
            .and_then(|i| read_vec4_acc(i as usize));

        let count = translations
            .as_ref()
            .map(Vec::len)
            .or_else(|| rotations.as_ref().map(Vec::len))
            .or_else(|| scales.as_ref().map(Vec::len))
            .unwrap_or(0);
        if count == 0 {
            continue;
        }
        let mut instances = Vec::with_capacity(count);
        for i in 0..count {
            let t = translations
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let r = rotations
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s = scales
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or([1.0, 1.0, 1.0]);
            let mat = Mat4::from_scale_rotation_translation(
                Vec3::from(s),
                glam::Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
                Vec3::from(t),
            );
            let col = colors.as_ref().and_then(|v| v.get(i)).copied();
            let normal = normals.as_ref().and_then(|v| v.get(i)).copied();
            let j = joints.as_ref().and_then(|v| v.get(i)).copied();
            let w = weights.as_ref().and_then(|v| v.get(i)).copied();
            instances.push(GpuInstance {
                matrix: mat,
                color: col,
                normal,
                joints: j,
                weights: w,
            });
        }
        result.insert(node_idx, instances);
    }
    result
}

fn collect_primitives(
    node: &gltf::Node<'_>,
    node_world: &HashMap<usize, Mat4>,
    buffers: &[Vec<u8>],
    default_mat_idx: usize,
    gpu_instances: &HashMap<usize, Vec<GpuInstance>>,
    target_joint_nodes: &HashSet<usize>,
    joint_vertex_positions: &mut HashMap<usize, Vec<Vec3>>,
    out: &mut Vec<LoadedPrimitive>,
) {
    let world_tf = node_world.get(&node.index()).copied().unwrap_or(Mat4::IDENTITY);

    // Build skinning matrices and joint node mapping if this node has a skin.
    let skin_joint_nodes: Option<Vec<usize>> = node
        .skin()
        .map(|skin| skin.joints().map(|j| j.index()).collect());
    let skin_mats: Option<Vec<Mat4>> = node.skin().map(|skin| {
        let reader = skin.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));
        let inv_binds: Vec<Mat4> = reader
            .read_inverse_bind_matrices()
            .map(|iter| iter.map(|m| Mat4::from_cols_array_2d(&m)).collect())
            .unwrap_or_default();
        let inv_mesh = world_tf.inverse();
        skin.joints()
            .enumerate()
            .map(|(i, joint)| {
                let j_world = node_world
                    .get(&joint.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let ibm = inv_binds.get(i).copied().unwrap_or(Mat4::IDENTITY);
                inv_mesh * j_world * ibm
            })
            .collect()
    });

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let mut positions: Vec<[f32; 3]> = pos_iter.collect();
            if positions.is_empty() {
                continue;
            }

            let indices: Vec<u32> = if let Some(idx_reader) = reader.read_indices() {
                idx_reader.into_u32().collect()
            } else {
                (0..positions.len() as u32).collect()
            };

            let mut normals: Vec<[f32; 3]> = if let Some(n_iter) = reader.read_normals() {
                n_iter.collect()
            } else {
                compute_flat_normals(&positions, &indices)
            };

            // Apply CPU skinning if present so posed skeletons deform properly.
            if let Some(mats) = &skin_mats
                && let (Some(joints_iter), Some(weights_iter)) =
                    (reader.read_joints(0), reader.read_weights(0))
            {
                let joints: Vec<[u16; 4]> = joints_iter.into_u16().collect();
                let weights: Vec<[f32; 4]> = weights_iter.into_f32().collect();
                let collect_joint_verts = !target_joint_nodes.is_empty();
                for (i, pos) in positions.iter_mut().enumerate() {
                    let j = joints.get(i).copied().unwrap_or([0; 4]);
                    let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                    let skin_mat = mats.get(j[0] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[0]
                        + mats.get(j[1] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[1]
                        + mats.get(j[2] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[2]
                        + mats.get(j[3] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[3];
                    *pos = skin_mat.transform_point3(Vec3::from(*pos)).to_array();
                    if collect_joint_verts
                        && let Some(skin_nodes) = &skin_joint_nodes
                    {
                        for k in 0..4 {
                            if w[k] > 0.0
                                && let Some(&ni) = skin_nodes.get(j[k] as usize)
                                && target_joint_nodes.contains(&ni)
                            {
                                joint_vertex_positions
                                    .entry(ni)
                                    .or_default()
                                    .push(world_tf.transform_point3(Vec3::from(*pos)));
                            }
                        }
                    }
                    let normal_mat = Mat3::from_mat4(skin_mat).inverse().transpose();
                    normals[i] = (normal_mat * Vec3::from(normals[i]))
                        .normalize_or_zero()
                        .to_array();
                }
            }

            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

            let colors: Vec<[f32; 4]> = reader
                .read_colors(0)
                .map(|iter| iter.into_rgba_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);

            let tangents: Vec<[f32; 4]> = reader
                .read_tangents()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 1.0]; positions.len()]);

            let mut min = Vec3::INFINITY;
            let mut max = Vec3::NEG_INFINITY;
            for &p in &positions {
                let v = Vec3::from(p);
                min = min.min(v);
                max = max.max(v);
            }
            let local_aabb = Aabb::from_min_max(min, max);
            let submesh_index = out.len();
            let material_index = prim.material().index().unwrap_or(default_mat_idx);

            if let Some(instances) = gpu_instances.get(&node.index()) {
                for inst in instances {
                    let inst_colors = if let Some([cr, cg, cb]) = inst.color {
                        colors
                            .iter()
                            .map(|c| [c[0] * cr, c[1] * cg, c[2] * cb, c[3]])
                            .collect()
                    } else {
                        colors.clone()
                    };
                    let mut inst_positions = positions.clone();
                    let mut inst_normals = normals.clone();
                    let mut inst_transform = world_tf * inst.matrix;
                    let override_normal = inst
                        .normal
                        .map(Vec3::from)
                        .filter(|n| n.length_squared() > 0.25);
                    if let (Some(mats), Some(j), Some(w)) = (&skin_mats, inst.joints, inst.weights) {
                        let skin_mat = mats.get(j[0] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[0]
                            + mats.get(j[1] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[1]
                            + mats.get(j[2] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[2]
                            + mats.get(j[3] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[3];
                        let xform = skin_mat * inst.matrix;
                        for pos in &mut inst_positions {
                            *pos = xform.transform_point3(Vec3::from(*pos)).to_array();
                        }
                        if let Some(node_normal) = override_normal {
                            let skin_normal_mat = Mat3::from_mat4(skin_mat).inverse().transpose();
                            let skinned_normal = (skin_normal_mat * node_normal)
                                .normalize_or_zero()
                                .to_array();
                            inst_normals.fill(skinned_normal);
                        } else {
                            for nrm in &mut inst_normals {
                                *nrm = xform
                                    .transform_vector3(Vec3::from(*nrm))
                                    .normalize_or_zero()
                                    .to_array();
                            }
                        }
                        inst_transform = world_tf;
                        if !target_joint_nodes.is_empty()
                            && let Some(skin_nodes) = &skin_joint_nodes
                        {
                            for k in 0..4 {
                                if w[k] > 0.0
                                    && let Some(&ni) = skin_nodes.get(j[k] as usize)
                                    && target_joint_nodes.contains(&ni)
                                {
                                    let entry = joint_vertex_positions.entry(ni).or_default();
                                    entry.reserve(inst_positions.len());
                                    for &pos in &inst_positions {
                                        entry.push(inst_transform.transform_point3(Vec3::from(pos)));
                                    }
                                }
                            }
                        }
                    } else if let Some(node_normal) = override_normal {
                        // Pre-multiply by inst.matrix^T so normal_mat((world_tf * inst.matrix)^-T)
                        // cancels inst.matrix and yields world_tf^-T * node_normal.
                        let pre_normal = if inst.matrix.determinant().abs() > 1e-12 {
                            (Mat3::from_mat4(inst.matrix).transpose() * node_normal).to_array()
                        } else {
                            node_normal.to_array()
                        };
                        inst_normals.fill(pre_normal);
                    }
                    out.push(LoadedPrimitive {
                        positions: inst_positions,
                        normals: inst_normals,
                        uvs: uvs.clone(),
                        colors: inst_colors,
                        tangents: tangents.clone(),
                        indices: indices.clone(),
                        transform: inst_transform,
                        local_aabb,
                        material_index,
                        submesh_index,
                    });
                }
            } else {
                out.push(LoadedPrimitive {
                    positions,
                    normals,
                    uvs,
                    colors,
                    tangents,
                    indices,
                    transform: world_tf,
                    local_aabb,
                    material_index,
                    submesh_index,
                });
            }
        }
    }

    for child in node.children() {
        collect_primitives(
            &child,
            node_world,
            buffers,
            default_mat_idx,
            gpu_instances,
            target_joint_nodes,
            joint_vertex_positions,
            out,
        );
    }
}

fn compute_flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let a = Vec3::from(positions[tri[0] as usize]);
        let b = Vec3::from(positions[tri[1] as usize]);
        let c = Vec3::from(positions[tri[2] as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero().to_array();
        normals[tri[0] as usize] = n;
        normals[tri[1] as usize] = n;
        normals[tri[2] as usize] = n;
    }
    normals
}

/// Computes the bounding sphere enclosing `selected_parts`, or all `primitives` when
/// `selected_parts` is empty.
pub fn bounds_for_selection(
    primitives: &[LoadedPrimitive],
    selected_parts: &[usize],
) -> Option<ModelBounds> {
    let filtered = primitives
        .iter()
        .filter(|p| selected_parts.is_empty() || selected_parts.contains(&p.submesh_index));
    bounding_sphere(filtered.map(|p| (p.local_aabb, p.transform)))
        .map(|(center, radius)| ModelBounds { center, radius })
}

fn matching_joint_nodes(
    gltf: &gltf::Gltf,
    joint_nodes: &[usize],
    joint_skin_names: &HashMap<usize, Vec<String>>,
    query: &str,
) -> Vec<usize> {
    let target_raw = query.to_ascii_lowercase();
    let (scope, target) = match target_raw.split_once('/') {
        Some((s, j)) => (Some(s), j),
        None => (None, target_raw.as_str()),
    };
    let mut matched = Vec::new();
    for &ni in joint_nodes {
        if let Some(scope_name) = scope {
            let in_scope = joint_skin_names
                .get(&ni)
                .is_some_and(|names| names.iter().any(|n| n == scope_name));
            if !in_scope {
                continue;
            }
        }
        if let Some(node) = gltf.nodes().nth(ni)
            && node
                .name()
                .is_some_and(|n| n.to_ascii_lowercase() == target)
        {
            matched.push(ni);
        }
    }
    matched
}

fn format_available_joints(joints: &[JointInfo]) -> String {
    if joints.is_empty() {
        return "available joints: none (no skeleton found)".to_string();
    }
    let names: Vec<&str> = joints
        .iter()
        .filter_map(|j| j.name.as_deref())
        .collect();
    format!("available joints: {}", names.join(", "))
}

fn collect_zone_points(prim: &LoadedPrimitive, ranges: &[[usize; 2]], out: &mut Vec<Vec3>) {
    let tri_count = prim.indices.len() / 3;
    let mut seen: HashSet<u32> = HashSet::new();
    for &[start, end] in ranges {
        let s = start.min(tri_count);
        let e = end.min(tri_count);
        for &idx in &prim.indices[s * 3..e * 3] {
            if seen.insert(idx)
                && let Some(&pos) = prim.positions.get(idx as usize)
            {
                out.push(prim.transform.transform_point3(Vec3::from(pos)));
            }
        }
    }
}

fn measure_points(points: Vec<Vec3>) -> (Option<ModelBounds>, ModelPoints) {
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    for &p in &points {
        min = min.min(p);
        max = max.max(p);
    }
    let bounds = min.is_finite().then(|| ModelBounds {
        center: (min + max) / 2.0,
        radius: ((max - min).length() / 2.0).max(1e-3),
    });
    (bounds, ModelPoints(points))
}

fn measure_primitives(
    primitives: &[LoadedPrimitive],
    selected_parts: &[usize],
) -> (Option<ModelBounds>, ModelPoints) {
    let bounds = bounds_for_selection(primitives, selected_parts);

    let mut points = Vec::new();
    for prim in primitives
        .iter()
        .filter(|p| selected_parts.is_empty() || selected_parts.contains(&p.submesh_index))
    {
        points.reserve(prim.positions.len());
        for &p in &prim.positions {
            points.push(prim.transform.transform_point3(Vec3::from(p)));
        }
    }

    (bounds, ModelPoints(points))
}

/// Centre and radius of a sphere enclosing all the given local-space boxes
/// after transforming each one, or `None` if there are no boxes.
pub fn bounding_sphere(boxes: impl IntoIterator<Item = (Aabb, Mat4)>) -> Option<(Vec3, f32)> {
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    for (aabb, transform) in boxes {
        let (center, half) = (aabb.center, aabb.half_extents);
        for i in 0..8 {
            let sign = Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            let corner = transform.transform_point3(center + half * sign);
            min = min.min(corner);
            max = max.max(corner);
        }
    }
    min.is_finite()
        .then(|| ((min + max) / 2.0, ((max - min).length() / 2.0).max(1e-3)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box() -> Aabb {
        Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0))
    }

    #[test]
    fn no_boxes_has_no_bounds() {
        assert_eq!(bounding_sphere([]), None);
    }

    #[test]
    fn single_box_at_origin() {
        let (center, radius) = bounding_sphere([(unit_box(), Mat4::IDENTITY)]).unwrap();
        assert!(center.abs_diff_eq(Vec3::ZERO, 1e-6));
        assert!((radius - 3f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn applies_transforms_and_merges_boxes() {
        let left = Mat4::from_translation(Vec3::new(-4.0, 0.0, 0.0));
        let right = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::IDENTITY,
            Vec3::new(10.0, 0.0, 0.0),
        );
        let (center, _) = bounding_sphere([(unit_box(), left), (unit_box(), right)]).unwrap();
        // x spans -5..12, y and z span -2..2.
        assert!(center.abs_diff_eq(Vec3::new(3.5, 0.0, 0.0), 1e-6));
    }

    fn make_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while bin_bytes.len() % 4 != 0 {
            bin_bytes.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + if bin_bytes.is_empty() { 0 } else { 8 + bin_bytes.len() };
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json_bytes);
        if !bin_bytes.is_empty() {
            out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(b"BIN\0");
            out.extend_from_slice(&bin_bytes);
        }
        out
    }

    #[test]
    fn parses_optional_instance_normal_attribute() {
        let mut bin = Vec::new();
        // Accessor 0: TRANSLATION (2 vec3)
        for v in [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        // Accessor 1: _NORMAL_0 (2 vec3)
        for v in [0.0f32, 1.0, 0.0, 0.0, 0.0, -1.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let json = r#"{
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 24 },
                { "buffer": 0, "byteOffset": 24, "byteLength": 24 }
            ],
            "nodes": [
                {
                    "extensions": {
                        "EXT_mesh_gpu_instancing": {
                            "attributes": { "TRANSLATION": 0, "_NORMAL_0": 1 }
                        }
                    }
                },
                {
                    "extensions": {
                        "EXT_mesh_gpu_instancing": {
                            "attributes": { "TRANSLATION": 0 }
                        }
                    }
                }
            ]
        }"#;
        let glb = make_glb(json, &bin);
        let parsed = parse_gpu_instancing(&glb, &[bin]);
        let with_normals = parsed.get(&0).expect("node 0 instances");
        assert_eq!(with_normals.len(), 2);
        assert_eq!(with_normals[0].normal, Some([0.0, 1.0, 0.0]));
        assert_eq!(with_normals[1].normal, Some([0.0, 0.0, -1.0]));

        let without_normals = parsed.get(&1).expect("node 1 instances");
        assert_eq!(without_normals.len(), 2);
        assert_eq!(without_normals[0].normal, None);
        assert_eq!(without_normals[1].normal, None);
    }

    #[test]
    fn parses_sheen_and_anisotropy_material_extensions() {
        let json = r#"{
            "materials": [
                {
                    "extensions": {
                        "KHR_materials_sheen": {
                            "sheenColorFactor": [0.9, 0.8, 0.7],
                            "sheenRoughnessFactor": 0.4
                        },
                        "KHR_materials_anisotropy": {
                            "anisotropyStrength": 0.65,
                            "anisotropyRotation": 0.25
                        }
                    }
                },
                {}
            ]
        }"#;
        let glb = make_glb(json, &[]);
        let parsed = parse_material_extensions(&glb);
        let ext = parsed.get(&0).expect("material 0 extensions");
        assert_eq!(ext.sheen_color, [0.9, 0.8, 0.7]);
        assert!((ext.sheen_roughness - 0.4).abs() < 1e-6);
        assert!((ext.anisotropy_strength - 0.65).abs() < 1e-6);
        assert!((ext.anisotropy_rotation - 0.25).abs() < 1e-6);
        assert!(!parsed.contains_key(&1));
    }

    #[cfg(feature = "ulam")]
    #[test]
    fn frog_pond_runtime_matches_merged_geometry() {
        let scene_path = Path::new("../examples/frog_pond.ulam");
        let merged_path = Path::new("../examples/frog_pond.glb");
        if !scene_path.exists() || !merged_path.exists() {
            return;
        }
        let opts = LoadOptions::default();
        let runtime = load_ulam_scene(scene_path, &opts).expect("load runtime ulam scene");
        let merged = load_model(merged_path, &opts).expect("load merged glb");

        let rb = runtime.bounds.expect("runtime bounds");
        let mb = merged.bounds.expect("merged bounds");
        // Compare all 4 frog_skin primitives in exact world space (applying `prim.transform`)
        let runtime_frog_prims: Vec<&LoadedPrimitive> = runtime
            .primitives
            .iter()
            .filter(|p| p.positions.len() > 9500 && p.positions.len() < 10300)
            .collect();
        let merged_frog_prims: Vec<&LoadedPrimitive> = merged
            .primitives
            .iter()
            .filter(|p| p.positions.len() > 9500 && p.positions.len() < 10300)
            .collect();
        assert_eq!(runtime_frog_prims.len(), merged_frog_prims.len(), "frog_skin count mismatch");
        eprintln!(
            "runtime_bounds=({:?}, {:.4}) merged_bounds=({:?}, {:.4})  frog_skins={}",
            rb.center, rb.radius, mb.center, mb.radius, runtime_frog_prims.len()
        );
        let mut worst = 0.0f32;
        for (i, (rp, mp)) in runtime_frog_prims.iter().zip(merged_frog_prims.iter()).enumerate() {
            let mut max_v_err = 0.0f32;
            let mut max_v_sample = (Vec3::ZERO, Vec3::ZERO);
            for (rv, mv) in rp.positions.iter().zip(mp.positions.iter()) {
                let rw = rp.transform.transform_point3(Vec3::from_array(*rv));
                let mw = mp.transform.transform_point3(Vec3::from_array(*mv));
                let d = rw.distance(mw);
                if d > max_v_err {
                    max_v_err = d;
                    max_v_sample = (rw, mw);
                }
            }
            eprintln!(
                "  frog {i}: max_v_err={max_v_err:.4} runtime={:?} merged={:?}",
                max_v_sample.0, max_v_sample.1
            );
            if max_v_err > worst {
                worst = max_v_err;
            }
        }
        assert!(
            worst < 1e-3,
            "runtime vs merged posed frog vertex mismatch: worst_vert={worst:.6}"
        );
    }

    fn build_skinned_zone_test_glb() -> Vec<u8> {
        // Two triangles along X: tri 0 in [0..1] (weighted to joint_a),
        // tri 1 in [10..11] (weighted to joint_b). Also includes unskinned joint_empty at (20, 0, 0).
        let positions: [[f32; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ];
        let indices: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let joints_attr: [[u8; 4]; 6] = [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ];
        let weights_attr: [[f32; 4]; 6] = [[1.0, 0.0, 0.0, 0.0]; 6];

        let mut bin = Vec::new();
        let pos_offset = bin.len();
        for p in &positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_offset;

        let idx_offset = bin.len();
        for i in &indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_offset;

        // Pad to 4-byte alignment
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let jnt_offset = bin.len();
        for j in &joints_attr {
            bin.extend_from_slice(j);
        }
        let jnt_len = bin.len() - jnt_offset;

        let wgt_offset = bin.len();
        for w in &weights_attr {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let wgt_len = bin.len() - wgt_offset;

        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2, 3] }],
            "nodes": [
                { "name": "mesh_root", "mesh": 0, "skin": 0, "extras": {
                    "ulam": {
                        "version": 1,
                        "inputs": ["test.ulam"],
                        "entry": "test",
                        "bounds": { "min": [0.0, 0.0, 0.0], "max": [11.0, 1.0, 0.0], "center": [5.5, 0.5, 0.0], "size": [11.0, 1.0, 0.0] },
                        "stats": { "submeshes": 1, "vertices": 6, "triangles": 2 },
                        "submeshes": [{
                            "index": 0,
                            "name": "body",
                            "vertices": 6,
                            "triangles": 2,
                            "bounds": { "min": [0.0, 0.0, 0.0], "max": [11.0, 1.0, 0.0], "center": [5.5, 0.5, 0.0], "size": [11.0, 1.0, 0.0] },
                            "zones": [
                                { "name": "left_zone", "ranges": [[0, 1]] },
                                { "name": "right_zone", "ranges": [[1, 2]] }
                            ]
                        }]
                    }
                }},
                { "name": "joint_a", "translation": [0.0, 0.0, 0.0] },
                { "name": "joint_b", "translation": [0.0, 0.0, 0.0] },
                { "name": "joint_empty", "translation": [20.0, 0.0, 0.0] }
            ],
            "skins": [{ "joints": [1, 2, 3] }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "JOINTS_0": 2,
                        "WEIGHTS_0": 3
                    },
                    "indices": 1
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len },
                { "buffer": 0, "byteOffset": jnt_offset, "byteLength": jnt_len },
                { "buffer": 0, "byteOffset": wgt_offset, "byteLength": wgt_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [11.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5121, "count": 6, "type": "VEC4" },
                { "bufferView": 3, "componentType": 5126, "count": 6, "type": "VEC4" }
            ]
        });

        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn frame_zone_and_joint_bounds_and_missing_target_errors() {
        let glb = build_skinned_zone_test_glb();
        let path = Path::new("test_frame_targets.glb");

        // Frame zone "right_zone" -> covers [10..11] x [0..1]
        let zone_opts = LoadOptions {
            frame_targets: vec!["right_zone".to_string()],
            ..Default::default()
        };
        let loaded = load_model_from_bytes(path, &glb, &zone_opts).expect("load right_zone");
        let b = loaded.bounds.expect("zone bounds");
        assert!(b.center.abs_diff_eq(Vec3::new(10.5, 0.5, 0.0), 1e-4));

        // Frame joint "joint_a" -> covers skinned vertices in [0..1] x [0..1]
        let joint_opts = LoadOptions {
            frame_targets: vec!["joint_a".to_string()],
            ..Default::default()
        };
        let loaded = load_model_from_bytes(path, &glb, &joint_opts).expect("load joint_a");
        let b = loaded.bounds.expect("joint_a bounds");
        assert!(b.center.abs_diff_eq(Vec3::new(0.5, 0.5, 0.0), 1e-4));

        // Frame unskinned joint "joint_empty" -> falls back to world position (20, 0, 0)
        let empty_joint_opts = LoadOptions {
            frame_targets: vec!["joint_empty".to_string()],
            ..Default::default()
        };
        let loaded = load_model_from_bytes(path, &glb, &empty_joint_opts).expect("load joint_empty");
        let b = loaded.bounds.expect("joint_empty bounds");
        assert!(b.center.abs_diff_eq(Vec3::new(20.0, 0.0, 0.0), 1e-4));

        // Missing --frame target errors and lists available parts, zones, and joints
        let missing_frame = LoadOptions {
            frame_targets: vec!["does_not_exist".to_string()],
            ..Default::default()
        };
        let err = load_model_from_bytes(path, &glb, &missing_frame).unwrap_err();
        assert!(err.contains("does_not_exist"), "{err}");
        assert!(err.contains("body"), "{err}");
        assert!(err.contains("left_zone"), "{err}");
        assert!(err.contains("right_zone"), "{err}");
        assert!(err.contains("joint_a"), "{err}");
        assert!(err.contains("joint_b"), "{err}");
        assert!(err.contains("joint_empty"), "{err}");

        // Missing --only target errors and lists available parts and zones
        let missing_only = LoadOptions {
            only_targets: vec!["nope".to_string()],
            ..Default::default()
        };
        let err = load_model_from_bytes(path, &glb, &missing_only).unwrap_err();
        assert!(err.contains("nope"), "{err}");
        assert!(err.contains("body"), "{err}");
        assert!(err.contains("left_zone"), "{err}");

        // Missing --pose joint errors and lists available joints
        let missing_pose = LoadOptions {
            poses: vec![JointPose {
                joint: "missing_bone".to_string(),
                rotation: Quat::IDENTITY,
            }],
            ..Default::default()
        };
        let err = load_model_from_bytes(path, &glb, &missing_pose).unwrap_err();
        assert!(err.contains("missing_bone"), "{err}");
        assert!(err.contains("joint_a"), "{err}");
    }
}
