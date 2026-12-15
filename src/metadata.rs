//! Consumes embedded `extras.ulam` glTF metadata for part picking,
//! part-based framing, metadata inspection, and gizmo visualisation helpers.

use std::collections::HashSet;

use bevy::{
    camera::primitives::Aabb,
    gltf::GltfExtras,
    math::Affine3A,
    mesh::{Indices, VertexAttributeValues, skinning::SkinnedMesh},
    prelude::*,
    window::PrimaryWindow,
};
use serde_json::Value;

use crate::{
    camera::{self, Zoom},
    cli::{CliOptions, RenderSize},
    model::{Model, ModelAssetsLoaded, ModelBounds, Pivot},
};

pub struct MetadataPlugin;

impl Plugin for MetadataPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SelectedParts>()
            .init_resource::<ShowHelpers>()
            .init_resource::<ClickTracker>()
            .add_systems(Startup, init_helpers_from_cli)
            .add_systems(
                Update,
                (
                    extract_metadata.run_if(not(resource_exists::<ModelMetadata>)),
                    apply_joint_poses_and_list
                        .run_if(resource_exists::<ModelAssetsLoaded>)
                        .run_if(not(resource_exists::<JointPosesApplied>)),
                    pick_part_on_click,
                    handle_metadata_keys,
                    draw_helpers,
                ),
            );
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamBounds {
    pub min: Vec3,
    pub max: Vec3,
    pub center: Vec3,
    pub size: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamCoordinateSystem {
    pub up: Vec3,
    pub forward: Vec3,
    pub handedness: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamParam {
    pub name: String,
    pub ty: String,
    pub value: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamSdfGrid {
    pub res: [usize; 3],
    pub voxel_min: Vec3,
    pub voxel_max: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamSubmesh {
    pub index: usize,
    pub name: Option<String>,
    pub vertices: usize,
    pub triangles: usize,
    pub bounds: UlamBounds,
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_mode: Option<String>,
    pub texture_size: Option<(u32, u32)>,
    pub sdf_grid: Option<UlamSdfGrid>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UlamMetadata {
    pub node_name: Option<String>,
    pub version: u64,
    pub inputs: Vec<String>,
    pub entry: String,
    pub coordinate_system: Option<UlamCoordinateSystem>,
    pub bounds: UlamBounds,
    pub submesh_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub parameters: Vec<UlamParam>,
    pub submeshes: Vec<UlamSubmesh>,
}

#[derive(Resource, Debug, Clone)]
pub struct ModelMetadata(pub UlamMetadata);

/// Ordered list of spawned `Mesh3d` entities matching `submeshes[i]`.
#[derive(Resource, Debug, Clone, Default)]
pub struct SubmeshEntities(pub Vec<Entity>);

/// Currently picked / focused submesh indices.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq)]
pub struct SelectedParts(pub Vec<usize>);

/// Whether bounding-box and coordinate-axis visualisation helpers are drawn.
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShowHelpers(pub bool);

#[derive(Resource, Debug, Default)]
struct ClickTracker {
    press_pos: Option<Vec2>,
}

fn init_helpers_from_cli(mut helpers: ResMut<ShowHelpers>, options: Option<Res<CliOptions>>) {
    if options.is_some_and(|o| o.helpers) {
        helpers.0 = true;
    }
}

fn parse_vec3(v: &Value) -> Option<Vec3> {
    let arr = v.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some(Vec3::new(
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ))
}

fn parse_bounds(v: &Value) -> Option<UlamBounds> {
    let min = parse_vec3(v.get("min")?)?;
    let max = parse_vec3(v.get("max")?)?;
    let center = v
        .get("center")
        .and_then(parse_vec3)
        .unwrap_or_else(|| (min + max) * 0.5);
    let size = v
        .get("size")
        .and_then(parse_vec3)
        .unwrap_or_else(|| max - min);
    Some(UlamBounds {
        min,
        max,
        center,
        size,
    })
}

pub fn parse_ulam_metadata(node_name: Option<String>, raw_extras: &str) -> Option<UlamMetadata> {
    let root: Value = serde_json::from_str(raw_extras).ok()?;
    let ulam = root.get("ulam")?;
    let version = ulam.get("version").and_then(|v| v.as_u64()).unwrap_or(1);
    let inputs = ulam
        .get("inputs")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let entry = ulam
        .get("entry")
        .and_then(|v| v.as_str())
        .unwrap_or("main")
        .to_owned();
    let coordinate_system = ulam.get("coordinate_system").and_then(|cs| {
        Some(UlamCoordinateSystem {
            up: parse_vec3(cs.get("up")?)?,
            forward: parse_vec3(cs.get("forward")?)?,
            handedness: cs
                .get("handedness")
                .and_then(|v| v.as_str())
                .unwrap_or("right")
                .to_owned(),
        })
    });
    let bounds = ulam.get("bounds").and_then(parse_bounds)?;
    let stats = ulam.get("stats");
    let submesh_count = stats
        .and_then(|s| s.get("submeshes"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let vertex_count = stats
        .and_then(|s| s.get("vertices"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let triangle_count = stats
        .and_then(|s| s.get("triangles"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;

    let parameters = ulam
        .get("parameters")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|p| {
                    let name = p.get("name")?.as_str()?.to_owned();
                    let ty = p.get("type")?.as_str()?.to_owned();
                    let value = match p.get("value") {
                        Some(Value::Null) | None => "null".to_owned(),
                        Some(other) => other.to_string(),
                    };
                    let source = p
                        .get("source")
                        .and_then(|v| v.as_str())
                        .unwrap_or("default")
                        .to_owned();
                    Some(UlamParam {
                        name,
                        ty,
                        value,
                        source,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let submeshes = ulam
        .get("submeshes")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|sm| {
                    let index = sm.get("index")?.as_u64()? as usize;
                    let name = sm.get("name").and_then(|v| v.as_str()).map(str::to_owned);
                    let vertices = sm.get("vertices").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let triangles = sm.get("triangles").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let bounds = sm.get("bounds").and_then(parse_bounds)?;
                    let mat = sm.get("material");
                    let roughness = mat
                        .and_then(|m| m.get("roughness"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.6) as f32;
                    let metallic = mat
                        .and_then(|m| m.get("metallic"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32;
                    let alpha_mode = mat
                        .and_then(|m| m.get("alpha_mode"))
                        .and_then(|v| v.as_str())
                        .map(str::to_owned);
                    let texture_size = sm.get("texture").and_then(|t| {
                        Some((
                            t.get("width")?.as_u64()? as u32,
                            t.get("height")?.as_u64()? as u32,
                        ))
                    });
                    let sdf_grid = sm.get("sdf_grid").and_then(|sg| {
                        let res_arr = sg.get("res")?.as_array()?;
                        if res_arr.len() != 3 {
                            return None;
                        }
                        Some(UlamSdfGrid {
                            res: [
                                res_arr[0].as_u64()? as usize,
                                res_arr[1].as_u64()? as usize,
                                res_arr[2].as_u64()? as usize,
                            ],
                            voxel_min: parse_vec3(sg.get("voxel_min")?)?,
                            voxel_max: parse_vec3(sg.get("voxel_max")?)?,
                        })
                    });
                    Some(UlamSubmesh {
                        index,
                        name,
                        vertices,
                        triangles,
                        bounds,
                        roughness,
                        metallic,
                        alpha_mode,
                        texture_size,
                        sdf_grid,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    Some(UlamMetadata {
        node_name,
        version,
        inputs,
        entry,
        coordinate_system,
        bounds,
        submesh_count,
        vertex_count,
        triangle_count,
        parameters,
        submeshes,
    })
}

#[derive(Resource)]
struct JointPosesApplied;

fn apply_joint_poses_and_list(
    mut commands: Commands,
    model: Option<Single<Entity, With<Model>>>,
    children: Query<&Children>,
    skinned_query: Query<&SkinnedMesh>,
    mut joint_query: Query<(Option<&Name>, &mut Transform, Option<&ChildOf>)>,
    options: Option<Res<CliOptions>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(model) = model else {
        return;
    };
    let model = model.into_inner();
    let mut joint_entities: Vec<Entity> = Vec::new();
    for entity in children.iter_descendants(model) {
        if let Ok(skinned) = skinned_query.get(entity) {
            for &je in &skinned.joints {
                if !joint_entities.contains(&je) {
                    joint_entities.push(je);
                }
            }
        }
    }
    if joint_entities.is_empty() {
        if options.as_ref().is_some_and(|o| o.list_joints) {
            println!("No skeleton joints found in this GLB.");
            exit.write(AppExit::Success);
        }
        commands.insert_resource(JointPosesApplied);
        return;
    }

    if options.as_ref().is_some_and(|o| o.list_joints) {
        println!("Joints ({}):", joint_entities.len());
        let names: Vec<String> = joint_entities
            .iter()
            .enumerate()
            .map(|(idx, &je)| {
                joint_query
                    .get(je)
                    .ok()
                    .and_then(|(n, _, _)| n.map(|s| s.as_str().to_string()))
                    .unwrap_or_else(|| format!("joint_{idx}"))
            })
            .collect();
        for (idx, &je) in joint_entities.iter().enumerate() {
            let parent_idx = joint_query
                .get(je)
                .ok()
                .and_then(|(_, _, p)| p.and_then(|co| joint_entities.iter().position(|&e| e == co.parent())));
            let parent_label = match parent_idx {
                Some(pi) => format!("{} ({pi})", names[pi]),
                None => "-".to_string(),
            };
            println!("  [{idx}] {} (parent: {parent_label})", names[idx]);
        }
        exit.write(AppExit::Success);
    }

    if let Some(opts) = options.as_ref().filter(|o| !o.poses.is_empty()) {
        for pose in &opts.poses {
            let target = pose.joint.to_ascii_lowercase();
            let mut matched = false;
            for &je in &joint_entities {
                if let Ok((Some(name), mut transform, _)) = joint_query.get_mut(je)
                    && name.as_str().to_ascii_lowercase() == target
                {
                    transform.rotation *= pose.rotation;
                    matched = true;
                }
            }
            if !matched {
                warn!("--pose joint '{}' not found in skeleton", pose.joint);
            }
        }
    }

    commands.insert_resource(JointPosesApplied);
}

fn extract_metadata(
    mut commands: Commands,
    model: Option<Single<Entity, With<Model>>>,
    assets_loaded: Option<Res<ModelAssetsLoaded>>,
    children: Query<&Children>,
    extras_query: Query<(Option<&Name>, &GltfExtras)>,
    mesh_query: Query<(), With<Mesh3d>>,
    options: Option<Res<CliOptions>>,
    mut selected: ResMut<SelectedParts>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(model) = model else {
        return;
    };
    let model = model.into_inner();

    let mut parsed_meta = None;
    let mut entities = Vec::new();
    for entity in children.iter_descendants(model) {
        if parsed_meta.is_none()
            && let Ok((name, extras)) = extras_query.get(entity)
        {
            parsed_meta = parse_ulam_metadata(name.map(|n| n.as_str().to_owned()), &extras.value);
        }
        if mesh_query.contains(entity) {
            entities.push(entity);
        }
    }

    if let Some(meta) = parsed_meta {
        if let Some(opts) = options.as_ref().filter(|o| !o.parts.is_empty()) {
            let matching = matching_submesh_indices(&meta, &opts.parts);
            selected.0 = meta
                .submeshes
                .iter()
                .filter(|sm| matching.contains(&sm.index))
                .map(|sm| sm.index)
                .collect();
        }
        if options.as_ref().is_some_and(|o| o.list_parts) {
            print_metadata_summary(&meta);
            exit.write(AppExit::Success);
        }
        commands.insert_resource(SubmeshEntities(entities));
        commands.insert_resource(ModelMetadata(meta));
    } else if assets_loaded.is_some() && options.as_ref().is_some_and(|o| o.list_parts) {
        println!("No embedded ulam metadata found in this GLB.");
        exit.write(AppExit::Success);
    }
}

pub fn matching_submesh_indices(meta: &UlamMetadata, part_names: &[String]) -> HashSet<usize> {
    let targets: Vec<String> = part_names.iter().map(|p| p.to_ascii_lowercase()).collect();
    meta.submeshes
        .iter()
        .filter(|sm| {
            sm.name
                .as_deref()
                .is_some_and(|n| targets.contains(&n.to_ascii_lowercase()))
        })
        .map(|sm| sm.index)
        .collect()
}

pub fn print_metadata_summary(meta: &UlamMetadata) {
    println!(
        "Ulam metadata (node={}, entry={}, inputs=[{}]):",
        meta.node_name.as_deref().unwrap_or("-"),
        meta.entry,
        meta.inputs.join(", ")
    );
    if !meta.parameters.is_empty() {
        let params: Vec<String> = meta
            .parameters
            .iter()
            .map(|p| format!("{}: {} = {} ({})", p.name, p.ty, p.value, p.source))
            .collect();
        println!("  parameters: {}", params.join(", "));
    }
    println!(
        "  bounds: min=({:.3}, {:.3}, {:.3}) max=({:.3}, {:.3}, {:.3}) size=({:.3}, {:.3}, {:.3})",
        meta.bounds.min.x,
        meta.bounds.min.y,
        meta.bounds.min.z,
        meta.bounds.max.x,
        meta.bounds.max.y,
        meta.bounds.max.z,
        meta.bounds.size.x,
        meta.bounds.size.y,
        meta.bounds.size.z,
    );
    println!(
        "  parts ({} submeshes, {} verts, {} tris):",
        meta.submesh_count, meta.vertex_count, meta.triangle_count
    );
    for sm in &meta.submeshes {
        print_submesh_line(sm);
    }
}

fn print_submesh_line(sm: &UlamSubmesh) {
    let tex = sm
        .texture_size
        .map(|(w, h)| format!("{w}x{h}"))
        .unwrap_or_else(|| "none".to_owned());
    let sdf = sm
        .sdf_grid
        .as_ref()
        .map(|g| format!(" sdf={}x{}x{}", g.res[0], g.res[1], g.res[2]))
        .unwrap_or_default();
    println!(
        "    [{}] {} | verts={} tris={} rough={:.2} metal={:.2} tex={}{}",
        sm.index,
        sm.name.as_deref().unwrap_or("-"),
        sm.vertices,
        sm.triangles,
        sm.roughness,
        sm.metallic,
        tex,
        sdf,
    );
}

fn pick_part_on_click(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    camera_query: Option<Single<(&Camera, &GlobalTransform), With<Camera3d>>>,
    mut tracker: ResMut<ClickTracker>,
    submeshes: Option<Res<SubmeshEntities>>,
    metadata: Option<Res<ModelMetadata>>,
    meshes: Query<(&Aabb, &GlobalTransform, &Mesh3d)>,
    mesh_assets: Option<Res<Assets<Mesh>>>,
    mut selected: ResMut<SelectedParts>,
) {
    let (Some(window), Some(camera_tuple)) = (window, camera_query) else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };

    if buttons.just_pressed(MouseButton::Left)
        && !keys.pressed(KeyCode::ShiftLeft)
        && !keys.pressed(KeyCode::ShiftRight)
    {
        tracker.press_pos = Some(cursor);
    }

    if !buttons.just_released(MouseButton::Left) {
        return;
    }
    let Some(start) = tracker.press_pos.take() else {
        return;
    };
    if start.distance(cursor) > 4.0 {
        return;
    }

    let (camera, cam_tf) = *camera_tuple;
    let Ok(ray) = camera.viewport_to_world(cam_tf, cursor) else {
        return;
    };
    let (Some(submeshes), Some(mesh_assets)) = (submeshes, mesh_assets) else {
        return;
    };

    let mut best: Option<(usize, f32, Vec3)> = None;
    for (idx, &entity) in submeshes.0.iter().enumerate() {
        let Ok((aabb, tf, mesh3d)) = meshes.get(entity) else {
            continue;
        };
        let inv = tf.affine().inverse();
        let local_origin = inv.transform_point3(ray.origin);
        let local_dir = inv.transform_vector3(*ray.direction);
        if !ray_intersects_aabb(local_origin, local_dir, aabb) {
            continue;
        }
        let Some(mesh) = mesh_assets.get(&mesh3d.0) else {
            continue;
        };
        if let Some(t_hit) = ray_mesh_hit(local_origin, local_dir, mesh) {
            let world_hit = tf.affine().transform_point3(local_origin + local_dir * t_hit);
            let world_dist = ray.origin.distance(world_hit);
            if best.is_none_or(|(_, best_d, _)| world_dist < best_d) {
                best = Some((idx, world_dist, world_hit));
            }
        }
    }

    if let Some((idx, _, hit_pos)) = best {
        let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
        if ctrl {
            if let Some(pos) = selected.0.iter().position(|&x| x == idx) {
                selected.0.remove(pos);
            } else {
                selected.0.push(idx);
            }
        } else {
            selected.0 = vec![idx];
        }
        if let Some(meta) = metadata.as_ref()
            && let Some(sm) = meta.0.submeshes.get(idx)
        {
            print!("Picked ");
            print_submesh_line(sm);
            println!(
                "      bounds=({:.3},{:.3},{:.3})..({:.3},{:.3},{:.3}) hit=({:.3},{:.3},{:.3})",
                sm.bounds.min.x,
                sm.bounds.min.y,
                sm.bounds.min.z,
                sm.bounds.max.x,
                sm.bounds.max.y,
                sm.bounds.max.z,
                hit_pos.x,
                hit_pos.y,
                hit_pos.z
            );
        } else {
            println!("Picked submesh [{idx}] at ({:.3}, {:.3}, {:.3})", hit_pos.x, hit_pos.y, hit_pos.z);
        }
    } else {
        selected.0.clear();
    }
}

fn handle_metadata_keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut helpers: ResMut<ShowHelpers>,
    mut selected: ResMut<SelectedParts>,
    metadata: Option<Res<ModelMetadata>>,
    model_bounds: Option<Res<ModelBounds>>,
    pivot: Option<Single<&GlobalTransform, With<Pivot>>>,
    camera: Option<Single<(&mut Transform, &mut Projection), With<Camera3d>>>,
    mut zoom: Option<ResMut<Zoom>>,
    options: Option<Res<CliOptions>>,
) {
    if keys.just_pressed(KeyCode::KeyH) {
        helpers.0 = !helpers.0;
    }

    if keys.just_pressed(KeyCode::KeyI)
        && let Some(meta) = metadata.as_ref()
    {
        print_metadata_summary(&meta.0);
    }

    if let Some(meta) = metadata.as_ref()
        && !meta.0.submeshes.is_empty()
    {
        let count = meta.0.submeshes.len();
        if keys.just_pressed(KeyCode::BracketRight) {
            let next = match selected.0.last().copied() {
                Some(i) => (i + 1) % count,
                None => 0,
            };
            selected.0 = vec![next];
            print!("Selected ");
            print_submesh_line(&meta.0.submeshes[next]);
        } else if keys.just_pressed(KeyCode::BracketLeft) {
            let prev = match selected.0.first().copied() {
                Some(0) | None => count - 1,
                Some(i) => i - 1,
            };
            selected.0 = vec![prev];
            print!("Selected ");
            print_submesh_line(&meta.0.submeshes[prev]);
        }
    }

    if keys.just_pressed(KeyCode::KeyF)
        && let (Some(mut cam), Some(model_bounds)) = (camera, model_bounds)
    {
        let target_bounds = if !selected.0.is_empty()
            && let Some(meta) = metadata.as_ref()
        {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            let mut any = false;
            for &idx in &selected.0 {
                if let Some(sm) = meta.0.submeshes.get(idx) {
                    min = min.min(sm.bounds.min);
                    max = max.max(sm.bounds.max);
                    any = true;
                }
            }
            if any {
                let pivot_tf = pivot.as_ref().map(|p| p.affine()).unwrap_or(Affine3A::IDENTITY);
                let center = pivot_tf.transform_point3((min + max) * 0.5);
                let radius = ((max - min).length() * 0.5).max(0.02);
                ModelBounds { center, radius }
            } else {
                *model_bounds
            }
        } else {
            *model_bounds
        };

        let size = options
            .as_deref()
            .map_or_else(RenderSize::default, |o| o.size);
        let (ref mut tf, ref mut proj) = *cam;
        let rot = tf.rotation;
        camera::frame_camera_for_rotation(&target_bounds, tf, proj, rot, size, None);
        if let Some(z) = zoom.as_deref_mut() {
            z.reset();
        }
    }
}

fn draw_helpers(
    mut gizmos: Gizmos,
    helpers: Res<ShowHelpers>,
    selected: Res<SelectedParts>,
    metadata: Option<Res<ModelMetadata>>,
    model_bounds: Option<Res<ModelBounds>>,
    pivot: Option<Single<&GlobalTransform, With<Pivot>>>,
) {
    let pivot_tf = pivot
        .map(|p| p.compute_transform())
        .unwrap_or(Transform::IDENTITY);

    if helpers.0 {
        if let Some(meta) = metadata.as_ref() {
            let b = &meta.0.bounds;
            let tf = pivot_tf * Transform::from_translation(b.center).with_scale(b.size);
            gizmos.cube(tf, Color::srgba(0.35, 0.85, 0.95, 0.75));

            let axis_len = (b.size.length() * 0.15).max(0.15);
            let origin = pivot_tf.transform_point(Vec3::ZERO);
            let right = pivot_tf.rotation * Vec3::X * axis_len;
            let up = pivot_tf.rotation
                * meta
                    .0
                    .coordinate_system
                    .as_ref()
                    .map_or(Vec3::Y, |cs| cs.up)
                * axis_len;
            let forward = pivot_tf.rotation
                * meta
                    .0
                    .coordinate_system
                    .as_ref()
                    .map_or(Vec3::Z, |cs| cs.forward)
                * axis_len;
            gizmos.line(origin, origin + right, Color::srgb(0.95, 0.25, 0.25));
            gizmos.line(origin, origin + up, Color::srgb(0.25, 0.95, 0.35));
            gizmos.line(origin, origin + forward, Color::srgb(0.30, 0.55, 0.95));
        } else if let Some(mb) = model_bounds.as_ref() {
            let tf = Transform::from_translation(mb.center).with_scale(Vec3::splat(mb.radius * 2.0));
            gizmos.cube(tf, Color::srgba(0.35, 0.85, 0.95, 0.55));
        }
    }

    if let Some(meta) = metadata.as_ref() {
        for &idx in &selected.0 {
            if let Some(sm) = meta.0.submeshes.get(idx) {
                let b = &sm.bounds;
                let tf = pivot_tf
                    * Transform::from_translation(b.center).with_scale(b.size.max(Vec3::splat(0.005)));
                gizmos.cube(tf, Color::srgb(1.0, 0.82, 0.15));
            }
        }
    }
}

fn ray_intersects_aabb(origin: Vec3, dir: Vec3, aabb: &Aabb) -> bool {
    let min = Vec3::from(aabb.center) - Vec3::from(aabb.half_extents);
    let max = Vec3::from(aabb.center) + Vec3::from(aabb.half_extents);
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;
    for k in 0..3 {
        if dir[k].abs() < 1e-8 {
            if origin[k] < min[k] || origin[k] > max[k] {
                return false;
            }
        } else {
            let inv = 1.0 / dir[k];
            let mut t1 = (min[k] - origin[k]) * inv;
            let mut t2 = (max[k] - origin[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

fn ray_triangle(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    (t > 1e-5).then_some(t)
}

fn ray_mesh_hit(origin: Vec3, dir: Vec3, mesh: &Mesh) -> Option<f32> {
    let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let mut best: Option<f32> = None;
    match mesh.indices() {
        Some(Indices::U32(idx)) => {
            for tri in idx.chunks_exact(3) {
                let v0 = Vec3::from(positions[tri[0] as usize]);
                let v1 = Vec3::from(positions[tri[1] as usize]);
                let v2 = Vec3::from(positions[tri[2] as usize]);
                if let Some(t) = ray_triangle(origin, dir, v0, v1, v2)
                    && best.is_none_or(|b| t < b)
                {
                    best = Some(t);
                }
            }
        }
        Some(Indices::U16(idx)) => {
            for tri in idx.chunks_exact(3) {
                let v0 = Vec3::from(positions[tri[0] as usize]);
                let v1 = Vec3::from(positions[tri[1] as usize]);
                let v2 = Vec3::from(positions[tri[2] as usize]);
                if let Some(t) = ray_triangle(origin, dir, v0, v1, v2)
                    && best.is_none_or(|b| t < b)
                {
                    best = Some(t);
                }
            }
        }
        None => {
            for tri in positions.chunks_exact(3) {
                let v0 = Vec3::from(tri[0]);
                let v1 = Vec3::from(tri[1]);
                let v2 = Vec3::from(tri[2]);
                if let Some(t) = ray_triangle(origin, dir, v0, v1, v2)
                    && best.is_none_or(|b| t < b)
                {
                    best = Some(t);
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ulam_extras_metadata() {
        let raw = r#"{
            "ulam": {
                "version": 1,
                "inputs": ["examples/lion.ulam"],
                "entry": "main",
                "coordinate_system": { "up": [0, 1, 0], "forward": [0, 0, 1], "handedness": "right" },
                "bounds": { "min": [-1, 0, -2], "max": [1, 2, 2], "center": [0, 1, 0], "size": [2, 2, 4] },
                "stats": { "submeshes": 1, "vertices": 100, "triangles": 50 },
                "parameters": [{ "name": "seed", "type": "int", "value": 47, "source": "auto" }],
                "submeshes": [{
                    "index": 0,
                    "name": "body",
                    "vertices": 100,
                    "triangles": 50,
                    "bounds": { "min": [-1, 0, -2], "max": [1, 2, 2], "center": [0, 1, 0], "size": [2, 2, 4] },
                    "material": { "roughness": 0.8, "metallic": 0.0, "alpha_mode": null, "alpha_cutoff": null },
                    "texture": { "width": 32, "height": 32, "has_alpha": false, "has_normal": true, "has_metallic_roughness": true, "has_biome_mask": false },
                    "sdf_grid": { "res": [140, 159, 270], "voxel_min": [0.0028, 0.0028, 0.0028], "voxel_max": [0.0168, 0.0169, 0.0171] }
                }]
            }
        }"#;

        let meta = parse_ulam_metadata(Some("lion".into()), raw).expect("should parse");
        assert_eq!(meta.node_name.as_deref(), Some("lion"));
        assert_eq!(meta.inputs, vec!["examples/lion.ulam"]);
        assert_eq!(meta.parameters[0].name, "seed");
        assert_eq!(meta.parameters[0].value, "47");
        assert_eq!(meta.submeshes.len(), 1);
        assert_eq!(meta.submeshes[0].name.as_deref(), Some("body"));
        assert_eq!(meta.submeshes[0].texture_size, Some((32, 32)));
        assert_eq!(meta.submeshes[0].sdf_grid.as_ref().unwrap().res, [140, 159, 270]);
    }
}
