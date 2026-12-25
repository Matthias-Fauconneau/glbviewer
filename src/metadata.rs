//! Consumes embedded `extras.ulam` glTF metadata for part picking,
//! part-based framing, metadata inspection, and gizmo visualisation helpers.

use std::collections::HashSet;

use glam::Vec3;
use serde_json::Value;

use crate::model::{Aabb, LoadedPrimitive};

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UlamZone {
    pub name: String,
    /// Half-open triangle index ranges `[start_tri, end_tri)`.
    pub ranges: Vec<[usize; 2]>,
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
    pub zones: Vec<UlamZone>,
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
                    let zones = sm
                        .get("zones")
                        .and_then(|v| v.as_array())
                        .map(|zarr| {
                            zarr.iter()
                                .filter_map(|z| {
                                    let zname = z.get("name")?.as_str()?.to_owned();
                                    let ranges = z
                                        .get("ranges")?
                                        .as_array()?
                                        .iter()
                                        .filter_map(|pair| {
                                            let p = pair.as_array()?;
                                            if p.len() != 2 {
                                                return None;
                                            }
                                            Some([p[0].as_u64()? as usize, p[1].as_u64()? as usize])
                                        })
                                        .collect();
                                    Some(UlamZone { name: zname, ranges })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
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
                        zones,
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

/// Returns a map from `submesh_index` to matching triangle `[start_tri, end_tri)` ranges
/// for any `zones` whose name matches `part_names` (case-insensitive).
pub fn matching_zone_ranges(
    meta: &UlamMetadata,
    part_names: &[String],
) -> std::collections::HashMap<usize, Vec<[usize; 2]>> {
    let targets: Vec<String> = part_names.iter().map(|p| p.to_ascii_lowercase()).collect();
    let mut out: std::collections::HashMap<usize, Vec<[usize; 2]>> =
        std::collections::HashMap::new();
    for sm in &meta.submeshes {
        let mut ranges = Vec::new();
        for zone in &sm.zones {
            if targets.contains(&zone.name.to_ascii_lowercase()) {
                ranges.extend_from_slice(&zone.ranges);
            }
        }
        if !ranges.is_empty() {
            out.insert(sm.index, ranges);
        }
    }
    out
}

/// Formats available submesh (part) names and zone names from metadata for error messages.
pub fn format_available_parts_and_zones(meta: Option<&UlamMetadata>) -> String {
    let Some(meta) = meta else {
        return "available parts: none (no extras.ulam metadata found)\navailable zones: none"
            .to_string();
    };
    let mut part_names: Vec<&str> = Vec::new();
    let mut zone_names: Vec<&str> = Vec::new();
    for sm in &meta.submeshes {
        if let Some(name) = sm.name.as_deref()
            && !part_names.contains(&name)
        {
            part_names.push(name);
        }
        for zone in &sm.zones {
            if !zone_names.contains(&zone.name.as_str()) {
                zone_names.push(zone.name.as_str());
            }
        }
    }
    let parts_str = if part_names.is_empty() {
        "none".to_string()
    } else {
        part_names.join(", ")
    };
    let zones_str = if zone_names.is_empty() {
        "none".to_string()
    } else {
        zone_names.join(", ")
    };
    format!("available parts: {parts_str}\navailable zones: {zones_str}")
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

pub fn print_submesh_line(sm: &UlamSubmesh) {
    let name = sm.name.as_deref().unwrap_or("<unnamed>");
    let tex = sm
        .texture_size
        .map(|(w, h)| format!("{w}x{h}"))
        .unwrap_or_else(|| "none".into());
    println!(
        "    [{}] {} ({} verts, {} tris, rough={:.2}, metal={:.2}, tex={})",
        sm.index, name, sm.vertices, sm.triangles, sm.roughness, sm.metallic, tex
    );
    if !sm.zones.is_empty() {
        let znames: Vec<&str> = sm.zones.iter().map(|z| z.name.as_str()).collect();
        println!("        zones: {}", znames.join(", "));
    }
}

pub fn pick_submesh(
    ray_origin: Vec3,
    ray_dir: Vec3,
    primitives: &[LoadedPrimitive],
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for prim in primitives {
        let inv = prim.transform.inverse();
        let local_origin = inv.transform_point3(ray_origin);
        let local_dir = inv.transform_vector3(ray_dir);
        if !ray_intersects_aabb(local_origin, local_dir, &prim.local_aabb) {
            continue;
        }
        if let Some(t_local) = ray_mesh_hit(local_origin, local_dir, prim) {
            let hit_world = prim.transform.transform_point3(local_origin + local_dir * t_local);
            let dist = (hit_world - ray_origin).length();
            if best.is_none_or(|(_, d)| dist < d) {
                best = Some((prim.submesh_index, dist));
            }
        }
    }
    best.map(|(idx, _)| idx)
}

pub fn ray_intersects_aabb(origin: Vec3, dir: Vec3, aabb: &Aabb) -> bool {
    let min = aabb.center - aabb.half_extents;
    let max = aabb.center + aabb.half_extents;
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

pub fn ray_triangle(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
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

pub fn ray_mesh_hit(origin: Vec3, dir: Vec3, prim: &LoadedPrimitive) -> Option<f32> {
    let mut best: Option<f32> = None;
    for tri in prim.indices.chunks_exact(3) {
        let v0 = Vec3::from(prim.positions[tri[0] as usize]);
        let v1 = Vec3::from(prim.positions[tri[1] as usize]);
        let v2 = Vec3::from(prim.positions[tri[2] as usize]);
        if let Some(t) = ray_triangle(origin, dir, v0, v1, v2)
            && best.is_none_or(|b| t < b)
        {
            best = Some(t);
        }
    }
    best
}

pub fn box_edges(min: Vec3, max: Vec3) -> Vec<([f32; 3], [f32; 3])> {
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    let idx = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    idx.into_iter()
        .map(|(a, b)| (corners[a].to_array(), corners[b].to_array()))
        .collect()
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
