//! Procedural UV test/debug grid texture and material-swapping mode.

use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::cli::CliOptions;

const GRID_SIZE: u32 = 512;
const MAJOR_CELLS: u32 = 8;
const MINOR_PER_MAJOR: u32 = 4;

pub struct UvGridPlugin;

impl Plugin for UvGridPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UvGridMode>()
            .add_systems(Startup, init_uv_grid)
            .add_systems(Update, sync_uv_grid_materials);
    }
}

/// Whether the model is currently shown with the UV test/debug grid instead of
/// its own textures.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UvGridMode {
    pub enabled: bool,
}

impl UvGridMode {
    pub fn toggle(&mut self) {
        self.enabled = !self.enabled;
    }
}

#[derive(Resource)]
struct UvGridAssets {
    texture: Handle<Image>,
    overrides: HashMap<AssetId<StandardMaterial>, Handle<StandardMaterial>>,
}

/// Stores a mesh entity's original material while UV grid mode is active.
#[derive(Component)]
struct OriginalMaterial(Handle<StandardMaterial>);

fn init_uv_grid(
    mut commands: Commands,
    options: Option<Res<CliOptions>>,
    mut mode: ResMut<UvGridMode>,
    mut images: Option<ResMut<Assets<Image>>>,
) {
    if options.is_some_and(|options| options.uv_grid) {
        mode.enabled = true;
    }

    let Some(images) = images.as_mut() else {
        return;
    };
    let texture = images.add(generate_uv_grid_image());
    commands.insert_resource(UvGridAssets {
        texture,
        overrides: HashMap::new(),
    });
}

fn sync_uv_grid_materials(
    mut commands: Commands,
    mode: Res<UvGridMode>,
    assets: Option<ResMut<UvGridAssets>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut unswapped: Query<
        (Entity, &mut MeshMaterial3d<StandardMaterial>),
        Without<OriginalMaterial>,
    >,
    mut swapped: Query<(Entity, &mut MeshMaterial3d<StandardMaterial>, &OriginalMaterial)>,
) {
    if mode.enabled {
        let (Some(mut assets), Some(mut materials)) = (assets, materials) else {
            return;
        };
        for (entity, mut material) in &mut unswapped {
            let orig_handle = material.0.clone();
            let uv_handle = if let Some(existing) = assets.overrides.get(&orig_handle.id()) {
                existing.clone()
            } else {
                let Some(orig_mat) = materials.get(&orig_handle) else {
                    continue;
                };
                let uv_mat = make_uv_material(orig_mat, assets.texture.clone());
                let handle = materials.add(uv_mat);
                assets.overrides.insert(orig_handle.id(), handle.clone());
                handle
            };
            material.0 = uv_handle;
            commands.entity(entity).insert(OriginalMaterial(orig_handle));
        }
    } else {
        for (entity, mut material, original) in &mut swapped {
            material.0 = original.0.clone();
            commands.entity(entity).remove::<OriginalMaterial>();
        }
    }
}

fn make_uv_material(original: &StandardMaterial, uv_texture: Handle<Image>) -> StandardMaterial {
    let mut mat = original.clone();
    mat.base_color = Color::WHITE;
    mat.base_color_texture = Some(uv_texture);
    mat.emissive = LinearRgba::BLACK;
    mat.emissive_texture = None;
    mat.metallic = 0.0;
    mat.perceptual_roughness = 0.7;
    mat.metallic_roughness_texture = None;
    mat.normal_map_texture = None;
    mat.occlusion_texture = None;
    mat.alpha_mode = AlphaMode::Opaque;
    mat
}

/// Generates a 512x512 RGBA8 sRGB UV test/debug grid image with quadrant color
/// coding, major/minor checkerboards, crisp grid lines, a `[0, 1]` border, and
/// asymmetric orientation markers in each major cell.
pub fn generate_uv_grid_image() -> Image {
    let data = generate_uv_grid_pixels(GRID_SIZE);
    let mut image = Image::new(
        Extent3d {
            width: GRID_SIZE,
            height: GRID_SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

fn generate_uv_grid_pixels(size: u32) -> Vec<u8> {
    let major_px = size / MAJOR_CELLS;
    let minor_px = major_px / MINOR_PER_MAJOR;
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            let rgba = pixel_color(x, y, size, major_px, minor_px);
            pixels.extend_from_slice(&rgba);
        }
    }
    pixels
}

fn pixel_color(x: u32, y: u32, size: u32, major_px: u32, minor_px: u32) -> [u8; 4] {
    // Crisp 2px outer border around [0, 1] UV bounds.
    if x < 2 || y < 2 || x >= size - 2 || y >= size - 2 {
        // Highlight the (0, 0) origin corner so orientation is unmistakable.
        if x < major_px / 4 && y < major_px / 4 {
            return [255, 64, 220, 255];
        }
        return [245, 245, 245, 255];
    }

    let major_x = x / major_px;
    let major_y = y / major_px;
    let local_x = x % major_px;
    let local_y = y % major_px;

    // 2px major grid lines.
    if local_x == 0 || local_y == 0 {
        return [28, 28, 32, 255];
    }

    // 1px minor grid lines.
    if x % minor_px == 0 || y % minor_px == 0 {
        return [72, 72, 80, 255];
    }

    // Quadrant base tint:
    // Top-left (U<0.5, V<0.5): warm coral/red
    // Top-right (U>=0.5, V<0.5): emerald green
    // Bottom-left (U<0.5, V>=0.5): sky blue
    // Bottom-right (U>=0.5, V>=0.5): amber/gold
    let right = x >= size / 2;
    let bottom = y >= size / 2;
    let (light, dark): ([u8; 3], [u8; 3]) = match (right, bottom) {
        (false, false) => ([232, 132, 118], [166, 72, 62]),
        (true, false) => ([126, 212, 148], [62, 140, 84]),
        (false, true) => ([122, 176, 236], [62, 108, 168]),
        (true, true) => ([238, 200, 104], [170, 132, 48]),
    };

    let major_even = (major_x + major_y) % 2 == 0;
    let minor_even = ((x / minor_px) + (y / minor_px)) % 2 == 0;

    let mut rgb = if major_even { light } else { dark };
    if !minor_even {
        rgb = rgb.map(|c| c.saturating_sub(24));
    }

    // Asymmetric L-shaped orientation marker in the top-left corner of each major cell.
    let in_l_horiz = (5..14).contains(&local_x) && (5..8).contains(&local_y);
    let in_l_vert = (5..8).contains(&local_x) && (5..14).contains(&local_y);
    if in_l_horiz || in_l_vert {
        return [245, 245, 245, 255];
    }

    [rgb[0], rgb[1], rgb[2], 255]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_dimensions_and_opaque_pixels() {
        let image = generate_uv_grid_image();
        assert_eq!(image.size(), UVec2::splat(GRID_SIZE));
        let data = image.data.as_ref().unwrap();
        assert_eq!(data.len(), (GRID_SIZE * GRID_SIZE * 4) as usize);
        assert!(data.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn quadrants_have_distinct_colors() {
        let major_px = GRID_SIZE / MAJOR_CELLS;
        let minor_px = major_px / MINOR_PER_MAJOR;
        let tl = pixel_color(30, 30, GRID_SIZE, major_px, minor_px);
        let tr = pixel_color(GRID_SIZE - 30, 30, GRID_SIZE, major_px, minor_px);
        let bl = pixel_color(30, GRID_SIZE - 30, GRID_SIZE, major_px, minor_px);
        let br = pixel_color(GRID_SIZE - 30, GRID_SIZE - 30, GRID_SIZE, major_px, minor_px);
        assert_ne!(tl, tr);
        assert_ne!(tl, bl);
        assert_ne!(tl, br);
        assert_ne!(tr, bl);
        assert_ne!(tr, br);
        assert_ne!(bl, br);
    }

    #[test]
    fn toggles_uv_grid_mode_and_swaps_materials() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Image>()
            .init_asset::<StandardMaterial>()
            .add_plugins(UvGridPlugin);

        let orig_handle = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.2, 0.4, 0.8),
                ..default()
            });

        let entity = app
            .world_mut()
            .spawn(MeshMaterial3d(orig_handle.clone()))
            .id();

        app.update();
        // Disabled by default: original material remains.
        assert_eq!(
            app.world().get::<MeshMaterial3d<StandardMaterial>>(entity).unwrap().0,
            orig_handle
        );

        // Enable UV grid mode: material is swapped to a UV-textured override.
        app.world_mut().resource_mut::<UvGridMode>().enabled = true;
        app.update();
        let swapped_handle = app
            .world()
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        assert_ne!(swapped_handle, orig_handle);
        let swapped_mat = app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(&swapped_handle)
            .unwrap();
        assert!(swapped_mat.base_color_texture.is_some());
        assert_eq!(swapped_mat.base_color, Color::WHITE);

        // Disable UV grid mode: original material is restored.
        app.world_mut().resource_mut::<UvGridMode>().enabled = false;
        app.update();
        assert_eq!(
            app.world().get::<MeshMaterial3d<StandardMaterial>>(entity).unwrap().0,
            orig_handle
        );
    }
}
