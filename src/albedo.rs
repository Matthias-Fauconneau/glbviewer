//! Unlit albedo (base color) rendering mode and material-swapping plugin.

use std::collections::HashMap;

use bevy::{core_pipeline::tonemapping::Tonemapping, prelude::*};

use crate::cli::CliOptions;

pub struct AlbedoPlugin;

/// System set for synchronizing albedo-mode materials and camera tonemapping.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct AlbedoSyncSet;

impl Plugin for AlbedoPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AlbedoMode>()
            .init_resource::<AlbedoOverrides>()
            .add_systems(Startup, init_albedo)
            .add_systems(
                Update,
                (sync_albedo_materials, sync_albedo_tonemapping).in_set(AlbedoSyncSet),
            );
    }
}

/// Whether the model is currently rendered as flat unlit albedo (base color)
/// instead of its full PBR materials and lighting.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AlbedoMode {
    pub enabled: bool,
}

impl AlbedoMode {
    pub fn toggle(&mut self) {
        self.enabled = !self.enabled;
    }
}

#[derive(Resource, Default)]
struct AlbedoOverrides {
    overrides: HashMap<AssetId<StandardMaterial>, Handle<StandardMaterial>>,
}

/// Stores a mesh entity's original [`StandardMaterial`] while albedo mode is active.
#[derive(Component)]
struct OriginalMaterial(Handle<StandardMaterial>);

/// Stores a camera's original [`Tonemapping`] while albedo mode is active so
/// albedo colors are not distorted by tone mapping.
#[derive(Component)]
struct OriginalTonemapping(Tonemapping);

fn init_albedo(options: Option<Res<CliOptions>>, mut mode: ResMut<AlbedoMode>) {
    if options.is_some_and(|options| options.albedo) {
        mode.enabled = true;
    }
}

fn sync_albedo_materials(
    mut commands: Commands,
    mode: Res<AlbedoMode>,
    overrides: Option<ResMut<AlbedoOverrides>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut unswapped: Query<
        (Entity, &mut MeshMaterial3d<StandardMaterial>),
        Without<OriginalMaterial>,
    >,
    mut swapped: Query<(Entity, &mut MeshMaterial3d<StandardMaterial>, &OriginalMaterial)>,
) {
    if mode.enabled {
        let (Some(mut overrides), Some(mut materials)) = (overrides, materials) else {
            return;
        };
        for (entity, mut material) in &mut unswapped {
            let orig_handle = material.0.clone();
            let albedo_handle = if let Some(existing) = overrides.overrides.get(&orig_handle.id()) {
                existing.clone()
            } else {
                let Some(orig_mat) = materials.get(&orig_handle) else {
                    continue;
                };
                let albedo_mat = make_albedo_material(orig_mat);
                let handle = materials.add(albedo_mat);
                overrides.overrides.insert(orig_handle.id(), handle.clone());
                handle
            };
            material.0 = albedo_handle;
            commands.entity(entity).insert(OriginalMaterial(orig_handle));
        }
    } else {
        for (entity, mut material, original) in &mut swapped {
            material.0 = original.0.clone();
            commands.entity(entity).remove::<OriginalMaterial>();
        }
    }
}

fn sync_albedo_tonemapping(
    mut commands: Commands,
    mode: Res<AlbedoMode>,
    mut active: Query<(Entity, &mut Tonemapping), (With<Camera3d>, Without<OriginalTonemapping>)>,
    mut saved: Query<(Entity, &mut Tonemapping, &OriginalTonemapping), With<Camera3d>>,
) {
    if mode.enabled {
        for (entity, mut tonemapping) in &mut active {
            let orig = *tonemapping;
            *tonemapping = Tonemapping::None;
            commands.entity(entity).insert(OriginalTonemapping(orig));
        }
    } else {
        for (entity, mut tonemapping, original) in &mut saved {
            *tonemapping = original.0;
            commands.entity(entity).remove::<OriginalTonemapping>();
        }
    }
}

fn make_albedo_material(original: &StandardMaterial) -> StandardMaterial {
    let mut mat = original.clone();
    mat.unlit = true;
    mat.emissive = LinearRgba::BLACK;
    mat.emissive_texture = None;
    mat.metallic = 0.0;
    mat.perceptual_roughness = 1.0;
    mat.metallic_roughness_texture = None;
    mat.normal_map_texture = None;
    mat.occlusion_texture = None;
    mat
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggles_albedo_mode_and_swaps_materials() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<StandardMaterial>();

        app.init_resource::<AlbedoMode>()
            .init_resource::<AlbedoOverrides>()
            .add_systems(Startup, init_albedo)
            .add_systems(Update, (sync_albedo_materials, sync_albedo_tonemapping));

        let orig_handle = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.2, 0.4, 0.8),
                metallic: 0.9,
                perceptual_roughness: 0.1,
                emissive: LinearRgba::rgb(1.0, 0.5, 0.0),
                ..default()
            });

        let entity = app
            .world_mut()
            .spawn(MeshMaterial3d(orig_handle.clone()))
            .id();

        app.update();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .unwrap()
                .0,
            orig_handle
        );

        app.world_mut().resource_mut::<AlbedoMode>().enabled = true;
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
        assert!(swapped_mat.unlit);
        assert_eq!(swapped_mat.base_color, Color::srgb(0.2, 0.4, 0.8));
        assert_eq!(swapped_mat.emissive, LinearRgba::BLACK);

        app.world_mut().resource_mut::<AlbedoMode>().enabled = false;
        app.update();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .unwrap()
                .0,
            orig_handle
        );
    }
}
