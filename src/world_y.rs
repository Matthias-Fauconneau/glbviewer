//! World-space Y height rendering mode and material.

use bevy::{
    asset::uuid_handle,
    core_pipeline::tonemapping::Tonemapping,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    shader::ShaderRef,
};

use crate::cli::CliOptions;

const WORLD_Y_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("4d9b2c1e-7a3f-48b0-a1e5-9c2d6f8b3e1a");

const WORLD_Y_SHADER_SOURCE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = clamp(in.world_position.y, 0.0, 1.0);
    return vec4<f32>(y, y, y, 1.0);
}
"#;

pub struct WorldYPlugin;

/// System set for synchronizing world-Y mode materials and camera tonemapping.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorldYSyncSet;

impl Plugin for WorldYPlugin {
    fn build(&self, app: &mut App) {
        if let Some(mut shaders) = app.world_mut().get_resource_mut::<Assets<Shader>>() {
            let _ = shaders.insert(
                &WORLD_Y_SHADER_HANDLE,
                Shader::from_wgsl(WORLD_Y_SHADER_SOURCE, file!()),
            );
        }

        app.init_resource::<WorldYMode>()
            .add_plugins(MaterialPlugin::<WorldYMaterial>::default())
            .add_systems(Startup, init_world_y)
            .add_systems(
                Update,
                (sync_world_y_materials, sync_world_y_tonemapping).in_set(WorldYSyncSet),
            );
    }
}

/// Whether the model is currently rendered with raw world-space Y height
/// (clamped to `[0, 1]`) instead of its PBR materials.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorldYMode {
    pub enabled: bool,
}

impl WorldYMode {
    pub fn toggle(&mut self) {
        self.enabled = !self.enabled;
    }
}

#[derive(Resource)]
struct WorldYMaterials {
    single_sided: Handle<WorldYMaterial>,
    double_sided: Handle<WorldYMaterial>,
}

/// Stores a mesh entity's original [`StandardMaterial`] while world-Y mode is active.
#[derive(Component)]
struct OriginalStandardMaterial(Handle<StandardMaterial>);

/// Stores a camera's original [`Tonemapping`] while world-Y mode is active so
/// height values are not distorted by tone mapping.
#[derive(Component)]
struct OriginalTonemapping(Tonemapping);

#[derive(Eq, PartialEq, Hash, Clone)]
pub struct WorldYMaterialKey {
    pub double_sided: bool,
}

impl From<&WorldYMaterial> for WorldYMaterialKey {
    fn from(material: &WorldYMaterial) -> Self {
        Self {
            double_sided: material.double_sided,
        }
    }
}

/// Unlit material that outputs raw world-space Y height clamped to `[0, 1]`
/// in linear space.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
#[bind_group_data(WorldYMaterialKey)]
pub struct WorldYMaterial {
    pub double_sided: bool,
}

impl Material for WorldYMaterial {
    fn fragment_shader() -> ShaderRef {
        WORLD_Y_SHADER_HANDLE.into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if key.bind_group_data.double_sided {
            descriptor.primitive.cull_mode = None;
        }
        Ok(())
    }
}

fn init_world_y(
    mut commands: Commands,
    options: Option<Res<CliOptions>>,
    mut mode: ResMut<WorldYMode>,
    mut materials: Option<ResMut<Assets<WorldYMaterial>>>,
) {
    if options.is_some_and(|options| options.world_y) {
        mode.enabled = true;
    }

    let Some(materials) = materials.as_mut() else {
        return;
    };
    let single_sided = materials.add(WorldYMaterial {
        double_sided: false,
    });
    let double_sided = materials.add(WorldYMaterial { double_sided: true });
    commands.insert_resource(WorldYMaterials {
        single_sided,
        double_sided,
    });
}

fn sync_world_y_materials(
    mut commands: Commands,
    mode: Res<WorldYMode>,
    world_y_materials: Option<Res<WorldYMaterials>>,
    standard_materials: Option<Res<Assets<StandardMaterial>>>,
    unswapped: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Without<OriginalStandardMaterial>>,
    swapped: Query<(Entity, &OriginalStandardMaterial)>,
) {
    if mode.enabled {
        let (Some(world_y_materials), Some(standard_materials)) =
            (world_y_materials, standard_materials)
        else {
            return;
        };
        for (entity, material) in &unswapped {
            let Some(orig_mat) = standard_materials.get(&material.0) else {
                continue;
            };
            let world_y_handle = if orig_mat.double_sided || orig_mat.cull_mode.is_none() {
                world_y_materials.double_sided.clone()
            } else {
                world_y_materials.single_sided.clone()
            };
            commands
                .entity(entity)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    OriginalStandardMaterial(material.0.clone()),
                    MeshMaterial3d(world_y_handle),
                ));
        }
    } else {
        for (entity, original) in &swapped {
            commands
                .entity(entity)
                .remove::<(MeshMaterial3d<WorldYMaterial>, OriginalStandardMaterial)>()
                .insert(MeshMaterial3d(original.0.clone()));
        }
    }
}

fn sync_world_y_tonemapping(
    mut commands: Commands,
    mode: Res<WorldYMode>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggles_world_y_mode_and_swaps_materials() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<WorldYMaterial>();

        app.init_resource::<WorldYMode>()
            .add_systems(Startup, init_world_y)
            .add_systems(
                Update,
                (sync_world_y_materials, sync_world_y_tonemapping),
            );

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
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .unwrap()
                .0,
            orig_handle
        );

        app.world_mut().resource_mut::<WorldYMode>().enabled = true;
        app.update();
        assert!(app.world().get::<MeshMaterial3d<WorldYMaterial>>(entity).is_some());
        assert!(app.world().get::<MeshMaterial3d<StandardMaterial>>(entity).is_none());

        app.world_mut().resource_mut::<WorldYMode>().enabled = false;
        app.update();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .unwrap()
                .0,
            orig_handle
        );
        assert!(app.world().get::<MeshMaterial3d<WorldYMaterial>>(entity).is_none());
    }
}
