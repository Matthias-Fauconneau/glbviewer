//! World-space surface normal rendering mode and material.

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

const NORMALS_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("8c3f1a2d-5e4b-4b89-9c2a-1d3e5f7a9b0c");

const NORMALS_SHADER_SOURCE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    return vec4<f32>(n * 0.5 + 0.5, 1.0);
}
"#;

pub struct NormalsPlugin;

/// System set for synchronizing normal-mode materials and camera tonemapping.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct NormalsSyncSet;

impl Plugin for NormalsPlugin {
    fn build(&self, app: &mut App) {
        if let Some(mut shaders) = app.world_mut().get_resource_mut::<Assets<Shader>>() {
            let _ = shaders.insert(
                &NORMALS_SHADER_HANDLE,
                Shader::from_wgsl(NORMALS_SHADER_SOURCE, file!()),
            );
        }

        app.init_resource::<NormalsMode>()
            .add_plugins(MaterialPlugin::<NormalsMaterial>::default())
            .add_systems(Startup, init_normals)
            .add_systems(
                Update,
                (sync_normals_materials, sync_normals_tonemapping).in_set(NormalsSyncSet),
            );
    }
}

/// Whether the model is currently rendered with world-space surface normals
/// instead of its PBR materials.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NormalsMode {
    pub enabled: bool,
}

impl NormalsMode {
    pub fn toggle(&mut self) {
        self.enabled = !self.enabled;
    }
}

#[derive(Resource)]
struct NormalsMaterials {
    single_sided: Handle<NormalsMaterial>,
    double_sided: Handle<NormalsMaterial>,
}

/// Stores a mesh entity's original [`StandardMaterial`] while normals mode is active.
#[derive(Component)]
struct OriginalStandardMaterial(Handle<StandardMaterial>);

/// Stores a camera's original [`Tonemapping`] while normals mode is active so
/// normal colors are not distorted by tone mapping.
#[derive(Component)]
struct OriginalTonemapping(Tonemapping);

#[derive(Eq, PartialEq, Hash, Clone)]
pub struct NormalsMaterialKey {
    pub double_sided: bool,
}

impl From<&NormalsMaterial> for NormalsMaterialKey {
    fn from(material: &NormalsMaterial) -> Self {
        Self {
            double_sided: material.double_sided,
        }
    }
}

/// Unlit material that outputs world-space surface normals mapped from
/// `[-1, 1]` to `[0, 1]` in linear space.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
#[bind_group_data(NormalsMaterialKey)]
pub struct NormalsMaterial {
    pub double_sided: bool,
}

impl Material for NormalsMaterial {
    fn fragment_shader() -> ShaderRef {
        NORMALS_SHADER_HANDLE.into()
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

fn init_normals(
    mut commands: Commands,
    options: Option<Res<CliOptions>>,
    mut mode: ResMut<NormalsMode>,
    mut materials: Option<ResMut<Assets<NormalsMaterial>>>,
) {
    if options.is_some_and(|options| options.normals) {
        mode.enabled = true;
    }

    let Some(materials) = materials.as_mut() else {
        return;
    };
    let single_sided = materials.add(NormalsMaterial {
        double_sided: false,
    });
    let double_sided = materials.add(NormalsMaterial { double_sided: true });
    commands.insert_resource(NormalsMaterials {
        single_sided,
        double_sided,
    });
}

fn sync_normals_materials(
    mut commands: Commands,
    mode: Res<NormalsMode>,
    normals_materials: Option<Res<NormalsMaterials>>,
    standard_materials: Option<Res<Assets<StandardMaterial>>>,
    unswapped: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Without<OriginalStandardMaterial>>,
    swapped: Query<(Entity, &OriginalStandardMaterial)>,
) {
    if mode.enabled {
        let (Some(normals_materials), Some(standard_materials)) =
            (normals_materials, standard_materials)
        else {
            return;
        };
        for (entity, material) in &unswapped {
            let Some(orig_mat) = standard_materials.get(&material.0) else {
                continue;
            };
            let normals_handle = if orig_mat.double_sided || orig_mat.cull_mode.is_none() {
                normals_materials.double_sided.clone()
            } else {
                normals_materials.single_sided.clone()
            };
            commands
                .entity(entity)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    OriginalStandardMaterial(material.0.clone()),
                    MeshMaterial3d(normals_handle),
                ));
        }
    } else {
        for (entity, original) in &swapped {
            commands
                .entity(entity)
                .remove::<(MeshMaterial3d<NormalsMaterial>, OriginalStandardMaterial)>()
                .insert(MeshMaterial3d(original.0.clone()));
        }
    }
}

fn sync_normals_tonemapping(
    mut commands: Commands,
    mode: Res<NormalsMode>,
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
    fn toggles_normals_mode_and_swaps_materials() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<NormalsMaterial>();

        app.init_resource::<NormalsMode>()
            .add_systems(Startup, init_normals)
            .add_systems(Update, (sync_normals_materials, sync_normals_tonemapping));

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

        // Enable normals mode: StandardMaterial is replaced with NormalsMaterial.
        app.world_mut().resource_mut::<NormalsMode>().enabled = true;
        app.update();
        assert!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .is_none()
        );
        assert!(
            app.world()
                .get::<MeshMaterial3d<NormalsMaterial>>(entity)
                .is_some()
        );

        // Disable normals mode: original StandardMaterial is restored.
        app.world_mut().resource_mut::<NormalsMode>().enabled = false;
        app.update();
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .unwrap()
                .0,
            orig_handle
        );
        assert!(
            app.world()
                .get::<MeshMaterial3d<NormalsMaterial>>(entity)
                .is_none()
        );
    }
}
