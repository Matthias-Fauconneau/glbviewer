//! Directional sun shadow-map visibility rendering mode and material.

use bevy::{
    asset::uuid_handle,
    core_pipeline::tonemapping::Tonemapping,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    shader::ShaderRef,
};

use crate::cli::RenderMode;

const SHADOW_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("c7a9e2b4-1d3f-4a8c-9e5b-2f4a6c8d0e1f");

const SHADOW_SHADER_SOURCE: &str = r#"
import bevy_pbr::render::{
    mesh_view_bindings as view_bindings,
    mesh_view_types,
    shadows,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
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

    let view_z = dot(vec4<f32>(
        view_bindings::view.view_from_world[0].z,
        view_bindings::view.view_from_world[1].z,
        view_bindings::view.view_from_world[2].z,
        view_bindings::view.view_from_world[3].z,
    ), in.world_position);

    var shadow: f32 = 1.0;
    let n_directional_lights = view_bindings::lights.n_directional_lights;
    for (var i: u32 = 0u; i < n_directional_lights; i = i + 1u) {
        if ((view_bindings::lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = min(
                shadow,
                shadows::fetch_directional_shadow(i, in.world_position, n, view_z, in.position.xy),
            );
        }
    }

    return vec4<f32>(shadow, shadow, shadow, 1.0);
}
"#;

pub struct ShadowPlugin;

/// System set for synchronizing shadow-mode materials and camera tonemapping.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShadowSyncSet;

impl Plugin for ShadowPlugin {
    fn build(&self, app: &mut App) {
        if let Some(mut shaders) = app.world_mut().get_resource_mut::<Assets<Shader>>() {
            let _ = shaders.insert(
                &SHADOW_SHADER_HANDLE,
                Shader::from_wesl(SHADOW_SHADER_SOURCE, file!()),
            );
        }

        app.init_resource::<RenderMode>()
            .add_plugins(MaterialPlugin::<ShadowMaterial>::default())
            .add_systems(Startup, init_shadow)
            .add_systems(
                Update,
                (sync_shadow_materials, sync_shadow_tonemapping).in_set(ShadowSyncSet),
            );
    }
}

#[derive(Resource)]
struct ShadowMaterials {
    single_sided: Handle<ShadowMaterial>,
    double_sided: Handle<ShadowMaterial>,
}

/// Stores a mesh entity's original [`StandardMaterial`] while shadow mode is active.
#[derive(Component)]
struct OriginalStandardMaterial(Handle<StandardMaterial>);

/// Stores a camera's original [`Tonemapping`] while shadow mode is active so
/// shadow visibility values are not distorted by tone mapping.
#[derive(Component)]
struct OriginalTonemapping(Tonemapping);

#[derive(Eq, PartialEq, Hash, Clone)]
pub struct ShadowMaterialKey {
    pub double_sided: bool,
}

impl From<&ShadowMaterial> for ShadowMaterialKey {
    fn from(material: &ShadowMaterial) -> Self {
        Self {
            double_sided: material.double_sided,
        }
    }
}

/// Unlit material that outputs directional sun shadow-map visibility (`1.0` in
/// light, `0.0` in shadow) in linear space without diffuse shading.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
#[bind_group_data(ShadowMaterialKey)]
pub struct ShadowMaterial {
    pub double_sided: bool,
}

impl Material for ShadowMaterial {
    fn fragment_shader() -> ShaderRef {
        SHADOW_SHADER_HANDLE.into()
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

fn init_shadow(
    mut commands: Commands,
    mut materials: Option<ResMut<Assets<ShadowMaterial>>>,
) {
    let Some(materials) = materials.as_mut() else {
        return;
    };
    let single_sided = materials.add(ShadowMaterial {
        double_sided: false,
    });
    let double_sided = materials.add(ShadowMaterial { double_sided: true });
    commands.insert_resource(ShadowMaterials {
        single_sided,
        double_sided,
    });
}

fn sync_shadow_materials(
    mut commands: Commands,
    mode: Res<RenderMode>,
    shadow_materials: Option<Res<ShadowMaterials>>,
    standard_materials: Option<Res<Assets<StandardMaterial>>>,
    unswapped: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Without<OriginalStandardMaterial>>,
    swapped: Query<(Entity, &OriginalStandardMaterial)>,
) {
    if *mode == RenderMode::Shadow {
        let (Some(shadow_materials), Some(standard_materials)) =
            (shadow_materials, standard_materials)
        else {
            return;
        };
        for (entity, material) in &unswapped {
            let Some(orig_mat) = standard_materials.get(&material.0) else {
                continue;
            };
            let shadow_handle = if orig_mat.double_sided || orig_mat.cull_mode.is_none() {
                shadow_materials.double_sided.clone()
            } else {
                shadow_materials.single_sided.clone()
            };
            commands
                .entity(entity)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    OriginalStandardMaterial(material.0.clone()),
                    MeshMaterial3d(shadow_handle),
                ));
        }
    } else {
        for (entity, original) in &swapped {
            commands
                .entity(entity)
                .remove::<(MeshMaterial3d<ShadowMaterial>, OriginalStandardMaterial)>()
                .insert(MeshMaterial3d(original.0.clone()));
        }
    }
}

fn sync_shadow_tonemapping(
    mut commands: Commands,
    mode: Res<RenderMode>,
    mut active: Query<(Entity, &mut Tonemapping), (With<Camera3d>, Without<OriginalTonemapping>)>,
    mut saved: Query<(Entity, &mut Tonemapping, &OriginalTonemapping), With<Camera3d>>,
) {
    if *mode == RenderMode::Shadow {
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
    fn toggles_shadow_mode_and_swaps_materials() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<ShadowMaterial>();

        app.init_resource::<RenderMode>()
            .add_systems(Startup, init_shadow)
            .add_systems(Update, (sync_shadow_materials, sync_shadow_tonemapping));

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

        // Enable shadow mode: StandardMaterial is replaced with ShadowMaterial.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Shadow;
        app.update();
        assert!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .is_none()
        );
        assert!(
            app.world()
                .get::<MeshMaterial3d<ShadowMaterial>>(entity)
                .is_some()
        );

        // Disable shadow mode: original StandardMaterial is restored.
        *app.world_mut().resource_mut::<RenderMode>() = RenderMode::Lit;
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
                .get::<MeshMaterial3d<ShadowMaterial>>(entity)
                .is_none()
        );
    }
}
