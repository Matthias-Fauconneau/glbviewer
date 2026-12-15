struct Uniforms {
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
};

@vertex
fn vertex(in: VertexInput) -> @builtin(position) vec4<f32> {
    return u.light_vp * u.model * vec4<f32>(in.position, 1.0);
}

@fragment
fn fragment() {
}
