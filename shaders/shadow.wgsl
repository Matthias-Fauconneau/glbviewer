struct Uniforms {
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
    mask_params: vec4<f32>, // x = alpha_cutoff, y = 1.0 if alpha_mode == Mask else 0.0
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
@group(0) @binding(1)
var base_color_tex: texture_2d<f32>;
@group(0) @binding(2)
var tex_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = u.light_vp * u.model * vec4<f32>(in.position, 1.0);
    out.uv = in.uv;
    out.alpha = in.color.a;
    return out;
}

@fragment
fn fragment(in: VertexOutput) {
    if (u.mask_params.y > 0.5) {
        let a = textureSample(base_color_tex, tex_sampler, in.uv).a * in.alpha;
        let cutoff = u.mask_params.x;
        // Soften masked shadow casting with interleaved gradient noise so dense
        // overlapping masked layers (e.g., fur shells) produce soft PCF-filtered
        // partial shadows instead of harsh binary self-shadow streaks.
        let noise = fract(52.9829189 * fract(dot(floor(in.clip_pos.xy), vec2<f32>(0.06711056, 0.00583715))));
        let density = smoothstep(cutoff * 0.85, 1.0, a);
        if (density < noise) {
            discard;
        }
    }
}
