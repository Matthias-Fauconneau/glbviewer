struct BloomUniforms {
    texel_size_and_params: vec4<f32>, // xy = 1/size, z = threshold, w = strength
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vertex(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Fullscreen triangle covering clip space [-1, 1]^2.
    var pos = vec2<f32>(-1.0, -1.0);
    if (vertex_index == 1u) {
        pos = vec2<f32>(3.0, -1.0);
    } else if (vertex_index == 2u) {
        pos = vec2<f32>(-1.0, 3.0);
    }
    var out: VertexOutput;
    out.position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>(pos.x * 0.5 + 0.5, pos.y * 0.5 + 0.5);
    return out;
}

fn bright_sample(uv: vec2<f32>, threshold: f32) -> vec3<f32> {
    let s = textureSampleLevel(scene_tex, scene_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
    if (s.a <= 0.001) {
        return vec3<f32>(0.0);
    }
    let lum = dot(s.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= threshold) {
        return vec3<f32>(0.0);
    }
    let excess = (lum - threshold) / max(1.0 - threshold, 1e-4);
    return s.rgb * excess * s.a;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let base = textureSampleLevel(scene_tex, scene_sampler, in.uv, 0.0);
    if (base.a <= 0.001) {
        return base;
    }

    let texel = params.texel_size_and_params.xy;
    let threshold = params.texel_size_and_params.z;
    let strength = params.texel_size_and_params.w;

    // Two-ring radial soft halo (inner 6px + outer 14px) using bilinear taps so both
    // interactive and headless Lit renders get identical highlight/emissive bloom.
    let r1 = texel * 5.0;
    let r2 = texel * 12.0;

    var halo = bright_sample(in.uv, threshold) * 0.16;
    halo += (
        bright_sample(in.uv + vec2<f32>(r1.x, 0.0), threshold) +
        bright_sample(in.uv - vec2<f32>(r1.x, 0.0), threshold) +
        bright_sample(in.uv + vec2<f32>(0.0, r1.y), threshold) +
        bright_sample(in.uv - vec2<f32>(0.0, r1.y), threshold)
    ) * 0.095;
    halo += (
        bright_sample(in.uv + vec2<f32>(r1.x * 0.707, r1.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(-r1.x * 0.707, r1.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(r1.x * 0.707, -r1.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(-r1.x * 0.707, -r1.y * 0.707), threshold)
    ) * 0.065;
    halo += (
        bright_sample(in.uv + vec2<f32>(r2.x, 0.0), threshold) +
        bright_sample(in.uv - vec2<f32>(r2.x, 0.0), threshold) +
        bright_sample(in.uv + vec2<f32>(0.0, r2.y), threshold) +
        bright_sample(in.uv - vec2<f32>(0.0, r2.y), threshold) +
        bright_sample(in.uv + vec2<f32>(r2.x * 0.707, r2.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(-r2.x * 0.707, r2.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(r2.x * 0.707, -r2.y * 0.707), threshold) +
        bright_sample(in.uv + vec2<f32>(-r2.x * 0.707, -r2.y * 0.707), threshold)
    ) * 0.0325;

    return vec4<f32>(base.rgb + halo * strength, base.a);
}
