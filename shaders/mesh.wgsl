struct Uniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    base_color: vec4<f32>,
    emissive_and_cutoff: vec4<f32>,
    light_dir_and_ambient: vec4<f32>,
    camera_pos_and_y_scale: vec4<f32>,
    pbr_params: vec4<f32>,
    lighting_params: vec4<f32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var base_color_tex: texture_2d<f32>;
@group(0) @binding(2) var mr_tex: texture_2d<f32>;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;
@group(0) @binding(4) var emissive_tex: texture_2d<f32>;
@group(0) @binding(5) var occ_tex: texture_2d<f32>;
@group(0) @binding(6) var shadow_tex: texture_2d<f32>;
@group(0) @binding(7) var uv_grid_tex: texture_2d<f32>;
@group(0) @binding(8) var tex_sampler: sampler;
@group(0) @binding(9) var shadow_sampler: sampler;
@group(0) @binding(10) var tonemap_lut_tex: texture_3d<f32>;
@group(0) @binding(11) var tonemap_lut_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) world_tangent: vec4<f32>,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = u.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = u.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = (u.normal_mat * vec4<f32>(in.normal, 0.0)).xyz;
    out.uv = in.uv;
    out.color = in.color;
    let wt = (u.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    out.world_tangent = vec4<f32>(wt, in.tangent.w);
    return out;
}

const PI: f32 = 3.14159265359;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / (n_dot_v * (1.0 - k) + k + 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn tonemap(stimulus: vec3<f32>) -> vec3<f32> {
    let s = max(stimulus, vec3<f32>(0.0));
    let uv = (s / (s + 1.0)) * (47.0 / 48.0) + (0.5 / 48.0);
    return textureSampleLevel(
        tonemap_lut_tex,
        tonemap_lut_sampler,
        clamp(uv, vec3<f32>(0.0), vec3<f32>(1.0)),
        0.0,
    ).rgb;
}

fn compute_shadow(world_pos: vec3<f32>, n: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let light_clip = u.light_vp * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.002 * (1.0 - max(dot(n, light_dir), 0.0)), 0.0005);
    let dims = vec2<f32>(textureDimensions(shadow_tex, 0));
    let texel = 1.0 / dims;
    var vis = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            let d = textureSampleLevel(shadow_tex, shadow_sampler, uv + offset, 0.0).r;
            if (ndc.z - bias <= d) {
                vis = vis + 1.0;
            }
        }
    }
    return vis / 9.0;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mode = u.flags.x;
    let alpha_mode = u.flags.y;
    let tex_flags = u.flags.z;

    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }

    var base = u.base_color * in.color;
    if ((tex_flags & 1u) != 0u && (alpha_mode != 0u || mode == 0u || mode == 1u)) {
        base = base * textureSample(base_color_tex, tex_sampler, in.uv);
    }

    let use_a2c = (tex_flags & 32u) != 0u;
    if (alpha_mode == 1u && !use_a2c && base.a < u.emissive_and_cutoff.w) {
        discard;
    }
    var out_alpha = 1.0;
    if (alpha_mode == 2u) {
        out_alpha = base.a;
    } else if (alpha_mode == 1u && use_a2c) {
        // Sharpen alpha around cutoff using screen-space derivatives so A2C keeps crisp silhouette coverage.
        out_alpha = clamp((base.a - u.emissive_and_cutoff.w) / max(fwidth(base.a), 1e-4) + 0.5, 0.0, 1.0);
    }

    if (mode == 2u) {
        return vec4<f32>(n.xzy * 0.5 + 0.5, out_alpha);
    }

    if (mode == 8u) {
        let vn = normalize((u.view * vec4<f32>(n, 0.0)).xyz);
        return vec4<f32>(vec3<f32>(vn.x, -vn.y, vn.z) * 0.5 + 0.5, out_alpha);
    }

    if (mode == 3u) {
        let y = clamp(in.world_pos.y * u.camera_pos_and_y_scale.w, 0.0, 1.0);
        return vec4<f32>(y, y, y, out_alpha);
    }

    if (mode == 7u) {
        let d = clamp(1.0 - in.clip_pos.z, 0.0, 1.0);
        return vec4<f32>(d, d, d, out_alpha);
    }

    let light_dir = normalize(u.light_dir_and_ambient.xyz);

    if (mode == 5u) {
        let shadow = compute_shadow(in.world_pos, n, light_dir);
        return vec4<f32>(shadow, shadow, shadow, out_alpha);
    }

    if (mode == 1u) {
        return vec4<f32>(base.rgb, out_alpha);
    }

    var albedo = base.rgb;
    var metallic = u.pbr_params.x;
    var roughness = u.pbr_params.y;
    var emissive = u.emissive_and_cutoff.rgb;
    var ao = 1.0;

    if (mode == 4u) {
        albedo = textureSample(uv_grid_tex, tex_sampler, in.uv).rgb;
        metallic = 0.0;
        roughness = 0.7;
        emissive = vec3<f32>(0.0);
    } else if (mode == 6u) {
        albedo = vec3<f32>(0.42, 0.41, 0.39);
        metallic = 0.0;
        roughness = 0.52;
        emissive = vec3<f32>(0.0);
    } else {
        if ((tex_flags & 2u) != 0u) {
            let mr = textureSample(mr_tex, tex_sampler, in.uv);
            roughness = roughness * mr.g;
            metallic = metallic * mr.b;
        }
        if ((tex_flags & 4u) != 0u) {
            let tn = textureSample(normal_tex, tex_sampler, in.uv).xyz * 2.0 - 1.0;
            let t_raw = in.world_tangent.xyz;
            if (dot(t_raw, t_raw) > 1e-6) {
                let t = normalize(t_raw - n * dot(n, t_raw));
                let b = cross(n, t) * in.world_tangent.w;
                let scaled = vec3<f32>(tn.xy * u.pbr_params.z, tn.z);
                n = normalize(t * scaled.x + b * scaled.y + n * scaled.z);
            }
        }
        if ((tex_flags & 8u) != 0u) {
            emissive = emissive * textureSample(emissive_tex, tex_sampler, in.uv).rgb;
        }
        if ((tex_flags & 16u) != 0u) {
            let occ = textureSample(occ_tex, tex_sampler, in.uv).r;
            ao = mix(1.0, occ, u.pbr_params.w);
        }
    }

    roughness = clamp(roughness, 0.04, 1.0);
    let view_dir = normalize(u.camera_pos_and_y_scale.xyz - in.world_pos);
    let half_vec = normalize(view_dir + light_dir);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let n_dot_l = max(dot(n, light_dir), 0.0);
    let n_dot_v = max(dot(n, view_dir), 1e-4);
    let n_dot_h = max(dot(n, half_vec), 0.0);
    let h_dot_v = max(dot(half_vec, view_dir), 0.0);

    let ndf = distribution_ggx(n_dot_h, roughness);
    let g = geometry_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(h_dot_v, f0);

    let specular = (ndf * g * f) / (4.0 * n_dot_v * n_dot_l + 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;

    let shadow = compute_shadow(in.world_pos, n, light_dir);
    let sun_radiance = vec3<f32>(u.lighting_params.x);
    let direct = (diffuse + specular) * sun_radiance * n_dot_l * shadow;

    let ambient = vec3<f32>(u.light_dir_and_ambient.w) * albedo * ao;
    var color = ambient + direct + emissive;
    if (u.flags.w != 0u) {
        color = mix(color, vec3<f32>(1.0, 0.75, 0.2), 0.22);
    }
    color = tonemap(color * u.lighting_params.y);
    return vec4<f32>(color, out_alpha);
}
