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
    sheen_params: vec4<f32>,
    anisotropy_params: vec4<f32>,
    optical_params: vec4<f32>,
    attenuation_params: vec4<f32>,
    iridescence_params: vec4<f32>,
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

fn distribution_ggx_aniso(
    n_dot_h: f32,
    t_dot_h: f32,
    b_dot_h: f32,
    alpha_t: f32,
    alpha_b: f32,
) -> f32 {
    let a2 = alpha_t * alpha_b;
    let f = vec3<f32>(alpha_b * t_dot_h, alpha_t * b_dot_h, a2 * n_dot_h);
    let w2 = a2 / max(dot(f, f), 1e-6);
    return a2 * w2 * w2 / PI;
}

fn visibility_smith_ggx_correlated_aniso(
    alpha_t: f32,
    alpha_b: f32,
    t_dot_v: f32,
    b_dot_v: f32,
    t_dot_l: f32,
    b_dot_l: f32,
    n_dot_v: f32,
    n_dot_l: f32,
) -> f32 {
    let lambda_v = n_dot_l * length(vec3<f32>(alpha_t * t_dot_v, alpha_b * b_dot_v, n_dot_v));
    let lambda_l = n_dot_v * length(vec3<f32>(alpha_t * t_dot_l, alpha_b * b_dot_l, n_dot_l));
    return 0.5 / max(lambda_v + lambda_l, 1e-5);
}

fn distribution_charlie(sheen_roughness: f32, n_dot_h: f32) -> f32 {
    let r = max(sheen_roughness, 0.07);
    let alpha = r * r;
    let inv_alpha = 1.0 / alpha;
    let cos2h = n_dot_h * n_dot_h;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / (2.0 * PI);
}

fn visibility_ashikhmin(n_dot_v: f32, n_dot_l: f32) -> f32 {
    return 1.0 / (4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v) + 1e-5);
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
    let n_dot_l = max(dot(n, light_dir), 0.0);
    // Offset receiver slightly along its geometric normal to prevent self-shadowing
    // on thin solidified shells without washing out contact shadows.
    let biased_pos = world_pos + n * (0.002 + 0.003 * (1.0 - n_dot_l));
    let light_clip = u.light_vp * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.003 * (1.0 - n_dot_l), 0.0008);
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

    let raw_sheen = max(u.sheen_params.r, max(u.sheen_params.g, u.sheen_params.b));
    let keep_world_normal = (tex_flags & 64u) != 0u;
    var n = normalize(in.world_normal);
    if (!is_front && !keep_world_normal) {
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
        // Use derivative-based alpha-to-coverage without pixel dithering so layered masked
        // alpha-masked shells stay smooth along grazing-angle silhouettes.
        let soft_factor = smoothstep(0.0, 0.18, raw_sheen);
        let alpha_fw = max(fwidth(base.a), 1e-4);
        let aa_width = max(alpha_fw * mix(1.0, 1.5, soft_factor), mix(1e-4, 0.08, soft_factor));
        out_alpha = clamp((base.a - u.emissive_and_cutoff.w) / aa_width + 0.5, 0.0, 1.0);
    }

    if (mode == 2u) {
        return vec4<f32>(n.xzy * 0.5 + 0.5, out_alpha);
    }

    if (mode == 8u) {
        let vn = normalize((u.view * vec4<f32>(n, 0.0)).xyz);
        return vec4<f32>(vec3<f32>(vn.x, -vn.y, vn.z) * 0.5 + 0.5, out_alpha);
    }

    if (mode == 9u) {
        if (!is_front) {
            return vec4<f32>(1.0, 0.0, 1.0, out_alpha);
        }
        let shade = 0.45 + 0.55 * abs(normalize(in.world_normal).y);
        return vec4<f32>(vec3<f32>(0.22, 0.72, 0.35) * shade, out_alpha);
    }

    if (mode == 7u) {
        let view_depth = -(u.view * vec4<f32>(in.world_pos, 1.0)).z;
        return vec4<f32>(view_depth, view_depth, view_depth, out_alpha);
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

    let f = fresnel_schlick(h_dot_v, f0);

    var specular = vec3<f32>(0.0);
    let aniso_strength = select(0.0, u.anisotropy_params.x, mode == 0u);
    if (aniso_strength > 0.0) {
        let t_raw = in.world_tangent.xyz;
        var tangent_base: vec3<f32>;
        if (dot(t_raw - n * dot(n, t_raw), t_raw - n * dot(n, t_raw)) > 1e-6) {
            tangent_base = normalize(t_raw - n * dot(n, t_raw));
        } else {
            let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.99);
            tangent_base = normalize(cross(up, n));
        }
        let bitangent_base = normalize(cross(n, tangent_base) * select(1.0, in.world_tangent.w, abs(in.world_tangent.w) > 0.5));
        let aniso_rot = u.anisotropy_params.y;
        let cos_r = cos(aniso_rot);
        let sin_r = sin(aniso_rot);
        let aniso_t = tangent_base * cos_r + bitangent_base * sin_r;
        let aniso_b = -tangent_base * sin_r + bitangent_base * cos_r;
        let alpha = roughness * roughness;
        let alpha_t = mix(alpha, 1.0, aniso_strength * aniso_strength);
        let alpha_b = alpha;
        let ndf_aniso = distribution_ggx_aniso(
            n_dot_h,
            dot(aniso_t, half_vec),
            dot(aniso_b, half_vec),
            alpha_t,
            alpha_b,
        );
        let vis_aniso = visibility_smith_ggx_correlated_aniso(
            alpha_t,
            alpha_b,
            dot(aniso_t, view_dir),
            dot(aniso_b, view_dir),
            dot(aniso_t, light_dir),
            dot(aniso_b, light_dir),
            n_dot_v,
            n_dot_l,
        );
        specular = ndf_aniso * vis_aniso * f;
    } else {
        let ndf = distribution_ggx(n_dot_h, roughness);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness);
        specular = (ndf * g * f) / (4.0 * n_dot_v * n_dot_l + 1e-4);
    }

    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;

    let shadow = compute_shadow(in.world_pos, n, light_dir);
    let sun_radiance = vec3<f32>(u.lighting_params.x);
    var base_weight = 1.0;
    var sheen_direct = vec3<f32>(0.0);
    var scatter = vec3<f32>(0.0);
    let sheen_color = select(vec3<f32>(0.0), u.sheen_params.rgb, mode == 0u);
    let sheen_max = max(sheen_color.r, max(sheen_color.g, sheen_color.b));
    if (sheen_max > 0.0) {
        let sheen_roughness = clamp(u.sheen_params.w, 0.07, 1.0);
        let sheen_ndf = distribution_charlie(sheen_roughness, n_dot_h);
        let sheen_vis = visibility_ashikhmin(n_dot_v, n_dot_l);
        sheen_direct = sheen_color * sheen_ndf * sheen_vis;
        base_weight = 1.0 - sheen_max * 0.15;

        // Soft wrap and albedo-weighted backlit rim scattering for sheen-enabled
        // materials, weighted to avoid blowing out low-albedo surfaces.
        let sheen_lum = dot(sheen_color, vec3<f32>(0.2126, 0.7152, 0.0722));
        let albedo_lum = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let fiber_transmittance = clamp(mix(albedo_lum, 1.0, 0.15), 0.0, 1.0);
        let wrap = 0.25 + 0.35 * roughness;
        let n_dot_l_raw = dot(n, light_dir);
        let wrap_diffuse = max((n_dot_l_raw + wrap) / (1.0 + wrap), 0.0);
        let extra_wrap = max(wrap_diffuse - n_dot_l, 0.0) * mix(0.35, 1.0, shadow);
        let backlit = pow(clamp(dot(view_dir, -light_dir), 0.0, 1.0), 2.2)
            * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.2)
            * (0.35 + 0.65 * shadow);
        let halo_tint = mix(albedo, sheen_color, 0.45);
        scatter = (albedo / PI) * extra_wrap * (sheen_lum * 0.75)
            + halo_tint * backlit * (fiber_transmittance * (0.35 + 0.65 * sheen_max) * (0.45 + 0.55 * roughness) * 1.15);
    }

    let direct = ((diffuse + specular) * base_weight + sheen_direct) * sun_radiance * n_dot_l * shadow
        + scatter * sun_radiance;

    // Soft procedural studio dome (three-band hemisphere + dual broad softbox panels +
    // horizon wrap + clearcoat Fresnel sheen) so glossy dielectrics and metals read
    // cleanly without harsh polygonal specular blotches.
    let ambient_intensity = u.light_dir_and_ambient.w;
    let hemi_factor = n.y * 0.5 + 0.5;
    let hemi_color = mix(vec3<f32>(0.50, 0.56, 0.68), vec3<f32>(1.16, 1.18, 1.22), hemi_factor);
    let fill_dir = normalize(vec3<f32>(-light_dir.x, 0.30, -light_dir.z) + vec3<f32>(0.0, 0.0, 1e-4));
    let fill_diffuse = max(dot(n, fill_dir), 0.0) * 0.38;
    let rim_dir = normalize(vec3<f32>(-view_dir.x * 0.5, 0.45, -view_dir.z * 0.5));
    let rim_diffuse = max(dot(n, rim_dir), 0.0) * 0.16;
    let ambient_diffuse = (hemi_color + vec3<f32>(fill_diffuse + rim_diffuse)) * kd * albedo * ao;

    let refl_dir = reflect(-view_dir, n);
    let sky_up = refl_dir.y * 0.5 + 0.5;
    let sky_horizon = exp(-abs(refl_dir.y) * 3.2);
    let sky_refl = mix(vec3<f32>(0.24, 0.28, 0.36), vec3<f32>(1.04, 1.08, 1.14), sky_up)
        + vec3<f32>(0.26, 0.32, 0.42) * sky_horizon;
    // Dual broad studio softboxes (overhead key + cool side kicker) softened by roughness.
    let box_pow = mix(14.0, 2.2, roughness);
    let key_box_dir = normalize(view_dir * 0.45 + vec3<f32>(0.28, 0.86, 0.22));
    let fill_box_dir = normalize(vec3<f32>(-0.78, 0.32, 0.54));
    let key_softbox = pow(max(dot(refl_dir, key_box_dir), 0.0), box_pow);
    let fill_softbox = pow(max(dot(refl_dir, fill_box_dir), 0.0), box_pow * 0.65);
    let env_radiance = sky_refl
        + vec3<f32>(1.0, 0.99, 0.98) * (key_softbox * (1.0 - roughness * 0.72) * 0.62)
        + vec3<f32>(0.68, 0.82, 1.0) * (fill_softbox * (1.0 - roughness * 0.65) * 0.38);
    let fresnel_env = fresnel_schlick(n_dot_v, f0);
    let env_rough_atten = 1.0 - roughness * 0.48;
    let ambient_spec = env_radiance * fresnel_env * env_rough_atten * ao;

    // Subtle grazing Fresnel rim & cool scatter accent for low-roughness dielectrics.
    let edge_fresnel = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.4);
    let dielectric_gloss = select(0.0, (1.0 - metallic) * clamp(1.0 - roughness * 1.4, 0.0, 1.0), mode == 0u);
    let rim_glow = mix(albedo, vec3<f32>(0.68, 0.86, 1.0), 0.45) * edge_fresnel * dielectric_gloss * 0.26 * ao;

    // Optional glTF optical extensions (strictly gated to Lit mode).
    var coat_direct = vec3<f32>(0.0);
    var coat_env = vec3<f32>(0.0);
    var volume_scatter = vec3<f32>(0.0);
    var irid_spec = vec3<f32>(0.0);
    if (mode == 0u) {
        let cc_factor = clamp(u.anisotropy_params.z, 0.0, 1.0);
        if (cc_factor > 0.0) {
            let cc_rough = clamp(u.anisotropy_params.w, 0.04, 1.0);
            let cc_ndf = distribution_ggx(n_dot_h, cc_rough);
            let cc_g = geometry_smith(n_dot_v, n_dot_l, cc_rough);
            let cc_f = fresnel_schlick(max(dot(half_vec, view_dir), 0.0), vec3<f32>(0.04));
            coat_direct = ((cc_ndf * cc_g * cc_f) / (4.0 * n_dot_v * n_dot_l + 1e-4)) * cc_factor * sun_radiance * n_dot_l * shadow;
            let cc_f_env = fresnel_schlick(n_dot_v, vec3<f32>(0.04));
            coat_env = env_radiance * cc_f_env * cc_factor * (1.0 - cc_rough * 0.55) * ao;
        }
        let transmission = clamp(u.optical_params.x, 0.0, 1.0);
        if (transmission > 0.0) {
            let ior = max(u.optical_params.y, 1.0);
            let thickness = max(u.optical_params.z, 0.02);
            let att_dist = max(u.optical_params.w, 0.001);
            let att_color = max(u.attenuation_params.rgb, vec3<f32>(0.001));
            let f0_ior = pow((ior - 1.0) / (ior + 1.0), 2.0);
            let refr_fresnel = f0_ior + (1.0 - f0_ior) * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 4.0);
            let sigma_a = -log(att_color) / att_dist;
            let beer = exp(-sigma_a * thickness);
            // Approximate internal forward/wrap scatter through transmissive volume media.
            let view_back = pow(clamp(dot(view_dir, -light_dir) * 0.5 + 0.5, 0.0, 1.0), 2.2);
            let internal_glow = beer * mix(albedo, att_color, 0.45) * (0.12 + 0.88 * view_back) * (0.35 + 0.65 * n_dot_v);
            volume_scatter = (internal_glow * sun_radiance * 0.22 + att_color * refr_fresnel * env_radiance * 0.24) * transmission * ao;
        }
        let irid_factor = clamp(u.iridescence_params.x, 0.0, 1.0);
        if (irid_factor > 0.0) {
            let irid_ior = max(u.iridescence_params.y, 1.0);
            let phase = (1.0 - n_dot_v) * 6.28318 * (irid_ior * 0.55);
            let irid_rgb = 0.5 + 0.5 * cos(phase + vec3<f32>(0.0, 2.094, 4.188));
            let irid_fresnel = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 1.8);
            irid_spec = irid_rgb * irid_fresnel * irid_factor * (0.45 + 0.55 * env_radiance) * ao * 0.55;
        }
    }

    let ambient = (ambient_diffuse + ambient_spec + rim_glow + coat_env + irid_spec) * ambient_intensity;
    var color = ambient + direct + coat_direct + volume_scatter + emissive;
    if (u.flags.w != 0u) {
        color = mix(color, vec3<f32>(1.0, 0.75, 0.2), 0.22);
    }
    color = tonemap(color * u.lighting_params.y);
    return vec4<f32>(color, out_alpha);
}
