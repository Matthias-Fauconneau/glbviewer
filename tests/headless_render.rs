use std::{
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

/// A tightly fitted + trimmed render fits within the requested size, fills
/// it on at least one axis, and has visible pixels on every edge.
fn assert_tightly_fitted(width: u32, height: u32, requested_width: u32, requested_height: u32) {
    assert!(
        width <= requested_width && height <= requested_height,
        "{width}x{height} exceeds requested {requested_width}x{requested_height}"
    );
    assert!(
        width * 10 >= requested_width * 9 || height * 10 >= requested_height * 9,
        "{width}x{height} does not tightly fill {requested_width}x{requested_height}"
    );
}

/// Count of the most frequent exact pixel value (the solid hidden RGB
/// value of transparent pixels should be plentiful).
fn most_common_pixel_count<T: Eq + std::hash::Hash + Copy>(
    pixels: impl Iterator<Item = T>,
) -> usize {
    let mut counts = std::collections::HashMap::new();
    for pixel in pixels {
        *counts.entry(pixel).or_insert(0usize) += 1;
    }
    counts.values().copied().max().unwrap_or(0)
}

#[test]
fn cube_example_has_a_complete_embedded_mesh_buffer() {
    use base64::Engine;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let gltf: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let buffer = gltf["buffers"][0]["uri"].as_str().unwrap();
    let encoded = buffer
        .strip_prefix("data:application/octet-stream;base64,")
        .unwrap();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .unwrap();

    assert_eq!(
        decoded.len(),
        gltf["buffers"][0]["byteLength"].as_u64().unwrap() as usize
    );
    assert_eq!(
        gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"],
        0
    );
    assert_eq!(gltf["accessors"][2]["count"], 36);
}

/// Exercises Bevy's actual offscreen renderer; it needs an installed wgpu adapter.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_to_a_transparent_png() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args(["--output", output.to_str().unwrap(), "--size", "320x240"])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let image = image::open(&output).unwrap().to_rgba8();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    // Background stays transparent, but its hidden RGB value is one solid
    // contrasting colour.
    let transparent: Vec<_> = image
        .pixels()
        .filter(|pixel| pixel.0[3] == 0)
        .map(|pixel| pixel.0)
        .collect();
    assert!(
        transparent.len() > 100,
        "render background is not transparent"
    );
    let filled_pixels = most_common_pixel_count(transparent.into_iter());
    assert!(
        filled_pixels > 100,
        "transparent pixels do not share a solid hidden RGB value"
    );

    std::fs::remove_file(output).unwrap();
}

/// Exercises `--mode normals --output` and verifies 16-bit PNG output with world-space normals.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_normals_to_16bit_png() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-normals-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--mode",
            "normals",
            "--output",
            output.to_str().unwrap(),
            "--size",
            "320x240",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let decoded = image::open(&output).unwrap();
    assert_eq!(decoded.color(), image::ColorType::Rgba16);
    let image = decoded.to_rgba16();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);

    // Center pixel hits the cube's +Z face rotated by the node quaternion in examples/cube.gltf.
    let center = image.get_pixel(width / 2, height / 2).0;
    assert_eq!(center[3], 65535);
    let nx = (f32::from(center[0]) / 65535.0) * 2.0 - 1.0;
    let nz = (f32::from(center[1]) / 65535.0) * 2.0 - 1.0;
    let ny = (f32::from(center[2]) / 65535.0) * 2.0 - 1.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    assert!((len - 1.0).abs() < 0.01, "normal is not unit length: {len}");
    assert!(nx > 0.4 && nz > 0.5, "unexpected center normal: ({nx}, {ny}, {nz})");

    // Background stays transparent with one solid hidden RGB value.
    let transparent: Vec<_> = image
        .pixels()
        .filter(|pixel| pixel.0[3] == 0)
        .map(|pixel| pixel.0)
        .collect();
    assert!(
        transparent.len() > 100,
        "render background is not transparent"
    );
    let filled_pixels = most_common_pixel_count(transparent.into_iter());
    assert!(
        filled_pixels > 100,
        "transparent pixels do not share a solid hidden RGB value"
    );
    // 1-sample rendering produces binary alpha (no MSAA edge blending).
    assert!(
        image
            .pixels()
            .all(|pixel| pixel.0[3] == 0 || pixel.0[3] == 65535),
        "normals render contains anti-aliased edge alpha"
    );

    std::fs::remove_file(output).unwrap();
}

/// Exercises `--mode world-y --output` and verifies single-channel 16-bit grayscale PNG output.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_world_y_to_16bit_grayscale_png() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-world-y-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--mode",
            "world-y",
            "--output",
            output.to_str().unwrap(),
            "--size",
            "320x240",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let decoded = image::open(&output).unwrap();
    assert_eq!(decoded.color(), image::ColorType::L16);
    let image = decoded.to_luma16();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);

    let non_zero_pixels = image.pixels().filter(|pixel| pixel.0[0] > 0).count();
    let zero_pixels = image.pixels().filter(|pixel| pixel.0[0] == 0).count();
    assert!(non_zero_pixels > 100, "render contains no non-zero height pixels");
    assert!(zero_pixels > 100, "render background is not zero");

    std::fs::remove_file(output).unwrap();
}

/// Exercises `--mode albedo --output` and verifies transparent 8-bit PNG output.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_albedo_to_transparent_png() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-albedo-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--mode",
            "albedo",
            "--output",
            output.to_str().unwrap(),
            "--size",
            "320x240",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let image = image::open(&output).unwrap().to_rgba8();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    // Background stays transparent with one solid hidden RGB value.
    let transparent: Vec<_> = image
        .pixels()
        .filter(|pixel| pixel.0[3] == 0)
        .map(|pixel| pixel.0)
        .collect();
    assert!(
        transparent.len() > 100,
        "render background is not transparent"
    );
    let filled_pixels = most_common_pixel_count(transparent.into_iter());
    assert!(
        filled_pixels > 100,
        "transparent pixels do not share a solid hidden RGB value"
    );
    // 1-sample rendering produces binary alpha (no MSAA edge blending).
    assert!(
        image
            .pixels()
            .all(|pixel| pixel.0[3] == 0 || pixel.0[3] == 255),
        "albedo render contains anti-aliased edge alpha"
    );

    std::fs::remove_file(output).unwrap();
}

/// Exercises `--mode shadow --output` and verifies transparent 8-bit PNG output.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_shadow_to_transparent_png() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-shadow-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--mode",
            "shadow",
            "--output",
            output.to_str().unwrap(),
            "--size",
            "320x240",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let image = image::open(&output).unwrap().to_rgba8();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    // Background stays transparent with one solid hidden RGB value.
    let transparent: Vec<_> = image
        .pixels()
        .filter(|pixel| pixel.0[3] == 0)
        .map(|pixel| pixel.0)
        .collect();
    assert!(
        transparent.len() > 100,
        "render background is not transparent"
    );
    let filled_pixels = most_common_pixel_count(transparent.into_iter());
    assert!(
        filled_pixels > 100,
        "transparent pixels do not share a solid hidden RGB value"
    );
    // Visible pixels should be grayscale (R == G == B) and include lit (255) pixels.
    assert!(
        image
            .pixels()
            .filter(|pixel| pixel.0[3] == 255)
            .all(|pixel| pixel.0[0] == pixel.0[1] && pixel.0[1] == pixel.0[2]),
        "shadow pass output is not grayscale"
    );
    let lit_pixels = image
        .pixels()
        .filter(|pixel| pixel.0[3] == 255 && pixel.0[0] == 255)
        .count();
    assert!(lit_pixels > 100, "shadow pass contains no lit pixels");

    std::fs::remove_file(output).unwrap();
}

/// Exercises multiple `--view` and `--mode` passes in a single invocation.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_multiple_view_and_mode_passes() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "glbviewer-multipass-{}-{}",
        std::process::id(),
        now.as_nanos()
    ));
    let template = dir.join("{view}-{mode}.png");
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--view",
            "front",
            "--view",
            "top",
            "--mode",
            "lit",
            "--mode",
            "normals",
            "--output",
            template.to_str().unwrap(),
            "--size",
            "160x120",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let front_lit = image::open(dir.join("front-lit.png")).unwrap();
    assert_eq!(front_lit.color(), image::ColorType::Rgba8);
    let front_normals = image::open(dir.join("front-normals.png")).unwrap();
    assert_eq!(front_normals.color(), image::ColorType::Rgba16);
    let top_lit = image::open(dir.join("top-lit.png")).unwrap();
    assert_eq!(top_lit.color(), image::ColorType::Rgba8);
    let top_normals = image::open(dir.join("top-normals.png")).unwrap();
    assert_eq!(top_normals.color(), image::ColorType::Rgba16);

    // Front and top normals should differ at the center pixel (different faces visible).
    let front_normals = front_normals.to_rgba16();
    let top_normals = top_normals.to_rgba16();
    assert_tightly_fitted(
        front_normals.width(),
        front_normals.height(),
        160,
        120,
    );
    assert_tightly_fitted(top_normals.width(), top_normals.height(), 160, 120);
    let front_center = front_normals
        .get_pixel(front_normals.width() / 2, front_normals.height() / 2)
        .0;
    let top_center = top_normals
        .get_pixel(top_normals.width() / 2, top_normals.height() / 2)
        .0;
    assert_ne!(front_center, top_center);

    std::fs::remove_dir_all(dir).unwrap();
}

/// Exercises multiple `--light` passes in a single invocation.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_multiple_light_passes() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "glbviewer-multilight-{}-{}",
        std::process::id(),
        now.as_nanos()
    ));
    let template = dir.join("{light}-{mode}.png");
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--light",
            "0,0",
            "--light",
            "180,0",
            "--mode",
            "lit",
            "--output",
            template.to_str().unwrap(),
            "--size",
            "160x120",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let front_lit = image::open(dir.join("0,0-lit.png")).unwrap().to_rgba8();
    let back_lit = image::open(dir.join("180,0-lit.png")).unwrap().to_rgba8();
    // Front light illuminates the front face brightly; back light puts it in shadow.
    assert_tightly_fitted(front_lit.width(), front_lit.height(), 160, 120);
    assert_tightly_fitted(back_lit.width(), back_lit.height(), 160, 120);
    let front_center = front_lit.get_pixel(front_lit.width() / 2, front_lit.height() / 2).0;
    let back_center = back_lit.get_pixel(back_lit.width() / 2, back_lit.height() / 2).0;
    assert!(
        front_center[0] > back_center[0],
        "expected front-lit pixel ({front_center:?}) brighter than back-lit ({back_center:?})"
    );

    std::fs::remove_dir_all(dir).unwrap();
}

/// Without `--size`, a headless render defaults to 512x384, fitted tightly
/// to the model and trimmed of empty borders.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_at_default_size_tightly_fitted_and_trimmed() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!("glbviewer-cube-default-{}-{}.png", std::process::id(), now.as_nanos()));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args(["--output", output.to_str().unwrap()])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let image = image::open(&output).unwrap().to_rgba8();
    assert_tightly_fitted(image.width(), image.height(), 512, 384);
    // Trimmed: every edge has a visible pixel.
    let (width, height) = image.dimensions();
    assert!((0..width).any(|x| image.get_pixel(x, 0).0[3] > 0), "top edge empty");
    assert!((0..width).any(|x| image.get_pixel(x, height - 1).0[3] > 0), "bottom edge empty");
    assert!((0..height).any(|y| image.get_pixel(0, y).0[3] > 0), "left edge empty");
    assert!((0..height).any(|y| image.get_pixel(width - 1, y).0[3] > 0), "right edge empty");

    std::fs::remove_file(output).unwrap();
}

/// Wireframe mode draws only the mesh edges without filling solid faces.
#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn renders_the_example_cube_wireframe_without_solid_fill() {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let output = std::env::temp_dir().join(format!(
        "glbviewer-cube-wireframe-{}-{}.png",
        std::process::id(),
        now.as_nanos()
    ));
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let result = Command::new(env!("CARGO_BIN_EXE_glbviewer"))
        .args([
            "--wireframe",
            "--output",
            output.to_str().unwrap(),
            "--size",
            "320x240",
        ])
        .arg(model)
        .output()
        .expect("run glbviewer");

    assert!(
        result.status.success(),
        "glbviewer exited with {}\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let image = image::open(&output).unwrap().to_rgba8();
    let (width, height) = image.dimensions();
    assert_tightly_fitted(width, height, 320, 240);
    let total_pixels = (width * height) as usize;
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    let transparent_pixels = total_pixels - visible_pixels;
    assert!(visible_pixels > 100, "wireframe render contains no visible edges");
    assert!(
        transparent_pixels > visible_pixels * 2,
        "wireframe render has too many filled pixels ({visible_pixels} visible vs {transparent_pixels} transparent)"
    );

    std::fs::remove_file(output).unwrap();
}

#[test]
fn library_loads_example_cube_model_once() {
    let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let loaded = glbviewer::load_model(&model_path, &glbviewer::LoadOptions::default())
        .expect("load cube.gltf via library API");
    assert_eq!(loaded.primitives.len(), 1);
    assert!(loaded.bounds.is_some());
}

#[test]
#[ignore = "requires a working GPU or software graphics adapter"]
fn library_renders_multiple_times_while_loading_once() {
    let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cube.gltf");
    let mut renderer =
        glbviewer::HeadlessRenderer::load(&model_path, &glbviewer::LoadOptions::default())
            .expect("load model into HeadlessRenderer");

    let lit = renderer
        .render(&glbviewer::RenderOptions {
            size: glbviewer::RenderSize {
                width: 160,
                height: 120,
            },
            mode: glbviewer::RenderMode::Lit,
            ..Default::default()
        })
        .expect("render lit pass");
    assert_eq!(lit.image.width(), 160);
    assert_eq!(lit.image.height(), 120);
    assert_eq!(lit.image.format, glbviewer::CaptureFormat::Rgba8UnormSrgb);

    let normals = renderer
        .render(&glbviewer::RenderOptions {
            size: glbviewer::RenderSize {
                width: 160,
                height: 120,
            },
            view: glbviewer::ViewAngle::ISOMETRIC,
            mode: glbviewer::RenderMode::Normals,
            ..Default::default()
        })
        .expect("render normals pass");
    assert_eq!(normals.image.width(), 160);
    assert_eq!(normals.image.height(), 120);
    assert_eq!(normals.image.format, glbviewer::CaptureFormat::Rgba16Float);
}
