use std::{
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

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
    assert_eq!(image.dimensions(), (320, 240));
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    let transparent_pixels = image.pixels().filter(|pixel| pixel.0[3] == 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    assert!(
        transparent_pixels > 100,
        "render background is not transparent"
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
    assert_eq!(image.dimensions(), (320, 240));

    // Center pixel hits the cube's +Z face rotated by the node quaternion in examples/cube.gltf.
    let center = image.get_pixel(160, 120).0;
    assert_eq!(center[3], 65535);
    let nx = (f32::from(center[0]) / 65535.0) * 2.0 - 1.0;
    let nz = (f32::from(center[1]) / 65535.0) * 2.0 - 1.0;
    let ny = (f32::from(center[2]) / 65535.0) * 2.0 - 1.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    assert!((len - 1.0).abs() < 0.01, "normal is not unit length: {len}");
    assert!(nx > 0.4 && nz > 0.5, "unexpected center normal: ({nx}, {ny}, {nz})");

    let transparent_pixels = image.pixels().filter(|pixel| pixel.0[3] == 0).count();
    assert!(
        transparent_pixels > 100,
        "render background is not transparent"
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
    assert_eq!(image.dimensions(), (320, 240));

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
    assert_eq!(image.dimensions(), (320, 240));
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    let transparent_pixels = image.pixels().filter(|pixel| pixel.0[3] == 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    assert!(
        transparent_pixels > 100,
        "render background is not transparent"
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
    assert_eq!(image.dimensions(), (320, 240));
    let visible_pixels = image.pixels().filter(|pixel| pixel.0[3] > 0).count();
    let transparent_pixels = image.pixels().filter(|pixel| pixel.0[3] == 0).count();
    assert!(visible_pixels > 100, "render contains no visible cube");
    assert!(
        transparent_pixels > 100,
        "render background is not transparent"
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
    let front_center = front_normals.to_rgba16().get_pixel(80, 60).0;
    let top_center = top_normals.to_rgba16().get_pixel(80, 60).0;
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
    let front_center = front_lit.get_pixel(80, 60).0;
    let back_center = back_lit.get_pixel(80, 60).0;
    assert!(
        front_center[0] > back_center[0],
        "expected front-lit pixel ({front_center:?}) brighter than back-lit ({back_center:?})"
    );

    std::fs::remove_dir_all(dir).unwrap();
}
