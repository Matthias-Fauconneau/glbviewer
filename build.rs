use std::{fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let shader_out_dir = Path::new(glbviewer_shaders::OUT_DIR);
    println!("cargo:rustc-env=SHADER_OUT_DIR={}", shader_out_dir.display());

    let mut stems: Vec<String> = Vec::new();
    for entry in fs::read_dir(shader_out_dir)
        .expect("glbviewer-shaders OUT_DIR exists (build-dependency built first)")
        .flatten()
    {
        if let Some(stem) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.strip_suffix("_spv.o"))
        {
            stems.push(stem.to_string());
        }
    }
    stems.sort();
    for stem in stems {
        println!(
            "cargo:rerun-if-changed={}",
            shader_out_dir.join(format!("{stem}.iface")).display()
        );
        println!(
            "cargo:rustc-link-arg={}",
            shader_out_dir.join(format!("{stem}_spv.o")).display()
        );
    }
}
