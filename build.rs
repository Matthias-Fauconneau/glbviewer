use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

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

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let lib_path = out_dir.join("libglbviewer_shaders_spv.a");
    let mut obj_paths = Vec::with_capacity(stems.len());
    for stem in stems {
        println!(
            "cargo:rerun-if-changed={}",
            shader_out_dir.join(format!("{stem}.iface")).display()
        );
        let obj_path = shader_out_dir.join(format!("{stem}_spv.o"));
        println!("cargo:rerun-if-changed={}", obj_path.display());
        obj_paths.push(obj_path);
    }

    if !obj_paths.is_empty() {
        let _ = fs::remove_file(&lib_path);
        let status = Command::new("ar")
            .arg("rcs")
            .arg(&lib_path)
            .args(&obj_paths)
            .status()
            .expect("run ar to archive shader objects");
        assert!(status.success(), "ar failed to archive shader objects");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=glbviewer_shaders_spv");
    }
}
