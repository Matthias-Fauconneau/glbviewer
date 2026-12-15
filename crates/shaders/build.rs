use std::{env, fs, path::Path, process::Command};
use vulkano_spirv_fingerprint::iface_fingerprint;

fn write_if_changed(path: &str, bytes: &[u8]) {
    if fs::read(path).map(|old| old == bytes).unwrap_or(false) {
        return;
    }
    fs::write(path, bytes).unwrap();
}

fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let shader_dir = Path::new("../../shaders");
    println!("cargo:rerun-if-changed=../../shaders");
    println!("cargo:rerun-if-changed=build.rs");

    let Ok(entries) = fs::read_dir(shader_dir) else {
        return;
    };

    for entry in entries {
        let wgsl_path = entry.unwrap().path();
        if wgsl_path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
            continue;
        }
        let stem = wgsl_path.file_stem().unwrap().to_str().unwrap();

        let spv_out_path = format!("{out_dir}/{stem}.spv");
        let newest_input = [
            wgsl_path.as_path(),
            Path::new("build.rs"),
            Path::new("../../Cargo.lock"),
        ]
        .iter()
        .filter_map(|p| fs::metadata(p).ok().and_then(|m| m.modified().ok()))
        .max();
        let spv_fresh = match (newest_input, fs::metadata(&spv_out_path)) {
            (Some(newest), Ok(meta)) => meta.modified().map(|mt| mt >= newest).unwrap_or(false),
            _ => false,
        };
        if spv_fresh
            && Path::new(&format!("{out_dir}/{stem}.iface")).exists()
            && Path::new(&format!("{out_dir}/{stem}_spv.o")).exists()
        {
            continue;
        }

        let wgsl_src = fs::read_to_string(&wgsl_path).unwrap();

        let module = naga::front::wgsl::parse_str(&wgsl_src)
            .unwrap_or_else(|e| panic!("WGSL parse error in {stem}.wgsl:\n{}", e.emit_to_string(&wgsl_src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();

        let mut spv_options = naga::back::spv::Options::default();
        spv_options
            .flags
            .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
        spv_options.flags |= naga::back::spv::WriterFlags::DEBUG;
        let spv_words = naga::back::spv::write_vec(&module, &info, &spv_options, None).unwrap();
        let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let spv_unchanged = fs::read(&spv_out_path)
            .map(|old| old == spv_bytes)
            .unwrap_or(false);
        if !spv_unchanged {
            fs::write(&spv_out_path, &spv_bytes).unwrap();
        }

        let fingerprint = format!("{:016x}\n", iface_fingerprint(&spv_words));
        write_if_changed(&format!("{out_dir}/{stem}.iface"), fingerprint.as_bytes());

        let spv_basename = format!("{stem}.spv");
        let obj_basename = format!("{stem}_spv.o");
        if !spv_unchanged || !Path::new(&format!("{out_dir}/{obj_basename}")).exists() {
            let status = Command::new("ld")
                .current_dir(&out_dir)
                .args(["-m", "elf_x86_64", "-r", "-b", "binary", "-o", &obj_basename, &spv_basename])
                .status()
                .expect("Failed to run ld to embed SPIR-V");
            assert!(status.success());
        }
    }
}
