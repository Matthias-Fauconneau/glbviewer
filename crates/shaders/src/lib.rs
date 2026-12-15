//! Shader compilation outputs for `glbviewer`: this crate's `build.rs`
//! compiles `../../shaders/*.wgsl` with naga into `$OUT_DIR` (`.spv`,
//! `.iface` interface fingerprints, and ld-embedded `.o` objects exposing
//! `_binary_<stem>_spv_start/_end`).

pub const OUT_DIR: &str = env!("OUT_DIR");
