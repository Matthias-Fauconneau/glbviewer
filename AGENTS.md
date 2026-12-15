# Workspace Rules

- **Check working tree before edits**: Run `git status` before editing to be aware of any uncommitted changes or untracked files, and avoid clobbering unrelated local work.
- **Never compile debug Bevy**: Always pass `--release` to `cargo test`, `cargo check`, and `cargo build` in `glbviewer` (e.g., `cargo test --release`, `cargo build --release`) to avoid slow debug Bevy builds.
