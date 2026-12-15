# Workspace Rules

- **Clean working tree before edits**: Before making any file edits, check `git status` and only proceed with edits if the working tree is clean with nothing to commit. If there are uncommitted changes or untracked files, stop and ask the user how to proceed before editing.
- **Never compile debug Bevy**: Always pass `--release` to `cargo test`, `cargo check`, and `cargo build` in `glbviewer` (e.g., `cargo test --release`, `cargo build --release`) to avoid slow debug Bevy builds.
