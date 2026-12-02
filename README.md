# glbviewer

A minimal desktop viewer for glTF 2.0 models (`.glb` and `.gltf`), built with
[Bevy](https://bevyengine.org/) 0.20.

The model is centred and framed automatically, lit by a single shadow-casting
"sun", and can be rotated and zoomed with the mouse.

**Note:** This was hacked together for my own personal use and I've only tested it on my local Linux machine. That being said, if you have feature requests or hit issues open an issue :-)

## Usage

```sh
glbviewer path/to/model.glb
glbviewer path/to/model.gltf
glbviewer --view iso path/to/model.glb
glbviewer --light -45,60 path/to/model.glb
glbviewer --view-control orbital path/to/model.glb
glbviewer --mode uv-grid path/to/model.glb
glbviewer --mode normals path/to/model.glb
glbviewer --mode world-y path/to/model.glb
glbviewer --mode albedo path/to/model.glb
glbviewer --ortho path/to/model.glb
glbviewer --ortho --scale 1/6 path/to/model.glb
glbviewer --output render.png path/to/model.glb
glbviewer --output render.png --size 1600x900 --view 45,35 path/to/model.gltf
glbviewer --output cube.png examples/cube.gltf
```

The app takes exactly one model path. `--output <file.png>` saves one render
without opening a window; `--size <SIZE|WIDTHxHEIGHT>` sets its dimensions
(a single value produces a square output, and simple math expressions like
`2^10` or `1920/2x1080/2` are accepted) and defaults to `1920x1080`. `--view <VIEW>` sets the initial camera/view
orientation (for either the interactive window or `--output`): a preset
(`front`, `back`, `left`, `right`, `top`, `bottom`, `iso`/`isometric`) or
`<yaw>,<pitch>` in degrees (default `front`, i.e. `0,0`). `--light <YAW,PITCH>`
sets the directional sun angle in degrees in scene space (using the same
`<yaw>,<pitch>` conventions pointing toward the light source, so it rotates with
the model rather than staying fixed to the view). `--view-control <MODE>`
sets how mouse-dragging rotates the model (`turntable`, the default, or
`orbital`). `--mode <MODE>` sets the rendering mode: `lit` (default PBR),
`uv-grid` (replaces model textures with a generated UV grid), `normals`
(world-space surface normals mapped from `[-1, 1]` to `[0, 1]`; with `--output`,
saved as a 16-bit PNG), `world-y` (raw world-space Y height clamped to `[0, 1]`;
with `--output`, saved as a single-channel 16-bit grayscale PNG), or `albedo`
(flat unlit base color without lighting or tone mapping).
`--ortho` uses an orthographic projection instead of the default perspective
camera. `--scale <SCALE>` sets an explicit view scale (accepting simple math
expressions like `1/6`) and disables automatic model-size fitting.
Saved renders have a
transparent background. Existing output files are not overwritten. Options can
appear before or after the model path. A `.gltf` file can reference external
`.bin` buffers and textures; these are resolved relative to the model's own
directory.

`examples/cube.gltf` is a self-contained example model. The headless render
integration test requires a working graphics adapter and can be run with
`cargo test --test headless_render -- --ignored`.

### Initial view (`--view`)

`--view <VIEW>` initializes the model's orientation in both interactive mode
and `--output` renders. `<VIEW>` accepts a case-insensitive preset name or a
`<yaw>,<pitch>` pair in degrees:

| Preset              | Angles (`yaw,pitch`) | View                                  |
| ------------------- | -------------------- | ------------------------------------- |
| `front` (default)   | `0,0`                | Front (`+Z`)                          |
| `back`              | `180,0`              | Back (`-Z`)                           |
| `left`              | `-90,0`              | Left side (`-X`)                      |
| `right`             | `90,0`               | Right side (`+X`)                     |
| `top`               | `0,90`               | Top-down (`+Y`)                       |
| `bottom`            | `0,-90`              | Bottom-up (`-Y`)                      |
| `iso` / `isometric` | `45,35.26439`        | Isometric front-right-above           |

For custom `<yaw>,<pitch>` angles in degrees:
- `yaw` orbits horizontally around the vertical axis (`0` = front/`+Z`, `90` = right/`+X`, `-90` = left/`-X`, `180` = back/`-Z`).
- `pitch` tilts vertically (`0` = level, positive = looking down from above, negative = looking up from below).

```sh
glbviewer --output iso.png --view iso path/to/model.glb
glbviewer --output top.png --view top path/to/model.glb
glbviewer --view -30,45 path/to/model.glb
```

### Controls

| Input                              | Action                                  |
| ---------------------------------- | --------------------------------------- |
| Left-drag left/right               | Spin the model around the vertical axis |
| Left-drag up/down                  | Tilt the model towards/away from you    |
| Scroll wheel / two-finger scroll   | Zoom in and out                         |
| Backspace                          | Reset the zoom                          |
| T                                  | Toggle turntable / orbital view control |
| U                                  | Toggle UV test/debug grid mode          |
| N                                  | Toggle world-space surface normals mode |
| Y                                  | Toggle world-space Y height mode        |
| A                                  | Toggle unlit albedo (base color) mode   |

Only the first scene in the file (`Scene0`) is shown.

### Textures

Textures can be PNG, JPEG, WebP (`EXT_texture_webp`) or KTX2, including
Basis Universal (`KHR_texture_basisu`). Basis textures must use UASTC: ETC1S
ones can't be decoded, so if a texture has no PNG/JPEG fallback it is left off
the model, with a warning in the log.

## Building

You need a recent stable Rust toolchain (edition 2024, Rust 1.85+), installed
via [rustup](https://rustup.rs/).

On Linux, Bevy also needs a few system libraries (and `g++`, which also builds
the Basis Universal decoder). On Debian/Ubuntu:

```sh
sudo apt install g++ pkg-config libx11-dev libasound2-dev libudev-dev \
    libxkbcommon-x11-0 libwayland-dev libxkbcommon-dev
```

See Bevy's [Linux dependencies guide](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md)
for other distributions.

Then:

```sh
# Run directly from the source tree
cargo run --release -- path/to/model.glb

# Or build the binary at target/release/glbviewer
cargo build --release
```

Use `--release`: debug builds of Bevy are noticeably slow to render. Release
builds use thin LTO and a single codegen unit, so a clean release build takes
several minutes.

## Installing

```sh
cargo install --path .
```

This builds in release mode and copies the binary to `~/.cargo/bin`, which
rustup adds to your `PATH`. Afterwards you can run `glbviewer` from any
directory. Re-run the same command to install an updated version, and use
`cargo uninstall glbviewer` to remove it.
