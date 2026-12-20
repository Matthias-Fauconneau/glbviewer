//! Command-line argument handling.

use glam::{EulerRot, Quat, Vec3};
use clap::{CommandFactory, Parser, ValueEnum, error::ErrorKind};
use std::{collections::HashSet, ffi::OsString, fmt, io, path::{Path, PathBuf}};
use crate::lighting::LightingSettings;

/// Lighting rig presets controlling default key intensity, ambient fill, and sun angle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum LightPreset {
    #[default]
    Studio,
    Outdoor,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Msaa {
    Off = 1,
    Sample2 = 2,
    #[default]
    Sample4 = 4,
    Sample8 = 8,
}

/// The model to view, split into the parts Bevy's asset system needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPath {
    /// Absolute directory containing the model; used as the asset root so a
    /// `.gltf` file can resolve its relative buffer and texture URIs.
    pub dir: String,
    /// File name of the model within `dir`.
    pub file: String,
}

/// Pixel dimensions for a saved render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderSize {
    pub width: u32,
    pub height: u32,
}

impl Default for RenderSize {
    fn default() -> Self {
        Self {
            width: 512,
            height: 384,
        }
    }
}

/// Initial camera/view orientation, expressed as yaw, pitch, and optional roll angles in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ViewAngle {
    /// Horizontal orbit angle in degrees (`0` = front/+Z, `90` = right/+X, `-90` = left/-X, `180` = back/-Z).
    pub yaw_deg: f32,
    /// Vertical elevation angle in degrees (`0` = level, `90` = top/+Y, `-90` = bottom/-Y).
    pub pitch_deg: f32,
    /// Camera roll angle around the viewing axis in degrees (`0` = level horizon).
    pub roll_deg: f32,
}

impl ViewAngle {
    /// Preset isometric view (45° yaw, ~35.26° pitch).
    pub const ISOMETRIC: Self = Self {
        yaw_deg: 45.0,
        pitch_deg: 35.264_39,
        roll_deg: 0.0,
    };

    /// Rotation applied to the orbiting camera around the origin so it views
    /// the model from this direction.
    pub fn camera_rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw_deg.to_radians())
            * Quat::from_rotation_x(-self.pitch_deg.to_radians())
            * Quat::from_rotation_z(self.roll_deg.to_radians())
    }
}

/// Directional light orientation in scene space, expressed as yaw and pitch
/// angles in degrees pointing toward the light source (matching [`ViewAngle`]
/// conventions).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightAngle {
    /// Horizontal angle in degrees (`0` = front/+Z, `90` = right/+X, `-90` = left/-X, `180` = back/-Z).
    pub yaw_deg: f32,
    /// Vertical elevation angle in degrees (`0` = level, `90` = top/+Y, `-90` = bottom/-Y).
    pub pitch_deg: f32,
}

impl LightAngle {
    /// Rotation for a directional light shining from this angle toward the origin.
    pub fn rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw_deg.to_radians())
            * Quat::from_rotation_x(-self.pitch_deg.to_radians())
    }
}

/// How mouse-dragging rotates the model.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewControl {
    /// Keeps the model's vertical axis upright (yaw around vertical axis, then pitch).
    #[default]
    Turntable,
    /// Free rotation around the camera's world axes.
    Orbital,
}

/// Shading/visualization mode for rendering the model.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderMode {
    /// Standard lit PBR rendering.
    #[default]
    Lit,
    /// Unlit flat albedo (base color).
    Albedo,
    /// World-space surface normals `(n.x, n.z, n.y)` mapped from `[-1, 1]` to `[0, 1]`.
    Normals,
    /// Raw world-space Y height clamped to `[0, 1]`.
    WorldY,
    /// Procedural UV test/debug grid texture.
    UvGrid,
    /// Directional sun shadow-map visibility (1.0 in light, 0.0 in shadow).
    Shadow,
    /// Neutral matte gray clay shading to highlight 3D sculpting volume.
    Clay,
    /// View-space proximity depth (1.0 near, 0.0 far; 16-bit grayscale PNG).
    Depth,
    /// Camera/view-space surface normals (R=+X right, G=+Y down, B=+Z toward camera).
    ViewNormals,
    /// Triangle winding check: front-facing triangles in shaded green, back-facing in magenta.
    Winding,
}

impl RenderMode {
    /// Toggles `target` on, or returns to [`RenderMode::Lit`] if already active.
    pub fn toggle(&mut self, target: Self) {
        *self = if *self == target { Self::Lit } else { target };
    }

    /// Returns the CLI kebab-case name for this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lit => "lit",
            Self::Albedo => "albedo",
            Self::Normals => "normals",
            Self::WorldY => "world-y",
            Self::UvGrid => "uv-grid",
            Self::Shadow => "shadow",
            Self::Clay => "clay",
            Self::Depth => "depth",
            Self::ViewNormals => "view-normals",
            Self::Winding => "winding",
        }
    }

    /// Returns whether this mode's output depends on directional `--light`.
    pub fn uses_light(self) -> bool {
        matches!(self, Self::Lit | Self::Shadow | Self::Clay)
    }
}

/// A single `(view, light, mode)` offscreen render pass and its resolved output path.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderPass {
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub mode: RenderMode,
    pub output: PathBuf,
}

/// Parsed `--view` value with both its camera angles and canonical label.
#[derive(Debug, Clone, PartialEq)]
struct ViewSpec {
    name: String,
    angle: ViewAngle,
}

/// Resolved `--light` value with both its optional angle and canonical label.
#[derive(Debug, Clone, PartialEq)]
struct LightSpec {
    name: String,
    angle: Option<LightAngle>,
}

/// Mipmap downsampling filter for `.ktx2` output.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ktx2MipmapFilter {
    Nearest,
    #[default]
    Triangle,
    CatmullRom,
    Gaussian,
    Lanczos3,
}

/// Texture compression options for `.ktx2` output via `ctt`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Ktx2Options {
    /// Target format (e.g. `intel_bc7`, `bc5`, `bc4`); `None` uses per-mode defaults.
    pub format: Option<String>,
    /// Enable Zstandard supercompression for KTX2 output.
    pub zstd: bool,
    /// Generate mipmaps for KTX2 output.
    pub mipmap: bool,
    /// If non-empty, generate mipmaps only for these render modes.
    pub mipmap_modes: Vec<RenderMode>,
    /// Number of mip levels (including base); implies `--mipmap`.
    pub mipmap_count: Option<usize>,
    /// Downsampling filter for mipmap generation.
    pub mipmap_filter: Ktx2MipmapFilter,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointPose {
    pub joint: String,
    pub rotation: Quat,
}

/// Parsed command-line options, independent of the argument parsing library.
#[derive(Debug, Clone, PartialEq)]
pub struct CliOptions {
    pub model: ModelPath,
    pub output: Option<PathBuf>,
    pub overwrite: bool,
    pub size: RenderSize,
    pub resolution: Option<u32>,
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub lighting: LightingSettings,
    pub view_control: ViewControl,
    pub mode: RenderMode,
    pub wireframe: bool,
    pub sheet: bool,
    pub ortho: bool,
    pub fov: Option<f32>,
    pub scale: Option<f32>,
    pub target: Option<Vec3>,
    pub zoom: Option<f32>,
    pub msaa: Option<Msaa>,
    pub parts: Vec<String>,
    pub frame_parts: Vec<String>,
    pub hide_parts: Vec<String>,
    pub only_parts: Vec<String>,
    pub helpers: bool,
    pub list_parts: bool,
    pub list_joints: bool,
    pub poses: Vec<JointPose>,
    pub ktx2: Ktx2Options,
    pub passes: Vec<RenderPass>,
}

#[derive(Debug)]
pub enum CliError {
    /// Clap parsing, help, or version output.
    Clap(clap::Error),
    /// The path could not be resolved (missing file, permissions, ...).
    Unreadable(PathBuf, io::Error),
    /// The path resolved to something without a file name, such as `/`.
    NotAFile(PathBuf),
    /// Bevy's asset root is a `String`, so the path must be valid UTF-8.
    NotUtf8(PathBuf),
}

impl CliError {
    /// Process exit code for this error (`0` for `--help`/`--version`, `2` for
    /// usage errors, `1` for I/O or path errors).
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::Clap(err) => err.exit_code() as u8,
            _ => 1,
        }
    }

    /// Returns `true` if this is a Clap usage/help/version error.
    #[cfg(test)]
    fn is_usage(&self) -> bool {
        matches!(self, CliError::Clap(err) if err.exit_code() != 0)
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Clap(err) => fmt::Display::fmt(err, f),
            CliError::Unreadable(path, err) => {
                write!(f, "error: cannot open {}: {err}", path.display())
            }
            CliError::NotAFile(path) => write!(f, "error: {} is not a file", path.display()),
            CliError::NotUtf8(path) => {
                write!(f, "error: path is not valid UTF-8: {}", path.display())
            }
        }
    }
}

impl std::error::Error for CliError {}

#[derive(Parser, Debug)]
#[command(
    name = "glbviewer",
    version,
    about = "A minimal desktop viewer for glTF 2.0 (.glb/.gltf) models",
    after_long_help = "Saved renders have a transparent background whose hidden RGB values are set to a colour chosen per render to contrast with the model, are fitted tightly to the model and trimmed of empty borders, and never overwrite existing files.\n\
        With --output, --view, --light, and --mode may be repeated to render the Cartesian\n\
        product of all (view, light, mode) passes. Placeholders {view}, {light}, and {mode} in\n\
        --output are expanded per pass; if omitted with multiple passes,\n\
        -{view}-{mode} (or -{view}-{light}-{mode} when --light is repeated) is appended\n\
        before .png. With --output, --mode normals saves a 16-bit PNG, --mode world-y\n\
        saves a single-channel 16-bit grayscale PNG, and --mode shadow outputs\n\
        directional sun shadow-map visibility without diffuse shading."
)]
struct CliArgs {
    /// Path to the .glb or .gltf model file.
    #[arg(value_name = "MODEL")]
    model: PathBuf,

    /// Save a single render to a .png or .ktx2 file without opening a window.
    #[arg(short = 'o', long, value_name = "FILE.PNG|FILE.KTX2", value_parser = parse_output_path)]
    output: Option<PathBuf>,

    /// Overwrite existing output files instead of failing.
    #[arg(short = 'f', long, requires = "output")]
    overwrite: bool,

    /// Output image dimensions as <SIZE> (square) or <WIDTHxHEIGHT>; the model is fitted tightly to this size and empty borders are trimmed, so saved images may be smaller; supports math expressions [default: 512x384].
    #[arg(long, value_name = "SIZE|WIDTHxHEIGHT", requires = "output", value_parser = parse_size)]
    size: Option<RenderSize>,

    /// Base pixel resolution for --ortho renders; fits the view-space bounding box without lowering resolution and writes sidecar .json metadata.
    #[arg(
        long,
        value_name = "SIZE",
        requires = "output",
        requires = "ortho",
        conflicts_with = "size",
        value_parser = parse_resolution
    )]
    resolution: Option<u32>,

    /// Initial camera/view orientation (repeatable with --output): preset (front, back, left, right, top, bottom, iso/isometric) or <YAW,PITCH[,ROLL]> in degrees [default: front].
    #[arg(long = "view", allow_hyphen_values = true, value_parser = parse_view_spec)]
    view: Vec<ViewSpec>,

    /// Directional sun angle (repeatable with --output) as <YAW,PITCH> in degrees in scene space [default: angled overhead from (2, 4, 3)].
    #[arg(long = "light", value_name = "YAW,PITCH", allow_hyphen_values = true, value_parser = parse_light)]
    light: Vec<LightAngle>,

    /// Lighting rig preset controlling default key intensity, ambient fill, and light angle.
    #[arg(long = "light-preset", value_enum, ignore_case = true, default_value_t = LightPreset::Studio)]
    light_preset: LightPreset,

    /// Pre-tonemap exposure multiplier (positive finite number; overrides --light-preset).
    #[arg(long = "exposure", value_name = "VALUE", value_parser = parse_positive_float)]
    exposure: Option<f32>,

    /// Directional key-light radiance intensity (non-negative finite number; overrides --light-preset).
    #[arg(long = "key-intensity", value_name = "VALUE", value_parser = parse_non_negative_float)]
    key_intensity: Option<f32>,

    /// Constant ambient fill intensity (non-negative finite number; overrides --light-preset).
    #[arg(long = "ambient-intensity", value_name = "VALUE", value_parser = parse_non_negative_float)]
    ambient_intensity: Option<f32>,

    /// How mouse-dragging rotates the model.
    #[arg(long, value_enum, ignore_case = true, default_value_t = ViewControl::Turntable)]
    view_control: ViewControl,

    /// Rendering/visualization mode (repeatable with --output) [default: lit].
    #[arg(long = "mode", value_enum, ignore_case = true)]
    mode: Vec<RenderMode>,

    /// Render the model as a wireframe (press W in interactive mode to toggle).
    #[arg(long)]
    wireframe: bool,

    /// Composite multiple --output passes into a single contact-sheet PNG instead of separate files.
    #[arg(long, requires = "output")]
    sheet: bool,

    /// Use an orthographic projection instead of perspective.
    #[arg(long)]
    ortho: bool,

    /// Vertical field of view in degrees for perspective projection (0 < deg < 180; supports math expressions).
    #[arg(long, value_name = "DEGREES", conflicts_with = "ortho", value_parser = parse_fov)]
    fov: Option<f32>,

    /// Explicit view scale (accepts math expressions like 1/6); disables auto-fit.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_scale)]
    scale: Option<f32>,

    /// World-space focus point as X,Y,Z (supports math expressions); defaults to the model center.
    #[arg(long, value_name = "X,Y,Z", allow_hyphen_values = true, value_parser = parse_target)]
    target: Option<Vec3>,

    /// Frame and highlight named submesh(es)/part(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "part", value_name = "NAME", value_delimiter = ',')]
    part: Vec<String>,

    /// Frame named submesh(es)/part(s) without highlighting them (repeatable or comma-separated).
    #[arg(long = "frame-part", value_name = "NAME", value_delimiter = ',')]
    frame_part: Vec<String>,

    /// Hide named submesh(es)/part(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "hide-part", value_name = "NAME", value_delimiter = ',')]
    hide_part: Vec<String>,

    /// Show only named submesh(es)/part(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "only-part", value_name = "NAME", value_delimiter = ',')]
    only_part: Vec<String>,

    /// Draw bounding-box and coordinate-axis visualisation helpers (press H in interactive mode to toggle).
    #[arg(long)]
    helpers: bool,

    /// Print embedded `extras.ulam` metadata and part names, then exit.
    #[arg(long)]
    list_parts: bool,

    /// Print skeleton joint names and hierarchy, then exit.
    #[arg(long)]
    list_joints: bool,

    /// Rotate a named skeleton joint in degrees as JOINT=YAW,PITCH[,ROLL] (repeatable).
    #[arg(long = "pose", value_name = "JOINT=YAW,PITCH[,ROLL]", allow_hyphen_values = true, value_parser = parse_joint_pose)]
    pose: Vec<JointPose>,

    /// Initial zoom magnification factor (accepts math expressions like 2.5); > 1 zooms in.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_zoom)]
    zoom: Option<f32>,

    /// MSAA sample count (1, 2, 4, or 8); defaults to 1 for albedo, normals, and world-y, 4 otherwise.
    #[arg(long, value_name = "SAMPLES", value_parser = parse_msaa)]
    msaa: Option<Msaa>,

    /// Target compressed format for .ktx2 output (e.g. intel_bc7, bc5, bc4) [default: intel_bc7 for lit/albedo/uv-grid, bc5 for normals, bc4 for world-y/shadow].
    #[arg(long, value_name = "FORMAT", requires = "output", value_parser = parse_ktx2_format)]
    ktx2_format: Option<String>,

    /// Enable Zstandard supercompression for .ktx2 output.
    #[arg(long, requires = "output")]
    zstd: bool,

    /// Generate mipmaps for .ktx2 output.
    #[arg(long, requires = "output")]
    mipmap: bool,

    /// Restrict .ktx2 mipmap generation to specific --mode values (repeatable); implies --mipmap [default: all modes].
    #[arg(long = "mipmap-mode", value_enum, ignore_case = true, requires = "output")]
    mipmap_mode: Vec<RenderMode>,

    /// Number of mip levels (including base) for .ktx2 output; implies --mipmap [default: full mip chain down to 1x1].
    #[arg(long, value_name = "COUNT", requires = "output", value_parser = parse_mipmap_count)]
    mipmap_count: Option<usize>,

    /// Downsampling filter for .ktx2 mipmaps.
    #[arg(long, value_enum, ignore_case = true, requires = "output", default_value_t = Ktx2MipmapFilter::Triangle)]
    mipmap_filter: Ktx2MipmapFilter,
}

/// Parses arguments (excluding the program name) and validates the model path.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<CliOptions, CliError> {
    let parsed = CliArgs::try_parse_from(std::iter::once(OsString::from("glbviewer")).chain(args))
        .map_err(CliError::Clap)?;

    let views = if parsed.view.is_empty() {
        vec![ViewSpec {
            name: "front".to_string(),
            angle: ViewAngle::default(),
        }]
    } else {
        parsed.view
    };
    let lights = if parsed.light.is_empty() {
        vec![LightSpec {
            name: "default".to_string(),
            angle: None,
        }]
    } else {
        parsed
            .light
            .into_iter()
            .map(|angle| LightSpec {
                name: format!("{},{}", angle.yaw_deg, angle.pitch_deg),
                angle: Some(angle),
            })
            .collect()
    };
    let modes = if parsed.mode.is_empty() {
        vec![RenderMode::Lit]
    } else {
        parsed.mode
    };

    if parsed.output.is_none() && (views.len() > 1 || lights.len() > 1 || modes.len() > 1) {
        return Err(CliError::Clap(CliArgs::command().error(
            ErrorKind::ArgumentConflict,
            "multiple --view, --light, or --mode values require --output",
        )));
    }

    let passes = match parsed.output.as_deref() {
        Some(template) => resolve_passes(template, &views, &lights, &modes)?,
        None => Vec::new(),
    };

    let lighting = LightingSettings::from_preset(parsed.light_preset).with_overrides(
        parsed.key_intensity,
        parsed.ambient_intensity,
        parsed.exposure,
    );

    let model = resolve_model(parsed.model)?;
    Ok(CliOptions {
        model,
        output: parsed.output,
        overwrite: parsed.overwrite,
        size: parsed.size.unwrap_or_default(),
        resolution: parsed.resolution,
        view: views[0].angle,
        light: lights[0].angle,
        lighting,
        view_control: parsed.view_control,
        mode: modes[0],
        wireframe: parsed.wireframe,
        sheet: parsed.sheet,
        ortho: parsed.ortho,
        fov: parsed.fov,
        scale: parsed.scale,
        target: parsed.target,
        zoom: parsed.zoom,
        msaa: parsed.msaa,
        parts: parsed.part,
        frame_parts: parsed.frame_part,
        hide_parts: parsed.hide_part,
        only_parts: parsed.only_part,
        helpers: parsed.helpers,
        list_parts: parsed.list_parts,
        list_joints: parsed.list_joints,
        poses: parsed.pose,
        ktx2: Ktx2Options {
            format: parsed.ktx2_format,
            zstd: parsed.zstd,
            mipmap: parsed.mipmap || parsed.mipmap_count.is_some() || !parsed.mipmap_mode.is_empty(),
            mipmap_modes: parsed.mipmap_mode,
            mipmap_count: parsed.mipmap_count,
            mipmap_filter: parsed.mipmap_filter,
        },
        passes,
    })
}

fn resolve_passes(
    template: &Path,
    views: &[ViewSpec],
    lights: &[LightSpec],
    modes: &[RenderMode],
) -> Result<Vec<RenderPass>, CliError> {
    let total: usize = views.len()
        * modes
            .iter()
            .map(|m| if m.uses_light() { lights.len() } else { 1 })
            .sum::<usize>();
    let multi_pass = total > 1;
    let mut passes = Vec::with_capacity(total);
    let mut seen_paths = HashSet::new();

    for view in views {
        for &mode in modes {
            let mode_lights = if mode.uses_light() {
                lights
            } else {
                &lights[..1]
            };
            let include_light_in_suffix = mode.uses_light() && lights.len() > 1;
            for light in mode_lights {
                let output = resolve_output_path(
                    template,
                    &view.name,
                    &light.name,
                    mode.as_str(),
                    multi_pass,
                    include_light_in_suffix,
                );
                if !seen_paths.insert(output.clone()) {
                    return Err(CliError::Clap(CliArgs::command().error(
                        ErrorKind::ValueValidation,
                        format!(
                            "multiple passes resolve to the same output path: {}; include {{view}}, {{light}}, and {{mode}} in --output",
                            output.display()
                        ),
                    )));
                }
                passes.push(RenderPass {
                    view: view.angle,
                    light: light.angle,
                    mode,
                    output,
                });
            }
        }
    }

    Ok(passes)
}

fn resolve_output_path(
    template: &Path,
    view_name: &str,
    light_name: &str,
    mode_name: &str,
    multi_pass: bool,
    include_light_in_suffix: bool,
) -> PathBuf {
    let raw = template.to_string_lossy();
    if raw.contains("{view}") || raw.contains("{light}") || raw.contains("{mode}") {
        return PathBuf::from(
            raw.replace("{view}", view_name)
                .replace("{light}", light_name)
                .replace("{mode}", mode_name),
        );
    }

    if !multi_pass {
        return template.to_path_buf();
    }

    let ext = template
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("png");
    let stem = template
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("render");
    let file_name = if include_light_in_suffix {
        format!("{stem}-{view_name}-{light_name}-{mode_name}.{ext}")
    } else {
        format!("{stem}-{view_name}-{mode_name}.{ext}")
    };
    match template.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

fn parse_output_path(value: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    if path.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
        ext.eq_ignore_ascii_case("png") || ext.eq_ignore_ascii_case("ktx2")
    }) {
        Ok(path)
    } else {
        Err(format!("output path must end with .png or .ktx2: {value}"))
    }
}

fn parse_ktx2_format(value: &str) -> Result<String, String> {
    ctt::parse_format(value)
        .map(|_| value.to_string())
        .map_err(|err| format!("invalid --ktx2-format '{value}': {err}"))
}

fn parse_mipmap_count(value: &str) -> Result<usize, String> {
    let count: usize = value
        .parse()
        .map_err(|_| format!("invalid --mipmap-count '{value}'"))?;
    if count == 0 {
        return Err("--mipmap-count must be at least 1".to_string());
    }
    Ok(count)
}

fn parse_view_spec(value: &str) -> Result<ViewSpec, String> {
    let lower = value.trim().to_ascii_lowercase();
    let parsed = match lower.as_str() {
        "front" => Some((
            "front".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        )),
        "back" => Some((
            "back".to_string(),
            ViewAngle {
                yaw_deg: 180.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        )),
        "left" => Some((
            "left".to_string(),
            ViewAngle {
                yaw_deg: -90.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        )),
        "right" => Some((
            "right".to_string(),
            ViewAngle {
                yaw_deg: 90.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        )),
        "top" => Some((
            "top".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: 90.0,
                roll_deg: 0.0,
            },
        )),
        "bottom" => Some((
            "bottom".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: -90.0,
                roll_deg: 0.0,
            },
        )),
        "iso" | "isometric" => Some((lower, ViewAngle::ISOMETRIC)),
        _ => parse_yaw_pitch_roll(value).map(|(yaw_deg, pitch_deg, roll_deg)| {
            let name = if roll_deg == 0.0 {
                format!("{yaw_deg},{pitch_deg}")
            } else {
                format!("{yaw_deg},{pitch_deg},{roll_deg}")
            };
            (
                name,
                ViewAngle {
                    yaw_deg,
                    pitch_deg,
                    roll_deg,
                },
            )
        }),
    };
    parsed
        .map(|(name, angle)| ViewSpec { name, angle })
        .ok_or_else(|| format!("invalid view '{value}'"))
}

#[cfg(test)]
fn parse_view(value: &str) -> Result<ViewAngle, String> {
    parse_view_spec(value).map(|spec| spec.angle)
}

fn parse_light(value: &str) -> Result<LightAngle, String> {
    parse_yaw_pitch(value)
        .map(|(yaw_deg, pitch_deg)| LightAngle { yaw_deg, pitch_deg })
        .ok_or_else(|| format!("invalid light angle '{value}', expected <YAW,PITCH>"))
}

fn parse_positive_float(value: &str) -> Result<f32, String> {
    let parsed: f32 = value
        .parse()
        .map_err(|_| format!("invalid positive number '{value}'"))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!("expected a positive finite number, got '{value}'"));
    }
    Ok(parsed)
}

fn parse_non_negative_float(value: &str) -> Result<f32, String> {
    let parsed: f32 = value
        .parse()
        .map_err(|_| format!("invalid non-negative number '{value}'"))?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(format!("expected a non-negative finite number, got '{value}'"));
    }
    Ok(parsed)
}

fn parse_yaw_pitch_roll(value: &str) -> Option<(f32, f32, f32)> {
    let mut parts = value.split(',');
    let yaw_deg: f32 = parts.next()?.trim().parse().ok()?;
    let pitch_deg: f32 = parts.next()?.trim().parse().ok()?;
    let roll_deg: f32 = match parts.next() {
        Some(roll) => roll.trim().parse().ok()?,
        None => 0.0,
    };
    if parts.next().is_some() {
        return None;
    }
    (yaw_deg.is_finite() && pitch_deg.is_finite() && roll_deg.is_finite())
        .then_some((yaw_deg, pitch_deg, roll_deg))
}

fn parse_yaw_pitch(value: &str) -> Option<(f32, f32)> {
    let (yaw, pitch) = value.split_once(',')?;
    let yaw_deg: f32 = yaw.trim().parse().ok()?;
    let pitch_deg: f32 = pitch.trim().parse().ok()?;
    (yaw_deg.is_finite() && pitch_deg.is_finite()).then_some((yaw_deg, pitch_deg))
}

fn parse_size(value: &str) -> Result<RenderSize, String> {
    let parsed = if let Some((width, height)) = value.split_once('x') {
        parse_size_dimension(width).zip(parse_size_dimension(height)).map(|(width, height)| {
            RenderSize { width, height }
        })
    } else {
        parse_size_dimension(value).map(|side| RenderSize {
            width: side,
            height: side,
        })
    };
    parsed.ok_or_else(|| format!("invalid size '{value}'"))
}

fn parse_size_dimension(value: &str) -> Option<u32> {
    let parsed = fasteval::ez_eval(value, &mut fasteval::EmptyNamespace).ok()?;
    (parsed.is_finite()
        && parsed >= 1.0
        && parsed <= u32::MAX as f64
        && parsed.fract() == 0.0)
        .then_some(parsed as u32)
}

fn parse_resolution(value: &str) -> Result<u32, String> {
    parse_size_dimension(value).ok_or_else(|| format!("invalid resolution '{value}'"))
}

fn parse_scale(value: &str) -> Result<f32, String> {
    parse_positive_f32(value, "scale")
}

fn parse_zoom(value: &str) -> Result<f32, String> {
    parse_positive_f32(value, "zoom")
}

fn parse_fov(value: &str) -> Result<f32, String> {
    let deg = parse_positive_f32(value, "fov")?;
    (deg < 180.0)
        .then_some(deg)
        .ok_or_else(|| format!("fov must be less than 180 degrees: '{value}'"))
}

fn parse_joint_pose(value: &str) -> Result<JointPose, String> {
    let (joint, angles) = value
        .split_once('=')
        .ok_or_else(|| format!("invalid pose '{value}', expected JOINT=YAW,PITCH[,ROLL]"))?;
    let joint = joint.trim();
    if joint.is_empty() {
        return Err(format!("invalid pose '{value}': empty joint name"));
    }
    let parts: Vec<&str> = angles.split(',').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(format!(
            "invalid pose '{value}', expected JOINT=YAW,PITCH[,ROLL]"
        ));
    }
    let eval_deg = |part: &str| -> Result<f32, String> {
        let parsed = fasteval::ez_eval(part.trim(), &mut fasteval::EmptyNamespace)
            .map_err(|_| format!("invalid pose angle '{part}' in '{value}'"))? as f32;
        parsed
            .is_finite()
            .then_some(parsed.to_radians())
            .ok_or_else(|| format!("pose angle must be finite: '{part}'"))
    };
    let yaw = eval_deg(parts[0])?;
    let pitch = eval_deg(parts[1])?;
    let roll = if parts.len() == 3 { eval_deg(parts[2])? } else { 0.0 };
    Ok(JointPose {
        joint: joint.to_string(),
        rotation: Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll),
    })
}

fn parse_positive_f32(value: &str, name: &str) -> Result<f32, String> {
    let parsed = fasteval::ez_eval(value, &mut fasteval::EmptyNamespace)
        .map_err(|_| format!("invalid {name} '{value}'"))? as f32;
    (parsed.is_finite() && parsed > 0.0)
        .then_some(parsed)
        .ok_or_else(|| format!("{name} must be positive and finite: '{value}'"))
}

fn parse_target(value: &str) -> Result<Vec3, String> {
    let parts: Vec<&str> = value.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("invalid target '{value}', expected X,Y,Z"));
    }
    let eval_coord = |part: &str| -> Result<f32, String> {
        let parsed = fasteval::ez_eval(part.trim(), &mut fasteval::EmptyNamespace)
            .map_err(|_| format!("invalid target coordinate '{part}' in '{value}'"))? as f32;
        parsed
            .is_finite()
            .then_some(parsed)
            .ok_or_else(|| format!("target coordinate must be finite: '{part}'"))
    };
    Ok(Vec3::new(eval_coord(parts[0])?, eval_coord(parts[1])?, eval_coord(parts[2])?))
}

fn parse_msaa(value: &str) -> Result<Msaa, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "off" => Ok(Msaa::Off),
        "2" => Ok(Msaa::Sample2),
        "4" => Ok(Msaa::Sample4),
        "8" => Ok(Msaa::Sample8),
        _ => Err(format!(
            "invalid msaa '{value}', expected 1, 2, 4, or 8"
        )),
    }
}

fn resolve_model(path: PathBuf) -> Result<ModelPath, CliError> {
    let path = path
        .canonicalize()
        .map_err(|err| CliError::Unreadable(path, err))?;
    if !path.is_file() {
        return Err(CliError::NotAFile(path));
    }

    let (Some(dir), Some(file)) = (path.parent(), path.file_name()) else {
        return Err(CliError::NotAFile(path));
    };
    let (Some(dir), Some(file)) = (dir.to_str(), file.to_str()) else {
        return Err(CliError::NotUtf8(path));
    };

    Ok(ModelPath {
        dir: dir.to_owned(),
        file: file.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    fn valid_model() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .canonicalize()
            .unwrap()
            .join("Cargo.toml")
    }

    #[test]
    fn rejects_wrong_argument_count() {
        assert!(parse(args(&[])).unwrap_err().is_usage());
        assert!(
            parse([
                valid_model().into_os_string(),
                valid_model().into_os_string()
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn rejects_missing_file() {
        let err = parse(args(&["/definitely/not/here.glb"])).unwrap_err();
        assert!(matches!(err, CliError::Unreadable(..)));
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn rejects_directory() {
        let dir = std::env::temp_dir();
        let err = parse([dir.into_os_string()]).unwrap_err();
        assert!(matches!(err, CliError::NotAFile(_)));
    }

    #[test]
    fn parses_short_output_flag() {
        let model_path = valid_model();
        let output_path = std::env::temp_dir().join("render_short.png");
        let options = parse([
            model_path.into_os_string(),
            OsString::from("-o"),
            output_path.clone().into_os_string(),
        ])
        .unwrap();

        assert_eq!(options.output, Some(output_path));
    }

    #[test]
    fn parses_render_options_in_any_order() {
        let model_path = valid_model();
        let output_path = std::env::temp_dir().join("render.png");
        let options = parse([
            OsString::from("--output"),
            output_path.clone().into_os_string(),
            OsString::from("--size"),
            OsString::from("1600x900"),
            model_path.clone().into_os_string(),
        ])
        .unwrap();

        assert_eq!(options.output, Some(output_path));
        assert_eq!(
            options.size,
            RenderSize {
                width: 1600,
                height: 900
            }
        );
        assert_eq!(options.model.file, "Cargo.toml");
    }

    #[test]
    fn accepts_render_options_after_the_model_path() {
        let options = parse([
            valid_model().into_os_string(),
            OsString::from("--size"),
            OsString::from("640x480"),
            OsString::from("--output"),
            OsString::from("render.png"),
        ])
        .unwrap();

        assert_eq!(options.output, Some(PathBuf::from("render.png")));
        assert_eq!(
            options.size,
            RenderSize {
                width: 640,
                height: 480
            }
        );
    }

    #[test]
    fn defaults_to_512x384_and_keeps_viewer_mode() {
        let options = parse([valid_model().into_os_string()]).unwrap();
        assert_eq!(options.output, None);
        assert_eq!(
            options.size,
            RenderSize {
                width: 512,
                height: 384
            }
        );
        assert_eq!(options.resolution, None);
        assert_eq!(options.view, ViewAngle::default());
        assert_eq!(options.light, None);
        assert_eq!(options.lighting, LightingSettings::from_preset(LightPreset::Studio));
        assert_eq!(options.view_control, ViewControl::Turntable);
        assert_eq!(options.mode, RenderMode::Lit);
        assert!(!options.ortho);
        assert_eq!(options.scale, None);
    }

    #[test]
    fn parses_view_control_and_rejects_invalid_or_duplicate() {
        let model = valid_model().into_os_string();

        let orbital = parse([
            OsString::from("--view-control"),
            OsString::from("orbital"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(orbital.view_control, ViewControl::Orbital);

        let turntable = parse([
            model.clone(),
            OsString::from("--view-control"),
            OsString::from("TURNTABLE"),
        ])
        .unwrap();
        assert_eq!(turntable.view_control, ViewControl::Turntable);

        assert!(
            parse([
                OsString::from("--view-control"),
                OsString::from("trackball"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );

        assert!(
            parse([
                OsString::from("--view-control"),
                OsString::from("turntable"),
                OsString::from("--view-control"),
                OsString::from("orbital"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_render_modes_and_rejects_invalid_or_duplicate() {
        let model = valid_model().into_os_string();
        let cases = [
            ("lit", RenderMode::Lit),
            ("albedo", RenderMode::Albedo),
            ("normals", RenderMode::Normals),
            ("world-y", RenderMode::WorldY),
            ("uv-grid", RenderMode::UvGrid),
            ("UV-GRID", RenderMode::UvGrid),
            ("shadow", RenderMode::Shadow),
            ("SHADOW", RenderMode::Shadow),
        ];

        for (flag, expected) in cases {
            let before = parse([
                OsString::from("--mode"),
                OsString::from(flag),
                model.clone(),
            ])
            .unwrap();
            assert_eq!(before.mode, expected);

            let after = parse([
                model.clone(),
                OsString::from("--mode"),
                OsString::from(flag),
            ])
            .unwrap();
            assert_eq!(after.mode, expected);
        }

        assert!(
            parse([
                OsString::from("--mode"),
                OsString::from("wireframe"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );

        assert!(
            parse([
                OsString::from("--mode"),
                OsString::from("albedo"),
                OsString::from("--mode"),
                OsString::from("normals"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn help_and_version_exit_zero() {
        let help = parse(args(&["--help"])).unwrap_err();
        assert_eq!(help.exit_code(), 0);

        let version = parse(args(&["--version"])).unwrap_err();
        assert_eq!(version.exit_code(), 0);
    }

    #[test]
    fn parses_ortho_and_rejects_duplicate() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--ortho"), model.clone()]).unwrap();
        assert!(options.ortho);

        let options_after = parse([model.clone(), OsString::from("--ortho")]).unwrap();
        assert!(options_after.ortho);

        assert!(
            parse([
                OsString::from("--ortho"),
                OsString::from("--ortho"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_scale_expressions_and_rejects_invalid_or_duplicate() {
        let model = valid_model().into_os_string();

        let fraction = parse([
            OsString::from("--scale"),
            OsString::from("1/6"),
            model.clone(),
        ])
        .unwrap();
        assert!((fraction.scale.unwrap() - 1.0 / 6.0).abs() < 1e-6);

        let expr = parse([
            model.clone(),
            OsString::from("--scale"),
            OsString::from("(1 + 2) / 4"),
        ])
        .unwrap();
        assert!((expr.scale.unwrap() - 0.75).abs() < 1e-6);

        for invalid in ["0", "-1", "1/0", "0/0", "abc", ""] {
            assert!(
                parse([
                    OsString::from("--scale"),
                    OsString::from(invalid),
                    model.clone(),
                ])
                .unwrap_err()
                .is_usage()
            );
        }

        assert!(
            parse([
                OsString::from("--scale"),
                OsString::from("1"),
                OsString::from("--scale"),
                OsString::from("2"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_named_and_numeric_views_with_or_without_output() {
        let model = valid_model().into_os_string();

        let iso = parse([
            OsString::from("--view"),
            OsString::from("iso"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(iso.view, ViewAngle::ISOMETRIC);
        assert_eq!(iso.output, None);

        let top = parse([
            OsString::from("--view"),
            OsString::from("TOP"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(
            top.view,
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: 90.0,
                roll_deg: 0.0,
            }
        );

        let custom = parse([
            model.clone(),
            OsString::from("--view"),
            OsString::from("-45, 30.5"),
        ])
        .unwrap();
        assert_eq!(
            custom.view,
            ViewAngle {
                yaw_deg: -45.0,
                pitch_deg: 30.5,
                roll_deg: 0.0,
            }
        );

        let rolled = parse([
            model,
            OsString::from("--view"),
            OsString::from("25, 10, -35"),
        ])
        .unwrap();
        assert_eq!(
            rolled.view,
            ViewAngle {
                yaw_deg: 25.0,
                pitch_deg: 10.0,
                roll_deg: -35.0,
            }
        );
    }

    #[test]
    fn view_camera_rotation_places_camera_in_expected_direction() {
        let front = ViewAngle::default().camera_rotation();
        assert!(front.abs_diff_eq(Quat::IDENTITY, 1e-6));

        // Right view (yaw +90°): camera sits on +X looking toward the origin.
        let right = parse_view("right").unwrap().camera_rotation();
        assert!((right * Vec3::Z).abs_diff_eq(Vec3::X, 1e-5));

        // Top view (pitch +90°): camera sits on +Y looking down toward the origin.
        let top = parse_view("top").unwrap().camera_rotation();
        assert!((top * Vec3::Z).abs_diff_eq(Vec3::Y, 1e-5));
    }

    #[test]
    fn rejects_invalid_or_duplicate_view_options() {
        let model = valid_model().into_os_string();
        for bad in ["unknown", "45", "45,NaN", "inf,10", "1,2,3,4"] {
            assert!(
                parse([
                    OsString::from("--view"),
                    OsString::from(bad),
                    model.clone(),
                ])
                .unwrap_err()
                .is_usage(),
                "expected usage error for --view {bad}"
            );
        }

        assert!(
            parse([
                OsString::from("--view"),
                OsString::from("iso"),
                OsString::from("--view"),
                OsString::from("top"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_light_angles_and_rejects_invalid_or_duplicate() {
        let model = valid_model().into_os_string();

        let front = parse([
            OsString::from("--light"),
            OsString::from("0,0"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(
            front.light,
            Some(LightAngle {
                yaw_deg: 0.0,
                pitch_deg: 0.0
            })
        );

        let custom = parse([
            model.clone(),
            OsString::from("--light"),
            OsString::from("-45, 30.5"),
        ])
        .unwrap();
        assert_eq!(
            custom.light,
            Some(LightAngle {
                yaw_deg: -45.0,
                pitch_deg: 30.5
            })
        );

        for bad in ["", "45", "45,NaN", "inf,10", "1,2,3", "top"] {
            assert!(
                parse([
                    OsString::from("--light"),
                    OsString::from(bad),
                    model.clone(),
                ])
                .unwrap_err()
                .is_usage(),
                "expected usage error for --light {bad}"
            );
        }

        assert!(
            parse([
                OsString::from("--light"),
                OsString::from("0,0"),
                OsString::from("--light"),
                OsString::from("45,45"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn light_rotation_shines_from_expected_direction() {
        // Front (0, 0): shines from +Z toward -Z.
        let front = parse_light("0,0").unwrap().rotation() * Vec3::NEG_Z;
        assert!(front.abs_diff_eq(Vec3::NEG_Z, 1e-5));

        // Right (90, 0): shines from +X toward -X.
        let right = parse_light("90,0").unwrap().rotation() * Vec3::NEG_Z;
        assert!(right.abs_diff_eq(Vec3::NEG_X, 1e-5));

        // Top (0, 90): shines straight down from +Y toward -Y.
        let top = parse_light("0,90").unwrap().rotation() * Vec3::NEG_Z;
        assert!(top.abs_diff_eq(Vec3::NEG_Y, 1e-5));
    }

    #[test]
    fn rejects_invalid_or_duplicate_render_options() {
        let model = valid_model().into_os_string();
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("out.jpg"),
                model.clone()
            ])
            .unwrap_err()
            .is_usage()
        );
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("out.png"),
                OsString::from("--size"),
                OsString::from("0x10"),
                model.clone()
            ])
            .unwrap_err()
            .is_usage()
        );
        for invalid in ["0", "-512", "1/0", "0/0", "100.5", "2^32", "abc", "", "10x20x30"] {
            assert!(
                parse([
                    OsString::from("--output"),
                    OsString::from("out.png"),
                    OsString::from("--size"),
                    OsString::from(invalid),
                    model.clone()
                ])
                .unwrap_err()
                .is_usage()
            );
        }
        assert!(
            parse([OsString::from("--size"), OsString::from("10x10"), model])
                .unwrap_err()
                .is_usage()
        );
    }

    #[test]
    fn parses_square_and_expression_sizes() {
        let model = valid_model().into_os_string();

        let square = parse([
            OsString::from("--output"),
            OsString::from("out.png"),
            OsString::from("--size"),
            OsString::from("512"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(
            square.size,
            RenderSize {
                width: 512,
                height: 512,
            }
        );

        let square_expr = parse([
            OsString::from("--output"),
            OsString::from("out.png"),
            OsString::from("--size"),
            OsString::from("2^10"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(
            square_expr.size,
            RenderSize {
                width: 1024,
                height: 1024,
            }
        );

        let rect_expr = parse([
            OsString::from("--output"),
            OsString::from("out.png"),
            OsString::from("--size"),
            OsString::from("1920/2x1080/2"),
            model,
        ])
        .unwrap();
        assert_eq!(
            rect_expr.size,
            RenderSize {
                width: 960,
                height: 540,
            }
        );
    }

    #[test]
    fn rejects_duplicate_flags() {
        let model = valid_model().into_os_string();
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("one.png"),
                OsString::from("--output"),
                OsString::from("two.png"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("one.png"),
                OsString::from("--size"),
                OsString::from("640x480"),
                OsString::from("--size"),
                OsString::from("800x600"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn splits_existing_file_into_dir_and_name() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .canonicalize()
            .unwrap();
        let model = resolve_model(root.join("Cargo.toml")).unwrap();
        assert_eq!(model.dir, root.to_str().unwrap());
        assert_eq!(model.file, "Cargo.toml");
    }

    #[test]
    fn parses_msaa_and_rejects_invalid_or_duplicate() {
        let model = valid_model().into_os_string();

        let defaults = parse([model.clone()]).unwrap();
        assert_eq!(defaults.msaa, None);

        for (flag, expected) in [
            ("1", Msaa::Off),
            ("off", Msaa::Off),
            ("OFF", Msaa::Off),
            ("2", Msaa::Sample2),
            ("4", Msaa::Sample4),
            ("8", Msaa::Sample8),
        ] {
            let parsed = parse([
                OsString::from("--msaa"),
                OsString::from(flag),
                model.clone(),
            ])
            .unwrap();
            assert_eq!(parsed.msaa, Some(expected));
        }

        for bad in ["0", "3", "16", "auto", ""] {
            assert!(
                parse([
                    OsString::from("--msaa"),
                    OsString::from(bad),
                    model.clone(),
                ])
                .unwrap_err()
                .is_usage()
            );
        }

        assert!(
            parse([
                OsString::from("--msaa"),
                OsString::from("1"),
                OsString::from("--msaa"),
                OsString::from("4"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn resolves_multiple_view_mode_passes_with_auto_suffix_and_placeholders() {
        let model = valid_model().into_os_string();

        // Auto-appends -{view}-{mode} before .png when >1 pass and no placeholders are given.
        let auto = parse([
            OsString::from("--output"),
            OsString::from("out/render.png"),
            OsString::from("--view"),
            OsString::from("front"),
            OsString::from("--view"),
            OsString::from("45,35"),
            OsString::from("--mode"),
            OsString::from("lit"),
            OsString::from("--mode"),
            OsString::from("normals"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(auto.passes.len(), 4);
        assert_eq!(
            auto.passes
                .iter()
                .map(|p| (p.mode, p.output.clone()))
                .collect::<Vec<_>>(),
            vec![
                (RenderMode::Lit, PathBuf::from("out/render-front-lit.png")),
                (
                    RenderMode::Normals,
                    PathBuf::from("out/render-front-normals.png")
                ),
                (RenderMode::Lit, PathBuf::from("out/render-45,35-lit.png")),
                (
                    RenderMode::Normals,
                    PathBuf::from("out/render-45,35-normals.png")
                ),
            ]
        );

        // Expands {view} and {mode} placeholders even for a single pass.
        let templated = parse([
            OsString::from("--output"),
            OsString::from("renders/{view}/{mode}.png"),
            OsString::from("--view"),
            OsString::from("iso"),
            OsString::from("--mode"),
            OsString::from("world-y"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(templated.passes.len(), 1);
        assert_eq!(
            templated.passes[0].output,
            PathBuf::from("renders/iso/world-y.png")
        );

        // Rejects colliding output paths when placeholders omit a varying axis.
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("renders/{view}.png"),
                OsString::from("--view"),
                OsString::from("front"),
                OsString::from("--mode"),
                OsString::from("lit"),
                OsString::from("--mode"),
                OsString::from("normals"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );

        // Repeats --light with auto-suffix and {light} placeholder.
        let multi_light = parse([
            OsString::from("--output"),
            OsString::from("out/render.png"),
            OsString::from("--light"),
            OsString::from("0,0"),
            OsString::from("--light"),
            OsString::from("90,45"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(multi_light.passes.len(), 2);
        assert_eq!(
            multi_light
                .passes
                .iter()
                .map(|p| (p.light, p.output.clone()))
                .collect::<Vec<_>>(),
            vec![
                (
                    Some(LightAngle {
                        yaw_deg: 0.0,
                        pitch_deg: 0.0
                    }),
                    PathBuf::from("out/render-front-0,0-lit.png")
                ),
                (
                    Some(LightAngle {
                        yaw_deg: 90.0,
                        pitch_deg: 45.0
                    }),
                    PathBuf::from("out/render-front-90,45-lit.png")
                ),
            ]
        );

        let light_placeholder = parse([
            OsString::from("--output"),
            OsString::from("renders/{view}-{light}-{mode}.png"),
            OsString::from("--light"),
            OsString::from("-45,30"),
            model,
        ])
        .unwrap();
        assert_eq!(
            light_placeholder.passes[0].output,
            PathBuf::from("renders/front--45,30-lit.png")
        );
    }

    #[test]
    fn parses_resolution_with_ortho_and_rejects_conflicts() {
        let model = valid_model().into_os_string();
        let ok = parse([
            OsString::from("--output"),
            OsString::from("out.png"),
            OsString::from("--ortho"),
            OsString::from("--resolution"),
            OsString::from("512"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(ok.resolution, Some(512));

        // Requires --ortho
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("out.png"),
                OsString::from("--resolution"),
                OsString::from("512"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );

        // Conflicts with --size
        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("out.png"),
                OsString::from("--ortho"),
                OsString::from("--size"),
                OsString::from("512"),
                OsString::from("--resolution"),
                OsString::from("512"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_only_part_repeatable_and_comma_separated() {
        let model = valid_model().into_os_string();
        let parsed = parse([
            OsString::from("--only-part"),
            OsString::from("head,torso"),
            OsString::from("--only-part"),
            OsString::from("left_arm"),
            OsString::from("--hide-part"),
            OsString::from("visor"),
            model,
        ])
        .unwrap();
        assert_eq!(parsed.only_parts, vec!["head", "torso", "left_arm"]);
        assert_eq!(parsed.hide_parts, vec!["visor"]);
    }
}
