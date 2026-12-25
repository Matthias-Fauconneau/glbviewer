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

    /// Preset three-quarter view (-30° yaw, 0° pitch).
    pub const THREE_QUARTER: Self = Self {
        yaw_deg: -30.0,
        pitch_deg: 0.0,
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

/// Directional light orientation, expressed as yaw and pitch angles in degrees
/// pointing toward the light source (matching [`ViewAngle`] conventions).
/// Relative to the active camera view by default, or scene space with `--world-light`.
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
    /// Procedural UV test/debug grid texture.
    UvGrid,
    /// Directional sun shadow-map visibility (1.0 in light, 0.0 in shadow).
    Shadow,
    /// Neutral matte gray clay shading to highlight 3D sculpting volume.
    Clay,
    /// View-space proximity depth (autoleveled 8-bit grayscale PNG with alpha; near=255, far=0).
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

/// A single `(view, light, mode)` offscreen render pass and its resolved output paths.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderPass {
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub mode: RenderMode,
    pub outputs: Vec<PathBuf>,
}

/// Parsed `--view` value with both its camera angles and canonical label.
#[derive(Debug, Clone, PartialEq)]
struct ViewSpec {
    name: String,
    angle: ViewAngle,
    is_preset: bool,
}

/// Resolved `--light` value with both its optional angle and canonical label.
#[derive(Debug, Clone, PartialEq)]
struct LightSpec {
    name: String,
    angle: Option<LightAngle>,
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
    pub outputs: Vec<PathBuf>,
    pub overwrite: bool,
    pub size: RenderSize,
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub world_light: bool,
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
    pub highlights: Vec<String>,
    pub frame_targets: Vec<String>,
    pub hide_targets: Vec<String>,
    pub only_targets: Vec<String>,
    pub keep_full_bounds: bool,
    pub no_trim: bool,
    pub ortho_grid: bool,
    pub helpers: bool,
    pub list_parts: bool,
    pub list_joints: bool,
    pub poses: Vec<JointPose>,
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
        product of all (view, light, mode) passes. When --view and --output are repeated the\n\
        same number of times (without --sheet), each --view is paired with its corresponding\n\
        --output path. Otherwise, --output may be repeated to save each rendered pass (or\n\
        contact sheet with --sheet) to multiple files. Placeholders {view}, {light}, and\n\
        {mode} in --output are expanded per pass; if omitted with multiple passes for an\n\
        output, -{view}-{mode} (or -{view}-{light}-{mode} when --light is repeated) is\n\
        appended before .png. With --output, --mode normals saves a 16-bit PNG, and\n\
        --mode shadow outputs directional sun shadow-map visibility without diffuse shading."
)]
struct CliArgs {
    /// Path to the .glb or .gltf model file.
    #[arg(value_name = "MODEL")]
    model: PathBuf,

    /// Save renders to .png file(s) without opening a window (repeatable).
    #[arg(short = 'o', long = "output", value_name = "FILE.PNG", value_parser = parse_output_path)]
    outputs: Vec<PathBuf>,

    /// Overwrite existing output files instead of failing.
    #[arg(short = 'f', long, requires = "outputs")]
    overwrite: bool,

    /// Output image dimensions as <SIZE> (square) or <WIDTHxHEIGHT>; the model is fitted tightly to this size and empty borders are trimmed, so saved images may be smaller; supports math expressions [default: 512x384].
    #[arg(long, value_name = "SIZE|WIDTHxHEIGHT", requires = "outputs", value_parser = parse_size)]
    size: Option<RenderSize>,

    /// Initial camera/view orientation (repeatable with --output): preset(s) (front, back, left, right, top, bottom, iso/isometric, three_quarter/three-quarter/3/4; comma-separated allowed) or <YAW,PITCH[,ROLL]> in degrees [default: front].
    #[arg(long = "view", allow_hyphen_values = true, value_parser = parse_view_specs)]
    view: Vec<Vec<ViewSpec>>,

    /// Directional light angle (repeatable with --output) as <YAW,PITCH> in degrees, relative to the camera view by default (use --world-light for scene space) [default: studio 3/4 key light].
    #[arg(long = "light", value_name = "YAW,PITCH", allow_hyphen_values = true, value_parser = parse_light)]
    light: Vec<LightAngle>,

    /// Interpret --light (and default preset light angles) in world/scene space instead of view-relative.
    #[arg(long = "world-light")]
    world_light: bool,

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
    #[arg(long, requires = "outputs")]
    sheet: bool,

    /// Use an orthographic projection instead of perspective (default for named view presets: front, back, left, right, top, bottom, iso, three_quarter).
    #[arg(long)]
    ortho: bool,

    /// Vertical field of view in degrees for perspective projection (0 < deg < 180; supports math expressions) [default: 45].
    #[arg(
        long,
        value_name = "DEGREES",
        num_args = 0..=1,
        default_missing_value = "45",
        conflicts_with = "ortho",
        value_parser = parse_fov
    )]
    fov: Option<f32>,

    /// Use a perspective projection (overrides orthographic default on named view presets).
    #[arg(long, conflicts_with = "ortho")]
    perspective: bool,

    /// Render headlessly without opening a window (requires --output).
    #[arg(long, requires = "outputs")]
    headless: bool,

    /// Accepted for compatibility (saved renders always use a transparent background).
    #[arg(long)]
    transparent: bool,

    /// Explicit view scale (accepts math expressions like 1/6); disables auto-fit.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_scale)]
    scale: Option<f32>,

    /// World-space focus point as X,Y,Z (supports math expressions); defaults to the model center.
    #[arg(long, value_name = "X,Y,Z", allow_hyphen_values = true, value_parser = parse_target)]
    target: Option<Vec3>,

    /// Frame and highlight named submesh(es)/part(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "highlight", value_name = "NAME", value_delimiter = ',')]
    highlight: Vec<String>,

    /// Frame named submesh(es)/part(s), zone(s), or skeleton joint(s) without highlighting them (repeatable or comma-separated).
    #[arg(long = "frame", value_name = "NAME", value_delimiter = ',')]
    frame: Vec<String>,

    /// Hide named submesh(es)/part(s) or zone(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "hide", value_name = "NAME", value_delimiter = ',')]
    hide: Vec<String>,

    /// Show only named submesh(es)/part(s) or zone(s) from embedded `extras.ulam` metadata (repeatable or comma-separated).
    #[arg(long = "only", value_name = "NAME", value_delimiter = ',')]
    only: Vec<String>,

    /// Keep full-model camera framing bounds when filtering with --only or --hide.
    #[arg(long = "keep-full-bounds")]
    keep_full_bounds: bool,

    /// Do not trim transparent borders from saved renders (useful for pixel-aligned overlays).
    #[arg(long = "no-trim")]
    no_trim: bool,

    /// Draw a subtle 0.1-unit world-space grid with coordinate labels when rendering with --ortho.
    #[arg(long = "ortho-grid")]
    ortho_grid: bool,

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

    /// MSAA sample count (1, 2, 4, or 8); defaults to 1 for albedo, normals, view-normals, and depth, 4 otherwise.
    #[arg(long, value_name = "SAMPLES", value_parser = parse_msaa)]
    msaa: Option<Msaa>,
}

/// Parses arguments (excluding the program name) and validates the model path.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<CliOptions, CliError> {
    let parsed = CliArgs::try_parse_from(std::iter::once(OsString::from("glbviewer")).chain(args))
        .map_err(CliError::Clap)?;

    let has_explicit_view = !parsed.view.is_empty();
    let views: Vec<ViewSpec> = if !has_explicit_view {
        vec![ViewSpec {
            name: "front".to_string(),
            angle: ViewAngle::default(),
            is_preset: true,
        }]
    } else {
        parsed.view.into_iter().flatten().collect()
    };
    let force_perspective = parsed.perspective || parsed.fov.is_some();
    let all_preset_views = has_explicit_view && views.iter().all(|v| v.is_preset);
    let ortho = parsed.ortho || (all_preset_views && !force_perspective);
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

    if parsed.outputs.is_empty() && (views.len() > 1 || lights.len() > 1 || modes.len() > 1) {
        return Err(CliError::Clap(CliArgs::command().error(
            ErrorKind::ArgumentConflict,
            "multiple --view, --light, or --mode values require --output",
        )));
    }

    let passes = if parsed.outputs.is_empty() {
        Vec::new()
    } else {
        resolve_passes(&parsed.outputs, &views, &lights, &modes, parsed.sheet)?
    };

    let lighting = LightingSettings::from_preset(parsed.light_preset).with_overrides(
        parsed.key_intensity,
        parsed.ambient_intensity,
        parsed.exposure,
    );

    let model = resolve_model(parsed.model)?;
    Ok(CliOptions {
        model,
        outputs: parsed.outputs,
        overwrite: parsed.overwrite,
        size: parsed.size.unwrap_or_default(),
        view: views[0].angle,
        light: lights[0].angle,
        world_light: parsed.world_light,
        lighting,
        view_control: parsed.view_control,
        mode: modes[0],
        wireframe: parsed.wireframe,
        sheet: parsed.sheet,
        ortho,
        fov: parsed.fov,
        scale: parsed.scale,
        target: parsed.target,
        zoom: parsed.zoom,
        msaa: parsed.msaa,
        highlights: parsed.highlight,
        frame_targets: parsed.frame,
        hide_targets: parsed.hide,
        only_targets: parsed.only,
        keep_full_bounds: parsed.keep_full_bounds,
        no_trim: parsed.no_trim,
        ortho_grid: parsed.ortho_grid,
        helpers: parsed.helpers,
        list_parts: parsed.list_parts,
        list_joints: parsed.list_joints,
        poses: parsed.pose,
        passes,
    })
}

fn resolve_passes(
    templates: &[PathBuf],
    views: &[ViewSpec],
    lights: &[LightSpec],
    modes: &[RenderMode],
    sheet: bool,
) -> Result<Vec<RenderPass>, CliError> {
    let pair_views_and_outputs = !sheet && views.len() > 1 && views.len() == templates.len();
    let per_view_passes: usize = modes
        .iter()
        .map(|m| if m.uses_light() { lights.len() } else { 1 })
        .sum();
    let total: usize = views.len() * per_view_passes;
    let multi_pass_per_output = if pair_views_and_outputs {
        per_view_passes > 1
    } else {
        total > 1
    };
    let mut passes = Vec::with_capacity(total);
    let mut seen_paths = HashSet::new();

    for (view_index, view) in views.iter().enumerate() {
        let view_templates = if pair_views_and_outputs {
            &templates[view_index..=view_index]
        } else {
            templates
        };
        for &mode in modes {
            let mode_lights = if mode.uses_light() {
                lights
            } else {
                &lights[..1]
            };
            let include_light_in_suffix = mode.uses_light() && lights.len() > 1;
            for light in mode_lights {
                let mut outputs = Vec::with_capacity(view_templates.len());
                for template in view_templates {
                    let output = resolve_output_path(
                        template,
                        &view.name,
                        &light.name,
                        mode.as_str(),
                        multi_pass_per_output,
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
                    outputs.push(output);
                }
                passes.push(RenderPass {
                    view: view.angle,
                    light: light.angle,
                    mode,
                    outputs,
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
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        Ok(path)
    } else {
        Err(format!("output path must end with .png: {value}"))
    }
}

fn parse_view_specs(value: &str) -> Result<Vec<ViewSpec>, String> {
    if let Ok(single) = parse_view_spec(value) {
        return Ok(vec![single]);
    }
    if value.contains(',') {
        let mut specs = Vec::new();
        for item in value.split(',') {
            let trimmed = item.trim();
            specs.push(parse_named_view_spec(trimmed).ok_or_else(|| {
                format!("invalid view '{value}'")
            })?);
        }
        if !specs.is_empty() {
            return Ok(specs);
        }
    }
    Err(format!("invalid view '{value}'"))
}

fn parse_named_view_spec(value: &str) -> Option<ViewSpec> {
    let lower = value.trim().to_ascii_lowercase();
    let (name, angle) = match lower.as_str() {
        "front" => (
            "front".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        ),
        "back" => (
            "back".to_string(),
            ViewAngle {
                yaw_deg: 180.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        ),
        "left" => (
            "left".to_string(),
            ViewAngle {
                yaw_deg: -90.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        ),
        "right" => (
            "right".to_string(),
            ViewAngle {
                yaw_deg: 90.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        ),
        "top" => (
            "top".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: 90.0,
                roll_deg: 0.0,
            },
        ),
        "bottom" => (
            "bottom".to_string(),
            ViewAngle {
                yaw_deg: 0.0,
                pitch_deg: -90.0,
                roll_deg: 0.0,
            },
        ),
        "iso" | "isometric" => (lower, ViewAngle::ISOMETRIC),
        "three_quarter" | "three-quarter" => (lower, ViewAngle::THREE_QUARTER),
        "3/4" => ("three_quarter".to_string(), ViewAngle::THREE_QUARTER),
        _ => return None,
    };
    Some(ViewSpec {
        name,
        angle,
        is_preset: true,
    })
}

fn parse_view_spec(value: &str) -> Result<ViewSpec, String> {
    if let Some(named) = parse_named_view_spec(value) {
        return Ok(named);
    }
    parse_yaw_pitch_roll(value)
        .map(|(yaw_deg, pitch_deg, roll_deg)| {
            let name = if roll_deg == 0.0 {
                format!("{yaw_deg},{pitch_deg}")
            } else {
                format!("{yaw_deg},{pitch_deg},{roll_deg}")
            };
            ViewSpec {
                name,
                angle: ViewAngle {
                    yaw_deg,
                    pitch_deg,
                    roll_deg,
                },
                is_preset: false,
            }
        })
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

        assert_eq!(options.outputs, vec![output_path]);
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

        assert_eq!(options.outputs, vec![output_path]);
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

        assert_eq!(options.outputs, vec![PathBuf::from("render.png")]);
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
        assert!(options.outputs.is_empty());
        assert_eq!(
            options.size,
            RenderSize {
                width: 512,
                height: 384
            }
        );
        assert_eq!(options.view, ViewAngle::default());
        assert_eq!(options.light, None);
        assert!(!options.world_light);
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
        assert!(iso.outputs.is_empty());

        for name in ["three_quarter", "three-quarter", "3/4", "THREE_QUARTER"] {
            let three_quarter = parse([
                OsString::from("--view"),
                OsString::from(name),
                model.clone(),
            ])
            .unwrap();
            assert_eq!(three_quarter.view, ViewAngle::THREE_QUARTER);
            assert!(three_quarter.ortho);
            assert!(three_quarter.outputs.is_empty());
        }
        assert_eq!(parse_view_spec("3/4").unwrap().name, "three_quarter");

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
        assert!(!custom.world_light);

        let world = parse([
            model.clone(),
            OsString::from("--light"),
            OsString::from("-45,30"),
            OsString::from("--world-light"),
        ])
        .unwrap();
        assert!(world.world_light);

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
    fn parses_multiple_outputs_and_rejects_duplicate_size() {
        let model = valid_model().into_os_string();
        let multi = parse([
            OsString::from("--output"),
            OsString::from("one.png"),
            OsString::from("--output"),
            OsString::from("two.png"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(
            multi.outputs,
            vec![PathBuf::from("one.png"), PathBuf::from("two.png")]
        );
        assert_eq!(multi.passes.len(), 1);
        assert_eq!(
            multi.passes[0].outputs,
            vec![PathBuf::from("one.png"), PathBuf::from("two.png")]
        );

        assert!(
            parse([
                OsString::from("--output"),
                OsString::from("one.png"),
                OsString::from("--output"),
                OsString::from("one.png"),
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
                .map(|p| (p.mode, p.outputs.clone()))
                .collect::<Vec<_>>(),
            vec![
                (RenderMode::Lit, vec![PathBuf::from("out/render-front-lit.png")]),
                (
                    RenderMode::Normals,
                    vec![PathBuf::from("out/render-front-normals.png")]
                ),
                (RenderMode::Lit, vec![PathBuf::from("out/render-45,35-lit.png")]),
                (
                    RenderMode::Normals,
                    vec![PathBuf::from("out/render-45,35-normals.png")]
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
            OsString::from("normals"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(templated.passes.len(), 1);
        assert_eq!(
            templated.passes[0].outputs,
            vec![PathBuf::from("renders/iso/normals.png")]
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
                .map(|p| (p.light, p.outputs.clone()))
                .collect::<Vec<_>>(),
            vec![
                (
                    Some(LightAngle {
                        yaw_deg: 0.0,
                        pitch_deg: 0.0
                    }),
                    vec![PathBuf::from("out/render-front-0,0-lit.png")]
                ),
                (
                    Some(LightAngle {
                        yaw_deg: 90.0,
                        pitch_deg: 45.0
                    }),
                    vec![PathBuf::from("out/render-front-90,45-lit.png")]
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
            light_placeholder.passes[0].outputs,
            vec![PathBuf::from("renders/front--45,30-lit.png")]
        );
    }

    #[test]
    fn pairs_matching_multiple_views_and_outputs() {
        let model = valid_model().into_os_string();
        let paired = parse([
            OsString::from("--view"),
            OsString::from("front"),
            OsString::from("-o"),
            OsString::from("front.png"),
            OsString::from("--view"),
            OsString::from("back"),
            OsString::from("-o"),
            OsString::from("back.png"),
            OsString::from("-f"),
            model.clone(),
        ])
        .unwrap();
        assert!(paired.overwrite);
        assert_eq!(paired.passes.len(), 2);
        assert_eq!(paired.passes[0].view, parse_view("front").unwrap());
        assert_eq!(paired.passes[0].outputs, vec![PathBuf::from("front.png")]);
        assert_eq!(paired.passes[1].view, parse_view("back").unwrap());
        assert_eq!(paired.passes[1].outputs, vec![PathBuf::from("back.png")]);

        // Comma-separated views pair in order with -o flags.
        let comma_paired = parse([
            OsString::from("--view"),
            OsString::from("left,right"),
            OsString::from("-o"),
            OsString::from("l.png"),
            OsString::from("-o"),
            OsString::from("r.png"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(comma_paired.passes.len(), 2);
        assert_eq!(comma_paired.passes[0].view, parse_view("left").unwrap());
        assert_eq!(comma_paired.passes[0].outputs, vec![PathBuf::from("l.png")]);
        assert_eq!(comma_paired.passes[1].view, parse_view("right").unwrap());
        assert_eq!(comma_paired.passes[1].outputs, vec![PathBuf::from("r.png")]);

        // Multiple modes per paired view still expand {mode} or auto-suffix.
        let paired_modes = parse([
            OsString::from("--view"),
            OsString::from("front"),
            OsString::from("-o"),
            OsString::from("front_{mode}.png"),
            OsString::from("--view"),
            OsString::from("back"),
            OsString::from("-o"),
            OsString::from("back_{mode}.png"),
            OsString::from("--mode"),
            OsString::from("lit"),
            OsString::from("--mode"),
            OsString::from("normals"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(paired_modes.passes.len(), 4);
        assert_eq!(
            paired_modes
                .passes
                .iter()
                .map(|pass| pass.outputs.clone())
                .collect::<Vec<_>>(),
            vec![
                vec![PathBuf::from("front_lit.png")],
                vec![PathBuf::from("front_normals.png")],
                vec![PathBuf::from("back_lit.png")],
                vec![PathBuf::from("back_normals.png")],
            ]
        );

        // Duplicate output paths across paired views are rejected.
        assert!(
            parse([
                OsString::from("--view"),
                OsString::from("front"),
                OsString::from("-o"),
                OsString::from("same.png"),
                OsString::from("--view"),
                OsString::from("back"),
                OsString::from("-o"),
                OsString::from("same.png"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_comma_separated_preset_views_with_placeholder_output() {
        let model = valid_model().into_os_string();
        let parsed = parse([
            OsString::from("--view"),
            OsString::from("back,front,right"),
            OsString::from("--output"),
            OsString::from("armor_{view}.png"),
            model,
        ])
        .unwrap();
        assert_eq!(parsed.passes.len(), 3);
        assert_eq!(
            parsed
                .passes
                .iter()
                .map(|pass| pass.outputs.clone())
                .collect::<Vec<_>>(),
            vec![
                vec![PathBuf::from("armor_back.png")],
                vec![PathBuf::from("armor_front.png")],
                vec![PathBuf::from("armor_right.png")],
            ]
        );
    }

    #[test]
    fn preset_views_default_to_ortho_and_can_override_to_perspective() {
        let model = valid_model().into_os_string();

        for preset in [
            "front",
            "back",
            "left",
            "right",
            "top",
            "bottom",
            "iso",
            "isometric",
            "three_quarter",
            "three-quarter",
            "3/4",
        ] {
            let parsed = parse([
                OsString::from("--view"),
                OsString::from(preset),
                model.clone(),
            ])
            .unwrap();
            assert!(parsed.ortho, "expected --view {preset} to default to ortho");
        }

        // Numeric views stay perspective unless --ortho is passed.
        let numeric = parse([
            OsString::from("--view"),
            OsString::from("45,35"),
            model.clone(),
        ])
        .unwrap();
        assert!(!numeric.ortho);

        // --fov without value defaults to 45 and overrides ortho default.
        let fov_default = parse([
            model.clone(),
            OsString::from("--view"),
            OsString::from("iso"),
            OsString::from("--fov"),
        ])
        .unwrap();
        assert!(!fov_default.ortho);
        assert_eq!(fov_default.fov, Some(45.0));

        // --fov with no value followed by another flag also defaults to 45.
        let fov_before_flag = parse([
            OsString::from("--view"),
            OsString::from("iso"),
            OsString::from("--fov"),
            OsString::from("-o"),
            OsString::from("iso.png"),
            model.clone(),
        ])
        .unwrap();
        assert!(!fov_before_flag.ortho);
        assert_eq!(fov_before_flag.fov, Some(45.0));

        // --fov with value overrides ortho default.
        let fov_custom = parse([
            OsString::from("--view"),
            OsString::from("iso"),
            OsString::from("--fov"),
            OsString::from("60"),
            model.clone(),
        ])
        .unwrap();
        assert!(!fov_custom.ortho);
        assert_eq!(fov_custom.fov, Some(60.0));

        // --perspective overrides ortho default and works right before MODEL.
        let perspective = parse([
            OsString::from("--view"),
            OsString::from("iso"),
            OsString::from("--perspective"),
            model.clone(),
        ])
        .unwrap();
        assert!(!perspective.ortho);
        assert_eq!(perspective.fov, None);

        // --perspective and --fov conflict with --ortho.
        assert!(
            parse([
                OsString::from("--ortho"),
                OsString::from("--perspective"),
                model.clone(),
            ])
            .unwrap_err()
            .is_usage()
        );
        assert!(
            parse([
                OsString::from("--ortho"),
                OsString::from("--fov"),
                model,
            ])
            .unwrap_err()
            .is_usage()
        );
    }

    #[test]
    fn parses_headless_and_transparent_flags() {
        let model = valid_model().into_os_string();

        // --headless requires --output.
        assert!(
            parse([OsString::from("--headless"), model.clone()])
                .unwrap_err()
                .is_usage()
        );

        let with_output = parse([
            OsString::from("--headless"),
            OsString::from("--transparent"),
            OsString::from("-o"),
            OsString::from("out.png"),
            model.clone(),
        ])
        .unwrap();
        assert_eq!(with_output.outputs, vec![PathBuf::from("out.png")]);

        // --transparent alone is accepted without error.
        assert!(parse([OsString::from("--transparent"), model]).is_ok());
    }

    #[test]
    fn parses_only_hide_frame_and_highlight_flags() {
        let model = valid_model().into_os_string();
        let parsed = parse([
            OsString::from("--only"),
            OsString::from("head,torso"),
            OsString::from("--only"),
            OsString::from("left_arm"),
            OsString::from("--hide"),
            OsString::from("visor"),
            OsString::from("--frame"),
            OsString::from("neck,left_hand"),
            OsString::from("--highlight"),
            OsString::from("torso"),
            model,
        ])
        .unwrap();
        assert_eq!(parsed.only_targets, vec!["head", "torso", "left_arm"]);
        assert_eq!(parsed.hide_targets, vec!["visor"]);
        assert_eq!(parsed.frame_targets, vec!["neck", "left_hand"]);
        assert_eq!(parsed.highlights, vec!["torso"]);
    }
}
