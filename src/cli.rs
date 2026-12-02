//! Command-line argument handling.

use bevy::prelude::{Quat, Resource};
use std::{ffi::OsString, fmt, io, path::PathBuf};

pub const USAGE: &str = "usage: glbviewer [--output <file.png>] [--size <SIZE|WIDTHxHEIGHT>] [--view <VIEW>] [--light <YAW,PITCH>] [--view-control <turntable|orbital>] [--uv-grid] [--normals] [--world-y] [--albedo] [--ortho] [--scale <SCALE>] <path/to/model.glb|.gltf>";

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
            width: 1920,
            height: 1080,
        }
    }
}

/// Initial camera/view orientation, expressed as yaw and pitch angles in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ViewAngle {
    /// Horizontal orbit angle in degrees (`0` = front/+Z, `90` = right/+X, `-90` = left/-X, `180` = back/-Z).
    pub yaw_deg: f32,
    /// Vertical elevation angle in degrees (`0` = level, `90` = top/+Y, `-90` = bottom/-Y).
    pub pitch_deg: f32,
}

impl ViewAngle {
    /// Preset isometric view (45° yaw, ~35.26° pitch).
    pub const ISOMETRIC: Self = Self {
        yaw_deg: 45.0,
        pitch_deg: 35.264_39,
    };

    /// Rotation applied to the orbiting camera around the origin so it views
    /// the model from this direction.
    pub fn camera_rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw_deg.to_radians())
            * Quat::from_rotation_x(-self.pitch_deg.to_radians())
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
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewControl {
    /// Keeps the model's vertical axis upright (yaw around vertical axis, then pitch).
    #[default]
    Turntable,
    /// Free rotation around the camera's world axes.
    Orbital,
}

/// Parsed command-line options, independent of the argument parsing library.
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct CliOptions {
    pub model: ModelPath,
    pub output: Option<PathBuf>,
    pub size: RenderSize,
    pub view: ViewAngle,
    pub light: Option<LightAngle>,
    pub view_control: ViewControl,
    pub uv_grid: bool,
    pub normals: bool,
    pub world_y: bool,
    pub albedo: bool,
    pub ortho: bool,
    pub scale: Option<f32>,
}

#[derive(Debug)]
pub enum CliError {
    /// Wrong or malformed command-line arguments.
    Usage,
    /// The path could not be resolved (missing file, permissions, ...).
    Unreadable(PathBuf, io::Error),
    /// The path resolved to something without a file name, such as `/`.
    NotAFile(PathBuf),
    /// Bevy's asset root is a `String`, so the path must be valid UTF-8.
    NotUtf8(PathBuf),
}

impl CliError {
    /// Process exit code for this error, following the `sysexits.h` convention
    /// of 2 for a usage error.
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::Usage => 2,
            _ => 1,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Usage => f.write_str(USAGE),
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

/// Parses arguments (excluding the program name) and validates the model path.
///
/// This is deliberately a small, isolated parser so it can be replaced with
/// Clap without changing the options consumed by the app.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<CliOptions, CliError> {
    let mut args = args.into_iter();
    let mut model = None;
    let mut output = None;
    let mut size = None;
    let mut view = None;
    let mut light = None;
    let mut view_control = None;
    let mut uv_grid = false;
    let mut normals = false;
    let mut world_y = false;
    let mut albedo = false;
    let mut ortho = false;
    let mut scale = None;
    let mut options_ended = false;

    while let Some(arg) = args.next() {
        if !options_ended && arg == "--" {
            options_ended = true;
            continue;
        }

        if !options_ended && arg == "--output" {
            if output.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next() else {
                return Err(CliError::Usage);
            };
            let path = PathBuf::from(value);
            if !path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
            {
                return Err(CliError::Usage);
            }
            output = Some(path);
            continue;
        }

        if !options_ended && arg == "--size" {
            if size.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next().and_then(|value| value.into_string().ok()) else {
                return Err(CliError::Usage);
            };
            size = Some(parse_size(&value).ok_or(CliError::Usage)?);
            continue;
        }

        if !options_ended && arg == "--view" {
            if view.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next().and_then(|value| value.into_string().ok()) else {
                return Err(CliError::Usage);
            };
            view = Some(parse_view(&value).ok_or(CliError::Usage)?);
            continue;
        }

        if !options_ended && arg == "--light" {
            if light.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next().and_then(|value| value.into_string().ok()) else {
                return Err(CliError::Usage);
            };
            light = Some(parse_light(&value).ok_or(CliError::Usage)?);
            continue;
        }

        if !options_ended && arg == "--view-control" {
            if view_control.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next().and_then(|value| value.into_string().ok()) else {
                return Err(CliError::Usage);
            };
            view_control = Some(parse_view_control(&value).ok_or(CliError::Usage)?);
            continue;
        }

        if !options_ended && arg == "--uv-grid" {
            if uv_grid {
                return Err(CliError::Usage);
            }
            uv_grid = true;
            continue;
        }

        if !options_ended && arg == "--normals" {
            if normals {
                return Err(CliError::Usage);
            }
            normals = true;
            continue;
        }

        if !options_ended && arg == "--world-y" {
            if world_y {
                return Err(CliError::Usage);
            }
            world_y = true;
            continue;
        }

        if !options_ended && arg == "--albedo" {
            if albedo {
                return Err(CliError::Usage);
            }
            albedo = true;
            continue;
        }

        if !options_ended && arg == "--ortho" {
            if ortho {
                return Err(CliError::Usage);
            }
            ortho = true;
            continue;
        }

        if !options_ended && arg == "--scale" {
            if scale.is_some() {
                return Err(CliError::Usage);
            }
            let Some(value) = args.next().and_then(|value| value.into_string().ok()) else {
                return Err(CliError::Usage);
            };
            scale = Some(parse_scale(&value).ok_or(CliError::Usage)?);
            continue;
        }

        if !options_ended && arg.to_string_lossy().starts_with('-') {
            return Err(CliError::Usage);
        }
        if model.replace(arg).is_some() {
            return Err(CliError::Usage);
        }
    }

    let model = model.ok_or(CliError::Usage)?;
    let mode_count =
        u8::from(uv_grid) + u8::from(normals) + u8::from(world_y) + u8::from(albedo);
    if (size.is_some() && output.is_none()) || mode_count > 1 {
        return Err(CliError::Usage);
    }

    let model = resolve_model(PathBuf::from(model))?;
    Ok(CliOptions {
        model,
        output,
        size: size.unwrap_or_default(),
        view: view.unwrap_or_default(),
        light,
        view_control: view_control.unwrap_or_default(),
        uv_grid,
        normals,
        world_y,
        albedo,
        ortho,
        scale,
    })
}

fn parse_view(value: &str) -> Option<ViewAngle> {
    match value.to_ascii_lowercase().as_str() {
        "front" => Some(ViewAngle {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        }),
        "back" => Some(ViewAngle {
            yaw_deg: 180.0,
            pitch_deg: 0.0,
        }),
        "left" => Some(ViewAngle {
            yaw_deg: -90.0,
            pitch_deg: 0.0,
        }),
        "right" => Some(ViewAngle {
            yaw_deg: 90.0,
            pitch_deg: 0.0,
        }),
        "top" => Some(ViewAngle {
            yaw_deg: 0.0,
            pitch_deg: 90.0,
        }),
        "bottom" => Some(ViewAngle {
            yaw_deg: 0.0,
            pitch_deg: -90.0,
        }),
        "iso" | "isometric" => Some(ViewAngle::ISOMETRIC),
        _ => {
            let (yaw_deg, pitch_deg) = parse_yaw_pitch(value)?;
            Some(ViewAngle { yaw_deg, pitch_deg })
        }
    }
}

fn parse_light(value: &str) -> Option<LightAngle> {
    let (yaw_deg, pitch_deg) = parse_yaw_pitch(value)?;
    Some(LightAngle { yaw_deg, pitch_deg })
}

fn parse_yaw_pitch(value: &str) -> Option<(f32, f32)> {
    let (yaw, pitch) = value.split_once(',')?;
    let yaw_deg: f32 = yaw.trim().parse().ok()?;
    let pitch_deg: f32 = pitch.trim().parse().ok()?;
    (yaw_deg.is_finite() && pitch_deg.is_finite()).then_some((yaw_deg, pitch_deg))
}

fn parse_view_control(value: &str) -> Option<ViewControl> {
    match value.to_ascii_lowercase().as_str() {
        "turntable" => Some(ViewControl::Turntable),
        "orbital" => Some(ViewControl::Orbital),
        _ => None,
    }
}

fn parse_size(value: &str) -> Option<RenderSize> {
    if let Some((width, height)) = value.split_once('x') {
        Some(RenderSize {
            width: parse_size_dimension(width)?,
            height: parse_size_dimension(height)?,
        })
    } else {
        let side = parse_size_dimension(value)?;
        Some(RenderSize {
            width: side,
            height: side,
        })
    }
}

fn parse_size_dimension(value: &str) -> Option<u32> {
    let parsed = meval::eval_str(value).ok()?;
    (parsed.is_finite()
        && parsed >= 1.0
        && parsed <= u32::MAX as f64
        && parsed.fract() == 0.0)
        .then_some(parsed as u32)
}

fn parse_scale(value: &str) -> Option<f32> {
    let parsed = meval::eval_str(value).ok()? as f32;
    (parsed.is_finite() && parsed > 0.0).then_some(parsed)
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
        assert!(matches!(parse(args(&[])), Err(CliError::Usage)));
        assert!(matches!(
            parse([
                valid_model().into_os_string(),
                valid_model().into_os_string()
            ]),
            Err(CliError::Usage)
        ));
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
    fn defaults_to_full_hd_and_keeps_viewer_mode() {
        let options = parse([valid_model().into_os_string()]).unwrap();
        assert_eq!(options.output, None);
        assert_eq!(options.size, RenderSize::default());
        assert_eq!(options.view, ViewAngle::default());
        assert_eq!(options.light, None);
        assert_eq!(options.view_control, ViewControl::Turntable);
        assert!(!options.uv_grid);
        assert!(!options.normals);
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

        assert!(matches!(
            parse([
                OsString::from("--view-control"),
                OsString::from("trackball"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));

        assert!(matches!(
            parse([
                OsString::from("--view-control"),
                OsString::from("turntable"),
                OsString::from("--view-control"),
                OsString::from("orbital"),
                model,
            ]),
            Err(CliError::Usage)
        ));
    }

    #[test]
    fn parses_uv_grid_and_rejects_duplicate() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--uv-grid"), model.clone()]).unwrap();
        assert!(options.uv_grid);

        let options_after = parse([model.clone(), OsString::from("--uv-grid")]).unwrap();
        assert!(options_after.uv_grid);

        assert!(matches!(
            parse([
                OsString::from("--uv-grid"),
                OsString::from("--uv-grid"),
                model,
            ]),
            Err(CliError::Usage)
        ));
    }

    #[test]
    fn parses_normals_and_rejects_duplicate_or_with_uv_grid() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--normals"), model.clone()]).unwrap();
        assert!(options.normals);

        let options_after = parse([model.clone(), OsString::from("--normals")]).unwrap();
        assert!(options_after.normals);

        assert!(matches!(
            parse([
                OsString::from("--normals"),
                OsString::from("--normals"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));

        assert!(matches!(
            parse([
                OsString::from("--uv-grid"),
                OsString::from("--normals"),
                model,
            ]),
            Err(CliError::Usage)
        ));
    }

    #[test]
    fn parses_world_y_and_rejects_duplicate_or_conflicting_modes() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--world-y"), model.clone()]).unwrap();
        assert!(options.world_y);

        let options_after = parse([model.clone(), OsString::from("--world-y")]).unwrap();
        assert!(options_after.world_y);

        assert!(matches!(
            parse([
                OsString::from("--world-y"),
                OsString::from("--world-y"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));

        assert!(matches!(
            parse([
                OsString::from("--uv-grid"),
                OsString::from("--world-y"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));

        assert!(matches!(
            parse([
                OsString::from("--normals"),
                OsString::from("--world-y"),
                model,
            ]),
            Err(CliError::Usage)
        ));
    }

    #[test]
    fn parses_albedo_and_rejects_duplicate_or_conflicting_modes() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--albedo"), model.clone()]).unwrap();
        assert!(options.albedo);
        assert!(!options.uv_grid);
        assert!(!options.normals);
        assert!(!options.world_y);

        let options_after = parse([model.clone(), OsString::from("--albedo")]).unwrap();
        assert!(options_after.albedo);

        assert!(matches!(
            parse([
                OsString::from("--albedo"),
                OsString::from("--albedo"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));

        for other in ["--uv-grid", "--normals", "--world-y"] {
            assert!(matches!(
                parse([
                    OsString::from(other),
                    OsString::from("--albedo"),
                    model.clone(),
                ]),
                Err(CliError::Usage)
            ));
        }
    }

    #[test]
    fn parses_ortho_and_rejects_duplicate() {
        let model = valid_model().into_os_string();
        let options = parse([OsString::from("--ortho"), model.clone()]).unwrap();
        assert!(options.ortho);

        let options_after = parse([model.clone(), OsString::from("--ortho")]).unwrap();
        assert!(options_after.ortho);

        assert!(matches!(
            parse([
                OsString::from("--ortho"),
                OsString::from("--ortho"),
                model,
            ]),
            Err(CliError::Usage)
        ));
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
            assert!(matches!(
                parse([
                    OsString::from("--scale"),
                    OsString::from(invalid),
                    model.clone(),
                ]),
                Err(CliError::Usage)
            ));
        }

        assert!(matches!(
            parse([
                OsString::from("--scale"),
                OsString::from("1"),
                OsString::from("--scale"),
                OsString::from("2"),
                model,
            ]),
            Err(CliError::Usage)
        ));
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
                pitch_deg: 90.0
            }
        );

        let custom = parse([
            model,
            OsString::from("--view"),
            OsString::from("-45, 30.5"),
        ])
        .unwrap();
        assert_eq!(
            custom.view,
            ViewAngle {
                yaw_deg: -45.0,
                pitch_deg: 30.5
            }
        );
    }

    #[test]
    fn view_camera_rotation_places_camera_in_expected_direction() {
        let front = ViewAngle::default().camera_rotation();
        assert!(front.abs_diff_eq(Quat::IDENTITY, 1e-6));

        // Right view (yaw +90°): camera sits on +X looking toward the origin.
        let right = parse_view("right").unwrap().camera_rotation();
        assert!((right * bevy::prelude::Vec3::Z).abs_diff_eq(bevy::prelude::Vec3::X, 1e-5));

        // Top view (pitch +90°): camera sits on +Y looking down toward the origin.
        let top = parse_view("top").unwrap().camera_rotation();
        assert!((top * bevy::prelude::Vec3::Z).abs_diff_eq(bevy::prelude::Vec3::Y, 1e-5));
    }

    #[test]
    fn rejects_invalid_or_duplicate_view_options() {
        let model = valid_model().into_os_string();
        for bad in ["unknown", "45", "45,NaN", "inf,10", "1,2,3"] {
            assert!(
                matches!(
                    parse([
                        OsString::from("--view"),
                        OsString::from(bad),
                        model.clone(),
                    ]),
                    Err(CliError::Usage)
                ),
                "expected usage error for --view {bad}"
            );
        }

        assert!(matches!(
            parse([
                OsString::from("--view"),
                OsString::from("iso"),
                OsString::from("--view"),
                OsString::from("top"),
                model,
            ]),
            Err(CliError::Usage)
        ));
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
                matches!(
                    parse([
                        OsString::from("--light"),
                        OsString::from(bad),
                        model.clone(),
                    ]),
                    Err(CliError::Usage)
                ),
                "expected usage error for --light {bad}"
            );
        }

        assert!(matches!(
            parse([
                OsString::from("--light"),
                OsString::from("0,0"),
                OsString::from("--light"),
                OsString::from("45,45"),
                model,
            ]),
            Err(CliError::Usage)
        ));
    }

    #[test]
    fn light_rotation_shines_from_expected_direction() {
        use bevy::prelude::{Transform, Vec3};

        // Front (0, 0): shines from +Z toward -Z.
        let front = Transform::from_rotation(parse_light("0,0").unwrap().rotation()).forward();
        assert!(front.as_vec3().abs_diff_eq(Vec3::NEG_Z, 1e-5));

        // Right (90, 0): shines from +X toward -X.
        let right = Transform::from_rotation(parse_light("90,0").unwrap().rotation()).forward();
        assert!(right.as_vec3().abs_diff_eq(Vec3::NEG_X, 1e-5));

        // Top (0, 90): shines straight down from +Y toward -Y.
        let top = Transform::from_rotation(parse_light("0,90").unwrap().rotation()).forward();
        assert!(top.as_vec3().abs_diff_eq(Vec3::NEG_Y, 1e-5));
    }

    #[test]
    fn rejects_invalid_or_duplicate_render_options() {
        let model = valid_model().into_os_string();
        assert!(matches!(
            parse([
                OsString::from("--output"),
                OsString::from("out.jpg"),
                model.clone()
            ]),
            Err(CliError::Usage)
        ));
        assert!(matches!(
            parse([
                OsString::from("--output"),
                OsString::from("out.png"),
                OsString::from("--size"),
                OsString::from("0x10"),
                model.clone()
            ]),
            Err(CliError::Usage)
        ));
        for invalid in ["0", "-512", "1/0", "0/0", "100.5", "2^32", "abc", "", "10x20x30"] {
            assert!(matches!(
                parse([
                    OsString::from("--output"),
                    OsString::from("out.png"),
                    OsString::from("--size"),
                    OsString::from(invalid),
                    model.clone()
                ]),
                Err(CliError::Usage)
            ));
        }
        assert!(matches!(
            parse([OsString::from("--size"), OsString::from("10x10"), model]),
            Err(CliError::Usage)
        ));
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
        assert!(matches!(
            parse([
                OsString::from("--output"),
                OsString::from("one.png"),
                OsString::from("--output"),
                OsString::from("two.png"),
                model.clone(),
            ]),
            Err(CliError::Usage)
        ));
        assert!(matches!(
            parse([
                OsString::from("--output"),
                OsString::from("one.png"),
                OsString::from("--size"),
                OsString::from("640x480"),
                OsString::from("--size"),
                OsString::from("800x600"),
                model,
            ]),
            Err(CliError::Usage)
        ));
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
}
