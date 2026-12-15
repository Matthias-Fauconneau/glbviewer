//! Procedural UV test/debug grid texture generation.

pub const UV_GRID_SIZE: u32 = 512;
const MAJOR_CELLS: u32 = 8;
const MINOR_PER_MAJOR: u32 = 4;

/// Generates a `size`x`size` RGBA8 sRGB UV test/debug grid image with quadrant
/// color coding, major/minor checkerboards, crisp grid lines, a `[0, 1]` border,
/// and asymmetric orientation markers in each major cell.
pub fn generate_uv_grid_pixels(size: u32) -> Vec<u8> {
    let major_px = size / MAJOR_CELLS;
    let minor_px = major_px / MINOR_PER_MAJOR;
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            let rgba = pixel_color(x, y, size, major_px, minor_px);
            pixels.extend_from_slice(&rgba);
        }
    }
    pixels
}

fn pixel_color(x: u32, y: u32, size: u32, major_px: u32, minor_px: u32) -> [u8; 4] {
    // Crisp 2px outer border around [0, 1] UV bounds.
    if x < 2 || y < 2 || x >= size - 2 || y >= size - 2 {
        // Highlight the (0, 0) origin corner so orientation is unmistakable.
        if x < major_px / 4 && y < major_px / 4 {
            return [255, 64, 220, 255];
        }
        return [245, 245, 245, 255];
    }

    let major_x = x / major_px;
    let major_y = y / major_px;
    let local_x = x % major_px;
    let local_y = y % major_px;

    // 2px major grid lines.
    if local_x == 0 || local_y == 0 {
        return [28, 28, 32, 255];
    }

    // 1px minor grid lines.
    if x % minor_px == 0 || y % minor_px == 0 {
        return [72, 72, 80, 255];
    }

    // Quadrant base tint:
    // Top-left (U<0.5, V<0.5): warm coral/red
    // Top-right (U>=0.5, V<0.5): emerald green
    // Bottom-left (U<0.5, V>=0.5): sky blue
    // Bottom-right (U>=0.5, V>=0.5): amber/gold
    let right = x >= size / 2;
    let bottom = y >= size / 2;
    let (light, dark): ([u8; 3], [u8; 3]) = match (right, bottom) {
        (false, false) => ([232, 132, 118], [166, 72, 62]),
        (true, false) => ([126, 212, 148], [62, 140, 84]),
        (false, true) => ([122, 176, 236], [62, 108, 168]),
        (true, true) => ([238, 200, 104], [170, 132, 48]),
    };

    let major_even = (major_x + major_y) % 2 == 0;
    let minor_even = ((x / minor_px) + (y / minor_px)) % 2 == 0;

    let mut rgb = if major_even { light } else { dark };
    if !minor_even {
        rgb = rgb.map(|c| c.saturating_sub(24));
    }

    // Asymmetric L-shaped orientation marker in the top-left corner of each major cell.
    let in_l_horiz = (5..14).contains(&local_x) && (5..8).contains(&local_y);
    let in_l_vert = (5..8).contains(&local_x) && (5..14).contains(&local_y);
    if in_l_horiz || in_l_vert {
        return [245, 245, 245, 255];
    }

    [rgb[0], rgb[1], rgb[2], 255]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_dimensions_and_opaque_pixels() {
        let data = generate_uv_grid_pixels(UV_GRID_SIZE);
        assert_eq!(data.len(), (UV_GRID_SIZE * UV_GRID_SIZE * 4) as usize);
        assert!(data.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn quadrants_have_distinct_colors() {
        let major_px = UV_GRID_SIZE / MAJOR_CELLS;
        let minor_px = major_px / MINOR_PER_MAJOR;
        let tl = pixel_color(30, 30, UV_GRID_SIZE, major_px, minor_px);
        let tr = pixel_color(UV_GRID_SIZE - 30, 30, UV_GRID_SIZE, major_px, minor_px);
        let bl = pixel_color(30, UV_GRID_SIZE - 30, UV_GRID_SIZE, major_px, minor_px);
        let br = pixel_color(
            UV_GRID_SIZE - 30,
            UV_GRID_SIZE - 30,
            UV_GRID_SIZE,
            major_px,
            minor_px,
        );
        assert_ne!(tl, tr);
        assert_ne!(tl, bl);
        assert_ne!(tl, br);
        assert_ne!(tr, bl);
        assert_ne!(tr, br);
        assert_ne!(bl, br);
    }
}
