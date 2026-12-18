//! Turns one text-line image into the encoder's input tensor.
//!
//! Mirrors the reference snippet of the model card: RGB, resized to a height of 32 with the width
//! following the aspect ratio, values scaled to `[0, 1]`, laid out as `[1, 3, 32, W]` with no
//! mean/std normalization and no padding.

use image::{RgbImage, imageops::FilterType};

pub(super) const HEIGHT: u32 = 32;
const MIN_WIDTH: u32 = 32;
/// The transformer's positional table covers 1024 encoder steps and the backbone divides the
/// width by 4, so wider lines are squeezed instead of failing.
const MAX_WIDTH: u32 = 4000;

/// Returns the resized width and the `3 * 32 * width` input values, or `None` for an empty image.
pub(super) fn line_tensor(line: &RgbImage) -> Option<(u32, Vec<f32>)> {
    if line.width() == 0 || line.height() == 0 {
        return None;
    }
    let width = ((f64::from(HEIGHT) * f64::from(line.width()) / f64::from(line.height())).round()
        as u32)
        .clamp(MIN_WIDTH, MAX_WIDTH);
    // Catmull-Rom is the bicubic kernel Pillow's `resize` uses.
    let resized = image::imageops::resize(line, width, HEIGHT, FilterType::CatmullRom);

    let plane = (width * HEIGHT) as usize;
    let mut values = vec![0.0_f32; 3 * plane];
    for (x, y, pixel) in resized.enumerate_pixels() {
        let offset = (y * width + x) as usize;
        for (channel, value) in pixel.0.into_iter().enumerate() {
            values[channel * plane + offset] = f32::from(value) / 255.0;
        }
    }
    Some((width, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn width_follows_the_aspect_ratio() {
        let line = RgbImage::from_pixel(300, 60, Rgb([255, 255, 255]));
        let (width, values) = line_tensor(&line).unwrap();
        assert_eq!(width, 160);
        assert_eq!(values.len(), 3 * 32 * 160);
        assert!(values.iter().all(|value| (*value - 1.0).abs() < 1e-3));
    }

    #[test]
    fn narrow_and_very_wide_lines_are_clamped() {
        let narrow = RgbImage::from_pixel(5, 100, Rgb([0, 0, 0]));
        assert_eq!(line_tensor(&narrow).unwrap().0, MIN_WIDTH);
        let wide = RgbImage::from_pixel(20_000, 40, Rgb([0, 0, 0]));
        assert_eq!(line_tensor(&wide).unwrap().0, MAX_WIDTH);
    }

    #[test]
    fn channels_are_planar_rgb() {
        let line = RgbImage::from_pixel(64, 32, Rgb([255, 0, 0]));
        let (width, values) = line_tensor(&line).unwrap();
        let plane = (width * HEIGHT) as usize;
        assert!(values[..plane].iter().all(|value| *value > 0.99));
        assert!(values[plane..].iter().all(|value| value.abs() < 0.01));
    }

    #[test]
    fn an_empty_image_has_no_tensor() {
        assert!(line_tensor(&RgbImage::new(0, 10)).is_none());
    }
}
