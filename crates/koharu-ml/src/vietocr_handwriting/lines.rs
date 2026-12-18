//! Splits a text-block crop into its text lines.
//!
//! VietOCR reads exactly one line, while Koharu hands over a whole text block. Lines are found
//! from the horizontal ink profile: Otsu separates ink from paper (ink is whichever class is the
//! minority), rows that carry ink form bands, and bands are then repaired:
//!
//! - Vietnamese tone marks float above their letters and often leave a blank row gap, so a band
//!   that is much shorter than the typical line is attached to the nearer neighbour instead of
//!   becoming a line of its own; a short band far from any neighbour is noise and is dropped.
//! - A band almost twice as tall as the typical line is two touching lines and is cut at the
//!   emptiest row near its middle.
//!
//! This replaces the text-line detector a full OCR engine would have. It assumes horizontal text.
//! A block whose lines all touch is read as one line, because no band can be compared against it.

use image::{GrayImage, RgbImage, imageops};

/// A block with more lines than this is almost certainly mis-detected.
const MAX_LINES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Band {
    start: usize,
    /// Exclusive.
    end: usize,
}

impl Band {
    fn height(self) -> usize {
        self.end - self.start
    }
}

/// Returns the lines of `crop` from top to bottom, each cut to its ink with a small margin. A
/// blank crop has no lines.
pub(super) fn split_lines(crop: &RgbImage) -> Vec<RgbImage> {
    let (width, height) = (crop.width() as usize, crop.height() as usize);
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let ink = ink_mask(&imageops::grayscale(crop));
    let profile = row_profile(&ink, width, height);
    let bands = ink_bands(&profile, (width / 150).max(2));
    if bands.is_empty() {
        return Vec::new();
    }
    let reference = reference_height(&bands);
    let bands = bands
        .into_iter()
        .fold(Vec::<Band>::new(), |mut merged, band| {
            match merged.last_mut() {
                Some(last) if band.start - last.end <= (reference / 4).max(1) => {
                    last.end = band.end;
                }
                _ => merged.push(band),
            }
            merged
        });
    let bands = attach_small_bands(bands, reference);
    let bands = bands
        .into_iter()
        .flat_map(|band| split_tall(band, &profile, reference))
        .take(MAX_LINES);

    let vertical_margin = (reference * 15 / 100).max(2);
    let horizontal_margin = (reference * 3 / 10).max(3);
    bands
        .filter_map(|band| {
            let (left, right) = column_extent(&ink, width, band)?;
            let top = band.start.saturating_sub(vertical_margin);
            let bottom = (band.end + vertical_margin).min(height);
            let left = left.saturating_sub(horizontal_margin);
            let right = (right + horizontal_margin).min(width);
            Some(
                imageops::crop_imm(
                    crop,
                    left as u32,
                    top as u32,
                    (right - left) as u32,
                    (bottom - top) as u32,
                )
                .to_image(),
            )
        })
        .collect()
}

/// Marks ink pixels: the minority side of the Otsu threshold.
fn ink_mask(gray: &GrayImage) -> Vec<bool> {
    let threshold = otsu(gray);
    let dark = gray.pixels().filter(|pixel| pixel.0[0] <= threshold).count();
    let ink_is_dark = dark * 2 <= gray.pixels().len();
    gray.pixels()
        .map(|pixel| (pixel.0[0] <= threshold) == ink_is_dark)
        .collect()
}

fn otsu(gray: &GrayImage) -> u8 {
    let mut histogram = [0_u64; 256];
    for pixel in gray.pixels() {
        histogram[usize::from(pixel.0[0])] += 1;
    }
    let total: u64 = histogram.iter().sum();
    let weighted_total: f64 = histogram
        .iter()
        .enumerate()
        .map(|(level, count)| level as f64 * *count as f64)
        .sum();

    let (mut background, mut background_sum) = (0_u64, 0.0_f64);
    let (mut best, mut best_variance) = (0_u8, -1.0_f64);
    for (level, count) in histogram.iter().enumerate() {
        background += count;
        if background == 0 {
            continue;
        }
        let foreground = total - background;
        if foreground == 0 {
            break;
        }
        background_sum += level as f64 * *count as f64;
        let background_mean = background_sum / background as f64;
        let foreground_mean = (weighted_total - background_sum) / foreground as f64;
        let variance =
            background as f64 * foreground as f64 * (background_mean - foreground_mean).powi(2);
        if variance > best_variance {
            best_variance = variance;
            best = level as u8;
        }
    }
    best
}

fn row_profile(ink: &[bool], width: usize, height: usize) -> Vec<usize> {
    (0..height)
        .map(|y| ink[y * width..(y + 1) * width].iter().filter(|ink| **ink).count())
        .collect()
}

/// Runs of rows holding at least `minimum` ink pixels.
fn ink_bands(profile: &[usize], minimum: usize) -> Vec<Band> {
    let mut bands = Vec::new();
    let mut start = None;
    for (y, count) in profile.iter().enumerate() {
        match (*count >= minimum, start) {
            (true, None) => start = Some(y),
            (false, Some(begin)) => {
                bands.push(Band { start: begin, end: y });
                start = None;
            }
            _ => {}
        }
    }
    if let Some(begin) = start {
        bands.push(Band {
            start: begin,
            end: profile.len(),
        });
    }
    bands
}

/// The typical line height: the median of the bands at least half as tall as the tallest one.
fn reference_height(bands: &[Band]) -> usize {
    let tallest = bands.iter().map(|band| band.height()).max().unwrap_or(0);
    let mut body = bands
        .iter()
        .map(|band| band.height())
        .filter(|height| height * 2 >= tallest)
        .collect::<Vec<_>>();
    body.sort_unstable();
    body[body.len() / 2]
}

/// Merges every band shorter than half a line into its nearer neighbour, or drops it when that
/// neighbour is more than half a line away.
fn attach_small_bands(mut bands: Vec<Band>, reference: usize) -> Vec<Band> {
    while let Some(index) = bands
        .iter()
        .position(|band| bands.len() > 1 && band.height() * 2 < reference)
    {
        let before = index
            .checked_sub(1)
            .map(|previous| bands[index].start - bands[previous].end);
        let after = bands
            .get(index + 1)
            .map(|next| next.start - bands[index].end);
        let small = bands.remove(index);
        let (gap, neighbour) = match (before, after) {
            (Some(before), Some(after)) if before < after => (before, index - 1),
            (Some(_), Some(after)) => (after, index),
            (Some(before), None) => (before, index - 1),
            (None, Some(after)) => (after, index),
            (None, None) => break,
        };
        if gap <= reference / 2 {
            let target = &mut bands[neighbour];
            target.start = target.start.min(small.start);
            target.end = target.end.max(small.end);
        }
    }
    bands
}

/// Cuts a band that is much taller than a line at the emptiest row around its middle, repeatedly.
fn split_tall(band: Band, profile: &[usize], reference: usize) -> Vec<Band> {
    let mut pending = vec![band];
    let mut lines = Vec::new();
    while let Some(band) = pending.pop() {
        if band.height() * 10 <= reference * 19 || band.height() < 8 {
            lines.push(band);
            continue;
        }
        let from = band.start + band.height() * 35 / 100;
        let to = band.start + band.height() * 65 / 100;
        let cut = (from..=to)
            .min_by_key(|row| profile[*row])
            .unwrap_or(band.start + band.height() / 2);
        pending.push(Band {
            start: cut,
            end: band.end,
        });
        pending.push(Band {
            start: band.start,
            end: cut,
        });
    }
    lines.sort_by_key(|band| band.start);
    lines
}

/// The first and one past the last column with ink inside `band`.
fn column_extent(ink: &[bool], width: usize, band: Band) -> Option<(usize, usize)> {
    let mut extent: Option<(usize, usize)> = None;
    for y in band.start..band.end {
        let row = &ink[y * width..(y + 1) * width];
        let first = row.iter().position(|ink| *ink);
        let last = row.iter().rposition(|ink| *ink);
        if let (Some(first), Some(last)) = (first, last) {
            extent = Some(match extent {
                Some((left, right)) => (left.min(first), right.max(last + 1)),
                None => (first, last + 1),
            });
        }
    }
    extent
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    const PAPER: Rgb<u8> = Rgb([245, 245, 240]);
    const INK: Rgb<u8> = Rgb([20, 20, 30]);

    fn page(width: u32, height: u32, strokes: &[(u32, u32, u32, u32)], ink: Rgb<u8>, paper: Rgb<u8>) -> RgbImage {
        let mut image = RgbImage::from_pixel(width, height, paper);
        for &(left, top, right, bottom) in strokes {
            for y in top..bottom {
                for x in left..right {
                    image.put_pixel(x, y, ink);
                }
            }
        }
        image
    }

    #[test]
    fn two_separated_lines_become_two_crops_in_order() {
        let image = page(400, 200, &[(30, 30, 370, 52), (60, 110, 330, 130)], INK, PAPER);
        let lines = split_lines(&image);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].width() > lines[1].width());
        // Each crop is its ink plus a margin, not the whole block.
        assert!(lines.iter().all(|line| line.height() < 40));
    }

    #[test]
    fn a_floating_tone_mark_stays_with_its_line() {
        // The mark sits 6 rows above the second line's body and 40 rows below the first line.
        let image = page(
            400,
            220,
            &[
                (30, 20, 370, 42),
                (200, 78, 208, 84),
                (30, 90, 370, 112),
            ],
            INK,
            PAPER,
        );
        let lines = split_lines(&image);
        assert_eq!(lines.len(), 2, "the mark must not become a line");
        assert!(lines[1].height() >= 112 - 78, "the mark is part of the second line");
    }

    #[test]
    fn isolated_specks_are_dropped() {
        let image = page(
            400,
            260,
            &[(30, 20, 370, 42), (100, 150, 104, 154), (30, 200, 370, 222)],
            INK,
            PAPER,
        );
        assert_eq!(split_lines(&image).len(), 2);
    }

    #[test]
    fn touching_lines_are_cut_apart() {
        let image = page(
            400,
            260,
            &[(30, 20, 370, 42), (30, 80, 370, 122), (30, 180, 370, 202)],
            INK,
            PAPER,
        );
        assert_eq!(split_lines(&image).len(), 4);
    }

    #[test]
    fn light_text_on_a_dark_background_is_found_too() {
        let image = page(400, 200, &[(30, 30, 370, 52), (60, 110, 330, 130)], PAPER, Rgb([15, 15, 20]));
        assert_eq!(split_lines(&image).len(), 2);
    }

    #[test]
    fn blank_and_empty_crops_have_no_lines() {
        assert!(split_lines(&RgbImage::from_pixel(120, 80, PAPER)).is_empty());
        assert!(split_lines(&RgbImage::new(0, 0)).is_empty());
    }

    #[test]
    fn a_single_line_is_returned_whole() {
        let image = page(300, 60, &[(10, 15, 290, 45)], INK, PAPER);
        let lines = split_lines(&image);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].width() >= 280);
    }
}
