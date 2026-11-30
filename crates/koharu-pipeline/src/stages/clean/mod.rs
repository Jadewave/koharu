//! The page's clean-up: the scan redrawn without its lettering under a mask.
//! The fill tiers rebuild what they can from the paper around each lettering;
//! the inpainting model redraws the rest in windows, each holding its
//! lettering whole with its context, and never spanning two panels.
//!
//! The page's mask is read as blocks, one for each lettering: the mask under a
//! detected text box, and what no box holds, grouped by closeness. Each
//! block's balloon and panel are those that hold its centre.

mod flat;
mod telea;
mod tone;
mod windows;

use anyhow::{Result, ensure};
use image::{DynamicImage, GenericImageView as _, GrayImage, Luma, imageops};
use imageproc::{
    distance_transform::Norm,
    morphology::dilate,
    region_labelling::{Connectivity, connected_components},
};
use kurbo::{BezPath, ParamCurve as _};

use self::{
    flat::{Page, Place, Verdict},
    windows::{Region, Window},
};

/// How far past a text box its lettering's mask reaches, for the mask that
/// glyph outlines and the grown margin leave just outside it.
const SLACK: f32 = 8.0;
/// How far the mask no text box holds is dilated to group its pieces into
/// blocks.
const GROUP: u8 = 12;

/// A rectangle of the page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Rect {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Where the page's lettering sits: the boxes of its text, the polygons of
/// its balloons, and the boxes of its panels, in page pixels.
#[derive(Default)]
pub(super) struct Layout {
    /// The masks the page's lettering own, each over the rectangle it covers.
    pub(super) blocks: Vec<(Rect, GrayImage)>,
    /// The boxes of the text that has no mask of its own.
    pub(super) texts: Vec<[f32; 4]>,
    pub(super) balloons: Vec<Vec<(f32, f32)>>,
    pub(super) panels: Vec<[f32; 4]>,
}

/// A lettering's mask over the rectangle it covers, and where it sits.
struct Block {
    rect: Rect,
    mask: GrayImage,
    place: Place,
}

/// What `image` is with `mask`'s lettering redrawn: each block filled by the
/// first tier that can rebuild its paper, and the rest redrawn by `inference`
/// in windows no longer than `side` on a side.
pub(super) fn clean(
    image: &DynamicImage,
    mask: &GrayImage,
    layout: &Layout,
    side: u32,
    mut inference: impl FnMut(&DynamicImage, &GrayImage) -> Result<DynamicImage>,
) -> Result<DynamicImage> {
    ensure!(
        image.dimensions() == mask.dimensions(),
        "image and mask dimensions differ: image={:?}, mask={:?}",
        image.dimensions(),
        mask.dimensions()
    );
    let mut page = image.to_rgb8();
    let (width, height) = page.dimensions();
    let blocks = blocks(mask, layout);
    if blocks.is_empty() {
        return Ok(DynamicImage::ImageRgb8(page));
    }

    // The tiers, over the scan, each block read with every block's mask held out.
    let mut covered = GrayImage::new(width, height);
    for block in &blocks {
        stamp(&mut covered, block.rect, &block.mask);
    }
    let mut model_mask = GrayImage::new(width, height);
    let mut regions = Vec::new();
    {
        let _span = tracing::info_span!("fill", letterings = blocks.len()).entered();
        let mut tiers = Page::new(&mut page, &covered);
        for block in &blocks {
            match tiers.fill(block.rect, &block.mask, &block.place) {
                Verdict::Filled(fill) => tracing::debug!(?fill, "filled a lettering"),
                Verdict::Model(redrawn) => {
                    stamp(&mut model_mask, block.rect, &redrawn);
                    regions.push(Region {
                        rect: block.rect,
                        panel: block.place.panel,
                    });
                }
            }
        }
    }

    // The model, window by window.
    for window in windows::plan(&regions, width, height, side) {
        let Rect {
            x,
            y,
            width: across,
            height: down,
        } = window.rect;
        let (x, y) = (x as u32, y as u32);
        let cut = imageops::crop_imm(&model_mask, x, y, across, down).to_image();
        let own = own(&regions, &window, &cut);
        if own.pixels().all(|pixel| pixel.0[0] == 0) {
            continue;
        }
        let crop = imageops::crop_imm(&page, x, y, across, down).to_image();
        let redrawn = {
            let _span = tracing::info_span!("redraw", width = across, height = down).entered();
            inference(&DynamicImage::ImageRgb8(crop), &cut)?.to_rgb8()
        };
        ensure!(
            redrawn.dimensions() == (across, down),
            "the model redrew a {across}x{down} window as {:?}",
            redrawn.dimensions()
        );
        for (cx, cy, pixel) in own.enumerate_pixels() {
            if pixel.0[0] != 0 {
                page.put_pixel(x + cx, y + cy, *redrawn.get_pixel(cx, cy));
            }
        }
    }
    Ok(DynamicImage::ImageRgb8(page))
}

/// An edit of `window` back at its size, since the edit models draw on their own grid, and with
/// its colours matched to the window's away from `mask`.
pub(super) fn matched(
    edited: &DynamicImage,
    window: &DynamicImage,
    mask: &GrayImage,
) -> DynamicImage {
    let window = window.to_rgb8();
    let (width, height) = window.dimensions();
    let edited = edited.to_rgb8();
    let edited = if edited.dimensions() == (width, height) {
        edited
    } else {
        imageops::resize(&edited, width, height, imageops::FilterType::Lanczos3)
    };
    DynamicImage::ImageRgb8(tone::matched(&window, &edited, mask))
}

/// The part of `cut`, the page's mask in the window, inside the letterings
/// the window holds.
fn own(regions: &[Region], window: &Window, cut: &GrayImage) -> GrayImage {
    let (x, y) = (window.rect.x as u32, window.rect.y as u32);
    GrayImage::from_fn(cut.width(), cut.height(), |cx, cy| {
        let held = window
            .regions
            .iter()
            .any(|&region| inside(regions[region].rect, x + cx, y + cy));
        if held {
            *cut.get_pixel(cx, cy)
        } else {
            Luma([0])
        }
    })
}

/// The mask's blocks: each text box's mask, the smallest box holding a pixel
/// taking it, then the mask no box holds, grouped by closeness.
fn blocks(mask: &GrayImage, layout: &Layout) -> Vec<Block> {
    let (width, height) = mask.dimensions();
    let mut blocks = Vec::new();
    let mut taken = vec![false; width as usize * height as usize];

    // Each lettering's own mask, where the page's mask still holds it: a stroke a person erased
    // is no longer the block's.
    for (rect, own) in &layout.blocks {
        let pixels: Vec<(u32, u32)> = masked(*rect, own)
            .filter(|&(x, y)| {
                x < width
                    && y < height
                    && mask.get_pixel(x, y).0[0] != 0
                    && !taken[(y * width + x) as usize]
            })
            .collect();
        for &(x, y) in &pixels {
            taken[(y * width + x) as usize] = true;
        }
        if let Some(block) = block(&pixels, layout) {
            blocks.push(block);
        }
    }

    // The text with no mask of its own: the smallest box holding a pixel takes it.
    let mut owner: Vec<Option<u32>> = vec![None; taken.len()];
    // Larger boxes first, so that the smaller one a pixel lies in claims it last.
    let mut order: Vec<usize> = (0..layout.texts.len()).collect();
    let area = |[left, top, right, bottom]: [f32; 4]| (right - left) * (bottom - top);
    order.sort_by(|&a, &b| area(layout.texts[b]).total_cmp(&area(layout.texts[a])));
    for index in order {
        let [left, top, right, bottom] = layout.texts[index];
        let x0 = (left - SLACK).floor().clamp(0.0, width as f32) as u32;
        let y0 = (top - SLACK).floor().clamp(0.0, height as f32) as u32;
        let x1 = (right + SLACK).ceil().clamp(0.0, width as f32) as u32;
        let y1 = (bottom + SLACK).ceil().clamp(0.0, height as f32) as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                if mask.get_pixel(x, y).0[0] != 0 && !taken[(y * width + x) as usize] {
                    owner[(y * width + x) as usize] = Some(index as u32);
                }
            }
        }
    }

    let mut owned: Vec<Vec<(u32, u32)>> = vec![Vec::new(); layout.texts.len()];
    for (at, owner) in owner.iter().enumerate() {
        if let Some(index) = owner {
            owned[*index as usize].push((at as u32 % width, at as u32 / width));
            taken[at] = true;
        }
    }
    for pixels in &owned {
        if let Some(block) = block(pixels, layout) {
            blocks.push(block);
        }
    }

    // What no text box holds, such as a stroke painted by hand.
    let mut rest = GrayImage::new(width, height);
    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel.0[0] != 0 && !taken[(y * width + x) as usize] {
            rest.put_pixel(x, y, Luma([u8::MAX]));
        }
    }
    if rest.pixels().any(|pixel| pixel.0[0] != 0) {
        let grouped = dilate(&rest, Norm::LInf, GROUP);
        let labels = connected_components(&grouped, Connectivity::Eight, Luma([0u8]));
        let mut groups: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = Default::default();
        for (x, y, pixel) in rest.enumerate_pixels() {
            if pixel.0[0] != 0 {
                groups
                    .entry(labels.get_pixel(x, y).0[0])
                    .or_default()
                    .push((x, y));
            }
        }
        for pixels in groups.values() {
            if let Some(block) = block(pixels, layout) {
                blocks.push(block);
            }
        }
    }
    blocks
}

/// The block that `pixels` of the page make, or `None` without any.
fn block(pixels: &[(u32, u32)], layout: &Layout) -> Option<Block> {
    let (mut left, mut top) = (u32::MAX, u32::MAX);
    let (mut right, mut bottom) = (0, 0);
    for &(x, y) in pixels {
        left = left.min(x);
        top = top.min(y);
        right = right.max(x + 1);
        bottom = bottom.max(y + 1);
    }
    if pixels.is_empty() {
        return None;
    }
    let rect = Rect {
        x: left as i32,
        y: top as i32,
        width: right - left,
        height: bottom - top,
    };
    let mut mask = GrayImage::new(rect.width, rect.height);
    for &(x, y) in pixels {
        mask.put_pixel(x - left, y - top, Luma([u8::MAX]));
    }
    let centre = ((left + right) as f32 / 2.0, (top + bottom) as f32 / 2.0);
    Some(Block {
        rect,
        mask,
        place: place(centre, layout),
    })
}

/// The balloon and panel, the smallest of each, that hold `centre`.
fn place(centre: (f32, f32), layout: &Layout) -> Place {
    let balloon = layout
        .balloons
        .iter()
        .filter(|polygon| contains(polygon, centre))
        .min_by(|a, b| polygon_area(a).total_cmp(&polygon_area(b)))
        .map(|polygon| {
            let mut outline = BezPath::new();
            for (at, &(x, y)) in polygon.iter().enumerate() {
                match at {
                    0 => outline.move_to((f64::from(x), f64::from(y))),
                    _ => outline.line_to((f64::from(x), f64::from(y))),
                }
            }
            outline.close_path();
            outline
        });
    let panel = layout
        .panels
        .iter()
        .filter(|[left, top, right, bottom]| {
            (*left..=*right).contains(&centre.0) && (*top..=*bottom).contains(&centre.1)
        })
        .min_by(|a, b| ((a[2] - a[0]) * (a[3] - a[1])).total_cmp(&((b[2] - b[0]) * (b[3] - b[1]))))
        .map(|[left, top, right, bottom]| {
            let covering = kurbo::Rect::new(
                f64::from(*left),
                f64::from(*top),
                f64::from(*right),
                f64::from(*bottom),
            );
            Rect {
                x: covering.x0.floor().max(0.0) as i32,
                y: covering.y0.floor().max(0.0) as i32,
                width: covering.width().ceil().max(1.0) as u32,
                height: covering.height().ceil().max(1.0) as u32,
            }
        });
    Place { balloon, panel }
}

/// Whether `polygon` holds `point`, by the even-odd rule.
fn contains(polygon: &[(f32, f32)], (x, y): (f32, f32)) -> bool {
    let mut held = false;
    let mut previous = polygon.len().saturating_sub(1);
    for (at, &(x1, y1)) in polygon.iter().enumerate() {
        let (x0, y0) = polygon[previous];
        if (y1 > y) != (y0 > y) && x < (x0 - x1) * (y - y1) / (y0 - y1) + x1 {
            held = !held;
        }
        previous = at;
    }
    held
}

fn polygon_area(polygon: &[(f32, f32)]) -> f32 {
    let mut twice = 0.0;
    let mut previous = polygon.len().saturating_sub(1);
    for (at, &(x1, y1)) in polygon.iter().enumerate() {
        let (x0, y0) = polygon[previous];
        twice += x0 * y1 - x1 * y0;
        previous = at;
    }
    twice.abs() / 2.0
}

/// `mask`, over `rect`, set on the page-sized `page`.
fn stamp(page: &mut GrayImage, rect: Rect, mask: &GrayImage) {
    for (x, y) in masked(rect, mask) {
        page.put_pixel(x, y, Luma([u8::MAX]));
    }
}

/// The page pixels `mask`, over `rect`, sets.
fn masked(rect: Rect, mask: &GrayImage) -> impl Iterator<Item = (u32, u32)> + '_ {
    let (x0, y0) = (rect.x as u32, rect.y as u32);
    mask.enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0[0] != 0)
        .map(move |(x, y, _)| (x0 + x, y0 + y))
}

/// Whether the page pixel at `x`, `y` is in `rect`.
fn inside(rect: Rect, x: u32, y: u32) -> bool {
    let (x, y) = (i64::from(x), i64::from(y));
    (i64::from(rect.x)..i64::from(rect.x) + i64::from(rect.width)).contains(&x)
        && (i64::from(rect.y)..i64::from(rect.y) + i64::from(rect.height)).contains(&y)
}

/// The pixels of `rect` whose centres `outline` holds, as `Shape::contains`
/// tells them, a row at a time.
pub(crate) fn held(outline: &BezPath, rect: Rect) -> GrayImage {
    let mut lines = BezPath::new();
    kurbo::flatten(outline, 0.1, |element| lines.push(element));
    // Where the outline crosses each row's middle, and which way.
    let mut crossings = vec![Vec::new(); rect.height as usize];
    let row = |y: f64| (y - f64::from(rect.y) - 0.5).ceil().max(0.0) as usize;
    for line in lines.segments() {
        let (start, end) = (line.start(), line.end());
        let (top, bottom, way) = match start.y < end.y {
            true => (start, end, 1),
            false => (end, start, -1),
        };
        for at in row(top.y)..row(bottom.y).min(crossings.len()) {
            let y = f64::from(rect.y) + at as f64 + 0.5;
            let x = top.x + (bottom.x - top.x) * (y - top.y) / (bottom.y - top.y);
            crossings[at].push((x - f64::from(rect.x), way));
        }
    }
    let mut pixels = GrayImage::new(rect.width, rect.height);
    for (y, crossings) in crossings.iter_mut().enumerate() {
        crossings.sort_by(|(left, _), (right, _)| left.total_cmp(right));
        let mut winding = 0;
        for pair in crossings.windows(2) {
            winding += pair[0].1;
            if winding != 0 {
                let column = |x: f64| ((x - 0.5).ceil().max(0.0) as u32).min(rect.width);
                for x in column(pair[0].0)..column(pair[1].0) {
                    pixels.put_pixel(x, y as u32, Luma([255]));
                }
            }
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;

    fn paper(width: u32, height: u32) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([250, 250, 250])))
    }

    fn lettered(image: &mut DynamicImage, mask: &mut GrayImage, rect: [u32; 4]) {
        let [x0, y0, x1, y1] = rect;
        let rgb = image.as_mut_rgb8().unwrap();
        for y in y0..y1 {
            for x in x0..x1 {
                rgb.put_pixel(x, y, Rgb([10, 10, 10]));
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }

    #[test]
    fn each_text_box_takes_its_own_mask() {
        let mut image = paper(200, 100);
        let mut mask = GrayImage::new(200, 100);
        lettered(&mut image, &mut mask, [10, 10, 30, 30]);
        lettered(&mut image, &mut mask, [100, 40, 120, 60]);
        let layout = Layout {
            texts: vec![[8.0, 8.0, 32.0, 32.0], [98.0, 38.0, 122.0, 62.0]],
            ..Layout::default()
        };
        let blocks = blocks(&mask, &layout);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0].rect,
            Rect {
                x: 10,
                y: 10,
                width: 20,
                height: 20
            }
        );
        assert_eq!(
            blocks[1].rect,
            Rect {
                x: 100,
                y: 40,
                width: 20,
                height: 20
            }
        );
    }

    #[test]
    fn a_lettering_with_its_own_mask_is_its_block_where_the_page_mask_still_holds_it() {
        let mut image = paper(200, 100);
        let mut mask = GrayImage::new(200, 100);
        lettered(&mut image, &mut mask, [10, 10, 30, 30]);
        // A stroke painted by hand, far from any lettering.
        lettered(&mut image, &mut mask, [150, 70, 154, 74]);
        // The lettering's own mask is wider than what the page's mask still holds of it: a column
        // of it was erased.
        let own = GrayImage::from_pixel(24, 24, Luma([255]));
        for y in 10..30 {
            mask.put_pixel(29, y, Luma([0]));
        }
        let layout = Layout {
            blocks: vec![(
                Rect {
                    x: 8,
                    y: 8,
                    width: 24,
                    height: 24,
                },
                own,
            )],
            ..Layout::default()
        };
        let blocks = blocks(&mask, &layout);
        assert_eq!(blocks.len(), 2);
        // Its block is the mask the page still holds, nothing past it.
        assert_eq!(
            blocks[0].rect,
            Rect {
                x: 10,
                y: 10,
                width: 19,
                height: 20
            }
        );
        assert_eq!(
            blocks[1].rect,
            Rect {
                x: 150,
                y: 70,
                width: 4,
                height: 4
            }
        );
    }

    #[test]
    fn a_stroke_no_text_box_holds_is_a_block_and_close_strokes_group() {
        let mut image = paper(200, 100);
        let mut mask = GrayImage::new(200, 100);
        lettered(&mut image, &mut mask, [10, 10, 14, 14]);
        lettered(&mut image, &mut mask, [20, 10, 24, 14]);
        lettered(&mut image, &mut mask, [150, 70, 154, 74]);
        let blocks = blocks(&mask, &Layout::default());
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn a_block_sits_in_the_smallest_balloon_and_panel_that_hold_its_centre() {
        let layout = Layout {
            balloons: vec![
                vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)],
                vec![(20.0, 20.0), (60.0, 20.0), (60.0, 60.0), (20.0, 60.0)],
            ],
            panels: vec![[0.0, 0.0, 200.0, 200.0], [10.0, 10.0, 90.0, 90.0]],
            ..Layout::default()
        };
        let place = place((40.0, 40.0), &layout);
        let panel = place.panel.unwrap();
        assert_eq!(
            (panel.x, panel.y, panel.width, panel.height),
            (10, 10, 80, 80)
        );
        let balloon = place.balloon.unwrap();
        let bounds = kurbo::Shape::bounding_box(&balloon);
        assert_eq!((bounds.x0, bounds.x1), (20.0, 60.0));
        assert!(place_none((300.0, 300.0), &layout));
    }

    fn place_none(centre: (f32, f32), layout: &Layout) -> bool {
        let place = place(centre, layout);
        place.balloon.is_none() && place.panel.is_none()
    }

    #[test]
    fn lettering_on_plain_paper_is_filled_without_the_model() {
        let mut image = paper(200, 100);
        let mut mask = GrayImage::new(200, 100);
        lettered(&mut image, &mut mask, [60, 30, 90, 50]);
        let layout = Layout {
            texts: vec![[58.0, 28.0, 92.0, 52.0]],
            ..Layout::default()
        };
        let cleaned = clean(&image, &mask, &layout, u32::MAX, |_, _| {
            anyhow::bail!("plain paper needs no model")
        })
        .unwrap()
        .to_rgb8();
        for y in 30..50 {
            for x in 60..90 {
                assert_eq!(cleaned.get_pixel(x, y).0, [250, 250, 250]);
            }
        }
    }

    #[test]
    fn lettering_on_art_is_redrawn_by_the_model_under_its_mask_only() {
        // Stripes the tiers can't rebuild.
        let mut image = DynamicImage::ImageRgb8(RgbImage::from_fn(300, 300, |x, _| {
            if (x / 3) % 2 == 0 {
                Rgb([20, 20, 20])
            } else {
                Rgb([235, 235, 235])
            }
        }));
        let mut mask = GrayImage::new(300, 300);
        lettered(&mut image, &mut mask, [140, 140, 160, 160]);
        let layout = Layout {
            texts: vec![[138.0, 138.0, 162.0, 162.0]],
            ..Layout::default()
        };
        let before = image.to_rgb8();
        let mut calls = 0;
        let cleaned = clean(&image, &mask, &layout, u32::MAX, |window, cut| {
            calls += 1;
            assert_eq!(window.dimensions(), cut.dimensions());
            Ok(DynamicImage::ImageRgb8(RgbImage::from_pixel(
                window.width(),
                window.height(),
                Rgb([1, 2, 3]),
            )))
        })
        .unwrap()
        .to_rgb8();
        assert_eq!(calls, 1);
        assert_eq!(cleaned.get_pixel(150, 150).0, [1, 2, 3]);
        // Away from the mask the page is as it was.
        assert_eq!(cleaned.get_pixel(10, 10), before.get_pixel(10, 10));
        assert_eq!(cleaned.get_pixel(139, 150), before.get_pixel(139, 150));
    }
}
