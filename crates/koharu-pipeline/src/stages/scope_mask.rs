//! Keeps, in the mask the inpainting stage erases, only the kinds of text the user chose.
//!
//! The page-wide text mask does not say which text each pixel belongs to, so the pixels are
//! assigned through the regions the detector found, each a dialogue, a free text or a sound
//! effect.
//!
//! - A pixel stays when it is within `REACH` pixels of a region of a chosen kind (the mask is
//!   a little wider than the region it comes from) and is not inside a region of another kind.
//! - Where a chosen and another region overlap, the pixel goes to the chosen one.
//! - A pixel far from every region of a chosen kind goes: it is not known to be that text.

use image::GrayImage;
#[cfg(test)]
use image::Luma;

use crate::InpaintScope;

/// How far a mask pixel may lie outside the outline of its region and still belong to it: the
/// detector's mask is grown a little past the glyphs, and the text mask completion reaches past
/// the box.
const REACH: i64 = 24;

/// What a region's lettering is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextKind {
    Dialogue,
    FreeText,
    SoundEffect,
}

/// The kind of a lettering: its role decides, so a role the user changed in the editor counts;
/// without one it is dialogue when its region lies inside a speech balloon.
pub(super) fn text_kind(role: Option<&str>, inside_balloon: bool) -> TextKind {
    match role {
        Some("dev.koharu.text.sound-effect") => TextKind::SoundEffect,
        Some("dev.koharu.text.dialogue") => TextKind::Dialogue,
        Some("dev.koharu.text.free-text") => TextKind::FreeText,
        _ if inside_balloon => TextKind::Dialogue,
        _ => TextKind::FreeText,
    }
}

impl TextKind {
    /// Whether `scope` covers this kind: the text the run erases, and sends to be translated.
    pub(super) fn in_scope(self, scope: InpaintScope) -> bool {
        let bit = match self {
            Self::Dialogue => InpaintScope::DIALOGUE_BIT,
            Self::FreeText => InpaintScope::FREE_TEXT_BIT,
            // Only `All` covers sound effects.
            Self::SoundEffect => return scope == InpaintScope::All,
        };
        scope == InpaintScope::All || scope.bits() & bit != 0
    }
}

/// A text region of the page.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct TextArea {
    /// The outline, in page pixels.
    pub(super) polygon: Vec<(f32, f32)>,
    pub(super) kind: TextKind,
}

impl TextArea {
    fn wanted(&self, scope: InpaintScope) -> bool {
        self.kind.in_scope(scope)
    }

    fn bounds(&self) -> Option<[f32; 4]> {
        let mut bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for &(x, y) in &self.polygon {
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
        }
        (bounds[0] <= bounds[2] && bounds[1] <= bounds[3]).then_some(bounds)
    }
}

/// Clears from `mask` the pixels that are not text of the kind `scope` names. `All` changes
/// nothing. Returns how many pixels were cleared.
pub(super) fn restrict(mask: &mut GrayImage, texts: &[TextArea], scope: InpaintScope) -> usize {
    if scope == InpaintScope::All {
        return 0;
    }
    let (width, height) = mask.dimensions();
    let mut near_wanted = GrayImage::new(width, height);
    let mut wanted = GrayImage::new(width, height);
    let mut other = GrayImage::new(width, height);
    for text in texts {
        let Some(bounds) = text.bounds() else {
            continue;
        };
        if text.wanted(scope) {
            fill_rect(&mut near_wanted, bounds, REACH);
            fill_polygon(&mut wanted, text, bounds);
        } else {
            fill_polygon(&mut other, text, bounds);
        }
    }
    let mut cleared = 0;
    let keep = near_wanted.as_raw();
    let wanted = wanted.as_raw();
    let other = other.as_raw();
    for (index, pixel) in mask.iter_mut().enumerate() {
        if *pixel == 0 {
            continue;
        }
        let stays = keep[index] != 0 && !(other[index] != 0 && wanted[index] == 0);
        if !stays {
            *pixel = 0;
            cleared += 1;
        }
    }
    cleared
}

fn fill_rect(target: &mut GrayImage, [left, top, right, bottom]: [f32; 4], margin: i64) {
    let (width, height) = target.dimensions();
    let clamp = |value: i64, limit: u32| value.clamp(0, i64::from(limit)) as u32;
    let x0 = clamp(left.floor() as i64 - margin, width);
    let y0 = clamp(top.floor() as i64 - margin, height);
    let x1 = clamp(right.ceil() as i64 + margin + 1, width);
    let y1 = clamp(bottom.ceil() as i64 + margin + 1, height);
    for y in y0..y1 {
        let row = (y * width) as usize;
        let raw: &mut [u8] = target;
        raw[row + x0 as usize..row + x1 as usize].fill(u8::MAX);
    }
}

/// Fills the outline with an even-odd scanline fill; an outline with fewer than three corners
/// is filled as its bounding box.
fn fill_polygon(target: &mut GrayImage, text: &TextArea, bounds: [f32; 4]) {
    let points = &text.polygon;
    if points.len() < 3 {
        fill_rect(target, bounds, 0);
        return;
    }
    let (width, height) = target.dimensions();
    let top = (bounds[1].floor() as i64).clamp(0, i64::from(height) - 1);
    let bottom = (bounds[3].ceil() as i64).clamp(0, i64::from(height) - 1);
    let mut crossings = Vec::with_capacity(points.len());
    for y in top..=bottom {
        let line = y as f32 + 0.5;
        crossings.clear();
        for (index, &(x0, y0)) in points.iter().enumerate() {
            let (x1, y1) = points[(index + 1) % points.len()];
            if (y0 <= line) != (y1 <= line) {
                crossings.push(x0 + (line - y0) / (y1 - y0) * (x1 - x0));
            }
        }
        crossings.sort_by(f32::total_cmp);
        for pair in crossings.chunks_exact(2) {
            let from = (pair[0].round() as i64).clamp(0, i64::from(width));
            let to = (pair[1].round() as i64).clamp(0, i64::from(width));
            let row = (y as u32 * width) as usize;
            if to > from {
                let raw: &mut [u8] = target;
                raw[row + from as usize..row + to as usize].fill(u8::MAX);
            }
        }
    }
    // A polygon thinner than a pixel leaves no scanline: it still marks its own bounding box.
    if bounds[3] - bounds[1] < 1.0 || bounds[2] - bounds[0] < 1.0 {
        fill_rect(target, bounds, 0);
    }
}

/// Whether `mask` holds any pixel to erase.
#[cfg(test)]
fn is_empty(mask: &GrayImage) -> bool {
    mask.pixels().all(|pixel| *pixel == Luma([0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(left: f32, top: f32, size: f32, kind: TextKind) -> TextArea {
        TextArea {
            polygon: vec![
                (left, top),
                (left + size, top),
                (left + size, top + size),
                (left, top + size),
            ],
            kind,
        }
    }

    fn full(width: u32, height: u32) -> GrayImage {
        GrayImage::from_pixel(width, height, Luma([255]))
    }

    fn set(mask: &GrayImage, x: u32, y: u32) -> bool {
        mask.get_pixel(x, y)[0] != 0
    }

    // A balloon text at 100..140 and a free text at 300..340, both with mask pixels.
    fn page() -> (GrayImage, Vec<TextArea>) {
        let mut mask = GrayImage::new(500, 500);
        for (left, top) in [(100, 100), (300, 300)] {
            for y in top..top + 40 {
                for x in left..left + 40 {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
        }
        let texts = vec![square(100.0, 100.0, 40.0, TextKind::Dialogue),
            square(300.0, 300.0, 40.0, TextKind::FreeText)];
        (mask, texts)
    }

    #[test]
    fn a_line_is_sent_to_translation_exactly_when_its_kind_is_erased() {
        use InpaintScope::{All, Dialogue, FreeText, NoSfx};
        for (kind, covered) in [
            (TextKind::Dialogue, vec![All, NoSfx, Dialogue]),
            (TextKind::FreeText, vec![All, NoSfx, FreeText]),
            (TextKind::SoundEffect, vec![All]),
        ] {
            for scope in [All, NoSfx, Dialogue, FreeText] {
                assert_eq!(kind.in_scope(scope), covered.contains(&scope), "{kind:?} {scope:?}");
            }
        }
    }

    #[test]
    fn the_role_decides_the_kind_before_the_balloon_does() {
        assert_eq!(text_kind(Some("dev.koharu.text.free-text"), true), TextKind::FreeText);
        assert_eq!(text_kind(Some("dev.koharu.text.dialogue"), false), TextKind::Dialogue);
        assert_eq!(text_kind(Some("dev.koharu.text.sound-effect"), true), TextKind::SoundEffect);
        assert_eq!(text_kind(None, true), TextKind::Dialogue);
        assert_eq!(text_kind(None, false), TextKind::FreeText);
    }

    #[test]
    fn all_changes_nothing() {
        let (mut mask, texts) = page();
        let before = mask.clone();
        assert_eq!(restrict(&mut mask, &texts, InpaintScope::All), 0);
        assert_eq!(mask, before);
    }

    #[test]
    fn dialogue_keeps_only_the_text_inside_a_balloon() {
        let (mut mask, texts) = page();
        let cleared = restrict(&mut mask, &texts, InpaintScope::Dialogue);
        assert_eq!(cleared, 40 * 40);
        assert!(set(&mask, 120, 120));
        assert!(!set(&mask, 320, 320));
    }

    #[test]
    fn free_text_keeps_only_the_text_outside_a_balloon() {
        let (mut mask, texts) = page();
        restrict(&mut mask, &texts, InpaintScope::FreeText);
        assert!(!set(&mask, 120, 120));
        assert!(set(&mask, 320, 320));
    }

    #[test]
    fn only_all_erases_sound_effects() {
        let (mask, mut texts) = page();
        texts[1].kind = TextKind::SoundEffect;
        for scope in [InpaintScope::NoSfx, InpaintScope::Dialogue, InpaintScope::FreeText] {
            let mut narrowed = mask.clone();
            restrict(&mut narrowed, &texts, scope);
            assert!(!set(&narrowed, 320, 320), "{scope:?}");
        }
        let mut all = mask.clone();
        restrict(&mut all, &texts, InpaintScope::All);
        assert!(set(&all, 320, 320));
    }

    #[test]
    fn no_sfx_erases_dialogue_and_free_text() {
        let (mut mask, texts) = page();
        restrict(&mut mask, &texts, InpaintScope::NoSfx);
        assert!(set(&mask, 120, 120) && set(&mask, 320, 320));
    }

    #[test]
    fn mask_pixels_just_outside_the_outline_stay_with_their_region() {
        let (mut mask, texts) = page();
        mask.put_pixel(95, 120, Luma([255])); // 5 px left of the balloon text
        restrict(&mut mask, &texts, InpaintScope::Dialogue);
        assert!(set(&mask, 95, 120));
    }

    #[test]
    fn a_pixel_far_from_every_region_of_the_kind_is_cleared() {
        let (mut mask, texts) = page();
        mask.put_pixel(450, 50, Luma([255]));
        restrict(&mut mask, &texts, InpaintScope::Dialogue);
        assert!(!set(&mask, 450, 50));
        restrict(&mut full(500, 500), &texts, InpaintScope::FreeText);
    }

    #[test]
    fn where_two_kinds_overlap_the_chosen_kind_wins() {
        let mut mask = GrayImage::new(200, 200);
        for y in 50..110 {
            for x in 50..110 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // The free text covers 50..100 and the balloon text 80..110: they share 80..100.
        let texts = vec![square(50.0, 50.0, 50.0, TextKind::FreeText),
            square(80.0, 80.0, 30.0, TextKind::Dialogue)];
        let mut dialogue = mask.clone();
        restrict(&mut dialogue, &texts, InpaintScope::Dialogue);
        assert!(set(&dialogue, 90, 90), "overlap goes to dialogue");
        assert!(!set(&dialogue, 60, 60), "free text only is cleared");
        let mut free = mask.clone();
        restrict(&mut free, &texts, InpaintScope::FreeText);
        assert!(set(&free, 90, 90), "overlap goes to free text");
        assert!(!set(&free, 105, 105), "dialogue only is cleared");
    }

    #[test]
    fn a_page_without_text_regions_is_left_empty_by_a_narrowed_scope() {
        let mut mask = full(50, 50);
        restrict(&mut mask, &[], InpaintScope::Dialogue);
        assert!(is_empty(&mask));
    }

    #[test]
    fn a_degenerate_or_non_finite_outline_does_not_panic() {
        let mut mask = full(50, 50);
        let texts = vec![
            TextArea { polygon: vec![(10.0, 10.0)], kind: TextKind::Dialogue },
            TextArea { polygon: vec![(f32::NAN, 1.0), (2.0, 3.0), (4.0, 9.0)], kind: TextKind::Dialogue },
            TextArea { polygon: vec![(500.0, 500.0), (600.0, 500.0), (600.0, 600.0)], kind: TextKind::Dialogue },
            TextArea { polygon: Vec::new(), kind: TextKind::FreeText },
        ];
        restrict(&mut mask, &texts, InpaintScope::Dialogue);
        restrict(&mut mask, &texts, InpaintScope::FreeText);
    }

    #[test]
    fn a_triangle_is_filled_as_a_triangle() {
        let mut target = GrayImage::new(100, 100);
        let text = TextArea {
            polygon: vec![(10.0, 10.0), (90.0, 10.0), (10.0, 90.0)],
            kind: TextKind::Dialogue,
        };
        let bounds = text.bounds().unwrap();
        fill_polygon(&mut target, &text, bounds);
        assert!(set(&target, 20, 20));
        assert!(!set(&target, 80, 80));
    }
}
