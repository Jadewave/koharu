//! The characters of a work, as the vision model points them out on the pages.
//!
//! With every page a cloud model reads, it also lists the people it sees: who they are (a known
//! `id`, or a temporary one for somebody new), what they look like and where they stand on the
//! page. The pipeline cuts each of them out of the full-size page (`crop`); the portraits go
//! with the next requests, so that the model compares faces with faces, and the table of the
//! words of address is kept by character id instead of by whatever name a model made up.

use std::{collections::HashMap, sync::Arc};

use image::DynamicImage;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{address_book::AddressRow, backend::shrink_to};

/// The most characters the book keeps. The one seen longest ago is dropped first.
const MAX_ENTRIES: usize = 24;
/// The most characters listed in a request.
const MAX_LISTED: usize = 12;
/// The most portraits attached to a request.
pub(crate) const MAX_PORTRAITS: usize = 8;
/// The longest side of a portrait, in pixels.
const PORTRAIT_SIDE: u32 = 384;
/// The margin added around a box, as a fraction of its size.
const MARGIN: f32 = 0.06;
/// The smallest box accepted, on the 0-1000 scale of the page.
const MIN_SPAN: f32 = 30.0;
/// The smallest cut-out accepted, in pixels.
const MIN_PIXELS: u32 = 48;

/// A person the model saw on a page of an answer.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub(crate) struct Sighting {
    /// A known id (`C3`), or a temporary one (`N1`) for a person not known yet.
    pub(crate) id: String,
    pub(crate) name: String,
    /// Sex, age and look, in a few words.
    pub(crate) look: String,
    /// The page picture the person is on, from 1.
    pub(crate) page: usize,
    /// Left, top, right and bottom of the whole figure, from 0 to 1000 of the page.
    #[serde(rename = "box")]
    pub(crate) bounds: Vec<f32>,
}

/// A character of the book, as a request lists it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KnownCharacter {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) look: String,
    /// A cut-out of the character from a page, attached to the request.
    pub(crate) portrait: Option<Arc<DynamicImage>>,
}

struct Character {
    id: String,
    name: String,
    look: String,
    portrait: Option<Arc<DynamicImage>>,
    /// The pixels of the page the portrait was cut from: a larger one replaces a smaller one.
    area: u64,
    seen: u64,
}

#[derive(Default)]
pub(crate) struct CharacterBook {
    entries: Vec<Character>,
    next: usize,
    clock: u64,
}

impl CharacterBook {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.next = 0;
        self.clock = 0;
    }

    /// The id of the character `text` names (its id or its name), if the book has it.
    pub(crate) fn canonical(&self, text: &str) -> Option<String> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        self.entries
            .iter()
            .find(|entry| same(&entry.id, text))
            .or_else(|| {
                self.entries
                    .iter()
                    .find(|entry| !entry.name.is_empty() && same(&entry.name, text))
            })
            .map(|entry| entry.id.clone())
    }

    /// Enters what an answer listed. Returns where each person stands (with the id the book
    /// knows them by), and the ids the book gave to the temporary ones (`n1` -> `C4`).
    pub(crate) fn identify(
        &mut self,
        sightings: Vec<Sighting>,
    ) -> (Vec<Sighting>, HashMap<String, String>) {
        let mut placed = Vec::new();
        let mut renames = HashMap::new();
        for mut sighting in sightings {
            let given = sighting.id.trim().to_lowercase();
            let name = tidy(&sighting.name, 60);
            let look = tidy(&sighting.look, 120);
            let known = renames
                .get(&given)
                .cloned()
                .or_else(|| self.canonical(&given))
                .or_else(|| self.canonical(&name));
            self.clock += 1;
            let id = match known {
                Some(id) => id,
                None => {
                    if name.is_empty() && look.is_empty() {
                        continue;
                    }
                    self.next += 1;
                    let id = format!("C{}", self.next);
                    self.entries.push(Character {
                        id: id.clone(),
                        name: name.clone(),
                        look: look.clone(),
                        portrait: None,
                        area: 0,
                        seen: self.clock,
                    });
                    id
                }
            };
            if !given.is_empty() {
                renames.entry(given).or_insert_with(|| id.clone());
            }
            if let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) {
                if entry.name.is_empty() && !name.is_empty() {
                    entry.name = name;
                }
                if !look.is_empty() {
                    entry.look = look;
                }
                entry.seen = self.clock;
            }
            sighting.id = id;
            placed.push(sighting);
        }
        if self.entries.len() > MAX_ENTRIES {
            self.entries.sort_by_key(|entry| std::cmp::Reverse(entry.seen));
            self.entries.truncate(MAX_ENTRIES);
        }
        (placed, renames)
    }

    /// Keeps `portrait` for the character when it is larger than the one it has.
    pub(crate) fn set_portrait(&mut self, id: &str, portrait: Arc<DynamicImage>, area: u64) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) {
            if entry.portrait.is_none() || area > entry.area {
                entry.portrait = Some(portrait);
                entry.area = area;
            }
        }
    }

    /// The characters a request lists: the ones seen last first, the first few with portraits.
    pub(crate) fn known(&self) -> Vec<KnownCharacter> {
        let mut entries: Vec<&Character> = self.entries.iter().collect();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.seen));
        let mut with_portrait = 0;
        entries
            .into_iter()
            .take(MAX_LISTED)
            .map(|entry| {
                let portrait = entry
                    .portrait
                    .clone()
                    .filter(|_| with_portrait < MAX_PORTRAITS);
                with_portrait += usize::from(portrait.is_some());
                KnownCharacter {
                    id: entry.id.clone(),
                    name: entry.name.clone(),
                    look: entry.look.clone(),
                    portrait,
                }
            })
            .collect()
    }

    /// How the table of address shows an id: `C2 (Maya)`.
    pub(crate) fn label(&self, id: &str) -> String {
        match self.entries.iter().find(|entry| same(&entry.id, id)) {
            Some(entry) if !entry.name.is_empty() => format!("{} ({})", entry.id, entry.name),
            Some(entry) => entry.id.clone(),
            None => id.to_owned(),
        }
    }
}

/// Writes the ids the book gave over the temporary ones in the rows of address, and drops the
/// rows that name somebody the book does not know.
pub(crate) fn remap_rows(
    book: &CharacterBook,
    renames: &HashMap<String, String>,
    rows: Vec<AddressRow>,
) -> Vec<AddressRow> {
    let resolve = |text: &str| {
        renames
            .get(&text.trim().to_lowercase())
            .cloned()
            .or_else(|| book.canonical(text))
    };
    rows.into_iter()
        .filter_map(|mut row| {
            row.speaker = resolve(&row.speaker)?;
            row.listener = resolve(&row.listener)?;
            (row.speaker != row.listener).then_some(row)
        })
        .collect()
}

/// The `characters` of an answer. A person that cannot be read is left out.
pub(crate) fn sightings(answer: &Value) -> Vec<Sighting> {
    answer
        .get("characters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| serde_json::from_value(entry.clone()).ok())
        .collect()
}

/// The schema of the `characters` of an answer.
pub(crate) fn schema() -> Value {
    json!({
        "type": "array",
        "description": "The people shown on these pages, each once, with where they stand.",
        "items": {
            "type": "object",
            "properties": {
                "id": { "type": "string" },
                "name": { "type": "string" },
                "look": { "type": "string" },
                "page": { "type": "integer", "minimum": 1 },
                "box": {
                    "type": "array",
                    "items": { "type": "integer", "minimum": 0, "maximum": 1000 },
                    "minItems": 4,
                    "maxItems": 4
                }
            },
            "required": ["id", "name", "look", "page", "box"],
            "additionalProperties": false
        }
    })
}

/// What the model is asked to list in `characters`.
pub(crate) fn request_text() -> &'static str {
    "List in `characters` every person who speaks, is spoken to or is clearly shown on these pages, once each. `id` is the id of the known character (compare face, hair, clothes and build with the portraits and the `look` in the input), or a temporary id (`N1`, `N2`...) for a person who is not known yet; one person never gets two entries. `name` is the name the work gives them, else a short label such as 'girl with twin tails'. `look` is sex, age and look in a few words. `page` is the number of the page picture the person is on, counted from 1. `box` is [left, top, right, bottom] of the whole figure (the head down to at least the waist) as integers from 0 to 1000 of the picture's width and height, measured on the page picture; ignore the red outlines. Leave out a person you cannot box."
}

/// Cuts the figure in `bounds` out of `page`, with a margin, as a portrait. Also returns the
/// pixels of the cut-out before it was shrunk. None when the box is empty or too small.
pub(crate) fn crop(page: &Arc<DynamicImage>, bounds: &[f32]) -> Option<(Arc<DynamicImage>, u64)> {
    let [mut left, mut top, mut right, mut bottom] = <[f32; 4]>::try_from(bounds).ok()?;
    if ![left, top, right, bottom].iter().all(|value| value.is_finite()) {
        return None;
    }
    // A model that answers in fractions of the page instead of thousandths.
    if left.max(right).max(top).max(bottom) <= 1.0 {
        [left, top, right, bottom] = [left * 1000.0, top * 1000.0, right * 1000.0, bottom * 1000.0];
    }
    let (left, right) = (left.min(right).clamp(0.0, 1000.0), left.max(right).clamp(0.0, 1000.0));
    let (top, bottom) = (top.min(bottom).clamp(0.0, 1000.0), top.max(bottom).clamp(0.0, 1000.0));
    if right - left < MIN_SPAN || bottom - top < MIN_SPAN {
        return None;
    }
    let (width, height) = (page.width() as f32, page.height() as f32);
    let (margin_x, margin_y) = ((right - left) * MARGIN, (bottom - top) * MARGIN);
    let x0 = (((left - margin_x) / 1000.0 * width).floor().max(0.0)) as u32;
    let y0 = (((top - margin_y) / 1000.0 * height).floor().max(0.0)) as u32;
    let x1 = (((right + margin_x) / 1000.0 * width).ceil().min(width)) as u32;
    let y1 = (((bottom + margin_y) / 1000.0 * height).ceil().min(height)) as u32;
    let (cut_width, cut_height) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if cut_width < MIN_PIXELS || cut_height < MIN_PIXELS {
        return None;
    }
    let cut = Arc::new(page.crop_imm(x0, y0, cut_width, cut_height));
    let portrait = shrink_to(&cut, PORTRAIT_SIDE).ok()?;
    Some((portrait, u64::from(cut_width) * u64::from(cut_height)))
}

/// One line of at most `max` characters.
fn tidy(text: &str, max: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.chars().take(max).collect()
}

fn same(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GenericImageView, Rgba, RgbaImage};

    use super::*;

    fn sighting(id: &str, name: &str) -> Sighting {
        Sighting {
            id: id.into(),
            name: name.into(),
            look: "girl, teen".into(),
            page: 1,
            bounds: vec![100.0, 100.0, 400.0, 900.0],
        }
    }

    fn row(speaker: &str, listener: &str) -> AddressRow {
        AddressRow {
            speaker: speaker.into(),
            listener: listener.into(),
            me: "tớ".into(),
            you: "cậu".into(),
            changed: false,
        }
    }

    #[test]
    fn temporary_ids_become_book_ids_and_rows_follow() {
        let mut book = CharacterBook::default();
        let (placed, renames) =
            book.identify(vec![sighting("N1", "Maya"), sighting("N2", "Kuga")]);
        assert_eq!(placed[0].id, "C1");
        assert_eq!(placed[1].id, "C2");
        let rows = remap_rows(&book, &renames, vec![row("N1", "N2"), row("N1", "N9")]);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].speaker.as_str(), rows[0].listener.as_str()), ("C1", "C2"));
    }

    #[test]
    fn a_known_person_listed_as_new_is_not_added_twice() {
        let mut book = CharacterBook::default();
        book.identify(vec![sighting("N1", "Maya")]);
        let (placed, _) = book.identify(vec![sighting("N1", "maya"), sighting("c1", "")]);
        assert_eq!(placed[0].id, "C1");
        assert_eq!(placed[1].id, "C1");
        assert_eq!(book.known().len(), 1);
    }

    #[test]
    fn the_larger_portrait_wins_and_only_a_few_have_one() {
        let mut book = CharacterBook::default();
        let page = Arc::new(DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            600,
            800,
            Rgba([255, 255, 255, 255]),
        )));
        book.identify(vec![sighting("N1", "Maya")]);
        let (small, small_area) = crop(&page, &[100.0, 100.0, 300.0, 400.0]).unwrap();
        let (large, large_area) = crop(&page, &[0.0, 0.0, 900.0, 900.0]).unwrap();
        book.set_portrait("C1", small, small_area);
        book.set_portrait("C1", large.clone(), large_area);
        book.set_portrait("C1", crop(&page, &[100.0, 100.0, 300.0, 400.0]).unwrap().0, small_area);
        assert_eq!(book.known()[0].portrait.as_ref().unwrap().dimensions(), large.dimensions());
        let many = (0..12).map(|n| sighting(&format!("N{n}"), &format!("P{n}"))).collect();
        book.identify(many);
        for id in 1..=13 {
            let (portrait, area) = crop(&page, &[0.0, 0.0, 500.0, 500.0]).unwrap();
            book.set_portrait(&format!("C{id}"), portrait, area);
        }
        let known = book.known();
        assert_eq!(known.len(), MAX_LISTED);
        assert_eq!(known.iter().filter(|c| c.portrait.is_some()).count(), MAX_PORTRAITS);
    }

    #[test]
    fn crops_are_clamped_checked_and_shrunk() {
        let page = Arc::new(DynamicImage::ImageRgba8(RgbaImage::new(1000, 2000)));
        let (portrait, area) = crop(&page, &[500.0, 0.0, 100.0, 1200.0]).unwrap();
        assert!(portrait.width().max(portrait.height()) <= PORTRAIT_SIDE);
        assert!(area > 0);
        // Fractions of the page are read as such.
        assert!(crop(&page, &[0.1, 0.1, 0.5, 0.9]).is_some());
        assert!(crop(&page, &[10.0, 10.0, 20.0, 900.0]).is_none());
        assert!(crop(&page, &[1.0, 2.0, 3.0]).is_none());
        assert!(crop(&page, &[f32::NAN, 0.0, 500.0, 500.0]).is_none());
    }

    #[test]
    fn labels_and_answers() {
        let mut book = CharacterBook::default();
        book.identify(vec![sighting("N1", "Maya")]);
        assert_eq!(book.label("c1"), "C1 (Maya)");
        assert_eq!(book.label("X"), "X");
        let answer = json!({"characters": [
            {"id": "N1", "name": "Maya", "look": "girl", "page": 1, "box": [1, 2, 300, 400]}, 7
        ]});
        let read = sightings(&answer);
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].bounds, vec![1.0, 2.0, 300.0, 400.0]);
    }
}
