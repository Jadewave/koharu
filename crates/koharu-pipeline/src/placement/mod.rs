//! Where a page's translations go and how large they're lettered. A frame is its room, simplified,
//! so a later edit of the balloon leaves it as is.
//!
//! This is Koharu's placement over a plain page: the balloons, panels and blocks it reads are
//! `model`'s, and what it writes is each text in its place.

mod free;
mod model;
mod room;
mod simplify;
mod size;

use std::collections::HashMap;

use anyhow::Result;
use icu_locale_core::{LanguageIdentifier, subtags::language};
use koharu_renderer::typeset::{
    Align, Anchor, Bounds, Direction, Fit, Frame, Path, PathFit, Rgba, Text,
};
use koharu_scene::EntityId;
use kurbo::{Affine, BezPath, Rect, Shape as _};
use rayon::prelude::*;

pub use self::model::{Block, Page, Role};

/// A text of the page, its translation in the room it has.
struct Lettering<'p> {
    /// The families a text is laid out in beyond its own.
    families: &'p [String],
    page: &'p Page,
    id: EntityId,
    block: &'p Block,
    /// The balloon it's in.
    balloon: Option<usize>,
    text: Text,
    /// The widest box it may take outside a balloon.
    widest: Option<Rect>,
}

/// Each of `translated`, blocks of `page` and their new wordings, placed: in its room in its
/// balloon, the share of the outline its source's box gets beside the other texts standing in the
/// balloon, or in its source's frame when it's free or a sound effect. It fills its frame at every
/// render, centred on the frame's block axis, its lines centred, as a Western balloon's are
/// lettered, or in Japanese and Chinese started together at the top or the left, as JLREQ aligns a
/// line to its head. A text that would draw smaller than the page's size, which every text of the
/// page has a say in, is brought up to it, and a sound effect to its source's size when that's
/// smaller; a balloon's text its room can't hold near that size keeps it, running past the room.
/// Then whatever may move, a free text, a sound effect, or a text running past its balloon, shrinks
/// as far as keeps it off the others' letters.
pub fn place(
    page: &Page,
    translated: &[(EntityId, String)],
    target: &LanguageIdentifier,
    families: &[String],
) -> Result<Vec<(EntityId, Text)>> {
    let words: HashMap<EntityId, &str> = translated
        .iter()
        .map(|(id, words)| (*id, words.as_str()))
        .collect();
    let source = size::median(
        page.blocks
            .iter()
            .filter(|block| block.role == Role::Text)
            .filter_map(|block| block.source.style.chars.size)
            .collect(),
    );
    // A balloon's room split is a flood over its pixels, run for each of its texts, so the texts
    // are placed in parallel.
    let mut letterings = page
        .blocks
        .par_iter()
        .enumerate()
        .filter(|(_, block)| words.contains_key(&block.id))
        .map(|(index, block)| {
            let text = translation(block, words[&block.id], target);
            lettering(page, index, text, source, 0.0, families)
        })
        .collect::<Result<Vec<_>>>()?;
    let size = size::page(&letterings, source)?;
    // The split's reach is a share of the page's size, which the balloons' texts measure in their
    // shares.
    if let Some(size) = size {
        letterings = letterings
            .into_par_iter()
            .map(|lettering| match lettering.balloon {
                Some(_) => {
                    let index = lettering.index();
                    self::lettering(page, index, lettering.text, source, SPLIT * size, families)
                }
                None => Ok(lettering),
            })
            .collect::<Result<Vec<_>>>()?;
    }
    // The page, its balloons, and where every text's source lies, which its clean-up covers:
    // what those that move keep within and off.
    let sheet = Rect::new(0.0, 0.0, page.width, page.height);
    let outlines: Vec<(usize, BezPath)> = page.balloons.iter().cloned().enumerate().collect();
    let sources: Vec<(EntityId, Rect)> = page
        .blocks
        .iter()
        .filter_map(|block| Some((block.id, block.source.bounds()?)))
        .collect();
    // Texts nobody is translating stay as they are: their lines are what the others keep off.
    let fixed = Vec::new();
    // Each text's size, and what it may shrink back to: what its room holds when it runs past it,
    // or the page's size when it's lifted above that.
    let (mut sizes, floors): (Vec<_>, Vec<_>) = letterings
        .par_iter_mut()
        .map(|lettering| {
            let own = lettering.block.source.style.chars.size;
            let (size, source) = match lettering.block.role {
                Role::Text => (size, own),
                Role::Sfx => ([own, size].into_iter().flatten().reduce(f64::min), None),
            };
            Ok(match size {
                Some(page) => {
                    let (size, held) = size::lift(lettering, page, source)?;
                    if held.is_none() && size <= page && lettering.balloon.is_some() {
                        size::roomier(lettering, size)?;
                    }
                    (Some(size), held.or((size > page).then_some(page)))
                }
                None => (None, None),
            })
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    size::clear(
        &mut letterings,
        &mut sizes,
        &floors,
        &fixed,
        &sources,
        &outlines,
        sheet,
    )?;
    size::together(&mut letterings, &mut sizes)?;
    for (lettering, size) in letterings.iter_mut().zip(sizes) {
        lettering.letter(size);
    }
    Ok(letterings
        .into_iter()
        .map(|lettering| (lettering.id, lettering.text))
        .collect())
}

/// `block`'s translation worded `words` in `target`, set as its source is.
fn translation(block: &Block, words: &str, target: &LanguageIdentifier) -> Text {
    let mut text = block.source.blank();
    text.content = words.into();
    text.language = target.clone();
    text
}

/// Of the page's size, how far a balloon text's share reaches past the lines splitting the balloon
/// among its texts, which aren't drawn: within a three-quarter margin, its letters keep a quarter
/// of an em off one, and half an em off the other text's. A short text beside another, its share
/// narrowing away from the balloon's side, fitted only at the wide end.
const SPLIT: f64 = 0.5;

/// `text`, block `index`'s translation, in its room, which reaches `reach` past the lines
/// splitting its balloon. It is vertical only when its source is and it's Japanese or Chinese,
/// which are written so; any other language runs horizontally, turned by the source's tilt as the
/// source is.
fn lettering<'p>(
    page: &'p Page,
    index: usize,
    text: Text,
    line: Option<f64>,
    reach: f64,
    families: &'p [String],
) -> Result<Lettering<'p>> {
    let block = &page.blocks[index];
    let source = &block.source;
    let (balloon, room) = match block.balloon {
        Some(holder) => match block.role {
            // A remark across its edge is lettered as a free text.
            Role::Text => match room::room(page, holder, index, reach) {
                Some(room) => (Some(holder), Some(room)),
                None => (None, None),
            },
            Role::Sfx => (Some(holder), None),
        },
        None => (None, None),
    };
    let (frame, transform) = match room {
        Some(room) => turned(room, source.transform),
        None => (filled(&source.frame), source.transform),
    };
    let cjk = [language!("ja"), language!("zh")].contains(&text.language.language);
    let vertical = source.direction == Direction::Vertical && cjk;
    let mut text = Text {
        frame,
        transform,
        direction: match vertical {
            true => Direction::Vertical,
            false => Direction::Horizontal,
        },
        ..text
    };
    text.style.align.get_or_insert(match cjk {
        true => Align::Start,
        false => Align::Center,
    });
    let widest = match balloon.is_some() || vertical {
        true => None,
        false => free::widest(page, block.panel, block.id, source, line),
    };
    Ok(Lettering {
        families,
        page,
        id: block.id,
        block,
        balloon,
        text,
        widest,
    })
}

impl Lettering<'_> {
    /// Its place in its page's blocks.
    fn index(&self) -> usize {
        self.page
            .blocks
            .iter()
            .position(|block| block.id == self.id)
            .expect("a lettering is a block of its page")
    }

    /// Sets it at `size`, in its source's ink as its fill unless its style sets one, and an outline
    /// in proportion, at most `OUTLINE` of its size: its own, or its source's, or one unlike its
    /// fill, which keeps it legible over art, tone, or a balloon's border, a sixteenth of a sound
    /// effect's size and an eighth of a text's. On paper the outline's colour it can't be seen, so
    /// a balloon's text has one too: telling plain paper from tone takes the page's pixels, which
    /// placement doesn't read. A grey fill is black or white instead, and a grey outline white or
    /// black.
    fn letter(&mut self, size: Option<f64>) {
        let source = &self.block.source.style.chars;
        let chars = &mut self.text.style.chars;
        // A fill of no hue is black or white, the nearer: read off a scan, black ink comes out
        // grey, which looks faded.
        chars.fill = (chars.fill.or(source.fill)).map(|fill| match grey(fill) {
            true if luminance(fill) > 0.5 => WHITE,
            true => BLACK,
            false => fill,
        });
        let outlined = [&*chars, source].into_iter().find_map(|chars| {
            let (stroke, width) = chars.stroke.zip(chars.stroke_width)?;
            let scale = size.zip(chars.size).map_or(1.0, |(to, from)| to / from);
            Some((stroke, width * scale))
        });
        let share = match self.block.role {
            Role::Sfx => 1.0 / 16.0,
            Role::Text => 1.0 / 8.0,
        };
        let outlined = outlined.or_else(|| {
            let size = size.filter(|_| chars.stroke.is_none())?;
            Some((unlike(chars.fill), size * share))
        });
        if let Some((stroke, width)) = outlined {
            let most = size.or(chars.size).map_or(width, |size| OUTLINE * size);
            // An outline of no hue is white or black, unlike its fill: read off a scan, a white or
            // black one comes out grey, which looks dirty around the letters.
            chars.stroke = Some(match grey(stroke) {
                true => unlike(chars.fill),
                false => stroke,
            });
            chars.stroke_width = Some(width.min(most));
        }
        chars.size = size.or(chars.size);
    }
}

/// Of a text's size, the widest outline it's given. A sound effect's measured outline, scaled to a
/// size read small from its source, had come to a third.
const OUTLINE: f64 = 1.0 / 8.0;

/// The most a colour's channels may differ for it to have no hue, and be set in black or white.
const GREY: f32 = 0.1;

const BLACK: Rgba = Rgba([0.0, 0.0, 0.0, 1.0]);
const WHITE: Rgba = Rgba([1.0; 4]);

/// Whether `colour` has no hue.
fn grey(Rgba([red, green, blue, _]): Rgba) -> bool {
    red.max(green).max(blue) - red.min(green).min(blue) < GREY
}

fn luminance(colour: Rgba) -> f32 {
    koharu_renderer::typeset::Color::from(colour)
        .discard_alpha()
        .relative_luminance()
}

/// The colour of an outline around `fill`: black around a light one, and white around any other,
/// the renderer's black included.
fn unlike(fill: Option<Rgba>) -> Rgba {
    match fill.is_some_and(|fill| luminance(fill) > 0.5) {
        true => BLACK,
        false => WHITE,
    }
}

/// A frame of `room`, filled at every render, and where it lies: `source`'s tilt about the room's
/// centre, the room turned back by it into the text's own coordinates, which the turn takes onto
/// the page again.
fn turned(room: BezPath, transform: Affine) -> (Frame, Affine) {
    let [a, b, ..] = transform.as_coeffs();
    let turn = Affine::rotate_about(b.atan2(a), room.bounding_box().center());
    let frame = Frame::Path {
        path: Path::from(turn.inverse() * room),
        fit: PathFit::Best,
        anchor: Anchor::Center,
        inset: Frame::DEFAULT_INSET,
    };
    (frame, turn)
}

/// `frame` filled at every render, centred.
fn filled(frame: &Frame) -> Frame {
    match frame {
        Frame::Point => Frame::Point,
        Frame::Box { bounds, .. } => boxed(Rect::from(*bounds)),
        Frame::Path { path, inset, .. } => Frame::Path {
            path: path.clone(),
            fit: PathFit::Best,
            anchor: Anchor::Center,
            inset: *inset,
        },
    }
}

/// A box filled at every render, centred.
fn boxed(rect: Rect) -> Frame {
    Frame::Box {
        bounds: Bounds {
            x: rect.x0,
            y: rect.y0,
            width: rect.width(),
            height: rect.height(),
        },
        fit: Fit::Best,
        anchor: Anchor::Center,
    }
}

#[cfg(test)]
mod tests {
    use anyhow::{Context as _, Result, bail};
    use icu_locale_core::langid;
    use koharu_renderer::typeset::{self, Align};
    use kurbo::{Affine, BezPath, Point};

    use super::*;

    /// A page of 400 pixels by 400, in installed fonts, as a project with no styles sets them,
    /// so no test downloads one.
    fn page(balloons: &[&str], panels: &[Rect], blocks: Vec<Block>) -> Page {
        Page {
            width: 400.0,
            height: 400.0,
            balloons: balloons
                .iter()
                .map(|outline| BezPath::from_svg(outline).unwrap())
                .collect(),
            panels: panels.to_vec(),
            blocks,
        }
    }

    /// A source: the box `rect` in `direction`, at `size` if any, turned by `tilt` degrees about
    /// its centre.
    fn source(rect: Rect, direction: Direction, size: Option<f64>, tilt: f64) -> Text {
        let mut text = Text {
            frame: Frame::Box {
                bounds: Bounds {
                    x: rect.x0,
                    y: rect.y0,
                    width: rect.width(),
                    height: rect.height(),
                },
                fit: Fit::Shrink,
                anchor: Anchor::Start,
            },
            direction,
            transform: Affine::rotate_about(tilt.to_radians(), rect.center()),
            ..Text::default()
        };
        text.style.chars.size = size;
        text
    }

    fn block(role: Role, balloon: Option<usize>, panel: Option<usize>, source: Text) -> Block {
        Block {
            id: EntityId::new(),
            role,
            balloon,
            panel,
            source,
        }
    }

    /// A 40 by 120 vertical text at `x`.
    fn tall(x: f64) -> Text {
        source(
            Rect::new(x, 20.0, x + 40.0, 140.0),
            Direction::Vertical,
            None,
            0.0,
        )
    }

    fn placed(page: &Page, at: usize, words: &str, target: &LanguageIdentifier) -> Result<Text> {
        let id = page.blocks[at].id;
        place(page, &[(id, words.to_owned())], target, &[])?
            .into_iter()
            .next()
            .map(|(_, text)| text)
            .context("a text")
    }

    const BALLOON: &str = "M0 0 L200 0 L200 160 L0 160 Z";

    #[test]
    fn a_balloon_text_fills_its_room_and_a_free_one_its_source_box() -> Result<()> {
        let page = page(
            &[BALLOON],
            &[],
            vec![
                block(Role::Text, Some(0), None, tall(140.0)),
                block(Role::Text, Some(0), None, tall(20.0)),
                block(Role::Text, None, None, tall(300.0)),
            ],
        );
        let text = placed(&page, 0, "HO", &langid!("en"))?;
        let Frame::Path { path, fit, .. } = &text.frame else {
            bail!("{:?}", text.frame);
        };
        // The right half of the balloon, as the right text's room, reaching past the split by a
        // share of the page's size, the text's own.
        let size = text.style.chars.size.context("a size")?;
        let room = BezPath::from(path).bounding_box();
        assert!(
            room.x0 > 50.0 - SPLIT * size && room.x1 <= 200.5,
            "{room:?}"
        );
        assert_eq!(*fit, PathFit::Best);
        assert_eq!(text.direction, Direction::Horizontal);

        let text = placed(&page, 2, "HO", &langid!("ja"))?;
        let Frame::Box { bounds, fit, .. } = text.frame else {
            bail!("{:?}", text.frame);
        };
        assert_eq!((bounds.x, fit), (300.0, Fit::Best));
        assert_eq!(text.direction, Direction::Vertical);
        Ok(())
    }

    #[test]
    fn a_balloon_text_keeps_off_a_free_text_standing_in_its_balloon() -> Result<()> {
        let page = page(
            &[BALLOON],
            &[],
            vec![
                block(Role::Text, Some(0), None, tall(140.0)),
                block(Role::Text, None, None, tall(20.0)),
            ],
        );
        let text = placed(&page, 0, "HO", &langid!("en"))?;
        let Frame::Path { path, .. } = &text.frame else {
            bail!("{:?}", text.frame);
        };
        // The remark keeps the balloon's left half, which the text's room reaches into by a share
        // of the page's size, the text's own.
        let size = text.style.chars.size.context("a size")?;
        let room = BezPath::from(path).bounding_box();
        assert!(room.x0 > 50.0 - SPLIT * size, "{room:?}");
        Ok(())
    }

    #[test]
    fn only_japanese_and_chinese_follow_a_vertical_source() -> Result<()> {
        // A column a word can't cross, and a tall sound effect.
        let column = |x: f64| {
            source(
                Rect::new(x, 20.0, x + 30.0, 180.0),
                Direction::Vertical,
                Some(20.0),
                0.0,
            )
        };
        let page = page(
            &[],
            &[],
            vec![
                block(Role::Text, None, None, column(20.0)),
                block(Role::Sfx, None, None, column(300.0)),
            ],
        );
        for at in 0..2 {
            let english = placed(&page, at, "HO", &langid!("en"))?;
            assert_eq!(english.direction, Direction::Horizontal);
            let chinese = placed(&page, at, "HO", &langid!("zh-Hans"))?;
            assert_eq!(chinese.direction, Direction::Vertical);
        }
        Ok(())
    }

    #[test]
    fn japanese_and_chinese_start_their_lines_and_others_centre_them() -> Result<()> {
        let page = page(
            &[],
            &[],
            vec![
                block(Role::Text, None, None, tall(20.0)),
                block(Role::Text, None, None, tall(120.0)),
                block(Role::Text, None, None, tall(220.0)),
            ],
        );
        let japanese = placed(&page, 0, "HO", &langid!("ja"))?;
        assert_eq!(japanese.style.align, Some(Align::Start));
        let chinese = placed(&page, 1, "HO", &langid!("zh-Hans"))?;
        assert_eq!(chinese.style.align, Some(Align::Start));
        let english = placed(&page, 2, "HO", &langid!("en"))?;
        assert_eq!(english.style.align, Some(Align::Center));
        Ok(())
    }

    #[test]
    fn a_tilted_source_tilts_its_balloon_translation() -> Result<()> {
        // A source turned 10 degrees clockwise about its centre.
        let text = source(
            Rect::new(40.0, 20.0, 80.0, 140.0),
            Direction::Vertical,
            None,
            10.0,
        );
        let page = page(
            &[BALLOON],
            &[],
            vec![block(Role::Text, Some(0), None, text)],
        );
        let text = placed(&page, 0, "HO", &langid!("en"))?;
        let [a, b, ..] = text.transform.as_coeffs();
        assert!((b.atan2(a).to_degrees() - 10.0).abs() < 1e-6);
        // Turned onto the page, its frame is the balloon again.
        let Frame::Path { path, .. } = &text.frame else {
            bail!("{:?}", text.frame);
        };
        let room = (text.transform * BezPath::from(path)).bounding_box();
        assert!(
            room.x0.abs() < 0.01 && (room.x1 - 200.0).abs() < 0.01,
            "{room:?}"
        );
        assert!(
            room.y0.abs() < 0.01 && (room.y1 - 160.0).abs() < 0.01,
            "{room:?}"
        );
        Ok(())
    }

    #[test]
    fn a_sound_effect_over_a_balloon_shrinks_off_its_text() -> Result<()> {
        // A balloon's text, and a sound effect whose box reaches over it.
        let boxed = |x: f64, y: f64, width: f64, height: f64| {
            source(
                Rect::new(x, y, x + width, y + height),
                Direction::Horizontal,
                Some(40.0),
                0.0,
            )
        };
        let page = page(
            &[BALLOON],
            &[],
            vec![
                block(Role::Text, Some(0), None, boxed(60.0, 40.0, 40.0, 100.0)),
                block(Role::Sfx, None, None, boxed(140.0, 30.0, 250.0, 100.0)),
            ],
        );
        let words = [
            (page.blocks[0].id, "HELLO THERE".to_owned()),
            (page.blocks[1].id, "BOOM!".to_owned()),
        ];
        let texts = place(&page, &words, &langid!("en"), &[])?;
        let (speech, sound) = (&texts[0].1, &texts[1].1);
        let Frame::Box { fit, .. } = sound.frame else {
            bail!("{:?}", sound.frame);
        };
        assert_eq!(fit, Fit::Shrink);
        // As drawn, outlines included.
        let drawn = |text: &Text| -> Result<Vec<Rect>> {
            Ok(typeset::layout(text, &[])?.context("a layout")?.lines)
        };
        let (speech, sound) = (drawn(speech)?, drawn(sound)?);
        assert!(
            sound
                .iter()
                .all(|a| speech.iter().all(|b| a.intersect(*b).area() == 0.0)),
            "{sound:?} against {speech:?}"
        );
        Ok(())
    }

    #[test]
    fn a_free_text_widens_in_its_panel_and_off_a_balloon() -> Result<()> {
        // Beside a roomy text, a column that holds no word at its size of 20, with its panel's
        // edge 30 to its left and a balloon 20 to its right; and one written over a balloon's
        // edge, 20 off the balloon's text.
        let text = |x: f64, y: f64, width: f64| {
            source(
                Rect::new(x, y, x + width, y + 120.0),
                Direction::Vertical,
                Some(20.0),
                0.0,
            )
        };
        let page = page(
            &[
                "M230 200 L400 200 L400 400 L230 400 Z",
                "M110 0 L300 0 L300 100 L110 100 Z",
            ],
            &[Rect::new(150.0, 200.0, 400.0, 400.0)],
            vec![
                block(Role::Text, None, None, text(0.0, 220.0, 120.0)),
                block(Role::Text, None, None, text(0.0, 220.0, 120.0)),
                block(Role::Text, None, Some(0), text(180.0, 220.0, 30.0)),
                block(Role::Text, Some(1), None, text(150.0, 20.0, 60.0)),
                block(Role::Text, None, None, text(100.0, 20.0, 30.0)),
            ],
        );
        let words = [
            (page.blocks[0].id, "HO".to_owned()),
            (page.blocks[1].id, "HO".to_owned()),
            (page.blocks[2].id, "INCREDIBLE".to_owned()),
            (page.blocks[4].id, "INCREDIBLE".to_owned()),
        ];
        let texts = place(&page, &words, &langid!("en"), &[])?;
        let bounds = |text: &Text| match &text.frame {
            Frame::Box { bounds, .. } => Ok(Rect::from(*bounds)),
            _ => bail!("{:?}", text.frame),
        };
        assert_eq!(bounds(&texts[0].1)?, Rect::new(0.0, 220.0, 120.0, 340.0));
        // 5 off its panel's edge and the balloon.
        let widened = bounds(&texts[2].1)?;
        assert!((widened.x1 - 225.0).abs() < 0.01, "{widened:?}");
        assert!((widened.x0 - 155.0).abs() < 0.01, "{widened:?}");
        assert_eq!((widened.y0, widened.y1), (220.0, 340.0));
        // And 5 off the text in the balloon it lies across, two and a half times as wide.
        let widened = bounds(&texts[3].1)?;
        assert!((widened.x1 - 145.0).abs() < 0.01, "{widened:?}");
        assert!((widened.x0 - 70.0).abs() < 0.01, "{widened:?}");
        let _ = Point::ZERO;
        Ok(())
    }
}
