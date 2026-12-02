//! Placement of a page's translations: where each lies and how large it is lettered, as Koharu
//! places a page, written to the text layers for the renderer to fill.
//!
//! `crate::placement` places a plain page; this reads that page off the scene, and writes each
//! placed text's room, size, colours, and alignment back, but for a layer a person has taken over:
//! one whose typography or frame they set.

use std::collections::BTreeMap;

use anyhow::{Context as _, Result};
use icu_locale_core::LanguageIdentifier;
use koharu_renderer::{
    TypesettingConfig,
    typeset::{Align, Bounds, CharStyle, Direction, Frame, Rgba, Text, TextStyle},
};
use koharu_scene::{
    BubbleRegion, EntityId, Generation, Geometry, LanguageTag, Origin, PanelRegion, Region,
    RegionSpec, TextAlignment, TextLayout, Typography, WritingMode,
};
use kurbo::{Affine, BezPath, Point, Rect, Shape as _};

use super::{
    StageInput,
    detection_highres::{GLYPH_SIZE, ROOM},
};
use crate::placement::{self, Block, Page, Role};

const ROLE_SOUND_EFFECT: &str = "dev.koharu.text.sound-effect";

/// A text layer that has just been given its words.
pub(super) struct Worded {
    pub(super) layer: EntityId,
    pub(super) words: String,
}

/// The fonts a text is laid out in beyond its own, as the renderer is configured.
fn families() -> Vec<String> {
    TypesettingConfig::load()
        .ok()
        .and_then(|config| {
            config
                .read()
                .ok()
                .map(|configured| configured.font_families.clone())
        })
        .unwrap_or_else(|| TypesettingConfig::default().font_families)
}

/// Places `worded`, text layers of the page `input` holds, and writes where they lie to `edit`.
pub(super) async fn place(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    worded: &[Worded],
    language: &LanguageTag,
    generation: &Generation,
) -> Result<()> {
    if worded.is_empty() {
        return Ok(());
    }
    let Some(target) = language.as_str().parse::<LanguageIdentifier>().ok() else {
        return Ok(());
    };
    let Some(source) = input.images.get(&input.scene, input.page, "source").await? else {
        return Ok(());
    };
    let page = page(input, source.width(), source.height())?;
    let words: Vec<(EntityId, String)> = worded
        .iter()
        .filter(|worded| page.blocks.iter().any(|block| block.id == worded.layer))
        .map(|worded| (worded.layer, worded.words.clone()))
        .collect();
    let families = families();
    // Placement lays every text out many times, in fonts that may need downloading, so it is given
    // a time, and a panic of its own is an error of its own.
    let placed = tokio::time::timeout(
        PLACEMENT_TIME,
        tokio_rayon::spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                placement::place(&page, &words, &target, &families)
            }))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("placement panicked")))
        }),
    )
    .await
    .context("placing the page's translations took too long")?
    .context("failed to place the page's translations")?;

    for (layer, text) in placed {
        // One layer's failure leaves the others placed.
        if let Err(error) = write(input, edit, layer, &text, generation) {
            tracing::warn!("couldn't write the placement of text layer {layer}: {error:#}");
        }
    }
    Ok(())
}

/// How long placing a page may take.
const PLACEMENT_TIME: std::time::Duration = std::time::Duration::from_secs(45);

/// The page as placement reads it.
fn page(input: &StageInput, width: u32, height: u32) -> Result<Page> {
    let mut page = Page {
        width: f64::from(width),
        height: f64::from(height),
        ..Page::default()
    };
    let mut balloons = Vec::new();
    for entity in input.scene.descendants(input.page)? {
        let id = entity.id();
        let (Some(region), Some(geometry)) = (
            input.scene.component::<Region>(id)?,
            input.scene.component::<Geometry>(id)?,
        ) else {
            continue;
        };
        if geometry.points.len() < 3 {
            continue;
        }
        if region.kind == BubbleRegion::kind() {
            balloons.push(id);
            page.balloons.push(polygon(&geometry));
        } else if region.kind == PanelRegion::kind() {
            page.panels.push(polygon(&geometry).bounding_box());
        }
    }

    let Some(group) = input.scene.page(input.page)?.text_group()? else {
        return Ok(page);
    };
    for layer in group.text_layers()? {
        let content = layer.content()?;
        // A layer with no source region has nowhere the original lay.
        let Some(region) = content.source_region()? else {
            continue;
        };
        let geometry = region.geometry()?;
        let typography = layer.typography()?;
        let role = content.role()?.map(|role| role.role);
        let balloon = layer
            .balloon_target()?
            .and_then(|target| balloons.iter().position(|id| *id == target.id()));
        let centre = polygon(&geometry).bounding_box().center();
        let panel = page
            .panels
            .iter()
            .enumerate()
            .filter(|(_, bounds)| bounds.contains(centre))
            .min_by(|(_, a), (_, b)| a.area().total_cmp(&b.area()))
            .map(|(at, _)| at);
        page.blocks.push(Block {
            id: layer.id(),
            role: match role.as_deref() {
                Some(ROLE_SOUND_EFFECT) => Role::Sfx,
                _ => Role::Text,
            },
            balloon,
            panel,
            source: source_text(&geometry, typography.as_ref()),
        });
    }
    Ok(page)
}

/// The closed polygon of `geometry`.
fn polygon(geometry: &Geometry) -> BezPath {
    let mut path = BezPath::new();
    for (at, point) in geometry.points.iter().enumerate() {
        let point = Point::new(point.x, point.y);
        match at {
            0 => path.move_to(point),
            _ => path.line_to(point),
        }
    }
    path.close_path();
    path
}

/// A text region's source as a text: its frame is the box the original lies in, turned by its tilt
/// about its centre, as a detected region's four points are, and its style is what the detection
/// measured of its lettering.
fn source_text(geometry: &Geometry, typography: Option<&Typography>) -> Text {
    let points = &geometry.points;
    let (bounds, transform) = match points.as_slice() {
        [a, b, c, d] => {
            let side = |from: &koharu_scene::Point, to: &koharu_scene::Point| {
                (to.x - from.x).hypot(to.y - from.y)
            };
            let centre = Point::new((a.x + b.x + c.x + d.x) / 4.0, (a.y + b.y + c.y + d.y) / 4.0);
            let (width, height) = (side(a, b), side(b, c));
            let tilt = (b.y - a.y).atan2(b.x - a.x);
            (
                Rect::from_center_size(centre, (width, height)),
                Affine::rotate_about(tilt, centre),
            )
        }
        _ => (polygon(geometry).bounding_box(), Affine::IDENTITY),
    };
    let rgba = |[red, green, blue, alpha]: [u8; 4]| {
        Rgba([
            f32::from(red) / 255.0,
            f32::from(green) / 255.0,
            f32::from(blue) / 255.0,
            f32::from(alpha) / 255.0,
        ])
    };
    let size = typography
        .and_then(|typography| typography.extensions.get(GLYPH_SIZE))
        .and_then(|size| size.parse::<f64>().ok());
    Text {
        frame: Frame::Box {
            bounds: Bounds {
                x: bounds.x0,
                y: bounds.y0,
                width: bounds.width(),
                height: bounds.height(),
            },
            fit: Default::default(),
            anchor: Default::default(),
        },
        direction: match typography.and_then(|typography| typography.writing_mode) {
            Some(WritingMode::Vertical) => Direction::Vertical,
            _ => Direction::Horizontal,
        },
        style: TextStyle {
            chars: CharStyle {
                size,
                fill: typography.and_then(|typography| typography.color).map(rgba),
                stroke: typography
                    .and_then(|typography| typography.stroke_color)
                    .map(rgba),
                stroke_width: typography
                    .and_then(|typography| typography.stroke_width)
                    .map(f64::from),
                ..CharStyle::default()
            },
            ..TextStyle::default()
        },
        transform,
        ..Text::default()
    }
}

/// Writes where `text` lies, and how it is lettered, to the text layer `layer`: its room as a
/// polygon of the page, its tilt as the layout's angle, and its size, colours, and alignment as
/// its typography, which an automatic fit fills the room from.
fn write(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    layer: EntityId,
    text: &Text,
    generation: &Generation,
) -> Result<()> {
    let typography = input.scene.component::<Typography>(layer)?;
    // A person's own typography or frame is theirs.
    if typography
        .as_ref()
        .is_some_and(|typography| matches!(typography.origin, Origin::User))
        || input.scene.component::<Geometry>(layer)?.is_some()
    {
        return Ok(());
    }
    let room = match &text.frame {
        Frame::Point => return Ok(()),
        Frame::Box { bounds, .. } => Rect::from(*bounds).to_path(0.1),
        Frame::Path { path, .. } => BezPath::from(path),
    };
    let [a, b, ..] = text.transform.as_coeffs();
    let tilt = b.atan2(a).to_degrees();
    let chars = &text.style.chars;
    // Only values the scene takes.
    if !tilt.is_finite()
        || chars
            .size
            .is_some_and(|size| !size.is_finite() || size <= 0.0)
        || chars
            .stroke_width
            .is_some_and(|width| !width.is_finite() || width < 0.0)
    {
        return Ok(());
    }
    let room = text.transform * room;

    edit.observe::<Typography>(layer)?;
    let mut extensions = typography
        .as_ref()
        .map(|typography| typography.extensions.clone())
        .unwrap_or_else(BTreeMap::new);
    extensions.insert(ROOM.to_owned(), room.to_svg());
    let bytes =
        |Rgba(components): Rgba| components.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
    edit.set(
        layer,
        &Typography {
            origin: Origin::Generated(generation.clone()),
            preferred_font: typography
                .as_ref()
                .and_then(|typography| typography.preferred_font.clone()),
            font_weight: typography
                .as_ref()
                .and_then(|typography| typography.font_weight),
            font_style: typography
                .as_ref()
                .and_then(|typography| typography.font_style),
            size: chars.size.map(|size| size as f32),
            auto_fit: true,
            color: chars.fill.map(bytes),
            stroke_color: chars.stroke.map(bytes),
            stroke_width: chars.stroke_width.map(|width| width as f32),
            alignment: text.style.align.map(|align| match align {
                Align::Start => TextAlignment::Start,
                Align::Center => TextAlignment::Center,
                Align::End => TextAlignment::End,
                Align::Justify => TextAlignment::Justify,
            }),
            writing_mode: Some(match text.direction {
                Direction::Vertical => WritingMode::Vertical,
                Direction::Horizontal => WritingMode::Horizontal,
            }),
            extensions,
        },
    )
    .context("failed to set the placed typography")?;

    if let Some(mut layout) = input.scene.component::<TextLayout>(layer)? {
        edit.observe::<TextLayout>(layer)?;
        layout.angle_degrees = Some(tilt as f32);
        edit.set(layer, &layout)
            .context("failed to set the placed text's angle")?;
    }
    Ok(())
}
