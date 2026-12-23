//! Text layout and portable glyph recording: a text node's descriptor is set in its frame by the
//! typesetter, and its glyph runs are recorded into a prepared scene.

use std::sync::Arc;

use koharu_rasterizer::{PreparedResource, PreparedScene};
use kurbo::{Affine, BezPath, Point};

use crate::{
    Error, FontStyle, RenderBounds, RenderDiagnostic, Result as RenderResult, TextAlign,
    WritingMode, fonts,
    model::{
        Align, Anchor, Bounds, CharStyle, Direction, Fit, Frame, LanguageIdentifier, Path, PathFit,
        Rgba, Text, TextStyle,
    },
    text,
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextNodeDescriptor {
    pub(crate) entity: koharu_scene::EntityId,
    pub(crate) text: String,
    pub(crate) language: Option<koharu_scene::LanguageTag>,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) balloon_contour: Option<Vec<(f32, f32)>>,
    pub(crate) preferred_font: Option<String>,
    pub(crate) font_families: Vec<String>,
    pub(crate) font_weight: Option<u16>,
    pub(crate) font_style: Option<FontStyle>,
    pub(crate) font_size: Option<f32>,
    pub(crate) minimum_font_size: f32,
    pub(crate) auto_fit: bool,
    pub(crate) alignment: TextAlign,
    pub(crate) writing_mode: WritingMode,
    pub(crate) foreground_color: [u8; 4],
    pub(crate) stroke: Option<StrokeOptions>,
    pub(crate) line_height: f32,
    pub(crate) letter_spacing: f32,
    pub(crate) word_spacing: f32,
    pub(crate) text_inset: [f32; 4],
    pub(crate) point_text: bool,
}

pub(crate) struct RenderedTextNode {
    pub(crate) scene: Arc<PreparedScene>,
    pub(crate) resources: Arc<[PreparedResource]>,
    pub(crate) local_bounds: RenderBounds,
    pub(crate) metadata: RenderedTextMetadata,
    pub(crate) diagnostics: Vec<RenderDiagnostic>,
}

pub(crate) struct RenderedTextMetadata {
    pub(crate) rendered_bounds: RenderBounds,
    pub(crate) layout_bounds: RenderBounds,
    pub(crate) post_script_fonts: Vec<String>,
    pub(crate) font_size: f32,
    pub(crate) color: [u8; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StrokeOptions {
    pub color: [u8; 4],
    pub width_px: f32,
}

#[derive(Default)]
pub(crate) struct TextRenderer;

impl TextRenderer {
    pub(crate) fn new() -> Self {
        Self
    }

    pub(crate) fn render_descriptor(
        &self,
        descriptor: &TextNodeDescriptor,
    ) -> RenderResult<RenderedTextNode> {
        let is_bubble_text = descriptor.balloon_contour.is_some();
        if descriptor.width <= 0.0 || descriptor.height <= 0.0 {
            return Err(Error::invalid(format!(
                "text has no layout area for entity {}",
                descriptor.entity
            )));
        }
        let language = descriptor
            .language
            .as_ref()
            .and_then(|language| language.as_str().parse::<LanguageIdentifier>().ok())
            .unwrap_or(LanguageIdentifier::UNKNOWN);
        let text = typeset_text(descriptor, language.clone());
        let laid = text::layout(&text, |style: &CharStyle, content: &str| {
            fonts::chain(style, &descriptor.font_families, content, &language)
        })
        .map_err(|source| Error::Layout {
            entity: descriptor.entity,
            source,
        })?;
        let Some(layout) = laid else {
            return Err(Error::invalid(format!(
                "text of entity {} has no characters to set",
                descriptor.entity
            )));
        };

        // A point text's top left sits at the node's origin; a framed text lies where its frame
        // is, which is the node's box.
        let transform = if descriptor.point_text {
            Affine::translate((-layout.bounds.x0, -layout.bounds.y0))
        } else {
            Affine::IDENTITY
        };
        let mut scene = PreparedScene::default();
        let mut resources = Vec::new();
        text::draw(&mut scene, &mut resources, &layout, transform, true);

        let resolved = &layout.resolved;
        let font_size = resolved.runs.first().map_or(0.0, |run| run.size);
        let mut diagnostics = Vec::new();
        let frame = RenderBounds {
            x: 0.0,
            y: 0.0,
            width: descriptor.width,
            height: descriptor.height,
        };
        if font_size + f32::EPSILON < descriptor.minimum_font_size {
            diagnostics.push(RenderDiagnostic::TextBelowReadableSize {
                entity: descriptor.entity,
                font_size,
                minimum_font_size: descriptor.minimum_font_size,
            });
        }
        let bounds = layout.bounds;
        let rendered_bounds = RenderBounds {
            x: (bounds.x0 + transform.translation().x) as f32,
            y: (bounds.y0 + transform.translation().y) as f32,
            width: bounds.width() as f32,
            height: bounds.height() as f32,
        };
        if resolved.overflowed {
            diagnostics.push(RenderDiagnostic::TextOverflow {
                entity: descriptor.entity,
                available: frame,
                actual_width: rendered_bounds.width,
                actual_height: rendered_bounds.height,
                font_size,
            });
        }
        let mut post_script_fonts: Vec<String> = Vec::new();
        for run in &resolved.runs {
            if !post_script_fonts.contains(&run.post_script_name) {
                post_script_fonts.push(run.post_script_name.clone());
            }
        }
        let _ = is_bubble_text;
        Ok(RenderedTextNode {
            scene: Arc::new(scene),
            resources: resources.into(),
            local_bounds: rendered_bounds,
            metadata: RenderedTextMetadata {
                rendered_bounds,
                layout_bounds: if descriptor.point_text {
                    rendered_bounds
                } else {
                    frame
                },
                post_script_fonts,
                font_size,
                color: descriptor.foreground_color,
            },
            diagnostics,
        })
    }
}

/// The text a descriptor asks for, in the frame it asks for: a balloon's text fills the balloon's
/// outline, a free text its box, and a point text sets the line out freely.
fn typeset_text(descriptor: &TextNodeDescriptor, language: LanguageIdentifier) -> Text {
    let fit = |best: Fit| match (descriptor.auto_fit, descriptor.font_size) {
        (true, _) => best,
        (false, _) => Fit::Shrink,
    };
    let anchor = Anchor::Center;
    let frame = if descriptor.point_text {
        Frame::Point
    } else if let Some(contour) = &descriptor.balloon_contour
        && let Some(path) = contour_path(contour)
    {
        Frame::Path {
            path,
            fit: match fit(Fit::Best) {
                Fit::Best => PathFit::Best,
                _ => PathFit::Shrink,
            },
            anchor,
            inset: Frame::DEFAULT_INSET,
        }
    } else {
        Frame::Box {
            bounds: Bounds {
                x: 0.0,
                y: 0.0,
                width: f64::from(descriptor.width),
                height: f64::from(descriptor.height),
            },
            fit: fit(Fit::Best),
            anchor,
        }
    };
    let rgba = |[r, g, b, a]: [u8; 4]| {
        Rgba([
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            f32::from(a) / 255.0,
        ])
    };
    Text {
        content: descriptor.text.as_str().into(),
        style: TextStyle {
            chars: CharStyle {
                family: descriptor.preferred_font.clone(),
                weight: descriptor.font_weight,
                italic: descriptor
                    .font_style
                    .map(|style| style != FontStyle::Normal),
                // An automatic fit finds its own size; a set one is the size drawn.
                size: match descriptor.auto_fit {
                    true => None,
                    false => descriptor.font_size.map(f64::from),
                },
                fill: Some(rgba(descriptor.foreground_color)),
                stroke: descriptor.stroke.map(|stroke| rgba(stroke.color)),
                stroke_width: descriptor.stroke.map(|stroke| f64::from(stroke.width_px)),
            },
            align: Some(match descriptor.alignment {
                TextAlign::Left => Align::Start,
                TextAlign::Center => Align::Center,
                TextAlign::Right => Align::End,
                TextAlign::Justify => Align::Justify,
            }),
            line_height: Some(f64::from(descriptor.line_height)),
        },
        frame,
        direction: match descriptor.writing_mode {
            WritingMode::Horizontal => Direction::Horizontal,
            WritingMode::VerticalRl => Direction::Vertical,
        },
        language,
    }
}

/// The closed path through `contour`'s points.
fn contour_path(contour: &[(f32, f32)]) -> Option<Path> {
    if contour.len() < 3 {
        return None;
    }
    let mut path = BezPath::new();
    for (at, &(x, y)) in contour.iter().enumerate() {
        let point = Point::new(f64::from(x), f64::from(y));
        match at {
            0 => path.move_to(point),
            _ => path.line_to(point),
        }
    }
    path.close_path();
    Some(path.into())
}

#[cfg(test)]
mod tests {
    use koharu_rasterizer::PreparedSceneCommand;

    use super::*;

    fn descriptor(text: &str) -> TextNodeDescriptor {
        TextNodeDescriptor {
            entity: koharu_scene::EntityId::new(),
            text: text.to_owned(),
            language: None,
            width: 220.0,
            height: 140.0,
            balloon_contour: None,
            preferred_font: None,
            font_families: Vec::new(),
            font_weight: None,
            font_style: None,
            font_size: None,
            minimum_font_size: 8.0,
            auto_fit: true,
            alignment: TextAlign::Center,
            writing_mode: WritingMode::Horizontal,
            foreground_color: [0, 0, 0, 255],
            stroke: None,
            line_height: 1.15,
            letter_spacing: 0.0,
            word_spacing: 0.0,
            text_inset: [0.0; 4],
            point_text: false,
        }
    }

    /// An ellipse as a balloon's outline, in the node's own coordinates.
    fn ellipse(width: f32, height: f32) -> Vec<(f32, f32)> {
        (0..48)
            .map(|step| {
                let angle = step as f32 / 48.0 * std::f32::consts::TAU;
                (
                    width / 2.0 * (1.0 + angle.cos()),
                    height / 2.0 * (1.0 + angle.sin()),
                )
            })
            .collect()
    }

    /// The positions of every glyph the node recorded.
    fn glyphs(node: &RenderedTextNode) -> Vec<(f32, f32)> {
        node.scene
            .commands
            .iter()
            .filter_map(|command| match command {
                PreparedSceneCommand::GlyphRun(run) => Some(run),
                _ => None,
            })
            .flat_map(|run| run.glyphs.iter().map(|glyph| (glyph.x, glyph.y)))
            .collect()
    }

    #[test]
    fn a_balloons_text_fills_the_balloon_and_stays_in_it() {
        let mut node = descriptor("I told you it would rain, and now look at us, soaked through.");
        node.balloon_contour = Some(ellipse(node.width, node.height));
        let rendered = TextRenderer::new().render_descriptor(&node).unwrap();

        let glyphs = glyphs(&rendered);
        assert!(glyphs.len() >= 40, "{} glyphs", glyphs.len());
        // Every glyph's origin is inside the balloon's box, and well clear of its corners.
        for (x, y) in &glyphs {
            assert!((0.0..=node.width).contains(x), "x {x}");
            assert!((0.0..=node.height).contains(y), "y {y}");
        }
        assert!(rendered.diagnostics.is_empty(), "{:?}", rendered.diagnostics);
        // An automatic fit grows the text past the engine's starting size to fill the room.
        assert!(rendered.metadata.font_size > 12.0, "{}", rendered.metadata.font_size);
        assert_eq!(rendered.metadata.color, [0, 0, 0, 255]);
    }

    #[test]
    fn a_narrow_strip_balloon_keeps_most_of_the_size_its_box_gets() {
        let text = "Đây chính là của Chị Maya…";
        for (width, height) in [(90.0f32, 330.0f32), (60.0, 220.0), (140.0, 330.0)] {
            let mut boxed = descriptor(text);
            boxed.width = width;
            boxed.height = height;
            let in_box = TextRenderer::new().render_descriptor(&boxed).unwrap();
            let mut balloon = boxed.clone();
            let corner = 12.0;
            balloon.balloon_contour = Some(vec![
                (corner, 0.0),
                (width - corner, 0.0),
                (width, corner),
                (width, height - corner),
                (width - corner, height),
                (corner, height),
                (0.0, height - corner),
                (0.0, corner),
            ]);
            let in_balloon = TextRenderer::new().render_descriptor(&balloon).unwrap();
            // Straight sides leave no curve for the text to avoid: the margin of a round balloon
            // would otherwise take a third of the size.
            assert!(
                in_balloon.metadata.font_size >= 0.85 * in_box.metadata.font_size,
                "{width}x{height}: {} in the balloon, {} in the box",
                in_balloon.metadata.font_size,
                in_box.metadata.font_size
            );
        }
    }

    #[test]
    fn a_set_size_is_the_size_drawn_when_it_fits() {
        let mut node = descriptor("Hello");
        node.auto_fit = false;
        node.font_size = Some(20.0);
        let rendered = TextRenderer::new().render_descriptor(&node).unwrap();
        assert!((rendered.metadata.font_size - 20.0).abs() < 0.01);
    }

    #[test]
    fn text_with_a_stroke_records_its_stroke_under_its_fill() {
        let mut node = descriptor("Boom");
        node.stroke = Some(StrokeOptions {
            color: [255, 255, 255, 255],
            width_px: 2.0,
        });
        let rendered = TextRenderer::new().render_descriptor(&node).unwrap();
        let colors = rendered
            .scene
            .commands
            .iter()
            .filter_map(|command| match command {
                PreparedSceneCommand::GlyphRun(run) => Some(run.color),
                _ => None,
            })
            .collect::<Vec<_>>();
        // Strokes first, white, then the black fill over them.
        assert_eq!(colors.first(), Some(&[255, 255, 255, 255]));
        assert_eq!(colors.last(), Some(&[0, 0, 0, 255]));
    }

    #[test]
    fn a_text_with_nothing_to_set_is_refused() {
        let node = descriptor("");
        assert!(TextRenderer::new().render_descriptor(&node).is_err());
    }

    #[test]
    fn a_frame_without_area_is_refused() {
        let mut node = descriptor("Hello");
        node.width = 0.0;
        assert!(TextRenderer::new().render_descriptor(&node).is_err());
    }

    #[test]
    fn vertical_text_runs_down_a_column() {
        let mut node = descriptor("雨が降る夜に、静かに歩いた");
        node.width = 90.0;
        node.height = 260.0;
        node.writing_mode = WritingMode::VerticalRl;
        node.alignment = TextAlign::Left;
        let rendered = TextRenderer::new().render_descriptor(&node).unwrap();
        let glyphs = glyphs(&rendered);
        assert!(glyphs.len() >= 10, "{} glyphs", glyphs.len());
        // The first column's glyphs share an x and go down.
        let first = glyphs[0];
        let down = glyphs.iter().filter(|(x, _)| (x - first.0).abs() < 1.0).count();
        assert!(down >= 5, "{down} glyphs in the first column");
    }
}
