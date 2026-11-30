//! A text layout recorded into a prepared scene: its glyph runs filled, over
//! their strokes, with the bold and slant their faces lack.

use std::sync::Arc;

use koharu_rasterizer::{
    PreparedGlyph, PreparedGlyphRun, PreparedResource, PreparedScene, PreparedSceneCommand,
    ResourceId,
};
use kurbo::Affine;

use super::TextLayout;
use crate::model::Color;

/// Records `layout`'s glyph runs into `scene` through `transform`, its strokes too when `strokes`
/// says so. Strokes record first, under every fill, as Photoshop draws an Outside stroke under its
/// type: as the glyphs grown by the stroke's width. The fonts the runs use go into `resources`.
pub(crate) fn draw(
    scene: &mut PreparedScene,
    resources: &mut Vec<PreparedResource>,
    layout: &TextLayout,
    transform: Affine,
    strokes: bool,
) {
    let passes: &[bool] = if strokes { &[true, false] } else { &[false] };
    for &stroking in passes {
        let resolved = &layout.resolved;
        let runs = (resolved.runs.iter())
            .chain(&resolved.ruby)
            .chain(&resolved.emphasis);
        for (glyphs, run) in layout.runs.iter().zip(runs) {
            let (paint, width) = match (stroking, run.stroke) {
                (true, Some((color, width))) => (color, width),
                (true, None) => continue,
                (false, _) => (run.fill, 0.0),
            };
            let font = &glyphs.font;
            // Glyphs grow under a stroke by the stroke's width and the faux bold's.
            let grow = font.growth(run.size) + width;
            let color = bytes(paint);
            if glyphs.glyphs.is_empty() || color[3] == 0 {
                continue;
            }
            let data: &[u8] = font.data.data.as_ref();
            let id = ResourceId::for_font(data);
            if !resources.iter().any(|resource| resource.id() == id) {
                resources.push(PreparedResource::font_shared(Arc::from(data)));
            }
            scene
                .commands
                .push(PreparedSceneCommand::GlyphRun(PreparedGlyphRun {
                    font: id,
                    font_index: font.data.index,
                    font_size: run.size,
                    normalized_coords: font.coords.clone(),
                    transform: transform.as_coeffs(),
                    glyph_transform: glyphs.turn().map(|turn| turn.as_coeffs()),
                    // A border needs the real transform so its growth stays proportional to the
                    // zoom, and hinting folds a zoom into the size.
                    hint: grow == 0.0,
                    embolden: [grow; 2],
                    color,
                    glyphs: glyphs
                        .glyphs
                        .iter()
                        .map(|glyph| PreparedGlyph {
                            id: glyph.id,
                            x: glyph.x,
                            y: glyph.y,
                        })
                        .collect(),
                }));
        }
    }
}

/// `color` as straight-alpha bytes.
fn bytes(color: Color) -> [u8; 4] {
    color
        .components
        .map(|component| (component.clamp(0.0, 1.0) * 255.0).round() as u8)
}
