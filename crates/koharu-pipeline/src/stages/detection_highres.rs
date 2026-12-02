//! Detection with Koharu Layout HighRes: the page's panels, bubbles, and
//! lettering in reading order, each lettering with its tilt, direction, ink,
//! and outline, and the room its bubble gives it.
//!
//! The model's detections are laid out, ordered, and measured by
//! `koharu_ml::koharu_layout_highres`; this stage only writes them to the
//! scene.

use std::{
    collections::BTreeMap,
    io::Cursor,
    sync::{Arc, Mutex},
};

use anyhow::{Context as _, Result, anyhow};
use async_trait::async_trait;
use image::{
    DynamicImage, ExtendedColorType, GrayImage, ImageEncoder as _, Luma, RgbImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use imageproc::{distance_transform::Norm, morphology::dilate};
use koharu_ml::koharu_layout_highres::{
    Kind, KoharuLayoutHighres, Layout, Lettering, Mask, Options, Typography as Measured,
};
use koharu_scene::{
    AssetInput, AssetMetadata, AssetRole, At, DetectionAnalysis, DetectionLabel, EntityId,
    EntityOrigin, FitsTo, FlowsIn, Generation, Geometry, Inside, Origin, Point, RecognizedFrom,
    Region, RegionSpec, TextLayout, TextLayoutKind, TextRegion, Typography, WritingMode,
};
use kurbo::{BezPath, PathEl};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use specta::Type;

use super::{StageInput, StageProcessor, detection, finish, generation};
use crate::{DetectionModel, ModelCell};

const MODEL_ID: &str = "mayocream/koharu-layout-highres";
const MODEL_NAME: &str = "koharu-layout-highres";
// The same producer as the other detection model's, so that either replaces the other's
// regions when it runs again.
const PRODUCER: &str = "dev.koharu.pipeline.detection";
/// How far a block's mask reaches past its glyph mask: the clean-up shows only inside the mask,
/// and slivers of letter outlines lie just outside the glyphs.
const GROW: u32 = 3;
/// The extension key under which a text layer keeps the glyph size measured on the page, in
/// pixels, for the renderer to start its fit from.
pub(super) const GLYPH_SIZE: &str = "dev.koharu.layout.glyph-size";
/// The extension key under which a text layer keeps the room its bubble gives it, as SVG path data
/// in page pixels, for the renderer to set it in.
pub(super) const ROOM: &str = "dev.koharu.layout.room";
const ROLE_DIALOGUE: &str = "dev.koharu.text.dialogue";
const ROLE_FREE_TEXT: &str = "dev.koharu.text.free-text";
const ROLE_SOUND_EFFECT: &str = "dev.koharu.text.sound-effect";

/// Each class's lowest confidence a detection keeps, between 0 and 1, or the model's own.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct KoharuLayoutHighresConfig {
    pub text_threshold: Option<f32>,
    pub onomatopoeia_threshold: Option<f32>,
    pub bubble_threshold: Option<f32>,
    pub panel_threshold: Option<f32>,
}

impl KoharuLayoutHighresConfig {
    fn options(&self) -> Options {
        Options {
            text: self.text_threshold,
            onomatopoeia: self.onomatopoeia_threshold,
            bubble: self.bubble_threshold,
            panel: self.panel_threshold,
        }
    }
}

pub(super) struct Processor {
    config: KoharuLayoutHighresConfig,
    device: koharu_ml::Device,
    model: ModelCell<Model>,
}

impl Processor {
    pub(super) fn new(config: DetectionModel, device: koharu_ml::Device) -> Self {
        let DetectionModel::KoharuLayoutHighres(mut config) = config else {
            unreachable!("the highres detection stage is built for the highres model");
        };
        for (name, value) in [
            ("text", &mut config.text_threshold),
            ("onomatopoeia", &mut config.onomatopoeia_threshold),
            ("bubble", &mut config.bubble_threshold),
            ("panel", &mut config.panel_threshold),
        ] {
            // A stored threshold is only a preference; refusing to start over one
            // leaves the application unusable until the file is edited by hand.
            if let Some(threshold) = *value
                && !(threshold.is_finite() && (0.0..=1.0).contains(&threshold))
            {
                tracing::warn!(
                    label = name,
                    threshold = %threshold,
                    "confidence threshold is not between zero and one; using the model default"
                );
                *value = None;
            }
        }
        Self {
            config,
            device,
            model: ModelCell::new(),
        }
    }
}

#[async_trait]
impl StageProcessor for Processor {
    fn model(&self) -> &'static str {
        MODEL_NAME
    }

    fn skip(&self, input: &StageInput) -> Result<bool> {
        for entity in input.scene.descendants(input.page)? {
            let id = entity.id();
            if input.contains_entity(id)?
                && entity
                    .component::<Region>()?
                    .is_some_and(|region| region.kind == TextRegion::kind())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn unload(&self) -> bool {
        self.model.unload()
    }

    async fn load(&self) -> Result<()> {
        self.model
            .ensure(|| Model::load(self.device.clone(), &self.config))
            .await
    }

    async fn process(&self, input: StageInput) -> Result<koharu_scene::Patch> {
        self.model
            .lock()
            .await
            .as_ref()
            .ok_or_else(|| anyhow!("detection model is not loaded"))?
            .run(input)
            .await
    }
}

struct Model {
    network: Arc<Mutex<KoharuLayoutHighres>>,
    options: Options,
}

impl Model {
    async fn load(device: koharu_ml::Device, config: &KoharuLayoutHighresConfig) -> Result<Self> {
        Ok(Self {
            network: Arc::new(Mutex::new(KoharuLayoutHighres::load(device).await?)),
            options: config.options(),
        })
    }

    async fn run(&self, input: StageInput) -> Result<koharu_scene::Patch> {
        let page = input.page;
        let image = input
            .images
            .get(&input.scene, page, "source")
            .await?
            .ok_or_else(|| anyhow!("page {page} has no source image"))?;
        let layout = self.detect(image.clone()).await?;
        build_patch(&input, &image, layout, &generation(PRODUCER, MODEL_ID)?).await
    }

    async fn detect(&self, image: Arc<DynamicImage>) -> Result<Layout> {
        let network = self.network.clone();
        let options = self.options;
        tokio_rayon::spawn(move || {
            // The device's lock is held for the network alone; the work on the page's pixels that
            // lays the detections out doesn't need it.
            let detected = network
                .lock()
                .map_err(|_| anyhow!("layout model lock is poisoned"))?
                .inference(&image, &options)?;
            Ok(detected.layout(&image.to_rgb8()))
        })
        .await
    }
}

async fn build_patch(
    input: &StageInput,
    image: &DynamicImage,
    layout: Layout,
    generation: &Generation,
) -> Result<koharu_scene::Patch> {
    let page = input.page;
    let mut edit = input.scene.edit_as(generation.clone());
    edit.observe_subtree(page)?;
    detection::remove_previous_regions(input, &mut edit, generation)
        .context("failed to replace the previous detection regions")?;
    write_page(input, &mut edit, page, image, &layout, generation)
        .await
        .context("failed to write detection output")?;
    finish(edit)
}

async fn write_page(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    page: EntityId,
    image: &DynamicImage,
    layout: &Layout,
    generation: &Generation,
) -> Result<()> {
    let image = image.to_rgb8();
    let kept = |bbox: [f32; 4]| {
        input
            .region
            .is_none_or(|region| detection::intersects(bbox, region))
    };

    let typography = layout
        .lettering
        .par_iter()
        .map(|lettering| lettering.typography(&image))
        .collect::<Vec<_>>();

    // Panels carry only a box.
    for panel in layout.panels.iter().filter(|panel| kept(panel.bbox)) {
        let entity = edit
            .add_entity(page, At::End)
            .context("failed to create a detected panel")?;
        write_region(
            edit,
            entity,
            "panel",
            panel.score,
            &detection::rectangle_geometry(panel.bbox),
            generation,
        )?;
    }

    // A bubble out of the region keeps its place, as the index a lettering holds, but no entity.
    let bubbles = layout
        .bubbles
        .iter()
        .map(|bubble| {
            if !kept(bubble.bbox) {
                return Ok(None);
            }
            let entity = edit
                .add_entity(page, At::End)
                .context("failed to create a detected bubble")?;
            let geometry = outline_geometry(&bubble.outline)
                .unwrap_or_else(|| detection::rectangle_geometry(bubble.bbox));
            write_region(edit, entity, "bubble", bubble.score, &geometry, generation)?;
            Ok(Some(entity))
        })
        .collect::<Result<Vec<Option<EntityId>>>>()?;

    let text_group = input.scene.page(page)?.text_group()?;
    let managed_text_group = if let Some(group) = text_group {
        input
            .scene
            .component::<EntityOrigin>(group.id())?
            .is_some_and(|origin| origin.origin != Origin::User)
            .then_some(group.id())
    } else {
        None
    };

    let mut regions: Vec<Option<EntityId>> = vec![None; layout.lettering.len()];
    for (index, (lettering, measured)) in layout.lettering.iter().zip(&typography).enumerate() {
        if !kept(lettering.bbox) {
            continue;
        }
        let bubble = lettering
            .bubble
            .and_then(|bubble| bubbles.get(bubble).copied().flatten());
        let (region, layer) =
            write_lettering(edit, page, lettering, measured.as_ref(), bubble, generation)
                .with_context(|| format!("failed to write lettering {index}"))?;
        regions[index] = Some(region);
        if let Some(group) = managed_text_group {
            edit.move_entity(layer, Some(group), At::End)
                .context("failed to place the detected text layer in its group")?;
        }
    }

    write_mask(input, edit, page, layout, &typography, &image, &regions).await
}

/// Writes a detected region's geometry, kind, and analysis to `entity`.
fn write_region(
    edit: &mut koharu_scene::Edit,
    entity: EntityId,
    label: &str,
    score: f32,
    geometry: &Geometry,
    generation: &Generation,
) -> Result<()> {
    let kind = detection::region_kind(label)?;
    edit.set(entity, geometry)
        .context("failed to set detected region geometry")?;
    edit.set(
        entity,
        &Region {
            origin: Origin::Generated(generation.clone()),
            kind: kind.clone(),
            label: Some(label.to_owned()),
        },
    )
    .context("failed to set detected region metadata")?;
    edit.set(
        entity,
        &DetectionAnalysis {
            origin: Origin::Generated(generation.clone()),
            labels: vec![DetectionLabel {
                kind,
                confidence: score,
            }],
        },
    )
    .context("failed to set detection analysis")?;
    Ok(())
}

/// Writes a lettering as a text region, with its content and layer, and returns the layer.
fn write_lettering(
    edit: &mut koharu_scene::Edit,
    page: EntityId,
    lettering: &Lettering,
    measured: Option<&Measured>,
    bubble: Option<EntityId>,
    generation: &Generation,
) -> Result<(EntityId, EntityId)> {
    let entity = edit
        .add_entity(page, At::End)
        .context("failed to create a detected region")?;
    let tilt = measured.map_or(0.0, |found| found.tilt);
    let geometry = turned_geometry(lettering.bbox, tilt);
    let label = match lettering.kind {
        Kind::Text => "text",
        Kind::Onomatopoeia => "onomatopoeia",
    };
    edit.set(entity, &geometry)
        .context("failed to set detected region geometry")?;
    edit.set(
        entity,
        &Region {
            origin: Origin::Generated(generation.clone()),
            kind: detection::region_kind("text")?,
            label: Some(label.to_owned()),
        },
    )
    .context("failed to set detected region metadata")?;
    edit.set(
        entity,
        &DetectionAnalysis {
            origin: Origin::Generated(generation.clone()),
            labels: vec![DetectionLabel {
                kind: detection::region_kind("text")?,
                confidence: lettering.score,
            }],
        },
    )
    .context("failed to set detection analysis")?;

    let content = edit.add_text_content(page, At::End)?;
    let layer = edit.add_text_layer(
        page,
        At::End,
        content,
        &TextLayout {
            origin: Origin::Generated(generation.clone()),
            kind: TextLayoutKind::Paragraph,
            angle_degrees: None,
        },
    )?;

    let [x0, y0, x1, y1] = lettering.bbox;
    let vertical = measured.map_or(y1 - y0 > x1 - x0, |found| found.vertical);
    let opaque = |color: [u8; 3]| [color[0], color[1], color[2], u8::MAX];
    let mut extensions = BTreeMap::new();
    if let Some(found) = measured {
        extensions.insert(GLYPH_SIZE.to_owned(), found.size.to_string());
    }
    if let Some(room) = &lettering.room {
        extensions.insert(ROOM.to_owned(), room.to_svg());
    }
    edit.set(
        layer,
        &Typography {
            origin: Origin::Generated(generation.clone()),
            preferred_font: None,
            font_weight: None,
            font_style: None,
            size: None,
            auto_fit: true,
            // The ink is kept even when the lettering has an outline, because dropping it would
            // turn coloured lettering into the renderer's black default.
            color: measured.and_then(|found| found.ink).map(opaque),
            stroke_color: measured
                .and_then(|found| found.outline)
                .map(|outline| opaque(outline.color)),
            stroke_width: measured
                .and_then(|found| found.outline)
                .map(|outline| outline.width),
            alignment: None,
            writing_mode: Some(if vertical {
                WritingMode::Vertical
            } else {
                WritingMode::Horizontal
            }),
            extensions,
        },
    )
    .context("failed to set detected typography")?;
    edit.relate::<RecognizedFrom>(content, entity)
        .context("failed to associate detected text content with its region")?;

    detection::write_text_role(
        edit,
        content,
        match (lettering.kind, bubble) {
            (Kind::Onomatopoeia, _) => ROLE_SOUND_EFFECT,
            (Kind::Text, Some(_)) => ROLE_DIALOGUE,
            (Kind::Text, None) => ROLE_FREE_TEXT,
        },
        generation,
    )
    .context("failed to set the detected text role")?;
    match bubble {
        Some(bubble) => {
            edit.relate::<Inside>(entity, bubble)?;
            edit.relate::<FlowsIn>(layer, bubble)?;
        }
        None => {
            edit.relate::<FitsTo>(layer, entity)?;
        }
    }
    Ok((entity, layer))
}

/// The box `bbox` that a lettering turned by `tilt` degrees clockwise, about its centre,
/// fills the corners of: the box, turned back, is the lettering's own, as in the layout
/// model's own geometry. Tilts are within ±45°.
fn turned_geometry([left, top, right, bottom]: [f32; 4], tilt: f32) -> Geometry {
    let (x0, y0, x1, y1) = (
        f64::from(left),
        f64::from(top),
        f64::from(right),
        f64::from(bottom),
    );
    let (width, height) = (x1 - x0, y1 - y0);
    let angle = f64::from(tilt).to_radians();
    let (sin, cos) = angle.sin_cos();
    let turn = cos * cos - sin * sin;
    let inner_width = (width * cos.abs() - height * sin.abs()) / turn;
    let inner_height = (height * cos.abs() - width * sin.abs()) / turn;
    if tilt == 0.0 || turn <= f64::EPSILON || inner_width < 1.0 || inner_height < 1.0 {
        return detection::rectangle_geometry([left, top, right, bottom]);
    }
    let (center_x, center_y) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    Geometry {
        origin: Origin::User,
        points: [
            (-inner_width * 0.5, -inner_height * 0.5),
            (inner_width * 0.5, -inner_height * 0.5),
            (inner_width * 0.5, inner_height * 0.5),
            (-inner_width * 0.5, inner_height * 0.5),
        ]
        .map(|(x, y)| Point {
            x: center_x + x * cos - y * sin,
            y: center_y + x * sin + y * cos,
        })
        .into(),
    }
}

/// The polygon a bubble's outline flattens to, or `None` where it is not a closed shape.
fn outline_geometry(outline: &BezPath) -> Option<Geometry> {
    let mut points = Vec::new();
    kurbo::flatten(outline.iter(), 0.25, |element| match element {
        PathEl::MoveTo(point) | PathEl::LineTo(point) => points.push(Point {
            x: point.x,
            y: point.y,
        }),
        _ => {}
    });
    // The closing line goes back to the first point.
    if points.len() > 1 && points.first() == points.last() {
        points.pop();
    }
    (points.len() >= 3).then_some(Geometry {
        origin: Origin::User,
        points,
    })
}

/// A lettering's mask grown by `GROW` pixels, over the rectangle `[left, top, right, bottom]` it
/// covers on the page: the mask the clean-up shows through, since slivers of letter outlines lie
/// just outside the glyphs. A lettering's mask also reaches a glyph's size past either end of its
/// lines, but never into another lettering's box.
fn grown(
    mask: &Mask,
    bbox: [f32; 4],
    reach: [f32; 2],
    others: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Option<([i64; 4], GrayImage)> {
    if mask.width == 0 || mask.height == 0 {
        return None;
    }
    let within = |[left, top, right, bottom]: [f32; 4], [across, down]: [f32; 2], (x, y)| {
        (left - across..=right + across).contains(&x) && (top - down..=bottom + down).contains(&y)
    };
    let inside = |x: u32, y: u32| {
        let at = ((mask.x + x) as f32 + 0.5, (mask.y + y) as f32 + 0.5);
        within(bbox, [0.0; 2], at)
            || (within(bbox, reach, at) && !others.iter().any(|other| within(*other, [0.0; 2], at)))
    };
    let mut canvas = GrayImage::new(mask.width + 2 * GROW, mask.height + 2 * GROW);
    for (at, &value) in mask.pixels.iter().enumerate() {
        let (x, y) = (at as u32 % mask.width, at as u32 / mask.width);
        if inside(x, y) {
            canvas.put_pixel(x + GROW, y + GROW, Luma([value]));
        }
    }
    let canvas = dilate(&canvas, Norm::LInf, GROW as u8);
    // The canvas's corner on the page, and the part of it on the page.
    let (left, top) = (
        i64::from(mask.x) - i64::from(GROW),
        i64::from(mask.y) - i64::from(GROW),
    );
    let right = (left + i64::from(canvas.width())).min(i64::from(width));
    let bottom = (top + i64::from(canvas.height())).min(i64::from(height));
    (right > left.max(0) && bottom > top.max(0)).then_some(([left, top, right, bottom], canvas))
}

/// Writes the page's text mask: every lettering's, grown, in a page-sized image.
async fn write_mask(
    input: &StageInput,
    edit: &mut koharu_scene::Edit,
    page: EntityId,
    layout: &Layout,
    typography: &[Option<Measured>],
    image: &RgbImage,
    regions: &[Option<EntityId>],
) -> Result<()> {
    let (width, height) = image.dimensions();
    let boxes = layout
        .lettering
        .iter()
        .map(|lettering| lettering.bbox)
        .collect::<Vec<_>>();
    let grown = layout
        .lettering
        .par_iter()
        .enumerate()
        .filter_map(|(index, lettering)| {
            let others = boxes
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != index)
                .map(|(_, bbox)| *bbox)
                .collect::<Vec<_>>();
            // Along its lines: a glyph's size, past either end.
            let reach = typography[index]
                .as_ref()
                .map_or([0.0; 2], |found| match found.vertical {
                    true => [0.0, found.size],
                    false => [found.size, 0.0],
                });
            grown(
                &lettering.mask,
                lettering.bbox,
                reach,
                &others,
                width,
                height,
            )
            .map(|grown| (index, grown))
        })
        .collect::<Vec<_>>();

    let mut mask = GrayImage::new(width, height);
    for (index, ([left, top, right, bottom], canvas)) in grown {
        // The lettering's own mask, over the part of its rectangle on the page, kept for what reads
        // and cleans each lettering: the neighbours' glyphs are blanked from its crop, and its
        // block is the paper it fills.
        if let Some(region) = regions[index] {
            let (x, y) = (left.max(0), top.max(0));
            let part = image::imageops::crop_imm(
                &canvas,
                (x - left) as u32,
                (y - top) as u32,
                (right - x) as u32,
                (bottom - y) as u32,
            )
            .to_image();
            let mut bytes = Cursor::new(Vec::new());
            PngEncoder::new_with_quality(&mut bytes, CompressionType::Fast, FilterType::NoFilter)
                .write_image(
                part.as_raw(),
                part.width(),
                part.height(),
                ExtendedColorType::L8,
            )?;
            edit.set_asset(
                region,
                &AssetRole::new(super::BLOCK_MASK)?,
                AssetInput::new(
                    Arc::<[u8]>::from(bytes.into_inner()),
                    "image/png",
                    AssetMetadata {
                        width: Some(part.width()),
                        height: Some(part.height()),
                        attributes: BTreeMap::from([
                            ("x".to_owned(), x.to_string()),
                            ("y".to_owned(), y.to_string()),
                        ]),
                    },
                ),
            )?;
        }
        for y in top.max(0)..bottom {
            for x in left.max(0)..right {
                if canvas.get_pixel((x - left) as u32, (y - top) as u32).0[0] != 0 {
                    mask.put_pixel(x as u32, y as u32, Luma([u8::MAX]));
                }
            }
        }
    }
    if let Some(bounds) = input.region {
        detection::preserve_mask_outside_region(input, page, "text-mask", bounds, &mut mask)
            .await?;
    }
    let mut bytes = Cursor::new(Vec::new());
    PngEncoder::new_with_quality(&mut bytes, CompressionType::Fast, FilterType::NoFilter)
        .write_image(
            mask.as_raw(),
            mask.width(),
            mask.height(),
            ExtendedColorType::L8,
        )?;
    edit.set_asset(
        page,
        &AssetRole::new("text-mask")?,
        AssetInput::new(
            Arc::<[u8]>::from(bytes.into_inner()),
            "image/png",
            AssetMetadata {
                width: Some(width),
                height: Some(height),
                attributes: BTreeMap::new(),
            },
        ),
    )?;
    edit.remove_asset(page, &AssetRole::new("bubble-mask")?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_untilted_lettering_keeps_its_box() {
        let geometry = turned_geometry([10.0, 20.0, 110.0, 70.0], 0.0);
        assert_eq!(
            geometry,
            detection::rectangle_geometry([10.0, 20.0, 110.0, 70.0])
        );
    }

    #[test]
    fn a_tilted_lettering_turns_back_to_its_own_box() {
        // A 100 x 40 box turned 10° clockwise about (50, 20) fills these corners.
        let angle = 10f64.to_radians();
        let (sin, cos) = angle.sin_cos();
        let (width, height) = (100.0 * cos + 40.0 * sin, 100.0 * sin + 40.0 * cos);
        let bbox = [
            (50.0 - width / 2.0) as f32,
            (20.0 - height / 2.0) as f32,
            (50.0 + width / 2.0) as f32,
            (20.0 + height / 2.0) as f32,
        ];
        let geometry = turned_geometry(bbox, 10.0);
        let [first, second, _, third] = [
            geometry.points[0],
            geometry.points[1],
            geometry.points[2],
            geometry.points[3],
        ];
        let side = |a: Point, b: Point| ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt();
        assert!((side(first, second) - 100.0).abs() < 0.5);
        assert!((side(first, third) - 40.0).abs() < 0.5);
    }

    #[test]
    fn a_bubble_outline_flattens_to_its_polygon() {
        let mut outline = BezPath::new();
        outline.move_to((0.0, 0.0));
        outline.line_to((10.0, 0.0));
        outline.line_to((10.0, 10.0));
        outline.line_to((0.0, 10.0));
        outline.close_path();
        let geometry = outline_geometry(&outline).unwrap();
        assert_eq!(geometry.points.len(), 4);
    }

    #[test]
    fn a_mask_grows_past_its_glyphs_but_not_into_other_lettering() {
        let mask = Mask {
            x: 10,
            y: 10,
            width: 1,
            height: 1,
            pixels: vec![255],
        };
        let bbox = [10.0, 10.0, 11.0, 11.0];
        let (corners, canvas) = grown(&mask, bbox, [0.0; 2], &[], 100, 100).unwrap();
        // A pixel grown by 3 on every side is 7 across, over the canvas's own margin.
        assert_eq!(corners, [7, 7, 14, 14]);
        let covered = canvas.pixels().filter(|pixel| pixel.0[0] != 0).count();
        assert_eq!(covered, 49);
    }
}
