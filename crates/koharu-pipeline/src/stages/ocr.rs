use std::sync::{Arc, Mutex};

use super::{BlockMask, StageInput, StageProcessor, clean::Rect, finish, generation};
use crate::{ModelCell, OcrModel, scope::geometry_extents};
use anyhow::{Context as _, Result, anyhow, bail};
use async_trait::async_trait;
use image::DynamicImage;
use koharu_ml::{
    baberu_ocr::BaberuOcr, hayai_ocr::HayaiOcr, hayai_ocr_v27::HayaiOcrV27, manga_ocr::MangaOcr,
    manga_ocr_ar::MangaOcrAr, paddle_ocr_vl::PaddleOCRVLTask,
    paddle_ocr_vl_quantized::PaddleOCRVLQuantized, pp_ocr_v6_manga::PpOcrV6Manga,
};
use koharu_scene::{
    Authored, EntityId, Geometry, LanguageTag, OcrAnalysis, Origin, RecognizedFrom, Region,
    RegionSpec, SourceText, TextDirection, TextRegion,
};

const PRODUCER: &str = "dev.koharu.pipeline.ocr";

pub(super) struct Processor {
    config: OcrModel,
    device: koharu_ml::Device,
    model: ModelCell<Model>,
}

impl Processor {
    pub(super) fn new(config: OcrModel, device: koharu_ml::Device) -> Self {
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
        match self.config {
            OcrModel::MangaOcr => "manga-ocr",
            OcrModel::MangaOcrAr => "manga-ocr-ar",
            OcrModel::BaberuOcr => "baberu-ocr",
            OcrModel::HayaiOcr => "hayai-ocr",
            OcrModel::HayaiOcrV27 => "hayai-ocr-v2.7",
            OcrModel::PaddleOcrVl1_6 => "paddleocr-vl-1.6",
            OcrModel::PpOcrV6Manga => "pp-ocrv6-manga",
        }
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
            .ok_or_else(|| anyhow!("OCR model is not loaded"))?
            .run(input)
            .await
    }
}

enum Model {
    Manga(Arc<Mutex<MangaOcr>>),
    MangaAr(Arc<Mutex<MangaOcrAr>>),
    Baberu(Arc<Mutex<BaberuOcr>>),
    Hayai(Arc<Mutex<HayaiOcr>>),
    HayaiV27(Arc<Mutex<HayaiOcrV27>>),
    Paddle(Arc<Mutex<PaddleOCRVLQuantized>>),
    PpOcrV6Manga(Arc<Mutex<PpOcrV6Manga>>),
}

impl Model {
    async fn load(device: koharu_ml::Device, config: &OcrModel) -> Result<Self> {
        match config {
            OcrModel::MangaOcr => Ok(Self::Manga(Arc::new(Mutex::new(
                MangaOcr::load(device).await?,
            )))),
            OcrModel::MangaOcrAr => Ok(Self::MangaAr(Arc::new(Mutex::new(
                MangaOcrAr::load(device).await?,
            )))),
            OcrModel::BaberuOcr => Ok(Self::Baberu(Arc::new(Mutex::new(
                BaberuOcr::load(device).await?,
            )))),
            OcrModel::HayaiOcr => Ok(Self::Hayai(Arc::new(Mutex::new(
                HayaiOcr::load(device).await?,
            )))),
            OcrModel::HayaiOcrV27 => Ok(Self::HayaiV27(Arc::new(Mutex::new(
                HayaiOcrV27::load(device).await?,
            )))),
            OcrModel::PaddleOcrVl1_6 => Ok(Self::Paddle(Arc::new(Mutex::new(
                PaddleOCRVLQuantized::load(device).await?,
            )))),
            OcrModel::PpOcrV6Manga => Ok(Self::PpOcrV6Manga(Arc::new(Mutex::new(
                PpOcrV6Manga::load(device).await?,
            )))),
        }
    }

    async fn run(&self, input: StageInput) -> Result<koharu_scene::Patch> {
        let model_name = match self {
            Self::Manga(_) => "manga-ocr",
            Self::MangaAr(_) => "manga-ocr-ar",
            Self::Baberu(_) => "baberu-ocr",
            Self::Hayai(_) => "hayai-ocr",
            Self::HayaiV27(_) => "hayai-ocr-v2.7",
            Self::Paddle(_) => "paddleocr-vl-1.6",
            Self::PpOcrV6Manga(_) => "pp-ocrv6-manga",
        };
        let page = input.page;
        let mut targets = Vec::new();
        let masks = super::block_masks(&input).await?;
        let source = input
            .images
            .get(&input.scene, page, "source")
            .await?
            .ok_or_else(|| anyhow!("page {page} has no source image"))?;
        for entity in input.scene.descendants(page)? {
            let region = entity.id();
            if !input.contains_entity(region)? {
                continue;
            }
            let is_text_region = input
                .scene
                .component::<Region>(region)?
                .is_some_and(|value| value.kind == TextRegion::kind());
            if !is_text_region {
                continue;
            }
            let geometry = input
                .scene
                .component::<Geometry>(region)?
                .ok_or_else(|| anyhow!("text region {region} has no geometry"))?;
            let (rect, crop) = crop(&source, &geometry)
                .with_context(|| format!("text region {region} is outside its source image"))?;
            let crop = blank(crop, rect, region, &masks);
            for relation in input.scene.relations_to_as::<RecognizedFrom>(region) {
                let content = relation.value().source;
                let previous = input.scene.component::<SourceText>(content)?;
                if previous
                    .as_ref()
                    .is_some_and(|value| matches!(value.text.origin, Origin::User))
                {
                    continue;
                }
                targets.push(OcrTarget {
                    content,
                    region,
                    geometry: geometry.clone(),
                    previous,
                    image: crop.clone(),
                });
            }
        }

        let results = match self {
            Self::Manga(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model.inference(image)
                })
                .await?
            }
            Self::MangaAr(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model
                        .inference(std::slice::from_ref(image))?
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("manga-ocr-ar returned no text"))
                })
                .await?
            }
            Self::Baberu(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model.inference(image)
                })
                .await?
            }
            Self::Hayai(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model.inference(image)
                })
                .await?
            }
            Self::HayaiV27(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model
                        .inference(std::slice::from_ref(image))?
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("hayai-ocr-v2.7 returned no text"))
                })
                .await?
            }
            Self::Paddle(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    Ok(model.inference(image, PaddleOCRVLTask::Ocr)?.text)
                })
                .await?
            }
            Self::PpOcrV6Manga(model) => {
                infer_text(model.clone(), targets, |model, image| {
                    model.inference(image)
                })
                .await?
            }
        };

        let generation = generation(PRODUCER, model_name)?;
        let mut edit = input.scene.edit_as(generation.clone());
        edit.observe_assets(page)?;
        for result in &results {
            edit.observe::<Region>(result.region)?;
            edit.observe::<Geometry>(result.region)?;
            edit.observe::<SourceText>(result.content)?;
        }
        for result in results {
            let language = result
                .previous
                .and_then(|value| value.language)
                .or_else(|| LanguageTag::new("ja-JP").ok());
            edit.set(
                result.content,
                &SourceText {
                    text: Authored::generated(result.text, generation.clone()),
                    language,
                },
            )?;
            let (min_x, min_y, max_x, max_y) = geometry_extents(&result.geometry)
                .ok_or_else(|| anyhow!("text region {} has empty geometry", result.region))?;
            edit.set(
                result.region,
                &OcrAnalysis {
                    origin: Origin::Generated(generation.clone()),
                    direction: if max_y - min_y >= (max_x - min_x) * 1.15 {
                        TextDirection::Vertical
                    } else {
                        TextDirection::Horizontal
                    },
                    confidence: None,
                    line_boundaries: Vec::new(),
                },
            )?;
        }
        finish(edit)
    }
}

struct OcrTarget {
    content: EntityId,
    region: EntityId,
    geometry: Geometry,
    previous: Option<SourceText>,
    image: DynamicImage,
}

struct OcrResult {
    content: EntityId,
    region: EntityId,
    geometry: Geometry,
    previous: Option<SourceText>,
    text: String,
}

async fn infer_text<M: Send + 'static>(
    model: Arc<Mutex<M>>,
    targets: Vec<OcrTarget>,
    inference: impl Fn(&M, &DynamicImage) -> Result<String> + Send + Sync + 'static,
) -> Result<Vec<OcrResult>> {
    tokio_rayon::spawn(move || {
        let model = model
            .lock()
            .map_err(|_| anyhow!("OCR model lock is poisoned"))?;
        targets
            .into_iter()
            .map(|target| {
                Ok(OcrResult {
                    content: target.content,
                    region: target.region,
                    geometry: target.geometry,
                    previous: target.previous,
                    text: normalize_ocr_text(inference(&model, &target.image)?),
                })
            })
            .collect()
    })
    .await
}

// Manga OCR can emit replacement-box glyphs for an isolated Japanese ellipsis.
// Normalize only an all-placeholder sequence so ordinary OCR output is preserved.
fn normalize_ocr_text(text: String) -> String {
    let visible = text
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect::<Vec<_>>();
    if visible.len() >= 2
        && visible
            .iter()
            .all(|character| matches!(character, '☐' | '□' | '▢' | '▣' | '�'))
    {
        "…".to_owned()
    } else {
        text
    }
}

/// The scan inside the region's frame, and the rectangle of the page it is.
fn crop(source: &DynamicImage, geometry: &Geometry) -> Result<(Rect, DynamicImage)> {
    let (min_x, min_y, max_x, max_y) =
        geometry_extents(geometry).ok_or_else(|| anyhow!("geometry is empty"))?;
    let x = min_x.floor().max(0.0) as u32;
    let y = min_y.floor().max(0.0) as u32;
    let right = max_x.ceil().max(0.0).min(f64::from(source.width())) as u32;
    let bottom = max_y.ceil().max(0.0).min(f64::from(source.height())) as u32;
    if right <= x || bottom <= y {
        bail!("geometry does not overlap the image");
    }
    let rect = Rect {
        x: x as i32,
        y: y as i32,
        width: right - x,
        height: bottom - y,
    };
    Ok((rect, source.crop_imm(x, y, right - x, bottom - y)))
}

/// `crop`, the scan over `rect`, with the pixels of the other regions' masks that region `own`'s
/// mask doesn't hold blanked in the crop's median colour: a frame can reach over a neighbour's
/// lettering, which would be read as this region's.
fn blank(crop: DynamicImage, rect: Rect, own: EntityId, masks: &[BlockMask]) -> DynamicImage {
    let mut crop = crop.to_rgb8();
    let held = |masks: &[&BlockMask], x: i32, y: i32| {
        masks.iter().any(|block| {
            let (mx, my) = (x - block.rect.x, y - block.rect.y);
            mx >= 0
                && my >= 0
                && (mx as u32) < block.mask.width()
                && (my as u32) < block.mask.height()
                && block.mask.get_pixel(mx as u32, my as u32).0[0] != 0
        })
    };
    let (others, mine): (Vec<_>, Vec<_>) = masks.iter().partition(|block| block.region != own);
    let blanks = crop
        .enumerate_pixels()
        .filter(|(x, y, _)| {
            let (px, py) = (rect.x + *x as i32, rect.y + *y as i32);
            held(&others, px, py) && !held(&mine, px, py)
        })
        .map(|(x, y, _)| (x, y))
        .collect::<Vec<_>>();
    if blanks.is_empty() {
        return DynamicImage::ImageRgb8(crop);
    }
    let median: [u8; 3] = std::array::from_fn(|channel| {
        let mut values: Vec<u8> = crop.pixels().map(|pixel| pixel.0[channel]).collect();
        values.sort_unstable();
        values.get(values.len() / 2).copied().unwrap_or(u8::MAX)
    });
    for (x, y) in blanks {
        crop.put_pixel(x, y, image::Rgb(median));
    }
    DynamicImage::ImageRgb8(crop)
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
    use koharu_scene::EntityId;

    use super::{BlockMask, Rect, blank, normalize_ocr_text};

    #[test]
    fn a_neighbours_lettering_is_blanked_from_the_crop_but_not_our_own() {
        // A white crop, 20 x 10, over the page at (100, 50): our ink on the left, a neighbour's
        // ink on the right, and the neighbour's mask reaching over a stroke of ours.
        let mut image = RgbImage::from_pixel(20, 10, Rgb([255, 255, 255]));
        for y in 0..10 {
            for x in [2, 3, 4, 14, 15, 16, 8] {
                image.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        let rect = Rect {
            x: 100,
            y: 50,
            width: 20,
            height: 10,
        };
        let mask = |x0: u32, x1: u32| GrayImage::from_fn(x1 - x0, 10, |_, _| Luma([255]));
        let (own, other) = (EntityId::new(), EntityId::new());
        let masks = vec![
            // Ours covers x 1..9 of the crop, the neighbour's x 7..18 of it: x 8 is in both.
            BlockMask {
                region: own,
                rect: Rect {
                    x: 101,
                    y: 50,
                    width: 8,
                    height: 10,
                },
                mask: mask(0, 8),
            },
            BlockMask {
                region: other,
                rect: Rect {
                    x: 107,
                    y: 50,
                    width: 11,
                    height: 10,
                },
                mask: mask(0, 11),
            },
        ];
        let blanked = blank(DynamicImage::ImageRgb8(image), rect, own, &masks).to_rgb8();
        // The neighbour's glyphs are gone, ours stay, and the stroke both hold stays as ours.
        for x in [14, 15, 16] {
            assert_eq!(blanked.get_pixel(x, 5).0, [255, 255, 255], "x {x}");
        }
        for x in [2, 3, 4, 8] {
            assert_eq!(blanked.get_pixel(x, 5).0, [0, 0, 0], "x {x}");
        }
    }

    #[test]
    fn repeated_placeholder_glyphs_are_an_ellipsis() {
        assert_eq!(normalize_ocr_text("☐ ☐ ☐".to_owned()), "…");
        assert_eq!(normalize_ocr_text("□\n□".to_owned()), "…");
    }

    #[test]
    fn ordinary_text_and_single_boxes_are_unchanged() {
        assert_eq!(normalize_ocr_text("待って…".to_owned()), "待って…");
        assert_eq!(normalize_ocr_text("☐".to_owned()), "☐");
    }
}
