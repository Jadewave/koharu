use std::{
    collections::BTreeMap,
    io::Cursor,
    sync::{Arc, Mutex},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use async_trait::async_trait;
use image::{
    DynamicImage, GenericImageView as _, GrayImage, ImageFormat, Luma, Rgba, RgbImage, RgbaImage,
};
use koharu_ml::{
    flux3_klein::{self, Flux3Klein},
    ideogram4_6::{self, Ideogram46},
    lama::{InpaintRequest, LaMa},
    qwen_image::{self, QwenImage},
    qwen_image_uncensored::{self, QwenImageUncensored},
};
use koharu_scene::{
    AssetInput, AssetMetadata, AssetRole, At, BubbleRegion, EntityOrigin, Geometry, Origin,
    PanelRegion, RasterLayer, RasterLayerKind, Region, RegionSpec, TextRegion,
};
use serde::{Deserialize, Serialize};
use specta::Type;

use super::clean::{self, clean};
use super::scope_mask::{self, TextArea, TextKind};
use super::{StageInput, StageProcessor, finish, generation};
use crate::{InpaintScope, InpaintingModel, ModelCell};

const PRODUCER: &str = "dev.koharu.pipeline.inpainting";
/// The attribute of the cleanup layer's source image that tells which text it erased
/// (`InpaintScope::as_str`). A layer without it erased all the text.
const SCOPE_ATTRIBUTE: &str = "scope";
/// The longest side of a window a model that redraws one crop at a time is shown, as the tiles it
/// was shown before were: the diffusion models read a window whole, and LaMa and AOT take any.
const WINDOW: u32 = 768;

/// What every edit model is asked when it redraws a window.
const ALL_TEXT_PROMPT: &str = "Remove all the text, including dialogue, sound effects, and handwritten notes.\nLeave speech bubbles empty and keep everything else exactly the same.";
const DIALOGUE_PROMPT: &str = "Remove only the dialogue written inside the speech bubbles.\nLeave the speech bubbles empty, and keep every other text and everything else exactly the same.";
const NO_SFX_PROMPT: &str = "Remove the dialogue, narration, captions and signs, both inside and outside speech bubbles.\nLeave speech bubbles empty, keep the sound effects drawn into the art, and keep everything else exactly the same.";
const FREE_TEXT_PROMPT: &str = "Remove only the text written outside speech bubbles, including spoken lines, narration, captions and signs.\nKeep the text inside the speech bubbles, the sound effects, and everything else exactly the same.";

/// The settings of an image-edit model, which redraws a window after an instruction rather than
/// filling the mask as LaMa does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct EditInpaintConfig {
    /// The instruction the model is given for every window. The default one follows the text the
    /// stage is set to erase (all of it, only the dialogue, or only the free text); one the user
    /// wrote is sent as it is.
    pub prompt: String,
}

impl Default for EditInpaintConfig {
    fn default() -> Self {
        Self {
            prompt: ALL_TEXT_PROMPT.to_owned(),
        }
    }
}

impl EditInpaintConfig {
    /// The instruction for a run that erases `scope`.
    fn instruction(&self, scope: InpaintScope) -> String {
        if self.prompt != ALL_TEXT_PROMPT {
            return self.prompt.clone();
        }
        match scope {
            InpaintScope::All => ALL_TEXT_PROMPT,
            InpaintScope::NoSfx => NO_SFX_PROMPT,
            InpaintScope::Dialogue => DIALOGUE_PROMPT,
            InpaintScope::FreeText => FREE_TEXT_PROMPT,
        }
        .to_owned()
    }
}

pub(super) struct Processor {
    config: InpaintingModel,
    scope: InpaintScope,
    device: koharu_ml::Device,
    model: ModelCell<Model>,
}

impl Processor {
    pub(super) fn new(
        config: InpaintingModel,
        scope: InpaintScope,
        device: koharu_ml::Device,
    ) -> Result<Self> {
        match &config {
            InpaintingModel::LaMa {} => {}
            InpaintingModel::Flux3Klein(settings)
            | InpaintingModel::QwenImage(settings)
            | InpaintingModel::QwenImageUncensored(settings)
            | InpaintingModel::Ideogram46(settings) => {
                ensure!(
                    !settings.prompt.contains('\0'),
                    "the inpainting prompt contains NUL"
                );
            }
        }

        Ok(Self {
            config,
            scope,
            device,
            model: ModelCell::new(),
        })
    }
}

#[async_trait]
impl StageProcessor for Processor {
    fn model(&self) -> &'static str {
        match self.config {
            InpaintingModel::LaMa {} => "lama",
            InpaintingModel::Flux3Klein(_) => "flux3-klein",
            InpaintingModel::QwenImage(_) => "qwen-image",
            InpaintingModel::QwenImageUncensored(_) => "qwen-image-uncensored",
            InpaintingModel::Ideogram46(_) => "ideogram-4.6",
        }
    }

    fn skip(&self, input: &StageInput) -> Result<bool> {
        if input.inpainting_mask.is_some() {
            return Ok(false);
        }
        let source = AssetRole::new("source")?;
        for entity in input.scene.children(input.page)? {
            if input
                .scene
                .component::<RasterLayer>(entity)?
                .is_some_and(|layer| layer.kind == RasterLayerKind::Cleanup)
                && let Some(asset) = input.scene.asset(entity, &source)?
            {
                // A page cleaned of only its dialogue still has free text to erase, and the
                // other way round: it is skipped only when its layer already covers the scope.
                return Ok(self.scope.covered_by(cleaned_scope(&asset.metadata.attributes)));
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
            .ok_or_else(|| anyhow!("inpainting model is not loaded"))?
            .run(input, self.scope)
            .await
    }
}

/// An image-edit model, loaded.
enum Editor {
    Flux3(Flux3Klein),
    Qwen(QwenImage),
    QwenUncensored(QwenImageUncensored),
    Ideogram(Ideogram46),
}

impl Editor {
    /// `image` edited after `prompt`, on the model's own grid and as large as it drew it.
    fn edit(&self, image: &RgbImage, prompt: &str) -> Result<RgbImage> {
        // The edit models are given at most a megapixel: a window's tokens grow with its area and
        // their attention with its square.
        let reference = [DynamicImage::ImageRgb8(image.clone())];
        let side = (f64::from(image.width()) * f64::from(image.height()))
            .sqrt()
            .min(1024.0)
            .round() as u32;
        match self {
            Self::Flux3(model) => model
                .generate(
                    &reference,
                    prompt,
                    &flux3_klein::GenerateOptions {
                        max_reference_pixels: 1024 * 1024,
                        ..flux3_klein::GenerateOptions::default()
                    },
                )?
                .into_iter()
                .next()
                .context("FLUX.3 Image Klein returned no image"),
            Self::Qwen(model) => Ok(DynamicImage::ImageRgba8(
                model
                    .generate(
                        prompt,
                        &reference,
                        &qwen_image::Options {
                            output_resolution: side,
                            ..qwen_image::Options::default()
                        },
                    )?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Turbo returned no image")?,
            )
            .into_rgb8()),
            Self::QwenUncensored(model) => Ok(DynamicImage::ImageRgba8(
                model
                    .generate(
                        prompt,
                        &reference,
                        &qwen_image_uncensored::Options {
                            output_resolution: side,
                            ..qwen_image_uncensored::Options::default()
                        },
                    )?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Uncensored returned no image")?,
            )
            .into_rgb8()),
            Self::Ideogram(model) => model.generate(
                prompt,
                &reference,
                &ideogram4_6::Options {
                    max_reference_pixels: 1024 * 1024,
                    ..ideogram4_6::Options::default()
                },
            ),
        }
    }
}

enum Model {
    LaMa(Arc<Mutex<LaMa>>),
    Edit {
        name: &'static str,
        model: Arc<Mutex<Editor>>,
        config: EditInpaintConfig,
    },
}

impl Model {
    async fn load(device: koharu_ml::Device, config: &InpaintingModel) -> Result<Self> {
        let edit = |name, editor, config: &EditInpaintConfig| Self::Edit {
            name,
            model: Arc::new(Mutex::new(editor)),
            config: config.clone(),
        };
        Ok(match config {
            InpaintingModel::LaMa {} => Self::LaMa(Arc::new(Mutex::new(LaMa::load(device).await?))),
            InpaintingModel::Flux3Klein(config) => edit(
                "flux3-klein",
                Editor::Flux3(Flux3Klein::load(&device).await?),
                config,
            ),
            InpaintingModel::QwenImage(config) => edit(
                "qwen-image",
                Editor::Qwen(QwenImage::load(&device).await?),
                config,
            ),
            InpaintingModel::QwenImageUncensored(config) => edit(
                "qwen-image-uncensored",
                Editor::QwenUncensored(QwenImageUncensored::load(&device).await?),
                config,
            ),
            InpaintingModel::Ideogram46(config) => edit(
                "ideogram-4.6",
                Editor::Ideogram(Ideogram46::load(&device).await?),
                config,
            ),
        })
    }

    async fn run(&self, input: StageInput, scope: InpaintScope) -> Result<koharu_scene::Patch> {
        let mut prepared = prepare(&input, scope).await?;
        if prepared.mask.as_raw().iter().all(|value| *value == 0) {
            return finish(input.scene.edit());
        }
        let mask = prepared.mask.clone();
        let original = prepared.original.clone();
        let cleanup = prepared.cleanup.take();
        let cleanup_entity = prepared.cleanup_entity;
        let incremental = prepared.incremental;
        let mut attributes = std::mem::take(&mut prepared.attributes);
        if input.inpainting_mask.is_none() {
            let cleaned = prepared
                .cleaned
                .map_or(scope, |cleaned| scope.and(cleaned));
            attributes.insert(SCOPE_ATTRIBUTE.to_owned(), cleaned.as_str().to_owned());
        }
        let (model_name, image) = match self {
            Self::LaMa(model) => {
                let model = model.clone();
                (
                    "lama",
                    tokio_rayon::spawn(move || -> Result<DynamicImage> {
                        let model = model
                            .lock()
                            .map_err(|_| anyhow!("LaMa model lock is poisoned"))?;
                        clean(
                            &prepared.image,
                            &prepared.mask,
                            &prepared.layout,
                            u32::MAX,
                            |image, mask| {
                                Ok(DynamicImage::ImageRgb8(model.inference(
                                    image,
                                    mask,
                                    &InpaintRequest::default(),
                                )?))
                            },
                        )
                    })
                    .await?,
                )
            }
            Self::Edit {
                name,
                model,
                config,
            } => {
                let model = model.clone();
                let prompt = config.instruction(scope);
                (
                    *name,
                    tokio_rayon::spawn(move || -> Result<DynamicImage> {
                        let model = model
                            .lock()
                            .map_err(|_| anyhow!("inpainting model lock is poisoned"))?;
                        clean(
                            &prepared.image,
                            &prepared.mask,
                            &prepared.layout,
                            WINDOW,
                            |image, mask| {
                                let edited = model.edit(&image.to_rgb8(), &prompt)?;
                                Ok(clean::matched(&DynamicImage::ImageRgb8(edited), image, mask))
                            },
                        )
                    })
                    .await?,
                )
            }
        };
        let page = input.page;
        let manual = input.inpainting_mask.is_some();
        let mut edit = if manual {
            input.scene.edit()
        } else {
            input.scene.edit_as(generation(PRODUCER, model_name)?)
        };
        edit.observe_assets(page)?;
        if let Some(entity) = cleanup_entity {
            edit.observe::<RasterLayer>(entity)?;
            edit.observe_assets(entity)?;
        }
        let image = image.to_rgba8();
        if image.dimensions() != original.dimensions() || image.dimensions() != mask.dimensions() {
            bail!("inpainted image dimensions do not match page {page}");
        }
        // A manual brush stroke and the second half of a page (its dialogue was erased, now its
        // free text) both add to the layer that is already there.
        let mut overlay = if manual || incremental {
            cleanup.unwrap_or_else(|| RgbaImage::new(image.width(), image.height()))
        } else {
            RgbaImage::new(image.width(), image.height())
        };
        for (x, y, target) in overlay.enumerate_pixels_mut() {
            if mask.get_pixel(x, y)[0] < 127 {
                continue;
            }
            let generated = image.get_pixel(x, y);
            // Keep the complete cleanup mask opaque. Transparent texels next to
            // edited pixels let linear canvas sampling reveal the artwork below.
            *target = Rgba([generated[0], generated[1], generated[2], 255]);
        }
        let mut bytes = Cursor::new(Vec::new());
        let width = overlay.width();
        let height = overlay.height();
        DynamicImage::ImageRgba8(overlay).write_to(&mut bytes, ImageFormat::Png)?;
        let cleanup_entity = if let Some(entity) = cleanup_entity {
            if manual {
                let mut layer = input
                    .scene
                    .component::<RasterLayer>(entity)?
                    .context("cleanup entity has no raster layer component")?;
                let generated = layer.origin != Origin::User
                    || input
                        .scene
                        .component::<EntityOrigin>(entity)?
                        .is_some_and(|origin| origin.origin != Origin::User);
                if generated {
                    edit.promote_entity_to_user(entity)?;
                    layer.origin = Origin::User;
                    edit.set(entity, &layer)?;
                }
            }
            entity
        } else {
            let entity = edit.add_entity(page, At::Start)?;
            edit.set(
                entity,
                &RasterLayer {
                    origin: Origin::User,
                    name: "Cleanup".to_owned(),
                    kind: RasterLayerKind::Cleanup,
                },
            )?;
            entity
        };
        edit.set_asset(
            cleanup_entity,
            &AssetRole::new("source")?,
            AssetInput::new(
                Arc::<[u8]>::from(bytes.into_inner()),
                "image/png",
                AssetMetadata {
                    width: Some(width),
                    height: Some(height),
                    attributes,
                },
            ),
        )?;
        finish(edit)
    }
}

/// Where the page's text, balloons, and panels are, which the clean-up reads each lettering's
/// paper by.
fn layout(input: &StageInput) -> Result<clean::Layout> {
    let mut layout = clean::Layout::default();
    for entity in input.scene.descendants(input.page)? {
        let id = entity.id();
        let Some(region) = input.scene.component::<Region>(id)? else {
            continue;
        };
        let Some(geometry) = input.scene.component::<Geometry>(id)? else {
            continue;
        };
        let polygon = geometry
            .points
            .iter()
            .map(|point| (point.x as f32, point.y as f32))
            .collect::<Vec<_>>();
        if polygon.len() < 3 {
            continue;
        }
        let (mut left, mut top) = (f32::INFINITY, f32::INFINITY);
        let (mut right, mut bottom) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &(x, y) in &polygon {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
        let bounds = [left, top, right, bottom];
        if region.kind == BubbleRegion::kind() {
            layout.balloons.push(polygon);
        } else if region.kind == PanelRegion::kind() {
            layout.panels.push(bounds);
        } else if region.kind == TextRegion::kind() {
            layout.texts.push(bounds);
        }
    }
    Ok(layout)
}

/// What an existing cleanup layer's source image says about the text it erased.
fn cleaned_scope(attributes: &BTreeMap<String, String>) -> InpaintScope {
    attributes
        .get(SCOPE_ATTRIBUTE)
        .and_then(|value| InpaintScope::parse(value))
        .unwrap_or(InpaintScope::All)
}

/// The region kind RF-DETR's sound effects are filed under: its `onomatopoeia` class has no
/// region kind of its own, and every other class does.
const UNKNOWN_REGION: &str = "dev.koharu.region.unknown";

/// The lettering of the page, each region with its kind. The role of the region's text decides,
/// so a role the user changed in the editor counts; a text without one is dialogue when its
/// region lies inside a speech balloon.
fn text_areas(input: &StageInput) -> Result<Vec<TextArea>> {
    let mut areas = Vec::new();
    for entity in input.scene.descendants(input.page)? {
        let id = entity.id();
        let Some(region) = input.scene.component::<Region>(id)? else {
            continue;
        };
        let is_text = region.kind == TextRegion::kind();
        if !is_text && region.kind.as_str() != UNKNOWN_REGION {
            continue;
        }
        let Some(geometry) = input.scene.component::<Geometry>(id)? else {
            continue;
        };
        let mut role = None;
        for relation in input
            .scene
            .relations_to_as::<koharu_scene::RecognizedFrom>(id)
        {
            let content = relation.value().source;
            if let Some(found) = input.scene.component::<koharu_scene::TextRole>(content)? {
                role = Some(found.role);
                break;
            }
        }
        let kind = match role.as_deref() {
            _ if !is_text => TextKind::SoundEffect,
            Some("dev.koharu.text.sound-effect") => TextKind::SoundEffect,
            Some("dev.koharu.text.dialogue") => TextKind::Dialogue,
            Some("dev.koharu.text.free-text") => TextKind::FreeText,
            _ if input
                .scene
                .relations_from_as::<koharu_scene::Inside>(id)
                .next()
                .is_some() =>
            {
                TextKind::Dialogue
            }
            _ => TextKind::FreeText,
        };
        areas.push(TextArea {
            polygon: geometry
                .points
                .iter()
                .map(|point| (point.x as f32, point.y as f32))
                .collect(),
            kind,
        });
    }
    Ok(areas)
}

struct InpaintInput {
    /// The cleanup layer is already there and the new text is added to it.
    incremental: bool,
    /// The text the existing cleanup layer erased, if there is a layer.
    cleaned: Option<InpaintScope>,
    /// The attributes of the existing cleanup source image, carried over.
    attributes: BTreeMap<String, String>,
    image: Arc<DynamicImage>,
    original: Arc<DynamicImage>,
    cleanup_entity: Option<koharu_scene::EntityId>,
    cleanup: Option<RgbaImage>,
    mask: GrayImage,
    layout: clean::Layout,
}

async fn prepare(input: &StageInput, scope: InpaintScope) -> Result<InpaintInput> {
    let page = input.page;
    let original = input
        .images
        .get(&input.scene, page, "source")
        .await?
        .ok_or_else(|| anyhow!("page {page} has no source image"))?;
    let cleanup_entity = input.scene.children(page)?.find(|entity| {
        input
            .scene
            .component::<RasterLayer>(*entity)
            .ok()
            .flatten()
            .is_some_and(|layer| layer.kind == RasterLayerKind::Cleanup)
    });
    let cleanup = if let Some(entity) = cleanup_entity {
        input
            .images
            .get(&input.scene, entity, "source")
            .await?
            .map(|image| image.to_rgba8())
    } else {
        None
    };
    if cleanup
        .as_ref()
        .is_some_and(|image| image.dimensions() != original.dimensions())
    {
        bail!("cleanup layer dimensions do not match page {page}");
    }
    let (cleaned, attributes) = match cleanup_entity {
        Some(entity) if cleanup.is_some() => {
            let asset = input.scene.asset(entity, &AssetRole::new("source")?)?;
            (
                asset
                    .as_ref()
                    .map(|asset| cleaned_scope(&asset.metadata.attributes)),
                asset.map(|asset| asset.metadata.attributes).unwrap_or_default(),
            )
        }
        _ => (None, BTreeMap::new()),
    };
    let manual = input.inpainting_mask.is_some();
    let incremental = !manual && cleanup.is_some();
    let source = if manual || incremental {
        if let Some(cleanup) = cleanup.as_ref() {
            let mut composite = original.to_rgba8();
            image::imageops::overlay(&mut composite, cleanup, 0, 0);
            Arc::new(DynamicImage::ImageRgba8(composite))
        } else {
            original.clone()
        }
    } else {
        original.clone()
    };
    let mut mask = GrayImage::new(source.width(), source.height());
    if let Some(transient) = &input.inpainting_mask {
        let layer = image::load_from_memory(&transient.png)?.to_luma8();
        if layer.dimensions() != mask.dimensions() {
            bail!("inpainting mask dimensions do not match page {page}");
        }
        mask = layer;
    } else {
        for role in ["text-mask", "coo-mask"] {
            if let Some(image) = input.images.get(&input.scene, page, role).await? {
                let layer = image.to_luma8();
                if layer.dimensions() != mask.dimensions() {
                    bail!("{role} dimensions do not match page {page}");
                }
                for (target, source) in mask.iter_mut().zip(layer.as_raw()) {
                    *target = (*target).max(*source);
                }
            }
        }
        if scope != InpaintScope::All {
            let areas = text_areas(input)?;
            let cleared = scope_mask::restrict(&mut mask, &areas, scope);
            if areas.is_empty() {
                tracing::warn!(
                    page = %page,
                    scope = scope.as_str(),
                    "the page has no detected text regions, so there is no {} to erase",
                    scope.as_str()
                );
            } else {
                tracing::debug!(page = %page, scope = scope.as_str(), cleared, "mask narrowed to the chosen text");
            }
        }
        if let Some(done) = cleanup.as_ref().filter(|_| incremental) {
            // What an earlier run already erased is not erased again.
            for (target, done) in mask.iter_mut().zip(done.pixels()) {
                if done[3] != 0 {
                    *target = 0;
                }
            }
        }
    }
    if let Some(bounds) = input.region {
        for (x, y, pixel) in mask.enumerate_pixels_mut() {
            if f64::from(x + 1) <= bounds.x
                || f64::from(y + 1) <= bounds.y
                || f64::from(x) >= bounds.x + bounds.width
                || f64::from(y) >= bounds.y + bounds.height
            {
                *pixel = Luma([0]);
            }
        }
    }
    let layout = layout(input)?;
    Ok(InpaintInput {
        incremental,
        cleaned,
        attributes,
        image: source,
        original,
        cleanup_entity,
        cleanup,
        mask,
        layout,
    })
}
