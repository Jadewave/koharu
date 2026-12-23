use anyhow::{Result, bail};
use koharu_translator::{GenerationConfig, Language};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use specta::Type;

use crate::stages::{
    EditInpaintConfig, KoharuLayoutHighresConfig, KoharuLayoutRFDetrSeg2XLConfig,
};

/// Which lettering a run works on: what the inpainting stage erases from a page is also all the
/// translation stage sends to be translated.
///
/// Text comes in three kinds, the role the detector (or the user, in the editor) gave it:
/// "dialogue" (inside a speech balloon), "free text" (outside the balloons, which is often spoken
/// too, besides captions, narration and signs) and "sound effects" (SFX), lettering drawn into
/// the art and the hardest to erase cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
pub enum InpaintScope {
    /// All the text, sound effects included.
    #[default]
    #[serde(rename = "all")]
    All,
    /// Dialogue and free text; the sound effects stay.
    #[serde(rename = "no-sfx")]
    NoSfx,
    /// Only the text inside speech balloons.
    #[serde(rename = "dialogue")]
    Dialogue,
    /// Only the text outside speech balloons, spoken or not; the sound effects stay.
    #[serde(rename = "free-text")]
    FreeText,
}

impl InpaintScope {
    pub(crate) const DIALOGUE_BIT: u8 = 0b001;
    pub(crate) const FREE_TEXT_BIT: u8 = 0b010;
    const SFX_BIT: u8 = 0b100;

    /// The kinds of text the scope erases, one bit each.
    pub(crate) const fn bits(self) -> u8 {
        match self {
            Self::All => Self::DIALOGUE_BIT | Self::FREE_TEXT_BIT | Self::SFX_BIT,
            Self::NoSfx => Self::DIALOGUE_BIT | Self::FREE_TEXT_BIT,
            Self::Dialogue => Self::DIALOGUE_BIT,
            Self::FreeText => Self::FREE_TEXT_BIT,
        }
    }

    /// The name the scope goes by in the cleanup layer, the settings file and the CLI.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::NoSfx => "no-sfx",
            Self::Dialogue => "dialogue",
            Self::FreeText => "free-text",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        [Self::All, Self::NoSfx, Self::Dialogue, Self::FreeText]
            .into_iter()
            .find(|scope| scope.as_str() == value)
    }

    /// What a page holds once it has been cleaned with `self` after `before`.
    #[must_use]
    pub fn and(self, before: Self) -> Self {
        let bits = self.bits() | before.bits();
        [Self::Dialogue, Self::FreeText, Self::NoSfx]
            .into_iter()
            .find(|scope| scope.bits() == bits)
            .unwrap_or(Self::All)
    }

    /// Whether a page cleaned with `done` needs nothing more to be cleaned with `self`.
    #[must_use]
    pub const fn covered_by(self, done: Self) -> bool {
        self.bits() & !done.bits() == 0
    }
}

#[derive(Clone, Debug, PartialEq, Type)]
pub struct PipelineConfig {
    pub detection: DetectionModel,
    pub ocr: OcrModel,
    pub translation: TranslationConfig,
    pub inpainting: InpaintingModel,
    /// Which text the inpainting stage erases: all of it, only the dialogue (inside speech
    /// balloons) or only the free text (everything outside them).
    pub inpaint_scope: InpaintScope,
    /// Settings for every model are kept independently of the active model.
    /// The active stage fields above only select which profile is used.
    pub processor: ProcessorConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
struct PipelineFile {
    detection: ModelSelection,
    ocr: ModelSelection,
    translation: TranslationConfig,
    inpainting: ModelSelection,
    inpaint_scope: InpaintScope,
    #[serde(default)]
    processor: ProcessorConfig,
}

impl Default for PipelineFile {
    fn default() -> Self {
        Self {
            detection: ModelSelection {
                model: "koharu-layout-rfdetr-seg-2xl".to_owned(),
            },
            ocr: ModelSelection {
                model: "paddleocr-vl-1.6".to_owned(),
            },
            translation: TranslationConfig::default(),
            inpainting: ModelSelection {
                model: "lama".to_owned(),
            },
            inpaint_scope: InpaintScope::default(),
            processor: ProcessorConfig::default(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
struct ModelSelection {
    model: String,
}

impl Serialize for PipelineConfig {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let detection = match &self.detection {
            DetectionModel::KoharuLayoutHighres(_) => "koharu-layout-highres",
            DetectionModel::KoharuLayoutRFDetrSeg2XL(_) => "koharu-layout-rfdetr-seg-2xl",
        };
        let ocr = match &self.ocr {
            OcrModel::PaddleOcrVl1_6 => "paddleocr-vl-1.6",
            OcrModel::MangaOcrAr => "manga-ocr-ar",
            OcrModel::BaberuOcr => "baberu-ocr",
            OcrModel::HayaiOcr => "hayai-ocr",
            OcrModel::PpOcrV6Manga => "pp-ocrv6-manga",
        };
        let inpainting = match &self.inpainting {
            InpaintingModel::LaMa {} => "lama",
            InpaintingModel::Flux3Klein(_) => "flux3-klein",
            InpaintingModel::QwenImage(_) => "qwen-image",
            InpaintingModel::QwenImageUncensored(_) => "qwen-image-uncensored",
            InpaintingModel::Ideogram46(_) => "ideogram-4.6",
        };
        let mut processor = self.processor.clone();
        match &self.detection {
            DetectionModel::KoharuLayoutHighres(config) => {
                processor
                    .koharu_layout_highres
                    .get_or_insert_with(|| config.clone());
            }
            DetectionModel::KoharuLayoutRFDetrSeg2XL(config) => {
                processor
                    .koharu_layout_rfdetr_seg_2xl
                    .get_or_insert_with(|| config.clone());
            }
        }
        match &self.inpainting {
            InpaintingModel::Flux3Klein(config) => {
                processor.flux3_klein.get_or_insert_with(|| config.clone());
            }
            InpaintingModel::QwenImage(config) => {
                processor.qwen_image.get_or_insert_with(|| config.clone());
            }
            InpaintingModel::QwenImageUncensored(config) => {
                processor
                    .qwen_image_uncensored
                    .get_or_insert_with(|| config.clone());
            }
            InpaintingModel::Ideogram46(config) => {
                processor.ideogram_4_6.get_or_insert_with(|| config.clone());
            }
            InpaintingModel::LaMa {} => {}
        }
        PipelineFile {
            detection: ModelSelection {
                model: detection.to_owned(),
            },
            ocr: ModelSelection {
                model: ocr.to_owned(),
            },
            translation: self.translation.clone(),
            inpainting: ModelSelection {
                model: inpainting.to_owned(),
            },
            inpaint_scope: self.inpaint_scope,
            processor,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PipelineConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let file = PipelineFile::deserialize(deserializer)?;
        let detection = match file.detection.model.as_str() {
            "koharu-layout-highres" => DetectionModel::KoharuLayoutHighres(
                file.processor
                    .koharu_layout_highres
                    .clone()
                    .unwrap_or_default(),
            ),
            "koharu-layout-rfdetr-seg-2xl" => DetectionModel::KoharuLayoutRFDetrSeg2XL(
                file.processor
                    .koharu_layout_rfdetr_seg_2xl
                    .clone()
                    .unwrap_or_default(),
            ),
            model => {
                return Err(serde::de::Error::custom(format!(
                    "unsupported detection model {model}"
                )));
            }
        };
        let ocr = match file.ocr.model.as_str() {
            "paddleocr-vl-1.6" => OcrModel::PaddleOcrVl1_6,
            "manga-ocr-ar" => OcrModel::MangaOcrAr,
            "baberu-ocr" => OcrModel::BaberuOcr,
            // Hayai OCR v2.7 is the Hayai OCR the app ships now.
            "hayai-ocr" | "hayai-ocr-v2.7" => OcrModel::HayaiOcr,
            "pp-ocrv6-manga" => OcrModel::PpOcrV6Manga,
            // Models the app no longer ships: the settings of an earlier version still load.
            "manga-ocr" | "vietocr-handwriting" => {
                tracing::warn!(model = %file.ocr.model, "this OCR model is no longer available; using PaddleOCR-VL 1.6");
                OcrModel::PaddleOcrVl1_6
            }
            model => {
                return Err(serde::de::Error::custom(format!(
                    "unsupported OCR model {model}"
                )));
            }
        };
        let inpainting = match file.inpainting.model.as_str() {
            "lama" => InpaintingModel::LaMa {},
            "flux3-klein" => {
                InpaintingModel::Flux3Klein(file.processor.flux3_klein.clone().unwrap_or_default())
            }
            "qwen-image" => InpaintingModel::QwenImage(
                file.processor.qwen_image.clone().unwrap_or_default(),
            ),
            "qwen-image-uncensored" => InpaintingModel::QwenImageUncensored(
                file.processor
                    .qwen_image_uncensored
                    .clone()
                    .unwrap_or_default(),
            ),
            "ideogram-4.6" => InpaintingModel::Ideogram46(
                file.processor.ideogram_4_6.clone().unwrap_or_default(),
            ),
            // Models the app no longer ships: the settings of an earlier version still load.
            "aot-inpainting" | "flux2-klein" | "rorem-mixed" => {
                tracing::warn!(model = %file.inpainting.model, "this inpainting model is no longer available; using LaMa");
                InpaintingModel::LaMa {}
            }
            model => {
                return Err(serde::de::Error::custom(format!(
                    "unsupported inpainting model {model}"
                )));
            }
        };
        Ok(Self {
            detection,
            ocr,
            translation: file.translation,
            inpainting,
            inpaint_scope: file.inpaint_scope,
            processor: file.processor,
        })
    }
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            detection: DetectionModel::KoharuLayoutHighres(KoharuLayoutHighresConfig::default()),
            ocr: OcrModel::PaddleOcrVl1_6,
            translation: TranslationConfig::default(),
            inpainting: InpaintingModel::LaMa {},
            inpaint_scope: InpaintScope::default(),
            processor: ProcessorConfig::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct TranslationConfig {
    pub model: koharu_translator::ModelSelection,
    /// The sampling, reasoning and vision settings of `model`.
    pub generation: GenerationConfig,
    /// The model that reads the pages and tells `model` who speaks to whom before it translates.
    /// None: no analysis, and `model` alone reads each page with `generation` (its vision and
    /// reasoning switches).
    pub analysis: Option<koharu_translator::AnalysisSelection>,
    /// The model that reviews the words of address (how the speakers call themselves and each
    /// other) once `model` has translated: it corrects only the lines whose words are wrong.
    /// None: no review.
    pub review: Option<koharu_translator::ReviewSelection>,
    /// How many consecutive pages `model` translates in one request when it sees the pages: each
    /// page goes as an image whose outlines carry the numbers of its OCR lines, and the lines of
    /// all the pages follow in the text. 1 is a page at a time.
    pub batch_pages: usize,
    /// The longest side, in pixels, the page images are shrunk to before they are sent to the
    /// translation model. A larger side keeps small lettering sharp and makes every request
    /// bigger.
    pub image_max_side: u32,
    /// The most tokens one page image may take for a local model (the model reads the page at
    /// the resolution that fits): the real limit of how sharp a local model sees a page. A
    /// higher value costs memory and time on every page of a request. Local models only.
    pub local_image_tokens: u32,
    /// The longest summary of the pages translated before a request, in characters, sent with
    /// it when it carries pictures: after every request the model writes the summary again, to
    /// cover the pages it has just translated, so each request knows the whole work until then.
    /// The summary costs one more request each time. 0 sends none.
    pub context_summary_chars: usize,
    /// The most OCR lines a request of several pages carries: no page is added to the request
    /// once its lines would pass this, which keeps the answer within the output limit. A single
    /// page is always translated whole.
    pub max_segments: usize,
    /// How many times a request to a hosted provider is sent again when it fails, for any
    /// reason. 0 sends each request once.
    #[serde(default = "default_request_retries")]
    pub request_retries: u32,
    /// The seconds to wait before each of those retries.
    #[serde(default = "default_retry_delay_secs")]
    pub retry_delay_secs: u32,
    #[specta(type = String)]
    pub target_language: Language,
    pub instructions: Option<String>,
}

fn default_request_retries() -> u32 {
    koharu_translator::RetryPolicy::DEFAULT.retries
}

fn default_retry_delay_secs() -> u32 {
    koharu_translator::RetryPolicy::DEFAULT.delay.as_secs() as u32
}

impl Default for TranslationConfig {
    fn default() -> Self {
        Self {
            model: koharu_translator::ModelSelection::default(),
            generation: GenerationConfig::default(),
            analysis: None,
            review: None,
            batch_pages: 1,
            image_max_side: 2048,
            local_image_tokens: 700,
            context_summary_chars: 1500,
            max_segments: 40,
            request_retries: default_request_retries(),
            retry_delay_secs: default_retry_delay_secs(),
            target_language: Language::English,
            instructions: None,
        }
    }
}

impl PipelineConfig {
    pub fn load() -> anyhow::Result<koharu_config::Config<Self>> {
        koharu_config::load("pipeline")
    }

    pub fn detection(&self) -> Result<DetectionModel> {
        match &self.detection {
            DetectionModel::KoharuLayoutHighres(config) => Ok(DetectionModel::KoharuLayoutHighres(
                self.processor
                    .koharu_layout_highres
                    .clone()
                    .unwrap_or_else(|| config.clone()),
            )),
            DetectionModel::KoharuLayoutRFDetrSeg2XL(config) => {
                Ok(DetectionModel::KoharuLayoutRFDetrSeg2XL(
                    self.processor
                        .koharu_layout_rfdetr_seg_2xl
                        .clone()
                        .unwrap_or_else(|| config.clone()),
                ))
            }
        }
    }

    pub fn inpainting(&self) -> Result<InpaintingModel> {
        match &self.inpainting {
            InpaintingModel::LaMa {} => Ok(InpaintingModel::LaMa {}),
            InpaintingModel::Flux3Klein(config) => Ok(InpaintingModel::Flux3Klein(
                self.processor
                    .flux3_klein
                    .clone()
                    .unwrap_or_else(|| config.clone()),
            )),
            InpaintingModel::QwenImage(config) => Ok(InpaintingModel::QwenImage(
                self.processor
                    .qwen_image
                    .clone()
                    .unwrap_or_else(|| config.clone()),
            )),
            InpaintingModel::QwenImageUncensored(config) => {
                Ok(InpaintingModel::QwenImageUncensored(
                    self.processor
                        .qwen_image_uncensored
                        .clone()
                        .unwrap_or_else(|| config.clone()),
                ))
            }
            InpaintingModel::Ideogram46(config) => Ok(InpaintingModel::Ideogram46(
                self.processor
                    .ideogram_4_6
                    .clone()
                    .unwrap_or_else(|| config.clone()),
            )),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let translation = &self.translation;
        if translation.request_retries > koharu_translator::MAX_RETRIES {
            bail!(
                "request retries must be at most {}",
                koharu_translator::MAX_RETRIES
            )
        }
        if translation.retry_delay_secs > koharu_translator::MAX_DELAY_SECS {
            bail!(
                "retry delay must be at most {} seconds",
                koharu_translator::MAX_DELAY_SECS
            )
        }
        let _ = self.detection()?;
        let _ = self.inpainting()?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct ProcessorConfig {
    #[serde(rename = "koharu-layout-highres")]
    pub koharu_layout_highres: Option<KoharuLayoutHighresConfig>,
    #[serde(rename = "koharu-layout-rfdetr-seg-2xl")]
    pub koharu_layout_rfdetr_seg_2xl: Option<KoharuLayoutRFDetrSeg2XLConfig>,
    #[serde(rename = "flux3-klein")]
    pub flux3_klein: Option<EditInpaintConfig>,
    #[serde(rename = "qwen-image")]
    pub qwen_image: Option<EditInpaintConfig>,
    #[serde(rename = "qwen-image-uncensored")]
    pub qwen_image_uncensored: Option<EditInpaintConfig>,
    #[serde(rename = "ideogram-4.6")]
    pub ideogram_4_6: Option<EditInpaintConfig>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
#[serde(tag = "model")]
pub enum DetectionModel {
    #[serde(rename = "koharu-layout-highres")]
    KoharuLayoutHighres(KoharuLayoutHighresConfig),
    #[serde(rename = "koharu-layout-rfdetr-seg-2xl")]
    KoharuLayoutRFDetrSeg2XL(KoharuLayoutRFDetrSeg2XLConfig),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
#[serde(tag = "model")]
pub enum OcrModel {
    #[serde(rename = "paddleocr-vl-1.6")]
    PaddleOcrVl1_6,
    #[serde(rename = "manga-ocr-ar")]
    MangaOcrAr,
    #[serde(rename = "baberu-ocr")]
    BaberuOcr,
    #[serde(rename = "hayai-ocr")]
    HayaiOcr,
    #[serde(rename = "pp-ocrv6-manga")]
    PpOcrV6Manga,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
#[serde(tag = "model")]
pub enum InpaintingModel {
    #[serde(rename = "lama")]
    LaMa {},
    #[serde(rename = "flux3-klein")]
    Flux3Klein(EditInpaintConfig),
    #[serde(rename = "qwen-image")]
    QwenImage(EditInpaintConfig),
    #[serde(rename = "qwen-image-uncensored")]
    QwenImageUncensored(EditInpaintConfig),
    #[serde(rename = "ideogram-4.6")]
    Ideogram46(EditInpaintConfig),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_select_one_processor_for_each_phase() {
        let config = PipelineConfig::default();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayoutRFDetrSeg2XL(_)
        ));
        assert!(matches!(config.ocr, OcrModel::PaddleOcrVl1_6));
        assert!(matches!(config.inpainting, InpaintingModel::LaMa {}));
    }

    #[test]
    fn parses_phase_keyed_processor_configuration() {
        let config: PipelineConfig = toml::from_str(
            r#"
                [detection]
                model = "koharu-layout-rfdetr-seg-2xl"

                [ocr]
                model = "baberu-ocr"

                [inpainting]
                model = "qwen-image"

                [processor."qwen-image"]
                prompt = "Remove the lettering."
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayoutRFDetrSeg2XL(_)
        ));
        assert!(matches!(config.ocr, OcrModel::BaberuOcr));
        assert!(matches!(
            config.inpainting(),
            Ok(InpaintingModel::QwenImage(config)) if config.prompt == "Remove the lettering."
        ));
    }

    #[test]
    fn parses_the_pp_ocrv6_manga_recognizer() {
        let config: PipelineConfig = toml::from_str(
            r#"
                [ocr]
                model = "pp-ocrv6-manga"
            "#,
        )
        .unwrap();

        assert!(matches!(config.ocr, OcrModel::PpOcrV6Manga));
        assert!(config.validate().is_ok());
    }

    #[test]
    fn hayai_ocr_v2_7_is_the_hayai_ocr() {
        for name in ["hayai-ocr", "hayai-ocr-v2.7"] {
            let config: PipelineConfig =
                toml::from_str(&format!("[ocr]\nmodel = \"{name}\"\n")).unwrap();
            assert!(matches!(config.ocr, OcrModel::HayaiOcr), "{name}");
        }
    }

    #[test]
    fn models_the_app_no_longer_ships_fall_back_instead_of_failing_to_load() {
        for name in ["manga-ocr", "vietocr-handwriting"] {
            let config: PipelineConfig =
                toml::from_str(&format!("[ocr]\nmodel = \"{name}\"\n")).unwrap();
            assert!(matches!(config.ocr, OcrModel::PaddleOcrVl1_6), "{name}");
        }
        for name in ["aot-inpainting", "flux2-klein", "rorem-mixed"] {
            let config: PipelineConfig =
                toml::from_str(&format!("[inpainting]\nmodel = \"{name}\"\n")).unwrap();
            assert!(matches!(config.inpainting, InpaintingModel::LaMa {}), "{name}");
        }
    }

    #[test]
    fn every_inpainting_model_parses_with_its_own_prompt() {
        for (name, check) in [
            ("flux3-klein", 0),
            ("qwen-image", 1),
            ("qwen-image-uncensored", 2),
            ("ideogram-4.6", 3),
        ] {
            let config: PipelineConfig = toml::from_str(&format!(
                "[inpainting]\nmodel = \"{name}\"\n[processor.\"{name}\"]\nprompt = \"p\"\n"
            ))
            .unwrap();
            let prompt = match config.inpainting().unwrap() {
                InpaintingModel::Flux3Klein(c) if check == 0 => c.prompt,
                InpaintingModel::QwenImage(c) if check == 1 => c.prompt,
                InpaintingModel::QwenImageUncensored(c) if check == 2 => c.prompt,
                InpaintingModel::Ideogram46(c) if check == 3 => c.prompt,
                other => panic!("{name} parsed as {other:?}"),
            };
            assert_eq!(prompt, "p");
            assert!(config.validate().is_ok());
        }
    }

    #[test]
    fn the_inpaint_scope_defaults_to_all_text_and_round_trips() {
        assert_eq!(PipelineConfig::default().inpaint_scope, InpaintScope::All);
        for scope in [
            InpaintScope::All,
            InpaintScope::NoSfx,
            InpaintScope::Dialogue,
            InpaintScope::FreeText,
        ] {
            let config = PipelineConfig {
                inpaint_scope: scope,
                ..PipelineConfig::default()
            };
            let document = toml::to_string(&config).unwrap();
            let restored = toml::from_str::<PipelineConfig>(&document).unwrap();
            assert_eq!(restored.inpaint_scope, scope, "{document}");
        }
        let config = toml::from_str::<PipelineConfig>("inpaint_scope = \"free-text\"").unwrap();
        assert_eq!(config.inpaint_scope, InpaintScope::FreeText);
    }

    #[test]
    fn a_page_cleaned_of_one_kind_of_text_still_needs_the_other() {
        use InpaintScope::{All, Dialogue, FreeText};
        assert!(Dialogue.covered_by(Dialogue) && Dialogue.covered_by(All));
        assert!(!Dialogue.covered_by(FreeText) && !All.covered_by(Dialogue));
        assert_eq!(Dialogue.and(FreeText), InpaintScope::NoSfx);
        assert_eq!(InpaintScope::NoSfx.and(All), All);
        assert_eq!(Dialogue.and(Dialogue), Dialogue);
        assert!(Dialogue.covered_by(InpaintScope::NoSfx));
        assert!(!All.covered_by(InpaintScope::NoSfx));
    }

    #[test]
    fn request_retries_have_defaults_and_limits() {
        let config = PipelineConfig::default();
        assert_eq!(config.translation.request_retries, 3);
        assert_eq!(config.translation.retry_delay_secs, 5);
        let mut config = config;
        config.translation.request_retries = koharu_translator::MAX_RETRIES + 1;
        assert!(config.validate().is_err());
        config.translation.request_retries = 0;
        config.translation.retry_delay_secs = koharu_translator::MAX_DELAY_SECS + 1;
        assert!(config.validate().is_err());
        config.translation.retry_delay_secs = 0;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn missing_slots_use_defaults() {
        let config = toml::from_str::<PipelineConfig>("").unwrap();

        assert_eq!(config, PipelineConfig::default());
    }

    #[test]
    fn ignores_unknown_model_configuration_fields() {
        let config = toml::from_str::<PipelineConfig>(
            r#"
                [detection]
                model = "koharu-layout-rfdetr-seg-2xl"
                legacy_threshold = 0.5

                [ocr]
                model = "paddleocr-vl-1.6"
                legacy_language = "ja"

                [inpainting]
                model = "lama"
                legacy_resolution = 1024
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayoutRFDetrSeg2XL(_)
        ));
        assert!(matches!(config.ocr, OcrModel::PaddleOcrVl1_6));
        assert!(matches!(config.inpainting(), Ok(InpaintingModel::LaMa {})));
    }

    #[test]
    fn parses_detection_and_generative_inpainting_options() {
        let config = toml::from_str::<PipelineConfig>(
            r#"
                [detection]
                model = "koharu-layout-rfdetr-seg-2xl"

                [inpainting]
                model = "flux3-klein"

                [processor."koharu-layout-rfdetr-seg-2xl"]
                text_threshold = 0.25
                bubble_threshold = 0.45
                panel_threshold = 0.55

                [processor."flux3-klein"]
                prompt = "Reconstruct the illustration without text."
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.detection().unwrap(),
            DetectionModel::KoharuLayoutRFDetrSeg2XL(config)
                if config.text_threshold == Some(0.25)
                    && config.bubble_threshold == Some(0.45)
                    && config.panel_threshold == Some(0.55)
        ));
        assert!(matches!(
            config.inpainting().unwrap(),
            InpaintingModel::Flux3Klein(config)
                if config.prompt == "Reconstruct the illustration without text."
        ));
    }

    #[test]
    fn keeps_profiles_separate_from_active_stage_selection() {
        let config = toml::from_str::<PipelineConfig>(
            r#"
                [detection]
                model = "koharu-layout-rfdetr-seg-2xl"

                [inpainting]
                model = "flux3-klein"

                [processor."flux3-klein"]
                prompt = "saved prompt"
            "#,
        )
        .unwrap();

        let InpaintingModel::Flux3Klein(config) = config.inpainting().unwrap() else {
            panic!("expected FLUX profile")
        };
        assert_eq!(config.prompt, "saved prompt");
    }

    #[test]
    fn serializes_model_profiles_under_processor() {
        let config = PipelineConfig {
            detection: DetectionModel::KoharuLayoutRFDetrSeg2XL(KoharuLayoutRFDetrSeg2XLConfig {
                text_threshold: Some(0.25),
                ..Default::default()
            }),
            ocr: OcrModel::PaddleOcrVl1_6,
            translation: TranslationConfig::default(),
            inpainting: InpaintingModel::Flux3Klein(EditInpaintConfig {
                prompt: "Keep the line art.".to_owned(),
            }),
            inpaint_scope: InpaintScope::default(),
            processor: ProcessorConfig::default(),
        };
        let document = toml::to_string(&config).unwrap();
        assert!(document.contains("[detection]\nmodel = \"koharu-layout-rfdetr-seg-2xl\""));
        assert!(document.contains("[processor.koharu-layout-rfdetr-seg-2xl]"));
        assert!(document.contains("[processor.flux3-klein]"));
        assert!(document.contains("[translation]"));
        assert!(!document.contains("prompt = \"Keep the line art.\"\n[inpainting]"));

        let restored = toml::from_str::<PipelineConfig>(&document).unwrap();
        assert!(matches!(
            restored.inpainting().unwrap(),
            InpaintingModel::Flux3Klein(config) if config.prompt == "Keep the line art."
        ));
    }
}
