use std::{io::Cursor, sync::Arc};

use anyhow::Context;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use image::{DynamicImage, ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};

use crate::Language;

/// The longest side, in pixels, the page images of a request are shrunk to unless it says otherwise.
pub const DEFAULT_IMAGE_SIDE: u32 = 2048;
const JPEG_QUALITY: u8 = 88;

/// The words a line must use for "I" and "you", as the notes of the analysis decided them for
/// its speaker and listener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedPair {
    pub speaker: String,
    pub listener: String,
    /// What the speaker calls themselves.
    pub mine: String,
    /// What the speaker calls the listener.
    pub yours: String,
}

/// What a model wrote about the work beside its translations.
#[derive(Debug)]
pub(crate) struct Written {
    pub(crate) summary: String,
    pub(crate) address: Vec<crate::address_book::AddressRow>,
    /// The people the model saw on the pages (see `character_book`).
    pub(crate) characters: Vec<crate::character_book::Sighting>,
}

/// Two requests are equal whatever a model wrote back into one of them.
#[derive(Debug, Default)]
pub(crate) struct WrittenSlot(std::sync::Mutex<Option<Written>>);

impl PartialEq for WrittenSlot {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::ops::Deref for WrittenSlot {
    type Target = std::sync::Mutex<Option<Written>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranslationRequest {
    pub segments: Vec<String>,
    pub source_language: Option<Language>,
    pub target_language: Language,
    pub instructions: Option<String>,
    pub context: Vec<TranslationContext>,
    pub image: Option<Arc<DynamicImage>>,
    /// One image per page when several pages are translated in one request, in page order.
    /// Every model reads them instead of `image`.
    pub page_images: Vec<Arc<DynamicImage>>,
    /// For each segment, the index of its page among `page_images`. Empty for one page.
    pub segment_pages: Vec<usize>,
    /// The summary of the whole work translated before this request, for context only.
    pub story: Option<String>,
    /// The longest side, in pixels, the page images are shrunk to before they are sent.
    pub image_side: u32,
    /// Asks the model to write, with the translations, the summary of the work so far (at most
    /// this many characters), so that the pages are read once for both. When none comes back,
    /// the summary is written by a request of its own.
    pub summarize: Option<usize>,
    /// With the summary, asks for the words of address the pages use (cloud models).
    pub(crate) lists_address: bool,
    /// With the words of address, asks for the people shown on the pages and where they stand,
    /// and sends the portraits of the ones already known (cloud models that see the pages).
    pub(crate) lists_characters: bool,
    /// The characters known so far, with their portraits, listed in the request.
    pub(crate) characters: Vec<crate::character_book::KnownCharacter>,
    /// Where the summary and the words of address of a cloud model's answer are put.
    pub(crate) written: Arc<WrittenSlot>,
    /// The model that reviews the words of address once the request is translated.
    pub review: Option<crate::ReviewSelection>,
    /// For each segment, the words its notes decided for it (`None` where the notes give none).
    /// Empty when the page has no notes. The translation is held to them.
    pub pairs: Vec<Option<ExpectedPair>>,
    /// For each segment, a first translation made by a model that saw the page (empty where it
    /// made none). The translator reads it as a draft to improve, not as the answer. Empty when
    /// there are no drafts.
    pub drafts: Vec<String>,
}

impl TranslationRequest {
    #[must_use]
    pub fn new(
        segments: impl IntoIterator<Item = impl Into<String>>,
        target_language: Language,
    ) -> Self {
        Self {
            segments: segments.into_iter().map(Into::into).collect(),
            source_language: None,
            target_language,
            instructions: None,
            context: Vec::new(),
            image: None,
            page_images: Vec::new(),
            segment_pages: Vec::new(),
            story: None,
            review: None,
            image_side: DEFAULT_IMAGE_SIDE,
            summarize: None,
            lists_address: false,
            lists_characters: false,
            characters: Vec::new(),
            written: Arc::default(),
            pairs: Vec::new(),
            drafts: Vec::new(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_source_language(mut self, language: Language) -> Self {
        self.source_language = Some(language);
        self
    }

    #[must_use]
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    #[must_use]
    pub fn with_image(mut self, image: Arc<DynamicImage>) -> Self {
        self.image = Some(image);
        self
    }

    /// Translates the segments of several consecutive pages in one request: `images` holds one
    /// image per page and `segment_pages` the page of every segment.
    #[must_use]
    pub fn with_pages(
        mut self,
        images: Vec<Arc<DynamicImage>>,
        segment_pages: Vec<usize>,
    ) -> Self {
        self.page_images = images;
        self.segment_pages = segment_pages;
        self
    }

    /// Gives the model the summary of the work translated before this request: who the
    /// characters are, how they are related and what has happened, so that the pages of this
    /// request are read in their place in the story.
    #[must_use]
    pub fn with_story(mut self, story: impl Into<String>) -> Self {
        self.story = Some(story.into());
        self
    }

    /// Has the model write the summary of the work with the translations (see `summarize`).
    #[must_use]
    pub fn with_summary(mut self, max_chars: usize) -> Self {
        self.summarize = Some(max_chars);
        self
    }

    /// Sets the longest side, in pixels, the page images are shrunk to before they are sent.
    #[must_use]
    pub fn with_image_side(mut self, side: u32) -> Self {
        self.image_side = side.max(256);
        self
    }

    /// Has the words of address of the translation reviewed by this model once it is made.
    #[must_use]
    pub fn with_review(mut self, review: crate::ReviewSelection) -> Self {
        self.review = Some(review);
        self
    }

    /// The words the notes of the page decided for every segment (see `pairs`). `pairs` must
    /// have one entry for each segment, else it is ignored.
    #[must_use]
    pub fn with_pairs(mut self, pairs: Vec<Option<ExpectedPair>>) -> Self {
        if pairs.len() == self.segments.len() {
            self.pairs = pairs;
        }
        self
    }

    /// A first translation for every segment (see `drafts`). `drafts` must have one entry for each
    /// segment and at least one that is not empty, else it is ignored.
    #[must_use]
    pub fn with_drafts(mut self, drafts: Vec<String>) -> Self {
        if drafts.len() == self.segments.len() && drafts.iter().any(|draft| !draft.trim().is_empty()) {
            self.drafts = drafts;
        }
        self
    }

    /// The pictures sent with the request, in page order: one per page of a request of several
    /// pages, else the image of the page.
    pub(crate) fn page_pictures(&self) -> Vec<Arc<DynamicImage>> {
        if self.page_images.is_empty() {
            self.image.iter().cloned().collect()
        } else {
            self.page_images.clone()
        }
    }

    /// Whether the model is asked for the people on the pages: it needs the pages, the summary
    /// and the words of address to ask for them with.
    pub(crate) fn wants_characters(&self) -> bool {
        self.lists_characters
            && self.lists_address
            && self.summarize.is_some()
            && !self.page_pictures().is_empty()
    }

    /// The portraits that go with the pages, in the order of the characters that have one.
    pub(crate) fn portraits(&self) -> Vec<Arc<DynamicImage>> {
        if self.wants_characters() {
            self.characters
                .iter()
                .filter_map(|character| character.portrait.clone())
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Everything sent with the request: the pages, then the portraits of the characters.
    pub(crate) fn images(&self) -> Vec<Arc<DynamicImage>> {
        let mut images = self.page_pictures();
        images.extend(self.portraits());
        images
    }

    /// Whether the segments come with a first translation.
    pub(crate) fn has_drafts(&self) -> bool {
        !self.drafts.is_empty()
    }

    /// Whether the page was read by the analysis: its notes are in the instructions.
    pub(crate) fn has_notes(&self) -> bool {
        !self.pairs.is_empty()
    }

    /// The same request restricted to the segments at `indices`, keeping their pages.
    pub(crate) fn select(&self, indices: &[usize]) -> Self {
        let mut subset = self.clone();
        subset.segments = indices
            .iter()
            .map(|&index| self.segments[index].clone())
            .collect();
        if self.segment_pages.len() == self.segments.len() {
            subset.segment_pages = indices
                .iter()
                .map(|&index| self.segment_pages[index])
                .collect();
        }
        if self.pairs.len() == self.segments.len() {
            subset.pairs = indices.iter().map(|&index| self.pairs[index].clone()).collect();
        }
        if self.drafts.len() == self.segments.len() {
            subset.drafts = indices.iter().map(|&index| self.drafts[index].clone()).collect();
        }
        // The summary belongs to the whole request: a retry of some of its lines must not
        // write another one over it.
        subset.summarize = None;
        subset
    }

    /// The request that translates the lines at `indices` again. When that is all of them it
    /// keeps its pictures and notes. Otherwise the lines are numbered again from 0, which the numbers
    /// drawn on the pictures would no longer match: it is text only, and the notes of the
    /// analysis are numbered again to match.
    pub(crate) fn retry(&self, indices: &[usize]) -> Self {
        let mut retry = self.select(indices);
        if indices.iter().copied().eq(0..self.segments.len()) {
            retry.summarize = self.summarize;
            return retry;
        }
        retry.drop_images();
        retry.segment_pages.clear();
        retry.instructions = retry
            .instructions
            .map(|instructions| renumber_notes(&instructions, indices));
        retry
    }

    /// A `retry` of lines that only need a fix: the model reads the translation it is to
    /// correct as a draft, so it keeps the words of address, and needs no story of the work.
    pub(crate) fn fix(&self, indices: &[usize], translated: &[String]) -> Self {
        let mut fix = self.retry(indices);
        fix.drafts = indices.iter().map(|&index| translated[index].clone()).collect();
        fix.story = None;
        fix
    }

    /// Drops every image: retries are text only because encoding images on a CPU is slow.
    pub(crate) fn drop_images(&mut self) {
        self.image = None;
        self.page_images.clear();
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_context(mut self, context: impl IntoIterator<Item = TranslationContext>) -> Self {
        self.context = context.into_iter().collect();
        self
    }

    pub(crate) fn prepare_image(&mut self) -> anyhow::Result<()> {
        if let Some(image) = self.image.as_ref() {
            self.image = Some(shrink_to(image, self.image_side)?);
        }
        for image in &mut self.page_images {
            *image = shrink_to(image, self.image_side)?;
        }
        Ok(())
    }

    pub(crate) fn remove_image(&mut self) {
        self.drop_images();
        self.segment_pages.clear();
    }
}

/// The notes of the analysis (see `PageAnalysis::instructions`) hold one `- {id} ...` entry
/// per segment. Keeps the entries of the segments at `indices` and gives each its new number.
fn renumber_notes(instructions: &str, indices: &[usize]) -> String {
    let mut in_notes = false;
    let mut in_segments = false;
    let mut kept = Vec::new();
    for line in instructions.split('\n') {
        if line.starts_with("Notes on this page") {
            in_notes = true;
        } else if line.is_empty() {
            in_notes = false;
            in_segments = false;
        } else if in_notes && line == "Segments:" {
            in_segments = true;
        } else if in_segments
            && let Some((id, rest)) = line
                .strip_prefix("- ")
                .and_then(|entry| entry.split_once(' '))
            && let Ok(id) = id.parse::<usize>()
        {
            if let Some(position) = indices.iter().position(|&index| index == id) {
                kept.push(format!("- {position} {rest}"));
            }
            continue;
        }
        kept.push(line.to_owned());
    }
    kept.join("\n")
}

/// The image scaled down so that its longest side is at most `maximum` pixels.
pub(crate) fn shrink_to(
    image: &Arc<DynamicImage>,
    maximum: u32,
) -> anyhow::Result<Arc<DynamicImage>> {
    let (width, height) = (image.width(), image.height());
    let longest = width.max(height);
    if longest <= maximum {
        return Ok(Arc::clone(image));
    }
    let resized_width = (u64::from(width) * u64::from(maximum) / u64::from(longest)).max(1) as u32;
    let resized_height =
        (u64::from(height) * u64::from(maximum) / u64::from(longest)).max(1) as u32;
    let source = image.to_rgb8();
    let mut resized = RgbImage::new(resized_width, resized_height);
    Resizer::new()
        .resize(
            &source,
            &mut resized,
            &ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
                .use_alpha(false),
        )
        .context("failed to resize translation image")?;
    Ok(Arc::new(DynamicImage::ImageRgb8(resized)))
}

pub(crate) struct EncodedImage {
    pub(crate) data: String,
}

impl EncodedImage {
    pub(crate) fn data_url(&self) -> String {
        format!("data:image/jpeg;base64,{}", self.data)
    }
}

pub(crate) fn encode_image(image: &DynamicImage) -> anyhow::Result<EncodedImage> {
    let rgb = image.to_rgb8();
    let mut bytes = Cursor::new(Vec::new());
    JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY)
        .write_image(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .context("failed to encode translation image")?;
    Ok(EncodedImage {
        data: STANDARD.encode(bytes.into_inner()),
    })
}

/// The picture of a page for the vision models of the analysis, as a data URL: lossless WebP.
/// An inpainted page is mostly flat colour, which WebP stores in a small part of its size, and
/// nothing is blurred: the numbers and the boxes drawn on the page and the small lettering of
/// the balloons stay sharp. The pages of one request travel in one body, so their size adds up.
pub(crate) fn encode_image_lossless(image: &DynamicImage) -> anyhow::Result<String> {
    let rgb = image.to_rgb8();
    let encoded = webp::Encoder::from_rgb(rgb.as_raw(), rgb.width(), rgb.height()).encode_lossless();
    Ok(format!("data:image/webp;base64,{}", STANDARD.encode(&*encoded)))
}

/// The base64 bytes of a picture made by `encode_image_lossless`, for the APIs that take the
/// media type (`image/webp`) and the data apart.
pub(crate) fn lossless_data(url: &str) -> anyhow::Result<&str> {
    url.strip_prefix("data:image/webp;base64,")
        .context("the picture is not a lossless WebP data URL")
}

/// One entry of the glossary built while translating: a name, a recurring term, a
/// character profile, or how one character addresses another. It is replayed to every model that translates later pages.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GlossaryEntry {
    /// `style`, `address`, `character`, `name` or `term`.
    pub kind: String,
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TranslationContext {
    pub source: String,
    pub translation: String,
}

impl TranslationContext {
    #[cfg(test)]
    #[must_use]
    pub fn new(source: impl Into<String>, translation: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            translation: translation.into(),
        }
    }
            }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retry_is_text_only_and_its_notes_follow_the_new_numbers() {
        let blank = Arc::new(DynamicImage::new_rgb8(1, 1));
        let request = TranslationRequest::new(["a", "b", "c"], Language::Vietnamese)
            .with_image(blank)
            .with_story("story")
            .with_instructions(
                "- 1 is my own rule\n\nNotes on this page from a vision model.\nPeople on this page:\n- 2 men\nSegments:\n- 0 speech: x\n- 2 speech: y\n\nGlossary:\n- name: A = B",
            );
        let translated = ["A", "B", "C"].map(str::to_owned);

        let fix = request.fix(&[2], &translated);

        assert_eq!(fix.segments, ["c"]);
        assert_eq!(fix.drafts, ["C"]);
        assert!(fix.image.is_none() && fix.story.is_none());
        assert_eq!(
            fix.instructions.as_deref(),
            Some(
                "- 1 is my own rule\n\nNotes on this page from a vision model.\nPeople on this page:\n- 2 men\nSegments:\n- 0 speech: y\n\nGlossary:\n- name: A = B"
            )
        );
        assert!(request.retry(&[0]).story.is_some());
        assert!(request.retry(&[0, 1, 2]).image.is_some());
    }

    #[test]
    fn the_analysis_picture_is_lossless_webp() {
        // Flat areas with thin coloured lines, like a cleaned page with numbered boxes.
        let mut page = RgbImage::from_pixel(120, 80, image::Rgb([255, 255, 255]));
        for x in 10..110 {
            page.put_pixel(x, 20, image::Rgb([220, 30, 30]));
            page.put_pixel(x, 21, image::Rgb([17, 99, 201]));
        }
        let page = DynamicImage::ImageRgb8(page);
        let url = encode_image_lossless(&page).unwrap();
        let encoded = url.strip_prefix("data:image/webp;base64,").expect("a WebP data URL");
        let bytes = STANDARD.decode(encoded).unwrap();
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::WebP)
            .unwrap()
            .to_rgb8();
        assert_eq!(decoded, page.to_rgb8(), "no pixel changes");
    }
}
