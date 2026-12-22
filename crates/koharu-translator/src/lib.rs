//! Translation through local and hosted providers.

mod address;
mod address_book;
mod address_guide;
mod analysis;
mod backend;
mod character_book;
mod error;
mod language;
mod local;
mod loop_guard;
mod model;
mod polish;
mod prompt;
mod provider;
mod remote;
mod review;
mod script_guard;
mod story;

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use koharu_ml::Device;

use error::{Error, Result};
use local::LocalTranslator;

pub use analysis::{AnalysisConfig, AnalysisModel, AnalysisPage, AnalysisSelection, PageAnalysis};
pub use remote::{
    MAX_DELAY_SECS, MAX_RETRIES, OpenAiCompatibleConfig, OpenAiCompatibleEndpoint, RetryPolicy,
    TokenUsage, Tokens, endpoint_secret_key, is_endpoint_id,
};
pub use backend::{ExpectedPair, GlossaryEntry, TranslationContext, TranslationRequest};
pub use review::ReviewSelection;
pub use story::StoryLine;
pub use polish::Polished;

/// Whether a segment has anything to translate: sound effects made only of punctuation or
/// placeholder glyphs do not, and are not sent to the model.
#[must_use]
pub fn needs_translation(text: &str) -> bool {
    loop_guard::needs_translation(text)
}
pub use language::Language;
pub use model::{GenerationConfig, Model, ModelSelection, Quantization, ReasoningEffort};
pub(crate) use model::{ModelGeneration, QuantizationDefinition, display_name};
pub use provider::{Provider, ProviderConfig, ProvidersConfig};

/// The model that writes the glossary (names, terms, character profiles) every other model follows.
const GLOSSARY_MODEL: &str = "gemma4-26b-a4b-uncensored";

/// How many recent translated lines are replayed as context for the next page, so
/// pronouns, names and tone stay the same from page to page.
const MEMORY_PAIRS: usize = 10;
/// Each remembered line is cut to this many characters to keep the prompt short.
const MEMORY_SEGMENT_CHARS: usize = 80;

/// The glossary is written once per run, after OCR has read every page and before the first
/// page is translated. The glossary model reads this many source lines at a time...
const GLOSSARY_CHUNK_LINES: usize = 40;
/// ...in at most this many reads. This only guards against a runaway work: the whole work is
/// read unless it has more lines than `GLOSSARY_CHUNK_LINES * GLOSSARY_MAX_CHUNKS`.
const GLOSSARY_MAX_CHUNKS: usize = 200;
/// Entries kept in the glossary; the oldest are dropped first.
const GLOSSARY_MAX_ENTRIES: usize = 600;
/// Each glossary field and each shown line is cut to this many characters.
const GLOSSARY_FIELD_CHARS: usize = 240;
const GLOSSARY_LINE_CHARS: usize = 120;
/// The glossary is complete, but a page is translated with only the entries that matter to
/// it: at most this many, most useful kinds first.
const GLOSSARY_BLOCK_MAX_ENTRIES: usize = 50;
/// Character profiles carry the ages and relationships that decide how people address each
/// other, so every page gets them, not only the pages that happen to repeat a name. At most
/// this many.
const GLOSSARY_CHARACTER_MAX_ENTRIES: usize = 16;
/// Address pairs that were given (not guessed) go to every page. At most this many.
const GLOSSARY_ADDRESS_MAX_ENTRIES: usize = 24;
/// Asked of the model when a translation opened with a subject its source line does not have.
const NO_SUBJECT_NOTE: &str = "Retry: each `draft` has a wrong subject: a pronoun or name the source line does not contain, or 'con' / 'cháu' for a speaker not shown to be a child or younger relative of the listener. Fix that and keep the rest, the other words of address included. A speaker the source states (I, 私, 我, 나) is 'tôi' or the word that fits their age and relationship.";
/// Asked of the model when a translation kept Han, kana or hangul that its language does not use,
/// or glued several words together.
fn foreign_script_note(language: Language) -> String {
    format!(
        "Retry: each `draft` kept characters of another language or glued words together. Write it entirely in {language} and its own script, names and honorifics included, with the normal spacing between words. Keep the words of address and the tone."
    )
}
/// Source text of this many previous pages also counts when picking a page's entries, so
/// characters who are only implied on the page keep their pronouns.
const MEMORY_PAGES: usize = 3;
const MEMORY_PAGE_CHARS: usize = 4500;

/// Names, terms and address pairs decided by the glossary model for one work.
#[derive(Default)]
struct Glossary {
    language: Option<Language>,
    project: Option<String>,
    entries: Vec<GlossaryEntry>,
}

impl Glossary {
    /// Starts over for another work or another target language; the same work keeps what it
    /// has, so a later run extends the glossary instead of rebuilding it.
    /// Returns whether it started over.
    fn begin(&mut self, project: &str, language: Language) -> bool {
        let restart = self.language != Some(language) || self.project.as_deref() != Some(project);
        if restart {
            self.entries.clear();
        }
        self.language = Some(language);
        self.project = Some(project.to_owned());
        restart
    }

    /// Writes entries that were decided on purpose, by the analysis that read the whole work:
    /// an entry of the same kind and source takes the new target, the others are added. A
    /// later run of the same work thus replaces what an earlier one wrote.
    fn replace(&mut self, entries: Vec<GlossaryEntry>) {
        for entry in entries.into_iter().filter_map(clean_entry) {
            let source = entry.source.to_lowercase();
            match self
                .entries
                .iter_mut()
                .find(|known| known.kind == entry.kind && known.source.to_lowercase() == source)
            {
                Some(known) => known.target = entry.target,
                None => self.entries.push(entry),
            }
        }
        let excess = self.entries.len().saturating_sub(GLOSSARY_MAX_ENTRIES);
        self.entries.drain(..excess);
    }

    /// Adds entries that are not known yet. Existing entries win, so a rendering never
    /// flips once it has been chosen.
    fn merge(&mut self, entries: Vec<GlossaryEntry>) {
        for entry in entries.into_iter().filter_map(clean_entry) {
            let source = entry.source.to_lowercase();
            let known = self
                .entries
                .iter()
                .any(|known| known.kind == entry.kind && known.source.to_lowercase() == source);
            if !known {
                self.entries.push(entry);
            }
        }
        let excess = self.entries.len().saturating_sub(GLOSSARY_MAX_ENTRIES);
        self.entries.drain(..excess);
    }
}

/// `style` entries always apply; the others are ordered by how much they help a page.
const GLOSSARY_KINDS: [&str; 5] = ["style", "address", "character", "name", "term"];

/// The entries that matter to a page, most useful kinds first: those whose source text
/// appears in `corpus`, plus every `style`, `character` and `address` entry (a pair the model
/// chose earlier applies to the next pages even when neither name is spoken on them).
fn relevant_entries(entries: &[GlossaryEntry], corpus: &str) -> Vec<GlossaryEntry> {
    let corpus = corpus.to_lowercase();
    let mentioned = |text: &str| {
        let text = text.trim().to_lowercase();
        !text.is_empty() && corpus.contains(&text)
    };
    let mut selected: Vec<&GlossaryEntry> = entries
        .iter()
        .filter(|entry| match entry.kind.as_str() {
            "style" | "character" | "address" => true,
            _ => mentioned(&entry.source),
        })
        .collect();
    let (mut characters, mut addresses) = (0, 0);
    selected.retain(|entry| match entry.kind.as_str() {
        "character" => {
            characters += 1;
            characters <= GLOSSARY_CHARACTER_MAX_ENTRIES
        }
        "address" => {
            addresses += 1;
            addresses <= GLOSSARY_ADDRESS_MAX_ENTRIES
        }
        _ => true,
    });
    selected.sort_by_key(|entry| {
        GLOSSARY_KINDS
            .iter()
            .position(|kind| *kind == entry.kind)
            .unwrap_or(GLOSSARY_KINDS.len())
    });
    selected.truncate(GLOSSARY_BLOCK_MAX_ENTRIES);
    selected.into_iter().cloned().collect()
}

fn clean_entry(entry: GlossaryEntry) -> Option<GlossaryEntry> {
    let kind = entry.kind.trim().to_lowercase();
    let kind = if GLOSSARY_KINDS.contains(&kind.as_str()) {
        kind
    } else {
        "term".to_owned()
    };
    let source: String = entry.source.trim().chars().take(GLOSSARY_FIELD_CHARS).collect();
    let target: String = entry.target.trim().chars().take(GLOSSARY_FIELD_CHARS).collect();
    (!source.is_empty() && !target.is_empty()).then_some(GlossaryEntry {
        kind,
        source,
        target,
    })
}

/// Source lines worth showing to the glossary model: with text, trimmed, cut short, each
/// distinct line once, in reading order.
fn prepare_glossary_lines(lines: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    lines
        .into_iter()
        .filter(|line| loop_guard::needs_translation(line))
        .map(|line| {
            line.trim()
                .chars()
                .take(GLOSSARY_LINE_CHARS)
                .collect::<String>()
        })
        .filter(|line| seen.insert(line.clone()))
        .collect()
}

/// The reads of the glossary model: consecutive chunks, thinned out evenly when the work is
/// long so the phase stays bounded.
fn glossary_chunks(lines: &[String]) -> Vec<&[String]> {
    let chunks: Vec<&[String]> = lines.chunks(GLOSSARY_CHUNK_LINES).collect();
    if chunks.len() <= GLOSSARY_MAX_CHUNKS {
        return chunks;
    }
    (0..GLOSSARY_MAX_CHUNKS)
        .map(|index| chunks[index * chunks.len() / GLOSSARY_MAX_CHUNKS])
        .collect()
}

/// The character profiles for the address pass: one per distinct profile, so a character the
/// lines name in several ways is not counted twice, and no more than a page carries.
fn distinct_characters(entries: &[GlossaryEntry]) -> Vec<GlossaryEntry> {
    let mut seen = std::collections::HashSet::new();
    entries
        .iter()
        .filter(|entry| entry.kind == "character" && seen.insert(entry.target.clone()))
        .take(GLOSSARY_CHARACTER_MAX_ENTRIES)
        .cloned()
        .collect()
}

fn glossary_selection() -> ModelSelection {
    ModelSelection {
        provider: Provider::Local,
        model: Some(GLOSSARY_MODEL.to_owned()),
        quantization: None,
        vision: false,
        reasoning: false,
    }
}

struct TranslationMemory {
    language: Option<Language>,
    recent: VecDeque<TranslationContext>,
    /// Source text of the last few pages, to pick the glossary entries of implied characters.
    recent_pages: VecDeque<String>,
}

impl Default for TranslationMemory {
    fn default() -> Self {
        Self {
            language: None,
            recent: VecDeque::new(),
            recent_pages: VecDeque::new(),
        }
    }
}

#[derive(Clone)]
pub struct Translator {
    providers: koharu_config::Config<ProvidersConfig>,
    local: Arc<tokio::sync::Mutex<Option<LoadedLocal>>>,
    /// Holds the glossary model while another model translates, so neither evicts the other.
    glossary_model: Arc<tokio::sync::Mutex<Option<LoadedLocal>>>,
    memory: Arc<std::sync::Mutex<TranslationMemory>>,
    glossary: Arc<std::sync::Mutex<Glossary>>,
    /// The pronoun pair of every direction (who speaks to whom) that the translations confirmed.
    pairs: Arc<std::sync::Mutex<address::PairBook>>,
    /// Who addresses whom with which words, as the pages translated until now have it.
    address_book: Arc<std::sync::Mutex<address_book::AddressBook>>,
    /// The people of the work, with their portraits cut from the pages (cloud models that see
    /// the pages).
    character_book: Arc<std::sync::Mutex<character_book::CharacterBook>>,
    /// Where the people of the last answer stand, until `keep_characters` cuts them out.
    sightings: Arc<std::sync::Mutex<Vec<character_book::Sighting>>>,
    /// The story of the work as the analysis told it, for the model that translates every page.
    story: Arc<std::sync::Mutex<polish::Story>>,
    client: reqwest::Client,
    device: Device,
    /// The most tokens a page image may take for a local model that reads pictures.
    image_tokens: Arc<std::sync::atomic::AtomicU32>,
    /// The summary of the work a local model wrote with its last translation, for the pipeline
    /// to take (see `take_story_update`).
    story_update: Arc<std::sync::Mutex<Option<String>>>,
}

struct LoadedLocal {
    model: Option<String>,
    quantization: Option<String>,
    image_tokens: u32,
    translator: Arc<LocalTranslator>,
}

impl LoadedLocal {
    fn matches(&self, selection: &ModelSelection, image_tokens: u32) -> bool {
        self.model == selection.model
            && self.quantization == selection.quantization
            && self.image_tokens == image_tokens
    }
}

impl Translator {
    /// The summary of the work the model wrote with its last translation, when the request asked
    /// for it (`TranslationRequest::with_summary`); empties the record. None when it was not
    /// asked, or did not write one: the summary is then written by `summarize_story`.
    pub fn take_story_update(&self) -> Option<String> {
        self.story_update
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
    }

    /// Writes a character id as the table of address shows it (`C2 (Maya)`).
    fn label_fn(&self) -> impl Fn(&str) -> String + '_ {
        move |id| {
            self.character_book
                .lock()
                .map(|book| book.label(id))
                .unwrap_or_else(|_| id.to_owned())
        }
    }

    /// Cuts the people the last answer listed out of the original pages it was made from (in
    /// the order of the page pictures of the request) and keeps them as portraits for the next
    /// requests.
    pub fn keep_characters(&self, pages: &[Arc<image::DynamicImage>]) {
        let placed = self
            .sightings
            .lock()
            .map(|mut sightings| std::mem::take(&mut *sightings))
            .unwrap_or_default();
        if placed.is_empty() || pages.is_empty() {
            return;
        }
        let Ok(mut book) = self.character_book.lock() else {
            return;
        };
        for sighting in placed {
            let index = if pages.len() == 1 {
                0
            } else {
                sighting.page.saturating_sub(1)
            };
            let Some(page) = pages.get(index) else {
                continue;
            };
            match character_book::crop(page, &sighting.bounds) {
                Some((portrait, area)) => book.set_portrait(&sighting.id, portrait, area),
                None => tracing::debug!(id = %sighting.id, "no usable box for a character"),
            }
        }
    }

    /// Forgets the characters, e.g. when another run begins.
    pub fn reset_characters(&self) {
        if let Ok(mut book) = self.character_book.lock() {
            book.clear();
        }
        if let Ok(mut sightings) = self.sightings.lock() {
            sightings.clear();
        }
    }

    /// Keeps the summary and the words of address a cloud model wrote with its translations.
    fn take_written(&self, request: &TranslationRequest) {
        let written = request
            .written
            .lock()
            .ok()
            .and_then(|mut written| written.take());
        let (Some(max_chars), Some(mut written)) = (request.summarize, written) else {
            return;
        };
        if request.wants_characters() {
            // The people of the pages get their ids, and the rows of address follow them.
            if let Ok(mut characters) = self.character_book.lock() {
                let (placed, renames) = characters.identify(std::mem::take(&mut written.characters));
                written.address = character_book::remap_rows(
                    &characters,
                    &renames,
                    std::mem::take(&mut written.address),
                );
                if let Ok(mut sightings) = self.sightings.lock() {
                    *sightings = placed;
                }
            }
        }
        if let Ok(mut book) = self.address_book.lock() {
            book.merge(request.target_language, written.address);
            let label = self.label_fn();
            if let Some(table) = book.lines_with(request.target_language, &label) {
                tracing::info!(%table, "words of address of the work");
            }
        }
        *self
            .story_update
            .lock()
            .unwrap_or_else(|error| error.into_inner()) =
            Some(story::clip(&written.summary, max_chars));
    }

    /// Sets the most tokens a page image may take for a local model that reads pictures: the
    /// higher it is, the sharper the pages are read and the more memory and time every request
    /// takes. A model already loaded with another value is loaded again at its next use.
    pub fn set_image_tokens(&self, tokens: u32) {
        self.image_tokens
            .store(tokens, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets how a failed request to a hosted provider is sent again: `retries` more times,
    /// `delay_secs` seconds before each, whatever the reason of the failure. 0 retries sends
    /// every request once. Applies to every request sent from now on, the analysis, the review
    /// and the glossary included; the values are held to `MAX_RETRIES` and `MAX_DELAY_SECS`.
    pub fn set_retry(&self, retries: u32, delay_secs: u32) {
        remote::set_retry_policy(RetryPolicy::new(retries, delay_secs));
    }

    /// The tokens the models of the providers have used (by provider and model) since the last
    /// `reset_token_usage`: the analysis, the translations and the glossary included. The local
    /// model uses no provider and is not counted.
    #[must_use]
    pub fn token_usage(&self) -> TokenUsage {
        remote::token_usage()
    }

    /// Starts counting the tokens from zero (a new run of a work).
    pub fn reset_token_usage(&self) {
        remote::reset_token_usage();
    }

    pub fn from_config(
        device: Device,
        providers: koharu_config::Config<ProvidersConfig>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            providers,
            local: Arc::new(tokio::sync::Mutex::new(None)),
            glossary_model: Arc::new(tokio::sync::Mutex::new(None)),
            memory: Arc::new(std::sync::Mutex::new(TranslationMemory::default())),
            glossary: Arc::new(std::sync::Mutex::new(Glossary::default())),
            pairs: Arc::new(std::sync::Mutex::new(address::PairBook::default())),
            address_book: Arc::new(std::sync::Mutex::new(address_book::AddressBook::default())),
            character_book: Arc::new(std::sync::Mutex::new(character_book::CharacterBook::default())),
            sightings: Arc::new(std::sync::Mutex::new(Vec::new())),
            story: Arc::new(std::sync::Mutex::new(polish::Story::default())),
            client: koharu_runtime::http_client()?,
            device,
            image_tokens: Arc::new(std::sync::atomic::AtomicU32::new(
                local::DEFAULT_IMAGE_TOKENS,
            )),
            story_update: Arc::new(std::sync::Mutex::new(None)),
        })
    }

    #[must_use]
    pub fn model(selection: &ModelSelection) -> &'static str {
        selection.provider.into()
    }

    #[must_use]
    pub fn supports_vision(selection: &ModelSelection, generation: &GenerationConfig) -> bool {
        generation.vision.unwrap_or(false)
            && (selection.provider != Provider::Local || local::supports_vision(selection))
    }

    #[must_use]
    pub fn loaded(&self, selection: &ModelSelection) -> bool {
        if selection.provider != Provider::Local {
            return true;
        }
        // A model loaded with another image detail is loaded again at its next use.
        let image_tokens = self.image_tokens.load(std::sync::atomic::Ordering::Relaxed);
        self.local
            .try_lock()
            .map(|loaded| {
                loaded
                    .as_ref()
                    .is_some_and(|loaded| loaded.matches(selection, image_tokens))
            })
            .unwrap_or(true)
    }

    pub fn unload(&self) -> bool {
        let fallback = self
            .glossary_model
            .try_lock()
            .map(|mut loaded| loaded.take().is_some())
            .unwrap_or(false);
        let main = self
            .local
            .try_lock()
            .map(|mut loaded| loaded.take().is_some())
            .unwrap_or(false);
        main || fallback
    }

    #[tracing::instrument(skip_all)]
    pub async fn load_model(&self, selection: &ModelSelection) -> anyhow::Result<()> {
        if selection.provider == Provider::Local {
            self.local(selection).await?;
        }
        Ok(())
    }

    #[tracing::instrument(
        target = "koharu_metrics",
        name = "model_run",
        skip_all,
        fields(
            stage = "translation",
            provider = %selection.provider,
            model = selection.model.as_deref().unwrap_or("provider_default"),
            target_language = request.target_language.tag(),
            outcome = tracing::field::Empty,
        ),
    )]
    pub async fn translate(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        mut request: TranslationRequest,
    ) -> anyhow::Result<(&'static str, Vec<String>)> {
        let _metric = tracing::info_span!(
            target: "koharu_metrics",
            "translation_request",
            provider = %selection.provider,
            model = selection.model.as_deref().unwrap_or("provider_default"),
            target_language = request.target_language.tag(),
        );
        let provider = selection.provider;
        let provider_id: &'static str = provider.into();
        if request.segments.is_empty() {
            tracing::Span::current().record("outcome", "skipped");
            return Ok((provider_id, request.segments));
        }

        let generation = generation.for_model(selection);
        // The review model may read the pages even when the translation model does not.
        let review_pictures = if request.review.is_some() {
            request.page_pictures()
        } else {
            Vec::new()
        };

        request.lists_address = selection.provider != Provider::Local;
        if request.context.is_empty() {
            request.context = self.recall(request.target_language);
        }
        let label = self.label_fn();
        let table = self
            .address_book
            .lock()
            .ok()
            .and_then(|book| book.block_with(request.target_language, &label));
        let glossary = self.glossary_block(request.target_language, &request.segments);
        for block in [glossary, table].into_iter().flatten() {
            request.instructions = Some(
                match request.instructions.as_deref().map(str::trim) {
                    Some(instructions) if !instructions.is_empty() => {
                        format!("{instructions}\n\n{block}")
                    }
                    _ => block,
                },
            );
        }

        if Self::supports_vision(selection, &generation) {
            request.prepare_image()?;
        } else {
            request.remove_image();
        }
        // A cloud model that sees the pages and writes the summary also lists the people on them,
        // and is shown the portraits of the ones known so far.
        request.lists_characters = request.lists_address;
        request.characters = Vec::new();
        if request.wants_characters()
            && let Ok(book) = self.character_book.lock()
        {
            request.characters = book.known();
        }

        let expected = request.segments.len();
        let translatable: Vec<usize> = request
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| loop_guard::needs_translation(segment))
            .map(|(index, _)| index)
            .collect();
        let translated = if translatable.len() == expected {
            self.translate_segments(selection, generation, &request)
                .await?
        } else if translatable.is_empty() {
            request.segments.clone()
        } else {
            let subset = request.select(&translatable);
            let partial = self
                .translate_segments(selection, generation, &subset)
                .await?;
            if partial.len() != translatable.len() {
                return Err(Error::SegmentCount {
                    provider: provider_id,
                    expected: translatable.len(),
                    actual: partial.len(),
                }
                .into());
            }
            let mut merged = request.segments.clone();
            for (&index, text) in translatable.iter().zip(partial) {
                merged[index] = text;
            }
            merged
        };
        if translated.len() != expected {
            return Err(Error::SegmentCount {
                provider: provider_id,
                expected,
                actual: translated.len(),
            }
            .into());
        }
        // A name that keeps its Japanese honorific (`Yuu君`) is written the way the language
        // does (`Yuu-kun`) before anything compares the lines with the pairs of the notes.
        let translated = if request.target_language.uses_cjk() {
            translated
        } else {
            script_guard::latinize_all(translated)
        };
        let translated = if request.target_language == Language::Vietnamese {
            self.without_invented_subjects(selection, generation, &request, translated)
                .await
        } else {
            translated
        };
        let translated = self
            .without_foreign_script(selection, generation, &request, translated)
            .await;
        let translated = self
            .reviewed_address(&request, &review_pictures, translated)
            .await;
        self.remember(request.target_language, &request.segments, &translated);
        tracing::Span::current().record("outcome", "completed");
        Ok((provider_id, translated))
    }

    /// The names of the glossary: a line that holds one of them may rightly start with it.
    fn glossary_names(&self) -> Vec<String> {
        self.glossary
            .lock()
            .map(|glossary| {
                glossary
                    .entries
                    .iter()
                    .filter(|entry| entry.kind == "name" || entry.kind == "character")
                    .map(|entry| entry.source.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Translates again the lines that open with a subject their source does not have, with
    /// the rule spelled out. A line that still has one afterwards keeps the new translation
    /// and is reported.
    async fn without_invented_subjects(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        request: &TranslationRequest,
        mut translated: Vec<String>,
    ) -> Vec<String> {
        let names = self.glossary_names();
        let flagged: Vec<usize> = (0..translated.len())
            .filter(|&index| {
                loop_guard::needs_translation(&request.segments[index])
                    && prompt::invented_subject(
                        &request.segments[index],
                        &translated[index],
                        &names,
                    )
            })
            .collect();
        if flagged.is_empty() {
            return translated;
        }
        tracing::warn!(
            count = flagged.len(),
            sources = ?preview(&request.segments, &flagged),
            "translations open with a subject the source does not have; translating them again"
        );
        let mut retry = request.fix(&flagged, &translated);
        retry.instructions = Some(match retry.instructions.take() {
            Some(instructions) if !instructions.trim().is_empty() => {
                format!("{instructions}\n\n{NO_SUBJECT_NOTE}")
            }
            _ => NO_SUBJECT_NOTE.to_owned(),
        });
        match self.translate_segments(selection, generation, &retry).await {
            Ok(retried) if retried.len() == flagged.len() => {
                for (&index, text) in flagged.iter().zip(retried) {
                    translated[index] = text;
                }
                let still: Vec<usize> = flagged
                    .iter()
                    .copied()
                    .filter(|&index| {
                        prompt::invented_subject(
                            &request.segments[index],
                            &translated[index],
                            &names,
                        )
                    })
                    .collect();
                if !still.is_empty() {
                    tracing::warn!(
                        count = still.len(),
                        sources = ?preview(&request.segments, &still),
                        "lines still open with a subject the source does not have"
                    );
                }
            }
            Ok(_) => tracing::warn!("the second pass returned the wrong number of lines; keeping the first"),
            Err(error) => tracing::warn!(%error, "the second pass failed; keeping the first translation"),
        }
        translated
    }

    /// Translates again the lines that hold a word glued from several others (see
    /// `has_glued_words`, which makes the renderer shrink the line), and the lines that kept some
    /// Han, kana or hangul in a language that does not
    /// use them (a name copied with its Japanese honorific that `latinize_all` could not read, a
    /// word left in the source language). Such a line is laid out as vertical Japanese by the
    /// renderer. A line that is mostly of those scripts, or the source itself, is a sound or a
    /// sign the model chose to leave and is not translated again. A line that still holds a
    /// character afterwards keeps the new translation and is reported.
    async fn without_foreign_script(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        request: &TranslationRequest,
        mut translated: Vec<String>,
    ) -> Vec<String> {
        let leaks = |index: usize, translated: &[String]| {
            loop_guard::needs_translation(&request.segments[index])
                && (script_guard::leaks_foreign_script(
                    &request.segments[index],
                    &translated[index],
                    request.target_language,
                )
                    || script_guard::has_glued_words(&translated[index]))
        };
        let flagged: Vec<usize> = (0..translated.len())
            .filter(|&index| leaks(index, &translated))
            .collect();
        if flagged.is_empty() {
            return translated;
        }
        tracing::warn!(
            count = flagged.len(),
            sources = ?preview(&request.segments, &flagged),
            "translations keep a foreign script or glue words together; translating them again"
        );
        let note = foreign_script_note(request.target_language);
        let mut retry = request.fix(&flagged, &translated);
        retry.instructions = Some(match retry.instructions.take() {
            Some(instructions) if !instructions.trim().is_empty() => {
                format!("{instructions}\n\n{note}")
            }
            _ => note,
        });
        match self.translate_segments(selection, generation, &retry).await {
            Ok(retried) if retried.len() == flagged.len() => {
                for (&index, text) in flagged.iter().zip(retried) {
                    translated[index] = if request.target_language.uses_cjk() {
                        text
                    } else {
                        script_guard::latinize_honorifics(&text)
                    };
                }
                let still: Vec<usize> = flagged
                    .iter()
                    .copied()
                    .filter(|&index| leaks(index, &translated))
                    .collect();
                if !still.is_empty() {
                    tracing::warn!(
                        count = still.len(),
                        sources = ?preview(&request.segments, &still),
                        "lines still keep a foreign script or glued words"
                    );
                }
            }
            Ok(_) => tracing::warn!("the script retry returned the wrong number of lines; keeping the first"),
            Err(error) => tracing::warn!(%error, "the script retry failed; keeping the first translation"),
        }
        translated
    }

    /// The part of the glossary that matters to this page, as a prompt block. The glossary
    /// holds everything decided for the work; a page only carries the entries about the
    /// names, terms and characters on it (or on the pages just before it).
    fn glossary_block(&self, language: Language, segments: &[String]) -> Option<String> {
        let mut selected = Vec::new();
        if let Ok(glossary) = self.glossary.lock()
            && glossary.language == Some(language)
            && !glossary.entries.is_empty()
        {
            let mut corpus = segments.join("\n");
            if let Ok(memory) = self.memory.lock() {
                for page in &memory.recent_pages {
                    corpus.push('\n');
                    corpus.push_str(page);
                }
            }
            selected = relevant_entries(&glossary.entries, &corpus);
        }
        // The pairs the translations confirmed go to every page, whatever the glossary says.
        if language == Language::Vietnamese
            && let Ok(pairs) = self.pairs.lock()
        {
            for (source, target) in pairs.entries().into_iter().take(GLOSSARY_ADDRESS_MAX_ENTRIES) {
                let known = selected.iter().any(|entry| {
                    entry.kind == "address" && entry.source.eq_ignore_ascii_case(&source)
                });
                if !known {
                    selected.push(GlossaryEntry {
                        kind: "address".to_owned(),
                        source,
                        target,
                    });
                }
            }
        }
        if selected.is_empty() {
            return None;
        }
        Some(prompt::render_glossary(&selected))
    }

    /// Writes the glossary of a work from the OCR text of all its pages: the glossary model
    /// reads the lines in chunks and decides the renderings of names and terms and the address pairs, then it is released so the translation model can take its place. Only local
    /// models write glossaries; any other provider translates without one.
    ///
    /// A failure leaves the glossary as it was and is reported to the caller, which is
    /// expected to translate anyway.
    pub async fn build_glossary(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        language: Language,
        project: &str,
        lines: Vec<String>,
        stop: impl Fn() -> bool + Send + Sync,
    ) -> anyhow::Result<()> {
        let restarted = self
            .glossary
            .lock()
            .map(|mut glossary| glossary.begin(project, language))
            .unwrap_or(false);
        if restarted && let Ok(mut memory) = self.memory.lock() {
            // Another work (or language): its first page must not see the lines of the last.
            memory.recent.clear();
            memory.recent_pages.clear();
        }
        if restarted && let Ok(mut pairs) = self.pairs.lock() {
            pairs.clear();
        }
        if restarted && let Ok(mut book) = self.address_book.lock() {
            book.clear();
        }
        if selection.provider != Provider::Local {
            return Ok(());
        }
        let lines = prepare_glossary_lines(lines);
        if lines.is_empty() {
            return Ok(());
        }
        let generation = generation.for_model(selection);
        let shared = selection.model.as_deref() == Some(GLOSSARY_MODEL);
        if !shared {
            // Make room: the translation model is loaded again once the glossary is done.
            *self.local.lock().await = None;
        }
        let started = Instant::now();
        let result = self
            .write_glossary(selection, shared, generation, language, &lines, &stop)
            .await;
        if !shared {
            *self.glossary_model.lock().await = None;
        }
        let entries = self
            .glossary
            .lock()
            .map(|glossary| glossary.entries.len())
            .unwrap_or(0);
        if let Ok(glossary) = self.glossary.lock() {
            for entry in &glossary.entries {
                // No parent span, so the line is printed at once instead of when the whole
                // translation job (which can take hours on a CPU) finishes.
                tracing::debug!(
                    parent: None,
                    kind = %entry.kind,
                    source = %entry.source,
                    target = %entry.target,
                    "glossary entry"
                );
            }
        }
        tracing::info!(
            parent: None,
            entries,
            lines = lines.len(),
            secs = started.elapsed().as_secs_f32(),
            "glossary phase finished"
        );
        result
    }

    async fn write_glossary(
        &self,
        selection: &ModelSelection,
        shared: bool,
        generation: GenerationConfig,
        language: Language,
        lines: &[String],
        stop: &(impl Fn() -> bool + Send + Sync),
    ) -> anyhow::Result<()> {
        let loaded = if shared {
            self.local(selection).await
        } else {
            self.load_into(&self.glossary_model, &glossary_selection())
                .await
        };
        let translator = loaded?;
        for chunk in glossary_chunks(lines) {
            if stop() {
                break;
            }
            let known = self
                .glossary
                .lock()
                .map(|glossary| relevant_entries(&glossary.entries, &chunk.join("\n")))
                .unwrap_or_default();
            match translator
                .extract_glossary(language, &known, chunk, generation)
                .await
            {
                Ok(entries) => {
                    if let Ok(mut glossary) = self.glossary.lock() {
                        glossary.merge(entries);
                    }
                }
                Err(error) => tracing::warn!(%error, "glossary chunk failed; continuing"),
            }
        }
        // A line of OCR text does not say who speaks it, so the pairs are decided from the
        // character profiles the chunks wrote, once the whole work has been read.
        if prompt::PROFILES && prompt::decides_address(language) && !stop() {
            let characters = self
                .glossary
                .lock()
                .map(|glossary| distinct_characters(&glossary.entries))
                .unwrap_or_default();
            if characters.len() >= 2 {
                match translator
                    .extract_addresses(language, &characters, generation)
                    .await
                {
                    Ok(entries) => {
                        if let Ok(mut glossary) = self.glossary.lock() {
                            glossary.merge(entries);
                        }
                    }
                    Err(error) => tracing::warn!(%error, "address pass failed; continuing"),
                }
            }
        }
        Ok(())
    }

    /// Lines remembered from the previous pages of the same work and target language. They do
    /// not expire: a work can take hours, and another work clears them when it begins.
    fn recall(&self, language: Language) -> Vec<TranslationContext> {
        let Ok(mut memory) = self.memory.lock() else {
            return Vec::new();
        };
        if memory.language != Some(language) {
            memory.recent.clear();
            memory.recent_pages.clear();
            return Vec::new();
        }
        memory.recent.iter().cloned().collect()
    }

    /// Remembers the lines that translated cleanly, newest last.
    fn remember(&self, language: Language, sources: &[String], translations: &[String]) {
        let Ok(mut memory) = self.memory.lock() else {
            return;
        };
        if memory.language != Some(language) {
            memory.recent.clear();
            memory.recent_pages.clear();
        }
        memory.language = Some(language);
        for (source, translation) in sources.iter().zip(translations) {
            if !loop_guard::needs_translation(source)
                || translation.trim() == source.trim()
                || loop_guard::is_looping(source, translation)
            {
                continue;
            }
            memory.recent.push_back(TranslationContext {
                source: source.chars().take(MEMORY_SEGMENT_CHARS).collect(),
                translation: translation.chars().take(MEMORY_SEGMENT_CHARS).collect(),
            });
        }
        while memory.recent.len() > MEMORY_PAIRS {
            memory.recent.pop_front();
        }
        let page: String = sources
            .iter()
            .filter(|source| loop_guard::needs_translation(source))
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n")
            .chars()
            .take(MEMORY_PAGE_CHARS)
            .collect();
        memory.recent_pages.push_back(page);
        while memory.recent_pages.len() > MEMORY_PAGES {
            memory.recent_pages.pop_front();
        }
    }

    /// Forgets the remembered lines and the glossary, e.g. when another work begins.
    pub fn forget(&self) {
        if let Ok(mut memory) = self.memory.lock() {
            memory.recent.clear();
            memory.recent_pages.clear();
        }
        if let Ok(mut glossary) = self.glossary.lock() {
            glossary.entries.clear();
        }
        if let Ok(mut book) = self.address_book.lock() {
            book.clear();
        }
        self.reset_characters();
        if let Ok(mut pairs) = self.pairs.lock() {
            pairs.clear();
        }
        if let Ok(mut story) = self.story.lock() {
            *story = polish::Story::default();
        }
    }

    /// Translates every segment; what cannot be translated keeps its source text.
    async fn translate_segments(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        request: &TranslationRequest,
    ) -> anyhow::Result<Vec<String>> {
        self.translate_guarded(selection, generation, request)
            .await
            .map(|(translated, _kept)| translated)
    }

    /// Translates every segment with the main model. With reasoning enabled the first pass
    /// runs with reasoning;
    /// segments that come back looping (or never come back because the response was cut
    /// off) are translated again with reasoning disabled, and only those segments.
    /// Whatever still fails keeps its source text instead of failing the page; the indices of
    /// those segments are returned too.
    async fn translate_guarded(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        request: &TranslationRequest,
    ) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
        let reasoning = generation.reasoning == Some(true);
        let total = request.segments.len();
        let (mut translated, redo) = match self.dispatch(selection, generation, request).await {
            Ok(translated) => {
                if translated.len() != total {
                    return Ok((translated, Vec::new()));
                }
                let mut redo = if reasoning {
                    loop_guard::looping_segments(&request.segments, &translated)
                } else {
                    Vec::new()
                };
                for index in loop_guard::untranslated_segments(&request.segments, &translated) {
                    if !redo.contains(&index) {
                        redo.push(index);
                    }
                }
                redo.sort_unstable();
                (translated, redo)
            }
            Err(error) => {
                let recovered = invalid_output(&error).map(|output| {
                    prompt::salvage_translations(&output.response, &request.segments)
                });
                if !retryable(&error) || !(reasoning || recovered.is_some()) {
                    return Err(error);
                }
                let (translated, mut redo) =
                    recovered.unwrap_or_else(|| (request.segments.clone(), (0..total).collect()));
                for index in loop_guard::looping_segments(&request.segments, &translated) {
                    if !redo.contains(&index) {
                        redo.push(index);
                    }
                }
                redo.sort_unstable();
                tracing::warn!(
                    %error,
                    redo = redo.len(),
                    total,
                    "translation failed; unrecovered segments need another pass"
                );
                (translated, redo)
            }
        };
        if redo.is_empty() {
            return Ok((translated, redo));
        }
        if !reasoning {
            tracing::warn!(
                kept = redo.len(),
                total,
                sources = ?preview(&request.segments, &redo),
                "segments could not be translated; keeping source text"
            );
            return Ok((translated, redo));
        }

        tracing::warn!(
            looping = redo.len(),
            total,
            sources = ?preview(&request.segments, &redo),
            "reasoning pass produced looping segments; translating them again without reasoning"
        );
        let retry = request.retry(&redo);
        let mut failed: Vec<usize> = Vec::new();
        let without_reasoning = GenerationConfig {
            reasoning: Some(false),
            ..generation
        };
        let retried = match self.dispatch(selection, without_reasoning, &retry).await {
            Ok(retried) => {
                if retried.len() != redo.len() {
                    let provider: &'static str = selection.provider.into();
                    return Err(Error::SegmentCount {
                        provider,
                        expected: redo.len(),
                        actual: retried.len(),
                    }
                    .into());
                }
                retried
            }
            Err(error) => match invalid_output(&error).filter(|_| retryable(&error)) {
                Some(output) => {
                    let (partial, missing) =
                        prompt::salvage_translations(&output.response, &retry.segments);
                    failed.extend(missing.iter().map(|&position| redo[position]));
                    tracing::warn!(
                        %error,
                        kept = missing.len(),
                        "translation without reasoning failed; keeping source text for the rest"
                    );
                    partial
                }
                None => return Err(error),
            },
        };
        for (&index, text) in redo.iter().zip(retried) {
            translated[index] = text;
        }
        for index in loop_guard::untranslated_segments(&request.segments, &translated) {
            if !failed.contains(&index) {
                failed.push(index);
            }
        }
        let remaining = loop_guard::looping_segments(&request.segments, &translated);
        if !remaining.is_empty() {
            tracing::warn!(
                kept = remaining.len(),
                sources = ?preview(&request.segments, &remaining),
                "segments still loop without reasoning; keeping source text"
            );
            for &index in &remaining {
                translated[index] = request.segments[index].clone();
                if !failed.contains(&index) {
                    failed.push(index);
                }
            }
        }
        failed.sort_unstable();
        Ok((translated, failed))
    }

    async fn dispatch(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        request: &TranslationRequest,
    ) -> anyhow::Result<Vec<String>> {
        if selection.provider == Provider::Local {
            let local = self.local(selection).await?;
            let translated = local.translate(request.clone(), generation).await?;
            let summary = local.take_summary();
            if let (Some(max_chars), Some(summary)) = (request.summarize, summary) {
                *self
                    .story_update
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) =
                    Some(story::clip(&summary, max_chars));
            }
            Ok(translated)
        } else {
            let providers = self.providers.read()?.clone();
            let translated =
                remote::translate(&self.client, &providers, selection, &generation, request)
                    .await?;
            self.take_written(request);
            Ok(translated)
        }
    }

    #[tracing::instrument(skip_all)]
    pub async fn models() -> anyhow::Result<Vec<Model>> {
        static CLIENT: tokio::sync::OnceCell<reqwest::Client> = tokio::sync::OnceCell::const_new();

        let providers = ProvidersConfig::load()?;
        let providers = providers.read()?.clone();
        let client = CLIENT
            .get_or_try_init(|| async {
                reqwest::Client::builder()
                    .timeout(Duration::from_secs(5))
                    .build()
            })
            .await?;
        let mut models = local::models();
        models.extend(remote::models(client, &providers).await);
        Ok(models)
    }

    async fn local(&self, selection: &ModelSelection) -> Result<Arc<LocalTranslator>> {
        self.load_into(&self.local, selection).await
    }

    async fn load_into(
        &self,
        slot: &tokio::sync::Mutex<Option<LoadedLocal>>,
        selection: &ModelSelection,
    ) -> Result<Arc<LocalTranslator>> {
        let image_tokens = self.image_tokens.load(std::sync::atomic::Ordering::Relaxed);
        let mut loaded = slot.lock().await;
        if loaded
            .as_ref()
            .is_none_or(|loaded| !loaded.matches(selection, image_tokens))
        {
            *loaded = Some(LoadedLocal {
                model: selection.model.clone(),
                quantization: selection.quantization.clone(),
                image_tokens,
                translator: Arc::new(
                    LocalTranslator::load(self.device.clone(), selection, image_tokens).await?,
                ),
            });
        }
        Ok(Arc::clone(
            &loaded
                .as_ref()
                .expect("local translator was loaded")
                .translator,
        ))
    }
}

/// The start of each listed segment, for log lines.
fn preview(segments: &[String], indices: &[usize]) -> Vec<String> {
    indices
        .iter()
        .map(|&index| segments[index].chars().take(24).collect())
        .collect()
}

/// Finds the raw response of an unparsable translation, however the error was wrapped.
fn invalid_output(error: &anyhow::Error) -> Option<&prompt::InvalidTranslationOutput> {
    error
        .downcast_ref::<prompt::InvalidTranslationOutput>()
        .or_else(|| match error.downcast_ref::<Error>() {
            Some(Error::Other(inner)) => inner.downcast_ref::<prompt::InvalidTranslationOutput>(),
            _ => None,
        })
}

/// Errors that retrying without reasoning cannot fix (quota, rejected request, language).
fn retryable(error: &anyhow::Error) -> bool {
    !matches!(
        error.downcast_ref::<Error>(),
        Some(
            Error::QuotaExceeded { .. }
                | Error::Api { .. }
                | Error::UnsupportedLanguage { .. }
                | Error::UnsupportedSourceLanguage { .. }
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glossary_keeps_the_first_rendering_and_caps_its_size() {
        let entry = |kind: &str, source: &str, target: &str| GlossaryEntry {
            kind: kind.to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let mut glossary = Glossary::default();
        glossary.merge(vec![
            entry("name", "田中", "Tanaka"),
            entry("bogus", "霊力", "linh lực"),
            entry("character", "田中", "nam, 17 tuổi, hay nói thân mật"),
        ]);
        glossary.merge(vec![entry("name", "田中", "Tanaca"), entry("name", "", "x")]);
        assert_eq!(glossary.entries.len(), 3);
        assert_eq!(glossary.entries[0].target, "Tanaka");
        assert_eq!(glossary.entries[1].kind, "term");

        let extra = GLOSSARY_MAX_ENTRIES + 20;
        let many: Vec<GlossaryEntry> = (0..extra)
            .map(|index| entry("name", &format!("n{index}"), "x"))
            .collect();
        glossary.merge(many);
        assert_eq!(glossary.entries.len(), GLOSSARY_MAX_ENTRIES);
        let last = format!("n{}", extra - 1);
        assert_eq!(glossary.entries.last().map(|e| e.source.as_str()), Some(last.as_str()));
    }

    #[test]
    fn a_page_only_carries_the_entries_that_matter_to_it() {
        let entry = |kind: &str, source: &str, target: &str| GlossaryEntry {
            kind: kind.to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let entries = vec![
            entry("term", "霊力", "linh lực"),
            entry("name", "田中", "Tanaka"),
            entry("name", "鈴木", "Suzuki"),
            entry("character", "鈴木", "nữ, 16 tuổi, lịch sự"),
            entry("style", "work", "học đường, thân mật"),
            entry("address", "田中 -> 鈴木", "tớ - cậu"),
            entry("address", "山田 → 佐藤", "anh - em"),
        ];
        let selected = relevant_entries(&entries, "田中: おはよう\n霊力が足りない");
        let kinds: Vec<&str> = selected.iter().map(|e| e.kind.as_str()).collect();
        // Character profiles and address pairs apply to every page, even when the names are
        // not on it.
        assert_eq!(
            kinds,
            ["style", "address", "address", "character", "name", "term"]
        );
        assert!(relevant_entries(&entries, "").iter().all(|entry| {
            matches!(entry.kind.as_str(), "style" | "character" | "address")
        }));
    }

    #[test]
    fn a_character_named_in_several_ways_is_counted_once_for_the_address_pass() {
        let entry = |kind: &str, source: &str, target: &str| GlossaryEntry {
            kind: kind.to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let entries = vec![
            entry("character", "田中", "Nữ, 27 tuổi"),
            entry("character", "田中さん", "Nữ, 27 tuổi"),
            entry("name", "田中", "Tanaka"),
            entry("character", "店主", "Nam, 56 tuổi"),
        ];
        let characters = distinct_characters(&entries);
        let names: Vec<&str> = characters.iter().map(|entry| entry.source.as_str()).collect();
        assert_eq!(names, ["田中", "店主"]);
    }

    #[test]
    fn an_address_pair_keeps_its_first_wording() {
        let entry = |kind: &str, source: &str, target: &str| GlossaryEntry {
            kind: kind.to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let mut glossary = Glossary::default();
        glossary.merge(vec![
            entry("address", "田中 -> 鈴木", "tớ - cậu"),
            entry("address", "田中 -> 鈴木", "anh - em"),
        ]);
        assert_eq!(glossary.entries, [entry("address", "田中 -> 鈴木", "tớ - cậu")]);
    }

    #[test]
    fn a_decided_address_pair_replaces_the_one_of_an_earlier_run() {
        let entry = |source: &str, target: &str| GlossaryEntry {
            kind: "address".to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let mut glossary = Glossary::default();
        glossary.merge(vec![entry("Sasaki -> Rio", "anh - em"), entry("Rio -> Sasaki", "em - anh")]);
        glossary.replace(vec![entry("sasaki -> rio", "tôi - chị"), entry("Yuu -> Rio", "tớ - cậu")]);
        assert_eq!(
            glossary.entries,
            [
                entry("Sasaki -> Rio", "tôi - chị"),
                entry("Rio -> Sasaki", "em - anh"),
                entry("Yuu -> Rio", "tớ - cậu"),
            ]
        );
    }

    #[test]
    fn glossary_lines_are_cleaned_and_deduplicated() {
        let lines = vec![
            "おはよう".to_owned(),
            "…".to_owned(),
            " おはよう ".to_owned(),
            "やあ".to_owned(),
        ];
        assert_eq!(prepare_glossary_lines(lines), ["おはよう", "やあ"]);
    }

    #[test]
    fn long_works_are_sampled_in_a_bounded_number_of_chunks() {
        let short: Vec<String> = (0..100).map(|index| format!("line {index}")).collect();
        assert_eq!(glossary_chunks(&short).len(), 3);

        let work: Vec<String> = (0..2000).map(|index| format!("line {index}")).collect();
        assert_eq!(glossary_chunks(&work).len(), 50);

        let long: Vec<String> = (0..GLOSSARY_CHUNK_LINES * GLOSSARY_MAX_CHUNKS * 2)
            .map(|index| format!("line {index}"))
            .collect();
        let chunks = glossary_chunks(&long);
        assert_eq!(chunks.len(), GLOSSARY_MAX_CHUNKS);
        assert_eq!(chunks[0][0], "line 0");
        assert!(glossary_chunks(&[]).is_empty());
    }

    #[test]
    fn a_glossary_belongs_to_one_work_and_language() {
        let entry = GlossaryEntry {
            kind: "name".to_owned(),
            source: "田中".to_owned(),
            target: "Tanaka".to_owned(),
        };
        let mut glossary = Glossary::default();
        assert!(glossary.begin("project-a", Language::Vietnamese));
        glossary.merge(vec![entry]);
        assert!(!glossary.begin("project-a", Language::Vietnamese));
        assert_eq!(glossary.entries.len(), 1);
        assert!(glossary.begin("project-b", Language::Vietnamese));
        assert!(glossary.entries.is_empty());
    }

    #[test]
    fn invalid_output_is_found_through_the_error_wrapper() {
        let source = ["a".to_owned()];
        let response = r#"{"translations":[{"id":0,"text":"x"#;
        let failure = prompt::translations("test", response, &source).unwrap_err();
        let error = anyhow::Error::from(Error::Other(failure));
        assert!(invalid_output(&error).is_some());
        assert!(retryable(&error));

        let quota = anyhow::Error::from(Error::QuotaExceeded { provider: "test" });
        assert!(invalid_output(&quota).is_none());
        assert!(!retryable(&quota));
    }

    fn local_selection(model: &str) -> ModelSelection {
        ModelSelection {
            provider: Provider::Local,
            model: Some(model.to_owned()),
            quantization: None,
            vision: true,
            reasoning: true,
        }
    }

    #[test]
    fn local_vision_requires_capability_and_generation_setting() {
        assert!(Translator::supports_vision(
            &local_selection("gemma4-e2b-it"),
            &GenerationConfig {
                vision: Some(true),
                ..GenerationConfig::default()
            }
        ));
        assert!(!Translator::supports_vision(
            &local_selection("gemma4-e2b-it"),
            &GenerationConfig {
                vision: Some(false),
                ..GenerationConfig::default()
            }
        ));
        assert!(!Translator::supports_vision(
            &local_selection("lfm2.5-1.2b-instruct"),
            &GenerationConfig {
                vision: Some(true),
                ..GenerationConfig::default()
            }
        ));
    }
}
