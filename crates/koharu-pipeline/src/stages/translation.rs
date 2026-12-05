use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
};

use anyhow::{Result, bail};
use async_trait::async_trait;
use image::{DynamicImage, Rgba, RgbaImage};
use imageproc::{drawing::draw_filled_rect_mut, rect::Rect};
use koharu_scene::{
    Authored, EntityId, Geometry, LanguageTag, Origin, RasterLayer, RasterLayerKind, SourceText,
    Translation,
};
use koharu_translator::{
    AnalysisPage, PageAnalysis, Provider, RollingStory, StoryPages, TranslationContext,
    TranslationRequest, Translator, needs_translation,
};

use crate::TranslationConfig;

use super::{StageInput, StageProcessor, finish, generation};

const PRODUCER: &str = "dev.koharu.pipeline.translation";

/// An earlier line is cut to this many characters, so that one runaway OCR line cannot use up
/// the budget meant for the whole work.
const CONTEXT_LINE_CHARS: usize = 300;
/// How much of the context budget, in thirds, goes to the lines nearest to the page. The rest
/// goes to older lines that talk about what the page talks about.
const CONTEXT_RECENT_THIRDS: usize = 2;
/// The total weight of rare character pairs an older line must share with the page to be worth
/// replaying; a few pairs that most lines have weigh too little to reach it.
const CONTEXT_MIN_SHARED_WEIGHT: f64 = 3.0;

pub(super) struct Processor {
    config: TranslationConfig,
    translator: Translator,
    /// Translations that a multi-page request produced for the pages after its first one,
    /// by text content: the source they were made from, and the translation. Each page takes
    /// its own when its turn comes.
    pending: Mutex<BTreeMap<EntityId, (String, String)>>,
    /// What the analysis model learned about each page before the translation began: the
    /// notes the translation model reads with the page and the corrections of its OCR text.
    analysis: Mutex<BTreeMap<EntityId, PageAnalysis>>,
    /// The story of the work as the translation model kept it, by the last page of the request
    /// it was kept after: the story the next request is translated with. A run begins with none.
    stories: Mutex<BTreeMap<EntityId, RollingStory>>,
}

impl Processor {
    pub(super) fn new(config: TranslationConfig, translator: Translator) -> Self {
        Self {
            config,
            translator,
            pending: Mutex::new(BTreeMap::new()),
            analysis: Mutex::new(BTreeMap::new()),
            stories: Mutex::new(BTreeMap::new()),
        }
    }

    fn stories(&self) -> std::sync::MutexGuard<'_, BTreeMap<EntityId, RollingStory>> {
        self.stories
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// The story as it stood before `input.page`: the one the model kept after the nearest
    /// earlier page of this run. With none (a run that begins in the middle of the work, or one
    /// page translated alone) it is written from the lines translated before. Never an error:
    /// the page is then translated without it.
    async fn story_before(&self, input: &StageInput) -> RollingStory {
        match self.try_story_before(input).await {
            Ok(story) => story,
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "could not read the story so far; the page is translated without it");
                RollingStory::default()
            }
        }
    }

    async fn try_story_before(&self, input: &StageInput) -> Result<RollingStory> {
        let earlier: Vec<EntityId> = input
            .scene
            .pages()
            .map(|page| page.id())
            .take_while(|page| *page != input.page)
            .collect();
        let kept = {
            let stories = self.stories();
            earlier.iter().rev().find_map(|page| stories.get(page).cloned())
        };
        if let Some(story) = kept {
            return Ok(story);
        }
        let language = LanguageTag::new(self.config.target_language.tag())?;
        let lines = select_context(
            earlier_lines(input, &language)?,
            &[],
            self.config.context_chars,
        );
        if lines.is_empty() {
            return Ok(RollingStory::default());
        }
        tracing::info!(lines = lines.len(), "writing the story so far from the earlier translations");
        let story = self
            .translator
            .update_story(
                &self.config.model,
                self.config.generation,
                self.config.target_language,
                &RollingStory::default(),
                StoryPages {
                    pictures: Vec::new(),
                    lines,
                    pages: Vec::new(),
                },
                self.config.story_chars,
            )
            .await?;
        if let Some(last) = earlier.last() {
            self.stories().insert(*last, story.clone());
        }
        Ok(story)
    }

    /// The model reads the pages it has just translated, their pictures and their lines, into
    /// the story, which the next request is translated with; it is kept under the last page of
    /// the request. A failure is only logged: the next request is translated with the story as
    /// it was.
    async fn advance_story(&self, before: &RollingStory, pages: StoryPages, last: EntityId) {
        if pages.lines.is_empty() {
            return;
        }
        let result = self
            .translator
            .update_story(
                &self.config.model,
                self.config.generation,
                self.config.target_language,
                before,
                pages,
                self.config.story_chars,
            )
            .await;
        match result {
            Ok(story) => {
                tracing::debug!(cast = story.cast.len(), "story kept after the pages");
                self.stories().insert(last, story);
            }
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "could not update the story after the pages");
            }
        }
    }

    /// True when a glossary is written for this model selection (local models only).
    pub(super) fn builds_glossary(&self) -> bool {
        self.config.model.provider == koharu_translator::Provider::Local
    }

    /// Lets the analysis model the user chose read every page (picture and OCR text) before any
    /// page is translated: it writes the glossary of the whole work and the notes for every
    /// page. With no analysis model chosen nothing is read here, and the translation model reads
    /// each page itself. Returns whether any page was read; a failure never fails the run, the
    /// pages are then translated as they were without it.
    pub(super) async fn analyze_work(
        &self,
        project: &str,
        inputs: Vec<StageInput>,
        stop: &(impl Fn() -> bool + Send + Sync),
    ) -> bool {
        // A new run: whatever an earlier run left over is stale, and the tokens are counted anew.
        self.pending().clear();
        self.analysis().clear();
        self.stories().clear();
        self.translator.reset_token_usage();
        let Some(selection) = self.config.analysis.as_ref() else {
            return false;
        };
        let mut order = Vec::new();
        let mut pages = Vec::new();
        for input in &inputs {
            let texts = match page_texts(input, input.page, |entity| input.contains_entity(entity))
            {
                Ok(texts) => texts,
                Err(error) => {
                    tracing::warn!(%error, "could not read the text of a page for the analysis");
                    continue;
                }
            };
            let translatable = texts.translatable();
            if translatable.is_empty() {
                continue;
            }
            let image = match cleaned_page(input).await {
                Ok(Some(image)) => image,
                Ok(None) => continue,
                Err(error) => {
                    tracing::warn!(%error, "could not load a page for the analysis");
                    continue;
                }
            };
            // The boxes carry the same numbers as the OCR lines listed to the model.
            let boxes: Vec<_> = translatable.iter().map(|&target| texts.boxes[target]).collect();
            let marked = Arc::new(mark_segments(&image, &boxes, 0));
            let segments = translatable
                .iter()
                .map(|&target| texts.targets[target].1.clone())
                .collect();
            match AnalysisPage::new(&marked, segments) {
                Ok(page) => {
                    order.push(input.page);
                    pages.push(page);
                }
                Err(error) => tracing::warn!(%error, "could not prepare a page for the analysis"),
            }
        }
        if pages.is_empty() {
            return false;
        }
        match self
            .translator
            .analyze_work(project, self.config.target_language, selection, &pages, stop)
            .await
        {
            Ok(results) => {
                let mut analysis = self.analysis();
                for (page, result) in order.into_iter().zip(results) {
                    if let Some(result) = result {
                        analysis.insert(page, result);
                    }
                }
                !analysis.is_empty()
            }
            Err(error) => {
                tracing::warn!(%error, "analysis failed; translating without it");
                false
            }
        }
    }

    /// Lets the glossary model read the OCR text of the whole work before any page is
    /// translated.
    pub(super) async fn build_glossary(
        &self,
        project: &str,
        lines: Vec<String>,
        stop: impl Fn() -> bool + Send + Sync,
    ) -> Result<()> {
        // A new run: whatever an earlier run left over is stale.
        self.pending().clear();
        self.stories().clear();
        self.translator
            .build_glossary(
                &self.config.model,
                self.config.generation,
                self.config.target_language,
                project,
                lines,
                stop,
            )
            .await
    }
}

#[async_trait]
impl StageProcessor for Processor {
    fn model(&self) -> &'static str {
        Translator::model(&self.config.model)
    }

    fn unload(&self) -> bool {
        self.translator.unload()
    }

    async fn load(&self) -> Result<()> {
        // The pages the vision model read are translated again by the final model (see
        // `polish`): the model of the user translates only what that cannot, and is loaded when
        // such a page comes.
        if self.translator.polish_enabled() && !self.analysis().is_empty() {
            return Ok(());
        }
        self.translator.load_model(&self.config.model).await
    }

    async fn process(&self, input: StageInput) -> Result<koharu_scene::Patch> {
        let current = page_texts(&input, input.page, |entity| input.contains_entity(entity))?;

        // A page that came after the first of a multi-page request was translated with it.
        let mut translations = BTreeMap::new();
        let mut missing = false;
        {
            let mut pending = self.pending();
            for (content, source) in &current.targets {
                if !needs_translation(source) {
                    continue;
                }
                match pending.remove(content) {
                    Some((from, text)) if from == *source => {
                        translations.insert(*content, text);
                    }
                    _ => missing = true,
                }
            }
        }
        let mut provider: &'static str = self.config.model.provider.into();
        if missing {
            (provider, translations) = self.translate_pages(&input, &current).await?;
        }

        let language = LanguageTag::new(self.config.target_language.tag())?;
        let generated = generation(PRODUCER, provider)?;
        let mut edit = input.scene.edit_as(generated.clone());
        for (entity, _) in &current.targets {
            edit.observe::<SourceText>(*entity)?;
            edit.observe::<Translation>(*entity)?;
        }
        for (entity, source) in current.targets {
            if input
                .scene
                .component::<Translation>(entity)?
                .is_some_and(|value| matches!(value.text.origin, Origin::User))
            {
                continue;
            }
            let text = match translations.remove(&entity) {
                Some(text) => clean_translation(&source, &text),
                None => silent_text(&source)
                    .unwrap_or_else(|| clean_translation(&source, &source)),
            };
            edit.set(
                entity,
                &Translation {
                    text: Authored::generated(text, generated.clone()),
                    language: Some(language.clone()),
                },
            )?;
        }
        finish(edit)
    }
}

impl Processor {
    /// Translates the current page, together with the next ones when `batch_pages` asks for
    /// them and the model sees the pages: the pages go to the model as one scene, each with its
    /// image. The
    /// translations of the later pages are kept in `pending`; those of the current page are
    /// returned.
    async fn translate_pages(
        &self,
        input: &StageInput,
        current: &PageTexts,
    ) -> Result<(&'static str, BTreeMap<EntityId, String>)> {
        let local = self.config.model.provider == Provider::Local;
        let mut pages = vec![current.clone()];
        let mut page_ids = vec![input.page];
        let mut images: Vec<Arc<DynamicImage>> = Vec::new();
        // A page the vision models read is translated from text alone: their notes say who
        // speaks to whom and with which words, and their corrections replace the OCR errors.
        let read: Vec<String> = current
            .translatable()
            .iter()
            .map(|&target| current.targets[target].1.clone())
            .collect();
        // The earlier pages of the work as the scene holds them, corrections of the user
        // included: both ways of translating the page read them, so that names, terms and the
        // way people speak stay the same from page to page.
        let language = LanguageTag::new(self.config.target_language.tag())?;
        let context = select_context(
            earlier_lines(input, &language)?,
            &read,
            self.config.context_chars,
        );
        let analysis = self.analysis().get(&input.page).cloned();
        let notes = analysis
            .as_ref()
            .map(|analysis| analysis.instructions(&read))
            .filter(|notes| !notes.is_empty());
        // The vision model translated the page as it read it, and its notes, its draft and the
        // story of the work go, with the whole page, to the model that translates it again.
        if notes.is_some()
            && let Some(analysis) = analysis.as_ref()
            && self.translator.polish_enabled()
        {
            let translatable = current.translatable();
            let boxes: Vec<_> = translatable.iter().map(|&target| current.boxes[target]).collect();
            let picture = input
                .images
                .get(&input.scene, input.page, "source")
                .await?
                .map(|image| Arc::new(mark_segments(&image, &boxes, 0)));
            match self
                .translator
                .polish_page(
                    self.config.target_language,
                    analysis,
                    &read,
                    picture,
                    self.config.instructions.as_deref(),
                    context.clone(),
                )
                .await
            {
                Ok(Some(done)) if done.translations.len() == translatable.len() => {
                    let used = self.translator.token_usage();
                    tracing::info!(by = %done.by, lines = translatable.len(), tokens = %used, "page translated");
                    let own = translatable
                        .iter()
                        .zip(done.translations)
                        .map(|(&target, text)| (current.targets[target].0, text))
                        .collect();
                    return Ok((Provider::OpenAiCompatible.into(), own));
                }
                Ok(_) => tracing::warn!("no final translation for this page; it is translated the old way"),
                Err(error) => {
                    tracing::warn!(error = %format!("{error:#}"), "final translation failed; the page is translated the old way");
                }
            }
        }
        if notes.is_none()
            && Translator::supports_vision(&self.config.model, &self.config.generation)
            && let Some(image) = input.images.get(&input.scene, input.page, "source").await?
        {
            images.push(image);
        }
        let with_images = !images.is_empty();
        if with_images
            && input.entities.is_none()
            && input.region.is_none()
            && let Some(order) = input.pages.as_deref()
            && let Some(position) = order.iter().position(|page| *page == input.page)
        {
            let mut total = current.translatable().len();
            for &page in &order[position + 1..] {
                if pages.len() >= self.config.batch_pages || total >= self.config.max_segments {
                    break;
                }
                let texts = page_texts(input, page, |entity| {
                    crate::scope::contains_entity(&input.scene, page, None, None, entity)
                })?;
                let count = texts.translatable().len();
                if count == 0 {
                    continue;
                }
                if total + count > self.config.max_segments {
                    break;
                }
                let Some(image) = input.images.get(&input.scene, page, "source").await? else {
                    break;
                };
                total += count;
                images.push(image);
                pages.push(texts);
                page_ids.push(page);
            }
        }

        // Segments are numbered across the pages, and the outlines drawn on the images carry
        // the same numbers as the ids in the request.
        let mut segments = Vec::new();
        let mut segment_pages = Vec::new();
        let mut marked = Vec::new();
        for (index, texts) in pages.iter().enumerate() {
            let translatable = texts.translatable();
            if with_images {
                let boxes: Vec<_> = translatable.iter().map(|&target| texts.boxes[target]).collect();
                marked.push(Arc::new(mark_segments(&images[index], &boxes, segments.len())));
            }
            for &target in &translatable {
                segments.push(texts.targets[target].1.clone());
                segment_pages.push(index);
            }
        }
        if let Some(analysis) = analysis.as_ref().filter(|_| notes.is_some()) {
            let corrected = analysis.texts(&read);
            if corrected.len() == segments.len() {
                segments = corrected;
            }
        }
        let expected = segments.len();
        tracing::info!(
            pages = pages.len(),
            segments = expected,
            images = marked.len(),
            analysed = notes.is_some(),
            context = context.len(),
            "translating pages together"
        );
        let mut request = TranslationRequest::new(segments, self.config.target_language);
        request.context = context;
        if let Some(notes) = notes.as_deref() {
            tracing::debug!(%notes, "notes the translation model reads with the page");
        }
        // The notes say which words every line uses for "I" and "you": the translation is held
        // to them, and a local model writes who speaks to whom so that it can be.
        if let Some(analysis) = analysis.as_ref().filter(|_| notes.is_some()) {
            // The rough translation of the vision model fixed the words of address; the model
            // that writes the final translation improves on it and keeps those words.
            request = request
                .with_pairs(analysis.expected_pairs(&read))
                .with_drafts(analysis.drafts(&read));
            if local {
                request = request.with_speakers();
            }
        }
        // The story the model kept of the work before these pages: it reads it with them, and
        // returns it updated with them (below).
        let story = if self.config.story_chars > 0 {
            self.story_before(input).await
        } else {
            RollingStory::default()
        };
        let rendered = story.render(self.config.story_chars);
        let instructions = [
            self.config.instructions.as_deref(),
            notes.as_deref(),
            Some(rendered.as_str()).filter(|rendered| !rendered.is_empty()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("\n\n");
        if !instructions.is_empty() {
            request = request.with_instructions(instructions);
        }
        let pictures = marked.clone();
        if with_images {
            request = if local || marked.len() > 1 {
                request.with_pages(marked, segment_pages)
            } else if let Some(image) = marked.into_iter().next() {
                request.with_image(image)
            } else {
                request
            };
        }
        let (provider, translated) = self
            .translator
            .translate(&self.config.model, self.config.generation, request)
            .await?;
        if translated.len() != expected {
            bail!(
                "translator returned {} translations for {expected} segments",
                translated.len()
            );
        }
        // Everything the models of the providers used in this run so far, the analysis included.
        let used = self.translator.token_usage();
        if used.total().requests > 0 {
            tracing::info!(tokens = %used, "tokens used by the providers in this run");
        }

        let mut translated = translated.into_iter();
        let mut own = BTreeMap::new();
        let mut pending = self.pending();
        // What the pages say and how they ended up translated, for the story; a line the user
        // translated counts as the user wrote it.
        let mut told = Vec::new();
        let mut told_pages = Vec::new();
        for (index, texts) in pages.iter().enumerate() {
            for target in texts.translatable() {
                let Some(text) = translated.next() else {
                    break;
                };
                let (content, source) = &texts.targets[target];
                if self.config.story_chars > 0 {
                    let by_user = input
                        .scene
                        .component::<Translation>(*content)?
                        .filter(|value| matches!(value.text.origin, Origin::User))
                        .map(|value| value.text.value.clone());
                    told.push(TranslationContext {
                        source: source.clone(),
                        translation: by_user.unwrap_or_else(|| clean_translation(source, &text)),
                    });
                    told_pages.push(index);
                }
                if index == 0 {
                    own.insert(*content, text);
                } else {
                    pending.insert(*content, (source.clone(), text));
                }
            }
        }
        drop(pending);
        // One update for the whole request: the next request reads what all its pages told. A
        // single line or region translated again does not tell the story of its page.
        if self.config.story_chars > 0
            && input.entities.is_none()
            && input.region.is_none()
            && let Some(&last) = page_ids.last()
        {
            let pages = StoryPages {
                pictures,
                lines: told,
                pages: told_pages,
            };
            self.advance_story(&story, pages, last).await;
        }
        Ok((provider, own))
    }
}

/// The lines of the pages before `input.page`, in reading order, that already have a
/// translation in `language`, as the scene holds them: a line the user corrected is replayed as
/// corrected, and a page that was never translated adds nothing. The page order is that of the
/// whole project, not of the run, so a page translated alone still reads the pages before it.
fn earlier_lines(input: &StageInput, language: &LanguageTag) -> Result<Vec<TranslationContext>> {
    let mut lines = Vec::new();
    for page in input.scene.pages().map(|page| page.id()) {
        if page == input.page {
            break;
        }
        for (content, source) in page_texts(input, page, |_| Ok(true))?.targets {
            if !needs_translation(&source) {
                continue;
            }
            let Some(translation) = input.scene.component::<Translation>(content)? else {
                continue;
            };
            let text = translation.text.value.trim();
            if text.is_empty()
                || text == source.trim()
                || translation
                    .language
                    .as_ref()
                    .is_some_and(|tag| tag != language)
            {
                continue;
            }
            lines.push(TranslationContext {
                source: source.trim().chars().take(CONTEXT_LINE_CHARS).collect(),
                translation: text.chars().take(CONTEXT_LINE_CHARS).collect(),
            });
        }
    }
    Ok(lines)
}

/// What the model reads of the earlier lines, within `budget` characters (source and
/// translation together). All of them when they fit. Otherwise the newest lines take two thirds
/// of the budget, since the page continues them, and the rest goes to the older lines that share
/// the most rare character pairs with the page (a name, a term), weighed by how few lines hold
/// the pair. Pairs of characters stand in for words because the sources are mostly written
/// without spaces. The lines keep their reading order.
fn select_context(
    history: Vec<TranslationContext>,
    page: &[String],
    budget: usize,
) -> Vec<TranslationContext> {
    let cost = |line: &TranslationContext| {
        line.source.chars().count() + line.translation.chars().count()
    };
    if budget == 0 {
        return Vec::new();
    }
    if history.iter().map(cost).sum::<usize>() <= budget {
        return history;
    }

    let recent_budget = budget * CONTEXT_RECENT_THIRDS / 3;
    let mut used = 0;
    let mut first_recent = history.len();
    while first_recent > 0 {
        let next = cost(&history[first_recent - 1]);
        if used + next > recent_budget {
            break;
        }
        used += next;
        first_recent -= 1;
    }

    let wanted: HashSet<(char, char)> = page.iter().flat_map(|text| character_pairs(text)).collect();
    let line_pairs: Vec<HashSet<(char, char)>> = history
        .iter()
        .map(|line| character_pairs(&line.source))
        .collect();
    let mut lines_with: HashMap<(char, char), usize> = HashMap::new();
    for pairs in &line_pairs {
        for pair in pairs {
            *lines_with.entry(*pair).or_default() += 1;
        }
    }
    let total = history.len() as f64;
    let mut ranked: Vec<(f64, usize)> = (0..first_recent)
        .filter_map(|index| {
            let weight: f64 = line_pairs[index]
                .iter()
                .filter(|pair| wanted.contains(*pair))
                .map(|pair| (1.0 + total / lines_with[pair] as f64).ln())
                .sum();
            (weight >= CONTEXT_MIN_SHARED_WEIGHT).then_some((weight, index))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));

    let mut keep: BTreeSet<usize> = (first_recent..history.len()).collect();
    for (_, index) in ranked {
        let next = cost(&history[index]);
        if used + next <= budget {
            used += next;
            keep.insert(index);
        }
    }
    history
        .into_iter()
        .enumerate()
        .filter(|(index, _)| keep.contains(index))
        .map(|(_, line)| line)
        .collect()
}

/// The pairs of neighbouring letters, digits or ideographs of a text; punctuation and spaces
/// break a pair.
fn character_pairs(text: &str) -> HashSet<(char, char)> {
    let mut pairs = HashSet::new();
    let mut previous = None;
    for character in text.chars() {
        if character.is_alphanumeric() {
            if let Some(before) = previous {
                pairs.insert((before, character));
            }
            previous = Some(character);
        } else {
            previous = None;
        }
    }
    pairs
}

/// The text layers of a page: their content, source text, and where each lies on the page.
#[derive(Clone)]
struct PageTexts {
    targets: Vec<(EntityId, String)>,
    boxes: Vec<Option<[f64; 4]>>,
}

impl PageTexts {
    /// Indices of the targets that have something to translate; the others (sound effects of
    /// dots, placeholders) are not sent to the model.
    fn translatable(&self) -> Vec<usize> {
        (0..self.targets.len())
            .filter(|&index| needs_translation(&self.targets[index].1))
            .collect()
    }
}

fn page_texts(
    input: &StageInput,
    page: EntityId,
    included: impl Fn(EntityId) -> Result<bool>,
) -> Result<PageTexts> {
    let mut texts = PageTexts {
        targets: Vec::new(),
        boxes: Vec::new(),
    };
    if let Some(group) = input.scene.page(page)?.text_group()? {
        for layer in group.text_layers()? {
            if !included(layer.id())? {
                continue;
            }
            let content = layer.content()?;
            let Some(source) = content.source()? else {
                continue;
            };
            if !source.text.value.trim().is_empty() {
                texts.targets.push((content.id(), source.text.value));
                texts.boxes.push(layer.frame()?.as_ref().and_then(bounds));
            }
        }
    }
    Ok(texts)
}

/// Characters that stand for a silence or a trailing off when a bubble holds nothing else:
/// dots of every kind and the placeholder glyphs OCR emits for them.
const SILENCE_CHARACTERS: [char; 17] = [
    '\u{2026}', '\u{22ef}', '\u{2025}', '.', '\u{30fb}', '\u{ff65}', '\u{b7}', '\u{3002}',
    '\u{ff0e}', '\u{3001}', '\u{ff64}', '\u{2610}', '\u{25a1}', '\u{25a2}', '\u{25a3}',
    '\u{25af}', '\u{fffd}',
];

/// A bubble that holds only dots or placeholders becomes a plain ellipsis, which every font
/// can draw, instead of being kept as the odd glyphs the OCR produced.
fn silent_text(source: &str) -> Option<String> {
    if needs_translation(source) {
        return None;
    }
    let marks: Vec<char> = source
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let single_ellipsis = matches!(marks.as_slice(), ['\u{2026}' | '\u{22ef}' | '\u{2025}']);
    let all_silence = marks
        .iter()
        .all(|character| SILENCE_CHARACTERS.contains(character));
    (all_silence && (marks.len() >= 2 || single_ellipsis)).then(|| "\u{2026}".to_owned())
}

/// The page as the analysis reads it: the source page with its cleanup layer (the inpainting)
/// laid over it, so the balloons are empty and the boxes drawn on it mark where the lettering
/// stood. The source page itself when the page was not cleaned.
async fn cleaned_page(input: &StageInput) -> Result<Option<Arc<DynamicImage>>> {
    let Some(source) = input.images.get(&input.scene, input.page, "source").await? else {
        return Ok(None);
    };
    let mut cleanup_entity = None;
    for entity in input.scene.children(input.page)? {
        let cleanup = input
            .scene
            .component::<RasterLayer>(entity)?
            .is_some_and(|layer| layer.kind == RasterLayerKind::Cleanup);
        if cleanup {
            cleanup_entity = Some(entity);
            break;
        }
    }
    let Some(entity) = cleanup_entity else {
        return Ok(Some(source));
    };
    let Some(cleanup) = input.images.get(&input.scene, entity, "source").await? else {
        return Ok(Some(source));
    };
    if (cleanup.width(), cleanup.height()) != (source.width(), source.height()) {
        return Ok(Some(source));
    }
    let mut page = source.to_rgba8();
    image::imageops::overlay(&mut page, &cleanup.to_rgba8(), 0, 0);
    Ok(Some(Arc::new(DynamicImage::ImageRgba8(page))))
}

/// The left, top, right and bottom of a geometry, in page pixels.
fn bounds(geometry: &Geometry) -> Option<[f64; 4]> {
    let first = geometry.points.first()?;
    let mut bounds = [first.x, first.y, first.x, first.y];
    for point in &geometry.points {
        bounds[0] = bounds[0].min(point.x);
        bounds[1] = bounds[1].min(point.y);
        bounds[2] = bounds[2].max(point.x);
        bounds[3] = bounds[3].max(point.y);
    }
    Some(bounds)
}

/// 5x7 dot patterns of the digits, used to tag the boxes without needing a font.
const DIGITS: [[&str; 7]; 10] = [
    ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
];

/// A copy of the page with a red outline around every segment's box and a tag with the
/// segment id (`first_id` plus its position) above it, so a vision model can tell which bubble each line belongs to. The
/// outline is drawn outside the box, so the text itself stays readable.
fn mark_segments(
    image: &DynamicImage,
    boxes: &[Option<[f64; 4]>],
    first_id: usize,
) -> DynamicImage {
    let mut canvas: RgbaImage = image.to_rgba8();
    let (width, height) = canvas.dimensions();
    let thickness = (height / 500).clamp(2, 6) as i32;
    let dot = (height / 220).clamp(3, 10) as i32;
    let red = Rgba([220, 20, 20, 255]);
    let white = Rgba([255, 255, 255, 255]);
    let clamp_x = |value: f64| value.clamp(0.0, f64::from(width.saturating_sub(1))) as i32;
    let clamp_y = |value: f64| value.clamp(0.0, f64::from(height.saturating_sub(1))) as i32;
    for (offset, bounds) in boxes.iter().enumerate() {
        let id = first_id + offset;
        let Some([left, top, right, bottom]) = *bounds else {
            continue;
        };
        let (left, top) = (clamp_x(left), clamp_y(top));
        let (right, bottom) = (clamp_x(right).max(left + 1), clamp_y(bottom).max(top + 1));
        // Four bars around the box.
        let (box_width, box_height) = ((right - left) as u32, (bottom - top) as u32);
        let outer_width = box_width + 2 * thickness as u32;
        for (x, y, w, h) in [
            (left - thickness, top - thickness, outer_width, thickness as u32),
            (left - thickness, bottom, outer_width, thickness as u32),
            (left - thickness, top, thickness as u32, box_height),
            (right, top, thickness as u32, box_height),
        ] {
            draw_filled_rect_mut(&mut canvas, Rect::at(x, y).of_size(w, h), red);
        }
        // The tag sits above the box, or inside its top edge when there is no room above.
        let digits: Vec<usize> = id
            .to_string()
            .bytes()
            .map(|byte| usize::from(byte - b'0'))
            .collect();
        let padding = dot;
        let tag_height = 7 * dot + 2 * padding;
        let tag_width = digits.len() as i32 * 6 * dot - dot + 2 * padding;
        let tag_x = left - thickness;
        let tag_y = if top - thickness - tag_height >= 0 {
            top - thickness - tag_height
        } else {
            top
        };
        draw_filled_rect_mut(
            &mut canvas,
            Rect::at(tag_x, tag_y).of_size(tag_width as u32, tag_height as u32),
            red,
        );
        for (index, digit) in digits.into_iter().enumerate() {
            let origin_x = tag_x + padding + index as i32 * 6 * dot;
            for (row, pattern) in DIGITS[digit].iter().enumerate() {
                for (column, cell) in pattern.bytes().enumerate() {
                    if cell == b'1' {
                        draw_filled_rect_mut(
                            &mut canvas,
                            Rect::at(
                                origin_x + column as i32 * dot,
                                tag_y + padding + row as i32 * dot,
                            )
                            .of_size(dot as u32, dot as u32),
                            white,
                        );
                    }
                }
            }
        }
    }
    DynamicImage::ImageRgba8(canvas)
}

const PARENTHESES: [char; 4] = ['(', ')', '\u{ff08}', '\u{ff09}'];

/// Drops `(...)` notes such as "(SFX name/action)" that models append. Only applies when the
/// source has no parentheses of its own, so genuine parenthesized dialogue is kept. Unbalanced
/// parentheses leave the text untouched.
fn strip_parenthetical(source: &str, text: &str) -> String {
    if source.contains(PARENTHESES) {
        return text.to_owned();
    }
    let mut result = String::with_capacity(text.len());
    let mut depth = 0usize;
    for character in text.chars() {
        match character {
            '(' | '\u{ff08}' => depth += 1,
            ')' | '\u{ff09}' if depth > 0 => depth -= 1,
            ')' | '\u{ff09}' => return text.to_owned(),
            _ if depth == 0 => result.push(character),
            _ => {}
        }
    }
    if depth == 0 { result } else { text.to_owned() }
}

/// Vertical-bar look-alikes that models emit as line separators.
const SEPARATOR_CHARACTERS: [char; 5] = ['|', '\u{ff5c}', '\u{2502}', '\u{00a6}', '\u{2016}'];

/// Removes artifacts local models leave in translations: separator bars used in place of
/// line breaks, control and zero-width characters, and replacement glyphs. Line breaks are
/// kept. A separator that already appears in the source text is left alone.
fn clean_translation(source: &str, text: &str) -> String {
    let stripped = strip_parenthetical(source, text);
    let text = if stripped.trim().is_empty() {
        text
    } else {
        stripped.as_str()
    };
    let strip_separators = !source.contains(SEPARATOR_CHARACTERS);
    let cleaned = text
        .chars()
        .filter_map(|character| match character {
            '\n' => Some('\n'),
            '\r' => None,
            character if strip_separators && SEPARATOR_CHARACTERS.contains(&character) => {
                Some(' ')
            }
            '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{fffd}' => None,
            character if character.is_control() => Some(' '),
            character => Some(character),
        })
        .collect::<String>();
    let lines = cleaned
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    if lines.is_empty() {
        text.to_owned()
    } else {
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GenericImageView, Rgba, RgbaImage};

    use koharu_translator::TranslationContext;

    use super::{bounds, clean_translation, mark_segments, select_context, silent_text};

    fn line(source: &str, translation: &str) -> TranslationContext {
        TranslationContext {
            source: source.to_owned(),
            translation: translation.to_owned(),
        }
    }

    fn numbered(count: usize) -> Vec<TranslationContext> {
        (0..count)
            .map(|index| line(&format!("line{index:03}"), &format!("dong{index:03}")))
            .collect()
    }

    fn cost(lines: &[TranslationContext]) -> usize {
        lines
            .iter()
            .map(|line| line.source.chars().count() + line.translation.chars().count())
            .sum()
    }

    #[test]
    fn every_earlier_line_goes_when_it_fits() {
        let history = numbered(5);
        assert_eq!(select_context(history.clone(), &[], 1000), history);
    }

    #[test]
    fn a_zero_budget_sends_no_context() {
        assert!(select_context(numbered(5), &[], 0).is_empty());
    }

    #[test]
    fn the_newest_lines_stay_when_the_work_is_too_long() {
        // A line costs 14; two thirds of 90 is 60, which holds four lines.
        let kept = select_context(numbered(40), &[], 90);
        assert_eq!(kept.len(), 4);
        assert_eq!(kept[0].source, "line036");
        assert_eq!(kept[3].source, "line039");
    }

    #[test]
    fn an_old_line_that_shares_a_name_with_the_page_is_kept_in_order() {
        let mut history = numbered(40);
        history[3] = line("ミナト先輩は来ない", "Anh Minato không đến");
        let kept = select_context(history, &["ミナト先輩、どこ？".to_owned()], 150);
        assert_eq!(kept[0].source, "ミナト先輩は来ない");
        assert_eq!(kept.last().unwrap().source, "line039");
        assert!(cost(&kept) <= 150);
    }

    #[test]
    fn words_that_every_line_has_do_not_pull_old_lines_in() {
        let history: Vec<_> = (0..40)
            .map(|index| line(&format!("そうです{index:03}"), &format!("Vâng{index:03}")))
            .collect();
        let kept = select_context(history, &["そうです".to_owned()], 120);
        assert!(kept.len() <= 6);
        assert!(kept[0].source.as_str() >= "そうです030");
    }

    #[test]
    fn a_line_longer_than_the_budget_is_skipped() {
        let history = vec![line(&"あ".repeat(500), &"a".repeat(500)), line("x", "y")];
        assert_eq!(select_context(history, &[], 100), vec![line("x", "y")]);
    }

    #[test]
    fn segments_are_outlined_and_tagged_on_a_copy_of_the_page() {
        let white = Rgba([255, 255, 255, 255]);
        let page = DynamicImage::ImageRgba8(RgbaImage::from_pixel(400, 400, white));
        let marked = mark_segments(
            &page,
            &[Some([100.0, 100.0, 200.0, 200.0]), None, Some([150.0, 0.0, 250.0, 60.0])],
            0,
        );
        assert_eq!(marked.dimensions(), (400, 400));
        // The outline sits just outside the box and the box itself is untouched.
        assert_ne!(marked.get_pixel(100, 99), white);
        assert_ne!(marked.get_pixel(99, 150), white);
        assert_eq!(marked.get_pixel(150, 150), white);
        // The original page is not modified.
        assert_eq!(page.get_pixel(100, 99), white);
        // A box at the top edge is still tagged, and unknown boxes are skipped.
        assert_ne!(marked.get_pixel(150, 1), white);
        assert_eq!(marked.get_pixel(350, 350), white);
    }

    #[test]
    fn a_box_outside_the_page_does_not_panic() {
        let page = DynamicImage::ImageRgba8(RgbaImage::new(50, 50));
        let marked = mark_segments(
            &page,
            &[Some([-30.0, -30.0, 500.0, 500.0]), Some([10.0, 10.0, 10.0, 10.0])],
            0,
        );
        assert_eq!(marked.dimensions(), (50, 50));
    }

    #[test]
    fn tags_continue_the_numbering_of_the_pages_before() {
        let white = Rgba([255, 255, 255, 255]);
        let page = DynamicImage::ImageRgba8(RgbaImage::from_pixel(400, 400, white));
        let boxes = [Some([100.0, 100.0, 200.0, 200.0])];
        let first = mark_segments(&page, &boxes, 0);
        let later = mark_segments(&page, &boxes, 12);
        // The outline is the same, the tag differs: 12 has two digits and is wider than 0.
        assert_ne!(first, later);
        assert_ne!(later.get_pixel(100, 99), white);
    }

    #[test]
    fn dots_and_placeholders_become_an_ellipsis() {
        let ellipsis = Some("\u{2026}".to_owned());
        assert_eq!(silent_text("\u{2026}"), ellipsis);
        assert_eq!(silent_text("\u{2026}\u{2026}"), ellipsis);
        assert_eq!(silent_text("\u{30fb}\u{30fb}\u{30fb}\u{30fb}\u{30fb}\u{30fb}"), ellipsis);
        assert_eq!(silent_text("\u{25af}\u{25af}\u{25af}"), ellipsis);
        assert_eq!(silent_text("...."), ellipsis);
        // A single dot, real text and other punctuation stay as they are.
        assert_eq!(silent_text("."), None);
        assert_eq!(silent_text("\u{3002}"), None);
        assert_eq!(silent_text("Xin chào"), None);
        assert_eq!(silent_text("?!"), None);
    }

    #[test]
    fn bounds_cover_every_point() {
        let geometry = koharu_scene::Geometry::rectangle(10.0, 20.0, 30.0, 40.0);
        assert_eq!(bounds(&geometry), Some([10.0, 20.0, 40.0, 60.0]));
    }

    #[test]
    fn separator_bars_become_spaces_and_line_breaks_survive() {
        assert_eq!(
            clean_translation("a\nb", "Tối từng\n| cô ấy | lạ"),
            "Tối từng\ncô ấy lạ"
        );
    }

    #[test]
    fn parenthetical_notes_are_removed_unless_the_source_has_parentheses() {
        assert_eq!(clean_translation("ポイ", "Vứt\n(tên SFX/hành động-thả)"), "Vứt");
        assert_eq!(clean_translation("（笑）", "(cười)"), "(cười)");
        assert_eq!(clean_translation("ポイ", "(ghi chú)"), "(ghi chú)");
        assert_eq!(clean_translation("ポイ", "Vứt (chưa đóng"), "Vứt (chưa đóng");
    }

    #[test]
    fn separators_in_the_source_are_preserved() {
        assert_eq!(clean_translation("a | b", "x | y"), "x | y");
    }

    #[test]
    fn empty_result_falls_back_to_the_original_text() {
        assert_eq!(clean_translation("a", "|"), "|");
    }
}
