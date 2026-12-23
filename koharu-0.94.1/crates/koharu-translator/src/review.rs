//! The review of the words of address, by a model the user chose.
//!
//! Once the translation model has translated a request, another model reads the lines again
//! with their sources, the notes of the work and (when it reads pictures) the pages, and
//! corrects only the words of address: what the speakers call themselves and each other, and
//! who a third-person pronoun stands for. It answers with the lines to change, nothing else.

use std::sync::Arc;

use anyhow::{Context, anyhow};
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use specta::Type;

use crate::{
    GenerationConfig, Language, ModelSelection, Translator,
    analysis::json_object,
    backend::{TranslationRequest, encode_image_lossless, shrink_to},
    address_guide, loop_guard, remote, script_guard,
};

/// The longest side of a page picture sent for the review, in pixels.
const PICTURE_SIDE: u32 = 1280;

/// The model the user chose to review the words of address, as the translation settings hold it.
/// Any model of the picker can review: local, or hosted by any provider.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Type)]
pub struct ReviewSelection {
    pub model: ModelSelection,
    /// Whether the model is sent the pictures of the pages (when the request has them). Off: it
    /// reads the lines and the notes only.
    pub vision: bool,
    /// Whether the model thinks before it answers. Slower.
    pub reasoning: bool,
}

impl Translator {
    /// Corrects the words of address of `translated` with the review model of the request. A
    /// failure keeps the translations as they are: the review is a help, never a requirement.
    pub(crate) async fn reviewed_address(
        &self,
        request: &TranslationRequest,
        pictures: &[Arc<DynamicImage>],
        mut translated: Vec<String>,
    ) -> Vec<String> {
        let Some(review) = request.review.as_ref() else {
            return translated;
        };
        let reviewed: Vec<usize> = (0..translated.len().min(request.segments.len()))
            .filter(|&index| loop_guard::needs_translation(&request.segments[index]))
            .collect();
        if reviewed.is_empty() {
            return translated;
        }
        let answer = self
            .ask_for_address_fixes(review, request, pictures, &reviewed, &translated)
            .await;
        match answer {
            Ok(fixes) => {
                let mut changed = 0;
                for (id, text) in fixes {
                    if !reviewed.contains(&id) {
                        continue;
                    }
                    let text = script_guard::latinize_honorifics(text.trim());
                    let old = &translated[id];
                    // A fix touches the words of address only: a line that changed its script,
                    // glued words, looped or grew far beyond the old one is not a fix.
                    if text.is_empty()
                        || text == *old
                        || script_guard::leaks_foreign_script(&request.segments[id], &text, request.target_language)
                        || script_guard::has_glued_words(&text)
                        || loop_guard::is_looping(&request.segments[id], &text)
                        || text.chars().count() > old.chars().count() * 2 + 20
                    {
                        continue;
                    }
                    translated[id] = text;
                    changed += 1;
                }
                tracing::info!(
                    lines = reviewed.len(),
                    changed,
                    "words of address reviewed"
                );
            }
            Err(error) => {
                tracing::warn!(%error, "the review of the words of address failed; keeping the translations");
            }
        }
        translated
    }

    async fn ask_for_address_fixes(
        &self,
        review: &ReviewSelection,
        request: &TranslationRequest,
        pictures: &[Arc<DynamicImage>],
        reviewed: &[usize],
        translated: &[String],
    ) -> crate::Result<Vec<(usize, String)>> {
        let providers = self
            .providers
            .read()
            .map_err(|_| anyhow!("provider configuration lock is poisoned"))?
            .clone();
        let generation = GenerationConfig {
            temperature: Some(0.2),
            top_p: Some(0.95),
            max_tokens: Some(
                (4096 + 120 * reviewed.len() as u32 + if review.reasoning { 8192 } else { 0 })
                    .min(32768),
            ),
            reasoning: Some(review.reasoning),
            vision: Some(review.vision),
            ..GenerationConfig::default()
        }
        .for_model(&review.model);
        let images = if generation.vision == Some(true) {
            let mut encoded = Vec::with_capacity(pictures.len());
            for picture in pictures {
                let small = shrink_to(picture, PICTURE_SIDE)?;
                encoded.push(encode_image_lossless(&small)?);
            }
            encoded
        } else {
            Vec::new()
        };
        let lines: Vec<Value> = reviewed
            .iter()
            .map(|&id| {
                let mut line = json!({
                    "id": id,
                    "source": request.segments[id],
                    "translation": translated[id],
                });
                if let Some(page) = request.segment_pages.get(id) {
                    line["page"] = json!(page + 1);
                }
                if let Some(pair) = request.pairs.get(id).and_then(Option::as_ref) {
                    line["notes"] = json!({
                        "speaker": pair.speaker,
                        "listener": pair.listener,
                        "calls_self": pair.mine,
                        "calls_listener": pair.yours,
                    });
                }
                line
            })
            .collect();
        let mut input = json!({ "lines": lines });
        if let Some(instructions) = request.instructions.as_deref().filter(|text| !text.trim().is_empty()) {
            input["notes_and_glossary"] = json!(instructions);
        }
        if let Some(story) = request.story.as_deref() {
            input["story_so_far"] = json!(story);
        }
        if !request.context.is_empty() {
            input["earlier_lines"] = json!(request.context);
        }
        let mut chat = remote::Chat {
            system: system_prompt(request.target_language, !images.is_empty()),
            user: serde_json::to_string(&input).context("failed to serialize the review input")?,
            images,
            schema_name: "address_review",
            schema: json!({
                "type": "object",
                "properties": {
                    "fixes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "integer" },
                                "text": { "type": "string" }
                            },
                            "required": ["id", "text"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["fixes"],
                "additionalProperties": false
            }),
        };
        if let Some(cues) = address_guide::source_cues(
            request.target_language,
            request.source_language,
            &request.segments,
        ) {
            chat.system.push_str("\n\nSource cues, ");
            chat.system.push_str(cues);
        }
        let answer = self
            .chat_json(&providers, &review.model, &generation, chat)
            .await?;
        let object = json_object(&answer).context("the review is not a JSON object")?;
        let value: Value = serde_json::from_str(object).context("invalid review JSON")?;
        let fixes = value
            .get("fixes")
            .and_then(Value::as_array)
            .context("the review has no `fixes`")?;
        Ok(fixes
            .iter()
            .filter_map(|fix| {
                let id = usize::try_from(fix.get("id")?.as_u64()?).ok()?;
                let text = fix.get("text")?.as_str()?.to_owned();
                Some((id, text))
            })
            .collect())
    }
}

fn system_prompt(language: Language, with_pictures: bool) -> String {
    let guide = address_guide::guide(language)
        .map(|guide| format!("\n\n{language} address: {guide}"))
        .unwrap_or_default();
    let pictures = if with_pictures {
        " The pictures of the pages are attached in page order; the red outlines carry the ids of the \
lines. Use them to see who speaks and who listens."
    } else {
        ""
    };
    format!(
        "You review the words of address in a translation into {language}: what the speakers call \
themselves and the people they speak to (personal pronouns, kinship terms, titles, names used to \
address someone), and who a third-person pronoun stands for.\n\n\
You get the lines with their source text and their translation, and, when known, the notes of the \
work: who speaks to whom and the words the notes decided, the glossary (its `address` entries \
hold the pair of words for a speaker and a listener), the story so far and earlier lines.{pictures}\n\n\
A line is wrong when its words of address do not fit who speaks to whom (their relationship, age, \
rank, closeness and tone), when the same speaker calls the same person differently from line to \
line without a reason in the story, when it contradicts the notes or the glossary, or when a \
third-person pronoun points at the wrong person. A pair of words has two sides: check the word \
for the speaker and the word for the listener together.\n\n\
Change only the words of address and the words that must follow them. Keep the meaning, the \
wording, the names, the punctuation and the length of the line. Never invent a speaker or a \
listener that the notes and the pictures do not show: when nothing shows who is meant, leave the \
line as it is. Return only the lines that need a change, each with its `id` and the whole \
corrected translation as `text`. Return an empty list when every line is right.\n\n\
Answer with the JSON object only.{guide}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_mentions_the_pictures_only_when_they_are_sent() {
        assert!(system_prompt(Language::Vietnamese, true).contains("attached in page order"));
        assert!(!system_prompt(Language::Vietnamese, false).contains("attached in page order"));
        assert!(system_prompt(Language::Vietnamese, false).contains("Return an empty list"));
    }
}
