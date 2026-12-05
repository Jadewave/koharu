//! The running summary of a work that travels with every request that carries pictures.
//!
//! After a request has translated some pages, the model that translated them writes the summary
//! again: the summary so far, brought up to date with what these pages show and say. The next
//! request is sent with it, so every request knows the whole work translated until then, not only
//! the pages it carries.

use std::sync::Arc;

use anyhow::{Context, anyhow};
use image::DynamicImage;
use serde_json::{Value, json};

use crate::{
    GenerationConfig, Language, ModelSelection, Provider, Translator,
    analysis::json_object,
    backend::{encode_image_lossless, shrink_to},
    remote,
};

/// The longest side of a page picture sent for the summary, in pixels.
const PICTURE_SIDE: u32 = 1280;

/// The most tokens the model may answer with: the summary, thinking excluded.
const ANSWER_TOKENS: u32 = 2048;

/// A line translated in the request that is summarized.
#[derive(Clone, Debug)]
pub struct StoryLine {
    /// The page of the line among the pages of the request, from 0.
    pub page: usize,
    /// The number of the line in the request: the number its outline carries on the picture.
    pub id: usize,
    pub source: String,
    pub translation: String,
}

impl Translator {
    /// Brings the summary of the work up to date with the pages a request has just translated.
    /// `pictures` are those pages (their outlines carry the numbers of `lines`); they are sent
    /// only when the model reads pictures. The answer is cut to `max_chars` characters. Returns
    /// None for a provider that only translates text and cannot summarize.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub async fn summarize_story(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        language: Language,
        previous: Option<&str>,
        pictures: &[Arc<DynamicImage>],
        lines: &[StoryLine],
        max_chars: usize,
    ) -> crate::Result<Option<String>> {
        if matches!(
            selection.provider,
            Provider::DeepL | Provider::GoogleCloudTranslation | Provider::Caiyun
        ) || max_chars == 0
        {
            return Ok(None);
        }
        let providers = self
            .providers
            .read()
            .map_err(|_| anyhow!("provider configuration lock is poisoned"))?
            .clone();
        let generation = GenerationConfig {
            temperature: Some(0.3),
            top_p: Some(0.95),
            max_tokens: Some(ANSWER_TOKENS),
            reasoning: Some(false),
            ..generation
        }
        .for_model(selection);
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
        let chat = remote::Chat {
            system: system_prompt(language, max_chars),
            user: user_prompt(previous, lines, !images.is_empty()),
            images,
            schema_name: "story_summary",
            schema: json!({
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "The summary of the whole work so far."
                    }
                },
                "required": ["summary"],
                "additionalProperties": false
            }),
        };
        let answer = self
            .chat_json(&providers, selection, &generation, chat)
            .await?;
        let object = json_object(&answer).context("the summary is not a JSON object")?;
        let value: Value = serde_json::from_str(object).context("invalid summary JSON")?;
        let summary = value
            .get("summary")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|summary| !summary.is_empty())
            .context("the summary is empty")?;
        Ok(Some(clip(summary, max_chars)))
    }
}

fn system_prompt(language: Language, max_chars: usize) -> String {
    let aim = max_chars * 9 / 10;
    format!(
        "You keep the running summary of a comic that is being translated into {language}, so that \
whoever translates the next pages knows the work so far. You get the summary written until now, \
then the pages that were just translated (their pictures when attached, and for every line its \
number, its source text and its translation). The red outlines on a picture carry the numbers of \
the lines.\n\n\
Write the summary again so that it covers the whole work up to and including these pages: who the \
characters are (by name, or by how they look while they have none) and how they are related and \
address each other, where and when things happen, what has happened and what is going on now. \
Keep every name and term exactly as the translations write it. Do not invent anything the pages \
and the earlier summary do not show. Write in {language}, in plain sentences, at most \
{max_chars} characters: when it gets too long, shorten the oldest events first and keep the \
characters and their relations. Models count characters badly, so aim for about {aim} \
characters or fewer: anything past {max_chars} is cut off.\n\n\
Answer with the JSON object only."
    )
}

fn user_prompt(previous: Option<&str>, lines: &[StoryLine], with_pictures: bool) -> String {
    let mut prompt = String::from("Summary so far:\n");
    match previous {
        Some(previous) => {
            prompt.push_str(&format!("({} characters)\n", previous.chars().count()));
            prompt.push_str(previous);
        }
        None => prompt.push_str("(none: these are the first pages)"),
    }
    prompt.push_str("\n\nPages just translated");
    if with_pictures {
        prompt.push_str(" (the pictures are attached in page order)");
    }
    prompt.push_str(":\n");
    let mut page = None;
    for line in lines {
        if page != Some(line.page) {
            page = Some(line.page);
            prompt.push_str(&format!("Page {}:\n", line.page + 1));
        }
        prompt.push_str(&format!(
            "- {}: {} => {}\n",
            line.id,
            line.source.trim(),
            line.translation.trim()
        ));
    }
    prompt
}

/// The text cut to `max_chars` characters, at the end of a word when there is one near.
fn clip(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let cut: String = text.chars().take(max_chars).collect();
    match cut.rfind(char::is_whitespace) {
        Some(end) if end > cut.len() / 2 => cut[..end].trim_end().to_owned(),
        _ => cut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_lists_the_lines_by_page_with_their_numbers() {
        let lines = [
            StoryLine {
                page: 0,
                id: 0,
                source: "a".into(),
                translation: "b".into(),
            },
            StoryLine {
                page: 1,
                id: 1,
                source: "c".into(),
                translation: "d".into(),
            },
        ];
        let prompt = user_prompt(None, &lines, true);
        assert!(prompt.contains("(none: these are the first pages)"));
        assert!(prompt.contains("Page 1:\n- 0: a => b\nPage 2:\n- 1: c => d\n"));
        assert!(user_prompt(Some("Earlier."), &lines, false).contains("(8 characters)\nEarlier."));
        let system = system_prompt(Language::English, 1000);
        assert!(system.contains("at most 1000 characters"));
        assert!(system.contains("about 900 characters or fewer"));
    }

    #[test]
    fn a_long_summary_is_cut_at_a_word() {
        assert_eq!(clip("short", 10), "short");
        assert_eq!(clip("one two three four", 10), "one two");
        assert_eq!(clip("abcdefghijkl", 5), "abcde");
    }
}
