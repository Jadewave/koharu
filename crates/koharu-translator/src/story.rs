//! The running summary of a work that travels with every request that carries pictures.
//!
//! After a request has translated some pages, the model that translated them writes the summary
//! again: the summary so far, brought up to date with what these pages say. The pictures are not
//! sent again: the request that translated the pages has read them already, and what they showed
//! is in its translations. The next request is sent with the summary, so every request knows the
//! whole work translated until then, not only the pages it carries.
//!
//! The same request also lists who addresses whom with which words, for the table of the work
//! (see `address_book`).

use anyhow::{Context, anyhow};
use serde_json::{Value, json};

use crate::{
    GenerationConfig, Language, ModelSelection, Provider, Translator, address_book,
    analysis::json_object, remote,
};

/// The most tokens the model may answer with: the summary and the table, thinking excluded.
const ANSWER_TOKENS: u32 = 4096;

/// A line translated in the request that is summarized.
#[derive(Clone, Debug)]
pub struct StoryLine {
    /// The page of the line among the pages of the request, from 0.
    pub page: usize,
    /// The number of the line in the request.
    pub id: usize,
    pub source: String,
    pub translation: String,
}

impl Translator {
    /// Brings the summary of the work up to date with the lines a request has just translated.
    /// The answer is cut to `max_chars` characters. Returns None for a provider that only
    /// translates text and cannot summarize.
    #[allow(clippy::too_many_arguments)]
    pub async fn summarize_story(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        language: Language,
        previous: Option<&str>,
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
            vision: Some(false),
            ..generation
        }
        .for_model(selection);
        let table = self
            .address_book
            .lock()
            .ok()
            .and_then(|book| book.lines(language));
        let chat = remote::Chat {
            system: system_prompt(language, max_chars),
            user: user_prompt(previous, table.as_deref(), lines),
            images: Vec::new(),
            schema_name: "story_summary",
            schema: json!({
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "The summary of the whole work so far."
                    },
                    "address": address_book::schema()
                },
                "required": ["summary", "address"],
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
        let rows = address_book::rows(&value);
        if let Ok(mut book) = self.address_book.lock() {
            book.merge(language, rows);
            if let Some(table) = book.lines(language) {
                tracing::info!(%table, "words of address of the work");
            }
        }
        Ok(Some(clip(summary, max_chars)))
    }
}

fn system_prompt(language: Language, max_chars: usize) -> String {
    let aim = max_chars * 9 / 10;
    let address = address_book::request_text(language);
    format!(
        "You keep the running summary of a comic that is being translated into {language}, so that \
whoever translates the next pages knows the work so far. You get the summary written until now, \
then the lines of the pages that were just translated (for every line its number, its source text \
and its translation).\n\n\
Write the summary again so that it covers the whole work up to and including these pages: who the \
characters are (by name, or by how the lines call them while they have none) and how they are related and \
address each other, where and when things happen, what has happened and what is going on now. \
Keep every name and term exactly as the translations write it. Do not invent anything the pages \
and the earlier summary do not show. Write in {language}, in plain sentences, at most \
{max_chars} characters: when it gets too long, shorten the oldest events first and keep the \
characters and their relations. Models count characters badly, so aim for about {aim} \
characters or fewer: anything past {max_chars} is cut off.\n\n\
{address}\n\n\
Answer with the JSON object only."
    )
}

fn user_prompt(previous: Option<&str>, table: Option<&str>, lines: &[StoryLine]) -> String {
    let mut prompt = String::from("Summary so far:\n");
    match previous {
        Some(previous) => {
            prompt.push_str(&format!("({} characters)\n", previous.chars().count()));
            prompt.push_str(previous);
        }
        None => prompt.push_str("(none: these are the first pages)"),
    }
    if let Some(table) = table {
        prompt.push_str("\n\nAddress table so far:\n");
        prompt.push_str(table);
    }
    prompt.push_str("\n\nPages just translated:\n");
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
pub(crate) fn clip(text: &str, max_chars: usize) -> String {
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
        let prompt = user_prompt(None, None, &lines);
        assert!(prompt.contains("(none: these are the first pages)"));
        assert!(prompt.contains("Page 1:\n- 0: a => b\nPage 2:\n- 1: c => d\n"));
        assert!(user_prompt(Some("Earlier."), None, &lines).contains("(8 characters)\nEarlier."));
        assert!(user_prompt(None, Some("- A -> B"), &lines).contains("so far:\n- A -> B\n\nPages"));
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
