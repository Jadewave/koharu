//! The story of a work as the translation model keeps it while it translates: a running
//! summary, and the cast with the words each character uses for themselves and for the others.
//! After every request (a page, or the several pages `batch_pages` asks for) the model reads the
//! pictures and the lines it has just translated and returns the story updated; the next request
//! is translated with it, so that names, voices and ways of addressing stay the same through the
//! work. The analysis (`analysis`) is the other way to the same end: it reads every page before
//! the translation begins.

use std::{fmt::Write as _, sync::Arc};

use anyhow::{Context, anyhow};
use image::DynamicImage;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use crate::{
    GenerationConfig, Language, ModelSelection, TranslationContext, Translator,
    analysis::{analysis_config, clip, json_object, same_name},
    backend::{encode_image_lossless, shrink_to},
    remote,
};

/// The most characters the story keeps.
const MAX_CAST: usize = 40;
/// The most characters one character has words of address for.
const MAX_ADDRESS: usize = 12;
/// The longest profile of a character.
const PROFILE_CHARS: usize = 200;
/// The share of the budget, in percent, the summary may take; the cast has the rest.
const SUMMARY_PERCENT: usize = 60;

/// Reads a field the model left `null` as empty.
fn lenient<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// What the translation knows of the work so far.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RollingStory {
    /// What happened, from the first page to the last one read.
    #[serde(deserialize_with = "lenient")]
    pub summary: String,
    /// The characters, in the order they appeared.
    #[serde(deserialize_with = "lenient")]
    pub cast: Vec<Figure>,
}

/// One character of the cast.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Figure {
    /// The name as the translation writes it (a label such as "the tall man" until a name is
    /// given).
    #[serde(deserialize_with = "lenient")]
    pub name: String,
    /// The name as the source writes it.
    #[serde(deserialize_with = "lenient")]
    pub source_name: String,
    /// Gender, age, role, and how the character talks.
    #[serde(deserialize_with = "lenient")]
    pub profile: String,
    /// The words of the translation this character uses with each one they speak to.
    #[serde(deserialize_with = "lenient")]
    pub address: Vec<Address>,
}

/// How a character speaks to another one.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Address {
    #[serde(deserialize_with = "lenient")]
    pub to: String,
    /// The word the character uses for themselves.
    #[serde(rename = "self", deserialize_with = "lenient")]
    pub self_word: String,
    /// The word the character uses for the other.
    #[serde(deserialize_with = "lenient")]
    pub you: String,
}

/// What the model reads into the story: the pages of one request with their pictures, or, when
/// the work is picked up in the middle, the lines of the pages translated before and no picture.
pub struct StoryPages {
    /// The pages in reading order, with their lines outlined and numbered as `lines` are (the
    /// numbers run on from page to page).
    pub pictures: Vec<Arc<DynamicImage>>,
    /// Source and translation of each line, in reading order.
    pub lines: Vec<TranslationContext>,
    /// The picture each line is on (from 0); empty when there are no pictures.
    pub pages: Vec<usize>,
}

impl Figure {
    fn matches(&self, other: &Figure) -> bool {
        same_name(&self.name, &other.name)
            || same_name(&self.name, &other.source_name)
            || same_name(&self.source_name, &other.name)
            || same_name(&self.source_name, &other.source_name)
    }

    /// Learns how this character speaks to another one: a pair already known keeps its words
    /// and only fills what was left blank.
    fn learn(&mut self, address: Address) {
        let (to, self_word, you) = (
            address.to.trim(),
            address.self_word.trim(),
            address.you.trim(),
        );
        if to.is_empty() {
            return;
        }
        if let Some(known) = self.address.iter_mut().find(|known| same_name(&known.to, to)) {
            if known.self_word.is_empty() {
                known.self_word = self_word.to_owned();
            }
            if known.you.is_empty() {
                known.you = you.to_owned();
            }
        } else if self.address.len() < MAX_ADDRESS && !(self_word.is_empty() && you.is_empty()) {
            self.address.push(Address {
                to: to.to_owned(),
                self_word: self_word.to_owned(),
                you: you.to_owned(),
            });
        }
    }

    /// The character as it is kept: trimmed, with a profile that fits and only usable pairs.
    fn tidied(self) -> Figure {
        let mut figure = Figure {
            name: self.name.trim().to_owned(),
            source_name: self.source_name.trim().to_owned(),
            profile: clip(&self.profile, PROFILE_CHARS),
            address: Vec::new(),
        };
        for address in self.address {
            figure.learn(address);
        }
        figure
    }
}

/// The last `max` characters of a text: the newest events are the ones to keep.
fn tail(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        text.to_owned()
    } else {
        text.chars().skip(count - max).collect()
    }
}

impl RollingStory {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.summary.trim().is_empty() && self.cast.is_empty()
    }

    /// The story after a page: the version the model returned, held to what was settled before.
    /// A pair of words of address that is known is never changed, a character is never dropped,
    /// and an answer without a summary leaves the summary as it was. The result fits `max_chars`
    /// when it is rendered (see `render`).
    #[must_use]
    pub fn merged(&self, update: RollingStory, max_chars: usize) -> RollingStory {
        let mut story = self.clone();
        let summary = update.summary.trim();
        if !summary.is_empty() {
            story.summary = summary.to_owned();
        }
        story.summary = tail(&story.summary, max_chars * SUMMARY_PERCENT / 100);
        for new in update.cast {
            if new.name.trim().is_empty() {
                continue;
            }
            let Some(known) = story.cast.iter_mut().find(|known| known.matches(&new)) else {
                if story.cast.len() < MAX_CAST {
                    story.cast.push(new.tidied());
                }
                continue;
            };
            if known.source_name.trim().is_empty() {
                known.source_name = new.source_name.trim().to_owned();
            }
            if known.profile.trim().is_empty() {
                known.profile = clip(&new.profile, PROFILE_CHARS);
            }
            for address in new.address {
                known.learn(address);
            }
        }
        story
    }

    /// What the translation model reads with the page, within `max_chars`: the cast that does
    /// not fit is left out, the characters that appeared first being the last to go.
    #[must_use]
    pub fn render(&self, max_chars: usize) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut text = String::from(
            "Story of the work so far, kept while translating the earlier pages. What it says \
             about names and about the words people use for themselves and for each other is \
             settled: keep to it, and change it only when the page clearly shows it was wrong.\n",
        );
        if !self.summary.trim().is_empty() {
            let _ = writeln!(text, "Summary: {}", self.summary.trim());
        }
        if !self.cast.is_empty() {
            text.push_str("Cast:\n");
        }
        for figure in &self.cast {
            let mut entry = format!("- {}", figure.name.trim());
            if !figure.source_name.trim().is_empty() {
                let _ = write!(entry, " ({})", figure.source_name.trim());
            }
            if !figure.profile.trim().is_empty() {
                let _ = write!(entry, ": {}", figure.profile.trim());
            }
            for address in &figure.address {
                let _ = write!(entry, "; to {}:", address.to.trim());
                if !address.self_word.trim().is_empty() {
                    let _ = write!(entry, " calls self \"{}\"", address.self_word.trim());
                }
                if !address.you.trim().is_empty() {
                    let _ = write!(entry, " calls them \"{}\"", address.you.trim());
                }
            }
            entry.push('\n');
            if text.chars().count() + entry.chars().count() > max_chars {
                break;
            }
            text.push_str(&entry);
        }
        text.trim_end().to_owned()
    }
}

fn system_prompt(language: Language, max_chars: usize) -> String {
    let summary = max_chars * SUMMARY_PERCENT / 100;
    format!(
        "You keep the story bible of a manga while it is translated into {language}, page by \
         page. You are given the bible so far as JSON, then more lines of the work: each with its \
         source text and the translation that was made, and, when they are sent, the pictures of \
         the pages in reading order (the first is page 1; with several pages each line has its \
         `page`), whose boxes carry the ids of the lines. Return the whole bible, updated with \
         what these lines and pictures tell.\n\
         \n\
         summary: the story of the work so far, in the order it happened, in {language}, in at \
         most {summary} characters. Fold the new lines into it and shorten what matters least; \
         keep the events and the facts that later pages may refer to.\n\
         cast: every character who speaks or is spoken to, in the order they first appeared. \
         name is the way the translation writes the name; until the pages give a real name it is \
         a short label (the tall man), and when the name is learned it is that name. Never give \
         one character two names. source_name is the name as the source writes it. profile is \
         the gender, the age, the role and the way of talking, in one short sentence. address \
         lists, for each character they speak to, the words of the translation they use for \
         themselves (self) and for the other (you): take them from the translations given and \
         from nothing else. What the bible already says for a pair stays as it is.\n\
         \n\
         Use the pictures to tell who speaks to whom. Write only what the pictures or the lines \
         show; do not guess. Answer with the JSON object only."
    )
}

/// `sent` is how many pictures go with the request.
fn user_prompt(story: &RollingStory, pages: &StoryPages, sent: usize) -> anyhow::Result<String> {
    let lines: Vec<Value> = pages
        .lines
        .iter()
        .enumerate()
        .map(|(id, line)| {
            let mut value =
                json!({ "id": id, "source": line.source, "translation": line.translation });
            if let Some(page) = pages.pages.get(id).filter(|_| sent > 1) {
                value["page"] = json!(page + 1);
            }
            value
        })
        .collect();
    let picture = match sent {
        0 => "No picture is sent.".to_owned(),
        1 => "The picture of the page is sent; its boxes carry the ids of the lines.".to_owned(),
        count => format!(
            "{count} pictures, the pages in reading order (the first is page 1), are sent; the \
             boxes carry the ids of the lines, which run on from page to page."
        ),
    };
    Ok(format!(
        "Story bible so far:\n{}\n\n{picture}\nLines to read into the bible, in reading order, \
         each with its source text and the translation that stands:\n{}",
        serde_json::to_string(story)?,
        serde_json::to_string(&lines)?
    ))
}

fn schema() -> Value {
    let text = |description: &str| json!({ "type": "string", "description": description });
    json!({
        "type": "object",
        "properties": {
            "summary": text("The story of the work so far."),
            "cast": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": text("The name as the translation writes it."),
                        "source_name": text("The name as the source writes it."),
                        "profile": text("Gender, age, role and way of talking, in one short sentence."),
                        "address": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "to": text("The character spoken to."),
                                    "self": text("The word the character uses for themselves."),
                                    "you": text("The word the character uses for the other.")
                                },
                                "required": ["to"]
                            }
                        }
                    },
                    "required": ["name"]
                }
            }
        },
        "required": ["summary", "cast"]
    })
}

impl Translator {
    /// Reads `pages` into `story` with the model that translates, and returns the story after
    /// them. The pictures go only to a model that reads pictures. `max_chars` bounds what the
    /// story takes in the prompt of every later request.
    pub async fn update_story(
        &self,
        selection: &ModelSelection,
        generation: GenerationConfig,
        language: Language,
        story: &RollingStory,
        pages: StoryPages,
        max_chars: usize,
    ) -> anyhow::Result<RollingStory> {
        let providers = self
            .providers
            .read()
            .map_err(|_| anyhow!("provider configuration lock is poisoned"))?
            .clone();
        // A steady, short answer: the story is bookkeeping, and the reasoning of the model of
        // the user is not needed to keep it.
        let generation = GenerationConfig {
            temperature: Some(0.2),
            max_tokens: Some(u32::try_from(max_chars).unwrap_or(u32::MAX).max(4096)),
            reasoning: Some(false),
            vision: Some(!pages.pictures.is_empty()),
            ..generation
        }
        .for_model(selection);
        let images = if Self::supports_vision(selection, &generation) {
            let maximum = analysis_config()?.image_max_dimension.max(256);
            pages
                .pictures
                .iter()
                .map(|picture| {
                    let scaled = shrink_to(picture, maximum)?;
                    encode_image_lossless(&scaled)
                })
                .collect::<anyhow::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let chat = remote::Chat {
            system: system_prompt(language, max_chars),
            user: user_prompt(story, &pages, images.len())?,
            images,
            schema_name: "manga_story",
            schema: schema(),
        };
        let text = self
            .chat_json(&providers, selection, &generation, chat)
            .await?;
        let json = json_object(&text).ok_or_else(|| anyhow!("the answer holds no JSON object"))?;
        let update: RollingStory = serde_json::from_str(json).context("invalid story JSON")?;
        Ok(story.merged(update, max_chars))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figure(name: &str, source: &str, address: &[(&str, &str, &str)]) -> Figure {
        Figure {
            name: name.into(),
            source_name: source.into(),
            profile: "a student".into(),
            address: address
                .iter()
                .map(|&(to, self_word, you)| Address {
                    to: to.into(),
                    self_word: self_word.into(),
                    you: you.into(),
                })
                .collect(),
        }
    }

    fn story(summary: &str, cast: Vec<Figure>) -> RollingStory {
        RollingStory {
            summary: summary.into(),
            cast,
        }
    }

    #[test]
    fn an_answer_with_nulls_and_missing_fields_is_read() {
        let update: RollingStory = serde_json::from_str(
            r#"{"summary": null, "cast": [
                {"name": "Minato", "source_name": null, "address": [{"to": "Hana", "self": "anh", "you": null}]},
                {"name": "Hana"}]}"#,
        )
        .unwrap();
        assert_eq!(update.summary, "");
        assert_eq!(update.cast.len(), 2);
        assert_eq!(update.cast[0].address[0].self_word, "anh");
        assert_eq!(update.cast[0].address[0].you, "");
    }

    #[test]
    fn words_of_address_that_are_known_never_change() {
        let before = story("S1", vec![figure("Minato", "ミナト", &[("Hana", "anh", "em")])]);
        let update = story(
            "S2",
            vec![figure("minato", "", &[("hana", "tôi", "cô"), ("Ren", "tao", "mày")])],
        );
        let after = before.merged(update, 1000);
        let minato = &after.cast[0];
        assert_eq!(after.cast.len(), 1, "the same character is not added twice");
        assert_eq!(minato.address[0].self_word, "anh");
        assert_eq!(minato.address[0].you, "em");
        assert_eq!(minato.address[1].to, "Ren", "a new pair is learned");
        assert_eq!(after.summary, "S2");
    }

    #[test]
    fn a_blank_pair_is_filled_and_a_character_is_found_by_its_source_name() {
        let before = story("", vec![figure("Minato", "ミナト", &[("Hana", "anh", "")])]);
        let update = story("", vec![figure("The senior", "ミナト", &[("Hana", "em", "em")])]);
        let after = before.merged(update, 1000);
        assert_eq!(after.cast.len(), 1);
        let pair = &after.cast[0].address[0];
        assert_eq!((pair.self_word.as_str(), pair.you.as_str()), ("anh", "em"));
    }

    #[test]
    fn a_character_the_answer_leaves_out_stays_and_a_new_one_is_added() {
        let before = story("S1", vec![figure("Minato", "", &[])]);
        let after = before.merged(story("", vec![figure("Hana", "", &[]), figure("", "", &[])]), 1000);
        let names: Vec<_> = after.cast.iter().map(|figure| figure.name.as_str()).collect();
        assert_eq!(names, ["Minato", "Hana"]);
        assert_eq!(after.summary, "S1", "an answer without a summary keeps the old one");
    }

    #[test]
    fn a_summary_over_its_share_keeps_the_newest_part() {
        let after = RollingStory::default().merged(story("0123456789", vec![]), 10);
        assert_eq!(after.summary, "456789");
    }

    #[test]
    fn the_cast_is_capped() {
        let cast = (0..60).map(|index| figure(&format!("c{index}"), "", &[])).collect();
        assert_eq!(RollingStory::default().merged(story("", cast), 100_000).cast.len(), MAX_CAST);
    }

    #[test]
    fn the_rendered_story_fits_and_drops_the_last_characters_first() {
        let cast = (0..30)
            .map(|index| figure(&format!("Character{index:02}"), "", &[("Other", "tôi", "bạn")]))
            .collect();
        let story = story("A long story.", cast);
        let full = story.render(100_000);
        assert!(full.contains("Character29"));
        let short = story.render(700);
        assert!(short.chars().count() <= 700, "{}", short.chars().count());
        assert!(short.contains("Character00"));
        assert!(!short.contains("Character29"));
        assert!(short.contains("calls self \"tôi\" calls them \"bạn\""));
        assert!(RollingStory::default().render(700).is_empty());
    }

    #[test]
    fn the_request_names_the_bible_the_lines_and_the_picture() {
        let pages = StoryPages {
            pictures: vec![],
            lines: vec![TranslationContext {
                source: "おはよう".into(),
                translation: "Chào buổi sáng".into(),
            }],
            pages: vec![],
        };
        let prompt = user_prompt(&story("S", vec![figure("Minato", "", &[])]), &pages, 0).unwrap();
        assert!(prompt.contains(r#""name":"Minato""#));
        assert!(prompt.contains(r#"{"id":0,"source":"おはよう","translation":"Chào buổi sáng"}"#));
        assert!(prompt.contains("No picture is sent."));
        assert!(schema()["properties"]["cast"]["items"]["properties"]["address"].is_object());
    }

    #[test]
    fn with_several_pictures_each_line_says_which_page_it_is_on() {
        let line = |source: &str| TranslationContext {
            source: source.into(),
            translation: "x".into(),
        };
        let pages = StoryPages {
            pictures: vec![],
            lines: vec![line("a"), line("b"), line("c")],
            pages: vec![0, 0, 1],
        };
        let prompt = user_prompt(&RollingStory::default(), &pages, 2).unwrap();
        assert!(prompt.contains("2 pictures"));
        assert!(prompt.contains(r#""page":1"#) && prompt.contains(r#""page":2"#));
        assert!(!prompt.contains(r#""page":3"#));
        let single = user_prompt(&RollingStory::default(), &pages, 1).unwrap();
        assert!(!single.contains(r#""page""#), "one picture needs no page numbers");
    }
}
