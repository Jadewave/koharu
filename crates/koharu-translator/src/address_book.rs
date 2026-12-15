//! The table of words of address of a work: for every direction (who speaks to whom), the word
//! the speaker uses for themselves and the word for the listener. It is filled from the pages
//! already translated, kept apart from the summary of the story, which is cut when it grows too
//! long, and sent with every later request.

use serde::Deserialize;
use serde_json::{Value, json};

use crate::Language;

/// The most directions kept. The one that was seen longest ago is dropped first.
const MAX_ROWS: usize = 40;

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub(crate) struct AddressRow {
    pub(crate) speaker: String,
    pub(crate) listener: String,
    /// The speaker's word for themselves.
    #[serde(rename = "self")]
    pub(crate) me: String,
    /// The speaker's word for the listener.
    pub(crate) you: String,
    /// The relationship changed on the last pages, so this pair replaces the earlier one.
    pub(crate) changed: bool,
}

#[derive(Default)]
pub(crate) struct AddressBook {
    language: Option<Language>,
    rows: Vec<AddressRow>,
}

impl AddressBook {
    pub(crate) fn clear(&mut self) {
        self.rows.clear();
    }

    /// Adds what the last pages showed. The words chosen first stay, so that one bad page
    /// cannot turn a pair around; only a row marked `changed` replaces them.
    pub(crate) fn merge(&mut self, language: Language, rows: Vec<AddressRow>) {
        if self.language != Some(language) {
            self.rows.clear();
            self.language = Some(language);
        }
        for row in rows {
            let mut row = AddressRow {
                speaker: tidy(&row.speaker, 60),
                listener: tidy(&row.listener, 60),
                me: tidy(&row.me, 30),
                you: tidy(&row.you, 30),
                changed: row.changed,
            };
            if row.speaker.is_empty()
                || row.listener.is_empty()
                || (row.me.is_empty() && row.you.is_empty())
            {
                continue;
            }
            let known = self.rows.iter().position(|known| {
                same(&known.speaker, &row.speaker) && same(&known.listener, &row.listener)
            });
            if let Some(index) = known {
                let known = self.rows.remove(index);
                if !row.changed {
                    if !known.me.is_empty() {
                        row.me = known.me;
                    }
                    if !known.you.is_empty() {
                        row.you = known.you;
                    }
                }
            }
            row.changed = false;
            self.rows.push(row);
        }
        let excess = self.rows.len().saturating_sub(MAX_ROWS);
        self.rows.drain(..excess);
    }

    /// The rows as lines of text, `None` when there are none for `language`.
    pub(crate) fn lines(&self, language: Language) -> Option<String> {
        self.lines_with(language, &|name| name.to_owned())
    }

    /// The same, with `label` writing each speaker and listener (a character id becomes its
    /// id and name).
    pub(crate) fn lines_with(
        &self,
        language: Language,
        label: &dyn Fn(&str) -> String,
    ) -> Option<String> {
        if self.language != Some(language) || self.rows.is_empty() {
            return None;
        }
        let line = |row: &AddressRow| {
            let word = |word: &str| {
                if word.is_empty() {
                    "?".to_owned()
                } else {
                    word.to_owned()
                }
            };
            format!(
                "- {} -> {}: self '{}', listener '{}'",
                label(&row.speaker),
                label(&row.listener),
                word(&row.me),
                word(&row.you)
            )
        };
        Some(self.rows.iter().map(line).collect::<Vec<_>>().join("\n"))
    }

    /// The table as a block of the instructions of a translation request.
    pub(crate) fn block(&self, language: Language) -> Option<String> {
        self.block_with(language, &|name| name.to_owned())
    }

    /// The same, with `label` writing each speaker and listener.
    pub(crate) fn block_with(
        &self,
        language: Language,
        label: &dyn Fn(&str) -> String,
    ) -> Option<String> {
        self.lines_with(language, label).map(|lines| {
            format!(
                "Address table (words already used in this work; `speaker -> listener`). Keep them in that direction, unless the other instructions or the glossary say otherwise or these pages clearly change the relationship:\n{lines}"
            )
        })
    }
}

/// The schema of the `address` rows of an answer.
pub(crate) fn schema() -> Value {
    json!({
        "type": "array",
        "description": "Who addresses whom with which words on these pages.",
        "items": {
            "type": "object",
            "properties": {
                "speaker": { "type": "string" },
                "listener": { "type": "string" },
                "self": { "type": "string" },
                "you": { "type": "string" },
                "changed": { "type": "boolean" }
            },
            "required": ["speaker", "listener", "self", "you", "changed"],
            "additionalProperties": false
        }
    })
}

/// What the model is asked to list in `address`.
pub(crate) fn request_text(language: Language) -> String {
    format!(
        "List in `address` the words of address these pages use, one entry per direction: `speaker`, `listener`, `self` (the speaker's {language} word for themselves) and `you` (their word for the listener), copied from the translations, empty when a line has none. Name each person exactly as the address table or the summary does, so that one person never gets two names. Leave out a direction when it is not clear who speaks to whom. When the translations use other words than the table, set `changed` to true only if the relationship or mood has really changed for good, not for a slip or a passing outburst."
    )
}

/// What the model is asked to list in `address` when it also lists the characters: the people
/// are named by their ids.
pub(crate) fn request_text_with_ids(language: Language) -> String {
    format!(
        "List in `address` the words of address these pages use, one entry per direction: `speaker` and `listener` are character ids (a known id, or the temporary id you gave the person in `characters`), `self` (the speaker's {language} word for themselves) and `you` (their word for the listener), copied from the translations, empty when a line has none. Leave out a direction when it is not clear who speaks to whom. When the translations use other words than the table, set `changed` to true only if the relationship or mood has really changed for good, not for a slip or a passing outburst."
    )
}

/// The rows of the table in an answer. A row that cannot be read is left out, and so is the
/// table of an answer without one.
pub(crate) fn rows(answer: &Value) -> Vec<AddressRow> {
    answer
        .get("address")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|row| serde_json::from_value(row.clone()).ok())
        .collect()
}

/// One line of at most `max` characters.
fn tidy(text: &str, max: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.chars().take(max).collect()
}

fn same(a: &str, b: &str) -> bool {
    a.to_lowercase() == b.to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(speaker: &str, listener: &str, me: &str, you: &str, changed: bool) -> AddressRow {
        AddressRow {
            speaker: speaker.into(),
            listener: listener.into(),
            me: me.into(),
            you: you.into(),
            changed,
        }
    }

    #[test]
    fn the_first_words_stay_until_a_change_is_reported() {
        let language = Language::Vietnamese;
        let mut book = AddressBook::default();
        book.merge(language, vec![row("Maya", "Kuga", "ta", "ngươi", false)]);
        book.merge(language, vec![row("maya", "kuga", "em", "anh", false)]);
        assert_eq!(
            book.lines(language).unwrap(),
            "- maya -> kuga: self 'ta', listener 'ngươi'"
        );
        book.merge(language, vec![row("Maya", "Kuga", "em", "anh", true)]);
        assert!(
            book.lines(language)
                .unwrap()
                .contains("self 'em', listener 'anh'")
        );
    }

    #[test]
    fn a_bad_row_or_a_missing_table_leaves_the_rest() {
        let read = rows(&json!({"address": [
            {"speaker": "A", "listener": "B", "self": "anh", "you": "em"}, 3
        ]}));
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].me, "anh");
        assert!(rows(&json!({"summary": "s"})).is_empty());
    }

    #[test]
    fn directions_are_apart_and_the_table_stays_small() {
        let language = Language::Vietnamese;
        let mut book = AddressBook::default();
        book.merge(
            language,
            vec![
                row("A", "B", "anh", "em", false),
                row("B", "A", "em", "anh", false),
                row("", "B", "x", "y", false),
                row("C", "D", "", "", false),
            ],
        );
        assert_eq!(book.lines(language).unwrap().lines().count(), 2);
        assert!(book.block(Language::English).is_none());
        let many = (0..50)
            .map(|i| row(&format!("S{i}"), "B", "a", "b", false))
            .collect();
        book.merge(language, many);
        assert_eq!(book.lines(language).unwrap().lines().count(), MAX_ROWS);
    }
}
