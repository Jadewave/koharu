//! The pronoun pair of every direction (who speaks to whom) of a work.
//!
//! The analysis of the whole work decides how the characters address each other; the pairs it
//! settles are locked here and go to every page as glossary `address` entries. A line that
//! contradicts what the notes of its page decided is found by `conflicts_with_notes`.

use crate::ExpectedPair;

/// First person words that cannot be anything else: a line that uses one of them speaks about
/// its speaker, so a different pair for that speaker is a mistake.
const FIRST_PERSON: [&str; 4] = ["tôi", "tao", "tớ", "tui"];
/// Likewise for the second person.
const SECOND_PERSON: [&str; 1] = ["mày"];

/// Names that say nobody in particular.
const GENERIC: [&str; 12] = [
    "", "?", "unknown", "none", "n/a", "narration", "narrator", "thought", "lời kể",
    "suy nghĩ", "không rõ", "someone",
];
const HONORIFICS: [&str; 14] = [
    "-kun", "-san", "-chan", "-sama", "-sensei", "-senpai", "-dono", "くん", "さん", "ちゃん", "様",
    "先生", "君", "-tan",
];

/// What the model wrote in `speaker` for one line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Declared {
    pub from: String,
    pub to: String,
    pub from_name: String,
    pub to_name: String,
    /// What the speaker calls himself.
    pub mine: String,
    /// What the speaker calls the listener.
    pub yours: String,
}

impl Declared {
    /// What the notes of a page decided for a line, written the way a translation declares it.
    /// `None` when a word is missing.
    pub(crate) fn expected(expected: &ExpectedPair) -> Option<Self> {
        // The people are described (sex, age, look) or not known at all: only the words count,
        // so a description, a group or an unknown speaker is as good as a name.
        let (from, to) = (norm_name(&expected.speaker), norm_name(&expected.listener));
        Some(Self {
            from,
            to,
            from_name: expected.speaker.trim().to_owned(),
            to_name: expected.listener.trim().to_owned(),
            mine: clean_word(&expected.mine)?,
            yours: clean_word(&expected.yours)?,
        })
    }

    fn pair(&self) -> (String, String) {
        (self.mine.clone(), self.yours.clone())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Locked {
    declared: Declared,
}

#[derive(Default)]
pub(crate) struct PairBook {
    locked: Vec<Locked>,
}

pub(crate) fn norm_name(name: &str) -> String {
    let mut name = name.trim().to_lowercase();
    for cut in ['(', '（', ',', '，'] {
        if let Some(at) = name.find(cut) {
            name.truncate(at);
        }
    }
    let mut name = name
        .trim_matches(|c: char| c.is_whitespace() || "\"'“”‘’[]「」".contains(c))
        .to_owned();
    loop {
        let before = name.len();
        for honorific in HONORIFICS {
            if name.len() > honorific.len() && name.ends_with(honorific) {
                name.truncate(name.len() - honorific.len());
                name = name.trim().to_owned();
            }
        }
        if name.len() == before {
            break;
        }
    }
    name
}

fn clean_word(word: &str) -> Option<String> {
    let word = word
        .trim()
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    let words = word.split_whitespace().count();
    (!word.is_empty() && words <= 3 && !word.chars().any(|c| c.is_ascii_digit())).then_some(word)
}

/// Whether `word` stands in `text` (already lowercase) as a word of its own.
fn has_word(text: &str, word: &str) -> bool {
    let mut from = 0;
    while let Some(found) = text[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = text[..start].chars().next_back();
        let after = text[end..].chars().next();
        if !before.is_some_and(char::is_alphabetic) && !after.is_some_and(char::is_alphabetic) {
            return true;
        }
        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// The lines (by index) whose declared words or text contradict what the notes of the page
/// decided for them. The notes name the words of every line, so a line is held to its own and not
/// to what the rest of its direction uses: a line the notes give other words than the rest is
/// right to have them. The names the model wrote are not compared, only the words.
pub(crate) fn conflicts_with_notes(
    expected: &[Option<Declared>],
    declared: &[Option<Declared>],
    translations: &[String],
) -> Vec<usize> {
    let mut flagged = Vec::new();
    for (index, translation) in translations.iter().enumerate() {
        let Some(expect) = expected.get(index).and_then(Option::as_ref) else {
            continue;
        };
        let text = translation.to_lowercase();
        let wrong_declared = declared
            .get(index)
            .and_then(Option::as_ref)
            .is_some_and(|declared| declared.pair() != expect.pair());
        let wrong_self = FIRST_PERSON
            .iter()
            .any(|word| *word != expect.mine && has_word(&text, word));
        let wrong_you = SECOND_PERSON
            .iter()
            .any(|word| *word != expect.yours && has_word(&text, word));
        if wrong_declared || wrong_self || wrong_you {
            flagged.push(index);
        }
    }
    flagged
}

/// The instruction for translating the lines that contradict the notes again. `retried` are the
/// lines the retry carries, in order (its ids are their positions); `wrong` are those among them
/// that contradict the notes.
pub(crate) fn notes_note(
    expected: &[Option<Declared>],
    retried: &[usize],
    wrong: &[usize],
) -> String {
    let mut listed: Vec<String> = Vec::new();
    for (position, index) in retried.iter().enumerate() {
        if !wrong.contains(index) {
            continue;
        }
        let Some(expect) = expected.get(*index).and_then(Option::as_ref) else {
            continue;
        };
        listed.push(format!(
            "{position}: {}>{}: {} - {}",
            expect.from_name, expect.to_name, expect.mine, expect.yours
        ));
    }
    format!(
        "Strict retry: each of these lines was written with other words for 'I' and 'you' than \
         the notes of the page decided for it. Write each line again with exactly the words of its \
         note, and keep the `speaker` of the line in the form `Speaker>Listener: I-word - you-word` \
         with the same pair. The words by `id`: {}.",
        listed.join(" | ")
    )
}

impl PairBook {
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Locks a pair that was decided outside the translations (by the analysis of the whole
    /// work) and so replaces what the translations had locked for the direction. Returns
    /// false for names or words that make no pair.
    pub(crate) fn seed(&mut self, from_name: &str, to_name: &str, mine: &str, yours: &str) -> bool {
        let (from, to) = (norm_name(from_name), norm_name(to_name));
        let (Some(mine), Some(yours)) = (clean_word(mine), clean_word(yours)) else {
            return false;
        };
        if from == to || GENERIC.contains(&from.as_str()) || GENERIC.contains(&to.as_str()) {
            return false;
        }
        self.locked
            .retain(|locked| (locked.declared.from.as_str(), locked.declared.to.as_str()) != (from.as_str(), to.as_str()));
        self.locked.push(Locked {
            declared: Declared {
                from,
                to,
                from_name: from_name.trim().to_owned(),
                to_name: to_name.trim().to_owned(),
                mine,
                yours,
            },
        });
        true
    }

    /// The locked pairs as glossary `address` entries: (`Speaker -> Listener`, `I - you`).
    pub(crate) fn entries(&self) -> Vec<(String, String)> {
        self.locked
            .iter()
            .map(|locked| {
                (
                    format!("{} -> {}", locked.declared.from_name, locked.declared.to_name),
                    format!("{} - {}", locked.declared.mine, locked.declared.yours),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect(from: &str, to: &str, mine: &str, yours: &str) -> Option<Declared> {
        Declared::expected(&ExpectedPair {
            speaker: from.to_owned(),
            listener: to.to_owned(),
            mine: mine.to_owned(),
            yours: yours.to_owned(),
        })
    }

    #[test]
    fn the_notes_make_a_pair_only_from_two_names_and_two_words() {
        let pair = expect("Sasaki-kun", "Rio", "Tôi", "chị").unwrap();
        assert_eq!((pair.from.as_str(), pair.to.as_str()), ("sasaki", "rio"));
        assert_eq!(pair.pair(), ("tôi".to_owned(), "chị".to_owned()));
        // A description, a group or an unknown speaker is as good as a name.
        assert!(expect("unknown speaker", "a group (three students)", "tôi", "các em").is_some());
        assert!(expect("Sasaki", "Rio", "", "chị").is_none());
    }

    #[test]
    fn the_retry_note_numbers_the_lines_the_way_the_retry_does() {
        let expected = vec![
            expect("A", "B", "anh", "em"),
            None,
            expect("Sasaki", "Rio", "tôi", "chị"),
            expect("A", "B", "anh", "em"),
        ];
        // The retry carries lines 0, 2 and 3 (positions 0, 1, 2); 0 and 2 are the wrong ones.
        let note = notes_note(&expected, &[0, 2, 3], &[0, 2]);
        assert!(note.contains("0: A>B: anh - em | 1: Sasaki>Rio: tôi - chị."), "{note}");
        assert!(!note.contains("2:"), "{note}");
    }
}
