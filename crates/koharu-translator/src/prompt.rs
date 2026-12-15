use std::fmt::Write;

use anyhow::Context;
use indoc::indoc;
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::{Value, json};

use crate::address_book;
use crate::address_guide;
use crate::character_book;
use crate::backend::Written;
use crate::{GlossaryEntry, Language, TranslationContext, TranslationRequest};

pub(crate) fn prompts(request: &TranslationRequest) -> anyhow::Result<(String, String)> {
    // The portraits are attached after the pages: the number of each one in the attached images.
    let mut attached = request.page_pictures().len();
    let characters = if request.wants_characters() {
        request
            .characters
            .iter()
            .map(|character| TranslationInputCharacter {
                id: &character.id,
                name: &character.name,
                look: &character.look,
                portrait: character.portrait.as_ref().map(|_| {
                    attached += 1;
                    attached
                }),
            })
            .collect()
    } else {
        Vec::new()
    };
    let input = TranslationInput {
        characters,
        source_language: request.source_language,
        target_language: request.target_language,
        context: &request.context,
        story_so_far: request.story.as_deref(),
        segments: request
            .segments
            .iter()
            .enumerate()
            .map(|(id, text)| TranslationInputSegment {
                id,
                text,
                page: if request.page_images.len() > 1 {
                    request.segment_pages.get(id).map(|page| page + 1)
                } else {
                    None
                },
                draft: request
                    .drafts
                    .get(id)
                    .map(String::as_str)
                    .filter(|draft| !draft.trim().is_empty()),
            })
            .collect(),
    };
    let user = serde_json::to_string(&input).context("failed to serialize translation input")?;
    Ok((translation_system_prompt(request), user))
}

/// Vietnamese words that open a line with a subject: pronouns and the words that stand for one.
const VIETNAMESE_SUBJECTS: [&str; 34] = [
    "chúng ta", "chúng tôi", "chúng mình", "bọn anh", "bọn em", "bọn tôi", "bọn mình",
    "anh ấy", "chị ấy", "cô ấy", "cậu ấy", "tôi", "tớ", "mình", "em", "anh", "chị", "cậu",
    "bạn", "cô", "chú", "bác", "cháu", "tao", "mày", "ông", "bà", "con", "thầy", "ta", "họ",
    "hắn", "nó", "chúng",
];

/// Japanese words that give a line a subject or a form of address: a pronoun, a name's
/// honorific, or a family title. A line with one of them may rightly start with a subject.
const SUBJECT_CUES: [&str; 51] = [
    "私", "わたし", "わたくし", "あたし", "あたくし", "僕", "ぼく", "ボク", "俺", "おれ", "オレ",
    "うち", "自分", "あなた", "あんた", "貴方", "貴様", "お前", "おまえ", "てめえ", "君", "きみ",
    "キミ", "彼", "かれ", "かのじょ", "さん", "くん", "ちゃん", "様", "さま", "先生", "先輩",
    "せんぱい", "殿", "兄", "姉", "にい", "ねえ", "お父", "お母", "パパ", "ママ", "父", "母",
    "みんな", "皆", "あいつ", "こいつ", "そいつ", "奴",
];

/// The same for Chinese: a pronoun, a title, or a kinship word.
const CHINESE_SUBJECT_CUES: &[&str] = &[
    "我", "咱", "俺", "您", "你", "他", "她", "它", "大家", "老师", "老師", "先生", "小姐", "夫人",
    "太太", "老板", "老闆", "少爷", "少爺", "大人", "殿下", "陛下", "前辈", "前輩", "师父", "師父",
    "师傅", "師傅", "同学", "同學", "哥", "姐", "弟", "妹", "爸", "妈", "媽", "爹", "娘", "爷",
    "爺", "奶", "叔", "姨", "舅", "伯",
];

/// The same for Korean. A cue counts only at the start of a word (see `has_cue`), because
/// short ones such as 나 and 저 sit inside many other words.
const KOREAN_SUBJECT_CUES: &[&str] = &[
    "나", "난", "내가", "날", "저", "전", "제가", "너", "넌", "네가", "니가", "당신", "우리", "걔",
    "그녀", "그는", "오빠", "형", "누나", "언니", "선배", "선생", "씨", "님", "아빠", "엄마",
    "아버지", "어머니", "할아버지", "할머니", "여보", "자기", "놈", "자식", "얘", "쟤", "애들",
    "이 녀석",
];

/// Words that show that the speaker may be a child or a younger relative of the listener,
/// the only case where a speaker rightly calls himself 'con' or 'cháu'.
const KIN_CUES: &[&str] = &[
    "お父", "お母", "父", "母", "パパ", "ママ", "おじい", "おばあ", "祖父", "祖母", "親",
    "爸", "妈", "媽", "爹", "娘", "爷", "爺", "奶", "祖", "师父", "師父",
    "아빠", "엄마", "아버지", "어머니", "할아버지", "할머니",
];

/// Words by which a line states its own speaker ('I'), in Japanese, Chinese and Korean.
const FIRST_PERSON_SOURCE: &[&str] = &[
    "私", "わたし", "あたし", "僕", "ぼく", "俺", "おれ", "我", "咱", "나는", "내가", "제가", "저는",
    "난",
];

/// Whether the line is written in Japanese: it has hiragana or katakana.
fn is_japanese(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(c, '\u{3041}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}'))
}

/// Whether the line is written in Korean: it has hangul.
fn is_korean(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(c, '\u{ac00}'..='\u{d7af}' | '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}'))
}

/// Whether the line is written in Chinese: han characters and no kana or hangul.
fn is_chinese(text: &str) -> bool {
    !is_japanese(text)
        && !is_korean(text)
        && text
            .chars()
            .any(|c| matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3400}'..='\u{4dbf}'))
}

/// Whether `cue` stands in `text` at the start of a word (not after a hangul syllable).
fn has_word_start(text: &str, cue: &str) -> bool {
    text.match_indices(cue).any(|(at, _)| {
        !text[..at]
            .chars()
            .next_back()
            .is_some_and(|c| matches!(c, '\u{ac00}'..='\u{d7af}'))
    })
}

/// Whether the source line has one of the subject cues of its language. `None` when the
/// language is not one of the three the cue lists are written for: such a line is not judged.
fn source_has_subject_cue(source: &str, names: &[String]) -> Option<bool> {
    let by_name = names
        .iter()
        .any(|name| !name.is_empty() && source.contains(name.as_str()));
    let by_cue = if is_japanese(source) {
        SUBJECT_CUES.iter().any(|cue| source.contains(cue))
    } else if is_korean(source) {
        KOREAN_SUBJECT_CUES
            .iter()
            .any(|cue| has_word_start(source, cue))
    } else if is_chinese(source) {
        CHINESE_SUBJECT_CUES.iter().any(|cue| source.contains(cue))
    } else {
        return None;
    };
    Some(by_cue || by_name)
}

/// Whether a Vietnamese line opens with one of `words` as a whole word. 'Cô ơi' and 'Anh, ...'
/// call someone; they do not make a subject.
fn opens_with_word(lead: &str, words: &[&str]) -> bool {
    words.iter().any(|word| {
        lead.strip_prefix(word).is_some_and(|rest| {
            let whole_word = rest.chars().next().is_none_or(|c| !c.is_alphabetic());
            let call = rest.starts_with(',') || rest.trim_start().starts_with("ơi");
            whole_word && !call
        })
    })
}

/// Whether a clause of the Vietnamese text (cut at . … , ! ? ; :) opens with 'con' or 'cháu'
/// as a subject, so also after an interjection ('Này... con đi vứt rác đây').
fn clause_opens_with_kin_word(text: &str) -> bool {
    text.split_inclusive(['.', '…', ',', '!', '?', ';', ':', '—'])
        .any(|clause| {
            let clause = clause
                .trim_start_matches(|c: char| !c.is_alphabetic())
                .to_lowercase();
            opens_with_word(&clause, &["con", "cháu"])
        })
}

/// Whether a Vietnamese translation is wrong about the subject of its Japanese, Chinese or
/// Korean source line: it opens with a subject the source does not have (the model invented
/// it), or it makes the speaker call himself 'con' or 'cháu' while nothing in the line shows a
/// child or a family title. A line whose source has a pronoun, an honorific, a family title,
/// or one of the names in `names` is never reported for the first reason, because a subject
/// may be right there. Lines in other languages are never judged: the word lists are not
/// written for them.
pub(crate) fn invented_subject(source: &str, translation: &str, names: &[String]) -> bool {
    let Some(has_cue) = source_has_subject_cue(source, names) else {
        return false;
    };
    let lead = translation
        .trim_start_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    // 'Con đi vứt rác đây' for 我去扔垃圾了: the speaker is not the listener's child.
    if clause_opens_with_kin_word(translation)
        && FIRST_PERSON_SOURCE.iter().any(|word| source.contains(word))
        && !KIN_CUES.iter().any(|cue| source.contains(cue))
    {
        return true;
    }
    if !opens_with_word(&lead, &VIETNAMESE_SUBJECTS) {
        return false;
    }
    !has_cue
}

pub(crate) fn translations(
    provider: &str,
    text: &str,
    source_segments: &[String],
) -> anyhow::Result<Vec<String>> {
    parse_translations(provider, text, source_segments).map(|(translations, _)| translations)
}

/// Parses a model response and also reports which segment indices the model never
/// returned. Those entries still hold their source text in the first element.
pub(crate) fn parse_translations(
    provider: &str,
    text: &str,
    source_segments: &[String],
) -> anyhow::Result<(Vec<String>, Vec<usize>)> {
    let output = serde_json::from_str::<TranslationOutput>(text).with_context(|| {
        InvalidTranslationOutput {
            message: format!(
                "{provider} returned invalid translation JSON for {} segments; response was: {}",
                source_segments.len(),
                snippet(text),
            ),
            response: text.to_owned(),
        }
    })?;
    let mut translations = source_segments.to_vec();
    let mut translated = vec![false; source_segments.len()];

    for translation in output.translations {
        if translation.id < translations.len() && !translated[translation.id] {
            translations[translation.id] = translation.text;
            translated[translation.id] = true;
        }
    }

    let missing = translated
        .iter()
        .enumerate()
        .filter_map(|(index, done)| (!done).then_some(index))
        .collect();
    Ok((translations, missing))
}

/// Context attached to a response that is not valid translation JSON. It keeps the raw
/// response so callers can still recover the segments written before the model was cut
/// off (typically by a repetition loop that ran into the token limit).
#[derive(Debug)]
pub(crate) struct InvalidTranslationOutput {
    message: String,
    pub(crate) response: String,
}

impl std::fmt::Display for InvalidTranslationOutput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// Reads whatever complete `{"id", "text"}` objects a truncated or malformed response
/// holds. Returns the translations (source text for anything not recovered) and the
/// indices that were not recovered. Never fails: an unusable response recovers nothing.
pub(crate) fn salvage_translations(
    text: &str,
    source_segments: &[String],
) -> (Vec<String>, Vec<usize>) {
    let mut translations = source_segments.to_vec();
    let mut translated = vec![false; source_segments.len()];

    let array = text
        .find("\"translations\"")
        .and_then(|key| text[key..].find('[').map(|offset| key + offset + 1));
    if let Some(start) = array {
        let mut rest = &text[start..];
        loop {
            rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
            if !rest.starts_with('{') {
                break;
            }
            let mut stream =
                serde_json::Deserializer::from_str(rest).into_iter::<TranslationOutputSegment>();
            let Some(Ok(segment)) = stream.next() else {
                break;
            };
            let consumed = stream.byte_offset();
            if segment.id < translations.len() && !translated[segment.id] {
                translations[segment.id] = segment.text;
                translated[segment.id] = true;
            }
            rest = &rest[consumed..];
        }
    }

    let missing = translated
        .iter()
        .enumerate()
        .filter_map(|(index, done)| (!done).then_some(index))
        .collect();
    (translations, missing)
}

#[derive(Serialize)]
struct GlossaryInput<'a> {
    glossary: &'a [GlossaryEntry],
    lines: &'a [String],
}

#[derive(Deserialize)]
struct GlossaryOutput {
    entries: Vec<GlossaryEntry>,
}

/// Whether the glossary model also writes character profiles and address pairs. Both are
/// off: they were written from OCR text alone (no speakers, no images) and were often wrong
/// or ignored, so the translation model decides pronouns itself while it looks at the pages.
/// The code stays so that they can be switched on again.
pub(crate) const PROFILES: bool = false;

const PROFILE_KINDS: &str = indoc! {"
    - character: `source` is the bare name as it appears in the lines, without honorifics and never a pronoun, with one entry per character even when the lines write or call the name in several ways (for a recurring character without a name, a short description such as the regular customer); `target` a short profile: gender, age (the exact number when the work states it, otherwise rough), role, relationship to the other main characters, and own manner of speaking (formal, casual, rough, childish, archaic, ...) including whether they speak politely or plainly to strangers and to the other main characters, and the first-person pronoun they use. Put the manner of speaking and the pronoun first.
    - address: how one character addresses another. `source` is \"Speaker -> Listener\" with the names used in the lines (or a short description for an unnamed recurring character), `target` is the pair of words the speaker uses for themselves and for the listener, chosen from their relationship, age gap, rank, and tone (for Vietnamese, for example \"tôi - cô\", \"anh - em\", \"tớ - cậu\", or \"tao - mày\"; do not give everyone the same pair). Formality decides first: people who speak politely to each other get a formal pair, close people a familiar one."};

/// System and user prompts that ask a model for the new glossary entries of a stretch of the
/// work, from its source lines alone.
pub(crate) fn glossary_prompts(
    target: Language,
    glossary: &[GlossaryEntry],
    lines: &[String],
) -> anyhow::Result<(String, String)> {
    let input = GlossaryInput {
        glossary,
        lines,
    };
    let user = serde_json::to_string(&input).context("failed to serialize glossary input")?;
    let system = format!(
        indoc! {"
            You maintain the glossary of a manga that is being translated into {target}.
            The translator will follow your glossary exactly on every page, so you decide the renderings.

            You receive the current glossary and the source lines of a stretch of the work (OCR text in reading order, page after page).
            Return only NEW entries:
            - name: a character, place, organization, or title seen in the lines and the {target} rendering to use for it. Every named character gets a name entry, written without honorifics, so that the name is spelled the same way on every page.
            - term: a recurring term, skill, technique, or item and the rendering to use for it. Leave sound effects out, because the translator renders them on each page, and never romanize anything.{profile_kinds}
            - style: `source` is exactly work, `target` one short note on genre, setting, and overall register. At most one, and only if the glossary has none yet.

            Rules:
            - Choose natural renderings that will still fit the rest of the work.
            - Be exhaustive: list every named character, place, organization, title, and recurring term in the lines.{exhaustive_tail}
            - Skip entries already in the glossary you were given and anything that does not appear in these lines. Never list the same character again under another spelling, honorific, or pronoun.
            - Write `kind` as exactly {kind_list}.
            - At most 20 entries, every string short.
            - Return an empty `entries` array when there is nothing new.
        "},
        target = target,
        profile_kinds = if PROFILES {
            format!("\n{PROFILE_KINDS}")
        } else {
            String::new()
        },
        exhaustive_tail = if PROFILES {
            " Also list every character who speaks, and every pair of speaking characters whose way of addressing each other you can tell. Write the character entries before the address entries."
        } else {
            ""
        },
        kind_list = if PROFILES {
            "style, address, character, name, or term"
        } else {
            "style, name, or term"
        },
    )
    .trim_end()
    .to_owned();
    Ok((system, user))
}

/// Only Vietnamese has the many ways of saying "I" and "you" that must be fixed per pair of
/// characters before the translation starts.
pub(crate) fn decides_address(target: Language) -> bool {
    target == Language::Vietnamese
}

/// The prompts of the pass that decides how the characters address each other. It reads the
/// character profiles the first pass wrote (ages, genders, relationships), not the raw lines,
/// because a line of OCR text does not say who speaks it.
pub(crate) fn address_prompts(
    target: Language,
    characters: &[GlossaryEntry],
) -> anyhow::Result<(String, String)> {
    let input = json!({
        "characters": characters
            .iter()
            .map(|entry| json!({ "name": entry.source, "profile": entry.target }))
            .collect::<Vec<_>>(),
    });
    let user = serde_json::to_string(&input).context("failed to serialize address input")?;
    let system = format!(
        indoc! {"
            You decide how the characters of a manga address each other when it is translated into {target}.
            The translator will follow your choices exactly on every page.

            You receive the characters of the work with their profiles (gender, age, role, relationships).
            Return `address` entries, one for each direction of every pair of characters who talk to each other:
            - `kind` is exactly address.
            - `source` is \"Speaker -> Listener\" with the character names exactly as given.
            - `target` is the pair of words the speaker uses for themselves and for the listener in {target} (for Vietnamese, for example \"tôi - cô\", \"anh - em\", \"tớ - cậu\", \"tao - mày\", \"em - chị\").

            Rules:
            - Formality decides first, then age gap, gender, rank, relationship, and tone. People who speak politely to each other (strangers, colleagues, a customer and a worker, a junior and a senior) get a formal pair (for Vietnamese 'tôi - cô', 'tôi - anh', 'em - anh'); close people (family, couples, old friends) get a familiar pair. Do not give everyone the same pair, and do not use 'anh - em' for people who are not close.
            - The two directions of a pair need not mirror each other.
            - Use only characters from the list. Skip a pair when the profiles say nothing about how the two relate, or give neither an age nor how formally they speak: leave it out rather than guess.
            - At most 20 entries, every string short.
            - Return an empty `entries` array when no pair can be decided.
        "},
        target = target,
    )
    .trim_end()
    .to_owned();
    Ok((system, user))
}

pub(crate) fn glossary_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "entries": {
                "type": "array",
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string" },
                        "source": { "type": "string" },
                        "target": { "type": "string" }
                    },
                    "required": ["kind", "source", "target"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["entries"],
        "additionalProperties": false
    })
}

/// Reads the glossary entries of a response, keeping the complete ones when it was cut off.
pub(crate) fn parse_glossary(text: &str) -> Vec<GlossaryEntry> {
    if let Ok(output) = serde_json::from_str::<GlossaryOutput>(text) {
        return output.entries;
    }
    let mut entries = Vec::new();
    let array = text
        .find("\"entries\"")
        .and_then(|key| text[key..].find('[').map(|offset| key + offset + 1));
    if let Some(start) = array {
        let mut rest = &text[start..];
        loop {
            rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
            if !rest.starts_with('{') {
                break;
            }
            let mut stream =
                serde_json::Deserializer::from_str(rest).into_iter::<GlossaryEntry>();
            let Some(Ok(entry)) = stream.next() else {
                break;
            };
            let consumed = stream.byte_offset();
            entries.push(entry);
            rest = &rest[consumed..];
        }
    }
    entries
}

/// The glossary as a block for the translation prompt.
pub(crate) fn render_glossary(entries: &[GlossaryEntry]) -> String {
    let mut block = String::from(
        "Glossary (established earlier in this work; always use exactly these renderings):",
    );
    for entry in entries {
        let _ = write!(
            block,
            "\n- {}: {} = {}",
            entry.kind, entry.source, entry.target
        );
    }
    block
}

/// Keeps a model response readable in a log line without truncating so hard
/// that the shape of the failure is lost.
///
/// Responses are usually pretty-printed, so line breaks and other control
/// characters are escaped rather than passed through: the snippet is formatted
/// into an error context, and one failure should stay one line.
pub(crate) fn snippet(text: &str) -> String {
    const LIMIT: usize = 2000;
    let trimmed = text.trim();
    let (visible, elided) = match trimmed.char_indices().nth(LIMIT) {
        Some((end, _)) => (&trimmed[..end], true),
        None => (trimmed, false),
    };

    let mut output = String::with_capacity(visible.len());
    for character in visible.chars() {
        match character {
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control.is_control() => {
                let _ = write!(output, "\\u{{{:04x}}}", control as u32);
            }
            character => output.push(character),
        }
    }
    if elided {
        let _ = write!(output, "… ({} bytes total)", trimmed.len());
    }
    output
}

#[cfg(test)]
pub(crate) fn output_schema(expected: usize) -> Value {
    output_schema_with_summary(expected, false)
}

/// The schema of the translations; with `summary`, the object also holds a `summary` string
/// after them, so that the model writes it knowing what it has just translated.
pub(crate) fn output_schema_with_summary(expected: usize, summary: bool) -> Value {
    let mut properties = serde_json::Map::new();
    properties.insert(
        "id".to_owned(),
        json!({
            "type": "integer",
            "minimum": 0,
            "maximum": expected.saturating_sub(1),
            "description": "The ID copied from the corresponding input segment."
        }),
    );
    let mut required = vec![json!("id")];
    properties.insert(
        "text".to_owned(),
        json!({
            "type": "string",
            "description": "The translation of the input segment with this ID."
        }),
    );
    required.push(json!("text"));
    let mut root = serde_json::Map::new();
    root.insert(
        "translations".to_owned(),
        json!({
            "type": "array",
            "minItems": expected,
            "maxItems": expected,
            "items": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false
            }
        }),
    );
    let mut root_required = vec![json!("translations")];
    if summary {
        root.insert(
            "summary".to_owned(),
            json!({
                "type": "string",
                "description": "The summary of the whole work so far, updated with these pages."
            }),
        );
        root_required.push(json!("summary"));
    }
    json!({
        "type": "object",
        "properties": root,
        "required": root_required,
        "additionalProperties": false
    })
}

/// The schema a cloud model answers `request` with: the translations, then the summary of the
/// work and the words of address when the request asks for them.
pub(crate) fn schema_for(request: &TranslationRequest) -> Value {
    let mut schema =
        output_schema_with_summary(request.segments.len(), request.summarize.is_some());
    if request.summarize.is_some() && request.lists_address {
        schema["properties"]["address"] = address_book::schema();
        if let Some(required) = schema["required"].as_array_mut() {
            required.push(json!("address"));
        }
    }
    if request.wants_characters() {
        schema["properties"]["characters"] = character_book::schema();
        if let Some(required) = schema["required"].as_array_mut() {
            required.push(json!("characters"));
        }
    }
    schema
}

/// The translations of a cloud model's answer to `request`. The summary and the words of
/// address it wrote beside them are kept in the request.
pub(crate) fn read_answer(
    provider: &str,
    text: &str,
    request: &TranslationRequest,
) -> anyhow::Result<Vec<String>> {
    let translated = translations(provider, text, &request.segments)?;
    if request.summarize.is_some()
        && let Some(answer) = crate::analysis::json_object(text)
            .and_then(|object| serde_json::from_str::<Value>(object).ok())
        && let Some(summary) = answer
            .get("summary")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|summary| !summary.is_empty())
        && let Ok(mut written) = request.written.lock()
    {
        let characters = if request.wants_characters() {
            character_book::sightings(&answer)
        } else {
            Vec::new()
        };
        *written = Some(Written {
            characters,
            summary: summary.to_owned(),
            address: address_book::rows(&answer),
        });
    }
    Ok(translated)
}

/// The `summary` a response holds, even when the response was cut off inside it. The summary
/// comes after the translations, so a cut response may have none.
pub(crate) fn parse_summary(text: &str) -> Option<String> {
    let at = text.rfind("\"summary\"")?;
    let rest = text[at + "\"summary\"".len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start()
        .strip_prefix('"')?;
    let mut summary = String::new();
    let mut chars = rest.chars();
    while let Some(character) = chars.next() {
        match character {
            '"' => break,
            '\\' => match chars.next()? {
                'n' | 't' | 'r' => summary.push(' '),
                'u' => {
                    let code: String = chars.by_ref().take(4).collect();
                    summary.push(
                        u32::from_str_radix(&code, 16)
                            .ok()
                            .and_then(char::from_u32)
                            .unwrap_or(' '),
                    );
                }
                other => summary.push(other),
            },
            other => summary.push(other),
        }
    }
    let summary = summary.trim();
    (!summary.is_empty()).then(|| summary.to_owned())
}

/// The instructions that stay the same from page to page of a run. They come first in the
/// system prompt, so the model reads them once and reuses them for the next pages.
fn translation_rules(request: &TranslationRequest) -> String {
    let source = request
        .source_language
        .map(|language| language.to_string())
        .unwrap_or_else(|| "the detected source language".to_owned());
    let mut prompt = format!(
        indoc! {"
            You are a professional manga translator. Translate every segment from {source} into natural {target}.
            - Say what a native speaker would say in that situation: keep all of the meaning, voice, emotion, emphasis, profanity and explicit content; add nothing, drop nothing, soften nothing, never translate word for word. Keep it short enough for the balloon.
            - Each segment is in the language it is actually written in; the source named above is only the default. Localize idioms, wordplay and sound effects.
            - Read the segments in order as one scene. A sentence split over two segments reads as one sentence, and its subject appears only where the source states it.
            - For each segment work out who speaks to whom and whether it is speech, narration or thought. A character keeps one name, pronouns and manner of speaking unless the relationship or mood clearly changes. A thought or monologue belongs to a character too: keep their own first-person word, in a plain inward voice.
            - Render names, places, skills and terms the same way every time, following the glossary and context. Take relationships, age and rank only from what the lines or the pictures clearly show.
            - Return only a JSON object whose `translations` array has one `id` and `text` per input segment. Copy every input ID exactly once; never merge or split segments. Each `text` is only {target}: no source text, notes or alternatives.
        "},
        source = source,
        target = request.target_language,
    )
    .trim_end()
    .to_owned();

    if let Some(guide) = address_guide::guide(request.target_language) {
        let _ = write!(
            prompt,
            "\n\n{target} address and register:\n- Choose pronouns, honorifics and speech level from who speaks to whom, their age, rank and closeness, keeping the politeness the source shows. Keep each direction (A to B) the same until the relationship or mood clearly changes. Never guess a sex nothing shows.\n- {guide}",
            target = request.target_language,
        );
    }

    if request.target_language == Language::Vietnamese {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Vietnamese address and subject consistency:
            - NEVER add a subject, pronoun or name the source line does not contain (行くよ, 갈게 = 'Đi đây', not 'Anh đi đây'; ごめんね = 'Xin lỗi nhé'). If a sentence needs one, rephrase it. A stated first person (I, 私, 我, 나) is the speaker, never the listener.
            - Decide speaker and listener from the balloon tail, the story and the way of talking; match each person's gender. Never fall back on one pair for everybody ('tôi - cậu', 'anh - em' included).
            - A glossary 'Speaker -> Listener = pair' applies in that direction only. Otherwise keep the words the context and earlier lines already use for that speaker and listener.
            - A new pair comes from, in this order: (1) politeness: polite adults, strangers, colleagues and customers use 'tôi - cô/anh/chị' or 'em - anh/chị' with ạ, vâng, xin; family, friends and equals speaking plainly use 'anh - em', 'chị - em', 'tớ - cậu', 'tao - mày'. (2) age and rank clearly shown: younger to older 'anh/chị' ('chú/bác/cô/dì' if much older), older to clearly younger 'em/cháu', same age 'cậu/bạn/tớ/mình'. An older speaker calls himself 'tôi' (or 'bác', 'chú', 'ông', 'lão') to a younger stranger or worker; 'con', 'cháu', 'em' are only for a speaker shown to be younger or family. (3) the source's pronouns, titles and honorifics. If nothing tells, use the name, 'bạn' or no pronoun.
            - Source cues. Speech shows gender and rank before looks do; hair, glasses, build and clothes never decide a gender that the speech shows. Japanese: です/ます polite, だ/よ plain; 俺 rough male, 僕 gentle male, 私 neutral, あたし casual female; お前/貴様 'mày'; さん/様 formal, ちゃん/くん familiar (a くん is not called 'anh'); おい, ぞ, ぜ, ～ろ/～しろ are blunt male speech (no 'nhé', 'nào', 'ạ'); わ, のよ, かしら, ～なさい soft or feminine. Korean: 합쇼체/해요체 polite, 반말 plain; 오빠/형/누나/언니 show age and sex. Chinese: 您 formal, 你 plain; 我 is a plain 'tôi'; 咱, 俺, 老子 rough; 老师, 先生, 哥, 姐 show rank and age.
            - Match the register to the setting that is clearly shown: modern everyday speech; historical East Asian or cultivation Sino-Vietnamese (ta - ngươi, tại hạ, thiếp - chàng, sư phụ, tiền bối, bệ hạ); Western fantasy ta - ngươi, tôi - ngài, điện hạ, tiểu thư, without huynh, muội, tại hạ.
            - 'chúng ta' includes the listener; 'chúng tôi', 'bọn anh', 'bọn em' do not.

            Vietnamese fidelity and naturalness:
            - Get the exact meaning first: check homographs and context (要る 'need', 居る 'be'; だめ! = 'Không được!'), keep who gives and who receives, and remember that ～がる reports another person's feeling.
            - Then use short spoken Vietnamese, with particles (nhé, nhỉ, mà, đấy, thôi, ạ) that fit the tone and politeness, and no calques. Sound effects become a short Vietnamese onomatopoeia or stay as they are, never romanized.
        "}.trim_end());
    }

    if let Some(cues) = address_guide::source_cues(
        request.target_language,
        request.source_language,
        &request.segments,
    ) {
        let _ = write!(prompt, "\n- Source cues, {cues}");
    }

    if request.has_notes() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Notes of the analysis:
            - The additional instructions hold notes by a vision model that saw the pages ('Notes on this page'). For a segment with a note, use exactly its speaker, listener and words ('calls self', 'calls the listener'): they win over your own reading, the rules above and a glossary pair. Decide yourself only for segments without a note.
            - The notes describe people by sex, age and look, not by name: match each description to a person (the glossary character entries link names to looks).
            - (speaker inferred) and (listener inferred) words still apply. For (speaker unknown) or (listener unknown), use the words given, name no sex, and drop the pronoun where the language allows.
            - 'refers to' says who a third-person pronoun or dropped subject stands for. A line 'to a group' uses the plural given. A thought is plain and short.
            - Tone and source cues set the register of the whole sentence. A word that differs from the usual one applies to that line only.
        "}.trim_end());
        prompt.push_str(if request.image.is_some() || !request.page_images.is_empty() {
            "\n- You see the page too: use it to check what looks wrong, never to change a pair the notes settled or to invent a speaker or listener."
        } else {
            "\n- The notes stand in for the picture, which you do not see: never invent a speaker or listener they do not name."
        });
    }

    let pages = request.page_images.len();
    if pages > 0 || request.image.is_some() {
        prompt.push_str("\n\nImage requirements:\n");
        if pages > 1 {
            let _ = write!(
                prompt,
                "{pages} consecutive original page images are attached in reading order (the first is page 1); each segment's `page` says which holds it, and a line may answer one from an earlier page.\n"
            );
        } else {
            prompt.push_str("The attached original page image shows the segments.\n");
        }
        let portraits = request.portraits().len();
        if portraits > 0 {
            let _ = write!(
                prompt,
                "The {portraits} images after the page images are portraits of known characters, not pages: `portrait` in the input's `characters` gives the number of each one among the attached images.\n"
            );
        }
        prompt.push_str("A number on a red outline is the id of the segment inside it: follow that balloon's tail to the speaker, but read the text from the input. Use the pictures for speaker, listener, gender, age, mood and unclear OCR. Translate only the supplied segments.");
    }
    if request.story.is_some() {
        prompt.push_str("\n\nStory so far:\n`story_so_far` summarizes what came before. It is context only, not to be translated: keep its names, terms and ways of address.");
    }
    if let Some(max_chars) = request.summarize {
        let _ = write!(
            prompt,
            "\n\nSummary:\nAfter `translations`, write `summary`: `story_so_far` (absent on the first pages) brought up to date with these pages, in {target}. Keep who the characters are, how they are related and address each other, where they are and what has happened, with the names and terms of your translations; invent nothing. Write at most {max_chars} characters (aim for about {aim}); shorten the oldest events first.",
            target = request.target_language,
            aim = max_chars * 9 / 10,
        );
        if request.lists_address {
            let text = if request.wants_characters() {
                address_book::request_text_with_ids(request.target_language)
            } else {
                address_book::request_text(request.target_language)
            };
            let _ = write!(
                prompt,
                "\n\nWords of address:\nAfter `summary`, write `address`. {text}"
            );
        }
        if request.wants_characters() {
            let _ = write!(
                prompt,
                "\n\nCharacters:\nAfter `address`, write `characters`. {}",
                character_book::request_text()
            );
        }
    }
    if request.has_drafts() {
        prompt.push_str("\n\nDrafts:\n- A `draft` is an earlier translation of its segment. It is a draft, not the answer: check it against the source, keep what is right and fix wrong meaning, names, words of address (the notes win) and unnatural wording.");
    }
    prompt
}

/// The part of the system prompt that does not change from page to page. The model reads it
/// once and reuses what it computed for the next pages (`Input::with_shared_prefix`).
pub(crate) fn stable_system(request: &TranslationRequest) -> String {
    translation_rules(request)
}

fn translation_system_prompt(request: &TranslationRequest) -> String {
    let mut prompt = translation_rules(request);

    if !request.context.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Context requirements:
            Use the supplied context to follow the story and to preserve terminology, character voice, pronouns, and dialogue continuity.
            Do not translate or return the context entries.
        "}.trim_end());
    }

    if let Some(instructions) = request
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|instructions| !instructions.is_empty())
    {
        prompt.push_str("\n\nAdditional instructions:\n");
        prompt.push_str(instructions);
    }
    prompt
}

#[derive(Serialize)]
struct TranslationInput<'a> {
    source_language: Option<Language>,
    target_language: Language,
    context: &'a [TranslationContext],
    /// The summary of the whole work translated before this request: context only.
    #[serde(skip_serializing_if = "Option::is_none")]
    story_so_far: Option<&'a str>,
    /// The characters known so far, for the model to recognise on the pages.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    characters: Vec<TranslationInputCharacter<'a>>,
    segments: Vec<TranslationInputSegment<'a>>,
}

#[derive(Serialize)]
struct TranslationInputCharacter<'a> {
    id: &'a str,
    name: &'a str,
    look: &'a str,
    /// The number of the attached image that is this character's portrait.
    #[serde(skip_serializing_if = "Option::is_none")]
    portrait: Option<usize>,
}

#[derive(Serialize)]
struct TranslationInputSegment<'a> {
    id: usize,
    text: &'a str,
    /// 1-based page of the segment when several pages are translated together.
    #[serde(skip_serializing_if = "Option::is_none")]
    page: Option<usize>,
    /// A first translation by a model that saw the page; a draft to improve.
    #[serde(skip_serializing_if = "Option::is_none")]
    draft: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
struct TranslationOutput {
    translations: Vec<TranslationOutputSegment>,
}

#[derive(Debug, Deserialize)]
struct TranslationOutputSegment {
    #[serde(deserialize_with = "deserialize_segment_id")]
    id: usize,
    /// "Speaker>Listener: pronoun pair", written before the text so the pronouns are decided
    /// first. `address::PairBook` keeps the pairs the translations confirm and locks them.
    #[serde(default)]
    speaker: Option<String>,
    text: String,
}

fn deserialize_segment_id<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum SegmentId {
        Number(usize),
        String(String),
    }

    match SegmentId::deserialize(deserializer)? {
        SegmentId::Number(id) => Ok(id),
        SegmentId::String(id) => id.trim().parse().map_err(de::Error::custom),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippet_keeps_a_response_on_one_line() {
        let flattened = snippet("{\n  \"translations\": [\n\t\"hello\"\n  ]\n}");

        assert!(!flattened.contains('\n'), "{flattened}");
        assert!(!flattened.contains('\t'), "{flattened}");
        assert_eq!(flattened, r#"{\n  "translations": [\n\t"hello"\n  ]\n}"#);
    }

    #[test]
    fn snippet_escapes_other_control_characters() {
        assert_eq!(snippet("before\u{7}after"), r"before\u{0007}after");
    }

    #[test]
    fn snippet_reports_the_length_it_elided() {
        let flattened = snippet(&"x".repeat(2_500));

        assert!(flattened.starts_with(&"x".repeat(2_000)));
        assert!(
            flattened.ends_with("\u{2026} (2500 bytes total)"),
            "{flattened}"
        );
    }

    #[test]
    fn parses_plain_json() {
        let source = ["one".to_owned(), "two".to_owned()];
        let response = r#"{"translations":[{"id":0,"text":"hello"},{"id":1,"text":"world"}]}"#;

        assert_eq!(
            translations("test", response, &source).unwrap(),
            ["hello", "world"]
        );
    }

    #[test]
    fn rejects_wrapped_and_malformed_json() {
        let source = ["one".to_owned(), "two".to_owned()];
        for response in [
            "```json\n{\"translations\":[{\"id\":0,\"text\":\"hello\"},{\"id\":1,\"text\":\"world\"}]}\n```",
            r#"{translations: [{id: 0, text: 'hello'}, {id: 1, text: 'world'},],}"#,
            r#"Here is the result: {"translations": [{"id": 0, "text": "hello"}, {"id": 1, "text": "world"},]}"#,
            "{\"translations\":[{\"id\":0,\"text\":\"hello\"},{\"id\":1,\"text\":\"world\"",
        ] {
            assert!(
                translations("test", response, &source).is_err(),
                "{response}"
            );
        }
    }

    #[test]
    fn parse_error_preserves_the_root_failure_and_response() {
        let source = ["one".to_owned()];
        let response = "{\n  \"translations\": [{\"id\": 0}]\n}";
        let error = format!(
            "{:#}",
            translations("test", response, &source).expect_err("missing text should fail")
        );

        assert!(error.contains("missing field `text`"), "{error}");
        assert!(
            error.contains(r#"response was: {\n  "translations": [{"id": 0}]\n}"#),
            "{error}"
        );
    }

    #[test]
    fn restores_input_order_from_ids() {
        let source = ["one".to_owned(), "two".to_owned()];
        let response = r#"{"translations":[{"id":1,"text":"world"},{"id":0,"text":"hello"}]}"#;
        assert_eq!(
            translations("test", response, &source).unwrap(),
            ["hello", "world"]
        );
    }

    #[test]
    fn tolerates_duplicate_missing_and_out_of_range_ids() {
        let source = ["one".to_owned(), "two".to_owned()];
        let short = r#"{"translations":[{"id":1,"text":"world"}]}"#;
        assert_eq!(
            translations("test", short, &source).unwrap(),
            ["one", "world"]
        );

        let response = concat!(
            r#"{"translations":["#,
            r#"{"id":0,"text":"hello"},"#,
            r#"{"id":0,"text":"duplicate"},"#,
            r#"{"id":9,"text":"extra"}"#,
            "]}"
        );
        assert_eq!(
            translations("test", response, &source).unwrap(),
            ["hello", "two"]
        );
    }

    #[test]
    fn prompt_payload_contains_ordered_context() {
        let request = TranslationRequest::new(["new"], Language::English)
            .with_context([TranslationContext::new("old", "previous")]);
        let (_, user) = prompts(&request).unwrap();
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["context"][0]["source"], "old");
        assert_eq!(input["context"][0]["translation"], "previous");
        assert_eq!(input["segments"][0]["id"], 0);
        assert_eq!(input["segments"][0]["text"], "new");
    }

    #[test]
    fn system_prompt_encodes_invariants_and_custom_instructions() {
        let request = TranslationRequest::new(["hello"], Language::Korean)
            .with_source_language(Language::Japanese)
            .with_instructions("Use informal speech.");
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("from Japanese into natural Korean"));
        assert!(prompt.contains("Copy every input ID exactly once"));
        assert!(prompt.contains("Use informal speech."));
    }

    #[test]
    fn schema_requires_the_expected_number_of_id_text_pairs() {
        let schema = output_schema(3);
        let translations = &schema["properties"]["translations"];
        assert_eq!(translations["minItems"], 3);
        assert_eq!(translations["maxItems"], 3);
        assert_eq!(translations["items"]["properties"]["id"]["minimum"], 0);
        assert_eq!(translations["items"]["properties"]["id"]["maximum"], 2);
        assert_eq!(translations["items"]["additionalProperties"], false);
        assert_eq!(schema["additionalProperties"], false);
    }

    #[test]
    fn empty_custom_instructions_are_ignored() {
        let request = TranslationRequest::new(["hello"], Language::English).with_instructions("  ");
        assert!(!translation_system_prompt(&request).contains("Additional instructions"));
    }

    #[test]
    fn one_answer_holds_translations_summary_and_words_of_address() {
        let mut request =
            TranslationRequest::new(["a"], Language::Vietnamese).with_summary(1000);
        request.lists_address = true;
        let schema = schema_for(&request);
        assert_eq!(schema["required"], json!(["translations", "summary", "address"]));
        assert!(translation_system_prompt(&request).contains("write `address`"));

        let answer = r#"{"translations":[{"id":0,"text":"A"}],"summary":"S","address":[{"speaker":"X","listener":"Y","self":"anh","you":"em","changed":false}]}"#;
        assert_eq!(read_answer("test", answer, &request).unwrap(), ["A"]);
        let written = request.written.lock().unwrap().take().unwrap();
        assert_eq!(written.summary, "S");
        assert_eq!(written.address.len(), 1);

        let only = r#"{"translations":[{"id":0,"text":"A"}]}"#;
        assert_eq!(read_answer("test", only, &request).unwrap(), ["A"]);
        assert!(request.written.lock().unwrap().is_none());
        assert!(request.retry(&[0]).summarize.is_some());
    }

    #[test]
    fn a_request_carries_the_address_guide_of_its_own_language_only() {
        let system = |language| translation_system_prompt(&TranslationRequest::new(["a"], language));
        let korean = system(Language::Korean);
        assert!(korean.contains("Korean address and register") && korean.contains("해요체"));
        assert!(!korean.contains("Vietnamese") && !korean.contains("タメ口"));
        assert!(system(Language::French).contains("Vous to strangers"));
        let vietnamese = system(Language::Vietnamese);
        assert!(vietnamese.contains("Vietnamese address and subject consistency"));
        assert!(!vietnamese.contains("address and register:"));
    }

    #[test]
    fn context_is_reference_only() {
        let request = TranslationRequest::new(["Where is she?"], Language::Japanese)
            .with_context([TranslationContext::new("I saw Alice.", "アリスを見た。")]);
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("dialogue continuity"));
        assert!(prompt.contains("Do not translate or return the context"));
    }

    #[test]
    fn image_context_does_not_expand_the_translation_scope() {
        let request = TranslationRequest::new(["text"], Language::English)
            .with_image(std::sync::Arc::new(image::DynamicImage::new_rgb8(1, 1)));
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("attached original page image"));
        assert!(prompt.contains("Translate only the supplied segments"));
    }

    #[test]
    fn salvage_keeps_complete_segments_from_a_truncated_response() {
        let sources = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let text = r#"{"translations":[{"id":0,"text":"Xin chào"},{"id":1,"text":"lặp lặp lặp lặp"#;

        let (translations, missing) = salvage_translations(text, &sources);

        assert_eq!(translations, ["Xin chào", "b", "c"]);
        assert_eq!(missing, [1, 2]);
    }

    #[test]
    fn salvage_recovers_nothing_from_unusable_text() {
        let sources = vec!["a".to_owned(), "b".to_owned()];
        for text in ["", "not json", r#"{"translations":"#, r#"{"translations":[{"id":0"#] {
            let (translations, missing) = salvage_translations(text, &sources);
            assert_eq!(translations, ["a", "b"], "{text}");
            assert_eq!(missing, [0, 1], "{text}");
        }
    }

    #[test]
    fn invalid_output_keeps_the_raw_response() {
        let sources = vec!["a".to_owned()];
        let response = r#"{"translations":[{"id":0,"text":"cut"#;
        let error = translations("test", response, &sources).unwrap_err();
        let invalid = error
            .downcast_ref::<InvalidTranslationOutput>()
            .expect("typed context");
        assert_eq!(invalid.response, response);
    }

    #[test]
    fn glossary_output_is_parsed_even_when_truncated() {
        let entry = |kind: &str, source: &str, target: &str| GlossaryEntry {
            kind: kind.to_owned(),
            source: source.to_owned(),
            target: target.to_owned(),
        };
        let full = r#"{"entries":[{"kind":"name","source":"田中","target":"Tanaka"}]}"#;
        assert_eq!(parse_glossary(full), [entry("name", "田中", "Tanaka")]);
        let cut = r#"{"entries":[{"kind":"name","source":"田中","target":"Tanaka"},{"kind":"term","source":"霊力","target":"linh"#;
        assert_eq!(parse_glossary(cut), [entry("name", "田中", "Tanaka")]);
        assert!(parse_glossary("garbage").is_empty());
        assert!(parse_glossary(r#"{"entries":[]}"#).is_empty());
    }

    #[test]
    fn glossary_is_rendered_one_entry_per_line() {
        let entries = vec![
            GlossaryEntry {
                kind: "name".to_owned(),
                source: "田中".to_owned(),
                target: "Tanaka".to_owned(),
            },
            GlossaryEntry {
                kind: "term".to_owned(),
                source: "霊力".to_owned(),
                target: "linh lực".to_owned(),
            },
            GlossaryEntry {
                kind: "address".to_owned(),
                source: "田中 -> 鈴木".to_owned(),
                target: "tớ - cậu".to_owned(),
            },
        ];
        let block = render_glossary(&entries);
        assert!(block.starts_with("Glossary"));
        assert!(block.contains("\n- name: 田中 = Tanaka"));
        assert!(block.contains("\n- term: 霊力 = linh lực"));
        assert!(block.contains("\n- address: 田中 -> 鈴木 = tớ - cậu"));
    }

    #[test]
    fn vietnamese_prompts_carry_address_consistency_rules() {
        let vietnamese =
            translation_system_prompt(&TranslationRequest::new(["a"], Language::Vietnamese));
        assert!(vietnamese.contains("Vietnamese address and subject consistency"));
        assert!(vietnamese.contains("Vietnamese fidelity and naturalness"));
        let english = translation_system_prompt(&TranslationRequest::new(["a"], Language::English));
        assert!(!english.contains("Vietnamese address and subject consistency"));
    }

    #[test]
    fn parse_translations_reports_missing_and_duplicate_ids() {
        let sources = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let text = r#"{"translations":[{"id":0,"text":"A"},{"id":0,"text":"dup"},{"id":2,"text":"C"}]}"#;

        let (translations, missing) = parse_translations("test", text, &sources).unwrap();

        assert_eq!(translations, ["A", "b", "C"]);
        assert_eq!(missing, [1]);
    }

    #[test]
    fn the_address_pass_reads_character_profiles() {
        let characters = vec![GlossaryEntry {
            kind: "character".to_owned(),
            source: "田中".to_owned(),
            target: "Nam, 40 tuổi, chủ quán".to_owned(),
        }];
        let (system, user) = address_prompts(Language::Vietnamese, &characters).unwrap();
        assert!(system.contains("Speaker -> Listener"));
        assert!(system.contains("into Vietnamese"));
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["characters"][0]["name"], "田中");
        assert_eq!(input["characters"][0]["profile"], "Nam, 40 tuổi, chủ quán");
        assert!(decides_address(Language::Vietnamese));
        assert!(!decides_address(Language::English));
    }

    fn two_pages(language: Language) -> TranslationRequest {
        let blank = || std::sync::Arc::new(image::DynamicImage::new_rgb8(1, 1));
        TranslationRequest::new(["a", "b", "c"], language)
            .with_pages(vec![blank(), blank()], vec![0, 0, 1])
    }

    #[test]
    fn the_summary_is_written_after_the_translations_and_read_back() {
        let schema = output_schema_with_summary(2, true);
        let keys: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["translations", "summary"]);
        assert_eq!(schema["required"], json!(["translations", "summary"]));
        assert!(output_schema(2)["properties"].get("summary").is_none());

        let whole = r#"{"translations":[{"id":0,"text":"a"}],"summary":"Mai \"đi\" học.\nXong."}"#;
        assert_eq!(parse_summary(whole).as_deref(), Some("Mai \"đi\" học. Xong."));
        // Cut off inside the summary: what was written is kept.
        let cut = r#"{"translations":[{"id":0,"text":"a"}],"summary":"Mai đi"#;
        assert_eq!(parse_summary(cut).as_deref(), Some("Mai đi"));
        // Cut off before it, or never asked for: none.
        assert_eq!(parse_summary(r#"{"translations":[{"id":0,"te"#), None);
        assert_eq!(parse_summary(r#"{"translations":[],"summary":""}"#), None);
    }

    #[test]
    fn a_request_that_asks_for_the_summary_says_so_in_its_prompt() {
        let plain = TranslationRequest::new(["a"], Language::English);
        assert!(!prompts(&plain).unwrap().0.contains("`summary`"));
        let asked = plain.with_summary(3000);
        let (system, _) = prompts(&asked).unwrap();
        assert!(system.contains("at most 3000 characters (aim for about 2700"));
        // A retry of some lines does not ask again.
        assert!(asked.select(&[0]).summarize.is_none());
    }

    #[test]
    fn pages_translated_together_carry_their_page_and_images() {
        let request = two_pages(Language::Vietnamese);
        let (system, user) = prompts(&request).unwrap();
        assert!(system.contains("2 consecutive original page images"));
        assert!(system.contains("`page` says which holds it"));
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["segments"][0]["page"], 1);
        assert_eq!(input["segments"][2]["page"], 2);

        let single = TranslationRequest::new(["a"], Language::Vietnamese)
            .with_pages(vec![std::sync::Arc::new(image::DynamicImage::new_rgb8(1, 1))], vec![0]);
        let (_, user) = prompts(&single).unwrap();
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert!(input["segments"][0].get("page").is_none());
    }

    #[test]
    fn the_speaker_in_the_output_is_accepted_and_ignored() {
        let sources = vec!["a".to_owned(), "b".to_owned()];
        let text = r#"{"translations":[{"id":0,"speaker":"A -> B: em - anh","text":"A"},{"id":1,"text":"B"}]}"#;
        let (translations, missing) = parse_translations("test", text, &sources).unwrap();
        assert_eq!(translations, ["A", "B"]);
        assert!(missing.is_empty());
    }

    #[test]
    fn selecting_segments_keeps_their_pages() {
        let subset = two_pages(Language::Vietnamese).select(&[1, 2]);
        assert_eq!(subset.segments, ["b", "c"]);
        assert_eq!(subset.segment_pages, [0, 1]);
        assert_eq!(subset.page_images.len(), 2);
    }

    #[test]
    fn the_glossary_asks_for_names_and_terms_without_profiles() {
        let (system, _) =
            glossary_prompts(Language::Vietnamese, &[], &["a".to_owned()]).unwrap();
        assert!(!PROFILES);
        assert!(system.contains("- name:"));
        assert!(!system.contains("- character:"));
        assert!(!system.contains("- address:"));
        assert!(system.contains("style, name, or term"));
    }

    #[test]
    fn the_stable_instructions_come_first_in_the_system_prompt() {
        let mut request = two_pages(Language::Vietnamese);
        request.context = vec![TranslationContext {
            source: "a".to_owned(),
            translation: "b".to_owned(),
        }];
        request.instructions = Some("Glossary (x)".to_owned());
        let stable = stable_system(&request);
        let system = translation_system_prompt(&request);
        assert!(system.starts_with(&stable));
        assert!(system.len() > stable.len());
        assert!(!stable.contains("Context requirements"));
        assert!(!stable.contains("Additional instructions"));
    }

    #[test]
    fn a_subject_the_source_does_not_have_is_caught() {
        let none: [String; 0] = [];
        assert!(invented_subject("食べてるよ？", "Anh đang ăn đấy?", &none));
        assert!(invented_subject("何してるの", "Cậu đang làm gì đấy?", &none));
        assert!(invented_subject("お願い…", "Em xin anh…", &none));
        // No subject, a subject the source states, a form of address, or a name.
        assert!(!invented_subject("行くよ", "Đi nhé", &none));
        assert!(!invented_subject("私も…", "Em cũng…", &none));
        assert!(!invented_subject("鈴木くん、ありがとう", "Cậu giúp em nhiều quá", &none));
        assert!(!invented_subject("田中は寝てる…", "Anh đang ngủ…", &["田中".to_owned()]));
        // A call is not a subject, and a longer word is not a pronoun.
        assert!(!invented_subject("早く", "Cô ơi, nhanh lên", &none));
        assert!(!invented_subject("早く", "Anh, nhanh lên", &none));
        assert!(!invented_subject("来た", "Cảnh sát tới rồi", &none));
        assert!(!invented_subject("来た", "Tại sao lại thế", &none));
        // Chinese and Korean lines are judged the same way; other languages are not.
        assert!(invented_subject("走了", "Anh đi đây", &none));
        assert!(!invented_subject("我走了", "Anh đi đây", &none));
        assert!(invented_subject("갈게", "Anh đi đây", &none));
        assert!(!invented_subject("나 갈게", "Tôi đi đây", &none));
        assert!(!invented_subject("전 갈게요", "Tôi đi đây", &none));
        assert!(!invented_subject("I am going", "Anh đi đây", &none));
    }

    #[test]
    fn a_speaker_who_calls_himself_con_without_a_family_tie_is_caught() {
        let none: [String; 0] = [];
        // 我去扔垃圾了 said by an old man to a young one is not a child's line.
        assert!(invented_subject("喂…我去扔垃圾了", "Này... con đi vứt rác đây", &none));
        assert!(invented_subject("僕は行くよ", "Con đi đây", &none));
        assert!(invented_subject("저는 갈게요", "Cháu đi đây", &none));
        // A family title shows the tie.
        assert!(!invented_subject("爸，我走了", "Con đi đây, bố", &none));
        assert!(!invented_subject("お母さん、僕行くね", "Mẹ ơi, con đi nhé", &none));
        // The neutral word is fine.
        assert!(!invented_subject("喂…我去扔垃圾了", "Này... tôi đi vứt rác đây", &none));
    }

    #[test]
    fn korean_cues_count_only_at_the_start_of_a_word() {
        assert!(has_word_start("나 갈게", "나"));
        assert!(has_word_start("그래 나는 갈게", "나"));
        assert!(!has_word_start("밖으로나가", "나"));
        assert!(!has_word_start("사나이", "나"));
    }

    #[test]
    fn the_vietnamese_prompt_covers_gender_cues_elders_and_thoughts() {
        let prompt = translation_system_prompt(&TranslationRequest::new(["a"], Language::Vietnamese));
        assert!(prompt.contains("おい, ぞ, ぜ"));
        assert!(prompt.contains("hair, glasses, build and clothes never decide a gender"));
        assert!(prompt.contains("An older speaker calls himself 'tôi'"));
        assert!(prompt.contains("我 is a plain 'tôi'"));
        assert!(prompt.contains("～がる"));
        assert!(prompt.contains("A thought or monologue belongs to a character too"));
    }

    fn pair(speaker: &str, mine: &str) -> Option<crate::ExpectedPair> {
        Some(crate::ExpectedPair {
            speaker: speaker.to_owned(),
            listener: "Rio".to_owned(),
            mine: mine.to_owned(),
            yours: "em".to_owned(),
        })
    }

    #[test]
    fn a_page_with_notes_makes_the_model_follow_them() {
        let plain = TranslationRequest::new(["a", "b"], Language::Vietnamese);
        assert!(!plain.has_notes());
        assert!(!translation_rules(&plain).contains("Notes of the analysis"));

        let noted = plain
            .clone()
            .with_pairs(vec![pair("Sasaki", "anh"), None]);
        assert!(noted.has_notes());
        let rules = translation_rules(&noted);
        assert!(rules.contains("Notes of the analysis"));
        assert!(rules.contains("they win over your own reading"));
        assert!(rules.contains("describe people by sex, age and look, not by name"));
        assert!(rules.contains("A line 'to a group'"));
        assert!(rules.contains("(speaker unknown)"));
        assert!(rules.contains("set the register of the whole sentence"));
        // Another target language has no pronoun pairs to follow.
        let english = TranslationRequest::new(["a", "b"], Language::English)
            .with_pairs(vec![pair("Sasaki", "I"), None]);
        assert!(translation_rules(&english).contains("Notes of the analysis"));
    }

    #[test]
    fn pairs_of_the_wrong_length_are_ignored_and_a_subset_keeps_its_own() {
        let request = TranslationRequest::new(["a", "b", "c"], Language::Vietnamese);
        assert!(!request.clone().with_pairs(vec![None]).has_notes());
        let noted = request.with_pairs(vec![pair("A", "anh"), None, pair("C", "tôi")]);
        let subset = noted.select(&[2, 0]);
        assert_eq!(subset.pairs.len(), 2);
        assert_eq!(subset.pairs[0].as_ref().unwrap().speaker, "C");
        assert_eq!(subset.pairs[1].as_ref().unwrap().speaker, "A");
    }

    #[test]
    fn a_draft_goes_beside_its_segment_and_the_translator_is_told_to_improve_it() {
        let plain = TranslationRequest::new(["a", "b"], Language::Vietnamese);
        assert!(!translation_rules(&plain).contains("Drafts:"));
        let (_, user) = prompts(&plain).unwrap();
        assert!(!user.contains("draft"));

        let request = plain
            .clone()
            .with_drafts(vec!["Xin chào".to_owned(), String::new()]);
        assert!(request.has_drafts());
        let rules = translation_rules(&request);
        assert!(rules.contains("Drafts:") && rules.contains("It is a draft, not the answer"));
        assert!(rules.contains("the notes win"));
        let (_, user) = prompts(&request).unwrap();
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["segments"][0]["draft"], "Xin chào");
        assert!(input["segments"][1].get("draft").is_none(), "an empty draft is not sent");
        // Drafts of the wrong length, or all empty, are ignored.
        assert!(!plain.clone().with_drafts(vec!["x".to_owned()]).has_drafts());
        assert!(!plain.with_drafts(vec![String::new(), " ".to_owned()]).has_drafts());
        // A subset keeps the drafts of its own segments.
        let subset = request.select(&[1, 0]);
        assert_eq!(subset.drafts, ["", "Xin chào"]);
    }

    #[test]
    fn a_translator_that_sees_the_page_is_told_to_check_the_notes_against_it() {
        let noted = TranslationRequest::new(["a"], Language::Vietnamese)
            .with_pairs(vec![pair("Sasaki", "anh")]);
        let blind = translation_rules(&noted);
        assert!(blind.contains("The notes stand in for the picture, which you do not see"));
        let seeing = translation_rules(
            &noted.with_image(std::sync::Arc::new(image::DynamicImage::new_rgb8(4, 4))),
        );
        assert!(seeing.contains("You see the page too"));
        assert!(!seeing.contains("which you do not see"));
    }
}
