use std::fmt::Write;

use anyhow::Context;
use indoc::indoc;
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::{Value, json};

use crate::{GlossaryEntry, Language, TranslationContext, TranslationRequest};

pub(crate) fn prompts(request: &TranslationRequest) -> anyhow::Result<(String, String)> {
    let input = TranslationInput {
        source_language: request.source_language,
        target_language: request.target_language,
        context: &request.context,
        earlier_lines: request
            .earlier_lines
            .iter()
            .map(|line| EarlierLineInput {
                page: line.page + 1,
                text: &line.source,
                translation: &line.translation,
            })
            .collect(),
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

/// The speaker of every segment a response holds, as the model wrote it. Also reads what a
/// truncated response got as far as writing.
pub(crate) fn speakers(text: &str) -> Vec<String> {
    if let Ok(output) = serde_json::from_str::<TranslationOutput>(text) {
        return output
            .translations
            .into_iter()
            .filter_map(|segment| segment.speaker)
            .collect();
    }
    let mut speakers = Vec::new();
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
            speakers.extend(segment.speaker);
            rest = &rest[consumed..];
        }
    }
    speakers
}

/// The `(id, speaker)` of every segment a response holds that wrote a speaker. Also reads what a
/// truncated response got as far as writing.
pub(crate) fn speaker_entries(text: &str) -> Vec<(usize, String)> {
    if let Ok(output) = serde_json::from_str::<TranslationOutput>(text) {
        return output
            .translations
            .into_iter()
            .filter_map(|segment| {
                let id = segment.id;
                segment.speaker.map(|speaker| (id, speaker))
            })
            .collect();
    }
    let mut entries = Vec::new();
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
            let id = segment.id;
            entries.extend(segment.speaker.map(|speaker| (id, speaker)));
            rest = &rest[consumed..];
        }
    }
    entries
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

pub(crate) fn output_schema(expected: usize) -> Value {
    output_schema_with(expected, false)
}

/// The schema for the translations of `request`: with a `speaker` string before `text` when
/// the request asks the model to decide who speaks to whom first.
pub(crate) fn request_schema(request: &TranslationRequest) -> Value {
    output_schema_with(request.segments.len(), request.wants_speaker())
}

fn output_schema_with(expected: usize, speaker: bool) -> Value {
    // Built in this order on purpose: the model writes the properties in the order they are
    // listed, so the speaker is decided before the text.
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
    if speaker {
        properties.insert(
            "speaker".to_owned(),
            json!({
                "type": "string",
                "description": "Who speaks to whom and the pronoun pair, e.g. 'A>B: em - anh'; for a thought 'A>thought: mình' (the character and the first-person word); or 'narration'."
            }),
        );
        required.push(json!("speaker"));
    }
    properties.insert(
        "text".to_owned(),
        json!({
            "type": "string",
            "description": "The translation of the input segment with this ID."
        }),
    );
    required.push(json!("text"));
    json!({
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "minItems": expected,
                "maxItems": expected,
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": false
                }
            }
        },
        "required": ["translations"],
        "additionalProperties": false
    })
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
            You are a professional manga translator.

            Translation requirements:
            - Translate every input segment from {source} into natural {target}, the way a native speaker would say it in that situation: keep meaning, character voice, emotion (anger, shyness, sarcasm, teasing), emphasis, and sound effects; never invent or drop content, and never translate word for word.
            - A page may mix languages, and the source language named here is only the default: translate each segment from the language it is actually written in, and never force a segment into the language of its neighbours.
            - Localize idioms, slang, wordplay, and sound effects with an equivalent {target} expression, never literally, and keep the wording short enough for speech bubbles.
            - Read the segments in order as one scene and use the surrounding segments and any supplied context for continuity; never merge or split segments. A sentence split over consecutive segments (one line in two bubbles) must read as one natural sentence; the subject appears only in the segment where the source states it.
            - Write every `text` only in {target}: no source text, notes, explanations, or alternatives. Translate names, terms, and sound effects with natural {target} conventions and never repeat original-language text.

            Speakers and consistency:
            - For every segment work out who speaks to whom, and whether it is dialogue, narration, a monologue, or a thought; give it a fitting voice (spoken for dialogue, plainer and inward for monologue and thoughts). Speakers do not necessarily alternate.
            - The same character keeps the same name, pronouns, and manner of speaking (polite, rough, childish, archaic, ...) while the situation stays the same; change them only when the relationship or mood clearly changes.
            - A thought or monologue belongs to a character too: it keeps the first-person word that the character uses aloud (or the plain 'mình' for an inner voice), never a different one, and the voice stays inward and plain. Do not give every inner voice the same 'tôi'.
            - Render names, places, skills, and terms the same way every time, following the glossary and context.
            - Never decide that characters are lovers, relatives, or of a given age or rank from a name, a guess, or the text alone; take it only from what the lines or the image clearly show, and otherwise keep the wording neutral.

            Output requirements:
            - Each input segment has a numeric `id`.
            - Return only a JSON object whose `translations` array contains one object with `id` and translated `text` for every input segment.
            - Copy every input ID exactly once; order does not matter. Never merge, split, omit, duplicate, or add segments.
        "},
        source = source,
        target = request.target_language,
    )
    .trim_end()
    .to_owned();

    if request.target_language == Language::Vietnamese {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Vietnamese address and subject consistency:
            - NEVER add a subject, pronoun, or name that the source line does not contain, however much the Vietnamese sounds as if it needs one. Many languages (Japanese, Chinese, Korean) drop the subject, and Vietnamese can too, so translate only what is written: Japanese 行くよ and Korean 갈게 are 'Đi nhé' or 'Đi đây' (not 'Anh đi nhé'), and ごめんね is 'Xin lỗi nhé' (not 'Em xin lỗi nhé'). When a sentence is wrong without a subject, rephrase it without one instead of inventing one. A first-person word the source does state (I, 私, 我, 나) means the speaker, never the listener.
            - For every segment decide who speaks and who listens from the bubble tail in the image, the story, and the speaker's way of talking. The first-person word names the speaker and the second-person word the listener, each matching that person's gender. Never carry over the pronoun of the source language, and never fall back on one pair for everybody ('tôi - cậu' and 'anh - em' included).
            - A glossary address entry 'Speaker -> Listener = pair' was given for those two people in that direction only: use it there, and never reverse it for the other direction. Otherwise reuse the words that the context entries and the earlier lines already show for that person speaking to that listener, and decide a new pair only from the evidence below. Within a sentence refer to the speaker in one way only, and change a pair only when the relationship or mood clearly changes.
            - Evidence, strongest first. (1) Formality of the speech: polite speech between adults, strangers, colleagues, and customers and workers takes a formal pair ('tôi - cô', 'tôi - anh', 'tôi - chị', or 'em - anh', 'em - chị' for a clearly younger speaker); plain familiar speech between friends, family, and equals takes a close pair ('anh - em', 'chị - em', 'tớ - cậu', 'tao - mày'). A polite speaker keeps polite endings (ạ, vâng, xin, làm ơn) and never turns requests into 'đi', 'nhé', 'đấy'; teasing said politely stays polite. (2) Age and rank, only when the lines or the image clearly show them: a younger person calls an older man 'anh' ('chú', 'bác' when much older) and an older woman 'chị' ('cô', 'dì' when much older), an older person calls a clearly younger one 'em' or 'cháu', and people of the same age use 'cậu', 'bạn', 'tớ', 'mình'. Do not use 'anh - em' between adults who speak politely or are not close. An older speaker calls himself 'tôi' (or 'bác', 'chú', 'ông', 'lão' by age and manner) when talking to a younger stranger or a worker, and never 'con', 'cháu' or 'em': those are for a clearly younger speaker, or a child to a parent or an elder of the family, and only when the lines or the image show that tie. (3) The words of the source: its own pronouns, titles, and honorifics tell the relationship and the register.
            - Cues in the source language, for lines written in it. Gender and rank come first from how a person speaks, and only then from the drawing: hair, glasses, build and clothes never decide a gender that the speech shows. Japanese: です/ます polite versus だ/よ plain; 俺 rough male, 僕 gentler male, 私 neutral or polite (a woman or a man), あたし casual female; お前 and 貴様 rude ('mày'); さん and 様 formal, ちゃん and くん familiar (くん for a man means an equal or a younger one, so the speaker does not call him 'anh'). Sentence endings and exclamations: おい, ぞ, ぜ, だぜ, だろ, な (as a command), commands in ～ろ/～しろ/～やがる, and 俺 are rough male speech (a plain, blunt Vietnamese, never 'nào', 'nhé', 'ạ' or a soft 'đi nào'); わ, のよ, かしら, だわ, ～てね and ～なさい are feminine or soft speech; ね and よ alone are neutral. A line with 俺 is a man or a boy, even when the face is androgynous. Korean: 합쇼체 and 해요체 polite versus 반말 plain; 오빠, 형, 누나, 언니 are what a younger person calls an older one, so they show age and sex. Chinese: 您 formal versus 你 plain; 我 is a plain 'tôi' (or the speaker's own word by age and rank), never 'con' or 'em' unless the speaker is clearly a child or a junior; 咱, 俺 and 老子 are rough; 好的/好的呢 said to a senior is a polite acceptance ('vâng ạ', 'dạ'), 喂 is 'Này' or 'Ê'; titles such as 老师, 先生, 哥, 姐 show rank and age.
            - When neither formality nor age is known, use the name, 'bạn', or no pronoun; do not guess.
            - 'chúng ta' includes the listener; 'chúng tôi', 'bọn anh', 'bọn em' leave the listener out (we said to an outsider). Giving verbs keep their direction: the other does it for the speaker's side, the speaker does it for the other, or the speaker receives it.

            Vietnamese fidelity and naturalness:
            - First get the exact meaning right; never guess a different meaning. Check polite forms, homographs, and the sense in context (要る 'need' versus 居る 'be'; だめ! as an exclamation is 'Không được!', never 'hỏng rồi'; a verb that reports what another person feels (Japanese ～がる) is never the speaker's own feeling and never gets an object the source does not name; さみしがってる is 'đang buồn, đang cô đơn', never 'đang mong chờ').
            - Then say it as a Vietnamese speaker would: short spoken sentences, fitting sentence-final particles (nhé, nhỉ, mà, đấy, thôi, ạ) for tone and politeness, no calques.
            - Translate compound words by their real meaning, keep every phrase of the source, and use short standard labels (Tên thật, Tuổi, Nghề nghiệp) on profile pages.
            - Sound effects become a short Vietnamese onomatopoeia or stay as they are; never romanize them. Keep each line about as long as the source allows, so it fits the bubble.
        "}.trim_end());
    }

    if request.target_language == Language::Vietnamese && request.has_notes() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Notes of the analysis:
            - The additional instructions hold notes from a vision model that saw the pages (they start with 'Notes on this page'). They are authoritative for who speaks to whom and for the words of 'I' and 'you'. For every segment that has a note, use exactly its speaker, its listener and the words it gives ('calls self', 'calls the listener'): they win over your own reading of the story, over the evidence list above, and over a glossary address pair (a line whose note differs from the pair of its direction is an exception the note already holds).
            - Decide a pair yourself, from the evidence above, only for a segment that has no note. A thought keeps the word its note gives, or 'mình'.
            - The notes describe people by sex, age and look, not by name. Match each description to the person who speaks or listens, and decide the words from who that person is: their sex, their age, their rank and how close they are to the other. A name said inside a line is linked to a person through the character entries of the glossary (they hold the look). The same description is the same person in every segment of the page.
            - A note marked (speaker inferred) or (listener inferred) was worked out from the context, not seen: still use its words. A note marked (speaker unknown) or (listener unknown) has no known person: take the words the note gives, add no word that names a sex, and let the sentence go without a pronoun when Vietnamese allows it.
            - A note 'refers to' says who a third-person pronoun or a dropped subject of the segment (he, she, they, 他, 她) stands for: translate it as that person, called by the word the speaker uses for them. A note without it leaves the pronoun to you.
            - A line 'to a group' is said to several people: use the plural the note gives ('các em', 'các bạn', 'mọi người', 'các vị', 'bọn mày', ...) and the speaker's word for themselves toward them, in the register of the tone. A 'themself (a thought)' line is an inner voice: plain and short, in the speaker's own manner.
            - The tone and the source cues of a note set the register of the whole sentence, not only the pronouns: polite or formal tones take full polite forms (ạ, vâng, xin, làm ơn); rough, angry or contemptuous tones take blunt short words and no softening particles; tender, teasing or shy tones take soft particles (nhé, nhỉ, mà, đấy). A note that says it differs from their usual words is an exception for that line only: use its words there and go back to the usual ones in the next segment.
        "}.trim_end());
        prompt.push_str(if request.image.is_some() || !request.page_images.is_empty() {
            "\n- You see the page too. The notes were made by a model that read it with its panels and the whole story: use the picture to check what looks wrong, never to change a pair that the notes settled for the whole work, and never invent a speaker or a listener the notes do not allow."
        } else {
            "\n- The notes stand in for the picture, which you do not see: never invent a speaker or a listener they do not name."
        });
    }

    if request.wants_speaker() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Speaker field:
            - Each object has `id`, `speaker` and `text`, in that order. Fill `speaker` first, in a few words: 'Speaker>Listener: I-word - you-word' such as 'A>B: em - anh' where A and B are the two characters (or 'narration', or a thought, see below); use the name from the glossary or the context, or a short description such as 'khách hàng' when there is no name.
            - For a thought or monologue write 'Name>thought: I-word' with the character's name and the first-person word that the character uses aloud (or 'mình'), for example 'Rio>thought: mình'. Use plain 'narration' only for narration that no character thinks or says.
            - Then write `text` with exactly that pair, and keep the pair of the same Speaker>Listener that the context entries and the earlier lines already show, until the relationship clearly changes.
        "}.trim_end());
        if request.has_notes() {
            prompt.push_str("\n- A segment that has a note takes its speaker and its listener into `speaker` in two or three words each (their sex and age, as in 'young man>girl'), then its pair, word for word: 'young man>girl: anh - em'.");
        }
    }

    if request.page_images.len() > 1 {
        prompt.push_str("\n\n");
        prompt.push_str(&format!(
            indoc! {"
                Image requirements:
                {count} consecutive original page images are attached in reading order: the first image is page 1. Every input segment has a `page` number, and its text is on that page's image. The pages follow each other in the story, so a line can answer someone who spoke on an earlier page: read all the pages as one scene.
                The red outlines on the images are tagged with numbers: each number is the id of the segment whose text lies inside that outline (ids run on from page to page). Use the outline to find the segment's bubble and follow its tail to the speaker, and read the text itself from the input segments, not from the outlines.
                Use the images as visual context for who speaks and who listens, whether a bubble is speech, thought, or narration, the characters' gender, age, and mood, and for tone, layout, and ambiguous OCR.
                Translate only the supplied segments; do not add text seen in the images that is absent from the input segments.
            "},
            count = request.page_images.len(),
        ).trim_end());
        if request.earlier_pages > 0 {
            prompt.push_str(&format!(
                "\nThe first {earlier} images are earlier pages that are translated already. They are context only: they carry no outlines, their lines and the translations made for them are in `earlier_lines` (with their page), and none of them is to be translated again. Use them to follow the story and to keep every name, term and word of address as it was in those translations.",
                earlier = request.earlier_pages,
            ));
        }
    } else if request.image.is_some() || request.page_images.len() == 1 {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Image requirements:
            When the attached original page image shows red outlines tagged with numbers, each number is the id of the segment whose text lies inside that outline: use the outline to find the segment's bubble and follow its tail to the speaker, and read the text itself from the input segments, not from the outlines.
            Use the attached original page image as visual context for who speaks and who listens, whether a bubble is speech, thought, or narration, the characters' gender, age, and mood, and for tone, layout, and ambiguous OCR.
            Translate only the supplied segments; do not add text seen in the image that is absent from the input segments.
        "}.trim_end());
    }
    if request.has_drafts() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Drafts:
            - A segment may carry a `draft`: a first translation by a model that saw the page and read the whole story. It is a draft, not the answer. Translate every segment yourself from its source text and the picture, and keep of the draft only what is right.
            - Write the final translation the way a good translator of comics would: all of the meaning of the source and nothing else, in words a native reader would say aloud, with the tone, the humour, the hesitation and the emphasis of the speaker, short enough for the balloon. Do not translate word for word, and do not bend the meaning to make it sound better.
            - Correct what is wrong in the draft: a mistranslated word, a lost nuance, a wrong name or term (the glossary decides), a word that does not suit the speaker, a word for 'I' or 'you' that is not the one of the notes (the notes win), a sentence that reads like a translation. A segment without a draft is translated the same way.
        "}.trim_end());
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
    /// Lines of earlier pages with their translations: context only, never to be translated.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    earlier_lines: Vec<EarlierLineInput<'a>>,
    segments: Vec<TranslationInputSegment<'a>>,
}

#[derive(Serialize)]
struct EarlierLineInput<'a> {
    /// 1-based page of the line among the attached images.
    page: usize,
    text: &'a str,
    translation: &'a str,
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
    fn earlier_pages_are_sent_as_context_and_never_as_segments() {
        let blank = || std::sync::Arc::new(image::DynamicImage::new_rgb8(1, 1));
        // The first image is an earlier page; the segments are on the two pages after it.
        let request = TranslationRequest::new(["a", "b"], Language::English)
            .with_pages(vec![blank(), blank(), blank()], vec![1, 2])
            .with_earlier_pages(
                1,
                vec![crate::EarlierLine {
                    page: 0,
                    source: "before".into(),
                    translation: "trước".into(),
                }],
            );
        let (system, user) = prompts(&request).unwrap();
        assert!(system.contains("The first 1 images are earlier pages"));
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["earlier_lines"][0]["page"], 1);
        assert_eq!(input["earlier_lines"][0]["translation"], "trước");
        assert_eq!(input["segments"].as_array().unwrap().len(), 2);
        assert_eq!(input["segments"][0]["page"], 2);
        // A request with no earlier page does not mention them.
        let plain = prompts(&two_pages(Language::English)).unwrap();
        assert!(!plain.1.contains("earlier_lines"));
        assert!(!plain.0.contains("earlier pages"));
    }

    #[test]
    fn pages_translated_together_carry_their_page_and_images() {
        let request = two_pages(Language::Vietnamese);
        let (system, user) = prompts(&request).unwrap();
        assert!(system.contains("2 consecutive original page images"));
        assert!(system.contains("Speaker field:"));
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
    fn the_speaker_is_written_between_the_id_and_the_text() {
        let schema = request_schema(&two_pages(Language::Vietnamese));
        let item = &schema["properties"]["translations"]["items"];
        assert_eq!(item["required"], serde_json::json!(["id", "speaker", "text"]));
        let keys: Vec<&String> = item["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys, ["id", "speaker", "text"]);

        let plain = request_schema(&two_pages(Language::English));
        let item = &plain["properties"]["translations"]["items"];
        assert_eq!(item["required"], serde_json::json!(["id", "text"]));
        let single = request_schema(&TranslationRequest::new(["a"], Language::Vietnamese));
        assert_eq!(single, output_schema(1));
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
    fn speakers_are_read_from_whole_and_cut_off_responses() {
        let whole = r#"{"translations":[{"id":0,"speaker":"A>B: em - anh","text":"A"},{"id":1,"speaker":"narration","text":"B"}]}"#;
        assert_eq!(speakers(whole), ["A>B: em - anh", "narration"]);
        let cut = r#"{"translations":[{"id":0,"speaker":"A>B: em - anh","text":"A"},{"id":1,"spea"#;
        assert_eq!(speakers(cut), ["A>B: em - anh"]);
        assert!(speakers("not json").is_empty());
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
        assert!(prompt.contains("さみしがってる"));
        assert!(prompt.contains("A thought or monologue belongs to a character too"));
        let mut request = two_pages(Language::Vietnamese);
        request.instructions = None;
        assert!(translation_system_prompt(&request).contains("Rio>thought: mình"));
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
    fn a_page_with_notes_makes_the_model_follow_them_and_write_its_speakers() {
        let plain = TranslationRequest::new(["a", "b"], Language::Vietnamese);
        assert!(!plain.has_notes() && !plain.wants_speaker());
        assert!(!translation_rules(&plain).contains("Notes of the analysis"));

        let noted = plain
            .clone()
            .with_pairs(vec![pair("Sasaki", "anh"), None])
            .with_speakers();
        assert!(noted.has_notes() && noted.wants_speaker());
        let rules = translation_rules(&noted);
        assert!(rules.contains("Notes of the analysis"));
        assert!(rules.contains("they win over your own reading"));
        assert!(rules.contains("takes its speaker and its listener into `speaker` in two or three words each"));
        assert!(rules.contains("describe people by sex, age and look, not by name"));
        assert!(rules.contains("A line 'to a group'"));
        assert!(rules.contains("(speaker unknown)"));
        assert!(rules.contains("set the register of the whole sentence"));
        let schema = request_schema(&noted);
        assert!(schema["properties"]["translations"]["items"]["properties"]["speaker"].is_object());
        // Another target language has no pronoun pairs to follow.
        let english = TranslationRequest::new(["a", "b"], Language::English)
            .with_pairs(vec![pair("Sasaki", "I"), None])
            .with_speakers();
        assert!(!translation_rules(&english).contains("Notes of the analysis"));
        assert!(!english.wants_speaker());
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
        // Without images the page keeps asking for speakers.
        let mut noted = noted.with_speakers();
        noted.remove_image();
        assert!(noted.wants_speaker());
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
