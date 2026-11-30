//! The typesetter, for what places text before it is drawn: the model a text is written in, and
//! how a text lays out, as a render would lay it out.

pub use crate::{
    model::*,
    text::{ResolvedText, TextRun},
};

/// `text` laid out as a render lays it out, retaining nothing, in `families` where its style names
/// none or its characters need more; `None` when it has no characters.
pub fn layout(text: &Text, families: &[String]) -> anyhow::Result<Option<ResolvedText>> {
    let language = text.language.clone();
    Ok(crate::text::layout(text, |style, content| {
        crate::fonts::chain(style, families, content, &language)
    })?
    .map(|laid| laid.resolved))
}
