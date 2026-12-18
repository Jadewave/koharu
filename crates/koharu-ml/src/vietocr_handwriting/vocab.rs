//! The recognizer's symbol table.
//!
//! `vocab.txt` holds one symbol per line. The first four lines are VietOCR's special tokens
//! (`<pad>`, `<sos>`, `<eos>` and the mask symbol); the remaining lines are the characters the
//! model can emit. One of those characters is a single space, so lines must never be trimmed.

use anyhow::{Result, bail, ensure};

pub(super) const PAD: i64 = 0;
pub(super) const SOS: i64 = 1;
pub(super) const EOS: i64 = 2;
/// Tokens below this index are control symbols and never part of the text.
const FIRST_CHARACTER: i64 = 4;

#[derive(Debug)]
pub(super) struct Vocabulary {
    symbols: Vec<String>,
}

impl Vocabulary {
    /// Parses `vocab.txt`. The last line may or may not end with a line break.
    pub(super) fn parse(text: &str) -> Result<Self> {
        let mut symbols = text
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_owned())
            .collect::<Vec<_>>();
        if symbols.last().is_some_and(String::is_empty) {
            symbols.pop();
        }
        ensure!(
            symbols.len() > FIRST_CHARACTER as usize,
            "the VietOCR vocabulary has only {} entries",
            symbols.len()
        );
        for (index, expected) in ["<pad>", "<sos>", "<eos>"].into_iter().enumerate() {
            if symbols[index] != expected {
                bail!(
                    "the VietOCR vocabulary starts with {:?} at index {index}, expected {expected:?}",
                    symbols[index]
                );
            }
        }
        Ok(Self { symbols })
    }

    pub(super) fn len(&self) -> usize {
        self.symbols.len()
    }

    /// Joins the symbols of `ids`, skipping control tokens. The mask symbol is only ever a decoder
    /// *input* during training, so it is not part of any output.
    pub(super) fn decode(&self, ids: &[i64]) -> String {
        ids.iter()
            .filter(|id| **id >= FIRST_CHARACTER)
            .filter_map(|id| self.symbols.get(*id as usize))
            .map(String::as_str)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "<pad>\n<sos>\n<eos>\n*\n";

    #[test]
    fn a_space_entry_survives_with_or_without_a_final_line_break() {
        for tail in ["a\nb\n \n", "a\nb\n "] {
            let vocabulary = Vocabulary::parse(&format!("{HEAD}{tail}")).unwrap();
            assert_eq!(vocabulary.len(), 7);
            assert_eq!(vocabulary.decode(&[4, 6, 5]), "a b");
        }
    }

    #[test]
    fn windows_line_endings_are_accepted() {
        let vocabulary = Vocabulary::parse("<pad>\r\n<sos>\r\n<eos>\r\n*\r\nà\r\n").unwrap();
        assert_eq!(vocabulary.decode(&[4]), "à");
    }

    #[test]
    fn control_tokens_are_not_text() {
        let vocabulary = Vocabulary::parse(&format!("{HEAD}x\n")).unwrap();
        assert_eq!(vocabulary.decode(&[PAD, SOS, 3, 4, EOS]), "x");
        assert_eq!(vocabulary.decode(&[99]), "");
    }

    #[test]
    fn a_file_with_another_layout_is_rejected() {
        assert!(Vocabulary::parse("a\nb\nc\nd\ne\n").is_err());
        assert!(Vocabulary::parse("<pad>\n<sos>\n").is_err());
    }
}
