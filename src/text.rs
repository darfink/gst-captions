// SPDX-License-Identifier: MPL-2.0

//! Script-aware text helpers shared by the transcriber and the roll-up window.
//!
//! Chinese and Japanese are written without spaces between words. Code that
//! finds word boundaries at whitespace therefore sees a whole spoken utterance
//! as a single "word". These helpers identify such *spaceless* characters, so
//! that callers can break between them and join them without inserting
//! spaces.
//!
//! Hangul is not included: Korean puts spaces between words. Thai, Lao, Khmer
//! and Myanmar are also written without spaces, but they cannot be broken
//! between arbitrary code points without dictionary segmentation, because
//! combining vowels and tone marks would be split off. Callers have to bound
//! those scripts by other means.

/// Whether `c` is from a script that is written without spaces between words
/// and that can be broken between any two code points: Han ideographs, kana,
/// Bopomofo, and CJK punctuation and full-width forms.
pub fn is_spaceless(c: char) -> bool {
  matches!(
    c as u32,
    // CJK radicals, Kangxi radicals, ideographic description characters.
    0x2E80..=0x2FFF
    // CJK symbols and punctuation (U+3000, the ideographic space, is
    // whitespace and is excluded).
    | 0x3001..=0x303F
    // Hiragana, Katakana, Bopomofo, Kanbun, CJK strokes, enclosed CJK and
    // CJK compatibility.
    | 0x3040..=0x33FF
    // CJK unified ideographs, extension A.
    | 0x3400..=0x4DBF
    // CJK unified ideographs.
    | 0x4E00..=0x9FFF
    // CJK compatibility ideographs.
    | 0xF900..=0xFAFF
    // CJK compatibility forms (vertical punctuation).
    | 0xFE30..=0xFE4F
    // Half-width and full-width forms.
    | 0xFF00..=0xFFEF
    // Supplementary and tertiary ideographic planes.
    | 0x20000..=0x3FFFF
  )
}

/// Whether `text` contains any [`is_spaceless`] character.
pub fn has_spaceless(text: &str) -> bool {
  text.chars().any(is_spaceless)
}

/// Whether a space belongs between `before` and `after` when the two are
/// joined.
///
/// Words in spaced scripts are separated by a space. Text next to a spaceless
/// character is not: Chinese and Japanese put nothing between words, and a
/// Latin word inside Japanese text ("今日はAIの話") is not spaced either.
pub fn needs_space(before: &str, after: &str) -> bool {
  match (before.chars().next_back(), after.chars().next()) {
    (Some(last), Some(first)) => !is_spaceless(last) && !is_spaceless(first),
    _ => false,
  }
}

/// Whether `c` must not start a line: CJK closing brackets and the CJK
/// punctuation that ends a clause or sentence (the Japanese *kinsoku* rule).
///
/// Only spaceless characters qualify, so wrapping of spaced text is unchanged.
pub fn is_line_start_prohibited(c: char) -> bool {
  matches!(
    c,
    '、'
      | '。'
      | '，'
      | '．'
      | '：'
      | '；'
      | '！'
      | '？'
      | '）'
      | '」'
      | '』'
      | '】'
      | '〕'
      | '〉'
      | '》'
      | '〙'
      | '〛'
      | '｝'
      | '］'
      | '｡'
      | '､'
      | '｣'
      | '・'
      | 'ー'
      | 'ゝ'
      | 'ゞ'
      | 'ヽ'
      | 'ヾ'
      | '々'
  )
}

/// Whether this text closes a sentence.
///
/// Trailing quotes and brackets are skipped so `he said "no."` and
/// `「はい。」` still count. The model's own punctuation is the only signal
/// available - an abbreviation is indistinguishable from a sentence end, which
/// is why this only marks a boundary rather than deciding anything.
pub fn ends_sentence(text: &str) -> bool {
  sentence_terminator(text).is_some()
}

pub(crate) fn sentence_terminator(text: &str) -> Option<char> {
  text
    .trim_end()
    .trim_end_matches([
      '"', '\'', ')', ']', '}', '\u{201d}', '\u{2019}', '\u{00bb}', '」', '』', '）', '】', '〕',
      '〉', '》', '〙', '〛', '｣',
    ])
    .chars()
    .next_back()
    .filter(|c| {
      matches!(
        c,
        '.' | '!' | '?' | '\u{2026}' | '。' | '！' | '？' | '｡' | '．'
      )
    })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn recognises_spaceless_scripts() {
    for c in [
      '今', '日', 'は', 'カ', 'ー', '。', '、', '！', '？', 'ｱ', '𠀋', 'ㄅ',
    ] {
      assert!(is_spaceless(c), "{c:?} should be spaceless");
    }
    for c in ['a', 'Z', '1', ' ', '\u{3000}', '한', 'é', 'ก', '.', '-'] {
      assert!(!is_spaceless(c), "{c:?} should not be spaceless");
    }
  }

  #[test]
  fn spaces_only_between_spaced_words() {
    assert!(needs_space("hello", "world"));
    assert!(!needs_space("今日", "は"));
    assert!(!needs_space("は", "AI"));
    assert!(!needs_space("AI", "の"));
    assert!(!needs_space("", "word"));
    assert!(!needs_space("word", ""));
    assert!(needs_space("안녕하세요", "여러분"));
  }

  #[test]
  fn sentence_ends_in_both_scripts() {
    assert!(ends_sentence("done."));
    assert!(ends_sentence("really?"));
    assert!(ends_sentence("wow!"));
    assert!(ends_sentence("\"no.\""));
    assert!(ends_sentence("trailing. "));
    assert!(ends_sentence("です。"));
    assert!(ends_sentence("本当！"));
    assert!(ends_sentence("ですか？"));
    assert!(ends_sentence("「はい。」"));
    assert!(ends_sentence("。"));
    assert!(!ends_sentence("poets,"));
    assert!(!ends_sentence("mid"));
    assert!(!ends_sentence("今日は、"));
    assert!(!ends_sentence("話"));
  }

  #[test]
  fn closing_punctuation_does_not_start_a_line() {
    assert!(is_line_start_prohibited('。'));
    assert!(is_line_start_prohibited('」'));
    assert!(is_line_start_prohibited('、'));
    assert!(!is_line_start_prohibited('今'));
    assert!(!is_line_start_prohibited('「'));
    // Spaced text wraps exactly as before.
    for c in ['.', ',', '!', '?', ')', '…'] {
      assert!(!is_line_start_prohibited(c));
    }
  }

  #[test]
  fn line_start_prohibited_characters_are_all_spaceless() {
    for c in '\u{0}'..='\u{FFFF}' {
      if is_line_start_prohibited(c) {
        assert!(is_spaceless(c), "{c:?}");
      }
    }
  }
}
