// SPDX-License-Identifier: MPL-2.0

//! Pure roll-up window: completed lines freeze; only the bottom line grows.
//!
//! Words are joined with a space, except next to Chinese or Japanese text,
//! which is written without spaces (see [`crate::text`]). Those scripts can
//! also be broken between any two characters, so a long run of them wraps by
//! display width rather than overflowing onto a line of its own.

use std::collections::VecDeque;

use unicode_width::UnicodeWidthStr;

pub use crate::text::ends_sentence;
use crate::text::{has_spaceless, is_line_start_prohibited, is_spaceless, needs_space};

/// A window of lines. Completed lines are immutable; only `current` grows.
#[derive(Debug, Clone)]
pub struct Window {
  pub columns: usize,
  lines: usize,
  break_on_sentence: bool,
  done: VecDeque<String>,
  current: String,
}

/// Result of pushing a word into the window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Push {
  /// The rendered window changed; redraw.
  Redraw(String),
  /// Nothing visible changed (reserved).
  Unchanged,
}

impl Window {
  pub fn new(columns: usize, lines: usize, break_on_sentence: bool) -> Self {
    Self {
      columns: columns.max(1),
      lines: lines.max(1),
      break_on_sentence,
      done: VecDeque::new(),
      current: String::new(),
    }
  }

  pub fn set_columns(&mut self, columns: usize) {
    self.columns = columns.max(1);
  }

  pub fn set_lines(&mut self, lines: usize) {
    self.lines = lines.max(1);
  }

  pub fn set_break_on_sentence(&mut self, break_on_sentence: bool) {
    self.break_on_sentence = break_on_sentence;
  }

  pub fn is_empty(&self) -> bool {
    self.done.is_empty() && self.current.is_empty()
  }

  pub fn clear(&mut self) {
    self.done.clear();
    self.current.clear();
  }

  /// Last `lines` entries of `done ++ [current]`, joined by `\n`.
  pub fn render(&self) -> String {
    let mut entries: Vec<&str> = self.done.iter().map(String::as_str).collect();
    if !self.current.is_empty() {
      entries.push(&self.current);
    }
    let start = entries.len().saturating_sub(self.lines);
    entries[start..].join("\n")
  }

  pub fn push_word(&mut self, word: &str) -> Push {
    let word = word.trim();
    if word.is_empty() {
      return Push::Unchanged;
    }

    if has_spaceless(word) {
      let mut pieces = breakable_pieces(word).peekable();
      while let Some(piece) = pieces.next() {
        self.append(piece);
        // A sentence can end inside a run of spaceless text ("です。次"), not
        // only at the end of a word. Closing punctuation after the sentence
        // end ("。」") stays on the line it closes.
        let next_closes = pieces
          .peek()
          .is_some_and(|next| next.starts_with(is_line_start_prohibited));
        if self.break_on_sentence
          && pieces.peek().is_some()
          && !next_closes
          && ends_sentence(&self.current)
        {
          self.freeze_current();
        }
      }
    } else {
      self.append(word);
    }

    if self.break_on_sentence && ends_sentence(word) {
      self.freeze_current();
    }

    let rendered = self.render();
    if rendered.is_empty() {
      Push::Unchanged
    } else {
      Push::Redraw(rendered)
    }
  }

  /// Append one unbreakable piece, starting a new line first if it does not
  /// fit on the current one.
  ///
  /// Punctuation that may not start a line (a closing bracket, `。`) is
  /// allowed to hang past the edge instead of being wrapped on its own. The
  /// alternative, pulling the previous character down with it, would rewrite
  /// a bottom line the viewer has already read.
  fn append(&mut self, piece: &str) {
    let separator = if needs_space(&self.current, piece) {
      " "
    } else {
      ""
    };

    if !self.current.is_empty() {
      let width = display_width(&self.current) + separator.len() + display_width(piece);
      let hangs = piece.chars().all(is_line_start_prohibited);
      if width > self.columns && !hangs {
        self.freeze_current();
        self.current.push_str(piece);
        return;
      }
    }

    self.current.push_str(separator);
    self.current.push_str(piece);
  }

  fn freeze_current(&mut self) {
    if self.current.is_empty() {
      return;
    }
    self.done.push_back(std::mem::take(&mut self.current));
    while self.done.len() > self.lines {
      self.done.pop_front();
    }
  }
}

fn display_width(s: &str) -> usize {
  UnicodeWidthStr::width(s)
}

/// Split a word at every point where a line may break inside it: around each
/// spaceless character. Other text in between (a Latin word inside Japanese)
/// stays whole.
fn breakable_pieces(word: &str) -> impl Iterator<Item = &str> {
  let mut rest = word;
  std::iter::from_fn(move || {
    let first = rest.chars().next()?;
    let end = if is_spaceless(first) {
      first.len_utf8()
    } else {
      rest.find(is_spaceless).unwrap_or(rest.len())
    };
    let (piece, tail) = rest.split_at(end);
    rest = tail;
    Some(piece)
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn wraps_and_freezes_completed_lines() {
    let mut w = Window::new(10, 2, true);
    assert_eq!(w.push_word("hello"), Push::Redraw("hello".into()));
    assert_eq!(w.push_word("world"), Push::Redraw("hello\nworld".into()));
    assert_eq!(w.push_word("again"), Push::Redraw("world\nagain".into()));
  }

  /// The property that distinguishes this from `textwrap`: a line, once
  /// completed, is never rewritten.
  ///
  /// Checked two ways, because a reflow shows up as both. Rewriting a line
  /// makes its words appear in two different frozen lines, so the frozen
  /// lines stop reproducing the input; and it makes a line vanish and come
  /// back, so its run of cues stops being contiguous. A global re-wrap - what
  /// `textwrap` does - fails on both counts.
  #[test]
  fn fixation_completed_lines_are_never_rewritten() {
    let words: Vec<&str> = "one of the things that is great about filming this \
                                here is that we get to see the work happening"
      .split_whitespace()
      .collect();

    let mut w = Window::new(20, 3, false);
    let mut cues = Vec::new();
    for word in &words {
      if let Push::Redraw(text) = w.push_word(word) {
        cues.push(text);
      }
    }
    assert!(cues.iter().any(|c| c.lines().count() == 3), "never filled");

    // Distinct frozen lines, in order of first appearance.
    let mut history: Vec<String> = Vec::new();
    for cue in &cues {
      for line in cue.lines().rev().skip(1) {
        if !history.iter().any(|seen| seen == line) {
          history.push(line.to_string());
        }
      }
    }

    let bottom = cues.last().unwrap().lines().last().unwrap();
    let rebuilt: Vec<&str> = history
      .iter()
      .flat_map(|line| line.split_whitespace())
      .chain(bottom.split_whitespace())
      .collect();
    assert_eq!(rebuilt, words, "frozen lines do not reproduce the input");

    for line in &history {
      let hits: Vec<usize> = cues
        .iter()
        .enumerate()
        .filter(|(_, cue)| cue.lines().rev().skip(1).any(|l| l == line))
        .map(|(index, _)| index)
        .collect();
      assert_eq!(
        hits.last().unwrap() - hits.first().unwrap() + 1,
        hits.len(),
        "line {line:?} was displaced and came back: {hits:?}"
      );
    }
  }

  #[test]
  fn sentence_end_finishes_the_line() {
    let mut w = Window::new(40, 2, true);
    assert_eq!(w.push_word("Hello"), Push::Redraw("Hello".into()));
    assert_eq!(w.push_word("world."), Push::Redraw("Hello world.".into()));
    assert_eq!(
      w.push_word("Next"),
      Push::Redraw("Hello world.\nNext".into())
    );
  }

  #[test]
  fn overlong_word_keeps_its_own_line() {
    let mut w = Window::new(5, 2, false);
    assert_eq!(w.push_word("toolong"), Push::Redraw("toolong".into()));
    assert_eq!(w.push_word("ok"), Push::Redraw("toolong\nok".into()));
  }

  #[test]
  fn cjk_uses_display_width() {
    let mut w = Window::new(4, 2, false);
    // Each CJK glyph is two columns.
    assert_eq!(w.push_word("你好"), Push::Redraw("你好".into()));
    assert_eq!(w.push_word("啊"), Push::Redraw("你好\n啊".into()));
  }

  /// The bottom line only ever grows by exactly the word just pushed, or
  /// restarts as that word alone. Nothing else may change it.
  #[test]
  fn bottom_line_only_grows_by_the_pushed_word() {
    let words = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let mut w = Window::new(10, 2, false);
    let mut previous = String::new();

    for word in words {
      let Push::Redraw(text) = w.push_word(word) else {
        panic!("{word} produced no redraw");
      };
      let bottom = text.lines().last().unwrap().to_string();
      let grew = !previous.is_empty() && bottom == format!("{previous} {word}");
      let restarted = bottom == word;
      assert!(
        grew || restarted,
        "bottom went from {previous:?} to {bottom:?} on {word:?}"
      );
      previous = bottom;
    }
  }

  #[test]
  fn height_never_exceeds_lines() {
    let mut w = Window::new(8, 2, false);
    for word in ["a", "bbbbbbb", "c", "ddddddd", "e", "fffffff"] {
      if let Push::Redraw(text) = w.push_word(word) {
        assert!(text.lines().count() <= 2, "{text}");
      }
    }
  }

  #[test]
  fn ends_sentence_skips_trailing_quotes() {
    assert!(ends_sentence("done."));
    assert!(ends_sentence("really?"));
    assert!(ends_sentence("wow!"));
    assert!(ends_sentence("\"no.\""));
    assert!(ends_sentence("trailing. "));
    assert!(!ends_sentence("poets,"));
    assert!(!ends_sentence("mid"));
  }

  #[test]
  fn spaced_text_wraps_exactly_as_before() {
    // Only CJK punctuation hangs; a lone Latin mark still wraps like any word.
    let mut w = Window::new(10, 2, false);
    w.push_word("abcdefghij");
    assert_eq!(w.push_word("."), Push::Redraw("abcdefghij\n.".into()));

    // Accented Latin text is spaced and measured as before.
    let mut w = Window::new(12, 2, false);
    w.push_word("Grüße");
    w.push_word("aus");
    assert_eq!(
      w.push_word("España"),
      Push::Redraw("Grüße aus\nEspaña".into())
    );
  }

  #[test]
  fn spaceless_words_join_without_spaces() {
    let mut w = Window::new(40, 2, false);
    for word in ["今", "日", "は"] {
      w.push_word(word);
    }
    assert_eq!(w.render(), "今日は");
    // A Latin word inside Japanese is not spaced either.
    w.push_word("AI");
    w.push_word("の");
    assert_eq!(w.render(), "今日はAIの");
    // But two Latin words still are.
    w.push_word("Open");
    w.push_word("source");
    assert_eq!(w.render(), "今日はAIのOpen source");
  }

  #[test]
  fn spaceless_sentence_end_finishes_the_line() {
    let mut w = Window::new(40, 2, true);
    w.push_word("です");
    assert_eq!(w.push_word("。"), Push::Redraw("です。".into()));
    assert_eq!(w.push_word("次"), Push::Redraw("です。\n次".into()));

    let mut w = Window::new(40, 2, true);
    assert_eq!(w.push_word("本当？"), Push::Redraw("本当？".into()));
    assert_eq!(w.push_word("はい"), Push::Redraw("本当？\nはい".into()));
  }

  #[test]
  fn a_sentence_ending_inside_a_spaceless_word_finishes_the_line() {
    let mut w = Window::new(40, 3, true);
    assert_eq!(
      w.push_word("会話です。次は「はい。」と"),
      Push::Redraw("会話です。\n次は「はい。」\nと".into())
    );
  }

  #[test]
  fn a_long_spaceless_word_wraps_by_display_width() {
    // Five full-width characters per line.
    let mut w = Window::new(10, 3, false);
    assert_eq!(
      w.push_word("今日は一時間の会話です"),
      Push::Redraw("今日は一時\n間の会話で\nす".into())
    );
    for line in w.render().lines() {
      assert!(display_width(line) <= 10, "{line:?} overflows");
    }

    // A Latin run inside the string is not broken.
    let mut w = Window::new(10, 3, false);
    assert_eq!(
      w.push_word("今日はOpenAIの話"),
      Push::Redraw("今日は\nOpenAIの話".into())
    );
  }

  #[test]
  fn a_spaceless_word_continues_the_current_line() {
    let mut w = Window::new(10, 2, false);
    w.push_word("今日");
    assert_eq!(
      w.push_word("は一時間の"),
      Push::Redraw("今日は一時\n間の".into())
    );
  }

  #[test]
  fn closing_punctuation_hangs_instead_of_starting_a_line() {
    let mut w = Window::new(4, 2, false);
    w.push_word("今日");
    assert_eq!(w.push_word("。"), Push::Redraw("今日。".into()));
    assert_eq!(w.push_word("次"), Push::Redraw("今日。\n次".into()));

    let mut w = Window::new(6, 2, false);
    assert_eq!(
      w.push_word("会話です。"),
      Push::Redraw("会話で\nす。".into())
    );
  }

  #[test]
  fn spaceless_lines_are_never_rewritten() {
    // The fixation property, for text pushed one character at a time.
    let text = "今日は一時間の会話ですトピックが十個あります最初のトピックは子供の時の話";
    let mut w = Window::new(12, 2, false);
    let mut frozen: Vec<String> = Vec::new();
    let mut previous_bottom = String::new();
    for character in text.chars() {
      let Push::Redraw(rendered) = w.push_word(&character.to_string()) else {
        panic!("no redraw for {character:?}");
      };
      let lines: Vec<&str> = rendered.lines().collect();
      let bottom = *lines.last().unwrap();
      let grew = bottom == format!("{previous_bottom}{character}");
      let restarted = bottom == character.to_string();
      assert!(grew || restarted, "{previous_bottom:?} became {bottom:?}");
      if restarted && !previous_bottom.is_empty() {
        frozen.push(previous_bottom.clone());
        assert_eq!(lines[lines.len() - 2], previous_bottom);
      }
      assert!(display_width(bottom) <= 12);
      previous_bottom = bottom.to_string();
    }
    frozen.push(previous_bottom);
    assert_eq!(frozen.concat(), text);
  }
}
