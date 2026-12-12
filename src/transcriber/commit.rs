// SPDX-License-Identifier: MPL-2.0

//! Turning a growing committed prefix into append-only timed words.
//!
//! The streaming API hands us two views of the same hypothesis:
//!
//! - [`StreamText::committed`], an append-only *character* prefix of the raw
//!   hypothesis. It never rewrites, so it is what we are allowed to push
//!   downstream.
//! - the timed rows from [`Stream::snapshot`] — word rows where the family
//!   aligns to words, segment rows otherwise (see [`units`]) — carrying
//!   `t0_ms` / `t1_ms`. These cover the whole hypothesis, tentative tail
//!   included, and may be rewritten anywhere.
//!
//! A timed buffer needs both, so we have to decide which rows the committed
//! prefix covers. Two independent signals are used, and a row must satisfy
//! both:
//!
//! 1. *Textual*: walking the rows in order, each row's text must be findable
//!    in the committed prefix at or after the previous match. Row text and the
//!    committed string do not always agree byte for byte (whitespace, and under
//!    [`CommitPolicy::Auto`] the family may normalize), so this is a forward
//!    scan rather than a length comparison.
//! 2. *Temporal*: the row must end at or before `audio_committed_ms`, the
//!    family's own report of how far the audio has drained. Under
//!    [`CommitPolicy::Auto`] this is the conservative of the two and keeps us
//!    from emitting text the family still considers in flight.
//!
//! [`StreamText::committed`]: transcribe_cpp::StreamText::committed
//! [`Transcript::words`]: transcribe_cpp::Transcript::words
//! [`Stream::snapshot`]: transcribe_cpp::Stream::snapshot
//! [`CommitPolicy::Auto`]: transcribe_cpp::CommitPolicy::Auto

use std::borrow::Cow;
use std::ops::Range;

use transcribe_cpp::{TimestampKind, Token, Transcript};

use crate::text::{has_spaceless, is_spaceless};

/// One timed unit ready to be pushed, in stream-relative milliseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedWord {
  pub text: String,
  /// Separator from the decoded transcript, when its boundaries are known.
  pub separator: Option<String>,
  /// This row ends a complete VAD utterance.
  pub ends_span: bool,
  pub t0_ms: i64,
  pub t1_ms: i64,
}

/// A timed row from a transcript. Borrowed unless tokens had to be joined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit<'a> {
  pub text: Cow<'a, str>,
  pub t0_ms: i64,
  pub t1_ms: i64,
}

/// The finest timed rows a transcript actually carries.
///
/// Families disagree about what they align, and the disagreement is not a
/// preference we get to state — asking whisper for word timestamps is a hard
/// error, and the streaming families here populate only tokens no matter what
/// is requested. So take whatever is populated, best first:
///
/// - **words**, when the family aligns to words;
/// - **segments**, what whisper reports;
/// - **tokens**, joined back into words — what the streaming families report.
///
/// Rows of spaceless text (Chinese, Japanese) are then broken into one row per
/// character; see [`split_spaceless`].
///
/// An empty result means the transcript carries no alignment at all.
pub fn units(transcript: &Transcript) -> Vec<Unit<'_>> {
  split_spaceless(aligned_rows(transcript))
}

fn aligned_rows(transcript: &Transcript) -> Vec<Unit<'_>> {
  // Take the family at its word about whether it aligns anything. Rows being
  // *present* is not the same as their timestamps being real:
  // moonshine-streaming reports `None` yet still fills in a segment and
  // tokens, all timed at zero. Trusting those stamps the whole transcript at
  // the start of the stream.
  if transcript.timestamp_kind == TimestampKind::None {
    return Vec::new();
  }

  if !transcript.words.is_empty() {
    return transcript
      .words
      .iter()
      .map(|w| Unit {
        text: Cow::Borrowed(&w.text),
        t0_ms: w.t0_ms,
        t1_ms: w.t1_ms,
      })
      .collect();
  }

  if !transcript.segments.is_empty() {
    return transcript
      .segments
      .iter()
      .map(|s| Unit {
        text: Cow::Borrowed(&s.text),
        t0_ms: s.t0_ms,
        t1_ms: s.t1_ms,
      })
      .collect();
  }

  units_from_tokens(&transcript.tokens)
}

/// Keep offline CJK rows at their original timestamps and project the decoded
/// text, including punctuation and word boundaries, onto them.
pub fn offline_words(transcript: &Transcript) -> Option<Vec<TimedWord>> {
  let text = transcript.text.trim();
  if !has_spaceless(text) {
    return None;
  }

  canonical_words(text, aligned_rows(transcript))
}

/// Agreement needs individual word times, even for decoders that also return
/// a coarser sentence row. Assemble subword tokens when words are absent.
pub(super) fn agreement_words(transcript: &Transcript) -> Vec<TimedWord> {
  let rows = if transcript.words.is_empty() {
    units_from_tokens(&transcript.tokens)
  } else {
    aligned_rows(transcript)
  };
  if has_spaceless(&transcript.text)
    && let Some(words) = canonical_words(transcript.text.trim(), rows.clone())
  {
    return words;
  }
  rows
    .into_iter()
    .filter(|row| !row.text.trim().is_empty())
    .map(|row| TimedWord {
      text: row.text.trim().to_owned(),
      separator: None,
      ends_span: false,
      t0_ms: row.t0_ms,
      t1_ms: row.t1_ms,
    })
    .collect()
}

fn canonical_words(text: &str, rows: Vec<Unit<'_>>) -> Option<Vec<TimedWord>> {
  let rows: Vec<_> = rows
    .into_iter()
    .filter(|row| !row.text.trim().is_empty())
    .collect();
  if rows.is_empty() {
    return None;
  }

  let (aligned, spans) = align_units(text, &rows);
  if aligned != rows.len() {
    return None;
  }

  // The aligner may omit punctuation. Split each gap after its closing
  // punctuation and before any whitespace or opening punctuation. Every
  // byte of the decoded text then belongs to a row or its separator.
  let mut start = 0;
  let mut words = Vec::with_capacity(rows.len());
  for (index, row) in rows.iter().enumerate() {
    let span = spans[index].as_ref()?;
    let end = if let Some(next) = spans.get(index + 1).and_then(Option::as_ref) {
      let gap = &text[span.end..next.start];
      let trailing = &gap[..gap.find(char::is_whitespace).unwrap_or(gap.len())];
      span.end + trailing.trim_end_matches(is_open_punctuation).len()
    } else {
      text.len()
    };
    let content = &text[start..end];
    let word = content.trim_start();
    words.push(TimedWord {
      text: word.to_string(),
      separator: Some(content[..content.len() - word.len()].to_string()),
      ends_span: false,
      t0_ms: row.t0_ms,
      t1_ms: row.t1_ms,
    });
    start = end;
  }

  Some(words)
}

fn is_open_punctuation(character: char) -> bool {
  matches!(
    character,
    '('
      | '['
      | '{'
      | '‘'
      | '“'
      | '«'
      | '‹'
      | '（'
      | '［'
      | '｛'
      | '「'
      | '『'
      | '〔'
      | '【'
      | '〖'
      | '〘'
      | '〚'
      | '〈'
      | '《'
  )
}

/// Join sub-word tokens back into words.
///
/// A token is a vocabulary piece, not a word — "Satya" arrives as `Sat` + `ya`
/// — and one buffer per piece would be useless downstream. Tokens carry a
/// `word_index`, so prefer that; fall back to the leading-space convention when
/// the family leaves it unset.
///
/// Neither signal exists in spaceless scripts: Japanese arrives with no spaces
/// and, depending on the family, one `word_index` for a whole utterance. So a
/// token next to a spaceless character always starts a row of its own.
fn units_from_tokens(tokens: &[Token]) -> Vec<Unit<'_>> {
  let mut out: Vec<Unit<'_>> = Vec::new();
  let mut word_index = i32::MIN;
  let mut start_next = true;

  let mut tokens = tokens.iter().peekable();
  while let Some(token) = tokens.next() {
    // Some decoders return raw SentencePiece pieces alongside decoded text.
    // Keep the full time span of a glyph encoded as fallback UTF-8 bytes.
    let mut end_ms = token.t1_ms;
    let text = if let Some(byte) = fallback_byte(&token.text) {
      let mut bytes = vec![byte];
      while let Some(next) = tokens.peek()
        && let Some(byte) = fallback_byte(&next.text)
      {
        bytes.push(byte);
        end_ms = end_ms.max(next.t1_ms);
        tokens.next();
      }
      Cow::Owned(String::from_utf8_lossy(&bytes).into_owned())
    } else if token.text.contains('▁') {
      Cow::Owned(token.text.replace('▁', " "))
    } else {
      Cow::Borrowed(token.text.as_str())
    };
    if text.trim().is_empty() {
      // Carries no text of its own, but does end the current word.
      start_next = true;
      continue;
    }

    let spaceless_boundary = text.trim_start().starts_with(is_spaceless)
      || out
        .last()
        .is_some_and(|last| last.text.ends_with(is_spaceless));
    let starts_word = start_next
      || spaceless_boundary
      || if token.word_index >= 0 {
        token.word_index != word_index
      } else {
        text.starts_with(char::is_whitespace)
      };

    match out.last_mut() {
      Some(last) if !starts_word => {
        last.text.to_mut().push_str(&text);
        last.t1_ms = last.t1_ms.max(end_ms);
      }
      _ => out.push(Unit {
        text,
        t0_ms: token.t0_ms,
        t1_ms: end_ms,
      }),
    }

    word_index = token.word_index;
    start_next = false;
  }

  out
}

fn fallback_byte(piece: &str) -> Option<u8> {
  let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
  if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
    return None;
  }
  u8::from_str_radix(hex, 16).ok()
}

/// Break rows of spaceless text into one row per character.
///
/// Word boundaries come from whitespace, and Chinese and Japanese have none.
/// A continuous Japanese utterance therefore arrives as one row that keeps
/// growing for as long as the speaker talks. [`CommitTracker`] holds back the
/// trailing row until it stops growing, so such a row publishes nothing and
/// pins [`CommitTracker::frontier`] at its start - for the whole utterance.
///
/// These scripts can be broken between any two characters, so give each
/// spaceless character its own row. Runs of other text (a Latin word inside
/// Japanese) stay whole, and whitespace belongs to the row after it, as it
/// does for tokens. The split is prefix-stable: a row that grows only appends
/// rows, so a row index already emitted keeps meaning the same text.
///
/// Where a row spans several characters, its time is shared out in proportion
/// to the characters each piece holds. This is an interpolation, but the
/// pieces exactly tile the original span, so nothing downstream sees time move
/// backwards.
fn split_spaceless(units: Vec<Unit<'_>>) -> Vec<Unit<'_>> {
  if !units.iter().any(|unit| has_spaceless(&unit.text)) {
    return units;
  }

  let mut out = Vec::with_capacity(units.len());
  for unit in units {
    if !has_spaceless(&unit.text) {
      out.push(unit);
      continue;
    }
    let pieces = spaceless_pieces(&unit.text);
    if pieces.len() <= 1 {
      out.push(unit);
      continue;
    }

    let total: i64 = pieces.iter().map(|(_, weight)| *weight).sum::<i64>().max(1);
    let span = (unit.t1_ms - unit.t0_ms).max(0);
    let at = |weight: i64| unit.t0_ms + span * weight / total;
    let mut before = 0;
    for (range, weight) in pieces {
      let text = match &unit.text {
        Cow::Borrowed(text) => Cow::Borrowed(&text[range]),
        Cow::Owned(text) => Cow::Owned(text[range].to_owned()),
      };
      out.push(Unit {
        text,
        t0_ms: at(before),
        t1_ms: at(before + weight),
      });
      before += weight;
    }
  }
  out
}

/// Byte ranges of `text` split before every spaceless character and before
/// the text that follows one, each with its count of visible characters.
///
/// The ranges cover `text` completely; whitespace joins the piece after it,
/// and trailing whitespace joins the last piece.
fn spaceless_pieces(text: &str) -> Vec<(Range<usize>, i64)> {
  let mut starts: Vec<(usize, i64)> = Vec::new();
  let mut whitespace_from: Option<usize> = None;
  let mut previous_spaceless = false;

  for (index, character) in text.char_indices() {
    if character.is_whitespace() {
      whitespace_from.get_or_insert(index);
      continue;
    }
    let spaceless = is_spaceless(character);
    let from = whitespace_from.take();
    match starts.last_mut() {
      Some((_, weight)) if !spaceless && !previous_spaceless && from.is_none() => *weight += 1,
      _ => starts.push((
        if starts.is_empty() {
          0
        } else {
          from.unwrap_or(index)
        },
        1,
      )),
    }
    previous_spaceless = spaceless;
  }

  let ends = starts
    .iter()
    .skip(1)
    .map(|(start, _)| *start)
    .chain(std::iter::once(text.len()));
  starts
    .iter()
    .zip(ends)
    .map(|((start, weight), end)| (*start..end, *weight))
    .collect()
}

/// Whether a family commits every token the moment it emits it.
///
/// Parakeet's streaming decoders (cache-aware and buffered) never revise an
/// emitted token: transcribe.cpp marks the whole published token list as
/// committed after every chunk. What it does not do reliably is turn that
/// decision into [`StreamText::committed`]; see [`native_committed`].
///
/// [`StreamText::committed`]: transcribe_cpp::StreamText::committed
pub fn commits_every_token(arch: &str) -> bool {
  arch == "parakeet"
}

/// The committed text a token-committing family has decided on, if it grew.
///
/// transcribe.cpp (through at least 0.5.0) derives a Parakeet stream's committed
/// prefix by matching the concatenated token texts against the published
/// hypothesis, which is whitespace-normalized (runs collapsed, ends trimmed).
/// nemotron-3.5-asr-streaming opens with a bare word-boundary piece and strips
/// a `<ll-RR>` language tag after each sentence, so the two strings differ in
/// spacing from the first token on. The match fails, `committed` stays empty
/// until finalize, and live captions stall for the whole stream.
///
/// For these families the hypothesis *is* the committed text, so take whichever
/// of `library` and `full` is longest while still extending what was already
/// `published` - the append-only contract the tracker relies on. When the
/// library reports the prefix correctly, this returns exactly what it reports.
pub fn native_committed<'a>(library: &'a str, full: &'a str, published: &str) -> Option<&'a str> {
  [full, library]
    .into_iter()
    .find(|candidate| candidate.len() > published.len() && candidate.starts_with(published))
}

/// Tracks how much of a stream's committed text has already been emitted.
///
/// One instance per stream; drop it when the stream is reset or finalized.
#[derive(Debug, Default)]
pub struct CommitTracker {
  /// Number of word rows already emitted.
  emitted_words: usize,
  /// Bytes of the committed prefix already emitted. Only used by the
  /// untimed fallback, where there are no word rows to count.
  emitted_bytes: usize,
  /// End of the last emitted word, for synthesizing spans in the fallback.
  emitted_up_to_ms: i64,
  /// `(t0, t1)` of the first row not yet emitted, if any. Nothing may be
  /// published at or after `t0` until that row goes out, or it would be
  /// dragged forward to make room.
  pending: Option<(i64, i64)>,

  /// Length of the committed text when it was last seen to grow, and the
  /// family's audio edge at that moment. The settle margin is measured from
  /// here — see [`HOLDBACK_SETTLE_MS`].
  observed_len: usize,
  last_growth_ms: i64,
}

/// How much further the family must consume, without changing its mind about
/// the text, before the trailing-row holdback is released.
///
/// The holdback exists because a word can be committed as a character prefix -
/// "Ur" with "du" still to come. Without a release the last word before a pause
/// would be stranded until somebody spoke again, so a row does have to come out
/// eventually.
///
/// The margin is measured from the last time the committed text *grew*, not
/// from the row's own end timestamp. A row's timestamp is no evidence about its
/// text: these families routinely place a word's end well behind the audio
/// edge while still appending characters to it, so an anchor on `t1_ms` fires
/// while the word is mid-growth and publishes "import" for "important" — and,
/// because trailing punctuation arrives as its own late token, strips the
/// sentence-final period along with it.
const HOLDBACK_SETTLE_MS: i64 = 500;

/// How long one waiting row may span before it stops holding the frontier
/// back at its start.
///
/// The frontier normally stops at the start of the first row not yet emitted,
/// so that row is not dragged forward when it does go out. But a row only goes
/// out once it stops growing, and nothing bounds how long that takes: a script
/// the tracker cannot split (see [`split_spaceless`]) can grow one row for a
/// whole utterance. Downstream, a frontier that stops moving is a timeline
/// that stops moving, and a strict consumer such as `captionsflvmux` stops the
/// broadcast with it.
///
/// No real word spans this long, so for ordinary speech in any language this
/// never applies. A row that does - one unit growing for seconds without a
/// boundary - no longer pins the frontier: it may trail the committed audio
/// edge by at most this much, and the row, when it finally goes out, starts at
/// the frontier instead of at its own start. Losing that much timing accuracy
/// beats freezing the stream.
pub const MAX_PENDING_SPAN_MS: i64 = 3_000;

impl CommitTracker {
  /// Words newly covered by `committed` that have not been emitted yet.
  ///
  /// `audio_committed_ms` is [`StreamUpdate::audio_committed_ms`]; pass 0 to
  /// skip the temporal check (the family does not report progress).
  ///
  /// [`StreamUpdate::audio_committed_ms`]: transcribe_cpp::StreamUpdate::audio_committed_ms
  pub fn take_new(
    &mut self,
    committed: &str,
    units: &[Unit],
    audio_committed_ms: i64,
  ) -> Vec<TimedWord> {
    self.take(committed, units, audio_committed_ms, false)
  }

  /// Everything left, ignoring both stability checks. For `finalize`.
  pub fn take_final(
    &mut self,
    committed: &str,
    units: &[Unit],
    audio_committed_ms: i64,
  ) -> Vec<TimedWord> {
    self.take(committed, units, audio_committed_ms, true)
  }

  fn take(
    &mut self,
    committed: &str,
    units: &[Unit],
    audio_committed_ms: i64,
    final_: bool,
  ) -> Vec<TimedWord> {
    // Committed text is append-only, so a length change is a growth.
    if committed.len() != self.observed_len {
      self.observed_len = committed.len();
      self.last_growth_ms = audio_committed_ms;
    }

    if units.is_empty() {
      return self.take_untimed(committed, audio_committed_ms);
    }

    let (aligned, spans) = align_units(committed, units);
    let covered = if final_ {
      units.len()
    } else {
      // The trailing row is not normally safe to emit. The family commits
      // *character* prefixes, so a word can be committed as "Ur" while
      // the rest of it is still coming: the next snapshot has tokens
      // `Ur` + `du`, which join into "Urdu" at the same index. Emitting
      // the trailing row now would publish "Ur" and swallow "du", since
      // that index is then marked done. Anything with a row after it has
      // provably ended, so hold back exactly one row and let the next
      // call emit it — one word of extra latency, whole words out.
      let n = aligned;
      // Unless no successor can arrive to release it. That is only true
      // when the covered rows are the whole snapshot: a row followed by
      // tentative content may still absorb it and grow. Waiting on a
      // successor that silence will never provide is what stranded the
      // last word of every utterance.
      let settled = n > 0
        && n == units.len()
        && audio_committed_ms > 0
        && self.text_has_settled(audio_committed_ms);
      if settled { n } else { n.saturating_sub(1) }
    };

    // Re-segmentation can merge rows, so the covered count is not
    // guaranteed to be monotonic even though the committed text is.
    let start = self.emitted_words.min(covered);

    let mut out = Vec::new();
    for (offset, word) in units[start..covered].iter().enumerate() {
      // The family has not drained this far yet: stop, and pick the word
      // up on a later call. Timestamps are monotonic, so no later word
      // can qualify either.
      if !final_ && audio_committed_ms > 0 && word.t1_ms > audio_committed_ms {
        break;
      }

      let fallback = word.text.trim();
      self.emitted_words = start + offset + 1;
      if fallback.is_empty() {
        continue;
      }

      // Some model families put punctuation only in the canonical
      // committed transcript while their timed rows contain bare words.
      // Project the surrounding punctuation onto the row so downstream
      // keeps both the model's text and the row's timing.
      let text = canonical_unit_text(committed, &spans, start + offset, fallback);

      // Guard against a family that emits zero- or negative-length spans.
      let t1_ms = word.t1_ms.max(word.t0_ms);
      self.emitted_up_to_ms = self.emitted_up_to_ms.max(t1_ms);
      out.push(TimedWord {
        text,
        separator: None,
        ends_span: false,
        t0_ms: word.t0_ms.max(0),
        t1_ms,
      });
    }

    self.emitted_bytes = committed.len();
    self.pending = units
      .get(self.emitted_words)
      .map(|unit| (unit.t0_ms, unit.t1_ms));
    out
  }

  /// The first row still waiting to go out, as `(start, end)` milliseconds.
  #[cfg(test)]
  pub fn pending(&self) -> Option<(i64, i64)> {
    self.pending
  }

  /// Whether a row is waiting whose ambiguity the family has already
  /// resolved, so it can be released without waiting for a successor.
  pub fn pending_is_settled(&self, audio_committed_ms: i64) -> bool {
    self.pending.is_some() && self.text_has_settled(audio_committed_ms)
  }

  /// Whether the family has consumed [`HOLDBACK_SETTLE_MS`] of audio without
  /// appending anything, so the trailing row has provably stopped growing.
  fn text_has_settled(&self, audio_committed_ms: i64) -> bool {
    audio_committed_ms - self.last_growth_ms >= HOLDBACK_SETTLE_MS
  }

  /// How far the timeline may be closed, and record that it was.
  ///
  /// Closing past a pending row's start would force that row forward when it
  /// finally goes out, since output timestamps only move forward. So the
  /// frontier stops there, and reaches the family's committed edge only when
  /// nothing is waiting - unless the waiting row has grown past
  /// [`MAX_PENDING_SPAN_MS`], when the frontier trails that edge by at most
  /// that much.
  ///
  /// A family with no alignment is excluded by the caller: its spans are
  /// synthesized from this same watermark and already tile the timeline, so
  /// there is nothing to fill.
  pub fn frontier(&self, audio_committed_ms: i64) -> i64 {
    match self.pending {
      Some((t0_ms, t1_ms)) if t1_ms - t0_ms > MAX_PENDING_SPAN_MS => {
        audio_committed_ms.min(t0_ms.max(audio_committed_ms - MAX_PENDING_SPAN_MS))
      }
      Some((t0_ms, _)) => audio_committed_ms.min(t0_ms),
      None => audio_committed_ms,
    }
  }

  /// `timestamps=none`, or a family that produced no word rows: emit the new
  /// committed text as a single span ending at the family's drain point.
  fn take_untimed(&mut self, committed: &str, audio_committed_ms: i64) -> Vec<TimedWord> {
    if committed.len() <= self.emitted_bytes {
      return Vec::new();
    }

    // `committed` is append-only, but be defensive about a family that
    // rewrites it anyway: only trust the tail if the prefix still matches.
    let delta = if committed.is_char_boundary(self.emitted_bytes) {
      &committed[self.emitted_bytes..]
    } else {
      committed
    };
    let text = delta.trim();
    self.emitted_bytes = committed.len();
    if text.is_empty() {
      return Vec::new();
    }

    let t0_ms = self.emitted_up_to_ms;
    let t1_ms = if audio_committed_ms > t0_ms {
      audio_committed_ms
    } else {
      t0_ms
    };
    self.emitted_up_to_ms = t1_ms;

    vec![TimedWord {
      text: text.to_string(),
      separator: None,
      ends_span: false,
      t0_ms,
      t1_ms,
    }]
  }
}

/// Align timed rows with the canonical committed transcript.
///
/// The ranges let callers recover punctuation and capitalization without
/// inventing timestamps for characters that have no row of their own.
/// Scanning stops at the first row absent from the committed prefix, because
/// no later row can be committed either.
fn align_units(committed: &str, units: &[Unit]) -> (usize, Vec<Option<Range<usize>>>) {
  let mut cursor = 0usize;
  let mut spans = Vec::with_capacity(units.len());

  for (index, word) in units.iter().enumerate() {
    let needle = word.text.trim();
    if needle.is_empty() {
      spans.push(None);
      continue;
    }
    match committed[cursor..].find(needle) {
      Some(offset) => {
        let start = cursor + offset;
        let end = start + needle.len();
        spans.push(Some(start..end));
        cursor = end;
      }
      None => return (index, spans),
    }
  }

  (units.len(), spans)
}

/// Recover punctuation immediately surrounding one aligned timed row.
fn canonical_unit_text(
  committed: &str,
  spans: &[Option<Range<usize>>],
  index: usize,
  fallback: &str,
) -> String {
  let Some(range) = spans.get(index).and_then(Option::as_ref) else {
    return fallback.to_string();
  };

  let previous = spans[..index].iter().rev().find_map(Option::as_ref);
  let next = spans[index + 1..].iter().find_map(Option::as_ref);

  let before = &committed[previous.map_or(0, |span| span.end)..range.start];
  let leading = if previous.is_none() {
    before.rsplit(char::is_whitespace).next().unwrap_or(before)
  } else if before.chars().any(char::is_whitespace) {
    before.rsplit(char::is_whitespace).next().unwrap_or("")
  } else {
    ""
  };

  let after = &committed[range.end..next.map_or(committed.len(), |span| span.start)];
  let trailing = after.split(char::is_whitespace).next().unwrap_or(after);

  let leading = if punctuation_only(leading) {
    leading
  } else {
    ""
  };
  let trailing = if punctuation_only(trailing) {
    trailing
  } else {
    ""
  };
  format!("{leading}{}{trailing}", &committed[range.clone()])
}

fn punctuation_only(text: &str) -> bool {
  text
    .chars()
    .all(|character| !character.is_alphanumeric() && !character.is_control())
}

#[cfg(test)]
mod tests {
  use super::*;
  use transcribe_cpp::Segment;

  fn word(text: &str, t0_ms: i64, t1_ms: i64) -> Unit<'_> {
    Unit {
      text: Cow::Borrowed(text),
      t0_ms,
      t1_ms,
    }
  }

  fn token(text: &str, word_index: i32, t0_ms: i64, t1_ms: i64) -> Token {
    Token {
      id: 0,
      p: 1.0,
      t0_ms,
      t1_ms,
      seg_index: 0,
      word_index,
      text: text.to_string(),
    }
  }

  fn texts(words: &[TimedWord]) -> Vec<&str> {
    words.iter().map(|w| w.text.as_str()).collect()
  }

  fn transcript_with(kind: TimestampKind, segments: Vec<Segment>) -> Transcript {
    Transcript {
      timestamp_kind: kind,
      segments,
      ..Default::default()
    }
  }

  #[test]
  fn rows_are_ignored_when_the_family_reports_no_timestamps() {
    // moonshine-streaming fills in a segment while reporting None; its
    // times are all zero, so using it would stamp everything at 0.
    let rows = vec![Segment {
      text: "the whole transcript".into(),
      ..Default::default()
    }];

    assert!(units(&transcript_with(TimestampKind::None, rows.clone())).is_empty());
    assert_eq!(
      units(&transcript_with(TimestampKind::Segment, rows)).len(),
      1
    );
  }

  #[test]
  fn native_commit_publishes_the_hypothesis_the_library_failed_to_commit() {
    // What nemotron-3.5-asr-streaming-0.6b reports two chunks in: the tokens
    // join to "  Guten Morgen" while the hypothesis is normalized, so the
    // library's committed prefix is still empty.
    assert_eq!(
      native_committed("", "Guten Morgen", ""),
      Some("Guten Morgen")
    );
    assert_eq!(
      native_committed("", "Guten Morgen und herzlich", "Guten Morgen"),
      Some("Guten Morgen und herzlich")
    );
    // Across a stripped "<de-DE>" tag the hypothesis keeps one space.
    assert_eq!(
      native_committed("", "Webinar. Mein Name", "Webinar."),
      Some("Webinar. Mein Name")
    );
  }

  #[test]
  fn native_commit_never_rewinds_or_rewrites() {
    // No growth: nothing new to publish.
    assert_eq!(native_committed("", "Guten Morgen", "Guten Morgen"), None);
    // A hypothesis that no longer extends the published text is ignored, and
    // the library's own prefix is used only if it still extends it.
    assert_eq!(native_committed("", "Gute Morgen", "Guten Morgen"), None);
    assert_eq!(
      native_committed("Guten Morgen und", "Gute Morgen und", "Guten Morgen"),
      Some("Guten Morgen und")
    );
  }

  #[test]
  fn native_commit_defers_to_a_library_that_reports_the_prefix() {
    // A fixed library commits the whole hypothesis itself.
    assert_eq!(
      native_committed("Guten Morgen", "Guten Morgen", ""),
      Some("Guten Morgen")
    );
    assert!(commits_every_token("parakeet"));
    assert!(!commits_every_token("whisper"));
  }

  #[test]
  fn native_commit_yields_timed_words_from_the_reported_tokens() {
    // The exact token run nemotron-3.5 emits, bare boundary piece first.
    let tokens = [
      token(" ", -1, 0, 80),
      token(" G", -1, 80, 160),
      token("u", -1, 160, 240),
      token("ten", -1, 240, 320),
      token(" M", -1, 400, 480),
      token("or", -1, 480, 560),
      token("gen", -1, 560, 640),
    ];
    let committed = native_committed("", "Guten Morgen", "").unwrap();

    let mut tracker = CommitTracker::default();
    let words = tracker.take_new(committed, &units_from_tokens(&tokens), 1_050);
    assert_eq!(texts(&words), ["Guten"]);
    // "Morgen" is the trailing row: released once the text has settled.
    let words = tracker.take_new(committed, &units_from_tokens(&tokens), 1_600);
    assert_eq!(texts(&words), ["Morgen"]);
  }

  #[test]
  fn joins_sub_word_tokens_by_word_index() {
    // "Satya and" as the streaming families actually deliver it.
    let tokens = [
      token(" Sat", 0, 0, 200),
      token("ya", 0, 200, 400),
      token(" and", 1, 400, 600),
    ];

    let units = units_from_tokens(&tokens);
    assert_eq!(units.len(), 2);
    assert_eq!(units[0].text, " Satya");
    assert_eq!((units[0].t0_ms, units[0].t1_ms), (0, 400));
    assert_eq!(units[1].text, " and");
  }

  #[test]
  fn joins_tokens_by_leading_space_without_a_word_index() {
    let tokens = [
      token(" Sat", -1, 0, 200),
      token("ya", -1, 200, 400),
      token(" and", -1, 400, 600),
    ];

    let units = units_from_tokens(&tokens);
    assert_eq!(units.len(), 2);
    assert_eq!(units[0].text, " Satya");
    assert_eq!(units[1].text, " and");
  }

  #[test]
  fn agreement_groups_raw_sentencepiece_tokens_at_their_original_times() {
    let transcript = Transcript {
      timestamp_kind: TimestampKind::Token,
      text: "Привет мир! café noir".into(),
      tokens: vec![
        token("▁При", -1, 0, 40),
        token("вет", -1, 40, 80),
        token("▁мир", -1, 120, 160),
        token("!", -1, 160, 200),
        token("▁", -1, 200, 240),
        token("caf", -1, 240, 280),
        token("<0xC3>", -1, 280, 320),
        token("<0xA9>", -1, 320, 360),
        token("▁noir", -1, 360, 400),
      ],
      ..Default::default()
    };
    let words = agreement_words(&transcript);
    let spans: Vec<_> = words
      .iter()
      .map(|w| (w.text.as_str(), w.t0_ms, w.t1_ms))
      .collect();
    assert_eq!(
      spans,
      [
        ("Привет", 0, 80),
        ("мир!", 120, 200),
        ("café", 240, 360),
        ("noir", 360, 400),
      ]
    );
  }

  #[test]
  fn a_whitespace_token_separates_words() {
    let tokens = [
      token("hello", -1, 0, 200),
      token(" ", -1, 200, 210),
      token("world", -1, 210, 400),
    ];

    let units = units_from_tokens(&tokens);
    assert_eq!(units.len(), 2);
    assert_eq!(units[0].text, "hello");
    assert_eq!(units[1].text, "world");
  }

  #[test]
  fn holds_back_a_word_that_is_still_growing() {
    let mut tracker = CommitTracker::default();

    // The family committed a character prefix that lands mid-word: the
    // snapshot's trailing row is "Ur", but the word is "Urdu".
    let units = [word("the", 0, 200), word("Ur", 200, 400)];
    let emitted = tracker.take_new("the Ur", &units, 400);
    assert_eq!(texts(&emitted), ["the"]);

    // Next snapshot joined the continuation onto the same row. Because we
    // never published "Ur", the whole word goes out now.
    let units = [
      word("the", 0, 200),
      word("Urdu", 200, 500),
      word("poetry", 500, 800),
    ];
    let emitted = tracker.take_new("the Urdu poetry", &units, 800);
    assert_eq!(texts(&emitted), ["Urdu"]);

    // And finalize releases the last one.
    let emitted = tracker.take_final("the Urdu poetry", &units, 800);
    assert_eq!(texts(&emitted), ["poetry"]);
  }

  #[test]
  fn releases_a_settled_row_without_waiting_for_a_successor() {
    let mut tracker = CommitTracker::default();
    let units = [word("the", 0, 200), word("Urdu", 200, 500)];

    // At the committed edge the trailing row is still ambiguous, so it
    // waits, exactly as it would mid-sentence.
    assert_eq!(texts(&tracker.take_new("the Urdu", &units, 500)), ["the"]);
    assert_eq!(tracker.pending(), Some((200, 500)));

    // Silence follows: no new text will ever arrive to push it out. Once the
    // family has finalized well past the row, the ambiguity is resolved and
    // it goes without a successor.
    assert!(tracker.pending_is_settled(1_000));
    assert_eq!(
      texts(&tracker.take_new("the Urdu", &units, 1_000)),
      ["Urdu"]
    );
    assert_eq!(tracker.pending(), None);
  }

  #[test]
  fn a_row_at_the_committed_edge_is_not_settled() {
    let mut tracker = CommitTracker::default();
    let units = [word("the", 0, 200), word("Ur", 200, 400)];
    tracker.take_new("the Ur", &units, 400);

    // Only 100ms past the row: still inside the window where the family may
    // yet extend "Ur" into "Urdu".
    assert!(!tracker.pending_is_settled(500));
  }

  /// These families place a word's end timestamp well behind the audio edge
  /// while still appending characters to it, so the row's own `t1_ms` is no
  /// evidence that its text is final. Anchoring the settle margin there
  /// published "import" for "important" and dropped sentence-final
  /// punctuation, which in turn stopped downstream seeing sentence ends.
  #[test]
  fn a_row_still_growing_is_not_settled_however_old_its_timestamp() {
    let mut tracker = CommitTracker::default();

    // The row ends at 400ms but the family is already 2s into the audio -
    // a huge margin by the row's own clock.
    let units = [word("all", 0, 200), word("import", 200, 400)];
    assert_eq!(
      texts(&tracker.take_new("all import", &units, 2_000)),
      ["all"]
    );
    assert!(
      !tracker.pending_is_settled(2_000),
      "text that just grew must not count as settled"
    );

    // It was still growing, and the next snapshot proves it.
    let units = [word("all", 0, 200), word("important", 200, 450)];
    assert!(tracker.take_new("all important", &units, 2_100).is_empty());

    // Now the family consumes half a second without appending anything.
    assert!(tracker.pending_is_settled(2_600));
    assert_eq!(
      texts(&tracker.take_new("all important", &units, 2_600)),
      ["important"]
    );
  }

  #[test]
  fn the_frontier_never_passes_a_pending_row() {
    let mut tracker = CommitTracker::default();
    let units = [word("the", 0, 200), word("Urdu", 200, 500)];
    tracker.take_new("the Urdu", &units, 500);

    // Closing the timeline at 500 would strand "Urdu", which starts at 200
    // and has not gone out yet.
    assert_eq!(tracker.frontier(500), 200);
  }

  #[test]
  fn the_frontier_follows_the_committed_edge_when_nothing_waits() {
    let mut tracker = CommitTracker::default();
    let units = [word("the", 0, 200)];

    // Finalizing empties the queue, so nothing constrains the timeline and
    // silence can be closed all the way to the committed edge.
    tracker.take_final("the", &units, 30_000);
    assert_eq!(tracker.pending(), None);
    assert_eq!(tracker.frontier(30_000), 30_000);
  }

  #[test]
  fn emits_each_word_once_as_the_prefix_grows() {
    let mut tracker = CommitTracker::default();
    let words = vec![word(" hello", 0, 500), word(" world", 500, 900)];

    // The trailing row is always held back, so one row alone emits nothing.
    assert!(tracker.take_new("hello", &words[..1], 500).is_empty());

    let first = tracker.take_new("hello world", &words, 900);
    assert_eq!(texts(&first), ["hello"]);
    assert_eq!(first[0].t0_ms, 0);
    assert_eq!(first[0].t1_ms, 500);

    // Same snapshot again: nothing new.
    assert!(tracker.take_new("hello world", &words, 900).is_empty());

    let second = tracker.take_final("hello world", &words, 900);
    assert_eq!(texts(&second), ["world"]);
  }

  #[test]
  fn withholds_words_the_prefix_does_not_cover_yet() {
    let mut tracker = CommitTracker::default();
    // The snapshot runs ahead of the committed prefix: only "hello" is
    // committed, so "world" and "again" are still tentative.
    let words = vec![
      word(" hello", 0, 500),
      word(" world", 500, 900),
      word(" again", 900, 1_200),
    ];
    assert!(tracker.take_new("hello", &words, 1_200).is_empty());

    // Now "hello world" is committed, which proves "hello" ended.
    let emitted = tracker.take_new("hello world", &words, 1_200);
    assert_eq!(texts(&emitted), ["hello"]);

    // The tentative word did get rewritten. We never pushed it, so the
    // corrected version is what goes out.
    let words = vec![
      word(" hello", 0, 500),
      word(" word", 500, 950),
      word(" again", 950, 1_200),
    ];
    let emitted = tracker.take_new("hello word again", &words, 1_200);
    assert_eq!(texts(&emitted), ["word"]);
  }

  #[test]
  fn tolerates_spacing_and_punctuation_differences() {
    let mut tracker = CommitTracker::default();
    // Committed text carries punctuation and normalized spacing that the
    // rows do not. "world" is the trailing row, so it waits.
    let words = vec![word("hello", 0, 500), word("world", 500, 900)];

    let emitted = tracker.take_new("Hmm... hello, world!", &words, 900);
    assert_eq!(texts(&emitted), ["hello,"]);
    assert_eq!(
      texts(&tracker.take_final("Hmm... hello, world!", &words, 900)),
      ["world!"]
    );
  }

  #[test]
  fn preserves_quotes_on_the_word_they_surround() {
    let mut tracker = CommitTracker::default();
    let words = vec![
      word("he", 0, 100),
      word("said", 100, 200),
      word("hello", 200, 300),
    ];

    assert_eq!(
      texts(&tracker.take_final("he said \"hello.\"", &words, 300)),
      ["he", "said", "\"hello.\""]
    );
  }

  #[test]
  fn clamps_to_the_families_drain_point() {
    let mut tracker = CommitTracker::default();
    let words = vec![word("hello", 0, 500), word("world", 500, 900)];

    // Text says both are committed, but the family has only drained 600ms
    // — and "world" is the trailing row anyway.
    let emitted = tracker.take_new("hello world", &words, 600);
    assert_eq!(texts(&emitted), ["hello"]);

    // A third row proves "world" ended, and the drain point now covers it.
    let words = vec![
      word("hello", 0, 500),
      word("world", 500, 900),
      word("again", 900, 1_200),
    ];
    let emitted = tracker.take_new("hello world again", &words, 900);
    assert_eq!(texts(&emitted), ["world"]);
  }

  #[test]
  fn ignores_the_drain_point_when_the_family_reports_none() {
    let mut tracker = CommitTracker::default();
    let words = vec![word("hello", 0, 500), word("world", 500, 900)];

    let emitted = tracker.take_new("hello world", &words, 0);
    assert_eq!(texts(&emitted), ["hello"]);
  }

  #[test]
  fn finalize_flushes_everything_left() {
    let mut tracker = CommitTracker::default();
    let words = vec![word("hello", 0, 500), word("world", 500, 900)];

    assert_eq!(
      texts(&tracker.take_new("hello world", &words, 500)),
      ["hello"]
    );
    assert_eq!(
      texts(&tracker.take_final("hello world", &words, 900)),
      ["world"]
    );
    assert!(tracker.take_final("hello world", &words, 900).is_empty());
  }

  #[test]
  fn untimed_fallback_emits_the_committed_delta() {
    let mut tracker = CommitTracker::default();

    let first = tracker.take_new("hello", &[], 500);
    assert_eq!(texts(&first), ["hello"]);
    assert_eq!((first[0].t0_ms, first[0].t1_ms), (0, 500));

    let second = tracker.take_new("hello world", &[], 900);
    assert_eq!(texts(&second), ["world"]);
    assert_eq!((second[0].t0_ms, second[0].t1_ms), (500, 900));

    assert!(tracker.take_new("hello world", &[], 900).is_empty());
  }

  #[test]
  fn handles_multibyte_text() {
    let mut tracker = CommitTracker::default();
    let words = vec![word("dörrhandtaget", 0, 500), word("på", 500, 700)];

    let emitted = tracker.take_final("dörrhandtaget på", &words, 700);
    assert_eq!(texts(&emitted), ["dörrhandtaget", "på"]);
  }

  #[test]
  fn skips_empty_word_rows() {
    let mut tracker = CommitTracker::default();
    let words = vec![
      word(" ", 0, 10),
      word("hello", 10, 500),
      word("there", 500, 800),
    ];

    let emitted = tracker.take_new("hello there", &words, 800);
    assert_eq!(texts(&emitted), ["hello"]);
  }

  fn joined(units: &[Unit]) -> String {
    units.iter().map(|unit| unit.text.as_ref()).collect()
  }

  /// The utterance that took a broadcast down: continuous Japanese, no
  /// spaces anywhere.
  const UTTERANCE: &str =
    "今日は一時間の会話ですトピックが十個あります最初のトピックは子供の時の話";

  #[test]
  fn a_long_spaceless_word_row_is_split_per_character() {
    let transcript = Transcript {
      timestamp_kind: TimestampKind::Word,
      words: vec![transcribe_cpp::Word {
        text: "今日は会話".into(),
        t0_ms: 1_000,
        t1_ms: 2_000,
        ..Default::default()
      }],
      ..Default::default()
    };

    let units = units(&transcript);
    assert_eq!(
      units.iter().map(|u| u.text.as_ref()).collect::<Vec<_>>(),
      ["今", "日", "は", "会", "話"]
    );
    // The row's span is shared out evenly and tiled exactly.
    let spans: Vec<_> = units.iter().map(|u| (u.t0_ms, u.t1_ms)).collect();
    assert_eq!(
      spans,
      [
        (1_000, 1_200),
        (1_200, 1_400),
        (1_400, 1_600),
        (1_600, 1_800),
        (1_800, 2_000)
      ]
    );
  }

  #[test]
  fn spaced_rows_are_left_alone() {
    // Whisper segments are whole sentences; only spaceless text is split.
    let rows = vec![Segment {
      text: " Hello there, world.".into(),
      t0_ms: 0,
      t1_ms: 900,
      ..Default::default()
    }];
    let transcript = transcript_with(TimestampKind::Segment, rows);
    let units = units(&transcript);
    assert_eq!(units.len(), 1);
    assert!(matches!(units[0].text, Cow::Borrowed(_)));
  }

  #[test]
  fn latin_runs_inside_spaceless_text_stay_whole() {
    let units = split_spaceless(vec![word(" 今日はAIの OpenAI話", 0, 1_000)]);
    assert_eq!(
      units.iter().map(|u| u.text.as_ref()).collect::<Vec<_>>(),
      [" 今", "日", "は", "AI", "の", " OpenAI", "話"]
    );
    // Weighted by visible characters: 1+1+1+2+1+6+1 = 13.
    assert_eq!((units[3].t0_ms, units[3].t1_ms), (230, 384));
    assert_eq!(units.last().unwrap().t1_ms, 1_000);
    assert_eq!(units[0].t0_ms, 0);
    assert!(units.windows(2).all(|pair| pair[0].t1_ms == pair[1].t0_ms));
  }

  #[test]
  fn the_split_is_prefix_stable_as_a_row_grows() {
    // A growing row must only ever append pieces, or an index the tracker
    // already emitted would come to mean different text.
    let mut previous: Vec<String> = Vec::new();
    for end in UTTERANCE.char_indices().map(|(i, c)| i + c.len_utf8()) {
      let units = split_spaceless(vec![word(&UTTERANCE[..end], 0, end as i64)]);
      let texts: Vec<String> = units.iter().map(|u| u.text.to_string()).collect();
      assert!(
        texts.starts_with(&previous),
        "{texts:?} rewrote {previous:?}"
      );
      assert_eq!(texts.concat(), &UTTERANCE[..end]);
      previous = texts;
    }
  }

  #[test]
  fn spaceless_tokens_start_their_own_rows() {
    // How a streaming family hands over Japanese: no spaces, and a single
    // word index for the whole utterance. Joined by index this is one row.
    let tokens = [
      token("今日", 0, 0, 300),
      token("は", 0, 300, 450),
      token("会", 0, 450, 600),
      token("話", 0, 600, 750),
      token("です", 0, 750, 1_000),
    ];
    let units = units_from_tokens(&tokens);
    assert_eq!(
      units.iter().map(|u| u.text.as_ref()).collect::<Vec<_>>(),
      ["今日", "は", "会", "話", "です"]
    );
    assert_eq!((units[1].t0_ms, units[1].t1_ms), (300, 450));

    // Without a word index the leading-space rule applies, with the same
    // result.
    let tokens = [token("今日", -1, 0, 300), token("は", -1, 300, 450)];
    assert_eq!(units_from_tokens(&tokens).len(), 2);

    // And multi-character tokens are split too, once they reach `units`.
    let transcript = Transcript {
      timestamp_kind: TimestampKind::Token,
      tokens: vec![token("今日", 0, 0, 300), token("は", 0, 300, 450)],
      ..Default::default()
    };
    assert_eq!(
      super::units(&transcript)
        .iter()
        .map(|u| (u.text.as_ref(), u.t0_ms, u.t1_ms))
        .collect::<Vec<_>>(),
      [("今", 0, 150), ("日", 150, 300), ("は", 300, 450)]
    );
  }

  #[test]
  fn a_latin_word_next_to_spaceless_tokens_keeps_its_sub_word_pieces() {
    let tokens = [
      token("今日", 0, 0, 300),
      token("Open", 0, 300, 450),
      token("AI", 0, 450, 600),
      token("の", 0, 600, 700),
    ];
    let units = units_from_tokens(&tokens);
    assert_eq!(
      units.iter().map(|u| u.text.as_ref()).collect::<Vec<_>>(),
      ["今日", "OpenAI", "の"]
    );
  }

  /// Simulate a streaming family committing continuous Japanese one token
  /// at a time, and check captions keep flowing and the frontier keeps up.
  #[test]
  fn continuous_spaceless_speech_streams_and_the_frontier_advances() {
    let characters: Vec<char> = UTTERANCE.chars().collect();
    let tokens: Vec<Token> = characters
      .iter()
      .enumerate()
      .map(|(index, character)| {
        let t0_ms = index as i64 * 150;
        // One word index for the whole utterance, as the family reports it.
        token(&character.to_string(), 0, t0_ms, t0_ms + 150)
      })
      .collect();

    let mut tracker = CommitTracker::default();
    let mut emitted = Vec::new();
    for count in 1..=tokens.len() {
      let committed: String = characters[..count].iter().collect();
      // The family has drained exactly as far as the last committed token.
      let audio_committed_ms = count as i64 * 150;
      let transcript = Transcript {
        timestamp_kind: TimestampKind::Token,
        tokens: tokens[..count].to_vec(),
        ..Default::default()
      };
      let words = tracker.take_new(&committed, &units(&transcript), audio_committed_ms);
      emitted.extend(words);

      // One row of holdback: every character but the newest is already out,
      // and the timeline is closed up to the start of the one waiting.
      assert_eq!(emitted.len(), count - 1, "stalled after {count} tokens");
      assert_eq!(
        tracker.frontier(audio_committed_ms),
        audio_committed_ms - 150,
        "frontier froze after {count} tokens"
      );
    }

    // Silence settles the last character out without a successor.
    let committed: String = characters.iter().collect();
    let transcript = Transcript {
      timestamp_kind: TimestampKind::Token,
      tokens: tokens.clone(),
      ..Default::default()
    };
    let end_ms = tokens.len() as i64 * 150;
    emitted.extend(tracker.take_new(&committed, &units(&transcript), end_ms + HOLDBACK_SETTLE_MS));
    assert_eq!(texts(&emitted).concat(), UTTERANCE);
    assert_eq!(
      tracker.frontier(end_ms + HOLDBACK_SETTLE_MS),
      end_ms + HOLDBACK_SETTLE_MS
    );
    // Timing comes from the tokens, in order.
    assert!(
      emitted
        .windows(2)
        .all(|pair| pair[0].t1_ms <= pair[1].t0_ms)
    );
  }

  /// Same utterance, but from a family that aligns words: it reports one
  /// spaceless "word" that grows with every snapshot.
  #[test]
  fn a_growing_spaceless_word_row_streams_too() {
    let characters: Vec<char> = UTTERANCE.chars().collect();
    let mut tracker = CommitTracker::default();
    let mut emitted = Vec::new();
    for count in 1..=characters.len() {
      let committed: String = characters[..count].iter().collect();
      let audio_committed_ms = count as i64 * 150;
      let transcript = Transcript {
        timestamp_kind: TimestampKind::Word,
        words: vec![transcribe_cpp::Word {
          text: committed.clone(),
          t0_ms: 0,
          t1_ms: audio_committed_ms,
          ..Default::default()
        }],
        ..Default::default()
      };
      emitted.extend(tracker.take_new(&committed, &units(&transcript), audio_committed_ms));
      assert_eq!(emitted.len(), count - 1);
      assert!(tracker.frontier(audio_committed_ms) >= audio_committed_ms - 150);
    }
    assert_eq!(
      texts(&emitted).concat(),
      characters[..characters.len() - 1]
        .iter()
        .collect::<String>()
    );
  }

  #[test]
  fn spaceless_rows_pick_up_punctuation_only_the_transcript_carries() {
    let mut tracker = CommitTracker::default();
    let rows = [word("です", 0, 400), word("次", 400, 600)];
    let transcript_rows = split_spaceless(rows.to_vec());
    let emitted = tracker.take_final("です。次、", &transcript_rows, 600);
    assert_eq!(texts(&emitted), ["で", "す。", "次、"]);
    assert_eq!(texts(&emitted).concat(), "です。次、");
  }

  #[test]
  fn a_row_that_never_settles_cannot_pin_the_frontier() {
    // A spaced-script word that keeps growing for far longer than any word
    // should, e.g. an unsplittable script spoken without pause.
    let mut tracker = CommitTracker::default();
    let mut text = String::from("a ");
    for step in 1..=40i64 {
      text.push('b');
      let audio_committed_ms = step * 250;
      let units = [word("a", 0, 100), word(&text[2..], 100, audio_committed_ms)];
      tracker.take_new(&text, &units, audio_committed_ms);
      assert_eq!(tracker.pending().map(|(t0, _)| t0), Some(100));
      let frontier = tracker.frontier(audio_committed_ms);
      if audio_committed_ms - 100 <= MAX_PENDING_SPAN_MS {
        // Still a plausible word: it holds the frontier exactly.
        assert_eq!(frontier, 100);
      } else {
        assert!(frontier <= audio_committed_ms);
        assert!(
          frontier >= audio_committed_ms - MAX_PENDING_SPAN_MS,
          "frontier {frontier} trails {audio_committed_ms} by more than the bound"
        );
      }
    }
    // Close to the row, the row still holds the frontier exactly.
    assert_eq!(tracker.frontier(1_000), 100);
  }

  #[test]
  fn an_ordinary_pending_word_holds_the_frontier_however_far_audio_runs() {
    // The cap is for runaway rows only. A normal word waiting behind a
    // committed prefix that lags the audio keeps the frontier at its start,
    // exactly as before.
    let mut tracker = CommitTracker::default();
    let units = [word("the", 0, 200), word("Urdu", 200, 500)];
    tracker.take_new("the Urdu", &units, 500);
    assert_eq!(tracker.frontier(500), 200);
    assert_eq!(tracker.frontier(10_000), 200);
  }

  #[test]
  fn spaced_tokens_are_joined_exactly_as_before() {
    // German and Spanish sub-word pieces, with accents and punctuation:
    // nothing here is spaceless, so nothing is split.
    let tokens = [
      token(" Grü", 0, 0, 100),
      token("ße", 0, 100, 200),
      token(" aus", 1, 200, 300),
      token(" Espa", 2, 300, 400),
      token("ña,", 2, 400, 500),
    ];
    let transcript = Transcript {
      timestamp_kind: TimestampKind::Token,
      tokens: tokens.to_vec(),
      ..Default::default()
    };
    let units = units(&transcript);
    assert_eq!(
      units
        .iter()
        .map(|u| (u.text.as_ref(), u.t0_ms, u.t1_ms))
        .collect::<Vec<_>>(),
      [
        (" Grüße", 0, 200),
        (" aus", 200, 300),
        (" España,", 300, 500)
      ]
    );
    assert_eq!(units, units_from_tokens(&tokens));
  }

  #[test]
  fn joins_reconstruct_the_committed_text() {
    let units = split_spaceless(vec![word(UTTERANCE, 0, 6_000)]);
    assert_eq!(joined(&units), UTTERANCE);
    assert_eq!(units.len(), UTTERANCE.chars().count());
  }

  #[test]
  fn offline_cjk_rows_preserve_decoded_boundaries_and_original_times() {
    let text = "しかし、25年后用「OpenAI API」和　中文。";
    let inputs = [
      "しかし",
      "2",
      "5",
      "年",
      "后",
      "用",
      "Open",
      "AI",
      "API",
      "和",
      "中文",
    ];
    let transcript = Transcript {
      text: text.to_string(),
      timestamp_kind: TimestampKind::Word,
      words: inputs
        .iter()
        .enumerate()
        .map(|(index, text)| transcribe_cpp::Word {
          text: (*text).to_string(),
          t0_ms: 100 + index as i64 * 200,
          t1_ms: 250 + index as i64 * 200,
          ..Default::default()
        })
        .collect(),
      ..Default::default()
    };
    let words = offline_words(&transcript).unwrap();
    assert_eq!(
      texts(&words),
      [
        "しかし、",
        "2",
        "5",
        "年",
        "后",
        "用",
        "「Open",
        "AI",
        "API」",
        "和",
        "中文。"
      ]
    );
    let reconstructed: String = words
      .iter()
      .flat_map(|word| [word.separator.as_deref().unwrap(), &word.text])
      .collect();
    assert_eq!(reconstructed, text);
    assert_eq!(words.len(), transcript.words.len());
    for (word, native) in words.iter().zip(&transcript.words) {
      assert_eq!((word.t0_ms, word.t1_ms), (native.t0_ms, native.t1_ms));
    }
  }
}
