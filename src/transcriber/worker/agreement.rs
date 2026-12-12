// SPDX-License-Identifier: MPL-2.0

//! Publish the common prefix of consecutive offline decodes. Word times
//! distinguish repetitions and identify text already published in the retained
//! acoustic context. Only an endpoint or a full model window forces a decision.

use super::{VAD_TAIL_MS, Window, commit, inference_error, overlap_anchor, speech_spans};
use crate::transcriber::commit::TimedWord;
use transcribe_cpp::{RunOptions, Session, TimestampKind, Transcript, VadSession};

const LEFT_CONTEXT_MS: i64 = 3_000;
const RIGHT_CONTEXT_MS: i64 = 1_000;
const TIME_TOLERANCE_MS: i64 = 400;

#[derive(Default)]
pub(super) struct Agreement {
  /// Only the unpublished suffix of the preceding hypothesis.
  draft: Vec<TimedWord>,
  /// Absolute bounds the preceding VAD pass already identified as speech.
  open_span: Option<(i64, i64)>,
  /// Context immediately before the last commit, for a shifted alignment.
  penultimate: Option<TimedWord>,
  empty_pass: bool,
}

#[derive(Clone, Copy)]
enum Pass {
  Open,
  Limit { cutoff: i64 },
  End,
}

impl Agreement {
  pub(super) fn reset(&mut self) {
    *self = Self::default();
  }

  pub(super) fn infer(
    &mut self,
    session: &mut Session,
    config: &super::Config,
    options: &RunOptions,
    window: &mut Window,
    drain: bool,
    vad: Option<&mut VadSession>,
  ) -> Result<Vec<TimedWord>, Option<String>> {
    let len = window.samples.len();
    let gated = vad.is_some();
    let spans = if let Some(vad) = vad {
      let mut spans = speech_spans(vad, &window.samples, config.vad_threshold)?;
      if let Some((start_ms, end_ms)) = self.open_span.take() {
        let start = window.ms_to_samples(start_ms - window.start_ms).min(len);
        let end = window.ms_to_samples(end_ms - window.start_ms).min(len);
        preserve_open_span(&mut spans, start, end);
      }
      spans
    } else {
      vec![(0, len)]
    };

    self.decode_spans(window, &spans, drain, gated, |samples| {
      session.run(samples, options).map_err(inference_error)
    })
  }

  fn decode_spans(
    &mut self,
    window: &mut Window,
    spans: &[(usize, usize)],
    drain: bool,
    gated: bool,
    mut decode: impl FnMut(&[f32]) -> Result<Transcript, Option<String>>,
  ) -> Result<Vec<TimedWord>, Option<String>> {
    let len = window.samples.len();
    // Retain a possible undetected onset at the end of a quiet window.
    let mut retain = (window.end_ms() - VAD_TAIL_MS).max(window.start_ms);
    let mut frontier = retain;
    let limit = window.ms_to_samples(window.max_ms).max(1);
    let context = LEFT_CONTEXT_MS.min(window.max_ms / 4);
    let mut output = Vec::new();
    let mut open = false;
    for &(mut start, end) in spans {
      loop {
        let run_end = start.saturating_add(limit).min(end);
        let start_ms = window.start_ms + window.samples_to_ms(start);
        let end_ms = window.start_ms + window.samples_to_ms(run_end);
        let closed = run_end == end && (drain || end < len);
        let full = run_end - start == limit && !closed;
        let pass = if closed {
          Pass::End
        } else if full {
          Pass::Limit {
            cutoff: end_ms - RIGHT_CONTEXT_MS.min(window.max_ms / 4),
          }
        } else {
          Pass::Open
        };
        let transcript = decode(&window.samples[start..run_end])?;
        let previously_empty = self.empty_pass;
        let Some(mut words) = self.observe(window, &transcript, start_ms, end_ms, pass) else {
          // A mandatory cut with no timing cannot be reconciled against
          // earlier words. Decode only the unpublished suffix and consume
          // it once, without carrying overlap into the next window.
          let from = start_ms.max(window.emitted_up_to_ms);
          if from < end_ms {
            let suffix = if from == start_ms {
              transcript
            } else {
              let offset = window.ms_to_samples(from - window.start_ms).max(start);
              decode(&window.samples[offset..run_end])?
            };
            let text = suffix.text.trim();
            if !text.is_empty() {
              output.push(TimedWord {
                text: text.to_owned(),
                separator: None,
                ends_span: closed,
                t0_ms: from,
                t1_ms: end_ms,
              });
              window.last_text = text.to_owned();
            }
          }
          window.overlap_word = None;
          window.emitted_up_to_ms = window.emitted_up_to_ms.max(end_ms);
          self.reset();
          if run_end < end {
            start = run_end;
            continue;
          }
          retain = retain.max(end_ms);
          frontier = retain;
          break;
        };
        if closed {
          if let Some(last) = words.last_mut() {
            last.ends_span = true;
          }
          window.overlap_word = None;
          self.penultimate = None;
          output.extend(words);
          retain = retain.max(end_ms);
          frontier = retain;
          break;
        }
        output.extend(words);
        retain = start_ms.max(window.emitted_up_to_ms - context);
        frontier = start_ms.max(window.emitted_up_to_ms);
        open = true;
        if full {
          // A full pass released the prefix even if it had not agreed. Keep
          // context before the first withheld word; if there were no rows,
          // only the tail needs another decode.
          let boundary = self
            .draft
            .first()
            .map_or(end_ms - RIGHT_CONTEXT_MS.min(window.max_ms / 4), |w| {
              w.t0_ms
            });
          retain = retain.max(boundary - context);
          let next = window
            .ms_to_samples(retain - window.start_ms)
            .clamp(start + 1, run_end);
          if run_end < end {
            start = next;
            open = false;
            continue;
          }
        }
        if gated {
          self.open_span = Some((retain, end_ms));
        } else if previously_empty && self.empty_pass {
          retain = retain.max(end_ms - RIGHT_CONTEXT_MS);
          frontier = frontier.max(retain);
        }
        break;
      }
    }
    if !open {
      self.reset();
    }
    window.frontier_ms = window.frontier_ms.max(frontier);
    if !drain {
      window.drop_before(retain);
    }
    Ok(output)
  }

  /// None means an endpoint requires a single cue without word alignment.
  fn observe(
    &mut self,
    window: &mut Window,
    transcript: &Transcript,
    start_ms: i64,
    end_ms: i64,
    pass: Pass,
  ) -> Option<Vec<TimedWord>> {
    let mut words = commit::agreement_words(transcript);
    if !transcript.text.trim().is_empty()
      && (words.is_empty()
        || !matches!(
          transcript.timestamp_kind,
          TimestampKind::Word | TimestampKind::Token
        ))
    {
      if matches!(pass, Pass::Open) {
        // A short onset can have text before the aligner produces usable
        // rows. Retry its audio and require two new timed observations.
        self.draft.clear();
        self.empty_pass = false;
        return Some(Vec::new());
      }
      return None;
    }
    let watermark = window.emitted_up_to_ms;
    let anchor = window.overlap_word.as_ref().and_then(|last| {
      overlap_anchor(&words, start_ms, last)
        .or_else(|| shifted_pair_anchor(&words, start_ms, self.penultimate.as_ref()?, last))
    });
    for word in &mut words {
      word.t0_ms = (start_ms + word.t0_ms).clamp(start_ms, end_ms);
      word.t1_ms = (start_ms + word.t1_ms).clamp(word.t0_ms, end_ms);
    }
    let skip = anchor.map_or_else(
      || {
        words
          .iter()
          .take_while(|w| {
            w.t1_ms < watermark
              || (window.overlap_word.is_some() && (w.t0_ms + w.t1_ms) / 2 <= watermark)
          })
          .count()
      },
      |index| index + 1,
    );
    words.drain(..skip);
    if skip == 0
      && let Some(first) = words.first_mut()
      && !window.last_text.is_empty()
    {
      let spaced = crate::text::needs_space(&window.last_text, &first.text);
      if first.separator.is_some() || !spaced {
        first.separator = Some(if spaced { " ".into() } else { String::new() });
      }
    }
    let count = match pass {
      Pass::Open => self
        .draft
        .iter()
        .zip(&words)
        .take_while(|(prev, now)| same_word(prev, now))
        .count(),
      Pass::End => words.len(),
      Pass::Limit { cutoff } => {
        // A single exceptionally long row cannot fit intact in the next
        // model window. Commit it here to guarantee forward progress.
        words
          .iter()
          .take_while(|w| w.t1_ms <= cutoff || w.t0_ms < start_ms + (end_ms - start_ms) / 2)
          .count()
      }
    };
    self.empty_pass = words.is_empty();
    self.draft = words.split_off(count);
    for word in &mut words {
      word.t0_ms = word.t0_ms.max(window.emitted_up_to_ms);
      word.t1_ms = word.t1_ms.max(word.t0_ms);
      window.emitted_up_to_ms = word.t1_ms;
    }
    if let Some(last) = words.last() {
      self.penultimate = words
        .iter()
        .rev()
        .nth(1)
        .cloned()
        .or_else(|| window.overlap_word.take());
      window.overlap_word = Some(last.clone());
      window.last_text.clone_from(&last.text);
    }
    Some(words)
  }
}

/// After the left edge moves, some models shift the timing of the entire
/// phrase. Require two distinct adjacent words and overlapping phrase times
/// so a new repetition after the commit is still eligible for publication.
fn shifted_pair_anchor(
  words: &[TimedWord],
  start_ms: i64,
  previous: &TimedWord,
  last: &TimedWord,
) -> Option<usize> {
  let first_key = super::word_key(&previous.text);
  let last_key = super::word_key(&last.text);
  if first_key.is_empty() || last_key.is_empty() || first_key == last_key {
    return None;
  }
  words
    .windows(2)
    .enumerate()
    .filter_map(|(i, pair)| {
      if start_ms + pair[0].t0_ms >= last.t1_ms || start_ms + pair[1].t1_ms <= previous.t0_ms {
        return None;
      }
      let deltas = [
        start_ms + pair[0].t0_ms - previous.t0_ms,
        start_ms + pair[0].t1_ms - previous.t1_ms,
        start_ms + pair[1].t0_ms - last.t0_ms,
        start_ms + pair[1].t1_ms - last.t1_ms,
      ];
      (deltas.iter().all(|d| d.abs() <= 800)
        && super::word_key(&pair[0].text) == first_key
        && super::word_key(&pair[1].text) == last_key)
        .then(|| (deltas.iter().map(|d| d.abs()).sum::<i64>(), i + 1))
    })
    .min()
    .map(|(_, index)| index)
}

/// Re-running Silero on trimmed audio can shift the onset forward on every
/// pass. Preserve the previously observed speech until a real endpoint,
/// including when the detector temporarily misses the whole retained span.
fn preserve_open_span(spans: &mut Vec<(usize, usize)>, start: usize, end: usize) {
  if start >= end {
    return;
  }
  let first = spans.partition_point(|&(_, stop)| stop < start);
  let stop = spans.partition_point(|&(begin, _)| begin <= end);
  let bounds = if first < stop {
    (start.min(spans[first].0), end.max(spans[stop - 1].1))
  } else {
    (start, end)
  };
  spans.splice(first..stop, [bounds]);
}

fn same_word(a: &TimedWord, b: &TimedWord) -> bool {
  (a.t0_ms - b.t0_ms).abs() <= TIME_TOLERANCE_MS
    && (a.t1_ms - b.t1_ms).abs() <= TIME_TOLERANCE_MS
    && (a.text == b.text || {
      let key = super::word_key(&a.text);
      !key.is_empty() && key == super::word_key(&b.text)
    })
}

#[cfg(test)]
mod tests {
  use super::super::tests::{transcript, window};
  use super::*;

  #[test]
  fn publish_only_the_agreed_prefix_and_release_the_revision_at_eos() {
    let mut state = Agreement::default();
    let mut window = window(0, 3_000);
    let one = transcript(&[("very", 200, 400), ("fast", 600, 900)]);
    assert!(
      state
        .observe(&mut window, &one, 0, 1_000, Pass::Open)
        .unwrap()
        .is_empty()
    );
    let two = transcript(&[("very", 210, 405), ("very", 600, 890), ("fast", 920, 1_200)]);
    let words = state
      .observe(&mut window, &two, 0, 1_600, Pass::Open)
      .unwrap();
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].text, "very");
    let three = transcript(&[("very", 90, 300), ("very", 480, 780), ("slow", 825, 1_150)]);
    let words = state
      .observe(&mut window, &three, 100, 2_200, Pass::Open)
      .unwrap();
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].text, "very");
    let words = state
      .observe(&mut window, &three, 100, 2_200, Pass::End)
      .unwrap();
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].text, "slow");
    assert!(state.draft.is_empty());
  }

  #[test]
  fn a_later_vad_onset_cannot_trim_known_speech() {
    let mut spans = vec![(400, 900), (1_500, 2_000)];
    preserve_open_span(&mut spans, 150, 600);
    assert_eq!(spans, [(150, 900), (1_500, 2_000)]);
    let mut missing = vec![(1_500, 2_000)];
    preserve_open_span(&mut missing, 150, 900);
    assert_eq!(missing, spans);
  }

  #[test]
  fn shifted_phrase_deduplicates_context_and_keeps_a_real_repetition() {
    let mut state = Agreement::default();
    let mut window = window(0, 5_000);
    let initial = transcript(&[("a", 900, 1_100), ("very", 1_100, 1_400)]);
    state
      .observe(&mut window, &initial, 0, 3_000, Pass::End)
      .unwrap();
    // Both published rows drift ~350 ms on the next decode. The second
    // "very" is new speech, beyond the two-word anchor.
    let shifted = transcript(&[
      ("a", 1_050, 1_250),
      ("very", 1_250, 1_600),
      ("very", 1_620, 1_800),
      ("good", 1_820, 2_100),
    ]);
    let words = state
      .observe(&mut window, &shifted, 200, 3_500, Pass::End)
      .unwrap();
    assert_eq!(
      words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
      ["very", "good"]
    );
    // The pair is also new if it follows the published acoustic interval,
    // even when it repeats the same phrase within the timing tolerance.
    let later = transcript(&[("very", 1_850, 2_050), ("good", 2_100, 2_350)]);
    let words = state
      .observe(&mut window, &later, 500, 4_000, Pass::End)
      .unwrap();
    assert_eq!(words.len(), 2);
  }

  #[test]
  fn silence_progress_keeps_an_onset_and_restart_clears_the_draft() {
    let mut state = Agreement::default();
    let mut window = window(0, 2_000);
    for _ in 0..2 {
      let len = window.samples.len();
      state
        .decode_spans(&mut window, &[(0, len)], false, false, |_| {
          Ok(transcript(&[]))
        })
        .unwrap();
      window.push(&[0.0; 16_000]);
    }
    assert_eq!(window.frontier_ms, 2_000);
    assert_eq!(window.start_ms, 2_000);
    let t = transcript(&[("again", 150, 350)]);
    state
      .observe(&mut window, &t, 2_000, 3_000, Pass::Open)
      .unwrap();
    state.reset();
    window.clear(0);
    assert!(
      state
        .observe(&mut window, &t, 0, 1_000, Pass::Open)
        .unwrap()
        .is_empty()
    );
  }

  #[test]
  fn a_full_window_breaks_unresolved_agreement_and_bounds_every_decode() {
    let mut state = Agreement::default();
    let mut window = window(0, 11_000);
    window.max_ms = 4_000;
    // Simulate one large input buffer, with one marker per second. Derive
    // local word times from the markers even after an overlapping forced cut.
    for (i, sample) in window.samples.iter_mut().enumerate() {
      *sample = (i / 16_000) as f32;
    }
    let len = window.samples.len();
    let output = state
      .decode_spans(&mut window, &[(0, len)], true, false, |samples| {
        assert!(samples.len() <= 64_000);
        let mut rows = Vec::new();
        for (i, pair) in samples.windows(2).enumerate() {
          if pair[0] != pair[1] {
            let ms = (i + 1) as i64 / 16;
            rows.push(("tick", ms, ms + 200));
          }
        }
        Ok(transcript(&rows))
      })
      .unwrap();
    assert_eq!(
      output.iter().map(|w| w.t0_ms).collect::<Vec<_>>(),
      (1..=10).map(|i| i * 1_000).collect::<Vec<_>>()
    );
  }

  #[test]
  fn a_single_unaligned_onset_is_retried_and_case_changes_can_agree() {
    let mut state = Agreement::default();
    let mut window = window(0, 3_000);
    let t = transcript(&[("Store", 100, 400)]);
    assert!(
      state
        .observe(&mut window, &t, 0, 1_000, Pass::Open)
        .unwrap()
        .is_empty()
    );
    let partial = Transcript {
      text: "Store".into(),
      ..Default::default()
    };
    assert!(
      state
        .observe(&mut window, &partial, 0, 1_200, Pass::Open)
        .unwrap()
        .is_empty()
    );
    assert!(!state.empty_pass);
    assert!(
      state
        .observe(&mut window, &t, 0, 1_500, Pass::Open)
        .unwrap()
        .is_empty()
    );
    let punctuated = transcript(&[("store,", 120, 420)]);
    let published = state
      .observe(&mut window, &punctuated, 0, 2_000, Pass::Open)
      .unwrap();
    assert_eq!(published[0].text, "store,");
    assert_eq!(published[0].t1_ms, 420);
    assert!(
      state
        .observe(&mut window, &partial, 0, 2_000, Pass::End)
        .is_none()
    );
  }

  #[test]
  fn unaligned_endpoint_recovers_only_the_unpublished_suffix() {
    let mut state = Agreement::default();
    let mut window = window(0, 3_000);
    let first = transcript(&[("old", 100, 1_000)]);
    state
      .observe(&mut window, &first, 0, 1_000, Pass::End)
      .unwrap();
    let len = window.samples.len();
    let words = state
      .decode_spans(&mut window, &[(0, len)], true, false, |samples| {
        let text = match samples.len() {
          48_000 => "old new",
          32_000 => "new",
          _ => panic!("unexpected suffix length"),
        };
        Ok(Transcript {
          text: text.into(),
          ..Default::default()
        })
      })
      .unwrap();
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].text, "new");
    assert_eq!((words[0].t0_ms, words[0].t1_ms), (1_000, 3_000));
    assert!(window.overlap_word.is_none());
  }

  #[test]
  fn old_words_in_a_quiet_decode_cannot_stall_gaps() {
    let mut state = Agreement::default();
    let mut window = window(0, 1_000);
    for _ in 0..5 {
      let len = window.samples.len();
      state
        .decode_spans(&mut window, &[(0, len)], false, false, |_| {
          Ok(transcript(&[("end", 50, 300)]))
        })
        .unwrap();
      if window.frontier_ms > 300 {
        break;
      }
      window.push(&[0.0; 16_000]);
    }
    assert!(window.frontier_ms >= 3_000);
    assert_eq!(window.start_ms, window.frontier_ms);
  }

  #[test]
  fn changed_time_bounds_do_not_confirm_a_different_occurrence() {
    let mut state = Agreement::default();
    let mut window = window(0, 3_000);
    for start in [100, 1_100] {
      let words = state
        .observe(
          &mut window,
          &transcript(&[("yes", start, start + 100)]),
          0,
          3_000,
          Pass::Open,
        )
        .unwrap();
      assert!(words.is_empty());
    }
  }
}
