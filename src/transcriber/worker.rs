// SPDX-License-Identifier: MPL-2.0

//! The inference thread.
//!
//! [`Session`] is `Send` but not `Sync`, and [`Stream`] mutably borrows the
//! session it came from. That pair cannot be stored in the element's state
//! struct — it is self-referential. Giving the session to a dedicated thread
//! and keeping the stream as a loop local sidesteps the problem entirely: the
//! borrow never has to outlive a stack frame.
//!
//! The element talks to this thread over a bounded command channel (the
//! backpressure knob) and reads results back over an unbounded event channel,
//! so every pad interaction still happens on the streaming thread.
//!
//! [`Stream`]: transcribe_cpp::Stream

use std::sync::mpsc;

use gst::glib;
use gst::prelude::*;
use transcribe_cpp::{
  CancelToken, CommitPolicy, Error, Model, ModelOptions, RunOptions, Session, SessionOptions,
  StreamOptions, Transcript, VadOptions, VadSession, VadSessionOptions,
};

mod agreement;

use super::Mode;
use super::commit::{self, CommitTracker, TimedWord};

/// Window ceiling for a family that reports no maximum audio length.
const DEFAULT_MAX_WINDOW_MS: i64 = 30_000;

/// Everything the worker needs, captured when the element goes to READY.
#[derive(Debug, Clone)]
pub struct Config {
  pub model_path: String,
  pub model_options: ModelOptions,
  pub session_options: SessionOptions,
  pub run_options: RunOptions,
  pub stream_options: StreamOptions,
  pub mode: Mode,
  /// Chunked mode: new audio accumulated before each inference run.
  pub chunk_ms: i64,
  /// Chunked mode: trailing audio whose words are withheld as unstable.
  pub live_edge_offset_ms: i64,
  /// Silero model for the streaming input gate or offline speech segmentation.
  pub vad_model_path: Option<String>,
  pub vad_threshold: f32,
}

/// A loaded Silero VAD session, handed to the element's gate.
pub struct SileroVad {
  pub session: VadSession,
  /// Samples per probability (512, or 32ms at 16 kHz).
  pub frame_samples: usize,
}

/// What the element learned about the model once it was loaded.
#[derive(Debug, Clone)]
pub struct ModelInfo {
  pub native_sample_rate: i32,
  pub arch: String,
  pub variant: String,
  pub backend: String,
  pub languages: Vec<String>,
  pub max_audio_ms: i64,
  /// The finest alignment this family will ever emit. `none` means the
  /// element has to synthesize spans from the family's audio progress.
  pub max_timestamp_kind: &'static str,
  pub supports_streaming: bool,
  pub supports_translate: bool,
  /// Whether the element ended up streaming, after resolving [`Mode::Auto`].
  pub streaming: bool,
  pub chunked_vad: bool,
}

impl ModelInfo {
  pub fn window_limit_ms(&self) -> i64 {
    if self.max_audio_ms > 0 {
      self.max_audio_ms
    } else {
      DEFAULT_MAX_WINDOW_MS
    }
  }
}

pub enum Cmd {
  /// Apply run options for the stream starting on READY -> PAUSED.
  Configure(Box<RunOptions>),
  /// 16 kHz-ish mono f32 samples, at the model's native rate.
  Feed(Vec<f32>),
  /// Flush buffered audio, emit the final text, then start a fresh stream.
  Finalize,
  /// Throw away the stream and start over (flush, seek).
  Restart,
  Stop,
}

pub enum Ev {
  /// The model is loaded. `vad` is set when a Silero model was requested
  /// and the element is streaming, the only mode the gate runs in.
  Ready {
    info: Box<ModelInfo>,
    vad: Option<SileroVad>,
  },
  /// Newly committed words, in stream-relative milliseconds.
  Words {
    words: Vec<TimedWord>,
    is_final: bool,
  },
  /// The volatile suffix, for UI. Never pushed on the src pad.
  Partial(String),
  /// How far into the stream the family has finalized its decision, in
  /// stream-relative milliseconds. Monotonic.
  ///
  /// Text is sparse — silence produces no words at all — so without this the
  /// src pad would go quiet for as long as nobody speaks, and a downstream
  /// aggregator would have nothing to advance on. This is what lets the
  /// element emit gap events instead of nothing.
  Progress {
    committed_ms: i64,
  },
  /// Wall-clock cost of one native call against the audio it consumed. The
  /// element uses the ratio to tell whether it is keeping up with a live
  /// source.
  Compute {
    compute_ms: u64,
    audio_ms: u64,
  },
  /// Ack for [`Cmd::Restart`]: everything before it is stale.
  Restarted,
  /// Ack for [`Cmd::Finalize`]: the stream is fully drained.
  Drained,
  Error(String),
}

pub struct Handle {
  pub cmd_tx: mpsc::SyncSender<Cmd>,
  pub cancel: CancelToken,
  join: Option<std::thread::JoinHandle<()>>,
}

/// Publish a drained stream in timeline order.
///
/// Final words have to precede the final frontier: once downstream receives
/// the progress event it is entitled to treat every earlier instant as
/// decided silence. Conversely, omitting that frontier strands the model's
/// commit holdback whenever a discontinuity restarts the stream before EOS.
fn send_final_output(
  ev_tx: &mpsc::Sender<Ev>,
  words: Vec<TimedWord>,
  drained_ms: i64,
) -> Result<(), ()> {
  ev_tx
    .send(Ev::Words {
      words,
      is_final: true,
    })
    .map_err(|_| ())?;
  ev_tx
    .send(Ev::Progress {
      committed_ms: drained_ms,
    })
    .map_err(|_| ())
}

impl Handle {
  /// Stop the worker and wait for it. Cancels any in-flight compute first,
  /// so this does not block for the length of an inference run.
  pub fn shutdown(mut self) {
    self.cancel.cancel();
    let _ = self.cmd_tx.send(Cmd::Stop);
    if let Some(join) = self.join.take() {
      let _ = join.join();
    }
  }
}

/// Spawn the inference thread. Model loading happens on that thread, so a
/// multi-gigabyte model does not block the state change; the element waits for
/// [`Ev::Ready`] the first time it actually needs the model.
///
/// The event channel is unbounded so the worker can never block emitting a
/// result; backpressure lives entirely in the bounded command channel.
pub fn spawn(
  config: Config,
  queue_len: usize,
  element: glib::WeakRef<gst::Element>,
) -> (Handle, mpsc::Receiver<Ev>) {
  let (cmd_tx, cmd_rx) = mpsc::sync_channel(queue_len);
  let (ev_tx, ev_rx) = mpsc::channel();
  let cancel = CancelToken::new();

  let thread_cancel = cancel.clone();
  let join = std::thread::Builder::new()
    .name("captions-worker".into())
    .spawn(move || {
      if let Err(err) = run(config, thread_cancel, &element, &cmd_rx, &ev_tx) {
        post_progress(
          &element,
          gst::ProgressType::Canceled,
          "failed to load model",
        );
        let _ = ev_tx.send(Ev::Error(err));
      }
    })
    .expect("failed to spawn worker thread");

  (
    Handle {
      cmd_tx,
      cancel,
      join: Some(join),
    },
    ev_rx,
  )
}

/// Post a "loading" progress message on the element's bus.
///
/// This has to come from the worker rather than from the streaming thread: a
/// live pipeline stays in PAUSED until every started progress finishes, and no
/// data flows until it reaches PLAYING. Completing the progress from a
/// dataflow-driven path would deadlock exactly that pipeline.
fn post_progress(element: &glib::WeakRef<gst::Element>, type_: gst::ProgressType, text: &str) {
  let Some(element) = element.upgrade() else {
    return;
  };
  let _ = element.post_message(
    gst::message::Progress::builder(type_, "loading", text)
      .src(&element)
      .build(),
  );
}

fn run(
  config: Config,
  cancel: CancelToken,
  element: &glib::WeakRef<gst::Element>,
  cmd_rx: &mpsc::Receiver<Cmd>,
  ev_tx: &mpsc::Sender<Ev>,
) -> Result<(), String> {
  let model = Model::load_with(&config.model_path, &config.model_options)
    .map_err(|err| format!("failed to load model {}: {err}", config.model_path))?;

  let caps = model.capabilities().map_err(|err| {
    format!(
      "failed to read capabilities of model {}: {err}",
      config.model_path
    )
  })?;
  let streaming = match config.mode {
    Mode::Auto => caps.supports_streaming,
    Mode::Stream => true,
    Mode::Chunked | Mode::ChunkedLive => false,
  };

  if streaming && !caps.supports_streaming {
    return Err(format!(
      "mode=stream requested but model {} ({}) does not support streaming",
      config.model_path,
      model.arch()
    ));
  }

  if config.mode == Mode::ChunkedLive
    && !matches!(
      caps.max_timestamp_kind,
      transcribe_cpp::TimestampKind::Word | transcribe_cpp::TimestampKind::Token
    )
  {
    return Err(format!(
      "mode=chunked-live requires word or token timestamps. {} supports {:?}. Use mode=chunked",
      model.arch(),
      caps.max_timestamp_kind
    ));
  }

  // A shared auto configuration can supply Silero for a streaming model.
  // Keep the original offline fallback unless the caller chose a chunked mode.
  let vad_path = config
    .vad_model_path
    .as_deref()
    .filter(|_| streaming || config.mode != Mode::Auto);
  let info = ModelInfo {
    native_sample_rate: caps.native_sample_rate,
    arch: model.arch(),
    variant: model.variant(),
    backend: model.backend(),
    languages: caps.languages.clone(),
    max_audio_ms: caps.max_audio_ms,
    max_timestamp_kind: match caps.max_timestamp_kind {
      transcribe_cpp::TimestampKind::None => "none",
      transcribe_cpp::TimestampKind::Auto => "auto",
      transcribe_cpp::TimestampKind::Segment => "segment",
      transcribe_cpp::TimestampKind::Word => "word",
      transcribe_cpp::TimestampKind::Token => "token",
    },
    supports_streaming: caps.supports_streaming,
    supports_translate: caps.supports_translate,
    chunked_vad: !streaming && vad_path.is_some(),
    streaming,
  };
  let rate = info.native_sample_rate.max(1) as i64;
  // Whisper and friends cap a single run (30s for whisper); 0 means the
  // family has no practical limit, but an unbounded window would still be a
  // memory leak on silence, so keep a ceiling either way.
  let max_window_ms = info.window_limit_ms();

  let mut vad = vad_path
    .map(|path| load_vad(path, info.native_sample_rate))
    .transpose()?;
  let stream_gate = if streaming { vad.take() } else { None };

  post_progress(element, gst::ProgressType::Complete, "loaded model");

  if ev_tx
    .send(Ev::Ready {
      info: Box::new(info),
      vad: stream_gate,
    })
    .is_err()
  {
    return Ok(());
  }

  // Families that commit every emitted token get their committed prefix from
  // the hypothesis itself; see `commit::native_committed`. An explicit
  // on-finalize policy still means nothing is published early.
  let native_commit = commit::commits_every_token(&model.arch())
    && config.stream_options.commit_policy != CommitPolicy::OnFinalize;

  let mut session = model
    .session_with(&config.session_options)
    .map_err(|err| format!("failed to open session: {err}"))?;
  session.set_cancel_token(&cancel);

  if streaming {
    run_streaming(&mut session, &config, rate, native_commit, cmd_rx, ev_tx)
  } else {
    let mut vad = vad.map(|mut silero| {
      silero.session.set_cancel_token(&cancel);
      silero.session
    });
    run_chunked(
      &mut session,
      &config,
      rate,
      max_window_ms,
      vad.as_mut(),
      cmd_rx,
      ev_tx,
    )
  }
}

/// Load a Silero VAD model and open a streaming session on it.
///
/// It gets a model of its own, so it never contends for the ASR model's
/// compute lock, and one thread: a frame costs well under a millisecond.
fn load_vad(path: &str, asr_rate: i32) -> Result<SileroVad, String> {
  let model = Model::load_with(path, &ModelOptions::default())
    .map_err(|err| format!("failed to load VAD model {path}: {err}"))?;
  let vad = model
    .vad_info()
    .map_err(|err| format!("{path} is not a voice activity detection model: {err}"))?;
  if vad.sample_rate != asr_rate {
    return Err(format!(
      "VAD model {path} runs at {} Hz but the transcription model at {asr_rate} Hz",
      vad.sample_rate
    ));
  }
  let session = model
    .vad_session_with(&VadSessionOptions { n_threads: 1 })
    .map_err(|err| format!("failed to open VAD session on {path}: {err}"))?;
  Ok(SileroVad {
    session,
    frame_samples: vad.frame_samples.max(1) as usize,
  })
}

/// Report what one native call cost against the audio it consumed.
fn report_compute(
  ev_tx: &mpsc::Sender<Ev>,
  started: std::time::Instant,
  audio_ms: u64,
) -> Result<(), ()> {
  ev_tx
    .send(Ev::Compute {
      compute_ms: started.elapsed().as_millis() as u64,
      audio_ms,
    })
    .map_err(|_| ())
}

/// Native streaming: one `feed` per incoming buffer, the family decides when a
/// prefix is stable.
fn run_streaming(
  session: &mut Session,
  config: &Config,
  rate: i64,
  native_commit: bool,
  cmd_rx: &mpsc::Receiver<Cmd>,
  ev_tx: &mpsc::Sender<Ev>,
) -> Result<(), String> {
  let mut run_options = config.run_options.clone();
  let mut pending_feed: Option<Vec<f32>> = None;
  let mut open_now = false;

  'stream: loop {
    // Wait until READY -> PAUSED sends Configure (or the first Feed arrives)
    // before opening the stream, so per-stream options like `language` can be
    // changed while the element is parked in READY.
    while !open_now && pending_feed.is_none() {
      let Ok(cmd) = cmd_rx.recv() else {
        return Ok(());
      };
      match cmd {
        Cmd::Configure(opts) => {
          run_options = *opts;
          open_now = true;
        }
        Cmd::Feed(pcm) => {
          pending_feed = Some(pcm);
        }
        Cmd::Finalize => {
          if ev_tx.send(Ev::Drained).is_err() {
            return Ok(());
          }
        }
        Cmd::Restart => {
          if ev_tx.send(Ev::Restarted).is_err() {
            return Ok(());
          }
        }
        Cmd::Stop => return Ok(()),
      }
    }
    open_now = false;

    // The borrow of `session` lives exactly as long as this scope, which
    // is why the pair never needs a name.
    let mut stream = session
      .stream(&run_options, &config.stream_options)
      .map_err(|err| format!("failed to start stream: {err}"))?;
    let mut tracker = CommitTracker::default();
    // Committed text published so far when `native_commit` is in effect.
    let mut published = String::new();

    loop {
      let cmd = if let Some(pcm) = pending_feed.take() {
        Cmd::Feed(pcm)
      } else {
        let Ok(cmd) = cmd_rx.recv() else {
          return Ok(());
        };
        cmd
      };

      match cmd {
        Cmd::Configure(opts) => {
          run_options = *opts;
          open_now = true;
          continue 'stream;
        }
        Cmd::Feed(pcm) => {
          let audio_ms = pcm.len() as u64 * 1000 / rate.max(1) as u64;
          let started = std::time::Instant::now();

          let update = match stream.feed(&pcm) {
            Ok(update) => update,
            // A cancel token fired: the element is flushing and a
            // Restart is already on its way.
            Err(Error::Aborted { .. }) => continue,
            Err(err) => return Err(format!("feed failed: {err}")),
          };

          if report_compute(ev_tx, started, audio_ms).is_err() {
            return Ok(());
          }

          // Silence never changes the committed *text*, so without this
          // the row held back behind the last spoken word would sit
          // there for the whole pause - and pin the timeline with it.
          let release_settled =
            !update.committed_changed && tracker.pending_is_settled(update.audio_committed_ms);

          let mut text = None;
          let mut native_grew = false;
          if native_commit && (update.committed_changed || update.result_changed) {
            let current = stream.text();
            if let Some(grown) =
              commit::native_committed(&current.committed, &current.full, &published)
            {
              published = grown.to_owned();
              native_grew = true;
            }
            text = Some(current);
          }

          if update.committed_changed || native_grew || release_settled {
            let text = text.take().unwrap_or_else(|| stream.text());
            let committed = if native_commit {
              published.as_str()
            } else {
              text.committed.as_str()
            };
            let snapshot = stream.snapshot();
            log::debug!(
              "commit at {}ms produced {} segment(s), {} word(s), {} token(s) at \
                             {:?} granularity",
              update.audio_committed_ms,
              snapshot.segments.len(),
              snapshot.words.len(),
              snapshot.tokens.len(),
              snapshot.timestamp_kind,
            );
            let words = tracker.take_new(
              committed,
              &commit::units(&snapshot),
              update.audio_committed_ms,
            );
            if !words.is_empty()
              && ev_tx
                .send(Ev::Words {
                  words,
                  is_final: false,
                })
                .is_err()
            {
              return Ok(());
            }
          }

          // Text is sparse; the timeline is not. Report how far the
          // stream is decided so the element can close the gap even
          // when nobody is speaking.
          if ev_tx
            .send(Ev::Progress {
              committed_ms: tracker.frontier(update.audio_committed_ms),
            })
            .is_err()
          {
            return Ok(());
          }

          // Partials are the cheap path: no snapshot, text only. Under
          // `native_commit` the library's tentative suffix is measured from
          // its own (lagging) prefix, so measure from what was published.
          if update.tentative_changed {
            let tentative = if native_commit {
              let full = stream.text().full;
              full
                .strip_prefix(published.as_str())
                .unwrap_or_default()
                .to_owned()
            } else {
              stream.text().tentative
            };
            if ev_tx.send(Ev::Partial(tentative)).is_err() {
              return Ok(());
            }
          }
        }
        Cmd::Finalize => {
          match stream.finalize() {
            Ok(update) => {
              let text = stream.text();
              let snapshot = stream.snapshot();
              // All the audio is consumed by now, so the drain
              // point is what gives the last row a real duration
              // instead of a zero-length one.
              let drained_ms = update.audio_committed_ms.max(update.input_received_ms);
              let words =
                tracker.take_final(&text.committed, &commit::units(&snapshot), drained_ms);
              if send_final_output(ev_tx, words, drained_ms).is_err() {
                return Ok(());
              }
            }
            Err(Error::Aborted { .. }) => (),
            Err(err) => return Err(format!("finalize failed: {err}")),
          }
          if ev_tx.send(Ev::Drained).is_err() {
            return Ok(());
          }
          continue 'stream;
        }
        Cmd::Restart => {
          stream.reset();
          if ev_tx.send(Ev::Restarted).is_err() {
            return Ok(());
          }
          continue 'stream;
        }
        Cmd::Stop => return Ok(()),
      }
    }
  }
}

/// Sliding-window offline inference, for families without a streaming path.
///
/// Without a VAD, trim to the last emitted row. With Silero, keep an open
/// utterance until it ends or reaches the model's limit. Only a forced split
/// needs overlapping audio to preserve words at the boundary.
struct Window {
  samples: Vec<f32>,
  /// How far this window proves nothing more will be emitted, so the element
  /// can close the timeline over silence instead of going quiet.
  frontier_ms: i64,
  /// Stream-relative time of `samples[0]`.
  start_ms: i64,
  /// End of the last row emitted; the low water mark for new text.
  emitted_up_to_ms: i64,
  /// Last published word when a forced split retains acoustic context.
  overlap_word: Option<TimedWord>,
  /// Last published text, for script-aware joins between independent decodes.
  last_text: String,
  pending_samples: usize,
  rate: i64,
  /// Longest window the family accepts in one run.
  max_ms: i64,
}

impl Window {
  fn samples_to_ms(&self, samples: usize) -> i64 {
    samples as i64 * 1000 / self.rate
  }

  fn ms_to_samples(&self, ms: i64) -> usize {
    (ms.max(0) * self.rate / 1000) as usize
  }

  fn push(&mut self, pcm: &[f32]) {
    self.pending_samples += pcm.len();
    self.samples.extend_from_slice(pcm);
  }

  fn end_ms(&self) -> i64 {
    self.start_ms + self.samples_to_ms(self.samples.len())
  }

  /// Rows from `transcript` that are new and stable enough to emit.
  fn harvest(
    &mut self,
    transcript: &Transcript,
    live_edge_offset_ms: i64,
    drain: bool,
  ) -> Vec<TimedWord> {
    let end_ms = self.end_ms();
    let (words, frontier) = self.harvest_span(
      transcript,
      self.start_ms,
      end_ms,
      (!drain).then_some(end_ms - live_edge_offset_ms),
    );
    if !drain {
      // Without a VAD, an empty transcript is the only evidence of silence.
      if words.is_empty() && transcript.text.trim().is_empty() {
        self.emitted_up_to_ms = self.emitted_up_to_ms.max(frontier);
      }
      self.frontier_ms = self.frontier_ms.max(frontier);
    }
    words
  }

  /// Translate a single ASR call's local timestamps back onto the stream.
  /// A completed speech span can be fully committed, including unaligned text.
  fn harvest_span(
    &mut self,
    transcript: &Transcript,
    start_ms: i64,
    end_ms: i64,
    live_cutoff: Option<i64>,
  ) -> (Vec<TimedWord>, i64) {
    let cutoff = live_cutoff.unwrap_or(end_ms).min(end_ms);

    let previous = self.overlap_word.take();
    let units = commit::offline_words(transcript).unwrap_or_else(|| {
      commit::units(transcript)
        .into_iter()
        .map(|unit| TimedWord {
          text: unit.text.trim().to_owned(),
          separator: None,
          ends_span: false,
          t0_ms: unit.t0_ms,
          t1_ms: unit.t1_ms,
        })
        .collect()
    });
    let text = transcript.text.trim();

    if units.is_empty() && text.is_empty() {
      return (Vec::new(), cutoff);
    }

    if units.is_empty() {
      // Text but no alignment (timestamps=none). Only safe to emit on
      // drain, where there is nothing left to re-transcribe and therefore
      // nothing to duplicate.
      if live_cutoff.is_some() {
        return (Vec::new(), start_ms);
      }
      let t0_ms = self.emitted_up_to_ms.max(start_ms);
      let t1_ms = end_ms.max(t0_ms);
      self.emitted_up_to_ms = t1_ms;
      self.last_text = text.to_owned();
      return (
        vec![TimedWord {
          text: text.to_string(),
          separator: None,
          ends_span: false,
          t0_ms,
          t1_ms,
        }],
        t1_ms,
      );
    }

    let mut out = Vec::new();
    let mut withheld_from_ms: Option<i64> = None;
    let prior_watermark = self.emitted_up_to_ms;
    let matched = previous
      .as_ref()
      .and_then(|last| overlap_anchor(&units, start_ms, last));
    for (index, mut unit) in units.into_iter().enumerate() {
      if matched.is_some_and(|last| index <= last) {
        continue;
      }
      let text = unit.text.trim();
      if text.is_empty() {
        // Carries nothing to publish, so it can neither be emitted nor
        // strand the timeline. Whisper returns exactly one of these for
        // every silent window, and treating it as withheld would pin
        // the frontier for as long as nobody spoke.
        continue;
      }

      let t0_ms = (start_ms + unit.t0_ms).clamp(start_ms, end_ms);
      let t1_ms = (start_ms + unit.t1_ms).clamp(t0_ms, end_ms);

      if t1_ms > cutoff {
        // Runs past the live edge, so it is retried against a longer
        // window next time. The timeline cannot be closed over it.
        withheld_from_ms = Some(withheld_from_ms.unwrap_or(i64::MAX).min(t0_ms));
        continue;
      }
      if previous.is_none() && t0_ms < self.emitted_up_to_ms {
        continue;
      }
      // A repeated decode can move the same boundary a few frames. If the
      // previous word changed spelling, assign ownership by the word centre.
      if previous.is_some()
        && (t1_ms <= prior_watermark
          || (matched.is_none() && (t0_ms + t1_ms) / 2 < prior_watermark))
      {
        continue;
      }
      let t0_ms = t0_ms.max(self.emitted_up_to_ms);
      if t1_ms < t0_ms {
        continue;
      }

      // Row zero starts a new decode. Its model text has no separator
      // describing how to join it to the preceding decode.
      if index == 0 && !self.last_text.is_empty() {
        let needs_space = crate::text::needs_space(&self.last_text, text);
        if unit.separator.is_some() || !needs_space {
          unit.separator = Some(if needs_space {
            " ".into()
          } else {
            String::new()
          });
        }
      }
      self.emitted_up_to_ms = t1_ms;
      out.push(TimedWord {
        text: unit.text,
        separator: unit.separator,
        ends_span: false,
        t0_ms,
        t1_ms,
      });
    }

    // Everything up to the live edge has now been considered. Only a row
    // still waiting for a longer window can be emitted below that, so the
    // timeline is closeable up to whichever comes first.
    if let Some(last) = out.last() {
      self.last_text.clone_from(&last.text);
    }
    let frontier = withheld_from_ms.map_or(cutoff, |start| cutoff.min(start));
    (out, frontier)
  }

  /// Drop audio we have already emitted text for.
  ///
  /// If nothing was emitted this run the window keeps growing, so it is also
  /// force-trimmed to `max_ms` — the audio dropped that way is audio the
  /// model was given twice and produced nothing stable for.
  fn trim(&mut self) {
    let mut drop_ms = (self.emitted_up_to_ms - self.start_ms).max(0);

    let length_ms = self.samples_to_ms(self.samples.len());
    if length_ms - drop_ms > self.max_ms {
      let forced = length_ms - drop_ms - self.max_ms;
      log::warn!(
        "window hit the {}ms limit with no stable text; dropping {forced}ms of audio",
        self.max_ms
      );
      drop_ms += forced;
    }

    self.drop_before(self.start_ms + drop_ms);
  }

  fn drop_before(&mut self, time_ms: i64) {
    let drop = self
      .ms_to_samples(time_ms - self.start_ms)
      .min(self.samples.len());
    if drop == 0 {
      return;
    }
    self.samples.drain(..drop);
    self.start_ms += self.samples_to_ms(drop);
    if self
      .overlap_word
      .as_ref()
      .is_some_and(|word| word.t1_ms <= self.start_ms)
    {
      self.overlap_word = None;
    }
    // Nothing before the window start can ever be emitted now.
    self.emitted_up_to_ms = self.emitted_up_to_ms.max(self.start_ms);
  }

  fn clear(&mut self, at_ms: i64) {
    self.samples.clear();
    self.start_ms = at_ms;
    self.emitted_up_to_ms = at_ms;
    self.pending_samples = 0;
    self.overlap_word = None;
    self.last_text.clear();
    self.frontier_ms = at_ms;
  }
}

fn run_chunked(
  session: &mut Session,
  config: &Config,
  rate: i64,
  max_ms: i64,
  mut vad: Option<&mut VadSession>,
  cmd_rx: &mpsc::Receiver<Cmd>,
  ev_tx: &mpsc::Sender<Ev>,
) -> Result<(), String> {
  let mut run_options = config.run_options.clone();
  let mut window = Window {
    samples: Vec::new(),
    start_ms: 0,
    emitted_up_to_ms: 0,
    frontier_ms: 0,
    overlap_word: None,
    last_text: String::new(),
    pending_samples: 0,
    rate,
    max_ms,
  };

  let mut agreement = (config.mode == Mode::ChunkedLive).then(agreement::Agreement::default);

  loop {
    let Ok(cmd) = cmd_rx.recv() else {
      return Ok(());
    };

    match cmd {
      Cmd::Configure(opts) => {
        run_options = *opts;
        if let Some(state) = agreement.as_mut() {
          state.reset();
        }
      }
      Cmd::Feed(pcm) => {
        window.push(&pcm);
        if window.samples_to_ms(window.pending_samples) < config.chunk_ms {
          continue;
        }

        // The chunk of new audio is the real-time budget for this run;
        // re-transcribing the context is overhead we chose to pay.
        let consumed_ms = window.samples_to_ms(window.pending_samples) as u64;
        window.pending_samples = 0;
        let started = std::time::Instant::now();

        let words = match infer(
          session,
          config,
          &run_options,
          &mut window,
          false,
          vad.as_deref_mut(),
          agreement.as_mut(),
        ) {
          Ok(words) => words,
          Err(Some(err)) => return Err(err),
          Err(None) => continue,
        };

        if report_compute(ev_tx, started, consumed_ms).is_err() {
          return Ok(());
        }
        if !words.is_empty()
          && ev_tx
            .send(Ev::Words {
              words,
              is_final: false,
            })
            .is_err()
        {
          return Ok(());
        }
        if vad.is_none() && agreement.is_none() {
          window.trim();
        }

        // `harvest` advances the watermark past a window even when it
        // yielded nothing, so this closes the timeline over silence the
        // same way it closes it over speech.
        if ev_tx
          .send(Ev::Progress {
            committed_ms: window.frontier_ms,
          })
          .is_err()
        {
          return Ok(());
        }
      }
      Cmd::Finalize => {
        let words = match infer(
          session,
          config,
          &run_options,
          &mut window,
          true,
          vad.as_deref_mut(),
          agreement.as_mut(),
        ) {
          Ok(words) => words,
          Err(Some(err)) => return Err(err),
          Err(None) => Vec::new(),
        };
        let drained_ms = window.end_ms();
        if send_final_output(ev_tx, words, drained_ms).is_err() {
          return Ok(());
        }
        window.clear(drained_ms);
        if let Some(state) = agreement.as_mut() {
          state.reset();
        }
        if ev_tx.send(Ev::Drained).is_err() {
          return Ok(());
        }
      }
      Cmd::Restart => {
        window.clear(0);
        if let Some(state) = agreement.as_mut() {
          state.reset();
        }
        if ev_tx.send(Ev::Restarted).is_err() {
          return Ok(());
        }
      }
      Cmd::Stop => return Ok(()),
    }
  }
}

/// `Err(None)` means "aborted, nothing to report" — a cancel token fired.
fn infer(
  session: &mut Session,
  config: &Config,
  run_options: &RunOptions,
  window: &mut Window,
  drain: bool,
  vad: Option<&mut VadSession>,
  agreement: Option<&mut agreement::Agreement>,
) -> Result<Vec<TimedWord>, Option<String>> {
  if window.samples.is_empty() {
    return Ok(Vec::new());
  }

  if let Some(state) = agreement {
    return state.infer(session, config, run_options, window, drain, vad);
  }

  if let Some(vad) = vad {
    return infer_speech(session, config, run_options, window, drain, vad);
  }

  let transcript = session
    .run(&window.samples, run_options)
    .map_err(inference_error)?;

  // Which granularity the family actually produced decides whether we can
  // emit per-word buffers at all, so it is worth seeing in the log.
  log::debug!(
    "run over {}ms produced {} segment(s), {} word(s), {} token(s) at {:?} granularity",
    window.samples_to_ms(window.samples.len()),
    transcript.segments.len(),
    transcript.words.len(),
    transcript.tokens.len(),
    transcript.timestamp_kind,
  );

  Ok(window.harvest(&transcript, config.live_edge_offset_ms, drain))
}

const VAD_SILENCE_MS: i32 = 800;
const VAD_PADDING_MS: i32 = 200;
const VAD_TAIL_MS: i64 = (VAD_SILENCE_MS + VAD_PADDING_MS) as i64;

fn speech_spans(
  vad: &mut VadSession,
  samples: &[f32],
  threshold: f32,
) -> Result<Vec<(usize, usize)>, Option<String>> {
  // Keep ordinary pauses inside a phrase to preserve decoder context.
  let options = VadOptions {
    threshold: f64::from(threshold),
    min_speech_ms: 48,
    min_silence_ms: VAD_SILENCE_MS,
    speech_pad_ms: VAD_PADDING_MS,
    ..VadOptions::default()
  };
  let speech = vad.run(samples, &options).map_err(inference_error)?;
  let mut spans = Vec::with_capacity(speech.segments.len());
  for span in speech.segments {
    let start = usize::try_from(span.start_sample).unwrap_or(usize::MAX);
    let end = usize::try_from(span.end_sample).unwrap_or(usize::MAX);
    if start >= end || end > samples.len() {
      return Err(Some(format!("invalid VAD speech span {start}..{end}")));
    }
    spans.push((start, end));
  }
  Ok(spans)
}

fn infer_speech(
  session: &mut Session,
  config: &Config,
  run_options: &RunOptions,
  window: &mut Window,
  drain: bool,
  vad: &mut VadSession,
) -> Result<Vec<TimedWord>, Option<String>> {
  // Silero closes an unfinished span at the last input sample. Keep that
  // span intact until a real pause, EOS, or the model's input limit.
  // A short unfinished onset can be below the VAD minimum. Keep the
  // detector's closing silence and padding so it can recover that onset.
  let vad_tail_ms = config.live_edge_offset_ms.max(VAD_TAIL_MS);
  let quiet_tail = (window.end_ms() - vad_tail_ms).max(window.start_ms);
  let mut retain = quiet_tail;
  let mut settled = retain;
  let mut words = Vec::new();
  let limit = window.ms_to_samples(window.max_ms).max(1);
  let context_ms = config
    .live_edge_offset_ms
    .clamp(250, 1_000)
    .min(window.max_ms / 4);
  for (mut start, end) in speech_spans(vad, &window.samples, config.vad_threshold)? {
    let open = !drain && end == window.samples.len();
    while start < end {
      let start_ms = window.start_ms + window.samples_to_ms(start);
      let run_end = start.saturating_add(limit).min(end);
      let end_ms = window.start_ms + window.samples_to_ms(run_end);
      if run_end == end && open && end - start < limit {
        retain = start_ms;
        settled = start_ms.max(window.emitted_up_to_ms);
        break;
      }
      let transcript = session
        .run(&window.samples[start..run_end], run_options)
        .map_err(inference_error)?;
      let split = run_end < end || open;
      let cutoff = end_ms - context_ms;
      let overlap = split && can_overlap(&transcript, cutoff - start_ms, end_ms - start_ms);
      let (mut output, frontier) =
        window.harvest_span(&transcript, start_ms, end_ms, overlap.then_some(cutoff));
      // For timed text the decoder can revisit the boundary. With coarse
      // or untimed text there is no reliable way to deduplicate a span.
      let next = if overlap {
        window.overlap_word = output.last().cloned();
        (frontier - context_ms).max(start_ms + window.max_ms / 2)
      } else {
        end_ms
      };
      if !split && let Some(last) = output.last_mut() {
        last.ends_span = true;
      }
      words.extend(output);
      if run_end == end && !open {
        retain = quiet_tail.max(end_ms);
        settled = retain;
        break;
      }
      start = window
        .ms_to_samples(next - window.start_ms)
        .max(start + 1)
        .min(run_end);
      retain = window.start_ms + window.samples_to_ms(start);
      settled = window.emitted_up_to_ms.max(retain);
    }
  }
  window.frontier_ms = window.frontier_ms.max(settled);
  window.emitted_up_to_ms = window.emitted_up_to_ms.max(settled);
  if !drain {
    window.drop_before(retain);
  }
  Ok(words)
}

/// Segment-only and untimed decoders consume each forced block once. A word
/// row covering most of the window likewise cannot be retried with both ends
/// intact inside the model limit.
fn can_overlap(transcript: &Transcript, cutoff_ms: i64, window_ms: i64) -> bool {
  if transcript.timestamp_kind == transcribe_cpp::TimestampKind::None {
    return false;
  }
  if !transcript.words.is_empty() {
    return !transcript
      .words
      .iter()
      .any(|row| row.t0_ms <= window_ms / 2 && row.t1_ms > cutoff_ms);
  }
  transcript.segments.is_empty()
    && !transcript.tokens.is_empty()
    && !transcript
      .tokens
      .iter()
      .any(|row| row.t0_ms <= window_ms / 2 && row.t1_ms > cutoff_ms)
}

/// Find the last committed word in the next decode of the same audio. Time
/// proximity distinguishes two neighbouring occurrences of a repeated word.
fn overlap_anchor(words: &[TimedWord], start_ms: i64, last: &TimedWord) -> Option<usize> {
  let expected = word_key(&last.text);
  if expected.is_empty() {
    return None;
  }
  words
    .iter()
    .enumerate()
    .filter_map(|(index, word)| {
      let end_delta = (start_ms + word.t1_ms - last.t1_ms).abs();
      let start_delta = (start_ms + word.t0_ms - last.t0_ms).abs();
      (end_delta <= 250 && start_delta <= 250 && word_key(&word.text) == expected)
        .then_some((start_delta + end_delta, index))
    })
    .min()
    .map(|(_, index)| index)
}

fn word_key(text: &str) -> String {
  text
    .trim_matches(|c: char| !c.is_alphanumeric())
    .to_lowercase()
}

fn inference_error(error: Error) -> Option<String> {
  match error {
    Error::Aborted { .. } => None,
    err => Some(format!("inference failed: {err}")),
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use transcribe_cpp::{TimestampKind, Timings, Word};

  pub(super) fn window(start_ms: i64, len_ms: i64) -> Window {
    let rate = 16_000;
    Window {
      samples: vec![0.0; (len_ms * rate / 1000) as usize],
      start_ms,
      emitted_up_to_ms: start_ms,
      frontier_ms: start_ms,
      overlap_word: None,
      last_text: String::new(),
      pending_samples: 0,
      rate,
      max_ms: DEFAULT_MAX_WINDOW_MS,
    }
  }

  #[test]
  fn final_output_closes_silence_before_the_drain_marker() {
    let (tx, rx) = mpsc::channel();
    send_final_output(&tx, Vec::new(), 53_990).unwrap();
    tx.send(Ev::Drained).unwrap();

    assert!(matches!(
        rx.recv().unwrap(),
        Ev::Words {
            words,
            is_final: true,
        } if words.is_empty()
    ));
    assert!(matches!(
      rx.recv().unwrap(),
      Ev::Progress {
        committed_ms: 53_990,
      }
    ));
    assert!(matches!(rx.recv().unwrap(), Ev::Drained));
  }

  fn push_silence(w: &mut Window, ms: i64) {
    w.samples
      .extend(std::iter::repeat_n(0.0, (ms * w.rate / 1000) as usize));
  }

  pub(super) fn transcript(words: &[(&str, i64, i64)]) -> Transcript {
    Transcript {
      text: words
        .iter()
        .map(|(t, _, _)| *t)
        .collect::<Vec<_>>()
        .join(" "),
      raw_text: String::new(),
      language: None,
      timestamp_kind: TimestampKind::Word,
      segments: Vec::new(),
      speaker_segments: Vec::new(),
      words: words
        .iter()
        .map(|(text, t0_ms, t1_ms)| Word {
          t0_ms: *t0_ms,
          t1_ms: *t1_ms,
          seg_index: 0,
          first_token: 0,
          n_tokens: 1,
          text: text.to_string(),
        })
        .collect(),
      tokens: Vec::new(),
      timings: Timings::default(),
    }
  }

  #[test]
  fn withholds_words_inside_the_live_edge() {
    let mut w = window(0, 4_000);
    let words = w.harvest(
      &transcript(&[("hello", 100, 500), ("world", 3_800, 3_950)]),
      1_000,
      false,
    );

    // "world" ends after the 3s stability cutoff.
    assert_eq!(
      words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
      ["hello"]
    );
    assert_eq!(w.emitted_up_to_ms, 500);
  }

  #[test]
  fn next_window_starts_where_the_emitted_text_ended() {
    let mut w = window(0, 4_000);
    w.harvest(&transcript(&[("hello", 100, 500)]), 1_000, false);

    // Audio we have already emitted text for is gone, so the next run
    // cannot re-segment it and lose a row across the seam.
    w.trim();
    assert_eq!(w.start_ms, 500);
    assert_eq!(w.samples_to_ms(w.samples.len()), 3_500);

    push_silence(&mut w, 4_000);
    let words = w.harvest(&transcript(&[("world", 500, 900)]), 1_000, false);
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].t0_ms, 1_000);
    assert_eq!(words[0].t1_ms, 1_400);
  }

  #[test]
  fn withheld_text_is_retried_against_a_longer_window() {
    let mut w = window(0, 4_000);

    // The only row runs past the live edge, so nothing is emitted and the
    // watermark does not move.
    let words = w.harvest(&transcript(&[("hello world", 100, 3_500)]), 1_000, false);
    assert!(words.is_empty());
    w.trim();
    assert_eq!(w.start_ms, 0);
    assert_eq!(w.samples_to_ms(w.samples.len()), 4_000);

    // With more audio the row now ends well inside the window and goes out.
    push_silence(&mut w, 4_000);
    let words = w.harvest(&transcript(&[("hello world", 100, 3_500)]), 1_000, false);
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].t1_ms, 3_500);
  }

  #[test]
  fn a_window_that_never_commits_is_capped() {
    let mut w = window(0, 0);
    w.max_ms = 5_000;
    push_silence(&mut w, 8_000);

    w.trim();
    assert_eq!(w.samples_to_ms(w.samples.len()), 5_000);
    assert_eq!(w.start_ms, 3_000);
    assert_eq!(w.emitted_up_to_ms, 3_000);
  }

  #[test]
  fn drain_emits_the_trailing_edge() {
    let mut w = window(0, 4_000);
    let words = w.harvest(
      &transcript(&[("hello", 100, 500), ("world", 3_800, 3_950)]),
      1_000,
      true,
    );
    assert_eq!(words.len(), 2);
  }

  #[test]
  fn silence_is_dropped_rather_than_accumulated() {
    let mut w = window(0, 4_000);

    // Nothing at all in this window: everything but the live-edge tail is
    // discarded, so the next phrase is not timestamped back into silence.
    assert!(w.harvest(&transcript(&[]), 1_000, false).is_empty());
    assert_eq!(w.emitted_up_to_ms, 3_000);

    w.trim();
    assert_eq!(w.start_ms, 3_000);
    assert_eq!(w.samples_to_ms(w.samples.len()), 1_000);
  }

  #[test]
  fn offline_speech_spans_keep_their_source_time_and_retry_an_empty_onset() {
    let mut w = window(6_000, 4_000);
    let (words, _) = w.harvest_span(&transcript(&[("first", 120, 640)]), 7_000, 7_800, None);
    assert_eq!((words[0].t0_ms, words[0].t1_ms), (7_120, 7_640));

    let (words, _) = w.harvest_span(&transcript(&[]), 8_900, 10_000, Some(9_000));
    assert!(words.is_empty());
    assert_eq!(w.emitted_up_to_ms, 7_640);
    assert_eq!(w.frontier_ms, 6_000);

    let (words, _) = w.harvest_span(&transcript(&[("next", 40, 390)]), 8_900, 10_000, None);
    assert_eq!((words[0].t0_ms, words[0].t1_ms), (8_940, 9_290));
  }

  #[test]
  fn forced_overlap_keeps_distinct_repeated_words_with_jitter() {
    let mut w = window(0, 5_000);
    let original = transcript(&[
      ("go", 900, 1_100),
      ("go,", 1_150, 1_330),
      ("go", 1_390, 1_610),
    ]);
    let (words, _) = w.harvest_span(&original, 0, 2_000, Some(1_360));
    assert_eq!(words.len(), 2);
    w.overlap_word = words.last().cloned();
    // Decode the overlap from a different origin, with slightly shifted
    // endpoints, revised punctuation, and another instance of the same word.
    let retry = transcript(&[
      ("Go", 50, 210),
      ("go", 220, 445),
      ("go!", 430, 670),
      ("now", 720, 990),
    ]);
    let (words, _) = w.harvest_span(&retry, 900, 2_000, None);
    assert_eq!(
      words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
      ["go!", "now"]
    );
    assert_eq!(words[0].t0_ms, 1_330);
  }

  #[test]
  fn revised_boundary_word_uses_time_when_spelling_changes() {
    let mut w = window(0, 3_000);
    let (words, _) = w.harvest_span(&transcript(&[("grey", 700, 1_050)]), 0, 1_500, Some(1_200));
    w.overlap_word = words.last().cloned();
    let retry = transcript(&[("gray", 140, 370), ("lock", 350, 540)]);
    let (words, _) = w.harvest_span(&retry, 700, 1_500, None);
    assert_eq!(
      words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
      ["lock"]
    );
    assert_eq!((words[0].t0_ms, words[0].t1_ms), (1_050, 1_240));
  }

  #[test]
  fn forced_split_consumes_an_unusually_long_row_once() {
    assert!(!can_overlap(
      &transcript(&[("single", 40, 4_980)]),
      4_000,
      5_000
    ));
    assert!(can_overlap(
      &transcript(&[("short", 3_900, 4_100)]),
      4_000,
      5_000
    ));
  }

  #[test]
  fn separate_cjk_decodes_join_spaced_words_and_keep_cjk_boundaries() {
    let mut w = window(0, 3_000);
    let decode = |rows: &[(&str, i64, i64)], text: &str| Transcript {
      text: text.into(),
      ..transcript(rows)
    };
    w.harvest_span(
      &decode(&[("中", 10, 100), ("API", 100, 200)], "中API"),
      0,
      800,
      None,
    );
    let (words, _) = w.harvest_span(
      &decode(&[("OpenAI", 10, 110), ("也", 110, 200)], "OpenAI也"),
      800,
      1_600,
      None,
    );
    assert_eq!(words[0].separator.as_deref(), Some(" "));
    let (words, _) = w.harvest_span(&transcript(&[("works", 10, 100)]), 1_600, 2_500, None);
    assert_eq!(words[0].separator.as_deref(), Some(""));
  }

  #[test]
  fn small_feeds_count_toward_the_chunk_and_restart_clears_the_frontier() {
    let mut w = window(7_000, 0);
    for _ in 0..16 {
      w.push(&[0.0]);
    }
    assert_eq!(w.samples_to_ms(w.pending_samples), 1);
    w.clear(0);
    assert_eq!(w.frontier_ms, 0);
    assert_eq!(w.pending_samples, 0);
  }

  #[test]
  fn untimed_transcript_only_emits_on_drain() {
    let mut w = window(0, 4_000);
    let mut t = transcript(&[]);
    t.text = "hello world".into();

    assert!(w.harvest(&t, 1_000, false).is_empty());
    let words = w.harvest(&t, 1_000, true);
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].text, "hello world");
  }
}
