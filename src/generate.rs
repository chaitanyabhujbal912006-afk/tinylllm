//! The generation loop: prefill the prompt, then sample until a stop condition.

use crate::error::{Error, Result};
use crate::model::Session;
use crate::sampler::Sampler;
use crate::tokenizer::{Tokenizer, Utf8Stream};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GenOptions {
    pub max_new_tokens: usize,
    pub add_bos: bool,
    pub parse_special: bool,
    pub stop_at_eos: bool,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions { max_new_tokens: 128, add_bos: true, parse_special: true, stop_at_eos: true }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// Model produced end-of-sequence.
    Stop,
    /// Hit `max_new_tokens` or the end of the context window.
    Length,
    /// The caller's callback asked to stop.
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub finish: FinishReason,
    pub generated_ids: Vec<u32>,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens as f64 / self.prefill_secs
        } else {
            0.0
        }
    }
    pub fn decode_tps(&self) -> f64 {
        if self.decode_secs > 0.0 {
            self.generated_tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Generate text for `prompt`. `on_text` receives each newly completed chunk of text and
/// returns `false` to stop early.
pub fn generate(
    session: &mut Session,
    tok: &Tokenizer,
    prompt: &str,
    opts: &GenOptions,
    sampler: &mut Sampler,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<GenStats> {
    let ids = generate_ids(session, tok, prompt, opts)?;
    run(session, tok, &ids, opts, sampler, on_text)
}

fn generate_ids(session: &Session, tok: &Tokenizer, prompt: &str, opts: &GenOptions) -> Result<Vec<u32>> {
    let mut ids = tok.encode(prompt, opts.add_bos, opts.parse_special);
    if ids.is_empty() {
        match tok.bos {
            Some(b) => ids.push(b),
            None => return Err(Error::Invalid("empty prompt and the model has no BOS token".into())),
        }
    }
    let room = session.n_ctx().saturating_sub(session.pos());
    if ids.len() > room {
        return Err(Error::Invalid(format!(
            "prompt is {} tokens but only {room} fit in the context window",
            ids.len()
        )));
    }
    Ok(ids)
}

/// Same as [`generate`] but starting from already-tokenized input.
pub fn run(
    session: &mut Session,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    opts: &GenOptions,
    sampler: &mut Sampler,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<GenStats> {
    run_with_stops(session, tok, prompt_ids, opts, &[], sampler, on_text)
}

/// Same as [`run`], additionally treating any token ID in `stop_ids` as end-of-sequence.
pub fn run_with_stops(
    session: &mut Session,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    opts: &GenOptions,
    stop_ids: &[u32],
    sampler: &mut Sampler,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<GenStats> {
    if prompt_ids.is_empty() {
        return Err(Error::Invalid("prompt_ids must not be empty".into()));
    }
    let room = session.n_ctx().saturating_sub(session.pos());
    if prompt_ids.len() > room {
        return Err(Error::Invalid(format!(
            "prompt is {} tokens but only {room} fit in the context window",
            prompt_ids.len()
        )));
    }
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let t0 = Instant::now();
    let mut logits: Vec<f32> = session.prefill(prompt_ids)?.to_vec();
    let prefill_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut stream = Utf8Stream::default();
    let mut generated: Vec<u32> = Vec::new();
    let mut finish = FinishReason::Length;
    for _ in 0..opts.max_new_tokens {
        let next = sampler.sample(&mut logits, &history);
        if opts.stop_at_eos && (Some(next) == tok.eos || stop_ids.contains(&next)) {
            finish = FinishReason::Stop;
            break;
        }
        generated.push(next);
        history.push(next);
        let text = stream.push(&tok.token_bytes(next));
        if !text.is_empty() && !on_text(&text) {
            finish = FinishReason::Cancelled;
            break;
        }
        if session.pos() >= session.n_ctx() {
            break;
        }
        logits = session.forward(next)?.to_vec();
    }
    let tail = stream.flush();
    if !tail.is_empty() {
        on_text(&tail);
    }
    Ok(GenStats {
        prompt_tokens: prompt_ids.len(),
        generated_tokens: generated.len(),
        prefill_secs,
        decode_secs: t1.elapsed().as_secs_f64(),
        finish,
        generated_ids: generated,
    })
}
