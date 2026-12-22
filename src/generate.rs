//! The generation loop: prefill the prompt, then sample until a stop condition.

use crate::error::{Error, Result};
use crate::model::{Session, PREFILL_BATCH};
use crate::sampler::{argmax, Sampler};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GenOptions {
    pub max_new_tokens: usize,
    pub add_bos: bool,
    pub parse_special: bool,
    pub stop_at_eos: bool,
    /// Maximum number of prompt-lookup speculative draft tokens per step (`0` disables).
    pub speculative_draft: usize,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions {
            max_new_tokens: 128,
            add_bos: true,
            parse_special: true,
            stop_at_eos: true,
            speculative_draft: 0,
        }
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
    pub spec_drafted: usize,
    pub spec_accepted: usize,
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

/// Generate text using a smaller speculative `draft_session` paired with `session` (the target).
///
/// Greedy generation (`temperature <= 0`) matches non-speculative target output identically when
/// both models use the same vocabulary.
pub fn generate_with_draft(
    session: &mut Session,
    draft_session: &mut Session,
    tok: &Tokenizer,
    prompt: &str,
    opts: &GenOptions,
    sampler: &mut Sampler,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<GenStats> {
    let ids = generate_ids(session, tok, prompt, opts)?;
    run_with_draft(session, draft_session, tok, &ids, opts, &[], sampler, on_text)
}

/// Same as [`run`], using `draft_session` to propose up to `opts.speculative_draft` (default 5)
/// tokens per step verified in one batched forward pass on `session`.
#[allow(clippy::too_many_arguments)]
pub fn run_with_draft(
    session: &mut Session,
    draft_session: &mut Session,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    opts: &GenOptions,
    stop_ids: &[u32],
    sampler: &mut Sampler,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<GenStats> {
    if session.vocab_size() != draft_session.vocab_size() {
        return Err(Error::Invalid(format!(
            "draft vocab size {} does not match target vocab size {}",
            draft_session.vocab_size(),
            session.vocab_size()
        )));
    }
    let mut draft_opts = opts.clone();
    if draft_opts.speculative_draft == 0 {
        draft_opts.speculative_draft = 5;
    }
    run_impl(session, Some(draft_session), tok, prompt_ids, &draft_opts, stop_ids, sampler, on_text)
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
    run_impl(session, None, tok, prompt_ids, opts, stop_ids, sampler, on_text)
}

#[allow(clippy::too_many_arguments)]
fn run_impl(
    session: &mut Session,
    mut draft_session: Option<&mut Session>,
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
    if let Some(ds) = draft_session.as_deref_mut() {
        let draft_room = ds.n_ctx().saturating_sub(ds.pos());
        if prompt_ids.len() > draft_room {
            return Err(Error::Invalid(format!(
                "prompt is {} tokens but only {draft_room} fit in the draft context window",
                prompt_ids.len()
            )));
        }
    }
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let t0 = Instant::now();
    let mut logits: Vec<f32> = session.prefill(prompt_ids)?.to_vec();
    if let Some(ds) = draft_session.as_deref_mut() {
        ds.prefill(prompt_ids)?;
    }
    let prefill_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut stream = Utf8Stream::default();
    let mut generated: Vec<u32> = Vec::new();
    let mut finish = FinishReason::Length;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;

    if opts.speculative_draft == 0 && draft_session.is_none() {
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
    } else {
        let vocab_len = logits.len();
        let mut pending: Option<u32> = None;
        'outer: while generated.len() < opts.max_new_tokens {
            let next = match pending.take() {
                Some(t) => t,
                None => sampler.sample(&mut logits, &history),
            };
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
            let remaining = opts.max_new_tokens - generated.len();
            if remaining == 0 {
                session.forward(next)?;
                if let Some(ds) = draft_session.as_deref_mut() {
                    if ds.pos() < ds.n_ctx() {
                        ds.forward(next)?;
                    }
                }
                break;
            }
            let saved_pos = session.pos();
            let ctx_room = session.n_ctx() - saved_pos;
            let draft_ctx_room =
                draft_session.as_deref().map_or(usize::MAX, |ds| ds.n_ctx().saturating_sub(ds.pos()));
            let max_k = opts
                .speculative_draft
                .min(remaining)
                .min(ctx_room.saturating_sub(1))
                .min(draft_ctx_room.saturating_sub(1))
                .min(PREFILL_BATCH.saturating_sub(1));

            let draft = if let Some(ds) = draft_session.as_deref_mut() {
                if max_k >= 1 {
                    let mut dl = ds.forward(next)?.to_vec();
                    let mut toks = Vec::with_capacity(max_k);
                    loop {
                        let d = argmax(&dl);
                        if opts.stop_at_eos && (Some(d) == tok.eos || stop_ids.contains(&d)) {
                            break;
                        }
                        toks.push(d);
                        if toks.len() >= max_k {
                            break;
                        }
                        dl = ds.forward(d)?.to_vec();
                    }
                    toks
                } else {
                    Vec::new()
                }
            } else {
                find_prompt_lookup_draft(&history, max_k)
            };

            if draft.is_empty() {
                logits = session.forward(next)?.to_vec();
                if let Some(ds) = draft_session.as_deref_mut() {
                    if ds.pos() == saved_pos && ds.pos() < ds.n_ctx() {
                        ds.forward(next)?;
                    }
                }
                continue;
            }

            spec_drafted += draft.len();
            let mut verify = Vec::with_capacity(1 + draft.len());
            verify.push(next);
            verify.extend_from_slice(&draft);
            let all_logits = session.prefill_all_logits(&verify)?;

            for (i, &d) in draft.iter().enumerate() {
                let mut row = all_logits[i * vocab_len..(i + 1) * vocab_len].to_vec();
                let pred = sampler.sample(&mut row, &history);
                let is_stop = opts.stop_at_eos && (Some(pred) == tok.eos || stop_ids.contains(&pred));
                if pred == d && !is_stop {
                    spec_accepted += 1;
                    generated.push(pred);
                    history.push(pred);
                    let text = stream.push(&tok.token_bytes(pred));
                    if !text.is_empty() && !on_text(&text) {
                        session.truncate(saved_pos + 1 + i)?;
                        if let Some(ds) = draft_session.as_deref_mut() {
                            ds.truncate(saved_pos + 1 + i)?;
                        }
                        finish = FinishReason::Cancelled;
                        break 'outer;
                    }
                    if generated.len() >= opts.max_new_tokens {
                        let keep_pos = saved_pos + 1 + i + 1;
                        session.truncate(keep_pos)?;
                        if let Some(ds) = draft_session.as_deref_mut() {
                            if keep_pos > ds.pos() {
                                ds.forward(pred)?;
                            } else {
                                ds.truncate(keep_pos)?;
                            }
                        }
                        break 'outer;
                    }
                } else {
                    session.truncate(saved_pos + 1 + i)?;
                    if let Some(ds) = draft_session.as_deref_mut() {
                        ds.truncate(saved_pos + 1 + i)?;
                    }
                    pending = Some(pred);
                    continue 'outer;
                }
            }
            // All `draft.len()` tokens accepted; sync draft KV cache past the final draft token
            // when needed, and read target logits for the next token directly from `all_logits`.
            if let Some(ds) = draft_session.as_deref_mut() {
                ds.forward(*draft.last().expect("draft is non-empty"))?;
            }
            let last_off = draft.len() * vocab_len;
            logits = all_logits[last_off..last_off + vocab_len].to_vec();
        }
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
        spec_drafted,
        spec_accepted,
    })
}

fn find_prompt_lookup_draft(history: &[u32], max_draft: usize) -> Vec<u32> {
    if max_draft == 0 || history.len() < 3 {
        return Vec::new();
    }
    let len = history.len();
    for n in [4usize, 3, 2] {
        if len <= n {
            continue;
        }
        let suffix = &history[len - n..];
        let search_end = len - n;
        for start in (0..search_end).rev() {
            if &history[start..start + n] == suffix {
                let end = (start + n + max_draft).min(len);
                if end > start + n {
                    return history[start + n..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}
