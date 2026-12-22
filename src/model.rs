//! LLaMA-family transformer: configuration, weight binding, and the forward pass.
//!
//! Supported architectures: `llama` (adjacent-pair RoPE) and `qwen2` (split-half RoPE,
//! optional q/k/v biases). Dense models only (no mixture-of-experts).

use crate::error::{Error, Result};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::ops::{
    matmat_packed, matvec_packed, rmsnorm_into, rope_head, rope_inv_freq, swiglu_into, vec_dot_f32, Act,
    WeightView,
};
use crate::quant::{axpy_f16, dequantize_row, dot_f16_f32, f32_to_f16, pack_weights_x4, QK};
use rayon::prelude::*;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub n_rot: usize,
    pub rope_neox: bool,
}

impl Config {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    fn from_gguf(g: &GgufFile) -> Result<Config> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| Error::Format("missing general.architecture".into()))?
            .to_string();
        let rope_neox = match arch.as_str() {
            "llama" => false,
            "qwen2" => true,
            other => {
                return Err(Error::Unsupported(format!("architecture '{other}' (supported: llama, qwen2)")))
            }
        };
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| -> Result<usize> {
            g.meta_u64(&key(k))
                .map(|v| v as usize)
                .ok_or_else(|| Error::Format(format!("missing metadata '{}'", key(k))))
        };
        if g.meta_u64(&key("expert_count")).unwrap_or(0) > 0 {
            return Err(Error::Unsupported("mixture-of-experts models".into()));
        }
        if let Some(t) = g.meta_str(&key("rope.scaling.type")) {
            if t != "none" && t != "linear" && t != "llama3" {
                return Err(Error::Unsupported(format!("rope scaling '{t}'")));
            }
        }
        let dim = req("embedding_length")?;
        let n_heads = req("attention.head_count")?;
        let n_kv_heads = g.meta_u64(&key("attention.head_count_kv")).map(|v| v as usize).unwrap_or(n_heads);
        let head_dim = g
            .meta_u64(&key("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| dim.checked_div(n_heads).unwrap_or(0));
        let n_rot = g.meta_u64(&key("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim);
        let vocab_size = match g.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()) {
            Some(a) => a.len(),
            None => g
                .meta_u64(&key("vocab_size"))
                .map(|v| v as usize)
                .ok_or_else(|| Error::Format("cannot determine vocabulary size".into()))?,
        };
        let cfg = Config {
            arch: arch.clone(),
            dim,
            n_layers: req("block_count")?,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim: req("feed_forward_length")?,
            vocab_size,
            ctx_len: req("context_length")?,
            rms_eps: g.meta_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
            rope_base: g.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            n_rot,
            rope_neox,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::Format(format!("invalid model config: {m}")));
        if self.dim == 0 || self.dim > 1 << 16 {
            return bad("embedding_length out of range");
        }
        if self.n_layers == 0 || self.n_layers > 512 {
            return bad("block_count out of range");
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return bad("head_count must be a positive multiple of head_count_kv");
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 || self.head_dim > 1024 {
            return bad("head dimension must be even and in 2..=1024");
        }
        if self.n_rot == 0 || self.n_rot > self.head_dim || self.n_rot % 2 != 0 {
            return bad("rope dimension count must be even and <= head dimension");
        }
        if self.ffn_dim == 0 || self.ffn_dim > 1 << 18 {
            return bad("feed_forward_length out of range");
        }
        if self.vocab_size == 0 || self.vocab_size > 1 << 22 {
            return bad("vocabulary size out of range");
        }
        if self.ctx_len == 0 {
            return bad("context_length must be positive");
        }
        Ok(())
    }
}

/// Byte range + shape of a weight matrix inside the mapped file, plus optional repacked tiles.
#[derive(Clone, Debug)]
struct W {
    start: usize,
    end: usize,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    packed: Option<Vec<u8>>,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: W,
    wk: W,
    wv: W,
    wo: W,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: W,
    w_up: W,
    w_down: W,
}

struct ActNeeds {
    q8: bool,
    q8k: bool,
}

impl ActNeeds {
    fn from_types(tys: impl IntoIterator<Item = GgmlType>) -> Self {
        let mut out = Self { q8: false, q8k: false };
        for ty in tys {
            match ty {
                GgmlType::Q4_0 | GgmlType::Q8_0 => out.q8 = true,
                GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                    out.q8k = true
                }
                GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_K => {}
            }
        }
        out
    }
}

pub struct Model {
    gguf: GgufFile,
    pub cfg: Config,
    layers: Vec<Layer>,
    tok_embd: W,
    out_norm: Vec<f32>,
    output: W,
    inv_freq: Vec<f32>,
    dim_needs: ActNeeds,
    q_needs: ActNeeds,
    ffn_needs: ActNeeds,
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        Model::open_with_options(path, false)
    }

    pub fn open_with_options(path: impl AsRef<Path>, repack: bool) -> Result<Model> {
        Model::from_gguf_with_options(GgufFile::open(path)?, repack)
    }

    pub fn from_gguf(gguf: GgufFile) -> Result<Model> {
        Model::from_gguf_with_options(gguf, false)
    }

    pub fn from_gguf_with_options(gguf: GgufFile, repack: bool) -> Result<Model> {
        let cfg = Config::from_gguf(&gguf)?;
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());

        let bind = |name: &str, rows: usize, cols: usize, do_repack: bool| -> Result<W> {
            let t = gguf.tensor(name).ok_or_else(|| Error::Format(format!("missing tensor '{name}'")))?;
            bind_weight(&gguf, t, rows, cols, do_repack)
        };
        let vec_f32 = |name: &str, n: usize| -> Result<Vec<f32>> { load_vector(&gguf, name, n) };
        let opt_vec = |name: &str, n: usize| -> Result<Option<Vec<f32>>> {
            if gguf.tensor(name).is_some() {
                load_vector(&gguf, name, n).map(Some)
            } else {
                Ok(None)
            }
        };

        let tok_embd = bind("token_embd.weight", cfg.vocab_size, cfg.dim, false)?;
        let output = if gguf.tensor("output.weight").is_some() {
            bind("output.weight", cfg.vocab_size, cfg.dim, repack)?
        } else {
            bind("token_embd.weight", cfg.vocab_size, cfg.dim, repack)? // tied embeddings
        };
        let out_norm = vec_f32("output_norm.weight", cfg.dim)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: vec_f32(&p("attn_norm.weight"), cfg.dim)?,
                wq: bind(&p("attn_q.weight"), q_dim, cfg.dim, repack)?,
                wk: bind(&p("attn_k.weight"), kv_dim, cfg.dim, repack)?,
                wv: bind(&p("attn_v.weight"), kv_dim, cfg.dim, repack)?,
                wo: bind(&p("attn_output.weight"), cfg.dim, q_dim, repack)?,
                bq: opt_vec(&p("attn_q.bias"), q_dim)?,
                bk: opt_vec(&p("attn_k.bias"), kv_dim)?,
                bv: opt_vec(&p("attn_v.bias"), kv_dim)?,
                ffn_norm: vec_f32(&p("ffn_norm.weight"), cfg.dim)?,
                w_gate: bind(&p("ffn_gate.weight"), cfg.ffn_dim, cfg.dim, repack)?,
                w_up: bind(&p("ffn_up.weight"), cfg.ffn_dim, cfg.dim, repack)?,
                w_down: bind(&p("ffn_down.weight"), cfg.dim, cfg.ffn_dim, repack)?,
            });
        }

        let factors = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(load_vector(&gguf, "rope_freqs.weight", cfg.n_rot / 2)?)
        } else {
            None
        };
        let inv_freq = rope_inv_freq(cfg.n_rot, cfg.rope_base, factors.as_deref());
        let dim_needs = ActNeeds::from_types(
            layers
                .iter()
                .flat_map(|l| [l.wq.ty, l.wk.ty, l.wv.ty, l.w_gate.ty, l.w_up.ty])
                .chain(std::iter::once(output.ty)),
        );
        let q_needs = ActNeeds::from_types(layers.iter().map(|l| l.wo.ty));
        let ffn_needs = ActNeeds::from_types(layers.iter().map(|l| l.w_down.ty));

        Ok(Model { gguf, cfg, layers, tok_embd, out_norm, output, inv_freq, dim_needs, q_needs, ffn_needs })
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Bytes held in optional 4-row repacked weight buffers (`0` unless opened with `repack=true`).
    pub fn repacked_bytes(&self) -> usize {
        let one = |w: &W| w.packed.as_ref().map_or(0, Vec::len);
        self.layers
            .iter()
            .map(|l| {
                one(&l.wq)
                    + one(&l.wk)
                    + one(&l.wv)
                    + one(&l.wo)
                    + one(&l.w_gate)
                    + one(&l.w_up)
                    + one(&l.w_down)
            })
            .sum::<usize>()
            + one(&self.output)
    }

    fn view(&self, w: &W) -> WeightView<'_> {
        WeightView { ty: w.ty, data: &self.gguf.bytes()[w.start..w.end], rows: w.rows, cols: w.cols }
    }

    fn mv(&self, out: &mut [f32], w: &W, act: &Act) {
        matvec_packed(out, &self.view(w), act, w.packed.as_deref());
    }

    fn mm(&self, out: &mut [f32], w: &W, acts: &[Act], scratch: &mut Vec<f32>) {
        matmat_packed(out, &self.view(w), acts, scratch, w.packed.as_deref());
    }

    /// Dequantize the embedding row for `token` into `out` (length `dim`).
    fn embed(&self, token: usize, out: &mut [f32]) {
        let v = self.view(&self.tok_embd);
        let rb = v.ty.row_bytes(v.cols);
        dequantize_row(v.ty, &v.data[token * rb..(token + 1) * rb], v.cols, out);
    }

    /// Convenience: run `tokens` through a fresh session and return the logits after every
    /// token. Intended for tests and tooling.
    pub fn all_logits(&self, tokens: &[u32], n_ctx: usize) -> Result<Vec<Vec<f32>>> {
        let mut s = Session::new(self, n_ctx)?;
        let mut out = Vec::with_capacity(tokens.len());
        for &t in tokens {
            out.push(s.forward(t)?.to_vec());
        }
        Ok(out)
    }
}

fn bind_weight(g: &GgufFile, t: &TensorInfo, rows: usize, cols: usize, repack: bool) -> Result<W> {
    let ty = t.ggml_type()?;
    if t.dims.len() != 2 || t.dims[0] != cols as u64 || t.dims[1] != rows as u64 {
        return Err(Error::Format(format!(
            "tensor '{}' has shape {:?}, expected [{cols}, {rows}]",
            t.name, t.dims
        )));
    }
    if cols % ty.block_elems() != 0 {
        return Err(Error::Format(format!(
            "tensor '{}': row length {cols} is not a multiple of block size {}",
            t.name,
            ty.block_elems()
        )));
    }
    let (start, end) = g.tensor_range(t)?;
    if end > g.bytes().len() {
        return Err(Error::Format(format!("tensor '{}' extends past end of file", t.name)));
    }
    let packed = if repack { pack_weights_x4(ty, &g.bytes()[start..end], rows, cols) } else { None };
    Ok(W { start, end, ty, rows, cols, packed })
}

fn load_vector(g: &GgufFile, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| Error::Format(format!("missing tensor '{name}'")))?;
    if t.dims.len() != 1 || t.dims[0] != n as u64 {
        return Err(Error::Format(format!("tensor '{name}' has shape {:?}, expected [{n}]", t.dims)));
    }
    let ty = t.ggml_type()?;
    if n % ty.block_elems() != 0 {
        return Err(Error::Format(format!("tensor '{name}' length not block-aligned")));
    }
    let bytes = g.tensor_bytes(t)?;
    let mut out = vec![0f32; n];
    dequantize_row(ty, bytes, n, &mut out);
    Ok(out)
}

/// Scratch buffers for batched prompt processing (allocated on first use).
struct Batch {
    cap: usize,
    x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    tmp: Vec<f32>,
    mm_scratch: Vec<f32>,
    act_dim: Vec<Act>,
    act_q: Vec<Act>,
    act_ffn: Vec<Act>,
}

/// Maximum number of prompt tokens processed together by [`Session::prefill`].
pub const PREFILL_BATCH: usize = 64;

enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<u8>),
}

#[derive(Clone, Copy)]
enum KvSlice<'a> {
    F32(&'a [f32]),
    F16(&'a [u8]),
}

impl KvBuf {
    fn new(len: usize, f16: bool) -> KvBuf {
        if f16 {
            KvBuf::F16(vec![0u8; len * 2])
        } else {
            KvBuf::F32(vec![0.0; len])
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.len() * 4,
            KvBuf::F16(v) => v.len(),
        }
    }

    fn write(&mut self, elem_offset: usize, src: &[f32]) {
        match self {
            KvBuf::F32(v) => v[elem_offset..elem_offset + src.len()].copy_from_slice(src),
            KvBuf::F16(v) => {
                let dst = &mut v[elem_offset * 2..(elem_offset + src.len()) * 2];
                for (slot, &x) in dst.chunks_exact_mut(2).zip(src) {
                    slot.copy_from_slice(&f32_to_f16(x).to_le_bytes());
                }
            }
        }
    }

    fn slice(&self, elem_offset: usize, elem_len: usize) -> KvSlice<'_> {
        match self {
            KvBuf::F32(v) => KvSlice::F32(&v[elem_offset..elem_offset + elem_len]),
            KvBuf::F16(v) => KvSlice::F16(&v[elem_offset * 2..(elem_offset + elem_len) * 2]),
        }
    }
}

/// Inference state for one sequence: KV cache, position, and scratch buffers.
pub struct Session<'m> {
    batch: Option<Box<Batch>>,
    model: &'m Model,
    n_ctx: usize,
    pos: usize,
    k_cache: KvBuf,
    v_cache: KvBuf,
    x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    attn_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    tmp_dim: Vec<f32>,
    logits: Vec<f32>,
    act_dim: Act,
    act_q: Act,
    act_ffn: Act,
}

impl<'m> Session<'m> {
    /// Create a session with room for `n_ctx` tokens (clamped to the model's context length).
    pub fn new(model: &'m Model, n_ctx: usize) -> Result<Session<'m>> {
        Self::new_with_kv_f16(model, n_ctx, false)
    }

    /// Create a session storing keys and values either in F32 or F16 (`kv_f16 = true` halves KV RAM).
    pub fn new_with_kv_f16(model: &'m Model, n_ctx: usize, kv_f16: bool) -> Result<Session<'m>> {
        let c = &model.cfg;
        let n_ctx = n_ctx.min(c.ctx_len);
        if n_ctx == 0 {
            return Err(Error::Invalid("context size must be positive".into()));
        }
        let cache = c
            .n_layers
            .checked_mul(n_ctx)
            .and_then(|v| v.checked_mul(c.kv_dim()))
            .filter(|&v| v <= (1usize << 33))
            .ok_or_else(|| Error::Invalid("KV cache would be too large".into()))?;
        Ok(Session {
            batch: None,
            model,
            n_ctx,
            pos: 0,
            k_cache: KvBuf::new(cache, kv_f16),
            v_cache: KvBuf::new(cache, kv_f16),
            x: vec![0.0; c.dim],
            q: vec![0.0; c.q_dim()],
            k: vec![0.0; c.kv_dim()],
            v: vec![0.0; c.kv_dim()],
            att: vec![0.0; c.n_heads * n_ctx],
            attn_out: vec![0.0; c.q_dim()],
            gate: vec![0.0; c.ffn_dim],
            up: vec![0.0; c.ffn_dim],
            tmp_dim: vec![0.0; c.dim],
            logits: vec![0.0; c.vocab_size],
            act_dim: Act::new_with(c.dim, model.dim_needs.q8, model.dim_needs.q8k),
            act_q: Act::new_with(c.q_dim(), model.q_needs.q8, model.q_needs.q8k),
            act_ffn: Act::new_with(c.ffn_dim, model.ffn_needs.q8, model.ffn_needs.q8k),
        })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    pub fn vocab_size(&self) -> usize {
        self.model.cfg.vocab_size
    }
    pub fn kv_cache_bytes(&self) -> usize {
        self.k_cache.byte_len() + self.v_cache.byte_len()
    }
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewind the KV cache cursor to `new_pos` (used by speculative decoding rollback).
    pub fn truncate(&mut self, new_pos: usize) -> Result<()> {
        if new_pos > self.pos {
            return Err(Error::Invalid(format!(
                "cannot truncate session pos {} forward to {new_pos}",
                self.pos
            )));
        }
        self.pos = new_pos;
        Ok(())
    }

    /// Process a prompt in batches, reusing every weight row across up to [`PREFILL_BATCH`]
    /// tokens, and return the logits for the **last** token only (intermediate logits are
    /// not computed). Equivalent to calling [`Session::forward`] for each token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(Error::Invalid("prefill needs at least one token".into()));
        }
        let vocab = self.model.cfg.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::Invalid(format!("token id {bad} out of range")));
        }
        if self.pos + tokens.len() > self.n_ctx {
            return Err(Error::Invalid(format!(
                "{} tokens do not fit: {} of {} context positions are used",
                tokens.len(),
                self.pos,
                self.n_ctx
            )));
        }
        let mut chunks = tokens.chunks(PREFILL_BATCH).peekable();
        while let Some(chunk) = chunks.next() {
            self.prefill_chunk(chunk, chunks.peek().is_none(), None);
        }
        Ok(&self.logits)
    }

    /// Process `tokens` in batches and return flattened `[tokens.len() * vocab_size]` logits
    /// covering every token position (updating the session's last-token logits as well).
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::Invalid("prefill_all_logits needs at least one token".into()));
        }
        let vocab = self.model.cfg.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::Invalid(format!("token id {bad} out of range")));
        }
        if self.pos + tokens.len() > self.n_ctx {
            return Err(Error::Invalid(format!(
                "{} tokens do not fit: {} of {} context positions are used",
                tokens.len(),
                self.pos,
                self.n_ctx
            )));
        }
        let mut out = Vec::with_capacity(tokens.len() * vocab);
        for chunk in tokens.chunks(PREFILL_BATCH) {
            let off = out.len();
            out.resize(off + chunk.len() * vocab, 0.0);
            self.prefill_chunk(chunk, false, Some(&mut out[off..]));
        }
        self.logits.copy_from_slice(&out[(tokens.len() - 1) * vocab..]);
        Ok(out)
    }

    fn prefill_chunk(&mut self, toks: &[u32], want_logits: bool, all_logits: Option<&mut [f32]>) {
        let m = self.model;
        let c = &m.cfg;
        let n = toks.len();
        let (dim, head_dim, kv_dim, q_dim, ffn) = (c.dim, c.head_dim, c.kv_dim(), c.q_dim(), c.ffn_dim);
        let group = c.n_heads / c.n_kv_heads;
        let pos0 = self.pos;
        let n_ctx = self.n_ctx;

        let b = self.batch.get_or_insert_with(|| {
            let mk = |len: usize, needs: &ActNeeds| {
                (0..PREFILL_BATCH).map(|_| Act::new_with(len, needs.q8, needs.q8k)).collect::<Vec<_>>()
            };
            Box::new(Batch {
                cap: PREFILL_BATCH,
                x: vec![0.0; PREFILL_BATCH * dim],
                q: vec![0.0; PREFILL_BATCH * q_dim],
                k: vec![0.0; PREFILL_BATCH * kv_dim],
                v: vec![0.0; PREFILL_BATCH * kv_dim],
                attn_out: vec![0.0; PREFILL_BATCH * q_dim],
                gate: vec![0.0; PREFILL_BATCH * ffn],
                up: vec![0.0; PREFILL_BATCH * ffn],
                tmp: vec![0.0; PREFILL_BATCH * dim],
                mm_scratch: Vec::new(),
                act_dim: mk(dim, &m.dim_needs),
                act_q: mk(q_dim, &m.q_needs),
                act_ffn: mk(ffn, &m.ffn_needs),
            })
        });
        debug_assert!(n <= b.cap);

        for (t, &tok) in toks.iter().enumerate() {
            m.embed(tok as usize, &mut b.x[t * dim..(t + 1) * dim]);
        }

        for (li, l) in m.layers.iter().enumerate() {
            // ---- attention block
            for t in 0..n {
                rmsnorm_into(&mut b.act_dim[t], &b.x[t * dim..(t + 1) * dim], &l.attn_norm, c.rms_eps);
            }
            m.mm(&mut b.q[..n * q_dim], &l.wq, &b.act_dim[..n], &mut b.mm_scratch);
            m.mm(&mut b.k[..n * kv_dim], &l.wk, &b.act_dim[..n], &mut b.mm_scratch);
            m.mm(&mut b.v[..n * kv_dim], &l.wv, &b.act_dim[..n], &mut b.mm_scratch);
            for t in 0..n {
                if let Some(bias) = &l.bq {
                    for (o, bv) in b.q[t * q_dim..(t + 1) * q_dim].iter_mut().zip(bias) {
                        *o += bv;
                    }
                }
                if let Some(bias) = &l.bk {
                    for (o, bv) in b.k[t * kv_dim..(t + 1) * kv_dim].iter_mut().zip(bias) {
                        *o += bv;
                    }
                }
                if let Some(bias) = &l.bv {
                    for (o, bv) in b.v[t * kv_dim..(t + 1) * kv_dim].iter_mut().zip(bias) {
                        *o += bv;
                    }
                }
                let pos = pos0 + t;
                for h in 0..c.n_heads {
                    let o = t * q_dim + h * head_dim;
                    rope_head(&mut b.q[o..o + head_dim], c.n_rot, pos, &m.inv_freq, c.rope_neox);
                }
                for h in 0..c.n_kv_heads {
                    let o = t * kv_dim + h * head_dim;
                    rope_head(&mut b.k[o..o + head_dim], c.n_rot, pos, &m.inv_freq, c.rope_neox);
                }
                let base = (li * n_ctx + pos) * kv_dim;
                self.k_cache.write(base, &b.k[t * kv_dim..(t + 1) * kv_dim]);
                self.v_cache.write(base, &b.v[t * kv_dim..(t + 1) * kv_dim]);
            }

            let layer_off = li * n_ctx * kv_dim;
            let kc = self.k_cache.slice(layer_off, n_ctx * kv_dim);
            let vc = self.v_cache.slice(layer_off, n_ctx * kv_dim);
            let qb = &b.q;
            let n_heads = c.n_heads;
            b.attn_out[..n * q_dim].par_chunks_mut(head_dim).enumerate().for_each(|(i, out_h)| {
                let (t, h) = (i / n_heads, i % n_heads);
                let pos = pos0 + t;
                let q = &qb[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                if pos < 256 {
                    let mut att = [0.0f32; 256];
                    attend_head(q, kc, vc, kv_dim, (h / group) * head_dim, pos, out_h, &mut att[..=pos]);
                } else {
                    attend_head_online(q, kc, vc, kv_dim, (h / group) * head_dim, pos, out_h);
                }
            });

            for t in 0..n {
                b.act_q[t].set(&b.attn_out[t * q_dim..(t + 1) * q_dim]);
            }
            m.mm(&mut b.tmp[..n * dim], &l.wo, &b.act_q[..n], &mut b.mm_scratch);
            for (x, d) in b.x[..n * dim].iter_mut().zip(&b.tmp[..n * dim]) {
                *x += d;
            }

            // ---- feed-forward block
            for t in 0..n {
                rmsnorm_into(&mut b.act_dim[t], &b.x[t * dim..(t + 1) * dim], &l.ffn_norm, c.rms_eps);
            }
            m.mm(&mut b.gate[..n * ffn], &l.w_gate, &b.act_dim[..n], &mut b.mm_scratch);
            m.mm(&mut b.up[..n * ffn], &l.w_up, &b.act_dim[..n], &mut b.mm_scratch);
            for t in 0..n {
                swiglu_into(
                    &mut b.act_ffn[t],
                    &b.gate[t * ffn..(t + 1) * ffn],
                    &b.up[t * ffn..(t + 1) * ffn],
                );
            }
            m.mm(&mut b.tmp[..n * dim], &l.w_down, &b.act_ffn[..n], &mut b.mm_scratch);
            for (x, d) in b.x[..n * dim].iter_mut().zip(&b.tmp[..n * dim]) {
                *x += d;
            }
        }

        if let Some(out) = all_logits {
            for t in 0..n {
                rmsnorm_into(&mut b.act_dim[t], &b.x[t * dim..(t + 1) * dim], &m.out_norm, c.rms_eps);
            }
            m.mm(out, &m.output, &b.act_dim[..n], &mut b.mm_scratch);
        } else if want_logits {
            let last = n - 1;
            rmsnorm_into(&mut self.act_dim, &b.x[last * dim..(last + 1) * dim], &m.out_norm, c.rms_eps);
            m.mv(&mut self.logits, &m.output, &self.act_dim);
        }
        self.pos += n;
    }

    /// Feed one token; returns the logits for the next token.
    pub fn forward(&mut self, token: u32) -> Result<&[f32]> {
        let m = self.model;
        let c = &m.cfg;
        if token as usize >= c.vocab_size {
            return Err(Error::Invalid(format!("token id {token} out of range")));
        }
        if self.pos >= self.n_ctx {
            return Err(Error::Invalid(format!("context window of {} tokens is full", self.n_ctx)));
        }
        let pos = self.pos;
        let (head_dim, kv_dim, q_dim) = (c.head_dim, c.kv_dim(), c.q_dim());
        let group = c.n_heads / c.n_kv_heads;

        m.embed(token as usize, &mut self.x);

        for (li, l) in m.layers.iter().enumerate() {
            // ---- attention block
            rmsnorm_into(&mut self.act_dim, &self.x, &l.attn_norm, c.rms_eps);
            m.mv(&mut self.q, &l.wq, &self.act_dim);
            m.mv(&mut self.k, &l.wk, &self.act_dim);
            m.mv(&mut self.v, &l.wv, &self.act_dim);
            for (buf, bias) in [(&mut self.q, &l.bq), (&mut self.k, &l.bk), (&mut self.v, &l.bv)] {
                if let Some(b) = bias {
                    for (o, bv) in buf.iter_mut().zip(b) {
                        *o += bv;
                    }
                }
            }
            for h in 0..c.n_heads {
                rope_head(
                    &mut self.q[h * head_dim..(h + 1) * head_dim],
                    c.n_rot,
                    pos,
                    &m.inv_freq,
                    c.rope_neox,
                );
            }
            for h in 0..c.n_kv_heads {
                rope_head(
                    &mut self.k[h * head_dim..(h + 1) * head_dim],
                    c.n_rot,
                    pos,
                    &m.inv_freq,
                    c.rope_neox,
                );
            }
            let base = (li * self.n_ctx + pos) * kv_dim;
            self.k_cache.write(base, &self.k);
            self.v_cache.write(base, &self.v);

            let layer_off = li * self.n_ctx * kv_dim;
            let kc = self.k_cache.slice(layer_off, self.n_ctx * kv_dim);
            let vc = self.v_cache.slice(layer_off, self.n_ctx * kv_dim);
            let q = &self.q;
            let n_ctx = self.n_ctx;
            let attend = |h: usize, out_h: &mut [f32], att_h: &mut [f32]| {
                attend_head(
                    &q[h * head_dim..(h + 1) * head_dim],
                    kc,
                    vc,
                    kv_dim,
                    (h / group) * head_dim,
                    pos,
                    out_h,
                    att_h,
                );
            };
            if c.n_heads * (pos + 1) * head_dim >= 1 << 17 {
                self.attn_out
                    .par_chunks_mut(head_dim)
                    .zip(self.att.par_chunks_mut(n_ctx))
                    .enumerate()
                    .for_each(|(h, (o, a))| attend(h, o, a));
            } else {
                for (h, (o, a)) in
                    self.attn_out.chunks_mut(head_dim).zip(self.att.chunks_mut(n_ctx)).enumerate()
                {
                    attend(h, o, a);
                }
            }
            debug_assert_eq!(self.attn_out.len(), q_dim);

            self.act_q.set(&self.attn_out);
            m.mv(&mut self.tmp_dim, &l.wo, &self.act_q);
            for (x, d) in self.x.iter_mut().zip(&self.tmp_dim) {
                *x += d;
            }

            // ---- feed-forward block (SwiGLU)
            rmsnorm_into(&mut self.act_dim, &self.x, &l.ffn_norm, c.rms_eps);
            m.mv(&mut self.gate, &l.w_gate, &self.act_dim);
            m.mv(&mut self.up, &l.w_up, &self.act_dim);
            swiglu_into(&mut self.act_ffn, &self.gate, &self.up);
            m.mv(&mut self.tmp_dim, &l.w_down, &self.act_ffn);
            for (x, d) in self.x.iter_mut().zip(&self.tmp_dim) {
                *x += d;
            }
        }

        rmsnorm_into(&mut self.act_dim, &self.x, &m.out_norm, c.rms_eps);
        m.mv(&mut self.logits, &m.output, &self.act_dim);
        self.pos += 1;
        Ok(&self.logits)
    }
}

/// Scaled dot-product attention for one query head over positions `0..=pos`.
#[allow(clippy::too_many_arguments)]
fn attend_head(
    q: &[f32],
    kc: KvSlice<'_>,
    vc: KvSlice<'_>,
    kv_dim: usize,
    kv_off: usize,
    pos: usize,
    out: &mut [f32],
    att: &mut [f32],
) {
    let hd = q.len();
    let scale = 1.0 / (hd as f32).sqrt();
    match kc {
        KvSlice::F32(kbuf) => {
            for (t, a) in att.iter_mut().enumerate().take(pos + 1) {
                let s = t * kv_dim + kv_off;
                *a = vec_dot_f32(q, &kbuf[s..s + hd]) * scale;
            }
        }
        KvSlice::F16(kbuf) => {
            for (t, a) in att.iter_mut().enumerate().take(pos + 1) {
                let s = (t * kv_dim + kv_off) * 2;
                *a = dot_f16_f32(&kbuf[s..s + hd * 2], q) * scale;
            }
        }
    }
    crate::ops::softmax(&mut att[..=pos]);
    out.fill(0.0);
    match vc {
        KvSlice::F32(vbuf) => {
            for (t, &p) in att.iter().enumerate().take(pos + 1) {
                let s = t * kv_dim + kv_off;
                for (o, v) in out.iter_mut().zip(&vbuf[s..s + hd]) {
                    *o += p * v;
                }
            }
        }
        KvSlice::F16(vbuf) => {
            for (t, &p) in att.iter().enumerate().take(pos + 1) {
                let s = (t * kv_dim + kv_off) * 2;
                axpy_f16(out, &vbuf[s..s + hd * 2], p);
            }
        }
    }
}

/// Blockwise online scaled dot-product attention avoiding `O(pos)` score allocation.
fn attend_head_online(
    q: &[f32],
    kc: KvSlice<'_>,
    vc: KvSlice<'_>,
    kv_dim: usize,
    kv_off: usize,
    pos: usize,
    out: &mut [f32],
) {
    const BLOCK: usize = 64;
    let hd = q.len();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut max_score = f32::NEG_INFINITY;
    let mut denom = 0.0f32;
    let mut scores = [0.0f32; BLOCK];
    out.fill(0.0);

    let total = pos + 1;
    let mut t0 = 0;
    while t0 < total {
        let len = (total - t0).min(BLOCK);
        let mut block_max = f32::NEG_INFINITY;
        match kc {
            KvSlice::F32(kbuf) => {
                for (j, sc) in scores[..len].iter_mut().enumerate() {
                    let s = (t0 + j) * kv_dim + kv_off;
                    let v = vec_dot_f32(q, &kbuf[s..s + hd]) * scale;
                    *sc = v;
                    if v > block_max {
                        block_max = v;
                    }
                }
            }
            KvSlice::F16(kbuf) => {
                for (j, sc) in scores[..len].iter_mut().enumerate() {
                    let s = ((t0 + j) * kv_dim + kv_off) * 2;
                    let v = dot_f16_f32(&kbuf[s..s + hd * 2], q) * scale;
                    *sc = v;
                    if v > block_max {
                        block_max = v;
                    }
                }
            }
        }

        if t0 == 0 {
            max_score = block_max;
        } else if block_max > max_score {
            let alpha = (max_score - block_max).exp();
            denom *= alpha;
            for o in out.iter_mut() {
                *o *= alpha;
            }
            max_score = block_max;
        }

        let mut wsum = 0.0f32;
        for sc in scores[..len].iter_mut() {
            let w = (*sc - max_score).exp();
            *sc = w;
            wsum += w;
        }
        denom += wsum;

        match vc {
            KvSlice::F32(vbuf) => {
                for (j, &w) in scores[..len].iter().enumerate() {
                    let s = (t0 + j) * kv_dim + kv_off;
                    for (o, &v) in out.iter_mut().zip(&vbuf[s..s + hd]) {
                        *o += w * v;
                    }
                }
            }
            KvSlice::F16(vbuf) => {
                for (j, &w) in scores[..len].iter().enumerate() {
                    let s = ((t0 + j) * kv_dim + kv_off) * 2;
                    axpy_f16(out, &vbuf[s..s + hd * 2], w);
                }
            }
        }
        t0 += len;
    }

    if denom > 0.0 {
        let inv = 1.0 / denom;
        for o in out.iter_mut() {
            *o *= inv;
        }
    }
}

const _: () = assert!(QK == 32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_attention_matches_materialized_attention_over_long_context() {
        let (hd, kv_dim, pos) = (32usize, 64usize, 4095usize);
        let n_toks = pos + 1;
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let kf: Vec<f32> = (0..n_toks * kv_dim).map(|i| ((i as f32) * 0.11).cos() * 0.4).collect();
        let vf: Vec<f32> = (0..n_toks * kv_dim).map(|i| ((i as f32) * 0.23).sin() * 0.3).collect();

        let mut kb16 = KvBuf::new(kf.len(), true);
        let mut vb16 = KvBuf::new(vf.len(), true);
        kb16.write(0, &kf);
        vb16.write(0, &vf);

        let mut out_mat = vec![0.0; hd];
        let mut att = vec![0.0; n_toks];
        attend_head(&q, KvSlice::F32(&kf), KvSlice::F32(&vf), kv_dim, 0, pos, &mut out_mat, &mut att);

        let mut out_online_f32 = vec![0.0; hd];
        attend_head_online(&q, KvSlice::F32(&kf), KvSlice::F32(&vf), kv_dim, 0, pos, &mut out_online_f32);
        for (a, b) in out_mat.iter().zip(&out_online_f32) {
            assert!((a - b).abs() < 1e-6, "f32 online mismatch: {a} vs {b}");
        }

        let mut out_mat_f16 = vec![0.0; hd];
        attend_head(
            &q,
            kb16.slice(0, kf.len()),
            vb16.slice(0, vf.len()),
            kv_dim,
            0,
            pos,
            &mut out_mat_f16,
            &mut att,
        );
        let mut out_online_f16 = vec![0.0; hd];
        attend_head_online(
            &q,
            kb16.slice(0, kf.len()),
            vb16.slice(0, vf.len()),
            kv_dim,
            0,
            pos,
            &mut out_online_f16,
        );
        for (a, b) in out_mat_f16.iter().zip(&out_online_f16) {
            assert!((a - b).abs() < 1e-6, "f16 online mismatch: {a} vs {b}");
        }
    }
}
