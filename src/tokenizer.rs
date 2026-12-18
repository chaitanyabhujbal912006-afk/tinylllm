//! Tokenizer supporting SentencePiece (`tokenizer.ggml.model = "llama"`) and
//! GPT-2 byte-level BPE (`tokenizer.ggml.model = "gpt2"`, used by Llama-3, Qwen, GPT-2, ...).
//!
//! Encoding follows llama.cpp:
//! - SPM splits into UTF-8 characters, merges the adjacent pair with highest score, and falls back
//!   to `<0xXX>` byte tokens.
//! - BPE partitions raw text using model-specific pre-tokenizers (`llama-bpe`, `qwen2`, `gpt-2`,
//!   `default`), maps raw UTF-8 bytes into GPT-2's reversible printable Unicode alphabet, and merges
//!   pairs by `tokenizer.ggml.merges` rank (`0` = highest priority).

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

const SPACE: char = '\u{2581}'; // '▁'
const NO_TOKEN: u32 = u32::MAX;

/// Reversible mapping from raw byte (`0..=255`) to GPT-2's single-char Unicode alphabet.
const BYTE_TO_CHAR: [char; 256] = {
    let mut table = ['\0'; 256];
    let mut next_extra: u32 = 0x100;
    let mut b: usize = 0;
    while b < 256 {
        let keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        let code = if keep {
            b as u32
        } else {
            let c = next_extra;
            next_extra += 1;
            c
        };
        table[b] = match char::from_u32(code) {
            Some(ch) => ch,
            None => '\0',
        };
        b += 1;
    }
    table
};

/// Reverse table for `BYTE_TO_CHAR`, indexed by Unicode scalar value `< 324`.
const CHAR_TO_BYTE: [i16; 324] = {
    let mut table = [-1i16; 324];
    let mut b: usize = 0;
    while b < 256 {
        table[BYTE_TO_CHAR[b] as usize] = b as i16;
        b += 1;
    }
    table
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BpePre {
    Llama3,
    Qwen2,
    Gpt2,
    Default,
}

impl BpePre {
    fn from_name(name: Option<&str>) -> BpePre {
        match name {
            Some(
                "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "jina-v5-nano"
                | "lfm2",
            ) => BpePre::Llama3,
            Some("qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge") => BpePre::Qwen2,
            Some(
                "gpt-2"
                | "gpt2"
                | "phi-2"
                | "mpt"
                | "olmo"
                | "starcoder"
                | "refact"
                | "command-r"
                | "smollm"
                | "codeshell"
                | "orion"
                | "dbrx"
                | "jina-v1-en"
                | "jina-v2-en"
                | "jina-v2-es"
                | "jina-v2-de"
                | "jina-embeddings-v2-base-code"
                | "granite-docling"
                | "exaone"
                | "exaone4"
                | "exaone-moe"
                | "minerva"
                | "megrez"
                | "qwen35"
                | "joyai-llm"
                | "youtu"
                | "t5"
                | "ja-bpe",
            ) => BpePre::Gpt2,
            _ => BpePre::Default,
        }
    }

    fn ignore_merges(self) -> bool {
        matches!(self, BpePre::Llama3)
    }

    fn default_add_bos(self) -> bool {
        matches!(self, BpePre::Llama3)
    }
}

struct VocabIndex {
    kinds: Vec<Kind>,
    map: HashMap<String, u32>,
    byte_tokens: [u32; 256],
    specials: Vec<(String, u32)>,
}

enum ModelKind {
    Spm,
    Bpe {
        pre: BpePre,
        /// Maps `"left\0right"` (GPT-2 byte-encoded) to merge rank (`0` = highest priority).
        merges: HashMap<String, u32>,
        ignore_merges: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl Kind {
    fn from_i32(v: i32) -> Kind {
        match v {
            2 => Kind::Unknown,
            3 => Kind::Control,
            4 => Kind::UserDefined,
            5 => Kind::Unused,
            6 => Kind::Byte,
            _ => Kind::Normal,
        }
    }
}

pub struct Tokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    kinds: Vec<Kind>,
    map: HashMap<String, u32>,
    byte_tokens: [u32; 256],
    specials: Vec<(String, u32)>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub add_space_prefix: bool,
    model: ModelKind,
}

struct Symbol {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

#[derive(PartialEq)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}
impl Eq for Bigram {}
impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score.total_cmp(&o.score).then_with(|| o.left.cmp(&self.left))
    }
}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Tokenizer> {
        let model = g.meta_str("tokenizer.ggml.model").unwrap_or("llama");
        if model != "llama" && model != "gpt2" {
            return Err(Error::Unsupported(format!(
                "tokenizer model '{model}' (only SentencePiece 'llama' and BPE 'gpt2' are supported)"
            )));
        }
        let toks = g
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Format("missing tokenizer.ggml.tokens".into()))?;
        let tokens: Vec<String> = toks
            .iter()
            .map(|v| v.as_str().map(str::to_owned).ok_or_else(|| Error::Format("non-string token".into())))
            .collect::<Result<_>>()?;
        let scores: Vec<f32> = match g.meta("tokenizer.ggml.scores").and_then(|v| v.as_array()) {
            Some(a) => a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect(),
            None => vec![0.0; tokens.len()],
        };
        let kinds: Vec<i32> = match g.meta("tokenizer.ggml.token_type").and_then(|v| v.as_array()) {
            Some(a) => a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect(),
            None => vec![1; tokens.len()],
        };
        let id = |k: &str| g.meta_u64(k).map(|v| v as u32);
        let mut t = if model == "gpt2" {
            let pre = BpePre::from_name(g.meta_str("tokenizer.ggml.pre"));
            let merges = match g.meta("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
                Some(a) => a
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| Error::Format("non-string BPE merge".into()))
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };
            let mut tok = Tokenizer::from_bpe_parts(tokens, kinds, merges, pre)?;
            tok.add_bos = g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(pre.default_add_bos());
            tok.add_eos = g.meta_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
            tok.add_space_prefix = g.meta_bool("tokenizer.ggml.add_space_prefix").unwrap_or(false);
            tok
        } else {
            let mut tok = Tokenizer::from_parts(tokens, scores, kinds)?;
            tok.add_bos = g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true);
            tok.add_eos = g.meta_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
            tok.add_space_prefix = g.meta_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
            tok
        };
        t.bos = id("tokenizer.ggml.bos_token_id").filter(|&i| (i as usize) < t.tokens.len());
        t.eos = id("tokenizer.ggml.eos_token_id").filter(|&i| (i as usize) < t.tokens.len());
        t.unk = id("tokenizer.ggml.unknown_token_id").filter(|&i| (i as usize) < t.tokens.len());
        Ok(t)
    }

    fn build_vocab_index(tokens: &[String], kinds_i32: &[i32]) -> Result<VocabIndex> {
        if tokens.is_empty() || kinds_i32.len() != tokens.len() {
            return Err(Error::Format("tokenizer arrays are empty or have mismatched lengths".into()));
        }
        let kinds: Vec<Kind> = kinds_i32.iter().copied().map(Kind::from_i32).collect();
        let mut map = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            map.entry(t.clone()).or_insert(i as u32);
        }
        let mut byte_tokens = [NO_TOKEN; 256];
        for (b, slot) in byte_tokens.iter_mut().enumerate() {
            if let Some(&id) = map.get(&format!("<0x{b:02X}>")) {
                *slot = id;
            }
        }
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| matches!(kinds[*i], Kind::Control | Kind::UserDefined) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(VocabIndex { kinds, map, byte_tokens, specials })
    }

    /// Build a SentencePiece tokenizer directly from vocabulary arrays (used by tests and tools).
    pub fn from_parts(tokens: Vec<String>, scores: Vec<f32>, kinds: Vec<i32>) -> Result<Tokenizer> {
        if tokens.is_empty() || scores.len() != tokens.len() || kinds.len() != tokens.len() {
            return Err(Error::Format("tokenizer arrays are empty or have mismatched lengths".into()));
        }
        let idx = Self::build_vocab_index(&tokens, &kinds)?;
        Ok(Tokenizer {
            tokens,
            scores,
            kinds: idx.kinds,
            map: idx.map,
            byte_tokens: idx.byte_tokens,
            specials: idx.specials,
            bos: None,
            eos: None,
            unk: None,
            add_bos: true,
            add_eos: false,
            add_space_prefix: true,
            model: ModelKind::Spm,
        })
    }

    /// Build a GPT-2 byte-level BPE tokenizer from vocabulary arrays and `"left right"` merge rules.
    pub fn from_bpe_parts(
        tokens: Vec<String>,
        kinds: Vec<i32>,
        merges_list: Vec<String>,
        pre: BpePre,
    ) -> Result<Tokenizer> {
        let idx = Self::build_vocab_index(&tokens, &kinds)?;
        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, line) in merges_list.into_iter().enumerate() {
            // Split on the first space after char 0 so leading-space tokens work across UTF-8.
            let Some(first) = line.chars().next() else {
                continue;
            };
            let start = first.len_utf8();
            if let Some(rel) = line[start..].find(' ') {
                let split_at = start + rel;
                let left = &line[..split_at];
                let right = &line[split_at + 1..];
                let mut key = String::with_capacity(left.len() + 1 + right.len());
                key.push_str(left);
                key.push('\0');
                key.push_str(right);
                merges.entry(key).or_insert(rank as u32);
            }
        }
        let scores = vec![0.0; tokens.len()];
        Ok(Tokenizer {
            tokens,
            scores,
            kinds: idx.kinds,
            map: idx.map,
            byte_tokens: idx.byte_tokens,
            specials: idx.specials,
            bos: None,
            eos: None,
            unk: None,
            add_bos: pre.default_add_bos(),
            add_eos: false,
            add_space_prefix: false,
            model: ModelKind::Bpe { pre, merges, ignore_merges: pre.ignore_merges() },
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Encode `text`. With `parse_special`, occurrences of control/user-defined token strings
    /// (for example `<s>`) in the text become those tokens instead of plain text.
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        self.encode_fragments(&[(text, parse_special)], add_bos)
    }

    /// Encode an ordered sequence of `(text, allow_special)` slices.
    ///
    /// Template framing passes `allow_special = true`, while untrusted user/assistant content
    /// passes `allow_special = false` so literal special tokens cannot hijack control flow.
    /// Consecutive raw text runs are merged before SPM/BPE tokenization.
    pub fn encode_fragments(&self, segments: &[(&str, bool)], add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        enum Frag<'a> {
            Raw(String),
            Special(u32),
            BorrowRaw(&'a str),
        }
        let mut raw_frags: Vec<Frag> = Vec::new();
        for &(text, parse_special) in segments {
            if text.is_empty() {
                continue;
            }
            if parse_special && !self.specials.is_empty() {
                let mut rest = text;
                'outer: while !rest.is_empty() {
                    // earliest match wins; among equal positions the longest special wins
                    let mut best: Option<(usize, usize, u32)> = None;
                    for (s, id) in &self.specials {
                        if let Some(p) = rest.find(s.as_str()) {
                            let better = match best {
                                None => true,
                                Some((bp, bl, _)) => p < bp || (p == bp && s.len() > bl),
                            };
                            if better {
                                best = Some((p, s.len(), *id));
                            }
                        }
                    }
                    match best {
                        Some((p, l, id)) => {
                            if p > 0 {
                                raw_frags.push(Frag::BorrowRaw(&rest[..p]));
                            }
                            raw_frags.push(Frag::Special(id));
                            rest = &rest[p + l..];
                        }
                        None => {
                            raw_frags.push(Frag::BorrowRaw(rest));
                            break 'outer;
                        }
                    }
                }
            } else {
                raw_frags.push(Frag::BorrowRaw(text));
            }
        }
        // Coalesce consecutive raw fragments so SPM space-prefix and BPE boundaries match flat text.
        let mut frags: Vec<Frag> = Vec::with_capacity(raw_frags.len());
        for f in raw_frags {
            match f {
                Frag::Special(id) => frags.push(Frag::Special(id)),
                Frag::BorrowRaw(s) => match frags.last_mut() {
                    Some(Frag::BorrowRaw(prev)) => {
                        let mut merged = String::with_capacity(prev.len() + s.len());
                        merged.push_str(prev);
                        merged.push_str(s);
                        *frags.last_mut().unwrap() = Frag::Raw(merged);
                    }
                    Some(Frag::Raw(buf)) => buf.push_str(s),
                    _ => frags.push(Frag::BorrowRaw(s)),
                },
                Frag::Raw(buf) => frags.push(Frag::Raw(buf)),
            }
        }
        fn raw_slice<'b>(f: &'b Frag<'_>) -> &'b str {
            match f {
                Frag::BorrowRaw(s) => s,
                Frag::Raw(s) => s.as_str(),
                Frag::Special(_) => "",
            }
        }
        match &self.model {
            ModelKind::Spm => {
                // Like llama.cpp, the SPM space prefix is added to a raw run when it is the first
                // fragment or directly follows a special token.
                let mut prev_special = true;
                for f in frags.iter() {
                    match f {
                        Frag::Special(id) => {
                            out.push(*id);
                            prev_special = true;
                        }
                        Frag::BorrowRaw(_) | Frag::Raw(_) => {
                            let raw = raw_slice(f);
                            let mut s = String::with_capacity(raw.len() + 3);
                            if prev_special && self.add_space_prefix {
                                s.push(SPACE);
                            }
                            prev_special = false;
                            for ch in raw.chars() {
                                s.push(if ch == ' ' { SPACE } else { ch });
                            }
                            self.encode_spm(&s, &mut out);
                        }
                    }
                }
            }
            ModelKind::Bpe { pre, merges, ignore_merges } => {
                for f in frags.iter() {
                    match f {
                        Frag::Special(id) => out.push(*id),
                        Frag::BorrowRaw(_) | Frag::Raw(_) => {
                            for word in pretokenize(*pre, raw_slice(f)) {
                                self.encode_bpe_word(word, merges, *ignore_merges, &mut out);
                            }
                        }
                    }
                }
            }
        }
        if add_bos && self.add_eos {
            if let Some(e) = self.eos {
                out.push(e);
            }
        }
        out
    }

    fn try_bigram(&self, text: &str, syms: &[Symbol], l: isize, r: isize, heap: &mut BinaryHeap<Bigram>) {
        if l < 0 || r < 0 {
            return;
        }
        let (l, r) = (l as usize, r as usize);
        let piece = &text[syms[l].start..syms[r].start + syms[r].len];
        if let Some(&id) = self.map.get(piece) {
            heap.push(Bigram { score: self.scores[id as usize], left: l, right: r, size: piece.len() });
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut syms: Vec<Symbol> = Vec::new();
        let mut off = 0usize;
        for ch in text.chars() {
            let len = ch.len_utf8();
            let i = syms.len() as isize;
            syms.push(Symbol { start: off, len, prev: i - 1, next: i + 1 });
            off += len;
        }
        let last = syms.len() - 1;
        syms[last].next = -1;

        let mut heap = BinaryHeap::new();
        for i in 1..syms.len() as isize {
            self.try_bigram(text, &syms, i - 1, i, &mut heap);
        }
        while let Some(bg) = heap.pop() {
            let (l, r) = (bg.left, bg.right);
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].len + syms[r].len != bg.size {
                continue; // stale entry
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            if syms[r].next >= 0 {
                let n = syms[r].next as usize;
                syms[n].prev = l as isize;
            }
            let (p, n) = (syms[l].prev, syms[l].next);
            self.try_bigram(text, &syms, p, l as isize, &mut heap);
            self.try_bigram(text, &syms, l as isize, n, &mut heap);
        }
        let mut i = 0isize;
        while i >= 0 {
            let s = &syms[i as usize];
            if s.len > 0 {
                let piece = &text[s.start..s.start + s.len];
                match self.map.get(piece) {
                    Some(&id) => out.push(id),
                    None => {
                        for &b in piece.as_bytes() {
                            let id = self.byte_tokens[b as usize];
                            if id != NO_TOKEN {
                                out.push(id);
                            } else if let Some(u) = self.unk {
                                out.push(u);
                            }
                        }
                    }
                }
            }
            i = s.next;
        }
    }

    /// Raw bytes a token contributes to the output text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let i = id as usize;
        if i >= self.tokens.len() {
            return Vec::new();
        }
        match self.kinds[i] {
            Kind::Byte => {
                let t = &self.tokens[i];
                u8::from_str_radix(t.trim_start_matches("<0x").trim_end_matches('>'), 16)
                    .map(|b| vec![b])
                    .unwrap_or_default()
            }
            Kind::Control | Kind::Unknown | Kind::Unused => Vec::new(),
            Kind::UserDefined => match self.model {
                ModelKind::Spm => self.tokens[i].replace(SPACE, " ").into_bytes(),
                ModelKind::Bpe { .. } => self.tokens[i].as_bytes().to_vec(),
            },
            Kind::Normal => match self.model {
                ModelKind::Spm => self.tokens[i].replace(SPACE, " ").into_bytes(),
                ModelKind::Bpe { .. } => bpe_token_to_bytes(&self.tokens[i]),
            },
        }
    }

    fn encode_bpe_word(
        &self,
        word: &str,
        merges: &HashMap<String, u32>,
        ignore_merges: bool,
        out: &mut Vec<u32>,
    ) {
        if word.is_empty() {
            return;
        }
        let mut encoded = String::with_capacity(word.len() * 2);
        for b in word.bytes() {
            encoded.push(BYTE_TO_CHAR[b as usize]);
        }
        if ignore_merges {
            if let Some(&id) = self.map.get(&encoded) {
                if !matches!(self.kinds[id as usize], Kind::Control | Kind::UserDefined) {
                    out.push(id);
                    return;
                }
            }
        }
        #[derive(Clone, Copy)]
        struct BpeSym {
            start: usize,
            end: usize,
            prev: i32,
            next: i32,
            alive: bool,
        }
        #[derive(Clone, Copy, Eq, PartialEq)]
        struct BpePair {
            rank: u32,
            left: usize,
            right: usize,
            merged_len: usize,
        }
        impl Ord for BpePair {
            fn cmp(&self, other: &Self) -> Ordering {
                // BinaryHeap is a max-heap; reverse both rank and left so smaller wins.
                Reverse((self.rank, self.left)).cmp(&Reverse((other.rank, other.left)))
            }
        }
        impl PartialOrd for BpePair {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut syms: Vec<BpeSym> = Vec::with_capacity(word.len());
        for (byte_pos, ch) in encoded.char_indices() {
            let idx = syms.len();
            syms.push(BpeSym {
                start: byte_pos,
                end: byte_pos + ch.len_utf8(),
                prev: if idx == 0 { -1 } else { (idx - 1) as i32 },
                next: -1,
                alive: true,
            });
            if idx > 0 {
                syms[idx - 1].next = idx as i32;
            }
        }
        if syms.len() >= 2 {
            let mut scratch = String::new();
            let mut heap = BinaryHeap::new();
            let push_pair = |left: usize,
                             right: usize,
                             syms: &[BpeSym],
                             scratch: &mut String,
                             heap: &mut BinaryHeap<BpePair>| {
                let ls = &encoded[syms[left].start..syms[left].end];
                let rs = &encoded[syms[right].start..syms[right].end];
                scratch.clear();
                scratch.push_str(ls);
                scratch.push('\0');
                scratch.push_str(rs);
                if let Some(&rank) = merges.get(scratch.as_str()) {
                    heap.push(BpePair { rank, left, right, merged_len: ls.len() + rs.len() });
                }
            };
            for i in 0..syms.len() - 1 {
                push_pair(i, i + 1, &syms, &mut scratch, &mut heap);
            }
            while let Some(pair) = heap.pop() {
                if !syms[pair.left].alive || !syms[pair.right].alive {
                    continue;
                }
                if syms[pair.left].next != pair.right as i32 {
                    continue;
                }
                let cur_len = (syms[pair.left].end - syms[pair.left].start)
                    + (syms[pair.right].end - syms[pair.right].start);
                if cur_len != pair.merged_len {
                    continue;
                }
                syms[pair.left].end = syms[pair.right].end;
                let next = syms[pair.right].next;
                syms[pair.left].next = next;
                if next >= 0 {
                    syms[next as usize].prev = pair.left as i32;
                }
                syms[pair.right].alive = false;
                let prev = syms[pair.left].prev;
                if prev >= 0 {
                    push_pair(prev as usize, pair.left, &syms, &mut scratch, &mut heap);
                }
                if next >= 0 {
                    push_pair(pair.left, next as usize, &syms, &mut scratch, &mut heap);
                }
            }
        }

        let mut cur = 0i32;
        while cur >= 0 {
            let s = &syms[cur as usize];
            let slice = &encoded[s.start..s.end];
            if let Some(&id) = self.map.get(slice) {
                out.push(id);
            } else {
                // Fall back character-by-character if the vocab omits a merged/byte glyph.
                let mut tmp = [0u8; 4];
                for ch in slice.chars() {
                    let single = ch.encode_utf8(&mut tmp);
                    if let Some(&id) = self.map.get(single) {
                        out.push(id);
                    } else if let Some(b) = char_to_byte(ch) {
                        if self.byte_tokens[b as usize] != NO_TOKEN {
                            out.push(self.byte_tokens[b as usize]);
                        } else if let Some(u) = self.unk {
                            out.push(u);
                        }
                    } else if let Some(u) = self.unk {
                        out.push(u);
                    }
                }
            }
            cur = s.next;
        }
    }

    /// Decode a whole sequence. With `strip_leading_space`, drop the single space that the
    /// SPM prefix adds in front of the first word.
    pub fn decode(&self, ids: &[u32], strip_leading_space: bool) -> String {
        let mut bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        if strip_leading_space && self.add_space_prefix && bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn char_to_byte(ch: char) -> Option<u8> {
    let idx = ch as usize;
    if idx < CHAR_TO_BYTE.len() && CHAR_TO_BYTE[idx] >= 0 {
        Some(CHAR_TO_BYTE[idx] as u8)
    } else {
        None
    }
}

fn bpe_token_to_bytes(tok: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(tok.len());
    let mut utf8 = [0u8; 4];
    for ch in tok.chars() {
        if let Some(b) = char_to_byte(ch) {
            bytes.push(b);
        } else {
            bytes.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
        }
    }
    bytes
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_default_punct_or_sym(c: char) -> bool {
    // Matches `[\p{P}$+<=>^~|]+` across ASCII and common Unicode punctuation blocks.
    c.is_ascii_punctuation()
        || matches!(
            c,
            '\u{00A1}' | '\u{00AB}' | '\u{00B7}' | '\u{00BB}' | '\u{00BF}'
                | '\u{2010}'..='\u{2027}'
                | '\u{2030}'..='\u{205E}'
                | '\u{3001}'..='\u{3003}'
                | '\u{3008}'..='\u{3011}'
                | '\u{3014}'..='\u{301F}'
                | '\u{FF01}'..='\u{FF0F}'
                | '\u{FF1A}'..='\u{FF20}'
                | '\u{FF3B}'..='\u{FF40}'
                | '\u{FF5B}'..='\u{FF65}'
        )
}

fn chars_with_offsets(text: &str) -> (Vec<char>, Vec<usize>) {
    let mut cpts = Vec::with_capacity(text.len());
    let mut offsets = Vec::with_capacity(text.len() + 1);
    for (pos, ch) in text.char_indices() {
        cpts.push(ch);
        offsets.push(pos);
    }
    offsets.push(text.len());
    (cpts, offsets)
}

fn contraction_len(cpts: &[char], pos: usize, case_insensitive: bool) -> usize {
    if pos + 1 >= cpts.len() || cpts[pos] != '\'' {
        return 0;
    }
    let norm = |c: char| if case_insensitive { c.to_ascii_lowercase() } else { c };
    let c1 = norm(cpts[pos + 1]);
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    if pos + 2 < cpts.len() {
        let c2 = norm(cpts[pos + 2]);
        if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            return 3;
        }
    }
    0
}

fn emit_whitespace_run(cpts: &[char], start: usize, handle_newlines: bool) -> usize {
    let n = cpts.len();
    let mut end = start;
    let mut last_rn = None;
    while end < n && cpts[end].is_whitespace() {
        if handle_newlines && (cpts[end] == '\r' || cpts[end] == '\n') {
            last_rn = Some(end + 1);
        }
        end += 1;
    }
    if let Some(rn_end) = last_rn {
        return rn_end;
    }
    if end - start > 1 && end < n {
        end - 1
    } else {
        end
    }
}

/// Pre-tokenizer matching llama.cpp `unicode_regex_split_custom_llama3` (`max_digits = 3`)
/// and `unicode_regex_split_custom_qwen2` (`max_digits = 1`).
fn pretokenize_llama3_or_qwen2(text: &str, max_digits: usize) -> Vec<&str> {
    let (cpts, offsets) = chars_with_offsets(text);
    let n = cpts.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cpts[i];
        let cl = contraction_len(&cpts, i, true);
        if cl > 0 {
            out.push(&text[offsets[i]..offsets[i + cl]]);
            i += cl;
            continue;
        }
        // `[^\r\n\p{L}\p{N}]?\p{L}+`
        if is_letter(c) {
            let mut end = i + 1;
            while end < n && is_letter(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        if c != '\r' && c != '\n' && !is_number(c) && i + 1 < n && is_letter(cpts[i + 1]) {
            let mut end = i + 2;
            while end < n && is_letter(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // `\p{N}{1,3}` (Llama3) or `\p{N}` (Qwen2)
        if is_number(c) {
            let mut end = i + 1;
            while end < n && end - i < max_digits && is_number(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let sym_start = if c == ' ' && i + 1 < n { i + 1 } else { i };
        let s = cpts[sym_start];
        if !s.is_whitespace() && !is_letter(s) && !is_number(s) {
            let mut end = sym_start + 1;
            while end < n && !cpts[end].is_whitespace() && !is_letter(cpts[end]) && !is_number(cpts[end]) {
                end += 1;
            }
            while end < n && (cpts[end] == '\r' || cpts[end] == '\n') {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // `\s*[\r\n]+|\s+(?!\S)|\s+`
        let end = emit_whitespace_run(&cpts, i, true);
        out.push(&text[offsets[i]..offsets[end]]);
        i = end;
    }
    out
}

/// Pre-tokenizer matching llama.cpp `unicode_regex_split_custom_gpt2`.
fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let (cpts, offsets) = chars_with_offsets(text);
    let n = cpts.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cpts[i];
        let cl = contraction_len(&cpts, i, false);
        if cl > 0 {
            out.push(&text[offsets[i]..offsets[i + cl]]);
            i += cl;
            continue;
        }
        // ` ?\p{L}+`
        let l_start = if c == ' ' && i + 1 < n && is_letter(cpts[i + 1]) {
            Some(i + 1)
        } else if is_letter(c) {
            Some(i)
        } else {
            None
        };
        if let Some(pos) = l_start {
            let mut end = pos + 1;
            while end < n && is_letter(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // ` ?\p{N}+`
        let n_start = if c == ' ' && i + 1 < n && is_number(cpts[i + 1]) {
            Some(i + 1)
        } else if is_number(c) {
            Some(i)
        } else {
            None
        };
        if let Some(pos) = n_start {
            let mut end = pos + 1;
            while end < n && is_number(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+`
        let p_start = if c == ' ' && i + 1 < n { i + 1 } else { i };
        let p = cpts[p_start];
        if !p.is_whitespace() && !is_letter(p) && !is_number(p) {
            let mut end = p_start + 1;
            while end < n && !cpts[end].is_whitespace() && !is_letter(cpts[end]) && !is_number(cpts[end]) {
                end += 1;
            }
            out.push(&text[offsets[i]..offsets[end]]);
            i = end;
            continue;
        }
        // `\s+(?!\S)|\s+`
        let end = emit_whitespace_run(&cpts, i, false);
        out.push(&text[offsets[i]..offsets[end]]);
        i = end;
    }
    out
}

fn split_matching_runs<F>(chunks: Vec<&str>, pred: F) -> Vec<&str>
where
    F: Fn(char) -> bool,
{
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let mut run_start = 0usize;
        let mut in_match: Option<bool> = None;
        for (pos, ch) in chunk.char_indices() {
            let m = pred(ch);
            if let Some(prev_m) = in_match {
                if m != prev_m {
                    out.push(&chunk[run_start..pos]);
                    run_start = pos;
                }
            }
            in_match = Some(m);
        }
        if !chunk.is_empty() {
            out.push(&chunk[run_start..]);
        }
    }
    out
}

fn split_three_ascii_digits(chunks: Vec<&str>) -> Vec<&str> {
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let b = chunk.as_bytes();
        let mut last = 0usize;
        let mut i = 0usize;
        while i + 3 <= b.len() {
            if b[i].is_ascii_digit() && b[i + 1].is_ascii_digit() && b[i + 2].is_ascii_digit() {
                if i > last {
                    out.push(&chunk[last..i]);
                }
                out.push(&chunk[i..i + 3]);
                last = i + 3;
                i += 3;
            } else {
                i += 1;
            }
        }
        if last < b.len() {
            out.push(&chunk[last..]);
        }
    }
    out
}

fn pretokenize_default(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    // Mirrors llama-vocab.cpp DEFAULT: punct split -> gpt2 -> `\p{N}+` -> `[0-9]{3}`.
    let s1 = split_matching_runs(vec![text], is_default_punct_or_sym);
    let mut s2 = Vec::with_capacity(s1.len());
    for piece in s1 {
        s2.extend(pretokenize_gpt2(piece));
    }
    let s3 = split_matching_runs(s2, is_number);
    split_three_ascii_digits(s3)
}

fn pretokenize(pre: BpePre, text: &str) -> Vec<&str> {
    match pre {
        BpePre::Llama3 => pretokenize_llama3_or_qwen2(text, 3),
        BpePre::Qwen2 => pretokenize_llama3_or_qwen2(text, 1),
        BpePre::Gpt2 => pretokenize_gpt2(text),
        BpePre::Default => pretokenize_default(text),
    }
}

/// Accumulates bytes and releases only complete UTF-8 sequences, so multi-byte characters
/// split across byte-fallback tokens stream correctly.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let mut out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                match e.error_len() {
                    // Truncated sequence at the end: keep waiting for more bytes.
                    None => {
                        self.pending.drain(..valid);
                    }
                    // Genuinely invalid bytes: emit a replacement char and resync.
                    Some(n) => {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid + n);
                        out.push_str(&self.push(&[]));
                    }
                }
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Tokenizer {
        let mut tokens = vec!["<unk>".to_string(), "<s>".into(), "</s>".into()];
        let mut kinds = vec![2, 3, 3];
        let mut scores = vec![0.0f32; 3];
        for b in 0..256 {
            tokens.push(format!("<0x{b:02X}>"));
            kinds.push(6);
            scores.push(0.0);
        }
        for (t, s) in [
            ("\u{2581}", -10.0),
            ("a", -9.0),
            ("b", -9.0),
            ("c", -9.0),
            ("\u{2581}a", -1.0),
            ("ab", -2.0),
            ("\u{2581}ab", -0.5),
            ("abc", -0.1),
            ("<|im_start|>", 0.0),
        ] {
            tokens.push(t.to_string());
            scores.push(s);
            kinds.push(if t.starts_with("<|") { 4 } else { 1 });
        }
        let mut tk = Tokenizer::from_parts(tokens, scores, kinds).unwrap();
        tk.bos = Some(1);
        tk.eos = Some(2);
        tk.unk = Some(0);
        tk
    }

    fn id(t: &Tokenizer, s: &str) -> u32 {
        t.map[s]
    }

    #[test]
    fn merges_by_score_and_adds_prefix_space() {
        let t = vocab();
        // "ab" -> "▁ab": the best merge chain ends in the single token "▁ab"
        assert_eq!(t.encode("ab", false, false), vec![id(&t, "\u{2581}ab")]);
        assert_eq!(t.encode("ab", true, false), vec![1, id(&t, "\u{2581}ab")]);
        // "abc" has a higher-scoring token "abc" but the prefix pair merges first
        let e = t.encode("abc", false, false);
        assert_eq!(t.decode(&e, true), "abc");
    }

    #[test]
    fn spaces_become_prefix_markers_and_roundtrip() {
        let t = vocab();
        for s in ["a b", "ab ab  c", "  leading", "trailing ", "", "a"] {
            let e = t.encode(s, false, false);
            assert_eq!(t.decode(&e, true), s, "roundtrip of {s:?}");
        }
    }

    #[test]
    fn byte_fallback_handles_any_unicode() {
        let t = vocab();
        for s in ["é", "日本語 text", "emoji 🎉🎉", "\u{0}\n\t", "mixed ab é"] {
            let e = t.encode(s, false, false);
            assert_eq!(t.decode(&e, true), s, "roundtrip of {s:?}");
        }
        let e = t.encode("é", false, false);
        // "▁" then C3 A9 as two byte tokens
        assert_eq!(e, vec![id(&t, "\u{2581}"), id(&t, "<0xC3>"), id(&t, "<0xA9>")]);
    }

    #[test]
    fn special_tokens_only_when_requested() {
        let t = vocab();
        let with = t.encode("<|im_start|>ab", false, true);
        assert_eq!(with[0], id(&t, "<|im_start|>"));
        // text right after a special token gets the SPM space prefix, like llama.cpp
        assert_eq!(with[1], id(&t, "\u{2581}ab"));
        let without = t.encode("<|im_start|>ab", false, false);
        assert_ne!(with, without);
        assert_eq!(t.decode(&without, true), "<|im_start|>ab");
        // control tokens decode to nothing
        assert_eq!(t.decode(&[1, 2], false), "");
    }

    #[test]
    fn utf8_stream_waits_for_complete_characters() {
        let mut s = Utf8Stream::default();
        let bytes = "é日🎉".as_bytes();
        let mut out = String::new();
        for b in bytes {
            out.push_str(&s.push(&[*b]));
        }
        out.push_str(&s.flush());
        assert_eq!(out, "é日🎉");
        // invalid bytes become replacement characters and do not stall the stream
        let mut s = Utf8Stream::default();
        let o = s.push(&[b'a', 0xFF, b'b']);
        assert_eq!(o, "a\u{FFFD}b");
        // dangling lead byte is flushed lossily
        let mut s = Utf8Stream::default();
        assert_eq!(s.push(&[0xE6]), "");
        assert_eq!(s.flush(), "\u{FFFD}");
    }

    #[test]
    fn long_input_is_fast_enough() {
        let t = vocab();
        let text = "ab c ".repeat(40_000);
        let start = std::time::Instant::now();
        let e = t.encode(&text, false, false);
        assert!(!e.is_empty());
        assert!(start.elapsed().as_secs_f32() < 5.0, "tokenization must be near-linear");
    }

    fn tiny_bpe_vocab(pre: BpePre) -> Tokenizer {
        let mut tokens =
            vec!["<|begin_of_text|>".to_string(), "<|eot_id|>".to_string(), "<|im_start|>".to_string()];
        let mut kinds = vec![3, 3, 4];
        // Add all 256 single-byte GPT-2 characters so any UTF-8 text encodes cleanly.
        for b in 0u8..=255 {
            tokens.push(BYTE_TO_CHAR[b as usize].to_string());
            kinds.push(1);
        }
        for tok in [
            "ab",
            "abc",
            "\u{0120}ab", // " ab"
            "\u{0120}abc",
            "'s",
            "'RE",
            "123",
        ] {
            tokens.push(tok.to_string());
            kinds.push(1);
        }
        let merges = vec![
            "a b".to_string(),
            "ab c".to_string(),
            "\u{0120} a".to_string(),
            "\u{0120}a b".to_string(),
            "\u{0120}ab c".to_string(),
            "' R".to_string(),
            "'R E".to_string(),
            "1 2".to_string(),
            "12 3".to_string(),
        ];
        let mut t = Tokenizer::from_bpe_parts(tokens, kinds, merges, pre).unwrap();
        t.bos = Some(0);
        t.eos = Some(1);
        t
    }

    #[test]
    fn gpt2_byte_unicode_table_is_bijective() {
        let mut seen = [false; 324];
        for b in 0u8..=255 {
            let ch = BYTE_TO_CHAR[b as usize];
            assert!((ch as usize) < 324);
            assert!(!seen[ch as usize], "duplicate mapping for byte {b}");
            seen[ch as usize] = true;
            assert_eq!(char_to_byte(ch), Some(b));
        }
        assert_eq!(BYTE_TO_CHAR[b' ' as usize], '\u{0120}'); // 'Ġ'
        assert_eq!(BYTE_TO_CHAR[b'\n' as usize], '\u{010A}'); // 'Ċ'
        assert_eq!(BYTE_TO_CHAR[b'a' as usize], 'a');
    }

    #[test]
    fn bpe_pretokenizers_match_llama_cpp_rules() {
        // Llama-3: 1..3 digit runs (no leading space), case-insensitive contractions, \s*[\r\n]+
        assert_eq!(
            pretokenize(BpePre::Llama3, "I'M  12345  \n\n  foo'RE"),
            vec!["I", "'M", " ", " ", "123", "45", "  \n\n", " ", " foo", "'RE"]
        );
        // Trailing whitespace lookahead: 3 spaces before word splits 2 + 1
        assert_eq!(pretokenize(BpePre::Llama3, "a   b   "), vec!["a", "  ", " b", "   "]);
        // Punctuation with preceding space in Llama-3 attaches [\r\n]*
        assert_eq!(pretokenize(BpePre::Llama3, "hi !\nnext"), vec!["hi", " !\n", "next"]);
        // Qwen2: single digits
        assert_eq!(pretokenize(BpePre::Qwen2, "num 1234"), vec!["num", " ", "1", "2", "3", "4"]);
        // GPT-2: lowercase contractions only, unlimited numbers, `\s+(?!\S)|\s+` splits `\n\nbar`
        assert_eq!(
            pretokenize(BpePre::Gpt2, "I'm I'M 12345  foo\n\nbar"),
            vec!["I", "'m", " I", "'", "M", " 12345", " ", " foo", "\n", "\n", "bar"]
        );
        // Default: punctuation split first, then gpt2, then \p{N}+, then 3-digit chunks
        assert_eq!(pretokenize(BpePre::Default, "a+12345"), vec!["a", "+", "123", "45"]);
    }

    #[test]
    fn bpe_roundtrip_unicode_specials_and_streaming() {
        let t = tiny_bpe_vocab(BpePre::Llama3);
        assert!(t.add_bos);
        for s in ["", "abc", " abc", "hello 世界 🎉\r\n  tab\t\0", "1234 'RE <unk>"] {
            let ids = t.encode(s, true, false);
            assert_eq!(ids.first(), Some(&0), "llama3 default adds BOS");
            assert_eq!(t.decode(&ids, true), s, "roundtrip of {s:?}");
        }
        // Streaming partial UTF-8 across individual BPE byte tokens ("🎉" = 4 UTF-8 bytes)
        let ids = t.encode("🎉", false, false);
        assert_eq!(ids.len(), 4);
        let mut stream = Utf8Stream::default();
        let mut text = String::new();
        for &tok in &ids[..3] {
            text.push_str(&stream.push(&t.token_bytes(tok)));
        }
        assert_eq!(text, "");
        text.push_str(&stream.push(&t.token_bytes(ids[3])));
        text.push_str(&stream.flush());
        assert_eq!(text, "🎉");

        // Special-token injection isolation (`UserDefined` & `Control` ignored when parse_special=false)
        let with = t.encode("<|im_start|>abc", false, true);
        assert_eq!(with, vec![id(&t, "<|im_start|>"), id(&t, "abc")]);
        let without = t.encode("<|im_start|>abc", false, false);
        assert!(!without.contains(&id(&t, "<|im_start|>")));
        assert_eq!(t.decode(&without, false), "<|im_start|>abc");

        // Qwen2 defaults add_bos = false
        let q = tiny_bpe_vocab(BpePre::Qwen2);
        assert!(!q.add_bos);
        let q_ids = q.encode("abc", true, false);
        assert_eq!(q_ids, vec![id(&q, "abc")]);
    }

    #[test]
    fn bpe_long_input_is_fast_enough() {
        let t = tiny_bpe_vocab(BpePre::Llama3);
        let text = "abc 123 ".repeat(20_000);
        let start = std::time::Instant::now();
        let ids = t.encode(&text, false, false);
        assert!(!ids.is_empty());
        assert!(start.elapsed().as_secs_f32() < 5.0, "BPE tokenization must be near-linear");
    }
}
