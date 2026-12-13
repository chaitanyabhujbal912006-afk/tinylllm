//! SentencePiece-style (`tokenizer.ggml.model = "llama"`) tokenizer.
//!
//! Encoding follows llama.cpp's SPM algorithm: split into UTF-8 characters, repeatedly merge
//! the adjacent pair whose concatenation is a vocabulary token with the highest score, then
//! fall back to `<0xXX>` byte tokens for anything left over.
//!
//! GPT-2/BPE vocabularies (Llama-3, Qwen, ...) are not implemented yet; see ROADMAP.

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

const SPACE: char = '\u{2581}'; // '▁'
const NO_TOKEN: u32 = u32::MAX;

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
    pub add_space_prefix: bool,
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
        if model != "llama" {
            return Err(Error::Unsupported(format!(
                "tokenizer model '{model}' (only SentencePiece 'llama' is implemented)"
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
        let mut t = Tokenizer::from_parts(tokens, scores, kinds)?;
        t.bos = id("tokenizer.ggml.bos_token_id").filter(|&i| (i as usize) < t.tokens.len());
        t.eos = id("tokenizer.ggml.eos_token_id").filter(|&i| (i as usize) < t.tokens.len());
        t.unk = id("tokenizer.ggml.unknown_token_id").filter(|&i| (i as usize) < t.tokens.len());
        t.add_bos = g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true);
        t.add_space_prefix = g.meta_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
        Ok(t)
    }

    /// Build a tokenizer directly from vocabulary arrays (used by tests and tools).
    pub fn from_parts(tokens: Vec<String>, scores: Vec<f32>, kinds: Vec<i32>) -> Result<Tokenizer> {
        if tokens.is_empty() || scores.len() != tokens.len() || kinds.len() != tokens.len() {
            return Err(Error::Format("tokenizer arrays are empty or have mismatched lengths".into()));
        }
        let kinds: Vec<Kind> = kinds.into_iter().map(Kind::from_i32).collect();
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
        Ok(Tokenizer {
            tokens,
            scores,
            kinds,
            map,
            byte_tokens,
            specials,
            bos: None,
            eos: None,
            unk: None,
            add_bos: true,
            add_space_prefix: true,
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
        let mut out = Vec::new();
        if add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        // Partition into raw runs and special tokens.
        enum Frag<'a> {
            Raw(&'a str),
            Special(u32),
        }
        let mut frags: Vec<Frag> = Vec::new();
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
                            frags.push(Frag::Raw(&rest[..p]));
                        }
                        frags.push(Frag::Special(id));
                        rest = &rest[p + l..];
                    }
                    None => {
                        frags.push(Frag::Raw(rest));
                        break 'outer;
                    }
                }
            }
        } else if !text.is_empty() {
            frags.push(Frag::Raw(text));
        }
        // Like llama.cpp, the SPM space prefix is added to a raw run when it is the first
        // fragment or directly follows a special token.
        let mut prev_special = true;
        for f in frags.iter() {
            match f {
                Frag::Special(id) => {
                    out.push(*id);
                    prev_special = true;
                }
                Frag::Raw(raw) => {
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
            _ => self.tokens[i].replace(SPACE, " ").into_bytes(),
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
}
