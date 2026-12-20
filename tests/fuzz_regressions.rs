//! Deterministic regression tests that replay every seed in `fuzz/corpus/*` and
//! exercise thousands of PRNG-mutated inputs across the four fuzz surfaces:
//! `gguf::parse_header`, `tokenizer`, `sampler`, and `server::parse_http_request`.

use std::fs;
use std::io::Cursor;
use std::path::Path;

use tinyllm::gguf::parse_header;
use tinyllm::sampler::{argmax, Sampler, SamplerParams};
use tinyllm::server::parse_http_request;
use tinyllm::tokenizer::{BpePre, Tokenizer};

struct Xorshift64(u64);

impl Xorshift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn read_corpus(target: &str) -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus").join(target);
    let mut entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing corpus dir {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry"))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    entries
        .into_iter()
        .filter(|e| e.path().is_file())
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let bytes = fs::read(e.path()).expect("read seed");
            (name, bytes)
        })
        .collect()
}

fn build_byte_complete_spm() -> Tokenizer {
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut scores = vec![0.0f32, 0.0, 0.0];
    let mut kinds = vec![2i32, 3, 3];
    for b in 0u8..=255 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(-10.0);
        kinds.push(6);
    }
    for (w, s) in [("\u{2581}", -1.0), ("\u{2581}hello", -0.5), ("\u{2581}world", -0.5), ("ing", -1.5)] {
        tokens.push(w.to_string());
        scores.push(s);
        kinds.push(1);
    }
    Tokenizer::from_parts(tokens, scores, kinds).expect("valid fuzz spm vocab")
}

fn gpt2_byte_char(b: u8) -> char {
    let is_direct = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if is_direct {
        b as char
    } else {
        let mut n = 0u32;
        for v in 0..b {
            let direct = (0x21..=0x7E).contains(&v) || (0xA1..=0xAC).contains(&v) || v >= 0xAE;
            if !direct {
                n += 1;
            }
        }
        char::from_u32(256 + n).expect("valid scalar")
    }
}

fn build_byte_complete_bpe(pre: BpePre) -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut kinds = vec![1i32; 256];
    tokens.push("<|endoftext|>".to_string());
    kinds.push(3);
    tokens.push("ab".to_string());
    kinds.push(1);
    let merges = vec![format!("{} {}", gpt2_byte_char(b'a'), gpt2_byte_char(b'b'))];
    Tokenizer::from_bpe_parts(tokens, kinds, merges, pre).expect("valid fuzz bpe vocab")
}

#[test]
fn gguf_corpus_and_mutations_never_panic() {
    let seeds = read_corpus("gguf_parse");
    assert!(!seeds.is_empty());

    for (name, bytes) in &seeds {
        let res = parse_header(bytes);
        if name == "valid_minimal.bin" {
            let hdr = res.expect("valid_minimal seed should parse");
            assert_eq!(hdr.tensors.len(), 0);
            assert_eq!(hdr.metadata.len(), 1);
            // Every strict prefix of valid_minimal.bin must cleanly fail without panicking.
            for cut in 0..bytes.len() {
                assert!(
                    parse_header(&bytes[..cut]).is_err(),
                    "truncated prefix {cut} unexpectedly succeeded"
                );
            }
        } else {
            assert!(res.is_err(), "malformed seed {name} should return Err");
        }
    }

    let mut rng = Xorshift64(0x9e37_79b9_7f4a_7c15);
    let valid = &seeds.iter().find(|(n, _)| n == "valid_minimal.bin").unwrap().1;
    let mut buf = [0u8; 512];
    for iter in 0..2000 {
        let len = ((rng.next() as usize) % 256) + 1;
        rng.fill(&mut buf[..len]);
        if iter % 4 == 0 && len >= 4 {
            // Force GGUF magic on 25% of random buffers to push past the magic guard.
            let copy_len = valid.len().min(len);
            buf[..copy_len].copy_from_slice(&valid[..copy_len]);
            let flip = (rng.next() as usize) % len;
            buf[flip] ^= (rng.next() as u8) | 1;
        }
        if let Ok(hdr) = parse_header(&buf[..len]) {
            for t in &hdr.tensors {
                let _ = t.n_elements();
                let _ = t.ggml_type();
                let _ = t.byte_size();
            }
        }
    }
}

#[test]
fn tokenizer_corpus_and_roundtrip_mutations_never_panic() {
    let seeds = read_corpus("tokenizer_roundtrip");
    assert!(!seeds.is_empty());

    let spm = build_byte_complete_spm();
    let bpes = [
        build_byte_complete_bpe(BpePre::Gpt2),
        build_byte_complete_bpe(BpePre::Llama3),
        build_byte_complete_bpe(BpePre::Qwen2),
        build_byte_complete_bpe(BpePre::Default),
    ];

    for (_name, data) in &seeds {
        if let Some((&mode, tail)) = data.split_first() {
            let text = String::from_utf8_lossy(tail);
            let tok = match (mode >> 2) & 3 {
                0 => &spm,
                1 => &bpes[0],
                2 => &bpes[1],
                _ => &bpes[2],
            };
            let ids = tok.encode(&text, (mode & 1) != 0, (mode & 2) != 0);
            let v = tok.vocab_size() as u32;
            assert!(ids.iter().all(|&id| id < v));
            let decoded = tok.decode(&ids, (mode & 16) != 0);
            let _ = tok.encode(&decoded, false, false);
        }
    }

    // Verify lossless roundtrip on arbitrary UTF-8 strings when special tokens are disabled.
    let mut rng = Xorshift64(0xfeed_face_cafe_beef);
    let mut raw = [0u8; 192];
    for iter in 0..1000 {
        let n = ((rng.next() as usize) % 160) + 1;
        rng.fill(&mut raw[..n]);
        let s = String::from_utf8_lossy(&raw[..n]).into_owned();
        if !s.is_empty() {
            let spm_ids = spm.encode(&s, false, false);
            assert_eq!(spm.decode(&spm_ids, true), s, "SPM roundtrip failed at iter {iter}");
            for bpe in &bpes {
                let bpe_ids = bpe.encode(&s, false, false);
                assert_eq!(bpe.decode(&bpe_ids, false), s, "BPE roundtrip failed at iter {iter}");
            }
        }
    }
}

#[test]
fn sampler_corpus_and_adversarial_logits_in_bounds() {
    let seeds = read_corpus("sampler_input");
    assert!(!seeds.is_empty());

    let run_bytes = |data: &[u8]| {
        if data.len() < 20 {
            return;
        }
        let params = SamplerParams {
            temperature: f32::from_le_bytes([data[0], data[1], data[2], data[3]]),
            top_k: data[4] as usize,
            top_p: f32::from_le_bytes([data[5], data[6], data[7], data[8]]),
            repeat_penalty: f32::from_le_bytes([data[9], data[10], data[11], data[12]]),
            repeat_last_n: data[13] as usize,
            seed: u64::from_le_bytes([
                data[14], data[15], data[16], data[17], data[18], data[19], data[0], data[4],
            ]),
        };
        let rest = &data[20..];
        let n_logits = (rest.len() / 4).min(512);
        if n_logits == 0 {
            return;
        }
        let mut logits: Vec<f32> = rest[..n_logits * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let history: Vec<u32> =
            rest[n_logits * 4..].iter().map(|&b| (b as u32) % (n_logits as u32)).collect();
        let mut sampler = Sampler::new(params);
        let g = argmax(&logits);
        assert!((g as usize) < n_logits);
        let s = sampler.sample(&mut logits, &history);
        assert!((s as usize) < n_logits);
    };

    for (_name, data) in &seeds {
        run_bytes(data);
    }

    let mut rng = Xorshift64(0x1234_5678_9abc_def0);
    let mut buf = [0u8; 320];
    for iter in 0..1500 {
        let len = 24 + ((rng.next() as usize) % 280);
        rng.fill(&mut buf[..len]);
        if iter % 5 == 0 && len >= 32 {
            // Inject extreme IEEE-754 floats (NaN, +-Inf, subnormal, +-MAX).
            for (slot, val) in
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -f32::MAX, 1e-45].iter().enumerate()
            {
                let off = 20 + ((slot * 4) % (len - 24));
                buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        run_bytes(&buf[..len]);
    }
}

#[test]
fn http_parser_corpus_and_mutations_respect_limits() {
    let seeds = read_corpus("http_request");
    assert!(!seeds.is_empty());

    let max_body = 64 * 1024;
    for (name, bytes) in &seeds {
        let mut cur = Cursor::new(bytes.as_slice());
        let res = parse_http_request(&mut cur, max_body);
        if name == "valid_post.txt" {
            let req = res.expect("valid_post should succeed");
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/v1/chat/completions");
            assert_eq!(req.body, b"{}");
        } else {
            assert!(res.is_err(), "invalid HTTP seed {name} should return Err");
        }
    }

    let mut rng = Xorshift64(0x0bad_f00d_dead_beef);
    let mut buf = [0u8; 512];
    for iter in 0..2000 {
        let len = ((rng.next() as usize) % 480) + 1;
        rng.fill(&mut buf[..len]);
        if iter % 4 == 0 && len >= 32 {
            let hdr = b"POST /v1/completions HTTP/1.1\r\n";
            buf[..hdr.len()].copy_from_slice(hdr);
        }
        let mut cur = Cursor::new(&buf[..len]);
        if let Ok(req) = parse_http_request(&mut cur, max_body) {
            assert!(req.body.len() <= max_body);
        }
    }
}
