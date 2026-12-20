#![no_main]

use libfuzzer_sys::fuzz_target;
use tinyllm::tokenizer::{BpePre, Tokenizer};

fn build_spm() -> Tokenizer {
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
    let is_direct = (0x21..=0x7E).contains(&b)
        || (0xA1..=0xAC).contains(&b)
        || (0xAE..=0xFF).contains(&b);
    if is_direct {
        b as char
    } else {
        // Maps shifted bytes [0..32], 127..=160, 173 cleanly onto U+0100..
        let mut n = 0u32;
        for v in 0..b {
            let direct = (0x21..=0x7E).contains(&v)
                || (0xA1..=0xAC).contains(&v)
                || (0xAE..=0xFF).contains(&v);
            if !direct {
                n += 1;
            }
        }
        char::from_u32(256 + n).expect("valid unicode scalar")
    }
}

fn build_bpe(pre: BpePre) -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut kinds = vec![1i32; 256];
    tokens.push("<|endoftext|>".to_string());
    kinds.push(3);
    tokens.push("ab".to_string());
    kinds.push(1);
    let merges = vec![format!("{} {}", gpt2_byte_char(b'a'), gpt2_byte_char(b'b'))];
    Tokenizer::from_bpe_parts(tokens, kinds, merges, pre).expect("valid fuzz bpe vocab")
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let mode = data[0];
    let text = String::from_utf8_lossy(&data[1..]);
    let add_bos = (mode & 1) != 0;
    let parse_special = (mode & 2) != 0;

    let tok = match (mode >> 2) & 3 {
        0 => build_spm(),
        1 => build_bpe(BpePre::Gpt2),
        2 => build_bpe(BpePre::Llama3),
        _ => build_bpe(BpePre::Qwen2),
    };

    let ids = tok.encode(&text, add_bos, parse_special);
    let v = tok.vocab_size() as u32;
    assert!(ids.iter().all(|&id| id < v), "token id out of vocab range");
    let decoded = tok.decode(&ids, (mode & 16) != 0);
    let _ = tok.encode(&decoded, false, false);
});
