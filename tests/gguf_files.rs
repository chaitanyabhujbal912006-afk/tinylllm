//! File-format robustness: real fixtures parse; corrupted and truncated files never panic.

mod common;
use common::{fixture, temp_path, Lcg, MODELS};
use tinyllm::gguf::{parse_header, GgufFile};
use tinyllm::model::Model;
use tinyllm::tokenizer::Tokenizer;

#[test]
fn fixtures_parse_with_expected_metadata() {
    for name in MODELS {
        let g = GgufFile::open(fixture(&format!("tiny_{name}.gguf"))).unwrap();
        let arch = g.meta_str("general.architecture").unwrap();
        assert_eq!(arch, if name.starts_with("qwen2") { "qwen2" } else { "llama" });
        assert_eq!(g.meta_u64(&format!("{arch}.block_count")), Some(2));
        assert!(g.tensor("token_embd.weight").is_some());
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.vocab_size(), 381);
    }
}

#[test]
fn every_truncation_of_the_header_is_rejected_without_panicking() {
    let bytes = std::fs::read(fixture("tiny_q8_0.gguf")).unwrap();
    let hdr = parse_header(&bytes).unwrap();
    let end = hdr.data_offset as usize;
    for n in (0..end).step_by(7) {
        let _ = parse_header(&bytes[..n]); // must return, not panic or hang
    }
}

#[test]
fn random_byte_corruption_never_panics() {
    let bytes = std::fs::read(fixture("tiny_q4_0.gguf")).unwrap();
    let hdr_len = parse_header(&bytes).unwrap().data_offset as usize;
    let mut rng = Lcg(99);
    for _ in 0..3000 {
        let mut b = bytes[..hdr_len.min(bytes.len())].to_vec();
        for _ in 0..(1 + rng.next() % 6) {
            let i = (rng.next() as usize) % b.len();
            b[i] = rng.next() as u8;
        }
        let _ = parse_header(&b);
    }
}

#[test]
fn corrupted_model_files_fail_cleanly_through_the_full_loader() {
    let bytes = std::fs::read(fixture("tiny_f32.gguf")).unwrap();
    let hdr_len = parse_header(&bytes).unwrap().data_offset as usize;
    let path = temp_path("corrupt");
    let mut rng = Lcg(5);
    let (mut loaded, mut rejected) = (0, 0);
    for _ in 0..150 {
        let mut b = bytes.clone();
        for _ in 0..(1 + rng.next() % 4) {
            let i = (rng.next() as usize) % hdr_len;
            b[i] = rng.next() as u8;
        }
        std::fs::write(&path, &b).unwrap();
        match Model::open(&path) {
            Ok(m) => {
                loaded += 1;
                // A model that loads must also run without panicking.
                let _ = m.all_logits(&[1, 2, 3], 8);
                let _ = Tokenizer::from_gguf(m.gguf());
            }
            Err(_) => rejected += 1,
        }
    }
    let _ = std::fs::remove_file(&path);
    assert!(rejected > 0, "corruption should be detected at least sometimes (loaded {loaded})");
}

#[test]
fn truncated_tensor_data_is_rejected() {
    let bytes = std::fs::read(fixture("tiny_f32.gguf")).unwrap();
    let path = temp_path("trunc");
    std::fs::write(&path, &bytes[..bytes.len() - 1000]).unwrap();
    assert!(GgufFile::open(&path).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn unsupported_inputs_give_clear_errors() {
    let err = Model::open(fixture("does-not-exist.gguf")).err().unwrap().to_string();
    assert!(err.contains("does-not-exist"));
    let path = temp_path("notgguf");
    std::fs::write(&path, b"this is not a gguf file at all").unwrap();
    assert!(Model::open(&path).err().unwrap().to_string().contains("magic"));
    let _ = std::fs::remove_file(&path);
}
