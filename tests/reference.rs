//! Numerical correctness: logits must match an independent NumPy implementation
//! (`tools/reference_forward.py`), which was itself cross-checked against llama.cpp
//! (see docs/VERIFICATION.md).

mod common;
use common::{fixture, MODELS};
use tinyllm::model::Model;

fn expected(name: &str) -> (Vec<u32>, Vec<Vec<f32>>) {
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture(&format!("expected_{name}.json"))).unwrap()).unwrap();
    let toks = v["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let rows = v["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
        .collect();
    (toks, rows)
}

#[test]
fn logits_match_reference_for_every_model_variant() {
    for name in MODELS {
        let model = Model::open(fixture(&format!("tiny_{name}.gguf"))).unwrap();
        let (toks, want) = expected(name);
        let got = model.all_logits(&toks, 64).unwrap();
        assert_eq!(got.len(), want.len());
        let mut worst = 0f32;
        for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.len(), w.len());
            for (i, (a, b)) in g.iter().zip(w).enumerate() {
                let err = (a - b).abs();
                worst = worst.max(err);
                assert!(err <= 1e-4 + 1e-4 * b.abs(), "{name}: pos {pos} vocab {i}: {a} vs {b}");
            }
            let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(argmax(g), argmax(w), "{name}: top-1 differs at pos {pos}");
        }
        eprintln!("{name}: max abs error {worst:.2e}");
    }
}

#[test]
fn incremental_decoding_equals_full_recompute() {
    // Logits at position i must not depend on how many later tokens exist (causality) and
    // the KV cache must reproduce a from-scratch run exactly.
    let model = Model::open(fixture("tiny_q8_0.gguf")).unwrap();
    let toks: Vec<u32> = vec![1, 346, 302, 267, 369, 351, 350, 346];
    let full = model.all_logits(&toks, 64).unwrap();
    for cut in 1..toks.len() {
        let part = model.all_logits(&toks[..cut], 64).unwrap();
        assert_eq!(part.last().unwrap(), &full[cut - 1], "prefix of {cut} tokens");
    }
}

#[test]
fn tied_embeddings_use_the_token_table() {
    // tiny_q8_0 has no output.weight; logits must still have full vocab width.
    let model = Model::open(fixture("tiny_q8_0.gguf")).unwrap();
    assert!(model.gguf().tensor("output.weight").is_none());
    let l = model.all_logits(&[1], 8).unwrap();
    assert_eq!(l[0].len(), model.cfg.vocab_size);
    assert!(l[0].iter().all(|v| v.is_finite()));
}

#[test]
fn batched_prefill_matches_token_by_token_forward() {
    use tinyllm::model::{Session, PREFILL_BATCH};
    for name in MODELS {
        let model = Model::open(fixture(&format!("tiny_{name}.gguf"))).unwrap();
        // more tokens than one batch, so chunk boundaries are exercised
        let toks: Vec<u32> = (0..(PREFILL_BATCH + 23) as u32).map(|i| 1 + (i * 37) % 300).collect();
        let want = model.all_logits(&toks, 128).unwrap();
        let mut s = Session::new(&model, 128).unwrap();
        let got = s.prefill(&toks).unwrap().to_vec();
        for (i, (a, b)) in got.iter().zip(want.last().unwrap()).enumerate() {
            assert!((a - b).abs() <= 2e-4 + 2e-4 * b.abs(), "{name}: vocab {i}: {a} vs {b}");
        }
        assert_eq!(s.pos(), toks.len());

        // decoding must continue correctly from the prefilled cache
        let mut s2 = Session::new(&model, 128).unwrap();
        for &t in &toks {
            s2.forward(t).unwrap();
        }
        let a = s.forward(5).unwrap().to_vec();
        let b = s2.forward(5).unwrap().to_vec();
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() <= 2e-4 + 2e-4 * y.abs(), "{name}: continuation vocab {i}: {x} vs {y}");
        }
        // prefill in two calls == one call
        let mut s3 = Session::new(&model, 128).unwrap();
        s3.prefill(&toks[..10]).unwrap();
        let c = s3.prefill(&toks[10..]).unwrap().to_vec();
        for (x, y) in c.iter().zip(&got) {
            assert!((x - y).abs() <= 2e-4 + 2e-4 * y.abs());
        }
    }
}

#[test]
fn prefill_rejects_bad_input() {
    use tinyllm::model::Session;
    let model = Model::open(fixture("tiny_f32.gguf")).unwrap();
    let mut s = Session::new(&model, 8).unwrap();
    assert!(s.prefill(&[]).is_err());
    assert!(s.prefill(&[1, 2, 99999]).is_err());
    assert!(s.prefill(&[1; 9]).is_err());
    assert_eq!(s.pos(), 0, "failed prefill must not advance the position");
    assert!(s.prefill(&[1; 8]).is_ok());
    assert!(s.prefill(&[1]).is_err());
}

#[test]
fn f16_kv_cache_halves_memory_and_matches_f32_logits() {
    use tinyllm::model::Session;
    let toks: Vec<u32> = (0..16).map(|i| 1 + ((i * 7) % 50) as u32).collect();
    for name in ["f32", "qwen2_f32"] {
        let m = Model::open(fixture(&format!("tiny_{name}.gguf"))).unwrap();
        let mut s32 = Session::new_with_kv_f16(&m, 64, false).unwrap();
        let mut s16 = Session::new_with_kv_f16(&m, 64, true).unwrap();
        assert_eq!(s16.kv_cache_bytes() * 2, s32.kv_cache_bytes());

        let l32 = s32.prefill(&toks).unwrap().to_vec();
        let l16 = s16.prefill(&toks).unwrap().to_vec();
        let next32 = s32.forward(7).unwrap().to_vec();
        let next16 = s16.forward(7).unwrap().to_vec();
        for (a, b) in l32.iter().zip(&l16).chain(next32.iter().zip(&next16)) {
            assert!((a - b).abs() <= 5e-3 + 5e-3 * a.abs(), "{name}: {a} vs {b}");
        }
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
        assert_eq!(argmax(&next32), argmax(&next16));
    }
}

#[test]
fn repacked_weights_match_mmap_logits() {
    use tinyllm::model::Session;
    let toks: Vec<u32> = (0..12).map(|i| 1 + ((i * 5) % 48) as u32).collect();
    for name in ["q8_0", "q4_0"] {
        let path = fixture(&format!("tiny_{name}.gguf"));
        let mmap_m = Model::open(&path).unwrap();
        let pack_m = Model::open_with_options(&path, true).unwrap();
        assert_eq!(mmap_m.repacked_bytes(), 0);
        assert!(pack_m.repacked_bytes() > 0);

        let mut sm = Session::new(&mmap_m, 64).unwrap();
        let mut sp = Session::new(&pack_m, 64).unwrap();
        let lm = sm.prefill(&toks).unwrap().to_vec();
        let lp = sp.prefill(&toks).unwrap().to_vec();
        let nm = sm.forward(9).unwrap().to_vec();
        let np = sp.forward(9).unwrap().to_vec();
        for (i, (a, b)) in lm.iter().zip(&lp).chain(nm.iter().zip(&np)).enumerate() {
            assert!((a - b).abs() <= 1e-4 + 1e-4 * a.abs(), "{name} idx {i}: {a} vs {b}");
        }
    }
}
