//! Generation loop, sampling integration, and context-window behaviour.

mod common;
use common::fixture;
use tinyllm::generate::{generate, generate_with_draft, FinishReason, GenOptions};
use tinyllm::model::{Model, Session};
use tinyllm::sampler::{Sampler, SamplerParams};
use tinyllm::tokenizer::Tokenizer;

fn load(name: &str) -> (Model, Tokenizer) {
    let m = Model::open(fixture(name)).unwrap();
    let t = Tokenizer::from_gguf(m.gguf()).unwrap();
    (m, t)
}

fn run(m: &Model, t: &Tokenizer, prompt: &str, n: usize, seed: u64, temp: f32) -> (String, Vec<u32>) {
    let mut s = Session::new(m, 128).unwrap();
    let mut sampler = Sampler::new(SamplerParams { temperature: temp, seed, ..Default::default() });
    let opts = GenOptions { max_new_tokens: n, stop_at_eos: false, ..Default::default() };
    let mut text = String::new();
    let stats = generate(&mut s, t, prompt, &opts, &mut sampler, &mut |c| {
        text.push_str(c);
        true
    })
    .unwrap();
    (text, stats.generated_ids)
}

#[test]
fn greedy_generation_is_deterministic() {
    let (m, t) = load("tiny_q8_0.gguf");
    let a = run(&m, &t, "the thing is", 20, 1, 0.0);
    let b = run(&m, &t, "the thing is", 20, 999, 0.0); // seed must not matter when greedy
    assert_eq!(a, b);
    assert_eq!(a.1.len(), 20);
}

#[test]
fn sampling_is_reproducible_per_seed() {
    let (m, t) = load("tiny_f32.gguf");
    assert_eq!(run(&m, &t, "in the", 25, 42, 1.0), run(&m, &t, "in the", 25, 42, 1.0));
    assert_ne!(run(&m, &t, "in the", 25, 42, 1.0).1, run(&m, &t, "in the", 25, 43, 1.0).1);
}

#[test]
fn streamed_chunks_concatenate_to_the_decoded_text() {
    let (m, t) = load("tiny_q4_0.gguf");
    let (text, ids) = run(&m, &t, "and that", 40, 7, 0.9);
    assert_eq!(text, t.decode(&ids, false));
}

#[test]
fn context_window_is_enforced() {
    let (m, t) = load("tiny_f32.gguf");
    let mut s = Session::new(&m, 4).unwrap();
    for i in 0..4 {
        s.forward(1 + i).unwrap();
    }
    assert!(s.forward(1).is_err(), "5th token must not fit in a 4-token window");
    s.reset();
    assert!(s.forward(1).is_ok());
    assert!(s.forward(10_000).is_err(), "out-of-vocabulary id must be rejected");

    // generation stops at the end of the window and reports Length
    let mut s = Session::new(&m, 16).unwrap();
    let mut sampler = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let opts = GenOptions { max_new_tokens: 1000, stop_at_eos: false, ..Default::default() };
    let st = generate(&mut s, &t, "the", &opts, &mut sampler, &mut |_| true).unwrap();
    assert_eq!(st.finish, FinishReason::Length);
    assert!(st.prompt_tokens + st.generated_tokens <= 17);

    // a prompt that cannot fit is a clean error
    let mut s = Session::new(&m, 3).unwrap();
    let r =
        generate(&mut s, &t, "the thing is in the string", &GenOptions::default(), &mut sampler, &mut |_| {
            true
        });
    assert!(r.is_err());
}

#[test]
fn callback_can_cancel_generation() {
    let (m, t) = load("tiny_f32.gguf");
    let mut s = Session::new(&m, 64).unwrap();
    let mut sampler = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let opts = GenOptions { max_new_tokens: 50, stop_at_eos: false, ..Default::default() };
    let mut calls = 0;
    let st = generate(&mut s, &t, "the", &opts, &mut sampler, &mut |_| {
        calls += 1;
        calls < 3
    })
    .unwrap();
    assert_eq!(st.finish, FinishReason::Cancelled);
    assert!(st.generated_tokens <= 3);
}

#[test]
fn speculative_greedy_matches_standard_across_every_fixture() {
    let fixtures = [
        "tiny_f32.gguf",
        "tiny_f16.gguf",
        "tiny_q8_0.gguf",
        "tiny_q4_0.gguf",
        "tiny_qwen2_f32.gguf",
        "tiny_q2_k.gguf",
        "tiny_q3_k.gguf",
        "tiny_q4_k.gguf",
        "tiny_q5_k.gguf",
        "tiny_q6_k.gguf",
        "tiny_bpe.gguf",
    ];
    let repeated_prompt = "the thing is in the string and the thing is in the string";
    let mut total_drafted = 0usize;
    for name in fixtures {
        let (m, t) = load(name);
        let mut s_ref = Session::new(&m, 128).unwrap();
        let mut sampler_ref = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        let opts_ref = GenOptions { max_new_tokens: 24, stop_at_eos: false, ..Default::default() };
        let mut text_ref = String::new();
        let st_ref = generate(&mut s_ref, &t, repeated_prompt, &opts_ref, &mut sampler_ref, &mut |c| {
            text_ref.push_str(c);
            true
        })
        .unwrap();

        let mut s_spec = Session::new(&m, 128).unwrap();
        let mut sampler_spec = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        let opts_spec =
            GenOptions { max_new_tokens: 24, stop_at_eos: false, speculative_draft: 5, ..Default::default() };
        let mut text_spec = String::new();
        let st_spec = generate(&mut s_spec, &t, repeated_prompt, &opts_spec, &mut sampler_spec, &mut |c| {
            text_spec.push_str(c);
            true
        })
        .unwrap();

        assert_eq!(st_spec.generated_ids, st_ref.generated_ids, "token mismatch on {name}");
        assert_eq!(text_spec, text_ref, "decoded text mismatch on {name}");
        assert_eq!(s_spec.pos(), s_ref.pos(), "final KV pos mismatch on {name}");
        total_drafted += st_spec.spec_drafted;
    }
    assert!(total_drafted > 0, "expected prompt-lookup draft attempts across fixture suite");
}

#[test]
fn speculative_respects_context_limit_and_truncate_consistency() {
    let (m, t) = load("tiny_q8_0.gguf");
    // Context window boundary parity (exact match right at n_ctx).
    let mut s_ref = Session::new(&m, 20).unwrap();
    let mut samp_ref = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let opts_ref = GenOptions { max_new_tokens: 30, stop_at_eos: false, ..Default::default() };
    let st_ref =
        generate(&mut s_ref, &t, "the thing is the thing is", &opts_ref, &mut samp_ref, &mut |_| true)
            .unwrap();

    let mut s_spec = Session::new(&m, 20).unwrap();
    let mut samp_spec = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let opts_spec =
        GenOptions { max_new_tokens: 30, stop_at_eos: false, speculative_draft: 5, ..Default::default() };
    let st_spec =
        generate(&mut s_spec, &t, "the thing is the thing is", &opts_spec, &mut samp_spec, &mut |_| true)
            .unwrap();

    assert_eq!(st_spec.generated_ids, st_ref.generated_ids);
    assert_eq!(st_spec.finish, st_ref.finish);
    assert_eq!(s_spec.pos(), s_ref.pos());

    // Direct prefill_all_logits + truncate equivalence check.
    let mut s1 = Session::new(&m, 32).unwrap();
    let l1_a = s1.forward(1).unwrap().to_vec();
    let l1_b = s1.forward(2).unwrap().to_vec();
    let mut s2 = Session::new(&m, 32).unwrap();
    let all = s2.prefill_all_logits(&[1, 2, 3, 4]).unwrap();
    let v = m.cfg.vocab_size;
    assert_eq!(s2.pos(), 4);
    for (a, b) in l1_a.iter().zip(&all[..v]) {
        assert!((a - b).abs() < 1e-5);
    }
    for (a, b) in l1_b.iter().zip(&all[v..2 * v]) {
        assert!((a - b).abs() < 1e-5);
    }
    s2.truncate(2).unwrap();
    assert_eq!(s2.pos(), 2);
    let after_trunc = s2.forward(5).unwrap().to_vec();
    let expected = s1.forward(5).unwrap().to_vec();
    for (a, b) in after_trunc.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn draft_model_speculative_greedy_matches_target_across_variants() {
    let pairs = [
        ("tiny_f32.gguf", "tiny_q4_0.gguf"),
        ("tiny_f16.gguf", "tiny_q8_0.gguf"),
        ("tiny_q8_0.gguf", "tiny_q4_0.gguf"),
    ];
    for (target_name, draft_name) in pairs {
        let (mt, tok) = load(target_name);
        let (md, _) = load(draft_name);

        let mut st = Session::new(&mt, 128).unwrap();
        let mut samp_ref = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        let opts_ref = GenOptions { max_new_tokens: 24, stop_at_eos: false, ..Default::default() };
        let mut ref_text = String::new();
        let res_ref = generate(&mut st, &tok, "the thing is", &opts_ref, &mut samp_ref, &mut |c| {
            ref_text.push_str(c);
            true
        })
        .unwrap();

        let mut st_spec = Session::new(&mt, 128).unwrap();
        let mut sd_spec = Session::new(&md, 128).unwrap();
        let mut samp_spec = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        let opts_spec =
            GenOptions { max_new_tokens: 24, stop_at_eos: false, speculative_draft: 5, ..Default::default() };
        let mut spec_text = String::new();
        let res_spec = generate_with_draft(
            &mut st_spec,
            &mut sd_spec,
            &tok,
            "the thing is",
            &opts_spec,
            &mut samp_spec,
            &mut |c| {
                spec_text.push_str(c);
                true
            },
        )
        .unwrap();

        assert_eq!(res_spec.generated_ids, res_ref.generated_ids, "mismatch {target_name}/{draft_name}");
        assert_eq!(spec_text, ref_text);
        assert_eq!(st_spec.pos(), st.pos());
        assert_eq!(sd_spec.pos(), st_spec.pos());
        assert!(res_spec.spec_drafted > 0);
    }

    // Mismatched vocabularies (e.g., BPE vs SPM) are rejected cleanly.
    let (mt, tok) = load("tiny_f32.gguf");
    let (mb, _) = load("tiny_bpe.gguf");
    let mut st = Session::new(&mt, 64).unwrap();
    let mut sd = Session::new(&mb, 64).unwrap();
    let mut samp = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let err =
        generate_with_draft(&mut st, &mut sd, &tok, "the", &GenOptions::default(), &mut samp, &mut |_| true)
            .unwrap_err();
    assert!(err.to_string().contains("vocab"), "unexpected err: {err}");
}
