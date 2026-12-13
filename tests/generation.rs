//! Generation loop, sampling integration, and context-window behaviour.

mod common;
use common::fixture;
use tinyllm::generate::{generate, FinishReason, GenOptions};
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
