#![no_main]

use libfuzzer_sys::fuzz_target;
use tinyllm::sampler::{argmax, Sampler, SamplerParams};

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 20 {
        return;
    }
    let temperature = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let top_k = data[4] as usize;
    let top_p = f32::from_le_bytes([data[5], data[6], data[7], data[8]]);
    let repeat_penalty = f32::from_le_bytes([data[9], data[10], data[11], data[12]]);
    let repeat_last_n = data[13] as usize;
    let seed = u64::from_le_bytes([
        data[14], data[15], data[16], data[17], data[18], data[19], data[0], data[4],
    ]);

    let rest = &data[20..];
    let n_logits = (rest.len() / 4).min(2048);
    if n_logits == 0 {
        return;
    }
    let mut logits: Vec<f32> = rest[..n_logits * 4].chunks_exact(4).map(|c| f32::from_bits(read_u32(c))).collect();
    let history: Vec<u32> = rest[n_logits * 4..]
        .iter()
        .map(|&b| (b as u32) % (n_logits as u32))
        .collect();

    let params = SamplerParams { temperature, top_k, top_p, repeat_penalty, repeat_last_n, seed };
    let mut sampler = Sampler::new(params);
    let greedy = argmax(&logits);
    assert!((greedy as usize) < n_logits);
    let picked = sampler.sample(&mut logits, &history);
    assert!((picked as usize) < n_logits);
});
