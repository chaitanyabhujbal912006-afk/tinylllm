//! Token sampling: repetition penalty, temperature, top-k, top-p, greedy.

#[derive(Debug, Clone)]
pub struct SamplerParams {
    /// 0 (or negative) means greedy / argmax.
    pub temperature: f32,
    /// 0 disables top-k.
    pub top_k: usize,
    /// 1.0 disables top-p.
    pub top_p: f32,
    /// 1.0 disables the penalty.
    pub repeat_penalty: f32,
    /// How many of the most recent tokens the penalty looks at.
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        SamplerParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0x5eed,
        }
    }
}

/// xorshift64* generator: tiny, fast, and deterministic for a given seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        // splitmix64 scramble so that small seeds still give well-mixed state
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 0x1234_5678_9abc_def1 } else { z })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `[0, 1)`.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub struct Sampler {
    p: SamplerParams,
    rng: Rng,
}

impl Sampler {
    pub fn new(p: SamplerParams) -> Sampler {
        let rng = Rng::new(p.seed);
        Sampler { p, rng }
    }

    /// Pick the next token. `logits` is modified in place. `history` is the full token
    /// history (only the last `repeat_last_n` entries are used).
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        assert!(!logits.is_empty());
        for l in logits.iter_mut() {
            if l.is_nan() {
                *l = f32::NEG_INFINITY;
            }
        }
        if self.p.repeat_penalty != 1.0 && self.p.repeat_last_n > 0 {
            let start = history.len().saturating_sub(self.p.repeat_last_n);
            let mut seen = std::collections::HashSet::new();
            for &t in &history[start..] {
                if seen.insert(t) {
                    if let Some(l) = logits.get_mut(t as usize) {
                        *l = if *l > 0.0 { *l / self.p.repeat_penalty } else { *l * self.p.repeat_penalty };
                    }
                }
            }
        }
        if self.p.temperature <= 0.0 {
            return argmax(logits);
        }
        let inv_t = 1.0 / self.p.temperature;
        let mut cand: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &l)| l.is_finite())
            .map(|(i, &l)| (i as u32, l * inv_t))
            .collect();
        if cand.is_empty() {
            return 0;
        }
        let by_logit_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.p.top_k > 0 && self.p.top_k < cand.len() {
            cand.select_nth_unstable_by(self.p.top_k - 1, by_logit_desc);
            cand.truncate(self.p.top_k);
        }
        cand.sort_by(by_logit_desc);
        let max = cand[0].1;
        let mut sum = 0f32;
        for c in cand.iter_mut() {
            c.1 = (c.1 - max).exp();
            sum += c.1;
        }
        for c in cand.iter_mut() {
            c.1 /= sum;
        }
        if self.p.top_p < 1.0 {
            let mut cum = 0f32;
            let mut keep = cand.len();
            for (i, c) in cand.iter().enumerate() {
                cum += c.1;
                if cum >= self.p.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
            let s: f32 = cand.iter().map(|c| c.1).sum();
            for c in cand.iter_mut() {
                c.1 /= s;
            }
        }
        let r = self.rng.next_f32();
        let mut acc = 0f32;
        for c in &cand {
            acc += c.1;
            if r < acc {
                return c.0;
            }
        }
        cand.last().unwrap().0
    }
}

/// Index of the largest finite logit (first on ties); 0 if there is none.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if l > best_v {
            best_v = l;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(t: f32, k: usize, p: f32) -> SamplerParams {
        SamplerParams { temperature: t, top_k: k, top_p: p, repeat_penalty: 1.0, repeat_last_n: 64, seed: 1 }
    }

    #[test]
    fn greedy_is_argmax_and_ignores_nan() {
        let mut s = Sampler::new(params(0.0, 0, 1.0));
        let mut l = vec![0.1, f32::NAN, 5.0, 4.9];
        assert_eq!(s.sample(&mut l, &[]), 2);
        let mut all_nan = vec![f32::NAN; 4];
        assert_eq!(s.sample(&mut all_nan, &[]), 0);
    }

    #[test]
    fn same_seed_same_sequence_different_seed_differs() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let run = |seed| {
            let mut s = Sampler::new(SamplerParams { seed, ..params(1.0, 0, 1.0) });
            (0..40).map(|_| s.sample(&mut logits.clone(), &[])).collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn top_k_restricts_support() {
        let logits: Vec<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
        let mut s = Sampler::new(params(5.0, 3, 1.0)); // high temperature, but k = 3
        for _ in 0..500 {
            let t = s.sample(&mut logits.clone(), &[]);
            assert!(t >= 97, "token {t} outside the top 3");
        }
    }

    #[test]
    fn top_p_keeps_the_nucleus_only() {
        // One dominant token (p ~ 0.99) then noise: top_p = 0.9 must always pick it.
        let mut logits = vec![0.0f32; 20];
        logits[5] = 10.0;
        let mut s = Sampler::new(params(1.0, 0, 0.9));
        for _ in 0..300 {
            assert_eq!(s.sample(&mut logits.clone(), &[]), 5);
        }
    }

    #[test]
    fn repetition_penalty_demotes_recent_tokens() {
        let mut s = Sampler::new(SamplerParams { repeat_penalty: 2.0, ..params(0.0, 0, 1.0) });
        let mut l = vec![1.0, 1.5, 0.2];
        // token 1 was just used: 1.5 / 2.0 = 0.75 < 1.0 so token 0 now wins
        assert_eq!(s.sample(&mut l, &[1]), 0);
        // negative logits are multiplied (made more negative)
        let mut l = vec![-1.0, -1.1];
        let mut s = Sampler::new(SamplerParams { repeat_penalty: 2.0, ..params(0.0, 0, 1.0) });
        assert_eq!(s.sample(&mut l, &[0]), 1);
    }

    #[test]
    fn distribution_roughly_matches_softmax() {
        let logits = vec![0.0f32, 1.0, 2.0];
        let mut s = Sampler::new(params(1.0, 0, 1.0));
        let mut counts = [0usize; 3];
        let n = 20_000;
        for _ in 0..n {
            counts[s.sample(&mut logits.clone(), &[]) as usize] += 1;
        }
        let z: f32 = logits.iter().map(|l| l.exp()).sum();
        for i in 0..3 {
            let want = logits[i].exp() / z;
            let got = counts[i] as f32 / n as f32;
            assert!((want - got).abs() < 0.02, "token {i}: want {want}, got {got}");
        }
    }
}
