//! Numeric building blocks for the transformer forward pass.

use crate::gguf::GgmlType;
use crate::quant::{
    dot4_q4_0_q8_0, dot4_q8_0_q8_0, dot_f16_f32, dot_f32_bytes, dot_q4_0_q8_0, dot_q8_0_q8_0, quantize_q8_0,
    Q8_0_BYTES, QK,
};
use rayon::prelude::*;

/// A borrowed weight matrix: `rows` output rows, each `cols` elements long, stored
/// row-major in GGUF encoding `ty`.
#[derive(Clone, Copy)]
pub struct WeightView<'a> {
    pub ty: GgmlType,
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

/// An activation vector plus (when its length allows) its `Q8_0` quantization, so one
/// quantization pass can be shared by several matrix-vector products.
pub struct Act {
    pub x: Vec<f32>,
    pub q8: Vec<u8>,
    has_q8: bool,
}

impl Act {
    pub fn new(n: usize) -> Act {
        let has_q8 = n % QK == 0;
        Act { x: vec![0.0; n], q8: vec![0; if has_q8 { n / QK * Q8_0_BYTES } else { 0 }], has_q8 }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Load `src` (same length as this activation) and quantize it.
    pub fn set(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.x.len());
        self.x.copy_from_slice(src);
        self.requantize();
    }

    /// Re-quantize after writing to `self.x` directly.
    pub fn requantize(&mut self) {
        if self.has_q8 {
            quantize_q8_0(&self.x, &mut self.q8);
        }
    }
}

const PAR_MIN_ROWS: usize = 128;
const ROWS_PER_TASK: usize = 16;

/// `out = W * act`. Parallelized over output rows for large matrices.
pub fn matvec(out: &mut [f32], w: &WeightView, act: &Act) {
    assert_eq!(out.len(), w.rows, "output length must equal weight rows");
    assert_eq!(act.x.len(), w.cols, "activation length must equal weight cols");
    let quantized = matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q8_0);
    assert!(!quantized || act.has_q8, "quantized weights need a 32-aligned activation");
    let rb = w.ty.row_bytes(w.cols);
    assert!(w.data.len() >= rb * w.rows, "weight data too short");
    let nb = w.cols / QK;

    // Compute rows `[r0, r0 + out.len())` into `out`; quantized types use the 4-row kernels.
    let block = |r0: usize, out: &mut [f32]| {
        let mut k = 0;
        if quantized {
            while k + 4 <= out.len() {
                let wr = &w.data[(r0 + k) * rb..];
                let d = if w.ty == GgmlType::Q8_0 {
                    dot4_q8_0_q8_0(wr, rb, &act.q8, nb)
                } else {
                    dot4_q4_0_q8_0(wr, rb, &act.q8, nb)
                };
                out[k..k + 4].copy_from_slice(&d);
                k += 4;
            }
        }
        while k < out.len() {
            let r = r0 + k;
            let wr = &w.data[r * rb..(r + 1) * rb];
            out[k] = match w.ty {
                GgmlType::F32 => dot_f32_bytes(wr, &act.x),
                GgmlType::F16 => dot_f16_f32(wr, &act.x),
                GgmlType::Q8_0 => dot_q8_0_q8_0(wr, &act.q8, nb),
                GgmlType::Q4_0 => dot_q4_0_q8_0(wr, &act.q8, nb),
            };
            k += 1;
        }
    };

    if w.rows < PAR_MIN_ROWS {
        block(0, out);
    } else {
        out.par_chunks_mut(ROWS_PER_TASK)
            .enumerate()
            .for_each(|(ci, chunk)| block(ci * ROWS_PER_TASK, chunk));
    }
}

#[inline]
fn dot_single(ty: GgmlType, wr: &[u8], act: &Act, nb: usize) -> f32 {
    match ty {
        GgmlType::F32 => dot_f32_bytes(wr, &act.x),
        GgmlType::F16 => dot_f16_f32(wr, &act.x),
        GgmlType::Q8_0 => dot_q8_0_q8_0(wr, &act.q8, nb),
        GgmlType::Q4_0 => dot_q4_0_q8_0(wr, &act.q8, nb),
    }
}

/// Batched `out[t] = W * acts[t]` for `n = acts.len()` activation vectors, token-major
/// (`out[t * rows + r]`). Each weight row is read once and reused for all `n` tokens while it
/// is hot in L1, which is what makes prompt prefill much faster than `n` separate matvecs.
/// `scratch` is a reusable buffer for the row-major intermediate result.
pub fn matmat(out: &mut [f32], w: &WeightView, acts: &[Act], scratch: &mut Vec<f32>) {
    let n = acts.len();
    assert!(n > 0);
    if n == 1 {
        return matvec(out, w, &acts[0]);
    }
    assert_eq!(out.len(), n * w.rows, "output must hold n * rows values");
    let quantized = matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q8_0);
    for a in acts {
        assert_eq!(a.x.len(), w.cols, "activation length must equal weight cols");
        assert!(!quantized || a.has_q8, "quantized weights need a 32-aligned activation");
    }
    let rb = w.ty.row_bytes(w.cols);
    assert!(w.data.len() >= rb * w.rows, "weight data too short");
    let nb = w.cols / QK;
    scratch.clear();
    scratch.resize(w.rows * n, 0.0);

    // `chunk` holds rows [r0, r0 + m) laid out row-major: chunk[k * n + t].
    let block = |r0: usize, chunk: &mut [f32]| {
        let m = chunk.len() / n;
        let mut k = 0;
        if quantized {
            while k + 4 <= m {
                let wr = &w.data[(r0 + k) * rb..];
                for (t, a) in acts.iter().enumerate() {
                    let d = if w.ty == GgmlType::Q8_0 {
                        dot4_q8_0_q8_0(wr, rb, &a.q8, nb)
                    } else {
                        dot4_q4_0_q8_0(wr, rb, &a.q8, nb)
                    };
                    for (j, dv) in d.iter().enumerate() {
                        chunk[(k + j) * n + t] = *dv;
                    }
                }
                k += 4;
            }
        }
        while k < m {
            let r = r0 + k;
            let wr = &w.data[r * rb..(r + 1) * rb];
            for (t, a) in acts.iter().enumerate() {
                chunk[k * n + t] = dot_single(w.ty, wr, a, nb);
            }
            k += 1;
        }
    };
    if w.rows < PAR_MIN_ROWS {
        block(0, &mut scratch[..]);
    } else {
        scratch
            .par_chunks_mut(ROWS_PER_TASK * n)
            .enumerate()
            .for_each(|(ci, chunk)| block(ci * ROWS_PER_TASK, chunk));
    }
    for r in 0..w.rows {
        for t in 0..n {
            out[t * w.rows + r] = scratch[r * n + t];
        }
    }
}

/// RMS normalization: `out = x / sqrt(mean(x^2) + eps) * weight` (f64 accumulation).
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert!(out.len() == x.len() && x.len() == weight.len());
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let scale = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// Numerically stable in-place softmax.
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Inverse frequencies `base^(-2i/n_rot)` for `i in 0..n_rot/2`, optionally divided by
/// per-dimension `factors` (Llama-3 style `rope_freqs.weight`).
pub fn rope_inv_freq(n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    (0..n_rot / 2)
        .map(|i| {
            let f = (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
            let div = factors.and_then(|fs| fs.get(i)).copied().unwrap_or(1.0) as f64;
            (f / div) as f32
        })
        .collect()
}

/// Rotate the first `n_rot` dimensions of one head in place.
/// `neox = false`: pairs are adjacent `(x[2i], x[2i+1])` (LLaMA).
/// `neox = true`: pairs are split halves `(x[i], x[i + n_rot/2])` (Qwen, GPT-NeoX).
pub fn rope_head(x: &mut [f32], n_rot: usize, pos: usize, inv_freq: &[f32], neox: bool) {
    let half = n_rot / 2;
    debug_assert!(inv_freq.len() >= half && x.len() >= n_rot);
    for (i, &freq) in inv_freq.iter().enumerate().take(half) {
        let angle = pos as f32 * freq;
        let (s, c) = angle.sin_cos();
        let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (x[a], x[b]);
        x[a] = x0 * c - x1 * s;
        x[b] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    #[test]
    fn softmax_sums_to_one_and_is_stable() {
        let mut v = vec![1000.0, 1001.0, 999.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[1] > v[0] && v[0] > v[2]);
        let mut e: Vec<f32> = vec![];
        softmax(&mut e);
    }

    #[test]
    fn rmsnorm_unit_weights_has_unit_rms() {
        let x = [3.0f32, -4.0, 1.0, 2.0];
        let w = [1.0f32; 4];
        let mut o = [0f32; 4];
        rmsnorm(&mut o, &x, &w, 0.0);
        let rms = (o.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rope_preserves_norm_and_pos_zero_is_identity() {
        let inv = rope_inv_freq(8, 10000.0, None);
        for neox in [false, true] {
            let orig = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
            let mut x = orig;
            rope_head(&mut x, 8, 0, &inv, neox);
            assert_eq!(x, orig);
            rope_head(&mut x, 8, 37, &inv, neox);
            let n0: f32 = orig[..8].iter().map(|v| v * v).sum();
            let n1: f32 = x[..8].iter().map(|v| v * v).sum();
            assert!((n0 - n1).abs() < 1e-3);
            assert_eq!(&x[8..], &orig[8..], "dims beyond n_rot are untouched");
        }
    }

    #[test]
    fn rope_variants_pair_different_elements() {
        let inv = rope_inv_freq(4, 10000.0, None);
        let mut a = [1.0f32, 0.0, 0.0, 0.0];
        let mut b = a;
        rope_head(&mut a, 4, 3, &inv, false); // pairs (0,1): x0 spreads into x1
        rope_head(&mut b, 4, 3, &inv, true); // pairs (0,2): x0 spreads into x2
        assert!(a[1].abs() > 1e-3 && a[2] == 0.0);
        assert!(b[2].abs() > 1e-3 && b[1] == 0.0);
    }

    #[test]
    fn matvec_f32_and_q8_agree_with_manual() {
        // 3 rows x 32 cols, weights = row index + 1 (exactly representable)
        let cols = 32;
        let mut w32 = Vec::new();
        let mut wq8 = Vec::new();
        for r in 0..3 {
            for _ in 0..cols {
                w32.extend(((r + 1) as f32).to_le_bytes());
            }
            wq8.extend(f32_to_f16((r + 1) as f32 / 127.0 * 1.0).to_le_bytes());
            wq8.extend([127u8; 32]);
        }
        let mut act = Act::new(cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.25 - 3.0).collect();
        act.set(&x);
        let sum: f32 = x.iter().sum();
        let mut out = [0f32; 3];
        matvec(&mut out, &WeightView { ty: GgmlType::F32, data: &w32, rows: 3, cols }, &act);
        for (r, o) in out.iter().enumerate() {
            assert!((o - (r + 1) as f32 * sum).abs() < 1e-3);
        }
        matvec(&mut out, &WeightView { ty: GgmlType::Q8_0, data: &wq8, rows: 3, cols }, &act);
        for (r, o) in out.iter().enumerate() {
            assert!((o - (r + 1) as f32 * sum).abs() < 0.2, "{o} vs {sum}");
        }
    }

    #[test]
    fn matmat_equals_repeated_matvec_for_every_type() {
        let (rows, cols, n) = (137usize, 96usize, 5usize); // odd row count exercises the remainder path
        let mut seed = 9u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut q8 = Vec::new();
        let mut q4 = Vec::new();
        let mut f32w = Vec::new();
        for _ in 0..rows {
            for _ in 0..cols / 32 {
                q8.extend(f32_to_f16(0.02).to_le_bytes());
                q8.extend((0..32).map(|_| (next() % 255) as u8));
                q4.extend(f32_to_f16(0.02).to_le_bytes());
                q4.extend((0..16).map(|_| next() as u8));
            }
            for _ in 0..cols {
                f32w.extend((((next() % 200) as f32 - 100.0) / 50.0).to_le_bytes());
            }
        }
        let acts: Vec<Act> = (0..n)
            .map(|t| {
                let mut a = Act::new(cols);
                a.set(&(0..cols).map(|i| ((i * 7 + t * 13) % 23) as f32 * 0.3 - 3.0).collect::<Vec<_>>());
                a
            })
            .collect();
        let mut scratch = Vec::new();
        for (ty, data) in [(GgmlType::Q8_0, &q8), (GgmlType::Q4_0, &q4), (GgmlType::F32, &f32w)] {
            let w = WeightView { ty, data, rows, cols };
            let mut batched = vec![0f32; n * rows];
            matmat(&mut batched, &w, &acts, &mut scratch);
            for t in 0..n {
                let mut single = vec![0f32; rows];
                matvec(&mut single, &w, &acts[t]);
                for r in 0..rows {
                    let (a, b) = (batched[t * rows + r], single[r]);
                    assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "{ty:?} t={t} r={r}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn matvec_parallel_matches_serial() {
        let cols = 64;
        let rows = 300; // above PAR_MIN_ROWS
        let w: Vec<u8> = (0..rows * cols).flat_map(|i| ((i % 13) as f32 - 6.0).to_le_bytes()).collect();
        let mut act = Act::new(cols);
        let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32).collect();
        act.set(&x);
        let mut out = vec![0f32; rows];
        matvec(&mut out, &WeightView { ty: GgmlType::F32, data: &w, rows, cols }, &act);
        for (r, o) in out.iter().enumerate() {
            let want: f32 =
                x.iter().enumerate().map(|(c, xv)| (((r * cols + c) % 13) as f32 - 6.0) * xv).sum();
            assert!((o - want).abs() < 1e-2, "row {r}");
        }
    }
}
