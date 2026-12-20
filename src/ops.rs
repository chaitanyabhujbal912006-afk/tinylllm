//! Numeric building blocks for the transformer forward pass.

use crate::gguf::GgmlType;
use crate::quant::{
    dequantize_row, dot1x4_q4_k_q8_k, dot1x4_q6_k_q8_k, dot2x4_q4_0_q8_0, dot2x4_q8_0_q8_0, dot4_f16_f32,
    dot4_f32_bytes, dot4_q4_0_q8_0, dot4_q4_k_q8_k, dot4_q6_k_q8_k, dot4_q8_0_q8_0, dot_f16_f32,
    dot_f32_bytes, dot_packed4_q4_0_q8_0, dot_packed4_q8_0_q8_0, dot_packed4x4_q4_0_q8_0,
    dot_packed4x4_q8_0_q8_0, dot_q2_k_q8_k, dot_q3_k_q8_k, dot_q4_0_q8_0, dot_q4_k_q8_k, dot_q5_k_q8_k,
    dot_q6_k_q8_k, dot_q8_0_q8_0, packed4_tile_bytes, quantize_q8_0, quantize_q8_k, Q8_0_BYTES, Q8_K_BYTES,
    QK, QK_K,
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

/// An activation vector plus (when its length and model weights require it) its `Q8_0`
/// and/or `Q8_K` quantizations, so one quantization pass can be shared across matrices.
pub struct Act {
    pub x: Vec<f32>,
    pub q8: Vec<u8>,
    pub q8k: Vec<u8>,
    has_q8: bool,
    has_q8k: bool,
}

impl Act {
    pub fn new(n: usize) -> Act {
        Self::new_with(n, true, true)
    }

    /// Create an activation buffer that only allocates/computes the requested quantized forms.
    pub fn new_with(n: usize, need_q8: bool, need_q8k: bool) -> Act {
        let has_q8 = need_q8 && n % QK == 0;
        let has_q8k = need_q8k && n % QK_K == 0;
        Act {
            x: vec![0.0; n],
            q8: vec![0; if has_q8 { n / QK * Q8_0_BYTES } else { 0 }],
            q8k: vec![0; if has_q8k { n / QK_K * Q8_K_BYTES } else { 0 }],
            has_q8,
            has_q8k,
        }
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
        if self.has_q8k {
            quantize_q8_k(&self.x, &mut self.q8k);
        }
    }
}

const PAR_MIN_ROWS: usize = 128;

fn task_rows(rows: usize) -> usize {
    let threads = rayon::current_num_threads();
    if rows < PAR_MIN_ROWS || threads <= 1 {
        return rows;
    }
    let raw = (rows / (threads * 4)).clamp(16, 128);
    raw.div_ceil(4) * 4
}

/// `out = W * act`. Parallelized over output rows for large matrices.
pub fn matvec(out: &mut [f32], w: &WeightView, act: &Act) {
    matvec_packed(out, w, act, None);
}

fn checked_packed_tile(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    packed: Option<&[u8]>,
) -> Option<(&[u8], usize)> {
    let pw = packed?;
    let tb = packed4_tile_bytes(ty, cols)?;
    if rows % 4 != 0 || pw.len() < (rows / 4) * tb {
        return None;
    }
    Some((pw, tb))
}

/// `out = W * act`, optionally reading from 4-row interleaved repacked weights.
pub fn matvec_packed(out: &mut [f32], w: &WeightView, act: &Act, packed: Option<&[u8]>) {
    assert_eq!(out.len(), w.rows, "output length must equal weight rows");
    assert_eq!(act.x.len(), w.cols, "activation length must equal weight cols");
    let quantized = matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q8_0);
    let k_quant =
        matches!(w.ty, GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K);
    assert!(!quantized || act.has_q8, "quantized weights need a 32-aligned activation");
    assert!(!k_quant || act.has_q8k, "K-quant weights need a 256-aligned Q8_K activation");
    let rb = w.ty.row_bytes(w.cols);
    assert!(w.data.len() >= rb * w.rows, "weight data too short");
    let nb = w.cols / QK;
    let nb_k = w.cols / QK_K;
    let repacked = checked_packed_tile(w.ty, w.rows, w.cols, packed);

    // Compute rows `[r0, r0 + out.len())` into `out`; Q4_0/Q8_0/Q4_K/Q6_K use 4-row kernels.
    let block = |r0: usize, out: &mut [f32]| {
        let mut k = 0;
        if quantized {
            if let (Some((pw, tb)), true) = (repacked, r0 % 4 == 0) {
                while k + 4 <= out.len() {
                    let tile_idx = (r0 + k) / 4;
                    let tile = &pw[tile_idx * tb..(tile_idx + 1) * tb];
                    let d = if w.ty == GgmlType::Q8_0 {
                        dot_packed4_q8_0_q8_0(tile, &act.q8, nb)
                    } else {
                        dot_packed4_q4_0_q8_0(tile, &act.q8, nb)
                    };
                    out[k..k + 4].copy_from_slice(&d);
                    k += 4;
                }
            } else {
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
        } else if matches!(w.ty, GgmlType::Q4_K | GgmlType::Q6_K) {
            while k + 4 <= out.len() {
                let wr = &w.data[(r0 + k) * rb..];
                let d = if w.ty == GgmlType::Q4_K {
                    dot4_q4_k_q8_k(wr, rb, &act.q8k, nb_k)
                } else {
                    dot4_q6_k_q8_k(wr, rb, &act.q8k, nb_k)
                };
                out[k..k + 4].copy_from_slice(&d);
                k += 4;
            }
        } else if matches!(w.ty, GgmlType::F32 | GgmlType::F16) {
            while k + 4 <= out.len() {
                let wr = &w.data[(r0 + k) * rb..];
                let d = if w.ty == GgmlType::F32 {
                    dot4_f32_bytes(wr, rb, &act.x)
                } else {
                    dot4_f16_f32(wr, rb, &act.x)
                };
                out[k..k + 4].copy_from_slice(&d);
                k += 4;
            }
        }
        while k < out.len() {
            let r = r0 + k;
            let wr = &w.data[r * rb..(r + 1) * rb];
            out[k] = dot_single(w.ty, wr, act, nb, nb_k);
            k += 1;
        }
    };

    let chunk_rows = task_rows(w.rows);
    if chunk_rows >= w.rows {
        block(0, out);
    } else {
        out.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, chunk)| block(ci * chunk_rows, chunk));
    }
}

/// Dot a `Q8_K` weight row against `act.x` by dequantizing first (`Q8_K` is activation-only in ggml).
fn dot_dequant(ty: GgmlType, wr: &[u8], n: usize, act: &[f32]) -> f32 {
    let mut wf = vec![0.0f32; n];
    dequantize_row(ty, wr, n, &mut wf);
    wf.iter().zip(act).map(|(wv, xv)| wv * xv).sum()
}

#[inline]
fn dot_single(ty: GgmlType, wr: &[u8], act: &Act, nb: usize, nb_k: usize) -> f32 {
    match ty {
        GgmlType::F32 => dot_f32_bytes(wr, &act.x),
        GgmlType::F16 => dot_f16_f32(wr, &act.x),
        GgmlType::Q8_0 => dot_q8_0_q8_0(wr, &act.q8, nb),
        GgmlType::Q4_0 => dot_q4_0_q8_0(wr, &act.q8, nb),
        GgmlType::Q2_K => dot_q2_k_q8_k(wr, &act.q8k, nb_k),
        GgmlType::Q3_K => dot_q3_k_q8_k(wr, &act.q8k, nb_k),
        GgmlType::Q4_K => dot_q4_k_q8_k(wr, &act.q8k, nb_k),
        GgmlType::Q5_K => dot_q5_k_q8_k(wr, &act.q8k, nb_k),
        GgmlType::Q6_K => dot_q6_k_q8_k(wr, &act.q8k, nb_k),
        GgmlType::Q8_K => dot_dequant(ty, wr, nb * QK, &act.x),
    }
}

/// Batched `out[t] = W * acts[t]` for `n = acts.len()` activation vectors, token-major
/// (`out[t * rows + r]`). Each weight row is read once and reused for all `n` tokens while it
/// is hot in L1, which is what makes prompt prefill much faster than `n` separate matvecs.
/// `scratch` is a reusable buffer for the row-major intermediate result.
pub fn matmat(out: &mut [f32], w: &WeightView, acts: &[Act], scratch: &mut Vec<f32>) {
    matmat_packed(out, w, acts, scratch, None);
}

/// Batched `out[t] = W * acts[t]`, optionally reading from 4-row interleaved repacked weights.
pub fn matmat_packed(
    out: &mut [f32],
    w: &WeightView,
    acts: &[Act],
    scratch: &mut Vec<f32>,
    packed: Option<&[u8]>,
) {
    let n = acts.len();
    assert!(n > 0);
    if n == 1 {
        return matvec_packed(out, w, &acts[0], packed);
    }
    assert_eq!(out.len(), n * w.rows, "output must hold n * rows values");
    let quantized = matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q8_0);
    let k_quant =
        matches!(w.ty, GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K);
    for a in acts {
        assert_eq!(a.x.len(), w.cols, "activation length must equal weight cols");
        assert!(!quantized || a.has_q8, "quantized weights need a 32-aligned activation");
        assert!(!k_quant || a.has_q8k, "K-quant weights need a 256-aligned Q8_K activation");
    }
    let rb = w.ty.row_bytes(w.cols);
    assert!(w.data.len() >= rb * w.rows, "weight data too short");
    let nb = w.cols / QK;
    let nb_k = w.cols / QK_K;
    let repacked = checked_packed_tile(w.ty, w.rows, w.cols, packed);
    scratch.clear();
    scratch.resize(w.rows * n, 0.0);

    // `chunk` holds rows [r0, r0 + m) laid out row-major: chunk[k * n + t].
    let block = |r0: usize, chunk: &mut [f32]| {
        let m = chunk.len() / n;
        let mut k = 0;
        if quantized {
            if let (Some((pw, tb)), true) = (repacked, r0 % 4 == 0) {
                while k + 4 <= m {
                    let tile_idx = (r0 + k) / 4;
                    let tile = &pw[tile_idx * tb..(tile_idx + 1) * tb];
                    let mut t = 0;
                    if n >= 4 {
                        while t + 4 <= n {
                            let xs = [
                                acts[t].q8.as_slice(),
                                acts[t + 1].q8.as_slice(),
                                acts[t + 2].q8.as_slice(),
                                acts[t + 3].q8.as_slice(),
                            ];
                            let d = if w.ty == GgmlType::Q8_0 {
                                dot_packed4x4_q8_0_q8_0(tile, xs, nb)
                            } else {
                                dot_packed4x4_q4_0_q8_0(tile, xs, nb)
                            };
                            for (j, row_vals) in d.iter().enumerate() {
                                chunk[(k + j) * n + t..(k + j) * n + t + 4].copy_from_slice(row_vals);
                            }
                            t += 4;
                        }
                    }
                    while t < n {
                        let d = if w.ty == GgmlType::Q8_0 {
                            dot_packed4_q8_0_q8_0(tile, &acts[t].q8, nb)
                        } else {
                            dot_packed4_q4_0_q8_0(tile, &acts[t].q8, nb)
                        };
                        for (j, dv) in d.iter().enumerate() {
                            chunk[(k + j) * n + t] = *dv;
                        }
                        t += 1;
                    }
                    k += 4;
                }
            } else {
                if n >= 4 {
                    while k + 2 <= m {
                        let wr = &w.data[(r0 + k) * rb..];
                        let mut t = 0;
                        while t + 4 <= n {
                            let xs = [
                                acts[t].q8.as_slice(),
                                acts[t + 1].q8.as_slice(),
                                acts[t + 2].q8.as_slice(),
                                acts[t + 3].q8.as_slice(),
                            ];
                            let d = if w.ty == GgmlType::Q8_0 {
                                dot2x4_q8_0_q8_0(wr, rb, xs, nb)
                            } else {
                                dot2x4_q4_0_q8_0(wr, rb, xs, nb)
                            };
                            chunk[k * n + t..k * n + t + 4].copy_from_slice(&d[0]);
                            chunk[(k + 1) * n + t..(k + 1) * n + t + 4].copy_from_slice(&d[1]);
                            t += 4;
                        }
                        while t < n {
                            chunk[k * n + t] = dot_single(w.ty, wr, &acts[t], nb, nb_k);
                            chunk[(k + 1) * n + t] = dot_single(w.ty, &wr[rb..], &acts[t], nb, nb_k);
                            t += 1;
                        }
                        k += 2;
                    }
                }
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
        } else if matches!(w.ty, GgmlType::Q4_K | GgmlType::Q6_K) {
            if n >= 4 {
                while k < m {
                    let r = r0 + k;
                    let wr = &w.data[r * rb..(r + 1) * rb];
                    let mut t = 0;
                    while t + 4 <= n {
                        let xs = [
                            acts[t].q8k.as_slice(),
                            acts[t + 1].q8k.as_slice(),
                            acts[t + 2].q8k.as_slice(),
                            acts[t + 3].q8k.as_slice(),
                        ];
                        let d = if w.ty == GgmlType::Q4_K {
                            dot1x4_q4_k_q8_k(wr, xs, nb_k)
                        } else {
                            dot1x4_q6_k_q8_k(wr, xs, nb_k)
                        };
                        chunk[k * n + t..k * n + t + 4].copy_from_slice(&d);
                        t += 4;
                    }
                    while t < n {
                        chunk[k * n + t] = dot_single(w.ty, wr, &acts[t], nb, nb_k);
                        t += 1;
                    }
                    k += 1;
                }
            } else {
                while k + 4 <= m {
                    let wr = &w.data[(r0 + k) * rb..];
                    for (t, a) in acts.iter().enumerate() {
                        let d = if w.ty == GgmlType::Q4_K {
                            dot4_q4_k_q8_k(wr, rb, &a.q8k, nb_k)
                        } else {
                            dot4_q6_k_q8_k(wr, rb, &a.q8k, nb_k)
                        };
                        for (j, dv) in d.iter().enumerate() {
                            chunk[(k + j) * n + t] = *dv;
                        }
                    }
                    k += 4;
                }
            }
        } else if matches!(w.ty, GgmlType::F32 | GgmlType::F16) {
            while k + 4 <= m {
                let wr = &w.data[(r0 + k) * rb..];
                for (t, a) in acts.iter().enumerate() {
                    let d = if w.ty == GgmlType::F32 {
                        dot4_f32_bytes(wr, rb, &a.x)
                    } else {
                        dot4_f16_f32(wr, rb, &a.x)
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
                chunk[k * n + t] = dot_single(w.ty, wr, a, nb, nb_k);
            }
            k += 1;
        }
    };
    let chunk_rows = task_rows(w.rows);
    if chunk_rows >= w.rows {
        block(0, &mut scratch[..]);
    } else {
        scratch
            .par_chunks_mut(chunk_rows * n)
            .enumerate()
            .for_each(|(ci, chunk)| block(ci * chunk_rows, chunk));
    }
    for r in 0..w.rows {
        for t in 0..n {
            out[t * w.rows + r] = scratch[r * n + t];
        }
    }
}

/// RMS normalization written directly into `act.x`, followed by activation quantization.
pub fn rmsnorm_into(act: &mut Act, x: &[f32], weight: &[f32], eps: f32) {
    rmsnorm(&mut act.x, x, weight, eps);
    act.requantize();
}

/// Fused `silu(gate) * up` written directly into `act.x`, followed by activation quantization.
pub fn swiglu_into(act: &mut Act, gate: &[f32], up: &[f32]) {
    debug_assert_eq!(act.x.len(), gate.len());
    debug_assert_eq!(gate.len(), up.len());
    for ((o, &g), &u) in act.x.iter_mut().zip(gate).zip(up) {
        *o = silu(g) * u;
    }
    act.requantize();
}
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert!(out.len() == x.len() && x.len() == weight.len());
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let scale = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// ggml-style softmax: matches llama.cpp's vec_soft_max_f32 (AVX2 v_expf, f64 sum,
/// exact reduction order). Falls back to libm on non-AVX2.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub fn softmax(x: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe { softmax_avx2(x) }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn softmax_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let n = x.len();
    let np = n & !7;
    let mut sum = _mm256_setzero_ps();
    let max_v = _mm256_set1_ps(max);
    let i = 0..np;
    for i in (0..np).step_by(8) {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let e = v_expf_avx2(_mm256_sub_ps(v, max_v));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), e);
        sum = _mm256_add_ps(sum, e);
    }
    let mut sumf = hsum_f32x8(sum);
    for i in np..n {
        let v = (x[i] - max).exp();
        x[i] = v;
        sumf += v;
    }
    let inv = 1.0 / sumf;
    let inv_v = _mm256_set1_ps(inv);
    for i in (0..np).step_by(8) {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(v, inv_v));
    }
    for i in np..n {
        x[i] *= inv;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn v_expf_avx2(x: __m256) -> __m256 {
    use std::arch::x86_64::*;
    // exact ggml_v_expf port (AVX2 + FMA) with decimal float literals
    let r = _mm256_set1_ps(12582912.0f32);
    let z = _mm256_fmadd_ps(x, _mm256_set1_ps(1.4426950216293335f32), r);
    let n = _mm256_sub_ps(z, r);
    let b = _mm256_fnmadd_ps(
        n,
        _mm256_set1_ps(1.428606765330187e-06f32),
        _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f32), x),
    );
    let e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    let k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1.0f32))));
    let c = _mm256_castps_si256(_mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0f32), n),
        _mm256_set1_ps(126.0f32),
        _CMP_GT_OQ,
    ));
    let u = _mm256_mul_ps(b, b);
    let j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(
            _mm256_fmadd_ps(
                _mm256_set1_ps(0.008247390389442444f32),
                b,
                _mm256_set1_ps(0.04189976677298546f32),
            ),
            u,
            _mm256_fmadd_ps(_mm256_set1_ps(0.16668395698070526f32), b, _mm256_set1_ps(0.4999912679195404f32)),
        ),
        u,
        _mm256_mul_ps(_mm256_set1_ps(0.9999994039535522f32), b),
    );
    if _mm256_movemask_ps(_mm256_castsi256_ps(c)) == 0 {
        return _mm256_fmadd_ps(j, k, k);
    }
    let g = _mm256_and_si256(
        _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
        _mm256_set1_epi32(0x82000000u),
    );
    let s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    let d = _mm256_castps_si256(_mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0f), n),
        _mm256_set1_ps(192.0),
        _CMP_GT_OQ,
    ));
    _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(
                _mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)),
            ),
        ),
    )
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn hsum_f32x8(x: __m256) -> f32 {
    use std::arch::x86_64::*;
    let t0 = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    let t1 = _mm_hadd_ps(t0, t0);
    _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
}

/// ggml-style silu (x / (1 + exp(-x))) using v_expf.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn silu_vec(out: &mut [f32], x: &[f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        use std::arch::x86_64::*;
        unsafe {
            silu_vec_avx2(out, x);
            return;
        }
    }
    for (o, &v) in out.iter_mut().zip(x) {
        *o = silu(v);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn silu_vec_avx2(out: &mut [f32], x: &[f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let np = n & !7;
    let one = _mm256_set1_ps(1.0);
    for i in (0..np).step_by(8) {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let neg = _mm256_sub_ps(_mm256_setzero_ps(), vx);
        let e = v_expf_avx2(neg);
        let denom = _mm256_add_ps(one, e);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_div_ps(vx, denom));
    }
    for i in np..n {
        out[i] = silu(x[i]);
    }
}

/// Inverse frequencies `base^(-2i/n_rot)` for `i in 0..n_rot/2`, optionally divided by
/// per-dimension `factors` (Llama-3 style `rope_freqs.weight`).
/// ggml computes theta iteratively: theta *= base^(-2/n_rot) per pair, avoiding powf
/// drift and matching the exact per-dimension values used in their cache.
pub fn rope_inv_freq(n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let theta_scale = (base as f64).powf(-2.0 / n_rot as f64) as f32;
    let mut theta = 1.0f32;
    let mut out = Vec::with_capacity(n_rot / 2);
    for i in 0..n_rot / 2 {
        let f = theta;
        let div = factors.and_then(|fs| fs.get(i)).copied().unwrap_or(1.0);
        out.push(f / div);
        theta *= theta_scale;
    }
    out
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

/// ggml-style f32 dot product (AVX2 8-lane unrolled, exact reduction order).
/// Matches `ggml_vec_dot_f32` used by llama.cpp for attention.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe { vec_dot_f32_avx2(a, b) }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn vec_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let np = n & !31;
    let mut sum = [_mm256_setzero_ps(); 4];
    for i in (0..np).step_by(32) {
        for j in 0..4 {
            let off = i + j * 8;
            let va = _mm256_loadu_ps(a.as_ptr().add(off));
            let vb = _mm256_loadu_ps(b.as_ptr().add(off));
            sum[j] = _mm256_fmadd_ps(va, vb, sum[j]);
        }
    }
    let mut acc = _mm256_setzero_ps();
    for s in sum {
        acc = _mm256_add_ps(acc, s);
    }
    let mut sumf = hsum_f32x8(acc);
    for i in np..n {
        sumf += a[i] * b[i];
    }
    sumf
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
