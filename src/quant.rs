//! Block quantization formats and dot-product kernels.
//!
//! Layouts (little-endian), matching ggml:
//! * `Q8_0`: 34-byte block = `f16 d` + 32 x `i8`. Value = `d * q`.
//! * `Q4_0`: 18-byte block = `f16 d` + 16 bytes of nibbles. Element `j` (0..16) is the low
//!   nibble of byte `j`, element `j + 16` is the high nibble. Value = `d * (nibble - 8)`.
//!
//! Quantized weights are multiplied against activations that are first quantized to `Q8_0`
//! (integer dot product, then scaled), exactly like llama.cpp does.

use crate::gguf::GgmlType;

pub const QK: usize = 32;
pub const Q8_0_BYTES: usize = 34;
pub const Q4_0_BYTES: usize = 18;

// K-quant super-block size (elements per block) and block byte sizes, matching ggml.
pub const QK_K: usize = 256;
pub const Q2_K_BYTES: usize = 84;
pub const Q3_K_BYTES: usize = 110;
pub const Q4_K_BYTES: usize = 144;
pub const Q5_K_BYTES: usize = 176;
pub const Q6_K_BYTES: usize = 210;
pub const Q8_K_BYTES: usize = 292;

// ---------------------------------------------------------------- f16 <-> f32

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal half: normalize into an f32 normal number.
            let mut e: i32 = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Round-to-nearest-even conversion.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = ((e as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1; // a carry into the exponent is correct (rounds up to the next binade / inf)
    }
    sign | half
}

#[inline]
fn rd_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn rd_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn rd_i16(b: &[u8]) -> i16 {
    i16::from_le_bytes([b[0], b[1]])
}

/// Mirror of ggml's `get_scale_min_k4`: extract the scale/min 6-bit values for
/// K-quant group `j` from the packed `scales` bytes (little-endian).
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        ((scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
    }
}

/// Unpack the 12-byte `scales` array of `Q4_K`/`Q5_K` into 8 6-bit scales and 8 6-bit mins.
#[inline]
fn unpack_k4_scales_mins(scales_raw: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..8 {
        (sc[j], mn[j]) = get_scale_min_k4(j, scales_raw);
    }
    (sc, mn)
}

/// Unpack the 12-byte `scales` array of `Q3_K` into 16 signed `i8` scale bytes (still biased by +32).
#[inline]
fn unpack_q3_scales(scales_raw: &[u8]) -> [i8; 16] {
    let mut a = [
        u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]),
        u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]),
        u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]),
        0u32,
    ];
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    let t = a[2];
    a[2] = ((a[0] >> 4) & kmask2) | (((t >> 4) & kmask1) << 4);
    a[3] = ((a[1] >> 4) & kmask2) | (((t >> 6) & kmask1) << 4);
    a[0] = (a[0] & kmask2) | ((t & kmask1) << 4);
    a[1] = (a[1] & kmask2) | (((t >> 2) & kmask1) << 4);
    std::array::from_fn(|i| (a[i >> 2] >> (8 * (i & 3))) as u8 as i8)
}

// ---------------------------------------------------------------- dequantization

/// Dequantize one row of `n` elements of type `ty` from `src` into `out[..n]`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], n: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= n);
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)).take(n) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)).take(n) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (bi, blk) in src.chunks_exact(Q8_0_BYTES).take(n / QK).enumerate() {
                let d = rd_f16(blk);
                for j in 0..QK {
                    out[bi * QK + j] = d * (blk[2 + j] as i8 as f32);
                }
            }
        }
        GgmlType::Q4_0 => {
            for (bi, blk) in src.chunks_exact(Q4_0_BYTES).take(n / QK).enumerate() {
                let d = rd_f16(blk);
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[bi * QK + j] = d * (((q & 0x0f) as i32 - 8) as f32);
                    out[bi * QK + j + 16] = d * (((q >> 4) as i32 - 8) as f32);
                }
            }
        }
        GgmlType::Q2_K => {
            // byte layout: scales[16] | qs[64] | d(half) | dmin(half)
            // Mirrors ggml's sequential `*y++` write: qs is re-read at shifts 0,2,4,6
            // while the output cursor advances through all 256 elements.
            for (bi, blk) in src.chunks_exact(Q2_K_BYTES).take(n / QK_K).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = rd_f16(&blk[80..82]);
                let dmin = rd_f16(&blk[82..84]);
                let mut is = 0usize;
                let mut outp = bi * QK_K;
                for ci in 0..2usize {
                    let qpos = ci * 32;
                    let mut shift = 0u32;
                    for _ in 0..4usize {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16usize {
                            let qv = ((qs[qpos + l] >> shift) & 3) as i8;
                            out[outp] = dl * qv as f32 - ml;
                            outp += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16usize {
                            let qv = ((qs[qpos + 16 + l] >> shift) & 3) as i8;
                            out[outp] = dl * qv as f32 - ml;
                            outp += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            // byte layout: hmask[32] | qs[64] | scales[12] | d(half)
            // Mirrors ggml exactly: output cursor advances sequentially, qs advances
            // 32 bytes per chunk, while hmask is fixed and m cycles across chunks.
            for (bi, blk) in src.chunks_exact(Q3_K_BYTES).take(n / QK_K).enumerate() {
                let d = rd_f16(&blk[108..110]);
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales = unpack_q3_scales(&blk[96..108]);
                let mut is = 0usize;
                let mut qpos = 0usize;
                let mut outp = bi * QK_K;
                let mut m = 1u8;
                for _ci in 0..2usize {
                    let mut shift = 0u32;
                    for _ in 0..4usize {
                        let dl = d * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16usize {
                            let mut qv = ((qs[qpos + l] >> shift) & 3) as i8;
                            if hmask[l] & m == 0 {
                                qv -= 4;
                            }
                            out[outp] = dl * qv as f32;
                            outp += 1;
                        }
                        let dl = d * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16usize {
                            let mut qv = ((qs[qpos + 16 + l] >> shift) & 3) as i8;
                            if hmask[16 + l] & m == 0 {
                                qv -= 4;
                            }
                            out[outp] = dl * qv as f32;
                            outp += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                    qpos += 32;
                }
            }
        }
        GgmlType::Q4_K => {
            // byte layout: d(half) | dmin(half) | scales[12] | qs[128]
            for (bi, blk) in src.chunks_exact(Q4_K_BYTES).take(n / QK_K).enumerate() {
                let d = rd_f16(&blk[0..2]);
                let dmin = rd_f16(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for ci in 0..4usize {
                    let qbase = ci * 32;
                    let (sc, m) = get_scale_min_k4(is, scales);
                    is += 1;
                    let d1 = d * sc as f32;
                    let m1 = dmin * m as f32;
                    for l in 0..32usize {
                        out[bi * QK_K + ci * 64 + l] = d1 * (qs[qbase + l] & 0x0f) as f32 - m1;
                    }
                    let (sc, m) = get_scale_min_k4(is, scales);
                    is += 1;
                    let d2 = d * sc as f32;
                    let m2 = dmin * m as f32;
                    for l in 0..32usize {
                        out[bi * QK_K + ci * 64 + 32 + l] = d2 * (qs[qbase + l] >> 4) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            // byte layout: d(half) | dmin(half) | scales[12] | qh[32] | qs[128]
            for (bi, blk) in src.chunks_exact(Q5_K_BYTES).take(n / QK_K).enumerate() {
                let d = rd_f16(&blk[0..2]);
                let dmin = rd_f16(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for ci in 0..4usize {
                    let qbase = ci * 32;
                    let (sc, m) = get_scale_min_k4(is, scales);
                    is += 1;
                    let d1 = d * sc as f32;
                    let m1 = dmin * m as f32;
                    for l in 0..32usize {
                        let q = (qs[qbase + l] & 0x0f) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                        out[bi * QK_K + ci * 64 + l] = d1 * q as f32 - m1;
                    }
                    let (sc, m) = get_scale_min_k4(is, scales);
                    is += 1;
                    let d2 = d * sc as f32;
                    let m2 = dmin * m as f32;
                    for l in 0..32usize {
                        let q = (qs[qbase + l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                        out[bi * QK_K + ci * 64 + 32 + l] = d2 * q as f32 - m2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6_K => {
            // byte layout: ql[128] | qh[64] | scales[16 i8] | d(half)
            for (bi, blk) in src.chunks_exact(Q6_K_BYTES).take(n / QK_K).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(&blk[208..210]);
                for ci in 0..2usize {
                    let is = ci * 8;
                    let qbase = ci * 64;
                    let hbase = ci * 32;
                    for l in 0..32usize {
                        let is2 = l / 16;
                        let q1 = ((ql[qbase + l] & 0x0f | (qh[hbase + l] & 3) << 4) as i8) - 32;
                        let q2 = ((ql[qbase + l + 32] & 0x0f) | (((qh[hbase + l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[qbase + l] >> 4) | (((qh[hbase + l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[qbase + l + 32] >> 4) | (((qh[hbase + l] >> 6) & 3) << 4)) as i8 - 32;
                        out[bi * QK_K + ci * 128 + l] = d * sc[is + is2] as i8 as f32 * q1 as f32;
                        out[bi * QK_K + ci * 128 + l + 32] = d * sc[is + is2 + 2] as i8 as f32 * q2 as f32;
                        out[bi * QK_K + ci * 128 + l + 64] = d * sc[is + is2 + 4] as i8 as f32 * q3 as f32;
                        out[bi * QK_K + ci * 128 + l + 96] = d * sc[is + is2 + 6] as i8 as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Q8_K => {
            // byte layout: d(f32) | qs[256 i8] | bsums[32] (bsums unused for dequantize)
            for (bi, blk) in src.chunks_exact(Q8_K_BYTES).take(n / QK_K).enumerate() {
                let d = rd_f32(&blk[0..4]);
                let qs = &blk[4..260];
                for j in 0..QK_K {
                    out[bi * QK_K + j] = d * (qs[j] as i8 as f32);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- activation quantization

/// Quantize `x` (length multiple of 32) into `Q8_0` blocks. `out` must hold
/// `x.len() / 32 * 34` bytes.
///
/// On x86_64 with AVX2 this replicates ggml's runtime `quantize_row_q8_0`
/// (`id = 127 / amax`, round-to-nearest-even); elsewhere it replicates ggml's
/// scalar reference (`id = 1 / (amax / 127)`, round-half-away-from-zero). The
/// two differ in the last ulp of `id` and at exact .5 products, which flips
/// quantized bytes; with outlier activations those flips move logits by
/// ~0.1 on real models, so matching the runtime semantics matters.
pub fn quantize_q8_0(x: &[f32], out: &mut [u8]) {
    debug_assert_eq!(x.len() % QK, 0);
    debug_assert!(out.len() >= x.len() / QK * Q8_0_BYTES);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        quantize_q8_0_ggml_avx2(x, out);
        return;
    }
    quantize_q8_0_ref(x, out);
}

fn quantize_q8_0_ref(x: &[f32], out: &mut [u8]) {
    for (i, blk) in x.chunks_exact(QK).enumerate() {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let o = &mut out[i * Q8_0_BYTES..(i + 1) * Q8_0_BYTES];
        o[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (j, v) in blk.iter().enumerate() {
            o[2 + j] = (v * id).round() as i8 as u8;
        }
    }
}

fn round_ties_even(v: f32) -> f32 {
    let f = v.floor();
    let d = v - f;
    if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

fn quantize_q8_0_ggml_avx2(x: &[f32], out: &mut [u8]) {
    for (i, blk) in x.chunks_exact(QK).enumerate() {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let o = &mut out[i * Q8_0_BYTES..(i + 1) * Q8_0_BYTES];
        o[..2].copy_from_slice(&f32_to_f16(amax / 127.0).to_le_bytes());
        for (j, v) in blk.iter().enumerate() {
            o[2 + j] = round_ties_even(v * id) as i8 as u8;
        }
    }
}

/// Quantize `x` (length multiple of 256) into `Q8_K` super-blocks. `out` must hold
/// `x.len() / 256 * 292` bytes.
///
/// Replicates ggml's `quantize_row_q8_K_ref`: `max` preserves the sign of the largest-magnitude
/// element, `iscale = -127.0 / max`, `d = 1.0 / iscale`, `qs[j]` uses round-ties-even clamped to
/// `<= 127`, and `bsums[0..16]` stores the 16-element `i16` partial sums.
pub fn quantize_q8_k(x: &[f32], out: &mut [u8]) {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert!(out.len() >= x.len() / QK_K * Q8_K_BYTES);
    for (i, blk) in x.chunks_exact(QK_K).enumerate() {
        let o = &mut out[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in blk {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            o.fill(0);
            continue;
        }
        let iscale = -127.0f32 / max;
        o[0..4].copy_from_slice(&(1.0f32 / iscale).to_le_bytes());
        for (j, &v) in blk.iter().enumerate() {
            let q = (round_ties_even(iscale * v) as i32).min(127) as i8;
            o[4 + j] = q as u8;
        }
        for j in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += o[4 + j * 16 + ii] as i8 as i32;
            }
            o[260 + j * 2..262 + j * 2].copy_from_slice(&(sum as i16).to_le_bytes());
        }
    }
}

// ---------------------------------------------------------------- dot kernels

pub fn dot_q8_0_q8_0_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    let mut sum = 0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let xb = &x[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let mut isum = 0i32;
        for j in 0..QK {
            isum += (wb[2 + j] as i8 as i32) * (xb[2 + j] as i8 as i32);
        }
        sum += rd_f16(wb) * rd_f16(xb) * isum as f32;
    }
    sum
}

pub fn dot_q4_0_q8_0_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    let mut sum = 0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q4_0_BYTES..(b + 1) * Q4_0_BYTES];
        let xb = &x[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let mut isum = 0i32;
        for j in 0..16 {
            let q = wb[2 + j];
            isum += ((q & 0x0f) as i32 - 8) * (xb[2 + j] as i8 as i32);
            isum += ((q >> 4) as i32 - 8) * (xb[2 + j + 16] as i8 as i32);
        }
        sum += rd_f16(wb) * rd_f16(xb) * isum as f32;
    }
    sum
}

pub fn dot_q2_k_q8_k_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    assert!(w.len() >= nblocks * Q2_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q2_K_BYTES..(b + 1) * Q2_K_BYTES];
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let scales = &wb[0..16];
        let qs = &wb[16..80];
        let dw = rd_f16(&wb[80..82]);
        let dmin_w = rd_f16(&wb[82..84]);
        let dx = rd_f32(&xb[0..4]);
        let q8 = &xb[4..260];
        let bsums = &xb[260..292];

        let mut summs = 0i32;
        for j in 0..16 {
            summs += rd_i16(&bsums[2 * j..2 * j + 2]) as i32 * (scales[j] >> 4) as i32;
        }
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut q8_off = 0usize;
        for k in 0..2 {
            let q2 = &qs[k * 32..(k + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let d0 = (scales[is] & 0x0f) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 0..16 {
                    isuml += (q8[q8_off + l] as i8 as i32) * (((q2[l] >> shift) & 3) as i32);
                }
                isum += d0 * isuml;

                let d1 = (scales[is] & 0x0f) as i32;
                is += 1;
                let mut isuml = 0i32;
                for l in 16..32 {
                    isuml += (q8[q8_off + l] as i8 as i32) * (((q2[l] >> shift) & 3) as i32);
                }
                isum += d1 * isuml;
                q8_off += 32;
            }
        }
        sumf += (dx * dw) * isum as f32 - (dx * dmin_w) * summs as f32;
    }
    sumf
}

pub fn dot_q3_k_q8_k_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    assert!(w.len() >= nblocks * Q3_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
    let mut sumf = 0.0f32;
    let mut aux8 = [0i8; QK_K];
    for b in 0..nblocks {
        let wb = &w[b * Q3_K_BYTES..(b + 1) * Q3_K_BYTES];
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let hmask = &wb[0..32];
        let qs = &wb[32..96];
        let scales = unpack_q3_scales(&wb[96..108]);
        let dw = rd_f16(&wb[108..110]);
        let dx = rd_f32(&xb[0..4]);
        let q8 = &xb[4..260];

        let mut a_off = 0usize;
        let mut m = 1u8;
        for ci in 0..2 {
            let q3 = &qs[ci * 32..(ci + 1) * 32];
            for shift in [0u32, 2, 4, 6] {
                for l in 0..32 {
                    let mut v = ((q3[l] >> shift) & 3) as i8;
                    if hmask[l] & m == 0 {
                        v -= 4;
                    }
                    aux8[a_off + l] = v;
                }
                a_off += 32;
                m <<= 1;
            }
        }
        let mut isum = 0i32;
        for j in 0..16 {
            let sc = scales[j] as i32 - 32;
            let mut s16 = 0i32;
            for l in 0..16 {
                s16 += (q8[j * 16 + l] as i8 as i32) * (aux8[j * 16 + l] as i32);
            }
            isum += sc * s16;
        }
        sumf += (dw * dx) * isum as f32;
    }
    sumf
}

pub fn dot_q4_k_q8_k_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    assert!(w.len() >= nblocks * Q4_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let dw = rd_f16(&wb[0..2]);
        let dmin_w = rd_f16(&wb[2..4]);
        let (scales, mins) = unpack_k4_scales_mins(&wb[4..16]);
        let qs = &wb[16..144];
        let dx = rd_f32(&xb[0..4]);
        let q8 = &xb[4..260];
        let bsums = &xb[260..292];

        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += rd_i16(&bsums[2 * j..2 * j + 2]) as i32 * mins[j / 2] as i32;
        }
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut q8_off = 0usize;
        for ci in 0..4 {
            let q4 = &qs[ci * 32..(ci + 1) * 32];
            let sc_l = scales[is] as i32;
            is += 1;
            let mut s_l = 0i32;
            for l in 0..32 {
                s_l += (q8[q8_off + l] as i8 as i32) * ((q4[l] & 0x0f) as i32);
            }
            isum += sc_l * s_l;
            q8_off += 32;

            let sc_h = scales[is] as i32;
            is += 1;
            let mut s_h = 0i32;
            for l in 0..32 {
                s_h += (q8[q8_off + l] as i8 as i32) * ((q4[l] >> 4) as i32);
            }
            isum += sc_h * s_h;
            q8_off += 32;
        }
        sumf += (dw * dx) * isum as f32 - (dmin_w * dx) * sumi as f32;
    }
    sumf
}

pub fn dot_q5_k_q8_k_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    assert!(w.len() >= nblocks * Q5_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q5_K_BYTES..(b + 1) * Q5_K_BYTES];
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let dw = rd_f16(&wb[0..2]);
        let dmin_w = rd_f16(&wb[2..4]);
        let (scales, mins) = unpack_k4_scales_mins(&wb[4..16]);
        let qh = &wb[16..48];
        let qs = &wb[48..176];
        let dx = rd_f32(&xb[0..4]);
        let q8 = &xb[4..260];
        let bsums = &xb[260..292];

        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += rd_i16(&bsums[2 * j..2 * j + 2]) as i32 * mins[j / 2] as i32;
        }
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut q8_off = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for ci in 0..4 {
            let q4 = &qs[ci * 32..(ci + 1) * 32];
            let sc_l = scales[is] as i32;
            is += 1;
            let mut s_l = 0i32;
            for l in 0..32 {
                let q = ((q4[l] & 0x0f) as i32) + if qh[l] & u1 != 0 { 16 } else { 0 };
                s_l += (q8[q8_off + l] as i8 as i32) * q;
            }
            isum += sc_l * s_l;
            q8_off += 32;

            let sc_h = scales[is] as i32;
            is += 1;
            let mut s_h = 0i32;
            for l in 0..32 {
                let q = ((q4[l] >> 4) as i32) + if qh[l] & u2 != 0 { 16 } else { 0 };
                s_h += (q8[q8_off + l] as i8 as i32) * q;
            }
            isum += sc_h * s_h;
            q8_off += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += (dw * dx) * isum as f32 - (dmin_w * dx) * sumi as f32;
    }
    sumf
}

pub fn dot_q6_k_q8_k_scalar(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    assert!(w.len() >= nblocks * Q6_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nblocks {
        let wb = &w[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let ql = &wb[0..128];
        let qh = &wb[128..192];
        let sc = &wb[192..208];
        let dw = rd_f16(&wb[208..210]);
        let dx = rd_f32(&xb[0..4]);
        let q8 = &xb[4..260];

        let mut isum = 0i32;
        for ci in 0..2 {
            let q4 = &ql[ci * 64..(ci + 1) * 64];
            let qhp = &qh[ci * 32..(ci + 1) * 32];
            let q8p = &q8[ci * 128..(ci + 1) * 128];
            let scp = &sc[ci * 8..(ci + 1) * 8];
            for l in 0..32 {
                let is2 = l / 16;
                let q1 = ((q4[l] & 0x0f) | ((qhp[l] & 3) << 4)) as i32 - 32;
                let q2 = ((q4[l + 32] & 0x0f) | (((qhp[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((q4[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4v = ((q4[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) as i32 - 32;
                isum += (scp[is2] as i8 as i32) * (q8p[l] as i8 as i32) * q1;
                isum += (scp[is2 + 2] as i8 as i32) * (q8p[l + 32] as i8 as i32) * q2;
                isum += (scp[is2 + 4] as i8 as i32) * (q8p[l + 64] as i8 as i32) * q3;
                isum += (scp[is2 + 6] as i8 as i32) * (q8p[l + 96] as i8 as i32) * q4v;
            }
        }
        sumf += (dw * dx) * isum as f32;
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{
        rd_f16, rd_f32, Q2_K_BYTES, Q3_K_BYTES, Q4_0_BYTES, Q4_K_BYTES, Q5_K_BYTES, Q6_K_BYTES, Q8_0_BYTES,
        Q8_K_BYTES,
    };
    use std::arch::x86_64::*;

    /// Signed-i8 x signed-i8 dot of 32 lanes -> 8 x i32 partial sums.
    /// Uses the abs/sign trick so `maddubs` (u8 x i8) can be used.
    /// Safe from i16 saturation because |w| <= 128 and |x| <= 127.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_i8_32(w: __m256i, x: __m256i) -> __m256i {
        let ax = _mm256_sign_epi8(w, w);
        let sx = _mm256_sign_epi8(x, w);
        let p16 = _mm256_maddubs_epi16(ax, sx);
        _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// Product of the two blocks' f16 scales, converted with the hardware F16C instruction.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn scale2(wp: *const u8, xp: *const u8) -> __m256 {
        let hw = (wp as *const u16).read_unaligned() as u32;
        let hx = (xp as *const u16).read_unaligned() as u32;
        // both halves packed into the low 32 bits -> lanes 0 and 1 after conversion
        let v = _mm_cvtph_ps(_mm_cvtsi32_si128((hw | (hx << 16)) as i32));
        let d = _mm_mul_ss(v, _mm_shuffle_ps(v, v, 1));
        _mm256_set1_ps(_mm_cvtss_f32(d))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut b = 0;
        while b + 2 <= nblocks {
            let (w0, x0) = (w.as_ptr().add(b * Q8_0_BYTES), x.as_ptr().add(b * Q8_0_BYTES));
            let (w1, x1) = (w0.add(Q8_0_BYTES), x0.add(Q8_0_BYTES));
            let p0 = dot_i8_32(
                _mm256_loadu_si256(w0.add(2) as *const __m256i),
                _mm256_loadu_si256(x0.add(2) as *const __m256i),
            );
            let p1 = dot_i8_32(
                _mm256_loadu_si256(w1.add(2) as *const __m256i),
                _mm256_loadu_si256(x1.add(2) as *const __m256i),
            );
            a0 = _mm256_fmadd_ps(scale2(w0, x0), _mm256_cvtepi32_ps(p0), a0);
            a1 = _mm256_fmadd_ps(scale2(w1, x1), _mm256_cvtepi32_ps(p1), a1);
            b += 2;
        }
        if b < nblocks {
            let (w0, x0) = (w.as_ptr().add(b * Q8_0_BYTES), x.as_ptr().add(b * Q8_0_BYTES));
            let p0 = dot_i8_32(
                _mm256_loadu_si256(w0.add(2) as *const __m256i),
                _mm256_loadu_si256(x0.add(2) as *const __m256i),
            );
            a0 = _mm256_fmadd_ps(scale2(w0, x0), _mm256_cvtepi32_ps(p0), a0);
        }
        hsum(_mm256_add_ps(a0, a1))
    }

    /// Four consecutive weight rows (each `row_bytes` apart) against one activation.
    /// Interleaving four independent streams keeps more memory requests in flight and
    /// shares the activation loads between rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q8_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                let pf_off = (b + 2) * Q8_0_BYTES;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r * row_bytes + pf_off) as *const i8);
                }
            }
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q8_0_BYTES);
                let p = dot_i8_32(_mm256_loadu_si256(wp.add(2) as *const __m256i), xv);
                *a = _mm256_fmadd_ps(scale2(wp, xp), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn load_f16x4_scales(xps: [*const u8; 4]) -> [f32; 4] {
        let h0 = (xps[0] as *const u16).read_unaligned() as u64;
        let h1 = (xps[1] as *const u16).read_unaligned() as u64;
        let h2 = (xps[2] as *const u16).read_unaligned() as u64;
        let h3 = (xps[3] as *const u16).read_unaligned() as u64;
        let packed = (h0 | (h1 << 16) | (h2 << 32) | (h3 << 48)) as i64;
        let v = _mm_cvtph_ps(_mm_cvtsi64_si128(packed));
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), v);
        out
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot2x4_q8_0_q8_0(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q8_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        for b in 0..nblocks {
            let off = b * Q8_0_BYTES;
            let xps = [
                xs[0].as_ptr().add(off),
                xs[1].as_ptr().add(off),
                xs[2].as_ptr().add(off),
                xs[3].as_ptr().add(off),
            ];
            let dx = load_f16x4_scales(xps);
            let xv = [
                _mm256_loadu_si256(xps[0].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[1].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[2].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[3].add(2) as *const __m256i),
            ];
            let wp0 = w.as_ptr().add(off);
            let wp1 = wp0.add(row_bytes);
            let hw0 = (wp0 as *const u16).read_unaligned() as u32;
            let hw1 = (wp1 as *const u16).read_unaligned() as u32;
            let dw_v = _mm_cvtph_ps(_mm_cvtsi32_si128((hw0 | (hw1 << 16)) as i32));
            let dw0 = _mm_cvtss_f32(dw_v);
            let dw1 = _mm_cvtss_f32(_mm_shuffle_ps(dw_v, dw_v, 1));
            let wv0 = _mm256_loadu_si256(wp0.add(2) as *const __m256i);
            let wv1 = _mm256_loadu_si256(wp1.add(2) as *const __m256i);
            for t in 0..4 {
                let p0 = dot_i8_32(wv0, xv[t]);
                acc[0][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx[t]), _mm256_cvtepi32_ps(p0), acc[0][t]);
                let p1 = dot_i8_32(wv1, xv[t]);
                acc[1][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dx[t]), _mm256_cvtepi32_ps(p1), acc[1][t]);
            }
        }
        [
            [hsum(acc[0][0]), hsum(acc[0][1]), hsum(acc[0][2]), hsum(acc[0][3])],
            [hsum(acc[1][0]), hsum(acc[1][1]), hsum(acc[1][2]), hsum(acc[1][3])],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_q4(wp: *const u8) -> __m256i {
        let mask = _mm_set1_epi8(0x0f);
        let raw = _mm_loadu_si128(wp.add(2) as *const __m128i);
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
        _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut b = 0;
        while b + 2 <= nblocks {
            let (w0, x0) = (w.as_ptr().add(b * Q4_0_BYTES), x.as_ptr().add(b * Q8_0_BYTES));
            let (w1, x1) = (w0.add(Q4_0_BYTES), x0.add(Q8_0_BYTES));
            let p0 = dot_i8_32(load_q4(w0), _mm256_loadu_si256(x0.add(2) as *const __m256i));
            let p1 = dot_i8_32(load_q4(w1), _mm256_loadu_si256(x1.add(2) as *const __m256i));
            a0 = _mm256_fmadd_ps(scale2(w0, x0), _mm256_cvtepi32_ps(p0), a0);
            a1 = _mm256_fmadd_ps(scale2(w1, x1), _mm256_cvtepi32_ps(p1), a1);
            b += 2;
        }
        if b < nblocks {
            let (w0, x0) = (w.as_ptr().add(b * Q4_0_BYTES), x.as_ptr().add(b * Q8_0_BYTES));
            let p0 = dot_i8_32(load_q4(w0), _mm256_loadu_si256(x0.add(2) as *const __m256i));
            a0 = _mm256_fmadd_ps(scale2(w0, x0), _mm256_cvtepi32_ps(p0), a0);
        }
        hsum(_mm256_add_ps(a0, a1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q4_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                let pf_off = (b + 2) * Q4_0_BYTES;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r * row_bytes + pf_off) as *const i8);
                }
            }
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let p = dot_i8_32(load_q4(wp), xv);
                *a = _mm256_fmadd_ps(scale2(wp, xp), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot2x4_q4_0_q8_0(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q4_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        for b in 0..nblocks {
            let off_x = b * Q8_0_BYTES;
            let xps = [
                xs[0].as_ptr().add(off_x),
                xs[1].as_ptr().add(off_x),
                xs[2].as_ptr().add(off_x),
                xs[3].as_ptr().add(off_x),
            ];
            let dx = load_f16x4_scales(xps);
            let xv = [
                _mm256_loadu_si256(xps[0].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[1].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[2].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[3].add(2) as *const __m256i),
            ];
            let wp0 = w.as_ptr().add(b * Q4_0_BYTES);
            let wp1 = wp0.add(row_bytes);
            let hw0 = (wp0 as *const u16).read_unaligned() as u32;
            let hw1 = (wp1 as *const u16).read_unaligned() as u32;
            let dw_v = _mm_cvtph_ps(_mm_cvtsi32_si128((hw0 | (hw1 << 16)) as i32));
            let dw0 = _mm_cvtss_f32(dw_v);
            let dw1 = _mm_cvtss_f32(_mm_shuffle_ps(dw_v, dw_v, 1));
            let wv0 = load_q4(wp0);
            let wv1 = load_q4(wp1);
            for t in 0..4 {
                let p0 = dot_i8_32(wv0, xv[t]);
                acc[0][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx[t]), _mm256_cvtepi32_ps(p0), acc[0][t]);
                let p1 = dot_i8_32(wv1, xv[t]);
                acc[1][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dx[t]), _mm256_cvtepi32_ps(p1), acc[1][t]);
            }
        }
        [
            [hsum(acc[0][0]), hsum(acc[0][1]), hsum(acc[0][2]), hsum(acc[0][3])],
            [hsum(acc[1][0]), hsum(acc[1][1]), hsum(acc[1][2]), hsum(acc[1][3])],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_f32x4(v: __m128) -> f32 {
        let s = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scale_shuffle_q3k(i: usize) -> __m256i {
        #[rustfmt::skip]
        const K_SHUFFLE: [u8; 128] = [
             0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
             4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
             8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
            12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
        ];
        _mm256_loadu_si256((K_SHUFFLE.as_ptr() as *const __m256i).add(i))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scale_shuffle_k4(i: usize) -> __m256i {
        #[rustfmt::skip]
        const K_SHUFFLE: [u8; 256] = [
             0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
             2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
             4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
             6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
             8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
            10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
            12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
            14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
        ];
        _mm256_loadu_si256((K_SHUFFLE.as_ptr() as *const __m256i).add(i))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scale_shuffle_q6k(i: usize) -> __m128i {
        #[rustfmt::skip]
        const K_SHUFFLE: [u8; 128] = [
             0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
             2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
             4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
             6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
             8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
            10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
            12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
            14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
        ];
        _mm_loadu_si128((K_SHUFFLE.as_ptr() as *const __m128i).add(i))
    }

    /// Unpack the 12-byte `Q4_K`/`Q5_K` scales array into 8 scales (low 64 bits) and 8 mins (high 64 bits) as i16x16.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn unpack_k4_scales_mins_avx2(scales_raw: *const u8) -> __m256i {
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;
        let p = scales_raw as *const u32;
        let u0 = p.read_unaligned();
        let u1 = p.add(1).read_unaligned();
        let u2 = p.add(2).read_unaligned();
        let utmp3 = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
        let utmp2 = u1 & KMASK1;
        let utmp1 = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
        let utmp0 = u0 & KMASK1;
        _mm256_cvtepu8_epi16(_mm_set_epi32(utmp3 as i32, utmp2 as i32, utmp1 as i32, utmp0 as i32))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q2_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q2_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m3 = _mm256_set1_epi8(3);
        let m4 = _mm_set1_epi8(0x0f);
        let mut acc = _mm256_setzero_ps();

        for b in 0..nblocks {
            let wb = &w[b * Q2_K_BYTES..(b + 1) * Q2_K_BYTES];
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let dx = rd_f32(&xb[0..4]);
            let d = dx * rd_f16(&wb[80..82]);
            let dmin = -dx * rd_f16(&wb[82..84]);

            let mins_and_scales = _mm_loadu_si128(wb.as_ptr() as *const __m128i);
            let scales8 = _mm_and_si128(mins_and_scales, m4);
            let mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
            let mins = _mm256_cvtepi8_epi16(mins8);
            let bsums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
            let prod = _mm256_madd_epi16(mins, bsums);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc);

            let all_scales = _mm256_cvtepi8_epi16(scales8);
            let l_scales = _mm256_castsi256_si128(all_scales);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [_mm256_set_m128i(l_scales, l_scales), _mm256_set_m128i(h_scales, h_scales)];

            let mut q2 = wb.as_ptr().add(16);
            let mut q8 = xb.as_ptr().add(4);
            let mut sumi = _mm256_setzero_si256();

            for &sc_vec in &scales {
                let q2bits = _mm256_loadu_si256(q2 as *const __m256i);
                q2 = q2.add(32);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
                q8 = q8.add(128);

                let q2_0 = _mm256_and_si256(q2bits, m3);
                let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
                let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
                let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

                let p0 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(0)),
                    _mm256_maddubs_epi16(q2_0, q8_0),
                );
                let p1 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(1)),
                    _mm256_maddubs_epi16(q2_1, q8_1),
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(2)),
                    _mm256_maddubs_epi16(q2_2, q8_2),
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(3)),
                    _mm256_maddubs_epi16(q2_3, q8_3),
                );

                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q3_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q3_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0f0f_0f0f;
        let m3 = _mm256_set1_epi8(3);
        let mone = _mm256_set1_epi8(1);
        let m32 = _mm_set1_epi8(32);
        let mut acc = _mm256_setzero_ps();

        for b in 0..nblocks {
            let wb = &w[b * Q3_K_BYTES..(b + 1) * Q3_K_BYTES];
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let d = rd_f32(&xb[0..4]) * rd_f16(&wb[108..110]);

            let sc_p = wb.as_ptr().add(96) as *const u32;
            let a0 = sc_p.read_unaligned();
            let a1 = sc_p.add(1).read_unaligned();
            let a2 = sc_p.add(2).read_unaligned();
            let mut scales128 = _mm_set_epi32(
                (((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4)) as i32,
                (((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4)) as i32,
                ((a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4)) as i32,
                ((a0 & KMASK2) | ((a2 & KMASK1) << 4)) as i32,
            );
            scales128 = _mm_sub_epi8(scales128, m32);
            let all_scales = _mm256_cvtepi8_epi16(scales128);
            let l_scales = _mm256_castsi256_si128(all_scales);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [_mm256_set_m128i(l_scales, l_scales), _mm256_set_m128i(h_scales, h_scales)];

            let mut hbits = _mm256_loadu_si256(wb.as_ptr() as *const __m256i);
            let mut q3 = wb.as_ptr().add(32);
            let mut q8 = xb.as_ptr().add(4);
            let mut sumi = _mm256_setzero_si256();

            for &sc_vec in &scales {
                let q3bits = _mm256_loadu_si256(q3 as *const __m256i);
                q3 = q3.add(32);

                let q3l_0 = _mm256_and_si256(q3bits, m3);
                let q3h_0 = _mm256_slli_epi16(_mm256_andnot_si256(hbits, mone), 2);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
                let q3h_1 = _mm256_slli_epi16(_mm256_andnot_si256(hbits, mone), 2);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
                let q3h_2 = _mm256_slli_epi16(_mm256_andnot_si256(hbits, mone), 2);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
                let q3h_3 = _mm256_slli_epi16(_mm256_andnot_si256(hbits, mone), 2);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
                q8 = q8.add(128);

                let p16_0 =
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_0, q8_0), _mm256_maddubs_epi16(q3h_0, q8_0));
                let p16_1 =
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_1, q8_1), _mm256_maddubs_epi16(q3h_1, q8_1));
                let p16_2 =
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_2, q8_2), _mm256_maddubs_epi16(q3h_2, q8_2));
                let p16_3 =
                    _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_3, q8_3), _mm256_maddubs_epi16(q3h_3, q8_3));

                let p32_0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(0)), p16_0);
                let p32_1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(1)), p16_1);
                let p32_2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(2)), p16_2);
                let p32_3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_vec, scale_shuffle_q3k(3)), p16_3);

                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_add_epi32(_mm256_add_epi32(p32_0, p32_1), _mm256_add_epi32(p32_2, p32_3)),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q4_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m4 = _mm256_set1_epi8(0x0f);
        let mut acc = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();

        for b in 0..nblocks {
            let wb = &w[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let dx = rd_f32(&xb[0..4]);
            let d = dx * rd_f16(&wb[0..2]);
            let dmin = -dx * rd_f16(&wb[2..4]);

            let mins_and_scales = unpack_k4_scales_mins_avx2(wb.as_ptr().add(4));
            let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

            let sc128 = _mm256_castsi256_si128(mins_and_scales);
            let scales = _mm256_set_m128i(sc128, sc128);

            let mut q4 = wb.as_ptr().add(16);
            let mut q8 = xb.as_ptr().add(4);
            let mut sumi = _mm256_setzero_si256();

            for j in 0..4 {
                let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));

                let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
                q4 = q4.add(32);
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

                let q8l = _mm256_loadu_si256(q8 as *const __m256i);
                let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                q8 = q8.add(64);

                let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc) + hsum_f32x4(acc_m)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q5_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m4 = _mm256_set1_epi8(0x0f);
        let mone = _mm256_set1_epi8(1);
        let mut acc = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();

        for b in 0..nblocks {
            let wb = &w[b * Q5_K_BYTES..(b + 1) * Q5_K_BYTES];
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let dx = rd_f32(&xb[0..4]);
            let d = dx * rd_f16(&wb[0..2]);
            let dmin = -dx * rd_f16(&wb[2..4]);

            let mins_and_scales = unpack_k4_scales_mins_avx2(wb.as_ptr().add(4));
            let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

            let sc128 = _mm256_castsi256_si128(mins_and_scales);
            let scales = _mm256_set_m128i(sc128, sc128);

            let mut hbits = _mm256_loadu_si256(wb.as_ptr().add(16) as *const __m256i);
            let mut q5 = wb.as_ptr().add(48);
            let mut q8 = xb.as_ptr().add(4);
            let mut sumi = _mm256_setzero_si256();

            for j in 0..4 {
                let scale_0 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
                let scale_1 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));

                let q5bits = _mm256_loadu_si256(q5 as *const __m256i);
                q5 = q5.add(32);

                let q5h_0 = _mm256_slli_epi16(_mm256_and_si256(hbits, mone), 4);
                let q5_0 = _mm256_add_epi8(_mm256_and_si256(q5bits, m4), q5h_0);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q5h_1 = _mm256_slli_epi16(_mm256_and_si256(hbits, mone), 4);
                let q5_1 = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), q5h_1);
                hbits = _mm256_srli_epi16(hbits, 1);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                q8 = q8.add(64);

                let p16_0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8_0));
                let p16_1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8_1));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc) + hsum_f32x4(acc_m)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q6_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m48 = _mm256_set1_epi8(48);
        let m64 = _mm256_set1_epi8(-64); // 0xC0
        let m15 = _mm256_set1_epi8(15);
        let mut acc = _mm256_setzero_ps();

        for b in 0..nblocks {
            let wb = &w[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let d = rd_f32(&xb[0..4]) * rd_f16(&wb[208..210]);

            let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
            let scales = _mm_loadu_si128(wb.as_ptr().add(192) as *const __m128i);
            let scales_16 = _mm256_cvtepi8_epi16(scales);
            let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

            let mut ql = wb.as_ptr();
            let mut qh = wb.as_ptr().add(128);
            let mut q8 = xb.as_ptr().add(4);
            let mut sumi = _mm256_setzero_si256();
            let mut is = 0usize;

            for _ in 0..2 {
                let q4bits1 = _mm256_loadu_si256(ql as *const __m256i);
                let q4bits2 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                ql = ql.add(64);
                let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
                qh = qh.add(32);

                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2);
                let q4h_2 = _mm256_and_si256(q4bits_h, m48);
                let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, m64), 2);

                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
                q8 = q8.add(128);

                let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                let sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is)));
                let sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 1)));
                let sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 2)));
                let sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 3)));
                is += 4;

                let p32_0 = _mm256_madd_epi16(sc_0, p16_0);
                let p32_1 = _mm256_madd_epi16(sc_1, p16_1);
                let p32_2 = _mm256_madd_epi16(sc_2, p16_2);
                let p32_3 = _mm256_madd_epi16(sc_3, p16_3);

                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_add_epi32(_mm256_add_epi32(p32_0, p32_1), _mm256_add_epi32(p32_2, p32_3)),
                );
            }
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q4_k_q8_k(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m4 = _mm256_set1_epi8(0x0f);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut acc_m = [_mm_setzero_ps(); 4];

        for b in 0..nblocks {
            if b + 1 < nblocks {
                let pf_off = (b + 1) * Q4_K_BYTES;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r * row_bytes + pf_off) as *const i8);
                }
            }
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let dx = rd_f32(&xb[0..4]);
            let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));

            let mut d = [0.0f32; 4];
            let mut scales_arr = [_mm256_setzero_si256(); 4];
            let mut sumi = [_mm256_setzero_si256(); 4];
            let mut q4_ptrs = [std::ptr::null::<u8>(); 4];
            for r in 0..4 {
                let wb = &w[r * row_bytes + b * Q4_K_BYTES..];
                d[r] = dx * rd_f16(&wb[0..2]);
                let dmin = -dx * rd_f16(&wb[2..4]);
                let mins_and_scales = unpack_k4_scales_mins_avx2(wb.as_ptr().add(4));
                let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
                acc_m[r] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[r]);
                let sc128 = _mm256_castsi256_si128(mins_and_scales);
                scales_arr[r] = _mm256_set_m128i(sc128, sc128);
                q4_ptrs[r] = wb.as_ptr().add(16);
            }

            let mut q8 = xb.as_ptr().add(4);
            for j in 0..4 {
                let shl = scale_shuffle_k4(2 * j);
                let shh = scale_shuffle_k4(2 * j + 1);
                let q8l = _mm256_loadu_si256(q8 as *const __m256i);
                let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                q8 = q8.add(64);
                for r in 0..4 {
                    let scale_l = _mm256_shuffle_epi8(scales_arr[r], shl);
                    let scale_h = _mm256_shuffle_epi8(scales_arr[r], shh);
                    let q4bits = _mm256_loadu_si256(q4_ptrs[r] as *const __m256i);
                    q4_ptrs[r] = q4_ptrs[r].add(32);
                    let q4l = _mm256_and_si256(q4bits, m4);
                    let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                    let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                    let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                    sumi[r] = _mm256_add_epi32(sumi[r], _mm256_add_epi32(p16l, p16h));
                }
            }
            for r in 0..4 {
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d[r]), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
            }
        }
        [
            hsum(acc[0]) + hsum_f32x4(acc_m[0]),
            hsum(acc[1]) + hsum_f32x4(acc_m[1]),
            hsum(acc[2]) + hsum_f32x4(acc_m[2]),
            hsum(acc[3]) + hsum_f32x4(acc_m[3]),
        ]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot1x4_q4_k_q8_k(w: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= nblocks * Q4_K_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_K_BYTES);
        }
        let m4 = _mm256_set1_epi8(0x0f);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut acc_m = [_mm_setzero_ps(); 4];

        for b in 0..nblocks {
            let wb = &w[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
            let dw = rd_f16(&wb[0..2]);
            let dwmin = rd_f16(&wb[2..4]);
            let mins_and_scales = unpack_k4_scales_mins_avx2(wb.as_ptr().add(4));
            let mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
            let sc128 = _mm256_castsi256_si128(mins_and_scales);
            let scales = _mm256_set_m128i(sc128, sc128);

            let mut dx = [0.0f32; 4];
            let mut q8_ptrs = [std::ptr::null::<u8>(); 4];
            for t in 0..4 {
                let xb = &xs[t][b * Q8_K_BYTES..];
                dx[t] = rd_f32(&xb[0..4]);
                let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
                let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
                let prod = _mm_madd_epi16(mins128, q8s);
                acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(-dx[t] * dwmin), _mm_cvtepi32_ps(prod), acc_m[t]);
                q8_ptrs[t] = xb.as_ptr().add(4);
            }

            let mut q4 = wb.as_ptr().add(16);
            let mut sumi = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
                let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
                q4 = q4.add(32);
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                let q8_off = j * 64;
                for t in 0..4 {
                    let qp = q8_ptrs[t].add(q8_off);
                    let q8l = _mm256_loadu_si256(qp as *const __m256i);
                    let q8h = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                    let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                    let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16l, p16h));
                }
            }
            for t in 0..4 {
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx[t] * dw), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            }
        }
        [
            hsum(acc[0]) + hsum_f32x4(acc_m[0]),
            hsum(acc[1]) + hsum_f32x4(acc_m[1]),
            hsum(acc[2]) + hsum_f32x4(acc_m[2]),
            hsum(acc[3]) + hsum_f32x4(acc_m[3]),
        ]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_q6_k_q8_k(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q6_K_BYTES && x.len() >= nblocks * Q8_K_BYTES);
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m48 = _mm256_set1_epi8(48);
        let m64 = _mm256_set1_epi8(-64);
        let m15 = _mm256_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); 4];

        for b in 0..nblocks {
            if b + 1 < nblocks {
                let pf_off = (b + 1) * Q6_K_BYTES;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r * row_bytes + pf_off) as *const i8);
                }
            }
            let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
            let dx = rd_f32(&xb[0..4]);
            let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);

            let mut d = [0.0f32; 4];
            let mut scales_arr = [_mm_setzero_si128(); 4];
            let mut sumi = [_mm256_setzero_si256(); 4];
            let mut ql_ptrs = [std::ptr::null::<u8>(); 4];
            let mut qh_ptrs = [std::ptr::null::<u8>(); 4];
            for r in 0..4 {
                let wb = &w[r * row_bytes + b * Q6_K_BYTES..];
                d[r] = dx * rd_f16(&wb[208..210]);
                let scales = _mm_loadu_si128(wb.as_ptr().add(192) as *const __m128i);
                scales_arr[r] = scales;
                let scales_16 = _mm256_cvtepi8_epi16(scales);
                sumi[r] = _mm256_sub_epi32(
                    _mm256_setzero_si256(),
                    _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5),
                );
                ql_ptrs[r] = wb.as_ptr();
                qh_ptrs[r] = wb.as_ptr().add(128);
            }

            let mut q8 = xb.as_ptr().add(4);
            let mut is = 0usize;
            for _ in 0..2 {
                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_1 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(64) as *const __m256i);
                let q8_3 = _mm256_loadu_si256(q8.add(96) as *const __m256i);
                q8 = q8.add(128);

                for r in 0..4 {
                    let q4bits1 = _mm256_loadu_si256(ql_ptrs[r] as *const __m256i);
                    let q4bits2 = _mm256_loadu_si256(ql_ptrs[r].add(32) as *const __m256i);
                    ql_ptrs[r] = ql_ptrs[r].add(64);
                    let q4bits_h = _mm256_loadu_si256(qh_ptrs[r] as *const __m256i);
                    qh_ptrs[r] = qh_ptrs[r].add(32);

                    let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                    let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2);
                    let q4h_2 = _mm256_and_si256(q4bits_h, m48);
                    let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, m64), 2);

                    let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                    let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                    let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                    let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

                    let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                    let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                    let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                    let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                    let sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_arr[r], scale_shuffle_q6k(is)));
                    let sc_1 =
                        _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_arr[r], scale_shuffle_q6k(is + 1)));
                    let sc_2 =
                        _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_arr[r], scale_shuffle_q6k(is + 2)));
                    let sc_3 =
                        _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_arr[r], scale_shuffle_q6k(is + 3)));

                    let p32_0 = _mm256_madd_epi16(sc_0, p16_0);
                    let p32_1 = _mm256_madd_epi16(sc_1, p16_1);
                    let p32_2 = _mm256_madd_epi16(sc_2, p16_2);
                    let p32_3 = _mm256_madd_epi16(sc_3, p16_3);

                    sumi[r] = _mm256_add_epi32(
                        sumi[r],
                        _mm256_add_epi32(_mm256_add_epi32(p32_0, p32_1), _mm256_add_epi32(p32_2, p32_3)),
                    );
                }
                is += 4;
            }
            for r in 0..4 {
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d[r]), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot1x4_q6_k_q8_k(w: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= nblocks * Q6_K_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_K_BYTES);
        }
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m48 = _mm256_set1_epi8(48);
        let m64 = _mm256_set1_epi8(-64);
        let m15 = _mm256_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); 4];

        for b in 0..nblocks {
            let wb = &w[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
            let dw = rd_f16(&wb[208..210]);
            let scales = _mm_loadu_si128(wb.as_ptr().add(192) as *const __m128i);
            let scales_16 = _mm256_cvtepi8_epi16(scales);

            let mut d = [0.0f32; 4];
            let mut sumi = [_mm256_setzero_si256(); 4];
            let mut q8_ptrs = [std::ptr::null::<u8>(); 4];
            for t in 0..4 {
                let xb = &xs[t][b * Q8_K_BYTES..];
                d[t] = rd_f32(&xb[0..4]) * dw;
                let q8sums = _mm256_loadu_si256(xb.as_ptr().add(260) as *const __m256i);
                sumi[t] = _mm256_sub_epi32(
                    _mm256_setzero_si256(),
                    _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5),
                );
                q8_ptrs[t] = xb.as_ptr().add(4);
            }

            let mut ql = wb.as_ptr();
            let mut qh = wb.as_ptr().add(128);
            let mut is = 0usize;
            for half in 0..2 {
                let q4bits1 = _mm256_loadu_si256(ql as *const __m256i);
                let q4bits2 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                ql = ql.add(64);
                let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
                qh = qh.add(32);

                let q4_0 = _mm256_or_si256(
                    _mm256_and_si256(q4bits1, m15),
                    _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4),
                );
                let q4_1 = _mm256_or_si256(
                    _mm256_and_si256(q4bits2, m15),
                    _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m12), 2),
                );
                let sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is)));
                let sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 1)));
                let base_off = half * 128;
                for t in 0..4 {
                    let qp = q8_ptrs[t].add(base_off);
                    let p0 = _mm256_madd_epi16(
                        sc_0,
                        _mm256_maddubs_epi16(q4_0, _mm256_loadu_si256(qp as *const __m256i)),
                    );
                    let p1 = _mm256_madd_epi16(
                        sc_1,
                        _mm256_maddubs_epi16(q4_1, _mm256_loadu_si256(qp.add(32) as *const __m256i)),
                    );
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p0, p1));
                }

                let q4_2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15),
                    _mm256_and_si256(q4bits_h, m48),
                );
                let q4_3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15),
                    _mm256_srli_epi16(_mm256_and_si256(q4bits_h, m64), 2),
                );
                let sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 2)));
                let sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle_q6k(is + 3)));
                for t in 0..4 {
                    let qp = q8_ptrs[t].add(base_off);
                    let p2 = _mm256_madd_epi16(
                        sc_2,
                        _mm256_maddubs_epi16(q4_2, _mm256_loadu_si256(qp.add(64) as *const __m256i)),
                    );
                    let p3 = _mm256_madd_epi16(
                        sc_3,
                        _mm256_maddubs_epi16(q4_3, _mm256_loadu_si256(qp.add(96) as *const __m256i)),
                    );
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p2, p3));
                }
                is += 4;
            }
            for t in 0..4 {
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d[t]), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        assert!(w.len() >= n * 4);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 16 <= n {
            let w0 = _mm256_loadu_ps(wp.add(i * 4) as *const f32);
            let x0 = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            let w1 = _mm256_loadu_ps(wp.add((i + 8) * 4) as *const f32);
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            a1 = _mm256_fmadd_ps(w1, x1, a1);
            i += 16;
        }
        if i + 8 <= n {
            let w0 = _mm256_loadu_ps(wp.add(i * 4) as *const f32);
            let x0 = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            i += 8;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        while i < n {
            let c = &w[i * 4..i * 4 + 4];
            s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_f32_bytes(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
        let n = x.len();
        if n == 0 {
            return [0.0; 4];
        }
        assert!(w.len() >= 3 * row_bytes + n * 4);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            for (r, a) in acc.iter_mut().enumerate() {
                let wv = _mm256_loadu_ps(wp.add(r * row_bytes + i * 4) as *const f32);
                *a = _mm256_fmadd_ps(wv, xv, *a);
            }
            i += 8;
        }
        let mut out = [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])];
        while i < n {
            let xv = x[i];
            for (r, o) in out.iter_mut().enumerate() {
                let off = r * row_bytes + i * 4;
                *o += f32::from_le_bytes([w[off], w[off + 1], w[off + 2], w[off + 3]]) * xv;
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_f32(w: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        assert!(w.len() >= n * 2);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 16 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i * 2) as *const __m128i));
            let x0 = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            a1 = _mm256_fmadd_ps(w1, x1, a1);
            i += 16;
        }
        if i + 8 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i * 2) as *const __m128i));
            let x0 = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            i += 8;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        while i < n {
            let c = &w[i * 2..i * 2 + 2];
            s += super::f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * x[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot4_f16_f32(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
        let n = x.len();
        if n == 0 {
            return [0.0; 4];
        }
        assert!(w.len() >= 3 * row_bytes + n * 2);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            for (r, a) in acc.iter_mut().enumerate() {
                let wv = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(r * row_bytes + i * 2) as *const __m128i));
                *a = _mm256_fmadd_ps(wv, xv, *a);
            }
            i += 8;
        }
        let mut out = [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])];
        while i < n {
            let xv = x[i];
            for (r, o) in out.iter_mut().enumerate() {
                let off = r * row_bytes + i * 2;
                *o += super::f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]])) * xv;
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16(out: &mut [f32], v_f16: &[u8], weight: f32) {
        let n = out.len();
        assert!(v_f16.len() >= n * 2);
        let wv = _mm256_set1_ps(weight);
        let mut i = 0;
        let op = out.as_mut_ptr();
        let vp = v_f16.as_ptr();
        while i + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i * 2) as *const __m128i));
            let o0 = _mm256_loadu_ps(op.add(i));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wv, v0, o0));
            i += 8;
        }
        while i < n {
            let c = &v_f16[i * 2..i * 2 + 2];
            out[i] += weight * super::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_packed4_q8_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 136; // 8B scales + 4 * 32B i8
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                _mm_prefetch::<_MM_HINT_T0>(w_tile.as_ptr().add((b + 2) * TILE) as *const i8);
            }
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let wp = w_tile.as_ptr().add(b * TILE);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), _mm_mul_ps(dw_v, _mm_set1_ps(dx)));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let p = dot_i8_32(_mm256_loadu_si256(qs.add(r * 32) as *const __m256i), xv);
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dw[r]), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_packed4x4_q8_0_q8_0(w_tile: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 4] {
        const TILE: usize = 136;
        assert!(w_tile.len() >= nblocks * TILE);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[_mm256_setzero_ps(); 4]; 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                _mm_prefetch::<_MM_HINT_T0>(w_tile.as_ptr().add((b + 2) * TILE) as *const i8);
            }
            let off_x = b * Q8_0_BYTES;
            let xps = [
                xs[0].as_ptr().add(off_x),
                xs[1].as_ptr().add(off_x),
                xs[2].as_ptr().add(off_x),
                xs[3].as_ptr().add(off_x),
            ];
            let dx = load_f16x4_scales(xps);
            let xv = [
                _mm256_loadu_si256(xps[0].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[1].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[2].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[3].add(2) as *const __m256i),
            ];
            let wp = w_tile.as_ptr().add(b * TILE);
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), dw_v);
            let qs = wp.add(8);
            for r in 0..4 {
                let wv = _mm256_loadu_si256(qs.add(r * 32) as *const __m256i);
                for t in 0..4 {
                    let p = dot_i8_32(wv, xv[t]);
                    acc[r][t] =
                        _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * dx[t]), _mm256_cvtepi32_ps(p), acc[r][t]);
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for t in 0..4 {
                out[r][t] = hsum(acc[r][t]);
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_packed4_q4_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 72; // 8B scales + 4 * 16B nibbles
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let eight = _mm256_set1_epi8(8);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                _mm_prefetch::<_MM_HINT_T0>(w_tile.as_ptr().add((b + 2) * TILE) as *const i8);
            }
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let wp = w_tile.as_ptr().add(b * TILE);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), _mm_mul_ps(dw_v, _mm_set1_ps(dx)));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let raw = _mm_loadu_si128(qs.add(r * 16) as *const __m128i);
                let lo = _mm_and_si128(raw, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                let wv = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
                let p = dot_i8_32(wv, xv);
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dw[r]), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_packed4x4_q4_0_q8_0(w_tile: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 4] {
        const TILE: usize = 72;
        assert!(w_tile.len() >= nblocks * TILE);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mask = _mm_set1_epi8(0x0f);
        let eight = _mm256_set1_epi8(8);
        let mut acc = [[_mm256_setzero_ps(); 4]; 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                _mm_prefetch::<_MM_HINT_T0>(w_tile.as_ptr().add((b + 2) * TILE) as *const i8);
            }
            let off_x = b * Q8_0_BYTES;
            let xps = [
                xs[0].as_ptr().add(off_x),
                xs[1].as_ptr().add(off_x),
                xs[2].as_ptr().add(off_x),
                xs[3].as_ptr().add(off_x),
            ];
            let dx = load_f16x4_scales(xps);
            let xv = [
                _mm256_loadu_si256(xps[0].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[1].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[2].add(2) as *const __m256i),
                _mm256_loadu_si256(xps[3].add(2) as *const __m256i),
            ];
            let wp = w_tile.as_ptr().add(b * TILE);
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), dw_v);
            let qs = wp.add(8);
            for r in 0..4 {
                let raw = _mm_loadu_si128(qs.add(r * 16) as *const __m128i);
                let lo = _mm_and_si128(raw, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                let wv = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
                for t in 0..4 {
                    let p = dot_i8_32(wv, xv[t]);
                    acc[r][t] =
                        _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * dx[t]), _mm256_cvtepi32_ps(p), acc[r][t]);
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for t in 0..4 {
                out[r][t] = hsum(acc[r][t]);
            }
        }
        out
    }
}

#[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
#[allow(clippy::incompatible_msrv)]
mod avxvnni {
    use super::{Q4_0_BYTES, Q8_0_BYTES};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm_add_ps(_mm256_castps256_ps128(v), hi);
        let shuf = _mm_movehdup_ps(lo);
        let sums = _mm_add_ps(lo, shuf);
        _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)))
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn scale2(wp: *const u8, xp: *const u8) -> __m256 {
        let hw = (wp as *const u16).read_unaligned() as u32;
        let hx = (xp as *const u16).read_unaligned() as u32;
        let v = _mm_cvtph_ps(_mm_cvtsi32_si128((hw | (hx << 16)) as i32));
        let d = _mm_mul_ss(v, _mm_shuffle_ps(v, v, 1));
        _mm256_set1_ps(_mm_cvtss_f32(d))
    }

    /// 8-lane `i32` partial sums matching `vpdpbusd`'s 4-element groups.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lane_sums_i8(x: __m256i) -> __m256i {
        let s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), x);
        _mm256_madd_epi16(s16, _mm256_set1_epi16(1))
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot_q4_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nblocks {
            let wp = w.as_ptr().add(b * Q4_0_BYTES);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let raw = _mm_loadu_si128(wp.add(2) as *const __m128i);
            let wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x_bias = _mm256_slli_epi32::<3>(lane_sums_i8(xv));
            let p = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv), x_bias);
            acc = _mm256_fmadd_ps(scale2(wp, xp), _mm256_cvtepi32_ps(p), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot4_q4_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                let pf_off = (b + 2) * Q4_0_BYTES;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r * row_bytes + pf_off) as *const i8);
                }
            }
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x_bias = _mm256_slli_epi32::<3>(lane_sums_i8(xv));
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let raw = _mm_loadu_si128(wp.add(2) as *const __m128i);
                let wu =
                    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
                let p = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv), x_bias);
                *a = _mm256_fmadd_ps(scale2(wp, xp), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot_packed4_q4_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 72;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..nblocks {
            if b + 2 < nblocks {
                _mm_prefetch::<_MM_HINT_T0>(w_tile.as_ptr().add((b + 2) * TILE) as *const i8);
            }
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), _mm_mul_ps(dw_v, _mm_set1_ps(dx)));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x_bias = _mm256_slli_epi32::<3>(lane_sums_i8(xv));
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let raw = _mm_loadu_si128(qs.add(r * 16) as *const __m128i);
                let wu =
                    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
                let p = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, xv), x_bias);
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dw[r]), _mm256_cvtepi32_ps(p), *a);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }
}

#[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
#[allow(clippy::incompatible_msrv)]
mod avx512 {
    use super::{Q4_0_BYTES, Q8_0_BYTES};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_i32_256(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(v), hi);
        let sum64 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, sum128));
        let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32::<0x01>(sum64));
        _mm_cvtsi128_si32(sum32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_i8_32(x: __m256i) -> i32 {
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let s16 = _mm256_maddubs_epi16(ones8, x);
        hsum_i32_256(_mm256_madd_epi16(s16, ones16))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn dpbusd_two_rows(w_lo: __m256i, w_hi: __m256i, x512: __m512i) -> (i32, i32) {
        let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w_lo), w_hi);
        let p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, x512);
        let lo = hsum_i32_256(_mm512_castsi512_si256(p));
        let hi = hsum_i32_256(_mm512_extracti64x4_epi64::<1>(p));
        (lo, hi)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma,f16c")]
    pub unsafe fn dot4_q8_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let bias = _mm256_set1_epi8(-128i8);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xv), xv);
            let x_bias = 128 * sum_i8_32(xv);
            for pair in 0..2 {
                let r0 = pair * 2;
                let r1 = r0 + 1;
                let wp0 = w.as_ptr().add(r0 * row_bytes + b * Q8_0_BYTES);
                let wp1 = w.as_ptr().add(r1 * row_bytes + b * Q8_0_BYTES);
                let w0 = _mm256_xor_si256(_mm256_loadu_si256(wp0.add(2) as *const __m256i), bias);
                let w1 = _mm256_xor_si256(_mm256_loadu_si256(wp1.add(2) as *const __m256i), bias);
                let (p0, p1) = dpbusd_two_rows(w0, w1, x512);
                acc[r0] +=
                    super::f16_to_f32((wp0 as *const u16).read_unaligned()) * dx * (p0 - x_bias) as f32;
                acc[r1] +=
                    super::f16_to_f32((wp1 as *const u16).read_unaligned()) * dx * (p1 - x_bias) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma,f16c")]
    pub unsafe fn dot4_q4_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xv), xv);
            let x_bias = 8 * sum_i8_32(xv);
            for pair in 0..2 {
                let r0 = pair * 2;
                let r1 = r0 + 1;
                let wp0 = w.as_ptr().add(r0 * row_bytes + b * Q4_0_BYTES);
                let wp1 = w.as_ptr().add(r1 * row_bytes + b * Q4_0_BYTES);
                let raw0 = _mm_loadu_si128(wp0.add(2) as *const __m128i);
                let raw1 = _mm_loadu_si128(wp1.add(2) as *const __m128i);
                let w0 =
                    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask), _mm_and_si128(raw0, mask));
                let w1 =
                    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask), _mm_and_si128(raw1, mask));
                let (p0, p1) = dpbusd_two_rows(w0, w1, x512);
                acc[r0] +=
                    super::f16_to_f32((wp0 as *const u16).read_unaligned()) * dx * (p0 - x_bias) as f32;
                acc[r1] +=
                    super::f16_to_f32((wp1 as *const u16).read_unaligned()) * dx * (p1 - x_bias) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma,f16c")]
    pub unsafe fn dot_packed4_q8_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 136;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let bias = _mm256_set1_epi8(-128i8);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), _mm_mul_ps(dw_v, _mm_set1_ps(dx)));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xv), xv);
            let x_bias = 128 * sum_i8_32(xv);
            let qs = wp.add(8);
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(qs as *const __m256i), bias);
            let w1 = _mm256_xor_si256(_mm256_loadu_si256(qs.add(32) as *const __m256i), bias);
            let w2 = _mm256_xor_si256(_mm256_loadu_si256(qs.add(64) as *const __m256i), bias);
            let w3 = _mm256_xor_si256(_mm256_loadu_si256(qs.add(96) as *const __m256i), bias);
            let (p0, p1) = dpbusd_two_rows(w0, w1, x512);
            let (p2, p3) = dpbusd_two_rows(w2, w3, x512);
            acc[0] += dw[0] * (p0 - x_bias) as f32;
            acc[1] += dw[1] * (p1 - x_bias) as f32;
            acc[2] += dw[2] * (p2 - x_bias) as f32;
            acc[3] += dw[3] * (p3 - x_bias) as f32;
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,fma,f16c")]
    pub unsafe fn dot_packed4_q4_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 72;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = super::f16_to_f32((xp as *const u16).read_unaligned());
            let dw_v = _mm_cvtph_ps(_mm_loadl_epi64(wp as *const __m128i));
            let mut dw = [0.0f32; 4];
            _mm_storeu_ps(dw.as_mut_ptr(), _mm_mul_ps(dw_v, _mm_set1_ps(dx)));
            let xv = _mm256_loadu_si256(xp.add(2) as *const __m256i);
            let x512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xv), xv);
            let x_bias = 8 * sum_i8_32(xv);
            let qs = wp.add(8);
            let mut w_rows = [_mm256_setzero_si256(); 4];
            for (r, wr) in w_rows.iter_mut().enumerate() {
                let raw = _mm_loadu_si128(qs.add(r * 16) as *const __m128i);
                *wr = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
            }
            let (p0, p1) = dpbusd_two_rows(w_rows[0], w_rows[1], x512);
            let (p2, p3) = dpbusd_two_rows(w_rows[2], w_rows[3], x512);
            acc[0] += dw[0] * (p0 - x_bias) as f32;
            acc[1] += dw[1] * (p1 - x_bias) as f32;
            acc[2] += dw[2] * (p2 - x_bias) as f32;
            acc[3] += dw[3] * (p3 - x_bias) as f32;
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{rd_f16, Q4_0_BYTES, Q8_0_BYTES};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn dot_s8x32_base(w0: int8x16_t, w1: int8x16_t, x0: int8x16_t, x1: int8x16_t) -> i32 {
        let p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        let p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
        let p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
        let p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
        let s01 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
        let s23 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
        vaddvq_s32(vaddq_s32(s01, s23))
    }

    #[target_feature(enable = "neon")]
    unsafe fn unpack_q4_block(wp: *const u8) -> (int8x16_t, int8x16_t) {
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);
        let raw = vld1q_u8(wp.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
        (lo, hi)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q8_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut sumf = 0.0f32;
        for b in 0..nblocks {
            let wp = w.as_ptr().add(b * Q8_0_BYTES);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * rd_f16(std::slice::from_raw_parts(xp, 2));
            let w0 = vld1q_s8(wp.add(2) as *const i8);
            let w1 = vld1q_s8(wp.add(18) as *const i8);
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            sumf += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
        }
        sumf
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot4_q8_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q8_0_BYTES);
                let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * dx;
                let w0 = vld1q_s8(wp.add(2) as *const i8);
                let w1 = vld1q_s8(wp.add(18) as *const i8);
                *a += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot2x4_q8_0_q8_0(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q8_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            let off = b * Q8_0_BYTES;
            for r in 0..2 {
                let wp = w.as_ptr().add(r * row_bytes + off);
                let dw = rd_f16(std::slice::from_raw_parts(wp, 2));
                let w0 = vld1q_s8(wp.add(2) as *const i8);
                let w1 = vld1q_s8(wp.add(18) as *const i8);
                for t in 0..4 {
                    let xp = xs[t].as_ptr().add(off);
                    let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
                    let x0 = vld1q_s8(xp.add(2) as *const i8);
                    let x1 = vld1q_s8(xp.add(18) as *const i8);
                    acc[r][t] += dw * dx * dot_s8x32_base(w0, w1, x0, x1) as f32;
                }
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q4_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut sumf = 0.0f32;
        for b in 0..nblocks {
            let wp = w.as_ptr().add(b * Q4_0_BYTES);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * rd_f16(std::slice::from_raw_parts(xp, 2));
            let (w0, w1) = unpack_q4_block(wp);
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            sumf += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
        }
        sumf
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot4_q4_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * dx;
                let (w0, w1) = unpack_q4_block(wp);
                *a += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot2x4_q4_0_q8_0(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q4_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            for r in 0..2 {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let dw = rd_f16(std::slice::from_raw_parts(wp, 2));
                let (w0, w1) = unpack_q4_block(wp);
                for t in 0..4 {
                    let xp = xs[t].as_ptr().add(b * Q8_0_BYTES);
                    let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
                    let x0 = vld1q_s8(xp.add(2) as *const i8);
                    let x1 = vld1q_s8(xp.add(18) as *const i8);
                    acc[r][t] += dw * dx * dot_s8x32_base(w0, w1, x0, x1) as f32;
                }
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_packed4_q8_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 136;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let d = rd_f16(std::slice::from_raw_parts(wp.add(r * 2), 2)) * dx;
                let w0 = vld1q_s8(qs.add(r * 32) as *const i8);
                let w1 = vld1q_s8(qs.add(r * 32 + 16) as *const i8);
                *a += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_packed4_q4_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 72;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let d = rd_f16(std::slice::from_raw_parts(wp.add(r * 2), 2)) * dx;
                let raw = vld1q_u8(qs.add(r * 16));
                let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
                let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
                *a += d * dot_s8x32_base(w0, w1, x0, x1) as f32;
            }
        }
        acc
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
        assert!(w.len() >= x.len() * 4);
        let n = x.len();
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 4 <= n {
            let wv = vreinterpretq_f32_u8(vld1q_u8(wp.add(i * 4)));
            let xv = vld1q_f32(xp.add(i));
            acc = vfmaq_f32(acc, wv, xv);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            sum += super::rd_f32(&w[i * 4..i * 4 + 4]) * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot4_f32_bytes(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + x.len() * 4);
        let n = x.len();
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        let xp = x.as_ptr();
        while i + 4 <= n {
            let xv = vld1q_f32(xp.add(i));
            for (r, a) in acc.iter_mut().enumerate() {
                let wv = vreinterpretq_f32_u8(vld1q_u8(w.as_ptr().add(r * row_bytes + i * 4)));
                *a = vfmaq_f32(*a, wv, xv);
            }
            i += 4;
        }
        let mut out = [vaddvq_f32(acc[0]), vaddvq_f32(acc[1]), vaddvq_f32(acc[2]), vaddvq_f32(acc[3])];
        while i < n {
            let xv = x[i];
            for (r, o) in out.iter_mut().enumerate() {
                let off = r * row_bytes + i * 4;
                *o += super::rd_f32(&w[off..off + 4]) * xv;
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f16_f32(w: &[u8], x: &[f32]) -> f32 {
        assert!(w.len() >= x.len() * 2);
        let n = x.len();
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        let xp = x.as_ptr();
        while i + 4 <= n {
            let wf = [
                super::f16_to_f32((w.as_ptr().add(i * 2) as *const u16).read_unaligned()),
                super::f16_to_f32((w.as_ptr().add((i + 1) * 2) as *const u16).read_unaligned()),
                super::f16_to_f32((w.as_ptr().add((i + 2) * 2) as *const u16).read_unaligned()),
                super::f16_to_f32((w.as_ptr().add((i + 3) * 2) as *const u16).read_unaligned()),
            ];
            let wv = vld1q_f32(wf.as_ptr());
            let xv = vld1q_f32(xp.add(i));
            acc = vfmaq_f32(acc, wv, xv);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            sum += rd_f16(&w[i * 2..i * 2 + 2]) * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot4_f16_f32(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + x.len() * 2);
        let n = x.len();
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        let xp = x.as_ptr();
        while i + 4 <= n {
            let xv = vld1q_f32(xp.add(i));
            for (r, a) in acc.iter_mut().enumerate() {
                let p = w.as_ptr().add(r * row_bytes + i * 2);
                let wf = [
                    super::f16_to_f32((p as *const u16).read_unaligned()),
                    super::f16_to_f32((p.add(2) as *const u16).read_unaligned()),
                    super::f16_to_f32((p.add(4) as *const u16).read_unaligned()),
                    super::f16_to_f32((p.add(6) as *const u16).read_unaligned()),
                ];
                *a = vfmaq_f32(*a, vld1q_f32(wf.as_ptr()), xv);
            }
            i += 4;
        }
        let mut out = [vaddvq_f32(acc[0]), vaddvq_f32(acc[1]), vaddvq_f32(acc[2]), vaddvq_f32(acc[3])];
        while i < n {
            let xv = x[i];
            for (r, o) in out.iter_mut().enumerate() {
                let off = r * row_bytes + i * 2;
                *o += rd_f16(&w[off..off + 2]) * xv;
            }
            i += 1;
        }
        out
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q8_0_q8_0_dp(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut sumf = 0.0f32;
        for b in 0..nblocks {
            let wp = w.as_ptr().add(b * Q8_0_BYTES);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * rd_f16(std::slice::from_raw_parts(xp, 2));
            let w0 = vld1q_s8(wp.add(2) as *const i8);
            let w1 = vld1q_s8(wp.add(18) as *const i8);
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            sumf += d * vaddvq_s32(p) as f32;
        }
        sumf
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4_q8_0_q8_0_dp(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q8_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q8_0_BYTES);
                let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * dx;
                let w0 = vld1q_s8(wp.add(2) as *const i8);
                let w1 = vld1q_s8(wp.add(18) as *const i8);
                let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                *a += d * vaddvq_s32(p) as f32;
            }
        }
        acc
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot2x4_q8_0_q8_0_dp(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q8_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            let off = b * Q8_0_BYTES;
            for r in 0..2 {
                let wp = w.as_ptr().add(r * row_bytes + off);
                let dw = rd_f16(std::slice::from_raw_parts(wp, 2));
                let w0 = vld1q_s8(wp.add(2) as *const i8);
                let w1 = vld1q_s8(wp.add(18) as *const i8);
                for t in 0..4 {
                    let xp = xs[t].as_ptr().add(off);
                    let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
                    let x0 = vld1q_s8(xp.add(2) as *const i8);
                    let x1 = vld1q_s8(xp.add(18) as *const i8);
                    let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                    acc[r][t] += dw * dx * vaddvq_s32(p) as f32;
                }
            }
        }
        acc
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q4_0_q8_0_dp(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
        assert!(w.len() >= nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut sumf = 0.0f32;
        for b in 0..nblocks {
            let wp = w.as_ptr().add(b * Q4_0_BYTES);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * rd_f16(std::slice::from_raw_parts(xp, 2));
            let (w0, w1) = unpack_q4_block(wp);
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            sumf += d * vaddvq_s32(p) as f32;
        }
        sumf
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4_q4_0_q8_0_dp(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
        assert!(w.len() >= 3 * row_bytes + nblocks * Q4_0_BYTES && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            for (r, a) in acc.iter_mut().enumerate() {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let d = rd_f16(std::slice::from_raw_parts(wp, 2)) * dx;
                let (w0, w1) = unpack_q4_block(wp);
                let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                *a += d * vaddvq_s32(p) as f32;
            }
        }
        acc
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot2x4_q4_0_q8_0_dp(
        w: &[u8],
        row_bytes: usize,
        xs: [&[u8]; 4],
        nblocks: usize,
    ) -> [[f32; 4]; 2] {
        assert!(w.len() >= row_bytes + nblocks * Q4_0_BYTES);
        for x in xs {
            assert!(x.len() >= nblocks * Q8_0_BYTES);
        }
        let mut acc = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            for r in 0..2 {
                let wp = w.as_ptr().add(r * row_bytes + b * Q4_0_BYTES);
                let dw = rd_f16(std::slice::from_raw_parts(wp, 2));
                let (w0, w1) = unpack_q4_block(wp);
                for t in 0..4 {
                    let xp = xs[t].as_ptr().add(b * Q8_0_BYTES);
                    let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
                    let x0 = vld1q_s8(xp.add(2) as *const i8);
                    let x1 = vld1q_s8(xp.add(18) as *const i8);
                    let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                    acc[r][t] += dw * dx * vaddvq_s32(p) as f32;
                }
            }
        }
        acc
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_packed4_q8_0_q8_0_dp(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 136;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let d = rd_f16(std::slice::from_raw_parts(wp.add(r * 2), 2)) * dx;
                let w0 = vld1q_s8(qs.add(r * 32) as *const i8);
                let w1 = vld1q_s8(qs.add(r * 32 + 16) as *const i8);
                let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                *a += d * vaddvq_s32(p) as f32;
            }
        }
        acc
    }

    #[cfg(tinyllm_neon_dotprod)]
    #[allow(clippy::incompatible_msrv)]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_packed4_q4_0_q8_0_dp(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
        const TILE: usize = 72;
        assert!(w_tile.len() >= nblocks * TILE && x.len() >= nblocks * Q8_0_BYTES);
        let mask = vdupq_n_u8(0x0f);
        let eight = vdupq_n_s8(8);
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = w_tile.as_ptr().add(b * TILE);
            let xp = x.as_ptr().add(b * Q8_0_BYTES);
            let dx = rd_f16(std::slice::from_raw_parts(xp, 2));
            let x0 = vld1q_s8(xp.add(2) as *const i8);
            let x1 = vld1q_s8(xp.add(18) as *const i8);
            let qs = wp.add(8);
            for (r, a) in acc.iter_mut().enumerate() {
                let d = rd_f16(std::slice::from_raw_parts(wp.add(r * 2), 2)) * dx;
                let raw = vld1q_u8(qs.add(r * 16));
                let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
                let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
                let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                *a += d * vaddvq_s32(p) as f32;
            }
        }
        acc
    }
}

#[inline]
#[allow(clippy::incompatible_msrv)]
fn have_neon_dotprod() -> bool {
    #[cfg(all(target_arch = "aarch64", tinyllm_neon_dotprod))]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(all(target_arch = "aarch64", tinyllm_neon_dotprod)))]
    {
        false
    }
}

#[inline]
fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
#[allow(clippy::incompatible_msrv)]
fn have_avx512_vnni() -> bool {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    {
        have_avx2()
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(all(target_arch = "x86_64", tinyllm_avx512)))]
    {
        false
    }
}

#[inline]
#[allow(clippy::incompatible_msrv)]
fn have_avx_vnni() -> bool {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    {
        have_avx2() && std::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(all(target_arch = "x86_64", tinyllm_avx512)))]
    {
        false
    }
}

/// Name of the kernel set selected at runtime (for logs and benchmarks).
pub fn kernel_name() -> &'static str {
    if have_avx512_vnni() {
        "avx512vnni"
    } else if have_avx_vnni() {
        "avxvnni"
    } else if have_avx2() {
        "avx2"
    } else if cfg!(target_arch = "aarch64") {
        if have_neon_dotprod() {
            "neon+dotprod"
        } else {
            "neon"
        }
    } else {
        "scalar"
    }
}

/// `Q8_0 x Q8_0` dot product over `nblocks` blocks, using the best available kernel.
#[inline]
pub fn dot_q8_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q8_0_q8_0(w, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot_q8_0_q8_0_dp(w, x, nblocks) };
        }
        return unsafe { neon::dot_q8_0_q8_0(w, x, nblocks) };
    }
    #[allow(unreachable_code)]
    dot_q8_0_q8_0_scalar(w, x, nblocks)
}

/// `Q4_0 x Q8_0` dot product over `nblocks` blocks, using the best available kernel.
#[inline]
pub fn dot_q4_0_q8_0(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    if have_avx_vnni() {
        return unsafe { avxvnni::dot_q4_0_q8_0(w, x, nblocks) };
    }
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q4_0_q8_0(w, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot_q4_0_q8_0_dp(w, x, nblocks) };
        }
        return unsafe { neon::dot_q4_0_q8_0(w, x, nblocks) };
    }
    #[allow(unreachable_code)]
    dot_q4_0_q8_0_scalar(w, x, nblocks)
}

/// Dot products of four consecutive `Q8_0` weight rows (stride `row_bytes`) with one activation.
#[inline]
pub fn dot4_q8_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    if have_avx512_vnni() {
        return unsafe { avx512::dot4_q8_0_q8_0(w, row_bytes, x, nblocks) };
    }
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_q8_0_q8_0(w, row_bytes, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot4_q8_0_q8_0_dp(w, row_bytes, x, nblocks) };
        }
        return unsafe { neon::dot4_q8_0_q8_0(w, row_bytes, x, nblocks) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| dot_q8_0_q8_0_scalar(&w[r * row_bytes..], x, nblocks))
}

/// Dot products of four consecutive `Q4_0` weight rows (stride `row_bytes`) with one activation.
#[inline]
pub fn dot4_q4_0_q8_0(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    {
        if have_avx512_vnni() {
            return unsafe { avx512::dot4_q4_0_q8_0(w, row_bytes, x, nblocks) };
        }
        if have_avx_vnni() {
            return unsafe { avxvnni::dot4_q4_0_q8_0(w, row_bytes, x, nblocks) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_q4_0_q8_0(w, row_bytes, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot4_q4_0_q8_0_dp(w, row_bytes, x, nblocks) };
        }
        return unsafe { neon::dot4_q4_0_q8_0(w, row_bytes, x, nblocks) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| dot_q4_0_q8_0_scalar(&w[r * row_bytes..], x, nblocks))
}

/// Tiled dot products: two consecutive `Q8_0` weight rows across four activations.
#[inline]
pub fn dot2x4_q8_0_q8_0(w: &[u8], row_bytes: usize, xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot2x4_q8_0_q8_0(w, row_bytes, xs, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot2x4_q8_0_q8_0_dp(w, row_bytes, xs, nblocks) };
        }
        return unsafe { neon::dot2x4_q8_0_q8_0(w, row_bytes, xs, nblocks) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| {
        std::array::from_fn(|t| dot_q8_0_q8_0_scalar(&w[r * row_bytes..], xs[t], nblocks))
    })
}

/// Tiled dot products: two consecutive `Q4_0` weight rows across four activations.
#[inline]
pub fn dot2x4_q4_0_q8_0(w: &[u8], row_bytes: usize, xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot2x4_q4_0_q8_0(w, row_bytes, xs, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot2x4_q4_0_q8_0_dp(w, row_bytes, xs, nblocks) };
        }
        return unsafe { neon::dot2x4_q4_0_q8_0(w, row_bytes, xs, nblocks) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| {
        std::array::from_fn(|t| dot_q4_0_q8_0_scalar(&w[r * row_bytes..], xs[t], nblocks))
    })
}

#[inline]
pub fn dot_q2_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q2_k_q8_k(w, x, nblocks) };
    }
    dot_q2_k_q8_k_scalar(w, x, nblocks)
}

#[inline]
pub fn dot_q3_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q3_k_q8_k(w, x, nblocks) };
    }
    dot_q3_k_q8_k_scalar(w, x, nblocks)
}

#[inline]
pub fn dot_q4_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q4_k_q8_k(w, x, nblocks) };
    }
    dot_q4_k_q8_k_scalar(w, x, nblocks)
}

#[inline]
pub fn dot_q5_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q5_k_q8_k(w, x, nblocks) };
    }
    dot_q5_k_q8_k_scalar(w, x, nblocks)
}

#[inline]
pub fn dot_q6_k_q8_k(w: &[u8], x: &[u8], nblocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_q6_k_q8_k(w, x, nblocks) };
    }
    dot_q6_k_q8_k_scalar(w, x, nblocks)
}

/// Dot products of four consecutive `Q4_K` weight rows (stride `row_bytes`) with one activation.
#[inline]
pub fn dot4_q4_k_q8_k(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_q4_k_q8_k(w, row_bytes, x, nblocks) };
    }
    std::array::from_fn(|r| dot_q4_k_q8_k_scalar(&w[r * row_bytes..], x, nblocks))
}

/// Tiled dot products: one `Q4_K` weight row across four `Q8_K` activations.
#[inline]
pub fn dot1x4_q4_k_q8_k(w: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot1x4_q4_k_q8_k(w, xs, nblocks) };
    }
    std::array::from_fn(|t| dot_q4_k_q8_k_scalar(w, xs[t], nblocks))
}

/// Dot products of four consecutive `Q6_K` weight rows (stride `row_bytes`) with one activation.
#[inline]
pub fn dot4_q6_k_q8_k(w: &[u8], row_bytes: usize, x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_q6_k_q8_k(w, row_bytes, x, nblocks) };
    }
    std::array::from_fn(|r| dot_q6_k_q8_k_scalar(&w[r * row_bytes..], x, nblocks))
}

/// Tiled dot products: one `Q6_K` weight row across four `Q8_K` activations.
#[inline]
pub fn dot1x4_q6_k_q8_k(w: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot1x4_q6_k_q8_k(w, xs, nblocks) };
    }
    std::array::from_fn(|t| dot_q6_k_q8_k_scalar(w, xs[t], nblocks))
}

/// `f32 x f32` dot product (8 independent accumulators so the compiler can vectorize).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

/// Dot of an `F16` weight row (raw bytes) with an `f32` vector.
#[inline]
pub fn dot_f16_f32(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_f16_f32(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::dot_f16_f32(w, x) };
    }
    #[allow(unreachable_code)]
    dot_f16_f32_scalar(w, x)
}

#[inline]
pub fn dot_f16_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0f32;
    for (c, xv) in w.chunks_exact(2).zip(x) {
        s += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv;
    }
    s
}

/// Dot products of four consecutive `F16` weight rows (stride `row_bytes`) with an `f32` vector.
#[inline]
pub fn dot4_f16_f32(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_f16_f32(w, row_bytes, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::dot4_f16_f32(w, row_bytes, x) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| dot_f16_f32_scalar(&w[r * row_bytes..], x))
}

/// Dot of an `F32` weight row (raw bytes) with an `f32` vector.
#[inline]
pub fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot_f32_bytes(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::dot_f32_bytes(w, x) };
    }
    #[allow(unreachable_code)]
    dot_f32_bytes_scalar(w, x)
}

#[inline]
pub fn dot_f32_bytes_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0f32;
    for (c, xv) in w.chunks_exact(4).zip(x) {
        s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xv;
    }
    s
}

/// Dot products of four consecutive `F32` weight rows (stride `row_bytes`) with an `f32` vector.
#[inline]
pub fn dot4_f32_bytes(w: &[u8], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::dot4_f32_bytes(w, row_bytes, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::dot4_f32_bytes(w, row_bytes, x) };
    }
    #[allow(unreachable_code)]
    std::array::from_fn(|r| dot_f32_bytes_scalar(&w[r * row_bytes..], x))
}

/// Accumulate `out[i] += weight * f16_to_f32(v_f16[i])`.
#[inline]
pub fn axpy_f16(out: &mut [f32], v_f16: &[u8], weight: f32) {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: feature presence checked just above; slice lengths asserted inside.
        return unsafe { avx2::axpy_f16(out, v_f16, weight) };
    }
    assert!(v_f16.len() >= out.len() * 2);
    for (o, c) in out.iter_mut().zip(v_f16.chunks_exact(2)) {
        *o += weight * f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
    }
}

/// ggml-style softmax (`v_expf` AVX2+FMA when compiled with those target features, scalar otherwise).
pub fn softmax_f32(x: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: target_feature = "avx2,fma" guaranteed at compile time.
        unsafe {
            softmax_avx2(x);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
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
}

/// Vectorized SiLU activation (`x / (1 + exp(-x))`).
pub fn silu_vec_f32(out: &mut [f32], x: &[f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: target_feature = "avx2,fma" guaranteed at compile time.
        unsafe {
            silu_vec_avx2(out, x);
        }
        return;
    }
    #[allow(unreachable_code)]
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v / (1.0 + (-v).exp());
    }
}

/// ggml-style f32 dot product (AVX2 8-lane unrolled when compiled with `avx2,fma`).
pub fn vec_dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: target_feature = "avx2,fma" guaranteed at compile time.
        return unsafe { vec_dot_f32_avx2(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn hsum_f32x8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let t0 = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    let t1 = _mm_hadd_ps(t0, t0);
    _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn v_expf_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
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
        _mm256_andnot_ps(_mm256_set1_ps(-0.0f32), n),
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
        out[i] = x[i] / (1.0 + (-x[i]).exp());
    }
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

/// Byte stride of one 4-row repacked tile (`Q8_0x4`: 136B/block; `Q4_0x4`: 72B/block).
pub fn packed4_tile_bytes(ty: GgmlType, cols: usize) -> Option<usize> {
    let nb = cols / QK;
    match ty {
        GgmlType::Q8_0 => Some(nb * 136),
        GgmlType::Q4_0 => Some(nb * 72),
        _ => None,
    }
}

/// Repack a row-major `Q8_0` or `Q4_0` matrix (`rows % 4 == 0`) into 4-row interleaved tiles.
pub fn pack_weights_x4(ty: GgmlType, src: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    if rows % 4 != 0 || cols % QK != 0 {
        return None;
    }
    let rb = ty.row_bytes(cols);
    let nb = cols / QK;
    if src.len() < rows * rb {
        return None;
    }
    match ty {
        GgmlType::Q8_0 => {
            let mut out = vec![0u8; rows * rb];
            for rg in 0..rows / 4 {
                let dst_tile = &mut out[rg * nb * 136..(rg + 1) * nb * 136];
                for b in 0..nb {
                    let dst = &mut dst_tile[b * 136..(b + 1) * 136];
                    for r in 0..4 {
                        let s = &src[(rg * 4 + r) * rb + b * Q8_0_BYTES..];
                        dst[r * 2..r * 2 + 2].copy_from_slice(&s[0..2]);
                        dst[8 + r * 32..8 + (r + 1) * 32].copy_from_slice(&s[2..34]);
                    }
                }
            }
            Some(out)
        }
        GgmlType::Q4_0 => {
            let mut out = vec![0u8; rows * rb];
            for rg in 0..rows / 4 {
                let dst_tile = &mut out[rg * nb * 72..(rg + 1) * nb * 72];
                for b in 0..nb {
                    let dst = &mut dst_tile[b * 72..(b + 1) * 72];
                    for r in 0..4 {
                        let s = &src[(rg * 4 + r) * rb + b * Q4_0_BYTES..];
                        dst[r * 2..r * 2 + 2].copy_from_slice(&s[0..2]);
                        dst[8 + r * 16..8 + (r + 1) * 16].copy_from_slice(&s[2..18]);
                    }
                }
            }
            Some(out)
        }
        _ => None,
    }
}

#[inline]
pub fn dot_packed4_q8_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    if have_avx512_vnni() {
        return unsafe { avx512::dot_packed4_q8_0_q8_0(w_tile, x, nblocks) };
    }
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        return unsafe { avx2::dot_packed4_q8_0_q8_0(w_tile, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot_packed4_q8_0_q8_0_dp(w_tile, x, nblocks) };
        }
        return unsafe { neon::dot_packed4_q8_0_q8_0(w_tile, x, nblocks) };
    }
    #[allow(unreachable_code)]
    {
        let mut out = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = &w_tile[b * 136..(b + 1) * 136];
            let xp = &x[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
            let dx = rd_f16(&xp[0..2]);
            for r in 0..4 {
                let d = rd_f16(&wp[r * 2..r * 2 + 2]) * dx;
                let mut isum = 0i32;
                for j in 0..32 {
                    isum += (wp[8 + r * 32 + j] as i8 as i32) * (xp[2 + j] as i8 as i32);
                }
                out[r] += d * isum as f32;
            }
        }
        out
    }
}

#[inline]
pub fn dot_packed4x4_q8_0_q8_0(w_tile: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        return unsafe { avx2::dot_packed4x4_q8_0_q8_0(w_tile, xs, nblocks) };
    }
    let cols: [[f32; 4]; 4] = std::array::from_fn(|t| dot_packed4_q8_0_q8_0(w_tile, xs[t], nblocks));
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

#[inline]
pub fn dot_packed4_q4_0_q8_0(w_tile: &[u8], x: &[u8], nblocks: usize) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    {
        if have_avx512_vnni() {
            return unsafe { avx512::dot_packed4_q4_0_q8_0(w_tile, x, nblocks) };
        }
        if have_avx_vnni() {
            return unsafe { avxvnni::dot_packed4_q4_0_q8_0(w_tile, x, nblocks) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        return unsafe { avx2::dot_packed4_q4_0_q8_0(w_tile, x, nblocks) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(tinyllm_neon_dotprod)]
        if have_neon_dotprod() {
            return unsafe { neon::dot_packed4_q4_0_q8_0_dp(w_tile, x, nblocks) };
        }
        return unsafe { neon::dot_packed4_q4_0_q8_0(w_tile, x, nblocks) };
    }
    #[allow(unreachable_code)]
    {
        let mut out = [0.0f32; 4];
        for b in 0..nblocks {
            let wp = &w_tile[b * 72..(b + 1) * 72];
            let xp = &x[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
            let dx = rd_f16(&xp[0..2]);
            for r in 0..4 {
                let d = rd_f16(&wp[r * 2..r * 2 + 2]) * dx;
                let mut isum = 0i32;
                for j in 0..16 {
                    let q = wp[8 + r * 16 + j];
                    isum += ((q & 0x0f) as i32 - 8) * (xp[2 + j] as i8 as i32);
                    isum += ((q >> 4) as i32 - 8) * (xp[18 + j] as i8 as i32);
                }
                out[r] += d * isum as f32;
            }
        }
        out
    }
}

#[inline]
pub fn dot_packed4x4_q4_0_q8_0(w_tile: &[u8], xs: [&[u8]; 4], nblocks: usize) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        return unsafe { avx2::dot_packed4x4_q4_0_q8_0(w_tile, xs, nblocks) };
    }
    let cols: [[f32; 4]; 4] = std::array::from_fn(|t| dot_packed4_q4_0_q8_0(w_tile, xs[t], nblocks));
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny deterministic generator so tests need no extra crates.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn f16_roundtrip_matches_half_crate_exhaustively() {
        for h in 0..=u16::MAX {
            let ours = f16_to_f32(h);
            let theirs = half::f16::from_bits(h).to_f32();
            if theirs.is_nan() {
                assert!(ours.is_nan(), "{h:#06x}");
            } else {
                assert_eq!(ours.to_bits(), theirs.to_bits(), "{h:#06x}");
            }
        }
    }

    #[test]
    fn f32_to_f16_matches_half_crate() {
        let mut r = Lcg(7);
        let mut cases: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            65505.0,
            65520.0,
            1e-8,
            6.0e-8,
            5.96e-8,
            6.1e-5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.1,
            1.0 / 3.0,
        ];
        for _ in 0..200_000 {
            let bits = (r.next() << 1) ^ r.next();
            cases.push(f32::from_bits(bits));
            cases.push(r.f() * 10f32.powi((r.next() % 12) as i32 - 6));
        }
        for x in cases {
            let theirs = half::f16::from_f32(x).to_bits();
            let ours = f32_to_f16(x);
            if x.is_nan() {
                assert!(f16_to_f32(ours).is_nan());
            } else {
                assert_eq!(ours, theirs, "x = {x:e}");
            }
        }
    }

    fn rand_q8_blocks(r: &mut Lcg, nb: usize) -> Vec<u8> {
        let x: Vec<f32> = (0..nb * QK).map(|_| r.f() * 3.0).collect();
        let mut out = vec![0u8; nb * Q8_0_BYTES];
        quantize_q8_0(&x, &mut out);
        out
    }

    fn rand_q4_blocks(r: &mut Lcg, nb: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..nb {
            out.extend(f32_to_f16(r.f().abs() * 0.1 + 0.001).to_le_bytes());
            for _ in 0..16 {
                out.push(r.next() as u8);
            }
        }
        out
    }

    #[test]
    fn q8_quantization_error_is_bounded() {
        let mut r = Lcg(1);
        let x: Vec<f32> = (0..256).map(|_| r.f() * 5.0).collect();
        let mut q = vec![0u8; 256 / QK * Q8_0_BYTES];
        quantize_q8_0(&x, &mut q);
        let mut back = vec![0f32; 256];
        dequantize_row(GgmlType::Q8_0, &q, 256, &mut back);
        for (blk, (xb, bb)) in x.chunks(QK).zip(back.chunks(QK)).enumerate() {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in xb.iter().zip(bb) {
                // half a quantization step, plus the error of storing the scale as f16 (2^-11 relative)
                let bound = amax * (0.5 / 127.0 + 1.0 / 1024.0) + 1e-6;
                assert!((a - b).abs() <= bound, "block {blk}: {a} vs {b}");
            }
        }
        // all-zero block stays zero and does not produce NaN
        let z = vec![0f32; 32];
        let mut qz = vec![0u8; 34];
        quantize_q8_0(&z, &mut qz);
        let mut bz = vec![1f32; 32];
        dequantize_row(GgmlType::Q8_0, &qz, 32, &mut bz);
        assert!(bz.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q4_0_dequantization_layout() {
        // d = 1.0; byte j = (hi << 4) | lo with lo = j % 16, hi = 15 - (j % 16)
        let mut blk = f32_to_f16(1.0).to_le_bytes().to_vec();
        for j in 0..16u8 {
            blk.push(((15 - j) << 4) | j);
        }
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::Q4_0, &blk, 32, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], j as f32 - 8.0);
            assert_eq!(out[j + 16], (15 - j) as f32 - 8.0);
        }
    }

    #[test]
    fn kernels_match_dequantized_reference() {
        let mut r = Lcg(42);
        for nb in [1usize, 2, 7, 64] {
            let wq8 = rand_q8_blocks(&mut r, nb);
            let wq4 = rand_q4_blocks(&mut r, nb);
            let xq = rand_q8_blocks(&mut r, nb);
            let mut wf = vec![0f32; nb * QK];
            let mut xf = vec![0f32; nb * QK];
            dequantize_row(GgmlType::Q8_0, &xq, nb * QK, &mut xf);

            dequantize_row(GgmlType::Q8_0, &wq8, nb * QK, &mut wf);
            let want: f32 = wf.iter().zip(&xf).map(|(a, b)| a * b).sum();
            let s = dot_q8_0_q8_0_scalar(&wq8, &xq, nb);
            let d = dot_q8_0_q8_0(&wq8, &xq, nb);
            let tol = 1e-3 * want.abs().max(1.0);
            assert!((s - want).abs() < tol, "q8 scalar nb={nb}: {s} vs {want}");
            assert!((d - want).abs() < tol, "q8 dispatch nb={nb}: {d} vs {want}");

            dequantize_row(GgmlType::Q4_0, &wq4, nb * QK, &mut wf);
            let want: f32 = wf.iter().zip(&xf).map(|(a, b)| a * b).sum();
            let s = dot_q4_0_q8_0_scalar(&wq4, &xq, nb);
            let d = dot_q4_0_q8_0(&wq4, &xq, nb);
            let tol = 1e-3 * want.abs().max(1.0);
            assert!((s - want).abs() < tol, "q4 scalar nb={nb}: {s} vs {want}");
            assert!((d - want).abs() < tol, "q4 dispatch nb={nb}: {d} vs {want}");
        }
    }

    #[test]
    fn four_row_kernels_match_single_row_kernels() {
        let mut r = Lcg(77);
        for nb in [1usize, 3, 24] {
            let x = rand_q8_blocks(&mut r, nb);
            let q8: Vec<u8> = (0..4).flat_map(|_| rand_q8_blocks(&mut r, nb)).collect();
            let q4: Vec<u8> = (0..4).flat_map(|_| rand_q4_blocks(&mut r, nb)).collect();
            let got8 = dot4_q8_0_q8_0(&q8, nb * Q8_0_BYTES, &x, nb);
            let got4 = dot4_q4_0_q8_0(&q4, nb * Q4_0_BYTES, &x, nb);
            for row in 0..4 {
                let w8 = &q8[row * nb * Q8_0_BYTES..];
                let w4 = &q4[row * nb * Q4_0_BYTES..];
                let (e8, e4) = (dot_q8_0_q8_0_scalar(w8, &x, nb), dot_q4_0_q8_0_scalar(w4, &x, nb));
                assert!((got8[row] - e8).abs() <= 1e-3 * e8.abs().max(1.0), "q8 row {row} nb {nb}");
                assert!((got4[row] - e4).abs() <= 1e-3 * e4.abs().max(1.0), "q4 row {row} nb {nb}");
            }
        }
    }

    #[test]
    fn extreme_values_do_not_saturate_avx2() {
        // Weights at -128 and activations at +/-127: worst case for the maddubs trick.
        let mut w = f32_to_f16(1.0).to_le_bytes().to_vec();
        w.extend([0x80u8; 32]); // -128
        let mut x = f32_to_f16(1.0).to_le_bytes().to_vec();
        x.extend([127u8; 32]);
        let want = -128.0 * 127.0 * 32.0;
        assert_eq!(dot_q8_0_q8_0_scalar(&w, &x, 1), want);
        assert_eq!(dot_q8_0_q8_0(&w, &x, 1), want);
        let mut x2 = f32_to_f16(1.0).to_le_bytes().to_vec();
        x2.extend([0x81u8; 32]); // -127
        assert_eq!(dot_q8_0_q8_0(&w, &x2, 1), 128.0 * 127.0 * 32.0);
    }

    #[test]
    fn round_ties_even_matches_hardware_rounding() {
        for (v, want) in [
            (0.5f32, 0.0f32),
            (1.5, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (-0.5, 0.0),
            (-1.5, -2.0),
            (-2.5, -2.0),
            (126.5, 126.0),
            (127.5, 128.0),
            (2.4, 2.0),
            (2.6, 3.0),
            (-2.6, -3.0),
        ] {
            assert_eq!(round_ties_even(v), want, "round_ties_even({v})");
        }
    }

    #[test]
    fn ggml_avx2_quantizer_semantics_differ_from_ref_at_ties() {
        // amax = 127 makes both id formulas exactly 1.0, isolating the rounding
        // mode: ggml's AVX2 quantizer rounds ties to even, the scalar reference
        // rounds half away from zero. On real models the resulting byte flips
        // were amplified by outlier activations into ~0.1 logit errors.
        let mut x = vec![0f32; 32];
        x[0] = 127.0;
        x[1] = 2.5;
        x[2] = 3.5;
        x[3] = -2.5;
        x[4] = -3.5;
        let mut q_ref = vec![0u8; Q8_0_BYTES];
        let mut q_avx = vec![0u8; Q8_0_BYTES];
        quantize_q8_0_ref(&x, &mut q_ref);
        quantize_q8_0_ggml_avx2(&x, &mut q_avx);
        let b = |q: &[u8], j: usize| q[2 + j] as i8;
        assert_eq!((b(&q_ref, 1), b(&q_ref, 2), b(&q_ref, 3), b(&q_ref, 4)), (3, 4, -3, -4));
        assert_eq!((b(&q_avx, 1), b(&q_avx, 2), b(&q_avx, 3), b(&q_avx, 4)), (2, 4, -2, -4));
        assert_eq!(b(&q_ref, 0), 127);
        assert_eq!(b(&q_avx, 0), 127);
        assert_eq!(&q_ref[..2], &q_avx[..2], "scale bytes must agree");
    }

    #[test]
    fn float_dots() {
        let mut r = Lcg(3);
        let a: Vec<f32> = (0..103).map(|_| r.f()).collect();
        let b: Vec<f32> = (0..103).map(|_| r.f()).collect();
        let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_f32(&a, &b) - want).abs() < 1e-4);
        let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!((dot_f32_bytes(&bytes, &b) - want).abs() < 1e-4);
        let h: Vec<u8> = a.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect();
        assert!((dot_f16_f32(&h, &b) - want).abs() < 5e-2);
    }

    #[test]
    fn q8_k_quantize_and_dequantize_roundtrip() {
        let mut r = Lcg(99);
        let x: Vec<f32> = (0..512).map(|_| r.f() * 7.5).collect();
        let mut q = vec![0u8; 2 * Q8_K_BYTES];
        quantize_q8_k(&x, &mut q);

        // Verify signed d, bsums, and dequantize roundtrip (including negative values).
        let mut back = vec![0.0f32; 512];
        dequantize_row(GgmlType::Q8_K, &q, 512, &mut back);
        for (bi, (xb, bb)) in x.chunks(QK_K).zip(back.chunks(QK_K)).enumerate() {
            let qb = &q[bi * Q8_K_BYTES..(bi + 1) * Q8_K_BYTES];
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in xb.iter().zip(bb) {
                let bound = amax * (0.5 / 127.0) + 1e-5;
                assert!((a - b).abs() <= bound, "block {bi}: {a} vs {b}");
            }
            for j in 0..16 {
                let bsum = i16::from_le_bytes([qb[260 + 2 * j], qb[261 + 2 * j]]);
                let want: i32 = (0..16).map(|ii| qb[4 + j * 16 + ii] as i8 as i32).sum();
                assert_eq!(bsum as i32, want, "block {bi} bsum {j}");
            }
        }

        // All-zero block stays zero across d, qs, and bsums.
        let z = vec![0.0f32; QK_K];
        let mut qz = vec![0xffu8; Q8_K_BYTES];
        quantize_q8_k(&z, &mut qz);
        assert!(qz.iter().all(|&b| b == 0));

        // Exact tie-rounding + negative max preservation check.
        let mut tx = vec![0.0f32; QK_K];
        tx[0] = 127.0; // max = 127.0 -> iscale = -1.0 -> d = -1.0
        tx[1] = -2.5; // +2.5 -> ties to even -> 2
        tx[2] = -3.5; // +3.5 -> ties to even -> 4
        tx[3] = 2.5; // -2.5 -> ties to even -> -2
        let mut qt = vec![0u8; Q8_K_BYTES];
        quantize_q8_k(&tx, &mut qt);
        assert_eq!(rd_f32(&qt[0..4]), -1.0);
        assert_eq!(qt[4] as i8, -127);
        assert_eq!(qt[5] as i8, 2);
        assert_eq!(qt[6] as i8, 4);
        assert_eq!(qt[7] as i8, -2);
        let mut tb = vec![0.0f32; QK_K];
        dequantize_row(GgmlType::Q8_K, &qt, QK_K, &mut tb);
        assert_eq!(tb[0], 127.0);
        assert_eq!(tb[1], -2.0);
        assert_eq!(tb[2], -4.0);
        assert_eq!(tb[3], 2.0);
    }

    fn rand_q8k_blocks(r: &mut Lcg, nb: usize) -> Vec<u8> {
        let x: Vec<f32> = (0..nb * QK_K).map(|_| r.f() * 4.0).collect();
        let mut out = vec![0u8; nb * Q8_K_BYTES];
        quantize_q8_k(&x, &mut out);
        out
    }

    fn rand_k_blocks(r: &mut Lcg, ty: GgmlType, nb: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(nb * ty.block_bytes());
        for _ in 0..nb {
            match ty {
                GgmlType::Q2_K => {
                    out.extend((0..80).map(|_| r.next() as u8)); // scales[16] + qs[64]
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // d
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // dmin
                }
                GgmlType::Q3_K => {
                    out.extend((0..108).map(|_| r.next() as u8)); // hmask[32] + qs[64] + scales[12]
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // d
                }
                GgmlType::Q4_K => {
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // d
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // dmin
                    out.extend((0..140).map(|_| r.next() as u8)); // scales[12] + qs[128]
                }
                GgmlType::Q5_K => {
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // d
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // dmin
                    out.extend((0..172).map(|_| r.next() as u8)); // scales[12] + qh[32] + qs[128]
                }
                GgmlType::Q6_K => {
                    out.extend((0..208).map(|_| r.next() as u8)); // ql[128] + qh[64] + scales[16]
                    out.extend(f32_to_f16(r.f() * 0.2).to_le_bytes()); // d
                }
                _ => unreachable!(),
            }
        }
        out
    }

    #[test]
    fn k_quant_kernels_match_scalar_and_dequantized_reference() {
        let mut r = Lcg(2026);
        let types = [GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];
        for nb in [1usize, 2, 7] {
            let xq = rand_q8k_blocks(&mut r, nb);
            let mut xf = vec![0.0f32; nb * QK_K];
            dequantize_row(GgmlType::Q8_K, &xq, nb * QK_K, &mut xf);
            for ty in types {
                let w = rand_k_blocks(&mut r, ty, nb);
                let mut wf = vec![0.0f32; nb * QK_K];
                dequantize_row(ty, &w, nb * QK_K, &mut wf);
                let want: f32 = wf.iter().zip(&xf).map(|(a, b)| a * b).sum();
                let (s, d) = match ty {
                    GgmlType::Q2_K => (dot_q2_k_q8_k_scalar(&w, &xq, nb), dot_q2_k_q8_k(&w, &xq, nb)),
                    GgmlType::Q3_K => (dot_q3_k_q8_k_scalar(&w, &xq, nb), dot_q3_k_q8_k(&w, &xq, nb)),
                    GgmlType::Q4_K => (dot_q4_k_q8_k_scalar(&w, &xq, nb), dot_q4_k_q8_k(&w, &xq, nb)),
                    GgmlType::Q5_K => (dot_q5_k_q8_k_scalar(&w, &xq, nb), dot_q5_k_q8_k(&w, &xq, nb)),
                    GgmlType::Q6_K => (dot_q6_k_q8_k_scalar(&w, &xq, nb), dot_q6_k_q8_k(&w, &xq, nb)),
                    _ => unreachable!(),
                };
                let tol = 1e-3 * want.abs().max(1.0);
                assert!((s - d).abs() <= tol, "{ty:?} nb={nb} scalar={s} dispatch={d}");
                assert!((d - want).abs() <= tol, "{ty:?} nb={nb} dispatch={d} ref={want}");
            }
        }
    }

    #[test]
    fn k_quant_adversarial_extremes_do_not_overflow_avx2() {
        // Test all-zeros, all-max (+127), and all-min (-127) activations with extreme
        // weight bytes (0xff / 0x00) to verify no i16/i32 saturation in SIMD kernels.
        let one_f16 = f32_to_f16(1.0).to_le_bytes();
        let types = [GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];

        for fill_x in [0.0f32, 127.0f32, -127.0f32] {
            let x_f32 = vec![fill_x; QK_K];
            let mut xq = vec![0u8; Q8_K_BYTES];
            quantize_q8_k(&x_f32, &mut xq);

            for ty in types {
                for fill_w in [0x00u8, 0xffu8] {
                    let mut w = vec![fill_w; ty.block_bytes()];
                    match ty {
                        GgmlType::Q2_K => {
                            w[80..82].copy_from_slice(&one_f16);
                            w[82..84].copy_from_slice(&one_f16);
                        }
                        GgmlType::Q3_K => w[108..110].copy_from_slice(&one_f16),
                        GgmlType::Q4_K | GgmlType::Q5_K => {
                            w[0..2].copy_from_slice(&one_f16);
                            w[2..4].copy_from_slice(&one_f16);
                        }
                        GgmlType::Q6_K => w[208..210].copy_from_slice(&one_f16),
                        _ => unreachable!(),
                    }
                    let (s, d) = match ty {
                        GgmlType::Q2_K => (dot_q2_k_q8_k_scalar(&w, &xq, 1), dot_q2_k_q8_k(&w, &xq, 1)),
                        GgmlType::Q3_K => (dot_q3_k_q8_k_scalar(&w, &xq, 1), dot_q3_k_q8_k(&w, &xq, 1)),
                        GgmlType::Q4_K => (dot_q4_k_q8_k_scalar(&w, &xq, 1), dot_q4_k_q8_k(&w, &xq, 1)),
                        GgmlType::Q5_K => (dot_q5_k_q8_k_scalar(&w, &xq, 1), dot_q5_k_q8_k(&w, &xq, 1)),
                        GgmlType::Q6_K => (dot_q6_k_q8_k_scalar(&w, &xq, 1), dot_q6_k_q8_k(&w, &xq, 1)),
                        _ => unreachable!(),
                    };
                    assert!(d.is_finite(), "{ty:?} fill_x={fill_x} fill_w={fill_w:#x} not finite");
                    assert!(
                        (s - d).abs() <= 1e-3 * s.abs().max(1.0),
                        "{ty:?} fill_x={fill_x} fill_w={fill_w:#x}: scalar={s} avx2={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn tiled_2x4_kernels_match_scalar_and_single_row() {
        let mut r = Lcg(777);
        for nb in [1usize, 3, 8] {
            let mut x_q8s = Vec::new();
            for _ in 0..4 {
                let xf: Vec<f32> = (0..nb * QK).map(|_| r.f()).collect();
                let mut xq = vec![0u8; nb * Q8_0_BYTES];
                quantize_q8_0(&xf, &mut xq);
                x_q8s.push(xq);
            }
            let xs = [&x_q8s[0][..], &x_q8s[1][..], &x_q8s[2][..], &x_q8s[3][..]];

            let mut w_q8 = Vec::with_capacity(2 * nb * Q8_0_BYTES);
            let mut w_q4 = Vec::with_capacity(2 * nb * Q4_0_BYTES);
            for _ in 0..2 * nb {
                w_q8.extend(f32_to_f16(r.f() * 0.25).to_le_bytes());
                w_q8.extend((0..32).map(|_| r.next() as u8));
                w_q4.extend(f32_to_f16(r.f() * 0.25).to_le_bytes());
                w_q4.extend((0..16).map(|_| r.next() as u8));
            }
            let g8 = dot2x4_q8_0_q8_0(&w_q8, nb * Q8_0_BYTES, xs, nb);
            let g4 = dot2x4_q4_0_q8_0(&w_q4, nb * Q4_0_BYTES, xs, nb);
            for row in 0..2 {
                for tok in 0..4 {
                    let s8 = dot_q8_0_q8_0_scalar(&w_q8[row * nb * Q8_0_BYTES..], xs[tok], nb);
                    let s4 = dot_q4_0_q8_0_scalar(&w_q4[row * nb * Q4_0_BYTES..], xs[tok], nb);
                    assert!((g8[row][tok] - s8).abs() <= 1e-4 * s8.abs().max(1.0));
                    assert!((g4[row][tok] - s4).abs() <= 1e-4 * s4.abs().max(1.0));
                }
            }
        }
    }

    #[test]
    fn tiled_k_quant_kernels_match_scalar() {
        let mut r = Lcg(9876);
        for nb in [1usize, 3] {
            let mut x_q8ks = Vec::new();
            for _ in 0..4 {
                x_q8ks.push(rand_q8k_blocks(&mut r, nb));
            }
            let xs = [&x_q8ks[0][..], &x_q8ks[1][..], &x_q8ks[2][..], &x_q8ks[3][..]];

            let mut w4 = Vec::with_capacity(4 * nb * Q4_K_BYTES);
            let mut w6 = Vec::with_capacity(4 * nb * Q6_K_BYTES);
            for _ in 0..4 {
                w4.extend(rand_k_blocks(&mut r, GgmlType::Q4_K, nb));
                w6.extend(rand_k_blocks(&mut r, GgmlType::Q6_K, nb));
            }
            let rb4 = nb * Q4_K_BYTES;
            let rb6 = nb * Q6_K_BYTES;

            let d4_4 = dot4_q4_k_q8_k(&w4, rb4, xs[0], nb);
            let d4_6 = dot4_q6_k_q8_k(&w6, rb6, xs[0], nb);
            for row in 0..4 {
                let s4 = dot_q4_k_q8_k_scalar(&w4[row * rb4..], xs[0], nb);
                let s6 = dot_q6_k_q8_k_scalar(&w6[row * rb6..], xs[0], nb);
                assert!((d4_4[row] - s4).abs() <= 1e-3 * s4.abs().max(1.0));
                assert!((d4_6[row] - s6).abs() <= 1e-3 * s6.abs().max(1.0));
            }

            let t4 = dot1x4_q4_k_q8_k(&w4[..rb4], xs, nb);
            let t6 = dot1x4_q6_k_q8_k(&w6[..rb6], xs, nb);
            for tok in 0..4 {
                let s4 = dot_q4_k_q8_k_scalar(&w4[..rb4], xs[tok], nb);
                let s6 = dot_q6_k_q8_k_scalar(&w6[..rb6], xs[tok], nb);
                assert!((t4[tok] - s4).abs() <= 1e-3 * s4.abs().max(1.0));
                assert!((t6[tok] - s6).abs() <= 1e-3 * s6.abs().max(1.0));
            }
        }
    }

    #[test]
    fn f16_and_f32_dot4_match_scalar() {
        let mut r = Lcg(31415);
        for cols in [5usize, 8, 23, 64] {
            let x: Vec<f32> = (0..cols).map(|_| r.f()).collect();
            let mut wf32 = Vec::with_capacity(4 * cols * 4);
            let mut wf16 = Vec::with_capacity(4 * cols * 2);
            for _ in 0..4 * cols {
                let v = r.f();
                wf32.extend(v.to_le_bytes());
                wf16.extend(f32_to_f16(v).to_le_bytes());
            }
            let d4_32 = dot4_f32_bytes(&wf32, cols * 4, &x);
            let d4_16 = dot4_f16_f32(&wf16, cols * 2, &x);
            for row in 0..4 {
                let s32 = dot_f32_bytes_scalar(&wf32[row * cols * 4..], &x);
                let s16 = dot_f16_f32_scalar(&wf16[row * cols * 2..], &x);
                let d1_32 = dot_f32_bytes(&wf32[row * cols * 4..(row + 1) * cols * 4], &x);
                let d1_16 = dot_f16_f32(&wf16[row * cols * 2..(row + 1) * cols * 2], &x);
                assert!((d4_32[row] - s32).abs() <= 1e-4 * s32.abs().max(1.0));
                assert!((d1_32 - s32).abs() <= 1e-4 * s32.abs().max(1.0));
                assert!((d4_16[row] - s16).abs() <= 1e-4 * s16.abs().max(1.0));
                assert!((d1_16 - s16).abs() <= 1e-4 * s16.abs().max(1.0));
            }
        }
    }

    #[test]
    fn packed4_weights_match_unpacked_for_decode_and_prefill() {
        let mut r = Lcg(54321);
        for nb in [1usize, 3] {
            let rows = 8usize;
            let cols = nb * QK;
            let mut x_q8s = Vec::new();
            for _ in 0..4 {
                let xf: Vec<f32> = (0..cols).map(|_| r.f()).collect();
                let mut xq = vec![0u8; nb * Q8_0_BYTES];
                quantize_q8_0(&xf, &mut xq);
                x_q8s.push(xq);
            }
            let xs = [&x_q8s[0][..], &x_q8s[1][..], &x_q8s[2][..], &x_q8s[3][..]];

            let mut w_q8 = Vec::with_capacity(rows * nb * Q8_0_BYTES);
            let mut w_q4 = Vec::with_capacity(rows * nb * Q4_0_BYTES);
            for _ in 0..rows * nb {
                w_q8.extend(f32_to_f16(r.f() * 0.25).to_le_bytes());
                w_q8.extend((0..32).map(|_| r.next() as u8));
                w_q4.extend(f32_to_f16(r.f() * 0.25).to_le_bytes());
                w_q4.extend((0..16).map(|_| r.next() as u8));
            }
            let p8 = pack_weights_x4(GgmlType::Q8_0, &w_q8, rows, cols).unwrap();
            let p4 = pack_weights_x4(GgmlType::Q4_0, &w_q4, rows, cols).unwrap();
            assert_eq!(p8.len(), w_q8.len());
            assert_eq!(p4.len(), w_q4.len());

            for rg in 0..rows / 4 {
                let t8 = &p8[rg * nb * 136..(rg + 1) * nb * 136];
                let t4 = &p4[rg * nb * 72..(rg + 1) * nb * 72];
                let dec8 = dot_packed4_q8_0_q8_0(t8, xs[0], nb);
                let dec4 = dot_packed4_q4_0_q8_0(t4, xs[0], nb);
                let mat8 = dot_packed4x4_q8_0_q8_0(t8, xs, nb);
                let mat4 = dot_packed4x4_q4_0_q8_0(t4, xs, nb);
                for lr in 0..4 {
                    let gr = rg * 4 + lr;
                    let ref8 = dot_q8_0_q8_0_scalar(&w_q8[gr * nb * Q8_0_BYTES..], xs[0], nb);
                    let ref4 = dot_q4_0_q8_0_scalar(&w_q4[gr * nb * Q4_0_BYTES..], xs[0], nb);
                    assert!((dec8[lr] - ref8).abs() <= 1e-4 * ref8.abs().max(1.0));
                    assert!((dec4[lr] - ref4).abs() <= 1e-4 * ref4.abs().max(1.0));
                    for tok in 0..4 {
                        let mref8 = dot_q8_0_q8_0_scalar(&w_q8[gr * nb * Q8_0_BYTES..], xs[tok], nb);
                        let mref4 = dot_q4_0_q8_0_scalar(&w_q4[gr * nb * Q4_0_BYTES..], xs[tok], nb);
                        assert!((mat8[lr][tok] - mref8).abs() <= 1e-4 * mref8.abs().max(1.0));
                        assert!((mat4[lr][tok] - mref4).abs() <= 1e-4 * mref4.abs().max(1.0));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_kernels_match_scalar() {
        let mut r = Lcg(98765);
        for nb in [1usize, 4] {
            let w8 = rand_q8_blocks(&mut r, 4 * nb);
            let w4 = rand_q4_blocks(&mut r, 4 * nb);
            let x8 = rand_q8_blocks(&mut r, nb);
            let xf: Vec<f32> = (0..nb * QK + 3).map(|_| r.f()).collect();
            let wf32: Vec<u8> = (0..4 * xf.len()).flat_map(|_| r.f().to_le_bytes()).collect();
            let wf16: Vec<u8> = (0..4 * xf.len()).flat_map(|_| f32_to_f16(r.f()).to_le_bytes()).collect();

            let s8 = dot_q8_0_q8_0_scalar(&w8, &x8, nb);
            let s4 = dot_q4_0_q8_0_scalar(&w4, &x8, nb);
            unsafe {
                let n8 = neon::dot_q8_0_q8_0(&w8, &x8, nb);
                let n4 = neon::dot_q4_0_q8_0(&w4, &x8, nb);
                assert!((n8 - s8).abs() <= 1e-4 * s8.abs().max(1.0));
                assert!((n4 - s4).abs() <= 1e-4 * s4.abs().max(1.0));

                let nf32 = neon::dot_f32_bytes(&wf32[..xf.len() * 4], &xf);
                let sf32 = dot_f32_bytes_scalar(&wf32[..xf.len() * 4], &xf);
                assert!((nf32 - sf32).abs() <= 1e-4 * sf32.abs().max(1.0));

                let nf16 = neon::dot_f16_f32(&wf16[..xf.len() * 2], &xf);
                let sf16 = dot_f16_f32_scalar(&wf16[..xf.len() * 2], &xf);
                assert!((nf16 - sf16).abs() <= 1e-4 * sf16.abs().max(1.0));
            }
            #[cfg(tinyllm_neon_dotprod)]
            if have_neon_dotprod() {
                unsafe {
                    let d8 = neon::dot_q8_0_q8_0_dp(&w8, &x8, nb);
                    let d4 = neon::dot_q4_0_q8_0_dp(&w4, &x8, nb);
                    assert!((d8 - s8).abs() <= 1e-4 * s8.abs().max(1.0));
                    assert!((d4 - s4).abs() <= 1e-4 * s4.abs().max(1.0));
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", tinyllm_avx512))]
    #[test]
    fn avxvnni_and_avx512_match_scalar() {
        let mut r = Lcg(77777);
        for nb in [1usize, 4] {
            let rows = 4usize;
            let w8 = rand_q8_blocks(&mut r, rows * nb);
            let w4 = rand_q4_blocks(&mut r, rows * nb);
            let x8 = rand_q8_blocks(&mut r, nb);
            let rb8 = nb * Q8_0_BYTES;
            let rb4 = nb * Q4_0_BYTES;
            let p8 = pack_weights_x4(GgmlType::Q8_0, &w8, rows, nb * QK).unwrap();
            let p4 = pack_weights_x4(GgmlType::Q4_0, &w4, rows, nb * QK).unwrap();

            let s4_0 = dot_q4_0_q8_0_scalar(&w4, &x8, nb);
            let ref8: [f32; 4] = std::array::from_fn(|row| dot_q8_0_q8_0_scalar(&w8[row * rb8..], &x8, nb));
            let ref4: [f32; 4] = std::array::from_fn(|row| dot_q4_0_q8_0_scalar(&w4[row * rb4..], &x8, nb));

            if have_avx_vnni() {
                unsafe {
                    assert!(
                        (avxvnni::dot_q4_0_q8_0(&w4, &x8, nb) - s4_0).abs() <= 1e-4 * s4_0.abs().max(1.0)
                    );
                    let v4 = avxvnni::dot4_q4_0_q8_0(&w4, rb4, &x8, nb);
                    let pv4 = avxvnni::dot_packed4_q4_0_q8_0(&p4, &x8, nb);
                    for row in 0..4 {
                        assert!((v4[row] - ref4[row]).abs() <= 1e-4 * ref4[row].abs().max(1.0));
                        assert!((pv4[row] - ref4[row]).abs() <= 1e-4 * ref4[row].abs().max(1.0));
                    }
                }
            }
            if have_avx512_vnni() {
                unsafe {
                    let v8 = avx512::dot4_q8_0_q8_0(&w8, rb8, &x8, nb);
                    let v4 = avx512::dot4_q4_0_q8_0(&w4, rb4, &x8, nb);
                    let pv8 = avx512::dot_packed4_q8_0_q8_0(&p8, &x8, nb);
                    let pv4 = avx512::dot_packed4_q4_0_q8_0(&p4, &x8, nb);
                    for row in 0..4 {
                        assert!((v8[row] - ref8[row]).abs() <= 1e-4 * ref8[row].abs().max(1.0));
                        assert!((v4[row] - ref4[row]).abs() <= 1e-4 * ref4[row].abs().max(1.0));
                        assert!((pv8[row] - ref8[row]).abs() <= 1e-4 * ref8[row].abs().max(1.0));
                        assert!((pv4[row] - ref4[row]).abs() <= 1e-4 * ref4[row].abs().max(1.0));
                    }
                }
            }
        }
    }
}
