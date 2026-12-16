//! K-quant dequantization validation against gguf.quants.dequantize (ground truth).
//! Vectors are hand-crafted ggml-layout blocks produced by tools/make_k_quant_vectors.py.

use tinyllm::gguf::GgmlType;
use tinyllm::quant::{
    dequantize_row, dot_q2_k_q8_k, dot_q3_k_q8_k, dot_q4_k_q8_k, dot_q5_k_q8_k, dot_q6_k_q8_k, quantize_q8_k,
    Q8_K_BYTES, QK_K,
};

include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/k_quant_vectors.rs"));

fn ty_from_id(id: u32) -> GgmlType {
    match id {
        10 => GgmlType::Q2_K,
        11 => GgmlType::Q3_K,
        12 => GgmlType::Q4_K,
        13 => GgmlType::Q5_K,
        14 => GgmlType::Q6_K,
        _ => panic!("unsupported test type id {id}"),
    }
}

#[test]
fn k_quant_dequant_matches_gguf() {
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for v in K_QUANT_VECTORS {
        let ty = ty_from_id(v.ty);
        let n = v.expected.len();
        assert_eq!(n % tinyllm::quant::QK_K, 0, "{}/{} not a multiple of QK_K", v.name, v.kind);
        let mut out = vec![0.0f32; n];
        dequantize_row(ty, v.quant, n, &mut out);
        for (i, (got, exp)) in out.iter().zip(v.expected.iter()).enumerate() {
            let diff = (got - exp).abs();
            max_abs = max_abs.max(diff);
            if *exp != 0.0 {
                max_rel = max_rel.max(diff / exp.abs());
            }
            assert!(
                diff <= 1e-3,
                "{}/{}[{}] elem {i}: got {got:.6e} expected {exp:.6e} (diff {diff:.6e})",
                v.name,
                v.kind,
                i
            );
        }
    }
    println!(
        "k_quant_dequant_matches_gguf: {} vectors, max_abs={max_abs:.3e} max_rel={max_rel:.3e}",
        K_QUANT_VECTORS.len()
    );
}

#[test]
fn k_quant_dot_matches_dequantized_reference() {
    let n = QK_K;
    let act: Vec<f32> = (0..n).map(|i| ((i * 37) % 101) as f32 * 0.05 - 2.5).collect();
    let mut act_q8k = vec![0u8; Q8_K_BYTES];
    quantize_q8_k(&act, &mut act_q8k);
    let mut act_deq = vec![0.0f32; n];
    dequantize_row(GgmlType::Q8_K, &act_q8k, n, &mut act_deq);

    for v in K_QUANT_VECTORS {
        let ty = ty_from_id(v.ty);
        let want: f32 = v.expected.iter().zip(&act_deq).map(|(w, x)| w * x).sum();
        let got = match ty {
            GgmlType::Q2_K => dot_q2_k_q8_k(v.quant, &act_q8k, 1),
            GgmlType::Q3_K => dot_q3_k_q8_k(v.quant, &act_q8k, 1),
            GgmlType::Q4_K => dot_q4_k_q8_k(v.quant, &act_q8k, 1),
            GgmlType::Q5_K => dot_q5_k_q8_k(v.quant, &act_q8k, 1),
            GgmlType::Q6_K => dot_q6_k_q8_k(v.quant, &act_q8k, 1),
            _ => unreachable!(),
        };
        let tol = 1e-3 * want.abs().max(1.0);
        assert!((got - want).abs() <= tol, "{}/{}: got {got:.6e} want {want:.6e}", v.name, v.kind);
    }
}
