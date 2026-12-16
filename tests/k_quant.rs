//! K-quant dequantization validation against gguf.quants.dequantize (ground truth).
//! Vectors are hand-crafted ggml-layout blocks produced by tools/make_k_quant_vectors.py.

use tinyllm::gguf::GgmlType;
use tinyllm::quant::dequantize_row;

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
