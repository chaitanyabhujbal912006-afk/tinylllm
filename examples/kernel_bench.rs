//! Micro-benchmark for the matrix-vector kernels.
//!
//!     cargo run --release --example kernel_bench
use std::time::Instant;
use tinyllm::gguf::GgmlType;
use tinyllm::ops::{matvec, Act, WeightView};
use tinyllm::quant::{f32_to_f16, kernel_name};

fn main() {
    let (rows, cols) = (2048usize, 768usize);
    let mut rng = 12345u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as u32
    };
    let mut q8 = Vec::new();
    let mut q4 = Vec::new();
    for _ in 0..rows {
        for _ in 0..cols / 32 {
            q8.extend(f32_to_f16(0.01).to_le_bytes());
            q8.extend((0..32).map(|_| next() as u8));
            q4.extend(f32_to_f16(0.01).to_le_bytes());
            q4.extend((0..16).map(|_| next() as u8));
        }
    }
    let mut act = Act::new(cols);
    let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 - 8.0).collect();
    act.set(&x);
    let mut out = vec![0f32; rows];
    println!("kernels: {}  threads: {}", kernel_name(), rayon::current_num_threads());
    for (name, ty, data) in [("Q8_0", GgmlType::Q8_0, &q8), ("Q4_0", GgmlType::Q4_0, &q4)] {
        let w = WeightView { ty, data, rows, cols };
        for _ in 0..20 {
            matvec(&mut out, &w, &act);
        }
        let iters = 400;
        let t = Instant::now();
        for _ in 0..iters {
            matvec(&mut out, &w, &act);
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            "{name}: {:.1} us per {rows}x{cols} matvec | {:.2} GB/s of weights | {:.2} GMAC/s",
            dt * 1e6,
            data.len() as f64 / dt / 1e9,
            (rows * cols) as f64 / dt / 1e9
        );
    }
    let t = Instant::now();
    for _ in 0..20000 {
        act.set(&x);
    }
    println!("activation quantize ({cols} elems): {:.2} us", t.elapsed().as_secs_f64() / 20000.0 * 1e6);
}
