fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let Ok(out) = std::process::Command::new(rustc).arg("--version").output() else {
        return;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    let mut parts = s.split_whitespace().nth(1).unwrap_or("").split('.');
    let major: u32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    let minor: u32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);

    // Emit check-cfg only on Cargo/rustc >= 1.80 so MSRV 1.75 builds warning-free.
    if (major, minor) >= (1, 80) {
        println!("cargo:rustc-check-cfg=cfg(tinyllm_avx512)");
        println!("cargo:rustc-check-cfg=cfg(tinyllm_neon_dotprod)");
    }
    if (major, minor) >= (1, 89) {
        println!("cargo:rustc-cfg=tinyllm_avx512");
    }
    if (major, minor) >= (1, 98) {
        println!("cargo:rustc-cfg=tinyllm_neon_dotprod");
    }
}
