// ============================================================================
// INTEGRATION TEST: HARDENED RUST GPU/CPU-SIMD AUDIT MIRROR
// License: Apache-2.0
// ============================================================================

#![cfg(feature = "audit")]

use versorc_math::audit::{run_universal_gpu_audit, GpuAuditConfig};

#[test]
fn test_rust_universal_gpu_audit_mirror() {
    let cfg = GpuAuditConfig {
        seed: 2026,
        n_random: 67,
        soak_iters: 256,
        run_nvrtc_parity: true,
        run_vram_soak: true,
        abs_tol: 1e-4,
        rel_tol: 1e-5,
    };
    let summary = run_universal_gpu_audit(&cfg);
    println!(
        "Rust GPU audit: {}/{} passed, nvrtc_launched={}, vram_delta_bytes={:?}, skipped={:?}",
        summary.passed_count(),
        summary.checks.len(),
        summary.nvrtc_kernels_launched,
        summary.vram_delta_bytes,
        summary.skipped
    );
    for c in summary.checks.iter().filter(|c| !c.passed) {
        eprintln!(
            "FAIL [{}] {} ({}): max_abs={:.2e} max_rel={:.2e} {}",
            c.suite, c.kernel, c.backend, c.max_abs, c.max_rel, c.detail
        );
    }
    assert!(
        summary.passed(),
        "Rust GPU audit had {} failure(s)",
        summary.failed_count()
    );
}
