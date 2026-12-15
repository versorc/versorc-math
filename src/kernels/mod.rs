// ============================================================================
// VERSORC-MATH: SPECIALIZED HARDWARE COMPUTE KERNELS
// License: Apache-2.0
//
// High-performance hardware kernels designed around Data-Oriented Design (DOD):
// - clifford_3bit_avx2: AVX2 8-way vpermps + vpsrlvd vectorized dot product for Clifford 3-bit.
// - vrc_line64 / vrc_line64_ops: 64-byte L1 SoA Q2.30 + SWAR Clifford kernel & operator catalog.
// - vrc_subkernels: 64-byte Block-Floating-Point (`VrcBlock64`) and 448-bit super-accumulator (`VrcQuire64`).
// ============================================================================

pub mod clifford_3bit_avx2;
pub mod vrc_line64;
pub mod vrc_line64_ops;
pub mod vrc_subkernels;

pub use clifford_3bit_avx2::{
    dot_clifford_3bit_cache_line_auto, dot_clifford_3bit_cache_line_avx2,
    dot_clifford_3bit_word_auto, dot_clifford_3bit_word_avx2, matvec_clifford_3bit_auto,
    matvec_clifford_3bit_avx2, matvec_clifford_3bit_bytes_prerotated_auto,
    matvec_clifford_3bit_bytes_prerotated_avx2, matvec_clifford_3bit_prerotated_auto,
    matvec_clifford_3bit_prerotated_avx2, matvec_clifford_3bit_with_scratch_auto,
    matvec_clifford_3bit_with_scratch_avx2,
};
pub use vrc_line64::{
    VrcLine64, VrcRotor2DBatch8, VrcRotor3DBatch8, VrcUnitBlade64, VrcVec3Batch8, Q2_30_HALF,
    Q2_30_ONE, VRC_META_ANOMALY_MASK, VRC_META_NORM_DRIFT_WARN, VRC_META_PRECISION_DROP,
    VRC_META_SATURATED, VRC_META_UNIT, VRC_META_ZERO,
};
pub use vrc_line64_ops::VRC_META_DOMAIN_ERR;
pub use vrc_subkernels::{VrcBlock64, VrcQuire64};

/// Returns `true` if the host CPU supports AVX2 integer/float vector instructions at runtime.
#[inline]
pub fn cpu_supports_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the host CPU supports both AVX2 and FMA instructions at runtime.
#[inline]
pub fn cpu_supports_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
