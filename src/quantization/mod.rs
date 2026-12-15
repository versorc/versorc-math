// ============================================================================
// VERSORC-MATH: CLIFFORD GEOMETRIC QUANTIZATION MODULE
// License: Apache-2.0
// ============================================================================

pub mod clifford_3bit;
pub mod clifford_3bit_g64;
pub mod clifford_4bit_dp4a;
pub mod e8_dp4a;
pub mod turboquant;

pub use clifford_3bit::{
    bf16_to_f32, compute_lloyd_max_1d, compute_symmetric_lloyd_max_3bit, f32_to_bf16,
    Clifford3BitCacheLine64, Clifford3BitTensor, Clifford3BitWord64, LLOYD_MAX_3BIT_BOUNDS,
    LLOYD_MAX_3BIT_CENTROIDS,
};
pub use clifford_3bit_g64::{
    matvec_clifford3_g64_bytes_prerotated, Clifford3G64Pair128, CLIFFORD3_G64_PAIR_BYTES,
    CLIFFORD3_G64_PAIR_U32S, CLIFFORD3_G64_PAIR_WEIGHTS,
};
pub use clifford_4bit_dp4a::{
    dot_row_clifford4_dp4a_prepared, f16_to_f32, f32_to_f16,
    matvec_clifford4_dp4a_bytes_prerotated, matvec_clifford4_dp4a_prepared, Clifford4Dp4aPair128,
    PreparedClifford4Input, CLIFFORD4_DP4A_GROUP_SIZE, CLIFFORD4_DP4A_PAIR_BYTES,
    CLIFFORD4_DP4A_PAIR_U32S, CLIFFORD4_DP4A_PAIR_WEIGHTS,
};
pub use e8_dp4a::{
    dot_row_e8_dp4a_prepared, matvec_e8_dp4a_bytes_prerotated, matvec_e8_dp4a_prepared,
    swar_unpack_e8_i8x4, E8Dp4aPair128, E8_DP4A_GROUP_SIZE, E8_DP4A_PAIR_BYTES, E8_DP4A_PAIR_U32S,
    E8_DP4A_PAIR_WEIGHTS,
};
pub use turboquant::{
    KvQ8Block64, TurboQuantBlock32, TurboQuantBlock64, TurboQuantCacheLine64, TurboQuantTensor,
    KV_Q8_64_BYTES, KV_Q8_64_ELEMS, KV_Q8_64_U32S, TURBOQUANT64_BYTES, TURBOQUANT64_ELEMS,
    TURBOQUANT64_U32S,
};
