// ============================================================================
// VERSORC-MATH: O(N) BLOCK-SPARSE NIKLASSON SP2 SPECTRAL PURIFICATION
// License: Apache-2.0
// ============================================================================

pub mod bcsr;
#[allow(clippy::module_inception)]
pub mod sp2;

pub use bcsr::{
    accum_block_add_auto, accum_block_sub_auto, process_row_gustavson_auto, AlignedVec64,
    BcsrBlockMatrix, BcsrSp2Workspace,
};
pub use sp2::{
    gershgorin_bounds, gershgorin_bounds_par, solve_sp2_bcsr, solve_sp2_bcsr_with_workspace,
    sp2_purify_bcsr, sp2_purify_bcsr_into, Sp2Config, Sp2Diagnostics, Sp2Result,
};
