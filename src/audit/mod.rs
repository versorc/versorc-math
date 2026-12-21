// ============================================================================
// VERSORC-MATH: ROTOR BASIS NUMERICAL & PERFORMANCE AUDIT SUITE
// License: Apache-2.0
// ============================================================================

pub mod generators;
pub mod gpu;
pub mod metrics;
pub mod oracle;

pub use gpu::{run_universal_gpu_audit, GpuAuditCheck, GpuAuditConfig, GpuAuditSummary};
pub use metrics::{run_rotor_basis_audit, AuditReport};
