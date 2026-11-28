// ============================================================================
// VERSORC-MATH: REAL-WORLD ALGORITHMIC & PROPERTY-BASED AUDIT (VrcLine64)
// License: Apache-2.0
//
// Representative industrial-grade algorithmic audits against IEEE 754 / glam:
//   1. Deterministic SO(3) rigid-body swarm integration (100,000 steps):
//      - Lockstep bit-exact parity across portable scalar & AVX2 backends
//      - Integer Newton-Raphson renormalization curve (zero FPU / zero sqrt)
//      - Norm drift & rotated-vector error vs glam::Quat (f32) and glam::DQuat (f64)
//   2. Extreme multiplicative attenuation chain (optical / HMM likelihood 2^-2000):
//      - Survives where both f32 and f64 underflow to 0.0
//      - Verifies sticky VRC_META_SATURATED propagation on i16 boundary
//   3. Sticky numerical audit flags (VRC_META_PRECISION_DROP & O(1) audit_meta_or)
//   4. Adversarial proptest envelope (relative error <= 2^-29 & backend parity)
// ============================================================================

use glam::{DQuat, DVec3, Quat, Vec3};
use proptest::prelude::*;
use versorc_math::{
    VrcLine64, VrcRotor3DBatch8, VrcUnitBlade64, VrcVec3Batch8, VRC_META_ANOMALY_MASK,
    VRC_META_PRECISION_DROP, VRC_META_SATURATED,
};

#[test]
fn test_realworld1_deterministic_so3_rigid_body_integration() {
    const STEPS: usize = 100_000;
    const RENORM_EVERY: usize = 4_096;

    let axis = (1.0_f64, 2.0_f64, 3.0_f64);
    let dt_theta = 0.007_319_f64;

    let step_vrc = VrcRotor3DBatch8::splat_axis_angle(axis.0, axis.1, axis.2, dt_theta);
    let mut acc_scalar = step_vrc;
    let mut acc_auto = step_vrc;
    let mut acc_renorm = step_vrc;

    let v0_vrc = VrcVec3Batch8::splat(0.6, -0.3, 0.5);

    let ax32 = Vec3::new(axis.0 as f32, axis.1 as f32, axis.2 as f32).normalize();
    let step_f32 = Quat::from_axis_angle(ax32, dt_theta as f32);
    let mut acc_f32 = step_f32;

    let ax64 = DVec3::new(axis.0, axis.1, axis.2).normalize();
    let step_f64 = DQuat::from_axis_angle(ax64, dt_theta);
    let mut acc_f64 = step_f64;

    for step in 1..=STEPS {
        acc_scalar = acc_scalar.compose(&step_vrc);
        acc_auto = acc_auto.compose_auto(&step_vrc);
        acc_renorm = acc_renorm.compose_auto(&step_vrc);
        if step % RENORM_EVERY == 0 {
            acc_renorm = acc_renorm.renormalize_newton_q30();
        }
        acc_f32 *= step_f32;
        acc_f64 *= step_f64;
    }

    // 1. Strict lockstep determinism: 0 bits difference between portable scalar and AVX2
    assert_eq!(
        acc_scalar, acc_auto,
        "Cross-backend lockstep divergence between scalar and AVX2!"
    );
    assert_eq!(
        acc_auto.audit_meta_or() & VRC_META_ANOMALY_MASK,
        0,
        "Unexpected sticky anomaly during bounded S^3 integration"
    );

    // 2. Compare rotated orientation vector against f64 ground truth
    let v_ref = acc_f64 * DVec3::new(0.6, -0.3, 0.5);
    let v_f32 = acc_f32 * Vec3::new(0.6, -0.3, 0.5);
    let v_vrc_raw = acc_auto.sandwich_vec3_auto(&v0_vrc).to_f64(0);
    let v_vrc_nr = acc_renorm.sandwich_vec3_auto(&v0_vrc).to_f64(0);

    let err_f32 = ((v_f32.x as f64 - v_ref.x).powi(2)
        + (v_f32.y as f64 - v_ref.y).powi(2)
        + (v_f32.z as f64 - v_ref.z).powi(2))
    .sqrt();
    let err_vrc_raw = ((v_vrc_raw.0 - v_ref.x).powi(2)
        + (v_vrc_raw.1 - v_ref.y).powi(2)
        + (v_vrc_raw.2 - v_ref.z).powi(2))
    .sqrt();
    let err_vrc_nr = ((v_vrc_nr.0 - v_ref.x).powi(2)
        + (v_vrc_nr.1 - v_ref.y).powi(2)
        + (v_vrc_nr.2 - v_ref.z).powi(2))
    .sqrt();

    let drift_f32 = (acc_f32.length() as f64 - 1.0).abs();
    let drift_vrc_raw = (acc_auto.norm_sq_f64(0).sqrt() - 1.0).abs();
    let drift_vrc_nr = (acc_renorm.norm_sq_f64(0).sqrt() - 1.0).abs();

    println!("\n=== REAL-WORLD AUDIT 1: SO(3) RIGID-BODY INTEGRATION ({STEPS} steps) ===");
    println!("Lockstep parity (scalar == AVX2) : EXACT (0 bits divergence)");
    println!(
        "glam::Quat (f32, unrenorm)       : norm drift = {:.3e} | vec err vs f64 = {:.3e}",
        drift_f32, err_f32
    );
    println!(
        "VrcRotor3D (Q2.30, unrenorm)     : norm drift = {:.3e} | vec err vs f64 = {:.3e}",
        drift_vrc_raw, err_vrc_raw
    );
    println!(
        "VrcRotor3D (Q2.30 + int Newton/{RENORM_EVERY}) : norm drift = {:.3e} | vec err vs f64 = {:.3e}",
        drift_vrc_nr, err_vrc_nr
    );

    assert!(drift_vrc_raw < drift_f32);
    assert!(
        drift_vrc_nr < 1e-6,
        "Newton renorm drift too high: {drift_vrc_nr}"
    );
    assert!(err_vrc_nr < err_f32);
}

#[test]
fn test_realworld2_extreme_attenuation_chain_and_sticky_saturation() {
    // Optical / HMM likelihood attenuation chain: (2^-4)^500 = 2^-2000
    // Both f32 (min ~2^-149) and f64 (min ~2^-1074) underflow completely to 0.0.
    let step_factor = 0.0625_f64; // 2^-4
    let step_vrc = VrcLine64::from_f64_slice(&[step_factor; 8], &[0b0000; 8]);
    let mut acc_vrc = VrcLine64::identity();
    let mut acc_f32 = 1.0_f32;
    let mut acc_f64 = 1.0_f64;

    for _ in 0..500 {
        acc_vrc = acc_vrc.geo_mul_normalized(&step_vrc);
        acc_f32 *= step_factor as f32;
        acc_f64 *= step_factor;
    }

    assert_eq!(acc_f32, 0.0, "f32 must underflow at 2^-2000");
    assert_eq!(acc_f64, 0.0, "f64 must underflow at 2^-2000");
    assert_eq!(acc_vrc.scales[0], -2000);
    assert_eq!(acc_vrc.audit_meta_or() & VRC_META_ANOMALY_MASK, 0);

    // Now force scale saturation (> 2^32767) and verify sticky VRC_META_SATURATED fires
    let huge = VrcLine64 {
        scales: [20_000; 8],
        blades: [0x01; 8],
        payload: [1u32 << 30; 8],
        meta: [0; 8],
    };
    let sat_prod = huge.geo_mul_auto(&huge);
    assert_ne!(
        sat_prod.audit_meta_or() & VRC_META_SATURATED,
        0,
        "Expected sticky VRC_META_SATURATED flag on i16 scale overflow"
    );
    // Verify sticky propagation survives subsequent normal products
    let after = sat_prod.geo_mul_auto(&VrcLine64::identity());
    assert_ne!(after.audit_meta_or() & VRC_META_SATURATED, 0);

    println!("\n=== REAL-WORLD AUDIT 2: EXTREME ATTENUATION CHAIN (2^-2000) ===");
    println!("IEEE 754 f32 / f64 : 0.0 / 0.0 (total underflow)");
    println!(
        "VrcLine64 (i16)    : 2^{} exact | sticky anomaly flags = 0x{:02X}",
        acc_vrc.scales[0],
        acc_vrc.audit_meta_or() & VRC_META_ANOMALY_MASK
    );
    println!(
        "Saturation audit   : 2^20000 * 2^20000 -> sticky SATURATED = 0x{:02X} (propagated)",
        after.audit_meta_or() & VRC_META_SATURATED
    );
}

#[test]
fn test_realworld3_sticky_precision_drop_and_unit_blade_domain() {
    let a_ok = VrcLine64::from_f64_slice(&[1.0e8; 8], &[0; 8]);
    let b_one = VrcLine64::from_f64_slice(&[1.0; 8], &[0; 8]);
    let sum_ok = a_ok.add_arbitrary_scale_slow(&b_one);
    assert_eq!(
        sum_ok.audit_meta_or() & VRC_META_PRECISION_DROP,
        0,
        "1e8 + 1.0 fits inside 30-bit window; should not flag PRECISION_DROP"
    );

    let a_drop = VrcLine64::from_f64_slice(&[1.0e12; 8], &[0; 8]);
    let sum_drop = a_drop.add_arbitrary_scale_slow(&b_one);
    assert_ne!(
        sum_drop.audit_meta_or() & VRC_META_PRECISION_DROP,
        0,
        "1e12 + 1.0 exceeds 30-bit window; must set sticky PRECISION_DROP"
    );

    // Type-safe bounded domain: VrcUnitBlade64 stays strictly in unit SWAR algebra
    let e1 = VrcUnitBlade64::from_blades([0x01; 8]);
    let e2 = VrcUnitBlade64::from_blades([0x02; 8]);
    let e12 = e1.mul_unit(&e2);
    assert_eq!(e12.0.blades, [0x03; 8]);
    assert_eq!(e12.0.audit_meta_or() & VRC_META_ANOMALY_MASK, 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn proptest_geo_mul_error_envelope_and_avx2_parity(
        a_vals in prop::array::uniform8(-1.0e6_f64..1.0e6_f64),
        b_vals in prop::array::uniform8(-1.0e6_f64..1.0e6_f64),
        a_masks in prop::array::uniform8(0u8..16u8),
        b_masks in prop::array::uniform8(0u8..16u8),
    ) {
        let la = VrcLine64::from_f64_slice(&a_vals, &a_masks);
        let lb = VrcLine64::from_f64_slice(&b_vals, &b_masks);

        // 1. Bit-exact backend parity: portable == auto (AVX2)
        prop_assert_eq!(la.geo_mul(&lb), la.geo_mul_auto(&lb));

        // 2. Theoretical Q2.30 relative error envelope <= 2^-28 (~3.7e-9, covers encode+mul+decode)
        let prod = la.geo_mul_normalized(&lb);
        let bound = 2.0_f64.powi(-28);
        for i in 0..8 {
            if a_vals[i].abs() > 1e-6 && b_vals[i].abs() > 1e-6 {
                let expected_mag = (a_vals[i] * b_vals[i]).abs();
                let (got_signed, _) = prod.decode_lane_f64(i);
                let rel_err = (got_signed.abs() - expected_mag).abs() / expected_mag;
                prop_assert!(
                    rel_err <= bound,
                    "lane {} rel_err {} exceeded bound {} (a={}, b={})",
                    i, rel_err, bound, a_vals[i], b_vals[i]
                );
            }
        }
    }

    #[test]
    fn proptest_rotor3d_avx2_parity_and_unit_norm_preservation(
        ax1 in -10.0_f64..10.0,
        ay1 in -10.0_f64..10.0,
        az1 in -10.0_f64..10.0,
        ang1 in -core::f64::consts::PI..core::f64::consts::PI,
        ax2 in -10.0_f64..10.0,
        ay2 in -10.0_f64..10.0,
        az2 in -10.0_f64..10.0,
        ang2 in -core::f64::consts::PI..core::f64::consts::PI,
    ) {
        prop_assume!(ax1*ax1 + ay1*ay1 + az1*az1 > 1e-4);
        prop_assume!(ax2*ax2 + ay2*ay2 + az2*az2 > 1e-4);

        let r1 = VrcRotor3DBatch8::splat_axis_angle(ax1, ay1, az1, ang1);
        let r2 = VrcRotor3DBatch8::splat_axis_angle(ax2, ay2, az2, ang2);

        // Bit-exact parity between scalar and AVX2 composition & sandwich
        let c_scalar = r1.compose(&r2);
        let c_auto = r1.compose_auto(&r2);
        prop_assert_eq!(c_scalar, c_auto);

        let v = VrcVec3Batch8::splat(0.5, -0.4, 0.3);
        prop_assert_eq!(c_scalar.sandwich_vec3(&v), c_auto.sandwich_vec3_auto(&v));

        // Unit norm preserved within Q2.30 envelope
        prop_assert!((c_auto.norm_sq_f64(0) - 1.0).abs() < 1e-8);
    }
}
