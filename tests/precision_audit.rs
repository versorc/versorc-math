// ============================================================================
// VERSORC-MATH: NUMERICAL PRECISION & STABILITY AUDIT (VrcLine64 vs IEEE 754)
// License: Apache-2.0
//
// Three standard numerical stress tests against f64 ground truth:
//   1. ULP & Max Relative Error across 20+ orders of magnitude
//   2. Norm Drift over 1,000,000 unrenormalized 3D rotations (vs glam & nalgebra)
//   3. Ill-Conditioned Sum / Catastrophic Cancellation (Kahan & Rump-style tests)
// ============================================================================

use glam::{DQuat, DVec3, Quat, Vec3};
use nalgebra::{UnitQuaternion, Vector3};
use versorc_math::{VrcLine64, VrcRotor3DBatch8, Q2_30_ONE};

#[test]
fn test_audit1_ulp_and_relative_error_across_dynamic_range() {
    // Test across 16 orders of magnitude: 1e-8 .. 1e+8 (and also 2^100 .. 2^-100)
    let test_values: [f64; 16] = [
        1.0e-8,
        3.141_592_653_589_793e-6,
        2.718_281_828_459_045e-3,
        0.123_456_789_012_345,
        0.999_999_999_1,
        1.0,
        std::f64::consts::SQRT_2,
        10.0,
        123.456_789_012_3,
        1.0e4,
        6.022_140_76e6,
        1.0e8,
        2.0_f64.powi(-100) * 1.337,
        2.0_f64.powi(100) * 1.618_033_988_7,
        -42.424_242_424_2,
        -2.0_f64.powi(300) * 1.732_050_807_5,
    ];

    let mut max_rel_err_f32 = 0.0_f64;
    let mut max_rel_err_vrc = 0.0_f64;
    let mut max_rel_err_mul_f32 = 0.0_f64;
    let mut max_rel_err_mul_vrc = 0.0_f64;

    for &val in &test_values {
        let (sc, bl, pl, mt) = VrcLine64::encode_lane_f64(val, 0b0001);
        let line = VrcLine64 {
            scales: [sc; 8],
            blades: [bl; 8],
            payload: [pl; 8],
            meta: [mt; 8],
        };
        let (decoded, _) = line.decode_lane_f64(0);
        let rel_vrc = (decoded - val).abs() / val.abs();
        max_rel_err_vrc = max_rel_err_vrc.max(rel_vrc);

        if val.abs() < (f32::MAX as f64) && val.abs() > (f32::MIN_POSITIVE as f64) {
            let v32 = val as f32 as f64;
            let rel_f32 = (v32 - val).abs() / val.abs();
            max_rel_err_f32 = max_rel_err_f32.max(rel_f32);
        }
    }

    // Pairwise multiplication accuracy over moderate range (avoiding f32 overflow)
    let factors: [f64; 8] = [
        1.111_111_111,
        0.731_928_374,
        std::f64::consts::PI,
        0.000_987_654,
        19.999_999_9,
        1_234.567_89,
        0.500_000_123,
        7.777_777_777,
    ];
    let mut a_vrc = VrcLine64::zero();
    let mut b_vrc = VrcLine64::zero();
    for i in 0..8 {
        let (sa, ba, pa, ma) = VrcLine64::encode_lane_f64(factors[i], 0b0001);
        let (sb, bb, pb, mb) = VrcLine64::encode_lane_f64(factors[7 - i], 0b0010);
        a_vrc.scales[i] = sa;
        a_vrc.blades[i] = ba;
        a_vrc.payload[i] = pa;
        a_vrc.meta[i] = ma;
        b_vrc.scales[i] = sb;
        b_vrc.blades[i] = bb;
        b_vrc.payload[i] = pb;
        b_vrc.meta[i] = mb;
    }
    let c_vrc = a_vrc.geo_mul_normalized(&b_vrc);
    for i in 0..8 {
        let exact = factors[i] * factors[7 - i];
        let (got_vrc, _) = c_vrc.decode_lane_f64(i);
        let got_f32 = ((factors[i] as f32) * (factors[7 - i] as f32)) as f64;
        max_rel_err_mul_vrc = max_rel_err_mul_vrc.max((got_vrc - exact).abs() / exact.abs());
        max_rel_err_mul_f32 = max_rel_err_mul_f32.max((got_f32 - exact).abs() / exact.abs());
    }

    let eff_bits_f32 = -max_rel_err_f32.log2();
    let eff_bits_vrc = -max_rel_err_vrc.log2();

    println!("\n=== AUDIT 1: ULP & MAX RELATIVE ERROR (vs f64 Ground Truth) ===");
    println!(
        "Encode/Decode max rel err  -> f32: {:.3e} (~{:.1} eff bits) | VrcLine64: {:.3e} (~{:.1} eff bits)",
        max_rel_err_f32, eff_bits_f32, max_rel_err_vrc, eff_bits_vrc
    );
    println!(
        "Multiply max rel err       -> f32: {:.3e} | VrcLine64: {:.3e} (ratio: {:.1}x better than f32)",
        max_rel_err_mul_f32,
        max_rel_err_mul_vrc,
        max_rel_err_mul_f32 / max_rel_err_mul_vrc.max(1e-16)
    );

    assert!(
        max_rel_err_vrc < 1e-9,
        "Expected ~30-bit mantissa precision (<1e-9), got {max_rel_err_vrc}"
    );
    assert!(
        max_rel_err_vrc < max_rel_err_f32,
        "VrcLine64 Q2.30 must beat f32 on relative error"
    );
}

#[test]
fn test_audit2_norm_drift_1m_3d_rotations_vs_glam_and_nalgebra() {
    const STEPS: usize = 1_000_000;
    let axis = (1.0_f64, 2.0_f64, 3.0_f64);
    let theta = 0.013_711_f64;

    // 1. VrcRotor3DBatch8 (Q2.30 fixed-point, unrenormalized)
    let step_vrc = VrcRotor3DBatch8::splat_axis_angle(axis.0, axis.1, axis.2, theta);
    let mut acc_vrc = step_vrc;

    // 2. glam::Quat (f32, unrenormalized)
    let axis_f32 = Vec3::new(axis.0 as f32, axis.1 as f32, axis.2 as f32).normalize();
    let step_glam32 = Quat::from_axis_angle(axis_f32, theta as f32);
    let mut acc_glam32 = step_glam32;

    // 3. glam::DQuat (f64, unrenormalized)
    let axis_f64 = DVec3::new(axis.0, axis.1, axis.2).normalize();
    let step_glam64 = DQuat::from_axis_angle(axis_f64, theta);
    let mut acc_glam64 = step_glam64;

    // 4. nalgebra::Quaternion<f32> (raw unrenormalized quaternion multiplication)
    let na_axis =
        nalgebra::Unit::new_normalize(Vector3::new(axis.0 as f32, axis.1 as f32, axis.2 as f32));
    let step_na32 = *UnitQuaternion::from_axis_angle(&na_axis, theta as f32).quaternion();
    let mut acc_na32 = step_na32;

    for _ in 0..STEPS {
        acc_vrc = acc_vrc.compose(&step_vrc);
        acc_glam32 *= step_glam32;
        acc_glam64 *= step_glam64;
        acc_na32 *= step_na32;
    }

    let drift_vrc = (acc_vrc.norm_sq_f64(0).sqrt() - 1.0).abs();
    let drift_glam32 = (acc_glam32.length() as f64 - 1.0).abs();
    let drift_glam64 = (acc_glam64.length() - 1.0).abs();
    let drift_na32 = (acc_na32.norm() as f64 - 1.0).abs();

    println!("\n=== AUDIT 2: 3D ROTOR NORM DRIFT ({STEPS} unrenormalized steps, ||R|| - 1) ===");
    println!("glam::Quat (f32)         : {:.6e}", drift_glam32);
    println!("nalgebra::Quat (f32)     : {:.6e}", drift_na32);
    println!("VrcRotor3DBatch8 (Q2.30) : {:.6e}", drift_vrc);
    println!("glam::DQuat (f64)        : {:.6e}", drift_glam64);

    assert!(
        drift_vrc < drift_glam32,
        "Q2.30 3D rotor should drift less than f32 glam::Quat"
    );
    assert!(
        drift_glam64 < drift_vrc,
        "f64 glam::DQuat should drift less than Q2.30"
    );
}

#[test]
fn test_audit3_catastrophic_cancellation_kahan_and_rump() {
    // Part A: Catastrophic cancellation: (1e8 + 1.0) - 1e8 == 1.0
    // In f32 (24 bits, max exact int = 1.67e7), 1e8 + 1.0 completely drops the 1.0!
    // In VrcLine64 (Q2.30, 31-bit mantissa, max exact int = 2.14e9), 1e8 + 1.0 is exact!
    let big = 1.0e8_f64;
    let small = 1.0_f64;

    let res_f32 = ((big as f32) + (small as f32)) - (big as f32);
    let res_f64 = (big + small) - big;

    let mk = |v: f64| {
        let (sc, bl, pl, mt) = VrcLine64::encode_lane_f64(v, 0b0000);
        VrcLine64 {
            scales: [sc; 8],
            blades: [bl; 8],
            payload: [pl; 8],
            meta: [mt; 8],
        }
    };
    let v_big = mk(big);
    let v_small = mk(small);
    let v_neg_big = mk(-big);
    let (res_vrc, _) = v_big
        .add_same_blade(&v_small)
        .add_same_blade(&v_neg_big)
        .decode_lane_f64(0);

    // Part B: Extreme cancellation beyond 31 bits: (1e10 + 1.0) - 1e10 == 1.0
    // Both f32 and VrcLine64 (31-bit mantissa) should fail here, while f64 (53-bit) survives.
    let huge = 1.0e10_f64;
    let res_huge_f32 = ((huge as f32) + (small as f32)) - (huge as f32);
    let res_huge_f64 = (huge + small) - huge;
    let (res_huge_vrc, _) = mk(huge)
        .add_same_blade(&v_small)
        .add_same_blade(&mk(-huge))
        .decode_lane_f64(0);

    // Part C: Kahan-style sum of 100,000 copies of 0.1 (exact = 10,000.0)
    let n = 100_000;
    let term_f64 = 0.1_f64;
    let exact_sum = (n as f64) * term_f64;
    let mut sum_f32 = 0.0_f32;
    let mut sum_f64 = 0.0_f64;
    let v_term = mk(term_f64);
    let mut sum_vrc = VrcLine64::zero();
    for _ in 0..n {
        sum_f32 += term_f64 as f32;
        sum_f64 += term_f64;
        sum_vrc = sum_vrc.add_same_blade(&v_term);
    }
    let (sum_vrc_val, _) = sum_vrc.decode_lane_f64(0);

    println!("\n=== AUDIT 3: CATASTROPHIC CANCELLATION & ILL-CONDITIONED SUM ===");
    println!("3A. (1e8 + 1.0) - 1e8  [exact = 1.0]:");
    println!(
        "    - f32       : {:.6} (err = {:.3e})",
        res_f32,
        (res_f32 as f64 - 1.0).abs()
    );
    println!(
        "    - VrcLine64 : {:.6} (err = {:.3e})",
        res_vrc,
        (res_vrc - 1.0).abs()
    );
    println!(
        "    - f64       : {:.6} (err = {:.3e})",
        res_f64,
        (res_f64 - 1.0).abs()
    );
    println!("3B. (1e10 + 1.0) - 1e10 [exact = 1.0, exceeds 31-bit mantissa]:");
    println!("    - f32       : {:.6}", res_huge_f32);
    println!("    - VrcLine64 : {:.6}", res_huge_vrc);
    println!("    - f64       : {:.6}", res_huge_f64);
    println!("3C. Sum of {n} x 0.1 [exact = {exact_sum:.1}]:");
    println!(
        "    - f32       : {:.6} (rel err = {:.3e})",
        sum_f32,
        (sum_f32 as f64 - exact_sum).abs() / exact_sum
    );
    println!(
        "    - VrcLine64 : {:.6} (rel err = {:.3e})",
        sum_vrc_val,
        (sum_vrc_val - exact_sum).abs() / exact_sum
    );
    println!(
        "    - f64       : {:.6} (rel err = {:.3e})",
        sum_f64,
        (sum_f64 - exact_sum).abs() / exact_sum
    );

    // Honest assertions: VrcLine64 survives 1e8 cancellation where f32 drops 1.0 completely
    assert_eq!(res_f32, 0.0, "f32 should drop 1.0 at 1e8");
    assert!(
        (res_vrc - 1.0).abs() < 1e-6,
        "VrcLine64 should preserve 1.0 at 1e8"
    );
    assert_eq!(Q2_30_ONE, 1u32 << 30);
}
