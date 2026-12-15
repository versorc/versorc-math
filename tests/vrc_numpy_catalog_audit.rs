// ============================================================================
// VERSORC-MATH: NUMPY-STYLE OPERATOR CATALOG PARITY & PRECISION AUDIT
// License: Apache-2.0
//
// Audits every operator in `vrc_line64_ops.rs` against `f64` ground truth and
// IEEE 754 `f32`, reporting max relative/absolute error and verifying sticky
// domain/saturation flags on extreme inputs (2^2000, div-by-zero, sqrt(-1)).
// ============================================================================

use versorc_math::{VrcLine64, VRC_META_DOMAIN_ERR, VRC_META_ZERO};

fn max_rel_err_pair(got: &[f64; 8], exact: &[f64; 8]) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..8 {
        let denom = exact[i].abs().max(1.0e-12);
        let err = (got[i] - exact[i]).abs() / denom;
        m = m.max(err);
    }
    m
}

fn f32_ref_err(got32: &[f32; 8], exact: &[f64; 8]) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..8 {
        let denom = exact[i].abs().max(1.0e-12);
        let err = (got32[i] as f64 - exact[i]).abs() / denom;
        m = m.max(err);
    }
    m
}

#[test]
fn test_numpy_catalog_parity_and_precision_vs_ieee754() {
    let pos_a: [f64; 8] = [
        0.125,
        0.5,
        1.0,
        std::f64::consts::SQRT_2,
        std::f64::consts::E,
        10.0,
        123.456,
        1024.5,
    ];
    let pos_b: [f64; 8] = [
        2.0,
        0.75,
        std::f64::consts::PI,
        0.333_333_3,
        5.5,
        0.2,
        7.89,
        16.0,
    ];
    let signed_a: [f64; 8] = [-3.0, -1.25, -0.4, 0.0, 0.35, 1.1, 2.2, 4.5];
    let angles: [f64; 8] = [
        -2.7,
        -1.5,
        -0.7,
        0.0,
        0.37,
        std::f64::consts::FRAC_PI_3,
        2.5,
        5.9,
    ];
    let masks = [0u8; 8];

    let va = VrcLine64::from_f64_slice(&pos_a, &masks);
    let vb = VrcLine64::from_f64_slice(&pos_b, &masks);
    let vs = VrcLine64::from_f64_slice(&signed_a, &masks);
    let vang = VrcLine64::from_f64_slice(&angles, &masks);

    println!("\n=== VrcLine64 NUMPY-STYLE CATALOG: PRECISION AUDIT (vs f64 Ground Truth) ===");
    println!(
        "{:<24} | {:>14} | {:>14} | {:>10}",
        "Operator", "VrcLine64 err", "IEEE f32 err", "Status"
    );
    println!("{:-<24}-+-{:-<14}-+-{:-<14}-+-{:-<10}", "", "", "", "");

    let report = |name: &str, vrc_err: f64, f32_err: f64, tol: f64| {
        let status = if vrc_err <= tol { "PASS" } else { "FAIL" };
        println!(
            "{:<24} | {:>14.3e} | {:>14.3e} | {:>10}",
            name, vrc_err, f32_err, status
        );
        assert!(
            vrc_err <= tol,
            "{name} exceeded tolerance {tol}: got {vrc_err}"
        );
    };

    // 1. SWAR bit shortcuts
    let neg_exact = signed_a.map(|x| -x);
    let neg_f32 = signed_a.map(|x| -(x as f32));
    report(
        "neg (-x) [SWAR]",
        max_rel_err_pair(&vs.neg().to_f64_array(), &neg_exact),
        f32_ref_err(&neg_f32, &neg_exact),
        1e-8,
    );

    let abs_exact = signed_a.map(|x| x.abs());
    let abs_f32 = signed_a.map(|x| (x as f32).abs());
    report(
        "abs (|x|) [SWAR]",
        max_rel_err_pair(&vs.abs().to_f64_array(), &abs_exact),
        f32_ref_err(&abs_f32, &abs_exact),
        1e-8,
    );

    let cs_exact = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| pos_a[i].copysign(signed_a[i]));
    let cs_f32 = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| (pos_a[i] as f32).copysign(signed_a[i] as f32));
    report(
        "copysign [SWAR]",
        max_rel_err_pair(&va.copysign(&vs).to_f64_array(), &cs_exact),
        f32_ref_err(&cs_f32, &cs_exact),
        1e-8,
    );

    let sgn_exact = signed_a.map(|x| if x == 0.0 { 0.0 } else { x.signum() });
    let sgn_f32 = signed_a.map(|x| {
        if x == 0.0 {
            0.0f32
        } else {
            (x as f32).signum()
        }
    });
    report(
        "sign(x)",
        max_rel_err_pair(&vs.sign().to_f64_array(), &sgn_exact),
        f32_ref_err(&sgn_f32, &sgn_exact),
        1e-9,
    );

    let ld_exact = pos_a.map(|x| x * 8.0);
    let ld_f32 = pos_a.map(|x| (x as f32) * 8.0);
    report(
        "scale_pow2 (x * 2^3)",
        max_rel_err_pair(&va.scale_pow2(3).to_f64_array(), &ld_exact),
        f32_ref_err(&ld_f32, &ld_exact),
        1e-8,
    );

    // 2. Arithmetic, reciprocal, div, FMA
    let sq_exact = pos_a.map(|x| x * x);
    let sq_f32 = pos_a.map(|x| (x as f32) * (x as f32));
    report(
        "square (x^2)",
        max_rel_err_pair(&va.square().to_f64_array(), &sq_exact),
        f32_ref_err(&sq_f32, &sq_exact),
        1e-8,
    );

    let rec_exact = pos_a.map(|x| 1.0 / x);
    let rec_f32 = pos_a.map(|x| 1.0f32 / (x as f32));
    report(
        "reciprocal (1/x)",
        max_rel_err_pair(&va.reciprocal().to_f64_array(), &rec_exact),
        f32_ref_err(&rec_f32, &rec_exact),
        1e-8,
    );

    let div_exact = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| pos_a[i] / pos_b[i]);
    let div_f32 = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| (pos_a[i] as f32) / (pos_b[i] as f32));
    report(
        "div (a / b)",
        max_rel_err_pair(&va.div(&vb).to_f64_array(), &div_exact),
        f32_ref_err(&div_f32, &div_exact),
        1e-8,
    );

    let fma_exact = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| pos_a[i] * pos_b[i] + signed_a[i]);
    let fma_f32 = [0, 1, 2, 3, 4, 5, 6, 7]
        .map(|i| (pos_a[i] as f32).mul_add(pos_b[i] as f32, signed_a[i] as f32));
    report(
        "fma_slow (a*b + c)",
        max_rel_err_pair(&va.fma_slow(&vb, &vs).to_f64_array(), &fma_exact),
        f32_ref_err(&fma_f32, &fma_exact),
        1e-8,
    );

    // 3. Roots, logs, exponentials
    let sqrt_exact = pos_a.map(|x| x.sqrt());
    let sqrt_f32 = pos_a.map(|x| (x as f32).sqrt());
    report(
        "sqrt(x) [isqrt]",
        max_rel_err_pair(&va.sqrt().to_f64_array(), &sqrt_exact),
        f32_ref_err(&sqrt_f32, &sqrt_exact),
        1e-8,
    );

    let rsqrt_exact = pos_a.map(|x| 1.0 / x.sqrt());
    let rsqrt_f32 = pos_a.map(|x| 1.0f32 / (x as f32).sqrt());
    report(
        "rsqrt(x) [1/sqrt]",
        max_rel_err_pair(&va.rsqrt().to_f64_array(), &rsqrt_exact),
        f32_ref_err(&rsqrt_f32, &rsqrt_exact),
        1e-8,
    );

    let log2_exact = pos_a.map(|x| x.log2());
    let log2_f32 = pos_a.map(|x| (x as f32).log2());
    report(
        "log2(x) [scale+poly]",
        max_rel_err_pair(&va.log2().to_f64_array(), &log2_exact),
        f32_ref_err(&log2_f32, &log2_exact),
        5e-8,
    );

    let ln_exact = pos_a.map(|x| x.ln());
    let ln_f32 = pos_a.map(|x| (x as f32).ln());
    report(
        "ln(x) [scale+poly]",
        max_rel_err_pair(&va.ln().to_f64_array(), &ln_exact),
        f32_ref_err(&ln_f32, &ln_exact),
        5e-8,
    );

    let exp2_exact = signed_a.map(|x| x.exp2());
    let exp2_f32 = signed_a.map(|x| (x as f32).exp2());
    report(
        "exp2(x) [2^k * poly]",
        max_rel_err_pair(&vs.exp2().to_f64_array(), &exp2_exact),
        f32_ref_err(&exp2_f32, &exp2_exact),
        5e-8,
    );

    let exp_exact = signed_a.map(|x| x.exp());
    let exp_f32 = signed_a.map(|x| (x as f32).exp());
    report(
        "exp(x)",
        max_rel_err_pair(&vs.exp().to_f64_array(), &exp_exact),
        f32_ref_err(&exp_f32, &exp_exact),
        5e-8,
    );

    // 4. Trigonometry & ML activations
    let (v_sin, v_cos) = vang.sin_cos();
    let sin_exact = angles.map(|x| x.sin());
    let sin_f32 = angles.map(|x| (x as f32).sin());
    report(
        "sin(x) [Q2.30]",
        max_rel_err_pair(&v_sin.to_f64_array(), &sin_exact),
        f32_ref_err(&sin_f32, &sin_exact),
        5e-8,
    );

    let cos_exact = angles.map(|x| x.cos());
    let cos_f32 = angles.map(|x| (x as f32).cos());
    report(
        "cos(x) [Q2.30]",
        max_rel_err_pair(&v_cos.to_f64_array(), &cos_exact),
        f32_ref_err(&cos_f32, &cos_exact),
        5e-8,
    );

    let tan_exact = angles.map(|x| x.tan());
    let tan_f32 = angles.map(|x| (x as f32).tan());
    report(
        "tan(x) [sin/cos]",
        max_rel_err_pair(&vang.tan().to_f64_array(), &tan_exact),
        f32_ref_err(&tan_f32, &tan_exact),
        5e-7,
    );

    let sig_exact = signed_a.map(|x| 1.0 / (1.0 + (-x).exp()));
    let sig_f32 = signed_a.map(|x| 1.0f32 / (1.0f32 + (-(x as f32)).exp()));
    report(
        "sigmoid(x)",
        max_rel_err_pair(&vs.sigmoid().to_f64_array(), &sig_exact),
        f32_ref_err(&sig_f32, &sig_exact),
        5e-8,
    );

    let tanh_exact = signed_a.map(|x| x.tanh());
    let tanh_f32 = signed_a.map(|x| (x as f32).tanh());
    report(
        "tanh(x)",
        max_rel_err_pair(&vs.tanh().to_f64_array(), &tanh_exact),
        f32_ref_err(&tanh_f32, &tanh_exact),
        5e-7,
    );

    // 5. Order, clamping, selection & reductions
    let min_exact = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| pos_a[i].min(pos_b[i]));
    let min_f32 = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| (pos_a[i] as f32).min(pos_b[i] as f32));
    report(
        "minimum(a, b) [O(1)]",
        max_rel_err_pair(&va.minimum(&vb).to_f64_array(), &min_exact),
        f32_ref_err(&min_f32, &min_exact),
        1e-8,
    );

    let lo = VrcLine64::from_f64_slice(&[-1.0; 8], &masks);
    let hi = VrcLine64::from_f64_slice(&[2.0; 8], &masks);
    let clip_exact = signed_a.map(|x| x.clamp(-1.0, 2.0));
    let clip_f32 = signed_a.map(|x| (x as f32).clamp(-1.0, 2.0));
    report(
        "clip(x, -1, 2)",
        max_rel_err_pair(&vs.clip(&lo, &hi).to_f64_array(), &clip_exact),
        f32_ref_err(&clip_f32, &clip_exact),
        1e-8,
    );

    let dot_exact: f64 = pos_a.iter().zip(pos_b.iter()).map(|(a, b)| a * b).sum();
    let dot_vrc = va.dot_f64(&vb);
    assert!((dot_vrc - dot_exact).abs() / dot_exact.abs() < 1e-8);

    let norm_exact: f64 = pos_a.iter().map(|a| a * a).sum::<f64>().sqrt();
    let norm_vrc = va.norm_l2_f64();
    assert!((norm_vrc - norm_exact).abs() / norm_exact < 1e-8);

    // 6. Extreme-range transcendental advantage: log2(2^20000) == 20000.0 & exp2(20000) == 2^20000
    let huge_2e20k = VrcLine64 {
        scales: [20_000; 8],
        blades: [0; 8],
        payload: [1u32 << 30; 8],
        meta: [0; 8],
    };
    let log2_huge = huge_2e20k.log2().to_f64_array()[0];
    assert!(
        (log2_huge - 20_000.0).abs() < 1e-5,
        "log2(2^20000) got {log2_huge}"
    );

    let exp_in = VrcLine64::from_f64_slice(&[20_000.0; 8], &masks);
    let exp2_huge = exp_in.exp2();
    assert_eq!(exp2_huge.scales[0], 20_000);

    // 7. Sticky domain error on div-by-zero and sqrt(negative)
    let div_zero = va.div(&VrcLine64::zero());
    assert_ne!(div_zero.audit_meta_or() & VRC_META_DOMAIN_ERR, 0);
    assert_ne!(div_zero.audit_meta_or() & VRC_META_ZERO, 0);
    let sqrt_neg = vs.sqrt(); // lane 0 is -3.0
    assert_ne!(sqrt_neg.audit_meta_or() & VRC_META_DOMAIN_ERR, 0);

    // 8. Euclidean 2-blade & 3-blade inverse sign: B * B^-1 == +1 and B / B == +1 (not -1)
    let biv = VrcLine64::from_f64_slice(&[2.0; 8], &[0x03; 8]); // 2 * e12
    let inv_biv = biv.reciprocal();
    let prod = biv.geo_mul(&inv_biv);
    let quot = biv.div(&biv);
    for i in 0..8 {
        assert_eq!(prod.blades[i], 0x00, "e12 * e12^-1 must be +1 scalar");
        assert!((prod.to_f64_array()[i] - 1.0).abs() < 1e-8);
        assert_eq!(quot.blades[i], 0x00, "e12 / e12 must be +1 scalar");
        assert!((quot.to_f64_array()[i] - 1.0).abs() < 1e-8);
    }

    // 9. tanh safe clamping for |x| > 20 without scale saturation
    let extreme = VrcLine64::from_f64_slice(
        &[-100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 100.0, 500.0],
        &masks,
    );
    let th = extreme.tanh();
    assert_eq!(th.audit_meta_or() & versorc_math::VRC_META_SATURATED, 0);
    let th_vals = th.to_f64_array();
    assert!((th_vals[0] - (-1.0)).abs() < 1e-6);
    assert!((th_vals[3]).abs() < 1e-6);
    assert!((th_vals[7] - 1.0).abs() < 1e-6);
}
