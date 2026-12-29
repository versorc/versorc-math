// ============================================================================
// VERSORC-MATH: STATISTICAL MANIFOLD (1D GAUSSIAN FISHER-RAO / H^2) AUDIT
// License: Apache-2.0
// ============================================================================

use std::f64::consts::{E, FRAC_1_SQRT_2, FRAC_PI_2, SQRT_2};
use versorc_math::poincare::PoincarePoint64;
use versorc_math::stat_manifold::{
    exact_moments_with_base_exp, exact_moments_with_base_exps, product_manifold_distance,
    CauchyManifoldPoint64, DiagGaussianManifold64, ExponentialManifold1D, FisherTrajectory64,
    GaussianManifoldPoint64, StatManifoldError,
};

#[test]
fn test_cayley_roundtrip_and_standard_normal_origin() {
    let n01 = GaussianManifoldPoint64::from_moments(0.0, 1.0).unwrap();
    assert_eq!(n01.point.coords, vec![0.0, 0.0]);
    let (mu0, sigma0) = n01.to_moments();
    assert_eq!(mu0, 0.0);
    assert_eq!(sigma0, 1.0);

    let cases = [
        (0.0, 1.0 + 1e-12),
        (1e-12, 1.0 - 1e-12),
        (-2.5, 0.3),
        (3.75, 12.5),
        (-150.0, 40.0),
        (200.0, 0.5),
        (0.0, 1e-4),
        (0.0, 1e4),
        (1e4, 1e3),
    ];

    for (mu, sigma) in cases {
        let p = GaussianManifoldPoint64::from_moments(mu, sigma).unwrap();
        assert!(p.point.norm() < 1.0);
        let (mu_rt, sigma_rt) = p.to_moments();
        let mu_err = (mu_rt - mu).abs() / mu.abs().max(sigma).max(1.0);
        let sigma_err = (sigma_rt - sigma).abs() / sigma.max(1e-12);
        assert!(
            mu_err < 1e-11 && sigma_err < 1e-11,
            "roundtrip failed for (mu={mu}, sigma={sigma}): got ({mu_rt}, {sigma_rt}), err=({mu_err:e}, {sigma_err:e})"
        );
    }
}

#[test]
fn test_fisher_rao_matches_atkinson_mitchell_oracle_and_affine_invariance() {
    // Pure scaling invariant: d_FR(N(0, 1), N(0, e^2)) == sqrt(2).
    let a = GaussianManifoldPoint64::from_moments(0.0, 1.0).unwrap();
    let b = GaussianManifoldPoint64::from_moments(0.0, E).unwrap();
    let d_scale = a.fisher_rao_distance(&b);
    assert!(
        (d_scale - SQRT_2).abs() < 1e-14,
        "expected sqrt(2), got {d_scale} (diff {:e})",
        (d_scale - SQRT_2).abs()
    );

    let pairs = [
        ((0.0, 1.0), (1.0, 2.0), 1e-12),
        ((0.0, 1.0), (1e-9, 1.0 + 1e-9), 1e-12),
        ((-3.5, 0.4), (4.2, 5.1), 1e-12),
        // Near mu=10, sigma=0.25 with delta=1e-9, f64 ULP(10.0) ~= 1.8e-15 limits dm to ~1e-6 rel.
        ((10.0, 0.25), (10.0 + 1e-9, 0.25 + 1e-9), 1e-6),
        ((0.0, 1e-3), (1.0, 2e-3), 1e-12),
        ((-50.0, 10.0), (50.0, 10.0), 1e-12),
        ((0.0, 1.0), (0.0, 1e3), 1e-12),
        ((100.0, 20.0), (-20.0, 3.0), 1e-12),
    ];

    for ((m1, s1), (m2, s2), tol) in pairs {
        let p1 = GaussianManifoldPoint64::from_moments(m1, s1).unwrap();
        let p2 = GaussianManifoldPoint64::from_moments(m2, s2).unwrap();
        let d_disk = p1.fisher_rao_distance(&p2);
        let d_oracle =
            GaussianManifoldPoint64::fisher_rao_distance_moments(m1, s1, m2, s2).unwrap();
        let rel = (d_disk - d_oracle).abs() / d_oracle.max(1e-15);
        assert!(
            rel < tol,
            "Fisher-Rao mismatch for ({m1},{s1}) vs ({m2},{s2}): disk={d_disk:e}, oracle={d_oracle:e}, rel={rel:e} (tol={tol:e})"
        );

        // Exact affine invariance: X' = 7.3 * X - 19.4 preserves Fisher-Rao distance.
        // Skip checking sub-1e-6 deltas because 53.6 + 7.3e-9 loses ~6 digits to f64 ULP(53.6).
        if (m1 - m2).abs() >= 1e-6 || (s1 - s2).abs() >= 1e-6 {
            let (scale, shift) = (7.3_f64, -19.4_f64);
            let q1 = GaussianManifoldPoint64::from_moments(scale * m1 + shift, scale * s1).unwrap();
            let q2 = GaussianManifoldPoint64::from_moments(scale * m2 + shift, scale * s2).unwrap();
            let d_aff = q1.fisher_rao_distance(&q2);
            let rel_aff = (d_aff - d_oracle).abs() / d_oracle.max(1e-15);
            assert!(
                rel_aff < tol.max(1e-11),
                "affine invariance broken: d_aff={d_aff:e}, oracle={d_oracle:e}, rel={rel_aff:e} (tol={tol:e})"
            );
        }
    }
}

#[test]
fn test_poincare64_exp_log_maps_and_constant_speed_geodesic_arc() {
    let origin = PoincarePoint64::origin(2);
    let p = PoincarePoint64::new(vec![0.42, -0.31]);
    let v0 = p.log_map_zero();
    let p_rt0 = PoincarePoint64::exp_map_zero(&v0);
    assert!(p.geodesic_distance(&p_rt0) < 1e-14);
    assert!(origin.log_map_zero().iter().all(|&x| x == 0.0));
    assert_eq!(PoincarePoint64::exp_map_zero(&[0.0, 0.0]), origin);

    let bases = [
        (vec![0.35, -0.45], vec![-0.55, 0.28], 1e-13),
        (vec![0.92, -0.25], vec![0.75, 0.58], 1e-12),
        // At 1 - 1e-6, conformal factor lambda_x ~= 1e6 amplifies f64 coord rounding by ~5e5.
        (vec![1.0 - 1e-6, 0.0], vec![1.0 - 2e-6, 1e-7], 5e-6),
    ];
    for (bc, tc, tol) in bases {
        let x = PoincarePoint64::new(bc);
        let y = PoincarePoint64::new(tc);
        let v = x.log_map(&y);
        let y_rt = x.exp_map(&v);
        let err = y.geodesic_distance(&y_rt);
        assert!(
            err < tol,
            "exp(log(x, y)) error too large: {err:e} (tol={tol:e})"
        );
    }

    // Constant-speed geodesic arc and exact endpoints.
    let g0 = GaussianManifoldPoint64::from_moments(-2.0, 0.5).unwrap();
    let g1 = GaussianManifoldPoint64::from_moments(3.5, 4.0).unwrap();
    let arc = g0.geodesic_infill(&g1, 9);
    assert_eq!(arc.len(), 9);
    assert_eq!(arc[0], g0);
    assert_eq!(arc[8], g1);
    let expected_step = g0.fisher_rao_distance(&g1) / 8.0;
    for w in arc.windows(2) {
        let step = w[0].fisher_rao_distance(&w[1]);
        assert!(
            (step - expected_step).abs() < 1e-12,
            "arc step={step}, expected={expected_step}"
        );
    }

    // Extrapolation stays on the exact geodesic without gyration drift.
    let ext = g0.extrapolate_from(&g1, 2.5);
    let d01 = g0.fisher_rao_distance(&g1);
    let d0e = g0.fisher_rao_distance(&ext);
    assert!((d0e - 2.5 * d01).abs() < 1e-11);
    let traj = FisherTrajectory64::new(vec![g0, g1, ext]);
    let angle = traj.turning_angles()[0].unwrap();
    assert!(
        angle.abs() < 1e-12,
        "expected 0.0 on geodesic, got {angle:e}"
    );
}

#[test]
fn test_turning_angles_holonomy_free_and_degeneracy_guard() {
    // 1. Pure geodesic far from origin (non-zero gyration frame between steps): turning angle == 0.
    let start = GaussianManifoldPoint64::from_moments(8.0, 0.4).unwrap();
    let end = GaussianManifoldPoint64::from_moments(-4.0, 7.0).unwrap();
    let arc = start.geodesic_infill(&end, 6);
    let traj_geo = FisherTrajectory64::new(arc);
    let angles = traj_geo.turning_angles();
    assert_eq!(angles.len(), 4);
    for (idx, a) in angles.iter().enumerate() {
        let val = a.expect("non-degenerate geodesic step");
        assert!(
            val.abs() < 1e-11,
            "spurious holonomy angle at {idx}: {val:e}"
        );
    }

    // 2. Right-angle CCW and CW turns centered at origin.
    let p_left = GaussianManifoldPoint64 {
        point: PoincarePoint64::new(vec![-0.3, 0.0]),
    };
    let p_mid = GaussianManifoldPoint64::standard_normal();
    let p_up = GaussianManifoldPoint64 {
        point: PoincarePoint64::new(vec![0.0, 0.3]),
    };
    let p_down = GaussianManifoldPoint64 {
        point: PoincarePoint64::new(vec![0.0, -0.3]),
    };
    let ccw = FisherTrajectory64::new(vec![p_left.clone(), p_mid.clone(), p_up]).turning_angles();
    let cw = FisherTrajectory64::new(vec![p_left, p_mid.clone(), p_down]).turning_angles();
    assert!((ccw[0].unwrap() - FRAC_PI_2).abs() < 1e-14);
    assert!((cw[0].unwrap() + FRAC_PI_2).abs() < 1e-14);

    // 3. Repeated windows trigger explicit None guard.
    let dup = FisherTrajectory64::new(vec![p_mid.clone(), p_mid.clone(), p_mid]);
    assert_eq!(dup.turning_angles(), vec![None]);
}

#[test]
fn test_einstein_barycenter_vs_karcher_mean_and_recenter_isometry() {
    // K = 2 equal weights: Einstein barycenter and Karcher mean coincide.
    let p0 = GaussianManifoldPoint64::from_moments(-2.0, 0.5).unwrap();
    let p1 = GaussianManifoldPoint64::from_moments(4.0, 3.0).unwrap();
    let t2 = FisherTrajectory64::new(vec![p0.clone(), p1.clone()]);
    let e2 = t2.einstein_barycenter(&[1.0, 1.0]).unwrap();
    let k2 = t2.karcher_mean(&[1.0, 1.0], 1e-13, 32).unwrap();
    assert!(e2.fisher_rao_distance(&k2) < 1e-12);
    assert!((k2.fisher_rao_distance(&p0) - k2.fisher_rao_distance(&p1)).abs() < 1e-12);

    // K = 3 non-collinear far points: Karcher strictly minimizes sum w_i d_FR(m, z_i)^2.
    let q0 = GaussianManifoldPoint64::from_moments(-5.0, 0.4).unwrap();
    let q1 = GaussianManifoldPoint64::from_moments(6.0, 0.7).unwrap();
    let q2 = GaussianManifoldPoint64::from_moments(0.5, 9.0).unwrap();
    let weights = [1.0, 1.0, 1.0];
    let t3 = FisherTrajectory64::new(vec![q0.clone(), q1.clone(), q2.clone()]);
    let ein = t3.einstein_barycenter(&weights).unwrap();
    let kar = t3.karcher_mean(&weights, 1e-13, 64).unwrap();

    let obj = |m: &GaussianManifoldPoint64| -> f64 {
        t3.points
            .iter()
            .zip(&weights)
            .map(|(p, &w)| {
                let d = m.fisher_rao_distance(p);
                w * d * d
            })
            .sum()
    };
    let obj_e = obj(&ein);
    let obj_k = obj(&kar);
    assert!(
        obj_k < obj_e,
        "expected Karcher objective ({obj_k:.12}) < Einstein ({obj_e:.12})"
    );
    assert!(
        ein.fisher_rao_distance(&kar) > 1e-3,
        "expected Einstein and Karcher to differ for 3 widely separated points"
    );

    // Verify zero intrinsic Riemannian gradient at Karcher mean.
    let mut grad = [0.0f64; 2];
    for p in &t3.points {
        let lv = kar.point.log_map(&p.point);
        grad[0] += lv[0] / 3.0;
        grad[1] += lv[1] / 3.0;
    }
    let riem_grad = kar.point.lambda() * (grad[0] * grad[0] + grad[1] * grad[1]).sqrt();
    assert!(
        riem_grad < 1e-12,
        "Karcher Riemannian gradient not converged: {riem_grad:e}"
    );

    // Recentering moves anchor to N(0, 1) and preserves all pairwise Fisher-Rao distances.
    let rec = t3.recenter_to_origin(&kar);
    let kar_rec = kar.recenter(&kar);
    assert!(kar_rec.point.norm() < 1e-14);
    for i in 0..t3.len() {
        for j in (i + 1)..t3.len() {
            let d_orig = t3.points[i].fisher_rao_distance(&t3.points[j]);
            let d_rec = rec.points[i].fisher_rao_distance(&rec.points[j]);
            assert!((d_orig - d_rec).abs() < 1e-12);
        }
    }
}

#[test]
fn test_from_samples_exact_quire_ddof_and_error_guards() {
    // Huge offset cancellation in VrcQuire64: exact_moments_with_base_exp handles 1e10 directly
    // (note: raw N(1e10, 1) exceeds PoincarePoint64's f64 chart limit 1 - 1e-14 -> shift first).
    let (mu_1e10, s_1e10) =
        exact_moments_with_base_exp(&[1e10_f64, 1e10 + 1.0, 1e10 - 1.0], 0, -128).unwrap();
    assert!((mu_1e10 - 1e10).abs() < 1e-6);
    assert!((s_1e10 - (2.0_f64 / 3.0).sqrt()).abs() < 1e-13);

    // Offset 1e6 still breaks naive E[X^2]-E[X]^2 (1e12 loses ~12 digits) while remaining
    // strictly inside PoincarePoint64's f64 chart (1 - ||z|| ~= 2e-12 > 1e-14).
    let samples = [1e6_f64, 1e6 + 1.0, 1e6 - 1.0];
    let p_mle = GaussianManifoldPoint64::from_samples_exact(&samples, 0).unwrap();
    let p_unb = GaussianManifoldPoint64::from_samples_exact(&samples, 1).unwrap();
    let (mu0, s0) = p_mle.to_moments();
    let (mu1, s1) = p_unb.to_moments();
    assert!((mu0 - 1e6).abs() < 1e-3);
    assert!((mu1 - 1e6).abs() < 1e-3);
    assert!((s0 - (2.0_f64 / 3.0).sqrt()).abs() < 1e-3);
    assert!((s1 - 1.0).abs() < 1e-3);

    // Extreme cancellation [1e20, 1.0, -1e20]: exact mean 1/3.
    let (mu_ext, sigma_ext) = exact_moments_with_base_exp(&[1e20, 1.0, -1e20], 0, -128).unwrap();
    assert!((mu_ext - 1.0 / 3.0).abs() < 1e-14);
    assert!((sigma_ext - (2.0_f64 / 3.0).sqrt() * 1e20).abs() / 1e20 < 1e-14);

    // Explicit domain error variants.
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[], 0),
        Err(StatManifoldError::EmptySlice)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[1.0], 1),
        Err(StatManifoldError::InsufficientSamples { len: 1, ddof: 1 })
    );
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[1.0, f64::NAN, 2.0], 0),
        Err(StatManifoldError::NonFiniteInput)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_moments(0.0, 0.0),
        Err(StatManifoldError::InvalidMoments)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_moments(0.0, -1.0),
        Err(StatManifoldError::InvalidMoments)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[5.0, 5.0, 5.0, 5.0], 1),
        Err(StatManifoldError::ZeroVariance)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[1e-40, 2e-40, 3e-40], 0),
        Err(StatManifoldError::QuirePrecisionDrop)
    );
    assert_eq!(
        GaussianManifoldPoint64::from_samples_exact(&[1e120, 2e120, 3e120], 0),
        Err(StatManifoldError::QuireSaturated)
    );

    // Caller-supplied base_exp rescues extreme scales cleanly.
    let (mu_small, sigma_small) =
        exact_moments_with_base_exp(&[1e-40, 2e-40, 3e-40], 1, -330).unwrap();
    assert!((mu_small - 2e-40).abs() / 1e-40 < 1e-13);
    assert!((sigma_small - 1e-40).abs() / 1e-40 < 1e-13);

    // For 1e120 (~2^398), x and x^2 (~2^797) exceed 448 bits apart, so separate anchors apply.
    // var_base_exp=600 also covers the 1-ULP centered residual (2e120 - mu)^2 (~2^692) without drop.
    let (mu_big, sigma_big) =
        exact_moments_with_base_exps(&[1e120, 2e120, 3e120], 1, 300, 600).unwrap();
    assert!((mu_big - 2e120).abs() / 1e120 < 1e-13);
    assert!((sigma_big - 1e120).abs() / 1e120 < 1e-13);

    // Sliding-window regime shift detection.
    let mut series = Vec::new();
    for i in 0..32 {
        series.push(if i % 2 == 0 { -0.5 } else { 0.5 });
    }
    for i in 0..32 {
        series.push(10.0 + if i % 2 == 0 { -4.0 } else { 4.0 });
    }
    let traj = FisherTrajectory64::from_sliding_windows(&series, 8, 8, 0).unwrap();
    assert_eq!(traj.len(), 8);
    let vel = traj.fisher_velocities();
    assert_eq!(vel.len(), 7);
    // Transition jump occurs strictly between window 3 (stable) and window 4 (shifted).
    assert!(
        vel[3] > 2.0,
        "expected large regime-shift velocity, got {}",
        vel[3]
    );
    assert!(vel[0] < 1e-12 && vel[6] < 1e-12);
    assert_eq!(traj.momentum_field().len(), 7);
    assert_eq!(traj.infill_geodesic(3, 4, 5).len(), 5);

    assert_eq!(
        FisherTrajectory64::from_sliding_windows(&series, 0, 1, 0),
        Err(StatManifoldError::InvalidWindowParams)
    );
    assert_eq!(
        traj.einstein_barycenter(&[1.0]),
        Err(StatManifoldError::InvalidWeights)
    );
    assert_eq!(
        traj.karcher_mean(&[0.0; 8], 1e-12, 16),
        Err(StatManifoldError::InvalidWeights)
    );
}

#[test]
fn test_cauchy_exponential_and_product_manifold() {
    // 1. Cauchy (Breit-Wigner) canonical origin, Cayley roundtrip, and pure scale 1/sqrt(2).
    let c0 = CauchyManifoldPoint64::from_params(0.0, 1.0).unwrap();
    assert_eq!(c0.point.coords, vec![0.0, 0.0]);
    assert_eq!(c0, CauchyManifoldPoint64::standard_cauchy());
    assert_eq!(c0.to_params(), (0.0, 1.0));

    let c_e = CauchyManifoldPoint64::from_params(0.0, E).unwrap();
    let d_scale = c0.fisher_rao_distance(&c_e);
    assert!(
        (d_scale - FRAC_1_SQRT_2).abs() < 1e-14,
        "expected 1/sqrt(2), got {d_scale}"
    );

    let pairs = [
        ((-3.5, 0.25), (4.2, 5.0)),
        ((0.0, 1e-3), (2.0, 4e-3)),
        ((10.0, 0.5), (10.0 + 1e-8, 0.5 + 1e-8)),
        ((-50.0, 8.0), (50.0, 12.0)),
    ];
    for ((x1, g1), (x2, g2)) in pairs {
        let p1 = CauchyManifoldPoint64::from_params(x1, g1).unwrap();
        let p2 = CauchyManifoldPoint64::from_params(x2, g2).unwrap();
        let (rx1, rg1) = p1.to_params();
        assert!((rx1 - x1).abs() / x1.abs().max(g1).max(1.0) < 1e-12);
        assert!((rg1 - g1).abs() / g1 < 1e-12);

        let d_disk = p1.fisher_rao_distance(&p2);
        let d_oracle = CauchyManifoldPoint64::fisher_rao_distance_params(x1, g1, x2, g2).unwrap();
        let rel = (d_disk - d_oracle).abs() / d_oracle.max(1e-15);
        assert!(rel < 1e-6, "Cauchy mismatch: rel={rel:e}");

        // Recentering preserves pairwise Fisher-Rao distance.
        let r1 = p1.recenter(&p1);
        let r2 = p2.recenter(&p1);
        assert!(r1.point.norm() < 1e-14);
        let r_err = (r1.fisher_rao_distance(&r2) - d_disk).abs();
        assert!(
            r_err / d_disk.max(1.0) < 1e-11,
            "Cauchy recenter error too large for ({x1},{g1}) vs ({x2},{g2}): err={r_err:e}, d={d_disk:e}"
        );
    }

    // Closed-form oracle handles ultra-narrow widths far below PoincarePoint64's 1e-14 clamp.
    let d_narrow =
        CauchyManifoldPoint64::fisher_rao_distance_params(1.0, 1e-40, 1.0, 1e-30).unwrap();
    let expected_narrow = FRAC_1_SQRT_2 * (10.0_f64 * 10.0_f64.ln());
    assert!((d_narrow - expected_narrow).abs() / expected_narrow < 1e-12);
    assert_eq!(
        CauchyManifoldPoint64::from_params(0.0, 0.0),
        Err(StatManifoldError::InvalidMoments)
    );
    assert_eq!(c0.geodesic_infill(&c_e, 5).len(), 5);

    // 2. Exponential 1D spanning 300 orders of magnitude without overflow/underflow.
    let e_slow = ExponentialManifold1D::from_log_rate(-150.0 * 10.0_f64.ln()).unwrap();
    let e_fast = ExponentialManifold1D::from_log_rate(150.0 * 10.0_f64.ln()).unwrap();
    let d_exp = e_slow.fisher_rao_distance(&e_fast);
    assert!((d_exp - 300.0 * 10.0_f64.ln()).abs() < 1e-11);

    let e1 = ExponentialManifold1D::from_rate(0.25).unwrap();
    let e2 = ExponentialManifold1D::from_rate(4.0).unwrap();
    let mid = ExponentialManifold1D::frechet_mean(&[e1, e2], &[1.0, 1.0]).unwrap();
    assert!((mid.rate() - 1.0).abs() < 1e-14);
    let arc = e1.geodesic_infill(&e2, 3);
    assert!((arc[1].rate() - 1.0).abs() < 1e-14);
    assert_eq!(
        ExponentialManifold1D::from_rate(-1.0),
        Err(StatManifoldError::InvalidMoments)
    );

    // 3. Weighted product manifold distance.
    let d_prod = product_manifold_distance(&[3.0, 4.0], &[1.0, 1.0]).unwrap();
    assert!((d_prod - 5.0).abs() < 1e-14);
    let d_w = product_manifold_distance(&[2.0, 3.0], &[4.0, 1.0]).unwrap();
    assert!((d_w - 5.0).abs() < 1e-14);
    assert_eq!(
        product_manifold_distance(&[1.0], &[1.0, 2.0]),
        Err(StatManifoldError::InvalidWeights)
    );
    assert_eq!(
        product_manifold_distance(&[1.0], &[-1.0]),
        Err(StatManifoldError::InvalidWeights)
    );
}

#[test]
fn test_changepoint_disjoint_and_diag_gaussian_manifold() {
    // Disjoint changepoint scan finds exact split index 20 between two distinct regimes.
    let mut series = Vec::with_capacity(40);
    for i in 0..20 {
        series.push(if i % 2 == 0 { -0.5 } else { 0.5 });
    }
    for i in 0..20 {
        series.push(5.0 + if i % 2 == 0 { -0.5 } else { 0.5 });
    }
    let scan = FisherTrajectory64::changepoint_disjoint(&series, 8, 0).unwrap();
    let (best_split, best_d) = scan
        .iter()
        .copied()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    assert_eq!(best_split, 20);
    assert!(best_d > 5.0);
    assert_eq!(
        FisherTrajectory64::changepoint_disjoint(&series, 0, 0),
        Err(StatManifoldError::InvalidWindowParams)
    );
    assert_eq!(
        FisherTrajectory64::changepoint_disjoint(&series[..10], 8, 0),
        Err(StatManifoldError::InsufficientSamples { len: 10, ddof: 15 })
    );

    // DiagGaussianManifold64 retains per-channel outlier shift even when global mean barely changes.
    let a = DiagGaussianManifold64::from_moments(vec![0.0; 4], vec![1.0; 4]).unwrap();
    let b = DiagGaussianManifold64::from_moments(vec![0.0, 0.0, 0.0, 4.0], vec![1.0; 4]).unwrap();
    let d_diag = a.fisher_rao_distance(&b).unwrap();
    let d_ch3 = GaussianManifoldPoint64::fisher_rao_distance_moments(0.0, 1.0, 4.0, 1.0).unwrap();
    assert!((d_diag - d_ch3).abs() < 1e-12);

    // Activation fitting with VrcQuire64 two-pass exact moments.
    let acts = [
        -1.0_f64, 10.0, 1.0, 11.0, -1.0, 9.0, 1.0, 10.0, // 4 samples x 2 channels
    ];
    let fit = DiagGaussianManifold64::from_activations_exact(&acts, 4, 2, 0).unwrap();
    assert!((fit.means[0] - 0.0).abs() < 1e-14);
    assert!((fit.stds[0] - 1.0).abs() < 1e-14);
    assert!((fit.means[1] - 10.0).abs() < 1e-14);
    assert!((fit.stds[1] - 0.5_f64.sqrt()).abs() < 1e-14);
}
