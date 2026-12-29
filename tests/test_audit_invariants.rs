// ============================================================================
// VERSORC-MATH: LOW-LEVEL NUMERICAL AUDIT INVARIANTS & NULL-CONTROL SUITE
// License: Apache-2.0
// ============================================================================

use versorc_math::latent_geometry::{
    basin_cohesion, bures_wasserstein_distance_sq, effective_rank_from_activations,
    effective_rank_from_activations_rsvd, fast_spectral_ranks, gromov_delta_hyperbolicity,
    intrinsic_dim_twonn_with_options, jacobi_symmetric_eigenpairs, knn_recall_at_k,
    layer_attractor_split, linear_cka, linear_cka_unbiased, local_contraction_rate_with_options,
    pairwise_euclidean_distances, randomized_svd_eigenvalues, LatentGeometryError,
};
use versorc_math::manifold_grid::{FlowTermination, ManifoldGrid2D};
use versorc_math::poincare::PoincarePoint64;
use versorc_math::stat_manifold::{
    exact_moments_auto_scaled, CauchyManifoldPoint64, DiagGaussianManifold64,
    GaussianManifoldPoint64, StatManifoldError,
};

struct SplitMix(u64);
impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[test]
fn test_scale_invariance_jacobi_rsvd_and_bures_psd_guard() {
    // H1: Jacobi must handle matrices scaled by 1e-12 (alpha = 1e-6 squared) accurately.
    let base = [2.0f64, 1.0, 1.0, 2.0]; // evals = 3, 1
    let scaled: Vec<f64> = base.iter().map(|&x| x * 1e-12).collect();
    let (ev, _) = jacobi_symmetric_eigenpairs(&scaled, 2, 1e-12, 64).unwrap();
    assert!((ev[0] / 3e-12 - 1.0).abs() < 1e-10, "ev0={}", ev[0]);
    assert!((ev[1] / 1e-12 - 1.0).abs() < 1e-10, "ev1={}", ev[1]);

    // H2: MGS / RSVD must survive 1e-13 global scaling without dropping all columns.
    let mut rng = SplitMix(12345);
    let (n, d) = (16, 12);
    let mat: Vec<f64> = (0..n * d).map(|_| rng.next_gauss() * 1e-13).collect();
    let ev_rsvd = randomized_svd_eigenvalues(&mat, n, d, 4, 4, 2, 7).unwrap();
    assert_eq!(ev_rsvd.len(), 4);
    assert!(ev_rsvd[0] > 0.0);

    // H4: Non-PSD matrix must fail explicitly instead of silently clamping to 0.0.
    let non_psd = [1.0f64, 0.0, 0.0, -0.5];
    let eye = [1.0f64, 0.0, 0.0, 1.0];
    assert_eq!(
        bures_wasserstein_distance_sq(&non_psd, &eye, 2),
        Err(LatentGeometryError::NonPsdMatrix)
    );
    assert_eq!(
        bures_wasserstein_distance_sq(&eye, &non_psd, 2),
        Err(LatentGeometryError::NonPsdMatrix)
    );
}

#[test]
fn test_effective_rank_scale_and_linear_cka_null_control() {
    let mut rng = SplitMix(99);
    let (n, d) = (24, 128);
    let x_base: Vec<f32> = (0..n * d).map(|_| rng.next_gauss() as f32).collect();
    let y_indep: Vec<f32> = (0..n * d).map(|_| rng.next_gauss() as f32).collect();

    let er_1 = effective_rank_from_activations(&x_base, n, d).unwrap();
    assert!(!er_1.is_approx);
    assert!(er_1.rsvd_tail_energy_ratio.is_none());

    for &alpha in &[1e-6f32, 1e6f32] {
        let x_s: Vec<f32> = x_base.iter().map(|&v| v * alpha).collect();
        let er_s = effective_rank_from_activations(&x_s, n, d).unwrap();
        assert!(
            (er_s.effective_rank - er_1.effective_rank).abs() / er_1.effective_rank < 1e-4,
            "alpha={alpha}: {} vs {}",
            er_s.effective_rank,
            er_1.effective_rank
        );
    }

    // H10: RSVD reports is_approx=true and tail energy ratio; Hutchinson reports std_err.
    let er_rsvd = effective_rank_from_activations_rsvd(&x_base, n, d, 8, 4, 2, 11).unwrap();
    assert!(er_rsvd.is_approx);
    assert!(er_rsvd.rsvd_tail_energy_ratio.unwrap() > 0.1);

    let big_x: Vec<f32> = (0..260 * 260).map(|_| rng.next_gauss() as f32).collect();
    let fs = fast_spectral_ranks(&big_x, 260, 260, 20, 8, 3).unwrap();
    assert!(fs.is_approx);
    assert!(fs.renyi2_std_err.is_some());

    // H11: Biased CKA inflates for independent Gaussians when D >> N; unbiased stays near 0.
    let cka_b = linear_cka(&x_base, &y_indep, n, d, d).unwrap();
    let cka_u = linear_cka_unbiased(&x_base, &y_indep, n, d, d).unwrap();
    assert!(
        cka_b > 0.5,
        "expected finite-sample upward bias in biased CKA, got {cka_b}"
    );
    assert!(
        cka_u.abs() < 0.25,
        "expected unbiased CKA near 0.0 for independent Gaussians, got {cka_u}"
    );
}

#[test]
fn test_rank1_deflation_stable_angle_twonn_duplicates_and_null_knn() {
    // H5: True rank-1 centered layer must report d_eff_deflated == 0.0, not noise-amplified rank.
    let (n, d) = (16, 8);
    let mut rank1 = vec![0.0f32; n * d];
    for r in 0..n {
        rank1[r * d] = (r as f32) - 7.5;
    }
    let split = layer_attractor_split(&rank1, n, d).unwrap();
    assert!(split.d_eff_centered < 1.001);
    assert_eq!(split.d_eff_deflated, 0.0);

    // H3: Tiny perturbations under strong cone anisotropy (cos ~ 1 - 1e-10) stay finite and accurate.
    let mut h0 = vec![1.0f32; 8 * 16];
    let mut h1 = vec![1.0f32; 8 * 16];
    for r in 0..8 {
        h0[r * 16 + 1] = 1e-3 * (r as f32);
        h1[r * 16 + 1] = 2e-3 * (r as f32);
    }
    let lam = local_contraction_rate_with_options(&h0, &h1, 8, 16, false).unwrap();
    assert!(lam > 0.6 && lam < 0.8, "expected ~ln(2), got {lam}");

    // H6: Duplicate points in TwoNN are discarded and counted explicitly without div-by-zero.
    let mut pts = vec![0.0f32; 12 * 2];
    for i in 0..10 {
        pts[i * 2] = (i as f32) * 1.7 + ((i * i) % 5) as f32 * 0.23;
        pts[i * 2 + 1] = ((i * 3) % 7) as f32 * 0.91;
    }
    // Two exact duplicates of point 0:
    pts[10 * 2] = pts[0];
    pts[10 * 2 + 1] = pts[1];
    pts[11 * 2] = pts[0];
    pts[11 * 2 + 1] = pts[1];
    let dm = pairwise_euclidean_distances(&pts, 12, 2).unwrap();
    let tw = intrinsic_dim_twonn_with_options(&dm, 12, 0.9).unwrap();
    assert!(tw.discarded_points >= 3);
    assert_eq!(tw.valid_points + tw.discarded_points, 12);

    // Control: identity kNN recall == 1.0, permuted distances near k/(N-1), Gromov sampled flag.
    assert!((knn_recall_at_k(&dm, &dm, 12, 3).unwrap() - 1.0).abs() < 1e-12);
    let mut rng = SplitMix(777);
    let rand_pts: Vec<f32> = (0..40 * 8).map(|_| rng.next_gauss() as f32).collect();
    let rand_dm = pairwise_euclidean_distances(&rand_pts, 40, 8).unwrap();
    let mut perm_pts = vec![0.0f32; 40 * 8];
    for i in 0..40 {
        let src = (i + 13) % 40;
        perm_pts[i * 8..(i + 1) * 8].copy_from_slice(&rand_pts[src * 8..(src + 1) * 8]);
    }
    let perm_dm = pairwise_euclidean_distances(&perm_pts, 40, 8).unwrap();
    let recall_null = knn_recall_at_k(&rand_dm, &perm_dm, 40, 5).unwrap();
    assert!(recall_null < 0.35, "null recall inflated: {recall_null}");

    let labels_null: Vec<usize> = (0..40).map(|i| i % 4).collect();
    let coh_null = basin_cohesion(&rand_dm, &labels_null, 40, 5).unwrap();
    assert!(coh_null.knn_purity < 0.5);

    let gr = gromov_delta_hyperbolicity(&rand_dm, 40, 100, 42).unwrap();
    assert!(gr.sampled);
    assert_eq!(gr.num_quadruples, 100);
}

#[test]
fn test_quire_auto_scaled_boundary_checked_karcher_report_and_grid_status() {
    // H7: Tiny distilgpt2-L0-like entropy scale (~4.58e-24) succeeds inside VrcQuire64 without drop.
    let tiny = [4.58e-24, 9.16e-24, 1.374e-23, 1.832e-23];
    let (mu, sigma) = exact_moments_auto_scaled(&tiny, 0).unwrap();
    assert!((mu / 1.145e-23 - 1.0).abs() < 1e-12);
    assert!(sigma > 4e-24 && sigma < 6e-24);

    let acts = [1e-24, 2e-24, 3e-24, 4e-24, 5e-24, 6e-24];
    let dg = DiagGaussianManifold64::from_activations_auto_scaled(&acts, 3, 2, 0).unwrap();
    assert_eq!(dg.dim(), 2);

    // H9: Checked constructors reject points hitting the disk boundary clamp.
    assert_eq!(
        GaussianManifoldPoint64::from_moments_checked(1e10, 1.0),
        Err(StatManifoldError::BoundaryClamped)
    );
    assert_eq!(
        CauchyManifoldPoint64::from_params_checked(0.0, 1e-16),
        Err(StatManifoldError::BoundaryClamped)
    );

    // H8: Karcher report exposes converged flag, iterations, and residual_norm.
    let pts = vec![
        PoincarePoint64::new(vec![0.1, 0.2]),
        PoincarePoint64::new(vec![0.4, -0.1]),
        PoincarePoint64::new(vec![-0.2, 0.3]),
    ];
    let rep_ok = PoincarePoint64::karcher_mean_with_report(&pts, &[1.0, 1.0, 1.0], 1e-12, 32);
    assert!(rep_ok.converged);
    assert!(rep_ok.residual_norm < 1e-12);
    let rep_short = PoincarePoint64::karcher_mean_with_report(&pts, &[1.0, 1.0, 1.0], 1e-15, 0);
    assert!(!rep_short.converged);

    // H12: ManifoldGrid2D stencil order flags and explicit flow termination status.
    let mut vals = vec![0.0f64; 25];
    for r in 0..5 {
        for c in 0..5 {
            vals[r * 5 + c] = ((r as f64 - 2.0).powi(2)) + ((c as f64 - 2.0).powi(2));
        }
    }
    vals[0] = f64::NAN;
    let grid = ManifoldGrid2D::new(5, 5, 1.0, 1.0, vals).unwrap();
    let d = grid.discrete_gradient_and_hessian();
    assert!(d.is_interior_stencil[2 * 5 + 2]);
    assert!(!d.is_interior_stencil[0]);
    let flows = grid
        .gradient_flow_paths_with_status(&[(0, 0), (4, 4), (4, 4)], 10)
        .unwrap();
    assert_eq!(flows[0].1, FlowTermination::MaskedSeed);
    assert_eq!(flows[1].1, FlowTermination::MinimumReached);
    let flows_short = grid.gradient_flow_paths_with_status(&[(4, 4)], 1).unwrap();
    assert_eq!(flows_short[0].1, FlowTermination::MaxSteps);
}
