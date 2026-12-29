// ============================================================================
// VERSORC-MATH: LATENT-SPACE GEOMETRY & TOPOLOGICAL SHORTCUT TESTS
// License: Apache-2.0
// ============================================================================

use versorc_math::latent_geometry::{
    analyze_layer_attractors, analyze_layer_trajectory, basin_cohesion,
    bures_wasserstein_distance_sq, distance_matrix_correlation, effective_rank_from_activations,
    effective_rank_from_eigenvalues, fast_spectral_ranks, gromov_delta_hyperbolicity,
    intrinsic_dim_twonn, jacobi_symmetric_eigenpairs, layer_attractor_split, linear_cka,
    local_contraction_rate, pairwise_euclidean_distances, randomized_svd_eigenvalues,
    rate_distortion_profile, LatentGeometryError,
};
use versorc_math::stat_manifold::{FisherTrajectory64, GaussianManifoldPoint64};

#[test]
fn test_effective_rank_and_jacobi_spectra() {
    // Uniform spectrum [1, 1, 1, 1] -> d_eff == 4.0 exact.
    let uni = effective_rank_from_eigenvalues(&[1.0, 1.0, 1.0, 1.0]).unwrap();
    assert!((uni.effective_rank - 4.0).abs() < 1e-12);
    assert!((uni.utilization_ratio - 1.0).abs() < 1e-12);

    // Rank-1 spectrum [5, 0, 0, 0] -> d_eff == 1.0 exact.
    let r1 = effective_rank_from_eigenvalues(&[5.0, 0.0, 0.0, 0.0]).unwrap();
    assert!((r1.effective_rank - 1.0).abs() < 1e-12);

    // Rank-2 embedded in 8D space: 20 samples along 2 orthogonal axes.
    let (n, d) = (20usize, 8usize);
    let mut acts = vec![0.0f32; n * d];
    for i in 0..n {
        let t = (i as f32) * 0.31;
        acts[i * d] = t.sin();
        acts[i * d + 1] = t.cos();
    }
    let rep = effective_rank_from_activations(&acts, n, d).unwrap();
    assert!(
        (rep.effective_rank - 2.0).abs() < 0.15,
        "expected d_eff ~= 2.0 for 2D circle in 8D, got {}",
        rep.effective_rank
    );
    assert_eq!(rep.ambient_rank, d);
}

#[test]
fn test_linear_cka_and_distance_correlation_invariances() {
    let (n, d) = (16usize, 8usize);
    let mut x = vec![0.0f32; n * d];
    for i in 0..n {
        for j in 0..d {
            x[i * d + j] = ((i * 7 + j * 13) as f32 * 0.17).sin();
        }
    }
    // Rotate first two coordinates by 37 deg, permute pairs, and scale by 4.5x.
    let theta = 37.0_f32.to_radians();
    let (ct, st) = (theta.cos(), theta.sin());
    let mut y = vec![0.0f32; n * d];
    for i in 0..n {
        let a = x[i * d];
        let b = x[i * d + 1];
        y[i * d + 6] = 4.5 * (ct * a - st * b);
        y[i * d + 7] = 4.5 * (st * a + ct * b);
        for j in 2..d {
            y[i * d + (j - 2)] = 4.5 * x[i * d + j];
        }
    }
    let cka = linear_cka(&x, &y, n, d, d).unwrap();
    assert!((cka - 1.0).abs() < 1e-12, "expected CKA == 1.0, got {cka}");

    // Cross-dimension invariance: embed y in 16D by zero-padding.
    let mut y_pad = vec![0.0f32; n * 16];
    for i in 0..n {
        y_pad[i * 16..i * 16 + d].copy_from_slice(&y[i * d..(i + 1) * d]);
    }
    assert!((linear_cka(&x, &y_pad, n, d, 16).unwrap() - 1.0).abs() < 1e-12);

    let dx = pairwise_euclidean_distances(&x, n, d).unwrap();
    let dy = pairwise_euclidean_distances(&y_pad, n, 16).unwrap();
    assert!((distance_matrix_correlation(&dx, &dy, n).unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn test_gromov_hyperbolicity_tree_vs_flat() {
    // 4-leaf star tree with edge lengths 1: all 4-point sums equal 2 -> delta == 0.0 exact.
    let n = 5usize; // 0 = center, 1..4 = leaves
    let mut tree = vec![0.0f64; n * n];
    for i in 1..n {
        tree[i] = 1.0;
        tree[i * n] = 1.0;
        for j in (i + 1)..n {
            tree[i * n + j] = 2.0;
            tree[j * n + i] = 2.0;
        }
    }
    let rep_tree = gromov_delta_hyperbolicity(&tree, n, 1000, 42).unwrap();
    assert_eq!(rep_tree.delta_max, 0.0);
    assert_eq!(rep_tree.delta_relative, 0.0);

    // Unit square corners (0,0), (1,0), (1,1), (0,1): s = [2, 2, 2*sqrt(2)] -> delta = sqrt(2) - 1.
    let sq_pts = [0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let sq = pairwise_euclidean_distances(&sq_pts, 4, 2).unwrap();
    let rep_sq = gromov_delta_hyperbolicity(&sq, 4, 100, 42).unwrap();
    let expected = 2.0_f64.sqrt() - 1.0;
    assert!((rep_sq.delta_max - expected).abs() < 1e-12);
    assert!(rep_sq.delta_relative > 0.5);
}

#[test]
fn test_rate_distortion_monotonic_and_attractor_report() {
    // 16 pseudo-Gaussian vectors in 128D with one massive outlier channel.
    let (n, d) = (16usize, 128usize);
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    let mut acts = vec![0.0f32; n * d];
    for r in 0..n {
        for c in 0..d {
            acts[r * d + c] = next_u() + next_u() + next_u();
        }
        acts[r * d] *= 15.0; // outlier channel
    }

    let rd_walsh = rate_distortion_profile(&acts, n, d, 3, true, 42).unwrap();
    assert_eq!(rd_walsh.len(), 4);
    assert!(rd_walsh[3].mean_cosine > rd_walsh[0].mean_cosine);
    assert!(rd_walsh[3].mean_cosine > 0.999);
    assert!(rd_walsh[0].mean_cosine > 0.90);

    // Trajectory: sharp transition, then 3 nearly identical attractor layers.
    let pts = vec![
        GaussianManifoldPoint64::from_moments(0.0, 1.0).unwrap(),
        GaussianManifoldPoint64::from_moments(2.5, 2.5).unwrap(),
        GaussianManifoldPoint64::from_moments(2.501, 2.501).unwrap(),
        GaussianManifoldPoint64::from_moments(2.502, 2.502).unwrap(),
        GaussianManifoldPoint64::from_moments(2.503, 2.503).unwrap(),
    ];
    let traj = FisherTrajectory64::new(pts);
    let report = analyze_layer_trajectory(&traj, 0.05, 2, 0.1);
    assert_eq!(report.early_exit_layer, Some(1));
    assert_eq!(report.precision_priority[0].0, 0);

    // Error guard check.
    assert_eq!(
        rate_distortion_profile(&acts[..64], 1, 64, 1, true, 42).unwrap_err(),
        LatentGeometryError::InvalidParameter
    );
    assert_eq!(
        rate_distortion_profile(&vec![0.0; 128], 2, 64, 1, true, 42).unwrap_err(),
        LatentGeometryError::InvalidQuantDim { dim: 64 }
    );
}

#[test]
fn test_fast_ranks_rsvd_and_bures_wasserstein() {
    // 1. Exact inequality chain: 1 <= stable_rank <= renyi2_rank <= d_eff <= rank(A).
    let (n, d) = (24usize, 12usize);
    let mut state = 0xCAFE_BABE_1234_5678_u64;
    let mut next_f = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    let mut acts = vec![0.0f32; n * d];
    for r in 0..n {
        for c in 0..d {
            let scale = 1.0 / ((c + 1) as f32);
            acts[r * d + c] = next_f() * scale;
        }
    }
    let fast = fast_spectral_ranks(&acts, n, d, 40, 16, 42).unwrap();
    let exact = effective_rank_from_activations(&acts, n, d).unwrap();
    assert!(1.0 <= fast.stable_rank);
    assert!(fast.stable_rank <= fast.renyi2_rank + 1e-6);
    assert!(fast.renyi2_rank <= exact.effective_rank + 1e-6);
    assert!(exact.effective_rank <= d as f64 + 1e-6);

    // 2. Randomized SVD auto-dispatch (min(N, D) = 280 > 256) on exact rank-4 matrix.
    let big = 280usize;
    let mut low_rank_f64 = vec![0.0f64; big * big];
    let mut low_rank_f32 = vec![0.0f32; big * big];
    let sigmas = [10.0_f64, 5.0, 2.5, 1.25];
    for (k, &sigma) in sigmas.iter().enumerate() {
        for r in 0..big {
            let ur = if (r / (k + 1)) % 2 == 0 { 1.0 } else { -1.0 };
            for c in 0..big {
                let vc = (((c * (k + 3)) % 7) as f64 - 3.0) * 0.1;
                let v = sigma * ur * vc;
                low_rank_f64[r * big + c] += v;
            }
        }
    }
    for (dst, &src) in low_rank_f32.iter_mut().zip(&low_rank_f64) {
        *dst = src as f32;
    }
    let rsvd_ev = randomized_svd_eigenvalues(&low_rank_f64, big, big, 8, 8, 2, 7).unwrap();
    assert!(rsvd_ev.len() >= 4 && rsvd_ev[0] > rsvd_ev[3]);
    if rsvd_ev.len() > 4 {
        assert!(rsvd_ev[4] < 1e-8 * rsvd_ev[0]);
    }
    let eff_big = effective_rank_from_activations(&low_rank_f32, big, big).unwrap();
    assert!(eff_big.effective_rank <= 4.05);

    // 3. Jacobi eigenpairs reconstruction and Bures-Wasserstein exact diagonal identity.
    let sym = [4.0_f64, 1.0, 0.5, 1.0, 3.0, -0.2, 0.5, -0.2, 2.0];
    let (ev, vecs) = jacobi_symmetric_eigenpairs(&sym, 3, 1e-13, 64).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let recon: f64 = (0..3)
                .map(|k| vecs[i * 3 + k] * ev[k] * vecs[j * 3 + k])
                .sum();
            assert!((recon - sym[i * 3 + j]).abs() < 1e-12);
        }
    }
    let da = [4.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0]; // rank-deficient PSD
    let db = [1.0, 0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 0.0, 0.0];
    assert!(bures_wasserstein_distance_sq(&da, &da, 3).unwrap() < 1e-14);
    let bw_sq = bures_wasserstein_distance_sq(&da, &db, 3).unwrap();
    let expected_bw_sq = (2.0_f64 - 1.0).powi(2) + (3.0_f64 - 4.0).powi(2); // == 2.0
    assert!((bw_sq - expected_bw_sq).abs() < 1e-12);
}

#[test]
fn test_six_invariant_attractor_methods() {
    let (n, d) = (30usize, 12usize);
    let mut state = 0xDEAD_BEEF_1234_u64;
    let mut next_u = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };

    // Layer 0: 3 well-separated semantic clusters (10 points each) in 12D.
    let mut l0 = vec![0.0f32; n * d];
    let mut labels = vec![0usize; n];
    for i in 0..n {
        let cls = i / 10;
        labels[i] = cls;
        for c in 0..d {
            l0[i * d + c] = next_u() * 0.15;
        }
        l0[i * d + cls] += 2.0;
    }

    // Layer 1: same semantic clusters PLUS huge constant sink/bias along coord 11!
    let mut l1_sink = l0.clone();
    for i in 0..n {
        l1_sink[i * d + 11] += 25.0;
    }
    let split_sink = layer_attractor_split(&l1_sink, n, d).unwrap();
    assert!(split_sink.top_mode_ratio > 0.95);
    assert!(split_sink.mean_cosine_alignment > 0.95);
    // Three cluster centroids span a 2D affine plane (3 - 1 = 2), so centered rank is ~2.3
    // and deflated rank is ~1.3 while raw rank collapses to ~1.03 under the constant +25 sink.
    assert!(
        split_sink.d_eff_raw < 1.1
            && split_sink.d_eff_centered > 2.0
            && split_sink.d_eff_deflated > 1.2,
        "sink hijack must preserve centered/deflated rank: {:?}",
        split_sink
    );

    // Layer 2: contract cluster spread toward centroids (Lyapunov < 0).
    let mut l2_contracted = vec![0.0f32; n * d];
    for i in 0..n {
        let cls = i / 10;
        for c in 0..d {
            l2_contracted[i * d + c] = l0[i * d + c] * 0.25;
        }
        l2_contracted[i * d + cls] = 2.0 + (l0[i * d + cls] - 2.0) * 0.25;
    }
    let lam_down = local_contraction_rate(&l0, &l2_contracted, n, d).unwrap();
    let lam_up = local_contraction_rate(&l2_contracted, &l0, n, d).unwrap();
    // ~1/3 intra-cluster pairs shrink by ln(0.25) ~= -1.39 while ~2/3 inter-cluster stay near pi/2.
    assert!(lam_down < -0.3, "expected contraction < 0, got {lam_down}");
    assert!(lam_up > 0.3, "expected expansion > 0, got {lam_up}");

    // Full audit bundle across 3 layers.
    let layers = [
        (l0.as_slice(), d),
        (l1_sink.as_slice(), d),
        (l2_contracted.as_slice(), d),
    ];
    let audit = analyze_layer_attractors(&layers, n, Some(&labels), 4).unwrap();
    assert_eq!(audit.splits.len(), 3);
    assert_eq!(audit.contraction_rates.len(), 2);
    let coh0 = audit.basin_cohesion.as_ref().unwrap()[0];
    assert!(coh0.mean_silhouette > 0.85 && coh0.knn_purity == 1.0);
    // Sink shift leaves centered CKA(L0, L1_sink) == 1.0 exact!
    assert!((audit.drift_recurrence.cka_matrix[1] - 1.0).abs() < 1e-12);
    assert!(audit.drift_recurrence.bw_distance_matrix[1] < 1e-6);
    assert!(audit.knn_persistence_consecutive[0] > 0.99);

    // Verify TwoNN distinguishes 1D line from higher-dimensional cloud.
    let mut line = vec![0.0f32; 40 * 2];
    let mut cloud = vec![0.0f32; 40 * 4];
    for i in 0..40 {
        line[i * 2] = next_u() * 10.0;
        for c in 0..4 {
            cloud[i * 4 + c] = next_u();
        }
    }
    let dl = pairwise_euclidean_distances(&line, 40, 2).unwrap();
    let dc = pairwise_euclidean_distances(&cloud, 40, 4).unwrap();
    let tl = intrinsic_dim_twonn(&dl, 40).unwrap();
    let tc = intrinsic_dim_twonn(&dc, 40).unwrap();
    assert!(
        tc.dim_trimmed > tl.dim_trimmed + 1.0,
        "twonn failed: 1D={tl:?} vs 4D={tc:?}"
    );
    let _ = basin_cohesion(&dc, &vec![0usize; 40], 40, 3); // ensure single-class path doesn't panic
}
