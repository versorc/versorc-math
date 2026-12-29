// ============================================================================
// VERSORC-MATH: LATENT-SPACE GEOMETRY & TOPOLOGICAL SHORTCUT TESTS
// License: Apache-2.0
// ============================================================================

use versorc_math::latent_geometry::{
    analyze_layer_trajectory, distance_matrix_correlation, effective_rank_from_activations,
    effective_rank_from_eigenvalues, gromov_delta_hyperbolicity, linear_cka,
    pairwise_euclidean_distances, rate_distortion_profile, LatentGeometryError,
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
