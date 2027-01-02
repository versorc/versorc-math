// ============================================================================
// VERSORC-MATH: DOMAIN TESTS & REFERENCE COMPARISONS FOR CANONICAL METHODS
//   1) orthogonal_procrustes / orthogonal_procrustes_from_cross_cov (vs nalgebra SVD)
//   2) WalshSpectralField64 & DctSpectralField2D (deployable F_theta(u, alpha))
//   3) pairwise_isometry_error_exact / _with_base_exp (VrcQuire64 448-bit)
//   4) Slang AOT GPU parity: CPU fallback vs Vulkan (SPIR-V) vs CUDA (PTX)
// License: Apache-2.0
// ============================================================================

use nalgebra::DMatrix;
use versorc_math::kernels::{VRC_META_PRECISION_DROP, VRC_META_SATURATED};
use versorc_math::latent_geometry::{
    affine_ridge_align, orthogonal_procrustes, orthogonal_procrustes_from_cross_cov,
    pairwise_isometry_error_exact, pairwise_isometry_error_with_base_exp,
    DEFAULT_MAX_MAHALOBIS_RATIO,
};
use versorc_math::spectral_field::{
    select_interp_mode, DctSpectralField2D, SpectralInterpMode, WalshSpectralField64,
    DEFAULT_HYPERBOLICITY_GATE_THRESHOLD, SPECTRAL_FIELD_HEADER_BYTES,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn rand_mat(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..rows * cols).map(|_| lcg_next(&mut s)).collect()
}

fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for t in 0..k {
                acc += a[i * k + t] * b[t * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn fro_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn reference_procrustes_nalgebra(a: &[f64], b: &[f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let ma = DMatrix::from_row_slice(n, d, a);
    let mb = DMatrix::from_row_slice(n, d, b);
    let m = ma.transpose() * mb;
    let svd = m.svd(true, true);
    let u = svd.u.unwrap();
    let v_t = svd.v_t.unwrap();
    let r = u * v_t;
    let mut r_row = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            r_row[i * d + j] = r[(i, j)];
        }
    }
    (r_row, svd.singular_values.iter().copied().collect())
}

#[test]
fn procrustes_matches_nalgebra_svd_exact_and_noisy() {
    for &(n, d, seed) in &[(32, 4, 101u64), (64, 16, 202), (128, 32, 303)] {
        let a = rand_mat(n, d, seed);
        let b = rand_mat(n, d, seed + 999);
        let res = orthogonal_procrustes(&a, &b, n, d, d, false, 1e-13, 64).unwrap();
        let (r_ref, s_ref) = reference_procrustes_nalgebra(&a, &b, n, d);

        assert!(res.converged, "Jacobi SVD did not converge for {n}x{d}");
        assert!(
            res.orthogonality_error_fro < 1e-12,
            "ortho err = {}",
            res.orthogonality_error_fro
        );
        let r_err = fro_diff(&res.matrix, &r_ref);
        assert!(r_err < 1e-10, "R mismatch vs nalgebra SVD: {r_err}");
        let s_err = fro_diff(&res.singular_values, &s_ref);
        assert!(s_err < 1e-10, "sigma mismatch vs nalgebra SVD: {s_err}");

        // Verify residual matches ||A*R - B||_F directly
        let ar = mat_mul(&a, &res.matrix, n, d, d);
        let exact_res = fro_diff(&ar, &b);
        assert!((res.residual_fro - exact_res).abs() < 1e-12);
    }
}

#[test]
fn procrustes_recovers_reflection_and_so_d_flip_plus_cartan_dieudonne() {
    let n = 40;
    let d = 8;
    let a = rand_mat(n, d, 777);
    // Construct an exact improper orthogonal reflection Q = I - 2 u u^T (det = -1)
    let u_raw = rand_mat(d, 1, 888);
    let u_norm = u_raw.iter().map(|v| v * v).sum::<f64>().sqrt();
    let u: Vec<f64> = u_raw.iter().map(|v| v / u_norm).collect();
    let mut q_refl = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            q_refl[i * d + j] = if i == j { 1.0 } else { 0.0 } - 2.0 * u[i] * u[j];
        }
    }
    let b = mat_mul(&a, &q_refl, n, d, d);

    let o_res = orthogonal_procrustes(&a, &b, n, d, d, false, 1e-13, 64).unwrap();
    assert!(o_res.residual_fro < 1e-12);
    assert!((o_res.determinant.unwrap() + 1.0).abs() < 1e-12);
    assert!(!o_res.proper_rotation_flipped);

    // Cartan-Dieudonné 1-versor chain factorization matches Q on vectors
    let chain = o_res.to_householder_chain().unwrap();
    assert!(chain.len() <= d);
    let x_f64 = rand_mat(1, d, 999);
    let mut x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    chain.apply_in_place(&mut x_f32);
    // Note: CartanDieudonne decomposes Q row-major so chain computes Q * x (column-vector convention)
    let qx = mat_mul(&o_res.matrix, &x_f64, d, d, 1);
    for i in 0..d {
        assert!((x_f32[i] as f64 - qx[i]).abs() < 1e-5);
    }

    // Proper rotation SO(d) must flip sign to enforce det(R) = +1
    let so_res = orthogonal_procrustes(&a, &b, n, d, d, true, 1e-13, 64).unwrap();
    assert!(so_res.proper_rotation_flipped);
    assert!((so_res.determinant.unwrap() - 1.0).abs() < 1e-12);
    assert!(so_res.orthogonality_error_fro < 1e-12);
}

#[test]
fn procrustes_handles_rank_deficient_and_rectangular_inputs() {
    // Rank-deficient: n_samples = 3 < d = 8
    let a = rand_mat(3, 8, 55);
    let b = rand_mat(3, 8, 66);
    let res = orthogonal_procrustes(&a, &b, 3, 8, 8, false, 1e-13, 64).unwrap();
    assert!(res.orthogonality_error_fro < 1e-12);
    assert!(res.singular_values[3..].iter().all(|&s| s < 1e-12));

    // Zero cross-covariance returns exact identity-like orthogonal matrix
    let z = vec![0.0f64; 16];
    let z_res = orthogonal_procrustes_from_cross_cov(&z, 4, 4, false, 1e-12, 32).unwrap();
    assert!(z_res.orthogonality_error_fro < 1e-12);

    // Rectangular tall (dim_a > dim_b): R^T R = I_{dim_b}
    let at = rand_mat(24, 10, 123);
    let bt = rand_mat(24, 6, 456);
    let rt = orthogonal_procrustes(&at, &bt, 24, 10, 6, false, 1e-13, 64).unwrap();
    assert_eq!((rt.rows, rt.cols), (10, 6));
    assert!(rt.orthogonality_error_fro < 1e-12);
    assert!(rt.determinant.is_none());

    // Rectangular wide (dim_a < dim_b): R R^T = I_{dim_a}
    let rw = orthogonal_procrustes(&bt, &at, 24, 6, 10, false, 1e-13, 64).unwrap();
    assert_eq!((rw.rows, rw.cols), (6, 10));
    assert!(rw.orthogonality_error_fro < 1e-12);
}

#[test]
fn walsh_spectral_field_roundtrip_eval_point_and_geodesic_energy() {
    let rows = 6usize;
    let dim = 64usize;
    let a = rand_mat(rows, dim, 11);
    let b = rand_mat(rows, dim, 22);

    // Exact lossless roundtrip at K = dim (with and without Rademacher scrambler)
    for use_scrambler in [false, true] {
        let f = WalshSpectralField64::from_dense_pair(
            &a,
            &b,
            rows,
            dim,
            dim,
            use_scrambler,
            42,
            SpectralInterpMode::PolarGeodesic,
        )
        .unwrap();
        let dep0 = f.deploy_at(0.0).unwrap();
        let dep1 = f.deploy_at(1.0).unwrap();
        assert!(fro_diff(&dep0, &a) < 1e-12);
        assert!(fro_diff(&dep1, &b) < 1e-12);

        // On-demand O(K) eval_point must match full inverse FWHT deployment
        let dep_mid = f.deploy_at(0.5).unwrap();
        for r in [0, 3, 5] {
            for c in [0, 17, 63] {
                let pt = f.eval_point(r, c, 0.5).unwrap();
                assert!((pt - dep_mid[r * dim + c]).abs() < 1e-12);
            }
        }
    }

    // PolarGeodesic preserves spectral norm at alpha=0.5 between equal-norm endpoints
    let f_lin = WalshSpectralField64::from_dense_pair(
        &a,
        &b,
        rows,
        dim,
        16,
        false,
        42,
        SpectralInterpMode::Linear,
    )
    .unwrap();
    let f_pol = WalshSpectralField64::from_dense_pair(
        &a,
        &b,
        rows,
        dim,
        16,
        false,
        42,
        SpectralInterpMode::PolarGeodesic,
    )
    .unwrap();
    let c0 = f_pol.deploy_coeffs(0.0).unwrap();
    let c1 = f_pol.deploy_coeffs(1.0).unwrap();
    let cm_pol = f_pol.deploy_coeffs(0.5).unwrap();
    let cm_lin = f_lin.deploy_coeffs(0.5).unwrap();
    let row_norm = |s: &[f64]| s[..16].iter().map(|v| v * v).sum::<f64>().sqrt();
    let expected_geo_norm = (row_norm(&c0) * row_norm(&c1)).sqrt();
    assert!((row_norm(&cm_pol) - expected_geo_norm).abs() < 1e-12);
    assert!(row_norm(&cm_pol) >= row_norm(&cm_lin));

    // PoincareGeodesic hits endpoints exactly and stays strictly finite in interior
    let f_poin = WalshSpectralField64::from_dense_pair(
        &a,
        &b,
        rows,
        dim,
        16,
        true,
        99,
        SpectralInterpMode::PoincareGeodesic,
    )
    .unwrap();
    let p0 = f_poin.deploy_coeffs(0.0).unwrap();
    let p1 = f_poin.deploy_coeffs(1.0).unwrap();
    let pm = f_poin.deploy_coeffs(0.5).unwrap();
    assert!(fro_diff(&p0, &f_poin.coeffs_a) < 1e-12);
    assert!(fro_diff(&p1, &f_poin.coeffs_b) < 1e-12);
    assert!(pm.iter().all(|v| v.is_finite()));

    // Honest byte accounting check
    assert_eq!(
        f_lin.pair_bytes(),
        SPECTRAL_FIELD_HEADER_BYTES + 16 * 4 + 2 * rows * 16 * 8
    );
    assert!(f_lin.compression_ratio_pair() > 3.0);
}

#[test]
fn dct2_spectral_field_exact_roundtrip_smooth_compression_and_eval_uv() {
    let rows = 16usize;
    let cols = 20usize;
    let mut a = vec![0.0f64; rows * cols];
    let mut b = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let x = (r as f64 + 0.5) / rows as f64;
            let y = (c as f64 + 0.5) / cols as f64;
            a[r * cols + c] =
                (std::f64::consts::PI * x).cos() + 0.5 * (2.0 * std::f64::consts::PI * y).cos();
            b[r * cols + c] =
                (std::f64::consts::PI * x).cos() - 0.5 * (2.0 * std::f64::consts::PI * y).cos();
        }
    }

    // Smooth low-frequency field is captured near-exactly in (4, 4) modes!
    let comp = DctSpectralField2D::from_grid_pair(
        &a,
        &b,
        rows,
        cols,
        4,
        4,
        SpectralInterpMode::PolarGeodesic,
    )
    .unwrap();
    let ra = comp.deploy_at(0.0).unwrap();
    let rb = comp.deploy_at(1.0).unwrap();
    assert!(fro_diff(&ra, &a) < 1e-12);
    assert!(fro_diff(&rb, &b) < 1e-12);
    assert_eq!(comp.pair_bytes(), SPECTRAL_FIELD_HEADER_BYTES + 2 * 16 * 8);
    assert!(comp.compression_ratio_pair() > 15.0);

    // Analytic eval_uv matches discrete grid at integer nodes and stays smooth between nodes
    let mid_grid = comp.deploy_at(0.5).unwrap();
    for &(r, c) in &[(0, 0), (5, 11), (15, 19)] {
        let v = comp.eval_uv(r as f64, c as f64, 0.5).unwrap();
        assert!((v - mid_grid[r * cols + c]).abs() < 1e-12);
    }
    let interp_pt = comp.eval_uv(5.5, 11.5, 0.5).unwrap();
    assert!(interp_pt.is_finite());
}

#[test]
fn isometry_error_exact_resists_cancellation_and_extreme_scales() {
    // Huge-vs-tiny dynamic range where naive f64 squaring overflows to Inf or loses small terms
    let d_orig = vec![1e200, 1.0, 1e200];
    let d_desp = vec![1e200, 0.0, 1e200];
    let rep = pairwise_isometry_error_exact(&d_orig, &d_desp).unwrap();
    assert!(!rep.has_quire_issue);
    let expected = 1.0 / (2.0_f64.sqrt() * 1e200);
    let rel_err = (rep.error - expected).abs() / expected;
    assert!(rel_err < 1e-14, "rel_err={rel_err}, got={}", rep.error);

    // Tiny scale (1e-250) where naive f64 squaring underflows to 0.0!
    let d_tiny_o = vec![3e-250, 4e-250];
    let d_tiny_d = vec![0.0, 4e-250];
    let rep_tiny = pairwise_isometry_error_exact(&d_tiny_o, &d_tiny_d).unwrap();
    assert!(!rep_tiny.has_quire_issue);
    assert!((rep_tiny.error - 0.6).abs() < 1e-15);

    // Fixed anchor triggers explicit sticky flags instead of silent truncation
    let sat = pairwise_isometry_error_with_base_exp(&[1e120], &[0.0], -128).unwrap();
    assert!(sat.has_quire_issue);
    assert_ne!(sat.ref_meta & VRC_META_SATURATED, 0);

    let drop = pairwise_isometry_error_with_base_exp(&[1e-60], &[0.0], 0).unwrap();
    assert!(drop.has_quire_issue);
    assert_ne!(drop.ref_meta & VRC_META_PRECISION_DROP, 0);
}

#[test]
fn select_interp_mode_gate_and_polar_antiparallel_guard() {
    assert_eq!(DEFAULT_HYPERBOLICITY_GATE_THRESHOLD, 0.25);
    assert_eq!(
        select_interp_mode(0.10, DEFAULT_HYPERBOLICITY_GATE_THRESHOLD).unwrap(),
        SpectralInterpMode::PoincareGeodesic
    );
    assert_eq!(
        select_interp_mode(0.25, DEFAULT_HYPERBOLICITY_GATE_THRESHOLD).unwrap(),
        SpectralInterpMode::PolarGeodesic
    );
    assert_eq!(
        select_interp_mode(0.45, DEFAULT_HYPERBOLICITY_GATE_THRESHOLD).unwrap(),
        SpectralInterpMode::PolarGeodesic
    );
    assert!(select_interp_mode(-0.01, 0.25).is_err());
    assert!(select_interp_mode(f64::NAN, 0.25).is_err());

    // Antiparallel guard (cos_t < -0.99): polar_geodesic must match exact linear chord
    let dim = 8usize;
    let a: Vec<f64> = vec![1.0, 0.0, 0.5, -0.5, 0.2, 0.1, -0.3, 0.4];
    let mut b: Vec<f64> = a.iter().map(|&v| -v).collect();
    b[1] += 0.05; // slight tilt keeping cos_t < -0.99 (~ -0.999)
    let f_pol = WalshSpectralField64::from_dense_pair(
        &a,
        &b,
        1,
        dim,
        dim,
        false,
        0,
        SpectralInterpMode::PolarGeodesic,
    )
    .unwrap();
    let f_lin = WalshSpectralField64::from_dense_pair(
        &a,
        &b,
        1,
        dim,
        dim,
        false,
        0,
        SpectralInterpMode::Linear,
    )
    .unwrap();
    let cp = f_pol.deploy_coeffs(0.4).unwrap();
    let cl = f_lin.deploy_coeffs(0.4).unwrap();
    assert!(fro_diff(&cp, &cl) < 1e-12);
}

#[cfg(feature = "gpu-universal")]
#[test]
fn spectral_align_gpu_parity_cpu_vulkan_cuda() {
    use versorc_math::gpu::{ComputeBackendKind, UniversalComputeContext};

    let cpu = UniversalComputeContext::init_cpu();
    let mut contexts = vec![("CPU-Fallback".to_string(), cpu)];
    if let Ok(vk) = UniversalComputeContext::init_vulkan() {
        let cap = vk.capabilities();
        if cap.backend == ComputeBackendKind::Vulkan {
            contexts.push((format!("Vulkan ({})", cap.device_name), vk));
        }
    }
    if let Ok(cu) = UniversalComputeContext::init_cuda(0) {
        let cap = cu.capabilities();
        if cap.backend == ComputeBackendKind::Cuda {
            contexts.push((format!("CUDA ({})", cap.device_name), cu));
        }
    }
    assert!(!contexts.is_empty());
    println!("Testing GPU parity across {} backend(s):", contexts.len());
    for (label, _) in &contexts {
        println!(" - {label}");
    }

    // Op 0: Walsh deploy (scrambled + polar geodesic)
    let rows = 8usize;
    let dim = 64usize;
    let top_k = 16usize;
    let a64 = rand_mat(rows, dim, 314);
    let b64 = rand_mat(rows, dim, 271);
    let wf = WalshSpectralField64::from_dense_pair(
        &a64,
        &b64,
        rows,
        dim,
        top_k,
        true,
        7,
        SpectralInterpMode::PolarGeodesic,
    )
    .unwrap();
    let mut wa_buf = Vec::new();
    for &idx in &wf.indices {
        wa_buf.push(idx as f32);
    }
    for &v in &wf.coeffs_a {
        wa_buf.push(v as f32);
    }
    let mut wb_buf: Vec<f32> = wf.coeffs_b.iter().map(|&v| v as f32).collect();
    if let Some(s) = wf.signs() {
        wb_buf.extend(s.iter().map(|&v| v as f32));
    }
    let w_ref64 = wf.deploy_at(0.37).unwrap();

    // Op 1: DCT-2 deploy (polar geodesic)
    let gr = 16usize;
    let gc = 12usize;
    let mr = 6usize;
    let mc = 5usize;
    let ga64 = rand_mat(gr, gc, 1234);
    let gb64 = rand_mat(gr, gc, 5678);
    let df = DctSpectralField2D::from_grid_pair(
        &ga64,
        &gb64,
        gr,
        gc,
        mr,
        mc,
        SpectralInterpMode::PolarGeodesic,
    )
    .unwrap();
    let da_buf: Vec<f32> = df.coeffs_a.iter().map(|&v| v as f32).collect();
    let db_buf: Vec<f32> = df.coeffs_b.iter().map(|&v| v as f32).collect();
    let d_ref64 = df.deploy_at(0.42).unwrap();

    // Op 2: Procrustes apply
    let ns = 32usize;
    let da = 12usize;
    let db = 12usize;
    let za64 = rand_mat(ns, da, 42);
    let zb64 = rand_mat(ns, db, 99);
    let pr = orthogonal_procrustes(&za64, &zb64, ns, da, db, false, 1e-12, 64).unwrap();
    let p_ref64 = mat_mul(&za64, &pr.matrix, ns, da, db);
    let za_f32: Vec<f32> = za64.iter().map(|&v| v as f32).collect();
    let r_f32: Vec<f32> = pr.matrix.iter().map(|&v| v as f32).collect();

    // Op 3: Isometry partials
    let len = 1000usize;
    let do64 = rand_mat(1, len, 111);
    let dd64 = rand_mat(1, len, 222);
    let do_f32: Vec<f32> = do64.iter().map(|&v| v as f32).collect();
    let dd_f32: Vec<f32> = dd64.iter().map(|&v| v as f32).collect();
    let iso_ref64 = pairwise_isometry_error_exact(
        &do_f32.iter().map(|&x| x as f64).collect::<Vec<_>>(),
        &dd_f32.iter().map(|&x| x as f64).collect::<Vec<_>>(),
    )
    .unwrap();

    for (label, ctx) in &contexts {
        let w_out = ctx
            .dispatch_spectral_align_batch(&wa_buf, &wb_buf, rows, dim, top_k, 64, 0.37, 0, 1, 1)
            .unwrap();
        let w_err = w_out
            .iter()
            .zip(&w_ref64)
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(w_err < 1e-5, "[{label}] walsh_deploy max_err={w_err}");

        let d_out = ctx
            .dispatch_spectral_align_batch(&da_buf, &db_buf, gr, gc, mr, mc, 0.42, 1, 1, 0)
            .unwrap();
        let d_err = d_out
            .iter()
            .zip(&d_ref64)
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(d_err < 1e-5, "[{label}] dct2_deploy max_err={d_err}");

        let p_out = ctx
            .dispatch_spectral_align_batch(&za_f32, &r_f32, ns, da, db, 0, 0.0, 2, 0, 0)
            .unwrap();
        let p_err = p_out
            .iter()
            .zip(&p_ref64)
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(p_err < 1e-5, "[{label}] procrustes_apply max_err={p_err}");

        let iso_parts = ctx
            .dispatch_spectral_align_batch(&do_f32, &dd_f32, len, 0, 0, 0, 0.0, 3, 0, 0)
            .unwrap();
        let d_sq: f64 = iso_parts.chunks_exact(2).map(|c| c[0] as f64).sum();
        let r_sq: f64 = iso_parts.chunks_exact(2).map(|c| c[1] as f64).sum();
        let iso_gpu = d_sq.sqrt() / r_sq.sqrt();
        assert!(
            (iso_gpu - iso_ref64.error).abs() < 1e-6,
            "[{label}] isometry_partials err={iso_gpu} vs {}",
            iso_ref64.error
        );
    }
}

#[test]
fn affine_ridge_align_matches_nalgebra_and_triggers_ood_fallback() {
    let n = 96usize;
    let da = 6usize;
    let db = 4usize;
    let lam = 1e-2f64;
    let a = rand_mat(n, da, 404);
    let w_true = rand_mat(da, db, 505);
    let b_true = [0.75f64, -1.25, 0.3, 2.1];
    let mut b = mat_mul(&a, &w_true, n, da, db);
    for s in 0..n {
        for j in 0..db {
            b[s * db + j] += b_true[j];
        }
    }

    // 1. In-domain evaluation (same distribution, no fallback)
    let eval_in = rand_mat(32, da, 606);
    let res = affine_ridge_align(
        &a,
        &b,
        n,
        da,
        db,
        lam,
        Some(&eval_in),
        32,
        DEFAULT_MAX_MAHALOBIS_RATIO,
        true,
    )
    .unwrap();
    assert!(!res.fallback_used);
    assert!(res.fallback_reason.is_none());
    assert!(res.coverage_ratio < DEFAULT_MAX_MAHALOBIS_RATIO);

    // Compare directly against nalgebra Cholesky reference
    let ma = DMatrix::from_row_slice(n, da, &a);
    let mb = DMatrix::from_row_slice(n, db, &b);
    let mu_a = ma.row_mean();
    let mu_b = mb.row_mean();
    let mut ac = ma.clone();
    let mut bc = mb.clone();
    for r in 0..n {
        ac.set_row(r, &(ma.row(r) - &mu_a));
        bc.set_row(r, &(mb.row(r) - &mu_b));
    }
    let gram = (&ac.transpose() * &ac) / (n as f64) + DMatrix::identity(da, da) * lam;
    let cross = (&ac.transpose() * &bc) / (n as f64);
    let w_ref = gram.cholesky().unwrap().solve(&cross);
    let b_ref = &mu_b - &mu_a * &w_ref;
    let mut w_err = 0.0f64;
    for i in 0..da {
        for j in 0..db {
            w_err = w_err.max((res.weights[i * db + j] - w_ref[(i, j)]).abs());
        }
    }
    let mut b_err = 0.0f64;
    for j in 0..db {
        b_err = b_err.max((res.bias[j] - b_ref[(0, j)]).abs());
    }
    assert!(w_err < 1e-12, "W mismatch vs nalgebra: {w_err}");
    assert!(b_err < 1e-12, "b mismatch vs nalgebra: {b_err}");

    // Verify apply() reproduces B closely at small lambda
    let pred = res.apply(&a, n).unwrap();
    assert!(fro_diff(&pred, &b) < 0.8);

    // 2. Strong OOD shift triggers automatic orthogonal_procrustes fallback
    let eval_ood: Vec<f64> = rand_mat(24, da, 909)
        .into_iter()
        .map(|v| v * 8.0 + 5.0)
        .collect();
    let res_ood = affine_ridge_align(
        &a,
        &b,
        n,
        da,
        db,
        lam,
        Some(&eval_ood),
        24,
        DEFAULT_MAX_MAHALOBIS_RATIO,
        true,
    )
    .unwrap();
    assert!(res_ood.fallback_used);
    assert_eq!(
        res_ood.fallback_reason.as_deref(),
        Some("ood_coverage_exceeded")
    );
    assert!(res_ood.coverage_ratio > DEFAULT_MAX_MAHALOBIS_RATIO);
    assert!(res_ood.ood_fraction > 0.9);
    let proc_ref = orthogonal_procrustes(&a, &b, n, da, db, false, 1e-12, 64).unwrap();
    assert!(fro_diff(&res_ood.weights, &proc_ref.matrix) < 1e-12);
    assert!(res_ood.bias.iter().all(|&v| v == 0.0));

    // 3. Exact orthogonal-subspace shift (train has dim 4..6 zeroed) triggers fallback cleanly
    let mut a_sub = a.clone();
    for s in 0..n {
        a_sub[s * da + 4] = 0.0;
        a_sub[s * da + 5] = 0.0;
    }
    let mut eval_orth = vec![0.0f64; 16 * da];
    for s in 0..16 {
        eval_orth[s * da + 4] = 1.0;
        eval_orth[s * da + 5] = -1.0;
    }
    let res_sub = affine_ridge_align(
        &a_sub,
        &b,
        n,
        da,
        db,
        1e-3,
        Some(&eval_orth),
        16,
        DEFAULT_MAX_MAHALOBIS_RATIO,
        true,
    )
    .unwrap();
    assert!(res_sub.fallback_used);
    assert_eq!(
        res_sub.fallback_reason.as_deref(),
        Some("ood_coverage_exceeded")
    );
    assert!(res_sub.coverage_ratio > 100.0);
}
