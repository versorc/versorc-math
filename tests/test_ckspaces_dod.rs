use versorc_math::prelude::*;

#[test]
fn test_cayley_klein_tau_metric_transitions() {
    let x = [0.2f32, 0.1, 0.0];
    let y = [0.4f32, -0.1, 0.2];

    // 1. Hyperbolic branch (tau = -1.0)
    let space_hyp = CayleyKleinSpace::new(-1.0);
    let d_hyp = space_hyp.geodesic_distance(&x, &y);
    assert!(d_hyp > 0.0);

    // 2. Euclidean limit (tau = 0.0): matches conformal_factor(0) == 2.0 and both tau -> 0^- / 0^+ limits
    let space_euc = CayleyKleinSpace::new(0.0);
    let d_euc = space_euc.geodesic_distance(&x, &y);
    let expected_euc =
        2.0 * ((0.2 - 0.4f32).powi(2) + (0.1 - (-0.1f32)).powi(2) + (0.0 - 0.2f32).powi(2)).sqrt();
    assert!((d_euc - expected_euc).abs() < 1e-6);

    // Continuity across |tau| = 1e-7 threshold (no 2x jump)
    let d_neg = CayleyKleinSpace::new(-2e-7).geodesic_distance(&x, &y);
    let d_pos = CayleyKleinSpace::new(2e-7).geodesic_distance(&x, &y);
    assert!(
        (d_neg - d_euc).abs() < 1e-4,
        "tau=-2e-7 jumped vs tau=0: {d_neg} vs {d_euc}"
    );
    assert!(
        (d_pos - d_euc).abs() < 1e-4,
        "tau=+2e-7 jumped vs tau=0: {d_pos} vs {d_euc}"
    );

    // 3. Spherical / Elliptic branch (tau = +1.0)
    let space_ell = CayleyKleinSpace::new(1.0);
    let d_ell = space_ell.geodesic_distance(&x, &y);
    assert!(d_ell > 0.0);

    // Invariants: All metrics are strictly positive for non-coincident points
    assert!(d_hyp > 0.0, "Hyperbolic distance must be positive");
    assert!(d_euc > 0.0, "Euclidean distance must be positive");
    assert!(d_ell > 0.0, "Elliptic distance must be positive");

    // Hyperbolic metric expands distances relative to Euclidean coordinate distance
    assert!(
        d_hyp > d_euc,
        "Hyperbolic metric should expand distances compared to Euclidean: {} vs {}",
        d_hyp,
        d_euc
    );

    // Conformal projection test
    let proj = space_hyp.project_to_euclidean(&x);
    assert_eq!(proj.len(), 3);
}

#[test]
fn test_eisenstein_a3_kissing_number_and_conversions() {
    // 1. Validate all 12 kissing root neighbors have discrete squared distance D_{A_3}^2 == 1
    let neighbors = EisensteinA3Lattice::generate_12_neighbors();
    assert_eq!(neighbors.len(), EISENSTEIN_KISSING_NUMBER);

    for n in &neighbors {
        let d_sq = EisensteinA3Lattice::distance_sq(n[0], n[1], n[2]);
        assert_eq!(
            d_sq, 1,
            "Nearest neighbor {:?} must have distance squared == 1",
            n
        );
        let euc = EisensteinA3Lattice::to_euclidean(n[0], n[1], n[2]);
        let euc_sq = euc[0] * euc[0] + euc[1] * euc[1] + euc[2] * euc[2];
        assert!(
            (euc_sq - 1.0).abs() < 1e-5,
            "Nearest neighbor {:?} Euclidean norm^2 must equal 1.0, got {}",
            n,
            euc_sq
        );
    }

    // Verify exact CVP optimality on non-lattice point where greedy Babai rounding fails
    let query = [0.0f32, 0.5, 0.40];
    let cvp = EisensteinA3Lattice::from_euclidean(query[0], query[1], query[2]);
    assert_eq!(cvp, [1, 1, 1]);
    let cvp_euc = EisensteinA3Lattice::to_euclidean(cvp[0], cvp[1], cvp[2]);
    let best_d2 = (cvp_euc[0] - query[0]).powi(2)
        + (cvp_euc[1] - query[1]).powi(2)
        + (cvp_euc[2] - query[2]).powi(2);
    for u in -2..=2 {
        for v in -2..=2 {
            for w in -2..=2 {
                let p = EisensteinA3Lattice::to_euclidean(u, v, w);
                let d2 = (p[0] - query[0]).powi(2)
                    + (p[1] - query[1]).powi(2)
                    + (p[2] - query[2]).powi(2);
                assert!(best_d2 <= d2 + 1e-5);
            }
        }
    }

    // 2. Continuous <-> Discrete roundtrip
    let origin_coords = EisensteinA3Lattice::to_euclidean(0, 0, 0);
    assert_eq!(origin_coords, [0.0, 0.0, 0.0]);

    let (u, v, w) = (2, -1, 3);
    let pt3d = EisensteinA3Lattice::to_euclidean(u, v, w);
    let rounded = EisensteinA3Lattice::from_euclidean(pt3d[0], pt3d[1], pt3d[2]);
    assert_eq!(
        rounded,
        [u, v, w],
        "Eisenstein lattice roundtrip failed: {:?} vs {:?}",
        rounded,
        [u, v, w]
    );

    // 3. Poincaré projection
    let p3d = EisensteinA3Lattice::to_poincare(u, v, w, 0.1);
    let norm_p3d = (p3d[0] * p3d[0] + p3d[1] * p3d[1] + p3d[2] * p3d[2]).sqrt();
    assert!(
        norm_p3d < 1.0,
        "Eisenstein Poincaré projection must strictly reside inside unit ball: norm={}",
        norm_p3d
    );
}

#[test]
fn test_data_oriented_design_64byte_cache_alignment() {
    // 1. Memory alignment invariants: strictly 64 bytes (1 L1d cache line)
    assert_eq!(std::mem::size_of::<Universal64Accumulator>(), 64);
    assert_eq!(std::mem::align_of::<Universal64Accumulator>(), 64);

    assert_eq!(std::mem::size_of::<Universal64Chunk>(), 64);
    assert_eq!(std::mem::align_of::<Universal64Chunk>(), 64);

    // 2. SoABatch16: 4 contiguous 64-byte cache lines = 256 bytes
    assert_eq!(std::mem::size_of::<SoABatch16>(), 256);
    assert_eq!(std::mem::align_of::<SoABatch16>(), 64);

    // 3. Test balanced horizontal reduction on 64-byte accumulator
    let mut acc = Universal64Accumulator::zero();
    for (i, lane) in acc.lanes.iter_mut().enumerate() {
        *lane = (i + 1) as f32; // Sum 1..16 = 136
    }
    assert_eq!(acc.horizontal_sum(), 136.0f32);
}

#[test]
fn test_soa_batch_cache_line_operations() {
    // Create two batches of 16 3D points
    let mut pts_a = [[0.0f32; 3]; 16];
    let mut pts_b = [[0.0f32; 3]; 16];

    for i in 0..16 {
        pts_a[i] = [0.1 * (i as f32), 0.05 * (i as f32), -0.02 * (i as f32)];
        pts_b[i] = [0.05 * (i as f32), -0.05 * (i as f32), 0.04 * (i as f32)];
    }

    let batch_a = SoABatch16::from_aos_3d(&pts_a);
    let batch_b = SoABatch16::from_aos_3d(&pts_b);

    // 1. Batch geodesic distance under Hyperbolic Cayley-Klein space (tau = -0.5)
    let space_hyp = CayleyKleinSpace::new(-0.5);
    let dist_accum = batch_a.batch_geodesic_distance(&batch_b, &space_hyp);
    assert_eq!(std::mem::size_of_val(&dist_accum), 64);

    for i in 0..16 {
        let expected = space_hyp.geodesic_distance(&pts_a[i], &pts_b[i]);
        assert!(
            (dist_accum.lanes[i] - expected).abs() < 1e-5,
            "Geodesic distance lane {i} diverged from scalar: {} vs {expected}",
            dist_accum.lanes[i]
        );
    }

    // 2. Batch Eisenstein A3 conversion must match scalar CVP on every lane
    let (u_arr, v_arr, w_arr) = batch_a.batch_to_eisenstein_a3();
    for i in 0..16 {
        let expected = EisensteinA3Lattice::from_euclidean(pts_a[i][0], pts_a[i][1], pts_a[i][2]);
        assert_eq!([u_arr[i], v_arr[i], w_arr[i]], expected);
    }

    // 3. Batch planar spinor rotation in cache must match exact 2D rotation on every lane
    let mut batch_rot = batch_a;
    let cos_45 = std::f32::consts::FRAC_1_SQRT_2;
    let sin_45 = std::f32::consts::FRAC_1_SQRT_2;
    batch_rot.batch_planar_spinor_rotate(cos_45, sin_45);

    for i in 0..16 {
        let ex = batch_a.x[i] * cos_45 - batch_a.y[i] * sin_45;
        let ey = batch_a.x[i] * sin_45 + batch_a.y[i] * cos_45;
        assert!((batch_rot.x[i] - ex).abs() < 1e-6);
        assert!((batch_rot.y[i] - ey).abs() < 1e-6);
        assert_eq!(batch_rot.z[i], batch_a.z[i]);
    }
}
