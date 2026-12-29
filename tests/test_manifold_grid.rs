// ============================================================================
// VERSORC-MATH: 2D DISCRETE DIFFERENTIAL GEOMETRY & FLOWS AUDIT
// License: Apache-2.0
// ============================================================================

use versorc_math::manifold_grid::{
    betti0_curve_1d, pullback_metric_2d, ManifoldGrid2D, ManifoldGridError,
};

#[test]
fn test_paraboloid_saddle_and_sphere_curvatures() {
    let (rows, cols) = (7usize, 7usize);
    let (dr, dc) = (0.5_f64, 0.5_f64);
    let center = 3 * cols + 3;

    // 1. Paraboloid bowl phi = r^2 + c^2: exact K = +4, H = +2 at vertex.
    let mut bowl = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let x = (r as f64 - 3.0) * dr;
        for c in 0..cols {
            let y = (c as f64 - 3.0) * dc;
            bowl.push(x * x + y * y);
        }
    }
    let grid_bowl = ManifoldGrid2D::new(rows, cols, dr, dc, bowl).unwrap();
    let curv_bowl = grid_bowl.gaussian_and_mean_curvature();
    assert!((curv_bowl.gaussian_k[center] - 4.0).abs() < 1e-12);
    assert!((curv_bowl.mean_h[center] - 2.0).abs() < 1e-12);
    // Border cells lack collinear neighbors for second derivatives -> NaN (never fabricated).
    assert!(curv_bowl.gaussian_k[0].is_nan());
    assert!(curv_bowl.mean_h[0].is_nan());

    // 2. Saddle phi = r^2 - c^2: exact K = -4, H = 0 at saddle point.
    let mut saddle = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let x = (r as f64 - 3.0) * dr;
        for c in 0..cols {
            let y = (c as f64 - 3.0) * dc;
            saddle.push(x * x - y * y);
        }
    }
    let grid_saddle = ManifoldGrid2D::new(rows, cols, dr, dc, saddle).unwrap();
    let curv_saddle = grid_saddle.gaussian_and_mean_curvature();
    assert!((curv_saddle.gaussian_k[center] + 4.0).abs() < 1e-12);
    assert!(curv_saddle.mean_h[center].abs() < 1e-12);

    // 3. Lower spherical cap phi = -sqrt(R^2 - r^2 - c^2) (R = 5): K = 1/25, H = +1/5.
    let r_sph = 5.0_f64;
    let h = 0.1_f64;
    let mut cap = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let x = (r as f64 - 3.0) * h;
        for c in 0..cols {
            let y = (c as f64 - 3.0) * h;
            cap.push(-(r_sph * r_sph - x * x - y * y).sqrt());
        }
    }
    let grid_cap = ManifoldGrid2D::new(rows, cols, h, h, cap).unwrap();
    let curv_cap = grid_cap.gaussian_and_mean_curvature();
    for r in 1..(rows - 1) {
        for c in 1..(cols - 1) {
            let k = r * cols + c;
            assert!((curv_cap.gaussian_k[k] - 1.0 / 25.0).abs() < 1e-3);
            assert!((curv_cap.mean_h[k] - 1.0 / 5.0).abs() < 1e-3);
        }
    }
}

#[test]
fn test_pullback_metric_and_nan_mask_handling() {
    let (rows, cols, dim) = (5usize, 5usize, 3usize);
    let (dr, dc) = (0.5_f64, 0.25_f64);

    // Linear embedding x(r, c) = [3*r, -2*c, 4*r] -> g_rr = 25, g_rc = 0, g_cc = 4, area = 10.
    let mut desc = vec![0.0_f64; rows * cols * dim];
    for r in 0..rows {
        let rv = (r as f64) * dr;
        for c in 0..cols {
            let cv = (c as f64) * dc;
            let base = (r * cols + c) * dim;
            desc[base] = 3.0 * rv;
            desc[base + 1] = -2.0 * cv;
            desc[base + 2] = 4.0 * rv;
        }
    }
    // Mask one corner cell with NaN; interior cells unaffected.
    desc[0] = f64::NAN;
    let pm = pullback_metric_2d(&desc, rows, cols, dim, dr, dc).unwrap();
    assert!(pm.g_rr[0].is_nan());
    for r in 1..(rows - 1) {
        for c in 1..(cols - 1) {
            let k = r * cols + c;
            assert!((pm.g_rr[k] - 25.0).abs() < 1e-12);
            assert!(pm.g_rc[k].abs() < 1e-12);
            assert!((pm.g_cc[k] - 4.0).abs() < 1e-12);
            assert!((pm.area_element[k] - 10.0).abs() < 1e-12);
        }
    }
    // One-sided boundary cells stay finite and exact for linear map.
    let edge = 2 * cols;
    assert!((pm.g_rr[edge] - 25.0).abs() < 1e-12);
    assert!((pm.g_cc[edge] - 4.0).abs() < 1e-12);

    // Consistency with Monge-patch first fundamental form.
    let mut phi = Vec::with_capacity(rows * cols);
    let mut patch = vec![0.0_f64; rows * cols * 3];
    for r in 0..rows {
        let rv = (r as f64) * dr;
        for c in 0..cols {
            let cv = (c as f64) * dc;
            let z = 0.3 * rv * rv - 0.2 * rv * cv + 0.5 * cv * cv;
            phi.push(z);
            let base = (r * cols + c) * 3;
            patch[base] = rv;
            patch[base + 1] = cv;
            patch[base + 2] = z;
        }
    }
    let grid = ManifoldGrid2D::new(rows, cols, dr, dc, phi).unwrap();
    let derivs = grid.discrete_gradient_and_hessian();
    let pm_patch = pullback_metric_2d(&patch, rows, cols, 3, dr, dc).unwrap();
    let mid = 2 * cols + 2;
    assert!((pm_patch.g_rr[mid] - (1.0 + derivs.d_r[mid].powi(2))).abs() < 1e-12);
    assert!((pm_patch.g_rc[mid] - (derivs.d_r[mid] * derivs.d_c[mid])).abs() < 1e-12);
    assert!((pm_patch.g_cc[mid] - (1.0 + derivs.d_c[mid].powi(2))).abs() < 1e-12);
}

#[test]
fn test_double_well_gradient_flow_and_basin_segmentation() {
    // Two wells at (2, 3) and (6, 3) separated by a ridge at r = 4, plus NaN border corners.
    let (rows, cols) = (9usize, 7usize);
    let mut values = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            if (r == 0 && c == 0) || (r == rows - 1 && c == cols - 1) {
                values.push(f64::NAN);
            } else {
                let d1 = ((r as f64) - 2.0).powi(2) + ((c as f64) - 3.0).powi(2);
                let d2 = ((r as f64) - 6.0).powi(2) + ((c as f64) - 3.0).powi(2);
                values.push(d1.min(d2));
            }
        }
    }
    let grid = ManifoldGrid2D::new(rows, cols, 1.0, 1.0, values).unwrap();
    let seg = grid.basin_segmentation();
    assert_eq!(seg.sinks.len(), 2);
    assert!(seg.sinks.contains(&(2, 3)));
    assert!(seg.sinks.contains(&(6, 3)));
    assert_eq!(seg.labels[0], None);
    assert_eq!(seg.labels[rows * cols - 1], None);

    let top_basin = seg.labels[2 * cols + 3].unwrap();
    let bot_basin = seg.labels[6 * cols + 3].unwrap();
    assert_ne!(top_basin, bot_basin);
    for r in 0..=3 {
        for c in 0..cols {
            if let Some(lbl) = seg.labels[r * cols + c] {
                assert_eq!(lbl, top_basin);
            }
        }
    }
    for r in 5..rows {
        for c in 0..cols {
            if let Some(lbl) = seg.labels[r * cols + c] {
                assert_eq!(lbl, bot_basin);
            }
        }
    }

    let paths = grid
        .gradient_flow_paths(&[(0, 6), (8, 0), (0, 0)], 32)
        .unwrap();
    assert_eq!(*paths[0].last().unwrap(), (2, 3));
    assert_eq!(*paths[1].last().unwrap(), (6, 3));
    assert!(paths[2].is_empty());

    // Error guards.
    assert_eq!(
        ManifoldGrid2D::new(0, 3, 1.0, 1.0, vec![]).unwrap_err(),
        ManifoldGridError::EmptyGrid
    );
    assert_eq!(
        ManifoldGrid2D::new(2, 2, 0.0, 1.0, vec![0.0; 4]).unwrap_err(),
        ManifoldGridError::InvalidSpacing
    );
    assert_eq!(
        ManifoldGrid2D::new(2, 2, 1.0, 1.0, vec![0.0; 3]).unwrap_err(),
        ManifoldGridError::LengthMismatch {
            expected: 4,
            got: 3
        }
    );
    assert_eq!(
        grid.gradient_flow_paths(&[(99, 0)], 8).unwrap_err(),
        ManifoldGridError::OutOfBounds { r: 99, c: 0 }
    );
    assert_eq!(
        pullback_metric_2d(&[], 2, 2, 0, 1.0, 1.0).unwrap_err(),
        ManifoldGridError::ZeroDescriptorDim
    );
}

#[test]
fn test_persistence_0d_betti0_and_metric_conditioning() {
    // Double-well 1D-embedded-in-2D grid (1 x 7): wells at col 1 (0.0) and col 5 (1.0), saddle at col 3 (4.0).
    let vals = vec![5.0, 0.0, 2.0, 4.0, 2.5, 1.0, 6.0];
    let grid = ManifoldGrid2D::new(1, 7, 1.0, 1.0, vals).unwrap();
    let sub = grid.persistence_0d_sublevel(4).unwrap();
    assert_eq!(sub.len(), 2);
    assert!(sub[0].essential);
    assert_eq!(sub[0].birth_rc, (0, 1));
    assert_eq!(sub[0].death_rc, None);
    assert!((sub[0].lifespan - 6.0).abs() < 1e-12);
    assert!(!sub[1].essential);
    assert_eq!(sub[1].birth_rc, (0, 5));
    assert_eq!(sub[1].death_rc, Some((0, 3)));
    assert!((sub[1].lifespan - 3.0).abs() < 1e-12);

    // Superlevel peaks at col 0 (5.0) and col 6 (6.0), merging at col 1 (0.0) -> birth=5.0, death=0.0.
    let sup = grid.persistence_0d_superlevel(4).unwrap();
    assert_eq!(sup[0].birth_rc, (0, 6));
    assert!(sup[0].essential);
    assert_eq!(sup[1].birth_rc, (0, 0));
    assert_eq!(sup[1].death_rc, Some((0, 1)));
    assert!((sup[1].lifespan - 5.0).abs() < 1e-12);

    assert_eq!(
        grid.persistence_0d_sublevel(6).unwrap_err(),
        ManifoldGridError::InvalidConnectivity { connectivity: 6 }
    );

    // Unsorted coordinates fed into betti0_curve_1d.
    let coords = [5.0, 1.0, 3.0, 0.0, 4.0, 2.0, 6.0];
    let values = [1.0, 0.0, 4.0, 5.0, 2.5, 2.0, 6.0];
    let b0 = betti0_curve_1d(&coords, &values, &[-1.0, 0.5, 2.0, 3.0, 4.0, 7.0]).unwrap();
    assert_eq!(b0, vec![0, 1, 2, 2, 1, 1]);

    // NaN-masked 2D grid with 8-connectivity merges diagonal wells immediately.
    let diag = vec![0.0, 9.0, 9.0, 0.5];
    let g_diag = ManifoldGrid2D::new(2, 2, 1.0, 1.0, diag).unwrap();
    let p4 = g_diag.persistence_0d_sublevel(4).unwrap();
    let p8 = g_diag.persistence_0d_sublevel(8).unwrap();
    assert!((p4[1].death - 9.0).abs() < 1e-12);
    assert_eq!(p8.len(), 1); // diagonal cells connect immediately at birth 0.5

    // Conditioning & regularized inverse on a rank-deficient 1D-ridge embedding x(r, c) = [r + c, 2*(r + c)].
    let (rows, cols, dim) = (3usize, 3usize, 2usize);
    let mut desc = Vec::with_capacity(rows * cols * dim);
    for r in 0..rows {
        for c in 0..cols {
            let t = (r + c) as f64;
            desc.push(t);
            desc.push(2.0 * t);
        }
    }
    let pm = pullback_metric_2d(&desc, rows, cols, dim, 1.0, 1.0).unwrap();
    let cond = pm.condition_numbers();
    assert!((cond.lambda_max[4] - 10.0).abs() < 1e-12);
    assert!(cond.lambda_min[4] < 1e-12);
    assert!(cond.condition_number[4].is_infinite());

    assert_eq!(
        pm.regularized_inverse(0.0).unwrap_err(),
        ManifoldGridError::InvalidRegularization
    );
    let inv = pm.regularized_inverse(1e-2).unwrap();
    // Verify (g + reg*I) * inv = I at center cell (4).
    let (a, b, d) = (pm.g_rr[4] + 1e-2, pm.g_rc[4], pm.g_cc[4] + 1e-2);
    let (ia, ib, id) = (inv.g_rr[4], inv.g_rc[4], inv.g_cc[4]);
    assert!((a * ia + b * ib - 1.0).abs() < 1e-12);
    assert!((a * ib + b * id).abs() < 1e-12);
    assert!((b * ia + d * ib).abs() < 1e-12);
    assert!((b * ib + d * id - 1.0).abs() < 1e-12);
}
