# ============================================================================
# VERSORC-MATH: STAT_MANIFOLD, MANIFOLD_GRID & LATENT_GEOMETRY PYTHON TESTS
# License: Apache-2.0
# ============================================================================

import array
import math
import os
import random
import struct
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import versorc_math as vm
from versorc_math import (
    QuirePrecisionError,
    VersorBufferF64,
    latent_geometry as lg,
    manifold_grid as mg,
    stat_manifold as sm,
)

try:
    import numpy as np  # Optional interop test support only.

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


class TestStatManifoldAndLatentBindings(unittest.TestCase):
    def test_buffer_f64_pep3118_and_slicing(self):
        pt_a = sm.GaussianManifoldPoint64.from_moments(0.0, 1.0)
        pt_b = sm.GaussianManifoldPoint64.from_moments(2.0, 2.0)
        pt_c = sm.GaussianManifoldPoint64.from_moments(3.5, 1.2)
        traj = sm.FisherTrajectory64([pt_a, pt_b, pt_c])

        vels = traj.fisher_velocities()
        self.assertIsInstance(vels, VersorBufferF64)
        self.assertEqual(vels.shape, (2,))
        self.assertEqual(vels.ndim, 1)
        self.assertEqual(vels.size, 2)
        self.assertEqual(vels.dtype, "float64")
        self.assertEqual(vels.nbytes, 16)
        self.assertEqual(struct.unpack("<2d", vels.tobytes()), tuple(vels.tolist()))
        with memoryview(vels) as mv:
            self.assertEqual(mv.format, "d")
            self.assertEqual(mv.shape, (2,))

        mf = traj.momentum_field()
        self.assertIsInstance(mf, VersorBufferF64)
        self.assertEqual(mf.shape, (2, 2))
        self.assertEqual(mf[0].shape, (2,))
        self.assertTrue(math.isclose(mf[0, 0], mf[0][0], rel_tol=0.0, abs_tol=1e-15))
        self.assertEqual(mf[:1].shape, (1, 2))

    def test_stat_manifold_parity_and_families(self):
        # Gaussian Fisher-Rao vs closed-form Atkinson-Mitchell oracle
        g1 = sm.GaussianManifoldPoint64.from_moments(-1.5, 0.7)
        g2 = sm.GaussianManifoldPoint64.from_moments(2.2, 3.1)
        d_disk = g1.fisher_rao_distance(g2)
        d_am = sm.GaussianManifoldPoint64.fisher_rao_distance_moments(-1.5, 0.7, 2.2, 3.1)
        self.assertTrue(math.isclose(d_disk, d_am, rel_tol=1e-12, abs_tol=1e-12))
        mu, sigma = g2.to_moments()
        self.assertTrue(math.isclose(mu, 2.2, rel_tol=1e-12))
        self.assertTrue(math.isclose(sigma, 3.1, rel_tol=1e-12))

        # Recenter preserves pairwise Fisher-Rao distance
        anchor = sm.GaussianManifoldPoint64.from_moments(1.0, 2.5)
        r1 = g1.recenter(anchor)
        r2 = g2.recenter(anchor)
        self.assertTrue(math.isclose(r1.fisher_rao_distance(r2), d_disk, rel_tol=1e-11))
        infill = g1.geodesic_infill(g2, 5)
        self.assertEqual(len(infill), 5)
        ext = g1.extrapolate_from(g2, 1.5)
        self.assertTrue(math.isclose(g1.fisher_rao_distance(ext), 1.5 * d_disk, rel_tol=1e-10))

        # Disjoint changepoint scan peaks at the step location
        series = array.array("d", [10.0 + (i % 3) * 0.5 for i in range(20)] + [30.0 + (i % 3) * 0.5 for i in range(20)])
        scan = sm.FisherTrajectory64.changepoint_disjoint(series, window=8, ddof=0)
        best_idx, best_d = max(scan, key=lambda pair: pair[1])
        self.assertEqual(best_idx, 20)
        self.assertGreater(best_d, 5.0)

        # Sliding window trajectory + barycenters
        traj = sm.FisherTrajectory64.from_sliding_windows(series, window=6, step=2, ddof=0)
        self.assertGreater(len(traj), 5)
        w = [1.0] * len(traj)
        e_mean = traj.einstein_barycenter(w)
        k_mean = traj.karcher_mean(w, tol=1e-12, max_iter=32)
        self.assertIsInstance(e_mean, sm.GaussianManifoldPoint64)
        self.assertIsInstance(k_mean, sm.GaussianManifoldPoint64)
        self.assertEqual(len(traj.turning_angles()), len(traj) - 2)
        self.assertEqual(len(traj.infill_geodesic(0, 1, 4)), 4)
        self.assertEqual(len(traj.recenter_to_origin(anchor)), len(traj))

        # Cauchy family
        c1 = sm.CauchyManifoldPoint64.from_params(0.0, 1.0)
        c2 = sm.CauchyManifoldPoint64.from_params(3.0, 2.0)
        self.assertTrue(
            math.isclose(
                c1.fisher_rao_distance(c2),
                sm.CauchyManifoldPoint64.fisher_rao_distance_params(0.0, 1.0, 3.0, 2.0),
                rel_tol=1e-12,
            )
        )
        loc, scale = c2.to_params()
        self.assertTrue(math.isclose(loc, 3.0, rel_tol=1e-12))
        self.assertTrue(math.isclose(scale, 2.0, rel_tol=1e-12))

        # Exponential family over 600 log-units
        e_lo = sm.ExponentialManifold1D.from_log_rate(-300.0)
        e_hi = sm.ExponentialManifold1D.from_log_rate(300.0)
        self.assertTrue(math.isclose(e_lo.fisher_rao_distance(e_hi), 600.0, abs_tol=1e-12))
        em = sm.ExponentialManifold1D.frechet_mean([e_lo, e_hi], [1.0, 1.0])
        self.assertTrue(math.isclose(em.log_rate, 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(em.rate(), 1.0, abs_tol=1e-12))

        # Product & diagonal Gaussian manifold
        self.assertTrue(math.isclose(sm.product_manifold_distance([3.0, 4.0], [1.0, 1.0]), 5.0, abs_tol=1e-12))
        dg1 = sm.DiagGaussianManifold64.from_activations_exact(
            [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], ddof=0
        )
        dg2 = sm.DiagGaussianManifold64.from_moments([0.0, 0.0], [1.0, 1.0])
        self.assertIsInstance(dg1.means, VersorBufferF64)
        self.assertEqual(dg1.dim(), 2)
        d_diag = dg1.fisher_rao_distance(dg2)
        d_diag_rms = dg1.fisher_rao_distance_rms(dg2)
        self.assertGreater(d_diag, 0.0)
        self.assertTrue(math.isclose(d_diag_rms, d_diag / math.sqrt(2.0), rel_tol=1e-12))

    def test_zero_variance_and_quire_precision_policy(self):
        with self.assertRaises(ValueError):
            sm.GaussianManifoldPoint64.from_samples_exact([5.0, 5.0, 5.0, 5.0], ddof=0)

        with self.assertRaises(ValueError):
            sm.exact_moments_with_base_exp([1.0, 2.0, 3.0], on_quire_issue="ignore")

        # 1e120^2 ~ 2^797 exceeds VrcQuire64 range at base_exp=700? Wait: 2^797 > 2^700+447 -> SATURATED,
        # while 1e-100 at base_exp=-128 -> PRECISION_DROP.
        with self.assertRaises(QuirePrecisionError):
            sm.exact_moments_with_base_exp([1e-100, 2e-100, 3e-100], ddof=1, base_exp=-128)

        rep = sm.exact_moments_with_base_exp(
            [1e-100, 2e-100, 3e-100], ddof=1, base_exp=-128, on_quire_issue="report"
        )
        self.assertFalse(rep["ok"])
        self.assertIsNone(rep["value"])
        self.assertEqual(rep["warnings"], ["QuirePrecisionDrop"])
        self.assertEqual(rep["meta_flags"], sm.VRC_META_PRECISION_DROP)

        ok_rep = sm.GaussianManifoldPoint64.from_samples_exact(
            [1.0, 2.0, 3.0, 4.0], ddof=0, on_quire_issue="report"
        )
        self.assertTrue(ok_rep["ok"])
        self.assertEqual(ok_rep["warnings"], [])
        self.assertEqual(ok_rep["meta_flags"], 0)
        self.assertIsInstance(ok_rep["value"], sm.GaussianManifoldPoint64)

        sat_rep = sm.exact_moments_with_base_exp(
            [1e120, 2e120, 3e120], ddof=1, base_exp=0, on_quire_issue="report"
        )
        self.assertFalse(sat_rep["ok"])
        self.assertIn("QuireSaturated", sat_rep["warnings"])
        self.assertEqual(sat_rep["meta_flags"], sm.VRC_META_SATURATED)

        # Dual base_exp succeeds exactly on 1e120 scale.
        mu, sigma = sm.exact_moments_with_base_exps(
            [1e120, 2e120, 3e120], ddof=1, sum_base_exp=300, var_base_exp=600
        )
        self.assertTrue(math.isclose(mu, 2e120, rel_tol=1e-12))
        self.assertTrue(math.isclose(sigma, 1e120, rel_tol=1e-12))

        # Checked VrcQuire64 static reductions expose meta_flags explicitly.
        s_ok, f_ok = vm.VrcQuire64.sum_f64_exact_checked([1e20, 1.0, -1e20])
        self.assertEqual(s_ok, 1.0)
        self.assertEqual(f_ok, 0)
        _, f_drop = vm.VrcQuire64.sum_f64_exact_checked([1e-100])
        self.assertEqual(f_drop, sm.VRC_META_PRECISION_DROP)
        d_ok, df_ok = vm.VrcQuire64.dot_f32_exact_checked(
            array.array("f", [1.0, 2.0, 3.0]), array.array("f", [4.0, 5.0, 6.0])
        )
        self.assertEqual(d_ok, 32.0)
        self.assertEqual(df_ok, 0)

        # Auto-scaled Quire covers tiny (1e-24) and huge (1e120) scales without drop or saturation.
        mu_t, sd_t = sm.exact_moments_auto_scaled([4.58e-24, 9.16e-24, 1.374e-23], ddof=1)
        self.assertTrue(math.isclose(mu_t, 9.16e-24, rel_tol=1e-12))
        self.assertTrue(math.isclose(sd_t, 4.58e-24, rel_tol=1e-12))
        dg_tiny = sm.DiagGaussianManifold64.from_activations_auto_scaled(
            [[1e-24, 2e-24], [2e-24, 4e-24], [3e-24, 6e-24]], ddof=0
        )
        self.assertEqual(dg_tiny.dim(), 2)

        # Boundary-checked constructors reject points clamped to 1 - EPSILON_BOUNDARY_F64.
        with self.assertRaises(ValueError):
            sm.GaussianManifoldPoint64.from_moments_checked(1e10, 1.0)
        with self.assertRaises(ValueError):
            sm.GaussianManifoldPoint64.from_moments(1e10, 1.0, strict_boundary=True)
        with self.assertRaises(ValueError):
            sm.CauchyManifoldPoint64.from_params_checked(0.0, 1e-16)
        with self.assertRaises(ValueError):
            sm.CauchyManifoldPoint64.from_params(0.0, 1e-16, strict_boundary=True)

    def test_manifold_grid_and_pullback_metric(self):
        vals = [[float((r - 2) ** 2 + (c - 2) ** 2) for c in range(5)] for r in range(5)]
        vals[0][0] = float("nan")
        grid = mg.ManifoldGrid2D(vals, dr=1.0, dc=1.0)
        self.assertEqual((grid.rows, grid.cols), (5, 5))

        deriv = grid.discrete_gradient_and_hessian()
        self.assertTrue(math.isclose(deriv["d_r"][2, 2], 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(deriv["d_rr"][2, 2], 2.0, abs_tol=1e-12))
        self.assertTrue(math.isnan(deriv["d_r"][0, 0]))
        self.assertTrue(deriv["is_interior_stencil"][2][2])
        self.assertFalse(deriv["is_interior_stencil"][0][0])

        curv = grid.gaussian_and_mean_curvature()
        self.assertTrue(math.isclose(curv["gaussian_k"][2, 2], 4.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(curv["mean_h"][2, 2], 2.0, abs_tol=1e-12))

        paths = grid.gradient_flow_paths([(4, 4)])
        self.assertEqual(paths[0][-1], (2, 2))
        status_paths = grid.gradient_flow_paths_with_status([(0, 0), (4, 4)], max_steps=10)
        self.assertEqual(status_paths[0][1], "masked_seed")
        self.assertEqual(status_paths[1][1], "minimum_reached")
        seg = grid.basin_segmentation()
        self.assertEqual(seg["sinks"], [(2, 2)])
        self.assertIsNone(seg["labels"][0][0])

        # Flat plane descriptor grid (r, c) -> identity metric g = I, area = 1
        desc = [[[float(r), float(c), 0.0] for c in range(4)] for r in range(4)]
        pm = mg.pullback_metric_2d(desc, dr=1.0, dc=1.0)
        self.assertTrue(math.isclose(pm["g_rr"][1, 1], 1.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(pm["g_cc"][1, 1], 1.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(pm["g_rc"][1, 1], 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(pm["area_element"][1, 1], 1.0, abs_tol=1e-12))

    def test_latent_geometry_end_to_end(self):
        rng = random.Random(99)
        n, d = 24, 128
        x = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
        y = [list(reversed(row)) for row in x]

        self.assertTrue(math.isclose(lg.linear_cka(x, y), 1.0, abs_tol=1e-12))

        er_ev = lg.effective_rank_from_eigenvalues([1.0, 1.0, 1.0, 1.0])
        self.assertTrue(math.isclose(er_ev["effective_rank"], 4.0, abs_tol=1e-12))
        er = lg.effective_rank_from_activations(x)
        fast = lg.fast_spectral_ranks(x)
        self.assertGreaterEqual(fast["stable_rank"], 1.0 - 1e-9)
        self.assertLessEqual(fast["stable_rank"], fast["renyi2_rank"] + 1e-6)
        self.assertLessEqual(fast["renyi2_rank"], er["effective_rank"] + 1e-5)

        dm_x = lg.pairwise_euclidean_distances(x)
        dm_y = lg.pairwise_euclidean_distances(y)
        self.assertIsInstance(dm_x, VersorBufferF64)
        self.assertEqual(dm_x.shape, (n, n))
        self.assertTrue(math.isclose(lg.knn_recall_at_k(dm_x, dm_y, k=5), 1.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(lg.distance_matrix_correlation(dm_x, dm_y), 1.0, abs_tol=1e-12))

        # Exact 4-node star tree has Gromov delta == 0
        tree = [
            [0.0, 1.0, 2.0, 2.0],
            [1.0, 0.0, 1.0, 1.0],
            [2.0, 1.0, 0.0, 2.0],
            [2.0, 1.0, 2.0, 0.0],
        ]
        gr = lg.gromov_delta_hyperbolicity(tree, max_quadruples=100, seed=7)
        self.assertTrue(math.isclose(gr["delta_relative"], 0.0, abs_tol=1e-12))

        rd = lg.rate_distortion_profile(x, knn_k=5, apply_walsh=True, walsh_seed=11)
        self.assertEqual(len(rd), 4)
        self.assertEqual([r["codec"] for r in rd], [
            "E8Dp4aPair128",
            "Clifford4Dp4aPair128",
            "TurboQuantBlock64",
            "KvQ8Block64",
        ])

        labels = [i % 3 for i in range(n)]
        audit = lg.analyze_layer_attractors([x, y], labels=labels, k=5)
        self.assertEqual(audit["drift_recurrence"]["cka_matrix"].shape, (2, 2))
        self.assertTrue(math.isclose(audit["drift_recurrence"]["cka_matrix"][0, 1], 1.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(audit["drift_recurrence"]["bw_distance_matrix"][0, 1], 0.0, abs_tol=1e-6))
        self.assertEqual(len(audit["splits"]), 2)
        self.assertEqual(len(audit["twonn_dims"]), 2)
        self.assertIn("finite_sample_warning", audit["twonn_dims"][0])
        self.assertTrue(audit["twonn_dims"][0]["finite_sample_warning"])
        self.assertEqual(len(audit["basin_cohesion"]), 2)

        # Centered cone-anisotropy removal check
        mean_bias = [100.0] * d
        x_biased = [[v + b for v, b in zip(row, mean_bias)] for row in x]
        x_biased_next = [[v * 0.5 + b for v, b in zip(row, mean_bias)] for row in x]
        self.assertTrue(
            math.isclose(lg.local_contraction_rate(x_biased, x_biased_next, centered=True), 0.0, abs_tol=1e-6)
        )
        coh_raw = lg.basin_cohesion_from_activations(x_biased, labels, k=5, centered=False)
        coh_cen = lg.basin_cohesion_from_activations(x_biased, labels, k=5, centered=True)
        self.assertIn("mean_silhouette", coh_raw)
        self.assertIn("mean_silhouette", coh_cen)
        audit_cen = lg.analyze_layer_attractors([x_biased, x_biased_next], labels=labels, k=5, centered=True)
        self.assertTrue(math.isclose(audit_cen["contraction_rates"][0], 0.0, abs_tol=1e-6))
        # High-dim small-N triggers finite_sample_warning in intrinsic_dim_twonn
        tw = lg.intrinsic_dim_twonn(dm_x, trim_quantile=0.85)
        self.assertTrue(tw["finite_sample_warning"])
        self.assertIn("discarded_points", tw)

        # Complete PyO3 wiring check for newly connected audit APIs
        evals, evecs = lg.jacobi_symmetric_eigenpairs([[2e-12, 1e-12], [1e-12, 2e-12]])
        self.assertTrue(math.isclose(evals[0], 3e-12, rel_tol=1e-10))
        self.assertEqual(evecs.shape, (2, 2))
        ev_only = lg.jacobi_symmetric_eigenvalues([[2e-12, 1e-12], [1e-12, 2e-12]])
        self.assertTrue(math.isclose(ev_only[1], 1e-12, rel_tol=1e-10))
        ev_rsvd = lg.randomized_svd_eigenvalues(x, target_rank=4, oversample=4, power_iters=2, seed=7)
        self.assertEqual(len(ev_rsvd), 4)
        er_rsvd = lg.effective_rank_from_activations_rsvd(x, target_rank=8, oversample=4, power_iters=2, seed=7)
        self.assertTrue(er_rsvd["is_approx"])
        self.assertIsNotNone(er_rsvd["rsvd_tail_energy_ratio"])
        self.assertFalse(er["is_approx"])
        self.assertFalse(fast["is_approx"])
        self.assertFalse(gr["sampled"])
        with self.assertRaises(ValueError):
            lg.bures_wasserstein_distance_sq([[1.0, 0.0], [0.0, -0.5]], [[1.0, 0.0], [0.0, 1.0]])

        # Unbiased CKA vs biased CKA null control
        z_ind = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
        cka_b = lg.linear_cka(x, z_ind)
        cka_u = lg.linear_cka_unbiased(x, z_ind)
        self.assertGreater(cka_b, 0.5)
        self.assertLess(abs(cka_u), 0.35)
        self.assertTrue(math.isclose(lg.linear_cka(x, z_ind, unbiased=True), cka_u, abs_tol=1e-12))

        # PoincarePoint64 exponential/log maps, geodesic_arc, and karcher_mean_with_report
        p0 = vm.PoincarePoint64([0.1, -0.2])
        p1 = vm.PoincarePoint64([0.3, 0.4])
        v0 = p0.log_map_zero()
        self.assertTrue(math.isclose(vm.PoincarePoint64.exp_map_zero(v0).geodesic_distance(p0), 0.0, abs_tol=1e-12))
        v = p0.log_map(p1)
        self.assertTrue(math.isclose(p0.exp_map(v).geodesic_distance(p1), 0.0, abs_tol=1e-11))
        self.assertEqual(len(p0.geodesic_arc(p1, 5)), 5)
        pk = vm.PoincarePoint64.karcher_mean_with_report([p0, p1], [1.0, 1.0], tol=1e-12, max_iter=32)
        self.assertTrue(pk["converged"])

        consec, mat = lg.knn_persistence([dm_x, dm_y], k=5)
        self.assertTrue(math.isclose(consec[0], 1.0, abs_tol=1e-12))
        self.assertEqual(mat.shape, (2, 2))

        traj = sm.FisherTrajectory64(
            [
                sm.GaussianManifoldPoint64.from_moments(0.0, 1.0),
                sm.GaussianManifoldPoint64.from_moments(0.05, 1.02),
                sm.GaussianManifoldPoint64.from_moments(0.08, 1.03),
            ]
        )
        rep = lg.analyze_layer_trajectory(traj, vel_tol=0.25, patience=2, angle_tol=0.5)
        self.assertEqual(rep["early_exit_layer"], 0)
        cfg = lg.TrajectoryConfig(vel_tol=0.25, patience=2, angle_tol=0.5)
        rep_cfg = lg.analyze_layer_trajectory_with_config(traj, cfg)
        self.assertEqual(rep_cfg["early_exit_layer"], 0)
        krep = traj.karcher_mean_with_report([1.0, 1.0, 1.0], tol=1e-12, max_iter=32)
        self.assertTrue(krep["converged"])

    @unittest.skipUnless(HAS_NUMPY, "NumPy optional zero-copy/stride checks require numpy")
    def test_numpy_zero_copy_and_non_contiguous_rejection(self):
        # Zero-copy output VersorBufferF64
        pt_a = sm.GaussianManifoldPoint64.from_moments(0.0, 1.0)
        pt_b = sm.GaussianManifoldPoint64.from_moments(1.5, 2.0)
        vels = sm.FisherTrajectory64([pt_a, pt_b]).fisher_velocities()
        arr_out = np.asarray(vels)
        self.assertEqual(arr_out.dtype, np.float64)
        self.assertTrue(np.shares_memory(arr_out, memoryview(vels)))

        # Non-contiguous 1D f64 slice rejected explicitly
        x1 = np.arange(40, dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            sm.exact_moments_with_base_exp(x1[::2])
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            sm.FisherTrajectory64.changepoint_disjoint(x1[::2], window=5)

        # Fortran-order 2D f64 rejected explicitly
        g_f = np.asfortranarray(np.zeros((4, 5), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            mg.ManifoldGrid2D(g_f)
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            sm.DiagGaussianManifold64.from_activations_exact(g_f)

        # Non-contiguous 3D f64 rejected explicitly
        d_nc = np.zeros((4, 4, 6), dtype=np.float64)[:, :, ::2]
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            mg.pullback_metric_2d(d_nc)

        # Non-contiguous 2D f32 rejected explicitly (single & multi-layer)
        a_f32_f = np.asfortranarray(np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32))
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            lg.effective_rank_from_activations(a_f32_f)
        with self.assertRaisesRegex(ValueError, "ascontiguousarray"):
            lg.analyze_layer_attractors([a_f32_f])

        # Wrong dtype rejected cleanly
        with self.assertRaisesRegex(ValueError, "float64"):
            mg.ManifoldGrid2D(np.zeros((4, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "float32"):
            lg.effective_rank_from_activations(np.zeros((8, 16), dtype=np.float64))

        # C-contiguous inputs pass seamlessly
        a_c = np.ascontiguousarray(a_f32_f)
        res = lg.effective_rank_from_activations(a_c)
        self.assertGreater(res["effective_rank"], 1.0)
        self.assertIs(vm.QuirePrecisionError, QuirePrecisionError)

    def test_topology_conditioning_and_stat_latent_self_alias(self):
        vals = [[5.0, 0.0, 2.0, 4.0, 2.5, 1.0, 6.0]]
        grid = mg.ManifoldGrid2D(vals, dr=1.0, dc=1.0)
        sub = grid.persistence_0d_sublevel(connectivity=4)
        sup = grid.persistence_0d_superlevel(connectivity=4)
        self.assertEqual(len(sub), 2)
        self.assertTrue(sub[0]["essential"])
        self.assertEqual(sub[1]["death_rc"], (0, 3))
        self.assertEqual(sup[0]["birth_rc"], (0, 6))
        self.assertEqual(
            mg.betti0_curve_1d(
                [5.0, 1.0, 3.0, 0.0, 4.0, 2.0, 6.0],
                [1.0, 0.0, 4.0, 5.0, 2.5, 2.0, 6.0],
                [-1.0, 0.5, 2.0, 3.0, 4.0, 7.0],
            ),
            [0, 1, 2, 2, 1, 1],
        )
        desc = [[[float(r + c), float(2 * (r + c))] for c in range(3)] for r in range(3)]
        pb = mg.pullback_metric_2d(desc, include_conditioning=True, inverse_reg=1e-2)
        self.assertTrue(math.isinf(pb["condition_number"][1, 1]))
        self.assertIn("inv_g_rr", pb)

        # Self-aliasing read-only inputs must never deadlock on CPU or GPU backends.
        x = [float((i * 17) % 13) * 0.25 for i in range(16 * 8)]
        for mode in ("cpu", "auto"):
            ctx = vm.UniversalComputeContext.init(mode, warn_on_fallback=False)
            bx = ctx.upload(x)
            bo = ctx.alloc(16 * 16)
            ctx.dispatch_stat_latent_batch_device(bx, bx, bo, 16, 16, 8, 2, True)
            out = bo.download().tolist()
            self.assertEqual(len(out), 256)
            self.assertAlmostEqual(out[0], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
