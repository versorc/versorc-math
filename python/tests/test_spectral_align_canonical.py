# ============================================================================
# VERSORC-MATH: PYTHON DOMAIN & PARITY TESTS FOR CANONICAL METHODS
#   - latent_geometry.orthogonal_procrustes / _from_cross_cov
#   - spectral_field.WalshSpectralField64 / DctSpectralField2D
#   - latent_geometry.pairwise_isometry_error_exact / _with_base_exp
#   - GpuComputeContext.dispatch_spectral_align_batch (CPU/Vulkan/CUDA)
# License: Apache-2.0
# ============================================================================

import math
import random
import unittest

import versorc_math as vm


def _rand_2d(rows, cols, seed):
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _matmul(a, b):
    m, k, n = len(a), len(a[0]), len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            out[i][j] = sum(a[i][t] * b[t][j] for t in range(k))
    return out


def _fro_diff(a, b):
    s = 0.0
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            d = x - y
            s += d * d
    return math.sqrt(s)


class TestCanonicalMethods(unittest.TestCase):
    def test_orthogonal_procrustes_rotation_and_reflection(self):
        a = _rand_2d(40, 6, 123)
        # Build Householder reflection Q = I - 2 u u^T (det = -1)
        rng = random.Random(456)
        u = [rng.gauss(0.0, 1.0) for _ in range(6)]
        un = math.sqrt(sum(x * x for x in u))
        u = [x / un for x in u]
        q = [[(1.0 if i == j else 0.0) - 2.0 * u[i] * u[j] for j in range(6)] for i in range(6)]
        b = _matmul(a, q)

        res = vm.latent_geometry.orthogonal_procrustes(a, b, tol=1e-14)
        self.assertTrue(res["converged"])
        self.assertLess(res["residual_fro"], 1e-12)
        self.assertLess(res["orthogonality_error_fro"], 1e-12)
        self.assertAlmostEqual(res["determinant"], -1.0, places=11)
        self.assertFalse(res["proper_rotation_flipped"])

        so_res = vm.latent_geometry.orthogonal_procrustes(a, b, proper_rotation=True, tol=1e-14)
        self.assertTrue(so_res["proper_rotation_flipped"])
        self.assertAlmostEqual(so_res["determinant"], 1.0, places=11)
        self.assertLess(so_res["orthogonality_error_fro"], 1e-12)

        # Cross-covariance entrypoint matches full call
        at = [[a[r][c] for r in range(len(a))] for c in range(6)]
        m = _matmul(at, b)
        m_res = vm.latent_geometry.orthogonal_procrustes_from_cross_cov(m, tol=1e-14)
        self.assertLess(_fro_diff(m_res["matrix"].tolist(), res["matrix"].tolist()), 1e-12)

    def test_walsh_and_dct_spectral_fields(self):
        a = _rand_2d(4, 64, 11)
        b = _rand_2d(4, 64, 22)
        wf = vm.spectral_field.WalshSpectralField64.from_dense_pair(
            a, b, top_k=64, use_scrambler=True, seed=7, interp_mode="polar_geodesic"
        )
        self.assertLess(_fro_diff(wf.deploy_at(0.0).tolist(), a), 1e-12)
        self.assertLess(_fro_diff(wf.deploy_at(1.0).tolist(), b), 1e-12)
        mid = wf.deploy_at(0.5).tolist()
        self.assertAlmostEqual(wf.eval_point(2, 37, 0.5), mid[2][37], places=12)
        self.assertEqual(
            wf.pair_bytes(),
            vm.spectral_field.SPECTRAL_FIELD_HEADER_BYTES + 64 * 4 + 2 * 4 * 64 * 8,
        )

        # Smooth 2D grid compresses exactly in low DCT-2 modes
        rows, cols = 12, 16
        ga = [
            [math.cos(math.pi * (r + 0.5) / rows) + 0.3 * math.cos(2 * math.pi * (c + 0.5) / cols) for c in range(cols)]
            for r in range(rows)
        ]
        gb = [
            [math.cos(math.pi * (r + 0.5) / rows) - 0.3 * math.cos(2 * math.pi * (c + 0.5) / cols) for c in range(cols)]
            for r in range(rows)
        ]
        df = vm.spectral_field.DctSpectralField2D.from_grid_pair(
            ga, gb, 4, 4, interp_mode="poincare_geodesic"
        )
        self.assertLess(_fro_diff(df.deploy_at(0.0).tolist(), ga), 1e-12)
        self.assertLess(_fro_diff(df.deploy_at(1.0).tolist(), gb), 1e-12)
        self.assertAlmostEqual(df.eval_uv(3.0, 7.0, 0.5), df.deploy_at(0.5).tolist()[3][7], places=12)
        self.assertGreater(df.compression_ratio_pair(), 8.0)

        # Geometry selector gate
        self.assertEqual(vm.spectral_field.select_interp_mode(0.10), "poincare_geodesic")
        self.assertEqual(vm.spectral_field.select_interp_mode(0.25), "polar_geodesic")
        self.assertEqual(vm.spectral_field.select_interp_mode(0.45), "polar_geodesic")
        with self.assertRaises(ValueError):
            vm.spectral_field.select_interp_mode(-0.1)

        # Defensive antiparallel guard (cos < -0.99) falls back to linear chord
        pa = [[1.0, 0.0, 0.5, -0.5, 0.2, 0.1, -0.3, 0.4]]
        pb = [[-x for x in pa[0]]]
        pb[0][1] += 0.05
        fp = vm.spectral_field.WalshSpectralField64.from_dense_pair(pa, pb, top_k=8, interp_mode="polar_geodesic")
        fl = vm.spectral_field.WalshSpectralField64.from_dense_pair(pa, pb, top_k=8, interp_mode="linear")
        self.assertLess(_fro_diff(fp.deploy_coeffs(0.4).tolist(), fl.deploy_coeffs(0.4).tolist()), 1e-12)

    def test_isometry_error_exact_and_quire_policy(self):
        rep = vm.latent_geometry.pairwise_isometry_error_exact([1e200, 1.0, 1e200], [1e200, 0.0, 1e200])
        expected = 1.0 / (math.sqrt(2.0) * 1e200)
        self.assertFalse(rep["has_quire_issue"])
        self.assertLess(abs(rep["error"] - expected) / expected, 1e-14)

        with self.assertRaises(vm.QuirePrecisionError):
            vm.latent_geometry.pairwise_isometry_error_with_base_exp(
                [1e120], [0.0], base_exp=-128, on_quire_issue="raise"
            )
        sat = vm.latent_geometry.pairwise_isometry_error_with_base_exp(
            [1e120], [0.0], base_exp=-128, on_quire_issue="report"
        )
        self.assertTrue(sat["has_quire_issue"])
        self.assertNotEqual(sat["ref_meta"] & vm.stat_manifold.VRC_META_SATURATED, 0)

    def test_gpu_spectral_align_batch_parity(self):
        ctx = vm.UniversalComputeContext.init(backend="auto", warn_on_fallback=False)
        a = _rand_2d(4, 64, 91)
        b = _rand_2d(4, 64, 92)
        wf = vm.spectral_field.WalshSpectralField64.from_dense_pair(
            a, b, top_k=16, use_scrambler=True, seed=5, interp_mode="polar_geodesic"
        )
        wa, wb, flags = wf.gpu_pack_f32()
        gpu_w = ctx.dispatch_spectral_align_batch(
            wa, wb, 4, 64, 16, 64, 0.35, op_code=0, interp_mode=1, flags=flags
        ).tolist()
        cpu_w = wf.deploy_at(0.35).tolist()
        self.assertLess(_fro_diff(gpu_w, cpu_w), 1e-4)

        # Device-resident path
        da = ctx.upload(wa)
        db = ctx.upload(wb)
        dout = ctx.alloc(4 * 64)
        ctx.dispatch_spectral_align_batch_device(
            da, db, dout, 4, 64, 16, 64, 0.35, op_code=0, interp_mode=1, flags=flags, synchronize=True
        )
        dev_w = dout.download().tolist()
        flat_cpu = [x for row in cpu_w for x in row]
        self.assertLess(max(abs(x - y) for x, y in zip(dev_w, flat_cpu)), 1e-5)

    def test_affine_ridge_align_and_ood_fallback(self):
        a = _rand_2d(48, 6, 301)
        w_true = _rand_2d(6, 4, 302)
        bias_true = [0.5, -1.0, 0.25, 1.5]
        b = [
            [sum(a[i][k] * w_true[k][j] for k in range(6)) + bias_true[j] for j in range(4)]
            for i in range(48)
        ]
        eval_in = _rand_2d(16, 6, 303)
        res = vm.latent_geometry.affine_ridge_align(a, b, lam=1e-6, eval_a=eval_in)
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])
        self.assertLess(res["coverage_ratio"], vm.latent_geometry.DEFAULT_MAX_MAHALOBIS_RATIO)
        self.assertLess(res["residual_fro"], 1e-3)
        self.assertLess(_fro_diff(res["weights"].tolist(), w_true), 1e-3)
        b_err = max(abs(x - y) for x, y in zip(res["bias"].tolist(), bias_true))
        self.assertLess(b_err, 1e-3)

        eval_ood = [[v * 10.0 + 4.0 for v in row] for row in _rand_2d(16, 6, 304)]
        res_ood = vm.latent_geometry.affine_ridge_align(a, b, lam=1e-2, eval_a=eval_ood)
        self.assertTrue(res_ood["fallback_used"])
        self.assertEqual(res_ood["fallback_reason"], "ood_coverage_exceeded")
        self.assertGreater(res_ood["coverage_ratio"], vm.latent_geometry.DEFAULT_MAX_MAHALOBIS_RATIO)
        proc = vm.latent_geometry.orthogonal_procrustes(a, b)
        self.assertLess(_fro_diff(res_ood["weights"].tolist(), proc["matrix"].tolist()), 1e-10)
        self.assertTrue(all(x == 0.0 for x in res_ood["bias"].tolist()))


if __name__ == "__main__":
    unittest.main()
