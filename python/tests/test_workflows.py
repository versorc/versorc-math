import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np  # Optional interop test support only.

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from versorc_math import workflows as wf


class TestWorkflows(unittest.TestCase):
    def test_schema_validation_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            wf.validate_study_config({"study": "unknown", "input": {}})
        with self.assertRaises(ValueError):
            wf.validate_study_config(
                {"study": "series_regime_analysis", "input": {"format": "csv", "path": "x.csv"}}
            )
        with self.assertRaises(ValueError):
            wf.validate_study_config(
                {"study": "field_topology_analysis", "input": {"format": "npz", "path": "x.npz"}}
            )

    def test_series_regime_analysis_csv_workflow(self):
        rng = random.Random(7)
        s = [rng.gauss(0.0, 1.0) for _ in range(40)] + [rng.gauss(4.0, 2.5) for _ in range(40)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "series.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["t", "val"])
                for i, v in enumerate(s):
                    w.writerow([i, f"{v:.6f}"])
            rep = wf.run_study(
                {
                    "study": "series_regime_analysis",
                    "input": {"format": "csv", "path": str(p), "column": "val"},
                    "options": {"window": 10, "step": 2, "ddof": 0, "on_quire_issue": "report"},
                }
            )
        self.assertEqual(rep["study"], "series_regime_analysis")
        self.assertEqual(rep["n_samples"], 80)
        self.assertTrue(rep["global_moments"]["ok"])
        self.assertTrue(rep["karcher_mean"]["converged"])
        self.assertIsNotNone(rep["top_disjoint_changepoint"])
        self.assertGreater(rep["top_disjoint_changepoint"]["fisher_rao_distance"], 2.0)

    @unittest.skipUnless(HAS_NUMPY, "Optional NumPy workflow tests require numpy installed")
    def test_field_topology_strict_mask_pca_and_persistence(self):
        rng = np.random.default_rng(11)
        rr, cc = np.indices((20, 20), dtype=np.float64)
        base = -((rr - 10.0) ** 2 + (cc - 10.0) ** 2) * 0.05
        alt_base = base + 0.01 * np.abs(rr - cc)
        ref = base + np.sin(rr * 0.5) * 0.2
        common = np.sin(rr * 0.4) + 0.3 * np.cos(cc * 0.4)
        m = np.stack(
            [
                base + common + 0.05 * rng.standard_normal((20, 20)),
                base + common + 0.05 * rng.standard_normal((20, 20)),
                base + 1.05 * common + 0.05 * rng.standard_normal((20, 20)),
                base + 0.95 * common + 0.05 * rng.standard_normal((20, 20)),
            ]
        )
        m[0, 0, 0] = np.nan
        m[1, 0, 0] = 999.0  # must be dropped by strict_equal_coverage=True
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fields.npz"
            np.savez(
                p,
                fields=m,
                base=base,
                alt=alt_base,
                ref=ref,
                meas=np.ones((20, 20), dtype=bool),
            )
            rep_cpu = wf.run_study(
                {
                    "study": "field_topology_analysis",
                    "input": {
                        "format": "npz",
                        "path": str(p),
                        "fields_key": "fields",
                        "baseline_key": "base",
                        "alt_baseline_key": "alt",
                        "reference_key": "ref",
                        "reference_mask_key": "meas",
                    },
                    "options": {
                        "dr": 1.0,
                        "dc": 1.0,
                        "strict_equal_coverage": True,
                        "checkerboard_split": True,
                        "pca_whiten_threshold": 0.7,
                        "pca_components": 2,
                        "second_diff_filters": True,
                        "persistence_connectivity": 4,
                        "backend": "cpu",
                    },
                }
            )
            rep_auto = wf.run_study(
                {
                    "study": "field_topology_analysis",
                    "input": {"format": "npz", "path": str(p), "fields_key": "fields"},
                    "options": {"backend": "auto"},
                }
            )
        self.assertEqual(rep_cpu["dropped_partial_cells"], 1)
        self.assertLess(rep_cpu["spread_summary"]["max"], 5.0)
        self.assertTrue(rep_cpu["collinearity"]["pca"]["applied"])
        self.assertIn("baseline_stability_subgrid_00", rep_cpu)
        self.assertIn("second_diff_filters_subgrid_00", rep_cpu)
        self.assertGreaterEqual(rep_cpu["checkerboard_subgrids"]["subgrid_00"]["persistence_0d_count"], 1)
        self.assertIsNotNone(rep_auto["pullback_summary"]["median_cond"])

    @unittest.skipUnless(HAS_NUMPY, "Optional NumPy workflow tests require numpy installed")
    def test_representation_geometry_with_null_control_and_auto_backend(self):
        rng = np.random.default_rng(19)
        x0 = rng.standard_normal((30, 16)).astype(np.float32)
        q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        x1 = (x0 @ q.astype(np.float32)) + 0.05 * rng.standard_normal((30, 16)).astype(np.float32)
        labels = np.array([0] * 15 + [1] * 15, dtype=np.int64)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "act.npz"
            np.savez(p, embeddings=np.stack([x0, x1]), labels=labels)
            rep = wf.run_study(
                {
                    "study": "representation_geometry",
                    "input": {
                        "format": "npz",
                        "path": str(p),
                        "layers_key": "embeddings",
                        "labels_key": "labels",
                    },
                    "options": {
                        "k": 4,
                        "seed": 7,
                        "run_null_control": True,
                        "centered": True,
                        "backend": "auto",
                    },
                }
            )
        self.assertEqual(len(rep["per_layer"]), 2)
        l0 = rep["per_layer"][0]
        self.assertGreater(l0["cka_unbiased_next"], 0.7)
        self.assertLess(abs(l0["cka_null_permuted_next"]), 0.2)

    @unittest.skipUnless(HAS_NUMPY, "Optional NumPy workflow tests require numpy installed")
    def test_distribution_preconditioning_multiseed_dirac_768(self):
        rep = wf.run_study(
            {
                "study": "distribution_preconditioning",
                "input": {"format": "synthetic", "distribution": "dirac", "n_samples": 8, "dim": 768},
                "options": {"methods": ["raw", "hd1", "hd3", "hd3_perm"], "seeds": [42, 137], "latency_reps": 10},
            }
        )
        self.assertGreater(rep["methods"]["hd3"]["w1_mean"], 0.35)
        self.assertLess(rep["methods"]["hd3_perm"]["w1_mean"], 0.08)
        self.assertLess(rep["methods"]["hd3_perm"]["max_dot_err"], 1e-6)

    def test_cli_stdlib_subcommands(self):
        from versorc_math import cli
        rng = random.Random(3)
        s = [rng.gauss(0.0, 1.0) for _ in range(20)] + [rng.gauss(5.0, 2.0) for _ in range(20)]
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "s.csv"
            out_p = Path(td) / "out.json"
            with csv_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["v"])
                for x in s:
                    w.writerow([f"{x:.6f}"])
            self.assertEqual(cli.main(["schemas", "series_regime_analysis"]), 0)
            rc = cli.main([
                "series", str(csv_p), "--column", "v",
                "--window", "8", "--step", "2", "--out", str(out_p),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.is_file())


if __name__ == "__main__":
    unittest.main()
