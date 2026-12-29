# ============================================================================
# VERSORC-MATH: PYPI CLI FOR BUILT MANIFOLD, TOPOLOGY & AUDIT WORKFLOWS
# License: Apache-2.0
#
# Exposes only capabilities implemented in the current library with zero
# mandatory runtime dependencies (NumPy is loaded lazily by `workflows` only
# when reading NPZ files or running array/synthetic workflows).
# ============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import audit as _audit
from . import workflows as _wf
from .catalog import catalog as _catalog


def _emit_json(payload: Dict[str, Any], out_path: Optional[str]) -> None:
    text = json.dumps(payload, indent=2)
    if out_path:
        Path(out_path).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote report to {out_path}")
    else:
        print(text)


def _infer_series_format(path: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    suffix = Path(path).suffix.lower().lstrip(".")
    if suffix in ("csv", "json", "npz"):
        return suffix
    raise ValueError(f"Could not infer format from {path!r}; pass --format csv|json|npz")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="versorc-math",
        description="CLI for built versorc-math workflows, catalog discovery, and GPU parity audit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_schemas = sub.add_parser("schemas", help="Print JSON schema(s) for built public workflows")
    p_schemas.add_argument("name", nargs="?", choices=sorted(_wf.STUDY_SCHEMAS))

    p_run = sub.add_parser("run", help="Run a workflow from a JSON config file")
    p_run.add_argument("config", help="Path to JSON workflow config")
    p_run.add_argument("--out", help="Optional output JSON report path")

    p_series = sub.add_parser(
        "series", help="Run scale-invariant Fisher-Rao regime-shift analysis on CSV/JSON/NPZ"
    )
    p_series.add_argument("input", help="Path to input series file (.csv, .json, or .npz)")
    p_series.add_argument("--format", choices=["csv", "json", "npz"], dest="fmt")
    p_series.add_argument("--column", help="CSV column name (required for CSV)")
    p_series.add_argument("--key", help="NPZ array key (required for NPZ)")
    p_series.add_argument("--window", type=int, default=16)
    p_series.add_argument("--step", type=int, default=1)
    p_series.add_argument("--ddof", type=int, choices=[0, 1], default=0)
    p_series.add_argument("--on-quire-issue", choices=["report", "raise"], default="report")
    p_series.add_argument("--karcher-tol", type=float, default=1e-12)
    p_series.add_argument("--karcher-max-iter", type=int, default=64)
    p_series.add_argument("--out", help="Optional output JSON report path")

    p_fields = sub.add_parser(
        "fields", help="Run 2D field curvature, pullback metric, and 0D persistence analysis (NPZ)"
    )
    p_fields.add_argument("input", help="Path to .npz file containing (M, R, C) float64 fields")
    p_fields.add_argument("--fields-key", required=True)
    p_fields.add_argument("--baseline-key")
    p_fields.add_argument("--alt-baseline-key")
    p_fields.add_argument("--reference-key")
    p_fields.add_argument("--reference-mask-key")
    p_fields.add_argument("--field-names", nargs="+")
    p_fields.add_argument("--dr", type=float, default=1.0)
    p_fields.add_argument("--dc", type=float, default=1.0)
    p_fields.add_argument("--allow-partial-coverage", action="store_true")
    p_fields.add_argument("--checkerboard-split", action="store_true")
    p_fields.add_argument("--pca-whiten-threshold", type=float, default=0.7)
    p_fields.add_argument("--pca-components", type=int, default=2)
    p_fields.add_argument("--second-diff-filters", action="store_true")
    p_fields.add_argument("--persistence-connectivity", type=int, choices=[4, 8], default=4)
    p_fields.add_argument("--backend", choices=["cpu", "auto", "vulkan", "cuda"], default="cpu")
    p_fields.add_argument("--out", help="Optional output JSON report path")

    p_rep = sub.add_parser(
        "representations",
        help="Run embedding effective rank, unbiased CKA, BW, TwoNN & attractor audit (NPZ)",
    )
    p_rep.add_argument("input", help="Path to .npz file containing (L, N, D) float32 embeddings")
    p_rep.add_argument("--layers-key", required=True)
    p_rep.add_argument("--labels-key")
    p_rep.add_argument("--k", type=int, default=5)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--trim-quantile", type=float, default=0.90)
    p_rep.add_argument("--no-null-control", action="store_true")
    p_rep.add_argument("--uncentered", action="store_true")
    p_rep.add_argument("--backend", choices=["cpu", "auto", "vulkan", "cuda"], default="cpu")
    p_rep.add_argument("--out", help="Optional output JSON report path")

    p_pre = sub.add_parser(
        "precondition",
        help="Run multi-seed orthogonal preconditioning check (synthetic or NPZ)",
    )
    p_pre.add_argument("--input", help="Optional .npz file (uses synthetic distribution if omitted)")
    p_pre.add_argument("--key", help="NPZ array key (required with --input)")
    p_pre.add_argument(
        "--distribution",
        choices=["normal", "dirac", "laplace", "student_t3", "aniso_cone"],
        default="dirac",
    )
    p_pre.add_argument("--n-samples", type=int, default=16)
    p_pre.add_argument("--dim", type=int, default=768)
    p_pre.add_argument(
        "--methods", nargs="+", default=["raw", "hd1", "hd2", "hd3", "hd3_perm"]
    )
    p_pre.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 271, 389, 503])
    p_pre.add_argument("--latency-reps", type=int, default=100)
    p_pre.add_argument("--out", help="Optional output JSON report path")

    p_cat = sub.add_parser("catalog", help="Print the static API and backend catalog")
    p_cat.add_argument("--section", help="Optional catalog section filter")

    p_aud = sub.add_parser("audit", help="Run the built-in GPU/CPU domain audit suite")
    p_aud.add_argument("--backends", default="available")
    p_aud.add_argument("--reference", default="cpu")
    p_aud.add_argument("--json", dest="json_path", help="Optional JSON report path")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = args.command

    if cmd == "schemas":
        data = _wf.STUDY_SCHEMAS[args.name] if args.name else _wf.STUDY_SCHEMAS
        print(json.dumps(data, indent=2))
        return 0

    if cmd == "run":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        _emit_json(_wf.run_study(cfg), args.out)
        return 0

    if cmd == "series":
        fmt = _infer_series_format(args.input, args.fmt)
        inp: Dict[str, Any] = {"format": fmt, "path": args.input}
        if args.column:
            inp["column"] = args.column
        if args.key:
            inp["key"] = args.key
        cfg = {
            "study": "series_regime_analysis",
            "input": inp,
            "options": {
                "window": args.window,
                "step": args.step,
                "ddof": args.ddof,
                "on_quire_issue": args.on_quire_issue,
                "karcher_tol": args.karcher_tol,
                "karcher_max_iter": args.karcher_max_iter,
            },
        }
        _emit_json(_wf.run_series_regime_analysis(cfg), args.out)
        return 0

    if cmd == "fields":
        inp = {"format": "npz", "path": args.input, "fields_key": args.fields_key}
        for flag, key in (
            (args.baseline_key, "baseline_key"),
            (args.alt_baseline_key, "alt_baseline_key"),
            (args.reference_key, "reference_key"),
            (args.reference_mask_key, "reference_mask_key"),
            (args.field_names, "field_names"),
        ):
            if flag is not None:
                inp[key] = flag
        cfg = {
            "study": "field_topology_analysis",
            "input": inp,
            "options": {
                "dr": args.dr,
                "dc": args.dc,
                "strict_equal_coverage": not args.allow_partial_coverage,
                "checkerboard_split": args.checkerboard_split,
                "pca_whiten_threshold": args.pca_whiten_threshold,
                "pca_components": args.pca_components,
                "second_diff_filters": args.second_diff_filters,
                "persistence_connectivity": args.persistence_connectivity,
                "backend": args.backend,
            },
        }
        _emit_json(_wf.run_field_topology_analysis(cfg), args.out)
        return 0

    if cmd == "representations":
        inp = {"format": "npz", "path": args.input, "layers_key": args.layers_key}
        if args.labels_key:
            inp["labels_key"] = args.labels_key
        cfg = {
            "study": "representation_geometry",
            "input": inp,
            "options": {
                "k": args.k,
                "seed": args.seed,
                "trim_quantile": args.trim_quantile,
                "run_null_control": not args.no_null_control,
                "centered": not args.uncentered,
                "backend": args.backend,
            },
        }
        _emit_json(_wf.run_representation_geometry(cfg), args.out)
        return 0

    if cmd == "precondition":
        if args.input:
            if not args.key:
                parser.error("--key is required when using --input for precondition")
            inp = {"format": "npz", "path": args.input, "key": args.key}
        else:
            inp = {
                "format": "synthetic",
                "distribution": args.distribution,
                "n_samples": args.n_samples,
                "dim": args.dim,
            }
        cfg = {
            "study": "distribution_preconditioning",
            "input": inp,
            "options": {
                "methods": args.methods,
                "seeds": args.seeds,
                "latency_reps": args.latency_reps,
            },
        }
        _emit_json(_wf.run_distribution_preconditioning(cfg), args.out)
        return 0

    if cmd == "catalog":
        _catalog(section=args.section, print_tree=True)
        return 0

    if cmd == "audit":
        report = _audit.run_gpu_audit(
            backends=args.backends,
            reference=args.reference,
            print_report=True,
            strict=False,
        )
        if args.json_path:
            Path(args.json_path).write_text(report.to_json(), encoding="utf-8")
            print(f"Wrote JSON audit report to {args.json_path}")
        return 0 if report.passed else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__: List[str] = ["build_parser", "main"]
