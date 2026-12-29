# ============================================================================
# VERSORC-MATH: GENERIC, AUDITED MANIFOLD & TOPOLOGY WORKFLOWS
# License: Apache-2.0
#
# Pure-Python orchestration layer with ZERO mandatory runtime dependencies.
# NumPy is imported lazily only for NPZ/array inputs and synthetic generators.
# Public workflows use domain-agnostic names and enforce equal-coverage masks,
# collinearity/PCA whitening gates before pullback metrics, exact Elder-rule
# 0D persistent homology, baseline-persistence checks, row-permuted unbiased
# CKA null controls, explicit VrcQuire64 status reporting, and optional Slang
# AOT GPU acceleration (`backend="auto" | "cuda" | "vulkan" | "cpu"`).
# ============================================================================

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import DyadicWalshVersor, UniversalComputeContext
from . import latent_geometry as lg
from . import manifold_grid as mg
from . import stat_manifold as sm

_ND = statistics.NormalDist()

STUDY_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "series_regime_analysis": {
        "required": ["study", "input"],
        "input_formats": ["csv", "json", "npz"],
        "input_fields": {
            "format": "csv | json | npz",
            "path": "path to input file",
            "column": "CSV column name (required when format=csv)",
            "key": "NPZ array key (required when format=npz)",
        },
        "options": {
            "window": "int >= 2 (default 16)",
            "step": "int >= 1 (default 1)",
            "ddof": "0 or 1 (default 0)",
            "on_quire_issue": "raise | report (default report)",
            "karcher_tol": "float > 0 (default 1e-12)",
            "karcher_max_iter": "int >= 1 (default 64)",
        },
    },
    "field_topology_analysis": {
        "required": ["study", "input"],
        "input_formats": ["npz"],
        "input_fields": {
            "format": "npz",
            "path": "path to .npz containing stacked 2D scalar fields",
            "fields_key": "float64 array of shape (M, R, C) with NaN for missing cells",
            "baseline_key": "optional float64 (R, C) baseline field to subtract",
            "alt_baseline_key": "optional float64 (R, C) alternative baseline for persistence check",
            "reference_key": "optional float64 (R, C) reference scalar field",
            "reference_mask_key": "optional bool (R, C) mask of validated reference cells",
            "field_names": "optional list[str] of length M",
        },
        "options": {
            "dr": "float > 0 (default 1.0)",
            "dc": "float > 0 (default 1.0)",
            "strict_equal_coverage": "bool (default True; drops cells missing any field)",
            "checkerboard_split": "bool (default False; splits 4 subgrids at 2*dr, 2*dc)",
            "pca_whiten_threshold": "float in (0, 1] (default 0.7; whitens if d_eff/M < thresh)",
            "pca_components": "int >= 1 (default 2)",
            "second_diff_filters": "bool (default False; compares H/K vs row/col/mixed finite diffs)",
            "persistence_connectivity": "4 or 8 (default 4)",
            "backend": "cpu | auto | vulkan | cuda (default cpu; f32 GPU batch for K/H & pullback)",
        },
    },
    "representation_geometry": {
        "required": ["study", "input"],
        "input_formats": ["npz"],
        "input_fields": {
            "format": "npz",
            "path": "path to .npz file",
            "layers_key": "float32 array of shape (L, N, D)",
            "labels_key": "optional int64 array of shape (N,) for neighborhood purity",
        },
        "options": {
            "k": "int >= 1 (default 5)",
            "seed": "int (default 42)",
            "trim_quantile": "float in (0.1, 1.0] (default 0.90)",
            "run_null_control": "bool (default True; emits row-permuted unbiased CKA)",
            "centered": "bool (default True; centers embeddings before contraction/cohesion)",
            "backend": "cpu | auto | vulkan | cuda (default cpu; f32 GPU batch for pairwise L2)",
        },
    },
    "distribution_preconditioning": {
        "required": ["study", "input"],
        "input_formats": ["npz", "synthetic"],
        "input_fields": {
            "format": "npz | synthetic",
            "path": "path to .npz (when format=npz)",
            "key": "float32 array of shape (N, D) (when format=npz)",
            "distribution": "normal | dirac | laplace | student_t3 | aniso_cone (when synthetic)",
            "n_samples": "int >= 2 (default 32)",
            "dim": "int divisible by 64 (default 512)",
        },
        "options": {
            "methods": "list of raw | hd1 | hd2 | hd3 | hd3_perm (default all 5)",
            "seeds": "non-empty list[int] (default [42, 137, 271, 389, 503])",
            "latency_reps": "int >= 1 (default 100)",
        },
    },
}


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "numpy is required only for array/NPZ workflow helpers; "
            "versorc-math core remains zero-dependency."
        ) from exc
    return np


def _ranks(vals: Sequence[float]) -> List[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    n = len(vals)
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def _spearman_pair(xs: Sequence[float], ys: Sequence[float]) -> float:
    px, py = [], []
    for a, b in zip(xs, ys):
        if math.isfinite(a) and math.isfinite(b):
            px.append(float(a))
            py.append(float(b))
    if len(px) < 3:
        return math.nan
    rx, ry = _ranks(px), _ranks(py)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    den = math.sqrt(dx * dy)
    return num / den if den > 0.0 else math.nan


def _pearson_pair(xs: Sequence[float], ys: Sequence[float]) -> float:
    px, py = [], []
    for a, b in zip(xs, ys):
        if math.isfinite(a) and math.isfinite(b):
            px.append(float(a))
            py.append(float(b))
    if len(px) < 3:
        return math.nan
    mx = sum(px) / len(px)
    my = sum(py) / len(py)
    num = sum((a - mx) * (b - my) for a, b in zip(px, py))
    dx = sum((a - mx) ** 2 for a in px)
    dy = sum((b - my) ** 2 for b in py)
    den = math.sqrt(dx * dy)
    return num / den if den > 0.0 else math.nan


def _resolve_compute_ctx(backend: str) -> Tuple[Optional[UniversalComputeContext], str]:
    mode = str(backend).strip().lower()
    if mode not in ("cpu", "auto", "vulkan", "cuda"):
        raise ValueError(f"Unsupported backend={backend!r}; expected cpu | auto | vulkan | cuda")
    if mode == "cpu":
        return None, "cpu_f64"
    ctx = UniversalComputeContext.init(mode, warn_on_fallback=True, strict=False)
    return ctx, ctx.backend_name().lower()


def validate_study_config(cfg: Dict[str, Any]) -> str:
    """Validates a study configuration dict against STUDY_SCHEMAS without silent defaults."""
    if not isinstance(cfg, dict):
        raise ValueError("Study config must be a dict")
    study = cfg.get("study")
    if study not in STUDY_SCHEMAS:
        raise ValueError(f"Unknown study {study!r}; expected one of {sorted(STUDY_SCHEMAS)}")
    spec = STUDY_SCHEMAS[study]
    for key in spec["required"]:
        if key not in cfg:
            raise ValueError(f"Missing required field {key!r} for study {study!r}")
    inp = cfg["input"]
    if not isinstance(inp, dict):
        raise ValueError("Field 'input' must be a dict")
    fmt = inp.get("format")
    if fmt not in spec["input_formats"]:
        raise ValueError(
            f"Invalid input.format={fmt!r} for {study!r}; expected {spec['input_formats']}"
        )
    if fmt in ("csv", "json", "npz") and not inp.get("path"):
        raise ValueError(f"input.path is required when input.format={fmt!r}")
    if fmt == "csv" and study == "series_regime_analysis" and not inp.get("column"):
        raise ValueError("input.column is required for CSV series_regime_analysis studies")
    if (
        fmt == "npz"
        and study in ("series_regime_analysis", "distribution_preconditioning")
        and not inp.get("key")
    ):
        raise ValueError(f"input.key is required for NPZ {study!r} studies")
    if fmt == "npz" and study == "field_topology_analysis" and not inp.get("fields_key"):
        raise ValueError("input.fields_key is required for field_topology_analysis studies")
    if fmt == "npz" and study == "representation_geometry" and not inp.get("layers_key"):
        raise ValueError("input.layers_key is required for representation_geometry studies")
    return study


def _load_series(inp: Dict[str, Any]) -> List[float]:
    fmt = inp["format"]
    path = Path(inp["path"])
    if fmt == "csv":
        col = inp["column"]
        vals: List[float] = []
        with path.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or col not in reader.fieldnames:
                raise ValueError(f"CSV column {col!r} not found in {reader.fieldnames}")
            for row in reader:
                s = (row[col] or "").strip()
                if s:
                    vals.append(float(s))
        return vals
    if fmt == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON series input must be a list of numbers")
        return [float(x) for x in data]
    if fmt == "npz":
        np = _require_numpy()
        arr = np.load(path)[inp["key"]]
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D array for series input, got shape {arr.shape}")
        return [float(x) for x in arr]
    raise ValueError(f"Unsupported format: {fmt}")


def run_series_regime_analysis(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Runs Fisher-Rao sliding-window & disjoint regime-shift analysis with Quire reporting."""
    validate_study_config(cfg)
    opts = cfg.get("options", {})
    window = int(opts.get("window", 16))
    step = int(opts.get("step", 1))
    ddof = int(opts.get("ddof", 0))
    policy = str(opts.get("on_quire_issue", "report"))
    tol = float(opts.get("karcher_tol", 1e-12))
    max_iter = int(opts.get("karcher_max_iter", 64))
    if window < 2 or step < 1 or ddof not in (0, 1) or policy not in ("raise", "report"):
        raise ValueError(
            "Invalid series options: require window>=2, step>=1, ddof in {0,1}, policy in {raise,report}"
        )

    series = _load_series(cfg["input"])
    if len(series) < window:
        raise ValueError(f"Series length {len(series)} is smaller than window {window}")
    moment_rep = sm.exact_moments_auto_scaled(series, ddof=ddof, on_quire_issue=policy)
    if policy == "raise":
        mu, sigma = moment_rep
        quire_warnings: List[str] = []
        quire_ok = True
    else:
        mu, sigma = moment_rep["value"]
        quire_warnings = list(moment_rep["warnings"])
        quire_ok = bool(moment_rep["ok"])

    traj_res = sm.FisherTrajectory64.from_sliding_windows(
        series, window=window, step=step, ddof=ddof, on_quire_issue=policy
    )
    if policy == "raise":
        traj = traj_res
        win_warnings: List[str] = []
    else:
        traj = traj_res["value"]
        win_warnings = list(traj_res["warnings"])

    cp_res = sm.FisherTrajectory64.changepoint_disjoint(
        series, window=window, ddof=ddof, on_quire_issue=policy
    )
    cps = cp_res if policy == "raise" else cp_res["value"]
    vel = list(traj.fisher_velocities())
    turns = traj.turning_angles()
    weights = [1.0] * len(traj)
    karcher = traj.karcher_mean_with_report(weights, tol=tol, max_iter=max_iter)
    k_mu, k_sigma = karcher["point"].to_moments()
    top_cp = max(cps, key=lambda pair: pair[1]) if cps else None

    return {
        "study": "series_regime_analysis",
        "n_samples": len(series),
        "n_windows": len(traj),
        "window": window,
        "step": step,
        "ddof": ddof,
        "global_moments": {
            "mu": float(mu),
            "sigma": float(sigma),
            "ok": quire_ok,
            "warnings": quire_warnings,
        },
        "window_warnings": win_warnings,
        "fisher_velocity_summary": {
            "count": len(vel),
            "max": float(max(vel)) if vel else None,
            "mean": float(sum(vel) / len(vel)) if vel else None,
        },
        "turning_angle_valid_count": sum(1 for a in turns if a is not None),
        "karcher_mean": {
            "mu": float(k_mu),
            "sigma": float(k_sigma),
            "converged": bool(karcher["converged"]),
            "iterations": int(karcher["iterations"]),
            "residual_norm": float(karcher["residual_norm"]),
        },
        "top_disjoint_changepoint": None
        if top_cp is None
        else {"index": int(top_cp[0]), "fisher_rao_distance": float(top_cp[1])},
        "disjoint_changepoints": [
            {"index": int(i), "fisher_rao_distance": float(v)} for i, v in cps
        ],
    }


def _grid_stats(field, dr: float, dc: float, connectivity: int) -> Dict[str, Any]:
    np = _require_numpy()
    arr = np.ascontiguousarray(field, dtype=np.float64)
    g = mg.ManifoldGrid2D(arr, dr=dr, dc=dc)
    curv = g.gaussian_and_mean_curvature()
    seg = g.basin_segmentation()
    pers = g.persistence_0d_sublevel(connectivity=connectivity)
    return {
        "k": np.asarray(curv["gaussian_k"]).copy(),
        "h": np.asarray(curv["mean_h"]).copy(),
        "sinks": [(int(r), int(c)) for r, c in seg["sinks"]],
        "persistence_0d_count": len(pers),
        "persistence_0d_top5": pers[:5],
    }


def run_field_topology_analysis(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Generic 2D scalar/ensemble field geometry & 0D topology workflow with whitening gates."""
    validate_study_config(cfg)
    np = _require_numpy()
    inp = cfg["input"]
    opts = cfg.get("options", {})
    dr = float(opts.get("dr", 1.0))
    dc = float(opts.get("dc", 1.0))
    strict_eq = bool(opts.get("strict_equal_coverage", True))
    cb_split = bool(opts.get("checkerboard_split", False))
    whiten_thresh = float(opts.get("pca_whiten_threshold", 0.7))
    n_pc = int(opts.get("pca_components", 2))
    diff_filters = bool(opts.get("second_diff_filters", False))
    conn = int(opts.get("persistence_connectivity", 4))
    ctx, active_backend = _resolve_compute_ctx(opts.get("backend", "cpu"))
    if dr <= 0.0 or dc <= 0.0 or not (0.0 < whiten_thresh <= 1.0) or n_pc < 1 or conn not in (4, 8):
        raise ValueError("Invalid field_topology_analysis options")

    npz = np.load(inp["path"])
    m_stack = np.asarray(npz[inp["fields_key"]], dtype=np.float64)
    if m_stack.ndim != 3:
        raise ValueError(f"Expected (M, R, C) stacked fields, got shape {m_stack.shape}")
    m_cnt, rows, cols = m_stack.shape
    if m_cnt < 2:
        raise ValueError("field_topology_analysis requires at least M >= 2 fields")
    names = list(inp.get("field_names") or [f"field_{i}" for i in range(m_cnt)])
    if len(names) != m_cnt:
        raise ValueError("len(field_names) must match M")

    n_present = np.sum(np.isfinite(m_stack), axis=0)
    mask = (n_present == m_cnt) if strict_eq else (n_present >= min(3, m_cnt))
    n_valid = int(mask.sum())
    if n_valid == 0:
        raise ValueError("No cells satisfy the requested coverage mask")

    baseline = (
        np.asarray(npz[inp["baseline_key"]], dtype=np.float64)
        if inp.get("baseline_key")
        else np.zeros((rows, cols))
    )
    alt_base = (
        np.asarray(npz[inp["alt_baseline_key"]], dtype=np.float64)
        if inp.get("alt_baseline_key")
        else None
    )
    ref = (
        np.asarray(npz[inp["reference_key"]], dtype=np.float64)
        if inp.get("reference_key")
        else None
    )
    ref_mask = (
        np.asarray(npz[inp["reference_mask_key"]], dtype=bool)
        if inp.get("reference_mask_key")
        else None
    )

    spread = np.full((rows, cols), np.nan, dtype=np.float64)
    if strict_eq:
        spread[mask] = np.std(m_stack[:, mask], axis=0, ddof=1)
    else:
        for r, c in np.argwhere(mask):
            vals = m_stack[:, r, c]
            fv = vals[np.isfinite(vals)]
            spread[r, c] = float(np.std(fv, ddof=1))

    # Collinearity diagnostic + automatic PCA whitening gate before pullback metric
    full_mask = n_present == m_cnt
    res_mat = np.stack([m_stack[i][full_mask] - baseline[full_mask] for i in range(m_cnt)], axis=1)
    rmu = res_mat.mean(axis=0)
    rsd = np.maximum(res_mat.std(axis=0), 1e-12)
    res_z = (res_mat - rmu) / rsd
    er = lg.effective_rank_from_activations(np.ascontiguousarray(res_z, dtype=np.float32))
    d_eff = float(er["effective_rank"])
    util = d_eff / float(m_cnt)
    if util < whiten_thresh:
        k_use = min(n_pc, m_cnt)
        u_p, s_p, vt_p = np.linalg.svd(res_z, full_matrices=False)
        evr = (s_p ** 2) / max(float(np.sum(s_p ** 2)), 1e-30)
        scores = u_p[:, :k_use] * math.sqrt(float(res_z.shape[0]))
        desc = np.full((rows, cols, k_use), np.nan, dtype=np.float64)
        desc[full_mask] = scores
        pca_info: Dict[str, Any] = {
            "applied": True,
            "components": k_use,
            "explained_variance_ratio": [float(v) for v in evr[:k_use]],
            "cumulative_variance": float(evr[:k_use].sum()),
            "loadings": {names[j]: [float(vt_p[c, j]) for c in range(k_use)] for j in range(m_cnt)},
        }
    else:
        k_use = m_cnt
        desc = np.full((rows, cols, m_cnt), np.nan, dtype=np.float64)
        desc[full_mask] = res_z
        pca_info = {"applied": False, "components": m_cnt}

    if ctx is not None:
        desc_f32 = np.ascontiguousarray(desc, dtype=np.float32).ravel()
        spec = np.asarray(
            ctx.dispatch_manifold_grid_batch(desc_f32, rows, cols, k_use, 2, dr, dc),
            dtype=np.float64,
        )
        area = spec[:, 0]
        cond_arr = spec[:, 3]
    else:
        pb = mg.pullback_metric_2d(
            np.ascontiguousarray(desc, dtype=np.float64),
            dr=dr,
            dc=dc,
            include_conditioning=True,
        )
        area = np.asarray(pb["area_element"]).ravel()
        cond_arr = np.asarray(pb["condition_number"]).ravel()

    fin_area = area[np.isfinite(area)]
    fin_cond = cond_arr[np.isfinite(cond_arr)]

    calib: Dict[str, Any] = {}
    if ref is not None:
        cm = np.isfinite(ref) & (ref_mask if ref_mask is not None else True)
        for i, name in enumerate(names):
            ok = cm & np.isfinite(m_stack[i])
            if ok.any():
                diff = m_stack[i][ok] - ref[ok]
                calib[name] = {
                    "n": int(ok.sum()),
                    "rmse": float(np.sqrt(np.mean(diff ** 2))),
                    "mae": float(np.mean(np.abs(diff))),
                }

    out: Dict[str, Any] = {
        "study": "field_topology_analysis",
        "backend": active_backend,
        "shape": [rows, cols],
        "n_fields": m_cnt,
        "strict_equal_coverage": strict_eq,
        "valid_cells": n_valid,
        "dropped_partial_cells": int(np.sum((n_present > 0) & (n_present < m_cnt))),
        "spread_summary": {
            "median": float(np.nanmedian(spread[mask])),
            "p90": float(np.nanpercentile(spread[mask], 90)),
            "max": float(np.nanmax(spread[mask])),
        },
        "collinearity": {
            "effective_rank": d_eff,
            "utilization": util,
            "whiten_threshold": whiten_thresh,
            "pca": pca_info,
        },
        "pullback_summary": {
            "finite_cells": int(fin_area.size),
            "median_area": float(np.median(fin_area)) if fin_area.size else None,
            "p90_area": float(np.percentile(fin_area, 90)) if fin_area.size else None,
            "median_cond": float(np.median(fin_cond)) if fin_cond.size else None,
            "p90_cond": float(np.percentile(fin_cond, 90)) if fin_cond.size else None,
        },
        "calibration": calib,
    }

    if ref is not None and inp.get("baseline_key"):
        resid = ref - baseline
        if cb_split:
            substats = {}
            for label, r_off, c_off in (
                ("subgrid_00", 0, 0),
                ("subgrid_01", 0, 1),
                ("subgrid_10", 1, 0),
                ("subgrid_11", 1, 1),
            ):
                sub = resid[r_off::2, c_off::2]
                gs = _grid_stats(-sub, dr=2.0 * dr, dc=2.0 * dc, connectivity=conn)
                substats[label] = {
                    "n": int(np.isfinite(sub).sum()),
                    "sinks": len(gs["sinks"]),
                    "persistence_0d_count": gs["persistence_0d_count"],
                }
                if label == "subgrid_00" and alt_base is not None:
                    sub_alt = (ref - alt_base)[r_off::2, c_off::2]
                    ga = _grid_stats(-sub_alt, dr=2.0 * dr, dc=2.0 * dc, connectivity=conn)
                    s1, s2 = set(gs["sinks"]), set(ga["sinks"])
                    out["baseline_stability_subgrid_00"] = {
                        "sinks_primary": len(s1),
                        "sinks_alt": len(s2),
                        "exact_overlap": len(s1 & s2),
                        "jaccard_exact": len(s1 & s2) / max(len(s1 | s2), 1),
                        "spearman_k": _spearman_pair(
                            gs["k"].ravel().tolist(), ga["k"].ravel().tolist()
                        ),
                        "spearman_h": _spearman_pair(
                            gs["h"].ravel().tolist(), ga["h"].ravel().tolist()
                        ),
                    }
                if label == "subgrid_00" and diff_filters:
                    f_sub = ref[r_off::2, c_off::2]
                    lap_c = np.full_like(f_sub, np.nan)
                    lap_r = np.full_like(f_sub, np.nan)
                    mix_h = np.full_like(f_sub, np.nan)
                    lap_c[1:-1, 1:-1] = 2.0 * f_sub[1:-1, 1:-1] - f_sub[1:-1, :-2] - f_sub[1:-1, 2:]
                    lap_r[1:-1, 1:-1] = 2.0 * f_sub[1:-1, 1:-1] - f_sub[:-2, 1:-1] - f_sub[2:, 1:-1]
                    mix_h[1:-1, 1:-1] = 0.0625 * (
                        f_sub[2:, 2:] - f_sub[2:, :-2] - f_sub[:-2, 2:] + f_sub[:-2, :-2]
                    )
                    out["second_diff_filters_subgrid_00"] = {
                        "k_vs_laplacian_sum_spearman": _spearman_pair(
                            gs["k"].ravel().tolist(), (lap_c + lap_r).ravel().tolist()
                        ),
                        "h_vs_laplacian_sum_spearman": _spearman_pair(
                            gs["h"].ravel().tolist(), (lap_c + lap_r).ravel().tolist()
                        ),
                        "k_vs_hessian_det_pearson": _pearson_pair(
                            gs["k"].ravel().tolist(),
                            (lap_c * lap_r - (4.0 * mix_h) ** 2).ravel().tolist(),
                        ),
                    }
            out["checkerboard_subgrids"] = substats
        else:
            gs = _grid_stats(-resid, dr=dr, dc=dc, connectivity=conn)
            out["reference_sinks"] = len(gs["sinks"])
            out["persistence_0d_count"] = gs["persistence_0d_count"]
    return out


def run_representation_geometry(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Generic multi-layer / multi-model embedding geometry workflow with null controls."""
    validate_study_config(cfg)
    np = _require_numpy()
    inp = cfg["input"]
    opts = cfg.get("options", {})
    k = int(opts.get("k", 5))
    seed = int(opts.get("seed", 42))
    trim_q = float(opts.get("trim_quantile", 0.90))
    run_null = bool(opts.get("run_null_control", True))
    centered = bool(opts.get("centered", True))
    ctx, active_backend = _resolve_compute_ctx(opts.get("backend", "cpu"))

    npz = np.load(inp["path"])
    layers = np.asarray(npz[inp["layers_key"]], dtype=np.float32)
    if layers.ndim != 3:
        raise ValueError(f"Expected (L, N, D) float32 embeddings, got shape {layers.shape}")
    l_cnt, n_pts, dim = layers.shape
    labels = (
        np.asarray(npz[inp["labels_key"]], dtype=np.int64).tolist()
        if inp.get("labels_key")
        else None
    )

    layer_list = [np.ascontiguousarray(layers[i], dtype=np.float32) for i in range(l_cnt)]
    attr = lg.analyze_layer_attractors(layer_list, labels=labels, k=k, centered=centered)
    per_layer = []
    rng = np.random.default_rng(seed)
    for i, arr in enumerate(layer_list):
        er = lg.effective_rank_from_activations(arr)
        if ctx is not None:
            dmat = np.ascontiguousarray(
                np.asarray(ctx.dispatch_stat_latent_batch(arr, None, 2), dtype=np.float64)
            )
        else:
            dmat = np.ascontiguousarray(
                np.asarray(lg.pairwise_euclidean_distances(arr), dtype=np.float64)
            )
        tw = lg.intrinsic_dim_twonn(dmat, trim_quantile=trim_q)
        row: Dict[str, Any] = {
            "layer": i,
            "effective_rank": float(er["effective_rank"]),
            "is_approx": bool(er["is_approx"]),
            "twonn_trimmed": float(tw["dim_trimmed"]),
            "twonn_mle": float(tw["dim_mle"]),
            "twonn_discarded": int(tw["discarded_points"]),
            "twonn_warning": bool(tw["finite_sample_warning"]),
        }
        if i + 1 < l_cnt:
            nxt = layer_list[i + 1]
            row["cka_unbiased_next"] = float(lg.linear_cka_unbiased(arr, nxt))
            ac = arr.astype(np.float64) - arr.astype(np.float64).mean(axis=0, keepdims=True)
            bc = nxt.astype(np.float64) - nxt.astype(np.float64).mean(axis=0, keepdims=True)
            ga = ac @ ac.T
            gb = bc @ bc.T
            ga = np.ascontiguousarray(ga / max(float(np.trace(ga)), 1e-30), dtype=np.float64)
            gb = np.ascontiguousarray(gb / max(float(np.trace(gb)), 1e-30), dtype=np.float64)
            row["bures_wasserstein_sq_next"] = float(lg.bures_wasserstein_distance_sq(ga, gb))
            if run_null:
                perm = rng.permutation(n_pts)
                row["cka_null_permuted_next"] = float(
                    lg.linear_cka_unbiased(arr, np.ascontiguousarray(nxt[perm]))
                )
        per_layer.append(row)

    return {
        "study": "representation_geometry",
        "backend": active_backend,
        "shape": [l_cnt, n_pts, dim],
        "centered": centered,
        "run_null_control": run_null,
        "per_layer": per_layer,
        "attractor_summary": {
            "has_labels": labels is not None,
            "keys": sorted(attr.keys()),
        },
    }


def _apply_precond(arr, method: str, seed: int):
    np = _require_numpy()
    _, d = arr.shape
    if method == "raw":
        return arr.copy()
    if method == "hd1":
        v = DyadicWalshVersor(d, seed)
        return np.stack(
            [
                np.asarray(v.apply(np.ascontiguousarray(r, dtype=np.float32)), dtype=np.float32)
                for r in arr
            ]
        )
    if method in ("hd2", "hd3", "hd3_perm"):
        n_pass = 2 if method == "hd2" else 3
        vs = [DyadicWalshVersor(d, seed + i * 1009) for i in range(n_pass)]
        perms = []
        if method == "hd3_perm":
            rng = np.random.default_rng(seed + 5000)
            perms = [rng.permutation(d), rng.permutation(d)]
        out = np.empty_like(arr)
        for ri in range(arr.shape[0]):
            cur = np.ascontiguousarray(arr[ri], dtype=np.float32)
            for pi, v in enumerate(vs):
                cur = np.asarray(v.apply(cur), dtype=np.float32)
                if pi < len(perms):
                    cur = np.ascontiguousarray(cur[perms[pi]], dtype=np.float32)
            out[ri] = cur
        return out
    raise ValueError(f"Unknown preconditioning method: {method!r}")


def run_distribution_preconditioning(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Multi-seed orthogonal preconditioning benchmark with exact VrcQuire64 moments."""
    validate_study_config(cfg)
    np = _require_numpy()
    inp = cfg["input"]
    opts = cfg.get("options", {})
    methods = list(opts.get("methods", ["raw", "hd1", "hd2", "hd3", "hd3_perm"]))
    seeds = [int(s) for s in opts.get("seeds", [42, 137, 271, 389, 503])]
    reps = int(opts.get("latency_reps", 100))
    if not seeds:
        raise ValueError("options.seeds must be non-empty")

    if inp["format"] == "npz":
        xs = np.ascontiguousarray(np.load(inp["path"])[inp["key"]], dtype=np.float32)
        dist_label = f"npz:{inp['key']}"
    else:
        dist = str(inp.get("distribution", "normal"))
        n = int(inp.get("n_samples", 32))
        d = int(inp.get("dim", 512))
        rng = np.random.default_rng(2026)
        if dist == "normal":
            xs = rng.standard_normal((n, d)).astype(np.float32)
        elif dist == "dirac":
            n_d = min(n, 16)
            xs = np.zeros((n_d, d), dtype=np.float32)
            for i in range(n_d):
                xs[i, (i * max(1, d // n_d)) % d] = 10.0
        elif dist == "laplace":
            xs = rng.laplace(0.0, 1.0 / math.sqrt(2.0), size=(n, d)).astype(np.float32)
        elif dist == "student_t3":
            xs = (rng.standard_t(3.0, size=(n, d)) / math.sqrt(3.0)).astype(np.float32)
        elif dist == "aniso_cone":
            axis = rng.standard_normal(d).astype(np.float32)
            axis /= np.linalg.norm(axis)
            xs = (axis[None, :] * (5.0 * math.sqrt(d)) + rng.standard_normal((n, d))).astype(
                np.float32
            )
        else:
            raise ValueError(f"Unknown synthetic distribution: {dist!r}")
        dist_label = f"synthetic:{dist}"

    n_rows, dim = xs.shape
    q_ref = np.array([_ND.inv_cdf((i + 0.5) / dim) for i in range(dim)], dtype=np.float64)
    ref_sub = xs[: min(8, n_rows)].astype(np.float64)
    gram_ref = ref_sub @ ref_sub.T
    gram_scale = float(np.max(np.abs(gram_ref))) + 1e-30

    summary: Dict[str, Any] = {}
    for meth in methods:
        w1_seeds, crest_seeds, kurt_seeds, dot_errs = [], [], [], []
        zv_total, qw_total = 0, 0
        for sd in seeds:
            ys = _apply_precond(xs, meth, sd)
            ysub = ys[: min(8, n_rows)].astype(np.float64)
            dot_errs.append(float(np.max(np.abs(ysub @ ysub.T - gram_ref)) / gram_scale))
            w1s, crests, kurts = [], [], []
            for row in ys:
                r64 = np.ascontiguousarray(row, dtype=np.float64)
                rms = float(np.sqrt(np.mean(r64 * r64)))
                crests.append(float(np.max(np.abs(r64))) / max(rms, 1e-30))
                try:
                    rep = sm.exact_moments_auto_scaled(r64, ddof=0, on_quire_issue="report")
                except ValueError as exc:
                    if "zero variance" in str(exc).lower():
                        zv_total += 1
                        continue
                    raise
                if not rep["ok"]:
                    qw_total += 1
                mu, sigma = float(rep["value"][0]), float(rep["value"][1])
                if sigma < 1e-30:
                    zv_total += 1
                    continue
                z = (r64 - mu) / sigma
                kurts.append(float(np.mean(z ** 4) - 3.0))
                w1s.append(float(np.mean(np.abs(np.sort(z) - q_ref))))
            if w1s:
                w1_seeds.append(float(np.mean(w1s)))
                kurt_seeds.append(float(np.mean(kurts)))
            crest_seeds.append(float(np.mean(crests)))

        x0 = np.ascontiguousarray(xs[0:1], dtype=np.float32)
        _apply_precond(x0, meth, seeds[0])
        t0 = time.perf_counter()
        for _ in range(reps):
            _apply_precond(x0, meth, seeds[0])
        lat_us = (time.perf_counter() - t0) * 1e6 / reps

        summary[meth] = {
            "n_seeds": len(seeds),
            "w1_mean": float(np.mean(w1_seeds)) if w1_seeds else None,
            "w1_std": float(np.std(w1_seeds, ddof=1)) if len(w1_seeds) > 1 else 0.0,
            "crest_mean": float(np.mean(crest_seeds)),
            "kurt_ex_mean": float(np.mean(kurt_seeds)) if kurt_seeds else None,
            "max_dot_err": float(max(dot_errs)),
            "zero_var_rows": zv_total,
            "quire_warns": qw_total,
            "latency_us": round(lat_us, 2),
        }

    return {
        "study": "distribution_preconditioning",
        "source": dist_label,
        "shape": [n_rows, dim],
        "seeds": seeds,
        "methods": summary,
    }


_RUNNERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "series_regime_analysis": run_series_regime_analysis,
    "field_topology_analysis": run_field_topology_analysis,
    "representation_geometry": run_representation_geometry,
    "distribution_preconditioning": run_distribution_preconditioning,
}


def run_study(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatches any validated public workflow config to its audited runner."""
    study = validate_study_config(cfg)
    return _RUNNERS[study](cfg)


__all__ = [
    "STUDY_SCHEMAS",
    "validate_study_config",
    "run_study",
    "run_series_regime_analysis",
    "run_field_topology_analysis",
    "run_representation_geometry",
    "run_distribution_preconditioning",
]
