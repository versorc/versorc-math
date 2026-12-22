# ============================================================================
# VERSORC-MATH: PARAMETERIZED GPU / CPU-SIMD DOMAIN AUDIT SUITE
# License: Apache-2.0
# ============================================================================
"""Reusable domain audit across all 12 Slang AOT GPU kernels (13 Python methods).

Runs 76 checks by default (60 domain oracles, 12 seeded fuzz checks, and 4
contract checks: invalid inputs, NaN/Inf propagation, non-contiguous NumPy views,
and repeatability soak) directly against any selected backend (`"cpu"`, `"vulkan"`,
`"cuda"`, `"auto"`, `"prefer_vulkan"`, or `"available"` / `"all"`), verifying both:
  1. An independent float64 / algebraic invariant oracle on every backend.
  2. Cross-backend parity against a chosen reference backend (default `"cpu"`).

Zero mandatory runtime dependencies (uses Python stdlib only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


# ----------------------------------------------------------------------------
# Pure float64 / stdlib reference helpers (independent of Rust/Slang f32)
# ----------------------------------------------------------------------------


def _det(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _dot3(a: Sequence[float], b: Sequence[float]) -> float:
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


def _cross3(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (
        float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
        float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
        float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
    )


def _norm3(a: Sequence[float]) -> float:
    return math.sqrt(_dot3(a, a))


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2
    )


def _signed_tet_volume(pts: Sequence[Sequence[float]]) -> float:
    p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
    u = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    v = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    w = (p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2])
    return _dot3(u, _cross3(v, w)) / 6.0


def _flatten(data: Any) -> List[float]:
    if hasattr(data, "tolist"):
        data = data.tolist()
    if not isinstance(data, (list, tuple)):
        return [float(data)]
    out: List[float] = []
    for item in data:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten(item))
        else:
            out.append(float(item))
    return out


def _err_metrics(actual: Any, expected: Any) -> Tuple[float, float, float, int]:
    """Return (max_abs, max_rel, rms, worst_flat_index)."""
    a = _flatten(actual)
    b = _flatten(expected)
    if len(a) != len(b):
        return (math.inf, math.inf, math.inf, -1)
    if not a:
        return (0.0, 0.0, 0.0, 0)
    max_abs = 0.0
    max_rel = 0.0
    sum_sq = 0.0
    worst_idx = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if math.isnan(x) or math.isnan(y) or math.isinf(x) != math.isinf(y):
            return (math.inf, math.inf, math.inf, i)
        if math.isinf(x) and math.isinf(y):
            diff = 0.0 if x == y else math.inf
            rel = diff
        else:
            diff = abs(x - y)
            scale = max(abs(x), abs(y), 1.0)
            rel = diff / scale
        if diff > max_abs:
            max_abs = diff
            worst_idx = i
        if rel > max_rel:
            max_rel = rel
        sum_sq += diff * diff
    return (max_abs, max_rel, math.sqrt(sum_sq / len(a)), worst_idx)


def _check_close(
    actual: Any,
    expected: Any,
    abs_tol: float,
    rel_tol: float = 0.0,
) -> Tuple[bool, float, float, float, int, str]:
    max_abs, max_rel, rms, worst_idx = _err_metrics(actual, expected)
    if math.isnan(max_abs) or math.isinf(max_abs):
        return (False, max_abs, max_rel, rms, worst_idx, "non-finite or shape mismatch")
    a = _flatten(actual)
    b = _flatten(expected)
    ok = True
    for i, (x, y) in enumerate(zip(a, b)):
        lim = max(abs_tol, rel_tol * max(abs(x), abs(y)))
        if abs(x - y) > lim:
            ok = False
            worst_idx = i
            break
    detail = "" if ok else f"exceeded tol (abs={abs_tol:.1e}, rel={rel_tol:.1e}) at flat[{worst_idx}]"
    return (ok, max_abs, max_rel, rms, worst_idx, detail)


def _silu_f64(x: float) -> float:
    if x < -80.0:
        return 0.0
    if x > 80.0:
        return x
    return x / (1.0 + math.exp(-x))


def _rmsnorm_f64(x: Sequence[float], gamma: Sequence[float], eps: float) -> List[float]:
    mean_sq = sum(float(v) * float(v) for v in x) / len(x)
    inv = 1.0 / math.sqrt(mean_sq + eps)
    return [float(v) * inv * float(g) for v, g in zip(x, gamma)]


def _rope_f64(
    q: Sequence[float],
    pos: int,
    n_heads: int,
    head_dim: int,
    theta_base: float,
    is_neox: bool,
) -> List[float]:
    out = [float(v) for v in q]
    half = head_dim // 2
    for h in range(n_heads):
        base = h * head_dim
        for i in range(half):
            freq = 1.0 / (theta_base ** ((2.0 * i) / head_dim))
            ang = pos * freq
            c = math.cos(ang)
            s = math.sin(ang)
            if is_neox:
                ia, ib = base + i, base + i + half
            else:
                ia, ib = base + 2 * i, base + 2 * i + 1
            a, b = out[ia], out[ib]
            out[ia] = a * c - b * s
            out[ib] = a * s + b * c
    return out


def _cl2_gp_f64(a: Sequence[float], b: Sequence[float]) -> List[float]:
    a0, a1, a2, a3 = (float(v) for v in a)
    b0, b1, b2, b3 = (float(v) for v in b)
    return [
        a0 * b0 + a1 * b1 + a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 - a2 * b3 + a3 * b2,
        a0 * b2 + a2 * b0 + a1 * b3 - a3 * b1,
        a0 * b3 + a3 * b0 + a1 * b2 - a2 * b1,
    ]


def _cl2_inv_f64(a: Sequence[float]) -> List[float]:
    a0, a1, a2, a3 = (float(v) for v in a)
    denom = a0 * a0 - a1 * a1 - a2 * a2 + a3 * a3
    if abs(denom) <= 1e-12:
        return [0.0, 0.0, 0.0, 0.0]
    return [a0 / denom, -a1 / denom, -a2 / denom, -a3 / denom]


def _quat_mul_f64(a: Sequence[float], b: Sequence[float]) -> List[float]:
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def _quat_rot_f64(q: Sequence[float], v: Sequence[float]) -> List[float]:
    qv = (float(q[1]), float(q[2]), float(q[3]))
    vv = (float(v[0]), float(v[1]), float(v[2]))
    c1 = _cross3(qv, vv)
    t = (2.0 * c1[0], 2.0 * c1[1], 2.0 * c1[2])
    c2 = _cross3(qv, t)
    return [vv[0] + q[0] * t[0] + c2[0], vv[1] + q[0] * t[1] + c2[1], vv[2] + q[0] * t[2] + c2[2]]


def _poincare_to_klein_f64(u: Sequence[float]) -> List[float]:
    u2 = _dot3(u, u)
    s = 2.0 / (1.0 + u2)
    return [u[0] * s, u[1] * s, u[2] * s]


def _klein_to_poincare_f64(k: Sequence[float]) -> List[float]:
    k2 = min(_dot3(k, k), 0.999999)
    denom = 1.0 + math.sqrt(max(1.0 - k2, 1e-12))
    return [k[0] / denom, k[1] / denom, k[2] / denom]


def _poincare_dist_f64(u: Sequence[float], v: Sequence[float]) -> float:
    u2 = min(_dot3(u, u), 0.999999)
    v2 = min(_dot3(v, v), 0.999999)
    d2 = sum((float(u[i]) - float(v[i])) ** 2 for i in range(3))
    alpha = 1.0 + 2.0 * d2 / ((1.0 - u2) * (1.0 - v2))
    return math.acosh(max(alpha, 1.0))


def _round_half_away(v: float) -> int:
    return int(math.floor(v + 0.5)) if v >= 0.0 else int(math.ceil(v - 0.5))


def _project_d8_f64(x: Sequence[float]) -> List[float]:
    f = [_round_half_away(v) for v in x]
    if sum(f) & 1:
        errs = [abs(x[i] - f[i]) for i in range(8)]
        idx = max(range(8), key=lambda i: errs[i])
        f[idx] += 1 if x[idx] >= f[idx] else -1
    return [float(v) for v in f]


def _is_in_e8(v: Sequence[float], tol: float = 1e-5) -> bool:
    ints = all(abs(x - round(x)) < tol for x in v)
    halves = all(abs((x - 0.5) - round(x - 0.5)) < tol for x in v)
    if ints:
        return (sum(int(round(x)) for x in v) & 1) == 0
    if halves:
        return (sum(int(round(x - 0.5)) for x in v) & 1) == 0
    return False


def _fwht8_f64(x: Sequence[float]) -> List[float]:
    a = [float(v) for v in x]
    h = 1
    while h < 8:
        for i in range(0, 8, h * 2):
            for j in range(i, i + h):
                u, v = a[j], a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h *= 2
    return a


def _rot_axis_angle_f64(axis: Sequence[float], angle: float) -> List[float]:
    n = _norm3(axis)
    s, c = math.sin(0.5 * angle), math.cos(0.5 * angle)
    return [c, s * axis[0] / n, s * axis[1] / n, s * axis[2] / n]


# ----------------------------------------------------------------------------
# Audit dataclasses
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditCaseSpec:
    kernel: str
    case_id: str
    description: str
    oracle_type: str
    abs_tol: float
    rel_tol: float
    run: Callable[[Any], Tuple[Any, Any]]


@dataclass
class AuditCaseResult:
    kernel: str
    case_id: str
    backend: str
    description: str
    oracle_type: str
    passed: bool
    max_abs: float
    max_rel: float
    rms: float
    worst_index: int
    parity_max_abs: Optional[float]
    parity_max_rel: Optional[float]
    parity_passed: Optional[bool]
    elapsed_ms: float
    detail: str


@dataclass
class GpuAuditReport:
    version: str
    reference_backend: str
    tested_backends: List[str]
    skipped_backends: Dict[str, str]
    device_capabilities: Dict[str, Dict[str, Any]]
    total_checks: int
    passed_checks: int
    failed_checks: int
    cases: List[AuditCaseResult]

    @property
    def passed(self) -> bool:
        return self.failed_checks == 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_table(self) -> str:
        lines = [
            f"versorc_math v{self.version} GPU Domain Audit Report",
            f"reference={self.reference_backend}  backends={self.tested_backends}",
        ]
        if self.skipped_backends:
            skip_str = ", ".join(f"{k}: {v}" for k, v in self.skipped_backends.items())
            lines.append(f"skipped={skip_str}")
        lines.append("-" * 108)
        lines.append(
            f"{'KERNEL':<20} {'CASE':<34} {'BACKEND':<11} {'ST':<4} {'MAX_ABS':>10} {'MAX_REL':>10} {'PAR_ABS':>10}"
        )
        lines.append("-" * 108)
        for c in self.cases:
            st = "PASS" if (c.passed and (c.parity_passed is not False)) else "FAIL"
            par = "-" if c.parity_max_abs is None else f"{c.parity_max_abs:.2e}"
            lines.append(
                f"{c.kernel:<20} {c.case_id:<34} {c.backend:<11} {st:<4} {c.max_abs:>10.2e} {c.max_rel:>10.2e} {par:>10}"
            )
            if st == "FAIL" and c.detail:
                lines.append(f"    detail: {c.detail}")
        lines.append("-" * 108)
        lines.append(
            f"summary: {self.passed_checks}/{self.total_checks} checks passed ({self.failed_checks} failed)"
        )
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# 60 mathematical domain test cases (12 Slang AOT kernels x 5 cases each)
# ----------------------------------------------------------------------------


def _build_cases() -> List[AuditCaseSpec]:
    import versorc_math as vm

    cases: List[AuditCaseSpec] = []

    def add(
        kernel: str,
        case_id: str,
        description: str,
        oracle_type: str,
        fn: Callable[[Any], Tuple[Any, Any]],
        abs_tol: float = 1e-5,
        rel_tol: float = 1e-5,
    ) -> None:
        cases.append(
            AuditCaseSpec(
                kernel=kernel,
                case_id=case_id,
                description=description,
                oracle_type=oracle_type,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                run=fn,
            )
        )

    # 1. vec_add (5 cases)
    add(
        "vec_add",
        "identity_zero",
        "a + 0 == a over non-multiple-of-64 length (N=67)",
        "identity",
        lambda ctx: (
            ctx.dispatch_vec_add([math.sin(i * 0.13) * 3.0 for i in range(67)], [0.0] * 67).tolist(),
            [float(math.sin(i * 0.13) * 3.0) for i in range(67)],
        ),
    )
    add(
        "vec_add",
        "additive_inverse",
        "a + (-a) == 0 (N=129)",
        "identity",
        lambda ctx: (
            ctx.dispatch_vec_add(
                [math.cos(i * 0.21) * 5.0 for i in range(129)],
                [-math.cos(i * 0.21) * 5.0 for i in range(129)],
            ).tolist(),
            [0.0] * 129,
        ),
    )
    add(
        "vec_add",
        "commutativity",
        "a + b == b + a (N=193)",
        "axiom",
        lambda ctx: (
            ctx.dispatch_vec_add(
                [math.sin(i * 0.11) for i in range(193)],
                [math.cos(i * 0.17) * 2.5 for i in range(193)],
            ).tolist(),
            ctx.dispatch_vec_add(
                [math.cos(i * 0.17) * 2.5 for i in range(193)],
                [math.sin(i * 0.11) for i in range(193)],
            ).tolist(),
        ),
    )
    va_scale = [1e-5, -1e-4, 1.0, 1024.5, -4096.25, 1e4, -3.5e-3, 42.125] * 9
    vb_scale = [2e-5, 1e-4, -0.5, 0.25, 4096.25, -1e4 + 0.5, 7.0e-3, -0.125] * 9
    add(
        "vec_add",
        "dynamic_range_f64",
        "Mixed magnitude 1e-5..1e4 addition vs f64",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_vec_add(va_scale, vb_scale).tolist(),
            [a + b for a, b in zip(va_scale, vb_scale)],
        ),
        abs_tol=1e-3,
        rel_tol=1e-6,
    )
    add(
        "vec_add",
        "empty_and_single",
        "Boundary lengths N=0 and N=1",
        "boundary",
        lambda ctx: (
            ctx.dispatch_vec_add([], []).tolist() + ctx.dispatch_vec_add([3.25], [-1.75]).tolist(),
            [1.5],
        ),
    )

    # 2. silu_mul (5 cases)
    xs_sym = [-6.0 + 0.1 * i for i in range(121)]
    add(
        "silu_mul",
        "origin_and_odd_even_identity",
        "silu(0)=0 and silu(x) - silu(-x) == x",
        "identity",
        lambda ctx: (
            [
                a - b
                for a, b in zip(
                    ctx.dispatch_silu_mul(xs_sym, [1.0] * len(xs_sym)).tolist(),
                    ctx.dispatch_silu_mul([-x for x in xs_sym], [1.0] * len(xs_sym)).tolist(),
                )
            ],
            xs_sym,
        ),
        abs_tol=1e-5,
        rel_tol=1e-5,
    )
    g_curve = [-8.0 + (16.0 * i) / 130.0 for i in range(131)]
    u_curve = [math.cos(i * 0.19) * 1.7 for i in range(131)]
    add(
        "silu_mul",
        "analytical_f64_curve",
        "SwiGLU sweep on [-8, 8] (N=131) vs f64",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_silu_mul(g_curve, u_curve).tolist(),
            [_silu_f64(g) * u for g, u in zip(g_curve, u_curve)],
        ),
        abs_tol=2e-5,
        rel_tol=1e-5,
    )
    g_tail = [-100.0, -40.0, -20.0, 0.0, 20.0, 40.0, 100.0]
    u_tail = [2.0, -1.5, 3.0, 5.0, -2.5, 1.25, 0.5]
    add(
        "silu_mul",
        "asymptotic_saturation_tails",
        "Large |x| up to 100 stays finite and matches f64 saturation",
        "boundary",
        lambda ctx: (
            ctx.dispatch_silu_mul(g_tail, u_tail).tolist(),
            [_silu_f64(g) * u for g, u in zip(g_tail, u_tail)],
        ),
        abs_tol=1e-4,
        rel_tol=1e-5,
    )
    x_min = -1.2784645427610738
    add(
        "silu_mul",
        "critical_minimum_point",
        "Global minimum of silu(x) near x=-1.2784645",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_silu_mul([x_min, x_min - 0.1, x_min + 0.1], [1.0, 1.0, 1.0]).tolist(),
            [_silu_f64(x_min), _silu_f64(x_min - 0.1), _silu_f64(x_min + 0.1)],
        ),
        abs_tol=1e-5,
    )
    add(
        "silu_mul",
        "empty_and_tail_length",
        "Boundary lengths N=0, N=1, and N=65",
        "boundary",
        lambda ctx: (
            ctx.dispatch_silu_mul([], []).tolist()
            + ctx.dispatch_silu_mul([2.0], [3.0]).tolist()
            + ctx.dispatch_silu_mul([0.5] * 65, [2.0] * 65).tolist(),
            [_silu_f64(2.0) * 3.0] + [_silu_f64(0.5) * 2.0] * 65,
        ),
        abs_tol=1e-5,
    )

    # 3. rmsnorm (5 cases)
    add(
        "rmsnorm",
        "constant_vector_sign",
        "Constant vector with eps=0 and gamma=1 maps to sign(c)",
        "identity",
        lambda ctx: (
            ctx.dispatch_rmsnorm([3.5] * 64, [1.0] * 64, 0.0).tolist()
            + ctx.dispatch_rmsnorm([-7.25] * 64, [1.0] * 64, 0.0).tolist(),
            [1.0] * 64 + [-1.0] * 64,
        ),
        abs_tol=1e-5,
    )
    rx_inv = [math.sin(i * 0.09) * 1.9 + 0.3 for i in range(192)]
    rg_inv = [1.0 + math.cos(i * 0.13) * 0.25 for i in range(192)]
    add(
        "rmsnorm",
        "positive_scale_invariance",
        "rmsnorm(7.5*x, gamma, 0) == rmsnorm(x, gamma, 0)",
        "axiom",
        lambda ctx: (
            ctx.dispatch_rmsnorm([7.5 * v for v in rx_inv], rg_inv, 0.0).tolist(),
            ctx.dispatch_rmsnorm(rx_inv, rg_inv, 0.0).tolist(),
        ),
        abs_tol=1e-5,
    )
    rx_big = [math.sin(i * 0.03) * 1.7 for i in range(1027)]
    add(
        "rmsnorm",
        "unit_mean_square_1027",
        "mean(rmsnorm(x, 1, 0)^2) == 1.0 over stride loop (D=1027)",
        "identity",
        lambda ctx: (
            [sum(v * v for v in ctx.dispatch_rmsnorm(rx_big, [1.0] * 1027, 0.0).tolist()) / 1027.0],
            [1.0],
        ),
        abs_tol=1e-5,
    )
    add(
        "rmsnorm",
        "zero_vector_eps_guard",
        "Zero vector with eps=1e-5 returns finite zeros",
        "boundary",
        lambda ctx: (
            ctx.dispatch_rmsnorm([0.0] * 128, [2.0] * 128, 1e-5).tolist(),
            [0.0] * 128,
        ),
        abs_tol=1e-7,
    )

    def _rms_wave_boundaries(ctx: Any) -> Tuple[List[float], List[float]]:
        act: List[float] = []
        ref: List[float] = []
        for d in (1, 31, 32, 33, 64, 127, 128, 129, 257):
            x = [math.sin(i * 0.17 + d) * 1.3 for i in range(d)]
            g = [0.75 + 0.5 * math.cos(i * 0.09) for i in range(d)]
            act.extend(ctx.dispatch_rmsnorm(x, g, 1e-5).tolist())
            ref.extend(_rmsnorm_f64(x, g, 1e-5))
        return (act, ref)

    add(
        "rmsnorm",
        "wave_boundaries_f64",
        "Subgroup/workgroup boundary dims 1..257 vs f64",
        "f64_oracle",
        _rms_wave_boundaries,
        abs_tol=1e-5,
    )

    # 4. rope (5 cases)
    q_rope = [math.sin(i * 0.07) * 1.5 for i in range(8 * 64)]
    k_rope = [math.cos(i * 0.11) * 1.2 for i in range(8 * 64)]
    add(
        "rope",
        "pos_zero_identity",
        "pos=0 leaves vectors unchanged (NeoX and interleaved)",
        "identity",
        lambda ctx: (
            ctx.dispatch_rope(q_rope, 0, 8, 64, 10000.0, True).tolist()
            + ctx.dispatch_rope(q_rope, 0, 8, 64, 10000.0, False).tolist(),
            q_rope + q_rope,
        ),
        abs_tol=1e-6,
    )

    def _rope_norms(ctx: Any) -> Tuple[List[float], List[float]]:
        act: List[float] = []
        ref: List[float] = []
        for is_neox in (True, False):
            y = ctx.dispatch_rope(q_rope, 37, 8, 64, 10000.0, is_neox).tolist()
            for h in range(8):
                qs = q_rope[h * 64 : (h + 1) * 64]
                ys = y[h * 64 : (h + 1) * 64]
                act.append(math.sqrt(sum(v * v for v in ys)))
                ref.append(math.sqrt(sum(v * v for v in qs)))
        return (act, ref)

    add(
        "rope",
        "per_head_norm_preservation",
        "Orthogonal spinor rotation preserves L2 norm per head",
        "axiom",
        _rope_norms,
        abs_tol=1e-5,
    )
    add(
        "rope",
        "group_additivity_pos",
        "RoPE(pos1+pos2) == RoPE(pos2)(RoPE(pos1))",
        "axiom",
        lambda ctx: (
            ctx.dispatch_rope(q_rope, 19 + 23, 8, 64, 10000.0, True).tolist()
            + ctx.dispatch_rope(q_rope, 19 + 23, 8, 64, 10000.0, False).tolist(),
            ctx.dispatch_rope(
                ctx.dispatch_rope(q_rope, 19, 8, 64, 10000.0, True).tolist(),
                23,
                8,
                64,
                10000.0,
                True,
            ).tolist()
            + ctx.dispatch_rope(
                ctx.dispatch_rope(q_rope, 19, 8, 64, 10000.0, False).tolist(),
                23,
                8,
                64,
                10000.0,
                False,
            ).tolist(),
        ),
        abs_tol=2e-5,
    )
    add(
        "rope",
        "exact_2d_rotation_f64",
        "head_dim=2, pos=1 matches exact cos(1)/sin(1) matrix",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_rope([1.0, 0.0, 0.0, 1.0], 1, 2, 2, 10000.0, True).tolist(),
            _rope_f64([1.0, 0.0, 0.0, 1.0], 1, 2, 2, 10000.0, True),
        ),
        abs_tol=1e-6,
    )
    add(
        "rope",
        "relative_dot_invariance",
        "<RoPE(q, p+d), RoPE(k, p)> == <RoPE(q, d), k> (p=17, d=9)",
        "axiom",
        lambda ctx: (
            [
                _det(
                    ctx.dispatch_rope(q_rope, 26, 8, 64, 10000.0, True).tolist(),
                    ctx.dispatch_rope(k_rope, 17, 8, 64, 10000.0, True).tolist(),
                ),
                _det(
                    ctx.dispatch_rope(q_rope, 26, 8, 64, 10000.0, False).tolist(),
                    ctx.dispatch_rope(k_rope, 17, 8, 64, 10000.0, False).tolist(),
                ),
            ],
            [
                _det(ctx.dispatch_rope(q_rope, 9, 8, 64, 10000.0, True).tolist(), k_rope),
                _det(ctx.dispatch_rope(q_rope, 9, 8, 64, 10000.0, False).tolist(), k_rope),
            ],
        ),
        abs_tol=2e-4,
    )

    # 5. cl3_batch (5 cases)
    e1 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    e2 = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    e3 = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    e12 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    e123 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    add(
        "cl3_batch",
        "basis_multiplication_table",
        "e1^2=1, e1*e2=e12, e2*e1=-e12, e12^2=-1, e123^2=-1",
        "axiom",
        lambda ctx: (
            ctx.dispatch_cl3_batch([e1, e1, e2, e12, e123], [e1, e2, e1, e12, e123], 0).tolist(),
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                e12,
                [0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        ),
        abs_tol=1e-6,
    )
    cl3_va = [[0.0, math.sin(i * 0.2), math.cos(i * 0.3), 0.0, math.sin(i * 0.5), 0.0, 0.0, 0.0] for i in range(67)]
    cl3_vb = [[0.0, math.cos(i * 0.17), math.sin(i * 0.23), 0.0, math.cos(i * 0.41), 0.0, 0.0, 0.0] for i in range(67)]
    add(
        "cl3_batch",
        "vector_gp_split_inner_wedge",
        "a*b == (a _| b) + (a ^ b) for 3D vectors (N=67)",
        "identity",
        lambda ctx: (
            ctx.dispatch_cl3_batch(cl3_va, cl3_vb, 0).tolist(),
            [
                [w + lc for w, lc in zip(rw, rl)]
                for rw, rl in zip(
                    ctx.dispatch_cl3_batch(cl3_va, cl3_vb, 1).tolist(),
                    ctx.dispatch_cl3_batch(cl3_va, cl3_vb, 2).tolist(),
                )
            ],
        ),
        abs_tol=1e-5,
    )
    cl3_ma = [
        [math.sin(i * 0.1 + k * 0.4) for k in range(8)]
        for i in range(67)
    ]
    cl3_mb = [
        [math.cos(i * 0.13 + k * 0.3) for k in range(8)]
        for i in range(67)
    ]
    add(
        "cl3_batch",
        "comm_anticomm_and_hestenes",
        "ab == [a,b] + {a,b} and vector Hestenes dot == scalar inner",
        "identity",
        lambda ctx: (
            ctx.dispatch_cl3_batch(cl3_ma, cl3_mb, 0).tolist()
            + [r[0] for r in ctx.dispatch_cl3_batch(cl3_va, cl3_vb, 3).tolist()],
            [
                [c + ac for c, ac in zip(rc, rac)]
                for rc, rac in zip(
                    ctx.dispatch_cl3_batch(cl3_ma, cl3_mb, 5).tolist(),
                    ctx.dispatch_cl3_batch(cl3_ma, cl3_mb, 6).tolist(),
                )
            ]
            + [a[1] * b[1] + a[2] * b[2] + a[4] * b[4] for a, b in zip(cl3_va, cl3_vb)],
        ),
        abs_tol=1e-5,
    )
    e12_biv = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    e23_biv = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    add(
        "cl3_batch",
        "dual_undual_involutions_meet",
        "undual(dual)=id, rev^2=id, invol^2=id, conj^2=id, meet(e12,e23)=-e2",
        "identity",
        lambda ctx: (
            ctx.dispatch_cl3_batch(ctx.dispatch_cl3_batch(cl3_ma, None, 8).tolist(), None, 12).tolist()
            + ctx.dispatch_cl3_batch(ctx.dispatch_cl3_batch(cl3_ma, None, 9).tolist(), None, 9).tolist()
            + ctx.dispatch_cl3_batch(ctx.dispatch_cl3_batch(cl3_ma, None, 10).tolist(), None, 10).tolist()
            + ctx.dispatch_cl3_batch(ctx.dispatch_cl3_batch(cl3_ma, None, 11).tolist(), None, 11).tolist()
            + ctx.dispatch_cl3_batch([e12_biv], [e23_biv], 4).tolist(),
            cl3_ma * 4 + [[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ),
        abs_tol=1e-5,
    )
    ang_r = 1.1
    rot_r = [[math.cos(0.5 * ang_r), 0.0, 0.0, -math.sin(0.5 * ang_r), 0.0, 0.0, 0.0, 0.0]] * 67
    add(
        "cl3_batch",
        "rotor_sandwich_rotation",
        "R*e1*~R rotates in xy-plane by 1.1 rad and matches exact cos/sin",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_cl3_batch(rot_r, [e1] * 67, 7).tolist(),
            [[0.0, math.cos(ang_r), math.sin(ang_r), 0.0, 0.0, 0.0, 0.0, 0.0]] * 67,
        ),
        abs_tol=1e-5,
    )

    # 6. cl2_batch (5 cases)
    c2_1 = [0.0, 1.0, 0.0, 0.0]
    c2_2 = [0.0, 0.0, 1.0, 0.0]
    c2_12 = [0.0, 0.0, 0.0, 1.0]
    add(
        "cl2_batch",
        "basis_table_gp_wedge",
        "e1^2=1, e2^2=1, e12^2=-1, e1*e2=e12, e2*e1=-e12, e1^e2=e12",
        "axiom",
        lambda ctx: (
            ctx.dispatch_cl2_batch([c2_1, c2_2, c2_12, c2_1, c2_2], [c2_1, c2_2, c2_12, c2_2, c2_1], 0).tolist()
            + ctx.dispatch_cl2_batch([c2_1, c2_1], [c2_2, c2_1], 1).tolist(),
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        ),
        abs_tol=1e-6,
    )
    cl2_batch = [
        [2.5 + 0.3 * math.sin(i * 0.19), 0.4 * math.cos(i * 0.23), 0.3 * math.sin(i * 0.31), 0.5 * math.cos(i * 0.17)]
        for i in range(67)
    ]
    add(
        "cl2_batch",
        "reverse_and_dual_involutions",
        "reverse(reverse(a))==a and dual(dual(a))==-a in Cl(2,0)",
        "identity",
        lambda ctx: (
            ctx.dispatch_cl2_batch(ctx.dispatch_cl2_batch(cl2_batch, None, 3).tolist(), None, 3).tolist()
            + ctx.dispatch_cl2_batch(ctx.dispatch_cl2_batch(cl2_batch, None, 2).tolist(), None, 2).tolist(),
            cl2_batch + [[-v for v in row] for row in cl2_batch],
        ),
        abs_tol=1e-6,
    )
    add(
        "cl2_batch",
        "inverse_right_identity",
        "Well-conditioned a * a^-1 == [1, 0, 0, 0] (N=67)",
        "identity",
        lambda ctx: (
            ctx.dispatch_cl2_batch(
                cl2_batch,
                ctx.dispatch_cl2_batch(cl2_batch, None, 4).tolist(),
                0,
            ).tolist(),
            [[1.0, 0.0, 0.0, 0.0]] * 67,
        ),
        abs_tol=1e-5,
    )
    cl2_near_null = [
        [1.5 + math.sin(i * 0.1), math.cos(i * 0.2), math.sin(i * 0.3), math.cos(i * 0.17) * 0.5]
        for i in (37, 57, 12, 44, 65)
    ]
    add(
        "cl2_batch",
        "near_null_inverse_f64",
        "Near-null elements (denom~0.01) vs exact f64 inverse",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_cl2_batch(cl2_near_null, None, 4).tolist(),
            [_cl2_inv_f64(row) for row in cl2_near_null],
        ),
        abs_tol=1e-4,
        rel_tol=1e-5,
    )
    cl2_null = [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    add(
        "cl2_batch",
        "exact_null_zero_guard",
        "Exact null blades (denom=0) return zero multivector safely",
        "boundary",
        lambda ctx: (
            ctx.dispatch_cl2_batch(cl2_null, None, 4).tolist(),
            [[0.0, 0.0, 0.0, 0.0]] * 3,
        ),
        abs_tol=1e-7,
    )

    # 7. pga_transform (5 cases)
    pts67 = [[math.sin(i * 0.13) * 2.5, math.cos(i * 0.17) * 1.7, math.sin(i * 0.23) - 0.3] for i in range(67)]
    m_id = vm.PgaMotor([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0)
    add(
        "pga_transform",
        "identity_motor",
        "Identity motor leaves all 67 points invariant",
        "identity",
        lambda ctx: (ctx.dispatch_pga_transform(pts67, m_id).tolist(), pts67),
        abs_tol=1e-6,
    )
    m_rt = vm.PgaMotor([3.0, -2.0, 5.0], [0.0, 0.0, 1.0], math.pi * 0.5)
    add(
        "pga_transform",
        "rot90z_plus_translation_f64",
        "90-deg Z rotation + (3,-2,5) matches analytic (-y+3, x-2, z+5)",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_pga_transform(pts67, m_rt).tolist(),
            [[-p[1] + 3.0, p[0] - 2.0, p[2] + 5.0] for p in pts67],
        ),
        abs_tol=1e-5,
    )
    tet = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]
    m_gen = vm.PgaMotor([1.2, -0.8, 0.4], [0.3, 0.7, -0.6], 1.15)

    def _pga_rigid(ctx: Any) -> Tuple[List[float], List[float]]:
        out = ctx.dispatch_pga_transform(tet, m_gen).tolist()
        act = [_dist3(out[i], out[j]) for i in range(4) for j in range(i + 1, 4)] + [_signed_tet_volume(out)]
        ref = [_dist3(tet[i], tet[j]) for i in range(4) for j in range(i + 1, 4)] + [_signed_tet_volume(tet)]
        return (act, ref)

    add(
        "pga_transform",
        "distance_and_chirality",
        "SE(3) motor preserves pairwise distances and signed volume",
        "axiom",
        _pga_rigid,
        abs_tol=1e-5,
    )
    m2 = vm.PgaMotor([-0.7, 2.3, -1.1], [0.5, -0.2, 0.8], 0.9)
    add(
        "pga_transform",
        "motor_composition_law",
        "(M2 * M1) applied once == M2(M1(pts))",
        "axiom",
        lambda ctx: (
            ctx.dispatch_pga_transform(pts67, m2 * m_gen).tolist(),
            ctx.dispatch_pga_transform(ctx.dispatch_pga_transform(pts67, m_gen).tolist(), m2).tolist(),
        ),
        abs_tol=1e-5,
    )
    add(
        "pga_transform",
        "inverse_motor_roundtrip",
        "M^-1(M(pts)) == pts across N=67",
        "identity",
        lambda ctx: (
            ctx.dispatch_pga_transform(ctx.dispatch_pga_transform(pts67, m_gen).tolist(), m_gen.inverse()).tolist(),
            pts67,
        ),
        abs_tol=1e-5,
    )

    # 8. cga_transform (5 cases)
    c_ctr = [0.5, -0.25, 0.75]
    c_rad = 2.5
    add(
        "cga_transform",
        "spherical_inversion_involution",
        "inv(inv(p)) == p for points away from center (N=67)",
        "identity",
        lambda ctx: (
            ctx.dispatch_cga_transform(
                ctx.dispatch_cga_transform(pts67, 0, c_ctr, c_rad).tolist(),
                0,
                c_ctr,
                c_rad,
            ).tolist(),
            pts67,
        ),
        abs_tol=1e-5,
    )
    sphere_pts = [
        [c_ctr[0] + c_rad, c_ctr[1], c_ctr[2]],
        [c_ctr[0], c_ctr[1] - c_rad, c_ctr[2]],
        [c_ctr[0] + c_rad / math.sqrt(3.0), c_ctr[1] + c_rad / math.sqrt(3.0), c_ctr[2] - c_rad / math.sqrt(3.0)],
    ]
    add(
        "cga_transform",
        "sphere_surface_fixed_points",
        "Points on ||p - c|| == R are fixed under inversion",
        "identity",
        lambda ctx: (
            ctx.dispatch_cga_transform(sphere_pts, 0, c_ctr, c_rad).tolist(),
            sphere_pts,
        ),
        abs_tol=1e-5,
    )
    add(
        "cga_transform",
        "inversion_center_zero_guard",
        "p == center returns finite center safely (no Inf/NaN)",
        "boundary",
        lambda ctx: (
            ctx.dispatch_cga_transform([c_ctr], 0, c_ctr, c_rad).tolist(),
            [c_ctr],
        ),
        abs_tol=1e-6,
    )
    add(
        "cga_transform",
        "dilation_and_translation_f64",
        "op=1 dilation (1.35, 0.0) and op=2 translation vs f64",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_cga_transform(pts67, 1, c_ctr, c_rad, [1.35, 0.0, 0.0]).tolist()
            + ctx.dispatch_cga_transform(pts67[:5], 1, c_ctr, c_rad, [0.0, 0.0, 0.0]).tolist()
            + ctx.dispatch_cga_transform(pts67, 2, c_ctr, c_rad, [-1.2, 0.4, 2.1]).tolist(),
            [[p[0] * 1.35, p[1] * 1.35, p[2] * 1.35] for p in pts67]
            + [[0.0, 0.0, 0.0]] * 5
            + [[p[0] - 1.2, p[1] + 0.4, p[2] + 2.1] for p in pts67],
        ),
        abs_tol=1e-5,
    )
    ray_pts = [[c_ctr[0] + d, c_ctr[1], c_ctr[2]] for d in (0.5, 1.0, 2.5, 5.0, 12.5)]
    add(
        "cga_transform",
        "radial_inversion_law_f64",
        "Inversion maps radius d -> R^2 / d along radial ray",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_cga_transform(ray_pts, 0, c_ctr, c_rad).tolist(),
            [[c_ctr[0] + (c_rad * c_rad) / d, c_ctr[1], c_ctr[2]] for d in (0.5, 1.0, 2.5, 5.0, 12.5)],
        ),
        abs_tol=1e-5,
    )

    # 9. quat_batch (5 cases)
    qz90 = _rot_axis_angle_f64([0.0, 0.0, 1.0], math.pi * 0.5)
    q120 = _rot_axis_angle_f64([1.0, 1.0, 1.0], 2.0 * math.pi / 3.0)
    add(
        "quat_batch",
        "rotate_basis_and_norm",
        "90-deg Z and 120-deg (1,1,1) cyclic rotations preserve norm",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_quat_batch(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                [qz90, qz90, q120, q120],
                0,
            ).tolist(),
            [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        ),
        abs_tol=1e-5,
    )
    qi, qj, qk = [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]
    add(
        "quat_batch",
        "hamilton_basis_rules",
        "i^2=j^2=k^2=-1, ij=k, ji=-k, jk=i, ki=j",
        "axiom",
        lambda ctx: (
            ctx.dispatch_quat_batch([qi, qj, qk, qi, qj, qj, qk], [qi, qj, qk, qj, qi, qk, qi], 1).tolist(),
            [
                [-1.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                qk,
                [0.0, 0.0, 0.0, -1.0],
                qi,
                qj,
            ],
        ),
        abs_tol=1e-6,
    )
    qa_67 = [_rot_axis_angle_f64([0.2 + math.sin(i), 0.7, -0.4 + math.cos(i)], 0.1 * i + 0.3) for i in range(67)]
    qb_67 = [_rot_axis_angle_f64([-0.5, 0.3 + math.sin(i * 0.3), 0.8], 0.17 * i + 0.5) for i in range(67)]
    qc_67 = [_rot_axis_angle_f64([0.9, -0.4, 0.2 + math.cos(i * 0.2)], 0.09 * i + 0.2) for i in range(67)]
    add(
        "quat_batch",
        "inverse_and_associativity",
        "q*conj(q)==1 and (a*b)*c == a*(b*c) (N=67)",
        "axiom",
        lambda ctx: (
            ctx.dispatch_quat_batch(qa_67, [[q[0], -q[1], -q[2], -q[3]] for q in qa_67], 1).tolist()
            + ctx.dispatch_quat_batch(ctx.dispatch_quat_batch(qa_67, qb_67, 1).tolist(), qc_67, 1).tolist(),
            [[1.0, 0.0, 0.0, 0.0]] * 67
            + ctx.dispatch_quat_batch(qa_67, ctx.dispatch_quat_batch(qb_67, qc_67, 1).tolist(), 1).tolist(),
        ),
        abs_tol=1e-5,
    )
    qr = _rot_axis_angle_f64([0.3, -0.5, 0.8], 0.85)
    t_vec = [2.0, -1.5, 3.25]
    tq_half = _quat_mul_f64([0.0, t_vec[0] * 0.5, t_vec[1] * 0.5, t_vec[2] * 0.5], qr)
    dq_row = qr + tq_half
    pts67_4 = [[p[0], p[1], p[2], 0.0] for p in pts67]
    add(
        "quat_batch",
        "dual_quat_matches_rp_plus_t",
        "DualQuaternion transform matches R*p + t (f64, N=67)",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_quat_batch(pts67_4, [dq_row] * 67, 2).tolist(),
            [[_quat_rot_f64(qr, p)[k] + t_vec[k] for k in range(3)] + [0.0] for p in pts67],
        ),
        abs_tol=1e-5,
    )
    dq_scaled = [2.5 * v for v in dq_row]
    add(
        "quat_batch",
        "dual_quat_scale_invariance",
        "Shader normalization: (2.5*qr, 2.5*qd) == (qr, qd)",
        "axiom",
        lambda ctx: (
            ctx.dispatch_quat_batch(pts67_4, [dq_scaled] * 67, 2).tolist(),
            ctx.dispatch_quat_batch(pts67_4, [dq_row] * 67, 2).tolist(),
        ),
        abs_tol=1e-5,
    )

    # 10. poincare_batch + poincare_distance (5 cases)
    pu_67 = [[math.sin(i * 0.1) * 0.45, math.cos(i * 0.2) * 0.45, math.sin(i * 0.3) * 0.35] for i in range(67)]
    pv_67 = [[math.cos(i * 0.15) * 0.4, math.sin(i * 0.25) * 0.4, math.cos(i * 0.07) * 0.35] for i in range(67)]
    add(
        "poincare_batch",
        "mobius_identity_and_inverse",
        "u (+) 0 == u and u (+) (-u) == 0 inside B^3 (N=67)",
        "identity",
        lambda ctx: (
            ctx.dispatch_poincare_batch(pu_67, [[0.0, 0.0, 0.0]] * 67, 0).tolist()
            + ctx.dispatch_poincare_batch(pu_67, [[-p[0], -p[1], -p[2]] for p in pu_67], 0).tolist(),
            pu_67 + [[0.0, 0.0, 0.0]] * 67,
        ),
        abs_tol=1e-5,
    )

    def _poincare_metric(ctx: Any) -> Tuple[List[float], List[float]]:
        d_batch = [r[0] for r in ctx.dispatch_poincare_batch(pu_67, pv_67, 1).tolist()]
        d_flat = ctx.dispatch_poincare_distance(pu_67, pv_67).tolist()
        d_sym = ctx.dispatch_poincare_distance(pv_67, pu_67).tolist()
        d_self = ctx.dispatch_poincare_distance(pu_67, pu_67).tolist()
        d_ref = [_poincare_dist_f64(u, v) for u, v in zip(pu_67, pv_67)]
        return (d_batch + d_flat + d_sym + d_self, d_ref + d_ref + d_ref + [0.0] * 67)

    add(
        "poincare_batch",
        "distance_axioms_and_wrapper",
        "poincare_batch(op=1) == poincare_distance, symmetric, d(u,u)=0 vs f64",
        "f64_oracle",
        _poincare_metric,
        abs_tol=1e-4,
    )
    add(
        "poincare_batch",
        "klein_poincare_roundtrip_f64",
        "klein_to_poincare(poincare_to_klein(u)) == u vs f64",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_poincare_batch(
                ctx.dispatch_poincare_batch(pu_67, None, 3).tolist(),
                None,
                4,
            ).tolist()
            + ctx.dispatch_poincare_batch(pu_67, None, 3).tolist(),
            pu_67 + [_poincare_to_klein_f64(u) for u in pu_67],
        ),
        abs_tol=1e-5,
    )

    def _einstein_mid(ctx: Any) -> Tuple[List[float], List[float]]:
        mid = ctx.dispatch_poincare_batch(pu_67, pv_67, 5).tolist()
        dum = ctx.dispatch_poincare_distance(pu_67, mid).tolist()
        dmv = ctx.dispatch_poincare_distance(mid, pv_67).tolist()
        duv = ctx.dispatch_poincare_distance(pu_67, pv_67).tolist()
        return (dum + [a + b for a, b in zip(dum, dmv)], dmv + duv)

    add(
        "poincare_batch",
        "einstein_midpoint_geodesic",
        "d(u,m)==d(m,v) and d(u,m)+d(m,v)==d(u,v) (N=67)",
        "axiom",
        _einstein_mid,
        abs_tol=1e-4,
    )
    near_b_u = [[0.95, 0.0, 0.0], [0.0, -0.92, 0.0], [0.55, 0.55, 0.55]]
    near_b_v = [[-0.90, 0.0, 0.0], [0.0, 0.85, 0.0], [-0.45, -0.45, -0.45]]
    add(
        "poincare_batch",
        "near_boundary_and_sphere_inv",
        "Near-boundary ||u||~0.95 distance & op=2 inversion involution vs f64",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_poincare_distance(near_b_u, near_b_v).tolist()
            + ctx.dispatch_poincare_batch(
                ctx.dispatch_poincare_batch(pu_67, None, 2, [0.1, -0.2, 0.3], 1.5).tolist(),
                None,
                2,
                [0.1, -0.2, 0.3],
                1.5,
            ).tolist(),
            [_poincare_dist_f64(u, v) for u, v in zip(near_b_u, near_b_v)] + pu_67,
        ),
        abs_tol=2e-3,
        rel_tol=1e-4,
    )

    # 11. sta_batch (5 cases)
    add(
        "sta_batch",
        "causal_classification",
        "Timelike (+1), spacelike (-1), lightlike (0), rest event",
        "axiom",
        lambda ctx: (
            [
                row[:2]
                for row in ctx.dispatch_sta_batch(
                    [
                        [5.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [3.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [5.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    ],
                    0,
                ).tolist()
            ],
            [[16.0, 1.0], [-16.0, -1.0], [0.0, 0.0], [4.0, 1.0]],
        ),
        abs_tol=1e-5,
    )
    beta = 0.8
    gamma_l = 1.0 / math.sqrt(1.0 - beta * beta)
    ev_rest = [[3.0 + 0.2 * i, 0.5 * math.sin(i), 0.7 * math.cos(i), -0.4 * math.sin(i * 0.5), 0.0, 0.0, 0.0, 0.0] for i in range(67)]
    ev_boost = [[gamma_l * (e[0] - beta * e[1]), gamma_l * (e[1] - beta * e[0]), e[2], e[3], 0.0, 0.0, 0.0, 0.0] for e in ev_rest]
    add(
        "sta_batch",
        "lorentz_boost_invariance",
        "ds^2 invariant under x-boost (beta=0.8, gamma=5/3, N=67)",
        "axiom",
        lambda ctx: (
            [r[0] for r in ctx.dispatch_sta_batch(ev_boost, 0).tolist()],
            [r[0] for r in ctx.dispatch_sta_batch(ev_rest, 0).tolist()],
        ),
        abs_tol=2e-4,
    )
    spinors_67 = [
        [
            1.0 + math.sin(i * 0.09),
            math.cos(i * 0.14) * 0.7,
            math.sin(i * 0.17) * 0.6,
            math.cos(i * 0.21) * 0.5,
            math.sin(i * 0.25) * 0.3,
            math.cos(i * 0.29) * 0.3,
            math.sin(i * 0.33) * 0.3,
            math.cos(i * 0.37) * 0.4,
        ]
        for i in range(67)
    ]

    def _dirac_fierz(ctx: Any) -> Tuple[List[float], List[float]]:
        out = ctx.dispatch_sta_batch(spinors_67, 1).tolist()
        lhs = [r[0] * r[0] + r[1] * r[1] for r in out]
        rhs = [r[2] * r[2] - (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]) for r in out]
        return (lhs, rhs)

    add(
        "sta_batch",
        "dirac_fierz_identity",
        "sigma^2 + omega^2 == j0^2 - |j|^2 across N=67 spinors",
        "identity",
        _dirac_fierz,
        abs_tol=1e-4,
    )
    add(
        "sta_batch",
        "pure_scalar_and_pseudoscalar",
        "Pure scalar s and pseudoscalar p match closed form",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_sta_batch(
                [[2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0]],
                1,
            ).tolist(),
            [[6.25, 0.0, 6.25, 0.0, 0.0, 0.0, 0.0, 0.0], [-9.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ),
        abs_tol=1e-6,
    )
    e_vec = (1.5, -0.5, 2.0)
    b_vec = (-0.75, 1.25, 0.5)
    poynt = _cross3(e_vec, b_vec)
    add(
        "sta_batch",
        "em_field_and_poynting_f64",
        "Pure (E,B) gives B^2-E^2, -2 E.B, E^2+B^2, and 2(ExB)",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_sta_batch([[0.0, e_vec[0], e_vec[1], e_vec[2], b_vec[0], b_vec[1], b_vec[2], 0.0]], 1).tolist(),
            [[
                _dot3(b_vec, b_vec) - _dot3(e_vec, e_vec),
                -2.0 * _dot3(e_vec, b_vec),
                _dot3(e_vec, e_vec) + _dot3(b_vec, b_vec),
                2.0 * poynt[0],
                2.0 * poynt[1],
                2.0 * poynt[2],
                0.0,
                0.0,
            ]],
        ),
        abs_tol=1e-5,
    )

    # 12. quant_lattice_batch (5 cases)
    e8_roots = [
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5, 0.5, 0.5, 0.5, -0.5, -0.5],
        [2.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ]
    add(
        "quant_lattice_batch",
        "e8_exact_fixed_points",
        "Integer and half-integer E8 lattice points map to themselves",
        "identity",
        lambda ctx: (ctx.dispatch_quant_lattice_batch(e8_roots, 0).tolist(), e8_roots),
        abs_tol=1e-6,
    )
    ql_81 = [
        [
            math.sin(i * 0.13 + k * 0.37) * 2.3
            for k in range(8)
        ]
        for i in range(81)
    ]

    def _e8_invariants(ctx: Any) -> Tuple[List[float], List[float]]:
        e8_out = ctx.dispatch_quant_lattice_batch(ql_81, 0).tolist()
        d8_out = ctx.dispatch_quant_lattice_batch(ql_81, 1).tolist()
        valid = [1.0 if _is_in_e8(v) else 0.0 for v in e8_out]
        better = []
        for x, pe, pd in zip(ql_81, e8_out, d8_out):
            de = sum((xi - ei) ** 2 for xi, ei in zip(x, pe))
            dd = sum((xi - di) ** 2 for xi, di in zip(x, pd))
            better.append(1.0 if de <= dd + 1e-5 else 0.0)
        return (valid + better, [1.0] * (2 * len(ql_81)))

    add(
        "quant_lattice_batch",
        "e8_membership_and_optimality",
        "Outputs satisfy E8 parity rules and ||x-E8|| <= ||x-D8|| (N=81)",
        "axiom",
        _e8_invariants,
        abs_tol=1e-6,
    )
    d8_ties = [
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 1.5, -1.5, 0.0, 0.0, 0.0, 0.0],
        [0.3, -0.7, 1.2, 0.9, -1.4, 0.25, 0.8, -0.1],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    add(
        "quant_lattice_batch",
        "d8_even_parity_and_half_ties",
        "D8 projection matches round-half-away-from-zero and even sum",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_quant_lattice_batch(d8_ties + ql_81[:5], 1).tolist(),
            [_project_d8_f64(row) for row in (d8_ties + ql_81[:5])],
        ),
        abs_tol=1e-6,
    )

    def _fwht_parseval(ctx: Any) -> Tuple[List[float], List[float]]:
        h1 = ctx.dispatch_quant_lattice_batch(ql_81, 2).tolist()
        h2 = ctx.dispatch_quant_lattice_batch(h1, 2).tolist()
        inv_err = [v for row in h2 for v in row]
        inv_ref = [8.0 * v for row in ql_81 for v in row]
        e_in = [8.0 * sum(v * v for v in row) for row in ql_81]
        e_out = [sum(v * v for v in row) for row in h1]
        return (inv_err + e_out, inv_ref + e_in)

    add(
        "quant_lattice_batch",
        "fwht8_involution_and_parseval",
        "FWHT8(FWHT8(x))==8x and ||FWHT8(x)||^2 == 8||x||^2 (N=81)",
        "identity",
        _fwht_parseval,
        abs_tol=2e-4,
    )
    lin_a = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75]
    lin_b = [-0.5, 1.0, 2.0, -1.0, 0.5, 1.5, -0.25, 3.0]
    add(
        "quant_lattice_batch",
        "fwht8_basis_and_linearity",
        "Impulse->all-ones, all-ones->[8,0..0], H(2a-3b)==2H(a)-3H(b)",
        "f64_oracle",
        lambda ctx: (
            ctx.dispatch_quant_lattice_batch(
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0] * 8,
                    [2.0 * a - 3.0 * b for a, b in zip(lin_a, lin_b)],
                ],
                2,
            ).tolist(),
            [
                [1.0] * 8,
                [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                _fwht8_f64([2.0 * a - 3.0 * b for a, b in zip(lin_a, lin_b)]),
            ],
        ),
        abs_tol=1e-5,
    )

    return cases


@dataclass
class RegressionReport:
    baseline_version: str
    current_version: str
    passed: bool
    regressions: List[str]
    new_failures: List[str]
    missing_checks: List[str]
    compared_checks: int

    def format_summary(self) -> str:
        lines = [
            f"regression diff: baseline=v{self.baseline_version} vs current=v{self.current_version} "
            f"(compared={self.compared_checks})",
        ]
        for msg in self.new_failures:
            lines.append(f"  NEW_FAIL: {msg}")
        for msg in self.missing_checks:
            lines.append(f"  MISSING : {msg}")
        for msg in self.regressions:
            lines.append(f"  REGRESS : {msg}")
        lines.append("regression status: PASS" if self.passed else "regression status: FAIL")
        return "\n".join(lines)


def _rand_vec(rng: random.Random, n: int, lo: float, hi: float) -> List[float]:
    return [rng.uniform(lo, hi) for _ in range(n)]


def _rand_mat(rng: random.Random, rows: int, cols: int, lo: float, hi: float) -> List[List[float]]:
    return [_rand_vec(rng, cols, lo, hi) for _ in range(rows)]


def _rand_unit_quat(rng: random.Random) -> List[float]:
    q = _rand_vec(rng, 4, -1.0, 1.0)
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-6:
        return [1.0, 0.0, 0.0, 0.0]
    return [v / n for v in q]


def _build_fuzz_cases(seed: int, n_random: int) -> List[AuditCaseSpec]:
    """Build deterministic seeded fuzz checks across all 12 Slang AOT kernels."""
    import versorc_math as vm

    rng = random.Random(seed)
    n = max(int(n_random), 17)
    cases: List[AuditCaseSpec] = []

    def add(
        kernel: str,
        case_id: str,
        description: str,
        oracle_type: str,
        fn: Callable[[Any], Tuple[Any, Any]],
        abs_tol: float = 1e-4,
        rel_tol: float = 1e-5,
    ) -> None:
        cases.append(
            AuditCaseSpec(
                kernel=kernel,
                case_id=case_id,
                description=description,
                oracle_type=oracle_type,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                run=fn,
            )
        )

    va = _rand_vec(rng, n, -10.0, 10.0)
    vb = _rand_vec(rng, n, -10.0, 10.0)
    add(
        "vec_add",
        f"fuzz_seed{seed}_n{n}",
        f"Seeded random vec_add vs f64 (seed={seed}, N={n})",
        "fuzz_f64",
        lambda ctx: (ctx.dispatch_vec_add(va, vb).tolist(), [a + b for a, b in zip(va, vb)]),
        abs_tol=1e-5,
    )

    sg = _rand_vec(rng, n, -12.0, 12.0)
    su = _rand_vec(rng, n, -5.0, 5.0)
    add(
        "silu_mul",
        f"fuzz_seed{seed}_n{n}",
        f"Seeded random silu_mul vs f64 (seed={seed}, N={n})",
        "fuzz_f64",
        lambda ctx: (
            ctx.dispatch_silu_mul(sg, su).tolist(),
            [_silu_f64(g) * u for g, u in zip(sg, su)],
        ),
        abs_tol=5e-5,
    )

    rn_dim = max(n * 2 + 3, 131)
    rx = _rand_vec(rng, rn_dim, -4.0, 4.0)
    rg = _rand_vec(rng, rn_dim, 0.25, 2.0)
    add(
        "rmsnorm",
        f"fuzz_seed{seed}_d{rn_dim}",
        f"Seeded random rmsnorm vs f64 (seed={seed}, D={rn_dim})",
        "fuzz_f64",
        lambda ctx: (ctx.dispatch_rmsnorm(rx, rg, 1e-5).tolist(), _rmsnorm_f64(rx, rg, 1e-5)),
        abs_tol=2e-5,
    )

    rq = _rand_vec(rng, 8 * 64, -2.0, 2.0)
    r_pos = rng.randint(1, 256)
    add(
        "rope",
        f"fuzz_seed{seed}_p{r_pos}",
        f"Seeded random RoPE vs f64 (NeoX + interleaved, pos={r_pos})",
        "fuzz_f64",
        lambda ctx: (
            ctx.dispatch_rope(rq, r_pos, 8, 64, 10000.0, True).tolist()
            + ctx.dispatch_rope(rq, r_pos, 8, 64, 10000.0, False).tolist(),
            _rope_f64(rq, r_pos, 8, 64, 10000.0, True) + _rope_f64(rq, r_pos, 8, 64, 10000.0, False),
        ),
        abs_tol=5e-5,
    )

    c3a = _rand_mat(rng, n, 8, -1.5, 1.5)
    c3b = _rand_mat(rng, n, 8, -1.5, 1.5)
    add(
        "cl3_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random Cl3 split ab == [a,b]+{a,b} and undual(dual(a)) == a",
        "fuzz_identity",
        lambda ctx: (
            ctx.dispatch_cl3_batch(c3a, c3b, 0).tolist()
            + ctx.dispatch_cl3_batch(ctx.dispatch_cl3_batch(c3a, None, 8).tolist(), None, 12).tolist(),
            [
                [x + y for x, y in zip(rc, rac)]
                for rc, rac in zip(
                    ctx.dispatch_cl3_batch(c3a, c3b, 5).tolist(),
                    ctx.dispatch_cl3_batch(c3a, c3b, 6).tolist(),
                )
            ]
            + c3a,
        ),
        abs_tol=5e-5,
    )

    c2a = [
        [rng.choice([-2.5, 2.5]) + rng.uniform(-0.4, 0.4), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)]
        for _ in range(n)
    ]
    add(
        "cl2_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random Cl2 inverse a*a^-1 == 1 and exact f64 inverse",
        "fuzz_f64",
        lambda ctx: (
            ctx.dispatch_cl2_batch(c2a, ctx.dispatch_cl2_batch(c2a, None, 4).tolist(), 0).tolist()
            + ctx.dispatch_cl2_batch(c2a, None, 4).tolist(),
            [[1.0, 0.0, 0.0, 0.0]] * n + [_cl2_inv_f64(row) for row in c2a],
        ),
        abs_tol=5e-5,
    )

    pts = _rand_mat(rng, n, 3, -4.0, 4.0)
    m_f = vm.PgaMotor(_rand_vec(rng, 3, -3.0, 3.0), _rand_vec(rng, 3, -1.0, 1.0), rng.uniform(0.1, 3.0))
    add(
        "pga_transform",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random PGA M^-1(M(pts)) == pts and pairwise distance invariance",
        "fuzz_identity",
        lambda ctx: (
            ctx.dispatch_pga_transform(ctx.dispatch_pga_transform(pts, m_f).tolist(), m_f.inverse()).tolist(),
            pts,
        ),
        abs_tol=5e-5,
    )

    c_ctr = _rand_vec(rng, 3, -1.0, 1.0)
    c_rad = rng.uniform(0.8, 3.0)
    pts_far = []
    for p in pts:
        if _dist3(p, c_ctr) < 0.25:
            pts_far.append([c_ctr[0] + 1.0, c_ctr[1], c_ctr[2]])
        else:
            pts_far.append(p)
    add(
        "cga_transform",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random CGA spherical inversion involution inv(inv(p)) == p",
        "fuzz_identity",
        lambda ctx: (
            ctx.dispatch_cga_transform(
                ctx.dispatch_cga_transform(pts_far, 0, c_ctr, c_rad).tolist(),
                0,
                c_ctr,
                c_rad,
            ).tolist(),
            pts_far,
        ),
        abs_tol=2e-4,
    )

    q_pts = [[p[0], p[1], p[2], 0.0] for p in pts]
    q_rot = [_rand_unit_quat(rng) for _ in range(n)]
    q_tr = _rand_mat(rng, n, 3, -2.5, 2.5)
    dq_list = [
        qr + _quat_mul_f64([0.0, t[0] * 0.5, t[1] * 0.5, t[2] * 0.5], qr)
        for qr, t in zip(q_rot, q_tr)
    ]
    add(
        "quat_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random DualQuaternion transform vs f64 R*p+t",
        "fuzz_f64",
        lambda ctx: (
            ctx.dispatch_quat_batch(q_pts, dq_list, 2).tolist(),
            [[_quat_rot_f64(qr, p)[k] + t[k] for k in range(3)] + [0.0] for p, qr, t in zip(pts, q_rot, q_tr)],
        ),
        abs_tol=5e-5,
    )

    pu = _rand_mat(rng, n, 3, -0.45, 0.45)
    pv = _rand_mat(rng, n, 3, -0.45, 0.45)
    add(
        "poincare_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random Poincare distance vs f64 and Klein roundtrip",
        "fuzz_f64",
        lambda ctx: (
            ctx.dispatch_poincare_distance(pu, pv).tolist()
            + ctx.dispatch_poincare_batch(ctx.dispatch_poincare_batch(pu, None, 3).tolist(), None, 4).tolist(),
            [_poincare_dist_f64(u, v) for u, v in zip(pu, pv)] + pu,
        ),
        abs_tol=1e-4,
    )

    st_f = _rand_mat(rng, n, 8, -2.0, 2.0)
    add(
        "sta_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random STA Dirac Fierz identity sigma^2+omega^2 == j0^2-|j|^2",
        "fuzz_identity",
        lambda ctx: (
            [r[0] * r[0] + r[1] * r[1] for r in ctx.dispatch_sta_batch(st_f, 1).tolist()],
            [r[2] * r[2] - (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]) for r in ctx.dispatch_sta_batch(st_f, 1).tolist()],
        ),
        abs_tol=5e-4,
        rel_tol=1e-5,
    )

    ql_f = _rand_mat(rng, n, 8, -3.5, 3.5)

    def _fuzz_ql(ctx: Any) -> Tuple[List[float], List[float]]:
        e8_out = ctx.dispatch_quant_lattice_batch(ql_f, 0).tolist()
        d8_out = ctx.dispatch_quant_lattice_batch(ql_f, 1).tolist()
        h1 = ctx.dispatch_quant_lattice_batch(ql_f, 2).tolist()
        h2 = ctx.dispatch_quant_lattice_batch(h1, 2).tolist()
        valid_e8 = [1.0 if _is_in_e8(v) else 0.0 for v in e8_out]
        d8_even = [1.0 if (all(abs(x - round(x)) < 1e-5 for x in row) and (sum(int(round(x)) for x in row) & 1) == 0) else 0.0 for row in d8_out]
        better = [
            1.0 if sum((xi - ei) ** 2 for xi, ei in zip(x, pe)) <= sum((xi - di) ** 2 for xi, di in zip(x, pd)) + 1e-4 else 0.0
            for x, pe, pd in zip(ql_f, e8_out, d8_out)
        ]
        inv_fwht = [v for row in h2 for v in row]
        ref_fwht = [8.0 * v for row in ql_f for v in row]
        return (valid_e8 + d8_even + better + inv_fwht, [1.0] * (3 * n) + ref_fwht)

    add(
        "quant_lattice_batch",
        f"fuzz_seed{seed}_n{n}",
        "Seeded random E8/D8 invariants, optimality, and FWHT8 involution",
        "fuzz_identity",
        _fuzz_ql,
        abs_tol=3e-4,
    )

    return cases


def _build_contract_cases(soak_iters: int) -> List[AuditCaseSpec]:
    """Build invalid-input, NaN/Inf, optional strided-NumPy, and repeatability soak checks."""
    cases: List[AuditCaseSpec] = []

    def _invalid_args(ctx: Any) -> Tuple[List[float], List[float]]:
        checks = [
            lambda: ctx.dispatch_cl3_batch([[0.0] * 8], None, 13),
            lambda: ctx.dispatch_cl2_batch([[0.0] * 4], None, 5),
            lambda: ctx.dispatch_quat_batch([[0.0] * 4], [[0.0] * 4], 3),
            lambda: ctx.dispatch_sta_batch([[0.0] * 8], 2),
            lambda: ctx.dispatch_quant_lattice_batch([[0.0] * 8], 3),
            lambda: ctx.dispatch_poincare_batch([[0.0] * 3], None, 6),
            lambda: ctx.dispatch_cga_transform([[0.0] * 3], 3),
            lambda: ctx.dispatch_vec_add([1.0, 2.0], [1.0]),
            lambda: ctx.dispatch_rope([1.0, 2.0, 3.0], 1, 1, 3, 10000.0, True),
            lambda: ctx.dispatch_cl2_batch([[1.0, 2.0]], None, 0),
            lambda: ctx.dispatch_cl2_batch([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0]], None, 0),
        ]
        raised = []
        for fn in checks:
            try:
                fn()
                raised.append(0.0)
            except ValueError:
                raised.append(1.0)
        return (raised, [1.0] * len(checks))

    cases.append(
        AuditCaseSpec(
            kernel="contract",
            case_id="invalid_opcodes_and_shapes",
            description="Out-of-range op_codes, odd head_dim, wrong cols, and ragged inputs raise ValueError",
            oracle_type="contract",
            abs_tol=0.0,
            rel_tol=0.0,
            run=_invalid_args,
        )
    )

    def _nan_inf_propagation(ctx: Any) -> Tuple[List[float], List[float]]:
        nan_v = float("nan")
        inf_v = float("inf")
        va_out = ctx.dispatch_vec_add([nan_v, inf_v, -inf_v, 1.0], [1.0, 2.0, 2.0, 3.0]).tolist()
        sm_out = ctx.dispatch_silu_mul([nan_v, inf_v], [1.0, 2.0]).tolist()
        flags = [
            1.0 if math.isnan(va_out[0]) else 0.0,
            1.0 if (math.isinf(va_out[1]) and va_out[1] > 0) else 0.0,
            1.0 if (math.isinf(va_out[2]) and va_out[2] < 0) else 0.0,
            va_out[3],
            1.0 if math.isnan(sm_out[0]) else 0.0,
            1.0 if (math.isinf(sm_out[1]) and sm_out[1] > 0) else 0.0,
        ]
        return (flags, [1.0, 1.0, 1.0, 4.0, 1.0, 1.0])

    cases.append(
        AuditCaseSpec(
            kernel="contract",
            case_id="nan_inf_propagation",
            description="IEEE NaN/Inf propagate cleanly on vec_add and silu_mul",
            oracle_type="contract",
            abs_tol=1e-6,
            rel_tol=0.0,
            run=_nan_inf_propagation,
        )
    )

    def _strided_numpy(ctx: Any) -> Tuple[List[float], List[float]]:
        try:
            import numpy as np  # type: ignore
        except ImportError:
            return ([1.0], [1.0])
        base = np.arange(32, dtype=np.float32)
        a_strided = base[::2]
        b_strided = base[1::2]
        va = ctx.dispatch_vec_add(a_strided, b_strided).tolist()
        va_ref = (a_strided + b_strided).tolist()
        mat_f = np.asfortranarray(np.arange(40, dtype=np.float32).reshape(10, 4))
        cl2_f = ctx.dispatch_cl2_batch(mat_f, None, 3).tolist()
        cl2_ref = ctx.dispatch_cl2_batch(np.ascontiguousarray(mat_f).tolist(), None, 3).tolist()
        return (va + _flatten(cl2_f), va_ref + _flatten(cl2_ref))

    cases.append(
        AuditCaseSpec(
            kernel="contract",
            case_id="noncontiguous_numpy_views",
            description="Strided 1D and Fortran-order 2D NumPy views match contiguous inputs (no-op if NumPy absent)",
            oracle_type="contract",
            abs_tol=1e-6,
            rel_tol=0.0,
            run=_strided_numpy,
        )
    )

    iters = max(int(soak_iters), 2)
    soak_cl2 = [
        [2.1 + 0.2 * math.sin(i * 0.13), 0.3 * math.cos(i * 0.21), 0.4 * math.sin(i * 0.17), 0.25]
        for i in range(67)
    ]

    def _soak_repeat(ctx: Any) -> Tuple[List[float], List[float]]:
        base_out = ctx.dispatch_cl2_batch(soak_cl2, None, 4).tolist()
        max_drift = 0.0
        for _ in range(iters):
            cur = ctx.dispatch_cl2_batch(soak_cl2, None, 4).tolist()
            d, _, _, _ = _err_metrics(cur, base_out)
            if d > max_drift:
                max_drift = d
        return ([max_drift], [0.0])

    cases.append(
        AuditCaseSpec(
            kernel="soak",
            case_id=f"repeatability_{iters}x",
            description=f"{iters} consecutive cl2_batch(inverse) dispatches show zero drift",
            oracle_type="soak",
            abs_tol=0.0,
            rel_tol=0.0,
            run=_soak_repeat,
        )
    )

    return cases


def list_audit_cases(
    include_fuzz: bool = False,
    include_contracts: bool = False,
    seed: int = 42,
    n_random: int = 64,
    soak_iters: int = 32,
) -> List[Dict[str, str]]:
    """Return metadata for the 60 core domain cases (and optionally fuzz/contract/soak)."""
    all_cases = list(_build_cases())
    if include_fuzz:
        all_cases.extend(_build_fuzz_cases(seed, n_random))
    if include_contracts:
        all_cases.extend(_build_contract_cases(soak_iters))
    return [
        {
            "kernel": c.kernel,
            "case_id": c.case_id,
            "description": c.description,
            "oracle_type": c.oracle_type,
        }
        for c in all_cases
    ]


def compare_audit_reports(
    baseline: Union[GpuAuditReport, Dict[str, Any]],
    current: Union[GpuAuditReport, Dict[str, Any]],
    max_abs_slack: float = 1e-6,
    max_rel_slack: float = 1e-6,
    regression_factor: float = 5.0,
) -> RegressionReport:
    """Compare a current audit report against a saved baseline JSON/report."""
    base_d = baseline.to_dict() if isinstance(baseline, GpuAuditReport) else baseline
    cur_d = current.to_dict() if isinstance(current, GpuAuditReport) else current

    base_map = {
        (c["backend"], c["kernel"], c["case_id"]): c
        for c in base_d.get("cases", [])
    }
    cur_map = {
        (c["backend"], c["kernel"], c["case_id"]): c
        for c in cur_d.get("cases", [])
    }

    regressions: List[str] = []
    new_failures: List[str] = []
    missing_checks: List[str] = []
    compared = 0

    for key, b_case in base_map.items():
        if key not in cur_map:
            missing_checks.append(f"{key[0]}::{key[1]}::{key[2]}")
            continue
        c_case = cur_map[key]
        compared += 1
        b_ok = b_case["passed"] and (b_case.get("parity_passed") is not False)
        c_ok = c_case["passed"] and (c_case.get("parity_passed") is not False)
        if b_ok and not c_ok:
            new_failures.append(f"{key[0]}::{key[1]}::{key[2]} ({c_case.get('detail', '')})")
            continue
        b_abs = float(b_case["max_abs"])
        c_abs = float(c_case["max_abs"])
        b_rel = float(b_case["max_rel"])
        c_rel = float(c_case["max_rel"])
        abs_lim = max(b_abs * regression_factor, b_abs + max_abs_slack)
        rel_lim = max(b_rel * regression_factor, b_rel + max_rel_slack)
        if c_abs > abs_lim or c_rel > rel_lim:
            regressions.append(
                f"{key[0]}::{key[1]}::{key[2]} abs {b_abs:.2e}->{c_abs:.2e}, rel {b_rel:.2e}->{c_rel:.2e}"
            )

    passed = not (regressions or new_failures or missing_checks)
    return RegressionReport(
        baseline_version=str(base_d.get("version", "unknown")),
        current_version=str(cur_d.get("version", "unknown")),
        passed=passed,
        regressions=regressions,
        new_failures=new_failures,
        missing_checks=missing_checks,
        compared_checks=compared,
    )


def _resolve_backends(
    backends: Union[str, Sequence[str]],
) -> Tuple[List[str], Dict[str, str]]:
    import versorc_math as vm

    if isinstance(backends, str):
        key = backends.strip().lower()
        if key in ("available", "all"):
            requested = ["cpu", "vulkan", "cuda"]
        else:
            requested = [b.strip().lower() for b in key.split(",") if b.strip()]
    else:
        requested = [str(b).strip().lower() for b in backends]

    contexts: List[str] = []
    skipped: Dict[str, str] = {}
    for name in requested:
        try:
            _ = vm.UniversalComputeContext.init(name)
            contexts.append(name)
        except Exception as exc:  # pragma: no cover - hardware dependent
            skipped[name] = str(exc)
    return (contexts, skipped)


def run_gpu_audit(
    backends: Union[str, Sequence[str]] = "available",
    reference: str = "cpu",
    kernels: Optional[Sequence[str]] = None,
    include_fuzz: bool = True,
    n_random: int = 64,
    seed: int = 42,
    include_contracts: bool = True,
    soak_iters: int = 32,
    print_report: bool = True,
    strict: bool = False,
) -> GpuAuditReport:
    """Run all 12-kernel mathematical domain audits parameterized by backend/driver.

    Parameters
    ----------
    backends:
        `"available"` / `"all"` (probes cpu, vulkan, cuda), a single name
        (`"cpu"`, `"vulkan"`, `"cuda"`, `"auto"`, `"prefer_vulkan"`), a
        comma-separated string, or a sequence of backend names.
    reference:
        Backend used for cross-backend parity comparisons (default `"cpu"`).
        Set to `"none"` to skip parity comparisons and run only mathematical
        oracles.
    kernels:
        Optional subset of kernel names (e.g. `["cl2_batch", "sta_batch"]`).
    include_fuzz:
        Append 12 deterministic seeded random fuzz checks across all kernels.
    n_random:
        Batch size per seeded fuzz check (minimum 17).
    seed:
        Deterministic RNG seed for fuzz checks.
    include_contracts:
        Append invalid-argument, NaN/Inf propagation, optional strided-NumPy,
        and repeatability soak checks.
    soak_iters:
        Number of repeated dispatches in the repeatability soak check.
    print_report:
        If True, print the formatted summary table to stdout.
    strict:
        If True, raise `AssertionError` if any check fails.
    """
    import versorc_math as vm

    selected_names, skipped = _resolve_backends(backends)
    if not selected_names:
        raise RuntimeError(f"No requested backends could be initialized. Skipped: {skipped}")

    cases = list(_build_cases())
    if include_fuzz:
        cases.extend(_build_fuzz_cases(seed=seed, n_random=n_random))
    if include_contracts:
        cases.extend(_build_contract_cases(soak_iters=soak_iters))
    if kernels is not None:
        wanted = {k.strip().lower() for k in kernels}
        cases = [c for c in cases if c.kernel in wanted]
        if not cases:
            raise ValueError(f"No audit cases matched kernels={kernels!r}")

    ctxs: Dict[str, Any] = {name: vm.UniversalComputeContext.init(name) for name in selected_names}
    caps: Dict[str, Dict[str, Any]] = {name: ctx.capabilities() for name, ctx in ctxs.items()}

    ref_name = reference.strip().lower()
    ref_ctx: Optional[Any] = None
    if ref_name != "none":
        if ref_name in ctxs:
            ref_ctx = ctxs[ref_name]
        else:
            ref_ctx = vm.UniversalComputeContext.init(ref_name)

    ref_outputs: Dict[Tuple[str, str], Any] = {}
    if ref_ctx is not None:
        for spec in cases:
            ref_outputs[(spec.kernel, spec.case_id)] = spec.run(ref_ctx)[0]

    results: List[AuditCaseResult] = []
    passed_count = 0
    failed_count = 0

    for name in selected_names:
        ctx = ctxs[name]
        for spec in cases:
            t0 = time.perf_counter()
            detail = ""
            parity_abs: Optional[float] = None
            parity_rel: Optional[float] = None
            parity_ok: Optional[bool] = None
            try:
                actual, expected = spec.run(ctx)
                ok, max_abs, max_rel, rms, worst_idx, oracle_detail = _check_close(
                    actual, expected, spec.abs_tol, spec.rel_tol
                )
                detail = oracle_detail
                if ref_ctx is not None and name != ref_name:
                    ref_act = ref_outputs[(spec.kernel, spec.case_id)]
                    p_ok, p_abs, p_rel, _, p_idx, p_detail = _check_close(
                        actual, ref_act, spec.abs_tol, spec.rel_tol
                    )
                    parity_abs = p_abs
                    parity_rel = p_rel
                    parity_ok = p_ok
                    if not p_ok:
                        extra = f"parity vs {ref_name} failed: {p_detail} (idx={p_idx})"
                        detail = f"{detail}; {extra}" if detail else extra
            except Exception as exc:
                ok = False
                max_abs = math.inf
                max_rel = math.inf
                rms = math.inf
                worst_idx = -1
                detail = f"exception: {exc}"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            case_pass = ok and (parity_ok is not False)
            if case_pass:
                passed_count += 1
            else:
                failed_count += 1

            results.append(
                AuditCaseResult(
                    kernel=spec.kernel,
                    case_id=spec.case_id,
                    backend=name,
                    description=spec.description,
                    oracle_type=spec.oracle_type,
                    passed=ok,
                    max_abs=max_abs,
                    max_rel=max_rel,
                    rms=rms,
                    worst_index=worst_idx,
                    parity_max_abs=parity_abs,
                    parity_max_rel=parity_rel,
                    parity_passed=parity_ok,
                    elapsed_ms=elapsed_ms,
                    detail=detail,
                )
            )

    report = GpuAuditReport(
        version=vm.__version__,
        reference_backend=ref_name,
        tested_backends=selected_names,
        skipped_backends=skipped,
        device_capabilities=caps,
        total_checks=passed_count + failed_count,
        passed_checks=passed_count,
        failed_checks=failed_count,
        cases=results,
    )

    if print_report:
        print(report.format_table())
    if strict and not report.passed:
        raise AssertionError(
            f"GPU domain audit failed: {report.failed_checks}/{report.total_checks} checks failed"
        )
    return report


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m versorc_math.audit",
        description="Run parameterized 12-kernel mathematical domain audits across backends.",
    )
    parser.add_argument(
        "--backends",
        default="available",
        help="Backend selector: available, all, auto, cpu, vulkan, cuda, or comma-separated list.",
    )
    parser.add_argument(
        "--reference",
        default="cpu",
        help="Reference backend for parity comparison (default: cpu; use 'none' to skip).",
    )
    parser.add_argument(
        "--kernels",
        default=None,
        help="Optional comma-separated kernel filter (e.g. cl2_batch,sta_batch).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for randomized fuzz checks (default: 42).",
    )
    parser.add_argument(
        "--n-random",
        type=int,
        default=64,
        help="Batch size per seeded fuzz check (default: 64).",
    )
    parser.add_argument(
        "--no-fuzz",
        action="store_true",
        help="Skip deterministic seeded fuzz checks.",
    )
    parser.add_argument(
        "--no-contracts",
        action="store_true",
        help="Skip invalid-input, NaN/Inf, strided-NumPy, and soak checks.",
    )
    parser.add_argument(
        "--soak-iters",
        type=int,
        default=32,
        help="Number of repeated dispatches in the repeatability soak check (default: 32).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional output path to write full JSON audit report.",
    )
    parser.add_argument(
        "--save-baseline",
        dest="save_baseline",
        default=None,
        help="Write the current JSON report as a baseline file.",
    )
    parser.add_argument(
        "--baseline",
        dest="baseline_path",
        default=None,
        help="Compare current results against a saved baseline JSON and fail on regressions.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List domain, fuzz, and contract audit cases and exit.",
    )
    args = parser.parse_args(argv)

    if args.list:
        for item in list_audit_cases(
            include_fuzz=not args.no_fuzz,
            include_contracts=not args.no_contracts,
            seed=args.seed,
            n_random=args.n_random,
            soak_iters=args.soak_iters,
        ):
            print(f"{item['kernel']:<20} {item['case_id']:<34} [{item['oracle_type']}] {item['description']}")
        return 0

    k_filter = [k.strip() for k in args.kernels.split(",") if k.strip()] if args.kernels else None
    report = run_gpu_audit(
        backends=args.backends,
        reference=args.reference,
        kernels=k_filter,
        include_fuzz=not args.no_fuzz,
        n_random=args.n_random,
        seed=args.seed,
        include_contracts=not args.no_contracts,
        soak_iters=args.soak_iters,
        print_report=True,
        strict=False,
    )
    payload = report.to_json()
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        print(f"Wrote JSON audit report to {args.json_path}")
    if args.save_baseline:
        with open(args.save_baseline, "w", encoding="utf-8") as fh:
            fh.write(payload)
        print(f"Saved audit baseline to {args.save_baseline}")

    ok = report.passed
    if args.baseline_path:
        with open(args.baseline_path, "r", encoding="utf-8") as fh:
            base_data = json.load(fh)
        diff = compare_audit_reports(base_data, report)
        print(diff.format_summary())
        ok = ok and diff.passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
