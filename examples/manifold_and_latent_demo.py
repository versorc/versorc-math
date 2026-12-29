# ============================================================================
# VERSORC-MATH: STATISTICAL MANIFOLD, 2D GRID & LATENT GEOMETRY DEMO
# License: Apache-2.0
# ============================================================================

import math
import random
import versorc_math as vm
from versorc_math import latent_geometry as lg
from versorc_math import manifold_grid as mg
from versorc_math import stat_manifold as sm


def main() -> None:
    # 1. Statistical manifold: disjoint Fisher-Rao changepoint detection
    series = [100.0 + math.sin(i * 0.7) * 5.0 for i in range(25)] + [
        140.0 + math.sin(i * 0.9) * 18.0 for i in range(25)
    ]
    scan = sm.FisherTrajectory64.changepoint_disjoint(series, window=8, ddof=0)
    best_split, best_d_fr = max(scan, key=lambda pair: pair[1])
    print(f"Changepoint peak: idx={best_split}, d_FR={best_d_fr:.4f}")

    # Explicit VrcQuire64 issue policy ("report" vs default "raise")
    report = sm.exact_moments_with_base_exp(
        [1e120, 2e120, 3e120], ddof=1, base_exp=700, on_quire_issue="report"
    )
    print(f"Quire report: ok={report['ok']}, warnings={report['warnings']}")

    # 2. Discrete differential geometry on a NaN-masked 2D paraboloid
    vals = [
        [float((r - 3) ** 2 + (c - 3) ** 2) for c in range(7)] for r in range(7)
    ]
    vals[0][0] = float("nan")
    grid = mg.ManifoldGrid2D(vals, dr=1.0, dc=1.0)
    curv = grid.gaussian_and_mean_curvature()
    print(
        f"Paraboloid origin: K={curv['gaussian_k'][3, 3]:.3f}, "
        f"H={curv['mean_h'][3, 3]:.3f}, "
        f"sinks={grid.basin_segmentation()['sinks']}"
    )

    # 3. Latent-space geometry: rotation-invariant CKA & rate-distortion
    rng = random.Random(7)
    x = [[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(16)]
    y = [list(reversed(row)) for row in x]  # permutation = orthogonal map
    print(f"CKA(X, perm(X)) = {lg.linear_cka(x, y):.6f}")
    rd = lg.rate_distortion_profile(x, knn_k=4, apply_walsh=True, walsh_seed=7)
    for row in rd:
        print(
            f"  {row['codec']:<22} {row['bits_per_weight']:4.2f} bpw | "
            f"cos={row['mean_cosine']:.4f} | kNN@4={row['knn_recall']:.3f}"
        )

    assert isinstance(vm.stat_manifold, object)


if __name__ == "__main__":
    main()
