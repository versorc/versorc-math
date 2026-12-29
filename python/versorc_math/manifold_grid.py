# ============================================================================
# VERSORC-MATH: DISCRETE DIFFERENTIAL GEOMETRY & TOPOLOGY ON MANIFOLD GRIDS
# License: Apache-2.0
# ============================================================================

from ._versorc_math import manifold_grid as _mod

ManifoldGrid2D = _mod.ManifoldGrid2D
pullback_metric_2d = _mod.pullback_metric_2d
betti0_curve_1d = _mod.betti0_curve_1d

__all__ = [
    "ManifoldGrid2D",
    "pullback_metric_2d",
    "betti0_curve_1d",
]
