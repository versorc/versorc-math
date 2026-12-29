# ============================================================================
# VERSORC-MATH: DISCRETE DIFFERENTIAL GEOMETRY ON 2D MANIFOLD GRIDS
# License: Apache-2.0
# ============================================================================

from ._versorc_math import manifold_grid as _mod

ManifoldGrid2D = _mod.ManifoldGrid2D
pullback_metric_2d = _mod.pullback_metric_2d

__all__ = [
    "ManifoldGrid2D",
    "pullback_metric_2d",
]
