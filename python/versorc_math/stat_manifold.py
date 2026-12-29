# ============================================================================
# VERSORC-MATH: STATISTICAL MANIFOLD ANALYSIS (FISHER-RAO / H^2)
# License: Apache-2.0
# ============================================================================

from ._versorc_math import stat_manifold as _mod

QuirePrecisionError = _mod.QuirePrecisionError
FISHER_RAO_SCALE_1D = _mod.FISHER_RAO_SCALE_1D
FISHER_RAO_SCALE_CAUCHY = _mod.FISHER_RAO_SCALE_CAUCHY
DEFAULT_QUIRE_BASE_EXP = _mod.DEFAULT_QUIRE_BASE_EXP
DEFAULT_TURNING_ANGLE_EPS = _mod.DEFAULT_TURNING_ANGLE_EPS
VRC_META_PRECISION_DROP = _mod.VRC_META_PRECISION_DROP
VRC_META_SATURATED = _mod.VRC_META_SATURATED

GaussianManifoldPoint64 = _mod.GaussianManifoldPoint64
FisherTrajectory64 = _mod.FisherTrajectory64
CauchyManifoldPoint64 = _mod.CauchyManifoldPoint64
ExponentialManifold1D = _mod.ExponentialManifold1D
DiagGaussianManifold64 = _mod.DiagGaussianManifold64

exact_moments_with_base_exps = _mod.exact_moments_with_base_exps
exact_moments_with_base_exp = _mod.exact_moments_with_base_exp
exact_moments_auto_scaled = _mod.exact_moments_auto_scaled
product_manifold_distance = _mod.product_manifold_distance

__all__ = [
    "QuirePrecisionError",
    "FISHER_RAO_SCALE_1D",
    "FISHER_RAO_SCALE_CAUCHY",
    "DEFAULT_QUIRE_BASE_EXP",
    "DEFAULT_TURNING_ANGLE_EPS",
    "VRC_META_PRECISION_DROP",
    "VRC_META_SATURATED",
    "GaussianManifoldPoint64",
    "FisherTrajectory64",
    "CauchyManifoldPoint64",
    "ExponentialManifold1D",
    "DiagGaussianManifold64",
    "exact_moments_with_base_exps",
    "exact_moments_with_base_exp",
    "exact_moments_auto_scaled",
    "product_manifold_distance",
]
