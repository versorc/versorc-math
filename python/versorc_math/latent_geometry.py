# ============================================================================
# VERSORC-MATH: LATENT-SPACE GEOMETRY, RATE-DISTORTION & ATTRACTOR ANALYSIS
# License: Apache-2.0
# ============================================================================

from ._versorc_math import latent_geometry as _mod

EXACT_JACOBI_THRESHOLD = _mod.EXACT_JACOBI_THRESHOLD
DEFAULT_MAX_MAHALOBIS_RATIO = _mod.DEFAULT_MAX_MAHALOBIS_RATIO
TrajectoryConfig = _mod.TrajectoryConfig

jacobi_symmetric_eigenpairs = _mod.jacobi_symmetric_eigenpairs
jacobi_symmetric_eigenvalues = _mod.jacobi_symmetric_eigenvalues
randomized_svd_eigenvalues = _mod.randomized_svd_eigenvalues
effective_rank_from_eigenvalues = _mod.effective_rank_from_eigenvalues
effective_rank_from_activations = _mod.effective_rank_from_activations
effective_rank_from_activations_rsvd = _mod.effective_rank_from_activations_rsvd
fast_spectral_ranks = _mod.fast_spectral_ranks
pairwise_euclidean_distances = _mod.pairwise_euclidean_distances
knn_recall_at_k = _mod.knn_recall_at_k
rate_distortion_profile = _mod.rate_distortion_profile
linear_cka = _mod.linear_cka
linear_cka_unbiased = _mod.linear_cka_unbiased
distance_matrix_correlation = _mod.distance_matrix_correlation
gromov_delta_hyperbolicity = _mod.gromov_delta_hyperbolicity
analyze_layer_trajectory = _mod.analyze_layer_trajectory
analyze_layer_trajectory_with_config = _mod.analyze_layer_trajectory_with_config
bures_wasserstein_distance_sq = _mod.bures_wasserstein_distance_sq
layer_attractor_split = _mod.layer_attractor_split
local_contraction_rate = _mod.local_contraction_rate
basin_cohesion = _mod.basin_cohesion
basin_cohesion_from_activations = _mod.basin_cohesion_from_activations
layer_drift_and_recurrence = _mod.layer_drift_and_recurrence
knn_persistence = _mod.knn_persistence
intrinsic_dim_twonn = _mod.intrinsic_dim_twonn
analyze_layer_attractors = _mod.analyze_layer_attractors
orthogonal_procrustes = _mod.orthogonal_procrustes
orthogonal_procrustes_from_cross_cov = _mod.orthogonal_procrustes_from_cross_cov
affine_ridge_align = _mod.affine_ridge_align
pairwise_isometry_error_exact = _mod.pairwise_isometry_error_exact
pairwise_isometry_error_with_base_exp = _mod.pairwise_isometry_error_with_base_exp

__all__ = [
    "EXACT_JACOBI_THRESHOLD",
    "DEFAULT_MAX_MAHALOBIS_RATIO",
    "TrajectoryConfig",
    "jacobi_symmetric_eigenpairs",
    "jacobi_symmetric_eigenvalues",
    "randomized_svd_eigenvalues",
    "effective_rank_from_eigenvalues",
    "effective_rank_from_activations",
    "effective_rank_from_activations_rsvd",
    "fast_spectral_ranks",
    "pairwise_euclidean_distances",
    "knn_recall_at_k",
    "rate_distortion_profile",
    "linear_cka",
    "linear_cka_unbiased",
    "distance_matrix_correlation",
    "gromov_delta_hyperbolicity",
    "analyze_layer_trajectory",
    "analyze_layer_trajectory_with_config",
    "bures_wasserstein_distance_sq",
    "layer_attractor_split",
    "local_contraction_rate",
    "basin_cohesion",
    "basin_cohesion_from_activations",
    "layer_drift_and_recurrence",
    "knn_persistence",
    "intrinsic_dim_twonn",
    "analyze_layer_attractors",
    "orthogonal_procrustes",
    "orthogonal_procrustes_from_cross_cov",
    "affine_ridge_align",
    "pairwise_isometry_error_exact",
    "pairwise_isometry_error_with_base_exp",
]
