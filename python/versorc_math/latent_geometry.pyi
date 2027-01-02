from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ._versorc_math import VersorBufferF32, VersorBufferF64
from .stat_manifold import FisherTrajectory64

Float322D = Union[Sequence[Sequence[float]], VersorBufferF32, Any]
Float64Seq = Union[Sequence[float], VersorBufferF64, Any]
Float642D = Union[Sequence[Sequence[float]], VersorBufferF64, Any]

EXACT_JACOBI_THRESHOLD: int

class TrajectoryConfig:
    vel_tol: float
    patience: int
    angle_tol: float
    def __init__(
        self, vel_tol: float = 0.25, patience: int = 2, angle_tol: float = 0.35
    ) -> None: ...

def jacobi_symmetric_eigenpairs(
    sym_mat: Float642D, tol: float = 1e-12, max_sweeps: int = 64
) -> Tuple[VersorBufferF64, VersorBufferF64]: ...
def jacobi_symmetric_eigenvalues(
    sym_mat: Float642D, tol: float = 1e-12, max_sweeps: int = 64
) -> VersorBufferF64: ...
def randomized_svd_eigenvalues(
    a: Float642D,
    target_rank: int,
    oversample: int = 16,
    power_iters: int = 2,
    seed: int = 42,
) -> VersorBufferF64: ...
def effective_rank_from_eigenvalues(eigenvalues: Float64Seq) -> Dict[str, Any]: ...
def effective_rank_from_activations(activations: Float322D) -> Dict[str, Any]: ...
def effective_rank_from_activations_rsvd(
    activations: Float322D,
    target_rank: int,
    oversample: int = 16,
    power_iters: int = 2,
    seed: int = 42,
) -> Dict[str, Any]: ...
def fast_spectral_ranks(
    activations: Float322D,
    power_iters: int = 40,
    sketch_probes: int = 16,
    seed: int = 42,
) -> Dict[str, float]: ...
def pairwise_euclidean_distances(points: Float322D) -> VersorBufferF64: ...
def knn_recall_at_k(ref_dists: Float642D, cand_dists: Float642D, k: int) -> float: ...
def rate_distortion_profile(
    activations: Float322D,
    knn_k: int = 10,
    apply_walsh: bool = False,
    walsh_seed: int = 0,
) -> List[Dict[str, Any]]: ...
def linear_cka(x: Float322D, y: Float322D, unbiased: bool = False) -> float: ...
def linear_cka_unbiased(x: Float322D, y: Float322D) -> float: ...
def distance_matrix_correlation(d1: Float642D, d2: Float642D) -> float: ...
def gromov_delta_hyperbolicity(
    dists: Float642D, max_quadruples: int = 10000, seed: int = 42
) -> Dict[str, Any]: ...
def analyze_layer_trajectory(
    traj: FisherTrajectory64,
    vel_tol: float = 0.25,
    patience: int = 2,
    angle_tol: float = 0.35,
) -> Dict[str, Any]: ...
def analyze_layer_trajectory_with_config(
    traj: FisherTrajectory64, config: TrajectoryConfig
) -> Dict[str, Any]: ...
def bures_wasserstein_distance_sq(a: Float642D, b: Float642D) -> float: ...
def layer_attractor_split(activations: Float322D) -> Dict[str, float]: ...
def local_contraction_rate(
    h_curr: Float322D, h_next: Float322D, centered: bool = False
) -> float: ...
def basin_cohesion(dists: Float642D, labels: Sequence[int], k: int = 5) -> Dict[str, float]: ...
def basin_cohesion_from_activations(
    activations: Float322D,
    labels: Sequence[int],
    k: int = 5,
    centered: bool = False,
) -> Dict[str, float]: ...
def layer_drift_and_recurrence(layers: Sequence[Float322D]) -> Dict[str, Any]: ...
def knn_persistence(
    dist_matrices: Sequence[Float642D], k: int = 5
) -> Tuple[VersorBufferF64, VersorBufferF64]: ...
def intrinsic_dim_twonn(dists: Float642D, trim_quantile: float = 0.9) -> Dict[str, Any]: ...
def analyze_layer_attractors(
    layers: Sequence[Float322D],
    labels: Optional[Sequence[int]] = None,
    k: int = 5,
    centered: bool = False,
) -> Dict[str, Any]: ...
def orthogonal_procrustes(
    a: Float642D,
    b: Float642D,
    proper_rotation: bool = False,
    tol: float = 1e-12,
    max_sweeps: int = 64,
) -> Dict[str, Any]: ...
def orthogonal_procrustes_from_cross_cov(
    cross_cov: Float642D,
    proper_rotation: bool = False,
    tol: float = 1e-12,
    max_sweeps: int = 64,
) -> Dict[str, Any]: ...
DEFAULT_MAX_MAHALOBIS_RATIO: float
def affine_ridge_align(
    a: Float642D,
    b: Float642D,
    lam: float = 1e-2,
    eval_a: Optional[Float642D] = None,
    max_mahalanobis_ratio: float = 3.0,
    procrustes_fallback: bool = True,
) -> Dict[str, Any]: ...
def pairwise_isometry_error_exact(
    d_orig: Float64Seq,
    d_desp: Float64Seq,
    on_quire_issue: str = "raise",
) -> Dict[str, Any]: ...
def pairwise_isometry_error_with_base_exp(
    d_orig: Float64Seq,
    d_desp: Float64Seq,
    base_exp: int = -128,
    on_quire_issue: str = "raise",
) -> Dict[str, Any]: ...

__all__: List[str]
