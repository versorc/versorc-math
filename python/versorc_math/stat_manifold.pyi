from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload

from ._versorc_math import PoincarePoint64, QuirePrecisionError, VersorBufferF64

Float64Seq = Union[Sequence[float], VersorBufferF64, Any]
Float642D = Union[Sequence[Sequence[float]], VersorBufferF64, Any]
QuirePolicy = Literal["raise", "report"]

FISHER_RAO_SCALE_1D: float
FISHER_RAO_SCALE_CAUCHY: float
DEFAULT_QUIRE_BASE_EXP: int
DEFAULT_TURNING_ANGLE_EPS: float
VRC_META_PRECISION_DROP: int
VRC_META_SATURATED: int

@overload
def exact_moments_with_base_exps(
    samples: Float64Seq,
    ddof: int = 0,
    sum_base_exp: int = -128,
    var_base_exp: int = -128,
    on_quire_issue: Literal["raise"] = "raise",
) -> Tuple[float, float]: ...
@overload
def exact_moments_with_base_exps(
    samples: Float64Seq,
    ddof: int = 0,
    sum_base_exp: int = -128,
    var_base_exp: int = -128,
    on_quire_issue: Literal["report"] = ...,
) -> Dict[str, Any]: ...
@overload
def exact_moments_with_base_exp(
    samples: Float64Seq,
    ddof: int = 0,
    base_exp: int = -128,
    on_quire_issue: Literal["raise"] = "raise",
) -> Tuple[float, float]: ...
@overload
def exact_moments_with_base_exp(
    samples: Float64Seq,
    ddof: int = 0,
    base_exp: int = -128,
    on_quire_issue: Literal["report"] = ...,
) -> Dict[str, Any]: ...
@overload
def exact_moments_auto_scaled(
    samples: Float64Seq,
    ddof: int = 0,
    on_quire_issue: Literal["raise"] = "raise",
) -> Tuple[float, float]: ...
@overload
def exact_moments_auto_scaled(
    samples: Float64Seq,
    ddof: int = 0,
    on_quire_issue: Literal["report"] = ...,
) -> Dict[str, Any]: ...
def product_manifold_distance(distances: Float64Seq, weights: Float64Seq) -> float: ...

class GaussianManifoldPoint64:
    coords: List[float]
    point: PoincarePoint64
    @staticmethod
    def standard_normal() -> "GaussianManifoldPoint64": ...
    @staticmethod
    def from_moments(
        mu: float, sigma: float, strict_boundary: bool = False
    ) -> "GaussianManifoldPoint64": ...
    @staticmethod
    def from_moments_checked(mu: float, sigma: float) -> "GaussianManifoldPoint64": ...
    @overload
    @staticmethod
    def from_samples_exact(
        samples: Float64Seq,
        ddof: int = 0,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> "GaussianManifoldPoint64": ...
    @overload
    @staticmethod
    def from_samples_exact(
        samples: Float64Seq,
        ddof: int = 0,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    @overload
    @staticmethod
    def from_samples_with_base_exp(
        samples: Float64Seq,
        ddof: int = 0,
        base_exp: int = -128,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> "GaussianManifoldPoint64": ...
    @overload
    @staticmethod
    def from_samples_with_base_exp(
        samples: Float64Seq,
        ddof: int = 0,
        base_exp: int = -128,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    def to_moments(self) -> Tuple[float, float]: ...
    def fisher_rao_distance(self, other: "GaussianManifoldPoint64") -> float: ...
    @staticmethod
    def fisher_rao_distance_moments(
        mu1: float, sigma1: float, mu2: float, sigma2: float
    ) -> float: ...
    def recenter(self, anchor: "GaussianManifoldPoint64") -> "GaussianManifoldPoint64": ...
    def geodesic_infill(
        self, other: "GaussianManifoldPoint64", num_steps: int
    ) -> List["GaussianManifoldPoint64"]: ...
    def extrapolate_from(
        self, next: "GaussianManifoldPoint64", alpha: float
    ) -> "GaussianManifoldPoint64": ...

class FisherTrajectory64:
    points: List[GaussianManifoldPoint64]
    def __init__(self, points: Sequence[GaussianManifoldPoint64]) -> None: ...
    @overload
    @staticmethod
    def from_sliding_windows(
        series: Float64Seq,
        window: int,
        step: int = 1,
        ddof: int = 0,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> "FisherTrajectory64": ...
    @overload
    @staticmethod
    def from_sliding_windows(
        series: Float64Seq,
        window: int,
        step: int = 1,
        ddof: int = 0,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    @overload
    @staticmethod
    def changepoint_disjoint(
        series: Float64Seq,
        window: int,
        ddof: int = 0,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> List[Tuple[int, float]]: ...
    @overload
    @staticmethod
    def changepoint_disjoint(
        series: Float64Seq,
        window: int,
        ddof: int = 0,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool: ...
    def fisher_velocities(self) -> VersorBufferF64: ...
    def momentum_field(self) -> VersorBufferF64: ...
    def turning_angles(self) -> List[Optional[float]]: ...
    def turning_angles_with_eps(self, eps: float) -> List[Optional[float]]: ...
    def einstein_barycenter(self, weights: Float64Seq) -> GaussianManifoldPoint64: ...
    def karcher_mean(
        self, weights: Float64Seq, tol: float = 1e-12, max_iter: int = 32
    ) -> GaussianManifoldPoint64: ...
    def karcher_mean_with_report(
        self, weights: Float64Seq, tol: float = 1e-12, max_iter: int = 32
    ) -> Dict[str, Any]: ...
    def recenter_to_origin(self, anchor: GaussianManifoldPoint64) -> "FisherTrajectory64": ...
    def infill_geodesic(
        self, idx_a: int, idx_b: int, num_steps: int
    ) -> List[GaussianManifoldPoint64]: ...

class CauchyManifoldPoint64:
    coords: List[float]
    point: PoincarePoint64
    @staticmethod
    def standard_cauchy() -> "CauchyManifoldPoint64": ...
    @staticmethod
    def from_params(
        location: float, scale: float, strict_boundary: bool = False
    ) -> "CauchyManifoldPoint64": ...
    @staticmethod
    def from_params_checked(location: float, scale: float) -> "CauchyManifoldPoint64": ...
    def to_params(self) -> Tuple[float, float]: ...
    def fisher_rao_distance(self, other: "CauchyManifoldPoint64") -> float: ...
    @staticmethod
    def fisher_rao_distance_params(
        loc1: float, scale1: float, loc2: float, scale2: float
    ) -> float: ...
    def recenter(self, anchor: "CauchyManifoldPoint64") -> "CauchyManifoldPoint64": ...
    def geodesic_infill(
        self, other: "CauchyManifoldPoint64", num_steps: int
    ) -> List["CauchyManifoldPoint64"]: ...

class ExponentialManifold1D:
    log_rate: float
    @staticmethod
    def from_rate(rate: float) -> "ExponentialManifold1D": ...
    @staticmethod
    def from_log_rate(log_rate: float) -> "ExponentialManifold1D": ...
    def rate(self) -> float: ...
    def fisher_rao_distance(self, other: "ExponentialManifold1D") -> float: ...
    def geodesic_infill(
        self, other: "ExponentialManifold1D", num_steps: int
    ) -> List["ExponentialManifold1D"]: ...
    @staticmethod
    def frechet_mean(
        points: Sequence["ExponentialManifold1D"], weights: Float64Seq
    ) -> "ExponentialManifold1D": ...

class DiagGaussianManifold64:
    means: VersorBufferF64
    stds: VersorBufferF64
    def dim(self) -> int: ...
    @staticmethod
    def from_moments(means: Float64Seq, stds: Float64Seq) -> "DiagGaussianManifold64": ...
    @overload
    @staticmethod
    def from_activations_exact(
        activations: Float642D,
        ddof: int = 0,
        base_exp: int = -128,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> "DiagGaussianManifold64": ...
    @overload
    @staticmethod
    def from_activations_exact(
        activations: Float642D,
        ddof: int = 0,
        base_exp: int = -128,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    @overload
    @staticmethod
    def from_activations_auto_scaled(
        activations: Float642D,
        ddof: int = 0,
        on_quire_issue: Literal["raise"] = "raise",
    ) -> "DiagGaussianManifold64": ...
    @overload
    @staticmethod
    def from_activations_auto_scaled(
        activations: Float642D,
        ddof: int = 0,
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    @overload
    def fisher_rao_distance(
        self,
        other: "DiagGaussianManifold64",
        on_quire_issue: Literal["raise"] = "raise",
    ) -> float: ...
    @overload
    def fisher_rao_distance(
        self,
        other: "DiagGaussianManifold64",
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...
    @overload
    def fisher_rao_distance_rms(
        self,
        other: "DiagGaussianManifold64",
        on_quire_issue: Literal["raise"] = "raise",
    ) -> float: ...
    @overload
    def fisher_rao_distance_rms(
        self,
        other: "DiagGaussianManifold64",
        on_quire_issue: Literal["report"] = ...,
    ) -> Dict[str, Any]: ...

__all__: List[str]
