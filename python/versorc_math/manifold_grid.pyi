from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ._versorc_math import VersorBufferF64

Float64Seq = Union[Sequence[float], VersorBufferF64, Any]
Float642D = Union[Sequence[Sequence[float]], VersorBufferF64, Any]
Float643D = Union[Sequence[Sequence[Sequence[float]]], Any]

class ManifoldGrid2D:
    rows: int
    cols: int
    dr: float
    dc: float
    values: VersorBufferF64
    def __init__(self, values: Float642D, dr: float = 1.0, dc: float = 1.0) -> None: ...
    def discrete_gradient_and_hessian(self) -> Dict[str, Any]: ...
    def gaussian_and_mean_curvature(self) -> Dict[str, Any]: ...
    def gradient_flow_paths(
        self, seeds: Sequence[Tuple[int, int]], max_steps: int = 1000
    ) -> List[List[Tuple[int, int]]]: ...
    def gradient_flow_paths_with_status(
        self, seeds: Sequence[Tuple[int, int]], max_steps: int = 1000
    ) -> List[Tuple[List[Tuple[int, int]], str]]: ...
    def basin_segmentation(self) -> Dict[str, Any]: ...
    def persistence_0d_sublevel(self, connectivity: int = 4) -> List[Dict[str, Any]]: ...
    def persistence_0d_superlevel(self, connectivity: int = 4) -> List[Dict[str, Any]]: ...

def pullback_metric_2d(
    descriptors: Float643D,
    dr: float = 1.0,
    dc: float = 1.0,
    include_conditioning: bool = False,
    inverse_reg: Optional[float] = None,
) -> Dict[str, Any]: ...

def betti0_curve_1d(
    coords: Float64Seq,
    values: Float64Seq,
    thresholds: Float64Seq,
) -> List[int]: ...

__all__: List[str]
