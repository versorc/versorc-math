from typing import Any, List, Literal, Sequence, Tuple, Union

from ._versorc_math import VersorBufferF64

Float642D = Union[Sequence[Sequence[float]], VersorBufferF64, Any]
InterpMode = Literal["linear", "polar_geodesic", "poincare_geodesic"]

SPECTRAL_FIELD_HEADER_BYTES: int
DEFAULT_HYPERBOLICITY_GATE_THRESHOLD: float

def select_interp_mode(
    delta_rel: float,
    threshold: float = 0.25,
) -> Literal["poincare_geodesic", "polar_geodesic"]: ...

class WalshSpectralField64:
    rows: int
    dim: int
    block_size: int
    top_k: int
    use_scrambler: bool
    seed: int
    interp_mode: int
    indices: List[int]
    coeffs_a: VersorBufferF64
    coeffs_b: VersorBufferF64
    @staticmethod
    def from_dense(
        a: Float642D,
        top_k: int,
        use_scrambler: bool = False,
        seed: int = 0x5645_5253_4F52_4331,
    ) -> "WalshSpectralField64": ...
    @staticmethod
    def from_dense_pair(
        a: Float642D,
        b: Float642D,
        top_k: int,
        use_scrambler: bool = False,
        seed: int = 0x5645_5253_4F52_4331,
        interp_mode: InterpMode = "linear",
    ) -> "WalshSpectralField64": ...
    def deploy_coeffs(self, alpha: float) -> VersorBufferF64: ...
    def deploy_at(self, alpha: float) -> VersorBufferF64: ...
    def eval_point(self, row: int, col: int, alpha: float) -> float: ...
    def original_bytes_f64(self) -> int: ...
    def single_model_bytes(self) -> int: ...
    def pair_bytes(self) -> int: ...
    def pair_bytes_f32(self) -> int: ...
    def compression_ratio_single(self) -> float: ...
    def compression_ratio_pair(self) -> float: ...
    def gpu_pack_f32(self) -> Tuple[List[float], List[float], int]: ...

class DctSpectralField2D:
    rows: int
    cols: int
    modes_r: int
    modes_c: int
    interp_mode: int
    coeffs_a: VersorBufferF64
    coeffs_b: VersorBufferF64
    @staticmethod
    def from_grid(
        a: Float642D,
        modes_r: int,
        modes_c: int,
    ) -> "DctSpectralField2D": ...
    @staticmethod
    def from_grid_pair(
        a: Float642D,
        b: Float642D,
        modes_r: int,
        modes_c: int,
        interp_mode: InterpMode = "linear",
    ) -> "DctSpectralField2D": ...
    def deploy_coeffs(self, alpha: float) -> VersorBufferF64: ...
    def deploy_at(self, alpha: float) -> VersorBufferF64: ...
    def eval_uv(self, r_coord: float, c_coord: float, alpha: float) -> float: ...
    def original_bytes_f64(self) -> int: ...
    def single_model_bytes(self) -> int: ...
    def pair_bytes(self) -> int: ...
    def pair_bytes_f32(self) -> int: ...
    def compression_ratio_single(self) -> float: ...
    def compression_ratio_pair(self) -> float: ...
    def gpu_pack_f32(self) -> Tuple[List[float], List[float]]: ...

__all__: List[str]
