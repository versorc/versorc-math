# ============================================================================
# VERSORC-MATH: CLIFFORD GEOMETRIC ALGEBRA & VERSOR QUANTIZATION FOR PYTHON
# License: Apache-2.0
# ============================================================================

from ._versorc_math import (
    VersorBufferF32,
    VersorBufferI32,
    Cl3,
    Cl2,
    PgaMotor,
    PgaPoint,
    PgaPlane,
    PgaLine,
    Quaternion,
    DualQuaternion,
    CgaPoint,
    CgaSphere,
    CgaCircle,
    CgaConformalMotor,
    StaVector,
    StaSpinor,
    DyadicWalshVersor,
    Clifford3BitTensor,
    PoincarePoint,
    PoincarePoint64,
    CayleyKleinSpace,
    get_e8_roots,
    project_to_e8,
    project_to_d8,
    get_lloyd_max_3bit_centroids,
    fwht,
    GpuComputeContext,
    UniversalComputeContext,
    DeviceBufferF32,
    VrcLine64,
    VrcQuire64,
    Cl3Rotor,
    solve_sp2_dense,
)

from . import ganja
from .catalog import catalog


def __getattr__(name: str):
    # Lazy submodule import avoids runpy RuntimeWarning on `python -m versorc_math.audit`.
    if name == "audit":
        import importlib

        mod = importlib.import_module(".audit", __name__)
        globals()["audit"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Cl3",
    "Cl2",
    "PgaMotor",
    "PgaPoint",
    "PgaPlane",
    "PgaLine",
    "Quaternion",
    "DualQuaternion",
    "CgaPoint",
    "CgaSphere",
    "CgaCircle",
    "CgaConformalMotor",
    "StaVector",
    "StaSpinor",
    "DyadicWalshVersor",
    "Clifford3BitTensor",
    "PoincarePoint",
    "PoincarePoint64",
    "CayleyKleinSpace",
    "VersorBufferF32",
    "VersorBufferI32",
    "get_e8_roots",
    "project_to_e8",
    "project_to_d8",
    "get_lloyd_max_3bit_centroids",
    "fwht",
    "GpuComputeContext",
    "UniversalComputeContext",
    "DeviceBufferF32",
    "VrcLine64",
    "VrcQuire64",
    "Cl3Rotor",
    "solve_sp2_dense",
    "ganja",
    "catalog",
    "audit",
]

__version__ = "0.2.2"
