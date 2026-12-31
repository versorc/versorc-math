# ============================================================================
# VERSORC-MATH: CLIFFORD GEOMETRIC ALGEBRA & VERSOR QUANTIZATION FOR PYTHON
# License: Apache-2.0
# ============================================================================

from ._versorc_math import (
    VersorBufferF32,
    VersorBufferF64,
    VersorBufferI32,
    QuirePrecisionError,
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
from . import latent_geometry
from . import manifold_grid
from . import spectral_field
from . import stat_manifold
from . import workflows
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
    "VersorBufferF64",
    "VersorBufferI32",
    "QuirePrecisionError",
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
    "stat_manifold",
    "manifold_grid",
    "latent_geometry",
    "spectral_field",
    "workflows",
    "catalog",
    "audit",
]

__version__ = "0.2.5"
