# ============================================================================
# VERSORC-MATH: DEPLOYABLE TRUNCATED SPECTRAL FIELDS F_theta(u, alpha)
# License: Apache-2.0
# ============================================================================

from ._versorc_math import spectral_field as _mod

SPECTRAL_FIELD_HEADER_BYTES = _mod.SPECTRAL_FIELD_HEADER_BYTES
DEFAULT_HYPERBOLICITY_GATE_THRESHOLD = _mod.DEFAULT_HYPERBOLICITY_GATE_THRESHOLD
select_interp_mode = _mod.select_interp_mode
WalshSpectralField64 = _mod.WalshSpectralField64
DctSpectralField2D = _mod.DctSpectralField2D

__all__ = [
    "SPECTRAL_FIELD_HEADER_BYTES",
    "DEFAULT_HYPERBOLICITY_GATE_THRESHOLD",
    "select_interp_mode",
    "WalshSpectralField64",
    "DctSpectralField2D",
]
