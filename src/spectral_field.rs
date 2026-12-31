// ============================================================================
// VERSORC-MATH: DEPLOYABLE TRUNCATED SPECTRAL FIELDS F_theta(u, alpha)
// License: Apache-2.0
// ============================================================================

//! Compact, deployable spectral representations interpolating between two aligned
//! representations / manifold fields (`alpha = 0` -> A, `alpha = 1` -> B,
//! `alpha = 0.5` -> fused manifold) with honest serialized byte accounting:
//!
//! - [`WalshSpectralField64`]: sparse top-`K` orthonormal Walsh-Hadamard expansion
//!   (with optional Rademacher sign scrambling matching `DyadicWalshVersor`) for
//!   binary / power-of-two / block-64 vectors or activation rows `[rows, dim]`.
//!   Supports both full inverse-FWHT deployment and `O(K)` on-demand pointwise
//!   evaluation via parity popcount.
//! - [`DctSpectralField2D`]: separable orthonormal 2D DCT-II / Chebyshev-Lobatto
//!   spectral expansion truncated to `(modes_r, modes_c)` for arbitrary 2D manifold
//!   grids `[rows, cols]` (`rows >= 2`, `cols >= 2`), with zero index overhead and
//!   continuous `(r, c)` analytic point evaluation.
//!
//! Both types support linear, energy-preserving spherical/polar geodesic (`PolarGeodesic`),
//! and hyperbolic Poincaré ball geodesic (`PoincareGeodesic` via `PoincarePoint64`)
//! parameter interpolation.

use crate::poincare::PoincarePoint64;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt;

/// Byte size of the canonical binary header included in byte-accounting reports.
pub const SPECTRAL_FIELD_HEADER_BYTES: usize = 32;

/// Default Gromov relative-hyperbolicity threshold separating hyperbolic (`PoincareGeodesic`)
/// from flat/spherical/product (`PolarGeodesic`) interpolation regimes.
pub const DEFAULT_HYPERBOLICITY_GATE_THRESHOLD: f64 = 0.25;

/// Selects the canonical spectral interpolation law from measured Gromov
/// `delta_relative` (`< threshold` -> `PoincareGeodesic`, else `PolarGeodesic`).
pub fn select_interp_mode(
    delta_rel: f64,
    threshold: f64,
) -> Result<SpectralInterpMode, SpectralFieldError> {
    if !delta_rel.is_finite() || delta_rel < 0.0 {
        return Err(SpectralFieldError::InvalidParameter(
            "delta_rel must be finite and >= 0.0",
        ));
    }
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(SpectralFieldError::InvalidParameter(
            "threshold must be finite and >= 0.0",
        ));
    }
    if delta_rel < threshold {
        Ok(SpectralInterpMode::PoincareGeodesic)
    } else {
        Ok(SpectralInterpMode::PolarGeodesic)
    }
}

/// Interpolation law used to map `alpha in [0, 1]` between spectral states A and B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectralInterpMode {
    /// Euclidean linear blend `(1 - alpha) * c_A + alpha * c_B`.
    Linear,
    /// Log-linear norm interpolation paired with spherical SLERP on unit directions.
    PolarGeodesic,
    /// Geodesic arc inside the conformal Poincaré ball (`PoincarePoint64`).
    PoincareGeodesic,
}

impl SpectralInterpMode {
    /// Returns the compact numeric tag used by Slang/Vulkan/CUDA kernels.
    #[inline]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::PolarGeodesic => 1,
            Self::PoincareGeodesic => 2,
        }
    }

    /// Parses a numeric tag (`0=linear`, `1=polar_geodesic`, `2=poincare_geodesic`).
    #[inline]
    pub fn from_u32(code: u32) -> Result<Self, SpectralFieldError> {
        match code {
            0 => Ok(Self::Linear),
            1 => Ok(Self::PolarGeodesic),
            2 => Ok(Self::PoincareGeodesic),
            _ => Err(SpectralFieldError::InvalidParameter(
                "interp_mode must be 0 (linear), 1 (polar_geodesic), or 2 (poincare_geodesic)",
            )),
        }
    }

    /// Parses a string label (`"linear"`, `"polar_geodesic"`, `"poincare_geodesic"`).
    pub fn parse(label: &str) -> Result<Self, SpectralFieldError> {
        match label {
            "linear" => Ok(Self::Linear),
            "polar" | "polar_geodesic" => Ok(Self::PolarGeodesic),
            "poincare" | "poincare_geodesic" => Ok(Self::PoincareGeodesic),
            _ => Err(SpectralFieldError::InvalidParameter(
                "interp_mode must be 'linear', 'polar_geodesic', or 'poincare_geodesic'",
            )),
        }
    }
}

/// Explicit failure modes for deployable spectral field construction and evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpectralFieldError {
    /// Input matrix/field is empty or violates minimum dimensions.
    EmptyInput,
    /// Input slice length does not match declared shape.
    ShapeMismatch { expected: usize, got: usize },
    /// Feature dimension is neither a power of two (`>= 2`) nor divisible by 64.
    InvalidWalshDim { dim: usize },
    /// Input contains `NaN` or `Inf`.
    NonFiniteInput,
    /// `alpha` is outside `[0.0, 1.0]` or non-finite.
    InvalidAlpha,
    /// Out-of-bounds index or continuous coordinate.
    OutOfBounds,
    /// Invalid mode count or parameter.
    InvalidParameter(&'static str),
}

impl fmt::Display for SpectralFieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "spectral field input is empty"),
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch (expected {expected}, got {got})")
            }
            Self::InvalidWalshDim { dim } => {
                write!(
                    f,
                    "Walsh dimension ({dim}) must be a power of 2 (>= 2) or divisible by 64"
                )
            }
            Self::NonFiniteInput => write!(f, "input contains NaN or Inf"),
            Self::InvalidAlpha => write!(f, "alpha must be finite and in [0.0, 1.0]"),
            Self::OutOfBounds => write!(f, "coordinate or index out of bounds"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
        }
    }
}

impl Error for SpectralFieldError {}

#[inline]
fn validate_alpha(alpha: f64) -> Result<(), SpectralFieldError> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(SpectralFieldError::InvalidAlpha);
    }
    Ok(())
}

/// Computes block size matching `DyadicWalshVersor` (power-of-two directly, else largest of 256/128/64).
#[inline]
fn walsh_block_size(dim: usize) -> Result<usize, SpectralFieldError> {
    if dim < 2 {
        return Err(SpectralFieldError::InvalidWalshDim { dim });
    }
    if dim.is_power_of_two() {
        return Ok(dim);
    }
    let mut b = 256usize;
    while b >= 64 {
        if dim.is_multiple_of(b) {
            return Ok(b);
        }
        b /= 2;
    }
    Err(SpectralFieldError::InvalidWalshDim { dim })
}

/// Deterministic Rademacher sign sequence in `{-1.0, +1.0}` matching `DyadicWalshVersor`.
pub(crate) fn rademacher_signs_f64(dim: usize, seed: u64) -> Vec<f64> {
    let mut signs = Vec::with_capacity(dim);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..dim {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bit = (state >> 33) & 1;
        signs.push(if bit == 0 { 1.0 } else { -1.0 });
    }
    signs
}

/// Orthonormal `f64` Fast Walsh-Hadamard Transform in-place over contiguous power-of-two blocks.
pub(crate) fn fwht_ortho_f64_in_place(data: &mut [f64], block_size: usize) {
    let inv_sqrt = 1.0 / (block_size as f64).sqrt();
    for block in data.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            for chunk in block.chunks_exact_mut(h * 2) {
                let (lo, hi) = chunk.split_at_mut(h);
                for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                    let x = *a;
                    let y = *b;
                    *a = x + y;
                    *b = x - y;
                }
            }
            h *= 2;
        }
        for v in block.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// Interpolates two equal-length spectral coefficient slices under `mode` at `alpha in [0, 1]`.
pub(crate) fn interpolate_coeffs_into(
    a: &[f64],
    b: &[f64],
    alpha: f64,
    mode: SpectralInterpMode,
    out: &mut [f64],
) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    if alpha == 0.0 {
        out.copy_from_slice(a);
        return;
    }
    if alpha == 1.0 {
        out.copy_from_slice(b);
        return;
    }
    let one_m = 1.0 - alpha;
    match mode {
        SpectralInterpMode::Linear => {
            for i in 0..a.len() {
                out[i] = one_m * a[i] + alpha * b[i];
            }
        }
        SpectralInterpMode::PolarGeodesic => {
            let na_sq: f64 = a.iter().map(|&v| v * v).sum();
            let nb_sq: f64 = b.iter().map(|&v| v * v).sum();
            if na_sq == 0.0 || nb_sq == 0.0 {
                for i in 0..a.len() {
                    out[i] = one_m * a[i] + alpha * b[i];
                }
                return;
            }
            let na = na_sq.sqrt();
            let nb = nb_sq.sqrt();
            let r_interp = (one_m * na.ln() + alpha * nb.ln()).exp();
            let mut dot = 0.0;
            for i in 0..a.len() {
                dot += (a[i] / na) * (b[i] / nb);
            }
            let dot_c = dot.clamp(-1.0, 1.0);
            let theta = dot_c.acos();
            if theta < 1e-7 {
                // Linear blend on unit directions avoids sin(theta) cancellation
                let mut norm_sq = 0.0;
                for i in 0..a.len() {
                    let v = one_m * (a[i] / na) + alpha * (b[i] / nb);
                    out[i] = v;
                    norm_sq += v * v;
                }
                let scale = if norm_sq > 0.0 {
                    r_interp / norm_sq.sqrt()
                } else {
                    0.0
                };
                for v in out.iter_mut() {
                    *v *= scale;
                }
            } else if dot_c < -0.99 {
                // Defensive antiparallel guard (cos < -0.99): linear chord avoids SLERP plane flip
                for i in 0..a.len() {
                    out[i] = one_m * a[i] + alpha * b[i];
                }
            } else {
                let sin_t = theta.sin();
                let wa = (one_m * theta).sin() / sin_t;
                let wb = (alpha * theta).sin() / sin_t;
                for i in 0..a.len() {
                    out[i] = r_interp * (wa * (a[i] / na) + wb * (b[i] / nb));
                }
            }
        }
        SpectralInterpMode::PoincareGeodesic => {
            let max_norm = a
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(b.iter().map(|&v| v * v).sum::<f64>().sqrt());
            if max_norm == 0.0 {
                out.fill(0.0);
                return;
            }
            // Fixed shared scale keeps both endpoints strictly inside ||z|| <= 0.5
            let scale = max_norm * 2.0;
            let za: Vec<f64> = a.iter().map(|&v| v / scale).collect();
            let zb: Vec<f64> = b.iter().map(|&v| v / scale).collect();
            let pa = PoincarePoint64::new(za);
            let pb = PoincarePoint64::new(zb);
            let tangent: Vec<f64> = pa
                .log_map(&pb)
                .into_iter()
                .map(|v| v * alpha)
                .collect();
            let pm = pa.exp_map(&tangent);
            for i in 0..out.len() {
                out[i] = pm.coords[i] * scale;
            }
        }
    }
}

/// Deployable sparse Walsh-Hadamard spectral compressor `F_theta(u, alpha)` for `[rows, dim]` data.
#[derive(Debug, Clone, PartialEq)]
pub struct WalshSpectralField64 {
    pub rows: usize,
    pub dim: usize,
    pub block_size: usize,
    pub top_k: usize,
    pub use_scrambler: bool,
    pub seed: u64,
    pub interp_mode: SpectralInterpMode,
    /// Retained Walsh basis column indices (`len == top_k`, sorted ascending).
    pub indices: Vec<u32>,
    /// Retained spectral coefficients for model A (`[rows, top_k]`).
    pub coeffs_a: Vec<f64>,
    /// Retained spectral coefficients for model B (`[rows, top_k]`).
    pub coeffs_b: Vec<f64>,
    /// Optional Rademacher signs (`len == dim`) when `use_scrambler == true`.
    signs: Option<Vec<f64>>,
}

impl WalshSpectralField64 {
    /// Compresses a single field `a` (`[rows, dim]`) into a deployable Walsh-Hadamard basis
    /// (sets `coeffs_b = coeffs_a` so deployment is constant across `alpha`).
    pub fn from_dense(
        a: &[f64],
        rows: usize,
        dim: usize,
        top_k: usize,
        use_scrambler: bool,
        seed: u64,
    ) -> Result<Self, SpectralFieldError> {
        Self::from_dense_pair(
            a,
            a,
            rows,
            dim,
            top_k,
            use_scrambler,
            seed,
            SpectralInterpMode::Linear,
        )
    }

    /// Compresses an aligned pair `(a, b)` of shape `[rows, dim]` into a shared top-`K`
    /// orthonormal Walsh-Hadamard spectral support ranked by combined energy `sum_r (cA^2 + cB^2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_pair(
        a: &[f64],
        b: &[f64],
        rows: usize,
        dim: usize,
        top_k: usize,
        use_scrambler: bool,
        seed: u64,
        interp_mode: SpectralInterpMode,
    ) -> Result<Self, SpectralFieldError> {
        if rows == 0 || dim == 0 {
            return Err(SpectralFieldError::EmptyInput);
        }
        let block_size = walsh_block_size(dim)?;
        if top_k == 0 || top_k > dim {
            return Err(SpectralFieldError::InvalidParameter(
                "top_k must satisfy 1 <= top_k <= dim",
            ));
        }
        let expected = rows
            .checked_mul(dim)
            .ok_or(SpectralFieldError::InvalidParameter("matrix size overflow"))?;
        if a.len() != expected {
            return Err(SpectralFieldError::ShapeMismatch {
                expected,
                got: a.len(),
            });
        }
        if b.len() != expected {
            return Err(SpectralFieldError::ShapeMismatch {
                expected,
                got: b.len(),
            });
        }
        if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
            return Err(SpectralFieldError::NonFiniteInput);
        }

        let signs = use_scrambler.then(|| rademacher_signs_f64(dim, seed));
        let mut ta = a.to_vec();
        let mut tb = b.to_vec();
        if let Some(ref s) = signs {
            for r in 0..rows {
                let base = r * dim;
                for c in 0..dim {
                    ta[base + c] *= s[c];
                    tb[base + c] *= s[c];
                }
            }
        }
        fwht_ortho_f64_in_place(&mut ta, block_size);
        fwht_ortho_f64_in_place(&mut tb, block_size);

        // Rank columns by combined spectral energy (deterministic tie-break by index)
        let mut energy = vec![0.0f64; dim];
        for r in 0..rows {
            let base = r * dim;
            for c in 0..dim {
                let va = ta[base + c];
                let vb = tb[base + c];
                energy[c] += va * va + vb * vb;
            }
        }
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| energy[j].total_cmp(&energy[i]).then_with(|| i.cmp(&j)));
        order.truncate(top_k);
        order.sort_unstable();

        let indices: Vec<u32> = order.iter().map(|&c| c as u32).collect();
        let mut coeffs_a = Vec::with_capacity(rows * top_k);
        let mut coeffs_b = Vec::with_capacity(rows * top_k);
        for r in 0..rows {
            let base = r * dim;
            for &col in &order {
                coeffs_a.push(ta[base + col]);
                coeffs_b.push(tb[base + col]);
            }
        }

        Ok(Self {
            rows,
            dim,
            block_size,
            top_k,
            use_scrambler,
            seed,
            interp_mode,
            indices,
            coeffs_a,
            coeffs_b,
            signs,
        })
    }

    /// Interpolates the compressed spectral coefficients `[rows, top_k]` at `alpha in [0, 1]`.
    pub fn deploy_coeffs(&self, alpha: f64) -> Result<Vec<f64>, SpectralFieldError> {
        validate_alpha(alpha)?;
        let mut out = vec![0.0f64; self.rows * self.top_k];
        for r in 0..self.rows {
            let base = r * self.top_k;
            interpolate_coeffs_into(
                &self.coeffs_a[base..base + self.top_k],
                &self.coeffs_b[base..base + self.top_k],
                alpha,
                self.interp_mode,
                &mut out[base..base + self.top_k],
            );
        }
        Ok(out)
    }

    /// Deploys the full `[rows, dim]` reconstructed field `F_theta(., alpha)` via inverse FWHT.
    pub fn deploy_at(&self, alpha: f64) -> Result<Vec<f64>, SpectralFieldError> {
        let coeffs = self.deploy_coeffs(alpha)?;
        let mut out = vec![0.0f64; self.rows * self.dim];
        for r in 0..self.rows {
            let dst = &mut out[r * self.dim..(r + 1) * self.dim];
            let src = &coeffs[r * self.top_k..(r + 1) * self.top_k];
            for (m, &col) in self.indices.iter().enumerate() {
                dst[col as usize] = src[m];
            }
        }
        fwht_ortho_f64_in_place(&mut out, self.block_size);
        if let Some(ref s) = self.signs {
            for r in 0..self.rows {
                let base = r * self.dim;
                for c in 0..self.dim {
                    out[base + c] *= s[c];
                }
            }
        }
        Ok(out)
    }

    /// Evaluates a single entry `F_theta((row, col), alpha)` on demand in `O(K)` time
    /// without materializing the full `[rows, dim]` matrix.
    pub fn eval_point(&self, row: usize, col: usize, alpha: f64) -> Result<f64, SpectralFieldError> {
        validate_alpha(alpha)?;
        if row >= self.rows || col >= self.dim {
            return Err(SpectralFieldError::OutOfBounds);
        }
        let base = row * self.top_k;
        let mut interp = vec![0.0f64; self.top_k];
        interpolate_coeffs_into(
            &self.coeffs_a[base..base + self.top_k],
            &self.coeffs_b[base..base + self.top_k],
            alpha,
            self.interp_mode,
            &mut interp,
        );
        let blk = col / self.block_size;
        let local_col = col % self.block_size;
        let mut acc = 0.0f64;
        for (m, &idx_u32) in self.indices.iter().enumerate() {
            let idx = idx_u32 as usize;
            if idx / self.block_size != blk {
                continue;
            }
            let local_idx = idx % self.block_size;
            let parity = (local_col & local_idx).count_ones() & 1;
            let h = if parity == 0 { 1.0 } else { -1.0 };
            acc += interp[m] * h;
        }
        let inv_sqrt = 1.0 / (self.block_size as f64).sqrt();
        let sign = self.signs.as_ref().map_or(1.0, |s| s[col]);
        Ok(acc * inv_sqrt * sign)
    }

    /// Total raw `f64` bytes of a single uncompressed `[rows, dim]` matrix.
    #[inline]
    pub fn original_bytes_f64(&self) -> usize {
        self.rows * self.dim * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for a single compressed model (header + `u32` indices + `f64` coeffs).
    #[inline]
    pub fn single_model_bytes(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES
            + self.top_k * std::mem::size_of::<u32>()
            + self.rows * self.top_k * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for the dual-model deployable pair `(A, B)` in `f64`.
    #[inline]
    pub fn pair_bytes(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES
            + self.top_k * std::mem::size_of::<u32>()
            + 2 * self.rows * self.top_k * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for the dual-model deployable pair `(A, B)` packed as `f32`.
    #[inline]
    pub fn pair_bytes_f32(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES
            + self.top_k * std::mem::size_of::<u32>()
            + 2 * self.rows * self.top_k * std::mem::size_of::<f32>()
    }

    /// Compression ratio of a single compressed model against raw `f64` storage.
    #[inline]
    pub fn compression_ratio_single(&self) -> f64 {
        self.original_bytes_f64() as f64 / self.single_model_bytes() as f64
    }

    /// Compression ratio of the deployable `(A, B)` pair against raw `f64` pair storage.
    #[inline]
    pub fn compression_ratio_pair(&self) -> f64 {
        (2 * self.original_bytes_f64()) as f64 / self.pair_bytes() as f64
    }

    /// Optional Rademacher sign vector (if `use_scrambler == true`), useful for GPU dispatch.
    pub fn signs(&self) -> Option<&[f64]> {
        self.signs.as_deref()
    }
}

/// Evaluates the orthonormal 1D DCT-II basis matrix `phi[m, i]` of shape `[modes, len]`.
fn dct2_ortho_basis(len: usize, modes: usize) -> Vec<f64> {
    let mut phi = vec![0.0f64; modes * len];
    let norm0 = (1.0 / len as f64).sqrt();
    let norm_k = (2.0 / len as f64).sqrt();
    let pi_over_n = PI / len as f64;
    for m in 0..modes {
        let scale = if m == 0 { norm0 } else { norm_k };
        let base = m * len;
        for i in 0..len {
            phi[base + i] = scale * (pi_over_n * (m as f64) * (i as f64 + 0.5)).cos();
        }
    }
    phi
}

/// Separable forward 2D orthonormal DCT-II retaining `[modes_r, modes_c]` coefficients.
fn dct2_forward_2d(
    grid: &[f64],
    rows: usize,
    cols: usize,
    modes_r: usize,
    modes_c: usize,
    phi_r: &[f64],
    phi_c: &[f64],
) -> Vec<f64> {
    // Stage 1: transform along cols -> tmp [rows, modes_c]
    let mut tmp = vec![0.0f64; rows * modes_c];
    for r in 0..rows {
        let src = &grid[r * cols..(r + 1) * cols];
        let dst = &mut tmp[r * modes_c..(r + 1) * modes_c];
        for n in 0..modes_c {
            let bc = &phi_c[n * cols..(n + 1) * cols];
            let mut acc = 0.0;
            for c in 0..cols {
                acc += src[c] * bc[c];
            }
            dst[n] = acc;
        }
    }
    // Stage 2: transform along rows -> coeffs [modes_r, modes_c]
    let mut coeffs = vec![0.0f64; modes_r * modes_c];
    for m in 0..modes_r {
        let br = &phi_r[m * rows..(m + 1) * rows];
        for n in 0..modes_c {
            let mut acc = 0.0;
            for r in 0..rows {
                acc += br[r] * tmp[r * modes_c + n];
            }
            coeffs[m * modes_c + n] = acc;
        }
    }
    coeffs
}

/// Separable inverse 2D orthonormal DCT-II reconstructing `[rows, cols]` from `[modes_r, modes_c]`.
fn dct2_inverse_2d(
    coeffs: &[f64],
    rows: usize,
    cols: usize,
    modes_r: usize,
    modes_c: usize,
    phi_r: &[f64],
    phi_c: &[f64],
) -> Vec<f64> {
    // Stage 1: inverse along rows -> tmp [rows, modes_c]
    let mut tmp = vec![0.0f64; rows * modes_c];
    for r in 0..rows {
        for n in 0..modes_c {
            let mut acc = 0.0;
            for m in 0..modes_r {
                acc += phi_r[m * rows + r] * coeffs[m * modes_c + n];
            }
            tmp[r * modes_c + n] = acc;
        }
    }
    // Stage 2: inverse along cols -> out [rows, cols]
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let row_t = &tmp[r * modes_c..(r + 1) * modes_c];
        let row_o = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let mut acc = 0.0;
            for n in 0..modes_c {
                acc += row_t[n] * phi_c[n * cols + c];
            }
            row_o[c] = acc;
        }
    }
    out
}

/// Deployable 2D orthonormal DCT-II / Chebyshev-Lobatto spectral compressor `F_theta(r, c, alpha)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DctSpectralField2D {
    pub rows: usize,
    pub cols: usize,
    pub modes_r: usize,
    pub modes_c: usize,
    pub interp_mode: SpectralInterpMode,
    /// Low-frequency spectral coefficients for grid A (`[modes_r, modes_c]`).
    pub coeffs_a: Vec<f64>,
    /// Low-frequency spectral coefficients for grid B (`[modes_r, modes_c]`).
    pub coeffs_b: Vec<f64>,
    phi_r: Vec<f64>,
    phi_c: Vec<f64>,
}

impl DctSpectralField2D {
    /// Compresses a single 2D grid `[rows, cols]` into `[modes_r, modes_c]` DCT-II modes.
    pub fn from_grid(
        a: &[f64],
        rows: usize,
        cols: usize,
        modes_r: usize,
        modes_c: usize,
    ) -> Result<Self, SpectralFieldError> {
        Self::from_grid_pair(
            a,
            a,
            rows,
            cols,
            modes_r,
            modes_c,
            SpectralInterpMode::Linear,
        )
    }

    /// Compresses an aligned pair of 2D grids `(a, b)` of shape `[rows, cols]` into `[modes_r, modes_c]`
    /// orthonormal DCT-II / Chebyshev-Lobatto modes with zero index overhead.
    pub fn from_grid_pair(
        a: &[f64],
        b: &[f64],
        rows: usize,
        cols: usize,
        modes_r: usize,
        modes_c: usize,
        interp_mode: SpectralInterpMode,
    ) -> Result<Self, SpectralFieldError> {
        if rows < 2 || cols < 2 {
            return Err(SpectralFieldError::InvalidParameter(
                "2D DCT spectral field requires rows >= 2 and cols >= 2",
            ));
        }
        if modes_r == 0 || modes_r > rows || modes_c == 0 || modes_c > cols {
            return Err(SpectralFieldError::InvalidParameter(
                "mode counts must satisfy 1 <= modes_r <= rows and 1 <= modes_c <= cols",
            ));
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or(SpectralFieldError::InvalidParameter("grid size overflow"))?;
        if a.len() != expected {
            return Err(SpectralFieldError::ShapeMismatch {
                expected,
                got: a.len(),
            });
        }
        if b.len() != expected {
            return Err(SpectralFieldError::ShapeMismatch {
                expected,
                got: b.len(),
            });
        }
        if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
            return Err(SpectralFieldError::NonFiniteInput);
        }

        let phi_r = dct2_ortho_basis(rows, modes_r);
        let phi_c = dct2_ortho_basis(cols, modes_c);
        let coeffs_a = dct2_forward_2d(a, rows, cols, modes_r, modes_c, &phi_r, &phi_c);
        let coeffs_b = dct2_forward_2d(b, rows, cols, modes_r, modes_c, &phi_r, &phi_c);

        Ok(Self {
            rows,
            cols,
            modes_r,
            modes_c,
            interp_mode,
            coeffs_a,
            coeffs_b,
            phi_r,
            phi_c,
        })
    }

    /// Interpolates the `[modes_r, modes_c]` coefficient block at `alpha in [0, 1]`.
    pub fn deploy_coeffs(&self, alpha: f64) -> Result<Vec<f64>, SpectralFieldError> {
        validate_alpha(alpha)?;
        let mut out = vec![0.0f64; self.modes_r * self.modes_c];
        interpolate_coeffs_into(
            &self.coeffs_a,
            &self.coeffs_b,
            alpha,
            self.interp_mode,
            &mut out,
        );
        Ok(out)
    }

    /// Reconstructs the full `[rows, cols]` 2D grid at `alpha in [0, 1]`.
    pub fn deploy_at(&self, alpha: f64) -> Result<Vec<f64>, SpectralFieldError> {
        let coeffs = self.deploy_coeffs(alpha)?;
        Ok(dct2_inverse_2d(
            &coeffs,
            self.rows,
            self.cols,
            self.modes_r,
            self.modes_c,
            &self.phi_r,
            &self.phi_c,
        ))
    }

    /// Evaluates the continuous analytic extension `F_theta(r_coord, c_coord, alpha)` at
    /// arbitrary `(r_coord, c_coord) in [0, rows - 1] x [0, cols - 1]`.
    pub fn eval_uv(
        &self,
        r_coord: f64,
        c_coord: f64,
        alpha: f64,
    ) -> Result<f64, SpectralFieldError> {
        validate_alpha(alpha)?;
        if !r_coord.is_finite()
            || !c_coord.is_finite()
            || r_coord < 0.0
            || r_coord > (self.rows - 1) as f64
            || c_coord < 0.0
            || c_coord > (self.cols - 1) as f64
        {
            return Err(SpectralFieldError::OutOfBounds);
        }
        let coeffs = self.deploy_coeffs(alpha)?;
        let nr0 = (1.0 / self.rows as f64).sqrt();
        let nrk = (2.0 / self.rows as f64).sqrt();
        let nc0 = (1.0 / self.cols as f64).sqrt();
        let nck = (2.0 / self.cols as f64).sqrt();
        let pir = PI / self.rows as f64;
        let pic = PI / self.cols as f64;
        let r_shift = r_coord + 0.5;
        let c_shift = c_coord + 0.5;

        let mut br = Vec::with_capacity(self.modes_r);
        for m in 0..self.modes_r {
            let s = if m == 0 { nr0 } else { nrk };
            br.push(s * (pir * (m as f64) * r_shift).cos());
        }
        let mut bc = Vec::with_capacity(self.modes_c);
        for n in 0..self.modes_c {
            let s = if n == 0 { nc0 } else { nck };
            bc.push(s * (pic * (n as f64) * c_shift).cos());
        }
        let mut acc = 0.0f64;
        for m in 0..self.modes_r {
            let row = &coeffs[m * self.modes_c..(m + 1) * self.modes_c];
            let mut inner = 0.0f64;
            for n in 0..self.modes_c {
                inner += row[n] * bc[n];
            }
            acc += br[m] * inner;
        }
        Ok(acc)
    }

    /// Raw `f64` bytes of one uncompressed `[rows, cols]` grid.
    #[inline]
    pub fn original_bytes_f64(&self) -> usize {
        self.rows * self.cols * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for a single compressed grid (header + `f64` coeffs, zero index overhead).
    #[inline]
    pub fn single_model_bytes(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES + self.modes_r * self.modes_c * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for the deployable `(A, B)` grid pair in `f64`.
    #[inline]
    pub fn pair_bytes(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES + 2 * self.modes_r * self.modes_c * std::mem::size_of::<f64>()
    }

    /// Honest serialized bytes for the deployable `(A, B)` grid pair packed as `f32`.
    #[inline]
    pub fn pair_bytes_f32(&self) -> usize {
        SPECTRAL_FIELD_HEADER_BYTES + 2 * self.modes_r * self.modes_c * std::mem::size_of::<f32>()
    }

    /// Compression ratio of a single compressed grid against raw `f64` storage.
    #[inline]
    pub fn compression_ratio_single(&self) -> f64 {
        self.original_bytes_f64() as f64 / self.single_model_bytes() as f64
    }

    /// Compression ratio of the deployable `(A, B)` pair against raw `f64` pair storage.
    #[inline]
    pub fn compression_ratio_pair(&self) -> f64 {
        (2 * self.original_bytes_f64()) as f64 / self.pair_bytes() as f64
    }
}
