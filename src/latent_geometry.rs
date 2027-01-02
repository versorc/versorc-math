// ============================================================================
// VERSORC-MATH: LATENT-SPACE GEOMETRY, RATE-DISTORTION & ATTRACTOR ANALYSIS
// License: Apache-2.0
// ============================================================================

//! Domain-agnostic geometric diagnostics for comparing latent representations
//! across models and layers using existing `versorc-math` primitives:
//!
//! - **Spectral Entropy & Effective Rank (`effective_rank_*`):**
//!   Roy & Vetterli (2007) effective dimension `d_eff = exp(-sum p_i ln p_i)` where
//!   `p_i = lambda_i / sum lambda_j` over covariance eigenvalues (via a pure-Rust
//!   symmetric Jacobi eigensolver using the smaller of `N x N` Gram or `D x D` covariance).
//! - **Rate-Distortion Geometric Probes (`rate_distortion_profile`):**
//!   Optional `DyadicWalshVersor` outlier smearing followed by encode/decode roundtrips
//!   through `E8Dp4aPair128` (`2.25 bpw`), `Clifford4Dp4aPair128` (`4.25 bpw`),
//!   `TurboQuantBlock64` (`4.50 bpw`), and `KvQ8Block64` (`8.50 bpw`), measuring cosine
//!   fidelity, pairwise distance-matrix distortion, and top-k nearest-neighbor recall.
//! - **Topological Alignment (`linear_cka`, `distance_matrix_correlation`):**
//!   Rotation- and scale-invariant Linear CKA (Kornblith et al., 2019) and upper-triangle
//!   Pearson correlation between intrinsic `N x N` distance matrices.
//! - **Gromov Delta-Hyperbolicity (`gromov_delta_hyperbolicity`):**
//!   Four-point condition returning raw `delta` and normalized `delta_rel = 2*delta / diam`.
//! - **Layer-Wise Attractor & Shortcut Analysis (`analyze_layer_trajectory`):**
//!   Wraps `FisherTrajectory64` across layers `0..L` to identify early-exit layers,
//!   low-curvature geodesic block fusion spans, and adaptive precision routing priorities.

use crate::kernels::{VrcQuire64, VRC_META_PRECISION_DROP, VRC_META_SATURATED};
use crate::quantization::clifford_4bit_dp4a::Clifford4Dp4aPair128;
use crate::quantization::e8_dp4a::E8Dp4aPair128;
use crate::quantization::turboquant::{KvQ8Block64, TurboQuantBlock64};
use crate::reduction::CartanDieudonneDecomposer;
use crate::stat_manifold::{
    binary_exp_f64, scale_pow2_exact, FisherTrajectory64, StatManifoldError,
};
use crate::versor::{DyadicWalshVersor, HouseholderChain};
use std::error::Error;
use std::fmt;

/// Error modes for latent-space geometric analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatentGeometryError {
    /// Input slice or matrix is empty.
    EmptyInput,
    /// Matrix dimensions do not match slice length or two inputs disagree on sample count.
    ShapeMismatch { expected: usize, got: usize },
    /// Feature dimension must be a multiple of 128 when evaluating 128-wide DP4A codecs.
    InvalidQuantDim { dim: usize },
    /// Input contains non-finite values (`NaN`/`Inf`).
    NonFiniteInput,
    /// Zero variance / zero Frobenius norm prevents normalization.
    DegenerateInput,
    /// Invalid `k` for kNN recall or insufficient points for 4-point Gromov hyperbolicity.
    InvalidParameter,
    /// Matrix is genuinely indefinite (negative eigenvalue exceeds relative PSD tolerance).
    NonPsdMatrix,
    /// Propagated error from `stat_manifold`.
    Manifold(StatManifoldError),
}

impl fmt::Display for LatentGeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "input is empty"),
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch (expected {expected}, got {got})")
            }
            Self::InvalidQuantDim { dim } => {
                write!(
                    f,
                    "feature dim ({dim}) must be positive and divisible by 128 for rate-distortion codecs"
                )
            }
            Self::NonFiniteInput => write!(f, "input contains NaN or Inf"),
            Self::DegenerateInput => write!(f, "input has zero norm or zero variance"),
            Self::InvalidParameter => write!(f, "invalid parameter for geometric probe"),
            Self::NonPsdMatrix => {
                write!(
                    f,
                    "matrix is not positive semidefinite beyond relative floating-point tolerance"
                )
            }
            Self::Manifold(e) => write!(f, "stat_manifold error: {e}"),
        }
    }
}

impl Error for LatentGeometryError {}

impl From<StatManifoldError> for LatentGeometryError {
    fn from(value: StatManifoldError) -> Self {
        Self::Manifold(value)
    }
}

/// Result of von Neumann covariance spectral entropy and effective rank computation.
///
/// Convention note: uses **covariance eigenvalues** `p_i = lambda_i / sum lambda_j`
/// (satisfying `1 <= stable_rank <= renyi2_rank <= effective_rank <= rank`), NOT the
/// singular-value convention `sigma_i / sum sigma_j` of the original Roy & Vetterli (2007) paper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveRankReport {
    /// von Neumann entropy `H = -sum p_i ln(p_i)` over normalized positive eigenvalues.
    pub spectral_entropy: f64,
    /// Effective rank `d_eff = exp(H)` in `[1.0, ambient_rank]`.
    pub effective_rank: f64,
    /// Ambient matrix order (`min(n_samples, dim)` or `eigenvalues.len()`).
    pub ambient_rank: usize,
    /// Ratio `effective_rank / ambient_rank`.
    pub utilization_ratio: f64,
    /// True when Randomized SVD was used instead of exact Jacobi EVD.
    pub is_approx: bool,
    /// Fraction of Frobenius energy outside the captured Randomized SVD subspace (`None` when exact).
    pub rsvd_tail_energy_ratio: Option<f64>,
}

/// Computes spectral entropy and effective rank directly from non-negative eigenvalues.
pub fn effective_rank_from_eigenvalues(
    eigenvalues: &[f64],
) -> Result<EffectiveRankReport, LatentGeometryError> {
    if eigenvalues.is_empty() {
        return Err(LatentGeometryError::EmptyInput);
    }
    let mut sum = 0.0f64;
    for &ev in eigenvalues {
        if !ev.is_finite() {
            return Err(LatentGeometryError::NonFiniteInput);
        }
        if ev > 0.0 {
            sum += ev;
        }
    }
    if sum <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let inv_sum = 1.0 / sum;
    let mut h = 0.0f64;
    for &ev in eigenvalues {
        if ev > 0.0 {
            let p = ev * inv_sum;
            h -= p * p.ln();
        }
    }
    let d_eff = h.exp();
    let ambient = eigenvalues.len();
    Ok(EffectiveRankReport {
        spectral_entropy: h,
        effective_rank: d_eff,
        ambient_rank: ambient,
        utilization_ratio: d_eff / (ambient as f64),
        is_approx: false,
        rsvd_tail_energy_ratio: None,
    })
}

/// Threshold on `min(n_samples, dim)` above which `effective_rank_from_activations`
/// switches automatically from exact Jacobi EVD to Randomized SVD.
pub const EXACT_JACOBI_THRESHOLD: usize = 256;

/// Pure-Rust symmetric Jacobi eigensolver returning `(eigenvalues_desc, eigenvectors_cols)`
/// where column `j` (`eigenvectors[row * m + j]`) is the unit eigenvector for `eigenvalues[j]`.
pub fn jacobi_symmetric_eigenpairs(
    sym_mat: &[f64],
    m: usize,
    tol: f64,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Vec<f64>), LatentGeometryError> {
    if m == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = m.saturating_mul(m);
    if sym_mat.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: sym_mat.len(),
        });
    }
    if sym_mat.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if m == 1 {
        return Ok((vec![sym_mat[0]], vec![1.0]));
    }

    let mut a = vec![0.0f64; expected];
    let mut v = vec![0.0f64; expected];
    for i in 0..m {
        a[i * m + i] = sym_mat[i * m + i];
        v[i * m + i] = 1.0;
        for j in (i + 1)..m {
            let val = 0.5 * (sym_mat[i * m + j] + sym_mat[j * m + i]);
            a[i * m + j] = val;
            a[j * m + i] = val;
        }
    }

    let scale = a.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if scale == 0.0 {
        return Ok((vec![0.0; m], v));
    }
    let abs_tol = tol * scale;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= abs_tol {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let nkp = c * akp - s * akq;
                        let nkq = s * akp + c * akq;
                        a[k * m + p] = nkp;
                        a[p * m + k] = nkp;
                        a[k * m + q] = nkq;
                        a[q * m + k] = nkq;
                    }
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= abs_tol {
            break;
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        a[j * m + j]
            .partial_cmp(&a[i * m + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let evals: Vec<f64> = order.iter().map(|&i| a[i * m + i]).collect();
    let mut evecs = vec![0.0f64; expected];
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..m {
            evecs[r * m + new_col] = v[r * m + old_col];
        }
    }
    Ok((evals, evecs))
}

/// Pure-Rust symmetric Jacobi eigensolver returning eigenvalues of an `m x m` symmetric matrix.
/// Intended for small-to-medium Gram or covariance matrices (e.g. `m <= 512`).
pub fn jacobi_symmetric_eigenvalues(
    sym_mat: &[f64],
    m: usize,
    tol: f64,
    max_sweeps: usize,
) -> Result<Vec<f64>, LatentGeometryError> {
    if m == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = m.saturating_mul(m);
    if sym_mat.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: sym_mat.len(),
        });
    }
    if sym_mat.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if m == 1 {
        return Ok(vec![sym_mat[0]]);
    }

    let mut a = vec![0.0f64; expected];
    for i in 0..m {
        a[i * m + i] = sym_mat[i * m + i];
        for j in (i + 1)..m {
            let val = 0.5 * (sym_mat[i * m + j] + sym_mat[j * m + i]);
            a[i * m + j] = val;
            a[j * m + i] = val;
        }
    }

    let scale = a.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if scale == 0.0 {
        return Ok(vec![0.0; m]);
    }
    let abs_tol = tol * scale;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= abs_tol {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * m + p];
                    let akq = a[k * m + q];
                    let nkp = c * akp - s * akq;
                    let nkq = s * akp + c * akq;
                    a[k * m + p] = nkp;
                    a[p * m + k] = nkp;
                    a[k * m + q] = nkq;
                    a[q * m + k] = nkq;
                }
            }
        }
        if max_off <= abs_tol {
            break;
        }
    }

    let mut evals: Vec<f64> = (0..m).map(|i| a[i * m + i]).collect();
    evals.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    Ok(evals)
}

#[inline]
fn center_activations_f64(activations: &[f32], n_samples: usize, dim: usize) -> Vec<f64> {
    let mut means = vec![0.0f64; dim];
    for r in 0..n_samples {
        let row = &activations[r * dim..(r + 1) * dim];
        for (m, &v) in means.iter_mut().zip(row) {
            *m += v as f64;
        }
    }
    let inv_n = 1.0 / (n_samples as f64);
    for m in &mut means {
        *m *= inv_n;
    }
    let mut centered = vec![0.0f64; n_samples * dim];
    for r in 0..n_samples {
        let src = &activations[r * dim..(r + 1) * dim];
        let dst = &mut centered[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = (src[c] as f64) - means[c];
        }
    }
    centered
}

#[inline]
fn gram_from_f64(mat: &[f64], n_samples: usize, dim: usize) -> Vec<f64> {
    let mut gram = vec![0.0f64; n_samples * n_samples];
    for i in 0..n_samples {
        let ri = &mat[i * dim..(i + 1) * dim];
        for j in i..n_samples {
            let rj = &mat[j * dim..(j + 1) * dim];
            let mut dot = 0.0f64;
            for c in 0..dim {
                dot += ri[c] * rj[c];
            }
            gram[i * n_samples + j] = dot;
            gram[j * n_samples + i] = dot;
        }
    }
    gram
}

/// Deterministic SplitMix64 generator producing reproducible Rademacher `{-1.0, +1.0}` draws.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Modified Gram-Schmidt orthonormalization with two-pass reorthogonalization on columns
/// stored in row-major `[n_rows, n_cols]`, using a scale-relative drop threshold.
fn mgs_reorth_cols(q: &mut [f64], n_rows: usize, n_cols: usize) -> usize {
    let mut col_scale = 0.0f64;
    for j in 0..n_cols {
        let mut n2 = 0.0f64;
        for r in 0..n_rows {
            let v = q[r * n_cols + j];
            n2 += v * v;
        }
        let n = n2.sqrt();
        if n > col_scale {
            col_scale = n;
        }
    }
    if col_scale == 0.0 {
        return 0;
    }
    let drop_tol = 1e-12 * col_scale;
    let mut kept = 0usize;
    for j in 0..n_cols {
        for _pass in 0..2 {
            for i in 0..kept {
                let mut dot = 0.0f64;
                for r in 0..n_rows {
                    dot += q[r * n_cols + i] * q[r * n_cols + j];
                }
                for r in 0..n_rows {
                    q[r * n_cols + j] -= dot * q[r * n_cols + i];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..n_rows {
            let v = q[r * n_cols + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > drop_tol {
            let inv = 1.0 / norm;
            for r in 0..n_rows {
                q[r * n_cols + kept] = q[r * n_cols + j] * inv;
            }
            kept += 1;
        }
    }
    kept
}

/// Halko-Martinsson-Tropp Randomized SVD returning top `k` squared singular values
/// (covariance eigenvalues) of centered row-major `a` (`[n_samples, dim]`) in
/// `O(power_iters * n_samples * dim * (k + oversample))`.
pub fn randomized_svd_eigenvalues(
    a: &[f64],
    n_samples: usize,
    dim: usize,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> Result<Vec<f64>, LatentGeometryError> {
    if n_samples == 0 || dim == 0 || target_rank == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = n_samples.saturating_mul(dim);
    if a.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: a.len(),
        });
    }
    let max_k = n_samples.min(dim);
    let ell = (target_rank + oversample).min(max_k);
    let mut state = seed;

    // Initial sketch Y = A * Omega where Omega is [dim, ell] with deterministic Rademacher entries.
    let mut y = vec![0.0f64; n_samples * ell];
    let mut omega = vec![0.0f64; dim * ell];
    for v in &mut omega {
        *v = if (splitmix64_next(&mut state) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
    }
    for r in 0..n_samples {
        let a_row = &a[r * dim..(r + 1) * dim];
        let y_row = &mut y[r * ell..(r + 1) * ell];
        for c in 0..dim {
            let ac = a_row[c];
            let om_row = &omega[c * ell..(c + 1) * ell];
            for l in 0..ell {
                y_row[l] += ac * om_row[l];
            }
        }
    }
    let mut rank_q = mgs_reorth_cols(&mut y, n_samples, ell);
    if rank_q == 0 {
        return Err(LatentGeometryError::DegenerateInput);
    }

    // Power iterations Y = (A A^T)^q Y with reorthogonalization after each half-step.
    let mut z = vec![0.0f64; dim * ell];
    for _ in 0..power_iters {
        z.fill(0.0);
        for r in 0..n_samples {
            let a_row = &a[r * dim..(r + 1) * dim];
            let y_row = &y[r * ell..(r + 1) * ell];
            for c in 0..dim {
                let ac = a_row[c];
                let z_row = &mut z[c * ell..(c + 1) * ell];
                for l in 0..rank_q {
                    z_row[l] += ac * y_row[l];
                }
            }
        }
        rank_q = mgs_reorth_cols(&mut z, dim, ell);
        if rank_q == 0 {
            return Err(LatentGeometryError::DegenerateInput);
        }

        y.fill(0.0);
        for r in 0..n_samples {
            let a_row = &a[r * dim..(r + 1) * dim];
            let y_row = &mut y[r * ell..(r + 1) * ell];
            for c in 0..dim {
                let ac = a_row[c];
                let z_row = &z[c * ell..(c + 1) * ell];
                for l in 0..rank_q {
                    y_row[l] += ac * z_row[l];
                }
            }
        }
        rank_q = mgs_reorth_cols(&mut y, n_samples, ell);
        if rank_q == 0 {
            return Err(LatentGeometryError::DegenerateInput);
        }
    }

    // Project B = Q^T A (shape [rank_q, dim]), then solve small [rank_q, rank_q] B B^T via Jacobi.
    let mut b = vec![0.0f64; rank_q * dim];
    for r in 0..n_samples {
        let a_row = &a[r * dim..(r + 1) * dim];
        let y_row = &y[r * ell..(r + 1) * ell];
        for l in 0..rank_q {
            let yl = y_row[l];
            let b_row = &mut b[l * dim..(l + 1) * dim];
            for c in 0..dim {
                b_row[c] += yl * a_row[c];
            }
        }
    }
    let small_gram = gram_from_f64(&b, rank_q, dim);
    let mut evals = jacobi_symmetric_eigenvalues(&small_gram, rank_q, 1e-12, 64)?;
    for ev in &mut evals {
        *ev = ev.max(0.0);
    }
    evals.truncate(target_rank.min(rank_q));
    Ok(evals)
}

/// Configurable Randomized SVD effective-rank computation reporting `is_approx = true`
/// and `rsvd_tail_energy_ratio` so flat spectra are never underestimated silently.
pub fn effective_rank_from_activations_rsvd(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> Result<EffectiveRankReport, LatentGeometryError> {
    if n_samples == 0 || dim == 0 || target_rank == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    let centered = center_activations_f64(activations, n_samples, dim);
    let frob_sq: f64 = centered.iter().map(|&v| v * v).sum();
    if frob_sq <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let evals = randomized_svd_eigenvalues(
        &centered,
        n_samples,
        dim,
        target_rank,
        oversample,
        power_iters,
        seed,
    )?;
    let clamped: Vec<f64> = evals.into_iter().map(|e| e.max(0.0)).collect();
    let captured: f64 = clamped.iter().sum();
    let tail_ratio = ((frob_sq - captured).max(0.0)) / frob_sq;
    let mut rep = effective_rank_from_eigenvalues(&clamped)?;
    rep.ambient_rank = n_samples.min(dim);
    rep.utilization_ratio = rep.effective_rank / (rep.ambient_rank as f64);
    rep.is_approx = true;
    rep.rsvd_tail_energy_ratio = Some(tail_ratio);
    Ok(rep)
}

/// Computes spectral entropy and effective rank from row-major activations `[n_samples, dim]`.
/// Uses exact Jacobi EVD on the smaller of Gram (`n x n`) or covariance (`dim x dim`) when
/// `min(n_samples, dim) <= EXACT_JACOBI_THRESHOLD`, and automatically dispatches to
/// deterministic Randomized SVD (`k=64, oversample=16, power_iters=2`) above that threshold
/// while setting `is_approx = true` and `rsvd_tail_energy_ratio`.
pub fn effective_rank_from_activations(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
) -> Result<EffectiveRankReport, LatentGeometryError> {
    if n_samples == 0 || dim == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if n_samples.min(dim) > EXACT_JACOBI_THRESHOLD {
        return effective_rank_from_activations_rsvd(
            activations,
            n_samples,
            dim,
            64,
            16,
            2,
            0x5EED_CAFE_BA5E_1234,
        );
    }

    let centered = center_activations_f64(activations, n_samples, dim);
    let evals = if n_samples <= dim {
        let gram = gram_from_f64(&centered, n_samples, dim);
        jacobi_symmetric_eigenvalues(&gram, n_samples, 1e-12, 64)?
    } else {
        let mut cov = vec![0.0f64; dim * dim];
        for r in 0..n_samples {
            let row = &centered[r * dim..(r + 1) * dim];
            for i in 0..dim {
                let ri = row[i];
                for j in i..dim {
                    cov[i * dim + j] += ri * row[j];
                }
            }
        }
        for i in 0..dim {
            for j in (i + 1)..dim {
                cov[j * dim + i] = cov[i * dim + j];
            }
        }
        jacobi_symmetric_eigenvalues(&cov, dim, 1e-12, 64)?
    };

    let clamped: Vec<f64> = evals.into_iter().map(|e| e.max(0.0)).collect();
    effective_rank_from_eigenvalues(&clamped)
}

/// Fast diagonalization-free spectral rank proxies satisfying
/// `1 <= stable_rank <= renyi2_rank <= d_eff <= rank(A)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastSpectralRankReport {
    pub stable_rank: f64,
    pub renyi2_rank: f64,
    pub frobenius_sq: f64,
    pub spectral_norm_sq: f64,
    /// True when `renyi2_rank` used the stochastic Hutchinson Rademacher estimator.
    pub is_approx: bool,
    /// Sample standard error of the Hutchinson `Tr(G^2)` estimate (`None` when exact).
    pub renyi2_std_err: Option<f64>,
}

/// Computes `stable_rank = ||A||_F^2 / ||A||_2^2` (via deterministic power iteration) and
/// `renyi2_rank = (Tr G)^2 / Tr(G^2)` (exact on the smaller of Gram or covariance, or via
/// Rademacher sketch when `n_samples.min(dim) > EXACT_JACOBI_THRESHOLD`).
pub fn fast_spectral_ranks(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
    power_iters: usize,
    sketch_probes: usize,
    seed: u64,
) -> Result<FastSpectralRankReport, LatentGeometryError> {
    if n_samples == 0 || dim == 0 || power_iters == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    let a = center_activations_f64(activations, n_samples, dim);
    let frob_sq: f64 = a.iter().map(|&v| v * v).sum();
    if frob_sq <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }

    // Power iteration for largest singular value squared ||A||_2^2.
    let mut state = seed;
    let mut v: Vec<f64> = (0..dim)
        .map(|_| {
            if (splitmix64_next(&mut state) & 1) == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let v0_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= v0_norm;
    }
    let mut u = vec![0.0f64; n_samples];
    let mut sigma_sq = 0.0f64;
    for _ in 0..power_iters {
        u.fill(0.0);
        for r in 0..n_samples {
            let row = &a[r * dim..(r + 1) * dim];
            let mut s = 0.0f64;
            for c in 0..dim {
                s += row[c] * v[c];
            }
            u[r] = s;
        }
        v.fill(0.0);
        for r in 0..n_samples {
            let row = &a[r * dim..(r + 1) * dim];
            let ur = u[r];
            for c in 0..dim {
                v[c] += ur * row[c];
            }
        }
        let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vn <= 0.0 {
            return Err(LatentGeometryError::DegenerateInput);
        }
        sigma_sq = vn;
        let inv = 1.0 / vn;
        for x in &mut v {
            *x *= inv;
        }
    }
    let stable_rank = (frob_sq / sigma_sq).max(1.0);

    // Renyi-2 rank = (Tr G)^2 / Tr(G^2). Note Tr(G) == ||A||_F^2.
    let (tr_g2, is_approx, renyi2_std_err) = if n_samples.min(dim) <= EXACT_JACOBI_THRESHOLD {
        let exact = if n_samples <= dim {
            let g = gram_from_f64(&a, n_samples, dim);
            g.iter().map(|&x| x * x).sum::<f64>()
        } else {
            let mut cov = vec![0.0f64; dim * dim];
            for r in 0..n_samples {
                let row = &a[r * dim..(r + 1) * dim];
                for i in 0..dim {
                    let ri = row[i];
                    for j in i..dim {
                        cov[i * dim + j] += ri * row[j];
                    }
                }
            }
            let mut s = 0.0f64;
            for i in 0..dim {
                let d = cov[i * dim + i];
                s += d * d;
                for j in (i + 1)..dim {
                    let o = cov[i * dim + j];
                    s += 2.0 * o * o;
                }
            }
            s
        };
        (exact, false, None)
    } else {
        // Hutchinson Rademacher estimator: E[||A^T A w||_2^2] == Tr((A^T A)^2).
        let probes = sketch_probes.max(1);
        let mut samples = Vec::with_capacity(probes);
        let mut w = vec![0.0f64; dim];
        let mut aw = vec![0.0f64; n_samples];
        let mut ataw = vec![0.0f64; dim];
        for _ in 0..probes {
            for x in &mut w {
                *x = if (splitmix64_next(&mut state) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
            }
            for r in 0..n_samples {
                let row = &a[r * dim..(r + 1) * dim];
                let mut s = 0.0f64;
                for c in 0..dim {
                    s += row[c] * w[c];
                }
                aw[r] = s;
            }
            ataw.fill(0.0);
            for r in 0..n_samples {
                let row = &a[r * dim..(r + 1) * dim];
                let ar = aw[r];
                for c in 0..dim {
                    ataw[c] += ar * row[c];
                }
            }
            samples.push(ataw.iter().map(|&x| x * x).sum::<f64>());
        }
        let mean = samples.iter().sum::<f64>() / (probes as f64);
        let se = if probes >= 2 {
            let var = samples
                .iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>()
                / ((probes - 1) as f64);
            Some((var / (probes as f64)).sqrt())
        } else {
            None
        };
        (mean, true, se)
    };

    let renyi2_rank = if tr_g2 > 0.0 {
        ((frob_sq * frob_sq) / tr_g2).max(1.0)
    } else {
        1.0
    };

    Ok(FastSpectralRankReport {
        stable_rank,
        renyi2_rank,
        frobenius_sq: frob_sq,
        spectral_norm_sq: sigma_sq,
        is_approx,
        renyi2_std_err,
    })
}

/// Computes pairwise Euclidean distance matrix (`n x n`, row-major) over `[n, dim]` rows.
pub fn pairwise_euclidean_distances(
    points: &[f32],
    n_samples: usize,
    dim: usize,
) -> Result<Vec<f64>, LatentGeometryError> {
    if n_samples == 0 || dim == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = n_samples.saturating_mul(dim);
    if points.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: points.len(),
        });
    }
    let mut dists = vec![0.0f64; n_samples * n_samples];
    for i in 0..n_samples {
        let ri = &points[i * dim..(i + 1) * dim];
        for j in (i + 1)..n_samples {
            let rj = &points[j * dim..(j + 1) * dim];
            let mut sq = 0.0f64;
            for c in 0..dim {
                let d = (ri[c] as f64) - (rj[c] as f64);
                sq += d * d;
            }
            let dist = sq.sqrt();
            dists[i * n_samples + j] = dist;
            dists[j * n_samples + i] = dist;
        }
    }
    Ok(dists)
}

/// Computes exact top-k nearest-neighbor recall comparing two `n x n` distance matrices.
pub fn knn_recall_at_k(
    ref_dists: &[f64],
    cand_dists: &[f64],
    n_samples: usize,
    k: usize,
) -> Result<f64, LatentGeometryError> {
    if n_samples < 2 || k == 0 || k >= n_samples {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    if ref_dists.len() != expected || cand_dists.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: ref_dists.len().max(cand_dists.len()),
        });
    }

    let top_k = |mat: &[f64], i: usize| -> Vec<usize> {
        let row = &mat[i * n_samples..(i + 1) * n_samples];
        let mut nbrs: Vec<(usize, f64)> = (0..n_samples)
            .filter(|&j| j != i)
            .map(|j| (j, row[j]))
            .collect();
        nbrs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        nbrs.truncate(k);
        nbrs.into_iter().map(|(j, _)| j).collect()
    };

    let mut total_hits = 0usize;
    for i in 0..n_samples {
        let r_set = top_k(ref_dists, i);
        let c_set = top_k(cand_dists, i);
        for idx in &c_set {
            if r_set.contains(idx) {
                total_hits += 1;
            }
        }
    }
    Ok((total_hits as f64) / ((n_samples * k) as f64))
}

/// Distortion metrics for one geometric quantization codec at a given bit budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateDistortionPoint {
    pub codec: &'static str,
    pub bits_per_weight: f64,
    pub mean_cosine: f64,
    pub relative_distance_error: f64,
    pub knn_recall: f64,
}

/// Evaluates `E8Dp4aPair128` (`2.25`), `Clifford4Dp4aPair128` (`4.25`), `TurboQuantBlock64` (`4.50`),
/// and `KvQ8Block64` (`8.50`) on `[n_samples, dim]` activations (`dim % 128 == 0`), optionally
/// preconditioning rows with `DyadicWalshVersor`.
pub fn rate_distortion_profile(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
    knn_k: usize,
    apply_walsh: bool,
    walsh_seed: u64,
) -> Result<Vec<RateDistortionPoint>, LatentGeometryError> {
    if n_samples < 2 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    if dim == 0 || !dim.is_multiple_of(128) {
        return Err(LatentGeometryError::InvalidQuantDim { dim });
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if knn_k == 0 || knn_k >= n_samples {
        return Err(LatentGeometryError::InvalidParameter);
    }

    let mut work = activations.to_vec();
    if apply_walsh {
        let versor = DyadicWalshVersor::new(dim, walsh_seed);
        for r in 0..n_samples {
            versor.apply_in_place(&mut work[r * dim..(r + 1) * dim]);
        }
    }

    let ref_dists = pairwise_euclidean_distances(&work, n_samples, dim)?;
    let ref_dist_norm = ref_dists.iter().map(|d| d * d).sum::<f64>().sqrt();
    if ref_dist_norm <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }

    let eval_codec = |codec: &'static str,
                      bits_per_weight: f64,
                      roundtrip: &dyn Fn(&[f32], &mut [f32])|
     -> Result<RateDistortionPoint, LatentGeometryError> {
        let mut recon = vec![0.0f32; expected];
        let mut cos_sum = 0.0f64;
        for r in 0..n_samples {
            let src = &work[r * dim..(r + 1) * dim];
            let dst = &mut recon[r * dim..(r + 1) * dim];
            roundtrip(src, dst);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for c in 0..dim {
                let a = src[c] as f64;
                let b = dst[c] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let denom = (na * nb).sqrt();
            if denom > 0.0 {
                cos_sum += dot / denom;
            }
        }
        let q_dists = pairwise_euclidean_distances(&recon, n_samples, dim)?;
        let diff_norm = ref_dists
            .iter()
            .zip(&q_dists)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let recall = knn_recall_at_k(&ref_dists, &q_dists, n_samples, knn_k)?;
        Ok(RateDistortionPoint {
            codec,
            bits_per_weight,
            mean_cosine: cos_sum / (n_samples as f64),
            relative_distance_error: diff_norm / ref_dist_norm,
            knn_recall: recall,
        })
    };

    let rt_e8 = |src: &[f32], dst: &mut [f32]| {
        let mut blk_in = [0.0f32; 128];
        let mut blk_out = [0.0f32; 128];
        for off in (0..src.len()).step_by(128) {
            blk_in.copy_from_slice(&src[off..off + 128]);
            E8Dp4aPair128::pack_128_refined(&blk_in).unpack_128(&mut blk_out);
            dst[off..off + 128].copy_from_slice(&blk_out);
        }
    };
    let rt_c4 = |src: &[f32], dst: &mut [f32]| {
        let mut blk_in = [0.0f32; 128];
        let mut blk_out = [0.0f32; 128];
        for off in (0..src.len()).step_by(128) {
            blk_in.copy_from_slice(&src[off..off + 128]);
            Clifford4Dp4aPair128::pack_128_refined(&blk_in).unpack_128(&mut blk_out);
            dst[off..off + 128].copy_from_slice(&blk_out);
        }
    };
    let rt_tq64 = |src: &[f32], dst: &mut [f32]| {
        let mut blk_in = [0.0f32; 64];
        let mut blk_out = [0.0f32; 64];
        for off in (0..src.len()).step_by(64) {
            blk_in.copy_from_slice(&src[off..off + 64]);
            TurboQuantBlock64::pack_64(&blk_in).unpack_64(&mut blk_out);
            dst[off..off + 64].copy_from_slice(&blk_out);
        }
    };
    let rt_kvq8 = |src: &[f32], dst: &mut [f32]| {
        let mut blk_in = [0.0f32; 64];
        let mut blk_out = [0.0f32; 64];
        for off in (0..src.len()).step_by(64) {
            blk_in.copy_from_slice(&src[off..off + 64]);
            KvQ8Block64::pack_64(&blk_in).unpack_64(&mut blk_out);
            dst[off..off + 64].copy_from_slice(&blk_out);
        }
    };

    Ok(vec![
        eval_codec("E8Dp4aPair128", 2.25, &rt_e8)?,
        eval_codec("Clifford4Dp4aPair128", 4.25, &rt_c4)?,
        eval_codec("TurboQuantBlock64", 4.50, &rt_tq64)?,
        eval_codec("KvQ8Block64", 8.50, &rt_kvq8)?,
    ])
}

/// Computes Linear Centered Kernel Alignment (Kornblith et al., 2019) between two
/// activation matrices `[n_samples, dim_a]` and `[n_samples, dim_b]` (`dim_a != dim_b` allowed).
/// Invariant to orthogonal rotations and isotropic scaling.
pub fn linear_cka(
    x: &[f32],
    y: &[f32],
    n_samples: usize,
    dim_a: usize,
    dim_b: usize,
) -> Result<f64, LatentGeometryError> {
    if n_samples < 2 || dim_a == 0 || dim_b == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    if x.len() != n_samples.saturating_mul(dim_a) {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: n_samples * dim_a,
            got: x.len(),
        });
    }
    if y.len() != n_samples.saturating_mul(dim_b) {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: n_samples * dim_b,
            got: y.len(),
        });
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    let build_centered_gram = |mat: &[f32], dim: usize| -> Vec<f64> {
        let mut means = vec![0.0f64; dim];
        for r in 0..n_samples {
            let row = &mat[r * dim..(r + 1) * dim];
            for (m, &v) in means.iter_mut().zip(row) {
                *m += v as f64;
            }
        }
        let inv_n = 1.0 / (n_samples as f64);
        for m in &mut means {
            *m *= inv_n;
        }
        let mut c = vec![0.0f64; n_samples * dim];
        for r in 0..n_samples {
            let src = &mat[r * dim..(r + 1) * dim];
            let dst = &mut c[r * dim..(r + 1) * dim];
            for col in 0..dim {
                dst[col] = (src[col] as f64) - means[col];
            }
        }
        let mut gram = vec![0.0f64; n_samples * n_samples];
        for i in 0..n_samples {
            let ri = &c[i * dim..(i + 1) * dim];
            for j in i..n_samples {
                let rj = &c[j * dim..(j + 1) * dim];
                let mut dot = 0.0f64;
                for col in 0..dim {
                    dot += ri[col] * rj[col];
                }
                gram[i * n_samples + j] = dot;
                gram[j * n_samples + i] = dot;
            }
        }
        gram
    };

    let k = build_centered_gram(x, dim_a);
    let l = build_centered_gram(y, dim_b);

    let mut kl = 0.0f64;
    let mut kk = 0.0f64;
    let mut ll = 0.0f64;
    for i in 0..(n_samples * n_samples) {
        kl += k[i] * l[i];
        kk += k[i] * k[i];
        ll += l[i] * l[i];
    }
    let denom = (kk * ll).sqrt();
    if denom <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    Ok((kl / denom).clamp(0.0, 1.0))
}

/// Unbiased Linear CKA using the Song et al. (2012) / Lange et al. (2023) `HSIC_1` estimator
/// over hollow Gram matrices (`diag = 0`, requires `n_samples >= 4`).
/// Eliminates the finite-sample `D >> N` upward bias of classical biased CKA.
/// Not clamped to `[0, 1]` so independent null controls remain centered around `0.0`.
pub fn linear_cka_unbiased(
    x: &[f32],
    y: &[f32],
    n_samples: usize,
    dim_a: usize,
    dim_b: usize,
) -> Result<f64, LatentGeometryError> {
    if n_samples < 4 || dim_a == 0 || dim_b == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    if x.len() != n_samples.saturating_mul(dim_a) {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: n_samples * dim_a,
            got: x.len(),
        });
    }
    if y.len() != n_samples.saturating_mul(dim_b) {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: n_samples * dim_b,
            got: y.len(),
        });
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    let xc = center_activations_f64(x, n_samples, dim_a);
    let yc = center_activations_f64(y, n_samples, dim_b);
    let mut k = gram_from_f64(&xc, n_samples, dim_a);
    let mut l = gram_from_f64(&yc, n_samples, dim_b);
    for i in 0..n_samples {
        k[i * n_samples + i] = 0.0;
        l[i * n_samples + i] = 0.0;
    }

    let hsic1 = |a: &[f64], b: &[f64]| -> f64 {
        let nf = n_samples as f64;
        let mut tr_ab = 0.0f64;
        let mut row_a = vec![0.0f64; n_samples];
        let mut row_b = vec![0.0f64; n_samples];
        for i in 0..n_samples {
            let mut sa = 0.0f64;
            let mut sb = 0.0f64;
            let base = i * n_samples;
            for j in 0..n_samples {
                let aij = a[base + j];
                let bij = b[base + j];
                tr_ab += aij * bij;
                sa += aij;
                sb += bij;
            }
            row_a[i] = sa;
            row_b[i] = sb;
        }
        let sum_a: f64 = row_a.iter().sum();
        let sum_b: f64 = row_b.iter().sum();
        let one_ab_one: f64 = row_a.iter().zip(&row_b).map(|(&sa, &sb)| sa * sb).sum();
        let term2 = (sum_a * sum_b) / ((nf - 1.0) * (nf - 2.0));
        let term3 = (2.0 * one_ab_one) / (nf - 2.0);
        (tr_ab + term2 - term3) / (nf * (nf - 3.0))
    };

    let h_kl = hsic1(&k, &l);
    let h_kk = hsic1(&k, &k);
    let h_ll = hsic1(&l, &l);
    if h_kk <= 0.0 || h_ll <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    Ok(h_kl / (h_kk * h_ll).sqrt())
}

/// Computes Pearson correlation between the strict upper triangles of two `n x n` distance matrices.
pub fn distance_matrix_correlation(
    d1: &[f64],
    d2: &[f64],
    n_samples: usize,
) -> Result<f64, LatentGeometryError> {
    if n_samples < 3 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    if d1.len() != expected || d2.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: d1.len().max(d2.len()),
        });
    }
    let count = (n_samples * (n_samples - 1)) / 2;
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let a = d1[i * n_samples + j];
            let b = d2[i * n_samples + j];
            if !a.is_finite() || !b.is_finite() {
                return Err(LatentGeometryError::NonFiniteInput);
            }
            sum1 += a;
            sum2 += b;
        }
    }
    let m1 = sum1 / (count as f64);
    let m2 = sum2 / (count as f64);
    let mut num = 0.0f64;
    let mut v1 = 0.0f64;
    let mut v2 = 0.0f64;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let a = d1[i * n_samples + j] - m1;
            let b = d2[i * n_samples + j] - m2;
            num += a * b;
            v1 += a * a;
            v2 += b * b;
        }
    }
    let denom = (v1 * v2).sqrt();
    if denom <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    Ok(num / denom)
}

/// Gromov four-point hyperbolicity report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GromovHyperbolicityReport {
    /// Maximum four-point excess `0.5 * (s3 - s2)` across evaluated quadruples.
    pub delta_max: f64,
    /// Metric diameter `max_{i,j} d(i, j)`.
    pub diameter: f64,
    /// Scale-invariant relative hyperbolicity `2 * delta_max / diameter` (`0.0` = exact tree).
    pub delta_relative: f64,
    /// Number of quadruples evaluated.
    pub num_quadruples: usize,
    /// True when random quadruple sampling was used (`delta_max` is then a lower-bound estimate).
    pub sampled: bool,
}

/// Evaluates Gromov's four-point delta-hyperbolicity condition on an `n x n` distance matrix.
/// Computes all `C(n, 4)` quadruples exhaustively when `C(n, 4) <= max_quadruples`, or draws
/// `max_quadruples` deterministic pseudo-random quadruples (SplitMix64) otherwise.
pub fn gromov_delta_hyperbolicity(
    dists: &[f64],
    n_samples: usize,
    max_quadruples: usize,
    seed: u64,
) -> Result<GromovHyperbolicityReport, LatentGeometryError> {
    if n_samples < 4 || max_quadruples == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    if dists.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: dists.len(),
        });
    }
    let mut diam = 0.0f64;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let d = dists[i * n_samples + j];
            if !d.is_finite() || d < 0.0 {
                return Err(LatentGeometryError::NonFiniteInput);
            }
            if d > diam {
                diam = d;
            }
        }
    }
    if diam <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }

    let four_pt = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let mut s = [
            dists[a * n_samples + b] + dists[c * n_samples + d],
            dists[a * n_samples + c] + dists[b * n_samples + d],
            dists[a * n_samples + d] + dists[b * n_samples + c],
        ];
        s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        0.5 * (s[2] - s[1])
    };

    // Exact binomial check without overflow.
    let total_quads = (n_samples as u128)
        * ((n_samples - 1) as u128)
        * ((n_samples - 2) as u128)
        * ((n_samples - 3) as u128)
        / 24;

    let mut delta_max = 0.0f64;
    let mut count = 0usize;
    let sampled = total_quads > (max_quadruples as u128);

    if !sampled {
        for a in 0..n_samples {
            for b in (a + 1)..n_samples {
                for c in (b + 1)..n_samples {
                    for d in (c + 1)..n_samples {
                        let val = four_pt(a, b, c, d);
                        if val > delta_max {
                            delta_max = val;
                        }
                        count += 1;
                    }
                }
            }
        }
    } else {
        let mut state = seed;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let n_u64 = n_samples as u64;
        for _ in 0..max_quadruples {
            let mut q = [0usize; 4];
            let mut filled = 0usize;
            while filled < 4 {
                let cand = (next_u64() % n_u64) as usize;
                if !q[..filled].contains(&cand) {
                    q[filled] = cand;
                    filled += 1;
                }
            }
            let val = four_pt(q[0], q[1], q[2], q[3]);
            if val > delta_max {
                delta_max = val;
            }
            count += 1;
        }
    }

    Ok(GromovHyperbolicityReport {
        delta_max,
        diameter: diam,
        delta_relative: (2.0 * delta_max) / diam,
        num_quadruples: count,
        sampled,
    })
}

/// Explicit heuristic thresholds for `analyze_layer_trajectory_with_config`.
/// These are caller-chosen decision thresholds, not universal mathematical constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajectoryConfig {
    pub vel_tol: f64,
    pub patience: usize,
    pub angle_tol: f64,
}

impl Default for TrajectoryConfig {
    fn default() -> Self {
        Self {
            vel_tol: 0.25,
            patience: 2,
            angle_tol: 0.35,
        }
    }
}

/// Summary of layer-wise attractor convergence and topological shortcut candidates.
#[derive(Debug, Clone)]
pub struct LayerAttractorReport {
    pub fisher_velocities: Vec<f64>,
    pub turning_angles: Vec<Option<f64>>,
    /// First transition index `l` where `patience` consecutive velocities stay `< vel_tol`.
    pub early_exit_layer: Option<usize>,
    /// Inclusive `(start_turn_idx, end_turn_idx)` spans where `|turning_angle| < angle_tol`
    /// (corresponding to nearly geodesic blocks over layers `start..=end+2`).
    pub low_curvature_spans: Vec<(usize, usize)>,
    /// Transition indices sorted descending by `v_FR(l) * (1.0 + |turning_angle|)` for precision routing.
    pub precision_priority: Vec<(usize, f64)>,
}

/// Analyzes a layer-depth `FisherTrajectory64` using explicit `TrajectoryConfig` thresholds.
pub fn analyze_layer_trajectory_with_config(
    traj: &FisherTrajectory64,
    config: &TrajectoryConfig,
) -> LayerAttractorReport {
    analyze_layer_trajectory(traj, config.vel_tol, config.patience, config.angle_tol)
}

/// Analyzes a layer-depth `FisherTrajectory64` for early exits, low-curvature fusion blocks,
/// and adaptive precision routing priorities.
pub fn analyze_layer_trajectory(
    traj: &FisherTrajectory64,
    vel_tol: f64,
    patience: usize,
    angle_tol: f64,
) -> LayerAttractorReport {
    let velocities = traj.fisher_velocities();
    let turning_angles = traj.turning_angles();

    let early_exit_layer = if patience > 0 && velocities.len() >= patience {
        let mut run = 0usize;
        let mut found = None;
        for (i, &v) in velocities.iter().enumerate() {
            if v < vel_tol {
                run += 1;
                if run >= patience {
                    found = Some(i + 1 - patience);
                    break;
                }
            } else {
                run = 0;
            }
        }
        found
    } else {
        None
    };

    let mut low_curvature_spans = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (i, &ang) in turning_angles.iter().enumerate() {
        let is_low = ang.is_some_and(|a| a.abs() < angle_tol);
        match (is_low, cur_start) {
            (true, None) => cur_start = Some(i),
            (false, Some(s)) => {
                low_curvature_spans.push((s, i - 1));
                cur_start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = cur_start {
        low_curvature_spans.push((s, turning_angles.len() - 1));
    }

    let mut precision_priority: Vec<(usize, f64)> = velocities
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            // Associate each transition `i` with adjacent turning angle if present.
            let turn_mag = if i > 0 {
                turning_angles
                    .get(i - 1)
                    .and_then(|&a| a)
                    .map(f64::abs)
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            (i, v * (1.0 + turn_mag))
        })
        .collect();
    precision_priority.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    LayerAttractorReport {
        fisher_velocities: velocities,
        turning_angles,
        early_exit_layer,
        low_curvature_spans,
        precision_priority,
    }
}

/// Squared Bures-Wasserstein distance between two symmetric PSD matrices `a` and `b` (`m x m`):
/// `Tr(A) + Tr(B) - 2 Tr((A^{1/2} B A^{1/2})^{1/2})`.
/// Works cleanly on rank-deficient PSD matrices such as trace-normalized Gram matrices.
pub fn bures_wasserstein_distance_sq(
    a: &[f64],
    b: &[f64],
    m: usize,
) -> Result<f64, LatentGeometryError> {
    if m == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = m.saturating_mul(m);
    if a.len() != expected || b.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: a.len().max(b.len()),
        });
    }
    let (evals_a, vecs_a) = jacobi_symmetric_eigenpairs(a, m, 1e-12, 64)?;
    let scale_a = evals_a.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let tol_a = 1e-10 * scale_a.max(f64::EPSILON);
    let mut sqrt_ea = vec![0.0f64; m];
    for i in 0..m {
        if evals_a[i] < -tol_a {
            return Err(LatentGeometryError::NonPsdMatrix);
        }
        sqrt_ea[i] = evals_a[i].max(0.0).sqrt();
    }

    // Build A^{1/2} = V * diag(sqrt(lambda)) * V^T.
    let mut a_sqrt = vec![0.0f64; expected];
    for i in 0..m {
        for j in i..m {
            let mut s = 0.0f64;
            for k in 0..m {
                s += vecs_a[i * m + k] * sqrt_ea[k] * vecs_a[j * m + k];
            }
            a_sqrt[i * m + j] = s;
            a_sqrt[j * m + i] = s;
        }
    }

    // Verify B is PSD (via symmetric eigenvalues) before forming A^{1/2} B A^{1/2}.
    let evals_b = jacobi_symmetric_eigenvalues(b, m, 1e-12, 64)?;
    let scale_b = evals_b.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let tol_b = 1e-10 * scale_b.max(f64::EPSILON);
    if evals_b.iter().any(|&e| e < -tol_b) {
        return Err(LatentGeometryError::NonPsdMatrix);
    }

    // tmp = A^{1/2} * B, mid = 0.5 * (tmp * A^{1/2} + (tmp * A^{1/2})^T).
    let mut tmp = vec![0.0f64; expected];
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0f64;
            for k in 0..m {
                s += a_sqrt[i * m + k] * b[k * m + j];
            }
            tmp[i * m + j] = s;
        }
    }
    let mut mid_raw = vec![0.0f64; expected];
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0f64;
            for k in 0..m {
                s += tmp[i * m + k] * a_sqrt[k * m + j];
            }
            mid_raw[i * m + j] = s;
        }
    }
    let mut mid = vec![0.0f64; expected];
    for i in 0..m {
        mid[i * m + i] = mid_raw[i * m + i];
        for j in (i + 1)..m {
            let sym = 0.5 * (mid_raw[i * m + j] + mid_raw[j * m + i]);
            mid[i * m + j] = sym;
            mid[j * m + i] = sym;
        }
    }

    let evals_mid = jacobi_symmetric_eigenvalues(&mid, m, 1e-12, 64)?;
    let scale_mid = evals_mid.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let tol_mid = 1e-10 * scale_mid.max(f64::EPSILON);
    // Discard null-mode rounding dust (O(m * eps_mach)) before sqrt so sqrt(1e-16) = 1e-8
    // cannot accumulate across rank-deficient null spaces to exceed 0.5 * (Tr(A) + Tr(B)).
    let null_eig_floor = (m as f64) * 64.0 * f64::EPSILON * scale_mid;
    let mut tr_sqrt = 0.0f64;
    for &e in &evals_mid {
        if e < -tol_mid {
            return Err(LatentGeometryError::NonPsdMatrix);
        }
        if e > null_eig_floor {
            tr_sqrt += e.sqrt();
        }
    }
    let tr_a: f64 = (0..m).map(|i| a[i * m + i]).sum();
    let tr_b: f64 = (0..m).map(|i| b[i * m + i]).sum();
    let d_sq_raw = tr_a + tr_b - 2.0 * tr_sqrt;
    let trace_scale = (tr_a + tr_b).abs().max(f64::EPSILON);
    let bw_tol = (m as f64) * 1e-8 * trace_scale;
    if d_sq_raw < -bw_tol {
        return Err(LatentGeometryError::NonPsdMatrix);
    }
    Ok(d_sq_raw.max(0.0))
}

/// Separation report distinguishing 1D sink/bias dominance from true semantic rank collapse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttractorSplitReport {
    /// Mean cosine alignment of tokens/prompts to the layer mean vector `h_bar`.
    pub mean_cosine_alignment: f64,
    /// Variance share of the dominant uncentered mode `sigma_1^2 / sum_j sigma_j^2`.
    pub top_mode_ratio: f64,
    /// Effective rank of raw (uncentered) activations.
    pub d_eff_raw: f64,
    /// Effective rank after mean-centering (`h_i - h_bar`).
    pub d_eff_centered: f64,
    /// Effective rank after dropping the top centered mode `lambda_1` (deflated residual rank).
    pub d_eff_deflated: f64,
}

/// Computes rotation-, permutation-, and scale-invariant attractor split metrics on `[n_samples, dim]`.
pub fn layer_attractor_split(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
) -> Result<AttractorSplitReport, LatentGeometryError> {
    if n_samples < 3 || dim == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    let mut mean = vec![0.0f64; dim];
    let mut raw_f64 = vec![0.0f64; expected];
    for r in 0..n_samples {
        for c in 0..dim {
            let v = activations[r * dim + c] as f64;
            raw_f64[r * dim + c] = v;
            mean[c] += v;
        }
    }
    let inv_n = 1.0 / (n_samples as f64);
    for m in &mut mean {
        *m *= inv_n;
    }
    let mean_norm = mean.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let mut align_sum = 0.0f64;
    if mean_norm > 0.0 {
        for r in 0..n_samples {
            let row = &raw_f64[r * dim..(r + 1) * dim];
            let mut dot = 0.0f64;
            let mut rn2 = 0.0f64;
            for c in 0..dim {
                dot += row[c] * mean[c];
                rn2 += row[c] * row[c];
            }
            let rn = rn2.sqrt();
            if rn > 0.0 {
                align_sum += dot / (rn * mean_norm);
            }
        }
    }
    let mean_cosine_alignment = align_sum * inv_n;

    let raw_evals = if n_samples.min(dim) > EXACT_JACOBI_THRESHOLD {
        randomized_svd_eigenvalues(&raw_f64, n_samples, dim, 64, 16, 2, 0xA11_CE01)?
    } else {
        let g = gram_from_f64(&raw_f64, n_samples, dim);
        jacobi_symmetric_eigenvalues(&g, n_samples, 1e-12, 64)?
    };
    let raw_clamped: Vec<f64> = raw_evals.into_iter().map(|e| e.max(0.0)).collect();
    let raw_sum: f64 = raw_clamped.iter().sum();
    if raw_sum <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let top_mode_ratio = raw_clamped[0] / raw_sum;
    let d_eff_raw = effective_rank_from_eigenvalues(&raw_clamped)?.effective_rank;

    let centered = center_activations_f64(activations, n_samples, dim);
    let c_evals = if n_samples.min(dim) > EXACT_JACOBI_THRESHOLD {
        randomized_svd_eigenvalues(&centered, n_samples, dim, 64, 16, 2, 0xA11_CE02)?
    } else {
        let g = gram_from_f64(&centered, n_samples, dim);
        jacobi_symmetric_eigenvalues(&g, n_samples, 1e-12, 64)?
    };
    let c_clamped: Vec<f64> = c_evals.into_iter().map(|e| e.max(0.0)).collect();
    let d_eff_centered = effective_rank_from_eigenvalues(&c_clamped)?.effective_rank;
    let tail_sum: f64 = if c_clamped.len() >= 2 {
        c_clamped[1..].iter().sum()
    } else {
        0.0
    };
    let d_eff_deflated = if c_clamped.len() >= 2 && tail_sum > c_clamped[0] * 1e-12 {
        effective_rank_from_eigenvalues(&c_clamped[1..])?.effective_rank
    } else {
        0.0
    };

    Ok(AttractorSplitReport {
        mean_cosine_alignment,
        top_mode_ratio,
        d_eff_raw,
        d_eff_centered,
        d_eff_deflated,
    })
}

/// Helper returning row-normalized `f64` vectors (`[n_samples, dim]`), optionally mean-centered first.
fn normalize_rows_f64(mat: &[f32], n_samples: usize, dim: usize, centered: bool) -> Vec<f64> {
    let mut work = if centered {
        center_activations_f64(mat, n_samples, dim)
    } else {
        mat.iter().map(|&v| v as f64).collect()
    };
    for r in 0..n_samples {
        let row = &mut work[r * dim..(r + 1) * dim];
        let norm = row.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for v in row {
                *v *= inv;
            }
        }
    }
    work
}

/// Stable great-circle angle `2 * atan2(||u - v||, ||u + v||)` between unit vectors on `S^{D-1}`.
/// Avoids `arccos(1 - eps) ~ sqrt(2 eps)` cancellation under high cosine alignment (cone anisotropy).
#[inline]
fn stable_unit_angle(u: &[f64], v: &[f64]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut sum_sq = 0.0f64;
    for (&a, &b) in u.iter().zip(v) {
        let d = a - b;
        let s = a + b;
        diff_sq += d * d;
        sum_sq += s * s;
    }
    2.0 * diff_sq.sqrt().atan2(sum_sq.sqrt())
}

/// Pairwise stable angular distance matrix on `S^{D-1}`, optionally mean-centered first.
fn pairwise_angular_distances(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
    centered: bool,
) -> Vec<f64> {
    let u = normalize_rows_f64(activations, n_samples, dim, centered);
    let mut dists = vec![0.0f64; n_samples * n_samples];
    for i in 0..n_samples {
        let ri = &u[i * dim..(i + 1) * dim];
        for j in (i + 1)..n_samples {
            let rj = &u[j * dim..(j + 1) * dim];
            let th = stable_unit_angle(ri, rj);
            dists[i * n_samples + j] = th;
            dists[j * n_samples + i] = th;
        }
    }
    dists
}

/// Computes discrete Lyapunov-like angular contraction rate between layers `h_curr` and `h_next`:
/// `lambda = E[ln(theta_{l+1}(i, j) / theta_l(i, j))]` using angular distance on `S^{D-1}`.
/// When `centered = true`, subtracts each layer's mean vector before normalizing to separate
/// semantic contraction from mean-shift / cone anisotropy.
pub fn local_contraction_rate_with_options(
    h_curr: &[f32],
    h_next: &[f32],
    n_samples: usize,
    dim: usize,
    centered: bool,
) -> Result<f64, LatentGeometryError> {
    if n_samples < 2 || dim == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(dim);
    if h_curr.len() != expected || h_next.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: h_curr.len().max(h_next.len()),
        });
    }

    let u0 = normalize_rows_f64(h_curr, n_samples, dim, centered);
    let u1 = normalize_rows_f64(h_next, n_samples, dim, centered);
    let mut sum_log_ratio = 0.0f64;
    let mut count = 0usize;

    for i in 0..n_samples {
        let a0 = &u0[i * dim..(i + 1) * dim];
        let a1 = &u1[i * dim..(i + 1) * dim];
        for j in (i + 1)..n_samples {
            let b0 = &u0[j * dim..(j + 1) * dim];
            let b1 = &u1[j * dim..(j + 1) * dim];
            let th0 = stable_unit_angle(a0, b0);
            let th1 = stable_unit_angle(a1, b1);
            if th0 > 1e-9 && th1 > 1e-9 {
                sum_log_ratio += (th1 / th0).ln();
                count += 1;
            }
        }
    }
    if count == 0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    Ok(sum_log_ratio / (count as f64))
}

/// Computes discrete Lyapunov-like angular contraction rate on uncentered layer vectors.
pub fn local_contraction_rate(
    h_curr: &[f32],
    h_next: &[f32],
    n_samples: usize,
    dim: usize,
) -> Result<f64, LatentGeometryError> {
    local_contraction_rate_with_options(h_curr, h_next, n_samples, dim, false)
}

/// Computes basin cohesion directly from `[n_samples, dim]` activations using angular distance
/// on `S^{D-1}`, optionally subtracting the layer mean first to remove cone-anisotropy bias.
pub fn basin_cohesion_from_activations(
    activations: &[f32],
    n_samples: usize,
    dim: usize,
    labels: &[usize],
    k: usize,
    centered: bool,
) -> Result<BasinCohesionReport, LatentGeometryError> {
    if n_samples < 3 || dim == 0 || k == 0 || k >= n_samples {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(dim);
    if activations.len() != expected || labels.len() != n_samples {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: activations.len(),
        });
    }
    if activations.iter().any(|x| !x.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    let dists = pairwise_angular_distances(activations, n_samples, dim, centered);
    basin_cohesion(&dists, labels, n_samples, k)
}

/// Basin cohesion metrics over a pairwise distance matrix and discrete category labels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasinCohesionReport {
    /// Mean silhouette coefficient in `[-1.0, 1.0]`.
    pub mean_silhouette: f64,
    /// Mean fraction of top-`k` nearest neighbors sharing the same label.
    pub knn_purity: f64,
}

/// Computes mean silhouette score and k-NN label purity from an `n x n` distance matrix.
pub fn basin_cohesion(
    dists: &[f64],
    labels: &[usize],
    n_samples: usize,
    k: usize,
) -> Result<BasinCohesionReport, LatentGeometryError> {
    if n_samples < 3 || k == 0 || k >= n_samples {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    if dists.len() != expected || labels.len() != n_samples {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: dists.len(),
        });
    }

    let mut sil_sum = 0.0f64;
    let mut sil_cnt = 0usize;
    let mut purity_sum = 0.0f64;

    for i in 0..n_samples {
        let li = labels[i];
        let row = &dists[i * n_samples..(i + 1) * n_samples];

        // Intra-cluster mean distance a(i) and nearest other-cluster mean distance b(i).
        let mut same_sum = 0.0f64;
        let mut same_cnt = 0usize;
        let mut other_sums: Vec<(usize, f64, usize)> = Vec::new();
        let mut nbrs: Vec<(usize, f64)> = Vec::with_capacity(n_samples - 1);

        for (j, &lj) in labels.iter().enumerate() {
            if j == i {
                continue;
            }
            let d = row[j];
            nbrs.push((j, d));
            if lj == li {
                same_sum += d;
                same_cnt += 1;
            } else if let Some(entry) = other_sums.iter_mut().find(|e| e.0 == lj) {
                entry.1 += d;
                entry.2 += 1;
            } else {
                other_sums.push((lj, d, 1));
            }
        }

        if same_cnt > 0 && !other_sums.is_empty() {
            let a_i = same_sum / (same_cnt as f64);
            let b_i = other_sums
                .iter()
                .map(|e| e.1 / (e.2 as f64))
                .fold(f64::INFINITY, f64::min);
            let denom = a_i.max(b_i);
            let s_i = if denom > 0.0 {
                (b_i - a_i) / denom
            } else {
                0.0
            };
            sil_sum += s_i;
            sil_cnt += 1;
        }

        nbrs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let hits = nbrs
            .iter()
            .take(k)
            .filter(|(j, _)| labels[*j] == li)
            .count();
        purity_sum += (hits as f64) / (k as f64);
    }

    if sil_cnt == 0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    Ok(BasinCohesionReport {
        mean_silhouette: sil_sum / (sil_cnt as f64),
        knn_purity: purity_sum / (n_samples as f64),
    })
}

/// Pairwise layer drift and recurrence matrices (`L x L`, row-major).
#[derive(Debug, Clone)]
pub struct LayerDriftRecurrenceReport {
    pub num_layers: usize,
    pub cka_matrix: Vec<f64>,
    pub bw_distance_matrix: Vec<f64>,
}

/// Computes `L x L` Linear CKA and trace-normalized Gram Bures-Wasserstein distance matrices
/// across a stack of layers sharing the same `n_samples` probes (dimensions may differ per layer).
pub fn layer_drift_and_recurrence(
    layers: &[(&[f32], usize)],
    n_samples: usize,
) -> Result<LayerDriftRecurrenceReport, LatentGeometryError> {
    let l = layers.len();
    if l == 0 || n_samples < 2 {
        return Err(LatentGeometryError::InvalidParameter);
    }

    let mut norm_grams: Vec<Vec<f64>> = Vec::with_capacity(l);
    let mut gram_norms: Vec<f64> = Vec::with_capacity(l);
    for &(acts, dim) in layers {
        if dim == 0 || acts.len() != n_samples.saturating_mul(dim) {
            return Err(LatentGeometryError::ShapeMismatch {
                expected: n_samples * dim,
                got: acts.len(),
            });
        }
        let centered = center_activations_f64(acts, n_samples, dim);
        let mut g = gram_from_f64(&centered, n_samples, dim);
        let tr: f64 = (0..n_samples).map(|i| g[i * n_samples + i]).sum();
        if tr <= 0.0 {
            return Err(LatentGeometryError::DegenerateInput);
        }
        let inv_tr = 1.0 / tr;
        for v in &mut g {
            *v *= inv_tr;
        }
        let gn = g.iter().map(|&v| v * v).sum::<f64>().sqrt();
        norm_grams.push(g);
        gram_norms.push(gn);
    }

    let mut cka_matrix = vec![0.0f64; l * l];
    let mut bw_distance_matrix = vec![0.0f64; l * l];
    for a in 0..l {
        cka_matrix[a * l + a] = 1.0;
        bw_distance_matrix[a * l + a] = 0.0;
        for b in (a + 1)..l {
            let dot: f64 = norm_grams[a]
                .iter()
                .zip(&norm_grams[b])
                .map(|(x, y)| x * y)
                .sum();
            let cka = (dot / (gram_norms[a] * gram_norms[b])).clamp(0.0, 1.0);
            let bw =
                bures_wasserstein_distance_sq(&norm_grams[a], &norm_grams[b], n_samples)?.sqrt();
            cka_matrix[a * l + b] = cka;
            cka_matrix[b * l + a] = cka;
            bw_distance_matrix[a * l + b] = bw;
            bw_distance_matrix[b * l + a] = bw;
        }
    }

    Ok(LayerDriftRecurrenceReport {
        num_layers: l,
        cka_matrix,
        bw_distance_matrix,
    })
}

/// Computes mean Jaccard persistence of top-`k` neighbor sets between consecutive layers
/// and across the full `L x L` matrix (invariant to monotone nonlinear metric distortions).
pub fn knn_persistence(
    dist_matrices: &[Vec<f64>],
    n_samples: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>), LatentGeometryError> {
    let l = dist_matrices.len();
    if l == 0 || n_samples < 2 || k == 0 || k >= n_samples {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    let mut nbr_sets: Vec<Vec<Vec<usize>>> = Vec::with_capacity(l);
    for dm in dist_matrices {
        if dm.len() != expected {
            return Err(LatentGeometryError::ShapeMismatch {
                expected,
                got: dm.len(),
            });
        }
        let mut per_pt = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let row = &dm[i * n_samples..(i + 1) * n_samples];
            let mut nbrs: Vec<(usize, f64)> = (0..n_samples)
                .filter(|&j| j != i)
                .map(|j| (j, row[j]))
                .collect();
            nbrs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            nbrs.truncate(k);
            per_pt.push(nbrs.into_iter().map(|(j, _)| j).collect());
        }
        nbr_sets.push(per_pt);
    }

    let jaccard_mean = |a: &[Vec<usize>], b: &[Vec<usize>]| -> f64 {
        let mut sum = 0.0f64;
        for i in 0..n_samples {
            let mut inter = 0usize;
            for x in &a[i] {
                if b[i].contains(x) {
                    inter += 1;
                }
            }
            let union = a[i].len() + b[i].len() - inter;
            sum += if union > 0 {
                (inter as f64) / (union as f64)
            } else {
                1.0
            };
        }
        sum / (n_samples as f64)
    };

    let mut matrix = vec![1.0f64; l * l];
    for a in 0..l {
        for b in (a + 1)..l {
            let j = jaccard_mean(&nbr_sets[a], &nbr_sets[b]);
            matrix[a * l + b] = j;
            matrix[b * l + a] = j;
        }
    }
    let consecutive: Vec<f64> = (0..l.saturating_sub(1))
        .map(|i| matrix[i * l + (i + 1)])
        .collect();
    Ok((consecutive, matrix))
}

/// Intrinsic dimension estimates from the TwoNN ratio estimator (Facco et al., 2017).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoNnReport {
    /// Exact Pareto MLE `M / sum ln(r2 / r1)`.
    pub dim_mle: f64,
    /// Robust trimmed linear fit through the origin of `-ln(1 - F_emp(mu))` vs `ln(mu)`.
    pub dim_trimmed: f64,
    /// Number of valid non-degenerate points used.
    pub valid_points: usize,
    /// Number of points discarded due to duplicate/tied nearest neighbors (`r1 <= rel_eps` or `r2 <= r1`).
    pub discarded_points: usize,
    /// True when either estimate exceeds `valid_points / 4`, indicating high finite-sample variance.
    pub finite_sample_warning: bool,
}

/// Estimates intrinsic manifold dimension via TwoNN ratios `mu_i = r_{i,2} / r_{i,1}`
/// with explicit trimming quantile `trim_quantile in (0.0, 1.0]`, scale-relative duplicate
/// filtering, and discarded-point accounting.
pub fn intrinsic_dim_twonn_with_options(
    dists: &[f64],
    n_samples: usize,
    trim_quantile: f64,
) -> Result<TwoNnReport, LatentGeometryError> {
    if n_samples < 3 || !trim_quantile.is_finite() || trim_quantile <= 0.0 || trim_quantile > 1.0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let expected = n_samples.saturating_mul(n_samples);
    if dists.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: dists.len(),
        });
    }

    let mut max_dist = 0.0f64;
    for i in 0..n_samples {
        for j in (i + 1)..n_samples {
            let d = dists[i * n_samples + j];
            if !d.is_finite() || d < 0.0 {
                return Err(LatentGeometryError::NonFiniteInput);
            }
            if d > max_dist {
                max_dist = d;
            }
        }
    }
    if max_dist <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let r_eps = 16.0 * f64::EPSILON * max_dist;

    let mut mus: Vec<f64> = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let row = &dists[i * n_samples..(i + 1) * n_samples];
        let mut r1 = f64::INFINITY;
        let mut r2 = f64::INFINITY;
        for (j, &d) in row.iter().enumerate() {
            if j == i {
                continue;
            }
            if d < r1 {
                r2 = r1;
                r1 = d;
            } else if d < r2 {
                r2 = d;
            }
        }
        if r1.is_finite() && r2.is_finite() && r1 > r_eps && r2 > r1 {
            mus.push(r2 / r1);
        }
    }
    let discarded_points = n_samples - mus.len();
    if mus.len() < 3 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let m = mus.len();
    let log_sum: f64 = mus.iter().map(|mu| mu.ln()).sum();
    if log_sum <= 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }
    let dim_mle = (m as f64) / log_sum;

    mus.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m_trim = (((m as f64) * trim_quantile).floor() as usize)
        .max(2)
        .min(m);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (idx, &mu) in mus.iter().take(m_trim).enumerate() {
        let f_emp = ((idx + 1) as f64) / ((m + 1) as f64);
        let x = mu.ln();
        let y = -(1.0 - f_emp).ln();
        num += x * y;
        den += x * x;
    }
    let dim_trimmed = if den > 0.0 { num / den } else { dim_mle };
    let threshold = (m as f64) * 0.25;
    let finite_sample_warning = dim_mle > threshold || dim_trimmed > threshold;

    Ok(TwoNnReport {
        dim_mle,
        dim_trimmed,
        valid_points: m,
        discarded_points,
        finite_sample_warning,
    })
}

/// Estimates intrinsic manifold dimension via TwoNN ratios with default 90% trimmed fit.
pub fn intrinsic_dim_twonn(
    dists: &[f64],
    n_samples: usize,
) -> Result<TwoNnReport, LatentGeometryError> {
    intrinsic_dim_twonn_with_options(dists, n_samples, 0.9)
}

/// Consolidated invariant audit across all layers `0..L`.
#[derive(Debug, Clone)]
pub struct FullLayerAttractorAudit {
    pub splits: Vec<AttractorSplitReport>,
    pub contraction_rates: Vec<f64>,
    pub basin_cohesion: Option<Vec<BasinCohesionReport>>,
    pub drift_recurrence: LayerDriftRecurrenceReport,
    pub knn_persistence_consecutive: Vec<f64>,
    pub knn_persistence_matrix: Vec<f64>,
    pub twonn_dims: Vec<TwoNnReport>,
}

/// Runs all 6 rotation-, permutation-, and scale-invariant layer attractor diagnostics
/// in a single call across `layers: &[(&[f32], dim)]`.
///
/// When `centered = true`, subtracts each layer mean before computing angular distances
/// for `local_contraction_rate` and `basin_cohesion` to avoid cone-anisotropy bias.
pub fn analyze_layer_attractors_with_options(
    layers: &[(&[f32], usize)],
    n_samples: usize,
    labels: Option<&[usize]>,
    k: usize,
    centered: bool,
) -> Result<FullLayerAttractorAudit, LatentGeometryError> {
    if layers.is_empty() || n_samples < 4 {
        return Err(LatentGeometryError::InvalidParameter);
    }

    let mut splits = Vec::with_capacity(layers.len());
    let mut dists_all = Vec::with_capacity(layers.len());
    let mut twonn_dims = Vec::with_capacity(layers.len());
    let mut cohesions = if labels.is_some() {
        Some(Vec::with_capacity(layers.len()))
    } else {
        None
    };

    for &(acts, dim) in layers {
        splits.push(layer_attractor_split(acts, n_samples, dim)?);
        let dm = pairwise_euclidean_distances(acts, n_samples, dim)?;
        twonn_dims.push(intrinsic_dim_twonn(&dm, n_samples)?);
        if let (Some(lbls), Some(ref mut out)) = (labels, cohesions.as_mut()) {
            let coh = if centered {
                basin_cohesion_from_activations(acts, n_samples, dim, lbls, k, true)?
            } else {
                basin_cohesion(&dm, lbls, n_samples, k)?
            };
            out.push(coh);
        }
        dists_all.push(dm);
    }

    let mut contraction_rates = Vec::with_capacity(layers.len().saturating_sub(1));
    for w in layers.windows(2) {
        if w[0].1 == w[1].1 {
            contraction_rates.push(local_contraction_rate_with_options(
                w[0].0, w[1].0, n_samples, w[0].1, centered,
            )?);
        } else {
            contraction_rates.push(f64::NAN);
        }
    }

    let drift_recurrence = layer_drift_and_recurrence(layers, n_samples)?;
    let (knn_persistence_consecutive, knn_persistence_matrix) =
        knn_persistence(&dists_all, n_samples, k)?;

    Ok(FullLayerAttractorAudit {
        splits,
        contraction_rates,
        basin_cohesion: cohesions,
        drift_recurrence,
        knn_persistence_consecutive,
        knn_persistence_matrix,
        twonn_dims,
    })
}

/// Runs all 6 invariant layer attractor diagnostics using uncentered distances.
pub fn analyze_layer_attractors(
    layers: &[(&[f32], usize)],
    n_samples: usize,
    labels: Option<&[usize]>,
    k: usize,
) -> Result<FullLayerAttractorAudit, LatentGeometryError> {
    analyze_layer_attractors_with_options(layers, n_samples, labels, k, false)
}

// ============================================================================
// ORTHOGONAL PROCRUSTES ALIGNMENT (ONE-SIDED JACOBI SVD, PURE RUST F64)
// ============================================================================

/// Result of orthogonal (or semi-orthogonal / proper `SO(d)`) Procrustes alignment
/// minimizing `||A * R - B||_F` (matching `scipy.linalg.orthogonal_procrustes`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProcrustesResult {
    /// Alignment matrix `R` stored row-major (`rows = dim_a`, `cols = dim_b`).
    pub matrix: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
    /// Singular values of `M = A^T B` sorted in descending order (`len = min(dim_a, dim_b)`).
    pub singular_values: Vec<f64>,
    /// Signed sum of singular values (`sum(sigma)`, or subtracting `2*sigma_last` if flipped).
    pub trace_sigma: f64,
    /// Frobenius alignment residual `||A * R - B||_F` (or `NaN` when solved from cross-cov only).
    pub residual_fro: f64,
    /// Orthogonality error `||R^T R - I||_F` (when `rows >= cols`) or `||R R^T - I||_F`.
    pub orthogonality_error_fro: f64,
    /// Determinant of `R` when square (`rows == cols`), else `None`.
    pub determinant: Option<f64>,
    /// Whether the smallest singular vector was negated to enforce `det(R) = +1`.
    pub proper_rotation_flipped: bool,
    /// Number of one-sided Jacobi sweeps executed.
    pub sweeps: usize,
    /// Whether all off-diagonal column pairs converged below tolerance.
    pub converged: bool,
}

impl ProcrustesResult {
    /// Factorizes a square orthogonal alignment matrix `R in O(d)` into at most `d`
    /// 1-versor Householder reflections using `CartanDieudonneDecomposer` (`f32`).
    pub fn to_householder_chain(&self) -> Result<HouseholderChain, LatentGeometryError> {
        if self.rows != self.cols {
            return Err(LatentGeometryError::InvalidParameter);
        }
        let mat_f32: Vec<f32> = self.matrix.iter().map(|&v| v as f32).collect();
        Ok(CartanDieudonneDecomposer::decompose_orthogonal(
            &mat_f32, self.rows,
        ))
    }
}

/// Computes `det(A)` for a square row-major matrix via partial-pivoting Gaussian elimination.
fn det_f64_square(matrix: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let mut a = matrix.to_vec();
    let mut sign = 1.0f64;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs == 0.0 || !pivot_abs.is_finite() {
            return 0.0;
        }
        if pivot_row != k {
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
            sign = -sign;
        }
        let pivot = a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] / pivot;
            a[r * n + k] = 0.0;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
        }
    }
    let mut det = sign;
    for k in 0..n {
        det *= a[k * n + k];
    }
    det
}

/// Two-pass Modified Gram-Schmidt orthonormal completion for rank-deficient columns of `U`.
fn complete_orthonormal_columns(u_cols: &mut [Vec<f64>], rows: usize, valid_flags: &[bool]) {
    let ncols = u_cols.len();
    let project_out = |cand: &mut [f64], done: &[usize], cols: &[Vec<f64>]| {
        for _pass in 0..2 {
            for &j in done {
                let basis = &cols[j];
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += basis[r] * cand[r];
                }
                for r in 0..rows {
                    cand[r] -= dot * basis[r];
                }
            }
        }
    };

    let mut done: Vec<usize> = (0..ncols).filter(|&j| valid_flags[j]).collect();
    for j in 0..ncols {
        if valid_flags[j] {
            continue;
        }
        let mut found = false;
        for e in 0..rows {
            let mut cand = vec![0.0f64; rows];
            cand[e] = 1.0;
            project_out(&mut cand, &done, u_cols);
            let norm = cand.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-6 {
                let inv = 1.0 / norm;
                for v in &mut cand {
                    *v *= inv;
                }
                u_cols[j] = cand;
                done.push(j);
                found = true;
                break;
            }
        }
        if !found {
            // Fallback search using deterministic pseudo-random direction
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (j as u64);
            let mut cand = vec![0.0f64; rows];
            for val in cand.iter_mut().take(rows) {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *val = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            }
            project_out(&mut cand, &done, u_cols);
            let norm = cand.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for v in &mut cand {
                    *v *= inv;
                }
            }
            u_cols[j] = cand;
            done.push(j);
        }
    }
}

type JacobiThinSvdResult = (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>, usize, bool);

/// Thin SVD `M = U * diag(S) * V^T` via one-sided Jacobi rotations (requires `rows >= cols`).
/// Avoids squaring the condition number `kappa(M)^2` of normal-equation eigensolvers.
fn thin_svd_jacobi_tall(
    mat: &[f64],
    rows: usize,
    cols: usize,
    tol: f64,
    max_sweeps: usize,
) -> JacobiThinSvdResult {
    debug_assert!(rows >= cols);
    // Column-major working copies of W (= M initially) and V (= I initially)
    let mut w_cols: Vec<Vec<f64>> = (0..cols)
        .map(|c| (0..rows).map(|r| mat[r * cols + c]).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..cols)
        .map(|c| {
            let mut v = vec![0.0f64; cols];
            v[c] = 1.0;
            v
        })
        .collect();

    let mut converged = false;
    let mut sweeps_done = 0usize;
    for sweep in 0..max_sweeps {
        sweeps_done = sweep + 1;
        let mut rotated = false;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut app = 0.0f64;
                let mut aqq = 0.0f64;
                let mut apq = 0.0f64;
                for r in 0..rows {
                    let wp = w_cols[p][r];
                    let wq = w_cols[q][r];
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                let denom = (app * aqq).sqrt();
                if denom == 0.0 || apq.abs() <= tol * denom {
                    continue;
                }
                rotated = true;
                let zeta = (aqq - app) / (2.0 * apq);
                let sign_z = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign_z / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for r in 0..rows {
                    let wp = w_cols[p][r];
                    let wq = w_cols[q][r];
                    w_cols[p][r] = c * wp - s * wq;
                    w_cols[q][r] = s * wp + c * wq;
                }
                for r in 0..cols {
                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }

    let mut norms: Vec<f64> = w_cols
        .iter()
        .map(|col| col.iter().map(|&v| v * v).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then_with(|| i.cmp(&j)));

    let max_sigma = order.first().map_or(0.0, |&i| norms[i]);
    let rank_tol = max_sigma * 1e-13;
    let mut u_sorted = Vec::with_capacity(cols);
    let mut v_sorted = Vec::with_capacity(cols);
    let mut s_sorted = Vec::with_capacity(cols);
    let mut valid_flags = Vec::with_capacity(cols);

    for &idx in &order {
        let sigma = norms[idx];
        s_sorted.push(sigma);
        v_sorted.push(std::mem::take(&mut v_cols[idx]));
        if sigma > rank_tol && sigma > 0.0 {
            let inv = 1.0 / sigma;
            let mut u = std::mem::take(&mut w_cols[idx]);
            for x in &mut u {
                *x *= inv;
            }
            u_sorted.push(u);
            valid_flags.push(true);
        } else {
            u_sorted.push(vec![0.0f64; rows]);
            valid_flags.push(false);
        }
        norms[idx] = 0.0;
    }

    if valid_flags.iter().any(|&v| !v) {
        complete_orthonormal_columns(&mut u_sorted, rows, &valid_flags);
    }

    (u_sorted, s_sorted, v_sorted, sweeps_done, converged)
}

/// Computes `||R^T R - I||_F` (when `rows >= cols`) or `||R R^T - I||_F` (when `rows < cols`).
fn orthogonality_error(r_mat: &[f64], rows: usize, cols: usize) -> f64 {
    let mut sum_sq = 0.0f64;
    if rows >= cols {
        for i in 0..cols {
            for j in 0..cols {
                let mut dot = 0.0f64;
                for k in 0..rows {
                    dot += r_mat[k * cols + i] * r_mat[k * cols + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let d = dot - target;
                sum_sq += d * d;
            }
        }
    } else {
        for i in 0..rows {
            for j in 0..rows {
                let mut dot = 0.0f64;
                for k in 0..cols {
                    dot += r_mat[i * cols + k] * r_mat[j * cols + k];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let d = dot - target;
                sum_sq += d * d;
            }
        }
    }
    sum_sq.sqrt()
}

/// Solves orthogonal (or proper `SO(d)`) Procrustes directly from the cross-covariance
/// matrix `M = A^T B` of shape `[dim_a, dim_b]`, matching `scipy.linalg.orthogonal_procrustes`.
pub fn orthogonal_procrustes_from_cross_cov(
    cross_cov: &[f64],
    dim_a: usize,
    dim_b: usize,
    proper_rotation: bool,
    tol: f64,
    max_sweeps: usize,
) -> Result<ProcrustesResult, LatentGeometryError> {
    if dim_a == 0 || dim_b == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let expected = dim_a
        .checked_mul(dim_b)
        .ok_or(LatentGeometryError::InvalidParameter)?;
    if cross_cov.len() != expected {
        return Err(LatentGeometryError::ShapeMismatch {
            expected,
            got: cross_cov.len(),
        });
    }
    if cross_cov.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if !tol.is_finite() || tol <= 0.0 || max_sweeps == 0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    if proper_rotation && dim_a != dim_b {
        return Err(LatentGeometryError::InvalidParameter);
    }

    let (mut r_mat, singular_values, sweeps, converged, flipped, det_opt) = if dim_a >= dim_b {
        let (mut u_cols, s_vals, v_cols, sweeps, conv) =
            thin_svd_jacobi_tall(cross_cov, dim_a, dim_b, tol, max_sweeps);
        let build_r = |uc: &[Vec<f64>], vc: &[Vec<f64>]| -> Vec<f64> {
            let mut r = vec![0.0f64; dim_a * dim_b];
            for i in 0..dim_a {
                for j in 0..dim_b {
                    let mut acc = 0.0f64;
                    for k in 0..dim_b {
                        acc += uc[k][i] * vc[k][j];
                    }
                    r[i * dim_b + j] = acc;
                }
            }
            r
        };
        let mut r = build_r(&u_cols, &v_cols);
        let mut flipped = false;
        let det_opt = if dim_a == dim_b {
            let mut d = det_f64_square(&r, dim_a);
            if proper_rotation && d < 0.0 {
                let last = dim_b - 1;
                for x in &mut u_cols[last] {
                    *x = -*x;
                }
                r = build_r(&u_cols, &v_cols);
                d = det_f64_square(&r, dim_a);
                flipped = true;
            }
            Some(d)
        } else {
            None
        };
        (r, s_vals, sweeps, conv, flipped, det_opt)
    } else {
        // Transpose M [dim_a, dim_b] -> M^T [dim_b, dim_a], solve thin SVD, then R = V_t * U_t^T
        let mut mt = vec![0.0f64; dim_b * dim_a];
        for i in 0..dim_a {
            for j in 0..dim_b {
                mt[j * dim_a + i] = cross_cov[i * dim_b + j];
            }
        }
        let (ut_cols, s_vals, vt_cols, sweeps, conv) =
            thin_svd_jacobi_tall(&mt, dim_b, dim_a, tol, max_sweeps);
        let mut r = vec![0.0f64; dim_a * dim_b];
        for i in 0..dim_a {
            for j in 0..dim_b {
                let mut acc = 0.0f64;
                for k in 0..dim_a {
                    acc += vt_cols[k][i] * ut_cols[k][j];
                }
                r[i * dim_b + j] = acc;
            }
        }
        (r, s_vals, sweeps, conv, false, None)
    };

    let ortho_err = orthogonality_error(&r_mat, dim_a, dim_b);
    let mut trace_sigma: f64 = singular_values.iter().sum();
    if flipped {
        if let Some(&s_last) = singular_values.last() {
            trace_sigma -= 2.0 * s_last;
        }
    }
    // Keep matrix immutable after diagnostics
    r_mat.shrink_to_fit();

    Ok(ProcrustesResult {
        matrix: r_mat,
        rows: dim_a,
        cols: dim_b,
        singular_values,
        trace_sigma,
        residual_fro: f64::NAN,
        orthogonality_error_fro: ortho_err,
        determinant: det_opt,
        proper_rotation_flipped: flipped,
        sweeps,
        converged,
    })
}

/// Solves orthogonal (or proper `SO(d)`) Procrustes alignment minimizing `||A * R - B||_F`
/// for row-major matrices `A [n_samples, dim_a]` and `B [n_samples, dim_b]`.
/// Matches `scipy.linalg.orthogonal_procrustes(A, B)` when `dim_a == dim_b` and
/// `proper_rotation == false`.
#[allow(clippy::too_many_arguments)]
pub fn orthogonal_procrustes(
    a: &[f64],
    b: &[f64],
    n_samples: usize,
    dim_a: usize,
    dim_b: usize,
    proper_rotation: bool,
    tol: f64,
    max_sweeps: usize,
) -> Result<ProcrustesResult, LatentGeometryError> {
    if n_samples == 0 || dim_a == 0 || dim_b == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    let exp_a = n_samples
        .checked_mul(dim_a)
        .ok_or(LatentGeometryError::InvalidParameter)?;
    let exp_b = n_samples
        .checked_mul(dim_b)
        .ok_or(LatentGeometryError::InvalidParameter)?;
    if a.len() != exp_a {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: exp_a,
            got: a.len(),
        });
    }
    if b.len() != exp_b {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: exp_b,
            got: b.len(),
        });
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    // M = A^T * B [dim_a, dim_b]
    let mut cross = vec![0.0f64; dim_a * dim_b];
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        let rb = &b[s * dim_b..(s + 1) * dim_b];
        for i in 0..dim_a {
            let ai = ra[i];
            let crow = &mut cross[i * dim_b..(i + 1) * dim_b];
            for j in 0..dim_b {
                crow[j] += ai * rb[j];
            }
        }
    }

    let mut res = orthogonal_procrustes_from_cross_cov(
        &cross,
        dim_a,
        dim_b,
        proper_rotation,
        tol,
        max_sweeps,
    )?;

    // Exact Frobenius residual ||A * R - B||_F
    let mut res_sq = 0.0f64;
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        let rb = &b[s * dim_b..(s + 1) * dim_b];
        for j in 0..dim_b {
            let mut pred = 0.0f64;
            for i in 0..dim_a {
                pred += ra[i] * res.matrix[i * dim_b + j];
            }
            let diff = pred - rb[j];
            res_sq += diff * diff;
        }
    }
    res.residual_fro = res_sq.sqrt();
    Ok(res)
}

// ============================================================================
// EXACT PAIRWISE ISOMETRY ERROR (VrcQuire64 448-BIT SUPER-ACCUMULATOR)
// ============================================================================

/// Diagnostic report for `E_iso = ||D_orig - D_desp||_F / ||D_orig||_F` accumulated
/// via 448-bit exact integer `VrcQuire64` arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsometryErrorReport {
    /// Relative Frobenius distortion `diff_fro / ref_fro`.
    pub error: f64,
    /// Exact Frobenius norm of residual `||D_orig - D_desp||_F`.
    pub diff_fro: f64,
    /// Exact Frobenius norm of reference `||D_orig||_F`.
    pub ref_fro: f64,
    /// Sticky `VrcQuire64` flags for the numerator accumulator.
    pub diff_meta: u8,
    /// Sticky `VrcQuire64` flags for the denominator accumulator.
    pub ref_meta: u8,
    /// Bit-0 exponent anchor used for the numerator accumulator.
    pub diff_base_exp: i16,
    /// Bit-0 exponent anchor used for the denominator accumulator.
    pub ref_base_exp: i16,
    /// Number of distance entries accumulated.
    pub count: usize,
    /// True if either accumulator flagged `VRC_META_PRECISION_DROP` or `VRC_META_SATURATED`.
    pub has_quire_issue: bool,
}

#[inline]
fn quire_meta_has_issue(meta: u8) -> bool {
    (meta & (VRC_META_PRECISION_DROP | VRC_META_SATURATED)) != 0
}

/// Computes `E_iso = ||D_orig - D_desp||_F / ||D_orig||_F` using two `VrcQuire64`
/// accumulators anchored at a fixed `base_exp` (useful when callers need explicit
/// `PRECISION_DROP` / `SATURATED` checks against a chosen dynamic range).
pub fn pairwise_isometry_error_with_base_exp(
    d_orig: &[f64],
    d_desp: &[f64],
    base_exp: i16,
) -> Result<IsometryErrorReport, LatentGeometryError> {
    if d_orig.is_empty() {
        return Err(LatentGeometryError::EmptyInput);
    }
    if d_orig.len() != d_desp.len() {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: d_orig.len(),
            got: d_desp.len(),
        });
    }
    if d_orig.iter().any(|v| !v.is_finite()) || d_desp.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }

    let mut q_diff = VrcQuire64::with_base_exp(base_exp);
    let mut q_ref = VrcQuire64::with_base_exp(base_exp);
    for (&o, &d) in d_orig.iter().zip(d_desp.iter()) {
        let diff = o - d;
        q_diff.accumulate_f64(diff * diff);
        q_ref.accumulate_f64(o * o);
    }
    let ref_sq = q_ref.to_f64();
    if ref_sq <= 0.0 || !ref_sq.is_finite() {
        if quire_meta_has_issue(q_ref.meta) {
            return Ok(IsometryErrorReport {
                error: f64::NAN,
                diff_fro: q_diff.to_f64().sqrt(),
                ref_fro: 0.0,
                diff_meta: q_diff.meta,
                ref_meta: q_ref.meta,
                diff_base_exp: base_exp,
                ref_base_exp: base_exp,
                count: d_orig.len(),
                has_quire_issue: true,
            });
        }
        return Err(LatentGeometryError::DegenerateInput);
    }
    let diff_fro = q_diff.to_f64().max(0.0).sqrt();
    let ref_fro = ref_sq.sqrt();
    let has_issue = quire_meta_has_issue(q_diff.meta) || quire_meta_has_issue(q_ref.meta);
    Ok(IsometryErrorReport {
        error: diff_fro / ref_fro,
        diff_fro,
        ref_fro,
        diff_meta: q_diff.meta,
        ref_meta: q_ref.meta,
        diff_base_exp: base_exp,
        ref_base_exp: base_exp,
        count: d_orig.len(),
        has_quire_issue: has_issue,
    })
}

/// Computes `E_iso = ||D_orig - D_desp||_F / ||D_orig||_F` using two auto-scaled
/// 448-bit exact `VrcQuire64` accumulators with zero-rounding power-of-two prescaling
/// (immune to squaring overflow/underflow across `1e-300 .. 1e+300` and immune to
/// catastrophic summation cancellation).
pub fn pairwise_isometry_error_exact(
    d_orig: &[f64],
    d_desp: &[f64],
) -> Result<IsometryErrorReport, LatentGeometryError> {
    if d_orig.is_empty() {
        return Err(LatentGeometryError::EmptyInput);
    }
    if d_orig.len() != d_desp.len() {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: d_orig.len(),
            got: d_desp.len(),
        });
    }
    let mut max_ref = 0.0f64;
    let mut max_diff = 0.0f64;
    for (&o, &d) in d_orig.iter().zip(d_desp.iter()) {
        if !o.is_finite() || !d.is_finite() {
            return Err(LatentGeometryError::NonFiniteInput);
        }
        max_ref = max_ref.max(o.abs());
        max_diff = max_diff.max((o - d).abs());
    }
    if max_ref == 0.0 {
        return Err(LatentGeometryError::DegenerateInput);
    }

    const AUTO_BASE_EXP: i16 = -384;
    let exp_ref = binary_exp_f64(max_ref);
    let mut q_ref = VrcQuire64::with_base_exp(AUTO_BASE_EXP);
    for &o in d_orig {
        let s = scale_pow2_exact(o, -exp_ref);
        q_ref.accumulate_f64(s * s);
    }
    let ref_scaled_fro = q_ref.to_f64().max(0.0).sqrt();
    let ref_fro = scale_pow2_exact(ref_scaled_fro, exp_ref);

    if max_diff == 0.0 {
        return Ok(IsometryErrorReport {
            error: 0.0,
            diff_fro: 0.0,
            ref_fro,
            diff_meta: 0,
            ref_meta: q_ref.meta,
            diff_base_exp: 0,
            ref_base_exp: AUTO_BASE_EXP,
            count: d_orig.len(),
            has_quire_issue: quire_meta_has_issue(q_ref.meta),
        });
    }

    let exp_diff = binary_exp_f64(max_diff);
    let mut q_diff = VrcQuire64::with_base_exp(AUTO_BASE_EXP);
    for (&o, &d) in d_orig.iter().zip(d_desp.iter()) {
        let diff = o - d;
        let s = scale_pow2_exact(diff, -exp_diff);
        q_diff.accumulate_f64(s * s);
    }
    let diff_scaled_fro = q_diff.to_f64().max(0.0).sqrt();
    let diff_fro = scale_pow2_exact(diff_scaled_fro, exp_diff);
    let error = scale_pow2_exact(diff_scaled_fro / ref_scaled_fro, exp_diff - exp_ref);
    let has_issue = quire_meta_has_issue(q_diff.meta) || quire_meta_has_issue(q_ref.meta);

    Ok(IsometryErrorReport {
        error,
        diff_fro,
        ref_fro,
        diff_meta: q_diff.meta,
        ref_meta: q_ref.meta,
        diff_base_exp: AUTO_BASE_EXP,
        ref_base_exp: AUTO_BASE_EXP,
        count: d_orig.len(),
        has_quire_issue: has_issue,
    })
}

// ============================================================================
// AFFINE RIDGE ALIGNMENT WITH OOD COVERAGE GUARD & PROCRUSTES FALLBACK
// ============================================================================

/// Default maximum ratio `eval_mean_mahalanobis_sq / train_mean_mahalanobis_sq`
/// before `affine_ridge_align` flags out-of-distribution drift.
pub const DEFAULT_MAX_MAHALOBIS_RATIO: f64 = 3.0;

/// Result of regularized affine alignment `B ≈ A * W + b` with regularized
/// Mahalanobis coverage diagnostics and optional orthogonal Procrustes fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineRidgeResult {
    /// Linear map `W` stored row-major (`rows = dim_a`, `cols = dim_b`).
    pub weights: Vec<f64>,
    /// Intercept vector `b` (`len = dim_b`).
    pub bias: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
    /// Ridge regularization strength `lambda` applied to `(1/n) A_c^T A_c + lambda * I`.
    pub regularization: f64,
    /// Frobenius fit residual `||A * W + b - B||_F`.
    pub residual_fro: f64,
    /// Mean regularized squared Mahalanobis distance on the training set.
    pub train_mean_mahalanobis_sq: f64,
    /// Maximum regularized squared Mahalanobis distance on the training set.
    pub train_max_mahalanobis_sq: f64,
    /// Mean regularized squared Mahalanobis distance on `eval_a`, if provided.
    pub eval_mean_mahalanobis_sq: Option<f64>,
    /// `eval_mean_mahalanobis_sq / train_mean_mahalanobis_sq` (`1.0` when `eval_a` is omitted).
    pub coverage_ratio: f64,
    /// Fraction of `eval_a` samples exceeding `2.5 * train_max_mahalanobis_sq` (`0.0` if no `eval_a`).
    pub ood_fraction: f64,
    /// Diagonal-based Cholesky condition proxy `(max_i L_ii / min_i L_ii)^2` of `G = (1/n) A_c^T A_c + lambda * I`.
    pub condition_number: f64,
    /// Whether alignment fell back to `orthogonal_procrustes`.
    pub fallback_used: bool,
    /// Reason fallback was triggered (`"ood_coverage_exceeded"` or `"ill_conditioned"`), if any.
    pub fallback_reason: Option<String>,
}

impl AffineRidgeResult {
    /// Applies the fitted affine map `Y = X * W + b` to row-major `X [n_samples, rows]`.
    pub fn apply(&self, x: &[f64], n_samples: usize) -> Result<Vec<f64>, LatentGeometryError> {
        let exp = n_samples
            .checked_mul(self.rows)
            .ok_or(LatentGeometryError::InvalidParameter)?;
        if x.len() != exp {
            return Err(LatentGeometryError::ShapeMismatch {
                expected: exp,
                got: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(LatentGeometryError::NonFiniteInput);
        }
        let mut out = vec![0.0f64; n_samples * self.cols];
        for s in 0..n_samples {
            let xr = &x[s * self.rows..(s + 1) * self.rows];
            let yr = &mut out[s * self.cols..(s + 1) * self.cols];
            yr.copy_from_slice(&self.bias);
            for i in 0..self.rows {
                let xi = xr[i];
                let wrow = &self.weights[i * self.cols..(i + 1) * self.cols];
                for j in 0..self.cols {
                    yr[j] += xi * wrow[j];
                }
            }
        }
        Ok(out)
    }
}

fn cholesky_lower_spd(gram: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = gram[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn chol_forward_sub(l: &[f64], n: usize, rhs: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let mut sum = rhs[i];
        let row = &l[i * n..i * n + i];
        for (k, &lik) in row.iter().enumerate() {
            sum -= lik * out[k];
        }
        out[i] = sum / l[i * n + i];
    }
}

fn chol_back_sub(l: &[f64], n: usize, rhs: &[f64], out: &mut [f64]) {
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }
        out[i] = sum / l[i * n + i];
    }
}

/// Fits a centered ridge-regularized affine aligner `B ≈ A * W + b` (`pure Rust f64`)
/// with regularized Mahalanobis coverage auditing over optional `eval_a`.
///
/// When `procrustes_fallback` is enabled and either:
/// - `eval_mean_mahalanobis_sq / train_mean_mahalanobis_sq > max_mahalanobis_ratio`, or
/// - the regularized Gram matrix is non-SPD / severely ill-conditioned (`cond > 1e12`),
///
/// the function automatically falls back to `orthogonal_procrustes(a, b, ...)`
/// (`bias = 0`, `fallback_used = true`), preserving the coverage diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn affine_ridge_align(
    a: &[f64],
    b: &[f64],
    n_samples: usize,
    dim_a: usize,
    dim_b: usize,
    lambda: f64,
    eval_a: Option<&[f64]>,
    n_eval: usize,
    max_mahalanobis_ratio: f64,
    procrustes_fallback: bool,
) -> Result<AffineRidgeResult, LatentGeometryError> {
    if n_samples == 0 || dim_a == 0 || dim_b == 0 {
        return Err(LatentGeometryError::EmptyInput);
    }
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    if !max_mahalanobis_ratio.is_finite() || max_mahalanobis_ratio <= 0.0 {
        return Err(LatentGeometryError::InvalidParameter);
    }
    let exp_a = n_samples
        .checked_mul(dim_a)
        .ok_or(LatentGeometryError::InvalidParameter)?;
    let exp_b = n_samples
        .checked_mul(dim_b)
        .ok_or(LatentGeometryError::InvalidParameter)?;
    if a.len() != exp_a {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: exp_a,
            got: a.len(),
        });
    }
    if b.len() != exp_b {
        return Err(LatentGeometryError::ShapeMismatch {
            expected: exp_b,
            got: b.len(),
        });
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(LatentGeometryError::NonFiniteInput);
    }
    if let Some(ea) = eval_a {
        if n_eval == 0 {
            return Err(LatentGeometryError::EmptyInput);
        }
        let exp_e = n_eval
            .checked_mul(dim_a)
            .ok_or(LatentGeometryError::InvalidParameter)?;
        if ea.len() != exp_e {
            return Err(LatentGeometryError::ShapeMismatch {
                expected: exp_e,
                got: ea.len(),
            });
        }
        if ea.iter().any(|v| !v.is_finite()) {
            return Err(LatentGeometryError::NonFiniteInput);
        }
    }

    let inv_n = 1.0 / (n_samples as f64);
    let mut mu_a = vec![0.0f64; dim_a];
    let mut mu_b = vec![0.0f64; dim_b];
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        let rb = &b[s * dim_b..(s + 1) * dim_b];
        for i in 0..dim_a {
            mu_a[i] += ra[i];
        }
        for j in 0..dim_b {
            mu_b[j] += rb[j];
        }
    }
    for v in &mut mu_a {
        *v *= inv_n;
    }
    for v in &mut mu_b {
        *v *= inv_n;
    }

    let mut gram = vec![0.0f64; dim_a * dim_a];
    let mut cross = vec![0.0f64; dim_a * dim_b];
    let mut ac = vec![0.0f64; dim_a];
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        let rb = &b[s * dim_b..(s + 1) * dim_b];
        for i in 0..dim_a {
            ac[i] = ra[i] - mu_a[i];
        }
        for i in 0..dim_a {
            let ai = ac[i];
            let grow = &mut gram[i * dim_a..(i + 1) * dim_a];
            for j in 0..=i {
                grow[j] += ai * ac[j];
            }
            let crow = &mut cross[i * dim_b..(i + 1) * dim_b];
            for j in 0..dim_b {
                crow[j] += ai * (rb[j] - mu_b[j]);
            }
        }
    }
    for i in 0..dim_a {
        for j in 0..=i {
            let val = gram[i * dim_a + j] * inv_n + if i == j { lambda } else { 0.0 };
            gram[i * dim_a + j] = val;
            gram[j * dim_a + i] = val;
        }
    }
    for v in &mut cross {
        *v *= inv_n;
    }

    let chol_opt = cholesky_lower_spd(&gram, dim_a);
    let (chol, cond_num) = match chol_opt {
        Some(l) => {
            let mut min_d = f64::INFINITY;
            let mut max_d = 0.0f64;
            for i in 0..dim_a {
                let d_ii = l[i * dim_a + i];
                min_d = min_d.min(d_ii);
                max_d = max_d.max(d_ii);
            }
            let cond = if min_d > 0.0 {
                (max_d / min_d) * (max_d / min_d)
            } else {
                f64::INFINITY
            };
            (Some(l), cond)
        }
        None => (None, f64::INFINITY),
    };

    if chol.is_none() || !cond_num.is_finite() || cond_num > 1e12 {
        if !procrustes_fallback {
            return Err(LatentGeometryError::DegenerateInput);
        }
        let proc_res = orthogonal_procrustes(a, b, n_samples, dim_a, dim_b, false, 1e-12, 64)?;
        return Ok(AffineRidgeResult {
            weights: proc_res.matrix,
            bias: vec![0.0f64; dim_b],
            rows: dim_a,
            cols: dim_b,
            regularization: lambda,
            residual_fro: proc_res.residual_fro,
            train_mean_mahalanobis_sq: 0.0,
            train_max_mahalanobis_sq: 0.0,
            eval_mean_mahalanobis_sq: None,
            coverage_ratio: f64::INFINITY,
            ood_fraction: if eval_a.is_some() { 1.0 } else { 0.0 },
            condition_number: cond_num,
            fallback_used: true,
            fallback_reason: Some("ill_conditioned".to_string()),
        });
    }
    let l = chol.unwrap();

    // Regularized squared Mahalanobis distances m^2(x) = ||L^{-1}(x - mu_a)||_2^2
    let mut z_buf = vec![0.0f64; dim_a];
    let mut diff_buf = vec![0.0f64; dim_a];
    let mut train_m2_sum = 0.0f64;
    let mut train_m2_max = 0.0f64;
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        for i in 0..dim_a {
            diff_buf[i] = ra[i] - mu_a[i];
        }
        chol_forward_sub(&l, dim_a, &diff_buf, &mut z_buf);
        let m2: f64 = z_buf.iter().map(|v| v * v).sum();
        train_m2_sum += m2;
        if m2 > train_m2_max {
            train_m2_max = m2;
        }
    }
    let train_mean_m2 = train_m2_sum * inv_n;

    let mut eval_mean_m2_opt = None;
    let mut coverage_ratio = 1.0f64;
    let mut ood_fraction = 0.0f64;
    if let Some(ea) = eval_a {
        let cutoff = (2.5 * train_m2_max).max(1e-12);
        let mut eval_sum = 0.0f64;
        let mut ood_cnt = 0usize;
        for s in 0..n_eval {
            let ra = &ea[s * dim_a..(s + 1) * dim_a];
            for i in 0..dim_a {
                diff_buf[i] = ra[i] - mu_a[i];
            }
            chol_forward_sub(&l, dim_a, &diff_buf, &mut z_buf);
            let m2: f64 = z_buf.iter().map(|v| v * v).sum();
            eval_sum += m2;
            if m2 > cutoff {
                ood_cnt += 1;
            }
        }
        let em = eval_sum / (n_eval as f64);
        eval_mean_m2_opt = Some(em);
        coverage_ratio = em / train_mean_m2.max(1e-12);
        ood_fraction = (ood_cnt as f64) / (n_eval as f64);
    }

    if procrustes_fallback && eval_a.is_some() && coverage_ratio > max_mahalanobis_ratio {
        let proc_res = orthogonal_procrustes(a, b, n_samples, dim_a, dim_b, false, 1e-12, 64)?;
        return Ok(AffineRidgeResult {
            weights: proc_res.matrix,
            bias: vec![0.0f64; dim_b],
            rows: dim_a,
            cols: dim_b,
            regularization: lambda,
            residual_fro: proc_res.residual_fro,
            train_mean_mahalanobis_sq: train_mean_m2,
            train_max_mahalanobis_sq: train_m2_max,
            eval_mean_mahalanobis_sq: eval_mean_m2_opt,
            coverage_ratio,
            ood_fraction,
            condition_number: cond_num,
            fallback_used: true,
            fallback_reason: Some("ood_coverage_exceeded".to_string()),
        });
    }

    // Solve G * W = C column by column using Cholesky factor L
    let mut weights = vec![0.0f64; dim_a * dim_b];
    let mut rhs = vec![0.0f64; dim_a];
    let mut sol = vec![0.0f64; dim_a];
    for j in 0..dim_b {
        for i in 0..dim_a {
            rhs[i] = cross[i * dim_b + j];
        }
        chol_forward_sub(&l, dim_a, &rhs, &mut z_buf);
        chol_back_sub(&l, dim_a, &z_buf, &mut sol);
        for i in 0..dim_a {
            weights[i * dim_b + j] = sol[i];
        }
    }

    let mut bias = mu_b.clone();
    for i in 0..dim_a {
        let mi = mu_a[i];
        let wrow = &weights[i * dim_b..(i + 1) * dim_b];
        for j in 0..dim_b {
            bias[j] -= mi * wrow[j];
        }
    }

    // Exact training Frobenius residual ||A * W + b - B||_F
    let mut res_sq = 0.0f64;
    for s in 0..n_samples {
        let ra = &a[s * dim_a..(s + 1) * dim_a];
        let rb = &b[s * dim_b..(s + 1) * dim_b];
        for j in 0..dim_b {
            let mut pred = bias[j];
            for i in 0..dim_a {
                pred += ra[i] * weights[i * dim_b + j];
            }
            let diff = pred - rb[j];
            res_sq += diff * diff;
        }
    }

    Ok(AffineRidgeResult {
        weights,
        bias,
        rows: dim_a,
        cols: dim_b,
        regularization: lambda,
        residual_fro: res_sq.sqrt(),
        train_mean_mahalanobis_sq: train_mean_m2,
        train_max_mahalanobis_sq: train_m2_max,
        eval_mean_mahalanobis_sq: eval_mean_m2_opt,
        coverage_ratio,
        ood_fraction,
        condition_number: cond_num,
        fallback_used: false,
        fallback_reason: None,
    })
}
