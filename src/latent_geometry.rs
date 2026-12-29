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

use crate::quantization::clifford_4bit_dp4a::Clifford4Dp4aPair128;
use crate::quantization::e8_dp4a::E8Dp4aPair128;
use crate::quantization::turboquant::{KvQ8Block64, TurboQuantBlock64};
use crate::stat_manifold::{FisherTrajectory64, StatManifoldError};
use crate::versor::DyadicWalshVersor;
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

/// Result of Roy & Vetterli (2007) spectral entropy and effective rank computation.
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
    })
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

    // Symmetrize input defensively.
    let mut a = vec![0.0f64; expected];
    for i in 0..m {
        a[i * m + i] = sym_mat[i * m + i];
        for j in (i + 1)..m {
            let v = 0.5 * (sym_mat[i * m + j] + sym_mat[j * m + i]);
            a[i * m + j] = v;
            a[j * m + i] = v;
        }
    }

    let diag_scale = (0..m)
        .map(|i| a[i * m + i].abs())
        .fold(0.0f64, f64::max)
        .max(1.0);
    let abs_tol = tol * diag_scale;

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

/// Computes spectral entropy and effective rank from row-major activations `[n_samples, dim]`.
/// Automatically forms the smaller of the centered Gram (`n x n`) or covariance (`dim x dim`)
/// matrix, since both share identical positive eigenvalues.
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

    // Center columns in f64.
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

    let mut centered = vec![0.0f64; expected];
    for r in 0..n_samples {
        let src = &activations[r * dim..(r + 1) * dim];
        let dst = &mut centered[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = (src[c] as f64) - means[c];
        }
    }

    let evals = if n_samples <= dim {
        let mut gram = vec![0.0f64; n_samples * n_samples];
        for i in 0..n_samples {
            let ri = &centered[i * dim..(i + 1) * dim];
            for j in i..n_samples {
                let rj = &centered[j * dim..(j + 1) * dim];
                let mut dot = 0.0f64;
                for c in 0..dim {
                    dot += ri[c] * rj[c];
                }
                gram[i * n_samples + j] = dot;
                gram[j * n_samples + i] = dot;
            }
        }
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

    // Clamp tiny numerical negatives from Jacobi rounding to 0.0 before entropy.
    let clamped: Vec<f64> = evals.into_iter().map(|e| e.max(0.0)).collect();
    effective_rank_from_eigenvalues(&clamped)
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

    if total_quads <= (max_quadruples as u128) {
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
    })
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
