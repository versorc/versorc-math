// ============================================================================
// VERSORC-MATH: STATISTICAL MANIFOLD ANALYSIS (1D GAUSSIAN FISHER-RAO / H^2)
// License: Apache-2.0
// ============================================================================

//! Information-geometric analysis of univariate Gaussian distributions
//! `N(mu, sigma^2)` mapped isometrically (up to the exact `sqrt(2)` Fisher-Rao
//! scale factor for Gaussian curvature `K = -1/2`) onto the conformal Poincaré
//! disk `B^2` (`PoincarePoint64`), paired with two-pass `VrcQuire64` moment
//! estimation.
//!
//! # Metric Convention
//! The Fisher-Rao line element for `N(mu, sigma^2)` is:
//! `ds_FR^2 = (dmu^2 + 2 dsigma^2) / sigma^2 = 2 * ((dmu / sqrt(2))^2 + dsigma^2) / sigma^2`.
//! Setting `x = mu / sqrt(2)`, `y = sigma > 0`, `w = x + i y`, and applying the
//! Cayley transform `z = (w - i) / (w + i)` maps `N(0, 1)` to `(0, 0)` and
//! yields `d_FR(N1, N2) = sqrt(2) * d_{B^2}(z1, z2)`.

use crate::kernels::{VrcQuire64, VRC_META_PRECISION_DROP, VRC_META_SATURATED};
use crate::poincare::{KarcherMeanReport, PoincarePoint64, EPSILON_BOUNDARY_F64};
use std::error::Error;
use std::fmt;

/// Exact ratio `d_FR / d_{B^2}` relating the Fisher-Rao metric (`K = -1/2`) on
/// univariate Gaussians to the unit-curvature Poincaré disk (`c = -1`).
pub const FISHER_RAO_SCALE_1D: f64 = std::f64::consts::SQRT_2;

/// Default exponent anchor passed to `VrcQuire64` (`2^-128 .. 2^+319`).
pub const DEFAULT_QUIRE_BASE_EXP: i16 = -128;

/// Default degeneracy guard for `turning_angles()` on repeated windows.
pub const DEFAULT_TURNING_ANGLE_EPS: f64 = 1e-12;

/// Explicit failure modes for exact moment estimation and manifold operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatManifoldError {
    /// Input slice is empty.
    EmptySlice,
    /// `samples.len() <= ddof`, so variance denominator is non-positive.
    InsufficientSamples { len: usize, ddof: usize },
    /// Input contains `NaN` or `Inf`.
    NonFiniteInput,
    /// Moments violate domain constraints (`mu` non-finite or `sigma <= 0` / non-finite).
    InvalidMoments,
    /// Window has zero sample variance (`sigma == 0`, singular boundary `||z|| = 1`).
    ZeroVariance,
    /// `VrcQuire64` flagged `VRC_META_PRECISION_DROP` (terms below accumulator bit-0 anchor).
    QuirePrecisionDrop,
    /// `VrcQuire64` flagged `VRC_META_SATURATED` (terms exceeded accumulator range).
    QuireSaturated,
    /// Weights length mismatch, non-finite/negative weight, or non-positive total weight.
    InvalidWeights,
    /// Sliding window parameters (`window == 0` or `step == 0`) are invalid.
    InvalidWindowParams,
    /// Mapped point would hit or exceed the disk boundary `1 - EPSILON_BOUNDARY_F64` and be clamped.
    BoundaryClamped,
}

impl fmt::Display for StatManifoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySlice => write!(f, "input sample slice is empty"),
            Self::InsufficientSamples { len, ddof } => {
                write!(
                    f,
                    "insufficient samples (len={len}) for variance degrees of freedom ddof={ddof}"
                )
            }
            Self::NonFiniteInput => write!(f, "input contains non-finite value (NaN or Inf)"),
            Self::InvalidMoments => {
                write!(
                    f,
                    "invalid Gaussian moments (mu must be finite, sigma must be finite and > 0)"
                )
            }
            Self::ZeroVariance => {
                write!(
                    f,
                    "zero variance (sigma == 0) lies on the singular Fisher-Rao boundary ||z|| = 1"
                )
            }
            Self::QuirePrecisionDrop => {
                write!(
                    f,
                    "VrcQuire64 reported PRECISION_DROP; choose a lower base_exp for these magnitudes"
                )
            }
            Self::QuireSaturated => {
                write!(
                    f,
                    "VrcQuire64 reported SATURATED; choose a higher base_exp for these magnitudes"
                )
            }
            Self::InvalidWeights => {
                write!(
                    f,
                    "weights must match point count, be finite and non-negative, with positive sum"
                )
            }
            Self::InvalidWindowParams => {
                write!(f, "window and step must both be strictly positive")
            }
            Self::BoundaryClamped => {
                write!(
                    f,
                    "mapped point reaches the Poincaré disk boundary clamp (1 - EPSILON_BOUNDARY_F64)"
                )
            }
        }
    }
}

impl Error for StatManifoldError {}

#[inline]
fn check_quire_meta(meta: u8) -> Result<(), StatManifoldError> {
    if (meta & VRC_META_SATURATED) != 0 {
        return Err(StatManifoldError::QuireSaturated);
    }
    if (meta & VRC_META_PRECISION_DROP) != 0 {
        return Err(StatManifoldError::QuirePrecisionDrop);
    }
    Ok(())
}

/// Computes two-pass centered mean and variance using `VrcQuire64` with separate
/// bit-0 anchors for the first-moment sum (`sum_base_exp`) and second-moment sum
/// (`var_base_exp`), so extreme magnitudes where `x` and `x^2` exceed 448 bits apart
/// (e.g. `1e120` and `1e240`) remain exact.
pub fn exact_moments_with_base_exps(
    samples: &[f64],
    ddof: usize,
    sum_base_exp: i16,
    var_base_exp: i16,
) -> Result<(f64, f64), StatManifoldError> {
    if samples.is_empty() {
        return Err(StatManifoldError::EmptySlice);
    }
    if samples.len() <= ddof {
        return Err(StatManifoldError::InsufficientSamples {
            len: samples.len(),
            ddof,
        });
    }
    if samples.iter().any(|x| !x.is_finite()) {
        return Err(StatManifoldError::NonFiniteInput);
    }

    let mut q_sum = VrcQuire64::with_base_exp(sum_base_exp);
    for &x in samples {
        q_sum.accumulate_f64(x);
    }
    check_quire_meta(q_sum.meta)?;
    let mu = q_sum.to_f64() / (samples.len() as f64);
    if !mu.is_finite() {
        return Err(StatManifoldError::InvalidMoments);
    }

    let mut q_var = VrcQuire64::with_base_exp(var_base_exp);
    for &x in samples {
        let d = x - mu;
        q_var.accumulate_f64(d * d);
    }
    check_quire_meta(q_var.meta)?;

    let var = q_var.to_f64() / ((samples.len() - ddof) as f64);
    if !var.is_finite() || var < 0.0 {
        return Err(StatManifoldError::InvalidMoments);
    }
    if var == 0.0 {
        return Err(StatManifoldError::ZeroVariance);
    }
    Ok((mu, var.sqrt()))
}

/// Computes two-pass centered mean and variance using `VrcQuire64` with a shared
/// `base_exp` anchor, checking accumulator sticky flags so range violations fail explicitly.
pub fn exact_moments_with_base_exp(
    samples: &[f64],
    ddof: usize,
    base_exp: i16,
) -> Result<(f64, f64), StatManifoldError> {
    exact_moments_with_base_exps(samples, ddof, base_exp, base_exp)
}

/// Exact power-of-two IEEE 754 scale factor `2^exp` split into steps so exponents spanning
/// the full normal/subnormal range never overflow a single exponent construction.
#[inline]
pub(crate) fn scale_pow2_exact(mut x: f64, mut exp: i32) -> f64 {
    while exp > 1000 {
        x *= f64::from_bits(((1023 + 1000) as u64) << 52);
        exp -= 1000;
    }
    while exp < -1000 {
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        exp += 1000;
    }
    x * f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Binary exponent `floor(log2(|x|))` for finite non-zero `x`.
#[inline]
pub(crate) fn binary_exp_f64(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let biased = ((bits >> 52) & 0x7FF) as i32;
    if biased == 0 {
        let norm_bits = (x.abs() * f64::from_bits(((1023 + 52) as u64) << 52)).to_bits();
        (((norm_bits >> 52) & 0x7FF) as i32) - 1023 - 52
    } else {
        biased - 1023
    }
}

/// Computes two-pass centered mean and variance inside `VrcQuire64` using exact
/// power-of-two prescaling by `2^(-e_max)` (zero mantissa rounding loss), preventing
/// `QuirePrecisionDrop` on tiny scales (e.g. `1e-24` entropy) and `QuireSaturated` on
/// huge scales (e.g. `1e150`) across the entire `f64` domain.
pub fn exact_moments_auto_scaled(
    samples: &[f64],
    ddof: usize,
) -> Result<(f64, f64), StatManifoldError> {
    if samples.is_empty() {
        return Err(StatManifoldError::EmptySlice);
    }
    if samples.len() <= ddof {
        return Err(StatManifoldError::InsufficientSamples {
            len: samples.len(),
            ddof,
        });
    }
    let mut max_abs = 0.0f64;
    for &x in samples {
        if !x.is_finite() {
            return Err(StatManifoldError::NonFiniteInput);
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return Err(StatManifoldError::ZeroVariance);
    }

    let e_max = binary_exp_f64(max_abs);
    // Anchor at -224 (range 2^-224 .. 2^+223) so even the LSB of (2^-53)^2 residuals
    // sits at 2^-158 with 66 bits of headroom above bit 0.
    const AUTO_SCALE_BASE_EXP: i16 = -224;
    let mut q_sum = VrcQuire64::with_base_exp(AUTO_SCALE_BASE_EXP);
    for &x in samples {
        q_sum.accumulate_f64(scale_pow2_exact(x, -e_max));
    }
    check_quire_meta(q_sum.meta)?;
    let mu_scaled = q_sum.to_f64() / (samples.len() as f64);

    let mut max_diff = 0.0f64;
    for &x in samples {
        let ad = (scale_pow2_exact(x, -e_max) - mu_scaled).abs();
        if ad > max_diff {
            max_diff = ad;
        }
    }
    if max_diff == 0.0 {
        return Err(StatManifoldError::ZeroVariance);
    }
    let d_exp = binary_exp_f64(max_diff);
    let mut q_var = VrcQuire64::with_base_exp(AUTO_SCALE_BASE_EXP);
    for &x in samples {
        let d_scaled = scale_pow2_exact(scale_pow2_exact(x, -e_max) - mu_scaled, -d_exp);
        q_var.accumulate_f64(d_scaled * d_scaled);
    }
    check_quire_meta(q_var.meta)?;

    let var_scaled = q_var.to_f64() / ((samples.len() - ddof) as f64);
    if !var_scaled.is_finite() || var_scaled < 0.0 {
        return Err(StatManifoldError::InvalidMoments);
    }
    if var_scaled == 0.0 {
        return Err(StatManifoldError::ZeroVariance);
    }
    let mu = scale_pow2_exact(mu_scaled, e_max);
    let sigma = scale_pow2_exact(var_scaled.sqrt(), e_max + d_exp);
    if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(StatManifoldError::InvalidMoments);
    }
    Ok((mu, sigma))
}

/// Point representing a univariate Gaussian `N(mu, sigma^2)` in the conformal
/// Poincaré disk `B^2` under the Fisher-Rao geometry.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianManifoldPoint64 {
    /// Underlying 2D point `[u, v]` in `PoincarePoint64` (`||z|| < 1`).
    pub point: PoincarePoint64,
}

impl GaussianManifoldPoint64 {
    /// Canonical origin representing the standard normal distribution `N(0, 1)`.
    #[inline]
    pub fn standard_normal() -> Self {
        Self {
            point: PoincarePoint64::origin(2),
        }
    }

    /// Maps `(mu, sigma)` into `B^2` via the Cayley transform of `w = mu / sqrt(2) + i * sigma`.
    ///
    /// Note on `f64` disk chart range: because `1 - ||z|| ~ 4 / (mu^2 + 2 sigma^2)` and
    /// `PoincarePoint64` clamps to `1 - EPSILON_BOUNDARY_F64` (`1e-14`), distributions with
    /// `mu^2 + 2 sigma^2 >= ~4e14` hit the boundary clamp. For extreme offsets, use
    /// `exact_moments_with_base_exp` and shift `(mu - mu0)` or call
    /// `fisher_rao_distance_moments` directly.
    pub fn from_moments(mu: f64, sigma: f64) -> Result<Self, StatManifoldError> {
        if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        let x = mu * std::f64::consts::FRAC_1_SQRT_2;
        let y = sigma;
        let y_plus_1 = y + 1.0;
        let denom = x * x + y_plus_1 * y_plus_1;
        if !denom.is_finite() || denom == 0.0 {
            // Finite limit as |w| -> infinity approaches z = (1, 0) inside the boundary clamp.
            return Ok(Self {
                point: PoincarePoint64::new(vec![1.0, 0.0]),
            });
        }
        // Factored (y - 1)(y + 1) avoids cancellation near y = 1.
        let u = (x * x + (y - 1.0) * y_plus_1) / denom;
        let v = (-2.0 * x) / denom;
        Ok(Self {
            point: PoincarePoint64::new(vec![u, v]),
        })
    }

    /// Strict variant of `from_moments` returning `Err(StatManifoldError::BoundaryClamped)`
    /// whenever the exact Cayley image reaches `||z|| >= 1 - EPSILON_BOUNDARY_F64`.
    pub fn from_moments_checked(mu: f64, sigma: f64) -> Result<Self, StatManifoldError> {
        if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        let x = mu * std::f64::consts::FRAC_1_SQRT_2;
        let y = sigma;
        let y_plus_1 = y + 1.0;
        let denom = x * x + y_plus_1 * y_plus_1;
        if !denom.is_finite() || denom == 0.0 {
            return Err(StatManifoldError::BoundaryClamped);
        }
        let u = (x * x + (y - 1.0) * y_plus_1) / denom;
        let v = (-2.0 * x) / denom;
        let r = u.hypot(v);
        if !r.is_finite() || r >= 1.0 - EPSILON_BOUNDARY_F64 {
            return Err(StatManifoldError::BoundaryClamped);
        }
        Ok(Self {
            point: PoincarePoint64 { coords: vec![u, v] },
        })
    }

    /// Estimates `(mu, sigma)` via two-pass centered `VrcQuire64` (`base_exp = -128`)
    /// and maps the resulting Gaussian into `B^2`.
    ///
    /// Use `ddof = 0` for the MLE estimator or `ddof = 1` for the unbiased sample estimator.
    pub fn from_samples_exact(samples: &[f64], ddof: usize) -> Result<Self, StatManifoldError> {
        Self::from_samples_with_base_exp(samples, ddof, DEFAULT_QUIRE_BASE_EXP)
    }

    /// Same as `from_samples_exact` with a caller-chosen `VrcQuire64` bit-0 exponent anchor.
    pub fn from_samples_with_base_exp(
        samples: &[f64],
        ddof: usize,
        base_exp: i16,
    ) -> Result<Self, StatManifoldError> {
        let (mu, sigma) = exact_moments_with_base_exp(samples, ddof, base_exp)?;
        Self::from_moments(mu, sigma)
    }

    /// Applies the inverse Cayley transform `w = i * (1 + z) / (1 - z)` using factored
    /// `1 - ||z||^2 = (1 - r)(1 + r)` to recover `(mu, sigma)`.
    pub fn to_moments(&self) -> (f64, f64) {
        let u = self.point.coords[0];
        let v = self.point.coords[1];
        let r = (u * u + v * v).sqrt().min(1.0 - EPSILON_BOUNDARY_F64);
        let one_minus_r_sq = (1.0 - r) * (1.0 + r);
        let one_minus_u = 1.0 - u;
        let denom = (one_minus_u * one_minus_u + v * v).max(1e-30);
        let x = (-2.0 * v) / denom;
        let y = one_minus_r_sq / denom;
        (x * FISHER_RAO_SCALE_1D, y)
    }

    /// Exact Fisher-Rao distance `sqrt(2) * d_{B^2}(self, other)` between two 1D Gaussians.
    #[inline]
    pub fn fisher_rao_distance(&self, other: &Self) -> f64 {
        FISHER_RAO_SCALE_1D * self.point.geodesic_distance(&other.point)
    }

    /// Cancellation-free closed-form Atkinson & Mitchell (1981) Fisher-Rao distance
    /// evaluated directly from `(mu1, sigma1)` and `(mu2, sigma2)`.
    pub fn fisher_rao_distance_moments(
        mu1: f64,
        sigma1: f64,
        mu2: f64,
        sigma2: f64,
    ) -> Result<f64, StatManifoldError> {
        if !mu1.is_finite()
            || !mu2.is_finite()
            || !sigma1.is_finite()
            || !sigma2.is_finite()
            || sigma1 <= 0.0
            || sigma2 <= 0.0
        {
            return Err(StatManifoldError::InvalidMoments);
        }
        let dm = mu1 - mu2;
        let ds = sigma1 - sigma2;
        let arg = ((dm * dm + 2.0 * ds * ds) / (8.0 * sigma1 * sigma2)).sqrt();
        Ok(2.0 * FISHER_RAO_SCALE_1D * arg.asinh())
    }

    /// Exact Möbius left gyrotranslation `(-anchor) (+) self` mapping `anchor` to `N(0, 1)`
    /// while preserving all pairwise Fisher-Rao distances.
    pub fn recenter(&self, anchor: &Self) -> Self {
        let neg_anchor =
            PoincarePoint64::new(vec![-anchor.point.coords[0], -anchor.point.coords[1]]);
        Self {
            point: neg_anchor.mobius_add(&self.point),
        }
    }

    /// Samples `num_steps` points along the exact constant-speed Fisher-Rao geodesic to `other`.
    pub fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        self.point
            .geodesic_arc(&other.point, num_steps)
            .into_iter()
            .map(|point| Self { point })
            .collect()
    }

    /// Extrapolates along the geodesic starting at `self` through `next` using `exp_x(alpha * log_x(next))`.
    /// Avoids spurious gyration drift compared to repeated non-associative Möbius addition.
    pub fn extrapolate_from(&self, next: &Self, alpha: f64) -> Self {
        let v = self.point.log_map(&next.point);
        let scaled = [v[0] * alpha, v[1] * alpha];
        Self {
            point: self.point.exp_map(&scaled),
        }
    }
}

/// Ordered sequence of univariate Gaussian states along a trajectory in `(B^2, d_FR)`.
#[derive(Debug, Clone, PartialEq)]
pub struct FisherTrajectory64 {
    pub points: Vec<GaussianManifoldPoint64>,
}

impl FisherTrajectory64 {
    pub fn new(points: Vec<GaussianManifoldPoint64>) -> Self {
        Self { points }
    }

    /// Builds a trajectory from sliding windows over a 1D time series using `VrcQuire64`.
    pub fn from_sliding_windows(
        series: &[f64],
        window: usize,
        step: usize,
        ddof: usize,
    ) -> Result<Self, StatManifoldError> {
        if window == 0 || step == 0 {
            return Err(StatManifoldError::InvalidWindowParams);
        }
        if series.is_empty() {
            return Err(StatManifoldError::EmptySlice);
        }
        if series.len() < window {
            return Err(StatManifoldError::InsufficientSamples {
                len: series.len(),
                ddof: window - 1,
            });
        }
        let mut points = Vec::with_capacity((series.len() - window) / step + 1);
        let mut start = 0usize;
        while start + window <= series.len() {
            points.push(GaussianManifoldPoint64::from_samples_exact(
                &series[start..start + window],
                ddof,
            )?);
            start += step;
        }
        Ok(Self { points })
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Consecutive Fisher-Rao step distances `d_FR(z_t, z_{t+1})` (length `len - 1`).
    pub fn fisher_velocities(&self) -> Vec<f64> {
        if self.points.len() < 2 {
            return Vec::new();
        }
        self.points
            .windows(2)
            .map(|w| w[0].fisher_rao_distance(&w[1]))
            .collect()
    }

    /// Consecutive Möbius gyrovector displacements `(-z_t) (+) z_{t+1}` pulled back to `T_0(B^2)`.
    /// Note: vectors at different `t` live in frames separated by hyperbolic gyration; use
    /// `turning_angles()` for gauge-free curvature comparisons.
    pub fn momentum_field(&self) -> Vec<[f64; 2]> {
        if self.points.len() < 2 {
            return Vec::new();
        }
        self.points
            .windows(2)
            .map(|w| {
                let neg = PoincarePoint64::new(vec![-w[0].point.coords[0], -w[0].point.coords[1]]);
                let dz = neg.mobius_add(&w[1].point);
                [dz.coords[0], dz.coords[1]]
            })
            .collect()
    }

    /// Signed turning angles in the shared tangent frame at each interior point `z_{t+1}`
    /// (length `len - 2`), using `DEFAULT_TURNING_ANGLE_EPS`.
    ///
    /// Returns `None` when either adjacent step has norm `< eps`.
    pub fn turning_angles(&self) -> Vec<Option<f64>> {
        self.turning_angles_with_eps(DEFAULT_TURNING_ANGLE_EPS)
    }

    /// Signed turning angles with explicit step-norm degeneracy threshold `eps`.
    pub fn turning_angles_with_eps(&self, eps: f64) -> Vec<Option<f64>> {
        if self.points.len() < 3 {
            return Vec::new();
        }
        self.points
            .windows(3)
            .map(|w| {
                let neg_mid =
                    PoincarePoint64::new(vec![-w[1].point.coords[0], -w[1].point.coords[1]]);
                let v_in = neg_mid.mobius_add(&w[0].point);
                let v_out = neg_mid.mobius_add(&w[2].point);
                if v_in.norm() < eps || v_out.norm() < eps {
                    return None;
                }
                let ux = -v_in.coords[0];
                let uy = -v_in.coords[1];
                let vx = v_out.coords[0];
                let vy = v_out.coords[1];
                let cross = ux * vy - uy * vx;
                let dot = ux * vx + uy * vy;
                Some(cross.atan2(dot))
            })
            .collect()
    }

    fn validate_weights(&self, weights: &[f64]) -> Result<(), StatManifoldError> {
        if self.points.is_empty() {
            return Err(StatManifoldError::EmptySlice);
        }
        if weights.len() != self.points.len() {
            return Err(StatManifoldError::InvalidWeights);
        }
        let mut total = 0.0f64;
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err(StatManifoldError::InvalidWeights);
            }
            total += w;
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(StatManifoldError::InvalidWeights);
        }
        Ok(())
    }

    /// Closed-form `O(K)` Einstein / Lorentz barycenter in the Klein model.
    /// Equivariant under Möbius isometries; coincides with `karcher_mean` for two equal-weight
    /// points, and serves as a warm start for general `K >= 3`.
    pub fn einstein_barycenter(
        &self,
        weights: &[f64],
    ) -> Result<GaussianManifoldPoint64, StatManifoldError> {
        self.validate_weights(weights)?;
        let raw: Vec<PoincarePoint64> = self.points.iter().map(|p| p.point.clone()).collect();
        Ok(GaussianManifoldPoint64 {
            point: PoincarePoint64::einstein_midpoint(&raw, weights),
        })
    }

    /// Iterative Riemannian Frechet / Karcher mean returning convergence diagnostics.
    pub fn karcher_mean_with_report(
        &self,
        weights: &[f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<(GaussianManifoldPoint64, KarcherMeanReport), StatManifoldError> {
        self.validate_weights(weights)?;
        let raw: Vec<PoincarePoint64> = self.points.iter().map(|p| p.point.clone()).collect();
        let rep = PoincarePoint64::karcher_mean_with_report(&raw, weights, tol, max_iter);
        let pt = GaussianManifoldPoint64 {
            point: rep.point.clone(),
        };
        Ok((pt, rep))
    }

    /// Iterative Riemannian Frechet / Karcher mean minimizing `sum_i w_i * d_FR(m, z_i)^2`.
    pub fn karcher_mean(
        &self,
        weights: &[f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<GaussianManifoldPoint64, StatManifoldError> {
        self.karcher_mean_with_report(weights, tol, max_iter)
            .map(|(pt, _)| pt)
    }

    /// Applies the Möbius isometry `z -> (-anchor) (+) z` to every point in the trajectory,
    /// placing `anchor` at `N(0, 1)` while preserving all pairwise Fisher-Rao distances.
    pub fn recenter_to_origin(&self, anchor: &GaussianManifoldPoint64) -> Self {
        Self {
            points: self.points.iter().map(|p| p.recenter(anchor)).collect(),
        }
    }

    /// Geodesic infill between trajectory indices `idx_a` and `idx_b`.
    pub fn infill_geodesic(
        &self,
        idx_a: usize,
        idx_b: usize,
        num_steps: usize,
    ) -> Vec<GaussianManifoldPoint64> {
        self.points[idx_a].geodesic_infill(&self.points[idx_b], num_steps)
    }

    /// Disjoint adjacent-window Fisher-Rao changepoint scan across a 1D series.
    ///
    /// For every split index `split` in `window..=(series.len() - window)`, estimates
    /// left window `[split - window .. split]` and right window `[split .. split + window]`
    /// via `GaussianManifoldPoint64::from_samples_exact` and returns `(split, d_FR)`.
    /// Eliminates the 90% overlap dampening seen in step-1 sliding windows.
    pub fn changepoint_disjoint(
        series: &[f64],
        window: usize,
        ddof: usize,
    ) -> Result<Vec<(usize, f64)>, StatManifoldError> {
        if window == 0 {
            return Err(StatManifoldError::InvalidWindowParams);
        }
        if series.is_empty() {
            return Err(StatManifoldError::EmptySlice);
        }
        if series.len() < 2 * window {
            return Err(StatManifoldError::InsufficientSamples {
                len: series.len(),
                ddof: 2 * window - 1,
            });
        }
        let mut out = Vec::with_capacity(series.len() - 2 * window + 1);
        for split in window..=(series.len() - window) {
            let left =
                GaussianManifoldPoint64::from_samples_exact(&series[split - window..split], ddof)?;
            let right =
                GaussianManifoldPoint64::from_samples_exact(&series[split..split + window], ddof)?;
            out.push((split, left.fisher_rao_distance(&right)));
        }
        Ok(out)
    }
}

/// Exact ratio `d_FR / d_{B^2}` relating the Fisher-Rao metric (`K = -2`) on
/// Cauchy(x0, gamma) / Breit-Wigner distributions to the unit-curvature Poincaré disk (`c = -1`).
pub const FISHER_RAO_SCALE_CAUCHY: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Point representing a Cauchy (Lorentzian / Breit-Wigner) distribution
/// `Cauchy(location, scale)` with density `scale / (pi * ((x - location)^2 + scale^2))`
/// mapped isometrically (up to `1 / sqrt(2)`) onto the conformal Poincaré disk `B^2`.
///
/// The API is domain-agnostic: callers modeling physical resonances supply
/// `(E_0, Gamma / 2)` directly without embedding physical constants in this crate.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CauchyManifoldPoint64 {
    /// Underlying 2D point `[u, v]` in `PoincarePoint64` (`||z|| < 1`).
    pub point: PoincarePoint64,
}

impl CauchyManifoldPoint64 {
    /// Canonical origin representing `Cauchy(0, 1)`.
    #[inline]
    pub fn standard_cauchy() -> Self {
        Self {
            point: PoincarePoint64::origin(2),
        }
    }

    /// Maps `(location, scale)` into `B^2` via the Cayley transform of `w = location + i * scale`.
    ///
    /// Note on `f64` disk chart range: because `1 - ||z|| ~ 2 * scale / (location^2 + (scale + 1)^2)`
    /// and `PoincarePoint64` clamps to `1 - EPSILON_BOUNDARY_F64` (`1e-14`), extremely narrow
    /// scales (`scale << 1e-14`) clamp onto the asymptotic boundary. Use
    /// `fisher_rao_distance_params` when unclamped `f64` precision is needed.
    pub fn from_params(location: f64, scale: f64) -> Result<Self, StatManifoldError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        let x = location;
        let y = scale;
        let y_plus_1 = y + 1.0;
        let denom = x * x + y_plus_1 * y_plus_1;
        if !denom.is_finite() || denom == 0.0 {
            return Ok(Self {
                point: PoincarePoint64::new(vec![1.0, 0.0]),
            });
        }
        let u = (x * x + (y - 1.0) * y_plus_1) / denom;
        let v = (-2.0 * x) / denom;
        Ok(Self {
            point: PoincarePoint64::new(vec![u, v]),
        })
    }

    /// Strict variant of `from_params` returning `Err(StatManifoldError::BoundaryClamped)`
    /// whenever the exact Cayley image reaches `||z|| >= 1 - EPSILON_BOUNDARY_F64`.
    pub fn from_params_checked(location: f64, scale: f64) -> Result<Self, StatManifoldError> {
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        let x = location;
        let y = scale;
        let y_plus_1 = y + 1.0;
        let denom = x * x + y_plus_1 * y_plus_1;
        if !denom.is_finite() || denom == 0.0 {
            return Err(StatManifoldError::BoundaryClamped);
        }
        let u = (x * x + (y - 1.0) * y_plus_1) / denom;
        let v = (-2.0 * x) / denom;
        let r = u.hypot(v);
        if !r.is_finite() || r >= 1.0 - EPSILON_BOUNDARY_F64 {
            return Err(StatManifoldError::BoundaryClamped);
        }
        Ok(Self {
            point: PoincarePoint64 { coords: vec![u, v] },
        })
    }

    /// Applies the inverse Cayley transform to recover `(location, scale)`.
    pub fn to_params(&self) -> (f64, f64) {
        let u = self.point.coords[0];
        let v = self.point.coords[1];
        let r = (u * u + v * v).sqrt().min(1.0 - EPSILON_BOUNDARY_F64);
        let one_minus_r_sq = (1.0 - r) * (1.0 + r);
        let one_minus_u = 1.0 - u;
        let denom = (one_minus_u * one_minus_u + v * v).max(1e-30);
        let location = (-2.0 * v) / denom;
        let scale = one_minus_r_sq / denom;
        (location, scale)
    }

    /// Exact Fisher-Rao distance `d_{B^2}(self, other) / sqrt(2)` between two Cauchy distributions.
    #[inline]
    pub fn fisher_rao_distance(&self, other: &Self) -> f64 {
        FISHER_RAO_SCALE_CAUCHY * self.point.geodesic_distance(&other.point)
    }

    /// Cancellation-free closed-form Fisher-Rao distance evaluated directly from
    /// `(loc1, scale1)` and `(loc2, scale2)` without disk-boundary clamping:
    /// `sqrt(2) * asinh(sqrt(((loc1 - loc2)^2 + (scale1 - scale2)^2) / (4 * scale1 * scale2)))`.
    pub fn fisher_rao_distance_params(
        loc1: f64,
        scale1: f64,
        loc2: f64,
        scale2: f64,
    ) -> Result<f64, StatManifoldError> {
        if !loc1.is_finite()
            || !loc2.is_finite()
            || !scale1.is_finite()
            || !scale2.is_finite()
            || scale1 <= 0.0
            || scale2 <= 0.0
        {
            return Err(StatManifoldError::InvalidMoments);
        }
        let dx = loc1 - loc2;
        let dg = scale1 - scale2;
        let arg = ((dx * dx + dg * dg) / (4.0 * scale1 * scale2)).sqrt();
        Ok(FISHER_RAO_SCALE_1D * arg.asinh())
    }

    /// Exact Möbius left gyrotranslation `(-anchor) (+) self` mapping `anchor` to `Cauchy(0, 1)`.
    pub fn recenter(&self, anchor: &Self) -> Self {
        let neg_anchor =
            PoincarePoint64::new(vec![-anchor.point.coords[0], -anchor.point.coords[1]]);
        Self {
            point: neg_anchor.mobius_add(&self.point),
        }
    }

    /// Samples `num_steps` points along the exact constant-speed Fisher-Rao geodesic to `other`.
    pub fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        self.point
            .geodesic_arc(&other.point, num_steps)
            .into_iter()
            .map(|point| Self { point })
            .collect()
    }
}

/// 1D Exponential statistical manifold `Exp(rate)` with density `rate * exp(-rate * t)`
/// stored in natural log-rate coordinates `ln(rate)` so extreme dynamic ranges spanning
/// hundreds of orders of magnitude never overflow or underflow.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExponentialManifold1D {
    /// Natural logarithm of the positive rate parameter `ln(rate)`.
    pub log_rate: f64,
}

impl ExponentialManifold1D {
    /// Constructs from a strictly positive finite rate `lambda > 0`.
    pub fn from_rate(rate: f64) -> Result<Self, StatManifoldError> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        Ok(Self {
            log_rate: rate.ln(),
        })
    }

    /// Constructs directly from a finite log-rate `ln(lambda)`, avoiding overflow/underflow
    /// for rates beyond IEEE 754 `f64` subnormal/normal limits.
    pub fn from_log_rate(log_rate: f64) -> Result<Self, StatManifoldError> {
        if !log_rate.is_finite() {
            return Err(StatManifoldError::InvalidMoments);
        }
        Ok(Self { log_rate })
    }

    /// Recovers `exp(log_rate)` as `f64`.
    #[inline(always)]
    pub fn rate(&self) -> f64 {
        self.log_rate.exp()
    }

    /// Exact Fisher-Rao distance `|ln(lambda1 / lambda2)| = |log_rate1 - log_rate2|`.
    #[inline(always)]
    pub fn fisher_rao_distance(&self, other: &Self) -> f64 {
        (self.log_rate - other.log_rate).abs()
    }

    /// Constant-speed geodesic interpolation returning `num_steps` points between `self` and `other`.
    pub fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        match num_steps {
            0 => Vec::new(),
            1 => vec![*self],
            n => {
                let inv_span = 1.0 / ((n - 1) as f64);
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let t = (i as f64) * inv_span;
                    out.push(Self {
                        log_rate: self.log_rate + t * (other.log_rate - self.log_rate),
                    });
                }
                out
            }
        }
    }

    /// Exact Riemannian Frechet / Karcher mean on the flat 1D log-rate manifold:
    /// `exp((sum w_i * ln(lambda_i)) / (sum w_i))` (weighted geometric mean).
    pub fn frechet_mean(points: &[Self], weights: &[f64]) -> Result<Self, StatManifoldError> {
        if points.is_empty() {
            return Err(StatManifoldError::EmptySlice);
        }
        if points.len() != weights.len() {
            return Err(StatManifoldError::InvalidWeights);
        }
        let mut w_sum = 0.0f64;
        let mut lr_sum = 0.0f64;
        for (p, &w) in points.iter().zip(weights) {
            if !w.is_finite() || w < 0.0 {
                return Err(StatManifoldError::InvalidWeights);
            }
            w_sum += w;
            lr_sum += w * p.log_rate;
        }
        if w_sum <= 0.0 || !w_sum.is_finite() {
            return Err(StatManifoldError::InvalidWeights);
        }
        Ok(Self {
            log_rate: lr_sum / w_sum,
        })
    }
}

/// Weighted product Riemannian distance `sqrt(sum_i weights[i] * distances[i]^2)`
/// combining independent component manifolds without exponential dimension growth.
pub fn product_manifold_distance(
    distances: &[f64],
    weights: &[f64],
) -> Result<f64, StatManifoldError> {
    if distances.is_empty() {
        return Err(StatManifoldError::EmptySlice);
    }
    if distances.len() != weights.len() {
        return Err(StatManifoldError::InvalidWeights);
    }
    let mut acc = 0.0f64;
    for (&d, &w) in distances.iter().zip(weights) {
        if !d.is_finite() || d < 0.0 {
            return Err(StatManifoldError::InvalidMoments);
        }
        if !w.is_finite() || w < 0.0 {
            return Err(StatManifoldError::InvalidWeights);
        }
        acc += w * d * d;
    }
    Ok(acc.sqrt())
}

/// Product manifold `(H^2)^D` of `D` independent diagonal Gaussian channels
/// `(mu_j, sigma_j)`, retaining per-channel heterogeneity when `N < D` makes
/// full `D x D` covariance singular.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiagGaussianManifold64 {
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

impl DiagGaussianManifold64 {
    /// Constructs from explicit per-channel `(means, stds)` slices (all finite, `stds[j] > 0`).
    pub fn from_moments(means: Vec<f64>, stds: Vec<f64>) -> Result<Self, StatManifoldError> {
        if means.is_empty() || means.len() != stds.len() {
            return Err(StatManifoldError::InvalidMoments);
        }
        for (&m, &s) in means.iter().zip(&stds) {
            if !m.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(StatManifoldError::InvalidMoments);
            }
        }
        Ok(Self { means, stds })
    }

    /// Fits per-channel `(mu_j, sigma_j)` from row-major activations `[n_samples, dim]`
    /// using two-pass centered `VrcQuire64` (`base_exp = -128`).
    pub fn from_activations_exact(
        activations: &[f64],
        n_samples: usize,
        dim: usize,
        ddof: usize,
    ) -> Result<Self, StatManifoldError> {
        Self::from_activations_with_base_exp(
            activations,
            n_samples,
            dim,
            ddof,
            DEFAULT_QUIRE_BASE_EXP,
        )
    }

    /// Fits per-channel `(mu_j, sigma_j)` with an explicit `VrcQuire64` bit-0 exponent anchor.
    pub fn from_activations_with_base_exp(
        activations: &[f64],
        n_samples: usize,
        dim: usize,
        ddof: usize,
        base_exp: i16,
    ) -> Result<Self, StatManifoldError> {
        if n_samples == 0 || dim == 0 {
            return Err(StatManifoldError::EmptySlice);
        }
        if n_samples <= ddof {
            return Err(StatManifoldError::InsufficientSamples {
                len: n_samples,
                ddof,
            });
        }
        if activations.len() != n_samples.saturating_mul(dim) {
            return Err(StatManifoldError::InvalidMoments);
        }
        let mut means = Vec::with_capacity(dim);
        let mut stds = Vec::with_capacity(dim);
        let mut col = vec![0.0f64; n_samples];
        for c in 0..dim {
            for r in 0..n_samples {
                col[r] = activations[r * dim + c];
            }
            let (m, s) = exact_moments_with_base_exp(&col, ddof, base_exp)?;
            means.push(m);
            stds.push(s);
        }
        Ok(Self { means, stds })
    }

    /// Fits per-channel `(mu_j, sigma_j)` using exact power-of-two prescaled `VrcQuire64`
    /// (`exact_moments_auto_scaled`), avoiding `QuirePrecisionDrop` across the full `f64` range.
    pub fn from_activations_auto_scaled(
        activations: &[f64],
        n_samples: usize,
        dim: usize,
        ddof: usize,
    ) -> Result<Self, StatManifoldError> {
        if n_samples == 0 || dim == 0 {
            return Err(StatManifoldError::EmptySlice);
        }
        if n_samples <= ddof {
            return Err(StatManifoldError::InsufficientSamples {
                len: n_samples,
                ddof,
            });
        }
        if activations.len() != n_samples.saturating_mul(dim) {
            return Err(StatManifoldError::InvalidMoments);
        }
        let mut means = Vec::with_capacity(dim);
        let mut stds = Vec::with_capacity(dim);
        let mut col = vec![0.0f64; n_samples];
        for c in 0..dim {
            for r in 0..n_samples {
                col[r] = activations[r * dim + c];
            }
            let (m, s) = exact_moments_auto_scaled(&col, ddof)?;
            means.push(m);
            stds.push(s);
        }
        Ok(Self { means, stds })
    }

    #[inline(always)]
    pub fn dim(&self) -> usize {
        self.means.len()
    }

    /// Computes exact diagonal Fisher-Rao distance `sqrt(sum_j d_FR^2((mu_j, sigma_j), (mu'_j, sigma'_j)))`,
    /// accumulating squared per-channel distances inside `VrcQuire64` to prevent cancellation.
    pub fn fisher_rao_distance(&self, other: &Self) -> Result<f64, StatManifoldError> {
        if self.means.len() != other.means.len() {
            return Err(StatManifoldError::InvalidWeights);
        }
        let mut q = VrcQuire64::new();
        for j in 0..self.means.len() {
            let dj = GaussianManifoldPoint64::fisher_rao_distance_moments(
                self.means[j],
                self.stds[j],
                other.means[j],
                other.stds[j],
            )?;
            q.accumulate_f64(dj * dj);
        }
        check_quire_meta(q.meta)?;
        Ok(q.to_f64().max(0.0).sqrt())
    }

    /// Dimension-normalized RMS Fisher-Rao distance `d_FR_diag / sqrt(D)` representing
    /// the root-mean-square per-channel distance, comparable across different widths `D`.
    pub fn fisher_rao_distance_rms(&self, other: &Self) -> Result<f64, StatManifoldError> {
        let d = self.fisher_rao_distance(other)?;
        Ok(d / (self.means.len() as f64).sqrt())
    }
}
