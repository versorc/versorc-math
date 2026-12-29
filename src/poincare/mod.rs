// ============================================================================
// VERSORC-MATH: CONFORMAL HYPERBOLIC POINCARE BALL (B^d)
// License: Apache-2.0
//
// Conformal Hyperbolic Geometry, Mobius Gyrovector Addition, and Geodesics.
// Invariant: Points strictly reside within the open unit ball ||x|| < 1.
// ============================================================================

pub mod cayley_klein;
pub use cayley_klein::CayleyKleinSpace;

pub const EPSILON_BOUNDARY: f32 = 1e-5;
pub const MAX_NORM_SQ: f32 = (1.0 - EPSILON_BOUNDARY) * (1.0 - EPSILON_BOUNDARY);

/// Point in the Conformal Poincaré Ball B^d (Curvature c = -1).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoincarePoint {
    pub coords: Vec<f32>,
}

impl AsRef<[f32]> for PoincarePoint {
    #[inline(always)]
    fn as_ref(&self) -> &[f32] {
        &self.coords
    }
}

impl PoincarePoint {
    /// Creates a new Poincaré point, automatically projecting it inside the open unit ball if necessary.
    pub fn new(coords: Vec<f32>) -> Self {
        let mut pt = Self { coords };
        pt.project_to_ball();
        pt
    }

    /// Origin of the Poincaré ball (all zeros).
    pub fn origin(dim: usize) -> Self {
        Self {
            coords: vec![0.0f32; dim],
        }
    }

    #[inline(always)]
    pub fn dim(&self) -> usize {
        self.coords.len()
    }

    /// Squared Euclidean norm ||x||^2.
    #[inline]
    pub fn norm_sq(&self) -> f32 {
        let mut sum = 0.0f32;
        for &x in &self.coords {
            sum += x * x;
        }
        sum
    }

    /// Euclidean norm ||x||.
    #[inline(always)]
    pub fn norm(&self) -> f32 {
        self.norm_sq().sqrt()
    }

    /// Projects the point strictly inside ||x|| < 1 - EPSILON_BOUNDARY.
    /// Sanitizes `NaN` coordinates to `0.0` and handles `±inf` coordinates without creating `NaN` (`inf * 0.0`).
    pub fn project_to_ball(&mut self) {
        if self.coords.iter().any(|x| x.is_nan()) {
            for x in &mut self.coords {
                if x.is_nan() {
                    *x = 0.0;
                }
            }
        }
        let n_sq = self.norm_sq();
        if n_sq.is_infinite() {
            let has_inf = self.coords.iter().any(|x| x.is_infinite());
            if has_inf {
                for x in &mut self.coords {
                    *x = if x.is_infinite() { x.signum() } else { 0.0 };
                }
            } else {
                let max_abs = self.coords.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                if max_abs > 0.0 {
                    for x in &mut self.coords {
                        *x /= max_abs;
                    }
                }
            }
            let norm_fin = self.norm().max(1e-7);
            let scale = (1.0 - EPSILON_BOUNDARY) / norm_fin;
            for x in &mut self.coords {
                *x *= scale;
            }
            return;
        }
        if n_sq >= MAX_NORM_SQ {
            let n = n_sq.sqrt();
            let scale = (1.0 - EPSILON_BOUNDARY) / n.max(1e-7);
            for x in &mut self.coords {
                *x *= scale;
            }
        }
    }

    /// Conformal factor of the Riemannian metric: lambda_x = 2 / (1 - ||x||^2).
    #[inline]
    pub fn lambda(&self) -> f32 {
        let n_sq = self.norm_sq().min(MAX_NORM_SQ);
        2.0f32 / (1.0f32 - n_sq)
    }

    /// Geodesic hyperbolic distance:
    /// d_B(u, v) = arcosh(1 + 2 * ||u - v||^2 / ((1 - ||u||^2) * (1 - ||v||^2)))
    ///
    /// Returns `f32::INFINITY` if either endpoint contains non-finite (`NaN`/`Inf`) coordinates.
    pub fn geodesic_distance(&self, other: &Self) -> f32 {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in hyperbolic distance"
        );
        let mut diff_sq = 0.0f32;
        for i in 0..self.dim() {
            let d = self.coords[i] - other.coords[i];
            diff_sq += d * d;
        }
        let u_sq_raw = self.norm_sq();
        let v_sq_raw = other.norm_sq();
        if !diff_sq.is_finite() || !u_sq_raw.is_finite() || !v_sq_raw.is_finite() {
            return f32::INFINITY;
        }
        let u_sq = u_sq_raw.min(MAX_NORM_SQ);
        let v_sq = v_sq_raw.min(MAX_NORM_SQ);
        let denom = ((1.0f32 - u_sq) * (1.0f32 - v_sq)).max(1e-12);
        // Cancellation-free exact identity: arcosh(1 + 2*d^2/denom) = 2 * asinh(d / sqrt(denom)).
        2.0f32 * (diff_sq / denom).sqrt().asinh()
    }

    /// Zero-allocation Möbius gyrovector addition `u (+) v` for 2D Poincaré disk points.
    #[inline(always)]
    pub fn mobius_add_2d(u: [f32; 2], v: [f32; 2]) -> [f32; 2] {
        let u_sq = (u[0] * u[0] + u[1] * u[1]).min(MAX_NORM_SQ);
        let v_sq = (v[0] * v[0] + v[1] * v[1]).min(MAX_NORM_SQ);
        let uv_dot = u[0] * v[0] + u[1] * v[1];

        let num_u = 1.0f32 + 2.0f32 * uv_dot + v_sq;
        let num_v = 1.0f32 - u_sq;
        let denom = 1.0f32 + 2.0f32 * uv_dot + u_sq * v_sq;
        let inv_denom = 1.0f32 / denom.max(1e-7);

        let mut rx = (num_u * u[0] + num_v * v[0]) * inv_denom;
        let mut ry = (num_u * u[1] + num_v * v[1]) * inv_denom;
        let r_sq = rx * rx + ry * ry;
        if r_sq >= MAX_NORM_SQ {
            let scale = (1.0f32 - EPSILON_BOUNDARY) / r_sq.sqrt().max(1e-7);
            rx *= scale;
            ry *= scale;
        }
        [rx, ry]
    }

    /// Zero-allocation Möbius gyrovector addition `u (+) v` writing into `out`.
    #[inline]
    pub fn mobius_add_coords_into(u: &[f32], v: &[f32], out: &mut [f32]) {
        assert_eq!(u.len(), v.len(), "Dimension mismatch in Mobius addition");
        assert_eq!(
            u.len(),
            out.len(),
            "Output buffer length mismatch in Mobius addition"
        );

        let mut u_sq = 0.0f32;
        let mut v_sq = 0.0f32;
        let mut uv_dot = 0.0f32;
        for i in 0..u.len() {
            u_sq += u[i] * u[i];
            v_sq += v[i] * v[i];
            uv_dot += u[i] * v[i];
        }
        u_sq = u_sq.min(MAX_NORM_SQ);
        v_sq = v_sq.min(MAX_NORM_SQ);

        let num_u = 1.0f32 + 2.0f32 * uv_dot + v_sq;
        let num_v = 1.0f32 - u_sq;
        let denom = 1.0f32 + 2.0f32 * uv_dot + u_sq * v_sq;
        let inv_denom = 1.0f32 / denom.max(1e-7);

        let mut r_sq = 0.0f32;
        for i in 0..u.len() {
            let val = (num_u * u[i] + num_v * v[i]) * inv_denom;
            out[i] = val;
            r_sq += val * val;
        }
        if r_sq >= MAX_NORM_SQ {
            let scale = (1.0f32 - EPSILON_BOUNDARY) / r_sq.sqrt().max(1e-7);
            for dst in out.iter_mut() {
                *dst *= scale;
            }
        }
    }

    /// Möbius gyrovector addition in the Poincaré ball:
    /// u (+) v = ((1 + 2<u, v> + ||v||^2) u + (1 - ||u||^2) v) / (1 + 2<u, v> + ||u||^2 ||v||^2)
    pub fn mobius_add(&self, other: &Self) -> Self {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in Mobius addition"
        );
        let mut res = vec![0.0f32; self.dim()];
        Self::mobius_add_coords_into(&self.coords, &other.coords, &mut res);
        Self { coords: res }
    }

    /// Zero-allocation monotonic hyperbolic distance key between raw coordinate slices `u` and `v`.
    ///
    /// Returns `f32::INFINITY` if either slice contains non-finite (`NaN`/`Inf`) coordinates so
    /// downstream ranking/sorting never panics on missing data.
    #[inline(always)]
    pub fn hyperbolic_distance_key_coords(u: &[f32], v: &[f32]) -> f32 {
        assert_eq!(
            u.len(),
            v.len(),
            "Dimension mismatch in hyperbolic distance key"
        );
        let mut diff_sq = 0.0f32;
        let mut u_sq_raw = 0.0f32;
        let mut v_sq_raw = 0.0f32;
        for i in 0..u.len() {
            let ui = u[i];
            let vi = v[i];
            let d = ui - vi;
            diff_sq += d * d;
            u_sq_raw += ui * ui;
            v_sq_raw += vi * vi;
        }
        if !diff_sq.is_finite() || !u_sq_raw.is_finite() || !v_sq_raw.is_finite() {
            return f32::INFINITY;
        }
        let u_sq = u_sq_raw.min(MAX_NORM_SQ);
        let v_sq = v_sq_raw.min(MAX_NORM_SQ);
        let denom = (1.0f32 - u_sq) * (1.0f32 - v_sq);
        diff_sq / denom.max(1e-12)
    }

    /// Zero-allocation batch ranking key evaluation against `anchor`, writing into `out_keys`.
    ///
    /// Precomputes `1 - ||anchor||^2` once outside the loop and accepts `&[[f32; 2]]`, `&[Vec<f32>]`,
    /// `&[PoincarePoint]`, or any `&[C]` implementing `AsRef<[f32]>`. Non-finite coordinates map to
    /// `f32::INFINITY` safely.
    #[inline]
    pub fn hyperbolic_distance_key_batch_into<C: AsRef<[f32]>>(
        anchor: &[f32],
        slice_of_coords: &[C],
        out_keys: &mut [f32],
    ) {
        assert!(
            out_keys.len() >= slice_of_coords.len(),
            "Output key slice too small for batch"
        );
        let mut u_sq_raw = 0.0f32;
        for &ui in anchor {
            u_sq_raw += ui * ui;
        }
        if !u_sq_raw.is_finite() {
            for slot in &mut out_keys[..slice_of_coords.len()] {
                *slot = f32::INFINITY;
            }
            return;
        }
        let one_minus_u_sq = 1.0f32 - u_sq_raw.min(MAX_NORM_SQ);
        let dim = anchor.len();

        for (coords, out) in slice_of_coords.iter().zip(out_keys.iter_mut()) {
            let v = coords.as_ref();
            assert_eq!(v.len(), dim, "Dimension mismatch in hyperbolic batch key");
            let mut diff_sq = 0.0f32;
            let mut v_sq_raw = 0.0f32;
            for j in 0..dim {
                let vj = v[j];
                let d = anchor[j] - vj;
                diff_sq += d * d;
                v_sq_raw += vj * vj;
            }
            if !diff_sq.is_finite() || !v_sq_raw.is_finite() {
                *out = f32::INFINITY;
            } else {
                let denom = one_minus_u_sq * (1.0f32 - v_sq_raw.min(MAX_NORM_SQ));
                *out = diff_sq / denom.max(1e-12);
            }
        }
    }

    /// Allocates a single `Vec<f32>` and computes monotonic hyperbolic ranking keys from `anchor`
    /// across `slice_of_coords` without per-point heap allocations.
    #[inline]
    pub fn hyperbolic_distance_key_batch<C: AsRef<[f32]>>(
        anchor: &[f32],
        slice_of_coords: &[C],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; slice_of_coords.len()];
        Self::hyperbolic_distance_key_batch_into(anchor, slice_of_coords, &mut out);
        out
    }

    /// Zero-allocation batch ranking key evaluation over a flat row-major coordinate buffer
    /// (`flat_coords.len() == out_keys.len() * anchor.len()`).
    #[inline]
    pub fn hyperbolic_distance_key_flat_into(
        anchor: &[f32],
        flat_coords: &[f32],
        out_keys: &mut [f32],
    ) {
        let dim = anchor.len();
        assert!(dim > 0, "Anchor dimension must be non-zero");
        assert_eq!(
            flat_coords.len(),
            out_keys.len() * dim,
            "Flat coordinate buffer length mismatch"
        );
        let mut u_sq_raw = 0.0f32;
        for &ui in anchor {
            u_sq_raw += ui * ui;
        }
        if !u_sq_raw.is_finite() {
            out_keys.fill(f32::INFINITY);
            return;
        }
        let one_minus_u_sq = 1.0f32 - u_sq_raw.min(MAX_NORM_SQ);

        for (v, out) in flat_coords.chunks_exact(dim).zip(out_keys.iter_mut()) {
            let mut diff_sq = 0.0f32;
            let mut v_sq_raw = 0.0f32;
            for j in 0..dim {
                let vj = v[j];
                let d = anchor[j] - vj;
                diff_sq += d * d;
                v_sq_raw += vj * vj;
            }
            if !diff_sq.is_finite() || !v_sq_raw.is_finite() {
                *out = f32::INFINITY;
            } else {
                let denom = one_minus_u_sq * (1.0f32 - v_sq_raw.min(MAX_NORM_SQ));
                *out = diff_sq / denom.max(1e-12);
            }
        }
    }

    /// Fast monotonic key for ranking hyperbolic distance to `other` without transcendental functions (no sqrt/ln/arcosh).
    /// Preserves strict ranking order: argmin d_B(u, v) == argmin key(u, v).
    #[inline(always)]
    pub fn hyperbolic_distance_key(&self, other: &Self) -> f32 {
        Self::hyperbolic_distance_key_coords(&self.coords, &other.coords)
    }

    /// Conversion from Poincaré Ball to Klein Model (where geodesics are Euclidean straight chords):
    /// k = 2 * u / (1 + ||u||^2)
    #[inline]
    pub fn to_klein(&self) -> Vec<f32> {
        let u_sq = self.norm_sq().min(MAX_NORM_SQ);
        let factor = 2.0f32 / (1.0f32 + u_sq);
        self.coords.iter().map(|&x| x * factor).collect()
    }

    /// Conversion from Klein Model back to Poincaré Ball:
    /// u = k / (1 + sqrt(1 - ||k||^2))
    #[inline]
    pub fn from_klein(k: &[f32]) -> Self {
        let mut k_sq = 0.0f32;
        for &x in k {
            k_sq += x * x;
        }
        let k_sq_clamped = k_sq.min(MAX_NORM_SQ);
        let denom = 1.0f32 + (1.0f32 - k_sq_clamped).sqrt();
        let inv_denom = 1.0f32 / denom.max(1e-7);
        let u = k.iter().map(|&x| x * inv_denom).collect();
        Self::new(u)
    }

    /// Exact closed-form O(K) computation of the Einstein Hyperbolic Midpoint
    /// using projective equivalence in the Klein model:
    /// \mu_K = \frac{\sum_k w_k \gamma_k k_k}{\sum_k w_k \gamma_k}, \quad \gamma_k = \frac{1}{\sqrt{1 - ||k_k||^2}}
    pub fn einstein_midpoint(points: &[Self], weights: &[f32]) -> Self {
        assert_eq!(
            points.len(),
            weights.len(),
            "Points and weights count mismatch"
        );
        if points.is_empty() {
            return Self::new(vec![]);
        }
        let dim = points[0].dim();
        for pt in &points[1..] {
            assert_eq!(
                pt.dim(),
                dim,
                "All PoincarePoint inputs to einstein_midpoint must share the same dimension"
            );
        }
        if points.len() == 1 {
            return points[0].clone();
        }

        let mut sum_k = vec![0.0f32; dim];
        let mut sum_gamma = 0.0f32;

        for (pt, &w) in points.iter().zip(weights.iter()) {
            if w <= 0.0 {
                continue;
            }
            let k = pt.to_klein();
            let mut k_sq = 0.0f32;
            for &x in &k {
                k_sq += x * x;
            }
            let gamma = 1.0f32 / (1.0f32 - k_sq.min(MAX_NORM_SQ)).sqrt().max(1e-7);
            let eff_w = w * gamma;

            for i in 0..dim {
                sum_k[i] += eff_w * k[i];
            }
            sum_gamma += eff_w;
        }

        if sum_gamma <= 1e-9 {
            return points[0].clone();
        }

        let inv_sum = 1.0f32 / sum_gamma;
        let mut mean_k = vec![0.0f32; dim];
        for i in 0..dim {
            mean_k[i] = sum_k[i] * inv_sum;
        }

        Self::from_klein(&mean_k)
    }

    /// Riemannian Stochastic Gradient Descent (RSGD) step with Conformal Scaling:
    /// Updates point along Riemannian gradient:
    /// z^{(t+1)} = z^{(t)} - \eta * ((1 - ||z||^2) / 2)^2 * \nabla_E \mathcal{L}
    #[inline]
    pub fn rsgd_step(&mut self, euclid_grad: &[f32], learning_rate: f32) {
        assert_eq!(
            self.dim(),
            euclid_grad.len(),
            "Dimension mismatch in RSGD step"
        );
        let n_sq = self.norm_sq().min(MAX_NORM_SQ);
        let conf = (1.0f32 - n_sq) * 0.5f32;
        let riemann_scale = learning_rate * (conf * conf);

        for (coord, &grad) in self.coords.iter_mut().zip(euclid_grad.iter()) {
            *coord -= riemann_scale * grad;
        }
        self.project_to_ball();
    }

    /// Conformal exponential map from tangent plane at origin T_0(B^d) to ball B^d:
    /// \exp_0(v) = \tanh(||v|| / 2) * (v / ||v||)
    #[inline]
    pub fn exp_map_zero(v: &[f32]) -> Self {
        let mut norm_sq = 0.0f32;
        for &x in v {
            norm_sq += x * x;
        }
        let norm = norm_sq.sqrt();
        let scale = if norm < 1e-9 {
            0.5f32
        } else {
            (norm * 0.5f32).tanh() / norm
        };
        let coords = v.iter().map(|&x| x * scale).collect();
        Self::new(coords)
    }

    /// Conformal logarithmic map from ball B^d to tangent space at origin T_0(B^d):
    /// \log_0(u) = 2 * \operatorname{artanh}(||u||) * (u / ||u||)
    #[inline]
    pub fn log_map_zero(&self) -> Vec<f32> {
        let norm = self.norm().min(1.0 - EPSILON_BOUNDARY);
        let scale = if norm < 1e-9 {
            2.0f32
        } else {
            let artanh = 0.5f32 * ((1.0 + norm) / (1.0 - norm)).ln();
            2.0f32 * artanh / norm
        };
        self.coords.iter().map(|&x| x * scale).collect()
    }
}

/// High-precision boundary clamp for `PoincarePoint64` (keeps `1 - ||x||^2 >= 2e-14` in `f64`).
pub const EPSILON_BOUNDARY_F64: f64 = 1e-14;
pub const MAX_NORM_SQ_F64: f64 = (1.0 - EPSILON_BOUNDARY_F64) * (1.0 - EPSILON_BOUNDARY_F64);

/// Double-precision point in the conformal Poincaré ball `B^d` (curvature `c = -1`).
/// Supports near-boundary regimes (`||x|| = 1 - 10^-k` up to `k = 13`) beyond `f32` precision.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoincarePoint64 {
    pub coords: Vec<f64>,
}

impl AsRef<[f64]> for PoincarePoint64 {
    #[inline(always)]
    fn as_ref(&self) -> &[f64] {
        &self.coords
    }
}

impl PoincarePoint64 {
    /// Creates a new `f64` Poincaré point, projecting inside `||x|| <= 1 - EPSILON_BOUNDARY_F64`.
    pub fn new(coords: Vec<f64>) -> Self {
        let mut pt = Self { coords };
        pt.project_to_ball();
        pt
    }

    pub fn origin(dim: usize) -> Self {
        Self {
            coords: vec![0.0f64; dim],
        }
    }

    #[inline(always)]
    pub fn dim(&self) -> usize {
        self.coords.len()
    }

    #[inline]
    pub fn norm_sq(&self) -> f64 {
        self.coords.iter().map(|&x| x * x).sum()
    }

    #[inline(always)]
    pub fn norm(&self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// Projects inside `||x|| <= 1 - EPSILON_BOUNDARY_F64`, sanitizing `NaN` to `0.0` and `±Inf`.
    pub fn project_to_ball(&mut self) {
        for x in &mut self.coords {
            if x.is_nan() {
                *x = 0.0;
            }
        }
        let n_sq = self.norm_sq();
        if n_sq.is_infinite() {
            let has_inf = self.coords.iter().any(|x| x.is_infinite());
            if has_inf {
                for x in &mut self.coords {
                    *x = if x.is_infinite() { x.signum() } else { 0.0 };
                }
            } else {
                let max_abs = self.coords.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
                if max_abs > 0.0 {
                    for x in &mut self.coords {
                        *x /= max_abs;
                    }
                }
            }
            let scale = (1.0 - EPSILON_BOUNDARY_F64) / self.norm().max(1e-15);
            for x in &mut self.coords {
                *x *= scale;
            }
            return;
        }
        if n_sq >= MAX_NORM_SQ_F64 {
            let scale = (1.0 - EPSILON_BOUNDARY_F64) / n_sq.sqrt().max(1e-15);
            for x in &mut self.coords {
                *x *= scale;
            }
        }
    }

    /// Conformal factor `lambda_x = 2 / ((1 - ||x||)(1 + ||x||))` (factored to avoid cancellation near boundary).
    #[inline]
    pub fn lambda(&self) -> f64 {
        let n_norm = self.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let one_minus_n_sq = (1.0 - n_norm) * (1.0 + n_norm);
        2.0 / one_minus_n_sq.max(1e-30)
    }

    /// Cancellation-free double-precision geodesic distance via `2 * asinh(||u - v|| / sqrt((1-||u||^2)(1-||v||^2)))`.
    pub fn geodesic_distance(&self, other: &Self) -> f64 {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in hyperbolic distance (f64)"
        );
        let diff_sq: f64 = self
            .coords
            .iter()
            .zip(&other.coords)
            .map(|(&u, &v)| {
                let d = u - v;
                d * d
            })
            .sum();
        let u_sq_raw = self.norm_sq();
        let v_sq_raw = other.norm_sq();
        if !diff_sq.is_finite() || !u_sq_raw.is_finite() || !v_sq_raw.is_finite() {
            return f64::INFINITY;
        }
        let u_norm_raw = u_sq_raw.sqrt();
        let v_norm_raw = v_sq_raw.sqrt();
        let u_norm = u_norm_raw.min(1.0 - EPSILON_BOUNDARY_F64);
        let v_norm = v_norm_raw.min(1.0 - EPSILON_BOUNDARY_F64);
        // Factored form (1 - ||u||)(1 + ||u||) avoids squaring cancellation near ||u|| -> 1.
        let one_minus_u_sq = (1.0 - u_norm) * (1.0 + u_norm);
        let one_minus_v_sq = (1.0 - v_norm) * (1.0 + v_norm);
        let denom = (one_minus_u_sq * one_minus_v_sq).max(1e-30);
        2.0 * (diff_sq / denom).sqrt().asinh()
    }

    /// Double-precision Möbius gyrovector addition `u (+) v` clamped inside `||x|| <= 1 - EPSILON_BOUNDARY_F64`.
    /// Uses the cancellation-free denominator identity `(1 - ||u||^2)(1 - ||v||^2) + ||u + v||^2`
    /// with factored `1 - ||x||^2 = (1 - ||x||)(1 + ||x||)` for stability near the boundary.
    pub fn mobius_add(&self, other: &Self) -> Self {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in Mobius addition (f64)"
        );
        let u_norm = self.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let v_norm = other.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let om_u = (1.0 - u_norm) * (1.0 + u_norm);
        let om_v = (1.0 - v_norm) * (1.0 + v_norm);

        let mut s_sq = 0.0f64;
        let mut sv_dot = 0.0f64;
        for (&u, &v) in self.coords.iter().zip(&other.coords) {
            let s = u + v;
            s_sq += s * s;
            sv_dot += s * v;
        }

        let num_u = om_v + 2.0 * sv_dot;
        let num_v = om_u;
        let denom = om_u * om_v + s_sq;
        let inv_denom = 1.0 / denom.max(1e-30);

        let coords: Vec<f64> = self
            .coords
            .iter()
            .zip(&other.coords)
            .map(|(&u, &v)| (num_u * u + num_v * v) * inv_denom)
            .collect();
        Self::new(coords)
    }

    #[inline]
    pub fn to_klein(&self) -> Vec<f64> {
        let u_sq = self.norm_sq().min(MAX_NORM_SQ_F64);
        let factor = 2.0 / (1.0 + u_sq);
        self.coords.iter().map(|&x| x * factor).collect()
    }

    #[inline]
    pub fn from_klein(k: &[f64]) -> Self {
        let k_sq: f64 = k.iter().map(|&x| x * x).sum();
        let k_sq_clamped = k_sq.min(MAX_NORM_SQ_F64);
        let denom = 1.0 + (1.0 - k_sq_clamped).sqrt();
        let inv_denom = 1.0 / denom.max(1e-15);
        Self::new(k.iter().map(|&x| x * inv_denom).collect())
    }

    pub fn einstein_midpoint(points: &[Self], weights: &[f64]) -> Self {
        assert_eq!(
            points.len(),
            weights.len(),
            "Points and weights count mismatch (f64)"
        );
        if points.is_empty() {
            return Self::new(vec![]);
        }
        let dim = points[0].dim();
        for pt in &points[1..] {
            assert_eq!(
                pt.dim(),
                dim,
                "All PoincarePoint64 inputs to einstein_midpoint must share the same dimension"
            );
        }
        if points.len() == 1 {
            return points[0].clone();
        }
        let mut sum_k = vec![0.0f64; dim];
        let mut sum_gamma = 0.0f64;
        for (pt, &w) in points.iter().zip(weights) {
            if w <= 0.0 {
                continue;
            }
            let k = pt.to_klein();
            let k_sq: f64 = k.iter().map(|&x| x * x).sum();
            let gamma = 1.0 / (1.0 - k_sq.min(MAX_NORM_SQ_F64)).sqrt().max(1e-15);
            let eff_w = w * gamma;
            for i in 0..dim {
                sum_k[i] += eff_w * k[i];
            }
            sum_gamma += eff_w;
        }
        if sum_gamma <= 0.0 || !sum_gamma.is_finite() {
            return points[0].clone();
        }
        let inv_sum = 1.0 / sum_gamma;
        let mean_k: Vec<f64> = sum_k.into_iter().map(|s| s * inv_sum).collect();
        Self::from_klein(&mean_k)
    }

    /// Conformal exponential map from tangent space at the origin `T_0(B^d)` to `B^d`:
    /// `exp_0(v) = tanh(||v|| / 2) * (v / ||v||)`.
    #[inline]
    pub fn exp_map_zero(v: &[f64]) -> Self {
        if v.is_empty() {
            return Self::new(vec![]);
        }
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if v_norm == 0.0 || !v_norm.is_finite() {
            return Self::origin(v.len());
        }
        let arg = 0.5 * v_norm;
        let scale = if arg < 1e-9 {
            0.5 * (1.0 - (arg * arg) / 3.0)
        } else {
            arg.tanh() / v_norm
        };
        Self::new(v.iter().map(|&x| x * scale).collect())
    }

    /// Conformal logarithmic map from `B^d` to tangent space at the origin `T_0(B^d)`:
    /// `log_0(u) = 2 * atanh(||u||) * (u / ||u||)`.
    #[inline]
    pub fn log_map_zero(&self) -> Vec<f64> {
        let norm = self.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let scale = if norm < 1e-9 {
            2.0 * (1.0 + (norm * norm) / 3.0)
        } else {
            2.0 * norm.atanh() / norm
        };
        self.coords.iter().map(|&x| x * scale).collect()
    }

    /// Riemannian logarithmic map at arbitrary base point `self` (`x in B^d`):
    /// `log_x(y) = (2 / lambda_x) * atanh(||(-x) (+) y||) * ((-x) (+) y) / ||(-x) (+) y||`,
    /// using factored `2 / lambda_x = (1 - ||x||)(1 + ||x||)` to avoid cancellation near the boundary.
    pub fn log_map(&self, other: &Self) -> Vec<f64> {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in log_map (f64)"
        );
        let neg_x = Self {
            coords: self.coords.iter().map(|&c| -c).collect(),
        };
        let delta = neg_x.mobius_add(other);
        let r = delta.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let x_norm = self.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let two_over_lambda = (1.0 - x_norm) * (1.0 + x_norm);
        let atanh_over_r = if r < 1e-9 {
            1.0 + (r * r) / 3.0
        } else {
            r.atanh() / r
        };
        let scale = two_over_lambda * atanh_over_r;
        delta.coords.iter().map(|&c| c * scale).collect()
    }

    /// Riemannian exponential map at arbitrary base point `self` (`x in B^d`):
    /// `exp_x(v) = x (+) (tanh(lambda_x * ||v|| / 2) * v / ||v||)`.
    pub fn exp_map(&self, tangent: &[f64]) -> Self {
        assert_eq!(
            self.dim(),
            tangent.len(),
            "Dimension mismatch in exp_map (f64)"
        );
        let v_norm = tangent.iter().map(|&t| t * t).sum::<f64>().sqrt();
        if v_norm == 0.0 || !v_norm.is_finite() {
            return self.clone();
        }
        let x_norm = self.norm().min(1.0 - EPSILON_BOUNDARY_F64);
        let one_minus_x_sq = ((1.0 - x_norm) * (1.0 + x_norm)).max(1e-30);
        let half_lambda = 1.0 / one_minus_x_sq;
        let arg = half_lambda * v_norm;
        let scale = if arg < 1e-9 {
            half_lambda * (1.0 - (arg * arg) / 3.0)
        } else {
            arg.tanh() / v_norm
        };
        let step = Self::new(tangent.iter().map(|&t| t * scale).collect());
        self.mobius_add(&step)
    }

    /// Samples `num_steps` points along the exact constant-speed geodesic connecting `self` to `other`.
    pub fn geodesic_arc(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        assert_eq!(
            self.dim(),
            other.dim(),
            "Dimension mismatch in geodesic_arc (f64)"
        );
        match num_steps {
            0 => Vec::new(),
            1 => vec![self.clone()],
            n => {
                let v = self.log_map(other);
                let inv_span = 1.0 / ((n - 1) as f64);
                let mut out = Vec::with_capacity(n);
                out.push(self.clone());
                let mut scaled = vec![0.0f64; self.dim()];
                for i in 1..(n - 1) {
                    let t = (i as f64) * inv_span;
                    for (dst, &src) in scaled.iter_mut().zip(&v) {
                        *dst = src * t;
                    }
                    out.push(self.exp_map(&scaled));
                }
                out.push(other.clone());
                out
            }
        }
    }

    /// Iterative Riemannian Frechet / Karcher mean returning convergence diagnostics alongside
    /// the resulting point (`converged`, `iterations`, `residual_norm`).
    pub fn karcher_mean_with_report(
        points: &[Self],
        weights: &[f64],
        tol: f64,
        max_iter: usize,
    ) -> KarcherMeanReport {
        assert_eq!(
            points.len(),
            weights.len(),
            "Points and weights count mismatch (f64)"
        );
        if points.is_empty() {
            return KarcherMeanReport {
                point: Self::new(vec![]),
                converged: false,
                iterations: 0,
                residual_norm: f64::NAN,
            };
        }
        let dim = points[0].dim();
        for pt in &points[1..] {
            assert_eq!(
                pt.dim(),
                dim,
                "All PoincarePoint64 inputs to karcher_mean must share the same dimension"
            );
        }
        if points.len() == 1 {
            return KarcherMeanReport {
                point: points[0].clone(),
                converged: true,
                iterations: 0,
                residual_norm: 0.0,
            };
        }
        let total_w: f64 = weights
            .iter()
            .copied()
            .filter(|&w| w.is_finite() && w > 0.0)
            .sum();
        if total_w <= 0.0 || !total_w.is_finite() {
            return KarcherMeanReport {
                point: points[0].clone(),
                converged: false,
                iterations: 0,
                residual_norm: f64::NAN,
            };
        }
        let inv_w = 1.0 / total_w;
        let mut mean = Self::einstein_midpoint(points, weights);
        let mut grad = vec![0.0f64; dim];
        let mut step = vec![0.0f64; dim];
        let mut converged = false;
        let mut iterations = 0usize;
        let mut residual_norm = f64::INFINITY;

        for iter in 0..max_iter {
            grad.fill(0.0);
            let mut h_bar = 0.0f64;
            for (pt, &w) in points.iter().zip(weights) {
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                let wn = w * inv_w;
                let log_v = mean.log_map(pt);
                for (g, &lv) in grad.iter_mut().zip(&log_v) {
                    *g += wn * lv;
                }
                let d = mean.geodesic_distance(pt);
                let d_coth_d = if d < 1e-6 {
                    1.0 + (d * d) / 3.0
                } else {
                    d / d.tanh()
                };
                // Mean of radial (1) and transverse (d coth d) Hessian eigenvalues in H^d (K = -1).
                h_bar += wn * 0.5 * (1.0 + d_coth_d);
            }
            let grad_norm = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
            residual_norm = mean.lambda() * grad_norm;
            iterations = iter + 1;
            if residual_norm < tol {
                converged = true;
                break;
            }
            let alpha = (1.0 / h_bar.max(1.0)).min(1.0);
            for (dst, &g) in step.iter_mut().zip(&grad) {
                *dst = g * alpha;
            }
            mean = mean.exp_map(&step);
        }
        KarcherMeanReport {
            point: mean,
            converged,
            iterations,
            residual_norm,
        }
    }

    /// Iterative Riemannian Frechet / Karcher mean minimizing `sum_i w_i * d_B(m, z_i)^2`.
    /// Initialized from the closed-form Einstein barycenter (`einstein_midpoint`) and stabilized
    /// in negative curvature (`K = -1`) with curvature-aware step damping `1 / mean(0.5 * (1 + d coth d))`.
    pub fn karcher_mean(points: &[Self], weights: &[f64], tol: f64, max_iter: usize) -> Self {
        Self::karcher_mean_with_report(points, weights, tol, max_iter).point
    }
}

/// Convergence report returned by `PoincarePoint64::karcher_mean_with_report`.
#[derive(Debug, Clone, PartialEq)]
pub struct KarcherMeanReport {
    pub point: PoincarePoint64,
    pub converged: bool,
    pub iterations: usize,
    pub residual_norm: f64,
}
