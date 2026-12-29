// ============================================================================
// VERSORC-MATH: DISCRETE DIFFERENTIAL GEOMETRY & FLOWS ON 2D MANIFOLD GRIDS
// License: Apache-2.0
// ============================================================================

//! Domain-agnostic discrete differential geometry on NaN-masked 2D grids
//! `(rows, cols)` supplied as contiguous row-major `f64` slices.
//!
//! Provides:
//! - Discrete gradient and Hessian respecting missing (`NaN`) cells.
//! - Monge-patch Gaussian (`K`) and Mean (`H`) curvature fields.
//! - Induced pullback metric tensor `g_ij = d_i x . d_j x` for `(rows, cols, D)` descriptor grids.
//! - Steepest-descent flow paths and basin-of-attraction segmentation (8-neighbor).

use std::error::Error;
use std::fmt;

/// Error modes for constructing or querying a 2D manifold grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifoldGridError {
    /// `rows == 0` or `cols == 0`.
    EmptyGrid,
    /// Slice length does not match `rows * cols` (or `rows * cols * dim`).
    LengthMismatch { expected: usize, got: usize },
    /// Grid spacing `dr` or `dc` is non-finite or `<= 0.0`.
    InvalidSpacing,
    /// Descriptor dimension `dim` is zero.
    ZeroDescriptorDim,
    /// Seed coordinate `(r, c)` lies outside grid bounds.
    OutOfBounds { r: usize, c: usize },
}

impl fmt::Display for ManifoldGridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGrid => write!(f, "grid dimensions must be non-zero"),
            Self::LengthMismatch { expected, got } => {
                write!(f, "slice length mismatch (expected {expected}, got {got})")
            }
            Self::InvalidSpacing => write!(f, "grid spacing dr and dc must be finite and > 0"),
            Self::ZeroDescriptorDim => write!(f, "descriptor dimension must be non-zero"),
            Self::OutOfBounds { r, c } => write!(f, "grid index ({r}, {c}) is out of bounds"),
        }
    }
}

impl Error for ManifoldGridError {}

/// Discrete first and second derivatives at every grid cell (`NaN` where undefined).
#[derive(Debug, Clone)]
pub struct GridDerivatives2D {
    pub rows: usize,
    pub cols: usize,
    pub d_r: Vec<f64>,
    pub d_c: Vec<f64>,
    pub d_rr: Vec<f64>,
    pub d_rc: Vec<f64>,
    pub d_cc: Vec<f64>,
    /// True where both first derivatives used symmetric central differences (`O(h^2)`).
    pub is_interior_stencil: Vec<bool>,
}

/// Streamline coordinate sequence paired with its explicit termination reason.
pub type FlowPathWithStatus = (Vec<(usize, usize)>, FlowTermination);

/// Explicit termination reason for a discrete steepest-descent streamline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowTermination {
    /// Stopped at a local minimum with no strictly lower 8-neighbor.
    MinimumReached,
    /// Stopped at a grid/mask boundary minimum (adjacent to out-of-bounds or `NaN` cell).
    HitBoundary,
    /// Exhausted `max_steps` transitions before reaching a local minimum.
    MaxSteps,
    /// Seed coordinate lay on a masked (`NaN`/non-finite) cell.
    MaskedSeed,
    /// Revisited a previously visited cell during descent.
    CycleDetected,
}

impl FlowTermination {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MinimumReached => "minimum_reached",
            Self::HitBoundary => "hit_boundary",
            Self::MaxSteps => "max_steps",
            Self::MaskedSeed => "masked_seed",
            Self::CycleDetected => "cycle_detected",
        }
    }
}

/// Gaussian (`K`) and Mean (`H`) curvature fields on a 2D Monge patch `(r, c, phi(r, c))`.
///
/// Sign convention matches the upward unit normal:
/// - Convex bowl minimum (`phi = r^2 + c^2`): `K > 0`, `H > 0`.
/// - Saddle (`phi = r^2 - c^2`): `K < 0`.
/// - Concave maximum (`phi = -r^2 - c^2`): `K > 0`, `H < 0`.
#[derive(Debug, Clone)]
pub struct GridCurvature2D {
    pub rows: usize,
    pub cols: usize,
    pub gaussian_k: Vec<f64>,
    pub mean_h: Vec<f64>,
}

/// Induced 2x2 symmetric pullback metric tensor `g_ij = d_i x . d_j x` across a `(rows, cols, D)` grid.
#[derive(Debug, Clone)]
pub struct PullbackMetric2D {
    pub rows: usize,
    pub cols: usize,
    pub g_rr: Vec<f64>,
    pub g_rc: Vec<f64>,
    pub g_cc: Vec<f64>,
    /// Riemannian area element `sqrt(max(g_rr * g_cc - g_rc^2, 0))` (`NaN` where metric is undefined).
    pub area_element: Vec<f64>,
}

/// Result of steepest-descent basin-of-attraction segmentation on a scalar 2D grid.
#[derive(Debug, Clone)]
pub struct BasinSegmentation2D {
    pub rows: usize,
    pub cols: usize,
    /// Basin index for each finite cell (`None` for `NaN` / non-finite cells).
    pub labels: Vec<Option<usize>>,
    /// Coordinates `(r, c)` of each discovered local minimum sink.
    pub sinks: Vec<(usize, usize)>,
}

/// NaN-masked scalar field `phi(r, c)` defined on a regular 2D grid with spacings `(dr, dc)`.
#[derive(Debug, Clone)]
pub struct ManifoldGrid2D {
    pub rows: usize,
    pub cols: usize,
    pub dr: f64,
    pub dc: f64,
    pub values: Vec<f64>,
}

impl ManifoldGrid2D {
    /// Creates a new grid from contiguous row-major `values` (`len == rows * cols`).
    /// Non-finite entries (`NaN`/`Inf`) act as masked/missing cells.
    pub fn new(
        rows: usize,
        cols: usize,
        dr: f64,
        dc: f64,
        values: Vec<f64>,
    ) -> Result<Self, ManifoldGridError> {
        if rows == 0 || cols == 0 {
            return Err(ManifoldGridError::EmptyGrid);
        }
        if !dr.is_finite() || !dc.is_finite() || dr <= 0.0 || dc <= 0.0 {
            return Err(ManifoldGridError::InvalidSpacing);
        }
        let expected = rows.saturating_mul(cols);
        if values.len() != expected {
            return Err(ManifoldGridError::LengthMismatch {
                expected,
                got: values.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            dr,
            dc,
            values,
        })
    }

    #[inline(always)]
    fn idx(&self, r: usize, c: usize) -> usize {
        r * self.cols + c
    }

    #[inline]
    fn get_finite(&self, r: isize, c: isize) -> Option<f64> {
        if r < 0 || c < 0 || (r as usize) >= self.rows || (c as usize) >= self.cols {
            return None;
        }
        let v = self.values[self.idx(r as usize, c as usize)];
        if v.is_finite() {
            Some(v)
        } else {
            None
        }
    }

    /// Computes discrete gradient and Hessian at each finite cell, using central differences
    /// in the interior and one-sided first differences at valid mask boundaries.
    /// Second derivatives require both adjacent collinear neighbors and return `NaN` otherwise.
    pub fn discrete_gradient_and_hessian(&self) -> GridDerivatives2D {
        let n = self.rows * self.cols;
        let mut d_r = vec![f64::NAN; n];
        let mut d_c = vec![f64::NAN; n];
        let mut d_rr = vec![f64::NAN; n];
        let mut d_rc = vec![f64::NAN; n];
        let mut d_cc = vec![f64::NAN; n];
        let mut is_interior_stencil = vec![false; n];

        let inv_dr = 1.0 / self.dr;
        let inv_dc = 1.0 / self.dc;
        let inv_dr2 = inv_dr * inv_dr;
        let inv_dc2 = inv_dc * inv_dc;
        let inv_4drdc = 0.25 * inv_dr * inv_dc;

        for r in 0..self.rows {
            let ri = r as isize;
            for c in 0..self.cols {
                let ci = c as isize;
                let k = self.idx(r, c);
                let Some(center) = self.get_finite(ri, ci) else {
                    continue;
                };

                let central_r = match (self.get_finite(ri - 1, ci), self.get_finite(ri + 1, ci)) {
                    (Some(rm), Some(rp)) => {
                        d_r[k] = 0.5 * (rp - rm) * inv_dr;
                        d_rr[k] = (rp - 2.0 * center + rm) * inv_dr2;
                        true
                    }
                    (None, Some(rp)) => {
                        d_r[k] = (rp - center) * inv_dr;
                        false
                    }
                    (Some(rm), None) => {
                        d_r[k] = (center - rm) * inv_dr;
                        false
                    }
                    (None, None) => false,
                };

                let central_c = match (self.get_finite(ri, ci - 1), self.get_finite(ri, ci + 1)) {
                    (Some(cm), Some(cp)) => {
                        d_c[k] = 0.5 * (cp - cm) * inv_dc;
                        d_cc[k] = (cp - 2.0 * center + cm) * inv_dc2;
                        true
                    }
                    (None, Some(cp)) => {
                        d_c[k] = (cp - center) * inv_dc;
                        false
                    }
                    (Some(cm), None) => {
                        d_c[k] = (center - cm) * inv_dc;
                        false
                    }
                    (None, None) => false,
                };
                is_interior_stencil[k] = central_r && central_c;

                if let (Some(pp), Some(pm), Some(mp), Some(mm)) = (
                    self.get_finite(ri + 1, ci + 1),
                    self.get_finite(ri + 1, ci - 1),
                    self.get_finite(ri - 1, ci + 1),
                    self.get_finite(ri - 1, ci - 1),
                ) {
                    d_rc[k] = (pp - pm - mp + mm) * inv_4drdc;
                }
            }
        }

        GridDerivatives2D {
            rows: self.rows,
            cols: self.cols,
            d_r,
            d_c,
            d_rr,
            d_rc,
            d_cc,
            is_interior_stencil,
        }
    }

    /// Computes Gaussian (`K`) and Mean (`H`) curvatures of the Monge patch `(r, c, phi(r, c))`.
    /// Cells where any required first or second derivative is undefined return `NaN`.
    pub fn gaussian_and_mean_curvature(&self) -> GridCurvature2D {
        let derivs = self.discrete_gradient_and_hessian();
        let n = self.rows * self.cols;
        let mut gaussian_k = vec![f64::NAN; n];
        let mut mean_h = vec![f64::NAN; n];

        for k in 0..n {
            let pr = derivs.d_r[k];
            let pc = derivs.d_c[k];
            let prr = derivs.d_rr[k];
            let prc = derivs.d_rc[k];
            let pcc = derivs.d_cc[k];
            if !pr.is_finite()
                || !pc.is_finite()
                || !prr.is_finite()
                || !prc.is_finite()
                || !pcc.is_finite()
            {
                continue;
            }
            let pr2 = pr * pr;
            let pc2 = pc * pc;
            let det_i = 1.0 + pr2 + pc2;
            gaussian_k[k] = (prr * pcc - prc * prc) / (det_i * det_i);
            mean_h[k] = ((1.0 + pr2) * pcc - 2.0 * pr * pc * prc + (1.0 + pc2) * prr)
                / (2.0 * det_i.powf(1.5));
        }

        GridCurvature2D {
            rows: self.rows,
            cols: self.cols,
            gaussian_k,
            mean_h,
        }
    }

    /// Returns the steepest-descent 8-neighbor `(nr, nc)` strictly lowering `phi`,
    /// normalized by physical step length (`dr`, `dc`, `hypot(dr, dc)`).
    fn steepest_descent_neighbor(&self, r: usize, c: usize) -> Option<(usize, usize)> {
        let center = self.get_finite(r as isize, c as isize)?;
        let ri = r as isize;
        let ci = c as isize;
        let diag = self.dr.hypot(self.dc);
        let mut best_slope = 0.0f64; // must be strictly negative to descend
        let mut best: Option<(usize, usize)> = None;

        for dr_i in -1isize..=1 {
            for dc_i in -1isize..=1 {
                if dr_i == 0 && dc_i == 0 {
                    continue;
                }
                let Some(val) = self.get_finite(ri + dr_i, ci + dc_i) else {
                    continue;
                };
                if val >= center {
                    continue;
                }
                let step = match (dr_i != 0, dc_i != 0) {
                    (true, true) => diag,
                    (true, false) => self.dr,
                    (false, true) => self.dc,
                    (false, false) => unreachable!(),
                };
                let slope = (val - center) / step;
                if slope < best_slope {
                    best_slope = slope;
                    best = Some(((ri + dr_i) as usize, (ci + dc_i) as usize));
                }
            }
        }
        best
    }

    fn touches_mask_or_boundary(&self, r: usize, c: usize) -> bool {
        let ri = r as isize;
        let ci = c as isize;
        for dr_i in -1isize..=1 {
            for dc_i in -1isize..=1 {
                if dr_i == 0 && dc_i == 0 {
                    continue;
                }
                if self.get_finite(ri + dr_i, ci + dc_i).is_none() {
                    return true;
                }
            }
        }
        false
    }

    /// Traces steepest-descent paths from each seed `(r, c)` and returns explicit termination
    /// reasons (`MinimumReached`, `HitBoundary`, `MaxSteps`, `MaskedSeed`, `CycleDetected`).
    pub fn gradient_flow_paths_with_status(
        &self,
        seeds: &[(usize, usize)],
        max_steps: usize,
    ) -> Result<Vec<FlowPathWithStatus>, ManifoldGridError> {
        let mut results = Vec::with_capacity(seeds.len());
        for &(sr, sc) in seeds {
            if sr >= self.rows || sc >= self.cols {
                return Err(ManifoldGridError::OutOfBounds { r: sr, c: sc });
            }
            if self.get_finite(sr as isize, sc as isize).is_none() {
                results.push((Vec::new(), FlowTermination::MaskedSeed));
                continue;
            }
            let mut path = vec![(sr, sc)];
            let (mut r, mut c) = (sr, sc);
            let mut status = FlowTermination::MaxSteps;
            for _ in 0..max_steps {
                let Some((nr, nc)) = self.steepest_descent_neighbor(r, c) else {
                    status = if self.touches_mask_or_boundary(r, c) {
                        FlowTermination::HitBoundary
                    } else {
                        FlowTermination::MinimumReached
                    };
                    break;
                };
                if path.contains(&(nr, nc)) {
                    status = FlowTermination::CycleDetected;
                    break;
                }
                path.push((nr, nc));
                r = nr;
                c = nc;
            }
            results.push((path, status));
        }
        Ok(results)
    }

    /// Traces steepest-descent paths from each seed `(r, c)` until a local minimum is reached
    /// or `max_steps` transitions are taken.
    pub fn gradient_flow_paths(
        &self,
        seeds: &[(usize, usize)],
        max_steps: usize,
    ) -> Result<Vec<Vec<(usize, usize)>>, ManifoldGridError> {
        self.gradient_flow_paths_with_status(seeds, max_steps)
            .map(|res| res.into_iter().map(|(path, _)| path).collect())
    }

    /// Segments all finite grid cells into basins of attraction under 8-neighbor steepest descent.
    /// Uses path-compressed memoization (`O(rows * cols)`).
    pub fn basin_segmentation(&self) -> BasinSegmentation2D {
        let n = self.rows * self.cols;
        let mut labels: Vec<Option<usize>> = vec![None; n];
        let mut sinks: Vec<(usize, usize)> = Vec::new();
        let mut chain: Vec<usize> = Vec::new();

        for r in 0..self.rows {
            for c in 0..self.cols {
                let start = self.idx(r, c);
                if labels[start].is_some() || self.get_finite(r as isize, c as isize).is_none() {
                    continue;
                }
                chain.clear();
                let (mut cur_r, mut cur_c) = (r, c);
                let basin_id = loop {
                    let k = self.idx(cur_r, cur_c);
                    if let Some(existing) = labels[k] {
                        break existing;
                    }
                    chain.push(k);
                    if let Some((nr, nc)) = self.steepest_descent_neighbor(cur_r, cur_c) {
                        cur_r = nr;
                        cur_c = nc;
                    } else {
                        let id = sinks.len();
                        sinks.push((cur_r, cur_c));
                        break id;
                    }
                };
                for node in &chain {
                    labels[*node] = Some(basin_id);
                }
            }
        }

        BasinSegmentation2D {
            rows: self.rows,
            cols: self.cols,
            labels,
            sinks,
        }
    }
}

/// Computes the induced 2x2 pullback metric `g_ij = d_i x . d_j x` across a contiguous
/// row-major `(rows, cols, dim)` descriptor array, respecting cells containing non-finite values.
pub fn pullback_metric_2d(
    descriptors: &[f64],
    rows: usize,
    cols: usize,
    dim: usize,
    dr: f64,
    dc: f64,
) -> Result<PullbackMetric2D, ManifoldGridError> {
    if rows == 0 || cols == 0 {
        return Err(ManifoldGridError::EmptyGrid);
    }
    if dim == 0 {
        return Err(ManifoldGridError::ZeroDescriptorDim);
    }
    if !dr.is_finite() || !dc.is_finite() || dr <= 0.0 || dc <= 0.0 {
        return Err(ManifoldGridError::InvalidSpacing);
    }
    let expected = rows.saturating_mul(cols).saturating_mul(dim);
    if descriptors.len() != expected {
        return Err(ManifoldGridError::LengthMismatch {
            expected,
            got: descriptors.len(),
        });
    }

    let cell_slice = |r: isize, c: isize| -> Option<&[f64]> {
        if r < 0 || c < 0 || (r as usize) >= rows || (c as usize) >= cols {
            return None;
        }
        let base = ((r as usize) * cols + (c as usize)) * dim;
        let s = &descriptors[base..base + dim];
        if s.iter().all(|v| v.is_finite()) {
            Some(s)
        } else {
            None
        }
    };

    let n = rows * cols;
    let mut g_rr = vec![f64::NAN; n];
    let mut g_rc = vec![f64::NAN; n];
    let mut g_cc = vec![f64::NAN; n];
    let mut area_element = vec![f64::NAN; n];
    let mut dx_r = vec![0.0f64; dim];
    let mut dx_c = vec![0.0f64; dim];

    let inv_dr = 1.0 / dr;
    let inv_dc = 1.0 / dc;

    for r in 0..rows {
        let ri = r as isize;
        for c in 0..cols {
            let ci = c as isize;
            let Some(center) = cell_slice(ri, ci) else {
                continue;
            };

            let has_r = match (cell_slice(ri - 1, ci), cell_slice(ri + 1, ci)) {
                (Some(rm), Some(rp)) => {
                    for d in 0..dim {
                        dx_r[d] = 0.5 * (rp[d] - rm[d]) * inv_dr;
                    }
                    true
                }
                (None, Some(rp)) => {
                    for d in 0..dim {
                        dx_r[d] = (rp[d] - center[d]) * inv_dr;
                    }
                    true
                }
                (Some(rm), None) => {
                    for d in 0..dim {
                        dx_r[d] = (center[d] - rm[d]) * inv_dr;
                    }
                    true
                }
                (None, None) => false,
            };

            let has_c = match (cell_slice(ri, ci - 1), cell_slice(ri, ci + 1)) {
                (Some(cm), Some(cp)) => {
                    for d in 0..dim {
                        dx_c[d] = 0.5 * (cp[d] - cm[d]) * inv_dc;
                    }
                    true
                }
                (None, Some(cp)) => {
                    for d in 0..dim {
                        dx_c[d] = (cp[d] - center[d]) * inv_dc;
                    }
                    true
                }
                (Some(cm), None) => {
                    for d in 0..dim {
                        dx_c[d] = (center[d] - cm[d]) * inv_dc;
                    }
                    true
                }
                (None, None) => false,
            };

            if !has_r || !has_c {
                continue;
            }

            let mut grr = 0.0f64;
            let mut grc = 0.0f64;
            let mut gcc = 0.0f64;
            for d in 0..dim {
                grr += dx_r[d] * dx_r[d];
                grc += dx_r[d] * dx_c[d];
                gcc += dx_c[d] * dx_c[d];
            }
            let k = r * cols + c;
            g_rr[k] = grr;
            g_rc[k] = grc;
            g_cc[k] = gcc;
            area_element[k] = (grr * gcc - grc * grc).max(0.0).sqrt();
        }
    }

    Ok(PullbackMetric2D {
        rows,
        cols,
        g_rr,
        g_rc,
        g_cc,
        area_element,
    })
}
