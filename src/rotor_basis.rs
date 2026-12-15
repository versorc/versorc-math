// ============================================================================
// VERSORC-MATH: Cl(3,0) ROTOR BASIS FOR TWO-CENTER QUANTUM INTEGRALS
// License: Apache-2.0
// ============================================================================

//! Branchless, trigonometry-free $\mathrm{Cl}(3,0)$ rotor construction for aligning
//! a local diatomic axis $\mathbf{e}_3$ with an arbitrary internuclear vector
//! $\mathbf{r}_{AB} = (dx, dy, dz)$.
//!
//! # Mathematical Formulation
//! Given unit internuclear direction $\hat{\mathbf{u}} = \mathbf{r}_{AB} / \|\mathbf{r}_{AB}\|$,
//! the minimal-angle rotor in $\mathrm{Spin}(3) \subset \mathrm{Cl}(3,0)$ mapping
//! $\mathbf{e}_3 \mapsto \hat{\mathbf{u}}$ is:
//! $$R = \frac{1 + \hat{\mathbf{u}}\mathbf{e}_3}{\|1 + \hat{\mathbf{u}}\mathbf{e}_3\|}$$
//! with squared norm $\|1 + \hat{\mathbf{u}}\mathbf{e}_3\|^2 = 2(1 + u_z)$, requiring
//! zero trigonometric calls (`sin`, `cos`, `atan2`) and a single reciprocal square root.
//! For the antiparallel singularity ($1 + u_z < \epsilon$), a branchless fallback
//! selects the $180^\circ$ rotor $R = \mathbf{e}_{31}$.

/// Minimum-angle unit rotor in $\mathrm{Cl}(3,0)$ represented in the even subalgebra
/// basis $\{1, \mathbf{e}_{23}, \mathbf{e}_{31}, \mathbf{e}_{12}\}$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Cl3Rotor {
    /// Scalar part $s$.
    pub s: f64,
    /// Bivector $\mathbf{e}_{23}$ component.
    pub b23: f64,
    /// Bivector $\mathbf{e}_{31}$ component.
    pub b31: f64,
    /// Bivector $\mathbf{e}_{12}$ component.
    pub b12: f64,
}

impl Cl3Rotor {
    /// Identity rotor $R = 1$.
    pub const IDENTITY: Self = Self {
        s: 1.0,
        b23: 0.0,
        b31: 0.0,
        b12: 0.0,
    };

    /// Constructs the minimal $\mathrm{Cl}(3,0)$ rotor aligning $\mathbf{e}_3 = (0, 0, 1)$
    /// with the displacement vector `(dx, dy, dz)` without trigonometry.
    ///
    /// Returns `(rotor, r)` where `r = sqrt(dx^2 + dy^2 + dz^2)`.
    /// If `r < 1e-12`, returns `(Cl3Rotor::IDENTITY, 0.0)`.
    #[inline]
    pub fn align_z_to_vec(dx: f64, dy: f64, dz: f64) -> (Self, f64) {
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 < 1e-24 {
            return (Self::IDENTITY, 0.0);
        }
        let r = r2.sqrt();
        (Self::align_z_to_vec_with_r(dx, dy, dz, r), r)
    }

    /// Constructs the minimal $\mathrm{Cl}(3,0)$ rotor aligning $\mathbf{e}_3 = (0, 0, 1)$
    /// with `(dx, dy, dz)` using a precomputed norm `r = sqrt(dx^2 + dy^2 + dz^2)`.
    #[inline]
    pub fn align_z_to_vec_with_r(dx: f64, dy: f64, dz: f64, r: f64) -> Self {
        if r < 1e-12 {
            return Self::IDENTITY;
        }
        let inv_r = 1.0 / r;
        Self::align_z_to_unit_vec(dx * inv_r, dy * inv_r, dz * inv_r)
    }

    /// Constructs the minimal $\mathrm{Cl}(3,0)$ rotor aligning $\mathbf{e}_3 = (0, 0, 1)$
    /// with an already normalized unit vector `(ux, uy, uz)`.
    ///
    /// Uses a branchless antiparallel fallback to $R = \mathbf{e}_{31}$ when $1 + u_z < 10^{-28}$.
    #[inline]
    pub fn align_z_to_unit_vec(ux: f64, uy: f64, uz: f64) -> Self {
        // Avoid catastrophic cancellation in (1 + uz) near the antiparallel pole uz -> -1
        // via the exact identity: 1 + uz = (ux^2 + uy^2) / (1 - uz) for uz < 0.
        let one_plus_uz = if uz >= 0.0 {
            1.0 + uz
        } else {
            (ux * ux + uy * uy) / (1.0 - uz)
        };
        // Branchless mask only for exact antiparallel singularity u == -e3
        let is_antiparallel = one_plus_uz < 1e-28;
        let safe_denom = if is_antiparallel {
            2.0
        } else {
            2.0 * one_plus_uz
        };
        let inv_norm = 1.0 / safe_denom.sqrt();

        let s_reg = one_plus_uz * inv_norm;
        let b23_reg = uy * inv_norm;
        let b31_reg = -ux * inv_norm;

        // Antiparallel fallback: R = e_{31} (180 deg rotation about e_2)
        let s = if is_antiparallel { 0.0 } else { s_reg };
        let b23 = if is_antiparallel { 0.0 } else { b23_reg };
        let b31 = if is_antiparallel { 1.0 } else { b31_reg };

        Self {
            s,
            b23,
            b31,
            b12: 0.0,
        }
    }

    /// Geometric product $R_{\text{out}} = \text{self} \cdot \text{rhs}$ in the even
    /// subalgebra of $\mathrm{Cl}(3,0)$.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            s: self.s * rhs.s - self.b23 * rhs.b23 - self.b31 * rhs.b31 - self.b12 * rhs.b12,
            b23: self.s * rhs.b23 + self.b23 * rhs.s - self.b31 * rhs.b12 + self.b12 * rhs.b31,
            b31: self.s * rhs.b31 + self.b31 * rhs.s - self.b12 * rhs.b23 + self.b23 * rhs.b12,
            b12: self.s * rhs.b12 + self.b12 * rhs.s - self.b23 * rhs.b31 + self.b31 * rhs.b23,
        }
    }

    /// Fast 4-scalar renormalization ($R \leftarrow R / \|R\|$) using a single
    /// first-order Newton-Raphson reciprocal square root step when near the unit sphere,
    /// falling back to exact `1.0 / sqrt(n2)` if drift exceeds $10^{-4}$.
    #[inline]
    pub fn renormalize(&mut self) {
        let n2 = self.s * self.s + self.b23 * self.b23 + self.b31 * self.b31 + self.b12 * self.b12;
        if n2 <= 1e-30 {
            *self = Self::IDENTITY;
            return;
        }
        let inv = if (n2 - 1.0).abs() < 1e-4 {
            0.5 * (3.0 - n2)
        } else {
            1.0 / n2.sqrt()
        };
        self.s *= inv;
        self.b23 *= inv;
        self.b31 *= inv;
        self.b12 *= inv;
    }

    /// Applies the sandwich product $v' = R v \widetilde{R}$ to a 3D vector `v`.
    #[inline]
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        // Map Cl(3,0) rotor R = s + b23 e23 + b31 e31 + b12 e12
        // to quaternion q = (w, qx, qy, qz) = (s, -b23, -b31, -b12)
        // since e23*v = -i*v in standard Hamilton convention, etc.
        let w = self.s;
        let qx = -self.b23;
        let qy = -self.b31;
        let qz = -self.b12;

        // t = 2 * cross(q_vec, v)
        let tx = 2.0 * (qy * v[2] - qz * v[1]);
        let ty = 2.0 * (qz * v[0] - qx * v[2]);
        let tz = 2.0 * (qx * v[1] - qy * v[0]);

        // v' = v + w * t + cross(q_vec, t)
        [
            v[0] + w * tx + (qy * tz - qz * ty),
            v[1] + w * ty + (qz * tx - qx * tz),
            v[2] + w * tz + (qx * ty - qy * tx),
        ]
    }

    /// Computes the orthonormal rotated basis vectors `[e1', e2', e3']`
    /// where `e3'` is aligned with $\hat{\mathbf{u}}$ and $\det([e1', e2', e3']) = +1$.
    #[inline]
    pub fn to_basis_vectors(&self) -> [[f64; 3]; 3] {
        let s = self.s;
        let x = -self.b23;
        let y = -self.b31;
        let z = -self.b12;

        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let sx = s * x;
        let sy = s * y;
        let sz = s * z;

        let e1 = [1.0 - 2.0 * (yy + zz), 2.0 * (xy + sz), 2.0 * (xz - sy)];
        let e2 = [2.0 * (xy - sz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + sx)];
        let e3 = [2.0 * (xz + sy), 2.0 * (yz - sx), 1.0 - 2.0 * (xx + yy)];
        [e1, e2, e3]
    }

    /// Returns the 3x3 rotation matrix ordered for MOPAC two-center diatomic multipoles:
    /// `p[0] = e3'` (local $\sigma$ axis along $\hat{\mathbf{u}}$),
    /// `p[1] = e1'` (local $\pi_1$),
    /// `p[2] = e2'` (local $\pi_2$).
    ///
    /// Notice `[p[0], p[1], p[2]]` is an even cyclic permutation of `[e1', e2', e3']`,
    /// preserving $\det(P) = +1$ and $P^T P = I_3$.
    #[inline]
    pub fn to_mopac_p_matrix(&self) -> [[f64; 3]; 3] {
        if self.b12 == 0.0 {
            // Fast path for pure-tilt rotors (b12 == 0): avoids all z-terms.
            let s = self.s;
            let x = -self.b23;
            let y = -self.b31;
            let xx = x * x;
            let yy = y * y;
            let xy = x * y;
            let sx = s * x;
            let sy = s * y;
            let e1 = [1.0 - 2.0 * yy, 2.0 * xy, -2.0 * sy];
            let e2 = [2.0 * xy, 1.0 - 2.0 * xx, 2.0 * sx];
            let e3 = [2.0 * sy, -2.0 * sx, 1.0 - 2.0 * (xx + yy)];
            return [e3, e1, e2];
        }
        let [e1, e2, e3] = self.to_basis_vectors();
        [e3, e1, e2]
    }

    /// Algebraic zero-`sqrt` fast path derived directly from the $\mathrm{Cl}(3,0)$ rotor
    /// $R = (1 + \hat{\mathbf{u}}\mathbf{e}_3)/\sqrt{2(1+u_z)}$, canceling the square root
    /// analytically in the $L=1$ sandwich product.
    ///
    /// For strictly planar vectors (`|dz| <= 1e-14 * r`), uses an exact `z`-decoupled planar gauge
    /// to avoid `~1e-16` out-of-plane noise in periodic planar $\pi$-systems. When pairing $L=1$ and
    /// $L=2$ matrices on the same diatomic bond, prefer [`Self::mopac_pd_from_vec_with_r`] to
    /// guarantee identical $SO(2)$ azimuthal gauge across both shells.
    #[inline]
    pub fn mopac_p_from_vec_with_r(dx: f64, dy: f64, dz: f64, r: f64) -> [[f64; 3]; 3] {
        if r < 1e-12 {
            return [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        }
        let inv_r = 1.0 / r;
        if dz.abs() <= 1e-14 * r {
            // Exact planar xy symmetry preservation (decouples z from xy to avoid ~1e-16
            // out-of-plane noise in periodic planar pi-systems like polyacetylene).
            let ux = dx * inv_r;
            let uy = dy * inv_r;
            return [[ux, uy, 0.0], [0.0, 0.0, -1.0], [-uy, ux, 0.0]];
        }
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let uz = dz * inv_r;
        let use_alt = uz < -0.5;
        let num = if use_alt { 1.0 - uz } else { 1.0 };
        let den = if use_alt { ux * ux + uy * uy } else { 1.0 + uz };
        if den >= 1e-28 {
            let inv_1puz = num / den;
            let xy = -ux * uy * inv_1puz;
            let e1 = [1.0 - ux * ux * inv_1puz, xy, -ux];
            let e2 = [xy, 1.0 - uy * uy * inv_1puz, -uy];
            let e3 = [ux, uy, uz];
            [e3, e1, e2]
        } else {
            // Smooth antiparallel fallback R = e_31 (only for exact |u_xy| < 1e-14)
            [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        }
    }

    #[inline]
    fn mopac_p_from_vec_branchless(dx: f64, dy: f64, dz: f64, r: f64) -> [[f64; 3]; 3] {
        if r < 1e-12 {
            return [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        }
        let inv_r = 1.0 / r;
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let uz = dz * inv_r;
        let use_alt = uz < -0.5;
        let num = if use_alt { 1.0 - uz } else { 1.0 };
        let den = if use_alt { ux * ux + uy * uy } else { 1.0 + uz };
        if den >= 1e-28 {
            let inv_1puz = num / den;
            let xy = -ux * uy * inv_1puz;
            let e1 = [1.0 - ux * ux * inv_1puz, xy, -ux];
            let e2 = [xy, 1.0 - uy * uy * inv_1puz, -uy];
            let e3 = [ux, uy, uz];
            [e3, e1, e2]
        } else {
            // Smooth antiparallel fallback R = e_31 (only for exact |u_xy| < 1e-14)
            [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        }
    }

    /// Zero-`sqrt` $L=2$ ($5 \times 5$) d-orbital rotation matrix directly from `(dx, dy, dz, r)`,
    /// built on top of `mopac_p_from_vec_branchless`.
    #[inline]
    pub fn mopac_d_from_vec_with_r(dx: f64, dy: f64, dz: f64, r: f64) -> [[f64; 5]; 5] {
        let p = Self::mopac_p_from_vec_branchless(dx, dy, dz, r);
        Self::d_matrix_from_mopac_p(&p)
    }

    /// Fused zero-`sqrt` construction of mutually gauge-consistent $L=1$ (`p`) and $L=2$ (`d`)
    /// rotation matrices from a single $\mathrm{Cl}(3,0)$ orthonormal frame.
    ///
    /// Guarantees strict $SO(2)$ azimuthal gauge consistency between `p` and `d` across all
    /// orientations, including exact planar (`dz == 0`) and antiparallel (`uz -> -1`) alignments.
    #[inline]
    pub fn mopac_pd_from_vec_with_r(
        dx: f64,
        dy: f64,
        dz: f64,
        r: f64,
    ) -> ([[f64; 3]; 3], [[f64; 5]; 5]) {
        let p = Self::mopac_p_from_vec_with_r(dx, dy, dz, r);
        let d = Self::d_matrix_from_mopac_p(&p);
        (p, d)
    }

    /// Computes the $L = 2$ (d-orbital, $5 \times 5$) real spherical harmonic rotation matrix
    /// directly from the rotated basis vectors `[e1', e2', e3']` using quadratic forms
    /// and FMA-friendly expressions, without trigonometric Wigner matrices.
    ///
    /// - **Rows (`local_idx`)** follow diatomic local symmetry order:
    ///   `0: dz2 (sigma), 1: dxz (pi1), 2: dyz (pi2), 3: dx2-y2 (delta1), 4: dxy (delta2)`.
    /// - **Columns (`mol_idx`)** match OpenMOPAC molecular d-orbital order:
    ///   `0: dx2-y2, 1: dxz, 2: dz2, 3: dyz, 4: dxy`.
    #[inline]
    pub fn to_d_orbital_matrix(&self) -> [[f64; 5]; 5] {
        let p = self.to_mopac_p_matrix();
        Self::d_matrix_from_mopac_p(&p)
    }

    #[inline]
    fn d_matrix_from_mopac_p(p: &[[f64; 3]; 3]) -> [[f64; 5]; 5] {
        const SQ3: f64 = 1.7320508075688772;
        const PT5_SQ3: f64 = 0.8660254037844386;
        const TWO_INV_SQ3: f64 = 1.1547005383792517;

        let z = p[0];
        let x = p[1];
        let y = p[2];

        let z00 = z[0] * z[0];
        let z11 = z[1] * z[1];
        let z22 = z[2] * z[2];
        let x00 = x[0] * x[0];
        let x11 = x[1] * x[1];
        let x22 = x[2] * x[2];
        let y00 = y[0] * y[0];
        let y11 = y[1] * y[1];
        let y22 = y[2] * y[2];

        let row0 = [
            PT5_SQ3 * (z00 - z11),
            SQ3 * z[0] * z[2],
            z22 - 0.5 * (z00 + z11),
            SQ3 * z[1] * z[2],
            SQ3 * z[0] * z[1],
        ];
        let row1 = [
            x[0] * z[0] - x[1] * z[1],
            x[0] * z[2] + x[2] * z[0],
            TWO_INV_SQ3 * (x[2] * z[2] - 0.5 * (x[0] * z[0] + x[1] * z[1])),
            x[1] * z[2] + x[2] * z[1],
            x[0] * z[1] + x[1] * z[0],
        ];
        let row2 = [
            y[0] * z[0] - y[1] * z[1],
            y[0] * z[2] + y[2] * z[0],
            TWO_INV_SQ3 * (y[2] * z[2] - 0.5 * (y[0] * z[0] + y[1] * z[1])),
            y[1] * z[2] + y[2] * z[1],
            y[0] * z[1] + y[1] * z[0],
        ];
        let row3 = [
            0.5 * ((x00 - x11) - (y00 - y11)),
            x[0] * x[2] - y[0] * y[2],
            PT5_SQ3 * (x22 - y22),
            x[1] * x[2] - y[1] * y[2],
            x[0] * x[1] - y[0] * y[1],
        ];
        let row4 = [
            x[0] * y[0] - x[1] * y[1],
            x[0] * y[2] + x[2] * y[0],
            TWO_INV_SQ3 * (x[2] * y[2] - 0.5 * (x[0] * y[0] + x[1] * y[1])),
            x[1] * y[2] + x[2] * y[1],
            x[0] * y[1] + x[1] * y[0],
        ];

        [row0, row1, row2, row3, row4]
    }
}

/// True Structure-of-Arrays (SoA) batch rotor computation for $N$ diatomic pairs.
///
/// Computes the minimal $\mathrm{Cl}(3,0)$ rotor $R = \frac{1 + \hat{\mathbf{u}}\mathbf{e}_3}{\|1 + \hat{\mathbf{u}}\mathbf{e}_3\|}$
/// and internuclear distance `r` for each pair `(dx[i], dy[i], dz[i])` in a tight
/// auto-vectorizable loop (4 pairs per AVX2 `ymm` register on x86_64).
pub fn align_z_to_vec_batch_soa(
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
    out_s: &mut [f64],
    out_b23: &mut [f64],
    out_b31: &mut [f64],
    out_r: &mut [f64],
) {
    let n = dx.len();
    assert_eq!(dy.len(), n);
    assert_eq!(dz.len(), n);
    assert_eq!(out_s.len(), n);
    assert_eq!(out_b23.len(), n);
    assert_eq!(out_b31.len(), n);
    assert_eq!(out_r.len(), n);

    for i in 0..n {
        let vx = dx[i];
        let vy = dy[i];
        let vz = dz[i];
        let r2 = vx * vx + vy * vy + vz * vz;
        let is_zero = r2 < 1e-24;
        let safe_r2 = if is_zero { 1.0 } else { r2 };
        let r = safe_r2.sqrt();
        let inv_r = 1.0 / r;

        let ux = vx * inv_r;
        let uy = vy * inv_r;
        let uz = vz * inv_r;

        let one_plus_uz = if uz >= 0.0 {
            1.0 + uz
        } else {
            (ux * ux + uy * uy) / (1.0 - uz)
        };
        let is_antiparallel = one_plus_uz < 1e-28;
        let safe_denom = if is_antiparallel {
            2.0
        } else {
            2.0 * one_plus_uz
        };
        let inv_norm = 1.0 / safe_denom.sqrt();

        let s_reg = one_plus_uz * inv_norm;
        let b23_reg = uy * inv_norm;
        let b31_reg = -ux * inv_norm;

        let s = if is_zero {
            1.0
        } else if is_antiparallel {
            0.0
        } else {
            s_reg
        };
        let b23 = if is_zero || is_antiparallel {
            0.0
        } else {
            b23_reg
        };
        let b31 = if is_zero {
            0.0
        } else if is_antiparallel {
            1.0
        } else {
            b31_reg
        };

        out_s[i] = s;
        out_b23[i] = b23;
        out_b31[i] = b31;
        out_r[i] = if is_zero { 0.0 } else { r };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_so3(m: &[[f64; 3]; 3]) {
        for i in 0..3 {
            for j in 0..3 {
                let dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-13,
                    "Orthonormality failed at ({i},{j}): {dot} vs {expected}"
                );
            }
        }
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        assert!((det - 1.0).abs() < 1e-13, "det != +1: {det}");
    }

    fn assert_so5(d: &[[f64; 5]; 5]) {
        for i in 0..5 {
            for j in 0..5 {
                let mut dot = 0.0;
                for k in 0..5 {
                    dot += d[i][k] * d[j][k];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-12,
                    "5x5 D-orbital orthonormality failed at ({i},{j}): {dot} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn test_cl3_rotor_alignment_poles_and_random() {
        let samples: [[f64; 3]; 7] = [
            [0.0, 0.0, 2.5],
            [0.0, 0.0, -2.5],
            [1.4, 0.0, 0.0],
            [0.0, -1.8, 0.0],
            [1.23, -0.77, 2.15],
            [-0.45, 0.92, -1.63],
            [1e-9, -1e-9, -3.0],
        ];
        for v in samples {
            let (rotor, r) = Cl3Rotor::align_z_to_vec(v[0], v[1], v[2]);
            let norm = (rotor.s * rotor.s
                + rotor.b23 * rotor.b23
                + rotor.b31 * rotor.b31
                + rotor.b12 * rotor.b12)
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-14);

            let e3_rot = rotor.rotate_vec([0.0, 0.0, 1.0]);
            assert!((e3_rot[0] - v[0] / r).abs() < 1e-13);
            assert!((e3_rot[1] - v[1] / r).abs() < 1e-13);
            assert!((e3_rot[2] - v[2] / r).abs() < 1e-13);

            let p = rotor.to_mopac_p_matrix();
            assert_so3(&p);
            assert!((p[0][0] - v[0] / r).abs() < 1e-13);
            assert!((p[0][1] - v[1] / r).abs() < 1e-13);
            assert!((p[0][2] - v[2] / r).abs() < 1e-13);

            let d = rotor.to_d_orbital_matrix();
            assert_so5(&d);
        }
    }

    #[test]
    fn test_soa_batch_matches_scalar_rotor() {
        let dx = [0.0, 0.0, 1.2, -0.5, 0.0];
        let dy = [0.0, 0.0, -0.7, 0.9, 0.0];
        let dz = [1.5, -1.5, 2.1, -1.6, 0.0];
        let n = dx.len();
        let mut s = vec![0.0; n];
        let mut b23 = vec![0.0; n];
        let mut b31 = vec![0.0; n];
        let mut r = vec![0.0; n];

        align_z_to_vec_batch_soa(&dx, &dy, &dz, &mut s, &mut b23, &mut b31, &mut r);

        for i in 0..n {
            let (rot, r_sc) = Cl3Rotor::align_z_to_vec(dx[i], dy[i], dz[i]);
            assert!((s[i] - rot.s).abs() < 1e-14);
            assert!((b23[i] - rot.b23).abs() < 1e-14);
            assert!((b31[i] - rot.b31).abs() < 1e-14);
            assert!((r[i] - r_sc).abs() < 1e-14);
        }
    }

    #[test]
    fn test_mopac_pd_fused_gauge_consistency_planar_and_poles() {
        let samples: [[f64; 3]; 8] = [
            [1.33, 0.0, 0.0],
            [-1.33, 0.0, 0.0],
            [0.0, 1.8, 0.0],
            [-0.7, 1.1, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
            [1e-9, -1e-9, -2.0],
            [0.45, -1.23, 0.89],
        ];
        for [dx, dy, dz] in samples {
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let (p, d) = Cl3Rotor::mopac_pd_from_vec_with_r(dx, dy, dz, r);
            assert_so3(&p);
            assert_so5(&d);
            // Verify d matches d_matrix_from_mopac_p(&p) identically (strict SO(2) gauge consistency)
            let d_check = Cl3Rotor::d_matrix_from_mopac_p(&p);
            for i in 0..5 {
                for j in 0..5 {
                    assert_eq!(d[i][j].to_bits(), d_check[i][j].to_bits());
                }
            }
        }
    }
}
