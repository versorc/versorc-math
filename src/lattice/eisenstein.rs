// ============================================================================
// VERSORC-MATH: 3D EISENSTEIN A3 FCC CLOSE-PACKED LATTICE (Z[omega])
// License: Apache-2.0
//
// 3D Gotthold Eisenstein lattice tessellation (A3 root lattice / Face-Centered Cubic).
// Implements Kepler-optimal sphere packing in dimension 3 with Kissing Number = 12.
// ============================================================================

pub const EISENSTEIN_DIMENSION: usize = 3;
pub const EISENSTEIN_KISSING_NUMBER: usize = 12;

/// Exact irrational scale factors in rhombohedral A3 FCC geometry:
pub const SQRT3_DIV2: f32 = 0.866_025_4; // sqrt(3) / 2
pub const SQRT3_DIV6: f32 = 0.288_675_13; // sqrt(3) / 6
pub const SQRT2_DIV3: f32 = 0.816_496_6; // sqrt(2/3)
pub const RATIO_2_SQRT3: f32 = 1.154_700_5; // 2 / sqrt(3)
pub const SQRT3_DIV2_INV: f32 = 1.224_744_9; // sqrt(3/2)

/// The 3D Eisenstein A3 FCC Close-Packed Lattice Engine.
pub struct EisensteinA3Lattice;

impl EisensteinA3Lattice {
    /// Generates all 12 minimal root / kissing neighbors of the A3 lattice at unit distance:
    /// `D_{A_3}^2(u, v, w) == 1` and `||to_euclidean(u, v, w)||^2 == 1.0`.
    pub fn generate_12_neighbors() -> [[i32; 3]; EISENSTEIN_KISSING_NUMBER] {
        [
            // Basis vectors and their negatives (6 neighbors)
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            // Shared FCC edges with ||u b1 + v b2 + w b3||^2 == 1 (6 neighbors)
            [1, 1, 0],
            [-1, -1, 0],
            [1, 0, 1],
            [-1, 0, -1],
            [1, 1, 1],
            [-1, -1, -1],
        ]
    }

    /// Computes the exact discrete lattice squared distance `D_{A_3}^2` matching `to_euclidean`:
    /// `D_{A_3}^2 = du^2 + dv^2 + dw^2 - du*dv - du*dw` (since `b1.b2 = b1.b3 = -1/2`, `b2.b3 = 0`).
    #[inline(always)]
    pub fn distance_sq(du: i32, dv: i32, dw: i32) -> i64 {
        let u = du as i64;
        let v = dv as i64;
        let w = dw as i64;
        (u * u) + (v * v) + (w * w) - (u * v) - (u * w)
    }

    /// Converts discrete Eisenstein (u, v, w) coordinates into continuous Euclidean 3D coordinates (x, y, z):
    /// - x = u - 0.5 * v - 0.5 * w
    /// - y = v * (sqrt(3)/2) - w * (sqrt(3)/6)
    /// - z = w * sqrt(2/3)
    #[inline]
    pub fn to_euclidean(u: i32, v: i32, w: i32) -> [f32; 3] {
        let uf = u as f32;
        let vf = v as f32;
        let wf = w as f32;

        let x = uf - 0.5 * vf - 0.5 * wf;
        let y = vf * SQRT3_DIV2 - wf * SQRT3_DIV6;
        let z = wf * SQRT2_DIV3;

        [x, y, z]
    }

    /// Converts continuous Euclidean 3D coordinates `(x, y, z)` to the exact globally nearest
    /// discrete Eisenstein `A_3` (`FCC`) lattice point `(u, v, w)` via the Conway-Sloane `O(1)`
    /// `A_3 ~= D_3` isometric decoder (`a^2 + b^2 + c^2 = 2(x^2 + y^2 + z^2)`).
    #[inline]
    pub fn from_euclidean(x: f32, y: f32, z: f32) -> [i32; 3] {
        // Exact orthogonal map sqrt(2) * Q: R^3 -> R^3 carrying A_3 onto D_3 = {(a,b,c) in Z^3 : 2 | (a+b+c)}:
        //   a = x - y / sqrt(3) - z * sqrt(2/3)
        //   b = x + y / sqrt(3) + z * sqrt(2/3)
        //   c = 2*y / sqrt(3)   - z * sqrt(2/3)
        let y_inv_sqrt3 = y * (0.5f32 * RATIO_2_SQRT3);
        let z_sqrt2_3 = z * SQRT2_DIV3;
        let coords = [
            x - y_inv_sqrt3 - z_sqrt2_3,
            x + y_inv_sqrt3 + z_sqrt2_3,
            y * RATIO_2_SQRT3 - z_sqrt2_3,
        ];

        // Nearest point in D_3: round each coord; if sum is odd, flip coord with largest rounding error.
        let mut f = [
            coords[0].round() as i32,
            coords[1].round() as i32,
            coords[2].round() as i32,
        ];
        if ((f[0].wrapping_add(f[1]).wrapping_add(f[2])) & 1) != 0 {
            let e0 = (coords[0] - f[0] as f32).abs();
            let e1 = (coords[1] - f[1] as f32).abs();
            let e2 = (coords[2] - f[2] as f32).abs();
            let idx = if e0 >= e1 && e0 >= e2 {
                0
            } else if e1 >= e2 {
                1
            } else {
                2
            };
            if coords[idx] >= f[idx] as f32 {
                f[idx] += 1;
            } else {
                f[idx] -= 1;
            }
        }

        // Exact inverse isomorphism D_3 -> A_3: u = b, v = (b - a + c) / 2, w = (b - a - c) / 2
        let u = f[1];
        let v = (f[1] - f[0] + f[2]) / 2;
        let w = (f[1] - f[0] - f[2]) / 2;
        [u, v, w]
    }

    /// Maps discrete Eisenstein (u, v, w) coordinates directly to the conformal Poincaré Ball B^3:
    /// Projects continuous radius r via hyperbolic tangent: r_poincare = tanh(scale * r_euclid).
    pub fn to_poincare(u: i32, v: i32, w: i32, scale: f32) -> [f32; 3] {
        let [x, y, z] = Self::to_euclidean(u, v, w);
        let r3d = (x * x + y * y + z * z).sqrt();

        if r3d > 1e-7 {
            let r_scaled = scale * r3d;
            let r_poincare = r_scaled.tanh();
            let norm = r_poincare / r3d;
            [x * norm, y * norm, z * norm]
        } else {
            [0.0, 0.0, 0.0]
        }
    }
}
