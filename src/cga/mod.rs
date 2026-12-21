// ============================================================================
// VERSORC-MATH: 3D CONFORMAL GEOMETRIC ALGEBRA (CGA) Cl(4, 1)
// License: Apache-2.0
// ============================================================================

use crate::multivector::Multivector;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// 5D Conformal Null-Basis Vector in Cl(4, 1).
/// Basis: e1, e2, e3 (Euclidean, e_i^2 = +1), no (origin), ni (infinity).
/// Metric properties:
/// - no^2 = 0, ni^2 = 0
/// - no . ni = -1
///
/// Alignment: 32 bytes (8 floats: x, y, z, no, ni, plus 3 padding floats).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CgaVector5D {
    pub x: f32,  // e1: Euclidean x
    pub y: f32,  // e2: Euclidean y
    pub z: f32,  // e3: Euclidean z
    pub no: f32, // n_o: Origin null basis vector
    pub ni: f32, // n_\infty: Infinity null basis vector
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

impl Default for CgaVector5D {
    #[inline(always)]
    fn default() -> Self {
        Self::origin()
    }
}

impl CgaVector5D {
    /// Zero vector.
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            no: 0.0,
            ni: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Origin point n_o (0, 0, 0, 1, 0).
    #[inline(always)]
    pub const fn origin() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            no: 1.0,
            ni: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Infinity point n_\infty (0, 0, 0, 0, 1).
    #[inline(always)]
    pub const fn infinity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            no: 0.0,
            ni: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Embeds a 3D Euclidean point x = (x, y, z) into CGA:
    /// P = x + 0.5 * ||x||^2 * n_\infty + n_o.
    #[inline]
    pub fn point(x: f32, y: f32, z: f32) -> Self {
        let sq = x * x + y * y + z * z;
        Self {
            x,
            y,
            z,
            no: 1.0,
            ni: 0.5 * sq,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Embeds a 3D sphere with center c = (cx, cy, cz) and radius r:
    /// S = c + 0.5 * (||c||^2 - r^2) * n_\infty + n_o.
    #[inline]
    pub fn sphere(cx: f32, cy: f32, cz: f32, radius: f32) -> Self {
        let sq = cx * cx + cy * cy + cz * cz;
        Self {
            x: cx,
            y: cy,
            z: cz,
            no: 1.0,
            ni: 0.5 * (sq - radius * radius),
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Embeds a 3D plane with unit normal n = (nx, ny, nz) and signed distance d:
    /// \pi = n + d * n_\infty (with no = 0).
    #[inline]
    pub fn plane(nx: f32, ny: f32, nz: f32, d: f32) -> Self {
        Self {
            x: nx,
            y: ny,
            z: nz,
            no: 0.0,
            ni: d,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Computes the Lorentzian inner product:
    /// U . V = (ux*vx + uy*vy + uz*vz) - (u_no * v_ni + u_ni * v_no).
    #[inline(always)]
    pub fn inner_product(&self, other: &Self) -> f32 {
        (self.x * other.x + self.y * other.y + self.z * other.z)
            - (self.no * other.ni + self.ni * other.no)
    }

    /// Extracts Euclidean coordinates [x/no, y/no, z/no].
    #[inline]
    pub fn to_euclidean(&self) -> [f32; 3] {
        if self.no.abs() > 1e-12 {
            let inv = 1.0 / self.no;
            [self.x * inv, self.y * inv, self.z * inv]
        } else {
            [self.x, self.y, self.z]
        }
    }

    /// Computes squared Euclidean distance between two conformal points:
    /// ||p1 - p2||^2 = -2 * (P1 . P2) / (P1_no * P2_no).
    #[inline]
    pub fn squared_distance(&self, other: &Self) -> f32 {
        let dot = self.inner_product(other);
        let weight = self.no * other.no;
        if weight.abs() > 1e-12 {
            (-2.0 * dot / weight).max(0.0)
        } else {
            0.0
        }
    }

    /// Euclidean distance between two conformal points.
    #[inline(always)]
    pub fn distance(&self, other: &Self) -> f32 {
        self.squared_distance(other).sqrt()
    }

    /// If this vector represents a sphere, extracts its radius: r = sqrt(S . S).
    #[inline]
    pub fn sphere_radius(&self) -> Option<f32> {
        if self.no.abs() > 1e-12 {
            let inv_no = 1.0 / self.no;
            let norm_s = *self * inv_no;
            let dot = norm_s.inner_product(&norm_s);
            if dot >= 0.0 {
                Some(dot.sqrt())
            } else {
                None // Imaginary sphere (point pair)
            }
        } else {
            None // Plane (infinite radius)
        }
    }

    /// Reflects this conformal point across a sphere (or plane when `sphere.no == 0`) via the
    /// exact 1-versor sandwich: P' = -S * P * S / (S . S).
    /// Scale-invariant under arbitrary non-zero homogeneous rescaling `S -> lambda * S`.
    #[inline]
    pub fn invert_in_sphere(&self, sphere: &Self) -> Self {
        let s = if sphere.no.abs() > 1e-12 {
            *sphere * (1.0 / sphere.no)
        } else {
            *sphere
        };
        let s_dot_s = s.inner_product(&s);
        if s_dot_s.abs() < 1e-12 {
            return Self::infinity();
        }
        let s_dot_p = s.inner_product(self);
        // -S * P * S = (S . S) P - 2 (S . P) S
        let res = (*self) * s_dot_s - s * (2.0 * s_dot_p);
        if res.no.abs() < 1e-12 * s_dot_s.abs().max(1.0) {
            Self::infinity()
        } else {
            let inv_no = 1.0 / res.no;
            Self {
                x: res.x * inv_no,
                y: res.y * inv_no,
                z: res.z * inv_no,
                no: 1.0,
                ni: res.ni * inv_no,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            }
        }
    }

    /// Applies a conformal translation by vector d = (dx, dy, dz).
    #[inline]
    pub fn translate(&self, dx: f32, dy: f32, dz: f32) -> Self {
        let pt = self.to_euclidean();
        Self::point(pt[0] + dx, pt[1] + dy, pt[2] + dz)
    }

    /// Converts this 5D conformal vector into an explicit 1-vector in Clifford algebra Cl(4, 1, 0).
    /// Null basis mapping:
    /// - n_o = 0.5 * (e5 - e4)
    /// - n_\infty = e4 + e5
    ///
    /// Metric invariant: n_o . n_\infty = -1.0, n_o^2 = 0, n_\infty^2 = 0.
    pub fn to_multivector(&self) -> Multivector<4, 1, 0, 32> {
        let e1 = Multivector::<4, 1, 0, 32>::basis(1);
        let e2 = Multivector::<4, 1, 0, 32>::basis(2);
        let e3 = Multivector::<4, 1, 0, 32>::basis(3);
        let e4 = Multivector::<4, 1, 0, 32>::basis(4);
        let e5 = Multivector::<4, 1, 0, 32>::basis(5);

        let no_mv = (e5 - e4) * 0.5;
        let ni_mv = e4 + e5;

        e1 * self.x + e2 * self.y + e3 * self.z + no_mv * self.no + ni_mv * self.ni
    }

    /// Reconstructs a 5D conformal vector from a 1-vector in Cl(4, 1, 0).
    pub fn from_multivector(mv: &Multivector<4, 1, 0, 32>) -> Self {
        let c1 = mv.coords[1]; // e1
        let c2 = mv.coords[2]; // e2
        let c3 = mv.coords[4]; // e3
        let c4 = mv.coords[8]; // e4
        let c5 = mv.coords[16]; // e5

        let no = c5 - c4;
        let ni = 0.5 * (c4 + c5);

        Self {
            x: c1,
            y: c2,
            z: c3,
            no,
            ni,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }

    /// Applies a conformal dilation / uniform scale with factor lambda > 0.
    #[inline]
    pub fn dilate(&self, lambda: f32) -> Self {
        let pt = self.to_euclidean();
        Self::point(pt[0] * lambda, pt[1] * lambda, pt[2] * lambda)
    }
}

impl Add for CgaVector5D {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
            no: self.no + rhs.no,
            ni: self.ni + rhs.ni,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

impl Sub for CgaVector5D {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
            no: self.no - rhs.no,
            ni: self.ni - rhs.ni,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

impl Neg for CgaVector5D {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            no: -self.no,
            ni: -self.ni,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

impl Mul<f32> for CgaVector5D {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
            no: self.no * rhs,
            ni: self.ni * rhs,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

impl Div<f32> for CgaVector5D {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: f32) -> Self {
        let inv = 1.0 / rhs;
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            no: self.no * inv,
            ni: self.ni * inv,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

// Convenient aliases for industry-standard Conformal entities:
pub type CgaPoint = CgaVector5D;
pub type CgaSphere = CgaVector5D;
pub type CgaPlane = CgaVector5D;

/// Conformal Point Pair (2-Blade P = p1 ^ p2) in Cl(4, 1):
/// Represents two discrete points in 3D Euclidean space (Dorst et al., 2007, Chapter 14).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaPointPair {
    pub p1: CgaPoint,
    pub p2: CgaPoint,
}

impl CgaPointPair {
    #[inline]
    pub fn new(p1: CgaPoint, p2: CgaPoint) -> Self {
        Self { p1, p2 }
    }

    /// Euclidean distance between the pair of points: d = ||p1 - p2||.
    #[inline]
    pub fn distance(&self) -> f32 {
        self.p1.distance(&self.p2)
    }

    /// Midpoint of the point pair in 3D Euclidean space.
    #[inline]
    pub fn midpoint(&self) -> [f32; 3] {
        let e1 = self.p1.to_euclidean();
        let e2 = self.p2.to_euclidean();
        [
            (e1[0] + e2[0]) * 0.5,
            (e1[1] + e2[1]) * 0.5,
            (e1[2] + e2[2]) * 0.5,
        ]
    }
}

/// Conformal Circle (3-Blade C = p1 ^ p2 ^ p3 or dual C* = Sphere ^ Plane) in Cl(4, 1):
/// Represents an oriented circle in 3D space with center, radius, and normal plane (Dorst et al., 2007, Chapter 14).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaCircle {
    pub center: [f32; 3],
    pub normal: [f32; 3],
    pub radius: f32,
}

impl CgaCircle {
    #[inline]
    pub fn new(center: [f32; 3], normal: [f32; 3], radius: f32) -> Self {
        let n_norm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let inv_n = if n_norm > 1e-12 { 1.0 / n_norm } else { 1.0 };
        Self {
            center,
            normal: [normal[0] * inv_n, normal[1] * inv_n, normal[2] * inv_n],
            radius: radius.max(0.0),
        }
    }

    /// Constructs a circle from the intersection of a sphere and a plane.
    #[inline]
    pub fn from_sphere_plane_intersection(sphere: &CgaSphere, plane: &CgaPlane) -> Option<Self> {
        let sc = sphere.to_euclidean();
        let r = sphere.sphere_radius()?;
        let n = [plane.x, plane.y, plane.z];
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if n_len < 1e-12 {
            return None;
        }
        let inv_n = 1.0 / n_len;
        let n_unit = [n[0] * inv_n, n[1] * inv_n, n[2] * inv_n];

        // Signed distance from sphere center to plane (matches inner_product: n.x - d = 0)
        let dist = n_unit[0] * sc[0] + n_unit[1] * sc[1] + n_unit[2] * sc[2] - plane.ni * inv_n;
        if dist.abs() > r {
            return None; // No real intersection
        }

        let circle_r = (r * r - dist * dist).max(0.0).sqrt();
        let circle_center = [
            sc[0] - dist * n_unit[0],
            sc[1] - dist * n_unit[1],
            sc[2] - dist * n_unit[2],
        ];

        Some(Self::new(circle_center, n_unit, circle_r))
    }

    /// Area of the circle: A = \pi * r^2.
    #[inline]
    pub fn area(&self) -> f32 {
        std::f32::consts::PI * self.radius * self.radius
    }

    /// Circumference: L = 2 * \pi * r.
    #[inline]
    pub fn circumference(&self) -> f32 {
        2.0 * std::f32::consts::PI * self.radius
    }
}

/// Conformal Versor (Motor / Dilator / Rotor) in Cl(4, 1):
/// Unifies rotation, translation, and uniform scaling (dilation) into a single multivector operator.
/// (Dorst, Fontijne, Mann 2007, Chapter 13 & 15).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaConformalMotor {
    pub translation: [f32; 3],
    pub rotation_axis: [f32; 3],
    pub rotation_angle_rad: f32,
    pub dilation_factor: f32,
}

impl Default for CgaConformalMotor {
    #[inline(always)]
    fn default() -> Self {
        Self::identity()
    }
}

impl CgaConformalMotor {
    #[inline(always)]
    pub const fn identity() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_axis: [0.0, 0.0, 1.0],
            rotation_angle_rad: 0.0,
            dilation_factor: 1.0,
        }
    }

    /// Constructs a general conformal motor combining rotation, translation, and dilation.
    #[inline]
    pub fn new(
        axis: [f32; 3],
        angle_rad: f32,
        translation: [f32; 3],
        dilation_factor: f32,
    ) -> Self {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
        assert!(
            dilation_factor > 0.0,
            "Dilation factor must be strictly positive"
        );
        Self {
            translation,
            rotation_axis: [axis[0] * inv, axis[1] * inv, axis[2] * inv],
            rotation_angle_rad: angle_rad,
            dilation_factor,
        }
    }

    #[inline]
    pub fn from_translation(dx: f32, dy: f32, dz: f32) -> Self {
        Self {
            translation: [dx, dy, dz],
            rotation_axis: [0.0, 0.0, 1.0],
            rotation_angle_rad: 0.0,
            dilation_factor: 1.0,
        }
    }

    #[inline]
    pub fn from_rotation(axis: [f32; 3], angle_rad: f32) -> Self {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_axis: [axis[0] * inv, axis[1] * inv, axis[2] * inv],
            rotation_angle_rad: angle_rad,
            dilation_factor: 1.0,
        }
    }

    #[inline]
    pub fn from_dilation(lambda: f32) -> Self {
        assert!(lambda > 0.0, "Dilation factor must be strictly positive");
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_axis: [0.0, 0.0, 1.0],
            rotation_angle_rad: 0.0,
            dilation_factor: lambda,
        }
    }

    /// Transforms a Conformal Point: p' = Motor(p) = Translation(Rotation(Dilation(p))).
    #[inline]
    pub fn transform_point(&self, pt: &CgaPoint) -> CgaPoint {
        let [x0, y0, z0] = pt.to_euclidean();

        // 1. Dilation
        let x1 = x0 * self.dilation_factor;
        let y1 = y0 * self.dilation_factor;
        let z1 = z0 * self.dilation_factor;

        // 2. Rotation via Rodrigues rotor formula
        let theta = self.rotation_angle_rad;
        let [nx, ny, nz] = self.rotation_axis;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let dot_nr = nx * x1 + ny * y1 + nz * z1;

        let rx = x1 * cos_t + (ny * z1 - nz * y1) * sin_t + nx * dot_nr * (1.0 - cos_t);
        let ry = y1 * cos_t + (nz * x1 - nx * z1) * sin_t + ny * dot_nr * (1.0 - cos_t);
        let rz = z1 * cos_t + (nx * y1 - ny * x1) * sin_t + nz * dot_nr * (1.0 - cos_t);

        // 3. Translation
        let tx = rx + self.translation[0];
        let ty = ry + self.translation[1];
        let tz = rz + self.translation[2];

        CgaPoint::point(tx, ty, tz)
    }

    /// Converts this conformal motor into an explicit 32-D multivector versor in Cl(4, 1, 0):
    /// M = Translator * Rotor * Dilator
    pub fn to_multivector(&self) -> Multivector<4, 1, 0, 32> {
        let e1 = Multivector::<4, 1, 0, 32>::basis(1);
        let e2 = Multivector::<4, 1, 0, 32>::basis(2);
        let e3 = Multivector::<4, 1, 0, 32>::basis(3);
        let e4 = Multivector::<4, 1, 0, 32>::basis(4);
        let e5 = Multivector::<4, 1, 0, 32>::basis(5);
        let one = Multivector::<4, 1, 0, 32>::from_scalar(1.0);
        let ni = e4 + e5;
        let no = (e5 - e4) * 0.5;

        // 1. Dilator: D = cosh(gamma/2) + sinh(gamma/2) * (no ^ ni)
        let sqrt_l = self.dilation_factor.sqrt();
        let inv_sqrt_l = 1.0 / sqrt_l;
        let cosh_half = 0.5 * (sqrt_l + inv_sqrt_l);
        let sinh_half = 0.5 * (sqrt_l - inv_sqrt_l);
        let no_wedge_ni = no.wedge(&ni);
        let dilator = one * cosh_half + no_wedge_ni * sinh_half;

        // 2. Rotor
        let half_theta = 0.5 * self.rotation_angle_rad;
        let cos_half = half_theta.cos();
        let sin_half = half_theta.sin();
        let bivector_axis = (e2 * e3) * self.rotation_axis[0]
            + (e3 * e1) * self.rotation_axis[1]
            + (e1 * e2) * self.rotation_axis[2];
        let rotor = one * cos_half - bivector_axis * sin_half;

        // 3. Translator
        let trans_vec =
            e1 * self.translation[0] + e2 * self.translation[1] + e3 * self.translation[2];
        let translator = one - (trans_vec * ni) * 0.5;

        translator * rotor * dilator
    }

    /// Transforms a Conformal Point via full 5D Clifford multivector sandwich product:
    /// P' = grade_1(M * P * M~)
    pub fn transform_point_multivector(&self, pt: &CgaPoint) -> CgaPoint {
        let p_mv = pt.to_multivector();
        let m = self.to_multivector();
        let m_rev = m.reverse();
        let p_prime_mv = m * p_mv * m_rev;
        let v5 = CgaVector5D::from_multivector(&p_prime_mv);
        let [x, y, z] = v5.to_euclidean();
        CgaPoint::point(x, y, z)
    }
}

// ============================================================================
// DOUBLE-PRECISION Cl(4, 1) CONFORMAL PRIMITIVES FOR QUANTUM CAVITIES (COSMO)
// ============================================================================

/// 5D Conformal Point in $\mathcal{Cl}(4,1)$ in double precision (`f64`):
/// $P = \mathbf{x} + \frac{1}{2}\|\mathbf{x}\|^2 n_\infty + n_o$.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaPoint64 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub ni: f64, // 0.5 * (x^2 + y^2 + z^2) when normalized (no = 1.0)
}

impl CgaPoint64 {
    /// Embeds a 3D Euclidean point `(x, y, z)` into $\mathcal{Cl}(4,1)$ with `no = 1.0`.
    #[inline(always)]
    pub fn from_euclidean(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z,
            ni: 0.5 * (x * x + y * y + z * z),
        }
    }

    /// Conformal inner product with a normalized sphere $S$:
    /// $P \cdot S = x c_x + y c_y + z c_z - (P_{n_\infty} + S_{n_\infty}) = \frac{1}{2}(R^2 - \|\mathbf{x} - \mathbf{c}\|^2)$.
    #[inline(always)]
    pub fn inner_sphere(&self, s: &CgaSphere64) -> f64 {
        (self.x * s.cx + self.y * s.cy + self.z * s.cz) - (self.ni + s.ni)
    }

    /// Reflects this conformal point across `sphere` via the 1-versor sandwich
    /// $P' = -S P S / (S \cdot S)$ without trigonometry.
    #[inline]
    pub fn invert_in_sphere(&self, s: &CgaSphere64) -> Self {
        let s_dot_s = s.radius_sq;
        if s_dot_s.abs() < 1e-24 {
            return *self;
        }
        let s_dot_p = self.inner_sphere(s);
        // -S P S = (S . S) P - 2 (S . P) S
        let two_sp = 2.0 * s_dot_p;
        let res_no = s_dot_s - two_sp;
        if res_no.abs() < 1e-18 * s_dot_s.max(1.0) {
            return *self;
        }
        let inv_no = 1.0 / res_no;
        Self {
            x: (s_dot_s * self.x - two_sp * s.cx) * inv_no,
            y: (s_dot_s * self.y - two_sp * s.cy) * inv_no,
            z: (s_dot_s * self.z - two_sp * s.cz) * inv_no,
            ni: (s_dot_s * self.ni - two_sp * s.ni) * inv_no,
        }
    }
}

/// Dual 1-vector Sphere in $\mathcal{Cl}(4,1)$ in double precision (`f64`):
/// $S = \mathbf{c} + \frac{1}{2}(\|\mathbf{c}\|^2 - R^2) n_\infty + n_o$,
/// with $S \cdot S = R^2$.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaSphere64 {
    pub cx: f64,
    pub cy: f64,
    pub cz: f64,
    pub ni: f64,
    pub radius_sq: f64,
}

/// Intersection circle $C^* = S_1^* \wedge S_2^*$ of two overlapping spheres in $\mathcal{Cl}(4,1)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgaCircle64 {
    /// Center of the intersection circle in $\mathbb{R}^3$.
    pub center: [f64; 3],
    /// Unit normal vector pointing from sphere 1 center toward sphere 2 center.
    pub normal: [f64; 3],
    /// Squared radius $h^2$ of the intersection circle.
    pub radius_sq: f64,
    /// Inter-center distance $d = \|\mathbf{c}_2 - \mathbf{c}_1\|$.
    pub dist: f64,
}

impl CgaCircle64 {
    /// Intersects this dual circle $C^* = S_1^* \wedge S_2^*$ with a third sphere $S_3$.
    ///
    /// Returns `(Some([p_minus, p_plus]), overlaps_interior)` when real intersection points exist
    /// (including tangent spheres within numerical tolerance `beta2 >= -1e-14 * radius_sq`).
    /// `overlaps_interior` is `true` iff any part of the circle lies inside $S_3$ (including
    /// when $S_3$ completely engulfs the circle, even if no boundary intersection points exist).
    #[inline]
    pub fn intersect_sphere_with_status(
        &self,
        s3: &CgaSphere64,
    ) -> (Option<[CgaPoint64; 2]>, bool) {
        let n1 = self.normal;
        let vx = s3.cx - self.center[0];
        let vy = s3.cy - self.center[1];
        let vz = s3.cz - self.center[2];
        let v_dot_n = vx * n1[0] + vy * n1[1] + vz * n1[2];

        // In-plane component u = v - (v . n1) n1
        let ux = vx - v_dot_n * n1[0];
        let uy = vy - v_dot_n * n1[1];
        let uz = vz - v_dot_n * n1[2];
        let u2 = ux * ux + uy * uy + uz * uz;
        if u2 < 1e-24 {
            // Collinear centers: entire circle has constant squared distance radius_sq + v_dot_n^2 to s3.
            let engulfed = (self.radius_sq + v_dot_n * v_dot_n) < s3.radius_sq;
            return (None, engulfed);
        }

        let u_len = u2.sqrt();
        let inv_u = 1.0 / u_len;
        let u_hat = [ux * inv_u, uy * inv_u, uz * inv_u];
        let alpha = 0.5 * (self.radius_sq + u2 + v_dot_n * v_dot_n - s3.radius_sq) * inv_u;
        let h = self.radius_sq.sqrt();
        let overlaps_interior = alpha < h;

        let beta2 = self.radius_sq - alpha * alpha;
        if beta2 < -1e-14 * self.radius_sq {
            return (None, overlaps_interior);
        }
        let beta = beta2.max(0.0).sqrt();

        // Orthogonal in-plane tangent w = n1 x u_hat
        let w = [
            n1[1] * u_hat[2] - n1[2] * u_hat[1],
            n1[2] * u_hat[0] - n1[0] * u_hat[2],
            n1[0] * u_hat[1] - n1[1] * u_hat[0],
        ];
        let base = [
            self.center[0] + alpha * u_hat[0],
            self.center[1] + alpha * u_hat[1],
            self.center[2] + alpha * u_hat[2],
        ];
        let p_minus = CgaPoint64::from_euclidean(
            base[0] - beta * w[0],
            base[1] - beta * w[1],
            base[2] - beta * w[2],
        );
        let p_plus = CgaPoint64::from_euclidean(
            base[0] + beta * w[0],
            base[1] + beta * w[1],
            base[2] + beta * w[2],
        );
        (Some([p_minus, p_plus]), overlaps_interior)
    }
}

impl CgaSphere64 {
    /// Embeds a sphere with center `(cx, cy, cz)` and radius `r` into $\mathcal{Cl}(4,1)$.
    #[inline(always)]
    pub fn new(cx: f64, cy: f64, cz: f64, r: f64) -> Self {
        let c2 = cx * cx + cy * cy + cz * cz;
        let r2 = r * r;
        Self {
            cx,
            cy,
            cz,
            ni: 0.5 * (c2 - r2),
            radius_sq: r2,
        }
    }

    /// Zero-`sqrt` point-in-sphere containment test:
    /// returns `true` iff $\|\mathbf{x} - \mathbf{c}\|^2 < R^2 \iff P \cdot S > 0$.
    #[inline(always)]
    pub fn contains_point(&self, p: &CgaPoint64) -> bool {
        p.inner_sphere(self) > 0.0
    }

    /// Conformal inner product $S_1 \cdot S_2 = \mathbf{c}_1\cdot\mathbf{c}_2 - (S_{1,n_\infty} + S_{2,n_\infty})
    /// = \frac{1}{2}(R_1^2 + R_2^2 - \|\mathbf{c}_1 - \mathbf{c}_2\|^2)$.
    #[inline(always)]
    pub fn inner_product(&self, other: &Self) -> f64 {
        (self.cx * other.cx + self.cy * other.cy + self.cz * other.cz) - (self.ni + other.ni)
    }

    /// Computes the dual 2-blade intersection circle $C^* = S_1^* \wedge S_2^*$ cleanly
    /// via the radical plane $\Pi_{12} = S_1 - S_2$ without spherical trigonometry.
    ///
    /// Returns `None` if the spheres are disjoint, concentric, or one is strictly contained inside the other.
    #[inline]
    pub fn intersect_sphere(&self, other: &Self) -> Option<CgaCircle64> {
        let dx = other.cx - self.cx;
        let dy = other.cy - self.cy;
        let dz = other.cz - self.cz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < 1e-24 {
            return None;
        }
        let d = d2.sqrt();
        // From CGA inner product: R1^2 - R2^2 + d^2 = 2 * d * t_1
        let t = 0.5 * (self.radius_sq - other.radius_sq + d2) / d2;
        let h2 = self.radius_sq - t * t * d2;
        if h2 <= 0.0 {
            return None;
        }
        let inv_d = 1.0 / d;
        Some(CgaCircle64 {
            center: [self.cx + t * dx, self.cy + t * dy, self.cz + t * dz],
            normal: [dx * inv_d, dy * inv_d, dz * inv_d],
            radius_sq: h2,
            dist: d,
        })
    }

    /// Algebraic 3-sphere intersection point-pair $P_\pm = S_1^* \wedge S_2^* \wedge S_3^*$
    /// via radical-plane intersection without `cos`/`sin`/`acos`.
    ///
    /// Returns `Some([p_minus, p_plus])` if all three spheres intersect at two real points.
    #[inline]
    pub fn intersect_three_spheres(s1: &Self, s2: &Self, s3: &Self) -> Option<[CgaPoint64; 2]> {
        s1.intersect_sphere(s2)?.intersect_sphere_with_status(s3).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cga64_sphere_containment_inversion_and_3sphere_meet() {
        let s1 = CgaSphere64::new(0.0, 0.0, 0.0, 2.0);
        let s2 = CgaSphere64::new(2.2, 0.0, 0.0, 1.8);
        let s3 = CgaSphere64::new(1.0, 1.9, 0.0, 1.7);

        let p_in = CgaPoint64::from_euclidean(0.5, 0.5, 0.5);
        let p_out = CgaPoint64::from_euclidean(1.9, 1.9, 0.0);
        assert!(s1.contains_point(&p_in));
        assert!(!s1.contains_point(&p_out));

        // Inversion in s1 maps exterior point inside s1 with r_inv = R^2 / r
        let p_inv = p_out.invert_in_sphere(&s1);
        assert!(s1.contains_point(&p_inv));
        let r_out = (p_out.x * p_out.x + p_out.y * p_out.y).sqrt();
        let r_inv = (p_inv.x * p_inv.x + p_inv.y * p_inv.y).sqrt();
        assert!((r_out * r_inv - 4.0).abs() < 1e-13);

        // 3-sphere meet points must lie exactly on all 3 spheres (P . S_k == 0)
        let [pm, pp] =
            CgaSphere64::intersect_three_spheres(&s1, &s2, &s3).expect("3 spheres must intersect");
        for pt in [pm, pp] {
            assert!(pt.inner_sphere(&s1).abs() < 1e-13);
            assert!(pt.inner_sphere(&s2).abs() < 1e-13);
            assert!(pt.inner_sphere(&s3).abs() < 1e-13);
        }
    }
}
