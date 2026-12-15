```text
┌───────────────────────────────────────────────────────┐
│                                                       │
│                 ▁▁▁▁             ▁▁▁▁                 │
│                ╲    ╲          ╱    ╱                 │
│                 ╲    ╲        ╱    ╱                  │
│                  ╲    ╲      ╱    ╱                   │
│                   ╲    ╲    ╱    ╱                    │
│                    ╲    ╲  ╱    ╱                     │
│                     ╲▁▁▁▁╲╱    ╱                      │
│                          ╱    ╱                       │
│                         ╱▁▁▁▁╱                        │
│                                                       │
│             ·  V e r s o r C - M a t h  ·             │
│                                                       │
└───────────────────────────────────────────────────────┘
```

# VERSORC-MATH: High-Performance Clifford Geometric Algebra & Versor Engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Crates.io](https://img.shields.io/crates/v/versorc-math.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-math)
[![Crates.io Downloads](https://img.shields.io/crates/d/versorc-math.svg?color=orange&label=crates.io%20downloads)](https://crates.io/crates/versorc-math)
[![PyPI](https://img.shields.io/pypi/v/versorc-math.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-math/)
[![Python](https://img.shields.io/pypi/pyversions/versorc-math.svg?color=blue&label=python)](https://pypi.org/project/versorc-math/)
[![Documentation](https://img.shields.io/docsrs/versorc-math.svg?color=green&label=docs.rs)](https://docs.rs/versorc-math)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24153329.svg)](https://doi.org/10.5281/zenodo.24153329)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-math?color=brightgreen&label=release)](https://github.com/versorc/versorc-math/releases)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/versorc/versorc-math/pulls)

**VERSORC-MATH** is a low-level **Clifford Geometric Algebra (GA)**, **64-Byte DOP Versor Kernel (`VrcLine64` / `VrcBlock64` / `VrcQuire64`)**, **Linear-Scaling Quantum Chemistry (`Cl3Rotor`, `CgaSphere64`, $O(N)$ BCSR SP2)**, and **Geometric Quantization** engine written in pure Rust with zero required runtime dependencies. It provides **PyO3** native Python bindings with zero-copy PEP 3118 buffer interoperability (compatible with external tools such as `numpy` and JSON schemas for `ganja.js` without bundling them) and optional hardware **Vulkan compute shaders**.

Released under the **Apache License 2.0**.

### Architecture & Live Verification (`v0.2.1`)

| 1. Mathematical Milestones | 2. Hardware Orchestration | 3. Empirical Verification |
| :---: | :---: | :---: |
| ![Mathematical Milestones](examples/plots/07_v0_2_1_math_milestones.png) | ![Hardware Orchestration](examples/plots/08_v0_2_1_hardware_orchestration.png) | ![Empirical Verification](examples/plots/09_v0_2_1_empirical_verification.png) |

Reproduce all five `v0.2.1` pillars locally in under 5 seconds (zero GPU or external data required):

```bash
cargo run --release --example release_showcase
cargo test --release --test test_mathematical_domain_audit -- --nocapture
cargo test --release --features audit --test test_rotor_audit --test test_poincare_boundary_audit -- --nocapture
cargo test --release --test test_sp2_audit -- --nocapture
```

---

## Table of Contents
1. [Taxonomy of Clifford Geometric Algebra Operators](#taxonomy-of-clifford-geometric-algebra-operators)
2. [Canonical Literature & Theoretical Foundations](#canonical-literature--theoretical-foundations)
3. [Visual Gallery & Algebraic Capabilities](#visual-gallery--algebraic-capabilities)
4. [Mathematical Foundations & Signatures](#mathematical-foundations--signatures)
5. [Quickstart Guides](#quickstart-guides)
6. [Backend Math Kernel: `VrcLine64` (64-Byte DOP Clifford Engine)](#backend-math-kernel-vrcline64-64-byte-dop-clifford-engine)
7. [Linear-Scaling Quantum Chemistry & Rotor Basis (`rotor_basis`, `CgaSphere64`, `sp2`)](#linear-scaling-quantum-chemistry--rotor-basis-rotor_basis-cgasphere64-sp2)
8. [Integrating `versorc-math` as a Low-Level Mathematical Backend](#integrating-versorc-math-as-a-low-level-mathematical-backend)
9. [Hardware & Microarchitectural Benchmarks](#hardware--microarchitectural-benchmarks)
10. [Vulkan Compute Shaders](#vulkan-compute-shaders)
11. [Verification Scope & Domain Boundaries](#verification-scope--domain-boundaries)
12. [Collaboration & Contact](#collaboration--contact)
13. [Citation](#citation)
14. [License](#license)

---

## Taxonomy of Clifford Geometric Algebra Operators

`versorc-math` provides a complete, unified hierarchy of geometric operations across vector spaces and multivector grades:

| Operator Name | Canonical Symbol | Rust API | Python API | Grade Shift ($\Delta\text{grade}$) | Mathematical Definition |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **Geometric Product** | $A B$ | `a * b`, `a.geometric_product(&b)` | `a * b` | Mixed ($\sum \langle AB \rangle_k$) | $AB = A \cdot B + A \wedge B$ (vectors) |
| **Outer / Wedge Product** | $A \wedge B$ | `a.wedge(&b)` | `a ^ b` | Grade addition ($r + s$) | Multivector exterior product, anticommutative on 1-blades |
| **Left Contraction** | $A \rfloor B$ | `a.left_contraction(&b)` | `a \| b` | Grade subtraction ($s - r, r \le s$) | Contraction dual to wedge: $(A \wedge C) \cdot B = C \cdot (A \rfloor B)$ |
| **Hestenes Inner Product** | $A \cdot B$ | `a.hestenes_inner_product(&b)` | `a.hestenes_dot(b)` | Symmetric contraction ($\|r - s\|$) | $\frac{1}{2}(AB + BA)$ for 1-vectors |
| **Regressive / Meet Product** | $A \vee B$ | `a.regressive_product(&b)` | `a.regressive(b)` | Intersection blade ($r + s - n$) | $A \vee B = (A^* \wedge B^*)^{*-1}$ |
| **Hodge / Pseudoscalar Dual** | $*A = A I^{-1}$ | `a.dual()`, `a.undual()` | `a.dual()`, `a.undual()` | Orthogonal complement ($n - r$) | Multiplication by inverted pseudoscalar $I^{-1}$ |
| **Clifford Reversion** | $A^\sim$ / $A^\dagger$ | `a.reverse()` | `~a`, `a.reverse()` | Sign parity: $(-1)^{k(k-1)/2}$ | Blade order reversal: $(e_{i_1}\dots e_{i_k})^\sim = e_{i_k}\dots e_{i_1}$ |
| **Grade Involution** | $\widehat{A}$ | `a.grade_involution()` | `a.involution()` | Parity sign: $(-1)^k \langle A \rangle_k$ | Main automorphism: $\widehat{u v} = \widehat{u}\widehat{v}, \widehat{v} = -v$ |
| **Clifford Conjugation** | $\overline{A}$ | `a.conjugation()` | `a.conjugation()` | Composition: $(\widehat{A})^\sim$ | Combines main involution and reversion |
| **Versor Sandwich Product** | $V x V^{-1}$ | `v.sandwich(&x)` | `v.sandwich(x)` | Grade invariant automorphism | Outermorphism action $R x R^\sim$ on arbitrary blades |
| **Lie Commutator** | $A \times B = \frac{1}{2}[A, B]$ | `a.commutator(&b)` | `a.commutator(b)` | Lie bracket on bivectors | $\frac{1}{2}(AB - BA)$, satisfies Jacobi identity |
| **Anticommutator** | $\frac{1}{2}\{A, B\}$ | `a.anticommutator(&b)` | `a.anticommutator(b)` | Jordan algebra generator | $\frac{1}{2}(AB + BA)$ |
| **Conformal Spherical Inversion** | $P' = S P S^{-1}$ | `sphere.invert_in_sphere(&p)` | `sphere.invert_in_sphere(p)` | Radial inversion: $r' = R^2 / r$ | 1-versor sandwich across conformal sphere |
| **Möbius Gyrovector Addition** | $u \oplus v$ | `u.mobius_add(&v)` | `u.mobius_add(v)` | Non-associative gyrovector sum | $\frac{(1 + 2\langle u,v \rangle + \|v\|^2)u + (1 - \|u\|^2)v}{1 + 2\langle u,v \rangle + \|u\|^2 \|v\|^2}$ |
| **Einstein Hyperbolic Midpoint** | $\mu_E(u_1..u_K)$ | `PoincarePoint::einstein_midpoint(&pts, &w)` | `PoincarePoint.einstein_midpoint(pts, w)` | Conformal center of mass in $B^d$ | Projective weighted mean in Beltrami-Klein $\mathbb{K}^d$ |

> [!NOTE]
> For complete mathematical proofs, axioms, and grade shift derivations for each operator, see [explanations/02_clifford_operators_and_products.md](explanations/02_clifford_operators_and_products.md).

---

## Canonical Literature & Theoretical Foundations

Every algorithm and operator in `versorc-math` is strictly grounded in established literature:

* **Euclidean & Multivector Algebra ($\mathcal{Cl}_{3,0}, \mathcal{Cl}_{2,0}$)**: Hestenes & Sobczyk (1984), Doran & Lasenby (2003), Clifford (1878).
* **3D Projective Geometric Algebra ($\mathcal{Cl}^*_{3,0,1}$)**: Chasles (1830), Selig (2005), Dorst et al. (2007), Gunn (2019).
* **3D Conformal Geometric Algebra ($\mathcal{Cl}_{4,1}$)**: Dorst, Fontijne & Mann (2007), Hestenes (2001), Li et al. (2001).
* **4D Spacetime Algebra & Lounesto Spinors ($\mathcal{Cl}_{1,3}$)**: Lounesto (2001), Doran & Lasenby (2003), Rodrigues & Oliveira (2007).
* **Gosset $E_8$ Root Lattice & Fast Decoding**: Conway & Sloane (1999), Coxeter (1973), Bourbaki (1968).
* **TurboQuant, Dyadic Versors & Context Extension**: Max (1960), Lloyd (1982), Walsh (1923), Ailon & Chazelle (2006), Peng et al. (2023, YaRN), Zandieh et al. (2025, TurboQuant / QJL).
* **Conformal Hyperbolic Geometry ($\mathbb{B}^d$)**: Ungar (2008), Ratcliffe (2019), Beltrami (1868), Klein (1871).
* **$O(N)$ Spectral Purification (SP2)**: Niklasson (2002), Gustavson (1978).

> [!TIP]
> An exhaustive academic bibliography with detailed theorem citations and source mapping is cataloged in [explanations/08_canonical_literature_and_theoretical_foundations.md](explanations/08_canonical_literature_and_theoretical_foundations.md).

---

## Visual Gallery & Algebraic Capabilities

> [!NOTE]
> `versorc-math` has zero mandatory runtime dependencies (`numpy`, `matplotlib`, and `ganja.js` are never required). The static plots below are generated by the standalone script [examples/generate_plots.py](examples/generate_plots.py), which imports `numpy` and `matplotlib` strictly outside the core package; pure JSON interchange for external `ganja.js` viewers is shown in [examples/ganja_demo.py](examples/ganja_demo.py).

### 1. 3D Projective Geometric Algebra $\mathcal{Cl}^*(3,0,1)$: SE(3) Rigid Kinematics & Chasles Screw Axis
Rigid body transformation combining rotation and translation into a single even multivector (motor $M = T R \in \text{Spin}(3,0,1)$). According to **Chasles' Theorem**, any spatial rigid displacement is an invariant screw motion around a unique line $L$ in space with pitch $p$. Geodesic motion is computed via continuous screw linear interpolation ($\text{ScLERP}$): $M(t) = \exp(t \log M)$.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/01_pga_3d_screw_kinematics.png" alt="3D PGA Screw Kinematics" width="85%">
</p>

```python
import math
from versorc_math import PgaMotor

# Motor: 180-degree rotation around Z with translation (2, 1, 2)
motor = PgaMotor(translation=[2.0, 1.0, 2.0], rotation_axis=[0.0, 0.0, 1.0], angle_rad=math.pi)
pt_axis, dir_axis, angle, pitch = motor.screw_parameters()
```

---

### 2. 3D Conformal Geometric Algebra $\mathcal{Cl}(4,1)$: Spherical Inversion & Circle Meet
In 3D CGA, spheres and planes are grade-1 vectors. Conformal reflection across a sphere of radius $R$ is realized through a 1-versor sandwich product $P' = S P S^{-1}$, performing classical spherical inversion $\|\mathbf{p}'\| = R^2 / \|\mathbf{p}\|$. The intersection of a sphere $S$ and a plane $\Pi$ yields an oriented 3-blade circle $C^* = S^* \wedge \Pi^*$.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/02_cga_3d_conformal_spheres_and_inversion.png" alt="3D CGA Conformal Spheres and Inversion" width="85%">
</p>

```python
from versorc_math import CgaPoint, CgaSphere, CgaCircle

sphere = CgaSphere(0.0, 0.0, 0.0, radius=2.0)
p = CgaPoint(3.6, 0.0, 0.0)
p_inv = sphere.invert_in_sphere(p)  # Distance maps to R^2 / 3.6 = 1.111

# Intersection circle with horizontal cutting plane z = 0.8
circle = CgaCircle.from_sphere_plane(sphere, plane_normal=[0.0, 0.0, 1.0], plane_d=-0.8)
print(f"Circle Radius: {circle.radius:.3f}, Area: {circle.area:.2f}")
```

---

### 3. 3D Euclidean Space $\mathcal{Cl}(3,0)$: 2-Blade Bivectors & Rotor Sandwich Orbits
Vectors $u, v$ span an oriented 2-blade bivector $B = u \wedge v$. Its dual $B I^{-1} = *(u \wedge v)$ corresponds to the orthogonal normal vector. Rotations are generated by rotors $R(\theta) = \exp(-B \theta / 2) = \cos(\theta/2) - B_{\text{unit}} \sin(\theta/2)$ via the bilateral sandwich product $v(\theta) = R(\theta) v_0 R^\sim(\theta)$.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/03_cl3_2blade_bivector_and_rotor_orbit.png" alt="3D Cl(3,0) 2-Blade Bivector and Rotor Orbit" width="85%">
</p>

```python
from versorc_math import Cl3

u = Cl3.vector(1.8, 0.0, 0.0)
v = Cl3.vector(0.0, 1.8, 0.0)
bivector = u ^ v                   # 2-blade parallelogram
hodge_dual = bivector.dual()       # Vector orthogonal to plane (+3.24 e3)
```

---

### 4. Gosset $E_8$ Root Lattice: 240 Minimal Roots on the Coxeter Plane
The unique even unimodular lattice in 8 dimensions $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$ contains 240 minimal root versors with squared norm $\|r\|^2 = 2.0$, together with linear-time Conway-Sloane closest-vector projection. Projecting onto the 2D Coxeter plane eigenspace reveals 8 concentric rings of 30 vertices with 30-fold dihedral symmetry $D_{30}$.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/04_e8_gosset_lattice_coxeter_plane.png" alt="Gosset E8 Lattice Coxeter Plane" width="85%">
</p>

```python
from versorc_math import get_e8_roots

roots = get_e8_roots()  # VersorBufferF32 with shape (240, 8), PEP 3118 compatible
```

---

### 5. TurboQuant: Dyadic Versor Outlier Smearing & 3-Bit Lloyd-Max Quantization
By applying a randomized Dyadic Walsh-Hadamard Versor isometry $R(W) = W H_D$, extreme outlier channels are smeared into an approximately Gaussian distribution bounded for quantization using symmetric Lloyd-Max centroids.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/05_clifford_3bit_turboquant_isotropy.png" alt="TurboQuant Dyadic Versor Isotropy and Lloyd-Max" width="100%">
</p>

```python
from versorc_math import DyadicWalshVersor, get_lloyd_max_3bit_centroids

# Isotropic Walsh-Hadamard rotation in O(N log N) additions
versor = DyadicWalshVersor(dim=64, seed=12345)
w_rotated = versor.apply([float(i) for i in range(64)])
centroids = get_lloyd_max_3bit_centroids()  # 8 optimal N(0,1) levels
```

---

### 6. Conformal Hyperbolic Geometry: Poincaré Ball $\mathbb{B}^d$ (Curvature $c = -1$)
In the conformal Poincaré ball model $\mathbb{B}^d$, hyperbolic points reside strictly within $\|z\| < 1$. VersorC-Math computes exact geodesic arcs via projective correspondence with the Beltrami-Klein model $\mathbb{K}^d$, non-associative Möbius gyrovector additions $u \oplus v$, and closed-form $O(K)$ Einstein hyperbolic midpoints $\mu_E$.

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/06_poincare_hyperbolic_disk.png" alt="Poincaré Hyperbolic Disk" width="85%">
</p>

```python
from versorc_math import PoincarePoint

u = PoincarePoint([0.35, -0.15])
v = PoincarePoint([0.25, 0.45])
w = u.mobius_add(v)  # Möbius gyrovector sum u ⊕ v

# Compute exact geodesic arc orthogonal to unit circle
arc_points = u.geodesic_arc(v, num_steps=60)

# Exact Einstein hyperbolic center of mass
midpoint = PoincarePoint.einstein_midpoint([u, v, w], [1.0, 1.0, 1.0])
```

---

## Mathematical Foundations & Signatures

In Clifford Geometric Algebra, vector multiplication is governed by the geometric product:

$$u v = u \cdot v + u \wedge v$$

where $u \cdot v = \frac{1}{2}(uv + vu)$ is the symmetric inner contraction and $u \wedge v = \frac{1}{2}(uv - vu)$ is the antisymmetric outer wedge product.

| Signature | Dimension | Common Name | Typical Applications |
| :--- | :---: | :--- | :--- |
| $\mathcal{Cl}(2, 0)$ | $2^2 = 4$ | Planar GA | Complex numbers ($I^2 = -1$), 2D kinematics, conformal mappings |
| $\mathcal{Cl}(3, 0)$ | $2^3 = 8$ | Spatial 3D GA | Hamilton quaternions ($\mathbb{H} \cong \mathcal{Cl}^+(3,0)$), rigid body dynamics, optics |
| $\mathcal{Cl}^*(3, 0, 1)$ | $2^4 = 16$ | 3D PGA | SE(3) robotics, screw theory, Plücker lines, dual quaternions |
| $\mathcal{Cl}(4, 1)$ | $2^5 = 32$ | 3D CGA | Conformal transformations, spheres, circles, inversions |
| $\mathcal{Cl}(1, 3)$ | $2^4 = 16$ | 4D STA | Electrodynamics, Maxwell bivectors, Dirac equation, Lounesto spinors |
| $\mathbb{R}^8 \supset E_8$ | 240 roots | Gosset Lattice | Optimal sphere packing in 8D, Conway-Sloane closest-vector decoding |

---

## Quickstart Guides

### 1. Rust Integration

Add to your `Cargo.toml`:

```toml
[dependencies]
versorc-math = "0.2.1"

# Optional features:
# versorc-math = { version = "0.2.1", features = ["vulkan", "python", "bytemuck", "serde", "audit"] }
```

Basic Rust example:

```rust
use versorc_math::prelude::*;

fn main() {
    // 3D Euclidean Geometric Algebra Cl(3, 0)
    let e1 = Cl3::basis(1);
    let e2 = Cl3::basis(2);
    let bivector = e1.wedge(&e2);
    let dual = bivector.dual().unwrap();
    println!("Dual of e1 ^ e2: {:?}", dual);

    // 3D Projective Geometric Algebra Cl*(3, 0, 1) Motor
    let motor = PgaMotor::from_rotation_translation(&[0.0, 0.0, 1.0], std::f32::consts::PI, &[2.0, 1.0, 2.0]);
    let pt = PgaPoint::new(0.0, 0.0, 0.0);
    let transformed = motor.transform_point(&pt);
    println!("Transformed Point: {:?}", transformed.to_euclidean());
}
```

### 2. Python Integration (Zero Forced Dependencies)

Install via pip:

```bash
pip install versorc-math
```

Or build from source with Maturin:

```bash
maturin develop --release --features python
```

Pure Python example (no external runtime dependencies required; PEP 3118 compatible with `numpy.asarray(...)`):

```python
from versorc_math import Cl3, StaSpinor

# 3D Euclidean Cl(3, 0)
e1, e2, e3 = Cl3.e1(), Cl3.e2(), Cl3.e3()
e12 = e1 ^ e2
dual = e12.dual()

# Invertible multivector
mv = Cl3.from_scalar(2.0) + Cl3.from_vector(1.0, -1.0, 3.0)
inv_mv = mv.inverse()

# Relativistic Dirac Spinor (Lounesto Class 2)
psi = StaSpinor(scalar=1.0, pseudoscalar=0.0)
print("Spinor Class:", psi.lounesto_class())
```

---

## Backend Math Kernel: `VrcLine64` (64-Byte DOP Clifford Engine)

`VrcLine64` (`src/kernels/vrc_line64.rs`) is an L1 cache-line aligned (`#[repr(C, align(64))]`), zero-padding Structure-of-Arrays (SoA) kernel packing 8 geometric blade elements into exactly **64 bytes** (`8.0 B/element`):

| Offset (Bytes) | Size | SoA Lane | Role |
| :---: | :---: | :--- | :--- |
| `00..15` | 16 B | `scales: [i16; 8]` | Power-of-two scale anchor ($2^{\pm 32767}$ dynamic range, overflow guard) |
| `16..23` | 8 B | `blades: [u8; 8]` | Clifford basis bitmask `e1..e4` (bits `0..3`) + topological sign (bit `7`) |
| `24..55` | 32 B | `payload: [u32; 8]` | Unsigned Q2.30 fixed-point magnitude (`1.0 == 1 << 30`, ~31.6 effective bits) |
| `56..63` | 8 B | `meta: [u8; 8]` | Sticky numerical audit flags (`ZERO`, `UNIT`, `SATURATED`, `PRECISION_DROP`, `NORM_DRIFT_WARN`) |

All 8 Clifford basis products, reversions, involutions, conjugations, wedge products, left contractions, and Hodge duals are evaluated in parallel inside a single `u64` register via branchless SWAR bit logic (`blade_mul_euclid_swar`, `blade_mul_metric_swar`), paired with automatic AVX2 runtime dispatch (`geo_mul_auto`, `VrcRotor3DBatch8::compose_auto`, `sandwich_vec3_auto`), type-safe bounded domains (`VrcUnitBlade64`, `VrcRotor3DBatch8`), integer Newton-Raphson renormalization (`renormalize_newton_q30`), O(1) post-loop status auditing (`audit_meta_or()`), and hybrid IEEE 754 bridges (`from_f32_slice` / `to_f32_array`, `from_quats_f32` / `to_quats_f32`, `from_vecs_f32` / `to_vecs_f32`).

### Empirical Falsification vs. IEEE 754 (Measured Hardware Metrics & Relative Ratios, Brand-Agnostic)

Reproduce on your own hardware via `cargo test --release --test precision_audit -- --nocapture`, `cargo test --release --test vrc_realworld_audit -- --nocapture`, `RUSTFLAGS="-C target-cpu=native" cargo bench --bench throughput_vs_ieee`, `cargo bench --bench roof_memory_sweep`, and `cargo bench --features vulkan --bench vulkan_vrc_vs_ieee`.

| Evaluation Front | Silicon Class / Profile | Measured `VrcLine64` (Q2.30 + SWAR) | Measured IEEE 754 / Industrial Baseline | Relative Ratio |
| :--- | :--- | :---: | :---: | :---: |
| **Precision & Dynamic Range** | Architecture-independent (`proptest` + `precision_audit`) | `2.99e-10` (~31.6 eff. bits); exact at $2^{\pm 2000}$ | `f32`: `3.99e-8` (~24.6 bits); `f32`/`f64` overflow/underflow at $2^{\pm 2000}$ | **`67×`** lower mul err vs `f32` |
| **3D Norm Drift ($10^6$ steps)** | Unrenormalized $SO(3)$ rotors (`glam` baseline) | `2.80e-4` (unrenorm) · `4.29e-7` (+ int Newton/4096, $10^5$ steps) | `glam::Quat` (`f32`): `1.48e-2` ($10^6$) / `1.93e-3` ($10^5$) · `DQuat`: `4.99e-11` | **`53×`–`4,500×`** lower drift vs `f32` |
| **L1 Cache Cost (Callgrind)** | 64-byte L1 line (`4,096` blocks = `32,768` ops) | `8,194 D1mr` / `4,097 D1mw` (`8.0 B/elem`, `0 B` pad) | `wide::f64x4x2 + blades`: `12,291 D1mr` / `6,146 D1mw` (`96 B/blk`) | **`-33%` L1 misses** (theoretical min.) |
| **CPU ALU — 8 Blades** | `x86-64 AVX2` (`Criterion`) | `7.52 ns/blk` (`1.065 Gelem/s`) | `wide::f64x4x2`: `10.05 ns` (`796 Melem/s`) · `wide::f32x8`: `6.64 ns` (`1.205 Gelem/s`) | **`1.34×`** vs `f64x4x2` (`0.88×` `f32x8`) |
| **CPU ALU — 8× 3D Rotors** | `x86-64 AVX2` (`Criterion`) | `45.43 ns/blk` (`176.1 Melem/s`, `328.7k Ir`) | `glam::DQuat`: `64.00 ns` (`125.0 Melem/s`) · `glam::Quat`: `25.13 ns` · `nalgebra::Mat4`: `151.89 ns` | **`1.41×`** vs `DQuat` · **`3.34×`** vs `Mat4` |
| **CPU DRAM Roofline (`96 MB`)** | Memory-bandwidth bound (`Criterion`) | `6.36 ms` (`14.74 GiB/s`) | `wide::f64x4x2`: `9.73 ms` (`9.64 GiB/s`) · `wide::f32x8`: `6.74 ms` (`13.91 GiB/s`) | **`1.53×`** vs `f64x4x2` · **`1.06×`** vs `f32x8` |
| **GPU VRAM Bandwidth** | Consumer-class Vulkan GPU (`1:64` FP64, `4M` rotors) | `1.961 ms` (`16 B/rot`, `157–177 GB/s` peak BW) | `FP64`: `3.907 ms` (`32 B/rot`) · `FP32`: `1.964 ms` (`16 B/rot`) | **`1.99×`** vs `FP64` · **`1.00×`** vs `FP32` |
| **GPU ALU Compute (512 iters)** | Consumer-class Vulkan GPU (`1:64` FP64, `2.15G` ops) | `117.79 ms` (`18.23 G-(rot+sand)/s`, err `1.16e-4`) | `FP64`: `806.92 ms` (`2.66 G/s`) · `FP32`: `19.79 ms` (`108.5 G/s`, err `2.26e-3`) | **`6.85×`** vs `FP64` (`~20×` lower err vs `FP32`) |
| **Dense Local Block Add (`VrcBlock64`)** | `x86-64 AVX2` (`64 B`, 14× `i32` shared scale) | `8.58 ns/blk` (`1.631 Gelem/s`, `4.57 B/elem`) | `f64x14`: `18.29 ns` (`112 B`) · `f32x14`: `13.82 ns` (`56 B`) | **`2.13×`** vs `f64x14` · **`1.61×`** vs `f32x14` |
| **Exact Global Reduction (`VrcQuire64`)** | `64 B` 448-bit super-accumulator (`1,024` elems, `1e18`) | `4.101 µs` (`249.7 Melem/s`, bit-exact associative) | `f64` Kahan: `3.851 µs` (fails at `1e18`/`1e20`) · `f64` naive: `0.921 µs` (fails) | **`~1.0×` Kahan speed**, exact at `1e20` |
| **Extended Operator Catalog (`22+` ops)** | `vrc_line64_ops.rs` (`abs`, `div`, `sqrt`, `log2`, `exp2`, `sin_cos`, `tanh`) | `abs` SWAR: `4.71 ns` (`1.70 Gelem/s`); err `2.3e-10`–`1.2e-8` | `f64x8` `abs`: `6.85 ns`; `f32` err `2.0e-8`–`2.5e-7` | **`1.45×`** on `abs`; **`5×–128×`** lower err vs `f32` |
| **Honest Limit — Arbitrary Add** | `x86-64` disparate exponents (`1e6 + 1e-3`) | `86.71 ns/blk` (`92.3 Melem/s`, `add_arbitrary_scale_slow`) | Hardware `vaddps` / `vaddpd` (`~6–10 ns/blk`) | `~0.1×` (use `VrcQuire64` or `f64` at boundary) |

### When to Use the 64-Byte DOP Family vs. IEEE 754

- **Use `VrcLine64` / `VrcUnitBlade64` / `VrcRotor3DBatch8`** for memory-bandwidth-bound geometric simulations, long $SO(3)$ rotor/versor chains where `f32` drifts and `f64` doubles memory pressure, consumer GPU compute kernels where `FP64` is hardware-throttled (`1:32` / `1:64`), extreme multiplicative chains ($2^{\pm 32767}$ without `log`/`exp`), and bit-exact deterministic lockstep or branchless cryptographic/lattice pipelines.
- **Use `VrcBlock64`** for dense local additions sharing a block exponent (`2.13×` faster than `f64x14`), and **`VrcQuire64`** for globally associative, cancellation-proof reductions (`sum`, `dot`, Kahan/Rump) where even `f64` loses digits.
- **Use IEEE 754 (`f32` / `f64`)** for isolated per-lane arbitrary-exponent additions (`add_arbitrary_scale_slow`, `86.71 ns/blk`) or hardware-dedicated scalar transcendentals (`vsqrtpd`, `libm`) when bit-exact cross-platform integer determinism and extended $2^{\pm 32767}$ range are not required.

---

## Linear-Scaling Quantum Chemistry & Rotor Basis (`rotor_basis`, `CgaSphere64`, `sp2`)

In addition to fixed-point DOP kernels and LLM quantization, `versorc-math` provides double-precision geometric and linear-scaling primitives validated against Fortran MOPAC 23.2.5 and `faer`:

| Module / Primitive | Key APIs | Purpose & Verified Highlights |
| :--- | :--- | :--- |
| **`versorc_math::rotor_basis`** | `Cl3Rotor`, `mopac_p_from_vec_with_r`, `mopac_pd_from_vec_with_r`, `align_z_to_vec_batch_soa` | Zero-trigonometry $\mathrm{Cl}(3,0)$ rotors for $L=1$ ($p$) and $L=2$ ($d$) two-center integrals and analytical Lie-algebra gradients; cancellation-free antiparallel pole handling (`uz < -0.5`) with strict $SO(2)$ gauge consistency. See [explanations/09_mopac_rs_versor_crossover.md](explanations/09_mopac_rs_versor_crossover.md). |
| **`versorc_math::cga` (`f64`)** | `CgaPoint64`, `CgaSphere64`, `CgaCircle64` | Double-precision $\mathcal{Cl}(4,1)$ zero-`sqrt` sphere containment, radical-plane 2-sphere circle intersections, and algebraic 3-sphere point-pair meets for molecular solvation cavities (COSMO). |
| **`versorc_math::sp2`** | `BcsrBlockMatrix`, `BcsrSp2Workspace`, `sp2_purify_bcsr`, `solve_sp2_bcsr`, `Sp2Config` | Zero-runtime-dependency $O(N)$ Block-Compressed Sparse Row (64 B aligned `AlignedVec64`) Niklasson SP2 spectral purification with Gustavson SpGEMM, dynamic Frobenius block pruning ($\tau = 10^{-9}$ default), persistent `Barrier` pool, and safe AVX2+FMA `*_auto` dispatch (`11.10x` over multithreaded `faer` at `4,506` orbitals). See [explanations/10_hyperbolic_sp2_mvp.md](explanations/10_hyperbolic_sp2_mvp.md). |
| **`versorc_math::audit`** (`--features audit`) | `run_rotor_basis_audit`, `oracle_align_z_to_unit_vec` | 6-regime numerical & cross-ISA audit suite backed by a 256-bit `dashu-float` reference oracle (`cargo test --release --features audit --test test_rotor_audit`). |
| **`versorc_math::serde_interop`** (`--features serde`) | `de_f32_nan_or_null`, `ser_f32_nan_as_null`, `de_vec_f32_nan_or_null`, `ser_vec_f32_nan_as_null` | JSON `null <-> f32::NAN` interop helpers alongside `Serialize`/`Deserialize` derives on `VrcLine64`, `VrcBlock64`, `VrcQuire64`, `PoincarePoint`, and `CayleyKleinSpace`. |

---

## Integrating `versorc-math` as a Low-Level Mathematical Backend

`versorc-math` compiles with **zero required runtime dependencies** (`vulkan`, `python`, `bytemuck`, `serde`, and `audit` are opt-in feature flags; benchmark rivals live strictly in `[dev-dependencies]`). All SIMD kernels provide safe runtime-dispatched `*_auto` wrappers (`matvec_clifford_3bit_auto`, `dot_clifford_3bit_cache_line_auto`, `process_row_gustavson_auto`, `cpu_supports_avx2_fma`) with portable scalar fallback on non-AVX2 hosts. Its `#[repr(C, align(64))]` data structures are designed to serve as a drop-in mathematical backend across ecosystems:

| Target Ecosystem | Integration Path | Key Primitive / ABI |
| :--- | :--- | :--- |
| **Rust Crates & Engines** | `versorc-math = "0.2.1"` in `Cargo.toml` | `use versorc_math::prelude::*;` (`VrcLine64`, `VrcRotor3DBatch8`, `Cl3`, `Cl3Rotor`, `PgaMotor`, `CgaSphere64`, `PoincarePoint`, `BcsrBlockMatrix`) |
| **C / C++ / Simulators** | Shared/static library (`cdylib` / `staticlib`) + `cbindgen` | `VrcLine64`, `VrcRotor3DBatch8`, `VrcVec3Batch8` are `#[repr(C)]` (`align(64)`) for zero-copy FFI |
| **Python / NumPy / PyTorch** | Native wheel via `pip install versorc-math` (PyO3 + Maturin) | Zero-copy PEP 3118 `VersorBufferF32` compatible with `numpy.asarray(...)` |
| **Vulkan / GPU Pipelines** | `features = ["vulkan"]` or embedded SPIR-V binaries | Precompiled `.spv` compute kernels + `ash` dispatchers |

Minimal hybrid Rust backend example (entering from `f32`, running Q2.30 AVX2 in the hot loop, exiting to `f32`):

```rust
use versorc_math::prelude::*;

let quats = [[0.70710677_f32, 0.0, 0.0, 0.70710677]; 8]; // [w, x, y, z]
let vecs = [[1.0_f32, 0.0, 0.0]; 8];

let rotor = VrcRotor3DBatch8::from_quats_f32(&quats);
let v_in = VrcVec3Batch8::from_vecs_f32(&vecs);
let v_out = rotor.sandwich_vec3_auto(&v_in).to_vecs_f32();
```

---

## Hardware & Microarchitectural Benchmarks

In large Transformer projection layers ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$), outlier channels degrade naive low-bit quantization. `versorc-math` applies an isotropic Dyadic Walsh Versor rotation:

$$\mathbf{W}_{\text{rot}} = \mathbf{W} \mathbf{H}_D, \quad \mathbf{x}_{\text{rot}} = \mathbf{x} \mathbf{H}_D$$

Because $\mathbf{H}_D \mathbf{H}_D^T = \mathbf{I}$, inner products are strictly preserved: $\langle \mathbf{W}_i, \mathbf{x} \rangle = \langle \mathbf{W}_i \mathbf{H}_D, \mathbf{x} \mathbf{H}_D \rangle$.

### Geometric Quantization, Compressed KV-Cache & Context Extension APIs

| Primitive | Module | Layout / Footprint | Mathematical Kernel & Use Case |
| :--- | :--- | :---: | :--- |
| **`Clifford4Dp4aPair128`** | `quantization::clifford_4bit_dp4a` | `68 B / 128w` (`4.25 bpw`) | Symmetric INT4 with FWHT rotation + `PreparedClifford4Input` for HW INT8 `DP4A` / AVX2 |
| **`E8Dp4aPair128`** | `quantization::e8_dp4a` | `36 B / 128w` (`2.25 bpw`) | Conway–Sloane shifted $E_8$ lattice (`{-3,-1,+1,+3}`) with zero-LUT SWAR unpack; shares `PreparedClifford4Input` (`-47.1%` footprint vs Clifford4) |
| **`KvQ8Block64`** | `quantization::turboquant` | `68 B / 64e` (`8.50 bpw`) | Zero-padding symmetric `Q8_0` KV-cache block (`cos > 0.9999`, `-46.9%` vs FP16) |
| **`TurboQuantBlock64`** | `quantization::turboquant` | `36 B / 64e` (`4.50 bpw`) | 64-pt FWHT + 3-bit Lloyd–Max + 1-bit QJL residual (`-71.9%` vs FP16; operates directly in rotated attention space via $\mathbf{H}^T\mathbf{H}=\mathbf{I}$) |
| **`PlanarSpinorBank::from_rope_yarn`** | `versor::planar_bank` | Even `rotary_dim` | YaRN NTK-by-parts frequency scaling (`apply_in_place_partial_neox`) for extended-context transformers |
| **`VrcQuire64::dot_f32_exact` / `sum_f64_exact`** | `kernels::vrc_subkernels` | `64 B` (448-bit) | Bit-exact, cancellation-proof super-accumulator reductions for numerical auditing & reference checks |

### Silicon Benchmark (1408 × 2048 Expert Projection Layer)

Single-threaded `--release` evaluation on `x86_64` AVX2 (`AMD Ryzen 7 170`, 50-iteration mean latency per 2,883,584-weight MoE projection):

| Representation | Precision | Footprint | Latency | Throughput | Speedup vs FP32 | Cosine vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense FP32** | 32-bit | 11.00 MiB | 2735.6 µs | 2.11 GFLOPS | 1.00× (baseline) | 1.00000 |
| **VrcAsym64** | 4.50 bpw | 1.55 MiB | 2137.9 µs | 2.70 GFLOPS | 1.28× | 0.99929 |
| **Clifford 3-Bit (Scalar)** | 4.00 bpw | 1.38 MiB | 10980.5 µs | 0.53 GFLOPS | 0.25× (ALU bound) | 0.99620 |
| **Clifford 3-Bit (AVX2 `vpermps`)** | 4.00 bpw | 1.38 MiB | **418.2 µs** | **13.79 GFLOPS** | **6.54×** (`26.26×` vs Scalar) | **0.99620** |

Run benchmarks locally in release mode:
```bash
cargo test --release --test test_risk_audit_silicon -- --nocapture
cargo test --release --test test_quantization_static_benchmark -- --nocapture
```

---

## Vulkan Compute Shaders

`versorc-math` embeds precompiled SPIR-V compute shaders via `include_bytes!`:
- `pga_transform.spv`: Rigid tensor point transformation $p' = M p M^\sim$ on arbitrary batches in GPU VRAM.
- `cga_transform.spv`: Conformal transformations (spherical inversions, dilations, translations).
- `ga_cl3_batch.spv`, `poincare_mobius_batch.spv`: Batched $\mathcal{Cl}(3,0)$ geometric product and Poincaré ball Möbius additions.
- `rope.spv`, `silu_mul.spv`, `rmsnorm.spv`, `vec_add.spv`: High-performance Transformer building blocks.

Verify Vulkan integration on your GPU:
```bash
cargo test --features vulkan --test test_vulkan_compute -- --nocapture
```

---

## Verification Scope & Domain Boundaries

To maintain strict scientific transparency, `versorc-math` distinguishes explicitly between mathematical regimes that are empirically verified today and boundary regimes that remain outside current standalone test coverage:

### Empirically Verified Domains (`v0.2.1`)
- **Clifford Algebra Axioms & Signatures:** $\mathrm{Cl}(p,q,r)$ grade/sign identities, PGA rigid motors (including ideal points $w=0$), CGA $\mathrm{Cl}(4,1)$ sphere meets, STA Lounesto spinor classes, and Cayley–Klein dual reflections (`test_clifford_axioms`, `test_pga3d`, `test_cga3d`, `test_sta`, `test_cayley_klein_ga`).
- **Full $S^2$ & Antiparallel South-Pole Singularity (`Cl3Rotor`):** Audited across Fibonacci $S^2$, logarithmic polar sweeps ($\theta = \pi - 10^{-k}$, $k=1..16$), `ChaCha8` random samples, and $L=1/L=2$ orthogonality against a 256-bit `dashu-float` oracle (`test_rotor_audit`: median `1 ULP`, max `6 ULPs`).
- **Poincaré Ball Boundary ($\|x\| = 1 - 10^{-k}$, $k=1..7$):** Audited against a 256-bit `dashu-float` oracle (`test_poincare_boundary_audit`): geodesic distance `rel <= 4.96e-6` and Möbius addition `L2 <= 2.19e-6` up to `||x|| = 0.99999` (`k = 5`), safe `1 - 1e-5` clamp saturation for `k >= 6`, and finite `NaN`/`Inf` projection via `project_to_ball`.
- **Fixed-Point Dynamic Range, Norm Drift & Cancellation (`VrcLine64` / `VrcQuire64`):** Audited across $2^{\pm 300}$, $10^6$ unrenormalized 3D rotations, Kahan/Rump cancellation (`[1e20, 1.0, 1e-6, -1e20]`), exact AVX2 vs. scalar parity, and 256-case `proptest` permutation invariance (`precision_audit`, `vrc_numpy_catalog_audit`, `test_avx2_kernels_differential`, `test_mathematical_domain_audit`).
- **Lattice Geometry, Adversarial LLM Distributions & Post-Softmax Attention (`E8`, `A3`, `Clifford4`, `TurboQuant64`, `KvQ8`):** 240 $E_8$ roots, exact $O(1)$ $A_3 \cong D_3$ CVP, exhaustive 65,536-value `f32_to_f16` roundtrip, Laplace / `100x` massive-outlier / skewed / 95%-sparse distributions (`cos >= 0.994` for C4/TQ64, `>= 0.940` for E8), post-`softmax` KV-cache KL (`1.56e-3` TQ64, `6.39e-6` KvQ8, exact top-1), and 32-layer chained residual drift (`0.9957` C4, `0.9328` E8).
- **Ultra-Long-Context YaRN (`1K -> 1M` Tokens) & Property-Based Edge Fuzzing:** `PlanarSpinorBank::from_rope_yarn` verified against an exact `f64` reference (`rel_L2 = 2.96e-6` at `1K`, `9.47e-5` at `32K`, `3.79e-4` at `128K`, `2.94e-3` at `1M`; `norm_err < 4e-8`, `tail_err = 0.0`), plus `1,024` randomized `proptest` cases across `Cl3Rotor`, `CgaSphere64` (including identical/concentric spheres), all quantization codecs, and `VrcQuire64` (`test_mathematical_domain_audit`).
- **SP2 Gap-Boundary Sweep & Insulating Spectral Purification (`sp2`):** Verified against `faer` symmetric EVD across gaps `4.0 -> 0.05 eV` (`||P - P_faer||_F <= 3.48e-9`, `27` iters at `0.05 eV`), disconnected/repeated-eigenvalue blocks (`2.35e-11`), clean non-convergence reporting (`conv = false`, zero `NaN`) at exact zero-gap degeneracy (`0.00 eV`), synthetic $9\times 9$ $d$-orbital blocks (`test_sp2_audit`, `test_mathematical_domain_audit`), and converged `Ala4..Ala180` (`4,506` orbitals, `11.10x` speedup, $|\Delta E|/N_{\text{at}} \le 1.35\times 10^{-9}\text{ kcal/mol}$).

### Known Out-of-Scope / Future Work (Tracked for `0.2.x` / `0.3.0`)
- **Finite-Temperature / Metallic `sp2` Solver ($\Delta_{\text{HL}} = 0$):** Zero-gap / fractional-occupation metallic systems cleanly return `converged = false` for dense EVD fallback; finite-temperature Fermi–Dirac / TRS4 purification is not yet implemented.
- **Full-Scale Real LLM Checkpoint Perplexity:** Standalone tests cover adversarial mathematical distributions, post-`softmax` attention KL, and 32-layer synthetic residual stacks, but not end-to-end WikiText/MMLU perplexity on multi-billion-parameter pretrained checkpoints (validated in downstream LLM runtimes).
- **Breaking Geometric Conventions (`v0.3.0`):** Resolving the documented $2\times$ conformal factor jump at $|\tau| = 10^{-7}$ in `CayleyKleinSpace` and the plane-offset sign convention in `CgaCircle::from_sphere_plane_intersection` is deferred to `v0.3.0` to preserve `0.2.x` compatibility.
- **Headless GPU Execution in CI:** GitHub Actions validates all 8 SPIR-V binaries with `spirv-val` and compiles `--features vulkan` tests (`--no-run`), while live Vulkan numerical parity runs locally on GPU hardware; software Vulkan CI execution via Mesa Lavapipe is planned.

---

## Collaboration & Contact

`versorc-math` is maintained as an open technical foundation under the Apache License 2.0. Bug reports, numerical edge cases, SIMD/Vulkan kernel improvements, and downstream integrations are welcome through [GitHub Issues](https://github.com/versorc/versorc-math/issues) and [Pull Requests](https://github.com/versorc/versorc-math/pulls).

Maintainer contact: `zeph.systems@proton.me`

---

## Citation

If you utilize `versorc-math` in your research, academic publications, or open-source software, please cite:

```bibtex
@software{versorc_math_2026,
  author       = {{The VersorC Project Contributors}},
  title        = {versorc-math: High-Performance Clifford Geometric Algebra and Versor Quantization Engine},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.2.1},
  doi          = {10.5281/zenodo.24153329},
  url          = {https://github.com/versorc/versorc-math}
}
```

---

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE) or http://www.apache.org/licenses/LICENSE-2.0).

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
