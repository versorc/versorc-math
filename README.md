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

# VERSORC-MATH: Clifford Geometric Algebra & Versor Engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-math/blob/main/LICENSE)
[![Crates.io](https://img.shields.io/crates/v/versorc-math.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-math)
[![Crates.io Downloads](https://img.shields.io/crates/d/versorc-math.svg?color=orange&label=crates.io%20downloads)](https://crates.io/crates/versorc-math)
[![PyPI](https://img.shields.io/pypi/v/versorc-math.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-math/)
[![Python](https://img.shields.io/pypi/pyversions/versorc-math.svg?color=blue&label=python)](https://pypi.org/project/versorc-math/)
[![Documentation](https://img.shields.io/docsrs/versorc-math.svg?color=green&label=docs.rs)](https://docs.rs/versorc-math)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24153329.svg)](https://doi.org/10.5281/zenodo.24153329)
[![CI](https://github.com/versorc/versorc-math/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-math/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-math?color=brightgreen&label=release)](https://github.com/versorc/versorc-math/releases)
[![GPU: CUDA & Vulkan Slang AOT](https://img.shields.io/badge/Compute-CUDA%20%7C%20Vulkan%20(Slang%20AOT)-green.svg)](https://github.com/versorc/versorc-math)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/versorc/versorc-math/pulls)

**Pure-Rust Clifford Geometric Algebra, 64-byte DOP versor kernels, exact 448-bit reductions, statistical manifolds, 0D grid topology, deployable spectral fields, and 15 Slang AOT GPU kernels (`Vulkan SPIR-V` + `CUDA PTX/NVRTC` + `CPU SIMD`) — zero required runtime dependencies.** Ships zero-copy PyO3 bindings, PEP 561 `.pyi` stubs, and the `versorc-math` CLI under the **Apache License 2.0**.

| What You Can Run Today (`v0.2.6`) | Rust / Python / CLI | Practical Outcome |
| :--- | :--- | :--- |
| **Geometric Algebra, DOP & Quantum Chemistry** | `Cl3`, `PgaMotor`, `CgaSphere64`, `Cl3Rotor`, `VrcLine64`/`Quire64`, `sp2` | Branchless `SE(3)`/`CGA` transforms, cancellation-free reductions, `O(N)` BCSR SP2 |
| **LLM / Embedding Geometry & Preconditioning** | `latent_geometry`, `DyadicWalshVersor`, `versorc-math representations` / `precondition` | Spectral rank, unbiased `HSIC_1` CKA (+ null control), BW, TwoNN, `E8`/`C4`/`TQ64`/`KvQ8` probes |
| **Regime Shifts & 2D Field Topology** | `stat_manifold`, `manifold_grid`, `versorc-math series` / `fields` | Scale-invariant Fisher-Rao changepoints, `K`/`H` curvature, `cond(g)`, Elder-rule 0D persistence, GPU batch |

### What's New in `v0.2.5` (Visual Showcase & GPU Benchmarks)

**Offline HTML report (Figures 1-7, methodology, appendix, and GPU benchmark tables):** [docs/reports/versorc_math_canonical_report.html](https://github.com/versorc/versorc-math/blob/main/docs/reports/versorc_math_canonical_report.html) ([raw download](https://raw.githubusercontent.com/versorc/versorc-math/main/docs/reports/versorc_math_canonical_report.html) · [report index](https://github.com/versorc/versorc-math/blob/main/docs/reports/README.md)).

<p align="center">
  <img src="https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig7_v0_2_5_gpu_benchmarks.png" alt="versorc-math v0.2.5 Universal GPU Benchmarks and Precision" width="96%">
</p>

| `v0.2.5` GPU Kernel Snapshot (`SM 8.9`, Vulkan & CUDA) | CPU `f64` / `f32` (`ms`) | VK VRAM (`ms`) | CU VRAM (`ms`) | Max Rel Err vs `f64` (VK / CU) |
| :--- | ---: | ---: | ---: | :---: |
| `curvature_kh` (`512x512`, NaN-masked `K`/`H`) | `18.015` / `5.122` | **0.071** | **0.028** | `8.50e-8` / `8.48e-8` |
| `pullback_spectral` (`256x256x16`, `area`/`eig`/`cond`) | `6.931` / `5.606` | **0.242** | **0.277** | `1.25e-6` / `1.15e-6` |
| `fisher_rao_gaussian` (`N=65,536`) | `--` / `1.084` | **0.044** | **0.010** | `5.72e-7` / `3.63e-7` |
| `fisher_rao_cauchy` (`N=65,536`) | `--` / `1.070` | **0.031** | **0.008** | `2.40e-7` / `2.31e-7` |
| `pairwise_l2` (`1024x512`) | `258.47` / `--` | **11.980** | **11.987** | `7.73e-7` / `7.73e-7` |

*Exact `NaN`/`Inf` mask parity across all backends. All 15 Slang AOT kernels are listed in [Universal GPU Compute Shaders](#universal-gpu-compute-shaders-slang-aot-cuda--vulkan--cpu-fallback) (14 benchmarked in the archived `v0.2.5` [Section 8 HTML report](https://github.com/versorc/versorc-math/blob/main/docs/reports/README.md); kernel #15 `spectral_align_batch` is parity-tested across CPU/Vulkan/CUDA).*

| Orthogonal Preconditioning (`DyadicWalshVersor`) | Layer Ablation & Relational Predictors |
| :---: | :---: |
| ![Preconditioning and Normalization](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig1_normalization_and_preconditioning.png) | ![Layer Ablation and Predictors](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig2_ablation_and_predictors.png) |
| **Audited 2D Manifold (`mask==5`, LDM-6, PCA-2 Pullback)** | **0D Persistence, Betti-0 Curves & `cond(g)` Conditioning** |
| ![Audited 2D Manifold](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig4_nuclear_ripl4_audit.png) | ![0D Persistence and Conditioning](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig6_topology_mergetree_and_shadows.png) |

Additional canonical figures from the offline report: [Matched-Byte Compression Regimes (`fig3`)](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig3_ga_compression_benchmarks.png) and [Internuclear Dynamics & `CauchyManifoldPoint64` Resonances (`fig5`)](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig5_internuclear_dynamics.png).

### What's New in `v0.2.6` (Alignment, Deployable Spectral Fields, Slang #15 & AVX2 `E8-DP4A`)

`v0.2.6` is merged on `main` (PR #16, pending tag `v0.2.6` for `crates.io` / PyPI publication). It adds the complete cross-model alignment, spectral-compression, and exact-distortion toolkit alongside a vectorized, higher-fidelity `E8-DP4A` CPU codec and the `pyo3 0.29.3` security upgrade. Full iteration history lives in [CHANGELOG.md](https://github.com/versorc/versorc-math/blob/main/CHANGELOG.md); silicon evidence and the two-horizon roadmap live in [explanations/11_two_horizon_roadmap_and_e8_spectral_findings.md](https://github.com/versorc/versorc-math/blob/main/explanations/11_two_horizon_roadmap_and_e8_spectral_findings.md).

#### 1. Cross-Architecture Representation Alignment (`orthogonal_procrustes` & `affine_ridge_align`)
Comparing activations across different seeds, hidden widths, or model families fails in raw coordinates because representations are freely rotated, permuted, or rescaled. `v0.2.6` provides two complementary pure-Rust `f64` solvers (CPU-only; matrix application also runs on GPU via `procrustes_apply`):
- **`orthogonal_procrustes` / `orthogonal_procrustes_from_cross_cov`:** One-sided Jacobi SVD matching `nalgebra` / `scipy.linalg.orthogonal_procrustes` (`< 1e-10`), supporting `O(d)`, proper rotations `SO(d)` (`proper_rotation = true`), rectangular dimensions (`dim_a != dim_b`), and `.to_householder_chain()` factorization into 1-versor reflections.
- **`affine_ridge_align`:** When rigid rotations leave non-isometric residuals (for example, different training seeds or architectures), centered Cholesky Ridge fits an affine map `(W, b)`. Because linear/affine maps extrapolate badly outside their calibration distribution, `affine_ridge_align` audits regularized **Mahalanobis^2 coverage** on optional `eval_a` samples (`DEFAULT_MAX_MAHALOBIS_RATIO = 3.0`) and checks conditioning — **automatically falling back to `orthogonal_procrustes`** with explicit `fallback_reason` (`"ood_coverage_exceeded"` or `"ill_conditioned"`).

#### 2. Deployable Spectral Fields & Geometry Gate (`spectral_field`)
Instead of storing dense matrices or 2D fields, `WalshSpectralField64` (1D/row-wise Walsh-Hadamard) and `DctSpectralField2D` (2D DCT-II grids) compress a single object or a paired transition `(A, B)` into truncated spectral coefficients deployed on demand at `alpha in [0, 1]` (`0 -> A`, `1 -> B`, `0.5 -> fused midpoint`).
- **`select_interp_mode(delta_rel, threshold=0.25)`:** Uses Gromov delta-hyperbolicity (`latent_geometry::gromov_delta_hyperbolicity`) as an automatic curvature gate — selecting **`poincare_geodesic`** for tree-like/hierarchical spaces (`delta_rel < 0.25`) and antiparallel-safe **`polar_geodesic`** for flat/spherical/product spaces (`delta_rel >= 0.25`). *(Linear and polar interpolation run on both CPU and GPU; `poincare_geodesic` is CPU-only.)*

#### 3. Cancellation-Free `VrcQuire64` Isometry Distortion (`pairwise_isometry_error_exact`)
Measures how faithfully a deployed manifold preserves original pairwise distances, `||D_orig - D_desp||_F / ||D_orig||_F`, accumulated inside the 448-bit `VrcQuire64` super-accumulator with automatic power-of-two prescaling (`pairwise_isometry_error_with_base_exp`) and checked `meta` / `has_quire_issue` reporting.

#### 4. Slang AOT GPU Kernel #15 (`spectral_align_batch`)
Compiled ahead-of-time from a single Slang source to Vulkan SPIR-V 1.3, CUDA PTX (`SM 7.5+`), NVRTC fallback (all 15 kernels NVRTC-verified), and CPU fallback via `dispatch_spectral_align_batch` / `*_device`: `walsh_deploy` (`op_code = 0`), `dct2_deploy` (`1`), `procrustes_apply` (`2`), and `isometry_partials` (`3`).

#### 5. Vectorized & Refined `E8-DP4A` (`4.35x` CPU Speedup, `-6.55%` MSE)
- **Performance:** Public entry points `quantization::e8_dp4a::{matvec_e8_dp4a_prepared, dot_row_e8_dp4a_prepared, matvec_e8_dp4a_bytes_prerotated}` now dispatch automatically to an internal 4-row register-blocked AVX2+FMA+F16C kernel (`7168x2048`: `5.3555 ms / 2.3 GB/s -> 1.2325 ms / 10.0 GB/s`, **`4.35x` speedup**).
- **Fidelity:** Removed the single-coset `D_8 + 1/2` even-sum parity constraint inside `project_to_d8_box`, keeping the bit-identical `36 B / 128w` (`2.25 bpw`) zero-LUT SWAR DP4A layout over symmetric 2-bit levels `{-3, -1, +1, +3}` (**`-6.55%` MSE** and **`-0.074 KL`** prose across 20 stacked Granite-1B layers).
- **What improves vs. unchanged:** Directly improves `e8_dp4a` CPU matvec/dot, `latent_geometry::rate_distortion_profile` (Rust + Python), and downstream `versorc-moe` Tier-2 CPU execution and `.vrc` compilation. Exact Conway-Sloane `E8` (`src/lattice/e8.rs`), GPU `quant_lattice_batch`, `Clifford3Bit*`, `Clifford4Dp4aPair128`, `TurboQuantBlock64`, `KvQ8Block64`, `sp2`, and the remaining Slang kernels are unchanged.

#### 6. Security & Stability (`pyo3 0.29.3`)
Upgraded `pyo3` from `0.26.0` to `0.29.3` (explicit `from_py_object` on all 32 `Clone` `#[pyclass]` types), resolving Dependabot advisories `GHSA-36hh-v3qg-5jq4` (high) and `GHSA-chgr-c6px-7xpp` (medium) — neither vulnerable API was used in `src/python/`.

```python
import versorc_math as vm

a = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]]
b = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]

rot = vm.latent_geometry.orthogonal_procrustes(a, b, proper_rotation=True)
ridge = vm.latent_geometry.affine_ridge_align(a, b, eval_a=a, procrustes_fallback=True)
mode = vm.spectral_field.select_interp_mode(delta_rel=0.40)  # -> "polar_geodesic"
field = vm.spectral_field.WalshSpectralField64.from_dense_pair(a, b, top_k=2, interp_mode=mode)
mid = field.deploy_at(0.5)
d_a = vm.latent_geometry.pairwise_euclidean_distances(a)
d_mid = vm.latent_geometry.pairwise_euclidean_distances([[float(v) for v in row] for row in mid])
iso = vm.latent_geometry.pairwise_isometry_error_exact(
    [v for row in d_a for v in row], [v for row in d_mid for v in row]
)
print(mode, round(rot["residual_fro"], 6), ridge["fallback_used"], round(iso["error"], 4))
```

*Note: `docs/reports/versorc_math_canonical_report.html` and `fig1..fig7` remain the archived `v0.2.5` (14-kernel) visual benchmark snapshot.*

### Foundation Architecture Summary (`v0.2.1` - `v0.2.5`, Technical Text Reference)

- **1. Algebraic & Spectral Scope:** Complete 15-operator Clifford GA hierarchy across `Cl(2,0)`, `Cl(3,0)`, `Cl*(3,0,1)` PGA, `Cl(4,1)` CGA (`f32` + `f64`), `Cl(1,3)` STA/Lounesto spinors, `PoincarePoint`/`PoincarePoint64` hyperbolic gyrovector geometry, `E8`/`A3` lattices, `Cl3Rotor` trig-free basis, `O(N)` BCSR SP2 spectral purification (`11.10x` vs `faer` at `4,506` orbitals), and `spectral_field` / `latent_geometry` alignment primitives.
- **2. Hardware Orchestration:** Cache-line aligned `#[repr(C, align(64))]` SoA kernels (`VrcLine64`, `VrcBlock64`, `VrcQuire64` 448-bit super-accumulator) with runtime AVX2/FMA `*_auto` dispatch (including 4-row `E8-DP4A` AVX2+FMA+F16C) and 15 single-source Slang AOT compute shaders compiled ahead-of-time to Vulkan SPIR-V 1.3, CUDA PTX (`SM 7.5+`), and NVRTC fallback (`ComputeBackendKind::CpuFallback` when no GPU is present).
- **3. Empirical Verification:** Audited against 256-bit `dashu-float` reference oracles (`--features audit`), `faer` symmetric EVD, `glam`/`nalgebra`/`wide` baselines, and `proptest` fuzz suites. *Archived `v0.2.1` overview diagrams are preserved separately in [`examples/plots/`](https://github.com/versorc/versorc-math/blob/main/explanations/README.md#4-reports--archived-architecture-diagrams).*

Reproduce the core verification pillars locally in under 5 seconds (zero GPU or external data required):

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
8. [Statistical Manifolds, 2D Curvature Grids & Latent Geometry (`v0.2.5`)](#statistical-manifolds-2d-curvature-grids--latent-geometry-v025)
9. [Integrating `versorc-math` as a Low-Level Mathematical Backend](#integrating-versorc-math-as-a-low-level-mathematical-backend)
10. [Hardware & Microarchitectural Benchmarks](#hardware--microarchitectural-benchmarks)
11. [Universal GPU Compute Shaders](#universal-gpu-compute-shaders-slang-aot-cuda--vulkan--cpu-fallback)
12. [Verification Scope & Domain Boundaries](#verification-scope--domain-boundaries)
13. [Collaboration & Contact](#collaboration--contact)
14. [Citation](#citation)
15. [License](#license)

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
> For complete mathematical proofs, axioms, and grade shift derivations for each operator, see [explanations/02_clifford_operators_and_products.md](https://github.com/versorc/versorc-math/blob/main/explanations/02_clifford_operators_and_products.md).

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
> An exhaustive academic bibliography with detailed theorem citations and source mapping is cataloged in [explanations/08_canonical_literature_and_theoretical_foundations.md](https://github.com/versorc/versorc-math/blob/main/explanations/08_canonical_literature_and_theoretical_foundations.md).

---

## Visual Gallery & Algebraic Capabilities

> [!NOTE]
> `versorc-math` has zero mandatory runtime dependencies (`numpy`, `matplotlib`, and `ganja.js` are never required). The static plots below are generated by the standalone script [examples/generate_plots.py](https://github.com/versorc/versorc-math/blob/main/examples/generate_plots.py), which imports `numpy` and `matplotlib` strictly outside the core package; pure JSON interchange for external `ganja.js` viewers is shown in [examples/ganja_demo.py](https://github.com/versorc/versorc-math/blob/main/examples/ganja_demo.py).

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

# Intersection circle with horizontal cutting plane z = 0.8 (n.x - d = 0)
circle = CgaCircle.from_sphere_plane(sphere, plane_normal=[0.0, 0.0, 1.0], plane_d=0.8)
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

### 1. Rust Crate (`crates.io`)

See the dedicated Rust guide and feature matrix in [README_CRATES.md](https://github.com/versorc/versorc-math/blob/main/README_CRATES.md) ([crates.io](https://crates.io/crates/versorc-math) · [docs.rs](https://docs.rs/versorc-math)).

```toml
[dependencies]
versorc-math = "0.2.5"
# Optional features: "gpu-universal", "vulkan", "cuda", "python", "bytemuck", "serde", "audit"
```

### 2. Python Package (`PyPI`, 43 Exported Symbols on `main`)

See the dedicated Python guide, API table, 10 copy-paste recipes (including `stat_manifold`, `manifold_grid`, `latent_geometry`, and `workflows`), and conventions in [README_PYPI.md](https://github.com/versorc/versorc-math/blob/main/README_PYPI.md) ([PyPI](https://pypi.org/project/versorc-math/)).

```bash
pip install versorc-math
```

```python
import versorc_math as vm

ctx = vm.UniversalComputeContext.init("auto")  # CUDA -> Vulkan -> CPU-SIMD
vm.catalog(section="manifolds")                # Static API & backend tree
report = vm.audit.run_gpu_audit(backends="available", reference="cpu", print_report=False)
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
| **Precision & Dynamic Range** | Architecture-independent (`proptest` + `precision_audit`) | `2.990e-10` (~31.6 eff. bits); exact at $2^{\pm 2000}$ | `f32`: `3.985e-8` (~24.6 bits); `f32`/`f64` overflow/underflow at $2^{\pm 2000}$ | **`67.2×`** lower mul err vs `f32` |
| **3D Norm Drift ($10^6$ steps)** | Unrenormalized $SO(3)$ rotors (`glam` / `nalgebra` controls) | `2.798e-4` (unrenorm) · `4.289e-7` (+ int Newton/4096, $10^5$ steps) | `glam::Quat` (`f32`): `1.483e-2` ($10^6$) / `1.931e-3` ($10^5$) · `nalgebra::Quat` (`f32`): `1.480e-2` ($10^6$) · `glam::DQuat` (`f64`): `4.989e-11` | **`53×`–`4,500×`** lower drift vs `f32` |
| **L1 Cache Cost (Callgrind)** | 64-byte L1 line (`4,096` blocks = `32,768` ops) | `8,194 D1mr` / `4,097 D1mw` (`8.0 B/elem`, `0 B` pad) | `wide::f64x4x2 + blades`: `12,291 D1mr` / `6,146 D1mw` (`96 B/blk`) | **`-33%` L1 misses** (theoretical min.) |
| **CPU ALU — 8 Blades** | `x86-64 AVX2` (`Criterion`) | `7.52 ns/blk` (`1.065 Gelem/s`) | `wide::f64x4x2`: `10.05 ns` (`796 Melem/s`) · `wide::f32x8`: `6.64 ns` (`1.205 Gelem/s`) | **`1.34×`** vs `f64x4x2` (`0.88×` `f32x8`) |
| **CPU ALU — 8× 3D Rotors** | `x86-64 AVX2` (`Criterion`) | `45.43 ns/blk` (`176.1 Melem/s`, `328.7k Ir`) | `glam::DQuat`: `64.00 ns` (`125.0 Melem/s`) · `glam::Quat`: `25.13 ns` · `nalgebra::Mat4`: `151.89 ns` | **`1.41×`** vs `DQuat` · **`3.34×`** vs `Mat4` |
| **CPU DRAM Roofline (`96 MB`)** | Memory-bandwidth bound (`Criterion`) | `6.36 ms` (`14.74 GiB/s`) | `wide::f64x4x2`: `9.73 ms` (`9.64 GiB/s`) · `wide::f32x8`: `6.74 ms` (`13.91 GiB/s`) | **`1.53×`** vs `f64x4x2` · **`1.06×`** vs `f32x8` |
| **GPU VRAM Bandwidth** | Discrete Vulkan GPU (`1:64` FP64:FP32 ratio, `4M` rotors) | `1.961 ms` (`16 B/rot`, `157–177 GB/s` peak BW) | `FP64`: `3.907 ms` (`32 B/rot`) · `FP32`: `1.964 ms` (`16 B/rot`) | **`1.99×`** vs `FP64` · **`1.00×`** vs `FP32` |
| **GPU ALU Compute (512 iters)** | Discrete Vulkan GPU (`1:64` FP64:FP32 ratio, `2.15G` ops) | `117.79 ms` (`18.23 G-(rot+sand)/s`, err `1.16e-4`) | `FP64`: `806.92 ms` (`2.66 G/s`) · `FP32`: `19.79 ms` (`108.5 G/s`, err `2.26e-3`) | **`6.85×`** vs `FP64` (`~20×` lower err vs `FP32`) |
| **Dense Local Block Add (`VrcBlock64`)** | `x86-64 AVX2` (`64 B`, 14× `i32` shared scale) | `8.58 ns/blk` (`1.631 Gelem/s`, `4.57 B/elem`) | `f64x14`: `18.29 ns` (`112 B`) · `f32x14`: `13.82 ns` (`56 B`) | **`2.13×`** vs `f64x14` · **`1.61×`** vs `f32x14` |
| **Exact Global Reduction (`VrcQuire64`)** | `64 B` 448-bit super-accumulator (`1,024` elems, `1e18`) | `4.101 µs` (`249.7 Melem/s`, bit-exact associative) | `f64` Kahan: `3.851 µs` (fails at `1e18`/`1e20`) · `f64` naive: `0.921 µs` (fails) | **`~1.0×` Kahan speed**, exact at `1e20` |
| **Extended Operator Catalog (`22+` ops)** | `vrc_line64_ops.rs` (`abs`, `div`, `sqrt`, `log2`, `exp2`, `sin_cos`, `tanh`) | `abs` SWAR: `4.71 ns` (`1.70 Gelem/s`); err `2.3e-10`–`1.2e-8` | `f64x8` `abs`: `6.85 ns`; `f32` err `2.0e-8`–`2.5e-7` | **`1.45×`** on `abs`; **`5×–128×`** lower err vs `f32` |
| **Honest Limit — Arbitrary Add** | `x86-64` disparate exponents (`1e6 + 1e-3`) | `86.71 ns/blk` (`92.3 Melem/s`, `add_arbitrary_scale_slow`) | Hardware `vaddps` / `vaddpd` (`~6–10 ns/blk`) | `~0.1×` (use `VrcQuire64` or `f64` at boundary) |

### When to Use the 64-Byte DOP Family vs. IEEE 754

- **Use `VrcLine64` / `VrcUnitBlade64` / `VrcRotor3DBatch8`** for memory-bandwidth-bound geometric simulations, long $SO(3)$ rotor/versor chains where `f32` drifts and `f64` doubles memory pressure, discrete GPU compute kernels where `FP64` throughput is hardware-throttled (`1:32` / `1:64`), extreme multiplicative chains ($2^{\pm 32767}$ without `log`/`exp`), and bit-exact deterministic lockstep or branchless cryptographic/lattice pipelines.
- **Use `VrcBlock64`** for dense local additions sharing a block exponent (`2.13×` faster than `f64x14`), and **`VrcQuire64`** for globally associative, cancellation-proof reductions (`sum`, `dot`, Kahan/Rump) where even `f64` loses digits.
- **Use IEEE 754 (`f32` / `f64`)** for isolated per-lane arbitrary-exponent additions (`add_arbitrary_scale_slow`, `86.71 ns/blk`) or hardware-dedicated scalar transcendentals (`vsqrtpd`, `libm`) when bit-exact cross-platform integer determinism and extended $2^{\pm 32767}$ range are not required.

---

## Linear-Scaling Quantum Chemistry & Rotor Basis (`rotor_basis`, `CgaSphere64`, `sp2`)

In addition to fixed-point DOP kernels and LLM quantization, `versorc-math` provides double-precision geometric and linear-scaling primitives validated against Fortran MOPAC 23.2.5 and `faer`:

| Module / Primitive | Key APIs | Purpose & Verified Highlights |
| :--- | :--- | :--- |
| **`versorc_math::rotor_basis`** | `Cl3Rotor`, `mopac_p_from_vec_with_r`, `mopac_pd_from_vec_with_r`, `align_z_to_vec_batch_soa` | Zero-trigonometry $\mathrm{Cl}(3,0)$ rotors for $L=1$ ($p$) and $L=2$ ($d$) two-center integrals and analytical Lie-algebra gradients; cancellation-free antiparallel pole handling (`uz < -0.5`) with strict $SO(2)$ gauge consistency. See [explanations/09_mopac_rs_versor_crossover.md](https://github.com/versorc/versorc-math/blob/main/explanations/09_mopac_rs_versor_crossover.md). |
| **`versorc_math::cga` (`f64`)** | `CgaPoint64`, `CgaSphere64`, `CgaCircle64` | Double-precision $\mathcal{Cl}(4,1)$ zero-`sqrt` sphere containment, radical-plane 2-sphere circle intersections, and algebraic 3-sphere point-pair meets for molecular solvation cavities (COSMO). |
| **`versorc_math::sp2`** | `BcsrBlockMatrix`, `BcsrSp2Workspace`, `sp2_purify_bcsr`, `solve_sp2_bcsr`, `Sp2Config` | Zero-runtime-dependency $O(N)$ Block-Compressed Sparse Row (64 B aligned `AlignedVec64`) Niklasson SP2 spectral purification with Gustavson SpGEMM, dynamic Frobenius block pruning ($\tau = 10^{-9}$ default), persistent `Barrier` pool, and safe AVX2+FMA `*_auto` dispatch (`11.10x` over multithreaded `faer` at `4,506` orbitals). See [explanations/10_hyperbolic_sp2_mvp.md](https://github.com/versorc/versorc-math/blob/main/explanations/10_hyperbolic_sp2_mvp.md). |
| **`versorc_math::audit`** (`--features audit`) | `run_rotor_basis_audit`, `oracle_align_z_to_unit_vec` | 6-regime numerical & cross-ISA audit suite backed by a 256-bit `dashu-float` reference oracle (`cargo test --release --features audit --test test_rotor_audit`). |
| **`versorc_math::serde_interop`** (`--features serde`) | `de_f32_nan_or_null`, `ser_f32_nan_as_null`, `de_vec_f32_nan_or_null`, `ser_vec_f32_nan_as_null` | JSON `null <-> f32::NAN` interop helpers alongside `Serialize`/`Deserialize` derives on `VrcLine64`, `VrcBlock64`, `VrcQuire64`, `PoincarePoint`, and `CayleyKleinSpace`. |

---

## Statistical Manifolds, 2D Curvature Grids & Latent Geometry (`v0.2.5`)

Built purely on existing `versorc-math` primitives (`VrcQuire64`, `PoincarePoint64`, `DyadicWalshVersor`, and the 64-byte quantization codecs) with zero new runtime dependencies:

| Module | Key Entry Points | Scope & Explicit Guards |
| :--- | :--- | :--- |
| **`versorc_math::stat_manifold`** | `exact_moments_auto_scaled`, `GaussianManifoldPoint64`, `FisherTrajectory64`, `changepoint_disjoint`, `CauchyManifoldPoint64`, `ExponentialManifold1D`, `DiagGaussianManifold64`, `product_manifold_distance` | Exact power-of-two prescaled `VrcQuire64` moments (`AUTO_SCALE_BASE_EXP = -224`), Fisher-Rao `H^2` metrics (`sqrt(2) * d_{B^2}` Gaussian, `1/sqrt(2) * d_{B^2}` Cauchy), `from_moments_checked` / `from_params_checked`, `on_quire_issue="raise" \| "report"` |
| **`versorc_math::manifold_grid`** | `ManifoldGrid2D`, `discrete_gradient_and_hessian`, `gaussian_and_mean_curvature`, `pullback_metric_2d`, `condition_numbers`, `regularized_inverse`, `persistence_0d_sublevel/superlevel`, `betti0_curve_1d`, `gradient_flow_paths_with_status`, `basin_segmentation` | NaN-masked finite differences (`is_interior_stencil`), Monge-patch `K` / `H`, pullback `g_ij`, spectral `cond(g)` & ridge inverse, Elder-rule 0D persistence (4/8-conn), 1D Betti-0 curves, explicit `FlowTermination` reasons |
| **`versorc_math::latent_geometry`** | `effective_rank_from_activations`, `fast_spectral_ranks`, `linear_cka_unbiased`, `bures_wasserstein_distance_sq`, `rate_distortion_profile`, `intrinsic_dim_twonn`, `analyze_layer_attractors`, `gromov_delta_hyperbolicity` | Scale-invariant covariance effective rank (exact Jacobi `min(N, D) <= 256`, Randomized SVD above), unbiased `HSIC_1` CKA, PSD-checked Bures-Wasserstein, GA codec rate-distortion probes, TwoNN with duplicate filtering, 6 layer attractor invariants |
| **`versorc_math.workflows`** *(Python)* | `series_regime_analysis`, `field_topology_analysis`, `representation_geometry`, `distribution_preconditioning`, `examples/run_manifold_study.py` | Domain-agnostic public workflows with equal-coverage masks, PCA whitening gates, Elder-rule 0D persistence, checkerboard subgrid splitting, row-permuted CKA null controls, lazy NumPy import, and optional `backend="auto"\|"vulkan"\|"cuda"\|"cpu"` GPU acceleration |

Checked super-accumulator reductions return `(f64, u8)` without discarding status flags:

```rust
use versorc_math::kernels::VrcQuire64;
use versorc_math::manifold_grid::ManifoldGrid2D;
use versorc_math::stat_manifold::exact_moments_auto_scaled;

let (sum, meta) = VrcQuire64::sum_f64_exact_checked(&[1.0e20, 1.0, -1.0e20]);
assert_eq!((sum, meta), (1.0, 0));

let (mu, sigma) = exact_moments_auto_scaled(&[4.58e-24, 9.16e-24, 1.374e-23], 0).unwrap();
assert!(mu > 0.0 && sigma > 0.0);

let vals: Vec<f64> = (0..25).map(|i| ((i / 5) as f64 - 2.0).powi(2) + ((i % 5) as f64 - 2.0).powi(2)).collect();
let grid = ManifoldGrid2D::new(5, 5, 1.0, 1.0, vals).unwrap();
assert_eq!(grid.basin_segmentation().sinks, vec![(2, 2)]);
```

```bash
versorc-math schemas field_topology_analysis
versorc-math precondition --distribution dirac --dim 768 --out report.json
python examples/run_manifold_study.py examples/study_configs/preconditioning_dirac.json --out report.json
```

Quick PyPI CLI entry points (all built into `versorc-math` with zero mandatory dependencies; optional `numpy` is loaded lazily for NPZ/synthetic array workflows): `versorc-math series` (CSV/JSON/NPZ regime shifts), `versorc-math fields` (2D curvature, pullback conditioning, 0D persistence, GPU batch), `versorc-math representations` (effective rank, unbiased CKA, BW, TwoNN, attractors, GPU pairwise L2), `versorc-math precondition`, `versorc-math catalog`, and `versorc-math audit`.

*Domain notes:* `DyadicWalshVersor` uses block-diagonal transforms (`block_size = 256`, `128`, or `64`) for non-power-of-two dimensions divisible by `64` (such as `768` or `3072`); chain passes with coordinate permutations for global cross-block mixing. Whiten collinear descriptor channels and inspect `cond(g)` before inverting `pullback_metric_2d`. Full copy-paste Rust and Python recipes live in [README_CRATES.md](https://github.com/versorc/versorc-math/blob/main/README_CRATES.md) and [README_PYPI.md](https://github.com/versorc/versorc-math/blob/main/README_PYPI.md).

---

## Integrating `versorc-math` as a Low-Level Mathematical Backend

`versorc-math` compiles with **zero required runtime dependencies** (`vulkan`, `cuda`, `gpu-universal`, `python`, `bytemuck`, `serde`, and `audit` are opt-in feature flags; benchmark rivals live strictly in `[dev-dependencies]`). All SIMD kernels provide safe runtime-dispatched `*_auto` wrappers (`matvec_clifford_3bit_auto`, `dot_clifford_3bit_cache_line_auto`, `process_row_gustavson_auto`, `cpu_supports_avx2_fma`) with portable scalar fallback on non-AVX2 hosts. Its `#[repr(C, align(64))]` data structures are designed to serve as a drop-in mathematical backend across ecosystems:

| Target Ecosystem | Integration Path | Key Primitive / ABI |
| :--- | :--- | :--- |
| **Rust Crates & Engines** | `versorc-math = "0.2.6"` in `Cargo.toml` | `use versorc_math::prelude::*;` (`VrcLine64`, `VrcRotor3DBatch8`, `Cl3`, `Cl3Rotor`, `PgaMotor`, `CgaSphere64`, `PoincarePoint`, `PoincarePoint64`, `BcsrBlockMatrix`, `stat_manifold`, `manifold_grid`, `latent_geometry`, `spectral_field`) |
| **C / C++ / Simulators** | Shared/static library (`cdylib` / `staticlib`) + `cbindgen` | `VrcLine64`, `VrcRotor3DBatch8`, `VrcVec3Batch8` are `#[repr(C)]` (`align(64)`) for zero-copy FFI |
| **Python / NumPy / PyTorch** | Native wheel via `pip install versorc-math` (PyO3 + Maturin) | Zero-copy PEP 3118 `VersorBufferF32` compatible with `numpy.asarray(...)` |
| **Universal GPU Pipelines** | `features = ["gpu-universal"]` (or `"cuda"` / `"vulkan"`) | Single-source `.slang` AOT (`SPIR-V` + `PTX` + NVRTC fallback) with `UniversalComputeContext` & `SmartCudaBuffer` |

Minimal hybrid Rust backend example (entering from `f32`, running Q2.30 AVX2 in the hot loop, exiting to `f32`):

```rust
use versorc_math::prelude::*;

let quats = [[0.70710677_f32, 0.0, 0.0, 0.70710677]; 8]; // [w, x, y, z]
let vecs = [[1.0_f32, 0.0, 0.0]; 8];

let rotor = VrcRotor3DBatch8::from_quats_f32(&quats);
let v_in = VrcVec3Batch8::from_vecs_f32(&vecs);
let v_out = rotor.sandwich_vec3_auto(&v_in).to_vecs_f32();
assert!(v_out[0][1] > 0.99);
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
| **`E8Dp4aPair128`** | `quantization::e8_dp4a` | `36 B / 128w` (`2.25 bpw`) | Symmetric 2-bit `{-3,-1,+1,+3}` zero-LUT SWAR DP4A layout + 4-row AVX2+FMA+F16C (`4.35×` CPU vs scalar); shares `PreparedClifford4Input` (`-47.1%` vs Clifford4) |
| **`KvQ8Block64`** | `quantization::turboquant` | `68 B / 64e` (`8.50 bpw`) | Zero-padding symmetric `Q8_0` KV-cache block (`cos > 0.9999`, `-46.9%` vs FP16) |
| **`TurboQuantBlock64`** | `quantization::turboquant` | `36 B / 64e` (`4.50 bpw`) | 64-pt FWHT + 3-bit Lloyd–Max + 1-bit QJL residual (`-71.9%` vs FP16; operates directly in rotated attention space via $\mathbf{H}^T\mathbf{H}=\mathbf{I}$) |
| **`PlanarSpinorBank::from_rope_yarn`** | `versor::planar_bank` | Even `rotary_dim` | YaRN NTK-by-parts frequency scaling (`apply_in_place_partial_neox`) for extended-context transformers |
| **`VrcQuire64::dot_f32_exact` / `sum_f64_exact`** | `kernels::vrc_subkernels` | `64 B` (448-bit) | Bit-exact, cancellation-proof super-accumulator reductions for numerical auditing & reference checks |

### Silicon Benchmark (1408 × 2048 Expert Projection Layer)

Single-threaded `--release` evaluation on `x86_64` AVX2 (8-core / 16-thread CPU, AVX2 + FMA; 50-iteration mean latency per 2,883,584-weight MoE projection, via `cargo test --release --test test_risk_audit_silicon -- --nocapture`):

| Representation | Precision | Footprint | Latency | Throughput | Speedup vs FP32 | Cosine vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense FP32** | 32-bit | 11.00 MiB | 1807.6 µs | 3.19 GFLOPS | 1.00× (baseline) | 1.00000 |
| **VrcAsym64** | 4.50 bpw | 1.55 MiB | 1308.2 µs | 4.41 GFLOPS | 1.38× | 0.99929 |
| **Clifford 3-Bit (Scalar)** | 4.00 bpw | 1.38 MiB | 1844.2 µs | 3.13 GFLOPS | 0.98× | 0.99620 |
| **Clifford 3-Bit (AVX2 `vpermps`)** | 4.00 bpw | 1.38 MiB | 279.9 µs | 20.61 GFLOPS | 6.46× (`6.59×` vs Scalar) | 0.99620 |

Run benchmarks locally in release mode:
```bash
cargo test --release --test test_risk_audit_silicon -- --nocapture
cargo test --release --test test_quantization_static_benchmark -- --nocapture
```

---

## Universal GPU Compute Shaders (`Slang AOT`: CUDA + Vulkan + CPU Fallback)

`versorc-math` maintains all 15 compute kernels as single-source Slang modules under `shaders/slang/`, compiled ahead-of-time via `shaders/slang/compile_all.sh` and embedded directly in Rust with `include_bytes!` / `include_str!` (zero `libslang.so` runtime dependency; legacy `.comp`/`.glsl` sources are archived in `shaders/legacy_glsl/`):

- **SPIR-V 1.3 (`shaders/*.spv`, validated against Vulkan 1.1):** Vulkan 1.1+ capable discrete and integrated GPUs on Linux and Windows, and macOS via MoltenVK (`VK_KHR_portability_enumeration` / `VK_KHR_portability_subset` enabled dynamically when advertised).
- **CUDA PTX (`shaders/ptx/*.ptx`) + NVRTC fallback (`shaders/ptx/*.kernel.cu` + `slang_cuda_prelude.cuh`):** CUDA-capable GPUs (SM 7.5+) via `cudarc` `dynamic-loading`, with `SmartCudaBuffer` adaptive memory management and automatic NVRTC compilation when a host CUDA driver is older than the embedded PTX version.
- **CPU SIMD Fallback (`ComputeBackendKind::CpuFallback`):** Automatic fallback when no GPU backend is available.

Embedded kernels:
- `pga_transform`: Rigid tensor point transformation $p' = M p M^\sim$ on arbitrary batches.
- `cga_transform`: Conformal transformations (spherical inversions, dilations, translations).
- `ga_cl3_batch`, `cl2_batch`, `poincare_mobius_batch`: Batched $\mathcal{Cl}(3,0)$ (`0..=12`), planar $\mathcal{Cl}(2,0)$ (`0..=4`), and Poincaré ball Möbius / geodesic ops (`0..=5`).
- `quat_batch`, `sta_batch`, `quant_lattice_batch`: Batched Quaternion/DualQuaternion transforms, Spacetime Algebra $\mathcal{Cl}(1,3)$ Minkowski intervals & Dirac bilinear covariants, Conway–Sloane $E_8$/$D_8$ lattice projections, and 8-pt FWHT.
- `rope`, `silu_mul`, `rmsnorm`, `vec_add`: Transformer primitive kernels.
- `manifold_grid_batch`, `stat_latent_batch`, `spectral_align_batch`: NaN-masked 2D curvature / pullback / spectral conditioning (`0..=2`), Gaussian & Cauchy Fisher-Rao pairs (`0..=1`), pairwise Euclidean L2 matrices (`2`), and deployable Walsh/DCT spectral fields (`linear`/`polar` modes only on GPU) + Procrustes apply + isometry partials (`0..=3`).

### Execution Backend Boundary: GPU (`Slang AOT` Vulkan + CUDA) vs. CPU-Only

Not every Rust/Python primitive has a Slang/CUDA shader. The table below states the exact current backend split:

| Execution Scope | Modules / Functions |
| :--- | :--- |
| **GPU (`Vulkan SPIR-V` + `CUDA PTX/NVRTC`) + CPU Fallback (`15` Slang AOT kernels)** | `vec_add`, `silu_mul`, `rope`, `rmsnorm`, `pga_transform`, `cga_transform`, `ga_cl3_batch` (`0..=12`), `cl2_batch` (`0..=4`), `poincare_mobius_batch` (`0..=5`), `quat_batch` (`0..=2`), `sta_batch`, `quant_lattice_batch` (`project_to_e8`, `project_to_d8`, `fwht8`), `manifold_grid_batch` (`curvature_kh`, `pullback_2d`, `pullback_spectral`), `stat_latent_batch` (`fisher_rao_gaussian_pair`, `fisher_rao_cauchy_pair`, `pairwise_l2`), `spectral_align_batch` (`walsh_deploy`, `dct2_deploy`, `procrustes_apply`, `isometry_partials`; `linear`/`polar` only) |
| **CPU-Only (`f64`/`f32` / SIMD AVX2)** | Alignment solvers (`orthogonal_procrustes`, `orthogonal_procrustes_from_cross_cov`, `.to_householder_chain()`, `affine_ridge_align`), `poincare_geodesic` interpolation in `spectral_field`, exact `VrcQuire64` reductions (`pairwise_isometry_error_exact`, `dot_f32_exact_checked`, `sum_f64_exact_checked`, `exact_moments_auto_scaled`), `sp2` BCSR purification, 0D TDA (`persistence_0d_*`, `betti0_curve_1d`), spectral/intrinsic diagnostics (`effective_rank_*`, `fast_spectral_ranks`, `linear_cka_unbiased`, `bures_wasserstein_distance_sq`, `intrinsic_dim_twonn`, `gromov_delta_hyperbolicity`, `analyze_layer_attractors`, `rate_distortion_profile`), `karcher_mean_with_report`, `DyadicWalshVersor`, `eisenstein` (`A3`), `turboquant`, `clifford_3bit*`, `clifford_4bit_dp4a`, and `e8_dp4a` (4-row AVX2+FMA+F16C on CPU) |

### Measured CPU vs. GPU vs. Industrial Reference (`numpy.float64`, v0.2.2)

Per-call median latency (5 warmup, 15 timed iterations, including host-to-device and device-to-host copies on Python `UniversalComputeContext.dispatch_*`) measured on an 8-core / 16-thread `x86_64` CPU (`AVX2`/`FMA`), a discrete GPU supporting Vulkan 1.4 (`6.0 GiB` VRAM, PCIe ReBAR), and the same discrete GPU via CUDA (`SM 8.9`, `5.7 GiB` allocatable VRAM, pinned async DMA), compared against `numpy.float64`:

| Kernel (Batch Size) | CPU (`ms`) | Vulkan (`ms`) | CUDA (`ms`) | `numpy.float64` (`ms`) | VK/CPU | CU/CPU | Max Rel Err vs `f64` (VK) | Max Rel Err vs `f64` (CU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vec_add` (`N=65,536`) | 0.022 | 0.182 | 0.153 | 0.015 | 0.12× | 0.15× | `0.00e+00` | `0.00e+00` |
| `silu_mul` (`N=65,536`) | 4.193 | 0.170 | 0.143 | 0.291 | 24.68× | 29.30× | `1.97e-07` | `1.62e-07` |
| `rmsnorm` (`D=4,096`) | 0.004 | 0.046 | 0.039 | 0.013 | 0.10× | 0.11× | `1.24e-07` | `1.73e-07` |
| `rope` NeoX (`64×64`) | 0.004 | 0.039 | 0.024 | 0.020 | 0.11× | 0.19× | `1.93e-05` | `1.27e-06` |
| `cl3_batch` gp (`N=65,536`) | 16.475 | 4.568 | 4.022 | 9.644 | 3.61× | 4.10× | `5.65e-07` | `5.29e-07` |
| `cl2_batch` inv (`N=65,536`) | 1.340 | 0.970 | 0.646 | 0.673 | 1.38× | 2.07× | `8.87e-08` | `9.26e-08` |
| `pga_transform` (`N=65,536`) | 0.308 | 0.492 | 0.537 | 1.285 | 0.63× | 0.57× | `6.92e-07` | `6.92e-07` |
| `cga_transform` inv (`N=65,536`) | 0.297 | 0.597 | 0.539 | 2.607 | 0.50× | 0.55× | `3.09e-07` | `2.86e-07` |
| `quat_batch` dq (`N=65,536`) | 1.120 | 1.010 | 0.771 | 3.298 | 1.11× | 1.45× | `1.70e-06` | `1.86e-06` |
| `poincare_dist` (`N=65,536`) | 2.724 | 0.480 | 0.506 | 3.850 | 5.67× | 5.38× | `3.41e-06` | `3.42e-06` |
| `sta_batch` cov (`N=65,536`) | 0.546 | 1.349 | 0.957 | 3.921 | 0.41× | 0.57× | `1.65e-06` | `1.21e-06` |
| `quant_fwht8` (`N=65,536`) | 1.198 | 1.484 | 1.213 | 3.199 | 0.81× | 0.99× | `1.13e-06` | `1.13e-06` |

*Notes on measured trade-offs:* Compute-bound kernels (`silu_mul` where the CPU fallback uses scalar `exp`, `poincare_dist`, `cl3_batch`, `cl2_batch`, `quat_batch`) show net per-call GPU speedups (`1.11×`–`29.30×` vs CPU) at `N=65,536`. Small or transfer-bound dispatches are faster on CPU for single unchained Python calls because per-call PCIe/host-copy overhead dominates.

At `N=524,288` after replacing per-call input copies with zero-copy PEP 3118 borrowing (`with_f32_slice_*` / `cast_fixed_chunks`) and exposing persistent VRAM buffers (`DeviceBufferF32`, 5 warmup, 15 median iterations, same hardware specifications):

| Operation (`N=524,288`) | CPU (`ms`) | Vulkan 1-shot (`ms`) | CUDA 1-shot (`ms`) | CUDA VRAM `DeviceBufferF32` (`ms`) | `numpy.float32` (`ms`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vec_add` | 0.071 | — | 0.769 | **0.018** | 0.053 |
| `silu_mul` | — | — | — | **0.018** | — |
| `cl3_batch` gp | 113.011 | 10.386 | 7.966 | **0.282** | 92.877 |
| `cga_transform` inv | **3.447** | 6.531 | 4.550 | — | 15.812 |
| `poincare_dist` | 21.431 | 4.721 | **3.189** | — | 26.436 |
| `sta_batch` cov | **4.225** | 7.953 | 6.054 | — | 47.433 |
| `silu_mul -> vec_add -> rmsnorm` (3 ops, 0 copies) | — | — | — | 1.310 | — |

*(In this earlier `N=524,288` run, pre-upgrade single-workgroup 128-thread `rmsnorm` accounted for ~1.27 ms of the 3-op chain; `v0.2.2` upgrades `rmsnorm` to 256 threads in the table below. `DeviceBufferF32` uses `SmartCudaBuffer` VRAM on CUDA with `vram_delta_bytes = 0` across 256 iterations in `test_gpu_audit`, persistent `DEVICE_LOCAL`/UMA buffers on Vulkan, and host memory on CPU with `is_on_gpu() == False`. All GPU kernels stay within `1.93e-05` max relative error — `<= 3.42e-06` for 11 of 12 kernels — against `numpy.float64`.)*

### Persistent VRAM Dispatch Comparison (`DeviceBufferF32`, `N=65,536`, v0.2.2)

Median latency across 15 timed iterations (5 warmup) comparing CPU, one-shot PCIe/copy dispatch (`VK 1-shot`, `CU 1-shot`), and resident `DeviceBufferF32` dispatch (`VK VRAM`, `CU VRAM`, `synchronize=True`) on the same discrete GPU and host CPU specifications (`D=4,096` for `rmsnorm`, `64x64` for `rope`):

| Kernel | CPU (`ms`) | VK 1-shot (`ms`) | VK VRAM (`ms`) | CU 1-shot (`ms`) | CU VRAM (`ms`) | VK VRAM/1-shot | CU VRAM/1-shot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vec_add` (`65k`) | 0.013 | 0.140 | **0.030** | 0.127 | **0.007** | 4.68× | 18.60× |
| `silu_mul` (`65k`) | 6.161 | 0.136 | **0.030** | 0.136 | **0.007** | 4.50× | 19.03× |
| `rmsnorm` (`4k`) | 0.005 | 0.049 | **0.034** | 0.034 | **0.015** | 1.42× | 2.29× |
| `rope` NeoX (`64×64`) | 0.004 | 0.041 | **0.029** | 0.018 | **0.006** | 1.40× | 2.77× |
| `cl3_batch` gp (`65k`) | 20.380 | 1.555 | **0.042** | 1.163 | **0.021** | 36.80× | 55.45× |
| `cl2_batch` inv (`65k`) | 1.849 | 0.575 | **0.033** | 0.591 | **0.008** | 17.59× | 72.27× |
| `pga_transform` (`65k`) | 0.365 | 0.572 | **0.038** | 0.560 | **0.007** | 15.13× | 76.05× |
| `cga_transform` inv (`65k`) | 0.450 | 0.767 | **0.031** | 0.555 | **0.007** | 24.69× | 76.21× |
| `quat_batch` dq (`65k`) | 1.290 | 0.648 | **0.033** | 0.624 | **0.010** | 19.43× | 62.52× |
| `poincare_batch` add (`65k`) | 3.513 | 0.448 | **0.031** | 0.473 | **0.008** | 14.46× | 60.95× |
| `sta_batch` cov (`65k`) | 0.379 | 0.770 | **0.041** | 0.716 | **0.020** | 18.84× | 36.73× |
| `quant_fwht8` (`65k`) | 1.444 | 0.779 | **0.040** | 0.687 | **0.019** | 19.44× | 35.91× |

Chained 3-op workload (`silu_mul -> vec_add -> rmsnorm` with `synchronize=False` batching and 256-thread `rmsnorm`, zero intermediate host copies): at `N=65,536`, `VK VRAM = 0.148 ms`, `CU VRAM = 0.112 ms`; at `N=524,288`, `VK VRAM = 0.666 ms` (`rmsnorm` alone `0.640 ms`), `CU VRAM = 0.822 ms` (`rmsnorm` alone `0.786 ms`). Relative error vs CPU (`|a - b| / max(|b|, 1.0)`) is `<= 2.86e-06` (VK) and `<= 1.91e-06` (CU) for all tested kernels except random `cl2_batch` inversions near null elements (`7.31e-04` VK / `1.44e-03` CU, dominated by condition-number amplification around `~2.7e4`). Note that `__cuda_array_interface__` is exposed exclusively on CUDA-resident buffers and raises `AttributeError` on Vulkan and host buffers.

### Measured `v0.2.5` Manifold & Topology GPU Kernels (CPU vs. Vulkan vs. CUDA)

Median latency (5 warmup / 15 timed iterations for grids & Fisher-Rao; 2 warmup / 9 timed for pairwise L2) on the same discrete GPU class (`SM 8.9`, Vulkan + CUDA) vs. pure-Rust CPU (`f64` reference and `f32` fallback), including max relative error (`|a - b| / max(|b|, 1.0)`) and exact `NaN`/`Inf` mask parity:

| Kernel / Op (Shape) | CPU `f64` (`ms`) | CPU `f32` (`ms`) | VK 1-shot (`ms`) | VK VRAM (`ms`) | CU 1-shot (`ms`) | CU VRAM (`ms`) | Max Rel Err vs `f64` (VK / CU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `curvature_kh` (`256x256`) | 4.353 | 1.223 | 0.418 | **0.042** | 0.416 | **0.012** | `3.71e-08` / `3.71e-08` |
| `curvature_kh` (`512x512`) | 18.015 | 5.122 | 1.828 | **0.071** | 1.618 | **0.028** | `8.50e-08` / `8.48e-08` |
| `pullback_2d` (`256x256x16`) | 6.931 | 4.703 | 1.237 | **0.216** | 0.991 | **0.268** | `3.71e-07` / `3.71e-07` |
| `pullback_spectral` (`256x256x16`) | 6.931 | 5.606 | 1.771 | **0.242** | 1.569 | **0.277** | `1.25e-06` / `1.15e-06` |
| `fisher_rao_gaussian` (`N=65,536`) | — | 1.084 | 0.243 | **0.044** | 0.194 | **0.010** | `5.72e-07` / `3.63e-07` |
| `fisher_rao_cauchy` (`N=65,536`) | — | 1.070 | 0.230 | **0.031** | 0.188 | **0.008** | `2.40e-07` / `2.31e-07` |
| `pairwise_l2` (`256x128`) | 4.13 | 6.76 | 0.54 | **0.424** | 0.35 | **0.239** | `3.76e-07` / `3.66e-07` |
| `pairwise_l2` (`512x128`) | 16.75 | 27.27 | 1.95 | **1.502** | 1.22 | **0.910** | `4.44e-07` / `4.22e-07` |
| `pairwise_l2` (`1024x128`) | 66.07 | — | 5.65 | **4.068** | 4.50 | **2.667** | `4.60e-07` / `4.22e-07` |
| `pairwise_l2` (`1024x512`) | 258.47 | — | 13.23 | **11.980** | 12.84 | **11.987** | `7.73e-07` / `7.73e-07` |

Verify universal GPU parity (`CPU == Vulkan .spv == CUDA .ptx` + NVRTC fallback) and hardened audits:
```bash
cargo test --features gpu-universal --test test_universal_gpu -- --nocapture
cargo test --release --features audit,gpu-universal --test test_gpu_audit -- --nocapture
cargo test --features vulkan --test test_vulkan_ga_complete_operators -- --nocapture
python -m versorc_math.audit --backends all --reference cpu
```

---

## Verification Scope & Domain Boundaries

To maintain strict scientific transparency, `versorc-math` distinguishes explicitly between mathematical regimes that are empirically verified today and boundary regimes that remain outside current standalone test coverage:

### Empirically Verified Domains (`v0.2.2`–`v0.2.5`)
- **Statistical Manifolds, 2D Grids & Latent Geometry (`v0.2.5`):** Pure-Rust, zero-dependency `stat_manifold` (`GaussianManifoldPoint64`, `FisherTrajectory64`, `changepoint_disjoint`, `CauchyManifoldPoint64`, `ExponentialManifold1D`, `DiagGaussianManifold64`, `exact_moments_auto_scaled`, `from_moments_checked`/`from_params_checked`), `manifold_grid` (`ManifoldGrid2D`, `is_interior_stencil`, `FlowTermination`, `pullback_metric_2d`), and `latent_geometry` (`effective_rank_*`, `fast_spectral_ranks`, `linear_cka` / `linear_cka_unbiased`, `bures_wasserstein_distance_sq` with relative PSD guards, `rate_distortion_profile`, `analyze_layer_attractors`, `intrinsic_dim_twonn`), all exposed through strict zero-copy PyO3 bindings (`VersorBufferF64`, `QuirePrecisionError`, `.pyi` stubs). Checked `VrcQuire64::{dot_f32_exact_checked, sum_f64_exact_checked}` return `(value, meta_flags)` without discarding status flags.
- **Clifford Algebra Axioms & Signatures:** $\mathrm{Cl}(p,q,r)$ grade/sign identities, PGA rigid motors (including ideal points $w=0$), CGA $\mathrm{Cl}(4,1)$ sphere meets, STA Lounesto spinor classes, and Cayley–Klein dual reflections (`test_clifford_axioms`, `test_pga3d`, `test_cga3d`, `test_sta`, `test_cayley_klein_ga`).
- **Full $S^2$ & Antiparallel South-Pole Singularity (`Cl3Rotor`):** Audited across Fibonacci $S^2$, logarithmic polar sweeps ($\theta = \pi - 10^{-k}$, $k=1..16$), `ChaCha8` random samples, exact meridian tangent-frame continuity (`p[0]`/`p[1]`/`p[2]`: `versor_err = 5.551e-16` vs `classic_jump = 2.000e0`), and $L=1/L=2$ orthogonality against a 256-bit `dashu-float` oracle (`test_rotor_audit`: median `1 ULP`, max `6 ULPs`, `6/6` checks `true`).
- **Poincaré Ball Boundary (`f32` `||x|| = 1 - 10^-k`, $k=1..7$, and `f64` `PoincarePoint64`, $k=1..12$):** Audited against a 256-bit `dashu-float` oracle (`test_poincare_boundary_audit`) with cancellation-free `2 * asinh(...)` distance and matching CPU/Vulkan/CUDA boundary clamps (`1 - 1e-5` in `f32`, `rel <= 4.96e-6` up to `k = 5`). In `f64`, `PoincarePoint64` (factored `(1 - ||u||)(1 + ||u||)`) achieves `rel = 0.00e0` and `mobius_L2 <= 2.22e-16` across `k = 1..12`.
- **Fixed Geometric Conventions (`v0.2.2`):** `CayleyKleinSpace::geodesic_distance` is continuous across `|tau| = 1e-7` (matching `conformal_factor(0) == 2.0` with cancellation-free `2*asinh`/`2*asin`), and `CgaCircle::from_sphere_plane_intersection` obeys `n.x - d = 0` consistently with `CgaPlane::plane` and Lorentzian `inner_product`.
- **Fixed-Point Dynamic Range, Norm Drift & Cancellation (`VrcLine64` / `VrcQuire64`):** Audited across $2^{\pm 300}$, $10^6$ unrenormalized 3D rotations, Kahan/Rump cancellation (`[1e20, 1.0, 1e-6, -1e20]`), exact AVX2 vs. scalar parity, and 256-case `proptest` permutation invariance (`precision_audit`, `vrc_numpy_catalog_audit`, `test_avx2_kernels_differential`, `test_mathematical_domain_audit`).
- **Lattice Geometry, Adversarial LLM Distributions & Post-Softmax Attention (`E8`, `A3`, `Clifford4`, `TurboQuant64`, `KvQ8`):** 240 $E_8$ roots, exact $O(1)$ $A_3 \cong D_3$ CVP, exhaustive 65,536-value `f32_to_f16` roundtrip, Laplace / `100x` massive-outlier / skewed / 95%-sparse distributions (`cos >= 0.994` for C4/TQ64, `>= 0.940` for E8), post-`softmax` KV-cache KL (`1.56e-3` TQ64, `6.39e-6` KvQ8, exact top-1), and 32-layer chained residual drift (`0.9957` C4, `0.9328` E8).
- **Ultra-Long-Context YaRN (`1K -> 1M` Tokens) & Property-Based Edge Fuzzing:** `PlanarSpinorBank::from_rope_yarn` verified against an exact `f64` reference (`rel_L2 = 2.96e-6` at `1K`, `9.47e-5` at `32K`, `3.79e-4` at `128K`, `2.94e-3` at `1M`; `norm_err < 4e-8`, `tail_err = 0.0`), plus `1,024` randomized `proptest` cases across `Cl3Rotor`, `CgaSphere64` (including identical/concentric spheres), all quantization codecs, and `VrcQuire64` (`test_mathematical_domain_audit`).
- **SP2 Gap-Boundary Sweep & Insulating Spectral Purification (`sp2`):** Verified against `faer` symmetric EVD across gaps `4.0 -> 0.05 eV` (`||P - P_faer||_F <= 3.48e-9`, `27` iters at `0.05 eV`), disconnected/repeated-eigenvalue blocks (`2.35e-11`), clean non-convergence reporting (`conv = false`, zero `NaN`) at exact zero-gap degeneracy (`0.00 eV`), synthetic $9\times 9$ $d$-orbital blocks (`test_sp2_audit`, `test_mathematical_domain_audit`), and converged `Ala4..Ala180` (`4,506` orbitals, `11.10x` speedup, $|\Delta E|/N_{\text{at}} \le 1.35\times 10^{-9}\text{ kcal/mol}$).

### Known Out-of-Scope / Future Work
- **Finite-Temperature / Metallic `sp2` Solver ($\Delta_{\text{HL}} = 0$):** Zero-gap / fractional-occupation metallic systems cleanly return `converged = false` for dense EVD fallback; finite-temperature Fermi–Dirac / TRS4 purification is not yet implemented.
- **Full-Scale Real LLM Checkpoint Perplexity:** Standalone tests cover adversarial mathematical distributions, post-`softmax` attention KL, and 32-layer synthetic residual stacks, but not end-to-end WikiText/MMLU perplexity on multi-billion-parameter pretrained checkpoints (validated in downstream LLM runtimes).
- **Direct VRAM-to-Display Interop:** Interoperability between `DeviceBufferF32` and OpenGL/VTK/PyVista vertex buffers is excluded to keep zero mandatory runtime dependencies; use `.download()` for visualization.
- **Headless GPU Execution in CI:** GitHub Actions validates all 15 Slang AOT kernel sets (SPIR-V via `spirv-val`, PTX, and NVRTC fallback files), runs `clippy` and `--no-run` builds for `vulkan`, `cuda`, `gpu-universal`, and `python,gpu-universal`, and cross-checks `gpu-universal` compilation on `macos-15` and `windows-latest`; live Vulkan/CUDA numerical parity runs locally on GPU hardware (software Vulkan CI via Mesa Lavapipe is planned).

---

## Collaboration & Contact

`versorc-math` is maintained as an open technical foundation under the Apache License 2.0. Bug reports, numerical edge cases, SIMD/Vulkan kernel improvements, and downstream integrations are welcome through [GitHub Issues](https://github.com/versorc/versorc-math/issues) and [Pull Requests](https://github.com/versorc/versorc-math/pulls).

Maintainer contact: `zeph.systems@proton.me`

---

## Citation

If you utilize `versorc-math` in your research, academic publications, or open-source software, please cite:

```bibtex
@software{versorc_math_2027,
  author       = {{The VersorC Project Contributors}},
  title        = {versorc-math: Clifford Geometric Algebra, Statistical Manifolds, and Slang AOT Versor Engine},
  year         = 2027,
  publisher    = {Zenodo},
  version      = {0.2.6},
  doi          = {10.5281/zenodo.24153329},
  url          = {https://github.com/versorc/versorc-math}
}
```

---

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](https://github.com/versorc/versorc-math/blob/main/LICENSE) or http://www.apache.org/licenses/LICENSE-2.0).

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
