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

# versorc-math (Rust Crate)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-math/blob/main/LICENSE)
[![Crates.io](https://img.shields.io/crates/v/versorc-math.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-math)
[![Crates.io Downloads](https://img.shields.io/crates/d/versorc-math.svg?color=orange&label=crates.io%20downloads)](https://crates.io/crates/versorc-math)
[![PyPI](https://img.shields.io/pypi/v/versorc-math.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-math/)
[![Documentation](https://img.shields.io/docsrs/versorc-math.svg?color=green&label=docs.rs)](https://docs.rs/versorc-math)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24153329.svg)](https://doi.org/10.5281/zenodo.24153329)
[![CI](https://github.com/versorc/versorc-math/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-math/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-math?color=brightgreen&label=release)](https://github.com/versorc/versorc-math/releases)
[![GPU: CUDA & Vulkan Slang AOT](https://img.shields.io/badge/Compute-CUDA%20%7C%20Vulkan%20(Slang%20AOT)-green.svg)](https://github.com/versorc/versorc-math)

**Pure-Rust geometric algebra, exact reductions, statistical manifolds, 0D grid topology, deployable spectral fields, and opt-in GPU compute — with zero required runtime dependencies.** Embed `Cl(p,q,r)`, 64-byte DOP kernels (`VrcLine64` / `VrcBlock64` / `VrcQuire64`), `O(N)` BCSR SP2, `stat_manifold`, `manifold_grid`, `latent_geometry`, `spectral_field`, and 15 Slang AOT shaders (`Vulkan SPIR-V 1.3`, `CUDA PTX/NVRTC`, `CPU SIMD`) directly into Rust systems.

| Built Today (`v0.2.6`) | Entry Modules | Practical Problem Solved |
| :--- | :--- | :--- |
| **Geometric & DOP Kernels** | `Cl3`, `PgaMotor`, `CgaSphere64`, `Cl3Rotor`, `VrcLine64`, `VrcQuire64` | Cache-line aligned rotations, inversions, and cancellation-free 448-bit reductions |
| **Quantum Chemistry & Quantization** | `sp2`, `E8Dp4aPair128`, `Clifford4Dp4aPair128`, `TurboQuantBlock64`, `DyadicWalshVersor` | `O(N)` gapped spectral purification and low-bit outlier-smeared representations |
| **Manifolds, Topology & GPU** | `stat_manifold`, `manifold_grid`, `latent_geometry`, `spectral_field`, `UniversalComputeContext` | Fisher-Rao regime shifts, 2D `K`/`H` + `cond(g)` + 0D persistence, spectral rank, unbiased CKA, alignment, deployable fields, and 15 Slang AOT kernels |

## `v0.2.5` GPU Speed, Precision & Visual Report

Full offline HTML report (`fig1`..`fig7`, audits, and all GPU tables): [docs/reports/versorc_math_canonical_report.html](https://github.com/versorc/versorc-math/blob/main/docs/reports/versorc_math_canonical_report.html) ([raw download](https://raw.githubusercontent.com/versorc/versorc-math/main/docs/reports/versorc_math_canonical_report.html)).

![versorc-math v0.2.5 Universal GPU Benchmarks and Precision](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig7_v0_2_5_gpu_benchmarks.png)

| `v0.2.5` GPU Op (`SM 8.9`, Vulkan & CUDA) | CPU `f64` / `f32` (`ms`) | VK VRAM (`ms`) | CU VRAM (`ms`) | Max Rel Err vs `f64` (VK / CU) |
| :--- | ---: | ---: | ---: | :---: |
| `curvature_kh` (`512x512`) | `18.015` / `5.122` | **0.071** | **0.028** | `8.50e-8` / `8.48e-8` |
| `pullback_spectral` (`256x256x16`) | `6.931` / `5.606` | **0.242** | **0.277** | `1.25e-6` / `1.15e-6` |
| `fisher_rao_gaussian` (`65,536`) | `--` / `1.084` | **0.044** | **0.010** | `5.72e-7` / `3.63e-7` |
| `fisher_rao_cauchy` (`65,536`) | `--` / `1.070` | **0.031** | **0.008** | `2.40e-7` / `2.31e-7` |
| `pairwise_l2` (`1024x512`) | `258.47` / `--` | **11.980** | **11.987** | `7.73e-7` / `7.73e-7` |

| Preconditioning (`DyadicWalshVersor`) | 0D Persistence & `cond(g)` Conditioning |
| :---: | :---: |
| ![Preconditioning Benchmark](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig1_normalization_and_preconditioning.png) | ![0D Persistence and Conditioning](https://raw.githubusercontent.com/versorc/versorc-math/main/examples/plots/v0_2_5/fig6_topology_mergetree_and_shadows.png) |

## Overview & Design Scope

`versorc-math` is a low-level, zero-dependency mathematical core (`edition 2021`, MSRV `1.87`) designed to embed cleanly inside simulation engines, quantum chemistry codes, robotics stacks, geometric data-analysis pipelines, and LLM inference runtimes:

- **Predictable layout & safe SIMD:** Cache-line aligned `#[repr(C, align(64))]` SoA types (`VrcLine64`, `VrcBlock64`, `VrcQuire64`, `AlignedVec64`) paired with runtime-dispatched AVX2/FMA `*_auto` wrappers and portable scalar fallbacks.
- **Explicit error & precision boundaries:** Statistical, spectral, and grid modules return typed `Result<_, _>` errors (`ZeroVariance`, `BoundaryClamped`, `QuirePrecisionDrop`, `QuireSaturated`, `NonPsdMatrix`) and expose checked `VrcQuire64::{dot_f32_exact_checked, sum_f64_exact_checked}` returning `(f64, u8)`.
- **Audited numerical scope:** Verified against 256-bit `dashu-float` oracles (`--features audit` for `Cl3Rotor` and `PoincarePoint` / `PoincarePoint64`), `faer` symmetric EVD (`sp2`: `11.10x` speedup at `4,506` orbitals with default `tau = 1e-9`), and IEEE 754 baselines (`glam` / `nalgebra` / `wide`).
- **Full architecture, visual gallery, literature, and benchmarks:** [GitHub Repository](https://github.com/versorc/versorc-math)
- **Python bindings, recipes & workflow runner:** [PyPI (`versorc-math`)](https://pypi.org/project/versorc-math/) · [README_PYPI.md](https://github.com/versorc/versorc-math/blob/main/README_PYPI.md)

## Installation & Feature Flags

```toml
[dependencies]
versorc-math = "0.2.6"
```

| Feature | Optional Crates | Capability |
| :--- | :--- | :--- |
| *(default)* | none | Pure-Rust CPU + AVX2/FMA (`*_auto`): `Cl3`, `Cl2`, `PgaMotor`, `Cga*`, `CgaSphere64`, `Sta*`, `PoincarePoint`, `PoincarePoint64`, `CayleyKleinSpace`, `Cl3Rotor`, `VrcLine64`/`Block64`/`Quire64`, `sp2`, quantization, `E8`/`A3` lattices, `stat_manifold`, `manifold_grid`, `latent_geometry` |
| `vulkan` | `ash`, `bytemuck` | Embedded Slang AOT SPIR-V 1.3+ shaders (15 kernels), `GpuComputeContext`, persistent `VulkanRawBuffer` (`DEVICE_LOCAL` / UMA) with command-buffer batching |
| `cuda` | `cudarc`, `bytemuck` | Embedded Slang AOT PTX + NVRTC fallback, `SmartCudaBuffer`, pinned async DMA, cuBLAS `f64` |
| `gpu-universal` | `vulkan`, `cuda` | Unified `UniversalComputeContext` (auto-selects CUDA -> Vulkan -> CPU-SIMD) |
| `bytemuck` | `bytemuck` | Zero-copy `Pod` / `Zeroable` casts on push-constant and buffer types |
| `serde` | `serde` | `Serialize` / `Deserialize` derives + JSON `null <-> f32::NAN` helpers |
| `python` | `pyo3` | Native PEP 3118 Python extension module (`maturin`) |
| `audit` | `dashu-base`, `dashu-float`, `rand_chacha`, `rand_core` | 256-bit reference oracle audits (`Cl3Rotor`, `PoincarePoint`/`PoincarePoint64`, universal GPU mirror) |

## What Is New in `v0.2.5`

| Module / API | Key Public Entry Points | Purpose |
| :--- | :--- | :--- |
| `stat_manifold` | `exact_moments_auto_scaled`, `GaussianManifoldPoint64`, `FisherTrajectory64`, `CauchyManifoldPoint64`, `ExponentialManifold1D`, `DiagGaussianManifold64`, `product_manifold_distance` | Exact power-of-two prescaled `VrcQuire64` moments, Fisher-Rao distances on `H^2` (`sqrt(2) * d_{B^2}` for Gaussians, `1/sqrt(2) * d_{B^2}` for Cauchy), disjoint changepoints, checked boundary constructors |
| `manifold_grid` | `ManifoldGrid2D`, `pullback_metric_2d`, `betti0_curve_1d`, `persistence_0d_sublevel/superlevel`, `condition_numbers`, `regularized_inverse`, `FlowTermination`, `GridDerivatives2D` | NaN-masked finite differences with `is_interior_stencil`, Monge-patch `K` / `H`, induced metric `g_ij = d_i x . d_j x`, spectral conditioning `cond(g)` & ridge inverse, Elder-rule 0D persistence (4/8-conn), 1D Betti-0 curves, steepest-descent paths with explicit termination status, 8-neighbor basins |
| `latent_geometry` | `effective_rank_from_activations`, `fast_spectral_ranks`, `linear_cka_unbiased`, `bures_wasserstein_distance_sq`, `rate_distortion_profile`, `intrinsic_dim_twonn`, `analyze_layer_attractors`, `gromov_delta_hyperbolicity` | Scale-invariant covariance effective rank (exact Jacobi `min(N, D) <= 256`, Randomized SVD above), unbiased `HSIC_1` CKA, PSD-checked Bures-Wasserstein, GA codec rate-distortion curves, TwoNN with duplicate filtering, 6 layer attractor invariants |
| `gpu` (Slang AOT) | `dispatch_manifold_grid_batch`, `dispatch_stat_latent_batch`, `dispatch_spectral_align_batch` (plus `*_device` persistent VRAM ops) | Single-source Slang AOT kernels (`15` total): 2D curvature/pullback/spectral conditioning, Fisher-Rao + pairwise L2, and deployable spectral fields (`linear`/`polar` only on GPU) / Procrustes apply / isometry partials |
| `VrcQuire64` & `PoincarePoint64` | `dot_f32_exact_checked`, `sum_f64_exact_checked`, `exp_map`, `log_map`, `geodesic_arc`, `karcher_mean_with_report` | Non-silent `(f64, u8)` Quire status reporting and arbitrary-base-point Riemannian exp/log maps with Karcher convergence diagnostics |

## What Is New in `v0.2.6`

Merged on `main` (PR #16, pending tag `v0.2.6` for `crates.io` publication; full history across `v0.1.0`–`v0.2.6` in [CHANGELOG.md](https://github.com/versorc/versorc-math/blob/main/CHANGELOG.md)). The offline HTML report and `fig7` above remain the archived `v0.2.5` (14-kernel) snapshot.

| Pillar | Public API | Problem Solved & Backend Scope |
| :--- | :--- | :--- |
| **Orthogonal Procrustes** | `latent_geometry::{orthogonal_procrustes, orthogonal_procrustes_from_cross_cov}` + `.to_householder_chain()` | Aligns rotated/permuted or rectangular (`dim_a != dim_b`) latent spaces via `f64` Jacobi SVD (`O(d)` / `SO(d)`), matching `nalgebra` / `scipy` (`< 1e-10`). **CPU solver**; matrix apply runs on GPU via `procrustes_apply`. |
| **Coverage-Guarded Affine Ridge** | `latent_geometry::affine_ridge_align` | Fits centered `f64` Cholesky `(W, b)` when rigid rotations leave non-isometric gaps. Audits regularized Mahalanobis^2 coverage (`DEFAULT_MAX_MAHALOBIS_RATIO = 3.0`) and conditioning, falling back automatically to `orthogonal_procrustes` (`ood_coverage_exceeded` / `ill_conditioned`). **CPU-only**. |
| **Deployable Spectral Fields & Gate** | `spectral_field::{WalshSpectralField64, DctSpectralField2D, select_interp_mode}` | Compresses matrices / 2D grids into truncated coefficients deployed at `alpha in [0, 1]`. `select_interp_mode(delta_rel, threshold=0.25)` routes hierarchical spaces (`< 0.25`) to `poincare_geodesic` (**CPU-only**) and flat/spherical spaces to antiparallel-safe `polar_geodesic` (**CPU/GPU**). |
| **Exact `VrcQuire64` Isometry Error** | `latent_geometry::{pairwise_isometry_error_exact, pairwise_isometry_error_with_base_exp}` | Auto-scaled 448-bit Frobenius distortion `||D_orig - D_desp||_F / ||D_orig||_F` with checked `meta` / `has_quire_issue` flags. **CPU reduction**; GPU computes `isometry_partials` only. |
| **Slang AOT Kernel #15** | `dispatch_spectral_align_batch` (`*_device`) | Single-source Vulkan SPIR-V 1.3 + CUDA PTX/NVRTC (all 15 kernels NVRTC-verified) + CPU fallback: `walsh_deploy`, `dct2_deploy`, `procrustes_apply`, `isometry_partials` (`linear`/`polar` interpolation on GPU). |
| **AVX2 & Symmetric 2-Bit `E8-DP4A`** | `quantization::e8_dp4a::{E8Dp4aPair128, dot_row_e8_dp4a_prepared, matvec_e8_dp4a_prepared, matvec_e8_dp4a_bytes_prerotated}` | Auto-dispatches to internal 4-row AVX2+FMA+F16C kernel (**`4.35x` CPU speedup** on `7168x2048`: `5.3555 -> 1.2325 ms`, `10.0 GB/s`). Drops single-coset `D_8 + 1/2` parity in `project_to_d8_box` (`{-3,-1,+1,+3}`, same `36 B / 128w` zero-LUT DP4A wire format, **`-6.55%` MSE** / **`-0.074 KL`** across 20 Granite-1B layers). **Improves:** `e8_dp4a` CPU matvec/dot, `latent_geometry::rate_distortion_profile`, downstream `versorc-moe` Tier-2 CPU / `.vrc` compiler. **Unchanged:** `src/lattice/e8.rs`, `quant_lattice_batch` GPU, `Clifford3Bit*`, `Clifford4Dp4aPair128`, `TurboQuantBlock64`, `KvQ8Block64`, `sp2`, and other Slang kernels. |
| **Security (`pyo3 0.29.3`)** | Optional `python` feature | Upgraded `pyo3 0.26.0 -> 0.29.3` with explicit `from_py_object` on 32 `Clone` `#[pyclass]` types, closing Dependabot `GHSA-36hh-v3qg-5jq4` (high) and `GHSA-chgr-c6px-7xpp` (medium). |

## Quickstart Recipes

### 1. Euclidean `Cl(3,0)` & 3D Projective GA (`PgaMotor`)

```rust
use versorc_math::prelude::*;

let e1 = Cl3::basis(1);
let e2 = Cl3::basis(2);
let dual = e1.wedge(&e2).dual().unwrap();

let motor = PgaMotor::from_rotation_translation(
    &[0.0, 0.0, 1.0],
    std::f32::consts::FRAC_PI_2,
    &[2.0, 1.0, 0.0],
);
let p = motor.transform_point(&PgaPoint::new(1.0, 0.0, 0.0));
println!("{:?} {:?}", dual, p.to_euclidean());
```

### 2. 64-Byte Fixed-Point Clifford Kernels & Checked Exact Reductions

```rust
use versorc_math::prelude::*;

let quats = [[0.70710677_f32, 0.0, 0.0, 0.70710677]; 8];
let vecs = [[1.0_f32, 0.0, 0.0]; 8];
let out = VrcRotor3DBatch8::from_quats_f32(&quats)
    .sandwich_vec3_auto(&VrcVec3Batch8::from_vecs_f32(&vecs))
    .to_vecs_f32();
assert!(out[0][1] > 0.99);

// 448-bit exact two's-complement super-accumulator with explicit status flags.
let (exact_sum, sum_meta) = VrcQuire64::sum_f64_exact_checked(&[1.0e20, 1.0, -1.0e20]);
assert_eq!((exact_sum, sum_meta), (1.0, 0));

let (exact_dot, dot_meta) =
    VrcQuire64::dot_f32_exact_checked(&[1.0e6, 1.0, -1.0e6], &[1.0e6, 2.0, 1.0e6]);
assert_eq!((exact_dot, dot_meta), (2.0, 0));
```

### 3. Linear-Scaling Quantum Chemistry Primitives (`Cl3Rotor`, `CgaSphere64`, `sp2`)

```rust
use versorc_math::rotor_basis::Cl3Rotor;
use versorc_math::sp2::{solve_sp2_bcsr, Sp2Config};

let (rotor, r) = Cl3Rotor::align_z_to_vec(1.0, 2.0, 2.0);
let (p_mat, d_mat) = Cl3Rotor::mopac_pd_from_vec_with_r(1.0, 2.0, 2.0, r);
assert_eq!((p_mat.len(), d_mat.len()), (3, 5));
let _ = rotor.rotate_vec([0.0, 0.0, 1.0]);

let offsets = [0u32, 3, 6];
let mut fock = vec![0.0_f64; 36];
for i in 0..6 {
    fock[i * 6 + i] = if i % 2 == 0 { -10.0 } else { 4.0 };
}
let res = solve_sp2_bcsr(&fock, &offsets, 6, 3, &Sp2Config::default());
assert!(res.diagnostics.converged);
```

### 4. High-Precision Hyperbolic Geometry (`PoincarePoint64`) & Statistical Manifolds (`stat_manifold`)

```rust
use versorc_math::poincare::PoincarePoint64;
use versorc_math::stat_manifold::{
    exact_moments_auto_scaled, product_manifold_distance, CauchyManifoldPoint64,
    DiagGaussianManifold64, ExponentialManifold1D, FisherTrajectory64, GaussianManifoldPoint64,
    StatManifoldError,
};

// Factored (1 - r)(1 + r) ball arithmetic with arbitrary-base-point exp/log maps.
let a = PoincarePoint64::new(vec![0.1, 0.2]);
let b = PoincarePoint64::new(vec![0.4, -0.1]);
let arc = a.geodesic_arc(&b, 5);
let rep = PoincarePoint64::karcher_mean_with_report(&[a.clone(), b.clone()], &[1.0, 1.0], 1e-12, 32);
assert!(rep.converged && arc.len() == 5);

// Exact power-of-two prescaled moments avoid QuirePrecisionDrop at tiny magnitudes.
let (mu, sigma) = exact_moments_auto_scaled(&[4.58e-24, 9.16e-24, 1.374e-23], 0).unwrap();
assert!(mu > 0.0 && sigma > 0.0);

// Reject boundary-clamped points explicitly instead of silently saturating.
assert_eq!(
    GaussianManifoldPoint64::from_moments_checked(1e10, 1.0),
    Err(StatManifoldError::BoundaryClamped)
);

// Disjoint Fisher-Rao changepoint scan (no sliding-window overlap dampening).
let mut series = vec![0.0; 24];
for (i, x) in series.iter_mut().enumerate() {
    *x = if i < 12 { (i as f64) * 0.1 } else { 10.0 + (i as f64) * 0.5 };
}
let cps = FisherTrajectory64::changepoint_disjoint(&series, 6, 0).unwrap();
assert!(!cps.is_empty());

// Additional Fisher-Rao families & product metric.
let c1 = CauchyManifoldPoint64::from_params_checked(0.0, 1.0).unwrap();
let c2 = CauchyManifoldPoint64::from_params_checked(1.0, 2.0).unwrap();
let e1 = ExponentialManifold1D::from_rate(0.5).unwrap();
let e2 = ExponentialManifold1D::from_rate(2.0).unwrap();
let d_prod = product_manifold_distance(
    &[c1.fisher_rao_distance(&c2), e1.fisher_rao_distance(&e2)],
    &[1.0, 1.0],
)
.unwrap();
assert!(d_prod > 0.0);

let acts = [0.0_f64, 1.0, 1.0, 3.0, 2.0, 5.0];
let dg = DiagGaussianManifold64::from_activations_auto_scaled(&acts, 3, 2, 0).unwrap();
assert_eq!(dg.dim(), 2);
```

### 5. NaN-Masked 2D Curvature Grids & Pullback Metrics (`manifold_grid`)

```rust
use versorc_math::manifold_grid::{pullback_metric_2d, FlowTermination, ManifoldGrid2D};

let mut vals = vec![0.0_f64; 25];
for r in 0..5 {
    for c in 0..5 {
        vals[r * 5 + c] = (r as f64 - 2.0).powi(2) + (c as f64 - 2.0).powi(2);
    }
}
vals[0] = f64::NAN; // Missing cell masked from stencils and flows.

let grid = ManifoldGrid2D::new(5, 5, 1.0, 1.0, vals).unwrap();
let derivs = grid.discrete_gradient_and_hessian();
let curv = grid.gaussian_and_mean_curvature();
assert!(derivs.is_interior_stencil[2 * 5 + 2] && curv.gaussian_k[2 * 5 + 2] > 0.0);

let flows = grid.gradient_flow_paths_with_status(&[(0, 0), (4, 4)], 32).unwrap();
assert_eq!(flows[0].1, FlowTermination::MaskedSeed);
assert_eq!(flows[1].1, FlowTermination::MinimumReached);
assert_eq!(grid.basin_segmentation().sinks, vec![(2, 2)]);

// Induced metric g_ij = d_i x . d_j x across a (3, 3, 2) descriptor grid.
let desc = vec![
    0.0, 0.0, 0.0, 1.0, 0.0, 2.0,
    1.0, 0.0, 1.0, 1.0, 1.0, 2.0,
    2.0, 0.0, 2.0, 1.0, 2.0, 2.0,
];
let pb = pullback_metric_2d(&desc, 3, 3, 2, 1.0, 1.0).unwrap();
assert!((pb.area_element[4] - 1.0).abs() < 1e-12);
let cond = pb.condition_numbers();
assert!((cond.condition_number[4] - 1.0).abs() < 1e-12);
let _inv = pb.regularized_inverse(1e-2).unwrap();
let pairs = grid.persistence_0d_sublevel(4).unwrap();
assert!(pairs.len() == 1 && pairs[0].essential);
```

### 6. Latent-Space Geometry & Attractor Diagnostics (`latent_geometry`)

```rust
use versorc_math::latent_geometry::{
    analyze_layer_attractors_with_options, bures_wasserstein_distance_sq,
    effective_rank_from_activations, fast_spectral_ranks, intrinsic_dim_twonn,
    linear_cka_unbiased, pairwise_euclidean_distances, rate_distortion_profile,
    LatentGeometryError,
};

let (n, d) = (16usize, 128usize);
let x: Vec<f32> = (0..n * d).map(|i| ((i * 37 % 97) as f32) * 0.02 - 1.0).collect();
let y: Vec<f32> = x.iter().rev().copied().collect(); // orthogonal permutation

// Scale-invariant covariance effective rank (exact Jacobi when min(N, D) <= 256).
let er = effective_rank_from_activations(&x, n, d).unwrap();
let fs = fast_spectral_ranks(&x, n, d, 20, 16, 42).unwrap();
assert!(!er.is_approx && fs.stable_rank <= fs.renyi2_rank + 1e-6);

// Unbiased HSIC_1 Linear CKA avoids finite-sample D >> N inflation.
let cka_u = linear_cka_unbiased(&x, &y, n, d, d).unwrap();
assert!(cka_u > 0.99);

// PSD-guarded Bures-Wasserstein squared distance (rejects indefinite inputs).
let eye = [1.0_f64, 0.0, 0.0, 1.0];
let bad = [1.0_f64, 0.0, 0.0, -0.5];
assert_eq!(bures_wasserstein_distance_sq(&eye, &eye, 2), Ok(0.0));
assert_eq!(
    bures_wasserstein_distance_sq(&bad, &eye, 2),
    Err(LatentGeometryError::NonPsdMatrix)
);

// Rate-distortion across E8 (2.25 bpw), Clifford4 (4.25), TurboQuant64 (4.50), KvQ8 (8.50).
let rd = rate_distortion_profile(&x, n, d, 4, true, 42).unwrap();
assert_eq!(rd.len(), 4);

let dm = pairwise_euclidean_distances(&x, n, d).unwrap();
let tw = intrinsic_dim_twonn(&dm, n).unwrap();
let audit = analyze_layer_attractors_with_options(&[(&x, d), (&y, d)], n, None, 4, true).unwrap();
assert!(tw.valid_points > 0 && audit.splits.len() == 2);
```

### 7. Universal GPU Dispatch (`--features gpu-universal`)

```rust
#[cfg(feature = "gpu-universal")]
fn run_gpu() -> Result<(), String> {
    use versorc_math::UniversalComputeContext;
    let ctx = UniversalComputeContext::init_auto();
    println!("Active backend: {}", ctx.backend());
    let out = ctx.dispatch_vec_add(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])?;
    assert_eq!(out, vec![5.0, 7.0, 9.0]);
    Ok(())
}
```

### 8. Cross-Model Alignment, Deployable Spectral Fields & Exact Distortion (`v0.2.6`)

```rust
use versorc_math::latent_geometry::{
    affine_ridge_align, orthogonal_procrustes, pairwise_euclidean_distances,
    pairwise_isometry_error_exact,
};
use versorc_math::spectral_field::{select_interp_mode, WalshSpectralField64};

let a = [
    1.0_f64, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    -1.0, 0.0, 0.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
];
let b = [
    0.0_f64, 1.0, 0.0, 0.0,
    -1.0, 0.0, 0.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    1.0, 0.0, 0.0, 0.0,
];

let rot = orthogonal_procrustes(&a, &b, 4, 4, 4, true, 1e-12, 64).unwrap();
let ridge = affine_ridge_align(&a, &b, 4, 4, 4, 1e-2, Some(&a), 4, 3.0, true).unwrap();
let mode = select_interp_mode(0.40, 0.25).unwrap(); // PolarGeodesic
let field = WalshSpectralField64::from_dense_pair(&a, &b, 4, 4, 2, false, 42, mode).unwrap();
let mid = field.deploy_at(0.5).unwrap();
let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
let mid_f32: Vec<f32> = mid.iter().map(|&v| v as f32).collect();
let d_a = pairwise_euclidean_distances(&a_f32, 4, 4).unwrap();
let d_mid = pairwise_euclidean_distances(&mid_f32, 4, 4).unwrap();
let iso = pairwise_isometry_error_exact(&d_a, &d_mid).unwrap();
assert!(rot.residual_fro < 1e-10 && !ridge.fallback_used && iso.error.is_finite());
```

## Numerical & Domain Boundaries

- **`DyadicWalshVersor` block-diagonal mode:** Exact global `H_D` requires power-of-two `dim`. Non-power-of-two dimensions divisible by `64` (such as `768` or `3072`) operate in block-diagonal blocks (`block_size = 256` when divisible by 256, else `128` or `64`). For global cross-block mixing at non-power-of-two widths, apply chained passes with coordinate permutations between rounds.
- **`pullback_metric_2d` collinearity & conditioning:** Correlated descriptor channels inflate `sqrt(det g)` and can produce ill-conditioned `g_ij` near 1D ridges. Inspect effective rank / whiten redundant descriptor columns before interpreting area elements, and check `cond(g)` or regularize before inverting `g_ij`.
- **Conventions:** `CayleyKleinSpace::geodesic_distance` is continuous across `|tau| = 1e-7` (`conformal_factor(0) == 2.0`). `CgaCircle::from_sphere_plane_intersection` follows `n . x - d = 0`. `effective_rank_*` uses covariance eigenvalues (`p_i = lambda_i / sum lambda_j`), not singular values (`sigma_i / sum sigma_j`).
- **`sp2` & GPU CI:** `sp2` currently targets gapped/insulating systems (`converged = false` without `NaN` on exact zero-gap degeneracy). Live Vulkan/CUDA parity runs on local GPU hardware; CI validates SPIR-V 1.3/Vulkan 1.1, PTX/NVRTC artifacts, and cross-platform compilation.

## Verification Commands

```bash
cargo test --locked --release --no-default-features
cargo test --locked --release --test test_audit_invariants --test test_stat_manifold -- --nocapture
cargo test --locked --release --features audit --test test_rotor_audit --test test_poincare_boundary_audit -- --nocapture
cargo test --locked --release --features audit,gpu-universal --test test_gpu_audit -- --nocapture
cargo test --locked --release --test test_sp2_audit -- --nocapture
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-math/blob/main/LICENSE).
