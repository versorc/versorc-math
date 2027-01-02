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

# versorc-math (Python)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-math/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/versorc-math.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-math/)
[![Python](https://img.shields.io/pypi/pyversions/versorc-math.svg?color=blue&label=python)](https://pypi.org/project/versorc-math/)
[![Crates.io](https://img.shields.io/crates/v/versorc-math.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-math)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24153329.svg)](https://doi.org/10.5281/zenodo.24153329)
[![CI](https://github.com/versorc/versorc-math/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-math/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-math?color=brightgreen&label=release)](https://github.com/versorc/versorc-math/releases)
[![GPU: CUDA & Vulkan Slang AOT](https://img.shields.io/badge/Compute-CUDA%20%7C%20Vulkan%20(Slang%20AOT)-green.svg)](https://github.com/versorc/versorc-math)

**Fast Rust-backed geometric algebra, exact 448-bit reductions, statistical manifolds, 0D grid topology, deployable spectral fields, and universal CUDA/Vulkan compute in Python — zero mandatory dependencies.** Ships zero-copy PEP 3118 buffers, PEP 561 `.pyi` stubs, 15 Slang AOT shaders, and the built-in `versorc-math` CLI.

| Practical Use Case (Available Today) | Quick Entry Point | What It Returns |
| :--- | :--- | :--- |
| **LLM / embedding geometry & preconditioning** | `versorc-math representations` / `precondition`, `latent_geometry` | Effective rank, unbiased `HSIC_1` CKA (+ null control), Bures-Wasserstein, TwoNN, `rate_distortion_profile`, `hd1`/`hd2`/`hd3`/`hd3_perm` |
| **Scale-invariant regime-shift detection** | `versorc-math series`, `stat_manifold` | Exact `VrcQuire64` moments (`on_quire_issue`), Fisher-Rao velocities, turning angles, disjoint changepoints, Karcher convergence report |
| **2D field curvature & 0D topology** | `versorc-math fields`, `manifold_grid`, `CauchyManifoldPoint64` | Equal-coverage masks, PCA whitening gate, `K`/`H`, `pullback_metric_2d` + `cond(g)`, Elder-rule 0D persistence, basins, optional GPU batch |

## What's New in `v0.2.6`

Merged on `main` (PR #16, pending tag `v0.2.6` for PyPI publication; full iteration history in [CHANGELOG.md](https://github.com/versorc/versorc-math/blob/main/CHANGELOG.md)). The figures and HTML report below remain the archived `v0.2.5` (14-kernel) snapshot.

- **Cross-architecture alignment (`latent_geometry.orthogonal_procrustes` & `affine_ridge_align`):** Align rotated, permuted, or mismatched-width (`dim_a != dim_b`) activations without tokens. `orthogonal_procrustes` solves rigid `O(d)` / `SO(d)` / rectangular alignment via Jacobi SVD (`< 1e-10` vs `scipy.linalg.orthogonal_procrustes`). When rigid rotation leaves non-isometric gaps, `affine_ridge_align` fits a centered `f64` Cholesky affine map `(W, b)` guarded by regularized **Mahalanobis^2 OOD coverage** (`max_mahalanobis_ratio=3.0`) and conditioning — falling back automatically to `orthogonal_procrustes` (`fallback_reason="ood_coverage_exceeded"` or `"ill_conditioned"`). *(CPU solvers; matrix application also runs on GPU via `procrustes_apply`.)*
- **Deployable spectral fields & curvature gate (`spectral_field`):** Compress paired matrices (`WalshSpectralField64`) or 2D grids (`DctSpectralField2D`) into truncated spectral coefficients deployed on demand at `alpha in [0, 1]`. `select_interp_mode(delta_rel, threshold=0.25)` routes tree-like spaces (`delta_rel < 0.25`) to `poincare_geodesic` (**CPU-only**) and flat/spherical spaces to antiparallel-safe `polar_geodesic` (**CPU/GPU**).
- **Exact `VrcQuire64` isometry error (`pairwise_isometry_error_exact`):** 448-bit cancellation-proof Frobenius distance distortion `||D_orig - D_desp||_F / ||D_orig||_F` with auto-scaling (`_with_base_exp`) and checked `meta` / `has_quire_issue` reporting. *(CPU reduction; GPU computes `isometry_partials` only.)*
- **Slang AOT GPU kernel #15 (`dispatch_spectral_align_batch` / `*_device`):** Single-source Vulkan SPIR-V 1.3 + CUDA PTX/NVRTC (all 15 kernels NVRTC-verified) + CPU fallback for `walsh_deploy`, `dct2_deploy`, `procrustes_apply`, and `isometry_partials` (`linear`/`polar` interpolation on GPU).
- **Indirect `E8-DP4A` fidelity gain (`rate_distortion_profile`) & `pyo3 0.29.3` security upgrade:** `latent_geometry.rate_distortion_profile` now evaluates `E8Dp4aPair128::pack_128_refined` with symmetric 2-bit `{-3, -1, +1, +3}` levels instead of the prior single-coset `D_8 + 1/2` parity restriction (`-6.55%` MSE and `-0.074 KL` across 20 Granite-1B layers; `project_to_e8`/`project_to_d8` and `quant_lattice_batch` GPU are unchanged, and the `4.35x` AVX2 `e8_dp4a` CPU matvec in Rust/downstream `versorc-moe` has no direct Python binding). Upgraded `pyo3 0.26.0 -> 0.29.3`, clearing Dependabot advisories `GHSA-36hh-v3qg-5jq4` (high) and `GHSA-chgr-c6px-7xpp` (medium).

## `v0.2.5` GPU Speed, Precision & Visual Report (Archived 14-Kernel Snapshot)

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

`versorc-math` exposes a Rust-backed geometric algebra, fixed-point, quantum-chemistry, statistical-manifold, and GPU compute core directly to Python (`>=3.9`) without bundling NumPy, PyTorch, or visualization frameworks:

- **Zero-copy interoperability:** Contiguous `VersorBufferF32` / `VersorBufferF64` / `VersorBufferI32` views implement PEP 3118 (`memoryview` and `numpy.asarray(...)` without copies), while CUDA-resident `DeviceBufferF32` handles expose `__cuda_array_interface__`.
- **Safe universal GPU dispatch:** All 15 Slang AOT kernels run via `UniversalComputeContext` (`CUDA` -> `Vulkan` -> `CPU-SIMD`) using dynamic loading; missing GPU drivers emit a `UserWarning` and fall back cleanly (or raise `RuntimeError` with `strict=True`).
- **Audited `v0.2.5` analysis stack:** `stat_manifold`, `manifold_grid`, and `latent_geometry` require strict C-contiguous PEP 3118 buffers (rejecting strided/Fortran views with `ValueError`), raise `QuirePrecisionError` by default (`on_quire_issue="raise" | "report"`), and compose with `versorc_math.workflows` (schema-validated study runner with lazy NumPy import).
- **Built-in discovery & verification:** Use `versorc_math.catalog()` to inspect every module and `versorc_math.audit.run_gpu_audit(...)` to execute the 76-case default audit suite (60 domain oracles, 12 seeded fuzz checks, 4 contract checks).

- **Full architecture, visual gallery, literature, and benchmarks:** [GitHub Repository](https://github.com/versorc/versorc-math)
- **Rust crate & feature flags:** [crates.io (`versorc-math`)](https://crates.io/crates/versorc-math) · [docs.rs](https://docs.rs/versorc-math) · [README_CRATES.md](https://github.com/versorc/versorc-math/blob/main/README_CRATES.md)

## Installation

```bash
pip install versorc-math
# Optional NumPy interop tests and NPZ workflow inputs:
pip install "versorc-math[interop]"
```

Prebuilt wheels bundle the universal GPU backend (`CUDA` -> `Vulkan` -> `CPU-SIMD`) using safe dynamic loading (`libcuda.so` / `libvulkan.so.1`). Missing GPU drivers never panic; `UniversalComputeContext.init("auto")` emits a `UserWarning` and falls back to `CPU-SIMD` (pass `strict=True` to raise `RuntimeError` instead).

## Exported API (`43` Root Symbols in `versorc_math.__all__`, `v0.2.6`)

| Domain | Exported Symbols | Execution Backend (`v0.2.6`) |
| :--- | :--- | :--- |
| **Euclidean & Planar GA** | `Cl3`, `Cl2` | CPU (`dispatch_cl3_batch`, `dispatch_cl2_batch` on GPU/CPU) |
| **Projective GA (PGA 3D)** | `PgaMotor`, `PgaPoint`, `PgaPlane`, `PgaLine`, `Quaternion`, `DualQuaternion` | CPU (`dispatch_pga_transform`, `dispatch_quat_batch` on GPU/CPU) |
| **Conformal GA (CGA 3D)** | `CgaPoint`, `CgaSphere`, `CgaCircle`, `CgaConformalMotor` | CPU (`dispatch_cga_transform` on GPU/CPU) |
| **Spacetime & Hyperbolic** | `StaVector`, `StaSpinor`, `PoincarePoint`, `PoincarePoint64`, `CayleyKleinSpace` | CPU (`dispatch_sta_batch`, `dispatch_poincare_*` on GPU/CPU) |
| **Quantization, Lattices & DOP** | `DyadicWalshVersor`, `Clifford3BitTensor`, `VrcLine64`, `VrcQuire64`, `get_e8_roots`, `project_to_e8`, `project_to_d8`, `get_lloyd_max_3bit_centroids`, `fwht` | CPU (`dispatch_quant_lattice_batch` for E8/D8/FWHT8 on GPU/CPU) |
| **Quantum Chemistry & Sparse** | `Cl3Rotor`, `solve_sp2_dense` | CPU (branchless `f64` rotor / parallel BCSR SP2) |
| **Statistical Manifolds & Workflows** | `stat_manifold`, `manifold_grid`, `latent_geometry`, `spectral_field`, `workflows`, `VersorBufferF64`, `QuirePrecisionError` | CPU (`f64`/`f32`, strict C-contiguous zero-copy PEP 3118) + GPU batch (`dispatch_stat_latent_batch`, `dispatch_manifold_grid_batch`, `dispatch_spectral_align_batch` for `linear`/`polar` & partials; solvers/TDA/`VrcQuire64`/`poincare_geodesic` are CPU-only) |
| **Buffers, Viz, Catalog & Audit** | `VersorBufferF32`, `VersorBufferI32`, `DeviceBufferF32`, `ganja`, `catalog`, `audit` | PEP 3118 zero-copy / persistent CUDA & Vulkan VRAM / 76-case audit |
| **Universal GPU / CPU Dispatch** | `UniversalComputeContext` (alias: `GpuComputeContext`) | **CUDA (PTX/NVRTC) / Vulkan (SPIR-V) / CPU-SIMD** |

## Step-by-Step Python Recipes (`v0.2.5`)

Recipes 1-9 run with zero external packages. Recipe 10 (`versorc_math.workflows`) imports optional `numpy` lazily for array/NPZ and synthetic preconditioning workflows (while `series_regime_analysis` accepts pure CSV/JSON). When `numpy` is installed, pass C-contiguous arrays directly without copying.

### 1. Persistent GPU VRAM Chaining (`DeviceBufferF32`)

```python
import versorc_math as vm

ctx = vm.UniversalComputeContext.init("auto")  # "cuda", "vulkan", "prefer_vulkan", or "cpu"
n = 1024
gate = ctx.upload([0.25 * (i % 7 - 3) for i in range(n)])
up = ctx.upload([0.5 for _ in range(n)])
bias = ctx.upload([0.1 for _ in range(n)])
gamma = ctx.upload([1.0 for _ in range(n)])
hidden = ctx.alloc(n)
out = ctx.alloc(n)

# Output buffers must not alias any input buffer in the same dispatch.
ctx.dispatch_silu_mul_device(gate, up, hidden, synchronize=False)
ctx.dispatch_vec_add_device(bias, hidden, synchronize=False)
ctx.dispatch_rmsnorm_device(hidden, gamma, out, eps=1e-5, synchronize=True)

result = out.download().tolist()
print(f"backend={out.backend_name()} on_gpu={out.is_on_gpu()} len={len(result)}")
# CUDA buffers also expose zero-copy `__cuda_array_interface__` (Vulkan/CPU raise AttributeError).
```

### 2. 64-Byte Clifford Blocks (`VrcLine64`) & Checked Exact Reductions (`VrcQuire64`)

```python
import array
import versorc_math as vm

# Basis bitmasks: 0=scalar, 1=e1, 2=e2, 4=e3, 3=e12, 5=e13, 6=e23, 7=e123
a = vm.VrcLine64([1.0, 2.0, 3.0, 4.0, 0.5, -0.25, 1.5, 0.0], [1, 2, 4, 0, 1, 2, 4, 0])
b = vm.VrcLine64([2.0, -1.0, 0.5, 1.0, 0.25, 0.5, -1.0, 0.0], [2, 1, 4, 0, 2, 1, 4, 0])
prod = a.geo_mul(b)  # lane 0: 1.0*e1 * 2.0*e2 = 2.0*e12 (blade mask 3)
print("lane0:", prod.to_f64_list()[0], "mask:", prod.blades[0] & 0x0F)

# Checked variants return (value, meta_flags) so range issues are never dropped silently.
val, s_flags = vm.VrcQuire64.sum_f64_exact_checked([1.0e20, 1.0, -1.0e20])
dot, d_flags = vm.VrcQuire64.dot_f32_exact_checked(
    array.array("f", [1.0e6, 1.0, -1.0e6]),
    array.array("f", [1.0e6, 2.0, 1.0e6]),
)
print(f"exact_sum={val} (flags={s_flags}), exact_dot={dot} (flags={d_flags})")
```

### 3. Trigonometry-Free Alignment Rotors & Orbital Matrices (`Cl3Rotor`)

```python
import versorc_math as vm

rotor, r = vm.Cl3Rotor.align_z_to_vec(1.0, 2.0, 2.0)
p_mat, d_mat = vm.Cl3Rotor.mopac_pd_from_vec_with_r(1.0, 2.0, 2.0, r)
print("bond_length:", r, "e3_aligned:", rotor.rotate_vec([0.0, 0.0, 1.0]))
print("p_shape:", (len(p_mat), len(p_mat[0])), "d_shape:", (len(d_mat), len(d_mat[0])))
```

### 4. Linear-Scaling Spectral Purification (`solve_sp2_dense`)

```python
import versorc_math as vm

n = 6
offsets = [0, 3, 6]
fock = [[0.0] * n for _ in range(n)]
for i in range(n):
    fock[i][i] = -10.0 if i % 2 == 0 else 4.0
for b in (0, 3):
    fock[b][b + 1] = fock[b + 1][b] = 0.25
    fock[b + 1][b + 2] = fock[b + 2][b + 1] = -0.15

density, diag = vm.solve_sp2_dense(fock, offsets, n_occ=3, tau=1e-10, max_iter=40, diff_tol=1e-10, trace_tol=1e-10)
print("converged:", diag["converged"], "iters:", diag["iterations"], "trace:", diag["final_trace"])
```

### 5. High-Precision Hyperbolic Geometry (`PoincarePoint64`), Exp/Log Maps & Karcher Mean

```python
import versorc_math as vm

u = vm.PoincarePoint64([1.0 - 1.0e-10, 0.0])
v = vm.PoincarePoint64([0.0, 0.35])
tangent = v.log_map(u)
roundtrip = v.exp_map(tangent)
arc = v.geodesic_arc(u, num_steps=5)
km = vm.PoincarePoint64.karcher_mean_with_report(
    [vm.PoincarePoint64([0.1, 0.2]), vm.PoincarePoint64([0.4, -0.1])],
    [1.0, 1.0],
    tol=1e-12,
    max_iter=32,
)
print("d_hyp:", round(u.geodesic_distance(v), 5), "arc_len:", len(arc), "converged:", km["converged"], "res:", km["residual_norm"])
```

### 6. Interactive Discovery & Self-Audit

```python
import versorc_math as vm

vm.catalog(section="manifolds")  # sections: gpu, ga, pga, cga, sta, hyperbolic, quant, manifolds, buffers
report = vm.audit.run_gpu_audit(backends="available", reference="cpu", print_report=False)
print("audit_passed:", report.passed, "failed:", report.to_dict()["failed_checks"])
```

Run the CLI audit directly via `python -m versorc_math.audit --backends all --save-baseline base.json`.

### 7. Statistical Manifolds: Exact Moments, Changepoints & Fisher-Rao Families (`stat_manifold`)

```python
from versorc_math import stat_manifold as sm

# Auto-scaled exact moments (power-of-two prescaled inside VrcQuire64, zero mantissa loss)
mu, sigma = sm.exact_moments_auto_scaled([4.58e-24, 9.16e-24, 1.374e-23], ddof=1)
# Opt-in non-throwing report mode (default policy is "raise" -> QuirePrecisionError)
rep = sm.exact_moments_with_base_exp([1e120, 2e120, 3e120], ddof=1, base_exp=700, on_quire_issue="report")

# Disjoint Fisher-Rao changepoint detection + Karcher convergence diagnostics
series = [float(i % 3) * 0.2 for i in range(24)] + [10.0 + float(i % 4) * 1.5 for i in range(24)]
cps = sm.FisherTrajectory64.changepoint_disjoint(series, window=8, ddof=0)
best_idx, best_d = max(cps, key=lambda pair: pair[1])
traj = sm.FisherTrajectory64.from_sliding_windows(series, window=8, step=4, ddof=0)
km = traj.karcher_mean_with_report([1.0] * len(traj), tol=1e-12, max_iter=64)

# Cauchy (Breit-Wigner), Exponential, Diagonal Gaussian, and product metric
c1 = sm.CauchyManifoldPoint64.from_params_checked(0.0, 1.0)
c2 = sm.CauchyManifoldPoint64.from_params_checked(1.0, 2.0)
e1, e2 = sm.ExponentialManifold1D.from_rate(0.5), sm.ExponentialManifold1D.from_rate(2.0)
d_prod = sm.product_manifold_distance([c1.fisher_rao_distance(c2), e1.fisher_rao_distance(e2)], [1.0, 1.0])
dg = sm.DiagGaussianManifold64.from_activations_auto_scaled([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]], ddof=0)
print(f"mu={mu:.3e} ok={rep['ok']} cp=({best_idx}, {best_d:.2f}) k_conv={km['converged']} d_prod={d_prod:.3f} dim={dg.dim()}")
```

### 8. NaN-Masked 2D Curvature Grids, Flows & Pullback Metrics (`manifold_grid`)

```python
from versorc_math import manifold_grid as mg

vals = [[float((r - 2) ** 2 + (c - 2) ** 2) for c in range(5)] for r in range(5)]
vals[0][0] = float("nan")  # missing cell excluded from stencils and flows
grid = mg.ManifoldGrid2D(vals, dr=1.0, dc=1.0)
derivs = grid.discrete_gradient_and_hessian()
curv = grid.gaussian_and_mean_curvature()
flows = grid.gradient_flow_paths_with_status([(0, 0), (4, 4)], max_steps=32)
basins = grid.basin_segmentation()

desc = [[[float(r), float(c)] for c in range(3)] for r in range(3)]
pb = mg.pullback_metric_2d(desc, dr=1.0, dc=1.0, include_conditioning=True, inverse_reg=1e-2)
pers = grid.persistence_0d_sublevel(connectivity=4)
b0 = mg.betti0_curve_1d([2.0, 0.0, 1.0, 3.0], [5.0, 0.0, 3.0, 0.5], [1.0, 4.0])
print(
    f"interior={derivs['is_interior_stencil'][2][2]} "
    f"K={curv['gaussian_k'][2, 2]:.3f} status={flows[1][1]} "
    f"sinks={basins['sinks']} area={pb['area_element'][1, 1]:.3f} "
    f"cond={pb['condition_number'][1, 1]:.2f} p0={len(pers)} b0={b0}"
)
```

### 9. Latent-Space Geometry: Spectral Rank, Unbiased CKA, Rate-Distortion & Attractors (`latent_geometry`)

```python
import random
from versorc_math import latent_geometry as lg

rng = random.Random(7)
x = [[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(16)]
y = [list(reversed(row)) for row in x]  # orthogonal permutation

er = lg.effective_rank_from_activations(x)
fs = lg.fast_spectral_ranks(x, power_iters=20, sketch_probes=16, seed=42)
cka_u = lg.linear_cka_unbiased(x, y)
bw0 = lg.bures_wasserstein_distance_sq([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
rd = lg.rate_distortion_profile(x, knn_k=4, apply_walsh=True, walsh_seed=7)
dm = lg.pairwise_euclidean_distances(x)
tw = lg.intrinsic_dim_twonn(dm, trim_quantile=0.9)
audit = lg.analyze_layer_attractors([x, y], labels=[0] * 8 + [1] * 8, k=4, centered=True)
print(
    f"d_eff={er['effective_rank']:.2f} srank={fs['stable_rank']:.2f} cka_u={cka_u:.4f} "
    f"bw0={bw0:.1f} codecs={len(rd)} twonn={tw['dim_trimmed']:.2f} "
    f"(warn={tw['finite_sample_warning']}) splits={len(audit['splits'])}"
)
```

### 10. Generic Manifold & Topology Workflows + CLI (`versorc_math.workflows`)

`versorc_math.workflows` exposes four domain-agnostic workflows (`series_regime_analysis`, `field_topology_analysis`, `representation_geometry`, `distribution_preconditioning`) with optional Slang AOT GPU acceleration (`backend="cpu" | "auto" | "vulkan" | "cuda"`), equal-coverage masks, collinearity/PCA whitening gates, Elder-rule 0D persistence, checkerboard subgrid splitting, baseline-persistence checks, row-permuted unbiased CKA null controls, and explicit `VrcQuire64` reporting:

```python
from versorc_math import workflows as wf

print("Supported workflows:", sorted(wf.STUDY_SCHEMAS))
report = wf.run_study({
    "study": "distribution_preconditioning",
    "input": {"format": "synthetic", "distribution": "dirac", "n_samples": 8, "dim": 768},
    "options": {"methods": ["raw", "hd1", "hd3", "hd3_perm"], "seeds": [42, 137], "latency_reps": 10},
})
print("hd3_perm W1:", round(report["methods"]["hd3_perm"]["w1_mean"], 4))
```

Or invoke the installed PyPI CLI (`versorc-math` / `python -m versorc_math` / `python -m versorc_math.cli`) or the source-checkout wrapper `examples/run_manifold_study.py` (see `examples/study_configs/README.md`):

```bash
versorc-math schemas field_topology_analysis
versorc-math series series.csv --column value --window 16 --step 2 --out regime_report.json
versorc-math fields fields_grid.npz --fields-key fields_mrc --checkerboard-split --backend auto --out field_report.json
versorc-math representations embeddings.npz --layers-key embeddings_lnd --backend auto --out rep_report.json
versorc-math precondition --distribution dirac --dim 768 --out precond_report.json
versorc-math audit --backends available
```

### 11. Alignment, Coverage Guard, Deployable Spectral Fields & Exact Distortion (`v0.2.6`)

```python
import versorc_math as vm

a = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]]
b = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]

rot = vm.latent_geometry.orthogonal_procrustes(a, b, proper_rotation=True)
ridge = vm.latent_geometry.affine_ridge_align(a, b, eval_a=a, max_mahalanobis_ratio=3.0, procrustes_fallback=True)
mode = vm.spectral_field.select_interp_mode(delta_rel=0.40)  # "polar_geodesic"
field = vm.spectral_field.WalshSpectralField64.from_dense_pair(a, b, top_k=2, interp_mode=mode)
mid = field.deploy_at(0.5)
d_a = vm.latent_geometry.pairwise_euclidean_distances(a)
d_mid = vm.latent_geometry.pairwise_euclidean_distances([[float(v) for v in row] for row in mid])
iso = vm.latent_geometry.pairwise_isometry_error_exact(
    [v for row in d_a for v in row], [v for row in d_mid for v in row]
)
print(f"mode={mode} rot_res={rot['residual_fro']:.2e} fallback={ridge['fallback_used']} iso_err={iso['error']:.4f}")
```

## Common Conventions & Pitfalls

- **Input dtype & contiguity:** GPU dispatchers expect C-contiguous `float32` buffers; `stat_manifold`, `manifold_grid`, and `latent_geometry` require strict C-contiguous PEP 3118 inputs (Fortran/strided views raise `ValueError`).
- **`DyadicWalshVersor` block-diagonal mode:** Non-power-of-two dimensions divisible by `64` (e.g. `768`, `3072`) use block-diagonal Walsh-Hadamard blocks (`block_size = 256` when divisible by 256, else `128` or `64`). For global mixing across blocks, chain passes with coordinate permutations (`hd3_perm` in `workflows`).
- **`pullback_metric_2d` collinearity:** Whiten redundant descriptor columns (e.g. via PCA) before computing `pullback_metric_2d`, and check `cond(g)` or regularize before inverting `g_ij`.
- **No buffer aliasing:** Output `DeviceBufferF32` handles must be distinct from input handles in the same `dispatch_*_device` call (`ValueError` otherwise).
- **CPU vs. GPU crossover:** Single unchained calls below ~32k-64k elements are often faster on CPU due to PCIe transfer overhead; batch consecutive ops via `DeviceBufferF32` (`synchronize=False` + final `sync()`/`download()`).
- **`to_klein()` near the boundary:** Because `1 - ||k|| ~ (1 - ||u||)^2 / 2`, Klein coordinates lose precision faster than Poincaré coordinates above `||u|| = 1 - 1e-6` in `f64`. Keep boundary-critical distance and Möbius ops in `PoincarePoint64`.
- **Fallback guard:** Pass `strict=True` (raises `RuntimeError`) or `warn_on_fallback=True` (emits `UserWarning`, default) to `UniversalComputeContext.init("auto", ...)`.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-math/blob/main/LICENSE).
