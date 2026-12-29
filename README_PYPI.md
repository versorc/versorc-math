# versorc-math (Python)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-math/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/versorc-math.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-math/)
[![Python](https://img.shields.io/pypi/pyversions/versorc-math.svg?color=blue&label=python)](https://pypi.org/project/versorc-math/)
[![Crates.io](https://img.shields.io/crates/v/versorc-math.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-math)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24153329.svg)](https://doi.org/10.5281/zenodo.24153329)
[![CI](https://github.com/versorc/versorc-math/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-math/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-math?color=brightgreen&label=release)](https://github.com/versorc/versorc-math/releases)
[![GPU: CUDA & Vulkan Slang AOT](https://img.shields.io/badge/Compute-CUDA%20%7C%20Vulkan%20(Slang%20AOT)-green.svg)](https://github.com/versorc/versorc-math)

Native PyO3 bindings for **Clifford Geometric Algebra**, **64-byte fixed-point versor kernels (`VrcLine64`, `VrcQuire64`)**, **branchless `Cl3Rotor`**, **O(N) BCSR `solve_sp2_dense`**, **high-precision hyperbolic geometry (`PoincarePoint64`)**, and **Universal GPU compute (`Slang AOT`: CUDA PTX/NVRTC + Vulkan SPIR-V 1.3 + CPU-SIMD fallback)**. Ships with **zero mandatory runtime dependencies**, PEP 3118 zero-copy buffers (`numpy.asarray(...)` compatible when NumPy is installed), and PEP 561 type stubs (`py.typed` + `_versorc_math.pyi`).

## Overview & Design Scope

`versorc-math` exposes a Rust-backed geometric algebra, fixed-point, quantum-chemistry, and GPU compute core directly to Python (`>=3.9`) without bundling NumPy, PyTorch, or visualization frameworks:

- **Zero-copy interoperability:** Contiguous `VersorBufferF32` / `VersorBufferI32` views implement PEP 3118 (`memoryview` and `numpy.asarray(...)` without copies), while CUDA-resident `DeviceBufferF32` handles expose `__cuda_array_interface__`.
- **Safe universal GPU dispatch:** All 12 Slang AOT kernels run via `UniversalComputeContext` (`CUDA` -> `Vulkan` -> `CPU-SIMD`) using dynamic loading; missing GPU drivers emit a `UserWarning` and fall back cleanly (or raise `RuntimeError` with `strict=True`).
- **Built-in discovery & verification:** Use `versorc_math.catalog()` to inspect the core symbols and `versorc_math.audit.run_gpu_audit(...)` to execute the 76-case default audit suite (60 domain oracles, 12 seeded fuzz checks, 4 contract checks).
- **Zero-copy `float64` & `v0.2.5` analysis submodules:** `versorc_math.stat_manifold`, `versorc_math.manifold_grid`, and `versorc_math.latent_geometry` accept strict C-contiguous PEP 3118 inputs (rejecting strided/Fortran views with `ValueError`), return `VersorBufferF64` outputs, raise `QuirePrecisionError` by default (`on_quire_issue="raise" | "report"`), and ship full PEP 561 `.pyi` stubs.

- **Full architecture, visual gallery, literature, and benchmarks:** [GitHub Repository](https://github.com/versorc/versorc-math)
- **Rust crate & feature flags:** [crates.io (`versorc-math`)](https://crates.io/crates/versorc-math) · [docs.rs](https://docs.rs/versorc-math) · [README_CRATES.md](https://github.com/versorc/versorc-math/blob/main/README_CRATES.md)

## Installation

```bash
pip install versorc-math
# Optional NumPy interop tests:
pip install "versorc-math[interop]"
```

Prebuilt wheels bundle the universal GPU backend (`CUDA` -> `Vulkan` -> `CPU-SIMD`) using safe dynamic loading (`libcuda.so` / `libvulkan.so.1`). Missing GPU drivers never panic; `UniversalComputeContext.init("auto")` emits a `UserWarning` and falls back to `CPU-SIMD` (pass `strict=True` to raise `RuntimeError` instead).

## Exported API (`41` Root Symbols in `versorc_math.__all__`)

| Domain | Exported Symbols | Execution Backend (`v0.2.5`) |
| :--- | :--- | :--- |
| **Euclidean & Planar GA** | `Cl3`, `Cl2` | CPU (`dispatch_cl3_batch`, `dispatch_cl2_batch` on GPU/CPU) |
| **Projective GA (PGA 3D)** | `PgaMotor`, `PgaPoint`, `PgaPlane`, `PgaLine`, `Quaternion`, `DualQuaternion` | CPU (`dispatch_pga_transform`, `dispatch_quat_batch` on GPU/CPU) |
| **Conformal GA (CGA 3D)** | `CgaPoint`, `CgaSphere`, `CgaCircle`, `CgaConformalMotor` | CPU (`dispatch_cga_transform` on GPU/CPU) |
| **Spacetime & Hyperbolic** | `StaVector`, `StaSpinor`, `PoincarePoint`, `PoincarePoint64`, `CayleyKleinSpace` | CPU (`dispatch_sta_batch`, `dispatch_poincare_*` on GPU/CPU) |
| **Quantization, Lattices & DOP** | `DyadicWalshVersor`, `Clifford3BitTensor`, `VrcLine64`, `VrcQuire64`, `get_e8_roots`, `project_to_e8`, `project_to_d8`, `get_lloyd_max_3bit_centroids`, `fwht` | CPU (`dispatch_quant_lattice_batch` for E8/D8/FWHT8 on GPU/CPU) |
| **Quantum Chemistry & Sparse** | `Cl3Rotor`, `solve_sp2_dense` | CPU (branchless `f64` rotor / parallel BCSR SP2) |
| **Statistical Manifolds & Latent Geometry** | `stat_manifold`, `manifold_grid`, `latent_geometry`, `VersorBufferF64`, `QuirePrecisionError` | CPU (`f64`/`f32`, strict C-contiguous zero-copy PEP 3118) |
| **Buffers, Viz, Catalog & Audit** | `VersorBufferF32`, `VersorBufferI32`, `DeviceBufferF32`, `ganja`, `catalog`, `audit` | PEP 3118 zero-copy / persistent CUDA & Vulkan VRAM / 76-case audit |
| **Universal GPU / CPU Dispatch** | `UniversalComputeContext` (alias: `GpuComputeContext`) | **CUDA (PTX/NVRTC) / Vulkan (SPIR-V) / CPU-SIMD** |

## Step-by-Step Python Recipes (`v0.2.5`)

Every snippet runs with zero external packages. When `numpy` is installed, pass C-contiguous `np.float32` arrays directly into GPU dispatchers to borrow inputs without copying.

### 1. Persistent GPU VRAM Chaining (`DeviceBufferF32`)

Keep intermediate buffers resident in VRAM across consecutive ops (`synchronize=False` batches up to 64 commands on Vulkan into one submission, flushed on `synchronize=True`, `ctx.sync()`, or `download()`):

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

### 2. 64-Byte Clifford Blocks (`VrcLine64`) & Exact Reductions (`VrcQuire64`)

```python
import array
import versorc_math as vm

# Basis bitmasks: 0=scalar, 1=e1, 2=e2, 4=e3, 3=e12, 5=e13, 6=e23, 7=e123
a = vm.VrcLine64([1.0, 2.0, 3.0, 4.0, 0.5, -0.25, 1.5, 0.0], [1, 2, 4, 0, 1, 2, 4, 0])
b = vm.VrcLine64([2.0, -1.0, 0.5, 1.0, 0.25, 0.5, -1.0, 0.0], [2, 1, 4, 0, 2, 1, 4, 0])
prod = a.geo_mul(b)  # lane 0: 1.0*e1 * 2.0*e2 = 2.0*e12 (blade mask 3)
print("lane0:", prod.to_f64_list()[0], "mask:", prod.blades[0] & 0x0F)

# Standard float64 drops 1.0 in (1e20 + 1.0) - 1e20; VrcQuire64 preserves it exactly.
q = vm.VrcQuire64()
for val in (1.0e20, 1.0, -1.0e20):
    q.accumulate_f64(val)
print("exact_sum:", q.to_f64())
print("exact_dot:", vm.VrcQuire64.dot_f32_exact(
    array.array("f", [1.0e6, 1.0, -1.0e6]),
    array.array("f", [1.0e6, 2.0, 1.0e6]),
))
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
offsets = [0, 3, 6]  # two atoms with 3 orbitals each
fock = [[0.0] * n for _ in range(n)]
for i in range(n):
    fock[i][i] = -10.0 if i % 2 == 0 else 4.0
for b in (0, 3):
    fock[b][b + 1] = fock[b + 1][b] = 0.25
    fock[b + 1][b + 2] = fock[b + 2][b + 1] = -0.15

density, diag = vm.solve_sp2_dense(fock, offsets, n_occ=3, tau=1e-10, max_iter=40, diff_tol=1e-10, trace_tol=1e-10)
print("converged:", diag["converged"], "iters:", diag["iterations"], "trace:", diag["final_trace"])
```

### 5. High-Precision Hyperbolic Geometry (`PoincarePoint64`) & `v0.2.2` Conventions

```python
import versorc_math as vm

u = vm.PoincarePoint64([1.0 - 1.0e-10, 0.0])
v = vm.PoincarePoint64([0.0, 0.35])
print("d_hyp_f64:", round(u.geodesic_distance(v), 5), "mobius_norm:", round(u.mobius_add(v).norm(), 12))

# Continuous Cayley-Klein limit at tau = 0 matches lambda_0 = 2.0.
print("d_euc_ck:", vm.CayleyKleinSpace.euclidean().distance([0.1, 0.0, 0.0], [0.2, 0.0, 0.0]))

# Plane z = +3 has normal [0, 0, 1] and d = +3.0 (n . x - d = 0).
circle = vm.CgaCircle.from_sphere_plane(vm.CgaSphere(0.0, 0.0, 0.0, 5.0), [0.0, 0.0, 1.0], 3.0)
print("circle_center:", circle.center, "circle_radius:", circle.radius)
```

### 6. Interactive Discovery & Self-Audit

```python
import versorc_math as vm

vm.catalog(section="gpu")  # sections: gpu, ga, pga, cga, sta, hyperbolic, quant, buffers
report = vm.audit.run_gpu_audit(backends="available", reference="cpu", print_report=False)
print("audit_passed:", report.passed, "failed:", report.to_dict()["failed_checks"])
```

Run the CLI audit directly via `python -m versorc_math.audit --backends all --save-baseline base.json`.

### 7. Statistical Manifolds, 2D Curvature Grids & Latent Geometry (`v0.2.5`)

```python
import versorc_math as vm
from versorc_math import stat_manifold as sm, manifold_grid as mg, latent_geometry as lg

# Checked exact Quire reduction returning (value, meta_flags)
val, flags = vm.VrcQuire64.sum_f64_exact_checked([1e20, 1.0, -1e20])
assert val == 1.0 and flags == 0

# Auto-scaled Fisher-Rao moments (prescaled inside VrcQuire64) & 2D grid curvature
mu, sigma = sm.exact_moments_auto_scaled([4.58e-24, 9.16e-24, 1.374e-23], ddof=1)
grid = mg.ManifoldGrid2D([[float((r - 1) ** 2 + (c - 1) ** 2) for c in range(3)] for r in range(3)])
curv = grid.gaussian_and_mean_curvature()
print(f"mu={mu:.3e} sigma={sigma:.3e} K(1,1)={curv['gaussian_k'][1, 1]:.3f}")
```

## Common Conventions & Pitfalls

- **Input dtype & contiguity:** GPU dispatchers expect C-contiguous `float32` buffers (`np.asarray(x, dtype=np.float32)`). Strided slices (e.g. `x[::2]`) or `float64` arrays trigger a copy or type error.
- **No buffer aliasing:** Output `DeviceBufferF32` handles must be distinct from input handles in the same `dispatch_*_device` call (`ValueError` otherwise).
- **CPU vs. GPU crossover:** Single unchained calls below ~32k-64k elements are often faster on CPU due to PCIe transfer overhead; batch consecutive ops via `DeviceBufferF32` (`synchronize=False` + final `sync()`/`download()`).
- **`to_klein()` near the boundary:** Because `1 - ||k|| ~ (1 - ||u||)^2 / 2`, Klein coordinates lose precision faster than Poincaré coordinates above `||u|| = 1 - 1e-6` in `f64`. Keep boundary-critical distance and Möbius ops in `PoincarePoint64`.
- **Fallback guard:** Pass `strict=True` (raises `RuntimeError`) or `warn_on_fallback=True` (emits `UserWarning`, default) to `UniversalComputeContext.init("auto", ...)`.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-math/blob/main/LICENSE).
