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

Pure-Rust **Clifford Geometric Algebra**, **64-byte DOP Versor Kernels (`VrcLine64` / `VrcBlock64` / `VrcQuire64`)**, **branchless `Cl3Rotor` & `CgaSphere64` primitives**, **O(N) BCSR Niklasson SP2 spectral purification**, **geometric quantization**, and an opt-in **Universal GPU (`Slang AOT`: Vulkan SPIR-V 1.3 + CUDA PTX/NVRTC + CPU SIMD fallback)** layer. Zero required runtime dependencies.

## Overview & Design Scope

`versorc-math` is built as a low-level, zero-dependency mathematical core (`edition 2021`, MSRV `1.87`) designed to embed cleanly inside simulation engines, quantum chemistry codes, robotics stacks, and LLM inference runtimes:

- **Predictable layout & safe SIMD:** Cache-line aligned `#[repr(C, align(64))]` SoA types (`VrcLine64`, `VrcBlock64`, `VrcQuire64`, `AlignedVec64`) paired with runtime-dispatched AVX2/FMA `*_auto` wrappers and portable scalar fallbacks.
- **Audited numerical scope:** Verified against 256-bit `dashu-float` oracles (`--features audit` for `Cl3Rotor` and `PoincarePoint` / `PoincarePoint64`), `faer` symmetric EVD (`sp2`: `11.10x` speedup at `4,506` orbitals with default `tau = 1e-9`), and IEEE 754 baselines (`glam` / `nalgebra` / `wide`).
- **Explicit boundaries:** `sp2` currently targets gapped/insulating systems (`converged = false` without `NaN` on exact zero-gap degeneracy); live GPU parity runs on local Vulkan/CUDA hardware while CI checks SPIR-V 1.3/Vulkan 1.1 validation, PTX/NVRTC artifacts, and cross-platform compilation.

- **Full architecture, visual gallery, literature, and benchmarks:** [GitHub Repository](https://github.com/versorc/versorc-math)
- **Python bindings & recipes:** [PyPI (`versorc-math`)](https://pypi.org/project/versorc-math/) · [README_PYPI.md](https://github.com/versorc/versorc-math/blob/main/README_PYPI.md)

## Installation & Feature Flags

```toml
[dependencies]
versorc-math = "0.2.5"
```

| Feature | Optional Crates | Capability |
| :--- | :--- | :--- |
| *(default)* | none | Pure-Rust CPU + runtime-dispatched AVX2/FMA (`*_auto`), `Cl3`, `Cl2`, `PgaMotor`, `Cga*`, `CgaSphere64`, `Sta*`, `PoincarePoint`, `PoincarePoint64`, `CayleyKleinSpace`, `Cl3Rotor`, `VrcLine64`/`Block64`/`Quire64`, `sp2`, quantization, `E8`/`A3` lattices |
| `vulkan` | `ash`, `bytemuck` | Embedded Slang AOT SPIR-V 1.3+ shaders (12 kernels), `GpuComputeContext`, persistent `VulkanRawBuffer` (`DEVICE_LOCAL` / UMA) with command-buffer batching |
| `cuda` | `cudarc`, `bytemuck` | Embedded Slang AOT PTX + NVRTC fallback, `SmartCudaBuffer`, pinned async DMA, cuBLAS `f64` |
| `gpu-universal` | `vulkan`, `cuda` | Unified `UniversalComputeContext` (auto-selects CUDA -> Vulkan -> CPU-SIMD) |
| `bytemuck` | `bytemuck` | Zero-copy `Pod` / `Zeroable` casts on push-constant and buffer types |
| `serde` | `serde` | `Serialize` / `Deserialize` derives + JSON `null <-> f32::NAN` helpers |
| `python` | `pyo3` | Native PEP 3118 Python extension module (`maturin`) |
| `audit` | `dashu-base`, `dashu-float`, `rand_chacha`, `rand_core` | 256-bit reference oracle audits (`Cl3Rotor`, `PoincarePoint`/`PoincarePoint64`, universal GPU mirror) |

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

### 2. 64-Byte Fixed-Point Clifford Kernels & Exact Reductions

```rust
use versorc_math::prelude::*;

let quats = [[0.70710677_f32, 0.0, 0.0, 0.70710677]; 8];
let vecs = [[1.0_f32, 0.0, 0.0]; 8];
let out = VrcRotor3DBatch8::from_quats_f32(&quats)
    .sandwich_vec3_auto(&VrcVec3Batch8::from_vecs_f32(&vecs))
    .to_vecs_f32();

// 448-bit exact two's-complement super-accumulator (order-independent, cancellation-free)
let exact = VrcQuire64::sum_f64_exact(&[1.0e20, 1.0, -1.0e20]);
assert_eq!(exact, 1.0);
assert!(out[0][1] > 0.99);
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

### 4. High-Precision Hyperbolic Geometry (`PoincarePoint64`), `v0.2.2` Conventions & `v0.2.5` Modules

- `PoincarePoint64` uses factored `(1.0 - ||u||) * (1.0 + ||u||)`, `2.0 * asinh(...)`, `exp_map`/`log_map`, `geodesic_arc`, and `karcher_mean_with_report` (`rel = 0.00e0` up to `||u|| = 1 - 10^-12`).
- `stat_manifold`: Fisher-Rao univariate/diagonal Gaussian, Cauchy, and Exponential manifolds with `exact_moments_auto_scaled` (`VrcQuire64` binary prescaling at `base_exp = -224`), `changepoint_disjoint`, and checked boundary constructors.
- `manifold_grid`: NaN-masked 2D discrete derivatives (`is_interior_stencil`), Monge-patch `K`/`H` curvature, `pullback_metric_2d`, and steepest-descent basins with `FlowTermination`.
- `latent_geometry`: Scale-invariant Jacobi EVD / RSVD, `fast_spectral_ranks`, `linear_cka_unbiased`, PSD-checked `bures_wasserstein_distance_sq`, `rate_distortion_profile`, `intrinsic_dim_twonn`, and `analyze_layer_attractors`.
- `VrcQuire64::dot_f32_exact_checked` / `sum_f64_exact_checked` return `(f64, u8)` to expose `VRC_META_PRECISION_DROP` and `VRC_META_SATURATED`.
- `CayleyKleinSpace::geodesic_distance` is continuous across `|tau| = 1e-7` (matching `conformal_factor(0) == 2.0`).
- `CgaCircle::from_sphere_plane_intersection` obeys `n . x - d = 0` consistently with `CgaPlane::plane` and Lorentzian `inner_product`.

### 5. Universal GPU Dispatch (`--features gpu-universal`)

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

## Verification Commands

```bash
cargo test --locked --release --no-default-features
cargo test --locked --release --features audit --test test_rotor_audit --test test_poincare_boundary_audit -- --nocapture
cargo test --locked --release --features audit,gpu-universal --test test_gpu_audit -- --nocapture
cargo test --locked --release --test test_sp2_audit -- --nocapture
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-math/blob/main/LICENSE).
