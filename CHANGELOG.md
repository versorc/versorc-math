# Changelog

All notable changes to `versorc-math` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

## [0.2.6] - 2027-01-01 *(Merged on `main` via PR #16; pending tag `v0.2.6`)*

Merged on `main` at `cde7302` (pending tag `v0.2.6`, `crates.io`, and PyPI publication).

### Added
- **Orthogonal Procrustes alignment (`fdab590`):** Pure-Rust `f64` Jacobi-SVD solvers `latent_geometry::orthogonal_procrustes` and `orthogonal_procrustes_from_cross_cov` supporting `O(d)`, `SO(d)` (`proper_rotation = true`), and rectangular dimensions, plus `.to_householder_chain()` factorization and PyO3 bindings.
- **Coverage-guarded Affine Ridge aligner (`49a32f3`):** Pure-Rust `f64` `latent_geometry::affine_ridge_align` (and `AffineRidgeResult`) using centered Cholesky normal equations, regularized Mahalanobis^2 coverage auditing (`DEFAULT_MAX_MAHALOBIS_RATIO = 3.0`), condition-number checks, and automatic fallback to `orthogonal_procrustes` (`"ood_coverage_exceeded"` / `"ill_conditioned"`). Exposed in Python with `.pyi` stubs and `catalog.py`.
- **Deployable spectral fields (`fdab590`):** New `spectral_field` module with `WalshSpectralField64`, `DctSpectralField2D`, `select_interp_mode(delta_rel, threshold=0.25)`, and antiparallel safeguard in `polar_geodesic` interpolation.
- **Exact `VrcQuire64` isometry error (`fdab590`):** `latent_geometry::pairwise_isometry_error_exact` and `pairwise_isometry_error_with_base_exp` computing 448-bit Frobenius distance distortion `||D_orig - D_desp||_F / ||D_orig||_F` with checked `meta` flags.
- **Slang AOT GPU kernel #15 (`fdab590`):** Added `shaders/slang/spectral_align_batch.slang` (compiled to SPIR-V 1.3, CUDA PTX, and NVRTC fallback) and `dispatch_spectral_align_batch` / `*_device` across CPU, Vulkan, and CUDA for `walsh_deploy` (`op_code = 0`), `dct2_deploy` (`1`), `procrustes_apply` (`2`), and `isometry_partials` (`3`). Added `SlangKernelId::SpectralAlignBatch` to the NVRTC fallback compile test in `tests/test_universal_gpu.rs`.

### Performance
- **Vectorized `E8-DP4A` CPU kernel (`19ee8c3`):** Added internal 4-row register-blocked AVX2+FMA+F16C helpers (`dot_e8_group64_avx2`, `dot_row_e8_prepared_avx2`, `matvec_e8_prepared_avx2_fma_f16c`) in `src/quantization/e8_dp4a.rs`, automatically dispatched by public `dot_row_e8_dp4a_prepared`, `matvec_e8_dp4a_prepared`, and `matvec_e8_dp4a_bytes_prerotated` (`4.35x` CPU speedup on `7168 x 2048`: `5.3555 ms / 2.3 GB/s -> 1.2325 ms / 10.0 GB/s`; directly speeds up downstream `versorc-moe` Tier-2 CPU execution).

### Changed
- **Symmetric 2-bit `E8-DP4A` refinement (`49a32f3`):** Removed the single-coset `D_8 + 1/2` even-sum parity restriction inside `src/quantization/e8_dp4a.rs::project_to_d8_box`, keeping the bit-identical 36-byte zero-LUT `swar_unpack_e8_i8x4` DP4A format over symmetric levels `{-3, -1, +1, +3}` (`-6.55%` MSE and `-0.074 KL` prose across 20 stacked Granite-1B layers). Improves `E8Dp4aPair128::pack_128_refined`, `latent_geometry::rate_distortion_profile` (Rust + Python), and downstream `versorc-moe` `.vrc` compilation. Exact Conway-Sloane `E8` (`src/lattice/e8.rs`), `quant_lattice_batch.slang` GPU, `Clifford3Bit*`, `Clifford4Dp4aPair128`, `TurboQuantBlock64`, `KvQ8Block64`, `sp2`, and the remaining Slang kernels are unchanged.
- **CI hygiene, formatting, and clippy fixes:** Formatted 8 Rust source/test files with `rustfmt`; resolved `clippy::needless_range_loop` and `clippy::type_complexity` in `src/latent_geometry.rs::thin_svd_jacobi_tall` (introducing `type JacobiThinSvdResult`).
- **Documentation & metadata consolidation:** Bumped package metadata to `0.2.6` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `CITATION.cff`, `.zenodo.json`, `python/versorc_math/__init__.py`), aligned Slang AOT counts (`14 -> 15`) across manifests and READMEs, repaired the broken Markdown table in `README_CRATES.md`, documented the explicit CPU-only vs. GPU (`Slang AOT`) coverage matrix (including that `spectral_align_batch.slang` supports `linear`/`polar` interpolation on GPU, not `poincare_geodesic`), updated `explanations/{README,04,07,11}.md`, and added this `CHANGELOG.md`.

### Security
- **Upgraded `pyo3` (`0.26.0 -> 0.29.3`):** Resolves Dependabot advisories `GHSA-36hh-v3qg-5jq4` (high) and `GHSA-chgr-c6px-7xpp` (medium) — neither vulnerable API (`PyList`/`PyTuple` `nth`/`nth_back`, `PyCFunction::new_closure`) was called in `src/python/` — and adds explicit `from_py_object` on the 32 `Clone` `#[pyclass]` structs for clean `pyo3 0.29` compilation (`indoc`, `memoffset`, and `unindent` dropped transitively from `Cargo.lock`).

### Known Scope Notes
- `docs/reports/versorc_math_canonical_report.html` and `examples/plots/v0_2_5/fig1..fig7` remain the archived `v0.2.5` (14-kernel) visual benchmark snapshot. Kernel #15 (`spectral_align_batch`) is parity-tested across CPU/Vulkan/CUDA (`test_spectral_align_canonical`), without an updated HTML benchmark figure in `v0.2.6`.

---

## [0.2.5] - 2026-12-29 *(Tag `v0.2.5` @ `705aa06`; post-tag docs/CI @ `cafb494`, `c7d7eae`)*

### Added
- **`stat_manifold` (`df059d4`, `bf5731c`):** Exact power-of-two prescaled `VrcQuire64` moments (`exact_moments_auto_scaled`), `GaussianManifoldPoint64`, `FisherTrajectory64`, `changepoint_disjoint`, `CauchyManifoldPoint64`, `ExponentialManifold1D`, `DiagGaussianManifold64`, `product_manifold_distance`, and checked boundary constructors.
- **`manifold_grid` (`df059d4`, `705aa06`):** NaN-masked 2D discrete derivatives (`is_interior_stencil`), Monge-patch `K` and `H` curvature, `pullback_metric_2d`, spectral `condition_numbers` and `regularized_inverse`, Elder-rule 0D persistent homology (`persistence_0d_sublevel/superlevel`, 4/8-conn), `betti0_curve_1d`, steepest-descent paths with `FlowTermination`, and 8-neighbor basins.
- **`latent_geometry` (`df059d4`, `bf5731c`):** Scale-invariant `effective_rank_from_activations` (exact Jacobi `min(N, D) <= 256`, Randomized SVD above), `fast_spectral_ranks`, unbiased `HSIC_1` `linear_cka_unbiased`, PSD-checked `bures_wasserstein_distance_sq`, `rate_distortion_profile`, `intrinsic_dim_twonn`, `analyze_layer_attractors`, and `gromov_delta_hyperbolicity`.
- **Checked `VrcQuire64` APIs & `PoincarePoint64` maps (`df059d4`, `34f51bb`):** `dot_f32_exact_checked` and `sum_f64_exact_checked` returning `(value, meta_flags)`, plus Riemannian `exp_map`, `log_map`, `geodesic_arc`, and `karcher_mean_with_report`.
- **Slang AOT GPU kernels #13 and #14 (`705aa06`):** `manifold_grid_batch` (`curvature_kh`, `pullback_2d`, `pullback_spectral`) and `stat_latent_batch` (`fisher_rao_gaussian_pair`, `fisher_rao_cauchy_pair`, `pairwise_l2`).
- **Python bindings & CLI (`d830f14`, `705aa06`):** Zero-copy `VersorBufferF64`, `QuirePrecisionError`, PEP 561 zero-drift stubs, `versorc_math.workflows`, and the `versorc-math` CLI (`series`, `fields`, `representations`, `precondition`, `schemas`, `catalog`, `audit`).
- **Visual showcase & CI gates (`cafb494`, `c7d7eae`):** Offline HTML report (`docs/reports/versorc_math_canonical_report.html`, Figures 1-7), GPU benchmark tables, and keeping packaged `.crate` artifacts under `target/package/`.

---

## [0.2.2] - 2026-12-21 *(Tag `v0.2.2` @ `4fdb73d`; post-tag docs @ `d7dc953`, `ad15a3d`)*

### Added
- **Universal Slang AOT GPU layer (`63736c3`, `904f224`, `4fdb73d`):** Unified 12 single-source Slang AOT kernels (Vulkan SPIR-V 1.3, CUDA PTX SM 7.5+, NVRTC fallback, CPU-SIMD fallback) under `UniversalComputeContext` and persistent `DeviceBufferF32` (`SmartCudaBuffer` / `VulkanRawBuffer`, `__cuda_array_interface__` on CUDA-resident buffers).
- **Zero-copy PEP 3118 & Python polish (`904f224`, `4fdb73d`):** 36 Python root symbols, PEP 561 stubs, `catalog`, `audit`, fallback warnings (`strict=True` / `warn_on_fallback=True`), and split `README_CRATES.md` / `README_PYPI.md`.
- **`PoincarePoint64` & geometry fixes (`4fdb73d`):** High-precision `f64` Poincaré ball arithmetic (factored `1 - ||u||^2`), continuous `CayleyKleinSpace::geodesic_distance` across `|tau| = 1e-7`, and consistent `CgaCircle::from_sphere_plane_intersection` sign convention.
- **Release automation (`b1e69d5`):** `crates.io` OIDC / token fail-loud auth and grouped Dependabot PRs.

---

## [0.2.1] - 2026-12-15 *(Tag `v0.2.1` @ `f3e9bf4`)*

### Added
- **O(N) BCSR Niklasson SP2 (`41363ec`, `c8e1bd0`, `1f6844c`):** Block-sparse Gustavson SpGEMM (AVX2/FMA `*_auto`) and Gershgorin-rescaled SP2 spectral purification (`11.10x` vs `faer` at `4,506` orbitals).
- **Quantum chemistry rotor basis (`1e526fd`, `59cccba`):** Zero-trig `Cl3Rotor` and `CgaSphere64`, eliminating antiparallel `1 + u_z` cancellation.
- **LLM quantization & YaRN RoPE (`ac6a3e3`, `ff0001d`, `e062f42`, `4cfc52e`):** `E8Dp4aPair128` (2.25 bpw), `TurboQuantBlock64` (4.50 bpw), `KvQ8Block64` (8.50 bpw), YaRN frequency scaling / partial-NeoX RoPE in `PlanarSpinorBank`, and `VrcQuire64::{dot_f32_exact, sum_f64_exact}`.
- **Audits & security baseline (`cba605d`, `f3e9bf4`):** 256-bit `dashu-float` domain-boundary audits (`test_rotor_audit`, `test_poincare_boundary_audit`, `test_mathematical_domain_audit`), Poincaré NaN fix, `SECURITY.md`, and `examples/release_showcase.rs`.

---

## [0.2.0] - 2026-11-28 *(Tag `v0.2.0` @ `8914806`)*

### Added
- 64-byte DOP kernel family (`VrcLine64`, `VrcBlock64`, `VrcQuire64` 448-bit super-accumulator), quantization upgrades, and empirical IEEE 754 falsification benchmarks (`8914806`).

---

## [0.1.2] - 2026-11-13 *(Tag `v0.1.2` @ `652e0ac`)*

### Changed & Added
- Hardened geometric algebras, SIMD/Vulkan backends, and zero-dependency PyO3 bindings (`47f9fad`).
- Added automated GitHub Release, `crates.io`, and PyPI wheel build workflows (`6148511`, `ed4cfe1`, `652e0ac`).

---

## [0.1.1] - 2026-11-12 *(Tag `v0.1.1` @ `00e9c58`)*

### Added & Fixed
- Implemented all 15 GA operators in Vulkan compute with DOP batch kernels and differential tests (`bac682b`).
- Hardened Vulkan RAII cleanup, fixed stride handling, and expanded validation with literature fixtures (`8e987cd`).

---

## [0.1.0] - 2026-11-11 *(Initial preparation @ `c346c2e`..`e436eff`, untagged)*

### Added
- Initial `versorc-math` crate with Clifford algebras (`Cl(2,0)`, `Cl(3,0)`, `Cl*(3,0,1)` PGA, `Cl(4,1)` CGA, `Cl(1,3)` STA), versors, `E8` lattice, Poincaré ball, Vulkan compute foundation, PyO3 bindings, Apache-2.0 license, Zenodo DOI `10.5281/zenodo.24153329`, and `explanations/` documentation chapters.
