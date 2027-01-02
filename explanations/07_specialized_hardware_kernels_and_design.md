# Specialized Hardware Kernels and Microarchitectural Design

**Repository Module:** `src/kernels/`  
**Active Implementations:**
- [`src/kernels/clifford_3bit_avx2.rs`](../src/kernels/clifford_3bit_avx2.rs): 3-bit SIMD AVX2 microkernel with `vpermps` + `vpsrlvd`.
- [`shaders/slang/`](../shaders/slang/): Single-source Slang AOT compute shaders compiled to SPIR-V 1.3 (`shaders/*.spv`), CUDA PTX (`shaders/ptx/*.ptx`), and NVRTC fallback bodies (`shaders/ptx/*.kernel.cu`).

---

## 1. Motivation and Microarchitectural Diagnosis

During initial risk auditing, a naive scalar loop for 3-bit unpacking took **10,829 µs** (over 5.5× slower than the initial `VrcAsym64` baseline at **1,934 µs**) due to the ALU instruction overhead of serial bit-shifts and scalar conversions.

To eliminate this bottleneck for 3-bit geometric quantization, the specialized [`src/kernels/`](../src/kernels/) module was designed according to three Data-Oriented Design (DOD) principles:
1. **Parallel SIMD Extraction**: Unpack 8 3-bit codes simultaneously in a single 256-bit AVX2 register without scalar branching.
2. **Single-Cycle Centroid Reconstruction via `vpermps`**: Map the 8 combinatorial states $\{-c_3 \dots +c_3\}$ directly into a 256-bit register table, eliminating sign-magnitude conditional branches and runtime conversions.
3. **Fused Multiply-Add (FMA) with Hoisted Scaling**: Accumulate dot products directly across vector registers and apply the BF16 block scale once per 16 weights.

---

## 2. AVX2 Instruction Pipeline (`vpermps`)

### 2.1 The 8-State Lookup Strategy
Each 3-bit quantized weight consists of 1 sign bit $s \in \{0, 1\}$ and 2 Lloyd-Max magnitude bits $m \in \{0, 1, 2, 3\}$.
The resulting 3-bit index is:
$$k = (s \ll 2) \mid m \in [0 \dots 7]$$

An AVX2 register `table` is constructed with the 8 exact centroids:
```rust
let table = _mm256_setr_ps(
    +c0, +c1, +c2, +c3, // Indices 0..3: Positive values (s = 0)
    -c0, -c1, -c2, -c3, // Indices 4..7: Negative values (s = 1)
);
```
**The packed 3-bit code serves natively as the permutation index for `vpermps`**. No sign masking or conditional instructions are needed.

### 2.2 Extraction and Permutation in 6 Instructions
For an 8-weight block (24 bits inside `word.0`):

1. **Broadcast (`vpbroadcastd`)**: Clones the 24 bits across all 8 32-bit lanes of an AVX2 register.
2. **Variable Shift (`vpsrlvd`)**: Shifts each lane $i \in [0 \dots 7]$ by $i \times 3$ bits using the precomputed vector `[0, 3, 6, 9, 12, 15, 18, 21]`.
3. **Bitwise AND (`vpand`)**: Applies `& 0x07` to isolate the 3-bit index in each lane.
4. **Centroid Permutation (`vpermps`)**: `_mm256_permutevar8x32_ps(table, indices)` extracts all 8 reconstructed floating-point values in **a single clock cycle**.
5. **Fused Multiply-Add (`vfmadd231ps`)**: Loads 8 floating-point activation values from $x$ and accumulates using FMA.

---

## 3. Empirical Silicon Benchmark (x86_64 AVX2 / DDR5)

Single-threaded `--release` evaluation across a **$1408 \times 2048$ (2,883,584 weights)** MoE expert projection layer (50-iteration mean latency on `x86_64` AVX2 + FMA via `cargo test --release --test test_risk_audit_silicon -- --nocapture`, matching the table in [`README.md`](../README.md)):

```text
================================================================================================
 SILICON COMPARATIVE BENCHMARK (MoE Matrix 1408 x 2048, single-threaded --release)
================================================================================================
 Implementation / Codec           Footprint   Latency      Throughput    Speedup vs FP32  Cosine
------------------------------------------------------------------------------------------------
 Dense FP32 (32-bit baseline)     11.00 MiB   1,807.6 µs   3.19 GFLOPS   1.00x            1.00000
 VrcAsym64 (4.50 bpw)              1.55 MiB   1,308.2 µs   4.41 GFLOPS   1.38x            0.99929
 Clifford3Bit (4.00 bpw, Scalar)   1.38 MiB   1,844.2 µs   3.13 GFLOPS   0.98x            0.99620
 Clifford3Bit (4.00 bpw, AVX2)     1.38 MiB     279.9 µs  20.61 GFLOPS   6.46x            0.99620
================================================================================================
 AVX2 vpermps kernel gain: 6.46x vs Dense FP32 and 6.59x vs optimized Scalar 3-bit unpacking.
 (Initial naive scalar unpacking prior to optimization measured 10,829 µs; current numbers reflect
 the release table reported in README.md.)
================================================================================================
```

---

## 4. Kernel Usage in High-Performance Runtimes

All SIMD kernels expose safe runtime-dispatched `*_auto` entrypoints (backed by `cpu_supports_avx2()` / `cpu_supports_avx2_fma()`) that automatically use AVX2 + FMA when present and fall back cleanly to scalar arithmetic on non-AVX2 x86_64, ARM, or WASM hosts:

```rust
use versorc_math::kernels::matvec_clifford_3bit_auto;
use versorc_math::versor::DyadicWalshVersor;

// During runtime expert layer evaluation:
let versor = DyadicWalshVersor::new(cols, 42);

// Evaluates y = W * x directly over 64-byte L1 cache lines
// Performs single activation rotation and runtime-dispatched AVX2/scalar kernel
matvec_clifford_3bit_auto(
    &expert_cache_lines, // &[Clifford3BitCacheLine64]
    1408,                // rows
    2048,                // cols
    &activation_x,       // &[f32]
    &mut output_y,       // &mut [f32]
    &versor,
);
```

---

## 5. `E8-DP4A` 4-Row AVX2 + FMA + F16C Kernel (`19ee8c3` + `49a32f3`)

Commit `19ee8c3` added internal vectorized CPU helpers (`dot_e8_group64_avx2`, `dot_row_e8_prepared_avx2`, and 4-row register-blocked `matvec_e8_prepared_avx2_fma_f16c`) in [`src/quantization/e8_dp4a.rs`](../src/quantization/e8_dp4a.rs) — automatically dispatched by public `dot_row_e8_dp4a_prepared`, `matvec_e8_dp4a_prepared`, and `matvec_e8_dp4a_bytes_prerotated` — using `_mm256_maddubs_epi16` on unsigned 2-bit codes $u \in \{0, 1, 2, 3\}$ with `3 * (q8_sum_x8 >> 3)` bias subtraction, `vcvtph2ps`, and software prefetching at 4 pairs. Commit `49a32f3` subsequently removed the single-coset `D_8 + 1/2` even-sum parity restriction in `project_to_d8_box`, retaining the identical 36-byte wire format and `{-3, -1, +1, +3}` zero-LUT DP4A unpacking (benefiting `latent_geometry::rate_distortion_profile` and downstream `versorc-moe` Tier-2 CPU / `.vrc` compilation; `src/lattice/e8.rs` and GPU `quant_lattice_batch.slang` remain unchanged).

- **Measured CPU Tier-2 gain** (`7168 × 2048` SwiGLU expert, `11.81 MiB` in `E8-DP4A`, persistent 8-thread pool, `AMD Ryzen 7 6800H`):
  - Full `E8-DP4A`: `5.3555 ms` (`2.3 GB/s` scalar) → **`1.2325 ms` (`10.0 GB/s`, `4.35×` speedup)**, overtaking CPU `C4-DP4A` (`1.5457 ms`, `15.1 GB/s`).
  - `LowRank-E8(k=512)`: `2.3894 ms` → **`0.7739 ms` (`3.09×` speedup)**.
- **Parity:** `test_e8_dp4a_avx2_matches_scalar_reference` passes (`28/28` crate unit tests), and cross-device parity against Vulkan iGPU and CUDA dGPU holds at `max_abs = 2.98e-8` (`Q8PACK max_scale_err = 0.00e0`, `max_i8_diff = 0`).
- **Release status:** Included in the local `v0.2.6` release preparation on `main` (pending `git push` and tag; see [Chapter 11](11_two_horizon_roadmap_and_e8_spectral_findings.md) and [`CHANGELOG.md`](../CHANGELOG.md)).

---

## 6. Slang AOT GPU Kernel Scope (`15` Kernels) vs. CPU-Only Modules

All **15** single-source Slang kernels in [`shaders/slang/`](../shaders/slang/) compile ahead-of-time to Vulkan SPIR-V 1.3 (`shaders/*.spv`), CUDA PTX (`shaders/ptx/*.ptx`), and NVRTC fallback bodies (`shaders/ptx/*.kernel.cu`):

- **GPU-accelerated (`15` kernels):** `vec_add`, `silu_mul`, `rope`, `rmsnorm`, `pga_transform`, `cga_transform`, `ga_cl3_batch`, `cl2_batch`, `poincare_mobius_batch`, `quat_batch`, `sta_batch`, `quant_lattice_batch` (`project_to_e8`, `project_to_d8`, `fwht8`), `manifold_grid_batch` (`curvature_kh`, `pullback_2d`, `pullback_spectral`), `stat_latent_batch` (`fisher_rao_gaussian_pair`, `fisher_rao_cauchy_pair`, `pairwise_l2`), and `spectral_align_batch` (`op_code 0..=3`: `walsh_deploy`, `dct2_deploy`, `procrustes_apply`, `isometry_partials`).
- **CPU-only boundaries:** `spectral_align_batch.slang` implements `interp_mode = 0` (`linear`) and `1` (`polar`) only (`poincare_geodesic` remains CPU-only). Alignment solvers (`orthogonal_procrustes`, `affine_ridge_align`, `.to_householder_chain()`), exact `VrcQuire64` reductions, `sp2` BCSR purification, 0D persistent homology / `betti0_curve_1d`, `effective_rank_*` / `linear_cka_unbiased` / `bures_wasserstein_distance_sq` / `intrinsic_dim_twonn` / `gromov_delta_hyperbolicity` / `analyze_layer_attractors`, `DyadicWalshVersor`, `eisenstein` (`A3`), `turboquant`, `clifford_3bit*`, `clifford_4bit_dp4a`, and `e8_dp4a` run on CPU in `versorc-math`.
