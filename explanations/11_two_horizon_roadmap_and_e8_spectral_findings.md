# Chapter 11: Two-Horizon Roadmap, `E8-DP4A` Coset Audit & Spectral Distillation Findings

> **Status:** Active Roadmap & Empirical Audit Record (`v0.2.6` local release prep on `main`, pending `git push` and tag; see [`CHANGELOG.md`](../CHANGELOG.md)).
> **Scope:** Consolidates verified silicon and distillation evidence driving the short-term (`1–4 weeks`) and long-term (`1–6+ months`) engineering roadmap for **`versorc-math`**, separating what is **already implemented**, what is **validated empirically**, and what remains **planned** or **failed a quality gate**.

---

## 1. Empirical Baseline Driving the Roadmap

All measurements below were collected on consumer hardware (`AMD Ryzen 7 6800H`, `NVIDIA RTX 4050 Laptop 6 GB`, `AMD Radeon 680M iGPU`, `16 GB DDR5`, `KIOXIA KBG60ZNV512G NVMe`, Ubuntu Linux):

### 1.1 `E8-DP4A` Vectorized CPU Kernel (`fa0d871`)
Commit `fa0d871` added a 4-row register-blocked AVX2+FMA+F16C path (`dot_e8_group64_avx2`, `dot_row_e8_prepared_avx2`, `matvec_e8_prepared_avx2_fma_f16c`) to [`src/quantization/e8_dp4a.rs`](../src/quantization/e8_dp4a.rs):
- On a frontier SwiGLU expert shape (`7168 × 2048`, `44.04M` weights = `11.81 MiB` in `E8-DP4A`, `8`-thread CPU pool):
  - Scalar `E8-DP4A`: `5.3555 ms` (`2.3 GB/s`)
  - **AVX2+FMA+F16C `E8-DP4A`**: **`1.2325 ms` (`10.0 GB/s`, `4.35×` speedup)** — faster on CPU than `C4-DP4A` (`1.5457 ms`, `15.1 GB/s`).
  - `LowRank-E8(k=512)`: `2.3894 ms` → **`0.7739 ms` (`3.09×` speedup)**.
- Exact CPU/iGPU/dGPU parity verified (`max_abs cpu-igpu = 2.98e-8`, `igpu-dgpu = 0.00e0`, `Q8PACK max_scale_err = 0.00e0`, `max_i8_diff = 0`).
- `cargo test --lib`: `28/28` passed (including `test_e8_dp4a_avx2_matches_scalar_reference`).

### 1.2 `E8-DP4A` Single-Coset Parity Penalty Audit
While `E8 = D_8 ∪ (D_8 + 1/2·1)` gives Conway–Sloane packing gain in unbounded space via the **union of both cosets**, [`src/quantization/e8_dp4a.rs`](../src/quantization/e8_dp4a.rs) packs 2 bits per coordinate (`4` levels) into a **single shifted coset** (`D_8 + 1/2·1`, enforced by `project_to_d8_box` inside `[-2, 1]^8`), which forbids half of the `4^8 = 65,536` representable states without a coset-select bit:

| Distribution / Tensor | Unconstrained 2-bit `{-3,-1,+1,+3}` (`rel_L2` / `cos`) | Single-coset `D_8 + 1/2` (`rel_L2` / `cos`) | Penalty |
| :--- | ---: | ---: | ---: |
| Standard normal `N(0,1)^8` (`50,000` vectors) | `0.344756` / — | `0.355885` / — | `+3.23% rel_L2` (`+6.56% MSE`) |
| Granite-1B distilled `0.vg_proj` (real packed check) | `0.336797` / `0.941577` | `0.347749` / `0.937591` | `+3.25% rel_L2` (`+6.61% MSE`) |
| Stacked 20-layer KL drift (`L04..L23`, `prose` / `ext_ood`) | `1.43328` / `1.43582` *(H_128 fake-quant)* | `1.82435` / `1.91518` *(Walsh-1024 real `E8`)* | `+0.391` / `+0.479 KL` |

By contrast, **`Clifford4-DP4A` (`4.25 bpw`)** with real `DyadicWalshVersor(d=1024)` lowered excess kurtosis from `1.2196 → -0.0133`, achieved `rel_L2 = 0.096127` (`cos = 0.995370`), and **outperformed** `H_128` fake-quant on all four held-out splits (`prose KL 1.12847 vs 1.13670`, only `+0.0262 KL` above FP32).

### 1.3 End-to-End KL Distillation Pilot & 12M Scaling (`Granite-3.1-1B-A400M`)
Replacing `L04..L23` MoE experts (`640` experts; `L00..L03`, all `24` attentions, embeddings, and tied LM head frozen — exact frozen floor `266.50 MiB` out of `776.50 MiB`) with native `O(k·D)` `BottleneckSwiGLU(k=64)` (`126.53M` trainable params):

| Variant / Step | `.vrc` exact (`C4` / `E8`) | `prose` KL / T1 / PPL (`9.41`) | `code` KL / T1 / T5 | `math` KL / T1 / T5 | `ext_ood` KL / T1 / PPL (`3.94`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Epoch 0 warm-start (`swiglu k=64`) | — | `2.9624` / `28.7%` / `150.49` | — | — | `2.9658` / `33.2%` / `85.21` |
| `2M` tok pilot (`AdamW, lr=5e-4`) | `330.25` / `300.25 MiB` | `1.2284` / `53.8%` / `29.97` | `0.6231` / `75.2%` / `92.3%` | `0.4941` / `78.9%` / `95.6%` | `1.2288` / `61.3%` / `14.46` |
| `12M` tok pre-quant (`AdamW, lr=8e-4`) | — | `1.1023` / `56.3%` / `26.41` | `0.5118` / `77.4%` / `94.1%` | `0.3681` / `82.2%` / `97.0%` | `1.1397` / `62.3%` / `13.30` |
| `12M` real **`C4-DP4A`** (`4.25 bpw`) | **`330.25 MiB`** (`2.35×`) | `1.1285` / `56.0%` / `27.09` | `0.5250` / `77.1%` / `94.0%` | `0.3775` / `81.9%` / `96.9%` | `1.1589` / `61.7%` / `13.68` |
| `12M` real **`E8-DP4A`** (`2.25 bpw`, `D_8`) | **`300.25 MiB`** (`2.59×`) | `1.8244` / `43.4%` / `51.38` | `1.0300` / `65.5%` / `87.4%` | `0.7965` / `71.2%` / `92.2%` | `1.9152` / `50.0%` / `30.32` |

- **Gate verdict:** **NO-GO** for open-domain / factual preservation at `k=64, 12M` tokens (`ext_ood KL = 1.1397 ≫ 0.05`; factual prompts `"Paris"` and `"150"` failed). **Promising** for structured domains (`math Top-5 = 97.01%`, `code Top-5 = 94.09%`, exact `fibonacci(n - 1) + fibonacci(n - 2)` completion in FP32 and real `C4-DP4A`).
- **Silicon decode check (standalone CUDA `sm_89` binary, `batch=1, seq_pos=128`):** `1.57×` speedup vs its own full-rank CUDA baseline (`5.464 → 3.490 ms/tok`, `183.0 → 286.5 tok/s` C4 / `287.5 tok/s` E8), sustained `60 s` at `65.4–66.2°C`, `45.8–46.0 W`, `2670/8001 MHz` locked (zero throttling).

---

## 2. Current Implementation Status vs. Two-Horizon Roadmap

| Primitive / Capability | Current Status (`v0.2.6` local prep) | Horizon |
| :--- | :--- | :--- |
| `orthogonal_procrustes`, `WalshSpectralField64`, `DctSpectralField2D`, `pairwise_isometry_error_exact` (`VrcQuire64`), Slang kernel #15 (`spectral_align_batch.slang`) | **Implemented & committed** (`2edb51b`; NVRTC test extended to all 15 kernels in `v0.2.6` prep) | Done |
| `select_interp_mode(delta_rel, threshold=0.25)` + antiparallel safeguard in `polar_geodesic` | **Implemented & committed** (`src/spectral_field.rs`, PyO3 binding `select_interp_mode`; GPU supports `linear`/`polar` only) | Done |
| `E8-DP4A` 4-row AVX2+FMA+F16C kernel (public `matvec_e8_dp4a_prepared` / `dot_row_e8_dp4a_prepared` → internal `matvec_e8_prepared_avx2_fma_f16c`) | **Implemented & committed** (`fa0d871`, included in `v0.2.6` prep) | Short-term (release) |
| Remove single-coset `D_8 + 1/2` parity restriction in `src/quantization/e8_dp4a.rs` (`project_to_d8_box`) | **Implemented & committed** (`bec1a81`: `{-3,-1,+1,+3}` symmetric 2-bit; `-6.55%` MSE, `-0.074 KL` prose across 20L Granite-1B) | Done |
| Canonized **Affine Ridge** aligner (with coverage check & automatic fallback to orthogonal Procrustes) | **Implemented & committed** (`bec1a81`: `src/latent_geometry.rs::affine_ridge_align` + PyO3 + `.pyi`, CPU-only solver) | Done |
| Publish `v0.2.6` (`2edb51b`..`v0.2.6` prep) so `versorc-moe` drops `[patch.crates-io]` | **Prepared locally; pending push/tag** | **Short-term (1–4 wk)** |
| Native geometric Transformer ablations (`15M–50M` params from scratch, PPL + `C4`/`E8` quantization resilience) | **Planned** (I+D) | **Long-term (1–6+ mo)** |
| Latent-space model fusion (Affine Ridge + `select_interp_mode` geodesic interpolation across specialists) | **Planned** (I+D) | **Long-term (1–6+ mo)** |

---

## 3. Detailed Roadmap

### 3.1 Short-Term (`1–4 weeks`): Consolidate Full-Rank Fidelity & Release
1. **Refine `E8-DP4A` (`src/quantization/e8_dp4a.rs`) — *Done locally*:** Removed single-coset `D_8 + 1/2` even-sum projection (`project_to_d8_box`), keeping bit-identical zero-LUT `swar_unpack_e8_i8x4` DP4A levels `{-3, -1, +1, +3}` and leaving exact Conway–Sloane `E8` (`src/lattice/e8.rs`) untouched. Verified end-to-end on real packed Granite-1B `full_swiglu_k64_12m` (`125.8M` weights):
   - `e8_rel_l2`: `0.347749 → 0.336175` (**`-6.55%` MSE**), `e8_cosine`: `0.937591 → 0.941802`.
   - 20-layer real `E8-DP4A` KL (`exact_hf=True`): `prose 1.82435 → 1.75037` (`-0.0740`), `code 1.02997 → 0.96026` (`-0.0697`), `math 0.79649 → 0.73117` (`-0.0653`), `ext_ood 1.91518 → 1.82586` (`-0.0893`); `fibonacci` restored to `fibonacci(n-1) + fibonacci(n-2)`. *(Note: residual `prose KL` gap vs `H_128` fake-quant `1.43328` reflects `DyadicWalshVersor(d=1024)` cross-channel noise mixing vs 128-dim block localization, not `D_8` parity.)*
2. **Canonize Affine Ridge aligner — *Done locally*:** Added pure-Rust `f64` `affine_ridge_align` + `AffineRidgeResult` (`src/latent_geometry.rs`) using centered Cholesky normal equations, regularized Mahalanobis² coverage auditing (`eval_a`), diagonal condition-number checks, and automatic `orthogonal_procrustes` fallback (`"ood_coverage_exceeded"` / `"ill_conditioned"`). Exposed via PyO3 (`latent_geometry.affine_ridge_align`, `DEFAULT_MAX_MAHALOBIS_RATIO`), `.pyi` stubs, and `catalog.py`; verified against `nalgebra` Cholesky (`< 1e-12`).
3. **Publish `v0.2.6` release:** Push `main` and tag `v0.2.6` once authorized so `versorc-moe` consumes `fa0d871` (`4.35×` AVX2 `E8-DP4A`), `bec1a81` (symmetric 2-bit refinement + `affine_ridge_align`), and `2edb51b` (spectral fields + Slang kernel #15) without `[patch.crates-io]`.

### 3.2 Long-Term (`1–6+ months`): Native Geometric Architectures & Model Fusion
1. **Single-operator ablations in a `15M–50M` native mini-Transformer trained from scratch:**
   Start from a standard Euclidean baseline (RoPE + SiLU + RMSNorm + Softmax) with matched seed, dataset, and parameter budget; swap **one operator per run** and measure both validation PPL and post-quantization degradation under `C4-DP4A` / `E8-DP4A`:
   - **Positional:** `RoPE → Cl3Rotor / VrcRotor3DBatch8` (trigonometry-free, exact norm preservation).
   - **Activation:** `SiLU →` bilinear geometric product ($A \cdot B + A \wedge B$) over `DyadicWalshVersor`-isotropized activations.
   - **Attention:** `Softmax →` rational Cauchy kernel (`CauchyManifoldPoint64`) or hyperbolic metric (`PoincarePoint64`).
2. **Latent-space model fusion:** Apply Affine Ridge alignment (with coverage guard & Procrustes fallback) followed by geodesic coefficient/state interpolation governed by `select_interp_mode` (`polar_geodesic` for $\delta_{\text{rel}} \ge 0.25$, `poincare_geodesic` for $\delta_{\text{rel}} < 0.25$) over distilled or natively trained specialists (e.g., `code + math`).
