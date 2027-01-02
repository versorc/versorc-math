# versorc-math Reports

This directory contains self-contained HTML reports produced with `versorc-math`.

## Contents

> **Snapshot Note:** `versorc_math_canonical_report.html` and `fig1`..`fig7` capture the archived `v0.2.5` (14-kernel) benchmark baseline. `v0.2.6` additions (Slang AOT kernel #15 `spectral_align_batch`, `affine_ridge_align`, and symmetric 2-bit / AVX2 `E8-DP4A`) are documented in [`CHANGELOG.md`](../../CHANGELOG.md) and [`explanations/11_two_horizon_roadmap_and_e8_spectral_findings.md`](../../explanations/11_two_horizon_roadmap_and_e8_spectral_findings.md).

- [`versorc_math_canonical_report.html`](versorc_math_canonical_report.html) (`v0.2.5`, offline HTML with embedded figures `fig1`..`fig7`):
  1. Problem statement, `versorc_math.workflows` entry points, and verification matrix
  2. Orthogonal preconditioning & normalization (`DyadicWalshVersor`, `hd1`/`hd2`/`hd3`/`hd3_perm`)
  3. Clean-BPE layer ablation & relational predictors (unbiased `HSIC_1` CKA, Bures-Wasserstein, kNN Jaccard)
  4. Matched-byte geometric compression regimes vs. classical baselines
  5. Static 2D nuclear manifold (`IAEA-NDS/RIPL-4`: equal-coverage mask, LDM-6, whitened PCA-2 pullback)
  6. Internuclear dynamics beyond static `(Z, N)` masses (fission paths, `CauchyManifoldPoint64` resonances)
  7. Topological complement, 0D persistence (`persistence_0d_sublevel`), Betti-0 curves, and `cond(g)` conditioning
  8. Universal GPU benchmarks & numerical precision (`v0.2.5`, 14 Slang AOT kernels: Vulkan SPIR-V, CUDA PTX/NVRTC, CPU fallback)
  - Appendix A: Superseded methods and baseline comparisons

## Viewing

GitHub displays `.html` files as source in blob view. Open `docs/reports/versorc_math_canonical_report.html` locally in a browser, download it from the [raw file link](https://raw.githubusercontent.com/versorc/versorc-math/main/docs/reports/versorc_math_canonical_report.html), or serve `/docs` via GitHub Pages.

Individual PNG figures are stored in [`examples/plots/v0_2_5/`](../../examples/plots/v0_2_5/).
