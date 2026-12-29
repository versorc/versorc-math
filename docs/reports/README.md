# versorc-math Reports

This directory holds self-contained, offline technical reports generated from audited `versorc-math` runs.

## Contents

- [`versorc_math_canonical_report.html`](versorc_math_canonical_report.html) (`v0.2.5`, 100% offline with base64-embedded figures `fig1`..`fig7`, zero external CDN requests):
  1. Problem statement, reusable `versorc_math.workflows` entry points, and verification matrix
  2. Orthogonal preconditioning & normalization (`DyadicWalshVersor`, `hd1`/`hd2`/`hd3`/`hd3_perm`)
  3. Clean-BPE layer ablation & relational predictors (unbiased `HSIC_1` CKA, Bures-Wasserstein, kNN Jaccard)
  4. Matched-byte geometric compression regimes vs. classical baselines
  5. Audited static 2D nuclear manifold (`IAEA-NDS/RIPL-4`: equal-coverage mask, LDM-6, whitened PCA-2 pullback)
  6. Internuclear dynamics beyond static `(Z, N)` masses (fission paths, `CauchyManifoldPoint64` resonances)
  7. Topological complement, 0D persistence (`persistence_0d_sublevel`), Betti-0 curves, and `cond(g)` conditioning
  8. Universal GPU benchmarks & numerical precision (`v0.2.5`, 14 Slang AOT kernels: Vulkan SPIR-V, CUDA PTX/NVRTC, CPU fallback)
  - Appendix A: Audit & falsification log (superseded methods and bias remediations)

## How to View

GitHub displays `.html` files as source text in blob view. To inspect the rendered report:

- **Local checkout:** open `docs/reports/versorc_math_canonical_report.html` directly in any browser (works completely offline).
- **Direct download:** download [`versorc_math_canonical_report.html`](https://raw.githubusercontent.com/versorc/versorc-math/main/docs/reports/versorc_math_canonical_report.html) and open locally.
- **GitHub Pages (optional):** in repository **Settings -> Pages**, publish from branch `main`, folder `/docs`.

Individual PNG figures are also stored in [`examples/plots/v0_2_5/`](../../examples/plots/v0_2_5/).
