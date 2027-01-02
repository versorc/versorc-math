# VersorC Math (`versorc-math`) — Architectural Overview & Documentation Map

Welcome to **VersorC Math (`versorc-math`)**, a low-level, high-performance Clifford Geometric Algebra and Versor Operations library engineered in pure Rust with zero external runtime dependencies.

---

## 1. Mission & Purpose

`versorc-math` provides the mathematical foundation and low-level computational primitives for:
1. **Clifford Geometric Algebra ($\mathcal{Cl}_{p,q,r}$)**: Exact multivector representations, metric signatures, blade bitmask indexing, geometric products, wedge products, directional contractions, and the complete 15-operator taxonomy.
2. **The Versor Group ($\mathbf{\Gamma}_{p,q}$)**: Hamilton's classical quaternions $\mathbb{H}$, bivector exponential rotors $R = \exp(-B/2)$, and sandwich transformations $V x \widetilde{V}$.
3. **High-Dimensional Linear Algebra Reduction**: Overcoming the $2^n$ dimension limit of general multivectors by factorizing dense $O(n^2)$ matrices into:
   - **1-Versors (Householder Cascades):** $O(n)$ compute and storage.
   - **2-Versors (Planar Spinor Banks):** Multi-frequency orthogonal phase rotations ($C\ell$-RoPE).
   - **Dyadic Versors (Walsh-Hadamard IP-RHT):** Incoherence outlier smearing in $O(n \log n)$ additions without floating-point multiplications.
4. **Root Lattices & Vector Quantization**: The 8-dimensional Gosset $E_8$ lattice (all 240 minimal root versors) and Conway & Sloane's linear-time closest-vector projection algorithm.
5. **Conformal Hyperbolic Geometry**: Poincaré ball $\mathbb{B}^d$ geodesics, Möbius gyrovector addition, and Klein manifold projections.

---

## 2. Documentation Map

```
explanations/
├── README.md                                                 # Architectural Master Map (This Document)
├── 01_geometric_algebra_and_versors.md                       # Clifford Algebras Cl_{p,q,r}, Lipschitz Group, Hamilton Quaternions
├── 02_clifford_operators_and_products.md                      # Unified 15-Operator Taxonomy, Derivations, and Involutions
├── 03_high_dimensional_versor_reductions.md                  # Householder Cascades, Planar Spinor Banks, Dyadic Walsh-Hadamard
├── 04_lattice_e8_and_conway_sloane.md                        # 240 Minimal Roots of E8, D8 Cosets, Conway-Sloane O(8) Decoder
├── 05_verification_and_ground_truth_test_battery.md          # Ground-Truth Fixtures, Algebraic Invariants & Tolerances
├── 06_clifford_3bit_turboquant_specification.md              # Hardware 64-Byte Cache Line Packing & Lloyd-Max Centroids
├── 07_specialized_hardware_kernels_and_design.md             # AVX2/AVX-512 vpermps Streaming and Vulkan Compute Shaders
├── 08_canonical_literature_and_theoretical_foundations.md    # Exhaustive Academic Bibliography, Theorems & Primary Sources
├── 09_mopac_rs_versor_crossover.md                           # Cl(3,0) Rotor Basis Crossover with MOPAC-RS & Fortran Benchmarks
├── 10_hyperbolic_sp2_mvp.md                                  # Hyperbolic Pruning Negative Result & O(N) BCSR SP2 Solver Promotion
└── 11_two_horizon_roadmap_and_e8_spectral_findings.md        # Two-Horizon Roadmap, E8-DP4A Coset Audit & 12M Distillation Evidence
```

---

## 3. Crate Architecture

```
versorc-math/
├── Cargo.toml
├── explanations/            # In-depth theoretical documentation and empirical crossover reports
├── src/
│   ├── lib.rs               # Crate root and prelude
│   ├── signature.rs         # Const-generic metric signatures (p, q, r)
│   ├── blade.rs             # Bitmask blade indices and Cayley sign tables
│   ├── multivector.rs       # Exact multivectors for low/medium dimensions
│   ├── cayley_klein/        # Unified tau-parametrized 3D Cayley-Klein GA (CK-GA)
│   ├── pga/                 # 3D Projective Geometric Algebra Cl*(3,0,1)
│   ├── cga/                 # 3D Conformal Geometric Algebra Cl(4,1) (f32 + f64 COSMO primitives)
│   ├── sta/                 # 4D Spacetime Algebra Cl(1,3) & Lounesto Spinors
│   ├── rotor_basis.rs       # Zero-trig Cl(3,0) rotors for L=1/L=2 quantum integrals & SoA batches
│   ├── dod/                 # 64-byte aligned 16-lane SoA batches & accumulators
│   ├── kernels/             # VrcLine64, VrcBlock64, VrcQuire64, AVX2/FMA *_auto SIMD dispatch
│   ├── versor/
│   │   ├── mod.rs           # VersorAction trait and sandwich operators
│   │   ├── hamilton.rs      # Hamilton quaternions H, Slerp, S^3 geodesics
│   │   ├── dual_quaternion.rs # Unit dual quaternions, DLB, ScLERP
│   │   ├── rotor.rs         # Exponential planar rotors R = exp(B * theta / 2)
│   │   ├── householder.rs   # 1-Versor reflection operators and cascades
│   │   ├── dyadic.rs        # Fast Walsh-Hadamard Transform (FWHT) in O(N log N)
│   │   └── planar_bank.rs   # Multi-frequency 2-versor spinor banks (RoPE, NeoX, YaRN)
│   ├── lattice/
│   │   ├── mod.rs
│   │   ├── e8.rs            # 240 minimal roots and Conway-Sloane O(8) decoder
│   │   └── eisenstein.rs    # 3D Eisenstein A3 / FCC close-packed lattice & O(1) CVP
│   ├── poincare/
│   │   ├── mod.rs           # Hyperbolic geometry in Poincare Ball B^d (PoincarePoint, PoincarePoint64)
│   │   └── cayley_klein.rs  # Continuous curvature CayleyKleinSpace
│   ├── quantization/
│   │   ├── clifford_3bit.rs     # Cache-line aligned 3-bit Lloyd-Max (4.00 bpw)
│   │   ├── clifford_3bit_g64.rs # Group-64 bit-planar 3-bit codec (3.25 bpw)
│   │   ├── clifford_4bit_dp4a.rs # Symmetric INT4 DP4A codec (4.25 bpw) + PreparedClifford4Input
│   │   ├── e8_dp4a.rs           # Symmetric 2-bit E8-DP4A codec (2.25 bpw) + 4-row AVX2/FMA/F16C kernel (Ch. 11)
│   │   └── turboquant.rs        # TurboQuantBlock32/64 (4.50 bpw) & KvQ8Block64 (8.50 bpw)
│   ├── sp2/
│   │   ├── mod.rs           # Reexports for O(N) block-sparse Niklasson SP2
│   │   ├── bcsr.rs          # 64-byte aligned BCSR blocks & Gustavson SpGEMM (AVX2/FMA *_auto)
│   │   └── sp2.rs           # Gershgorin spectral rescaling & dynamic norm-pruning SP2
│   ├── stat_manifold.rs     # Fisher-Rao Gaussian/Cauchy/Exponential/Diag manifolds & Quire moments
│   ├── manifold_grid.rs     # NaN-masked 2D discrete derivatives, curvature, pullback metric & basins
│   ├── latent_geometry.rs   # Spectral rank (Jacobi/RSVD), unbiased CKA, BW, TwoNN, attractors, Procrustes, Affine Ridge & Quire isometry
│   ├── spectral_field.rs    # WalshSpectralField64, DctSpectralField2D & select_interp_mode (delta_rel < 0.25)
│   ├── reduction/
│   │   ├── mod.rs
│   │   └── cartan_dieudonne.rs # Orthogonal matrix factorizer into 1-versors
│   ├── gpu/
│   │   ├── mod.rs           # Vulkan compute engine & persistent VulkanRawBuffer batching
│   │   ├── shaders.rs       # Embedded Slang AOT SPIR-V, CUDA PTX, NVRTC kernels & push constants
│   │   └── universal.rs     # UniversalComputeContext (CUDA -> Vulkan -> CPU-SIMD fallback)
│   ├── python/              # Optional PyO3 zero-copy PEP 3118 bindings (43 exported root symbols)
│   ├── serde_interop.rs     # Optional serde JSON null <-> f32::NAN helpers
│   └── audit/               # Optional 256-bit oracle, Cl3Rotor, Poincare & GPU audit suite
├── shaders/                 # 16 Slang sources (incl. versorc_ga.slang + spectral_align_batch.slang), SPIR-V 1.3 & CUDA PTX/NVRTC
├── benches/                 # Criterion & hardware benchmarks (7 suites: CPU, Vulkan, SP2 scaling)
└── tests/                   # Integration test battery (40 ground-truth, GPU & regression suites)
```

---

## 4. Changelog, Reports & Archived Architecture Diagrams

- **Release History (`v0.1.0`–`v0.2.6` local prep):** [`CHANGELOG.md`](../CHANGELOG.md)
- **`v0.2.5` Canonical Offline Report (archived 14-kernel snapshot, Figures 1-7, Audits & GPU Benchmarks):** [`docs/reports/versorc_math_canonical_report.html`](../docs/reports/versorc_math_canonical_report.html) ([README](../docs/reports/README.md))
- **`v0.2.5` Plot Gallery (`fig1`..`fig7`):** [`examples/plots/v0_2_5/`](../examples/plots/v0_2_5/)
- **Archived `v0.2.1` Overview Diagrams:**
  - [07_v0_2_1_math_milestones.png](../examples/plots/07_v0_2_1_math_milestones.png)
  - [08_v0_2_1_hardware_orchestration.png](../examples/plots/08_v0_2_1_hardware_orchestration.png)
  - [09_v0_2_1_empirical_verification.png](../examples/plots/09_v0_2_1_empirical_verification.png)
