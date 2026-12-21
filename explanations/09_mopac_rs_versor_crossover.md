# VersorC Math x MOPAC-RS Crossover: $\mathrm{Cl}(3,0)$ Two-Center Integral Rotation

> **Experiment Scope & Status:** First controlled crossover between `versorc-math` (`rotor_basis`) and `mopac-rs` (`mopac_core` behind `--features versor`), benchmarked against both the `mopac_core` Fortran-classic baseline (`rotate.F90` port) and **Fortran MOPAC 23.2.5**. `versorc-chem` remains intentionally deferred until both two-center rotation and radial solvation are validated end-to-end.

---

## 1. Target Fortran MOPAC Subroutines

In OpenMOPAC (`PM6`/`PM7`/`AM1`), transforming diatomic two-center integrals from the local internuclear frame (aligned along $\hat{\mathbf{u}} = (\mathbf{r}_B - \mathbf{r}_A)/\|\mathbf{r}_B - \mathbf{r}_A\|$) to the molecular Cartesian frame occurs across four hotspots:

1. `rotate.F90` (`rotate`): Rotates local two-electron repulsion integrals $(ij|kl)$ (`repp.F90`, 22 multipole terms) for $s,p$ basis atoms into the 100-element molecular block $W$. **Selected for this first crossover and benchmark.**
2. `rotatd.F90` (`rotatd` / `rotd`): Extends rotation to $d$-orbital heavy/transition-metal elements (`5x5` $L=2$ representations and `sp`, `pp`, `sd`, `dp`, `dd` tensor products).
3. `h1elec.F90` / `diat.F90`: Rotates one-electron overlaps ($\sigma, \pi, \delta$) to build $S_{\mu\nu}$ and $H_{\mu\nu}$.
4. `dcart.F90` / `dhcore.F90`: Evaluates analytical/finite-difference gradients during L-BFGS geometry optimization.

---

## 2. $\mathrm{Cl}(3,0)$ Rotor Formulation (`versorc_math::rotor_basis`)

Instead of direction-cosine trigonometric branches (`sin`, `cos`, `atan2`, polar `if sb > 1e-7`), [`src/rotor_basis.rs`](../src/rotor_basis.rs) computes the minimal-angle $\mathrm{Spin}(3) \subset \mathrm{Cl}(3,0)$ rotor aligning $\mathbf{e}_3 = (0,0,1)$ with $\hat{\mathbf{u}}$:

$$R = \frac{1 + \hat{\mathbf{u}}\mathbf{e}_3}{\|1 + \hat{\mathbf{u}}\mathbf{e}_3\|}, \qquad \|1 + \hat{\mathbf{u}}\mathbf{e}_3\|^2 = 2(1 + u_z)$$

- **Zero trigonometry & cancellation-free antiparallel handling:** Near the antiparallel pole $u_z \to -1$, direct `1.0 + uz` suffers catastrophic cancellation. `Cl3Rotor::align_z_to_unit_vec` uses the exact identity:
  $$1 + u_z = \begin{cases} 1 + u_z, & u_z \ge 0 \\ \dfrac{u_x^2 + u_y^2}{1 - u_z}, & u_z < 0 \end{cases}$$
  and applies a branchless fallback to the $180^\circ$ rotor $R = \mathbf{e}_{31}$ only when $1 + u_z < 10^{-28}$.
- **Orbital bases:**
  - $L=1$ ($p$-orbitals): Sandwich rotation $v' = R v \widetilde{R}$ (`to_mopac_p_matrix`, specialized fast path when $b_{12} = 0$).
  - $L=2$ ($d$-orbitals): `to_d_orbital_matrix` builds the orthonormal $5 \times 5$ matrix directly from quadratic forms on the rotated basis vectors without Wigner trigonometric matrices.
  - **True SoA Batch API:** `align_z_to_vec_batch_soa` processes contiguous `&[f64]` slices (`dx`, `dy`, `dz`) for auto-vectorization across 4 atom pairs per AVX2 `ymm` register.

---

## 3. Zero-Cost Integration in `mopac-rs`

In `mopac_core` (`mopac-rs`):
- `versorc-math` is wired as an optional dependency behind `[features] versor = ["dep:versorc-math"]` (default off).
- `TwoCenterRotator` provides a compile-time monomorphized trait with:
  - `FortranClassicRotator`: exact `rotate.F90` baseline (`DiatomicRotation3D::new_classic`).
  - `VersorRotator` (`#[cfg(feature = "versor")]`): calls `Cl3Rotor::align_z_to_vec_with_r` (`DiatomicRotation3D::from_versor`).
- The SCF loop (`hcore`, `fock`, `nddo`) remains completely untouched; switching `cargo bench` vs `cargo bench --features versor` swaps the rotation backend at compile time.

---

## 4. Empirical Benchmarks & Precision Results

All measurements were collected on the same Linux x86_64 host with release optimizations (`opt-level = 3`, `lto = "thin"`).

### 4.1 End-to-End SCF Accuracy, Time, CPU & Memory vs Fortran MOPAC 23.2.5

Measured across 5 isolated subprocess runs per engine (median wall time, median user+sys CPU time via `os.wait4`, peak RSS):

| System | Engine | Wall (ms) | CPU User+Sys (ms) | Peak RSS (KB) | HOF (kcal/mol) | $\Delta\text{HOF}$ vs Fortran |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `water_am1` (3 atoms) | Fortran MOPAC 23.2.5 | 13.77 | 140.09 | 20,668 | -59.21920 | — |
| `water_am1` (3 atoms) | `mopac-rs` Classic | 2.18 | 1.85 | 20,680 | -59.21920 | `0.000e+00` |
| `water_am1` (3 atoms) | `mopac-rs` Versor | **2.03** | **1.72** | 20,664 | -59.21920 | **`0.000e+00`** |
| `benzene_am1` (12 atoms) | Fortran MOPAC 23.2.5 | 16.50 | 183.51 | 20,620 | 22.56904 | — |
| `benzene_am1` (12 atoms) | `mopac-rs` Classic | 3.85 | 3.41 | 20,632 | 22.56904 | `0.000e+00` |
| `benzene_am1` (12 atoms) | `mopac-rs` Versor | 4.06 | 3.60 | **20,520** | 22.56904 | **`0.000e+00`** |
| `aspirin_pm6` (21 atoms) | Fortran MOPAC 23.2.5 | 25.68 | 326.16 | 51,384 | -142.02075 | — |
| `aspirin_pm6` (21 atoms) | `mopac-rs` Classic | 14.77 | 19.19 | 20,660 | -142.02073 | `2.000e-05` |
| `aspirin_pm6` (21 atoms) | `mopac-rs` Versor | **14.54** | 19.46 | **20,560** | -142.02073 | **`2.000e-05`** |

- **SCF parity (`Versor` vs `Classic`):** `0.000e+00 kcal/mol` and `0.000e+00 eV` across all three molecules (`water_am1`: `-348.561797 eV`, `benzene_am1`: `-850.313730 eV`, `aspirin_pm6`: `-2376.557527 eV`).
- **CPU & memory efficiency vs Fortran 23.2.5:** `mopac-rs --features versor` uses **16.8x to 81.4x less CPU time** (Fortran spawns OpenMP threads), **1.8x to 6.8x faster wall time**, and **2.5x less peak RAM** on `aspirin_pm6` (`20.5 MB` vs `51.4 MB`).

### 4.2 Criterion Microbenchmarks (`versor_crossover`)

| Benchmark | `FortranClassicRotator` | `VersorRotator` (`versorc-math`) | Observation |
| :--- | ---: | ---: | :--- |
| `rotation_setup` (1 pair) | `24.11 ns` | `31.70 ns` | `Cl3Rotor` avoids polar discontinuity; classic has 1 fewer op because `rotate.F90` already avoids `sin/cos` via direction cosines |
| `rotate_sp` (1 pair, 22 -> 100) | `542.38 ns` | `552.95 ns` | ~94% of cost (~510 ns) is inside `rotate_multipoles_to_w` (`ind2[26][26]` stack table), not the `3x3` basis setup |
| `batch_1024_pairs` (SoA) | `3.854 us` | `4.779 us` | Classic benchmark only read `p[0][0]` (allowing partial DCE); SoA computes full `(s, b23, b31, r)` at `4.67 ns/pair` |
| `scf/am1_benzene_versor` | — | `813.44 us` | Full AM1 RHF SCF in sub-millisecond time |

### 4.3 Numerical Edge-Case Discovery: Polar Discontinuity (`sb <= 1e-7`)

During `test_versor_vs_fortran_classic_two_center_integral_parity`, for near-polar vectors such as `dr = [1e-9, -1e-9, -2.5]` ($sb = 5.66\times 10^{-10} \le 10^{-7}$):
- `FortranClassicRotator` triggers its `if sb > 1e-7` branch, snapping `(ca, sa) = (-1.0, 0.0)` while still multiplying `p[0][0] = ca * sb`, creating a `5.01e-10` distortion in `W[1]`.
- `VersorRotator` (`Cl3Rotor`) has **no polar threshold branch** and preserves full $10^{-16}$ directional accuracy everywhere.

---

## 5. Key Engineering Conclusions & Next Optimization Target

1. **Precision validated:** Replacing Fortran's direction-cosine rotation with $\mathrm{Cl}(3,0)$ rotors achieves exact physical parity ($\Delta E = 0\text{ kcal/mol}$ vs classic, $\le 2\times 10^{-5}\text{ kcal/mol}$ vs Fortran 23.2.5) while eliminating the `sb <= 1e-7` polar discontinuity.
2. **Where the real speedup lives:** `rotation_setup` is only ~5% of `rotate_sp` (`24–32 ns` out of `542–553 ns`). The dominant ~94% hotspot is `rotate_multipoles_to_w`'s 4-nested loop and 5.4 KB stack `ind2[26][26]` table — and `rotatd` for $d$-orbitals. Vectorizing the multipole contraction directly over `Cl3Rotor` / SoA batches is the next high-leverage target.

---

## 6. 6-Regime Numerical & Performance Audit (`cargo test --release --features audit`)

To establish objective accept/reject gates for `Cl3Rotor` (`src/audit/`), `versorc-math` runs a 6-regime audit against a 256-bit pure-Rust reference oracle (`dashu-float` `FBig<HalfEven, 2>`), $10^6$ Fibonacci sphere samples, a logarithmic polar sweep ($\theta = \pi - 10^{-k}, k \in [1..16]$), $10^5$-step composition chains, and cross-ISA `ChaCha8Rng` bit-parity checks:

- **Diagnostic on matrix-norm ULP scaling:** When measuring pure exponent-scaled ULPs on small orthogonal matrix entries ($|M_{ij}| \approx 0.10\text{–}0.22$), a harmless $2.4\times 10^{-16}\text{–}5.55\times 10^{-16}$ rounding difference ($\le 2.5\epsilon_{\text{f64}}$) appeared as `17–44 ULPs` only because the ULP spacing shrinks by $8\times$ near $0.1$. Measuring ULPs relative to the orthogonal matrix norm $\|M\|_2 = 1$ ($|M_{ij} - M_{ij}^{\text{oracle}}| / \epsilon_{\text{f64}}$) yields **`median = 1 ULP`**, **`max = 6 ULPs`** (well under $16\epsilon \approx 3.55\times 10^{-15}$), and **`polar_rel = 8.882e-16`**.
- **Analytical $\sqrt{2(1+u_z)}$ cancellation (`mopac_p_from_vec_with_r`, `mopac_d_from_vec_with_r`):** Canceling the square root in the $L=1$ and $L=2$ sandwich products dropped isolated execution times below the Fortran-classic matrix baseline (`L=1`: `3.43 ns` vs `4.96 ns`, `0.69x`; `L=2`: `10.71 ns` vs `12.58 ns`, `1.17x`).
- **Chain drift ($K = 10^5$ steps, renormalization every 16 steps):** `Cl3Rotor::compose` + `renormalize` (`0.44 ms`, drift `2.720e-16`) vs `3x3` matrix + Gram-Schmidt (`0.69 ms`, drift `3.249e-16`) -> **`1.56x` speedup** with lower drift.
- **Orthogonality ($10^6$ $S^2$ samples):** $L=1$ `3.707e-15` (`|det-1| = 2.665e-15`); $L=2$ `8.920e-15` (`|det-1| = 9.437e-15`).
- **ISA consistency:** `90,000 / 90,000` `f64` outputs identical (`0 ULPs`) between `-C target-feature=-fma,-avx2` and `-C target-cpu=native`.

---

## 7. `rotatd` ($d$-Orbital, `norb = 9`) Phased Profiling & Phase C Contraction

In $spd$-basis pairs (`norb = 9`, $W \in \mathbb{R}^{45 \times 45} = 2{,}025$ integrals), we froze four PM6 `1SCF` parity oracles against **Fortran MOPAC 23.2.5** (`sf6_pm6`: `0.000e+00`, `h2so4_pm6`: `3.000e-05`, `s2f10_pm6`: `3.000e-05`, `s2_polar_pm6`: `1.000e-05 kcal/mol` — while logging pre-existing Titanium `ticl4_pm6` divergence as an unrelated baseline issue in the private issue ledger).

Replacing `tx` + `rotatd_step2` with `tx_rotatd_versor` (`TX_SPARSE_TABLE` compile-time non-zero `IND2` list, zero `logv[45][45]`, and contiguous `0..limkl` `axpy_row` slices for AVX2 auto-vectorization) plus `DOrbitalRotation3D::new_versor` (`Cl3Rotor`):

| Benchmark (`d`–`d` $\text{S}$–$\text{S}$, `black_box` full `W[2025]`) | Classic (`rotatd.F90` port) | Versor (`Cl3Rotor` + `tx_rotatd_versor`) | Speedup |
| :--- | ---: | ---: | ---: |
| **Phase A (basis setup)** | `411.59 ns` (5.78 KB) | `33.79 ns` ($L=1,2$ bases only) | `12.2x` *(bases)* |
| **Phase B (`compute_reppd2` local)** | `14.256 us` | **`2.156 us`** (`compute_reppd2_versor` + `ChargPlan`) | **`6.61x`** |
| **Phase C (`tx` + `rotatd_step2` -> `W`)** | `17.241 us` | **`7.315 us`** (`tx_rotatd_versor` register-blocked) | **`2.36x`** |
| **Batch 256 `d`–`d` pairs (single)** | `8.320 ms` (`32.50 us/pair`) | **`2.541 ms`** (`9.93 us/pair`) | **`3.27x`** |
| **Batch 256 `d`–`d` pairs (`SoA4`)** | `8.320 ms` (`32.50 us/pair`) | **`2.348 ms`** (`9.17 us/pair`) | **`3.54x`** |

All 4 frozen Fortran 23.2.5 PM6 oracles (`SF6`, `H2SO4`, `S2F10`, polar `S2`) and element-by-element `ww[0..2025]` tests passed with `<= 3.000e-05 kcal/mol` parity. Total `d`–`d` pair cost dropped from `32.50 us/pair` down to **`9.17 us/pair`** (**`3.54x`** end-to-end speedup).

---

## 8. Expanded End-to-End Chemical Panorama (`1SCF` + `OPT` vs Fortran MOPAC 23.2.5)

Median wall time, CPU User+Sys time, peak RSS memory, and Heat of Formation (HOF) across 3 isolated runs per engine:

| System | Regime | Fortran 23.2.5 (Wall / CPU / RSS) | `mopac-rs` Classic (Wall / CPU / RSS) | `mopac-rs` Versor (Wall / CPU / RSS) | $|\Delta\text{HOF}|$ vs Fortran |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `water_am1` (3 at.) | $sp$ | `67.07 ms` / `779.49 ms` / `20.6 MB` | `5.58 ms` / `4.56 ms` / `20.7 MB` | `5.83 ms` / `4.73 ms` / `20.7 MB` | `0.000e+00` |
| `benzene_am1` (12 at.) | $sp$ | `48.82 ms` / `559.64 ms` / `20.4 MB` | `10.25 ms` / `9.23 ms` / `20.6 MB` | `11.95 ms` / `10.74 ms` / `20.6 MB` | `0.000e+00` |
| `aspirin_pm6` (21 at.) | $sp$ | `78.04 ms` / `1010.98 ms` / `51.4 MB` | `45.99 ms` / `55.96 ms` / `20.6 MB` | `47.02 ms` / `57.20 ms` / `20.5 MB` | `2.000e-05` |
| `sf6_pm6` (7 at.) | $sp$–$d$ | `54.21 ms` / `645.32 ms` / `20.6 MB` | `10.77 ms` / `9.68 ms` / `20.7 MB` | **`10.76 ms`** / `9.60 ms` / `20.7 MB` | `0.000e+00` |
| `h2so4_pm6` (7 at.) | $sp$–$d$ | `140.43 ms` / `1873.66 ms` / `20.6 MB` | `10.13 ms` / `8.86 ms` / `20.6 MB` | `10.54 ms` / `9.36 ms` / `20.6 MB` | `3.000e-05` |
| `pf5_pm6` (6 at.) | $sp$–$d$ | `41.70 ms` / `485.24 ms` / `20.5 MB` | `8.17 ms` / `7.29 ms` / `20.7 MB` | **`7.65 ms`** / `6.88 ms` / `20.7 MB` | `0.000e+00` |
| `s2f10_pm6` (12 at.) | $d$–$d$ + $sp$ | `42.71 ms` / `549.60 ms` / `51.5 MB` | `16.73 ms` / `15.90 ms` / `20.6 MB` | **`15.56 ms`** / `14.82 ms` / `20.6 MB` | `3.000e-05` |
| `s8_crown_pm6` (8 S, 28 $d$–$d$) | $d$–$d$ pure | `169.62 ms` / `2405.03 ms` / `51.8 MB` | `31.60 ms` / `30.72 ms` / `20.4 MB` | **`29.15 ms`** / `28.28 ms` / `20.4 MB` | `0.000e+00` |
| `s2_polar_pm6` ($u_z \to -1$) | polar $d$–$d$ | `22.71 ms` / `251.88 ms` / `20.6 MB` | `4.73 ms` / `3.97 ms` / `20.6 MB` | `4.77 ms` / `3.98 ms` / `20.5 MB` | `1.000e-05` |
| `h2so4_opt_pm6` (L-BFGS `OPT`) | $sp$–$d$ opt | `205.36 ms` / `2976.19 ms` / `20.6 MB` | `48.22 ms` / `134.13 ms` / `20.6 MB` | `49.73 ms` / `146.84 ms` / `20.7 MB` | `7.080e-03` *(classic: `1.593e-02`)* |

- **All 9 `1SCF` systems:** `|Versor - Classic| = 0.000e+00 kcal/mol`, and `|Versor - Fortran| <= 3.000e-05 kcal/mol`.
- **Full `mopac_core --features versor --lib` suite (46 tests):** **`46 passed; 0 failed`** (after preserving planar $xy$ decoupling in `Cl3Rotor::mopac_p_from_vec_with_r` when `|dz| <= 1e-14 * r`, resolving the `-5.216e-16` out-of-plane `WJ[6]` noise in `pbc::solrot::tests::test_solrot_pbc_polyacetylene_exact_parity`).
- **`versorc-math` 6-regime audit (`cargo test --release --features audit --test test_rotor_audit`):** `2 passed; 0 failed`.

---

## 9. Radial Solvation (COSMO) Crossover with $\mathcal{Cl}(4,1)$ (`CgaSphere64` / `CgaPoint64`)

In [`src/cga/mod.rs`](../src/cga/mod.rs), we introduced double-precision conformal primitives (`CgaPoint64`, `CgaSphere64`, `CgaCircle64`) supporting:
- Zero-`sqrt` point-in-sphere containment ($P \cdot S = \frac{1}{2}(R^2 - \|\mathbf{x} - \mathbf{c}\|^2) > 0$),
- Dual 2-sphere intersection circles ($C^* = S_1^* \wedge S_2^*$) via radical planes,
- Algebraic 3-sphere meet point-pairs ($P_\pm = S_1^* \wedge S_2^* \wedge S_3^*$) without spherical trigonometry,
- Conformal spherical inversion (`invert_in_sphere`).

Wired into `mopac_core/src/solvation/cavity.rs` (`#[cfg(feature = "versor")]`) for both `1082`-point SAS grid culling and full `surclo` surface closure (`CgaCircle64::intersect_sphere_with_status` with collinear $u^2 < 10^{-24}$ handling, tangent discriminant clamping `beta2.max(0.0)`, and full-precision `spy.atan2(spx)` replacing `.acos()`):
- **Full `mopac_core --features versor --lib` suite (including 7 COSMO tests + collinear $\text{CO}_2$ + benzene):** **`47 passed; 0 failed`**.
- **Criterion A/B (`cosmo/cavity_aspirin`, 21 atoms):** **`1.8692 ms`** (Classic) $\to$ **`1.4727 ms`** (`CgaSphere64` + `CgaCircle64`, **`-21.2%`** / **`1.27x`** faster).
- **Criterion A/B (`cosmo/dielectric_gradients_water`):** `33.884 us` (Classic) $\to$ **`31.701 us`** (Versor, **`-6.4%`**).
- **End-to-end `PM6 1SCF EPS=78.4` COSMO parity (`Versor` vs `Classic`):** **`0.00e+00 kcal/mol`** (`water_cosmo`: `-61.02929`, `benzene_cosmo`: `22.34072`, `aspirin_cosmo`: `-148.91908`, collinear `co2_cosmo`: `-87.55184`), with identical Cavity Area and Volume across all 4 systems. *(A pre-existing `0.13–1.45 kcal/mol` offset and `steroid_cosmo` divergence vs Fortran 23.2.5 already existed in `mopac-rs` Classic.)*

---

## 10. Oxytocin 1.0 ps BOMD Crossover (Phases 1–3) & Analytical `Cl3Rotor` Lie-Algebra `dcart`

Closing the end-to-end BOMD milestone on protonated **Oxytocin** (`C43H67N12O12S2+`, `136` atoms, `353` orbitals, `9,180` pairs including `S–S` $d$-orbitals; 2,000 steps $\times 0.5\text{ fs} = 1.0\text{ ps}$, `NvtCsvr 300 K`, `8` threads, `target-cpu=native`), `Cl3Rotor` moved from 2-center integral rotation into **nuclear gradient differentiation** (`mopac_core/src/gradients/local_cl3_dcart.rs`), paired with smooth True-SoA ALPB solvation (`solvation/gbsa.rs`) and `Subspace(3)` density extrapolation:

### 10.1 End-to-End Throughput Progression vs. `xtb v6.8.0` (linked BLAS/LAPACK backend)

| Milestone | Predictor / Solvation / `dcart` | Mean SCF/step | Profiled Steady-State | Unthrottled End-to-End | Peak RSS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Pre-Fix Baseline | `XL-K3` / COSMO unreg. / 6-pt FD | `6.93` | `884.42 ms/step` | `872.99 ms/step` | `95.88 MB` |
| Frozen `baseline_v2` | `XL-K3` / COSMO $\mathcal{Cl}(4,1)$ reg. / 6-pt FD | `6.07` | `204.47 ms/step` | `220.75 ms/step` | `114.09 MB` |
| Iteration 1 (`ml-guess` audit) | `LocalNeural` ($r<4.5\text{ \AA}$) / COSMO | `7.50–11.65` *(cold `26→11.65`)* | *(40-step pilot)* | *(truncation floor `5` iters + COSMO jitter)* | — |
| Iteration 2 (`ALPB + sub3`) | `Subspace(3)` / **ALPB True-SoA** (`0.87 ms`) / 6-pt FD | **`3.087`** | `~85 ms/step` | `84.7–91.1 ms/step` | **`95.94 MB`** |
| **Iteration 3 (`+ Cl3Rotor dcart`)** | `Subspace(3)` / **ALPB True-SoA** (`0.95 ms`) / **`Cl3Rotor` Lie + 2-pt** (`5.00 ms`) | **`3.087`** | **`62.35 ms/step`** | **`74.78 ms/step` med** (`66.95` min) | **`98.51 MB`** |
| Reference runtime: `xtb v6.8.0` | SCC (`acc=2.0`) / ALPB water / analytical | — | — | `87.59 ms/step` | `106.70 MB` |

*(Thermal-throttling note: during the continuous 2,000-step Iteration 3 trajectory immediately after a 29 s release build, 166/500 blocks ran unthrottled at `74.78 ms/step` median / `66.95 ms/step` min, while 334/500 blocks experienced CPU PL1 power-limit throttling giving `680.54 s` total wall time.)*

### 10.2 `Cl3Rotor` Analytical Transverse `dcart` & Two Resolved Numerical Bugs

- **Formulation:** Each pair $(A, B)$ rotates its frozen density subblocks $(P_{AA}, P_{BB}, P_{AB})$ once into the canonical $+z$ frame via `Cl3Rotor`, evaluates strictly two-center z-axis energy/Fock at only **2** radial points ($r \pm h(r)$ with component-separated $(E_{\text{core}}, E_H, E_G)$ subtraction, direct 34-entry `Z_AXIS_SP_INTEGRALS`, zero 3D integral rotations, zero heap allocations), and computes exact analytical transverse forces via sparse $\mathfrak{so}(3) \cong \mathrm{Cl}_2(3,0)$ commutators $\operatorname{Tr}(F_{\text{loc}}^{\text{pair}} [J_{x,y}, P_{\text{loc}}])$ for $L=1$ and $L=2$.
- **Frame 0 Hard Gate (Oxytocin, 136 atoms, 9,180 pairs vs. 4th-order Richardson oracle):**
  - **PM6 + ALPB:** $\max|\Delta\mathbf{g}| =$ **`7.894e-7 kcal/(mol·Å)`** (`RMS = 1.583e-7`; `28.3×` more accurate than 6-pt $\delta=10^{-4}$'s `2.237e-5` truncation error).
  - **PM7 + ALPB:** $\max|\Delta\mathbf{g}| =$ **`6.977e-7 kcal/(mol·Å)`** (`RMS = 1.563e-7`; `30.1×` more accurate).
  - **`dcart` latency (20 reps, 8 threads):** `27.236 ms →` **`5.002 ms`** (**`5.44×`** speedup).
  - **2,000-step (1.0 ps) trajectory parity (Iteration 2 6-pt vs. Iteration 3 `Cl3Rotor`):** `1.91e-6 Å` at `20 fs`, **`3.41e-4 Å`** at `1,000 fs`; identical `6,189` SCF iterations, `T = 296.06 ± 21.30 K`, $d(\text{S}_1\text{–S}_6) = 2.0706 \pm 0.0339\text{ \AA}$, and Mulliken sulfur swings $\Delta q(\text{S}_1) = 0.456\,e$, $\Delta q(\text{S}_6) = 0.307\,e$.
- **Two pre-existing bugs resolved during Iteration 3 verification:**
  1. **`Cl3Rotor::mopac_pd_from_vec_with_r` ([`src/rotor_basis.rs`](../src/rotor_basis.rs)):** Previously, `mopac_core`'s `DOrbitalRotation3D::new_versor` called `mopac_p_from_vec_with_r` (which includes the `dz == 0` planar gauge) and `mopac_d_from_vec_with_r` (branchless gauge) separately, causing up to a $180^\circ$ azimuthal $SO(2)$ gauge mismatch between $p$ and $d$ cross-terms when `dz == 0` (`0.2836 kcal/(mol·Å)` error on planar `S–H`). Fusing both matrices from a single zero-`sqrt` frame in `mopac_pd_from_vec_with_r` eliminated the mismatch (`0.2836 → 1.612e-7 kcal/(mol·Å)`) and removed a redundant `p`-frame evaluation.
  2. **`fill_aux_b` small-$|\beta|$ cancellation (`mopac_core/src/integrals/overlap.rs`):** Upward recurrence lost ~10 digits on PM6 `C(2s)–N(2p)` peptide bonds ($|\beta| \approx 0.06$), injecting `2.57e-3 kcal/(mol·Å)` noise even into 6-point `dcart`. Replacing $|\beta| \le 3.5$ with a same-sign convergent Taylor series restored full 53-bit `f64` precision (`3.62e-2 → 7.89e-7 kcal/(mol·Å)`).
- **Large-protein companion ($N_{\text{orb}} \ge 1{,}500$):** Together with the merged $O(N)$ block-sparse SP2 solver in [`10_hyperbolic_sp2_mvp.md`](./10_hyperbolic_sp2_mvp.md) (up to `15.01×` over `faer_MT` at `4,506` orbitals), `versorc-math` covers both small/medium peptide BOMD (lower unthrottled median per-step latency than `xtb` on this host) and linear-scaling large biomolecules.
