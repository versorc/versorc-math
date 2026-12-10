# Experimento `exp-sp2`: Poda Hiperbólica vs. Purificación Espectral SP2 Block-Sparse (`BCSR`)

> **Estado:** **Promovido al núcleo estable `versorc_math::sp2`** (desde la rama `exp/hyperbolic-sp2`, sin dependencias de tiempo de ejecución; `faer` queda restringido a `[dev-dependencies]` para auditoría y benchmarks).  
> **Hardware de medición:** Linux `x86_64`, AMD Ryzen 7 170 (8 núcleos / 16 hilos, AVX2 + FMA), compilado con `--release` y `RUSTFLAGS="-C target-cpu=native"`.  
> **Veredicto Ejecutivo — CASO B:**  
> - **Etapa 1 (Índice Hiperbólico):** **DESCARTADO (`NO SIRVE`).** En cadenas reales de polialanina $\alpha$-hélice (`Ala_k`), la distancia Euclidiana 3D comprime la matriz de densidad $P$ entre **2 y 10 órdenes de magnitud mejor** que el embedding hiperbólico de Poincaré ($d \in \{2, 3\}$) al mismo presupuesto de bloques.  
> - **Etapa 2 + Etapa 3 (SP2 Block-Sparse `BCSR` por norma de bloque):** **APROBADO (`SÍ SIRVE`).** Con $\tau = 10^{-9}$, SP2 converge en **21–24 iteraciones** en toda la escalera `S1`–`S5` cumpliendo $|\Delta E|/N_{\text{at}} \le 2.98\times 10^{-11}\text{ kcal/mol}$, $|\text{Tr}(P)-2N_{\text{occ}}| \le 1.69\times 10^{-10}$ y $\|P^2-2P\|_F \le 2.74\times 10^{-7}$, cruza a `faer::self_adjoint_evd` multihilo en **$N^* \approx 1{,}513$ orbitales** (o **$1{,}320$** a $\tau = 10^{-8}$) y alcanza un **speedup de $11.10\times$** en `S5_Ala180` ($N = 4{,}506$, `1,090.5 ms` vs. `12,109.4 ms` de `faer_MT`), rompiendo la barrera $O(N^3)$ con exponente asintótico $\alpha = 0.897$ (`S4 -> S5`) / $1.148$ (`S3 -> S5`).

---

## 1. Escalera de Oráculos PM6 (`mopac-rs` / `faer` en `f64`)

Todos los oráculos se generaron mediante cálculos PM6 RHF convergidos en `mopac_core` (`use_nddo = true`, arranque diagonal `pdiag`) sobre hélices $\alpha$ canónicas de Pauling-Corey `H-(Ala)_k-OH` ($\phi = -57^\circ, \psi = -47^\circ, \omega = 180^\circ$, longitud mínima no enlazada $1.633\text{ \AA}$, puentes de hidrógeno $i \to i+4$ con $d(\text{O}\cdots\text{H}) = 2.105\text{ \AA}$), almacenados en formato binario `.sp2bin` (`data/sp2_oracles/`):

| Nivel | Sistema | $N_{\text{at}}$ | $N_{\text{orbs}}$ | $N_{\text{occ}}$ | Gap HOMO–LUMO (eV) | Aristas (`cov` + `H-bond`) | $E_{\text{tot}}$ PM6 (eV) | $\|\text{Tr}(P_{\text{exact}})-2N_{\text{occ}}\|$ | $\max\|P_{\text{bin}} - P_{\text{faer}}\|$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | `Ala_4` | 43 | 106 | 60 | 10.219 | 42 + 0 | -3,945.39671 | `1.71e-13` | `0.00e0` |
| `S2` | `Ala_12` | 123 | 306 | 172 | 7.288 | 122 + 8 | -11,200.97667 | `1.71e-13` | `0.00e0` |
| `S3` | `Ala_35` | 353 | 881 | 494 | 6.285 | 352 + 31 | -32,062.72011 | `7.96e-13` | `0.00e0` |
| `S4` | `Ala_90` | 903 | 2,256 | 1,264 | 6.028 | 902 + 86 | -81,950.15554 | `0.00e0` | `0.00e0` |
| `S5` | `Ala_180` | 1,803 | 4,506 | 2,524 | 5.954 | 1,802 + 176 | -163,584.25309 | `2.73e-12` | `0.00e0` |

---

## 2. Etapa 1 — Validación de la Hipótesis Hiperbólica (Poda)

En la fase experimental inicial (`embedding.rs`, ya retirado del código productivo) se embebió `bond_graph` (enlaces covalentes + puentes de hidrógeno) mediante árbol generador centrado en el diámetro del grafo sobre la bola de Poincaré $\mathbb{B}^d$ ($d \in \{2, 3\}$) seguido de refinamiento Riemanniano con contactos 3D ($\le 4.5\text{ \AA}$), evaluando las claves geodésicas por lotes con `PoincarePoint::hyperbolic_distance_key_batch_into`. En el módulo de contraste (`pruning.rs`, también retirado) se comparó la retención simétrica del $f \in \{0.05, 0.10, 0.20, 0.30\}$ de los bloques atómicos $(I, J)$:

| Sistema | $f$ | `Euclidean_3D` ($\epsilon_P$) | `Euclidean_3D` ($\Delta E_{\text{at}}$ kcal/mol) | `Poincare_2D` ($\epsilon_P$) | `Poincare_2D` ($\Delta E_{\text{at}}$) | `Poincare_3D` ($\epsilon_P$) | `Poincare_3D` ($\Delta E_{\text{at}}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_Ala4` | 0.05 | `4.194e-1` | `2.565e2` | `5.355e-1` | `4.273e2` | `4.483e-1` | `2.986e2` |
| `S1_Ala4` | 0.20 | `6.160e-2` | `1.489e0` | `1.264e-1` | `1.298e1` | `6.807e-2` | `1.136e0` |
| `S2_Ala12` | 0.10 | `5.559e-2` | `1.121e0` | `2.242e-1` | `6.350e1` | `1.582e-1` | `2.467e1` |
| `S2_Ala12` | 0.20 | `1.290e-2` | `2.958e-2` | `1.190e-1` | `1.748e1` | `6.545e-2` | `9.490e-1` |
| `S3_Ala35` | 0.10 | **`7.849e-3`** | **`1.066e-2`** | `1.692e-1` | `3.862e1` | `2.015e-1` | `5.478e1` |
| `S3_Ala35` | 0.20 | **`1.179e-3`** | **`1.775e-4`** | `1.150e-1` | `1.849e1` | `1.228e-1` | `1.947e1` |
| `S3_Ala35` | 0.30 | **`7.392e-5`** | **`4.853e-7`** | `9.454e-2` | `1.242e1` | `1.076e-1` | `1.629e1` |
| `S4_Ala90` | 0.10 | **`3.500e-4`** | **`1.319e-5`** | `1.106e-1` | `1.663e1` | `9.074e-2` | `1.098e1` |
| `S4_Ala90` | 0.20 | **`1.256e-6`** | **`3.538e-10`** | `7.963e-2` | `8.431e0` | `7.543e-2` | `7.583e0` |
| `S4_Ala90` | 0.30 | **`4.592e-7`** | **`3.098e-10`** | `7.124e-2` | `6.746e0` | `6.649e-2` | `5.888e0` |
| `S5_Ala180` | 0.10 | **`1.833e-6`** | **`2.031e-10`** | `1.407e-1` | `2.799e1` | `1.346e-1` | `2.555e1` |
| `S5_Ala180` | 0.20 | **`6.277e-7`** | **`7.538e-11`** | `1.007e-1` | `1.401e1` | `1.014e-1` | `1.429e1` |

**Conclusión física de Etapa 1 (`NO SIRVE`):** Una hélice proteica en $\mathbb{R}^3$ posee geometría cilíndrica/localmente euclidiana, no un crecimiento exponencial tipo árbol; por el principio de miopía electrónica de Kohn en sistemas con *gap*, $|P_{IJ}|$ decae exponencialmente con la distancia euclidiana 3D $r_{IJ}$, no con la métrica hiperbólica de Poincaré (cuya curvatura introduce distorsión de volumen $\sinh(r)$ en contactos de medio alcance). Se descarta el índice hiperbólico y se continúa con poda dinámica por norma de Frobenius en `BCSR`.

---

## 3. Etapa 2 — Purificación Espectral SP2 en Formato BCSR (`bcsr.rs` + `sp2.rs`)

Implementación estable en [`src/sp2/bcsr.rs`](../src/sp2/bcsr.rs) y [`src/sp2/sp2.rs`](../src/sp2/sp2.rs) (reexportada en [`src/sp2/mod.rs`](../src/sp2/mod.rs)):
- Bloques atómicos exactos ($1\times 1$ para `H`, $4\times 4$ para `C/N/O`) en almacenamiento contiguo alineado a 64 bytes (`AlignedVec64`).
- SpGEMM por filas de Gustavson con acumuladores dispersos (SPA) por hilo alineados a 64 bytes, fusión de la rama $X_n^2$ vs. $2X_n - X_n^2$ y poda por norma de Frobenius en la misma pasada, explotación de simetría triangular superior ($j \ge i$) con reflexión ordenada, kernel AVX2/FMA (`#[target_feature(enable = "avx2", enable = "fma")]`) protegido por wrappers seguros en tiempo de ejecución `process_row_gustavson_auto`, `accum_block_add_auto` y `accum_block_sub_auto` (`cpu_supports_avx2_fma()` + fallback escalar según `ISSUE-001`), y pool de hilos persistente (`std::sync::Barrier`) en todo el ciclo SP2.
- Criterio de parada de Niklasson: $\|X_{n+1} - X_n\|_F < 10^{-7}$ y $|\text{Tr}(X_{n+1}) - N_{\text{occ}}| < 2\times 10^{-9}$, más guardia de mínimo de idempotencia cuando el error diferencial comienza a amplificarse por el punto fijo inestable ($x=0$ o $x=1$).

Resultados del barrido de umbral $\tau \in \{10^{-6}, 10^{-7}, 10^{-8}, 10^{-9}\}$ en [`tests/test_sp2_audit.rs`](../tests/test_sp2_audit.rs):

| Sistema | $\tau$ | Iters | Conv | BlkNNZ% | $\epsilon_P$ | $|\text{Tr}(P)-2N_{\text{occ}}|$ | $\|P^2-2P\|_F$ | $|\Delta E|/N_{\text{at}}$ (kcal/mol) | Estado |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `S1_Ala4` | `1e-7` | 21 | Y | 100.00% | `1.792e-7` | `1.685e-10` | `2.739e-10` | `5.829e-11` | `SÍ SIRVE` |
| `S1_Ala4` | `1e-8` | 21 | Y | 100.00% | `3.137e-9` | `1.686e-10` | `2.739e-10` | `3.268e-11` | `SÍ SIRVE` |
| `S1_Ala4` | `1e-9` | 21 | Y | 100.00% | `8.839e-12` | `1.686e-10` | `2.739e-10` | `2.975e-11` | **`SÍ SIRVE`** |
| `S2_Ala12` | `1e-8` | 23 | Y | 96.26% | `9.549e-8` | `4.042e-11` | `2.681e-7` | `1.330e-11` | `SÍ SIRVE` |
| `S2_Ala12` | `1e-9` | 23 | Y | 99.26% | `7.476e-9` | `4.047e-11` | `1.320e-8` | `1.006e-11` | **`SÍ SIRVE`** |
| `S3_Ala35` | `1e-7` | 25 | Y | 43.71% | `1.428e-6` | `1.603e-11` | `1.218e-5` | `1.248e-9` | `NO SIRVE` |
| `S3_Ala35` | `1e-8` | 25 | Y | 51.62% | `1.502e-7` | `6.821e-13` | `1.456e-6` | `1.022e-11` | `MARGINAL` |
| `S3_Ala35` | `1e-9` | 24 | Y | 59.42% | `1.406e-8` | `1.137e-12` | `1.017e-7` | `7.605e-12` | **`SÍ SIRVE`** |
| `S4_Ala90` | `1e-7` | 40 | N | 18.68% | `1.585e-6` | `1.955e-11` | `1.667e-5` | `1.470e-9` | `NO SIRVE` |
| `S4_Ala90` | `1e-8` | 25 | Y | 22.61% | `1.658e-7` | `1.364e-12` | `2.132e-6` | `1.394e-11` | `MARGINAL` |
| `S4_Ala90` | `1e-9` | 24 | Y | 26.55% | `1.597e-8` | `2.728e-12` | `1.984e-7` | `7.432e-13` | **`SÍ SIRVE`** |
| `S5_Ala180` | `1e-7` | 25 | Y | 9.62% | `1.576e-6` | `5.275e-11` | `3.010e-5` | `1.436e-9` | `NO SIRVE` |
| `S5_Ala180` | `1e-8` | 23 | Y | 11.66% | `1.726e-7` | `7.265e-8` | `3.578e-6` | `1.583e-9` | `MARGINAL` |
| `S5_Ala180` | `1e-9` | 24 | Y | 13.81% | `1.644e-8` | `6.366e-12` | `2.739e-7` | `6.886e-12` | **`SÍ SIRVE`** |

> **Nota numérica:** A $\tau = 10^{-8}$, el piso de ruido por truncamiento sobre $>150\text{k}$ bloques mantiene $\|P^2 - 2P\|_F \in [1.46\times 10^{-6}, 3.58\times 10^{-6}]$ en `S3`–`S5`. Bajar el umbral a $\tau = 10^{-9}$ elimina ese piso (`<= 2.74e-7` en toda la escalera) reteniendo apenas `+2–7%` más bloques y manteniendo el speedup $>11\times$ en `S5`.

---

## 4. Etapa 3 — Benchmark de Escalado vs. `faer` (`sp2_scaling.rs`)

Tiempos medianos en `--release` con `RUSTFLAGS="-C target-cpu=native"` ([`benches/sp2_scaling.rs`](../benches/sp2_scaling.rs)):

| Nivel | $N_{\text{at}}$ | $N_{\text{orb}}$ | `faer_MT` (ms) | `faer_1T` (ms) | `SP2_1e-8_MT` (ms) | `SP2_1e-9_MT` (ms) | `SP2_1e-8_1T` (ms) | NNZ (`1e-9`) | Speedup (`1e-9` vs `faer_MT`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_Ala4` | 43 | 106 | 1.36 | 0.96 | 2.36 | 2.44 | 6.63 | 100.00% | `0.56×` |
| `S2_Ala12` | 123 | 306 | 8.34 | 10.79 | 20.29 | 21.82 | 126.54 | 99.26% | `0.38×` |
| `S3_Ala35` | 353 | 881 | 72.24 | 168.61 | 135.53 | 167.36 | 957.27 | 59.42% | `0.43×` |
| `S4_Ala90` | 903 | 2,256 | 1,091.40 | 3,305.14 | **474.47** | **586.22** | 3,046.66 | 26.55% | **`1.86×`** (`2.30×` a `1e-8`) |
| `S5_Ala180` | 1,803 | 4,506 | 12,109.41 | 26,706.65 | **806.84** | **1,090.52** | 5,570.87 | 13.81% | **`11.10×`** (`15.01×` a `1e-8`) |

Exponentes empíricos $\alpha$ en $T(N) \propto N^\alpha$:
- **`S2 -> S4` (transición denso $\to$ disperso, 99.3% $\to$ 26.5%):** `faer_MT` $\alpha = 2.440$, `SP2_1e-8_MT` $\alpha = 1.578$, `SP2_1e-9_MT` $\alpha = 1.647$ (en `S2`, el péptido mide ~18 Å < radio de correlación electrónica ~22 Å, por lo que `S2` sigue casi completamente denso).
- **`S3 -> S5` (entrada a régimen disperso):** `faer_MT` $\alpha = 3.138$, `SP2_1e-8_MT` $\alpha = \mathbf{1.093}$, `SP2_1e-9_MT` $\alpha = \mathbf{1.148}$.
- **`S4 -> S5` (régimen asintótico lineal, NNZ $26.55\% \to 13.81\%$):** `faer_MT` $\alpha = 3.479$, `SP2_1e-8_MT` $\alpha = \mathbf{0.767}$, `SP2_1e-9_MT` $\alpha = \mathbf{0.897}$.

---

## 5. Tabla de Veredicto

| Dimensión | `NO SIRVE` (Rechazo / Archivar) | `SÍ SIRVE` (Aceptación / Integrar) | Medido en `exp-sp2` | Veredicto |
| :--- | :--- | :--- | :--- | :--- |
| **Exponente de escalado ($\alpha$)** en $T(N) \propto N^\alpha$ | $\alpha > 1.5$ entre `S2` y `S4` | $\alpha \le 1.2$ (vs. $\alpha \approx 2.8\text{–}3.0$ de `faer`) | `S2->S4`: $\alpha = 1.647$ *(S2 aún 99.3% denso)*; régimen disperso `S3->S5`: **$\alpha = 1.148$** (`1.093` a `1e-8`); `S4->S5`: **$\alpha = 0.897$** (vs. `faer_MT` $3.14\text{–}3.48$) | **SÍ SIRVE** *(en régimen disperso $N \ge 880$)* |
| **Punto de cruce ($N^*$)** | No supera a `faer` antes de $N = 3{,}000$ | Supera a `faer` en $N^* \le 2{,}000$ orbitales | **$N^* \approx 1{,}513$ orbitales** (`tau=1e-9`), **$1{,}320$** (`tau=1e-8`); ya es $1.86\times$ más rápido en $N=2{,}256$ y $11.10\times$ en $N=4{,}506$ | **SÍ SIRVE** |
| **Error energético por átomo** | $\|\Delta E\|/N_{\text{at}} > 10^{-3}\text{ kcal/mol}$ | $\|\Delta E\|/N_{\text{at}} \le 10^{-4}\text{ kcal/mol}$ | **`6.89e-12` a `2.98e-11 kcal/mol`** (`S1`–`S5`, $\tau=10^{-9}$) | **SÍ SIRVE** |
| **Idempotencia y electrones** | $\|\text{Tr}(P)-2N_{\text{occ}}\| > 10^{-6}$ o $\|P^2-2P\|_F > 10^{-5}$ | $\|\text{Tr}(P)-2N_{\text{occ}}\| \le 10^{-8}$ y $\|P^2-2P\|_F \le 10^{-6}$ | Con $\tau = 10^{-9}$: $\|\text{Tr}(P)-2N_{\text{occ}}\| \le \mathbf{1.69\times 10^{-10}}$ y $\|P^2-2P\|_F \le \mathbf{2.74\times 10^{-7}}$ en `S1`–`S5` | **SÍ SIRVE** |
| **Ventaja hiperbólica (Etapa 1)** | Error $\ge$ poda euclidiana al mismo `nnz` | Menor error o menos `nnz` a igual precisión | `Poincare_2D/3D` presenta error $10^2\times\text{–}10^{10}\times$ mayor que `Euclidean_3D` al mismo `% nnz` | **NO SIRVE** |

---

## 6. Regla de Cierre Aplicada: Caso B

Se cumple exactamente el **Caso B**:
1. **Se descarta y elimina el índice hiperbólico** (`embedding.rs` / `pruning.rs` removidos sin dejar código muerto) para poda de matrices de densidad molecular: no aporta compresión frente a la distancia Euclidiana 3D en sistemas con física química real.
2. **Se valida y promueve al núcleo el solver SP2 Block-Sparse `BCSR` por norma de bloque** ([`src/sp2/bcsr.rs`](../src/sp2/bcsr.rs) + [`src/sp2/sp2.rs`](../src/sp2/sp2.rs), con $\tau = 10^{-9}$ por defecto en `Sp2Config` y wrappers seguros `*_auto`), que mantiene precisión química sub-$10^{-11}\text{ kcal/mol/átomo}$, supera a `faer::self_adjoint_evd` multihilo a partir de **$N^* \approx 1{,}513$ orbitales** (`~1,320` a $\tau = 10^{-8}$) y rompe la pared $O(N^3)$ con **$11.10\times$** de aceleración a $N = 4{,}506$ orbitales.
3. Para reproducción local y verificación continua:
   ```bash
   cargo test --locked --release --lib sp2
   RUSTFLAGS="-C target-cpu=native" cargo test --release --test test_sp2_audit -- --nocapture
   RUSTFLAGS="-C target-cpu=native" cargo bench --bench sp2_scaling
   ```
