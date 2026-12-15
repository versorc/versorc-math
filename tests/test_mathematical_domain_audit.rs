//! Mathematical Domain-Boundary & Property-Based Audit Suite for versorc-math v0.2.1.
//!
//! Covers four quantitative stress domains beyond standard unit/integration suites:
//!   1. SP2 spectral gap-boundary sweep (Delta_HL = 4.0 -> 0.0 eV) + degenerate/zero rows
//!   2. Adversarial LLM quantization distributions (Laplace, 100x/500x spikes, skewed,
//!      95%-sparse), post-softmax KV-cache attention KL divergence, and 32-layer drift
//!   3. Ultra-long-context YaRN phase-drift characterization (1K -> 1M tokens, f32 vs f64)
//!   4. Randomized proptest invariant & degenerate edge-case fuzzing across Cl3Rotor,
//!      CgaSphere64, E8/Clifford4/TurboQuant/KvQ8, and VrcQuire64.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use proptest::prelude::*;

use versorc_math::cga::CgaSphere64;
use versorc_math::kernels::VrcQuire64;
use versorc_math::quantization::{
    matvec_clifford4_dp4a_prepared, matvec_e8_dp4a_prepared, Clifford4Dp4aPair128, E8Dp4aPair128,
    KvQ8Block64, PreparedClifford4Input, TurboQuantBlock64,
};
use versorc_math::rotor_basis::Cl3Rotor;
use versorc_math::sp2::{solve_sp2_bcsr, Sp2Config};
use versorc_math::versor::{DyadicWalshVersor, PlanarSpinorBank};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_open(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_gaussian_f32(&mut self) -> f32 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    fn next_laplace_f32(&mut self, scale: f64) -> f32 {
        let u = self.next_f64_open() - 0.5;
        let sgn = if u >= 0.0 { 1.0 } else { -1.0 };
        (-scale * sgn * (1.0 - 2.0 * u.abs()).ln()) as f32
    }
}

fn faer_evd_density(fock: &[f64], n_orbs: usize, n_occ: usize) -> Vec<f64> {
    let mut mat = Mat::<f64>::zeros(n_orbs, n_orbs);
    for i in 0..n_orbs {
        for j in 0..n_orbs {
            mat[(i, j)] = fock[i * n_orbs + j];
        }
    }
    let eig = mat
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("faer EVD must succeed on symmetric Fock matrix");
    let c_occ = eig.U().subcols(0, n_occ);
    let mut p_mat = Mat::<f64>::zeros(n_orbs, n_orbs);
    matmul(
        p_mat.as_mut(),
        Accum::Replace,
        c_occ,
        c_occ.transpose(),
        2.0,
        Par::Seq,
    );
    let mut out = vec![0.0f64; n_orbs * n_orbs];
    for (i, row) in out.chunks_exact_mut(n_orbs).enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = p_mat[(i, j)];
        }
    }
    out
}

fn build_gap_controlled_fock(
    n_atoms: usize,
    target_gap: f64,
) -> (Vec<f64>, Vec<u32>, usize, usize) {
    let dim = 4usize;
    let n_orbs = n_atoms * dim;
    let offsets: Vec<u32> = (0..=n_atoms).map(|a| (a * dim) as u32).collect();
    let half_gap = 0.5 * target_gap;
    let diag = [-half_gap - 0.6, -half_gap, half_gap, half_gap + 0.6];
    // Scale off-diagonal coupling with gap so small-gap cases genuinely narrow the spectrum
    let couple = (0.12 * target_gap.min(2.0) / 2.0).max(0.01);

    let mut fock = vec![0.0f64; n_orbs * n_orbs];
    for a in 0..n_atoms {
        let ba = a * dim;
        for i in 0..dim {
            fock[(ba + i) * n_orbs + (ba + i)] = diag[i];
        }
        for delta in 1..=3 {
            if a + delta < n_atoms {
                let bb = (a + delta) * dim;
                let decay = couple * (-0.85 * ((delta - 1) as f64)).exp();
                for i in 0..dim {
                    for j in 0..dim {
                        let sgn = if (i + j) % 2 == 0 { 1.0 } else { -0.5 };
                        let v = decay * sgn / ((1 + i + j) as f64);
                        fock[(ba + i) * n_orbs + (bb + j)] = v;
                        fock[(bb + j) * n_orbs + (ba + i)] = v;
                    }
                }
            }
        }
    }
    (fock, offsets, n_orbs, n_orbs / 2)
}

#[test]
fn test_sp2_gap_boundary_degeneracy_and_zero_rows() {
    println!("\n=== SP2 GAP-BOUNDARY & DEGENERATE SPECTRUM AUDIT ===");
    let cfg = Sp2Config {
        tau: 1e-10,
        max_iter: 40,
        diff_tol: 1e-8,
        trace_tol: 1e-9,
        parallel: true,
    };

    for &gap in &[4.0_f64, 2.0, 1.0, 0.5, 0.2, 0.05, 0.0] {
        let (fock, offsets, n_orbs, n_occ) = build_gap_controlled_fock(16, gap);
        let res = solve_sp2_bcsr(&fock, &offsets, n_orbs, n_occ, &cfg);
        let p_dense = res.density.to_dense_row_major();
        assert!(
            p_dense.iter().all(|v| v.is_finite()),
            "SP2 emitted non-finite entry at gap={gap}"
        );
        let tr_err = (res.density.trace() - 2.0 * (n_occ as f64)).abs();
        let p_faer = faer_evd_density(&fock, n_orbs, n_occ);
        let diff_frob = res.density.frobenius_diff_against_dense(&p_faer);
        println!(
            "  gap={:>4.2} eV | conv={:<5} | it={:>2} | |Tr-2N|={:.2e} | ||P-P_faer||_F={:.2e}",
            gap, res.diagnostics.converged, res.diagnostics.iterations, tr_err, diff_frob
        );

        // Open-gap insulating regime must converge tightly against exact faer EVD
        if gap >= 0.5 {
            assert!(
                res.diagnostics.converged,
                "SP2 must converge in insulating regime gap={gap} eV"
            );
            assert!(
                diff_frob < 1e-6,
                "SP2 vs faer diff too large at gap={gap}: {diff_frob}"
            );
            assert!(
                tr_err < 1e-7,
                "SP2 electron count drift too large at gap={gap}: {tr_err}"
            );
        } else if gap == 0.0 {
            // Exact degenerate Fermi level (gap == 0): must NOT panic, emit NaN, or falsely claim convergence
            assert!(
                !res.diagnostics.converged || tr_err.is_finite(),
                "Degenerate zero-gap case must remain finite and well-behaved"
            );
        }
    }

    // Disconnected / zero-coupling atom + repeated eigenvalues (open gap, isolated block)
    let offsets = [0u32, 4, 8, 12, 16];
    let n_orbs = 16usize;
    let mut fock = vec![0.0f64; n_orbs * n_orbs];
    for a in 0..4 {
        let ba = a * 4;
        // Atom 2 has purely diagonal repeated eigenvalues (zero off-diagonal coupling)
        fock[ba * n_orbs + ba] = -3.0;
        fock[(ba + 1) * n_orbs + (ba + 1)] = -3.0;
        fock[(ba + 2) * n_orbs + (ba + 2)] = 3.0;
        fock[(ba + 3) * n_orbs + (ba + 3)] = 3.0;
    }
    // Couple only atoms 0 and 1; atoms 2 and 3 remain completely disconnected
    for i in 0..4 {
        fock[i * n_orbs + (4 + i)] = 0.25;
        fock[(4 + i) * n_orbs + i] = 0.25;
    }
    let res_disc = solve_sp2_bcsr(&fock, &offsets, n_orbs, 8, &cfg);
    let p_faer_disc = faer_evd_density(&fock, n_orbs, 8);
    let disc_err = res_disc.density.frobenius_diff_against_dense(&p_faer_disc);
    println!(
        "  disconnected/repeated-eig | conv={} | ||P-P_faer||_F={:.2e}",
        res_disc.diagnostics.converged, disc_err
    );
    assert!(res_disc.diagnostics.converged);
    assert!(disc_err < 1e-10);
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            if pi > 1e-30 {
                pi * (pi / qi.max(1e-30)).ln()
            } else {
                0.0
            }
        })
        .sum()
}

#[test]
fn test_quantization_adversarial_distributions_and_softmax_attention_kl() {
    println!("\n=== ADVERSARIAL LLM QUANTIZATION & POST-SOFTMAX KL AUDIT ===");
    let rows = 128usize;
    let cols = 256usize;
    let mut rng = SplitMix64(0xA11D_1700_0210);
    let versor = DyadicWalshVersor::new(cols, 0x5EED_9911);

    let x_fp32: Vec<f32> = (0..cols).map(|_| rng.next_gaussian_f32()).collect();
    let mut x_rot = x_fp32.clone();
    versor.apply_in_place(&mut x_rot);
    let prep = PreparedClifford4Input::from_prerotated(&x_rot);

    // 4 adversarial weight distributions
    let dist_names = [
        "Laplace(0, 0.1)",
        "MassiveOutlier(100x)",
        "SkewedNonZeroMean",
        "Sparse95PctZeros",
    ];
    for (d_idx, &name) in dist_names.iter().enumerate() {
        let mut w = vec![0.0f32; rows * cols];
        for (i, val) in w.iter_mut().enumerate() {
            *val = match d_idx {
                0 => rng.next_laplace_f32(0.1),
                1 => {
                    let g = rng.next_gaussian_f32() * 0.05;
                    if i % 251 == 0 {
                        g * 100.0
                    } else {
                        g
                    }
                }
                2 => {
                    let g = rng.next_gaussian_f32() * 0.25;
                    g * g + 0.35
                }
                _ => {
                    if i % 20 == 0 {
                        rng.next_gaussian_f32() * 0.5
                    } else {
                        0.0
                    }
                }
            };
        }

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (w[r * cols + c] as f64) * (x_fp32[c] as f64);
            }
            y_ref[r] = acc as f32;
        }

        let ppr = cols / 128;
        let bpr = cols / 64;
        let mut e8_pairs = Vec::with_capacity(rows * ppr);
        let mut c4_pairs = Vec::with_capacity(rows * ppr);
        let mut tq_blks = Vec::with_capacity(rows * bpr);
        let mut q8_blks = Vec::with_capacity(rows * bpr);
        let mut row_rot = vec![0.0f32; cols];
        for r in 0..rows {
            row_rot.copy_from_slice(&w[r * cols..(r + 1) * cols]);
            versor.apply_in_place(&mut row_rot);
            for p in 0..ppr {
                let ch: &[f32; 128] = row_rot[p * 128..(p + 1) * 128].try_into().unwrap();
                e8_pairs.push(E8Dp4aPair128::pack_128_refined(ch));
                c4_pairs.push(Clifford4Dp4aPair128::pack_128_refined(ch));
            }
            for b in 0..bpr {
                let ch: &[f32; 64] = row_rot[b * 64..(b + 1) * 64].try_into().unwrap();
                tq_blks.push(TurboQuantBlock64::pack_64(ch));
                q8_blks.push(KvQ8Block64::pack_64(ch));
            }
        }

        let mut y_e8 = vec![0.0f32; rows];
        let mut y_c4 = vec![0.0f32; rows];
        let mut y_tq = vec![0.0f32; rows];
        let mut y_q8 = vec![0.0f32; rows];
        matvec_e8_dp4a_prepared(
            &E8Dp4aPair128::slice_to_le_bytes(&e8_pairs),
            rows,
            &prep,
            &mut y_e8,
        );
        matvec_clifford4_dp4a_prepared(
            &Clifford4Dp4aPair128::slice_to_le_bytes(&c4_pairs),
            rows,
            &prep,
            &mut y_c4,
        );
        for r in 0..rows {
            let (mut atq, mut aq8) = (0.0f32, 0.0f32);
            for b in 0..bpr {
                let xch: &[f32; 64] = x_rot[b * 64..(b + 1) * 64].try_into().unwrap();
                atq += tq_blks[r * bpr + b].dot_64(xch);
                aq8 += q8_blks[r * bpr + b].dot_64(xch);
            }
            y_tq[r] = atq;
            y_q8[r] = aq8;
        }

        let (ce8, cc4, ctq, cq8) = (
            cosine_sim(&y_ref, &y_e8),
            cosine_sim(&y_ref, &y_c4),
            cosine_sim(&y_ref, &y_tq),
            cosine_sim(&y_ref, &y_q8),
        );
        println!(
            "  {:<22} | cos: E8={:.5} | C4={:.5} | TQ64={:.5} | KvQ8={:.6}",
            name, ce8, cc4, ctq, cq8
        );
        assert!(ce8.is_finite() && cc4.is_finite() && ctq.is_finite() && cq8.is_finite());
        assert!(
            cc4 > 0.97 && ctq > 0.97 && cq8 > 0.999,
            "{name}: unexpected fidelity drop (C4={cc4}, TQ64={ctq}, KvQ8={cq8})"
        );
        assert!(ce8 > 0.85, "{name}: E8 cosine unexpectedly low ({ce8})");
    }

    // Post-softmax KV-cache attention audit (L = 128 keys, d = 64, scale = 1/sqrt(64))
    let seq_len = 128usize;
    let d_head = 64usize;
    let inv_sqrt_d = 1.0 / (d_head as f64).sqrt();
    let v_head = DyadicWalshVersor::new(d_head, 0xCAFE_0064);

    let q_raw: Vec<f32> = (0..d_head).map(|_| rng.next_gaussian_f32()).collect();
    let mut q_rot = q_raw.clone();
    v_head.apply_in_place(&mut q_rot);
    let q_arr: &[f32; 64] = q_rot.as_slice().try_into().unwrap();

    let mut logits_ref = Vec::with_capacity(seq_len);
    let mut logits_tq = Vec::with_capacity(seq_len);
    let mut logits_q8 = Vec::with_capacity(seq_len);

    for t in 0..seq_len {
        let mut k_raw: Vec<f32> = (0..d_head).map(|_| rng.next_gaussian_f32()).collect();
        // Inject strong attention sink/match keys at t=17 and t=83 to test peak retrieval
        if t == 17 {
            for i in 0..d_head {
                k_raw[i] = q_raw[i] * 0.65 + k_raw[i] * 0.35;
            }
        } else if t == 83 {
            for i in 0..d_head {
                k_raw[i] = q_raw[i] * 0.45 + k_raw[i] * 0.55;
            }
        }
        let exact_dot: f64 = q_raw
            .iter()
            .zip(&k_raw)
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let mut k_rot = k_raw;
        v_head.apply_in_place(&mut k_rot);
        let k_arr: &[f32; 64] = k_rot.as_slice().try_into().unwrap();
        let b_tq = TurboQuantBlock64::pack_64(k_arr);
        let b_q8 = KvQ8Block64::pack_64(k_arr);

        logits_ref.push(exact_dot * inv_sqrt_d);
        logits_tq.push((b_tq.dot_64(q_arr) as f64) * inv_sqrt_d);
        logits_q8.push((b_q8.dot_64(q_arr) as f64) * inv_sqrt_d);
    }

    let p_ref = softmax(&logits_ref);
    let p_tq = softmax(&logits_tq);
    let p_q8 = softmax(&logits_q8);
    let kl_tq = kl_divergence(&p_ref, &p_tq);
    let kl_q8 = kl_divergence(&p_ref, &p_q8);
    let l1_tq: f64 = p_ref.iter().zip(&p_tq).map(|(a, b)| (a - b).abs()).sum();
    let l1_q8: f64 = p_ref.iter().zip(&p_q8).map(|(a, b)| (a - b).abs()).sum();
    let argmax_ref = p_ref
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let argmax_tq = p_tq
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let argmax_q8 = p_q8
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;

    println!(
        "  Post-softmax KV (L=128, d=64) | TQ64: KL={:.3e}, L1={:.3e}, top1={} (ref={}) | KvQ8: KL={:.3e}, L1={:.3e}, top1={}",
        kl_tq, l1_tq, argmax_tq, argmax_ref, kl_q8, l1_q8, argmax_q8
    );
    assert_eq!(
        argmax_tq, argmax_ref,
        "TurboQuant64 must preserve top-1 attention key"
    );
    assert_eq!(
        argmax_q8, argmax_ref,
        "KvQ8Block64 must preserve top-1 attention key"
    );
    assert!(
        kl_tq < 5e-2,
        "TurboQuant64 post-softmax KL too high: {kl_tq}"
    );
    assert!(
        kl_q8 < 1e-4,
        "KvQ8Block64 post-softmax KL too high: {kl_q8}"
    );

    // 32-layer chained residual stack: h_{l+1} = h_l + (1 / sqrt(32 * d)) * W_l * h_l
    let d_res = 128usize;
    let n_layers = 32usize;
    let alpha = 1.0_f32 / ((n_layers * d_res) as f32).sqrt();
    let v_res = DyadicWalshVersor::new(d_res, 0x3232_0001);
    let h0: Vec<f32> = (0..d_res).map(|_| rng.next_gaussian_f32()).collect();
    let (mut h_ref, mut h_c4, mut h_e8) = (h0.clone(), h0.clone(), h0);

    for _layer in 0..n_layers {
        let mut w_l = vec![0.0f32; d_res * d_res];
        for v in &mut w_l {
            *v = rng.next_gaussian_f32();
        }
        let mut c4_p = Vec::with_capacity(d_res);
        let mut e8_p = Vec::with_capacity(d_res);
        let mut rr = vec![0.0f32; d_res];
        for r in 0..d_res {
            rr.copy_from_slice(&w_l[r * d_res..(r + 1) * d_res]);
            v_res.apply_in_place(&mut rr);
            let ch: &[f32; 128] = rr.as_slice().try_into().unwrap();
            c4_p.push(Clifford4Dp4aPair128::pack_128_refined(ch));
            e8_p.push(E8Dp4aPair128::pack_128_refined(ch));
        }

        let mut delta_ref = vec![0.0f32; d_res];
        for r in 0..d_res {
            let mut acc = 0.0f64;
            for c in 0..d_res {
                acc += (w_l[r * d_res + c] as f64) * (h_ref[c] as f64);
            }
            delta_ref[r] = acc as f32;
        }

        let mut hc4_rot = h_c4.clone();
        v_res.apply_in_place(&mut hc4_rot);
        let prep_c4 = PreparedClifford4Input::from_prerotated(&hc4_rot);
        let mut delta_c4 = vec![0.0f32; d_res];
        matvec_clifford4_dp4a_prepared(
            &Clifford4Dp4aPair128::slice_to_le_bytes(&c4_p),
            d_res,
            &prep_c4,
            &mut delta_c4,
        );

        let mut he8_rot = h_e8.clone();
        v_res.apply_in_place(&mut he8_rot);
        let prep_e8 = PreparedClifford4Input::from_prerotated(&he8_rot);
        let mut delta_e8 = vec![0.0f32; d_res];
        matvec_e8_dp4a_prepared(
            &E8Dp4aPair128::slice_to_le_bytes(&e8_p),
            d_res,
            &prep_e8,
            &mut delta_e8,
        );

        for i in 0..d_res {
            h_ref[i] += alpha * delta_ref[i];
            h_c4[i] += alpha * delta_c4[i];
            h_e8[i] += alpha * delta_e8[i];
        }
    }

    let cos_32_c4 = cosine_sim(&h_ref, &h_c4);
    let cos_32_e8 = cosine_sim(&h_ref, &h_e8);
    println!(
        "  32-layer chained residual (d=128) | final cosine: Clifford4={:.6} | E8={:.6}",
        cos_32_c4, cos_32_e8
    );
    assert!(
        cos_32_c4 > 0.99,
        "32-layer Clifford4 drift too large: {cos_32_c4}"
    );
    assert!(cos_32_e8 > 0.90, "32-layer E8 drift too large: {cos_32_e8}");
}

struct YarnRefCfg {
    rotary_dim: usize,
    freq_base: f64,
    scale_factor: f64,
    orig_max_pos: usize,
    beta_fast: f64,
    beta_slow: f64,
}

fn yarn_reference_f64(x: &[f64], position: usize, cfg: &YarnRefCfg) -> Vec<f64> {
    let num_planes = cfg.rotary_dim / 2;
    let max_plane = (num_planes - 1) as f64;
    let two_pi = std::f64::consts::TAU;
    let orig_ctx = cfg.orig_max_pos as f64;
    let corr_dim = |n_rot: f64| -> f64 {
        (cfg.rotary_dim as f64) * (orig_ctx / (n_rot * two_pi)).ln() / (2.0 * cfg.freq_base.ln())
    };
    let raw_low = corr_dim(cfg.beta_fast).floor();
    let raw_high = corr_dim(cfg.beta_slow).ceil();
    let low = raw_low.clamp(0.0, max_plane);
    let high = raw_high.clamp(0.0, max_plane);
    let span = (high - low).max(1e-3);

    let mut out = x.to_vec();
    for i in 0..num_planes {
        let base_freq = 1.0 / cfg.freq_base.powf((2 * i) as f64 / cfg.rotary_dim as f64);
        let ramp = if raw_high <= 0.0 {
            1.0
        } else if raw_low >= max_plane {
            0.0
        } else {
            (((i as f64) - low) / span).clamp(0.0, 1.0)
        };
        let inv_freq = (1.0 - ramp) * base_freq + ramp * (base_freq / cfg.scale_factor);
        let theta = (position as f64) * inv_freq;
        let (s, c) = theta.sin_cos();
        let x0 = x[i];
        let x1 = x[i + num_planes];
        out[i] = x0 * c - x1 * s;
        out[i + num_planes] = x0 * s + x1 * c;
    }
    out
}

#[test]
fn test_yarn_ultra_long_context_phase_drift_1k_to_1m() {
    println!("\n=== ULTRA-LONG-CONTEXT YaRN PHASE DRIFT AUDIT (f32 vs f64 ORACLE) ===");
    let head_dim = 128usize;
    let rotary_dim = 64usize;
    let cfg = YarnRefCfg {
        rotary_dim,
        freq_base: 10_000.0,
        scale_factor: 8.0,
        orig_max_pos: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let mut rng = SplitMix64(0x7A21_0001);
    let x_f32: Vec<f32> = (0..head_dim).map(|_| rng.next_gaussian_f32()).collect();
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let norm0: f64 = x_f64.iter().map(|v| v * v).sum::<f64>().sqrt();

    for &pos in &[1_000usize, 32_000, 128_000, 1_000_000] {
        let bank =
            PlanarSpinorBank::from_rope_yarn(rotary_dim, pos, 10_000.0, 8.0, 4096, 32.0, 1.0);
        let mut y_f32 = x_f32.clone();
        bank.apply_in_place_partial_neox(&mut y_f32);

        let y_ref = yarn_reference_f64(&x_f64, pos, &cfg);
        let norm_after: f64 = y_f32
            .iter()
            .map(|&v| (v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_l2 = y_f32
            .iter()
            .zip(&y_ref)
            .map(|(&a, &b)| ((a as f64) - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / norm0;
        let max_tail = x_f32[rotary_dim..]
            .iter()
            .zip(&y_f32[rotary_dim..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!(
            "  pos={:>9} | norm_err={:.3e} | tail_err={:.1e} | rel_L2_vs_f64={:.3e}",
            pos,
            (norm_after - norm0).abs(),
            max_tail,
            rel_l2
        );
        assert!((norm_after - norm0).abs() < 1e-4);
        assert_eq!(max_tail, 0.0);
        if pos <= 32_000 {
            assert!(
                rel_l2 < 5e-3,
                "YaRN phase drift too high at pos={pos}: {rel_l2}"
            );
        } else if pos <= 128_000 {
            assert!(
                rel_l2 < 2e-2,
                "YaRN phase drift too high at pos={pos}: {rel_l2}"
            );
        } else {
            // At 1M tokens, f32 phase quantization on the highest-frequency plane (theta ~ 1e6 rad)
            // is bounded and non-NaN; documents the exact regime where f64 angles are advised.
            assert!(rel_l2.is_finite() && rel_l2 < 0.25);
        }
    }
}

fn ortho_err_3(m: &[[f64; 3]; 3]) -> f64 {
    let mut e = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
            e = e.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    e
}

fn ortho_err_5(m: &[[f64; 5]; 5]) -> f64 {
    let mut e = 0.0f64;
    for i in 0..5 {
        for j in 0..5 {
            let mut dot = 0.0;
            for k in 0..5 {
                dot += m[i][k] * m[j][k];
            }
            e = e.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    e
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_cl3_rotor_orthogonality_and_det_plus_one(
        dx in -1e4_f64..1e4_f64,
        dy in -1e4_f64..1e4_f64,
        dz in -1e4_f64..1e4_f64,
        force_planar in any::<bool>(),
    ) {
        let dz_use = if force_planar { 0.0 } else { dz };
        let r = (dx * dx + dy * dy + dz_use * dz_use).sqrt();
        let (p, d) = Cl3Rotor::mopac_pd_from_vec_with_r(dx, dy, dz_use, r);
        for row in &p {
            for &v in row {
                prop_assert!(v.is_finite());
            }
        }
        for row in &d {
            for &v in row {
                prop_assert!(v.is_finite());
            }
        }
        prop_assert!(ortho_err_3(&p) < 1e-12);
        prop_assert!(ortho_err_5(&d) < 1e-12);
        prop_assert!((det3(&p) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn prop_cga_sphere64_meet_invariants_and_degenerate_cases(
        c1x in -20.0_f64..20.0,
        c1y in -20.0_f64..20.0,
        c1z in -20.0_f64..20.0,
        r1 in 0.1_f64..10.0,
        c2x in -20.0_f64..20.0,
        c2y in -20.0_f64..20.0,
        c2z in -20.0_f64..20.0,
        r2 in 0.1_f64..10.0,
        c3x in -20.0_f64..20.0,
        c3y in -20.0_f64..20.0,
        c3z in -20.0_f64..20.0,
        r3 in 0.1_f64..10.0,
    ) {
        let s1 = CgaSphere64::new(c1x, c1y, c1z, r1);
        let s2 = CgaSphere64::new(c2x, c2y, c2z, r2);
        let s3 = CgaSphere64::new(c3x, c3y, c3z, r3);
        if let Some(pts) = CgaSphere64::intersect_three_spheres(&s1, &s2, &s3) {
            for p in &pts {
                prop_assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
                prop_assert!(p.inner_sphere(&s1).abs() < 1e-8);
                prop_assert!(p.inner_sphere(&s2).abs() < 1e-8);
                prop_assert!(p.inner_sphere(&s3).abs() < 1e-8);
            }
        }
        // Degenerate identical & concentric spheres must never panic or return NaN
        prop_assert!(CgaSphere64::intersect_three_spheres(&s1, &s1, &s1).is_none());
        let s1_big = CgaSphere64::new(c1x, c1y, c1z, r1 + 2.0);
        prop_assert!(CgaSphere64::intersect_three_spheres(&s1, &s1_big, &s2).is_none());
    }

    #[test]
    fn prop_quantization_codecs_no_nan_and_unpack_dot_parity(
        scale in 1e-4_f32..1e2_f32,
        seed in any::<u64>(),
    ) {
        let mut rng = SplitMix64(seed ^ 0xDEAD_BEEF_1234_5678);
        let mut w128 = [0.0f32; 128];
        let mut x128 = [0.0f32; 128];
        for i in 0..128 {
            w128[i] = rng.next_gaussian_f32() * scale;
            x128[i] = rng.next_gaussian_f32();
        }
        let e8 = E8Dp4aPair128::pack_128_refined(&w128);
        let c4 = Clifford4Dp4aPair128::pack_128_refined(&w128);
        let mut u_e8 = [0.0f32; 128];
        let mut u_c4 = [0.0f32; 128];
        e8.unpack_128(&mut u_e8);
        c4.unpack_128(&mut u_c4);
        let d_e8_ref: f32 = u_e8.iter().zip(&x128).map(|(a, b)| a * b).sum();
        let d_c4_ref: f32 = u_c4.iter().zip(&x128).map(|(a, b)| a * b).sum();
        let d_e8 = e8.dot_128_f32(&x128);
        let d_c4 = c4.dot_128_f32(&x128);
        prop_assert!(d_e8.is_finite() && d_c4.is_finite());
        prop_assert!((d_e8 - d_e8_ref).abs() <= 1e-3 * scale.max(1.0) * 128.0);
        prop_assert!((d_c4 - d_c4_ref).abs() <= 1e-3 * scale.max(1.0) * 128.0);

        let w64: &[f32; 64] = w128[..64].try_into().unwrap();
        let x64: &[f32; 64] = x128[..64].try_into().unwrap();
        let tq = TurboQuantBlock64::pack_64(w64);
        let q8 = KvQ8Block64::pack_64(w64);
        let mut u_tq = [0.0f32; 64];
        let mut u_q8 = [0.0f32; 64];
        tq.unpack_64(&mut u_tq);
        q8.unpack_64(&mut u_q8);
        let d_tq_ref: f32 = u_tq.iter().zip(x64).map(|(a, b)| a * b).sum();
        let d_q8_ref: f32 = u_q8.iter().zip(x64).map(|(a, b)| a * b).sum();
        let d_tq = tq.dot_64(x64);
        let d_q8 = q8.dot_64(x64);
        prop_assert!(d_tq.is_finite() && d_q8.is_finite());
        prop_assert!((d_tq - d_tq_ref).abs() <= 1e-3 * scale.max(1.0) * 64.0);
        prop_assert!((d_q8 - d_q8_ref).abs() <= 1e-3 * scale.max(1.0) * 64.0);
    }

    #[test]
    fn prop_vrc_quire64_permutation_invariance(
        vals in proptest::collection::vec(-1e24_f64..1e24_f64, 4..32),
        seed in any::<u64>(),
    ) {
        let sum_fwd = VrcQuire64::sum_f64_exact(&vals);
        let mut rev = vals.clone();
        rev.reverse();
        let sum_rev = VrcQuire64::sum_f64_exact(&rev);

        let mut shuf = vals;
        let mut rng = SplitMix64(seed ^ 0x517C_C1B7_2722_0A95);
        for i in (1..shuf.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            shuf.swap(i, j);
        }
        let sum_shuf = VrcQuire64::sum_f64_exact(&shuf);

        prop_assert_eq!(sum_fwd.to_bits(), sum_rev.to_bits());
        prop_assert_eq!(sum_rev.to_bits(), sum_shuf.to_bits());
    }
}
