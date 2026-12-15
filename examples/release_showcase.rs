//! Reproducible release showcase for versorc-math v0.2.1.
//!
//! Demonstrates all five mathematical and hardware-orchestration pillars
//! introduced in v0.2.1 with live, deterministic, zero-external-dependency checks:
//!   1. Geometric LLM Quantization (E8-DP4A 2.25 bpw, Clifford4-DP4A 4.25 bpw,
//!      TurboQuant 4.50 bpw, KvQ8 8.50 bpw) + AVX2/FWHT orchestration
//!   2. Long-Context YaRN + Partial-NeoX Planar Spinor Bank (Cl(2,0)+)
//!   3. 448-Bit Exact Deterministic Super-Accumulator (VrcQuire64, 64-byte cache line)
//!   4. Zero-Sqrt Singularity-Free Cl(3,0) L=1/L=2 Rotors & Cl(4,1) CGA Triple Spheres
//!   5. O(N) Block-Sparse Niklasson SP2 Density Purification (BCSR + Gustavson SPA)
//!
//! Run with:
//!     cargo run --release --example release_showcase

use std::mem::{align_of, size_of};
use std::time::Instant;

use versorc_math::cga::CgaSphere64;
use versorc_math::kernels::{VrcLine64, VrcQuire64};
use versorc_math::quantization::{
    matvec_clifford4_dp4a_prepared, matvec_e8_dp4a_prepared, Clifford4Dp4aPair128, E8Dp4aPair128,
    KvQ8Block64, PreparedClifford4Input, TurboQuantBlock64,
};
use versorc_math::rotor_basis::{align_z_to_vec_batch_soa, Cl3Rotor};
use versorc_math::sp2::{sp2_purify_bcsr, BcsrSp2Workspace, Sp2Config};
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

    fn next_f32_unit(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.max(1e-7)
    }

    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32_unit();
        let u2 = self.next_f32_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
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

fn demo_1_llm_quantization() {
    println!("==============================================================================");
    println!("1. GEOMETRIC LLM QUANTIZATION & FUSED AVX2/DP4A MATVEC");
    println!("==============================================================================");
    let rows = 512usize;
    let cols = 1024usize;
    let mut rng = SplitMix64(0x2026_0210_0001);

    // Build a heavy-tailed weight matrix (Gaussian + 0.5% outlier spikes)
    let mut w_fp32 = vec![0.0f32; rows * cols];
    for (idx, w) in w_fp32.iter_mut().enumerate() {
        let g = rng.next_gaussian() * 0.08;
        *w = if idx % 197 == 0 { g * 9.0 } else { g };
    }
    let x_fp32: Vec<f32> = (0..cols).map(|_| rng.next_gaussian()).collect();

    // FP32 ground-truth matvec
    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w_fp32[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row[c] as f64) * (x_fp32[c] as f64);
        }
        y_ref[r] = acc as f32;
    }

    // Dyadic Walsh-Hadamard pre-rotation spreads outliers isotropically across blocks
    let versor = DyadicWalshVersor::new(cols, 0x5EED_0210);
    let mut x_rot = x_fp32.clone();
    versor.apply_in_place(&mut x_rot);
    let prep = PreparedClifford4Input::from_prerotated(&x_rot);

    // Pack rows into E8-DP4A (2.25 bpw), Clifford4-DP4A (4.25 bpw), TurboQuant64 (4.50 bpw), KvQ8 (8.50 bpw)
    let pairs_per_row = cols / 128;
    let blocks64_per_row = cols / 64;
    let mut e8_pairs = Vec::with_capacity(rows * pairs_per_row);
    let mut c4_pairs = Vec::with_capacity(rows * pairs_per_row);
    let mut tq_blocks = Vec::with_capacity(rows * blocks64_per_row);
    let mut q8_blocks = Vec::with_capacity(rows * blocks64_per_row);

    let mut row_rot = vec![0.0f32; cols];
    for r in 0..rows {
        row_rot.copy_from_slice(&w_fp32[r * cols..(r + 1) * cols]);
        versor.apply_in_place(&mut row_rot);
        for p in 0..pairs_per_row {
            let chunk: &[f32; 128] = row_rot[p * 128..(p + 1) * 128].try_into().unwrap();
            e8_pairs.push(E8Dp4aPair128::pack_128_refined(chunk));
            c4_pairs.push(Clifford4Dp4aPair128::pack_128_refined(chunk));
        }
        for b in 0..blocks64_per_row {
            let chunk: &[f32; 64] = row_rot[b * 64..(b + 1) * 64].try_into().unwrap();
            tq_blocks.push(TurboQuantBlock64::pack_64(chunk));
            q8_blocks.push(KvQ8Block64::pack_64(chunk));
        }
    }

    let e8_bytes = E8Dp4aPair128::slice_to_le_bytes(&e8_pairs);
    let c4_bytes = Clifford4Dp4aPair128::slice_to_le_bytes(&c4_pairs);

    let mut y_e8 = vec![0.0f32; rows];
    let mut y_c4 = vec![0.0f32; rows];
    let mut y_tq = vec![0.0f32; rows];
    let mut y_q8 = vec![0.0f32; rows];

    let reps = 40usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        matvec_e8_dp4a_prepared(&e8_bytes, rows, &prep, &mut y_e8);
    }
    let e8_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;

    let t1 = Instant::now();
    for _ in 0..reps {
        matvec_clifford4_dp4a_prepared(&c4_bytes, rows, &prep, &mut y_c4);
    }
    let c4_us = t1.elapsed().as_secs_f64() * 1e6 / reps as f64;

    let t2 = Instant::now();
    for _ in 0..reps {
        for (r, out_val) in y_tq.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for b in 0..blocks64_per_row {
                let x_chunk: &[f32; 64] = x_rot[b * 64..(b + 1) * 64].try_into().unwrap();
                acc += tq_blocks[r * blocks64_per_row + b].dot_64(x_chunk);
            }
            *out_val = acc;
        }
    }
    let tq_us = t2.elapsed().as_secs_f64() * 1e6 / reps as f64;

    let t3 = Instant::now();
    for _ in 0..reps {
        for (r, out_val) in y_q8.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for b in 0..blocks64_per_row {
                let x_chunk: &[f32; 64] = x_rot[b * 64..(b + 1) * 64].try_into().unwrap();
                acc += q8_blocks[r * blocks64_per_row + b].dot_64(x_chunk);
            }
            *out_val = acc;
        }
    }
    let q8_us = t3.elapsed().as_secs_f64() * 1e6 / reps as f64;

    let fp32_bytes = (rows * cols * 4) as f64;
    let cos_e8 = cosine_similarity(&y_ref, &y_e8);
    let cos_c4 = cosine_similarity(&y_ref, &y_c4);
    let cos_tq = cosine_similarity(&y_ref, &y_tq);
    let cos_q8 = cosine_similarity(&y_ref, &y_q8);
    assert!(cos_e8 > 0.90 && cos_c4 > 0.99 && cos_tq > 0.99 && cos_q8 > 0.999);
    println!(
        "  Synthetic matrix: {}x{} ({:.2} MB FP32, Gaussian + 9x outlier spikes, FWHT-rotated)",
        rows,
        cols,
        fp32_bytes / (1024.0 * 1024.0)
    );
    println!(
        "  {:<28} | {:>6} | {:>7} | {:>9} | {:>10}",
        "Codec (Kernel Role)", "Bits/W", "Ratio", "Cosine", "Latency"
    );
    println!(
        "  {:-<28}-+-{:-<6}-+-{:-<7}-+-{:-<9}-+-{:-<10}",
        "", "", "", "", ""
    );
    println!(
        "  {:<28} | {:>6.2} | {:>6.2}x | {:>9.6} | {:>7.1} us",
        "E8Dp4aPair128 (Weight)",
        2.25,
        32.0 / 2.25,
        cos_e8,
        e8_us
    );
    println!(
        "  {:<28} | {:>6.2} | {:>6.2}x | {:>9.6} | {:>7.1} us",
        "Clifford4Dp4aPair128 (AVX2)",
        4.25,
        32.0 / 4.25,
        cos_c4,
        c4_us
    );
    println!(
        "  {:<28} | {:>6.2} | {:>6.2}x | {:>9.6} | {:>7.1} us",
        "TurboQuantBlock64 (KV)",
        4.50,
        32.0 / 4.50,
        cos_tq,
        tq_us
    );
    println!(
        "  {:<28} | {:>6.2} | {:>6.2}x | {:>9.6} | {:>7.1} us",
        "KvQ8Block64 (KV)",
        8.50,
        32.0 / 8.50,
        cos_q8,
        q8_us
    );
    println!();
}

fn demo_2_yarn_spinor_bank() {
    println!("==============================================================================");
    println!("2. LONG-CONTEXT YaRN + PARTIAL-NEOX PLANAR SPINOR BANK (Cl(2,0)+)");
    println!("==============================================================================");
    let head_dim = 128usize;
    let rotary_dim = 64usize; // Partial-NeoX: rotate first 64 dims, preserve tail 64..128
    let pos_m = 29_500usize;
    let pos_n = 30_000usize;
    let rel_delta = pos_n - pos_m;

    let bank_m =
        PlanarSpinorBank::from_rope_yarn(rotary_dim, pos_m, 10_000.0, 8.0, 4096, 32.0, 1.0);
    let bank_n =
        PlanarSpinorBank::from_rope_yarn(rotary_dim, pos_n, 10_000.0, 8.0, 4096, 32.0, 1.0);
    let bank_rel =
        PlanarSpinorBank::from_rope_yarn(rotary_dim, rel_delta, 10_000.0, 8.0, 4096, 32.0, 1.0);

    let mut rng = SplitMix64(0x2026_0210_0002);
    let q_orig: Vec<f32> = (0..head_dim).map(|_| rng.next_gaussian()).collect();
    let k_orig: Vec<f32> = (0..head_dim).map(|_| rng.next_gaussian()).collect();

    let mut q_rot = q_orig.clone();
    let mut k_rot = k_orig.clone();
    bank_m.apply_in_place_partial_neox(&mut q_rot);
    bank_n.apply_in_place_partial_neox(&mut k_rot);

    let norm_before: f64 = q_orig
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm_after: f64 = q_rot
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let max_tail_diff = q_orig[rotary_dim..]
        .iter()
        .zip(&q_rot[rotary_dim..])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let mut k_rel = k_orig.clone();
    bank_rel.apply_in_place_partial_neox(&mut k_rel);
    let dot_abs: f64 = q_rot
        .iter()
        .zip(&k_rot)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let dot_rel: f64 = q_orig
        .iter()
        .zip(&k_rel)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();

    let norm_k: f64 = k_orig
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let rel_inv_err = (dot_abs - dot_rel).abs() / (norm_before * norm_k);
    assert!((norm_after - norm_before).abs() < 1e-5);
    assert_eq!(max_tail_diff, 0.0);
    assert!(rel_inv_err < 1e-4);

    println!(
        "  Context extension: 4K -> 32K (scale=8.0), head_dim={}, rotary_dim={} (partial-NeoX)",
        head_dim, rotary_dim
    );
    println!(
        "  Norm preservation at pos={}: | ||R(m)q|| - ||q|| | = {:.3e}",
        pos_m,
        (norm_after - norm_before).abs()
    );
    println!(
        "  Unrotated tail [{}..{}] max diff: {:.3e}",
        rotary_dim, head_dim, max_tail_diff
    );
    println!(
        "  Relative invariance <R({})q, R({})k> vs <q, R({})k>: rel err = {:.3e}",
        pos_m, pos_n, rel_delta, rel_inv_err
    );
    println!();
}

fn demo_3_exact_quire64() {
    println!("==============================================================================");
    println!("3. 448-BIT EXACT DETERMINISTIC SUPER-ACCUMULATOR (VrcQuire64)");
    println!("==============================================================================");
    println!(
        "  Cache-line geometry: VrcLine64 = {} B (align {}), VrcQuire64 = {} B (align {})",
        size_of::<VrcLine64>(),
        align_of::<VrcLine64>(),
        size_of::<VrcQuire64>(),
        align_of::<VrcQuire64>()
    );

    let fwd = [1.0e20_f64, 1.0, 1.0e-6, -1.0e20];
    let rev = [-1.0e20_f64, 1.0e-6, 1.0, 1.0e20];
    let shuf = [1.0_f64, 1.0e20, -1.0e20, 1.0e-6];

    let ieee_fwd: f64 = fwd.iter().copied().sum();
    let ieee_rev: f64 = rev.iter().copied().sum();
    let ieee_shuf: f64 = shuf.iter().copied().sum();

    let q_fwd = VrcQuire64::sum_f64_exact(&fwd);
    let q_rev = VrcQuire64::sum_f64_exact(&rev);
    let q_shuf = VrcQuire64::sum_f64_exact(&shuf);

    assert_eq!(size_of::<VrcLine64>(), 64);
    assert_eq!(size_of::<VrcQuire64>(), 64);
    assert_eq!(q_fwd.to_bits(), q_rev.to_bits());
    assert_eq!(q_rev.to_bits(), q_shuf.to_bits());
    assert!((q_fwd - 1.000001).abs() < 1e-12);
    println!("  Input: [1e20, 1.0, 1e-6, -1e20] (exact mathematical sum = 1.000001)");
    println!(
        "  IEEE-754 f64  -> fwd={:.6} | rev={:.6} | shuf={:.6} (order-dependent loss)",
        ieee_fwd, ieee_rev, ieee_shuf
    );
    println!(
        "  VrcQuire64    -> fwd={:.6} | rev={:.6} | shuf={:.6} (bit-identical: {})",
        q_fwd,
        q_rev,
        q_shuf,
        q_fwd.to_bits() == q_rev.to_bits() && q_rev.to_bits() == q_shuf.to_bits()
    );

    let a32 = [1.0e8_f32, 1.0, -1.0e8, 0.25];
    let b32 = [1.0_f32, 1.0, 1.0, 1.0];
    let dot_f32: f32 = a32.iter().zip(&b32).map(|(x, y)| x * y).sum();
    let dot_exact = VrcQuire64::dot_f32_exact(&a32, &b32);
    assert!((dot_exact - 1.25).abs() < 1e-12);
    println!(
        "  Ill-conditioned f32 dot ([1e8, 1, -1e8, 0.25] . [1,1,1,1] = 1.25): naive f32 = {:.6} | VrcQuire64 = {:.6}",
        dot_f32, dot_exact
    );
    println!();
}

fn ortho_err_3(m: &[[f64; 3]; 3]) -> f64 {
    let mut max_err = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }
    max_err
}

fn ortho_err_5(m: &[[f64; 5]; 5]) -> f64 {
    let mut max_err = 0.0f64;
    for i in 0..5 {
        for j in 0..5 {
            let mut dot = 0.0;
            for k in 0..5 {
                dot += m[i][k] * m[j][k];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }
    max_err
}

fn naive_1puz_p_ortho_err(dx: f64, dy: f64, dz: f64, r: f64) -> f64 {
    // Naive algebraic rotor formula without the uz < -0.5 cancellation-free branch:
    // loses digits catastrophically in (1 + uz) as uz -> -1.
    let inv_r = 1.0 / r;
    let ux = dx * inv_r;
    let uy = dy * inv_r;
    let uz = dz * inv_r;
    let inv_1puz = 1.0 / (1.0 + uz);
    let xy = -ux * uy * inv_1puz;
    let p = [
        [ux, uy, uz],
        [1.0 - ux * ux * inv_1puz, xy, -ux],
        [xy, 1.0 - uy * uy * inv_1puz, -uy],
    ];
    ortho_err_3(&p)
}

fn demo_4_cl3_rotors_and_cga_spheres() {
    println!("==============================================================================");
    println!("4. ZERO-SQRT Cl(3,0) ROTORS (L=1/L=2) & Cl(4,1) CONFORMAL SPHERE INTERSECTION");
    println!("==============================================================================");
    let r0 = 1.82_f64;
    println!("  Antiparallel south-pole sweep (u_z -> -1, r = 1.82 A, zero sin/cos/sqrt):");
    for &dx in &[1.0e-5_f64, 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 0.0] {
        let dz = -(r0 * r0 - dx * dx).sqrt();
        let (p, d) = Cl3Rotor::mopac_pd_from_vec_with_r(dx, 0.0, dz, r0);
        let e1 = ortho_err_3(&p);
        let e2 = ortho_err_5(&d);
        let e_naive = if dx > 0.0 {
            naive_1puz_p_ortho_err(dx, 0.0, dz, r0)
        } else {
            f64::NAN
        };
        assert!(e1 < 1e-14 && e2 < 1e-14);
        println!(
            "    dx={:>7.1e} -> naive(1+uz) = {:>8.2e} | Cl3 L=1 = {:.2e} | Cl3 L=2 = {:.2e}",
            dx, e_naive, e1, e2
        );
    }

    // Batch SoA throughput (1024 pairs)
    let n = 1024usize;
    let dx: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() * 2.5).collect();
    let dy: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() * 2.1).collect();
    let dz: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.41).sin() * 1.9 + 0.1)
        .collect();
    let (mut s, mut b23, mut b31, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let reps = 2000usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        align_z_to_vec_batch_soa(&dx, &dy, &dz, &mut s, &mut b23, &mut b31, &mut r);
        std::hint::black_box(s[0]);
    }
    let ns_per_pair = t0.elapsed().as_secs_f64() * 1e9 / ((reps * n) as f64);
    println!(
        "  SoA batch alignment (1024 pairs): {:.2} ns/pair",
        ns_per_pair
    );

    // Cl(4,1) conformal triple-sphere intersection (molecular cavity vertex)
    let s1 = CgaSphere64::new(0.0, 0.0, 0.0, 2.0);
    let s2 = CgaSphere64::new(2.0, 0.0, 0.0, 2.0);
    let s3 = CgaSphere64::new(1.0, 1.732_050_807_568_877_2, 0.0, 2.0);
    let pts = CgaSphere64::intersect_three_spheres(&s1, &s2, &s3)
        .expect("three overlapping spheres must intersect at two triple points");
    let max_res = pts
        .iter()
        .flat_map(|p| {
            [
                p.inner_sphere(&s1),
                p.inner_sphere(&s2),
                p.inner_sphere(&s3),
            ]
        })
        .map(f64::abs)
        .fold(0.0f64, f64::max);
    assert!(max_res < 1e-14);
    println!(
        "  Cl(4,1) triple-sphere cavity points: ({:.4}, {:.4}, {:+.4}) & ({:.4}, {:.4}, {:+.4}) | max |P.S| = {:.2e}",
        pts[0].x, pts[0].y, pts[0].z, pts[1].x, pts[1].y, pts[1].z, max_res
    );
    println!();
}

fn build_gapped_chain_fock(n_atoms: usize) -> (Vec<f64>, Vec<u32>, usize, usize) {
    let dim = 4usize;
    let n_orbs = n_atoms * dim;
    let mut offsets = Vec::with_capacity(n_atoms + 1);
    for a in 0..=n_atoms {
        offsets.push((a * dim) as u32);
    }
    let mut fock = vec![0.0f64; n_orbs * n_orbs];
    // Well-gapped atomic chain: 2 occupied states (-1.4, -1.0) and 2 virtual states (+1.0, +1.4)
    let diag = [-1.4_f64, -1.0, 1.0, 1.4];
    for a in 0..n_atoms {
        let base_a = a * dim;
        for i in 0..dim {
            fock[(base_a + i) * n_orbs + (base_a + i)] = diag[i];
        }
        // Exponentially decaying couplings across neighbors (|a - b| <= 4)
        for delta in 1..=4 {
            if a + delta < n_atoms {
                let b = a + delta;
                let base_b = b * dim;
                let decay = 0.14 * (-0.9 * (delta as f64 - 1.0)).exp();
                for i in 0..dim {
                    for j in 0..dim {
                        let sign = if (i + j) % 2 == 0 { 1.0 } else { -0.5 };
                        let val = decay * sign / ((1 + i + j) as f64);
                        fock[(base_a + i) * n_orbs + (base_b + j)] = val;
                        fock[(base_b + j) * n_orbs + (base_a + i)] = val;
                    }
                }
            }
        }
    }
    (fock, offsets, n_orbs, n_orbs / 2)
}

fn demo_5_bcsr_sp2() {
    println!("==============================================================================");
    println!("5. O(N) BLOCK-SPARSE NIKLASSON SP2 (SYNTHETIC GAPPED ATOMIC CHAIN, 4 ORBS/AT)");
    println!("==============================================================================");
    println!(
        "  {:<10} | {:>6} | {:>6} | {:>9} | {:>12} | {:>12} | {:>8}",
        "System", "Orbs", "Iters", "BlkNNZ", "|Tr(P)-2N|", "||P^2-2P||_F", "Time"
    );
    println!(
        "  {:-<10}-+-{:-<6}-+-{:-<6}-+-{:-<9}-+-{:-<12}-+-{:-<12}-+-{:-<8}",
        "", "", "", "", "", "", ""
    );

    let cfg = Sp2Config {
        tau: 1e-9,
        max_iter: 40,
        diff_tol: 1e-8,
        trace_tol: 1e-9,
        parallel: true,
    };

    // Warm up worker pool once before timing
    {
        let (fock, offsets, n_orbs, n_occ) = build_gapped_chain_fock(32);
        let mut ws = BcsrSp2Workspace::new(32, 4);
        let _ = sp2_purify_bcsr(&fock, &offsets, n_orbs, n_occ, &cfg, &mut ws);
    }

    for &n_atoms in &[64usize, 128, 256, 512] {
        let (fock, offsets, n_orbs, n_occ) = build_gapped_chain_fock(n_atoms);
        let mut ws = BcsrSp2Workspace::new(n_atoms, 4);
        let t0 = Instant::now();
        let res = sp2_purify_bcsr(&fock, &offsets, n_orbs, n_occ, &cfg, &mut ws);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let tr_err = (res.density.trace() - 2.0 * (n_occ as f64)).abs();
        let idem_frob = res.density.spgemm_idempotency_error(&mut ws);
        assert!(res.diagnostics.converged);
        assert!(tr_err < 1e-8 && idem_frob < 1e-6);
        println!(
            "  {:>3} atoms  | {:>6} | {:>6} | {:>8.2}% | {:>12.2e} | {:>12.2e} | {:>5.2} ms",
            n_atoms,
            n_orbs,
            res.diagnostics.iterations,
            res.diagnostics.final_block_density * 100.0,
            tr_err,
            idem_frob,
            ms
        );
    }
    println!("==============================================================================");
}

fn main() {
    println!("versorc-math v0.2.1 -- Reproducible Mathematical & Hardware Showcase\n");
    demo_1_llm_quantization();
    demo_2_yarn_spinor_bank();
    demo_3_exact_quire64();
    demo_4_cl3_rotors_and_cga_spheres();
    demo_5_bcsr_sp2();
}
