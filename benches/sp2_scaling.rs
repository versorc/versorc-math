// ============================================================================
// VERSORC-MATH: SP2 SCALING BENCHMARK VS FAER SELF_ADJOINT_EVD
// License: Apache-2.0
// ============================================================================

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use std::fs::File;
use std::hint::black_box;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;
use versorc_math::sp2::{sp2_purify_bcsr, BcsrSp2Workspace, Sp2Config};

const EV_TO_KCAL_MOL: f64 = 23.060_547_830_619_03;

struct OracleDataset {
    n_atoms: u32,
    n_orbs: u32,
    n_occ: u32,
    atom_orb_offsets: Vec<u32>,
    fock: Vec<f64>,
    p_exact: Vec<f64>,
}

impl OracleDataset {
    fn read_u32(r: &mut BufReader<File>) -> std::io::Result<u32> {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn from_file(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let n_atoms = Self::read_u32(&mut r)?;
        let n_orbs = Self::read_u32(&mut r)?;
        let n_occ = Self::read_u32(&mut r)?;
        let mut f64_skip = [0u8; 8];
        r.read_exact(&mut f64_skip)?; // energy_exact_ev

        let mut atom_orb_offsets = Vec::with_capacity(n_atoms as usize + 1);
        for _ in 0..=n_atoms {
            atom_orb_offsets.push(Self::read_u32(&mut r)?);
        }

        let mut skip_buf = vec![0u8; (n_atoms as usize) * 3 * 8];
        r.read_exact(&mut skip_buf)?;
        let n_bonds = Self::read_u32(&mut r)? as usize;
        skip_buf.resize(n_bonds * 8, 0);
        r.read_exact(&mut skip_buf)?;

        let n2 = (n_orbs as usize) * (n_orbs as usize);
        let mut raw = vec![0u8; n2 * 8];
        r.read_exact(&mut raw)?;
        let mut fock = Vec::with_capacity(n2);
        for chunk in raw.chunks_exact(8) {
            fock.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }

        r.read_exact(&mut raw)?;
        let mut p_exact = Vec::with_capacity(n2);
        for chunk in raw.chunks_exact(8) {
            p_exact.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }

        Ok(Self {
            n_atoms,
            n_orbs,
            n_occ,
            atom_orb_offsets,
            fock,
            p_exact,
        })
    }

    fn atom_block_size(&self, i: usize) -> usize {
        (self.atom_orb_offsets[i + 1] - self.atom_orb_offsets[i]) as usize
    }

    fn default_oracle_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("data")
            .join("sp2_oracles")
    }

    fn load_ladder_from_dir(dir: &Path) -> std::io::Result<Vec<(String, Self)>> {
        let candidates = [
            ("S1_Ala4", "s1_ala4.sp2bin"),
            ("S2_Ala12", "s2_ala12.sp2bin"),
            ("S3_Ala35", "s3_ala35.sp2bin"),
            ("S4_Ala90", "s4_ala90.sp2bin"),
            ("S5_Ala180", "s5_ala180.sp2bin"),
        ];
        let mut out = Vec::new();
        for (name, file) in candidates {
            let p = dir.join(file);
            if p.exists() {
                out.push((name.to_string(), Self::from_file(&p)?));
            }
        }
        Ok(out)
    }
}

fn faer_evd_density_with_par(fock: &[f64], n_orbs: usize, n_occ: usize, par: Par) -> Vec<f64> {
    let mat = Mat::from_fn(n_orbs, n_orbs, |i, j| fock[i * n_orbs + j]);
    let mut evals = vec![0.0f64; n_orbs];
    let mut u = Mat::<f64>::zeros(n_orbs, n_orbs);
    let req =
        self_adjoint_evd_scratch::<f64>(n_orbs, ComputeEigenvectors::Yes, par, Default::default());
    let mut mem = MemBuffer::new(req);
    self_adjoint_evd(
        mat.as_ref(),
        DiagMut::from_slice_mut(&mut evals),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .expect("faer self_adjoint_evd failed");

    let c_occ = u.as_ref().subcols(0, n_occ);
    let mut p_mat = Mat::<f64>::zeros(n_orbs, n_orbs);
    matmul(
        p_mat.as_mut(),
        Accum::Replace,
        c_occ,
        c_occ.transpose(),
        2.0,
        par,
    );

    let mut p_dense = vec![0.0f64; n_orbs * n_orbs];
    for (i, row) in p_dense.chunks_exact_mut(n_orbs).enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = p_mat[(i, j)];
        }
    }
    p_dense
}

fn bench_median_ms<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn log_log_slope(n1: f64, t1: f64, n2: f64, t2: f64) -> f64 {
    (t2 / t1).ln() / (n2 / n1).ln()
}

fn main() {
    let oracle_dir = OracleDataset::default_oracle_dir();
    let systems = OracleDataset::load_ladder_from_dir(&oracle_dir)
        .expect("Failed to load .sp2bin ladder from data/sp2_oracles");
    if systems.is_empty() {
        eprintln!(
            "No .sp2bin files found in {}; skipping benchmark.",
            oracle_dir.display()
        );
        return;
    }

    println!("\n=== SP2 BLOCK-SPARSE VS. FAER SELF_ADJOINT_EVD SCALING BENCHMARK ===");
    println!(
        "{:<10} | {:>5} | {:>6} | {:>10} | {:>10} | {:>11} | {:>11} | {:>11} | {:>8} | {:>10}",
        "System",
        "N_at",
        "N_orb",
        "faer_MT(ms)",
        "faer_1T(ms)",
        "SP2_1e-8_MT",
        "SP2_1e-9_MT",
        "SP2_1e-8_1T",
        "NNZ_9%",
        "dE_9(kcal)"
    );
    println!("{}", "-".repeat(117));

    let mut norbs_list = Vec::new();
    let mut faer_mt_ms_list = Vec::new();
    let mut faer_1t_ms_list = Vec::new();
    let mut sp2_8_mt_ms_list = Vec::new();
    let mut sp2_9_mt_ms_list = Vec::new();
    let mut sp2_8_1t_ms_list = Vec::new();

    for (name, ds) in &systems {
        let na = ds.n_atoms as usize;
        let no = ds.n_orbs as usize;
        let n_occ = ds.n_occ as usize;

        let (warmup, iters) = if no < 400 {
            (2, 7)
        } else if no < 1200 {
            (1, 5)
        } else {
            (1, 3)
        };

        let faer_mt_ms = bench_median_ms(warmup, iters, || {
            let p = faer_evd_density_with_par(&ds.fock, no, n_occ, Par::rayon(0));
            black_box(p);
        });

        let faer_1t_ms = bench_median_ms(warmup, iters, || {
            let p = faer_evd_density_with_par(&ds.fock, no, n_occ, Par::Seq);
            black_box(p);
        });

        let max_dim = (0..na).map(|i| ds.atom_block_size(i)).max().unwrap_or(1);
        let mut ws = BcsrSp2Workspace::new(na, max_dim);

        let cfg_8_mt = Sp2Config {
            tau: 1e-8,
            max_iter: 40,
            diff_tol: 1e-7,
            trace_tol: 2e-9,
            parallel: true,
        };
        let sp2_8_mt_ms = bench_median_ms(warmup, iters, || {
            let res = sp2_purify_bcsr(
                &ds.fock,
                &ds.atom_orb_offsets,
                no,
                n_occ,
                &cfg_8_mt,
                &mut ws,
            );
            black_box(res);
        });

        let cfg_9_mt = Sp2Config {
            tau: 1e-9,
            max_iter: 40,
            diff_tol: 1e-7,
            trace_tol: 2e-9,
            parallel: true,
        };
        let sp2_9_mt_ms = bench_median_ms(warmup, iters, || {
            let res = sp2_purify_bcsr(
                &ds.fock,
                &ds.atom_orb_offsets,
                no,
                n_occ,
                &cfg_9_mt,
                &mut ws,
            );
            black_box(res);
        });
        let res9 = sp2_purify_bcsr(
            &ds.fock,
            &ds.atom_orb_offsets,
            no,
            n_occ,
            &cfg_9_mt,
            &mut ws,
        );

        let cfg_8_1t = Sp2Config {
            parallel: false,
            ..cfg_8_mt
        };
        let sp2_8_1t_ms = bench_median_ms(warmup, iters, || {
            let res = sp2_purify_bcsr(
                &ds.fock,
                &ds.atom_orb_offsets,
                no,
                n_occ,
                &cfg_8_1t,
                &mut ws,
            );
            black_box(res);
        });

        let tr_pf_exact: f64 = ds
            .p_exact
            .iter()
            .zip(ds.fock.iter())
            .map(|(p, f)| p * f)
            .sum();
        let tr_pf_sp2 = res9.density.trace_product_with_dense(&ds.fock);
        let de_per_atom = ((tr_pf_exact - tr_pf_sp2).abs() * EV_TO_KCAL_MOL) / (na as f64);

        println!(
            "{:<10} | {:>5} | {:>6} | {:>10.2} | {:>10.2} | {:>11.2} | {:>11.2} | {:>11.2} | {:>7.2}% | {:>10.2e}",
            name,
            na,
            no,
            faer_mt_ms,
            faer_1t_ms,
            sp2_8_mt_ms,
            sp2_9_mt_ms,
            sp2_8_1t_ms,
            res9.diagnostics.final_block_density * 100.0,
            de_per_atom
        );

        norbs_list.push(no as f64);
        faer_mt_ms_list.push(faer_mt_ms);
        faer_1t_ms_list.push(faer_1t_ms);
        sp2_8_mt_ms_list.push(sp2_8_mt_ms);
        sp2_9_mt_ms_list.push(sp2_9_mt_ms);
        sp2_8_1t_ms_list.push(sp2_8_1t_ms);
    }

    if norbs_list.len() >= 4 {
        let n2 = norbs_list[1];
        let n3 = norbs_list[2];
        let n4 = norbs_list[3];
        println!("\n=== SCALING EXPONENT alpha (T(N) ~ N^alpha) ===");
        println!(
            "  S2 -> S4 | faer_MT: {:.3}, faer_1T: {:.3}, SP2_1e-8_MT: {:.3}, SP2_1e-9_MT: {:.3}, SP2_1e-8_1T: {:.3}",
            log_log_slope(n2, faer_mt_ms_list[1], n4, faer_mt_ms_list[3]),
            log_log_slope(n2, faer_1t_ms_list[1], n4, faer_1t_ms_list[3]),
            log_log_slope(n2, sp2_8_mt_ms_list[1], n4, sp2_8_mt_ms_list[3]),
            log_log_slope(n2, sp2_9_mt_ms_list[1], n4, sp2_9_mt_ms_list[3]),
            log_log_slope(n2, sp2_8_1t_ms_list[1], n4, sp2_8_1t_ms_list[3]),
        );
        println!(
            "  S3 -> S4 | faer_MT: {:.3}, faer_1T: {:.3}, SP2_1e-8_MT: {:.3}, SP2_1e-9_MT: {:.3}, SP2_1e-8_1T: {:.3}",
            log_log_slope(n3, faer_mt_ms_list[2], n4, faer_mt_ms_list[3]),
            log_log_slope(n3, faer_1t_ms_list[2], n4, faer_1t_ms_list[3]),
            log_log_slope(n3, sp2_8_mt_ms_list[2], n4, sp2_8_mt_ms_list[3]),
            log_log_slope(n3, sp2_9_mt_ms_list[2], n4, sp2_9_mt_ms_list[3]),
            log_log_slope(n3, sp2_8_1t_ms_list[2], n4, sp2_8_1t_ms_list[3]),
        );

        if norbs_list.len() >= 5 {
            let n5 = norbs_list[4];
            println!(
                "  S4 -> S5 | faer_MT: {:.3}, faer_1T: {:.3}, SP2_1e-8_MT: {:.3}, SP2_1e-9_MT: {:.3}, SP2_1e-8_1T: {:.3}",
                log_log_slope(n4, faer_mt_ms_list[3], n5, faer_mt_ms_list[4]),
                log_log_slope(n4, faer_1t_ms_list[3], n5, faer_1t_ms_list[4]),
                log_log_slope(n4, sp2_8_mt_ms_list[3], n5, sp2_8_mt_ms_list[4]),
                log_log_slope(n4, sp2_9_mt_ms_list[3], n5, sp2_9_mt_ms_list[4]),
                log_log_slope(n4, sp2_8_1t_ms_list[3], n5, sp2_8_1t_ms_list[4]),
            );
            println!(
                "  S3 -> S5 | faer_MT: {:.3}, faer_1T: {:.3}, SP2_1e-8_MT: {:.3}, SP2_1e-9_MT: {:.3}, SP2_1e-8_1T: {:.3}",
                log_log_slope(n3, faer_mt_ms_list[2], n5, faer_mt_ms_list[4]),
                log_log_slope(n3, faer_1t_ms_list[2], n5, faer_1t_ms_list[4]),
                log_log_slope(n3, sp2_8_mt_ms_list[2], n5, sp2_8_mt_ms_list[4]),
                log_log_slope(n3, sp2_9_mt_ms_list[2], n5, sp2_9_mt_ms_list[4]),
                log_log_slope(n3, sp2_8_1t_ms_list[2], n5, sp2_8_1t_ms_list[4]),
            );
        }

        let s_f = log_log_slope(n3, faer_mt_ms_list[2], n4, faer_mt_ms_list[3]);
        let s_s8 = log_log_slope(n3, sp2_8_mt_ms_list[2], n4, sp2_8_mt_ms_list[3]);
        let s_s9 = log_log_slope(n3, sp2_9_mt_ms_list[2], n4, sp2_9_mt_ms_list[3]);
        if (s_f - s_s8).abs() > 1e-6 {
            let log_n = n4.ln() + (sp2_8_mt_ms_list[3] / faer_mt_ms_list[3]).ln() / (s_f - s_s8);
            println!(
                "  MT crossover N* (tau=1e-8): ~{:.0} orbitals (S4 speedup = {:.2}x)",
                log_n.exp(),
                faer_mt_ms_list[3] / sp2_8_mt_ms_list[3]
            );
        }
        if (s_f - s_s9).abs() > 1e-6 {
            let log_n = n4.ln() + (sp2_9_mt_ms_list[3] / faer_mt_ms_list[3]).ln() / (s_f - s_s9);
            println!(
                "  MT crossover N* (tau=1e-9): ~{:.0} orbitals (S4 speedup = {:.2}x)",
                log_n.exp(),
                faer_mt_ms_list[3] / sp2_9_mt_ms_list[3]
            );
        }
    }
}
