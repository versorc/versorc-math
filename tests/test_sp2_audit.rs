// ============================================================================
// VERSORC-MATH: SP2 BCSR AUDIT GATES (ACCURACY, IDEMPOTENCY & PARITY)
// License: Apache-2.0
// ============================================================================

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use versorc_math::sp2::{
    sp2_purify_bcsr, sp2_purify_bcsr_into, BcsrBlockMatrix, BcsrSp2Workspace, Sp2Config,
};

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

    fn read_f64(r: &mut BufReader<File>) -> std::io::Result<f64> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        Ok(f64::from_le_bytes(buf))
    }

    fn from_file(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let n_atoms = Self::read_u32(&mut r)?;
        let n_orbs = Self::read_u32(&mut r)?;
        let n_occ = Self::read_u32(&mut r)?;
        let _energy_exact_ev = Self::read_f64(&mut r)?;

        let mut atom_orb_offsets = Vec::with_capacity(n_atoms as usize + 1);
        for _ in 0..=n_atoms {
            atom_orb_offsets.push(Self::read_u32(&mut r)?);
        }

        // Skip coords_angstrom (3 * n_atoms f64) and bond_graph (n_bonds pairs of u32)
        let coord_bytes = (n_atoms as usize) * 3 * 8;
        let mut skip_buf = vec![0u8; coord_bytes];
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

fn faer_evd_density(fock: &[f64], n_orbs: usize, n_occ: usize) -> Vec<f64> {
    let mat = Mat::from_fn(n_orbs, n_orbs, |i, j| fock[i * n_orbs + j]);
    let par = if n_orbs >= 48 {
        Par::rayon(0)
    } else {
        Par::Seq
    };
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

#[test]
fn test_bcsr_sp2_matches_faer_on_synthetic_banded_hamiltonian() {
    let mut offsets = vec![0u32];
    for i in 0..16 {
        let dim = if i % 2 == 0 { 4 } else { 1 };
        offsets.push(offsets.last().unwrap() + dim);
    }
    let n_orbs = *offsets.last().unwrap() as usize;
    let n_occ = n_orbs / 2;

    let mut fock = vec![0.0f64; n_orbs * n_orbs];
    for i in 0..n_orbs {
        fock[i * n_orbs + i] = if i % 2 == 0 { -12.0 } else { 4.0 };
        for j in (i + 1)..n_orbs {
            let d = (j - i) as f64;
            if d <= 8.0 {
                let v = 0.35 * (-0.45 * d).exp() * ((i + j) as f64 * 0.7).cos();
                fock[i * n_orbs + j] = v;
                fock[j * n_orbs + i] = v;
            }
        }
    }

    let p_faer = faer_evd_density(&fock, n_orbs, n_occ);
    let mut ws = BcsrSp2Workspace::new(16, 4);
    let cfg = Sp2Config {
        tau: 1e-11,
        max_iter: 40,
        diff_tol: 1e-11,
        trace_tol: 1e-11,
        parallel: false,
    };
    let res_seq = sp2_purify_bcsr(&fock, &offsets, n_orbs, n_occ, &cfg, &mut ws);
    assert!(res_seq.diagnostics.converged, "SP2 seq must converge");

    let cfg_par = Sp2Config {
        parallel: true,
        ..cfg
    };
    let res_par = sp2_purify_bcsr(&fock, &offsets, n_orbs, n_occ, &cfg_par, &mut ws);
    assert!(res_par.diagnostics.converged, "SP2 par must converge");

    let diff_seq = res_seq.density.frobenius_diff_against_dense(&p_faer);
    let diff_par = res_par.density.frobenius_diff_against_dense(&p_faer);
    let idem_err = res_par.density.spgemm_idempotency_error(&mut ws);

    assert!(diff_seq < 1e-10, "SP2 seq diff too high: {:.3e}", diff_seq);
    assert!(diff_par < 1e-10, "SP2 par diff too high: {:.3e}", diff_par);
    assert!(idem_err < 1e-10, "SP2 idempotency error: {:.3e}", idem_err);

    let mut dense_out = vec![0.0f64; n_orbs * n_orbs];
    let diag_into = sp2_purify_bcsr_into(
        &fock,
        &offsets,
        n_orbs,
        n_occ,
        &cfg_par,
        &mut ws,
        &mut dense_out,
    );
    assert_eq!(diag_into.iterations, res_par.diagnostics.iterations);

    let max_scatter_diff = dense_out
        .iter()
        .zip(p_faer.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_scatter_diff < 1e-10,
        "sp2_purify_bcsr_into scatter mismatch: {:.3e}",
        max_scatter_diff
    );

    let bcsr_from_dense = BcsrBlockMatrix::from_fock_shifted_x0(&fock, &offsets, -20.0, 20.0, 0.0);
    let dense_x0 = bcsr_from_dense.to_dense_row_major();
    assert_eq!(dense_x0.len(), n_orbs * n_orbs);
    for i in 0..n_orbs {
        for j in 0..n_orbs {
            let expected = if i == j {
                (20.0 - fock[i * n_orbs + j]) / 40.0
            } else {
                -fock[i * n_orbs + j] / 40.0
            };
            assert!((dense_x0[i * n_orbs + j] - expected).abs() < 1e-14);
        }
    }

    // Exercise 9x9 d-orbital blocks + convenience `solve_sp2_bcsr` + `gershgorin_bounds`
    let offsets_d = [0u32, 9, 13, 14, 23];
    let nd = 23usize;
    let mut fock_d = vec![0.0f64; nd * nd];
    for i in 0..nd {
        fock_d[i * nd + i] = if i < 11 { -10.0 } else { 5.0 };
        for j in (i + 1)..nd {
            if j - i <= 5 {
                let v = 0.25 * (-0.5 * ((j - i) as f64)).exp();
                fock_d[i * nd + j] = v;
                fock_d[j * nd + i] = v;
            }
        }
    }
    let (gmin, gmax) = versorc_math::sp2::gershgorin_bounds(&fock_d, nd);
    assert!(gmin < -9.0 && gmax > 4.0);
    let p_faer_d = faer_evd_density(&fock_d, nd, 11);
    let res_d = versorc_math::sp2::solve_sp2_bcsr(&fock_d, &offsets_d, nd, 11, &cfg_par);
    assert!(res_d.diagnostics.converged);
    assert!(res_d.density.frobenius_diff_against_dense(&p_faer_d) < 1e-10);
}

#[test]
fn test_sp2_ladder_accuracy_and_idempotency_audit() {
    let oracle_dir = OracleDataset::default_oracle_dir();
    if !oracle_dir.join("s1_ala4.sp2bin").exists() {
        eprintln!(
            "Skipping oracle ladder audit because {} is not populated",
            oracle_dir.display()
        );
        return;
    }

    let systems = OracleDataset::load_ladder_from_dir(&oracle_dir)
        .expect("Failed to load S1..S5 oracle ladder");

    println!("\n=== ORACLE INTEGRITY CHECK ===");
    for (name, ds) in &systems {
        let p_check = faer_evd_density(&ds.fock, ds.n_orbs as usize, ds.n_occ as usize);
        let max_diff = ds
            .p_exact
            .iter()
            .zip(p_check.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let tr: f64 = (0..ds.n_orbs as usize)
            .map(|i| ds.p_exact[i * (ds.n_orbs as usize) + i])
            .sum();
        println!(
            "  {:<10} | N_at={:4} | N_orbs={:4} | N_occ={:4} | max|P_bin - P_faer|={:.2e} | |Tr-2Nocc|={:.2e}",
            name,
            ds.n_atoms,
            ds.n_orbs,
            ds.n_occ,
            max_diff,
            (tr - 2.0 * (ds.n_occ as f64)).abs()
        );
        assert!(
            max_diff < 1e-10,
            "Oracle {} P_exact deviates from faer",
            name
        );
    }

    println!("\n=== NIKLASSON BCSR SP2 AUDIT (tau sweep) ===");
    println!(
        "{:<10} | {:>7} | {:>4} | {:>4} | {:>7} | {:>11} | {:>11} | {:>11} | {:>13} | {:<10}",
        "System",
        "tau",
        "Iter",
        "Conv",
        "BlkNNZ%",
        "eps_P",
        "|Tr-2Nocc|",
        "||P^2-2P||F",
        "dE/at(kcal)",
        "Gate"
    );
    println!("{}", "-".repeat(114));

    let taus = [1e-6, 1e-7, 1e-8, 1e-9];
    for (name, ds) in &systems {
        let na = ds.n_atoms as usize;
        let no = ds.n_orbs as usize;
        let n_occ = ds.n_occ as usize;
        let p_exact_norm = ds.p_exact.iter().map(|x| x * x).sum::<f64>().sqrt();
        let tr_pf_exact: f64 = ds
            .p_exact
            .iter()
            .zip(ds.fock.iter())
            .map(|(p, f)| p * f)
            .sum();
        let max_dim = (0..na).map(|i| ds.atom_block_size(i)).max().unwrap_or(1);
        let mut ws = BcsrSp2Workspace::new(na, max_dim);

        for &tau in &taus {
            let cfg = Sp2Config {
                tau,
                max_iter: 40,
                diff_tol: 1e-7,
                trace_tol: 2e-9,
                parallel: true,
            };
            let res = sp2_purify_bcsr(&ds.fock, &ds.atom_orb_offsets, no, n_occ, &cfg, &mut ws);
            let tr_err = (res.diagnostics.final_trace - 2.0 * (n_occ as f64)).abs();
            let idem_err = res.density.spgemm_idempotency_error(&mut ws);
            let eps_p = res.density.frobenius_diff_against_dense(&ds.p_exact) / p_exact_norm;
            let tr_pf_sp2 = res.density.trace_product_with_dense(&ds.fock);
            let de_per_atom_kcal = ((tr_pf_exact - tr_pf_sp2).abs() * EV_TO_KCAL_MOL) / (na as f64);

            let pass_gate = de_per_atom_kcal <= 1e-4 && tr_err <= 1e-8 && idem_err <= 1e-6;
            let reject_gate = de_per_atom_kcal > 1e-3 || tr_err > 1e-6 || idem_err > 1e-5;
            let gate_str = if pass_gate {
                "PASS"
            } else if reject_gate {
                "FAIL"
            } else {
                "MARGINAL"
            };

            println!(
                "{:<10} | {:>7.1e} | {:>4} | {:>4} | {:>6.2}% | {:>11.3e} | {:>11.3e} | {:>11.3e} | {:>13.3e} | {:<10}",
                name,
                tau,
                res.diagnostics.iterations,
                if res.diagnostics.converged { "Y" } else { "N" },
                res.diagnostics.final_block_density * 100.0,
                eps_p,
                tr_err,
                idem_err,
                de_per_atom_kcal,
                gate_str
            );

            if (tau - 1e-9).abs() < 1e-15 {
                assert!(
                    res.diagnostics.converged,
                    "{} tau=1e-9 failed to converge",
                    name
                );
                assert!(
                    pass_gate,
                    "{} tau=1e-9 failed hard gate: dE={:.3e}, tr={:.3e}, idem={:.3e}",
                    name, de_per_atom_kcal, tr_err, idem_err
                );
            }
        }
    }
}
