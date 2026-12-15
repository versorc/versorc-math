// ============================================================================
// VERSORC-MATH: NIKLASSON SP2 SPECTRAL PURIFICATION IN BCSR FORMAT
// License: Apache-2.0
// ============================================================================

use crate::sp2::bcsr::{BcsrBlockMatrix, BcsrSp2Workspace};

/// Configuration for the BCSR Niklasson SP2 spectral purification solver.
#[derive(Debug, Clone, Copy)]
pub struct Sp2Config {
    /// Dynamic block Frobenius norm pruning threshold `tau`.
    pub tau: f64,
    /// Maximum SP2 iterations (default: 40).
    pub max_iter: usize,
    /// Convergence tolerance on `||X_{n+1} - X_n||_F`.
    pub diff_tol: f64,
    /// Convergence tolerance on `|Tr(X_{n+1}) - N_occ|`.
    pub trace_tol: f64,
    /// Enable multi-threaded row-parallel Gustavson BCSR execution.
    pub parallel: bool,
}

impl Default for Sp2Config {
    fn default() -> Self {
        Self {
            tau: 1e-9,
            max_iter: 40,
            diff_tol: 1e-7,
            trace_tol: 2e-9,
            parallel: true,
        }
    }
}

/// Convergence and sparsity diagnostics from an SP2 solve.
#[derive(Debug, Clone)]
pub struct Sp2Diagnostics {
    pub iterations: usize,
    pub converged: bool,
    pub gershgorin_min: f64,
    pub gershgorin_max: f64,
    pub final_diff_frob: f64,
    pub final_trace: f64,
    pub final_nnz_blocks: usize,
    pub final_block_density: f64,
}

/// Output of `sp2_purify_bcsr`: closed-shell density `P_sp2 = 2 * X_final` and diagnostics.
#[derive(Debug, Clone)]
pub struct Sp2Result {
    pub density: BcsrBlockMatrix,
    pub diagnostics: Sp2Diagnostics,
}

/// Computes exact `O(N^2)` Gershgorin spectral bounds `[eps_min, eps_max]` of symmetric
/// row-major matrix `fock`.
#[inline]
pub fn gershgorin_bounds(fock: &[f64], n_orbs: usize) -> (f64, f64) {
    gershgorin_bounds_par(fock, n_orbs, false)
}

/// Parallelized Gershgorin spectral bounds `[eps_min, eps_max]`.
pub fn gershgorin_bounds_par(fock: &[f64], n_orbs: usize, parallel: bool) -> (f64, f64) {
    assert!(n_orbs > 0, "gershgorin_bounds_par requires n_orbs > 0");
    assert_eq!(fock.len(), n_orbs * n_orbs);
    let n_workers = if parallel && n_orbs >= 256 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
    } else {
        1
    };

    if n_workers == 1 {
        let mut eps_min = f64::INFINITY;
        let mut eps_max = f64::NEG_INFINITY;
        for i in 0..n_orbs {
            let row = &fock[i * n_orbs..(i + 1) * n_orbs];
            let diag = row[i];
            let mut rad = 0.0f64;
            for (j, &val) in row.iter().enumerate() {
                if j != i {
                    rad += val.abs();
                }
            }
            eps_min = eps_min.min(diag - rad);
            eps_max = eps_max.max(diag + rad);
        }
        return (eps_min, eps_max);
    }

    let chunk = n_orbs.div_ceil(n_workers);
    let mut mins = vec![f64::INFINITY; n_workers];
    let mut maxs = vec![f64::NEG_INFINITY; n_workers];
    std::thread::scope(|s| {
        for (tid, (mn, mx)) in mins.iter_mut().zip(maxs.iter_mut()).enumerate() {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(n_orbs);
            if start >= end {
                continue;
            }
            s.spawn(move || {
                let mut lmin = f64::INFINITY;
                let mut lmax = f64::NEG_INFINITY;
                for i in start..end {
                    let row = &fock[i * n_orbs..(i + 1) * n_orbs];
                    let diag = row[i];
                    let mut rad = 0.0f64;
                    for (j, &val) in row.iter().enumerate() {
                        if j != i {
                            rad += val.abs();
                        }
                    }
                    lmin = lmin.min(diag - rad);
                    lmax = lmax.max(diag + rad);
                }
                *mn = lmin;
                *mx = lmax;
            });
        }
    });
    let eps_min = mins.into_iter().fold(f64::INFINITY, f64::min);
    let eps_max = maxs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    (eps_min, eps_max)
}

/// Runs Niklasson's SP2 spectral purification on symmetric row-major `fock` using a reusable
/// `workspace`, returning the sparse `BcsrBlockMatrix` closed-shell density (`Tr(P) = 2 * n_occ`).
pub fn sp2_purify_bcsr(
    fock: &[f64],
    atom_orb_offsets: &[u32],
    n_orbs: usize,
    n_occ: usize,
    config: &Sp2Config,
    workspace: &mut BcsrSp2Workspace,
) -> Sp2Result {
    assert!(
        atom_orb_offsets.len() >= 2,
        "atom_orb_offsets must contain at least 2 entries (1 atom)"
    );
    let n_atoms = atom_orb_offsets.len() - 1;
    let (eps_min, eps_max) = gershgorin_bounds_par(fock, n_orbs, config.parallel);

    let mut x_cur = BcsrBlockMatrix::from_fock_shifted_x0_with_ws(
        fock,
        atom_orb_offsets,
        eps_min,
        eps_max,
        config.tau,
        config.parallel,
        workspace,
    );
    let mut x_next = BcsrBlockMatrix::empty_like(atom_orb_offsets);

    let target_occ = n_occ as f64;
    let (iters, converged, final_diff_frob, cur_trace) = workspace.execute_persistent_sp2(
        &mut x_cur,
        &mut x_next,
        target_occ,
        config.tau,
        config.max_iter,
        config.diff_tol,
        config.trace_tol,
        config.parallel,
    );

    x_cur.scale_in_place(2.0);
    let final_nnz_blocks = x_cur.nnz_blocks();
    let total_blocks = (n_atoms * n_atoms).max(1) as f64;

    Sp2Result {
        density: x_cur,
        diagnostics: Sp2Diagnostics {
            iterations: iters,
            converged,
            gershgorin_min: eps_min,
            gershgorin_max: eps_max,
            final_diff_frob,
            final_trace: cur_trace * 2.0,
            final_nnz_blocks,
            final_block_density: (final_nnz_blocks as f64) / total_blocks,
        },
    }
}

/// Runs SP2 purification and scatters the resulting closed-shell density `P` into dense
/// row-major `density_out` (`len == n_orbs * n_orbs`), returning `Sp2Diagnostics`.
pub fn sp2_purify_bcsr_into(
    fock: &[f64],
    atom_orb_offsets: &[u32],
    n_orbs: usize,
    n_occ: usize,
    config: &Sp2Config,
    workspace: &mut BcsrSp2Workspace,
    density_out: &mut [f64],
) -> Sp2Diagnostics {
    let res = sp2_purify_bcsr(fock, atom_orb_offsets, n_orbs, n_occ, config, workspace);
    res.density.write_to_dense_row_major(density_out);
    res.diagnostics
}

/// Alias for `sp2_purify_bcsr` with explicit workspace.
#[inline]
pub fn solve_sp2_bcsr_with_workspace(
    fock: &[f64],
    atom_orb_offsets: &[u32],
    n_orbs: usize,
    n_occ: usize,
    config: &Sp2Config,
    workspace: &mut BcsrSp2Workspace,
) -> Sp2Result {
    sp2_purify_bcsr(fock, atom_orb_offsets, n_orbs, n_occ, config, workspace)
}

/// Convenience wrapper allocating a fresh workspace and solving SP2 on a symmetric `fock` matrix.
pub fn solve_sp2_bcsr(
    fock: &[f64],
    atom_orb_offsets: &[u32],
    n_orbs: usize,
    n_occ: usize,
    config: &Sp2Config,
) -> Sp2Result {
    assert!(
        atom_orb_offsets.len() >= 2,
        "atom_orb_offsets must contain at least 2 entries (1 atom)"
    );
    let n_atoms = atom_orb_offsets.len() - 1;
    let max_dim = (0..n_atoms)
        .map(|i| (atom_orb_offsets[i + 1] - atom_orb_offsets[i]) as usize)
        .max()
        .unwrap_or(1);
    let mut ws = BcsrSp2Workspace::new(n_atoms, max_dim);
    sp2_purify_bcsr(fock, atom_orb_offsets, n_orbs, n_occ, config, &mut ws)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sp2_purify_bcsr_convergence_and_idempotency() {
        let mut offsets = vec![0u32];
        for i in 0..16 {
            offsets.push(offsets.last().unwrap() + if i % 2 == 0 { 4 } else { 1 });
        }
        let n = *offsets.last().unwrap() as usize;
        let n_occ = n / 2;

        let mut fock = vec![0.0f64; n * n];
        for i in 0..n {
            fock[i * n + i] = if i % 2 == 0 { -11.5 } else { 4.5 };
            for j in (i + 1)..n {
                let d = (j - i) as f64;
                if d <= 7.0 {
                    let v = 0.3 * (-0.45 * d).exp() * ((i + j) as f64 * 0.6).cos();
                    fock[i * n + j] = v;
                    fock[j * n + i] = v;
                }
            }
        }

        let mut ws = BcsrSp2Workspace::new(16, 4);
        let cfg = Sp2Config {
            tau: 1e-10,
            max_iter: 40,
            diff_tol: 1e-10,
            trace_tol: 1e-10,
            parallel: true,
        };
        let res = sp2_purify_bcsr(&fock, &offsets, n, n_occ, &cfg, &mut ws);
        assert!(res.diagnostics.converged);
        assert!((res.diagnostics.final_trace - 2.0 * (n_occ as f64)).abs() < 1e-10);
        assert!(res.density.spgemm_idempotency_error(&mut ws) < 1e-9);

        let mut dense_out = vec![0.0f64; n * n];
        let diag2 = sp2_purify_bcsr_into(&fock, &offsets, n, n_occ, &cfg, &mut ws, &mut dense_out);
        assert_eq!(diag2.iterations, res.diagnostics.iterations);
        assert!(res.density.frobenius_diff_against_dense(&dense_out) < 1e-14);
    }
}
