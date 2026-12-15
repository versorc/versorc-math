// ============================================================================
// VERSORC-MATH: 64-BYTE ALIGNED BCSR ATOMIC-BLOCK MATRIX & AVX2/FMA GEMM
// License: Apache-2.0
// ============================================================================

use crate::kernels::cpu_supports_avx2_fma;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Barrier;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const CACHE_LINE_BYTES: usize = 64;

/// Contiguous heap-allocated `f64` buffer strictly aligned to 64-byte cache lines.
#[derive(Debug)]
pub struct AlignedVec64 {
    ptr: *mut f64,
    len: usize,
    capacity: usize,
}

unsafe impl Send for AlignedVec64 {}
unsafe impl Sync for AlignedVec64 {}

impl AlignedVec64 {
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: std::ptr::NonNull::dangling().as_ptr(),
                len: 0,
                capacity: 0,
            };
        }
        let byte_len = len
            .checked_mul(std::mem::size_of::<f64>())
            .expect("AlignedVec64 size overflow");
        let layout = Layout::from_size_align(byte_len, CACHE_LINE_BYTES).expect("Invalid layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut f64 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            len,
            capacity: len,
        }
    }

    /// Ensures `self.len() == new_len` without zeroing existing capacity when shrinking or
    /// overwriting all elements.
    pub fn resize_uninit_or_zero(&mut self, new_len: usize) {
        if new_len <= self.capacity {
            self.len = new_len;
            return;
        }
        *self = Self::zeroed(new_len);
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for AlignedVec64 {
    type Target = [f64];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl DerefMut for AlignedVec64 {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl Clone for AlignedVec64 {
    fn clone(&self) -> Self {
        let mut out = Self::zeroed(self.len);
        out.copy_from_slice(self);
        out
    }
}

impl Drop for AlignedVec64 {
    fn drop(&mut self) {
        if self.capacity > 0 && !self.ptr.is_null() {
            let byte_len = self.capacity * std::mem::size_of::<f64>();
            let layout =
                Layout::from_size_align(byte_len, CACHE_LINE_BYTES).expect("Invalid drop layout");
            unsafe {
                dealloc(self.ptr as *mut u8, layout);
            }
        }
    }
}

/// Block Compressed Sparse Row (BCSR) matrix partitioned by atomic orbital offsets.
#[derive(Debug, Clone)]
pub struct BcsrBlockMatrix {
    pub n_atoms: usize,
    pub n_orbs: usize,
    pub atom_orb_offsets: Vec<u32>,
    pub atom_dims: Vec<u8>,
    pub max_atom_dim: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<u32>,
    pub block_val_offsets: Vec<usize>,
    pub values: AlignedVec64,
}

impl BcsrBlockMatrix {
    /// Creates an empty BCSR matrix skeleton sharing the given atomic partition.
    pub fn empty_like(atom_orb_offsets: &[u32]) -> Self {
        let n_atoms = atom_orb_offsets.len().saturating_sub(1);
        let n_orbs = *atom_orb_offsets.last().unwrap_or(&0) as usize;
        let mut atom_dims = Vec::with_capacity(n_atoms);
        let mut max_atom_dim = 1usize;
        for i in 0..n_atoms {
            let d = (atom_orb_offsets[i + 1] - atom_orb_offsets[i]) as usize;
            max_atom_dim = max_atom_dim.max(d);
            atom_dims.push(u8::try_from(d).expect("atom dim exceeds u8"));
        }
        Self {
            n_atoms,
            n_orbs,
            atom_orb_offsets: atom_orb_offsets.to_vec(),
            atom_dims,
            max_atom_dim,
            row_ptr: vec![0; n_atoms + 1],
            col_idx: Vec::new(),
            block_val_offsets: vec![0],
            values: AlignedVec64::zeroed(0),
        }
    }

    /// Constructs `X_0 = (eps_max * I - F) / (eps_max - eps_min)` directly into BCSR format,
    /// reusing workspace row buffers and parallelizing extraction when `parallel` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fock_shifted_x0_with_ws(
        fock: &[f64],
        atom_orb_offsets: &[u32],
        eps_min: f64,
        eps_max: f64,
        tau: f64,
        parallel: bool,
        ws: &mut BcsrSp2Workspace,
    ) -> Self {
        assert!(
            atom_orb_offsets.len() >= 2,
            "atom_orb_offsets must contain at least 2 entries (1 atom)"
        );
        let n_atoms = atom_orb_offsets.len() - 1;
        let n_orbs = *atom_orb_offsets.last().unwrap() as usize;
        assert_eq!(fock.len(), n_orbs * n_orbs);
        assert!(
            ws.n_atoms >= n_atoms && ws.row_cols.len() >= n_atoms && ws.row_vals.len() >= n_atoms,
            "BcsrSp2Workspace too small for {} atoms (workspace has {})",
            n_atoms,
            ws.n_atoms
        );

        let inv_span = 1.0 / (eps_max - eps_min).max(1e-12);
        let tau_sq = tau * tau;

        let mut x0 = Self::empty_like(atom_orb_offsets);
        let n_workers = if parallel && n_atoms >= 32 && ws.spas.len() > 1 {
            ws.spas.len().min(n_atoms / 8).max(1)
        } else {
            1
        };

        let extract_row = |i: usize, rc: &mut Vec<u32>, rv: &mut Vec<f64>| {
            rc.clear();
            rv.clear();
            let r0 = atom_orb_offsets[i] as usize;
            let r1 = atom_orb_offsets[i + 1] as usize;
            for j in 0..n_atoms {
                let c0 = atom_orb_offsets[j] as usize;
                let c1 = atom_orb_offsets[j + 1] as usize;
                let start_len = rv.len();
                let mut norm_sq = 0.0f64;
                for r in r0..r1 {
                    let row_base = r * n_orbs;
                    for c in c0..c1 {
                        let v = if r == c {
                            (eps_max - fock[row_base + c]) * inv_span
                        } else {
                            -fock[row_base + c] * inv_span
                        };
                        norm_sq += v * v;
                        rv.push(v);
                    }
                }
                if i == j || norm_sq >= tau_sq {
                    rc.push(j as u32);
                } else {
                    rv.truncate(start_len);
                }
            }
        };

        if n_workers == 1 {
            for i in 0..n_atoms {
                extract_row(i, &mut ws.row_cols[i], &mut ws.row_vals[i]);
            }
        } else {
            let next_row = AtomicUsize::new(0);
            let next_row_ref = &next_row;
            let rc_ptr = SendPtr(ws.row_cols.as_mut_ptr());
            let rv_ptr = SendPtr(ws.row_vals.as_mut_ptr());
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    s.spawn(move || loop {
                        let start = next_row_ref.fetch_add(4, Ordering::Relaxed);
                        if start >= n_atoms {
                            break;
                        }
                        let end = (start + 4).min(n_atoms);
                        for i in start..end {
                            let (rc, rv) = unsafe {
                                (&mut *rc_ptr.as_ptr().add(i), &mut *rv_ptr.as_ptr().add(i))
                            };
                            extract_row(i, rc, rv);
                        }
                    });
                }
            });
        }

        x0.row_ptr.resize(n_atoms + 1, 0);
        x0.row_ptr[0] = 0;
        let mut total_blocks = 0usize;
        let mut total_scalars = 0usize;
        for i in 0..n_atoms {
            total_blocks += ws.row_cols[i].len();
            total_scalars += ws.row_vals[i].len();
            x0.row_ptr[i + 1] = total_blocks;
        }
        x0.col_idx.reserve(total_blocks);
        x0.block_val_offsets.clear();
        x0.block_val_offsets.reserve(total_blocks + 1);
        x0.block_val_offsets.push(0);
        x0.values.resize_uninit_or_zero(total_scalars);

        let mut val_cursor = 0usize;
        for i in 0..n_atoms {
            let di = x0.atom_dims[i] as usize;
            let cols_i = &ws.row_cols[i];
            let vals_i = &ws.row_vals[i];
            x0.col_idx.extend_from_slice(cols_i);
            let dst_start = val_cursor;
            for &j in cols_i {
                let dj = x0.atom_dims[j as usize] as usize;
                val_cursor += di * dj;
                x0.block_val_offsets.push(val_cursor);
            }
            x0.values[dst_start..val_cursor].copy_from_slice(vals_i);
        }
        x0
    }

    /// Constructs `X_0 = (eps_max * I - F) / (eps_max - eps_min)` directly into BCSR format,
    /// pruning off-diagonal blocks with Frobenius norm `< tau`.
    pub fn from_fock_shifted_x0(
        fock: &[f64],
        atom_orb_offsets: &[u32],
        eps_min: f64,
        eps_max: f64,
        tau: f64,
    ) -> Self {
        assert!(
            atom_orb_offsets.len() >= 2,
            "atom_orb_offsets must contain at least 2 entries (1 atom)"
        );
        let n_atoms = atom_orb_offsets.len() - 1;
        let n_orbs = *atom_orb_offsets.last().unwrap() as usize;
        assert_eq!(fock.len(), n_orbs * n_orbs);

        let inv_span = 1.0 / (eps_max - eps_min).max(1e-12);
        let tau_sq = tau * tau;

        let mut atom_dims = Vec::with_capacity(n_atoms);
        let mut max_atom_dim = 1usize;
        for i in 0..n_atoms {
            let d = (atom_orb_offsets[i + 1] - atom_orb_offsets[i]) as usize;
            max_atom_dim = max_atom_dim.max(d);
            atom_dims.push(u8::try_from(d).expect("atom dim exceeds u8"));
        }

        let mut row_ptr = Vec::with_capacity(n_atoms + 1);
        row_ptr.push(0);
        let mut col_idx = Vec::with_capacity(n_atoms * (n_atoms.min(128)));
        let mut block_val_offsets = Vec::with_capacity(n_atoms * (n_atoms.min(128)) + 1);
        block_val_offsets.push(0);
        let mut vals_tmp = Vec::with_capacity(n_atoms * (n_atoms.min(128)) * 8);

        for i in 0..n_atoms {
            let r0 = atom_orb_offsets[i] as usize;
            let r1 = atom_orb_offsets[i + 1] as usize;
            for j in 0..n_atoms {
                let c0 = atom_orb_offsets[j] as usize;
                let c1 = atom_orb_offsets[j + 1] as usize;

                let mut norm_sq = 0.0f64;
                let start_len = vals_tmp.len();
                for r in r0..r1 {
                    let row_base = r * n_orbs;
                    for c in c0..c1 {
                        let v = if r == c {
                            (eps_max - fock[row_base + c]) * inv_span
                        } else {
                            -fock[row_base + c] * inv_span
                        };
                        norm_sq += v * v;
                        vals_tmp.push(v);
                    }
                }
                if i == j || norm_sq >= tau_sq {
                    col_idx.push(j as u32);
                    block_val_offsets.push(vals_tmp.len());
                } else {
                    vals_tmp.truncate(start_len);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let mut values = AlignedVec64::zeroed(vals_tmp.len());
        values.copy_from_slice(&vals_tmp);

        Self {
            n_atoms,
            n_orbs,
            atom_orb_offsets: atom_orb_offsets.to_vec(),
            atom_dims,
            max_atom_dim,
            row_ptr,
            col_idx,
            block_val_offsets,
            values,
        }
    }

    #[inline]
    pub fn nnz_blocks(&self) -> usize {
        self.col_idx.len()
    }

    #[inline]
    pub fn nnz_scalars(&self) -> usize {
        *self.block_val_offsets.last().unwrap_or(&0)
    }

    /// Computes `Tr(self)` by summing diagonals of `(I, I)` blocks.
    pub fn trace(&self) -> f64 {
        let mut tr = 0.0f64;
        for i in 0..self.n_atoms {
            let r0 = self.row_ptr[i];
            let r1 = self.row_ptr[i + 1];
            let cols = &self.col_idx[r0..r1];
            if let Ok(pos) = cols.binary_search(&(i as u32)) {
                let b_idx = r0 + pos;
                let d = self.atom_dims[i] as usize;
                let off = self.block_val_offsets[b_idx];
                let blk = &self.values[off..off + d * d];
                for k in 0..d {
                    tr += blk[k * d + k];
                }
            }
        }
        tr
    }

    /// Scales all matrix entries in-place by `alpha`.
    pub fn scale_in_place(&mut self, alpha: f64) {
        let len = self.nnz_scalars();
        for v in &mut self.values[..len] {
            *v *= alpha;
        }
    }

    /// Computes `||self||_F^2`.
    pub fn frobenius_norm_sq(&self) -> f64 {
        let len = self.nnz_scalars();
        let mut s = 0.0f64;
        for &v in &self.values[..len] {
            s += v * v;
        }
        s
    }

    /// Computes `Tr(self * dense)` assuming `dense` is symmetric `n_orbs x n_orbs` row-major.
    pub fn trace_product_with_dense(&self, dense: &[f64]) -> f64 {
        let no = self.n_orbs;
        assert_eq!(dense.len(), no * no);
        let mut sum = 0.0f64;
        for i in 0..self.n_atoms {
            let r0 = self.atom_orb_offsets[i] as usize;
            let dr = self.atom_dims[i] as usize;
            for b_idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[b_idx] as usize;
                let c0 = self.atom_orb_offsets[j] as usize;
                let dc = self.atom_dims[j] as usize;
                let off = self.block_val_offsets[b_idx];
                let blk = &self.values[off..off + dr * dc];
                for r in 0..dr {
                    let d_row = (r0 + r) * no + c0;
                    let b_row = r * dc;
                    for c in 0..dc {
                        sum += blk[b_row + c] * dense[d_row + c];
                    }
                }
            }
        }
        sum
    }

    /// Computes `||self - dense||_F` directly without subtracting large sums (cancellation-free).
    pub fn frobenius_diff_against_dense(&self, dense: &[f64]) -> f64 {
        let no = self.n_orbs;
        assert_eq!(dense.len(), no * no);
        let mut diff_sq = 0.0f64;

        for i in 0..self.n_atoms {
            let r0 = self.atom_orb_offsets[i] as usize;
            let dr = self.atom_dims[i] as usize;
            let row_start = self.row_ptr[i];
            let row_end = self.row_ptr[i + 1];
            let cols = &self.col_idx[row_start..row_end];
            let mut ptr = 0usize;

            for j in 0..self.n_atoms {
                let c0 = self.atom_orb_offsets[j] as usize;
                let dc = self.atom_dims[j] as usize;

                if ptr < cols.len() && cols[ptr] as usize == j {
                    let b_idx = row_start + ptr;
                    let off = self.block_val_offsets[b_idx];
                    let blk = &self.values[off..off + dr * dc];
                    for r in 0..dr {
                        let d_row = (r0 + r) * no + c0;
                        let b_row = r * dc;
                        for c in 0..dc {
                            let d = blk[b_row + c] - dense[d_row + c];
                            diff_sq += d * d;
                        }
                    }
                    ptr += 1;
                } else {
                    for r in 0..dr {
                        let d_row = (r0 + r) * no + c0;
                        for c in 0..dc {
                            let dv = dense[d_row + c];
                            diff_sq += dv * dv;
                        }
                    }
                }
            }
        }
        diff_sq.sqrt()
    }

    /// Scatters all non-zero BCSR blocks into an existing dense row-major slice `out` (`n_orbs * n_orbs`).
    pub fn write_to_dense_row_major(&self, out: &mut [f64]) {
        let no = self.n_orbs;
        assert_eq!(out.len(), no * no);
        out.fill(0.0);
        for i in 0..self.n_atoms {
            let r0 = self.atom_orb_offsets[i] as usize;
            let dr = self.atom_dims[i] as usize;
            for b_idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[b_idx] as usize;
                let c0 = self.atom_orb_offsets[j] as usize;
                let dc = self.atom_dims[j] as usize;
                let off = self.block_val_offsets[b_idx];
                let blk = &self.values[off..off + dr * dc];
                for r in 0..dr {
                    let out_row = (r0 + r) * no + c0;
                    let b_row = r * dc;
                    out[out_row..out_row + dc].copy_from_slice(&blk[b_row..b_row + dc]);
                }
            }
        }
    }

    /// Converts the BCSR matrix to a dense `n_orbs x n_orbs` row-major vector.
    pub fn to_dense_row_major(&self) -> Vec<f64> {
        let no = self.n_orbs;
        let mut out = vec![0.0f64; no * no];
        self.write_to_dense_row_major(&mut out);
        out
    }

    /// Computes exact idempotency error `||P^2 - 2 P||_F` using BCSR multiplication (zero pruning).
    pub fn spgemm_idempotency_error(&self, ws: &mut BcsrSp2Workspace) -> f64 {
        let mut p_sq_minus_2p = BcsrBlockMatrix::empty_like(&self.atom_orb_offsets);
        let (_, _) = ws.step_sp2_fused(self, &mut p_sq_minus_2p, false, 0.0, true);
        p_sq_minus_2p.frobenius_norm_sq().sqrt()
    }
}

#[derive(Debug)]
pub struct WorkerSpa {
    slot_stride: usize,
    acc: AlignedVec64,
    epoch_mark: Vec<u32>,
    epoch: u32,
    touched: Vec<u32>,
}

impl WorkerSpa {
    fn new(n_atoms: usize, max_atom_dim: usize) -> Self {
        let raw_stride = max_atom_dim * max_atom_dim;
        let slot_stride = raw_stride.div_ceil(8) * 8;
        Self {
            slot_stride,
            acc: AlignedVec64::zeroed(n_atoms * slot_stride),
            epoch_mark: vec![0u32; n_atoms],
            epoch: 0,
            touched: Vec::with_capacity(n_atoms.min(512)),
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        if self.epoch == u32::MAX {
            self.epoch_mark.fill(0);
            self.epoch = 0;
        }
        self.epoch += 1;
        self.epoch
    }
}

/// Reusable workspace for zero-reallocation Gustavson BCSR SP2 iterations.
#[derive(Debug)]
pub struct BcsrSp2Workspace {
    n_atoms: usize,
    spas: Vec<WorkerSpa>,
    row_cols: Vec<Vec<u32>>,
    row_vals: Vec<Vec<f64>>,
    deg: Vec<usize>,
    row_scalar_counts: Vec<usize>,
    row_val_start: Vec<usize>,
    write_blk_pos: Vec<usize>,
    write_val_pos: Vec<usize>,
    use_avx2_fma: bool,
}

struct SendPtr<T>(*mut T);
impl<T> Clone for SendPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

impl BcsrSp2Workspace {
    pub fn new(n_atoms: usize, max_atom_dim: usize) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let mut spas = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            spas.push(WorkerSpa::new(n_atoms, max_atom_dim));
        }
        let mut row_cols = Vec::with_capacity(n_atoms);
        let mut row_vals = Vec::with_capacity(n_atoms);
        for _ in 0..n_atoms {
            row_cols.push(Vec::new());
            row_vals.push(Vec::new());
        }
        Self {
            n_atoms,
            spas,
            row_cols,
            row_vals,
            deg: vec![0; n_atoms],
            row_scalar_counts: vec![0; n_atoms],
            row_val_start: vec![0; n_atoms],
            write_blk_pos: vec![0; n_atoms],
            write_val_pos: vec![0; n_atoms],
            use_avx2_fma: cpu_supports_avx2_fma(),
        }
    }

    #[inline]
    fn assert_compatible(&self, x_cur: &BcsrBlockMatrix, x_next: &BcsrBlockMatrix) {
        assert_eq!(
            x_cur.n_atoms, self.n_atoms,
            "x_cur.n_atoms ({}) != workspace.n_atoms ({})",
            x_cur.n_atoms, self.n_atoms
        );
        assert_eq!(
            x_next.n_atoms, self.n_atoms,
            "x_next.n_atoms ({}) != workspace.n_atoms ({})",
            x_next.n_atoms, self.n_atoms
        );
        let needed_stride = x_cur.max_atom_dim * x_cur.max_atom_dim;
        assert!(
            !self.spas.is_empty() && needed_stride <= self.spas[0].slot_stride,
            "BcsrSp2Workspace slot_stride ({}) too small for max_atom_dim^2 ({})",
            self.spas.first().map(|s| s.slot_stride).unwrap_or(0),
            needed_stride
        );
    }

    /// Executes one fused Niklasson SP2 step (`X_{next} = prune(X^2 or 2X - X^2, tau)`).
    /// Explores strictly the upper triangle (`j >= i`) and mirrors into full symmetric BCSR.
    pub fn step_sp2_fused(
        &mut self,
        x_cur: &BcsrBlockMatrix,
        x_next: &mut BcsrBlockMatrix,
        branch_sq_only: bool,
        tau: f64,
        parallel: bool,
    ) -> (f64, f64) {
        self.assert_compatible(x_cur, x_next);
        let na = self.n_atoms;
        let n_workers = if parallel && na >= 16 && self.spas.len() > 1 {
            self.spas.len().min(na / 8).max(1)
        } else {
            1
        };
        if n_workers == 1 {
            return self.step_sp2_fused_seq(x_cur, x_next, branch_sq_only, tau);
        }

        let tau_sq = tau * tau;
        let use_avx2 = self.use_avx2_fma;
        let next_row = AtomicUsize::new(0);
        let next_row_ref = &next_row;
        let chunk_size = 4usize;
        let row_cols_ptr = SendPtr(self.row_cols.as_mut_ptr());
        let row_vals_ptr = SendPtr(self.row_vals.as_mut_ptr());
        let spas_slice = &mut self.spas[..n_workers];

        let mut thread_traces = vec![0.0f64; n_workers];
        let mut thread_diffs = vec![0.0f64; n_workers];

        std::thread::scope(|s| {
            for ((spa, tr_out), df_out) in spas_slice
                .iter_mut()
                .zip(thread_traces.iter_mut())
                .zip(thread_diffs.iter_mut())
            {
                s.spawn(move || {
                    let (tr, df) = worker_drain_rows(
                        na,
                        chunk_size,
                        next_row_ref,
                        x_cur,
                        branch_sq_only,
                        tau_sq,
                        use_avx2,
                        spa,
                        row_cols_ptr,
                        row_vals_ptr,
                    );
                    *tr_out = tr;
                    *df_out = df;
                });
            }
        });

        let total_trace: f64 = thread_traces.iter().sum();
        let total_diff_sq: f64 = thread_diffs.iter().sum();
        self.flatten_upper_to_symmetric(x_cur, x_next);
        (total_trace, total_diff_sq)
    }

    /// Executes the full SP2 loop using ONE persistent `std::thread::scope` barrier pool across
    /// all iterations (eliminating per-iteration OS thread spawn/join overhead).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_persistent_sp2(
        &mut self,
        x_cur: &mut BcsrBlockMatrix,
        x_next: &mut BcsrBlockMatrix,
        target_occ: f64,
        tau: f64,
        max_iter: usize,
        diff_tol: f64,
        trace_tol: f64,
        parallel: bool,
    ) -> (usize, bool, f64, f64) {
        self.assert_compatible(x_cur, x_next);
        let na = self.n_atoms;
        let tau_sq = tau * tau;
        let use_avx2 = self.use_avx2_fma;
        let n_workers = if parallel && na >= 16 && self.spas.len() > 1 {
            self.spas.len().min(na / 8).max(1)
        } else {
            1
        };

        let mut cur_trace = x_cur.trace();
        let mut final_diff_frob = f64::INFINITY;
        let mut prev_diff_frob = f64::INFINITY;
        let mut prev_trace_err = f64::INFINITY;
        let mut converged = false;
        let mut iters = 0usize;

        if n_workers == 1 {
            for iter in 1..=max_iter {
                iters = iter;
                let branch_sq_only = cur_trace >= target_occ;
                let (next_trace, diff_sq) =
                    self.step_sp2_fused_seq(x_cur, x_next, branch_sq_only, tau);
                let diff_frob = diff_sq.sqrt();
                let trace_err = (next_trace - target_occ).abs();

                if iter >= 10
                    && prev_trace_err < 1e-6
                    && prev_diff_frob < 5e-6
                    && diff_frob > prev_diff_frob * 1.10
                {
                    iters = iter - 1;
                    final_diff_frob = prev_diff_frob;
                    converged = true;
                    break;
                }

                std::mem::swap(x_cur, x_next);
                cur_trace = next_trace;
                final_diff_frob = diff_frob;
                prev_diff_frob = diff_frob;
                prev_trace_err = trace_err;

                if iter >= 2 && diff_frob < diff_tol && trace_err < trace_tol {
                    converged = true;
                    break;
                }
            }
            return (iters, converged, final_diff_frob, cur_trace);
        }

        // Persistent thread-pool state shared across iterations via std::sync::Barrier
        let start_barrier = Barrier::new(n_workers);
        let end_barrier = Barrier::new(n_workers);
        let done_flag = AtomicBool::new(false);
        let branch_flag = AtomicBool::new(true);
        let x_cur_ptr_atomic = AtomicUsize::new(0);
        let next_row = AtomicUsize::new(0);
        let chunk_size = 4usize;

        let row_cols_ptr = SendPtr(self.row_cols.as_mut_ptr());
        let row_vals_ptr = SendPtr(self.row_vals.as_mut_ptr());
        let mut thread_traces = vec![0.0f64; n_workers];
        let mut thread_diffs = vec![0.0f64; n_workers];
        let tr_ptr = SendPtr(thread_traces.as_mut_ptr());
        let df_ptr = SendPtr(thread_diffs.as_mut_ptr());

        let (head_spa_slice, tail_spas) = self.spas[..n_workers].split_at_mut(1);
        let main_spa = &mut head_spa_slice[0];

        std::thread::scope(|s| {
            for (tid, spa) in tail_spas.iter_mut().enumerate() {
                let worker_id = tid + 1;
                let sb = &start_barrier;
                let eb = &end_barrier;
                let df_flag = &done_flag;
                let br_flag = &branch_flag;
                let xc_ptr_at = &x_cur_ptr_atomic;
                let nr_ref = &next_row;

                s.spawn(move || loop {
                    sb.wait();
                    if df_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let xc_ref: &BcsrBlockMatrix =
                        unsafe { &*(xc_ptr_at.load(Ordering::Acquire) as *const BcsrBlockMatrix) };
                    let br = br_flag.load(Ordering::Acquire);
                    let (tr, df) = worker_drain_rows(
                        na,
                        chunk_size,
                        nr_ref,
                        xc_ref,
                        br,
                        tau_sq,
                        use_avx2,
                        spa,
                        row_cols_ptr,
                        row_vals_ptr,
                    );
                    unsafe {
                        *tr_ptr.as_ptr().add(worker_id) = tr;
                        *df_ptr.as_ptr().add(worker_id) = df;
                    }
                    eb.wait();
                });
            }

            // Coordinator runs on current thread as worker 0 and executes sequential flatten/control
            for iter in 1..=max_iter {
                iters = iter;
                let branch_sq_only = cur_trace >= target_occ;
                branch_flag.store(branch_sq_only, Ordering::Release);
                x_cur_ptr_atomic.store(
                    (x_cur as *const BcsrBlockMatrix) as usize,
                    Ordering::Release,
                );
                next_row.store(0, Ordering::Release);
                done_flag.store(false, Ordering::Release);

                start_barrier.wait();

                let (tr0, df0) = worker_drain_rows(
                    na,
                    chunk_size,
                    &next_row,
                    x_cur,
                    branch_sq_only,
                    tau_sq,
                    use_avx2,
                    main_spa,
                    row_cols_ptr,
                    row_vals_ptr,
                );
                unsafe {
                    *tr_ptr.as_ptr() = tr0;
                    *df_ptr.as_ptr() = df0;
                }

                end_barrier.wait();

                let mut next_trace = 0.0f64;
                let mut diff_sq = 0.0f64;
                for w in 0..n_workers {
                    next_trace += unsafe { *tr_ptr.as_ptr().add(w) };
                    diff_sq += unsafe { *df_ptr.as_ptr().add(w) };
                }
                let diff_frob = diff_sq.sqrt();
                let trace_err = (next_trace - target_occ).abs();

                if iter >= 10
                    && prev_trace_err < 1e-6
                    && prev_diff_frob < 5e-6
                    && diff_frob > prev_diff_frob * 1.10
                {
                    iters = iter - 1;
                    final_diff_frob = prev_diff_frob;
                    converged = true;
                    break;
                }

                flatten_upper_to_symmetric_buffers(
                    na,
                    &self.row_cols,
                    &self.row_vals,
                    &mut self.deg,
                    &mut self.row_scalar_counts,
                    &mut self.row_val_start,
                    &mut self.write_blk_pos,
                    &mut self.write_val_pos,
                    x_cur,
                    x_next,
                );

                std::mem::swap(x_cur, x_next);
                cur_trace = next_trace;
                final_diff_frob = diff_frob;
                prev_diff_frob = diff_frob;
                prev_trace_err = trace_err;

                if iter >= 2 && diff_frob < diff_tol && trace_err < trace_tol {
                    converged = true;
                    break;
                }
            }

            // Wake workers cleanly to exit scope
            done_flag.store(true, Ordering::Release);
            start_barrier.wait();
        });

        (iters, converged, final_diff_frob, cur_trace)
    }

    fn step_sp2_fused_seq(
        &mut self,
        x_cur: &BcsrBlockMatrix,
        x_next: &mut BcsrBlockMatrix,
        branch_sq_only: bool,
        tau: f64,
    ) -> (f64, f64) {
        let na = self.n_atoms;
        let tau_sq = tau * tau;
        let use_avx2 = self.use_avx2_fma;
        let spa = &mut self.spas[0];
        let mut total_trace = 0.0f64;
        let mut total_diff_sq = 0.0f64;

        for i in 0..na {
            let (tr, df) = process_row_gustavson_auto(
                i,
                x_cur,
                branch_sq_only,
                tau_sq,
                use_avx2,
                spa,
                &mut self.row_cols[i],
                &mut self.row_vals[i],
            );
            total_trace += tr;
            total_diff_sq += df;
        }
        self.flatten_upper_to_symmetric(x_cur, x_next);
        (total_trace, total_diff_sq)
    }

    fn flatten_upper_to_symmetric(
        &mut self,
        x_cur: &BcsrBlockMatrix,
        x_next: &mut BcsrBlockMatrix,
    ) {
        flatten_upper_to_symmetric_buffers(
            self.n_atoms,
            &self.row_cols,
            &self.row_vals,
            &mut self.deg,
            &mut self.row_scalar_counts,
            &mut self.row_val_start,
            &mut self.write_blk_pos,
            &mut self.write_val_pos,
            x_cur,
            x_next,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_drain_rows(
    na: usize,
    chunk_size: usize,
    next_row: &AtomicUsize,
    x_cur: &BcsrBlockMatrix,
    branch_sq_only: bool,
    tau_sq: f64,
    use_avx2: bool,
    spa: &mut WorkerSpa,
    row_cols_ptr: SendPtr<Vec<u32>>,
    row_vals_ptr: SendPtr<Vec<f64>>,
) -> (f64, f64) {
    let mut local_tr = 0.0f64;
    let mut local_df = 0.0f64;
    loop {
        let start = next_row.fetch_add(chunk_size, Ordering::Relaxed);
        if start >= na {
            break;
        }
        let end = (start + chunk_size).min(na);
        for i in start..end {
            let (rc, rv) = unsafe {
                (
                    &mut *row_cols_ptr.as_ptr().add(i),
                    &mut *row_vals_ptr.as_ptr().add(i),
                )
            };
            let (tr, df) =
                process_row_gustavson_auto(i, x_cur, branch_sq_only, tau_sq, use_avx2, spa, rc, rv);
            local_tr += tr;
            local_df += df;
        }
    }
    (local_tr, local_df)
}

#[allow(clippy::too_many_arguments)]
fn flatten_upper_to_symmetric_buffers(
    na: usize,
    row_cols: &[Vec<u32>],
    row_vals: &[Vec<f64>],
    deg: &mut [usize],
    row_scalar_counts: &mut [usize],
    row_val_start: &mut [usize],
    write_blk_pos: &mut [usize],
    write_val_pos: &mut [usize],
    x_cur: &BcsrBlockMatrix,
    x_next: &mut BcsrBlockMatrix,
) {
    deg.fill(0);
    row_scalar_counts.fill(0);

    for i in 0..na {
        let di = x_cur.atom_dims[i] as usize;
        for &j_u32 in &row_cols[i] {
            let j = j_u32 as usize;
            let dj = x_cur.atom_dims[j] as usize;
            let blen = di * dj;
            deg[i] += 1;
            row_scalar_counts[i] += blen;
            if j != i {
                deg[j] += 1;
                row_scalar_counts[j] += blen;
            }
        }
    }

    x_next.row_ptr.resize(na + 1, 0);
    x_next.row_ptr[0] = 0;
    let mut total_blocks = 0usize;
    let mut total_scalars = 0usize;
    for i in 0..na {
        write_blk_pos[i] = total_blocks;
        write_val_pos[i] = total_scalars;
        row_val_start[i] = total_scalars;
        total_blocks += deg[i];
        total_scalars += row_scalar_counts[i];
        x_next.row_ptr[i + 1] = total_blocks;
    }

    x_next.col_idx.resize(total_blocks, 0);
    x_next.block_val_offsets.resize(total_blocks + 1, 0);
    x_next.values.resize_uninit_or_zero(total_scalars);

    for i in 0..na {
        let di = x_cur.atom_dims[i] as usize;
        let cols_i = &row_cols[i];
        let vals_i = &row_vals[i];
        let mut src_off = 0usize;

        for &j_u32 in cols_i {
            let j = j_u32 as usize;
            let dj = x_cur.atom_dims[j] as usize;
            let blen = di * dj;
            let blk = &vals_i[src_off..src_off + blen];
            src_off += blen;

            let bi = write_blk_pos[i];
            let vi = write_val_pos[i];
            x_next.col_idx[bi] = j_u32;
            x_next.block_val_offsets[bi] = vi;
            x_next.values[vi..vi + blen].copy_from_slice(blk);
            write_blk_pos[i] = bi + 1;
            write_val_pos[i] = vi + blen;

            if j != i {
                let bj = write_blk_pos[j];
                let vj = write_val_pos[j];
                x_next.col_idx[bj] = i as u32;
                x_next.block_val_offsets[bj] = vj;
                copy_transposed_block(di, dj, blk, &mut x_next.values[vj..vj + blen]);
                write_blk_pos[j] = bj + 1;
                write_val_pos[j] = vj + blen;
            }
        }
    }
    x_next.block_val_offsets[total_blocks] = total_scalars;
}

#[inline(always)]
fn copy_transposed_block(di: usize, dj: usize, src: &[f64], dst: &mut [f64]) {
    if di == 1 || dj == 1 {
        dst.copy_from_slice(src);
        return;
    }
    if di == 4 && dj == 4 {
        dst[0] = src[0];
        dst[1] = src[4];
        dst[2] = src[8];
        dst[3] = src[12];
        dst[4] = src[1];
        dst[5] = src[5];
        dst[6] = src[9];
        dst[7] = src[13];
        dst[8] = src[2];
        dst[9] = src[6];
        dst[10] = src[10];
        dst[11] = src[14];
        dst[12] = src[3];
        dst[13] = src[7];
        dst[14] = src[11];
        dst[15] = src[15];
        return;
    }
    for r in 0..di {
        for c in 0..dj {
            dst[c * di + r] = src[r * dj + c];
        }
    }
}

/// Safe runtime-dispatched Gustavson row kernel (`ISSUE-001` compliant): uses AVX2+FMA when
/// `cpu_supports_avx2_fma()` is true and transparently falls back to portable scalar otherwise.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn process_row_gustavson_auto(
    row_i: usize,
    x_cur: &BcsrBlockMatrix,
    branch_sq_only: bool,
    tau_sq: f64,
    use_avx2: bool,
    spa: &mut WorkerSpa,
    out_cols: &mut Vec<u32>,
    out_vals: &mut Vec<f64>,
) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && cpu_supports_avx2_fma() {
        return unsafe {
            process_row_gustavson_avx2(
                row_i,
                x_cur,
                branch_sq_only,
                tau_sq,
                spa,
                out_cols,
                out_vals,
            )
        };
    }
    let _ = use_avx2;
    process_row_gustavson_scalar(
        row_i,
        x_cur,
        branch_sq_only,
        tau_sq,
        spa,
        out_cols,
        out_vals,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn process_row_gustavson_avx2(
    row_i: usize,
    x_cur: &BcsrBlockMatrix,
    branch_sq_only: bool,
    tau_sq: f64,
    spa: &mut WorkerSpa,
    out_cols: &mut Vec<u32>,
    out_vals: &mut Vec<f64>,
) -> (f64, f64) {
    process_row_gustavson_inner::<true>(
        row_i,
        x_cur,
        branch_sq_only,
        tau_sq,
        spa,
        out_cols,
        out_vals,
    )
}

fn process_row_gustavson_scalar(
    row_i: usize,
    x_cur: &BcsrBlockMatrix,
    branch_sq_only: bool,
    tau_sq: f64,
    spa: &mut WorkerSpa,
    out_cols: &mut Vec<u32>,
    out_vals: &mut Vec<f64>,
) -> (f64, f64) {
    process_row_gustavson_inner::<false>(
        row_i,
        x_cur,
        branch_sq_only,
        tau_sq,
        spa,
        out_cols,
        out_vals,
    )
}

#[inline(always)]
fn process_row_gustavson_inner<const AVX2: bool>(
    row_i: usize,
    x_cur: &BcsrBlockMatrix,
    branch_sq_only: bool,
    tau_sq: f64,
    spa: &mut WorkerSpa,
    out_cols: &mut Vec<u32>,
    out_vals: &mut Vec<f64>,
) -> (f64, f64) {
    let di = x_cur.atom_dims[row_i] as usize;
    let stride = spa.slot_stride;
    let epoch = spa.next_epoch();
    spa.touched.clear();

    let cur_r0 = x_cur.row_ptr[row_i];
    let cur_r1 = x_cur.row_ptr[row_i + 1];
    let cur_cols_all = &x_cur.col_idx[cur_r0..cur_r1];
    let diag_local_pos = cur_cols_all.partition_point(|&c| (c as usize) < row_i);
    let cur_cols_upper = &cur_cols_all[diag_local_pos..];

    // Branch B: initialize SPA (upper triangle j >= row_i) with 2 * X_n[row_i, j]
    if !branch_sq_only {
        for (rel_idx, &j_u32) in cur_cols_upper.iter().enumerate() {
            let j = j_u32 as usize;
            let dj = x_cur.atom_dims[j] as usize;
            let blen = di * dj;
            let b_idx = cur_r0 + diag_local_pos + rel_idx;
            let off = x_cur.block_val_offsets[b_idx];
            let src = &x_cur.values[off..off + blen];

            spa.epoch_mark[j] = epoch;
            spa.touched.push(j_u32);
            let dst = &mut spa.acc[j * stride..j * stride + blen];
            for t in 0..blen {
                dst[t] = 2.0 * src[t];
            }
        }
    }

    // Accumulate (+/-) sum_k X_cur[i, k] * X_cur[k, j] strictly for upper triangle j >= row_i
    let row_i_u32 = row_i as u32;
    for idx_k in cur_r0..cur_r1 {
        let k = x_cur.col_idx[idx_k] as usize;
        let dk = x_cur.atom_dims[k] as usize;
        let off_ik = x_cur.block_val_offsets[idx_k];
        let a_blk = &x_cur.values[off_ik..off_ik + di * dk];

        let k_r0 = x_cur.row_ptr[k];
        let k_r1 = x_cur.row_ptr[k + 1];
        let k_cols = &x_cur.col_idx[k_r0..k_r1];
        let start_j_rel = k_cols.partition_point(|&c| c < row_i_u32);

        for idx_j in (k_r0 + start_j_rel)..k_r1 {
            let j_u32 = x_cur.col_idx[idx_j];
            let j = j_u32 as usize;
            let dj = x_cur.atom_dims[j] as usize;
            let blen = di * dj;
            let off_kj = x_cur.block_val_offsets[idx_j];
            let b_blk = &x_cur.values[off_kj..off_kj + dk * dj];

            let acc_start = j * stride;
            let c_blk = &mut spa.acc[acc_start..acc_start + blen];
            if spa.epoch_mark[j] != epoch {
                spa.epoch_mark[j] = epoch;
                spa.touched.push(j_u32);
                c_blk.fill(0.0);
            }

            if AVX2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if branch_sq_only {
                        accum_block_add_avx2_inline(di, dk, dj, a_blk, b_blk, c_blk);
                    } else {
                        accum_block_sub_avx2_inline(di, dk, dj, a_blk, b_blk, c_blk);
                    }
                }
            } else if branch_sq_only {
                accum_block_add_scalar(di, dk, dj, a_blk, b_blk, c_blk);
            } else {
                accum_block_sub_scalar(di, dk, dj, a_blk, b_blk, c_blk);
            }
        }
    }

    spa.touched.sort_unstable();

    out_cols.clear();
    out_vals.clear();

    let mut row_trace = 0.0f64;
    let mut row_diff_sq = 0.0f64;

    let mut p_new = 0usize;
    let mut p_old = 0usize;
    let n_new = spa.touched.len();
    let n_old = cur_cols_upper.len();
    let old_base_bidx = cur_r0 + diag_local_pos;

    while p_new < n_new && p_old < n_old {
        let c_new = spa.touched[p_new] as usize;
        let c_old = cur_cols_upper[p_old] as usize;
        if c_new < c_old {
            let dj = x_cur.atom_dims[c_new] as usize;
            let blen = di * dj;
            let slot = &spa.acc[c_new * stride..c_new * stride + blen];
            let mut n2 = 0.0f64;
            for &v in slot {
                n2 += v * v;
            }
            if c_new == row_i || n2 >= tau_sq {
                out_cols.push(c_new as u32);
                out_vals.extend_from_slice(slot);
                let sym_w = if c_new == row_i { 1.0 } else { 2.0 };
                row_diff_sq += sym_w * n2;
                if c_new == row_i {
                    for k in 0..di {
                        row_trace += slot[k * di + k];
                    }
                }
            }
            p_new += 1;
        } else if c_old < c_new {
            let dj = x_cur.atom_dims[c_old] as usize;
            let blen = di * dj;
            let off_old = x_cur.block_val_offsets[old_base_bidx + p_old];
            let old_blk = &x_cur.values[off_old..off_old + blen];
            let mut o2 = 0.0f64;
            for &v in old_blk {
                o2 += v * v;
            }
            let sym_w = if c_old == row_i { 1.0 } else { 2.0 };
            row_diff_sq += sym_w * o2;
            p_old += 1;
        } else {
            let dj = x_cur.atom_dims[c_new] as usize;
            let blen = di * dj;
            let slot = &spa.acc[c_new * stride..c_new * stride + blen];
            let off_old = x_cur.block_val_offsets[old_base_bidx + p_old];
            let old_blk = &x_cur.values[off_old..off_old + blen];
            let mut n2 = 0.0f64;
            for &v in slot {
                n2 += v * v;
            }
            let sym_w = if c_new == row_i { 1.0 } else { 2.0 };
            if c_new == row_i || n2 >= tau_sq {
                out_cols.push(c_new as u32);
                out_vals.extend_from_slice(slot);
                let mut d2 = 0.0f64;
                for t in 0..blen {
                    let d = slot[t] - old_blk[t];
                    d2 += d * d;
                }
                row_diff_sq += sym_w * d2;
                if c_new == row_i {
                    for k in 0..di {
                        row_trace += slot[k * di + k];
                    }
                }
            } else {
                let mut o2 = 0.0f64;
                for &v in old_blk {
                    o2 += v * v;
                }
                row_diff_sq += sym_w * o2;
            }
            p_new += 1;
            p_old += 1;
        }
    }

    while p_new < n_new {
        let c_new = spa.touched[p_new] as usize;
        let dj = x_cur.atom_dims[c_new] as usize;
        let blen = di * dj;
        let slot = &spa.acc[c_new * stride..c_new * stride + blen];
        let mut n2 = 0.0f64;
        for &v in slot {
            n2 += v * v;
        }
        if c_new == row_i || n2 >= tau_sq {
            out_cols.push(c_new as u32);
            out_vals.extend_from_slice(slot);
            let sym_w = if c_new == row_i { 1.0 } else { 2.0 };
            row_diff_sq += sym_w * n2;
            if c_new == row_i {
                for k in 0..di {
                    row_trace += slot[k * di + k];
                }
            }
        }
        p_new += 1;
    }

    while p_old < n_old {
        let c_old = cur_cols_upper[p_old] as usize;
        let dj = x_cur.atom_dims[c_old] as usize;
        let blen = di * dj;
        let off_old = x_cur.block_val_offsets[old_base_bidx + p_old];
        let old_blk = &x_cur.values[off_old..off_old + blen];
        let mut o2 = 0.0f64;
        for &v in old_blk {
            o2 += v * v;
        }
        let sym_w = if c_old == row_i { 1.0 } else { 2.0 };
        row_diff_sq += sym_w * o2;
        p_old += 1;
    }

    (row_trace, row_diff_sq)
}

#[inline(always)]
fn accum_block_add_scalar(di: usize, dk: usize, dj: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    if di == 1 && dk == 1 && dj == 1 {
        c[0] += a[0] * b[0];
        return;
    }
    if di == 1 && dk == 4 && dj == 1 {
        c[0] += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        return;
    }
    for r in 0..di {
        let a_row = &a[r * dk..(r + 1) * dk];
        let c_row = &mut c[r * dj..(r + 1) * dj];
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * dj..(k + 1) * dj];
            for col in 0..dj {
                c_row[col] += aik * b_row[col];
            }
        }
    }
}

#[inline(always)]
fn accum_block_sub_scalar(di: usize, dk: usize, dj: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    if di == 1 && dk == 1 && dj == 1 {
        c[0] -= a[0] * b[0];
        return;
    }
    if di == 1 && dk == 4 && dj == 1 {
        c[0] -= a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        return;
    }
    for r in 0..di {
        let a_row = &a[r * dk..(r + 1) * dk];
        let c_row = &mut c[r * dj..(r + 1) * dj];
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * dj..(k + 1) * dj];
            for col in 0..dj {
                c_row[col] -= aik * b_row[col];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn accum_block_add_avx2_inline(
    di: usize,
    dk: usize,
    dj: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    let bp = b.as_ptr();
    let ap = a.as_ptr();
    let cp = c.as_mut_ptr();

    match (di, dk, dj) {
        (4, 4, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b2 = _mm256_loadu_pd(bp.add(8));
            let b3 = _mm256_loadu_pd(bp.add(12));

            for r in 0..4 {
                let ar = ap.add(r * 4);
                let mut cr = _mm256_loadu_pd(cp.add(r * 4));
                cr = _mm256_fmadd_pd(_mm256_set1_pd(*ar), b0, cr);
                cr = _mm256_fmadd_pd(_mm256_set1_pd(*ar.add(1)), b1, cr);
                cr = _mm256_fmadd_pd(_mm256_set1_pd(*ar.add(2)), b2, cr);
                cr = _mm256_fmadd_pd(_mm256_set1_pd(*ar.add(3)), b3, cr);
                _mm256_storeu_pd(cp.add(r * 4), cr);
            }
        }
        (1, 4, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b2 = _mm256_loadu_pd(bp.add(8));
            let b3 = _mm256_loadu_pd(bp.add(12));
            let mut c0 = _mm256_loadu_pd(cp);
            c0 = _mm256_fmadd_pd(_mm256_set1_pd(*ap), b0, c0);
            c0 = _mm256_fmadd_pd(_mm256_set1_pd(*ap.add(1)), b1, c0);
            c0 = _mm256_fmadd_pd(_mm256_set1_pd(*ap.add(2)), b2, c0);
            c0 = _mm256_fmadd_pd(_mm256_set1_pd(*ap.add(3)), b3, c0);
            _mm256_storeu_pd(cp, c0);
        }
        (4, 1, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            for r in 0..4 {
                let ar = _mm256_set1_pd(*ap.add(r));
                let cr = _mm256_loadu_pd(cp.add(r * 4));
                _mm256_storeu_pd(cp.add(r * 4), _mm256_fmadd_pd(ar, b0, cr));
            }
        }
        (4, 4, 1) => {
            let b0 = *bp;
            let b1 = *bp.add(1);
            let b2 = *bp.add(2);
            let b3 = *bp.add(3);
            for r in 0..4 {
                let ar = ap.add(r * 4);
                *cp.add(r) +=
                    (*ar) * b0 + (*ar.add(1)) * b1 + (*ar.add(2)) * b2 + (*ar.add(3)) * b3;
            }
        }
        (1, 1, 4) => {
            let a0 = _mm256_set1_pd(*ap);
            let b0 = _mm256_loadu_pd(bp);
            let c0 = _mm256_loadu_pd(cp);
            _mm256_storeu_pd(cp, _mm256_fmadd_pd(a0, b0, c0));
        }
        (4, 1, 1) => {
            let b0 = _mm256_set1_pd(*bp);
            let a0 = _mm256_loadu_pd(ap);
            let c0 = _mm256_loadu_pd(cp);
            _mm256_storeu_pd(cp, _mm256_fmadd_pd(a0, b0, c0));
        }
        (1, 4, 1) => {
            *cp += (*ap) * (*bp)
                + (*ap.add(1)) * (*bp.add(1))
                + (*ap.add(2)) * (*bp.add(2))
                + (*ap.add(3)) * (*bp.add(3));
        }
        (1, 1, 1) => {
            *cp += (*ap) * (*bp);
        }
        _ => accum_block_add_scalar(di, dk, dj, a, b, c),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn accum_block_sub_avx2_inline(
    di: usize,
    dk: usize,
    dj: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    let bp = b.as_ptr();
    let ap = a.as_ptr();
    let cp = c.as_mut_ptr();

    match (di, dk, dj) {
        (4, 4, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b2 = _mm256_loadu_pd(bp.add(8));
            let b3 = _mm256_loadu_pd(bp.add(12));

            for r in 0..4 {
                let ar = ap.add(r * 4);
                let mut cr = _mm256_loadu_pd(cp.add(r * 4));
                cr = _mm256_fnmadd_pd(_mm256_set1_pd(*ar), b0, cr);
                cr = _mm256_fnmadd_pd(_mm256_set1_pd(*ar.add(1)), b1, cr);
                cr = _mm256_fnmadd_pd(_mm256_set1_pd(*ar.add(2)), b2, cr);
                cr = _mm256_fnmadd_pd(_mm256_set1_pd(*ar.add(3)), b3, cr);
                _mm256_storeu_pd(cp.add(r * 4), cr);
            }
        }
        (1, 4, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b2 = _mm256_loadu_pd(bp.add(8));
            let b3 = _mm256_loadu_pd(bp.add(12));
            let mut c0 = _mm256_loadu_pd(cp);
            c0 = _mm256_fnmadd_pd(_mm256_set1_pd(*ap), b0, c0);
            c0 = _mm256_fnmadd_pd(_mm256_set1_pd(*ap.add(1)), b1, c0);
            c0 = _mm256_fnmadd_pd(_mm256_set1_pd(*ap.add(2)), b2, c0);
            c0 = _mm256_fnmadd_pd(_mm256_set1_pd(*ap.add(3)), b3, c0);
            _mm256_storeu_pd(cp, c0);
        }
        (4, 1, 4) => {
            let b0 = _mm256_loadu_pd(bp);
            for r in 0..4 {
                let ar = _mm256_set1_pd(*ap.add(r));
                let cr = _mm256_loadu_pd(cp.add(r * 4));
                _mm256_storeu_pd(cp.add(r * 4), _mm256_fnmadd_pd(ar, b0, cr));
            }
        }
        (4, 4, 1) => {
            let b0 = *bp;
            let b1 = *bp.add(1);
            let b2 = *bp.add(2);
            let b3 = *bp.add(3);
            for r in 0..4 {
                let ar = ap.add(r * 4);
                *cp.add(r) -=
                    (*ar) * b0 + (*ar.add(1)) * b1 + (*ar.add(2)) * b2 + (*ar.add(3)) * b3;
            }
        }
        (1, 1, 4) => {
            let a0 = _mm256_set1_pd(*ap);
            let b0 = _mm256_loadu_pd(bp);
            let c0 = _mm256_loadu_pd(cp);
            _mm256_storeu_pd(cp, _mm256_fnmadd_pd(a0, b0, c0));
        }
        (4, 1, 1) => {
            let b0 = _mm256_set1_pd(*bp);
            let a0 = _mm256_loadu_pd(ap);
            let c0 = _mm256_loadu_pd(cp);
            _mm256_storeu_pd(cp, _mm256_fnmadd_pd(a0, b0, c0));
        }
        (1, 4, 1) => {
            *cp -= (*ap) * (*bp)
                + (*ap.add(1)) * (*bp.add(1))
                + (*ap.add(2)) * (*bp.add(2))
                + (*ap.add(3)) * (*bp.add(3));
        }
        (1, 1, 1) => {
            *cp -= (*ap) * (*bp);
        }
        _ => accum_block_sub_scalar(di, dk, dj, a, b, c),
    }
}

/// Safe runtime-dispatched block multiply-add `C += A * B` (`ISSUE-001` compliant).
#[inline]
pub fn accum_block_add_auto(di: usize, dk: usize, dj: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    assert!(a.len() >= di * dk && b.len() >= dk * dj && c.len() >= di * dj);
    #[cfg(target_arch = "x86_64")]
    if cpu_supports_avx2_fma() {
        unsafe {
            accum_block_add_avx2_inline(di, dk, dj, a, b, c);
        }
        return;
    }
    accum_block_add_scalar(di, dk, dj, a, b, c);
}

/// Safe runtime-dispatched block multiply-subtract `C -= A * B` (`ISSUE-001` compliant).
#[inline]
pub fn accum_block_sub_auto(di: usize, dk: usize, dj: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    assert!(a.len() >= di * dk && b.len() >= dk * dj && c.len() >= di * dj);
    #[cfg(target_arch = "x86_64")]
    if cpu_supports_avx2_fma() {
        unsafe {
            accum_block_sub_avx2_inline(di, dk, dj, a, b, c);
        }
        return;
    }
    accum_block_sub_scalar(di, dk, dj, a, b, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_vec64_alignment_and_block_auto_vs_scalar() {
        let buf = AlignedVec64::zeroed(128);
        assert_eq!((buf.as_ptr() as usize) % 64, 0);

        for &(di, dk, dj) in &[
            (1, 1, 1),
            (1, 1, 4),
            (1, 4, 1),
            (1, 4, 4),
            (4, 1, 1),
            (4, 1, 4),
            (4, 4, 1),
            (4, 4, 4),
            (9, 4, 4),
        ] {
            let a: Vec<f64> = (0..di * dk).map(|i| 0.1 * ((i + 1) as f64)).collect();
            let b: Vec<f64> = (0..dk * dj).map(|i| -0.07 * ((i + 2) as f64)).collect();
            let init: Vec<f64> = (0..di * dj).map(|i| 0.5 + 0.03 * (i as f64)).collect();

            let mut c_auto_add = init.clone();
            let mut c_scal_add = init.clone();
            accum_block_add_auto(di, dk, dj, &a, &b, &mut c_auto_add);
            accum_block_add_scalar(di, dk, dj, &a, &b, &mut c_scal_add);
            for (x, y) in c_auto_add.iter().zip(c_scal_add.iter()) {
                assert!(
                    (x - y).abs() < 1e-13,
                    "add mismatch ({di},{dk},{dj}): {x} vs {y}"
                );
            }

            let mut c_auto_sub = init.clone();
            let mut c_scal_sub = init;
            accum_block_sub_auto(di, dk, dj, &a, &b, &mut c_auto_sub);
            accum_block_sub_scalar(di, dk, dj, &a, &b, &mut c_scal_sub);
            for (x, y) in c_auto_sub.iter().zip(c_scal_sub.iter()) {
                assert!(
                    (x - y).abs() < 1e-13,
                    "sub mismatch ({di},{dk},{dj}): {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn test_process_row_gustavson_auto_matches_scalar() {
        let offsets = [0u32, 4, 5, 9, 10];
        let n = 10usize;
        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            dense[i * n + i] = if i % 2 == 0 { 0.85 } else { 0.15 };
            if i + 1 < n {
                dense[i * n + i + 1] = 0.05;
                dense[(i + 1) * n + i] = 0.05;
            }
        }
        let mat = BcsrBlockMatrix::from_fock_shifted_x0(&dense, &offsets, -1.0, 2.0, 0.0);
        let mut spa_auto = WorkerSpa::new(4, 4);
        let mut spa_scal = WorkerSpa::new(4, 4);
        let mut cols_a = Vec::new();
        let mut vals_a = Vec::new();
        let mut cols_s = Vec::new();
        let mut vals_s = Vec::new();

        for row in 0..4 {
            for &br in &[true, false] {
                let (ta, da) = process_row_gustavson_auto(
                    row,
                    &mat,
                    br,
                    1e-12,
                    true,
                    &mut spa_auto,
                    &mut cols_a,
                    &mut vals_a,
                );
                let (ts, ds) = process_row_gustavson_auto(
                    row,
                    &mat,
                    br,
                    1e-12,
                    false,
                    &mut spa_scal,
                    &mut cols_s,
                    &mut vals_s,
                );
                assert_eq!(cols_a, cols_s);
                assert!((ta - ts).abs() < 1e-14);
                assert!((da - ds).abs() < 1e-14);
                for (va, vs) in vals_a.iter().zip(vals_s.iter()) {
                    assert!((va - vs).abs() < 1e-14);
                }
            }
        }
    }
}
