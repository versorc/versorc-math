// ============================================================================
// VERSORC-MATH: PYO3 BINDINGS FOR STAT_MANIFOLD, MANIFOLD_GRID & LATENT_GEOMETRY
// License: Apache-2.0
// ============================================================================

use super::{
    build_array_interface, collect_stepped_range, fill_readonly_py_buffer, normalize_index,
    release_py_buffer, BufferElement, PyPoincarePoint64,
};
use crate::kernels::{VRC_META_PRECISION_DROP, VRC_META_SATURATED};
use crate::latent_geometry::{
    affine_ridge_align, analyze_layer_attractors_with_options, analyze_layer_trajectory,
    analyze_layer_trajectory_with_config, basin_cohesion, basin_cohesion_from_activations,
    bures_wasserstein_distance_sq, distance_matrix_correlation, effective_rank_from_activations,
    effective_rank_from_activations_rsvd, effective_rank_from_eigenvalues, fast_spectral_ranks,
    gromov_delta_hyperbolicity, intrinsic_dim_twonn_with_options, jacobi_symmetric_eigenpairs,
    jacobi_symmetric_eigenvalues, knn_persistence, knn_recall_at_k, layer_attractor_split,
    layer_drift_and_recurrence, linear_cka, linear_cka_unbiased,
    local_contraction_rate_with_options, orthogonal_procrustes,
    orthogonal_procrustes_from_cross_cov, pairwise_euclidean_distances,
    pairwise_isometry_error_exact, pairwise_isometry_error_with_base_exp,
    randomized_svd_eigenvalues, rate_distortion_profile, AffineRidgeResult, IsometryErrorReport,
    LatentGeometryError, ProcrustesResult, TrajectoryConfig, DEFAULT_MAX_MAHALOBIS_RATIO,
    EXACT_JACOBI_THRESHOLD,
};
use crate::manifold_grid::{
    betti0_curve_1d, pullback_metric_2d, ManifoldGrid2D, ManifoldGridError,
};
use crate::spectral_field::{
    select_interp_mode, DctSpectralField2D, SpectralFieldError, SpectralInterpMode,
    WalshSpectralField64, DEFAULT_HYPERBOLICITY_GATE_THRESHOLD, SPECTRAL_FIELD_HEADER_BYTES,
};
use crate::stat_manifold::{
    exact_moments_auto_scaled, exact_moments_with_base_exps, product_manifold_distance,
    CauchyManifoldPoint64, DiagGaussianManifold64, ExponentialManifold1D, FisherTrajectory64,
    GaussianManifoldPoint64, StatManifoldError, DEFAULT_QUIRE_BASE_EXP, DEFAULT_TURNING_ANGLE_EPS,
    FISHER_RAO_SCALE_1D, FISHER_RAO_SCALE_CAUCHY,
};
use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::create_exception;
use pyo3::exceptions::{PyArithmeticError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyModule, PySlice, PyTuple};
use std::os::raw::c_int;

create_exception!(_versorc_math, QuirePrecisionError, PyArithmeticError);

// ============================================================================
// READ-ONLY ZERO-COPY FLOAT64 OUTPUT BUFFER (PEP 3118 + __array_interface__)
// ============================================================================

/// Read-only 1D or 2D `float64` buffer exposing PEP 3118 (`memoryview`) and `__array_interface__`.
#[pyclass(from_py_object, name = "VersorBufferF64")]
#[derive(Clone)]
pub struct VersorBufferF64 {
    data: Vec<f64>,
    shape: Vec<usize>,
}

impl VersorBufferF64 {
    pub fn from_vec_1d(data: Vec<f64>) -> Self {
        let len = data.len();
        Self {
            data,
            shape: vec![len],
        }
    }

    pub fn from_vec_2d(data: Vec<f64>, rows: usize, cols: usize) -> PyResult<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(PyValueError::new_err("2D float64 buffer shape mismatch"));
        }
        Ok(Self {
            data,
            shape: vec![rows, cols],
        })
    }
}

#[pymethods]
impl VersorBufferF64 {
    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        Ok(PyTuple::new(py, &self.shape)?.unbind())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[getter]
    fn size(&self) -> usize {
        self.data.len()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        f64::DTYPE_NAME
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f64>()
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.data, &self.shape)
    }

    fn tolist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.shape.len() == 2 {
            let (rows, cols) = (self.shape[0], self.shape[1]);
            let py_rows: Vec<Bound<'_, PyList>> = (0..rows)
                .map(|r| PyList::new(py, &self.data[r * cols..(r + 1) * cols]))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, py_rows)?.into_any().unbind())
        } else {
            Ok(PyList::new(py, &self.data)?.into_any().unbind())
        }
    }

    fn to_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.tolist(py)
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut bytes = Vec::with_capacity(self.data.len() * 8);
        for &v in &self.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        PyBytes::new(py, &bytes)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.tobytes(py)
    }

    fn __len__(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list_obj = self.tolist(py)?;
        Ok(list_obj.bind(py).call_method0("__iter__")?.unbind())
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let outer = self.shape.first().copied().unwrap_or(0);
        if self.shape.len() == 2 {
            let cols = self.shape[1];
            if let Ok((r_raw, c_raw)) = key.extract::<(isize, isize)>() {
                let r = normalize_index(r_raw, outer)?;
                let c = normalize_index(c_raw, cols)?;
                return Ok(self.data[r * cols + c]
                    .into_pyobject(py)?
                    .into_any()
                    .unbind());
            }
            if let Ok(r_raw) = key.extract::<isize>() {
                let r = normalize_index(r_raw, outer)?;
                let row = self.data[r * cols..(r + 1) * cols].to_vec();
                return Ok(Py::new(py, Self::from_vec_1d(row))?.into_any());
            }
            if let Ok(slice) = key.cast::<PySlice>() {
                let (start, step, count) = collect_stepped_range(slice, outer)?;
                let mut sliced = Vec::with_capacity(count * cols);
                for k in 0..count {
                    let r = (start + (k as isize) * step) as usize;
                    sliced.extend_from_slice(&self.data[r * cols..(r + 1) * cols]);
                }
                return Ok(Py::new(py, Self::from_vec_2d(sliced, count, cols)?)?.into_any());
            }
            return Err(PyTypeError::new_err(
                "Indices must be int, slice, or (row, col) tuple",
            ));
        }

        if let Ok(idx_raw) = key.extract::<isize>() {
            let idx = normalize_index(idx_raw, outer)?;
            return Ok(self.data[idx].into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(slice) = key.cast::<PySlice>() {
            let (start, step, count) = collect_stepped_range(slice, outer)?;
            let mut sliced = Vec::with_capacity(count);
            for k in 0..count {
                let idx = (start + (k as isize) * step) as usize;
                sliced.push(self.data[idx]);
            }
            return Ok(Py::new(py, Self::from_vec_1d(sliced))?.into_any());
        }
        Err(PyTypeError::new_err("Indices must be integers or slices"))
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let data_ptr = borrow.data.as_ptr();
        let data_len = borrow.data.len();
        let shape = borrow.shape.clone();
        drop(borrow);
        let slice = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
        unsafe { fill_readonly_py_buffer(slf.into_any().unbind(), slice, &shape, view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_py_buffer(view) };
    }

    fn __repr__(&self) -> String {
        format!("VersorBufferF64(shape={:?}, dtype='float64')", self.shape)
    }
}

// ============================================================================
// STRICT ZERO-COPY PEP 3118 INPUT BORROW HELPERS (NO SILENT COPIES)
// ============================================================================

#[inline]
fn check_c_contiguous_err<T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    expected_ndim: usize,
    dtype_label: &str,
) -> PyResult<()> {
    if buf.dimensions() != expected_ndim {
        return Err(PyValueError::new_err(format!(
            "Expected a {expected_ndim}D {dtype_label} buffer, got {}D",
            buf.dimensions()
        )));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "Input {dtype_label} buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)"
        )));
    }
    Ok(())
}

#[inline]
fn cells_as_slice<T: Copy + pyo3::buffer::Element>(cells: &[ReadOnlyCell<T>]) -> &[T] {
    const _: () = assert!(std::mem::size_of::<ReadOnlyCell<f64>>() == std::mem::size_of::<f64>());
    const _: () = assert!(std::mem::align_of::<ReadOnlyCell<f64>>() == std::mem::align_of::<f64>());
    const _: () = assert!(std::mem::size_of::<ReadOnlyCell<f32>>() == std::mem::size_of::<f32>());
    const _: () = assert!(std::mem::align_of::<ReadOnlyCell<f32>>() == std::mem::align_of::<f32>());
    unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<T>(), cells.len()) }
}

fn with_f64_slice_1d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64]) -> PyResult<R>,
) -> PyResult<R> {
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f64>::get(obj).map_err(|_| {
            PyValueError::new_err("Expected a float64 PEP 3118 buffer (dtype='float64')")
        })?;
        check_c_contiguous_err(&buf, 1, "float64")?;
        let cells = buf.as_slice(py).ok_or_else(|| {
            PyValueError::new_err(
                "Input float64 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
            )
        })?;
        return f(cells_as_slice(cells));
    }
    let owned: Vec<f64> = obj.extract()?;
    f(&owned)
}

fn with_f64_slice_2d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64], usize, usize) -> PyResult<R>,
) -> PyResult<R> {
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f64>::get(obj).map_err(|_| {
            PyValueError::new_err("Expected a float64 PEP 3118 buffer (dtype='float64')")
        })?;
        check_c_contiguous_err(&buf, 2, "float64")?;
        let shape = buf.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let cells = buf.as_slice(py).ok_or_else(|| {
            PyValueError::new_err(
                "Input float64 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
            )
        })?;
        return f(cells_as_slice(cells), rows, cols);
    }
    let rows_vec: Vec<Vec<f64>> = obj.extract()?;
    let rows = rows_vec.len();
    let cols = rows_vec.first().map(|r| r.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
    for (idx, row) in rows_vec.iter().enumerate() {
        if row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "Ragged 2D sequence at row {idx}: expected {cols} columns, got {}",
                row.len()
            )));
        }
        flat.extend_from_slice(row);
    }
    f(&flat, rows, cols)
}

fn with_f64_slice_3d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64], usize, usize, usize) -> PyResult<R>,
) -> PyResult<R> {
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f64>::get(obj).map_err(|_| {
            PyValueError::new_err("Expected a float64 PEP 3118 buffer (dtype='float64')")
        })?;
        check_c_contiguous_err(&buf, 3, "float64")?;
        let shape = buf.shape();
        let (rows, cols, dim) = (shape[0], shape[1], shape[2]);
        let cells = buf.as_slice(py).ok_or_else(|| {
            PyValueError::new_err(
                "Input float64 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
            )
        })?;
        return f(cells_as_slice(cells), rows, cols, dim);
    }
    let grid: Vec<Vec<Vec<f64>>> = obj.extract()?;
    let rows = grid.len();
    let cols = grid.first().map(|r| r.len()).unwrap_or(0);
    let dim = grid
        .first()
        .and_then(|r| r.first())
        .map(|d| d.len())
        .unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.saturating_mul(cols).saturating_mul(dim));
    for (r_idx, row) in grid.iter().enumerate() {
        if row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "Ragged 3D sequence at row {r_idx}: expected {cols} cols, got {}",
                row.len()
            )));
        }
        for (c_idx, cell) in row.iter().enumerate() {
            if cell.len() != dim {
                return Err(PyValueError::new_err(format!(
                    "Ragged 3D sequence at ({r_idx}, {c_idx}): expected {dim} features, got {}",
                    cell.len()
                )));
            }
            flat.extend_from_slice(cell);
        }
    }
    f(&flat, rows, cols, dim)
}

fn with_f32_slice_2d_strict<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f32], usize, usize) -> PyResult<R>,
) -> PyResult<R> {
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f32>::get(obj).map_err(|_| {
            PyValueError::new_err("Expected a float32 PEP 3118 buffer (dtype='float32')")
        })?;
        check_c_contiguous_err(&buf, 2, "float32")?;
        let shape = buf.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let cells = buf.as_slice(py).ok_or_else(|| {
            PyValueError::new_err(
                "Input float32 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
            )
        })?;
        return f(cells_as_slice(cells), rows, cols);
    }
    let rows_vec: Vec<Vec<f32>> = obj.extract()?;
    let rows = rows_vec.len();
    let cols = rows_vec.first().map(|r| r.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
    for (idx, row) in rows_vec.iter().enumerate() {
        if row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "Ragged 2D sequence at row {idx}: expected {cols} columns, got {}",
                row.len()
            )));
        }
        flat.extend_from_slice(row);
    }
    f(&flat, rows, cols)
}

/// Holds borrowed C-contiguous PEP 3118 buffers (or owned fallback vectors for plain Python lists)
/// alive across multi-matrix calls so zero-copy slices remain valid with zero extra allocations.
enum MatrixBacking<T: Copy> {
    Borrowed {
        _buf: PyBuffer<T>,
        ptr: *const T,
        len: usize,
        rows: usize,
        cols: usize,
    },
    Owned {
        data: Vec<T>,
        rows: usize,
        cols: usize,
    },
}

impl<T: Copy> MatrixBacking<T> {
    fn view(&self) -> (&[T], usize, usize) {
        match self {
            Self::Borrowed {
                ptr,
                len,
                rows,
                cols,
                ..
            } => (
                unsafe { std::slice::from_raw_parts(*ptr, *len) },
                *rows,
                *cols,
            ),
            Self::Owned { data, rows, cols } => (data.as_slice(), *rows, *cols),
        }
    }
}

fn collect_2d_f32_sequence(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
) -> PyResult<Vec<MatrixBacking<f32>>> {
    let seq = items.try_iter()?;
    let mut out = Vec::new();
    for item_res in seq {
        let obj = item_res?;
        if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
            let buf = PyBuffer::<f32>::get(&obj).map_err(|_| {
                PyValueError::new_err("Expected a float32 PEP 3118 buffer (dtype='float32')")
            })?;
            check_c_contiguous_err(&buf, 2, "float32")?;
            let shape = buf.shape();
            let (rows, cols) = (shape[0], shape[1]);
            let cells = buf.as_slice(py).ok_or_else(|| {
                PyValueError::new_err(
                    "Input float32 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
                )
            })?;
            let ptr = cells.as_ptr().cast::<f32>();
            let len = cells.len();
            out.push(MatrixBacking::Borrowed {
                _buf: buf,
                ptr,
                len,
                rows,
                cols,
            });
        } else {
            let rows_vec: Vec<Vec<f32>> = obj.extract()?;
            let rows = rows_vec.len();
            let cols = rows_vec.first().map(|r| r.len()).unwrap_or(0);
            let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
            for (idx, row) in rows_vec.iter().enumerate() {
                if row.len() != cols {
                    return Err(PyValueError::new_err(format!(
                        "Ragged 2D sequence at row {idx}: expected {cols} columns, got {}",
                        row.len()
                    )));
                }
                flat.extend_from_slice(row);
            }
            out.push(MatrixBacking::Owned {
                data: flat,
                rows,
                cols,
            });
        }
    }
    Ok(out)
}

fn collect_2d_f64_sequence(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
) -> PyResult<Vec<MatrixBacking<f64>>> {
    let seq = items.try_iter()?;
    let mut out = Vec::new();
    for item_res in seq {
        let obj = item_res?;
        if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
            let buf = PyBuffer::<f64>::get(&obj).map_err(|_| {
                PyValueError::new_err("Expected a float64 PEP 3118 buffer (dtype='float64')")
            })?;
            check_c_contiguous_err(&buf, 2, "float64")?;
            let shape = buf.shape();
            let (rows, cols) = (shape[0], shape[1]);
            let cells = buf.as_slice(py).ok_or_else(|| {
                PyValueError::new_err(
                    "Input float64 buffer must be C-contiguous for zero-copy access; use np.ascontiguousarray(x)",
                )
            })?;
            let ptr = cells.as_ptr().cast::<f64>();
            let len = cells.len();
            out.push(MatrixBacking::Borrowed {
                _buf: buf,
                ptr,
                len,
                rows,
                cols,
            });
        } else {
            let rows_vec: Vec<Vec<f64>> = obj.extract()?;
            let rows = rows_vec.len();
            let cols = rows_vec.first().map(|r| r.len()).unwrap_or(0);
            let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
            for (idx, row) in rows_vec.iter().enumerate() {
                if row.len() != cols {
                    return Err(PyValueError::new_err(format!(
                        "Ragged 2D sequence at row {idx}: expected {cols} columns, got {}",
                        row.len()
                    )));
                }
                flat.extend_from_slice(row);
            }
            out.push(MatrixBacking::Owned {
                data: flat,
                rows,
                cols,
            });
        }
    }
    Ok(out)
}

// ============================================================================
// ERROR CONVERSION & EXPLICIT VrcQuire64 POLICY
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuirePolicy {
    Raise,
    Report,
}

fn parse_quire_policy(policy: &str) -> PyResult<QuirePolicy> {
    match policy {
        "raise" => Ok(QuirePolicy::Raise),
        "report" => Ok(QuirePolicy::Report),
        other => Err(PyValueError::new_err(format!(
            "Invalid on_quire_issue policy {other:?}; expected 'raise' or 'report'"
        ))),
    }
}

fn map_stat_err(err: StatManifoldError) -> PyErr {
    match err {
        StatManifoldError::QuirePrecisionDrop | StatManifoldError::QuireSaturated => {
            QuirePrecisionError::new_err(err.to_string())
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

fn map_grid_err(err: ManifoldGridError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_latent_err(err: LatentGeometryError) -> PyErr {
    match err {
        LatentGeometryError::Manifold(e) => map_stat_err(e),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn handle_quire_result(
    py: Python<'_>,
    policy: QuirePolicy,
    res: Result<Py<PyAny>, StatManifoldError>,
) -> PyResult<Py<PyAny>> {
    match policy {
        QuirePolicy::Raise => res.map_err(map_stat_err),
        QuirePolicy::Report => {
            let dict = PyDict::new(py);
            match res {
                Ok(val) => {
                    dict.set_item("value", val)?;
                    dict.set_item("ok", true)?;
                    dict.set_item("warnings", PyList::empty(py))?;
                    dict.set_item("meta_flags", 0u8)?;
                    Ok(dict.into_any().unbind())
                }
                Err(StatManifoldError::QuirePrecisionDrop) => {
                    dict.set_item("value", py.None())?;
                    dict.set_item("ok", false)?;
                    dict.set_item("warnings", vec!["QuirePrecisionDrop"])?;
                    dict.set_item("meta_flags", VRC_META_PRECISION_DROP)?;
                    Ok(dict.into_any().unbind())
                }
                Err(StatManifoldError::QuireSaturated) => {
                    dict.set_item("value", py.None())?;
                    dict.set_item("ok", false)?;
                    dict.set_item("warnings", vec!["QuireSaturated"])?;
                    dict.set_item("meta_flags", VRC_META_SATURATED)?;
                    Ok(dict.into_any().unbind())
                }
                Err(other) => Err(PyValueError::new_err(other.to_string())),
            }
        }
    }
}

// ============================================================================
// SUBMODULE 1: versorc_math.stat_manifold
// ============================================================================

#[pyfunction(name = "exact_moments_with_base_exps")]
#[pyo3(signature = (samples, ddof = 0, sum_base_exp = DEFAULT_QUIRE_BASE_EXP, var_base_exp = DEFAULT_QUIRE_BASE_EXP, on_quire_issue = "raise"))]
fn py_exact_moments_with_base_exps(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    ddof: usize,
    sum_base_exp: i16,
    var_base_exp: i16,
    on_quire_issue: &str,
) -> PyResult<Py<PyAny>> {
    let policy = parse_quire_policy(on_quire_issue)?;
    let res = with_f64_slice_1d(py, samples, |s| {
        Ok(exact_moments_with_base_exps(
            s,
            ddof,
            sum_base_exp,
            var_base_exp,
        ))
    })?;
    let mapped = res.and_then(|(mu, sigma)| {
        Ok((mu, sigma)
            .into_pyobject(py)
            .map_err(|_| StatManifoldError::InvalidMoments)?
            .into_any()
            .unbind())
    });
    handle_quire_result(py, policy, mapped)
}

#[pyfunction(name = "exact_moments_with_base_exp")]
#[pyo3(signature = (samples, ddof = 0, base_exp = DEFAULT_QUIRE_BASE_EXP, on_quire_issue = "raise"))]
fn py_exact_moments_with_base_exp(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    ddof: usize,
    base_exp: i16,
    on_quire_issue: &str,
) -> PyResult<Py<PyAny>> {
    py_exact_moments_with_base_exps(py, samples, ddof, base_exp, base_exp, on_quire_issue)
}

#[pyfunction(name = "exact_moments_auto_scaled")]
#[pyo3(signature = (samples, ddof = 0, on_quire_issue = "raise"))]
fn py_exact_moments_auto_scaled(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    ddof: usize,
    on_quire_issue: &str,
) -> PyResult<Py<PyAny>> {
    let policy = parse_quire_policy(on_quire_issue)?;
    let res = with_f64_slice_1d(py, samples, |s| Ok(exact_moments_auto_scaled(s, ddof)))?;
    let mapped = res.and_then(|(mu, sigma)| {
        Ok((mu, sigma)
            .into_pyobject(py)
            .map_err(|_| StatManifoldError::InvalidMoments)?
            .into_any()
            .unbind())
    });
    handle_quire_result(py, policy, mapped)
}

#[pyfunction(name = "product_manifold_distance")]
fn py_product_manifold_distance(
    py: Python<'_>,
    distances: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    with_f64_slice_1d(py, distances, |d| {
        with_f64_slice_1d(py, weights, |w| {
            product_manifold_distance(d, w).map_err(map_stat_err)
        })
    })
}

#[pyclass(from_py_object, name = "GaussianManifoldPoint64")]
#[derive(Clone)]
pub struct PyGaussianManifoldPoint64 {
    pub inner: GaussianManifoldPoint64,
}

#[pymethods]
impl PyGaussianManifoldPoint64 {
    #[staticmethod]
    fn standard_normal() -> Self {
        Self {
            inner: GaussianManifoldPoint64::standard_normal(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (mu, sigma, strict_boundary = false))]
    fn from_moments(mu: f64, sigma: f64, strict_boundary: bool) -> PyResult<Self> {
        let inner = if strict_boundary {
            GaussianManifoldPoint64::from_moments_checked(mu, sigma)
        } else {
            GaussianManifoldPoint64::from_moments(mu, sigma)
        }
        .map_err(map_stat_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_moments_checked(mu: f64, sigma: f64) -> PyResult<Self> {
        Ok(Self {
            inner: GaussianManifoldPoint64::from_moments_checked(mu, sigma)
                .map_err(map_stat_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (samples, ddof = 0, on_quire_issue = "raise"))]
    fn from_samples_exact(
        py: Python<'_>,
        samples: &Bound<'_, PyAny>,
        ddof: usize,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        Self::from_samples_with_base_exp(py, samples, ddof, DEFAULT_QUIRE_BASE_EXP, on_quire_issue)
    }

    #[staticmethod]
    #[pyo3(signature = (samples, ddof = 0, base_exp = DEFAULT_QUIRE_BASE_EXP, on_quire_issue = "raise"))]
    fn from_samples_with_base_exp(
        py: Python<'_>,
        samples: &Bound<'_, PyAny>,
        ddof: usize,
        base_exp: i16,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = with_f64_slice_1d(py, samples, |s| {
            Ok(GaussianManifoldPoint64::from_samples_with_base_exp(
                s, ddof, base_exp,
            ))
        })?;
        let mapped = match res {
            Ok(inner) => Ok(Py::new(py, Self { inner })?.into_any()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[getter]
    fn coords(&self) -> Vec<f64> {
        self.inner.point.coords.clone()
    }

    #[getter]
    fn point(&self) -> PyPoincarePoint64 {
        PyPoincarePoint64 {
            inner: self.inner.point.clone(),
        }
    }

    fn to_moments(&self) -> (f64, f64) {
        self.inner.to_moments()
    }

    fn fisher_rao_distance(&self, other: &Self) -> f64 {
        self.inner.fisher_rao_distance(&other.inner)
    }

    #[staticmethod]
    fn fisher_rao_distance_moments(mu1: f64, sigma1: f64, mu2: f64, sigma2: f64) -> PyResult<f64> {
        GaussianManifoldPoint64::fisher_rao_distance_moments(mu1, sigma1, mu2, sigma2)
            .map_err(map_stat_err)
    }

    fn recenter(&self, anchor: &Self) -> Self {
        Self {
            inner: self.inner.recenter(&anchor.inner),
        }
    }

    fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        self.inner
            .geodesic_infill(&other.inner, num_steps)
            .into_iter()
            .map(|inner| Self { inner })
            .collect()
    }

    fn extrapolate_from(&self, next: &Self, alpha: f64) -> Self {
        Self {
            inner: self.inner.extrapolate_from(&next.inner, alpha),
        }
    }

    fn __repr__(&self) -> String {
        let (mu, sigma) = self.inner.to_moments();
        format!("GaussianManifoldPoint64(mu={mu:.6}, sigma={sigma:.6})")
    }
}

#[pyclass(from_py_object, name = "FisherTrajectory64")]
#[derive(Clone)]
pub struct PyFisherTrajectory64 {
    pub inner: FisherTrajectory64,
}

#[pymethods]
impl PyFisherTrajectory64 {
    #[new]
    fn new(points: Vec<PyGaussianManifoldPoint64>) -> Self {
        Self {
            inner: FisherTrajectory64::new(points.into_iter().map(|p| p.inner).collect()),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (series, window, step = 1, ddof = 0, on_quire_issue = "raise"))]
    fn from_sliding_windows(
        py: Python<'_>,
        series: &Bound<'_, PyAny>,
        window: usize,
        step: usize,
        ddof: usize,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = with_f64_slice_1d(py, series, |s| {
            Ok(FisherTrajectory64::from_sliding_windows(
                s, window, step, ddof,
            ))
        })?;
        let mapped = match res {
            Ok(inner) => Ok(Py::new(py, Self { inner })?.into_any()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[staticmethod]
    #[pyo3(signature = (series, window, ddof = 0, on_quire_issue = "raise"))]
    fn changepoint_disjoint(
        py: Python<'_>,
        series: &Bound<'_, PyAny>,
        window: usize,
        ddof: usize,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = with_f64_slice_1d(py, series, |s| {
            Ok(FisherTrajectory64::changepoint_disjoint(s, window, ddof))
        })?;
        let mapped = match res {
            Ok(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[getter]
    fn points(&self) -> Vec<PyGaussianManifoldPoint64> {
        self.inner
            .points
            .iter()
            .cloned()
            .map(|inner| PyGaussianManifoldPoint64 { inner })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn fisher_velocities(&self) -> VersorBufferF64 {
        VersorBufferF64::from_vec_1d(self.inner.fisher_velocities())
    }

    fn momentum_field(&self) -> PyResult<VersorBufferF64> {
        let mf = self.inner.momentum_field();
        let rows = mf.len();
        let mut flat = Vec::with_capacity(rows * 2);
        for v in mf {
            flat.push(v[0]);
            flat.push(v[1]);
        }
        VersorBufferF64::from_vec_2d(flat, rows, 2)
    }

    fn turning_angles(&self) -> Vec<Option<f64>> {
        self.inner.turning_angles()
    }

    fn turning_angles_with_eps(&self, eps: f64) -> Vec<Option<f64>> {
        self.inner.turning_angles_with_eps(eps)
    }

    fn einstein_barycenter(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<PyGaussianManifoldPoint64> {
        let inner = with_f64_slice_1d(py, weights, |w| {
            self.inner.einstein_barycenter(w).map_err(map_stat_err)
        })?;
        Ok(PyGaussianManifoldPoint64 { inner })
    }

    #[pyo3(signature = (weights, tol = 1e-12, max_iter = 32))]
    fn karcher_mean(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<PyGaussianManifoldPoint64> {
        let inner = with_f64_slice_1d(py, weights, |w| {
            self.inner
                .karcher_mean(w, tol, max_iter)
                .map_err(map_stat_err)
        })?;
        Ok(PyGaussianManifoldPoint64 { inner })
    }

    #[pyo3(signature = (weights, tol = 1e-12, max_iter = 32))]
    fn karcher_mean_with_report(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Py<PyDict>> {
        let (pt, rep) = with_f64_slice_1d(py, weights, |w| {
            self.inner
                .karcher_mean_with_report(w, tol, max_iter)
                .map_err(map_stat_err)
        })?;
        let out = PyDict::new(py);
        out.set_item("point", PyGaussianManifoldPoint64 { inner: pt })?;
        out.set_item("converged", rep.converged)?;
        out.set_item("iterations", rep.iterations)?;
        out.set_item("residual_norm", rep.residual_norm)?;
        Ok(out.unbind())
    }

    fn recenter_to_origin(&self, anchor: &PyGaussianManifoldPoint64) -> Self {
        Self {
            inner: self.inner.recenter_to_origin(&anchor.inner),
        }
    }

    fn infill_geodesic(
        &self,
        idx_a: usize,
        idx_b: usize,
        num_steps: usize,
    ) -> PyResult<Vec<PyGaussianManifoldPoint64>> {
        let len = self.inner.len();
        if idx_a >= len || idx_b >= len {
            return Err(PyValueError::new_err(format!(
                "Trajectory index out of bounds ({idx_a}, {idx_b}) for len {len}"
            )));
        }
        Ok(self
            .inner
            .infill_geodesic(idx_a, idx_b, num_steps)
            .into_iter()
            .map(|inner| PyGaussianManifoldPoint64 { inner })
            .collect())
    }

    fn __repr__(&self) -> String {
        format!("FisherTrajectory64(len={})", self.inner.len())
    }
}

#[pyclass(from_py_object, name = "CauchyManifoldPoint64")]
#[derive(Clone)]
pub struct PyCauchyManifoldPoint64 {
    pub inner: CauchyManifoldPoint64,
}

#[pymethods]
impl PyCauchyManifoldPoint64 {
    #[staticmethod]
    fn standard_cauchy() -> Self {
        Self {
            inner: CauchyManifoldPoint64::standard_cauchy(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (location, scale, strict_boundary = false))]
    fn from_params(location: f64, scale: f64, strict_boundary: bool) -> PyResult<Self> {
        let inner = if strict_boundary {
            CauchyManifoldPoint64::from_params_checked(location, scale)
        } else {
            CauchyManifoldPoint64::from_params(location, scale)
        }
        .map_err(map_stat_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_params_checked(location: f64, scale: f64) -> PyResult<Self> {
        Ok(Self {
            inner: CauchyManifoldPoint64::from_params_checked(location, scale)
                .map_err(map_stat_err)?,
        })
    }

    #[getter]
    fn coords(&self) -> Vec<f64> {
        self.inner.point.coords.clone()
    }

    #[getter]
    fn point(&self) -> PyPoincarePoint64 {
        PyPoincarePoint64 {
            inner: self.inner.point.clone(),
        }
    }

    fn to_params(&self) -> (f64, f64) {
        self.inner.to_params()
    }

    fn fisher_rao_distance(&self, other: &Self) -> f64 {
        self.inner.fisher_rao_distance(&other.inner)
    }

    #[staticmethod]
    fn fisher_rao_distance_params(loc1: f64, scale1: f64, loc2: f64, scale2: f64) -> PyResult<f64> {
        CauchyManifoldPoint64::fisher_rao_distance_params(loc1, scale1, loc2, scale2)
            .map_err(map_stat_err)
    }

    fn recenter(&self, anchor: &Self) -> Self {
        Self {
            inner: self.inner.recenter(&anchor.inner),
        }
    }

    fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        self.inner
            .geodesic_infill(&other.inner, num_steps)
            .into_iter()
            .map(|inner| Self { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        let (loc, scale) = self.inner.to_params();
        format!("CauchyManifoldPoint64(location={loc:.6}, scale={scale:.6})")
    }
}

#[pyclass(from_py_object, name = "ExponentialManifold1D")]
#[derive(Clone, Copy)]
pub struct PyExponentialManifold1D {
    pub inner: ExponentialManifold1D,
}

#[pymethods]
impl PyExponentialManifold1D {
    #[staticmethod]
    fn from_rate(rate: f64) -> PyResult<Self> {
        Ok(Self {
            inner: ExponentialManifold1D::from_rate(rate).map_err(map_stat_err)?,
        })
    }

    #[staticmethod]
    fn from_log_rate(log_rate: f64) -> PyResult<Self> {
        Ok(Self {
            inner: ExponentialManifold1D::from_log_rate(log_rate).map_err(map_stat_err)?,
        })
    }

    #[getter]
    fn log_rate(&self) -> f64 {
        self.inner.log_rate
    }

    fn rate(&self) -> f64 {
        self.inner.rate()
    }

    fn fisher_rao_distance(&self, other: &Self) -> f64 {
        self.inner.fisher_rao_distance(&other.inner)
    }

    fn geodesic_infill(&self, other: &Self, num_steps: usize) -> Vec<Self> {
        self.inner
            .geodesic_infill(&other.inner, num_steps)
            .into_iter()
            .map(|inner| Self { inner })
            .collect()
    }

    #[staticmethod]
    fn frechet_mean(
        py: Python<'_>,
        points: Vec<PyExponentialManifold1D>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner_pts: Vec<ExponentialManifold1D> = points.into_iter().map(|p| p.inner).collect();
        let inner = with_f64_slice_1d(py, weights, |w| {
            ExponentialManifold1D::frechet_mean(&inner_pts, w).map_err(map_stat_err)
        })?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("ExponentialManifold1D(log_rate={:.6})", self.inner.log_rate)
    }
}

#[pyclass(from_py_object, name = "DiagGaussianManifold64")]
#[derive(Clone)]
pub struct PyDiagGaussianManifold64 {
    pub inner: DiagGaussianManifold64,
}

#[pymethods]
impl PyDiagGaussianManifold64 {
    #[staticmethod]
    fn from_moments(
        py: Python<'_>,
        means: &Bound<'_, PyAny>,
        stds: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = with_f64_slice_1d(py, means, |m| {
            with_f64_slice_1d(py, stds, |s| {
                DiagGaussianManifold64::from_moments(m.to_vec(), s.to_vec()).map_err(map_stat_err)
            })
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (activations, ddof = 0, base_exp = DEFAULT_QUIRE_BASE_EXP, on_quire_issue = "raise"))]
    fn from_activations_exact(
        py: Python<'_>,
        activations: &Bound<'_, PyAny>,
        ddof: usize,
        base_exp: i16,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = with_f64_slice_2d(py, activations, |data, n_samples, dim| {
            Ok(DiagGaussianManifold64::from_activations_with_base_exp(
                data, n_samples, dim, ddof, base_exp,
            ))
        })?;
        let mapped = match res {
            Ok(inner) => Ok(Py::new(py, Self { inner })?.into_any()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[staticmethod]
    #[pyo3(signature = (activations, ddof = 0, on_quire_issue = "raise"))]
    fn from_activations_auto_scaled(
        py: Python<'_>,
        activations: &Bound<'_, PyAny>,
        ddof: usize,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = with_f64_slice_2d(py, activations, |data, n_samples, dim| {
            Ok(DiagGaussianManifold64::from_activations_auto_scaled(
                data, n_samples, dim, ddof,
            ))
        })?;
        let mapped = match res {
            Ok(inner) => Ok(Py::new(py, Self { inner })?.into_any()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[getter]
    fn means(&self) -> VersorBufferF64 {
        VersorBufferF64::from_vec_1d(self.inner.means.clone())
    }

    #[getter]
    fn stds(&self) -> VersorBufferF64 {
        VersorBufferF64::from_vec_1d(self.inner.stds.clone())
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[pyo3(signature = (other, on_quire_issue = "raise"))]
    fn fisher_rao_distance(
        &self,
        py: Python<'_>,
        other: &Self,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = self.inner.fisher_rao_distance(&other.inner);
        let mapped = match res {
            Ok(d) => Ok(d.into_pyobject(py)?.into_any().unbind()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    #[pyo3(signature = (other, on_quire_issue = "raise"))]
    fn fisher_rao_distance_rms(
        &self,
        py: Python<'_>,
        other: &Self,
        on_quire_issue: &str,
    ) -> PyResult<Py<PyAny>> {
        let policy = parse_quire_policy(on_quire_issue)?;
        let res = self.inner.fisher_rao_distance_rms(&other.inner);
        let mapped = match res {
            Ok(d) => Ok(d.into_pyobject(py)?.into_any().unbind()),
            Err(e) => Err(e),
        };
        handle_quire_result(py, policy, mapped)
    }

    fn __repr__(&self) -> String {
        format!("DiagGaussianManifold64(dim={})", self.inner.dim())
    }
}

// ============================================================================
// SUBMODULE 2: versorc_math.manifold_grid
// ============================================================================

type PyFlowPathWithStatus = (Vec<(usize, usize)>, &'static str);

#[pyclass(from_py_object, name = "ManifoldGrid2D")]
#[derive(Clone)]
pub struct PyManifoldGrid2D {
    inner: ManifoldGrid2D,
}

#[pymethods]
impl PyManifoldGrid2D {
    #[new]
    #[pyo3(signature = (values, dr = 1.0, dc = 1.0))]
    fn new(py: Python<'_>, values: &Bound<'_, PyAny>, dr: f64, dc: f64) -> PyResult<Self> {
        let inner = with_f64_slice_2d(py, values, |slice, rows, cols| {
            ManifoldGrid2D::new(rows, cols, dr, dc, slice.to_vec()).map_err(map_grid_err)
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }

    #[getter]
    fn dr(&self) -> f64 {
        self.inner.dr
    }

    #[getter]
    fn dc(&self) -> f64 {
        self.inner.dc
    }

    #[getter]
    fn values(&self) -> PyResult<VersorBufferF64> {
        VersorBufferF64::from_vec_2d(self.inner.values.clone(), self.inner.rows, self.inner.cols)
    }

    fn discrete_gradient_and_hessian(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let g = self.inner.discrete_gradient_and_hessian();
        let out = PyDict::new(py);
        out.set_item("rows", g.rows)?;
        out.set_item("cols", g.cols)?;
        out.set_item("d_r", VersorBufferF64::from_vec_2d(g.d_r, g.rows, g.cols)?)?;
        out.set_item("d_c", VersorBufferF64::from_vec_2d(g.d_c, g.rows, g.cols)?)?;
        out.set_item(
            "d_rr",
            VersorBufferF64::from_vec_2d(g.d_rr, g.rows, g.cols)?,
        )?;
        out.set_item(
            "d_rc",
            VersorBufferF64::from_vec_2d(g.d_rc, g.rows, g.cols)?,
        )?;
        out.set_item(
            "d_cc",
            VersorBufferF64::from_vec_2d(g.d_cc, g.rows, g.cols)?,
        )?;
        let interior_2d: Vec<Vec<bool>> = g
            .is_interior_stencil
            .chunks_exact(g.cols)
            .map(|r| r.to_vec())
            .collect();
        out.set_item("is_interior_stencil", interior_2d)?;
        Ok(out.unbind())
    }

    fn gaussian_and_mean_curvature(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let c = self.inner.gaussian_and_mean_curvature();
        let out = PyDict::new(py);
        out.set_item("rows", c.rows)?;
        out.set_item("cols", c.cols)?;
        out.set_item(
            "gaussian_k",
            VersorBufferF64::from_vec_2d(c.gaussian_k, c.rows, c.cols)?,
        )?;
        out.set_item(
            "mean_h",
            VersorBufferF64::from_vec_2d(c.mean_h, c.rows, c.cols)?,
        )?;
        Ok(out.unbind())
    }

    #[pyo3(signature = (seeds, max_steps = 1000))]
    fn gradient_flow_paths(
        &self,
        seeds: Vec<(usize, usize)>,
        max_steps: usize,
    ) -> PyResult<Vec<Vec<(usize, usize)>>> {
        self.inner
            .gradient_flow_paths(&seeds, max_steps)
            .map_err(map_grid_err)
    }

    #[pyo3(signature = (seeds, max_steps = 1000))]
    fn gradient_flow_paths_with_status(
        &self,
        seeds: Vec<(usize, usize)>,
        max_steps: usize,
    ) -> PyResult<Vec<PyFlowPathWithStatus>> {
        Ok(self
            .inner
            .gradient_flow_paths_with_status(&seeds, max_steps)
            .map_err(map_grid_err)?
            .into_iter()
            .map(|(path, term)| (path, term.as_str()))
            .collect())
    }

    fn basin_segmentation(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let seg = self.inner.basin_segmentation();
        let mut labels_2d = Vec::with_capacity(seg.rows);
        for r in 0..seg.rows {
            labels_2d.push(seg.labels[r * seg.cols..(r + 1) * seg.cols].to_vec());
        }
        let out = PyDict::new(py);
        out.set_item("rows", seg.rows)?;
        out.set_item("cols", seg.cols)?;
        out.set_item("labels", labels_2d)?;
        out.set_item("sinks", seg.sinks)?;
        Ok(out.unbind())
    }

    #[pyo3(signature = (connectivity = 4))]
    fn persistence_0d_sublevel(&self, py: Python<'_>, connectivity: u8) -> PyResult<Py<PyList>> {
        let pairs = self
            .inner
            .persistence_0d_sublevel(connectivity)
            .map_err(map_grid_err)?;
        persistence_pairs_to_pylist(py, &pairs)
    }

    #[pyo3(signature = (connectivity = 4))]
    fn persistence_0d_superlevel(&self, py: Python<'_>, connectivity: u8) -> PyResult<Py<PyList>> {
        let pairs = self
            .inner
            .persistence_0d_superlevel(connectivity)
            .map_err(map_grid_err)?;
        persistence_pairs_to_pylist(py, &pairs)
    }

    fn __repr__(&self) -> String {
        format!(
            "ManifoldGrid2D(rows={}, cols={}, dr={}, dc={})",
            self.inner.rows, self.inner.cols, self.inner.dr, self.inner.dc
        )
    }
}

fn persistence_pairs_to_pylist(
    py: Python<'_>,
    pairs: &[crate::manifold_grid::PersistencePair0D],
) -> PyResult<Py<PyList>> {
    let items: Vec<Py<PyDict>> = pairs
        .iter()
        .map(|p| {
            let d = PyDict::new(py);
            d.set_item("birth", p.birth)?;
            d.set_item("death", p.death)?;
            d.set_item("lifespan", p.lifespan)?;
            d.set_item("birth_rc", p.birth_rc)?;
            d.set_item("death_rc", p.death_rc)?;
            d.set_item("essential", p.essential)?;
            Ok(d.unbind())
        })
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.unbind())
}

#[pyfunction(name = "betti0_curve_1d")]
fn py_betti0_curve_1d(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    thresholds: &Bound<'_, PyAny>,
) -> PyResult<Vec<usize>> {
    with_f64_slice_1d(py, coords, |cs| {
        with_f64_slice_1d(py, values, |vs| {
            with_f64_slice_1d(py, thresholds, |ts| {
                betti0_curve_1d(cs, vs, ts).map_err(map_grid_err)
            })
        })
    })
}

#[pyfunction(name = "pullback_metric_2d")]
#[pyo3(signature = (descriptors, dr = 1.0, dc = 1.0, include_conditioning = false, inverse_reg = None))]
fn py_pullback_metric_2d(
    py: Python<'_>,
    descriptors: &Bound<'_, PyAny>,
    dr: f64,
    dc: f64,
    include_conditioning: bool,
    inverse_reg: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let pm = with_f64_slice_3d(py, descriptors, |data, rows, cols, dim| {
        pullback_metric_2d(data, rows, cols, dim, dr, dc).map_err(map_grid_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("rows", pm.rows)?;
    out.set_item("cols", pm.cols)?;
    out.set_item(
        "g_rr",
        VersorBufferF64::from_vec_2d(pm.g_rr.clone(), pm.rows, pm.cols)?,
    )?;
    out.set_item(
        "g_rc",
        VersorBufferF64::from_vec_2d(pm.g_rc.clone(), pm.rows, pm.cols)?,
    )?;
    out.set_item(
        "g_cc",
        VersorBufferF64::from_vec_2d(pm.g_cc.clone(), pm.rows, pm.cols)?,
    )?;
    out.set_item(
        "area_element",
        VersorBufferF64::from_vec_2d(pm.area_element.clone(), pm.rows, pm.cols)?,
    )?;
    if include_conditioning {
        let cond = pm.condition_numbers();
        out.set_item(
            "lambda_min",
            VersorBufferF64::from_vec_2d(cond.lambda_min, cond.rows, cond.cols)?,
        )?;
        out.set_item(
            "lambda_max",
            VersorBufferF64::from_vec_2d(cond.lambda_max, cond.rows, cond.cols)?,
        )?;
        out.set_item(
            "condition_number",
            VersorBufferF64::from_vec_2d(cond.condition_number, cond.rows, cond.cols)?,
        )?;
    }
    if let Some(reg) = inverse_reg {
        let inv = pm.regularized_inverse(reg).map_err(map_grid_err)?;
        out.set_item(
            "inv_g_rr",
            VersorBufferF64::from_vec_2d(inv.g_rr, inv.rows, inv.cols)?,
        )?;
        out.set_item(
            "inv_g_rc",
            VersorBufferF64::from_vec_2d(inv.g_rc, inv.rows, inv.cols)?,
        )?;
        out.set_item(
            "inv_g_cc",
            VersorBufferF64::from_vec_2d(inv.g_cc, inv.rows, inv.cols)?,
        )?;
    }
    Ok(out.unbind())
}

// ============================================================================
// SUBMODULE 3: versorc_math.latent_geometry
// ============================================================================

fn eff_rank_to_dict(
    py: Python<'_>,
    rep: &crate::latent_geometry::EffectiveRankReport,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("spectral_entropy", rep.spectral_entropy)?;
    out.set_item("effective_rank", rep.effective_rank)?;
    out.set_item("ambient_rank", rep.ambient_rank)?;
    out.set_item("utilization_ratio", rep.utilization_ratio)?;
    out.set_item("is_approx", rep.is_approx)?;
    out.set_item("rsvd_tail_energy_ratio", rep.rsvd_tail_energy_ratio)?;
    Ok(out.unbind())
}

#[pyclass(from_py_object, name = "TrajectoryConfig")]
#[derive(Clone, Copy)]
pub struct PyTrajectoryConfig {
    inner: TrajectoryConfig,
}

#[pymethods]
impl PyTrajectoryConfig {
    #[new]
    #[pyo3(signature = (vel_tol = 0.25, patience = 2, angle_tol = 0.35))]
    fn new(vel_tol: f64, patience: usize, angle_tol: f64) -> Self {
        Self {
            inner: TrajectoryConfig {
                vel_tol,
                patience,
                angle_tol,
            },
        }
    }

    #[getter]
    fn vel_tol(&self) -> f64 {
        self.inner.vel_tol
    }

    #[getter]
    fn patience(&self) -> usize {
        self.inner.patience
    }

    #[getter]
    fn angle_tol(&self) -> f64 {
        self.inner.angle_tol
    }

    fn __repr__(&self) -> String {
        format!(
            "TrajectoryConfig(vel_tol={}, patience={}, angle_tol={})",
            self.inner.vel_tol, self.inner.patience, self.inner.angle_tol
        )
    }
}

#[pyfunction(name = "jacobi_symmetric_eigenpairs")]
#[pyo3(signature = (sym_mat, tol = 1e-12, max_sweeps = 64))]
fn py_jacobi_symmetric_eigenpairs(
    py: Python<'_>,
    sym_mat: &Bound<'_, PyAny>,
    tol: f64,
    max_sweeps: usize,
) -> PyResult<(VersorBufferF64, VersorBufferF64)> {
    with_f64_slice_2d(py, sym_mat, |data, r, c| {
        if r != c {
            return Err(PyValueError::new_err(format!(
                "sym_mat must be square, got ({r}, {c})"
            )));
        }
        let (evals, evecs) =
            jacobi_symmetric_eigenpairs(data, r, tol, max_sweeps).map_err(map_latent_err)?;
        Ok((
            VersorBufferF64::from_vec_1d(evals),
            VersorBufferF64::from_vec_2d(evecs, r, r)?,
        ))
    })
}

#[pyfunction(name = "jacobi_symmetric_eigenvalues")]
#[pyo3(signature = (sym_mat, tol = 1e-12, max_sweeps = 64))]
fn py_jacobi_symmetric_eigenvalues(
    py: Python<'_>,
    sym_mat: &Bound<'_, PyAny>,
    tol: f64,
    max_sweeps: usize,
) -> PyResult<VersorBufferF64> {
    with_f64_slice_2d(py, sym_mat, |data, r, c| {
        if r != c {
            return Err(PyValueError::new_err(format!(
                "sym_mat must be square, got ({r}, {c})"
            )));
        }
        let evals =
            jacobi_symmetric_eigenvalues(data, r, tol, max_sweeps).map_err(map_latent_err)?;
        Ok(VersorBufferF64::from_vec_1d(evals))
    })
}

#[pyfunction(name = "randomized_svd_eigenvalues")]
#[pyo3(signature = (a, target_rank, oversample = 16, power_iters = 2, seed = 42))]
fn py_randomized_svd_eigenvalues(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> PyResult<VersorBufferF64> {
    with_f64_slice_2d(py, a, |data, n_samples, dim| {
        let evals = randomized_svd_eigenvalues(
            data,
            n_samples,
            dim,
            target_rank,
            oversample,
            power_iters,
            seed,
        )
        .map_err(map_latent_err)?;
        Ok(VersorBufferF64::from_vec_1d(evals))
    })
}

#[pyfunction(name = "effective_rank_from_eigenvalues")]
fn py_effective_rank_from_eigenvalues(
    py: Python<'_>,
    eigenvalues: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_1d(py, eigenvalues, |ev| {
        effective_rank_from_eigenvalues(ev).map_err(map_latent_err)
    })?;
    eff_rank_to_dict(py, &rep)
}

#[pyfunction(name = "effective_rank_from_activations")]
fn py_effective_rank_from_activations(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let rep = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        effective_rank_from_activations(data, n_samples, dim).map_err(map_latent_err)
    })?;
    eff_rank_to_dict(py, &rep)
}

#[pyfunction(name = "effective_rank_from_activations_rsvd")]
#[pyo3(signature = (activations, target_rank, oversample = 16, power_iters = 2, seed = 42))]
fn py_effective_rank_from_activations_rsvd(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let rep = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        effective_rank_from_activations_rsvd(
            data,
            n_samples,
            dim,
            target_rank,
            oversample,
            power_iters,
            seed,
        )
        .map_err(map_latent_err)
    })?;
    eff_rank_to_dict(py, &rep)
}

#[pyfunction(name = "fast_spectral_ranks")]
#[pyo3(signature = (activations, power_iters = 40, sketch_probes = 16, seed = 42))]
fn py_fast_spectral_ranks(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
    power_iters: usize,
    sketch_probes: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let rep = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        fast_spectral_ranks(data, n_samples, dim, power_iters, sketch_probes, seed)
            .map_err(map_latent_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("stable_rank", rep.stable_rank)?;
    out.set_item("renyi2_rank", rep.renyi2_rank)?;
    out.set_item("frobenius_sq", rep.frobenius_sq)?;
    out.set_item("spectral_norm_sq", rep.spectral_norm_sq)?;
    out.set_item("is_approx", rep.is_approx)?;
    out.set_item("renyi2_std_err", rep.renyi2_std_err)?;
    Ok(out.unbind())
}

#[pyfunction(name = "pairwise_euclidean_distances")]
fn py_pairwise_euclidean_distances(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
) -> PyResult<VersorBufferF64> {
    with_f32_slice_2d_strict(py, points, |data, n_samples, dim| {
        let dists = pairwise_euclidean_distances(data, n_samples, dim).map_err(map_latent_err)?;
        VersorBufferF64::from_vec_2d(dists, n_samples, n_samples)
    })
}

#[pyfunction(name = "knn_recall_at_k")]
fn py_knn_recall_at_k(
    py: Python<'_>,
    ref_dists: &Bound<'_, PyAny>,
    cand_dists: &Bound<'_, PyAny>,
    k: usize,
) -> PyResult<f64> {
    with_f64_slice_2d(py, ref_dists, |r_data, r_rows, r_cols| {
        if r_rows != r_cols {
            return Err(PyValueError::new_err(format!(
                "ref_dists must be square, got ({r_rows}, {r_cols})"
            )));
        }
        with_f64_slice_2d(py, cand_dists, |c_data, c_rows, c_cols| {
            if c_rows != r_rows || c_cols != r_cols {
                return Err(PyValueError::new_err(format!(
                    "cand_dists shape ({c_rows}, {c_cols}) must match ref_dists ({r_rows}, {r_cols})"
                )));
            }
            knn_recall_at_k(r_data, c_data, r_rows, k).map_err(map_latent_err)
        })
    })
}

#[pyfunction(name = "rate_distortion_profile")]
#[pyo3(signature = (activations, knn_k = 10, apply_walsh = false, walsh_seed = 0))]
fn py_rate_distortion_profile(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
    knn_k: usize,
    apply_walsh: bool,
    walsh_seed: u64,
) -> PyResult<Vec<Py<PyDict>>> {
    let pts = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        rate_distortion_profile(data, n_samples, dim, knn_k, apply_walsh, walsh_seed)
            .map_err(map_latent_err)
    })?;
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let d = PyDict::new(py);
        d.set_item("codec", p.codec)?;
        d.set_item("bits_per_weight", p.bits_per_weight)?;
        d.set_item("mean_cosine", p.mean_cosine)?;
        d.set_item("relative_distance_error", p.relative_distance_error)?;
        d.set_item("knn_recall", p.knn_recall)?;
        out.push(d.unbind());
    }
    Ok(out)
}

#[pyfunction(name = "linear_cka")]
#[pyo3(signature = (x, y, unbiased = false))]
fn py_linear_cka(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    unbiased: bool,
) -> PyResult<f64> {
    with_f32_slice_2d_strict(py, x, |xd, nx, dx| {
        with_f32_slice_2d_strict(py, y, |yd, ny, dy| {
            if nx != ny {
                return Err(PyValueError::new_err(format!(
                    "Sample count mismatch in linear_cka: {nx} vs {ny}"
                )));
            }
            if unbiased {
                linear_cka_unbiased(xd, yd, nx, dx, dy)
            } else {
                linear_cka(xd, yd, nx, dx, dy)
            }
            .map_err(map_latent_err)
        })
    })
}

#[pyfunction(name = "linear_cka_unbiased")]
fn py_linear_cka_unbiased(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    py_linear_cka(py, x, y, true)
}

#[pyfunction(name = "distance_matrix_correlation")]
fn py_distance_matrix_correlation(
    py: Python<'_>,
    d1: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    with_f64_slice_2d(py, d1, |a, r1, c1| {
        if r1 != c1 {
            return Err(PyValueError::new_err(format!(
                "d1 must be square, got ({r1}, {c1})"
            )));
        }
        with_f64_slice_2d(py, d2, |b, r2, c2| {
            if r2 != r1 || c2 != c1 {
                return Err(PyValueError::new_err(format!(
                    "d2 shape ({r2}, {c2}) must match d1 ({r1}, {c1})"
                )));
            }
            distance_matrix_correlation(a, b, r1).map_err(map_latent_err)
        })
    })
}

#[pyfunction(name = "gromov_delta_hyperbolicity")]
#[pyo3(signature = (dists, max_quadruples = 10000, seed = 42))]
fn py_gromov_delta_hyperbolicity(
    py: Python<'_>,
    dists: &Bound<'_, PyAny>,
    max_quadruples: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_2d(py, dists, |d, r, c| {
        if r != c {
            return Err(PyValueError::new_err(format!(
                "dists must be square, got ({r}, {c})"
            )));
        }
        gromov_delta_hyperbolicity(d, r, max_quadruples, seed).map_err(map_latent_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("delta_max", rep.delta_max)?;
    out.set_item("diameter", rep.diameter)?;
    out.set_item("delta_relative", rep.delta_relative)?;
    out.set_item("num_quadruples", rep.num_quadruples)?;
    out.set_item("sampled", rep.sampled)?;
    Ok(out.unbind())
}

#[pyfunction(name = "analyze_layer_trajectory")]
#[pyo3(signature = (traj, vel_tol = 0.25, patience = 2, angle_tol = 0.35))]
fn py_analyze_layer_trajectory(
    py: Python<'_>,
    traj: &PyFisherTrajectory64,
    vel_tol: f64,
    patience: usize,
    angle_tol: f64,
) -> PyResult<Py<PyDict>> {
    let rep = analyze_layer_trajectory(&traj.inner, vel_tol, patience, angle_tol);
    let out = PyDict::new(py);
    out.set_item(
        "fisher_velocities",
        VersorBufferF64::from_vec_1d(rep.fisher_velocities),
    )?;
    out.set_item("turning_angles", rep.turning_angles)?;
    out.set_item("early_exit_layer", rep.early_exit_layer)?;
    out.set_item("low_curvature_spans", rep.low_curvature_spans)?;
    out.set_item("precision_priority", rep.precision_priority)?;
    Ok(out.unbind())
}

#[pyfunction(name = "analyze_layer_trajectory_with_config")]
fn py_analyze_layer_trajectory_with_config(
    py: Python<'_>,
    traj: &PyFisherTrajectory64,
    config: &PyTrajectoryConfig,
) -> PyResult<Py<PyDict>> {
    let rep = analyze_layer_trajectory_with_config(&traj.inner, &config.inner);
    let out = PyDict::new(py);
    out.set_item(
        "fisher_velocities",
        VersorBufferF64::from_vec_1d(rep.fisher_velocities),
    )?;
    out.set_item("turning_angles", rep.turning_angles)?;
    out.set_item("early_exit_layer", rep.early_exit_layer)?;
    out.set_item("low_curvature_spans", rep.low_curvature_spans)?;
    out.set_item("precision_priority", rep.precision_priority)?;
    Ok(out.unbind())
}

#[pyfunction(name = "bures_wasserstein_distance_sq")]
fn py_bures_wasserstein_distance_sq(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    with_f64_slice_2d(py, a, |ad, ra, ca| {
        if ra != ca {
            return Err(PyValueError::new_err(format!(
                "Matrix a must be square, got ({ra}, {ca})"
            )));
        }
        with_f64_slice_2d(py, b, |bd, rb, cb| {
            if rb != ra || cb != ca {
                return Err(PyValueError::new_err(format!(
                    "Matrix b shape ({rb}, {cb}) must match a ({ra}, {ca})"
                )));
            }
            bures_wasserstein_distance_sq(ad, bd, ra).map_err(map_latent_err)
        })
    })
}

fn split_to_dict(
    py: Python<'_>,
    s: &crate::latent_geometry::AttractorSplitReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean_cosine_alignment", s.mean_cosine_alignment)?;
    d.set_item("top_mode_ratio", s.top_mode_ratio)?;
    d.set_item("d_eff_raw", s.d_eff_raw)?;
    d.set_item("d_eff_centered", s.d_eff_centered)?;
    d.set_item("d_eff_deflated", s.d_eff_deflated)?;
    Ok(d.unbind())
}

#[pyfunction(name = "layer_attractor_split")]
fn py_layer_attractor_split(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let rep = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        layer_attractor_split(data, n_samples, dim).map_err(map_latent_err)
    })?;
    split_to_dict(py, &rep)
}

#[pyfunction(name = "local_contraction_rate")]
#[pyo3(signature = (h_curr, h_next, centered = false))]
fn py_local_contraction_rate(
    py: Python<'_>,
    h_curr: &Bound<'_, PyAny>,
    h_next: &Bound<'_, PyAny>,
    centered: bool,
) -> PyResult<f64> {
    with_f32_slice_2d_strict(py, h_curr, |a, na, da| {
        with_f32_slice_2d_strict(py, h_next, |b, nb, db| {
            if na != nb || da != db {
                return Err(PyValueError::new_err(format!(
                    "Shape mismatch in local_contraction_rate: ({na}, {da}) vs ({nb}, {db})"
                )));
            }
            local_contraction_rate_with_options(a, b, na, da, centered).map_err(map_latent_err)
        })
    })
}

#[pyfunction(name = "basin_cohesion_from_activations")]
#[pyo3(signature = (activations, labels, k = 5, centered = false))]
fn py_basin_cohesion_from_activations(
    py: Python<'_>,
    activations: &Bound<'_, PyAny>,
    labels: Vec<usize>,
    k: usize,
    centered: bool,
) -> PyResult<Py<PyDict>> {
    let rep = with_f32_slice_2d_strict(py, activations, |data, n_samples, dim| {
        basin_cohesion_from_activations(data, n_samples, dim, &labels, k, centered)
            .map_err(map_latent_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("mean_silhouette", rep.mean_silhouette)?;
    out.set_item("knn_purity", rep.knn_purity)?;
    Ok(out.unbind())
}

#[pyfunction(name = "basin_cohesion")]
#[pyo3(signature = (dists, labels, k = 5))]
fn py_basin_cohesion(
    py: Python<'_>,
    dists: &Bound<'_, PyAny>,
    labels: Vec<usize>,
    k: usize,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_2d(py, dists, |d, r, c| {
        if r != c {
            return Err(PyValueError::new_err(format!(
                "dists must be square, got ({r}, {c})"
            )));
        }
        basin_cohesion(d, &labels, r, k).map_err(map_latent_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("mean_silhouette", rep.mean_silhouette)?;
    out.set_item("knn_purity", rep.knn_purity)?;
    Ok(out.unbind())
}

#[pyfunction(name = "layer_drift_and_recurrence")]
fn py_layer_drift_and_recurrence(
    py: Python<'_>,
    layers: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let backing = collect_2d_f32_sequence(py, layers)?;
    if backing.is_empty() {
        return Err(PyValueError::new_err("layers sequence must be non-empty"));
    }
    let n_samples = backing[0].view().1;
    let mut slices = Vec::with_capacity(backing.len());
    for (idx, b) in backing.iter().enumerate() {
        let (data, rows, cols) = b.view();
        if rows != n_samples {
            return Err(PyValueError::new_err(format!(
                "Layer {idx} sample count ({rows}) does not match layer 0 ({n_samples})"
            )));
        }
        slices.push((data, cols));
    }
    let rep = layer_drift_and_recurrence(&slices, n_samples).map_err(map_latent_err)?;
    let l = rep.num_layers;
    let out = PyDict::new(py);
    out.set_item("num_layers", l)?;
    out.set_item(
        "cka_matrix",
        VersorBufferF64::from_vec_2d(rep.cka_matrix, l, l)?,
    )?;
    out.set_item(
        "bw_distance_matrix",
        VersorBufferF64::from_vec_2d(rep.bw_distance_matrix, l, l)?,
    )?;
    Ok(out.unbind())
}

#[pyfunction(name = "knn_persistence")]
#[pyo3(signature = (dist_matrices, k = 5))]
fn py_knn_persistence(
    py: Python<'_>,
    dist_matrices: &Bound<'_, PyAny>,
    k: usize,
) -> PyResult<(VersorBufferF64, VersorBufferF64)> {
    let backing = collect_2d_f64_sequence(py, dist_matrices)?;
    if backing.is_empty() {
        return Err(PyValueError::new_err(
            "dist_matrices sequence must be non-empty",
        ));
    }
    let n_samples = backing[0].view().1;
    let mut mats = Vec::with_capacity(backing.len());
    for (idx, b) in backing.iter().enumerate() {
        let (data, rows, cols) = b.view();
        if rows != cols || rows != n_samples {
            return Err(PyValueError::new_err(format!(
                "Distance matrix {idx} shape ({rows}, {cols}) must be square ({n_samples}, {n_samples})"
            )));
        }
        mats.push(data.to_vec());
    }
    let l = mats.len();
    let (consecutive, matrix) = knn_persistence(&mats, n_samples, k).map_err(map_latent_err)?;
    Ok((
        VersorBufferF64::from_vec_1d(consecutive),
        VersorBufferF64::from_vec_2d(matrix, l, l)?,
    ))
}

#[pyfunction(name = "intrinsic_dim_twonn")]
#[pyo3(signature = (dists, trim_quantile = 0.9))]
fn py_intrinsic_dim_twonn(
    py: Python<'_>,
    dists: &Bound<'_, PyAny>,
    trim_quantile: f64,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_2d(py, dists, |d, r, c| {
        if r != c {
            return Err(PyValueError::new_err(format!(
                "dists must be square, got ({r}, {c})"
            )));
        }
        intrinsic_dim_twonn_with_options(d, r, trim_quantile).map_err(map_latent_err)
    })?;
    let out = PyDict::new(py);
    out.set_item("dim_mle", rep.dim_mle)?;
    out.set_item("dim_trimmed", rep.dim_trimmed)?;
    out.set_item("valid_points", rep.valid_points)?;
    out.set_item("discarded_points", rep.discarded_points)?;
    out.set_item("finite_sample_warning", rep.finite_sample_warning)?;
    Ok(out.unbind())
}

#[pyfunction(name = "analyze_layer_attractors")]
#[pyo3(signature = (layers, labels = None, k = 5, centered = false))]
fn py_analyze_layer_attractors(
    py: Python<'_>,
    layers: &Bound<'_, PyAny>,
    labels: Option<Vec<usize>>,
    k: usize,
    centered: bool,
) -> PyResult<Py<PyDict>> {
    let backing = collect_2d_f32_sequence(py, layers)?;
    if backing.is_empty() {
        return Err(PyValueError::new_err("layers sequence must be non-empty"));
    }
    let n_samples = backing[0].view().1;
    let mut slices = Vec::with_capacity(backing.len());
    for (idx, b) in backing.iter().enumerate() {
        let (data, rows, cols) = b.view();
        if rows != n_samples {
            return Err(PyValueError::new_err(format!(
                "Layer {idx} sample count ({rows}) does not match layer 0 ({n_samples})"
            )));
        }
        slices.push((data, cols));
    }
    let rep =
        analyze_layer_attractors_with_options(&slices, n_samples, labels.as_deref(), k, centered)
            .map_err(map_latent_err)?;
    let l = rep.drift_recurrence.num_layers;

    let splits: Vec<Py<PyDict>> = rep
        .splits
        .iter()
        .map(|s| split_to_dict(py, s))
        .collect::<PyResult<_>>()?;
    let twonn: Vec<Py<PyDict>> = rep
        .twonn_dims
        .iter()
        .map(|t| {
            let d = PyDict::new(py);
            d.set_item("dim_mle", t.dim_mle)?;
            d.set_item("dim_trimmed", t.dim_trimmed)?;
            d.set_item("valid_points", t.valid_points)?;
            d.set_item("discarded_points", t.discarded_points)?;
            d.set_item("finite_sample_warning", t.finite_sample_warning)?;
            Ok(d.unbind())
        })
        .collect::<PyResult<_>>()?;
    let cohesion_obj: Py<PyAny> = match rep.basin_cohesion {
        Some(cs) => {
            let list: Vec<Py<PyDict>> = cs
                .iter()
                .map(|c| {
                    let d = PyDict::new(py);
                    d.set_item("mean_silhouette", c.mean_silhouette)?;
                    d.set_item("knn_purity", c.knn_purity)?;
                    Ok(d.unbind())
                })
                .collect::<PyResult<_>>()?;
            list.into_pyobject(py)?.into_any().unbind()
        }
        None => py.None(),
    };

    let drift = PyDict::new(py);
    drift.set_item("num_layers", l)?;
    drift.set_item(
        "cka_matrix",
        VersorBufferF64::from_vec_2d(rep.drift_recurrence.cka_matrix, l, l)?,
    )?;
    drift.set_item(
        "bw_distance_matrix",
        VersorBufferF64::from_vec_2d(rep.drift_recurrence.bw_distance_matrix, l, l)?,
    )?;

    let out = PyDict::new(py);
    out.set_item("splits", splits)?;
    out.set_item(
        "contraction_rates",
        VersorBufferF64::from_vec_1d(rep.contraction_rates),
    )?;
    out.set_item("basin_cohesion", cohesion_obj)?;
    out.set_item("drift_recurrence", drift)?;
    out.set_item(
        "knn_persistence_consecutive",
        VersorBufferF64::from_vec_1d(rep.knn_persistence_consecutive),
    )?;
    out.set_item(
        "knn_persistence_matrix",
        VersorBufferF64::from_vec_2d(rep.knn_persistence_matrix, l, l)?,
    )?;
    out.set_item("twonn_dims", twonn)?;
    Ok(out.unbind())
}

// ============================================================================
// REGISTRATION
// ============================================================================

pub fn register_submodules(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let quire_exc = py.get_type::<QuirePrecisionError>();
    parent.add("QuirePrecisionError", quire_exc.clone())?;

    // stat_manifold submodule
    let sm = PyModule::new(py, "stat_manifold")?;
    sm.add("QuirePrecisionError", quire_exc)?;
    sm.add("FISHER_RAO_SCALE_1D", FISHER_RAO_SCALE_1D)?;
    sm.add("FISHER_RAO_SCALE_CAUCHY", FISHER_RAO_SCALE_CAUCHY)?;
    sm.add("DEFAULT_QUIRE_BASE_EXP", DEFAULT_QUIRE_BASE_EXP)?;
    sm.add("DEFAULT_TURNING_ANGLE_EPS", DEFAULT_TURNING_ANGLE_EPS)?;
    sm.add("VRC_META_PRECISION_DROP", VRC_META_PRECISION_DROP)?;
    sm.add("VRC_META_SATURATED", VRC_META_SATURATED)?;
    sm.add_class::<PyGaussianManifoldPoint64>()?;
    sm.add_class::<PyFisherTrajectory64>()?;
    sm.add_class::<PyCauchyManifoldPoint64>()?;
    sm.add_class::<PyExponentialManifold1D>()?;
    sm.add_class::<PyDiagGaussianManifold64>()?;
    sm.add_function(wrap_pyfunction!(py_exact_moments_with_base_exps, &sm)?)?;
    sm.add_function(wrap_pyfunction!(py_exact_moments_with_base_exp, &sm)?)?;
    sm.add_function(wrap_pyfunction!(py_exact_moments_auto_scaled, &sm)?)?;
    sm.add_function(wrap_pyfunction!(py_product_manifold_distance, &sm)?)?;
    parent.add_submodule(&sm)?;

    // manifold_grid submodule
    let mg = PyModule::new(py, "manifold_grid")?;
    mg.add_class::<PyManifoldGrid2D>()?;
    mg.add_function(wrap_pyfunction!(py_pullback_metric_2d, &mg)?)?;
    mg.add_function(wrap_pyfunction!(py_betti0_curve_1d, &mg)?)?;
    parent.add_submodule(&mg)?;

    // latent_geometry submodule
    let lg = PyModule::new(py, "latent_geometry")?;
    lg.add("EXACT_JACOBI_THRESHOLD", EXACT_JACOBI_THRESHOLD)?;
    lg.add_class::<PyTrajectoryConfig>()?;
    lg.add_function(wrap_pyfunction!(py_jacobi_symmetric_eigenpairs, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_jacobi_symmetric_eigenvalues, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_randomized_svd_eigenvalues, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_effective_rank_from_eigenvalues, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_effective_rank_from_activations, &lg)?)?;
    lg.add_function(wrap_pyfunction!(
        py_effective_rank_from_activations_rsvd,
        &lg
    )?)?;
    lg.add_function(wrap_pyfunction!(py_fast_spectral_ranks, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_pairwise_euclidean_distances, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_knn_recall_at_k, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_rate_distortion_profile, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_linear_cka, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_linear_cka_unbiased, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_distance_matrix_correlation, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_gromov_delta_hyperbolicity, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_analyze_layer_trajectory, &lg)?)?;
    lg.add_function(wrap_pyfunction!(
        py_analyze_layer_trajectory_with_config,
        &lg
    )?)?;
    lg.add_function(wrap_pyfunction!(py_bures_wasserstein_distance_sq, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_layer_attractor_split, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_local_contraction_rate, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_basin_cohesion, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_basin_cohesion_from_activations, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_layer_drift_and_recurrence, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_knn_persistence, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_intrinsic_dim_twonn, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_analyze_layer_attractors, &lg)?)?;
    lg.add_function(wrap_pyfunction!(py_orthogonal_procrustes, &lg)?)?;
    lg.add_function(wrap_pyfunction!(
        py_orthogonal_procrustes_from_cross_cov,
        &lg
    )?)?;
    lg.add_function(wrap_pyfunction!(py_affine_ridge_align, &lg)?)?;
    lg.add("DEFAULT_MAX_MAHALOBIS_RATIO", DEFAULT_MAX_MAHALOBIS_RATIO)?;
    lg.add_function(wrap_pyfunction!(py_pairwise_isometry_error_exact, &lg)?)?;
    lg.add_function(wrap_pyfunction!(
        py_pairwise_isometry_error_with_base_exp,
        &lg
    )?)?;
    parent.add_submodule(&lg)?;

    // spectral_field submodule
    let sf = PyModule::new(py, "spectral_field")?;
    sf.add("SPECTRAL_FIELD_HEADER_BYTES", SPECTRAL_FIELD_HEADER_BYTES)?;
    sf.add(
        "DEFAULT_HYPERBOLICITY_GATE_THRESHOLD",
        DEFAULT_HYPERBOLICITY_GATE_THRESHOLD,
    )?;
    sf.add_function(wrap_pyfunction!(py_select_interp_mode, &sf)?)?;
    sf.add_class::<PyWalshSpectralField64>()?;
    sf.add_class::<PyDctSpectralField2D>()?;
    parent.add_submodule(&sf)?;

    Ok(())
}

// ============================================================================
// PROCRUSTES, EXACT ISOMETRY ERROR & SPECTRAL FIELD BINDINGS
// ============================================================================

fn map_spectral_err(e: SpectralFieldError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyfunction(name = "select_interp_mode")]
#[pyo3(signature = (delta_rel, threshold = DEFAULT_HYPERBOLICITY_GATE_THRESHOLD))]
fn py_select_interp_mode(delta_rel: f64, threshold: f64) -> PyResult<&'static str> {
    match select_interp_mode(delta_rel, threshold).map_err(map_spectral_err)? {
        SpectralInterpMode::PoincareGeodesic => Ok("poincare_geodesic"),
        SpectralInterpMode::PolarGeodesic => Ok("polar_geodesic"),
        SpectralInterpMode::Linear => Ok("linear"),
    }
}

fn procrustes_to_dict(py: Python<'_>, res: ProcrustesResult) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "matrix",
        VersorBufferF64::from_vec_2d(res.matrix, res.rows, res.cols)?,
    )?;
    out.set_item("rows", res.rows)?;
    out.set_item("cols", res.cols)?;
    out.set_item(
        "singular_values",
        VersorBufferF64::from_vec_1d(res.singular_values),
    )?;
    out.set_item("trace_sigma", res.trace_sigma)?;
    out.set_item("residual_fro", res.residual_fro)?;
    out.set_item("orthogonality_error_fro", res.orthogonality_error_fro)?;
    out.set_item("determinant", res.determinant)?;
    out.set_item("proper_rotation_flipped", res.proper_rotation_flipped)?;
    out.set_item("sweeps", res.sweeps)?;
    out.set_item("converged", res.converged)?;
    Ok(out.unbind())
}

#[pyfunction(name = "orthogonal_procrustes")]
#[pyo3(signature = (a, b, proper_rotation = false, tol = 1e-12, max_sweeps = 64))]
fn py_orthogonal_procrustes(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    proper_rotation: bool,
    tol: f64,
    max_sweeps: usize,
) -> PyResult<Py<PyDict>> {
    let res = with_f64_slice_2d(py, a, |aslice, na, da| {
        with_f64_slice_2d(py, b, |bslice, nb, db| {
            if na != nb {
                return Err(PyValueError::new_err(format!(
                    "Sample count mismatch (a={na}, b={nb})"
                )));
            }
            orthogonal_procrustes(aslice, bslice, na, da, db, proper_rotation, tol, max_sweeps)
                .map_err(map_latent_err)
        })
    })?;
    procrustes_to_dict(py, res)
}

#[pyfunction(name = "orthogonal_procrustes_from_cross_cov")]
#[pyo3(signature = (cross_cov, proper_rotation = false, tol = 1e-12, max_sweeps = 64))]
fn py_orthogonal_procrustes_from_cross_cov(
    py: Python<'_>,
    cross_cov: &Bound<'_, PyAny>,
    proper_rotation: bool,
    tol: f64,
    max_sweeps: usize,
) -> PyResult<Py<PyDict>> {
    let res = with_f64_slice_2d(py, cross_cov, |mslice, da, db| {
        orthogonal_procrustes_from_cross_cov(mslice, da, db, proper_rotation, tol, max_sweeps)
            .map_err(map_latent_err)
    })?;
    procrustes_to_dict(py, res)
}

fn affine_ridge_to_dict(py: Python<'_>, res: AffineRidgeResult) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "weights",
        VersorBufferF64::from_vec_2d(res.weights, res.rows, res.cols)?,
    )?;
    out.set_item("bias", VersorBufferF64::from_vec_1d(res.bias))?;
    out.set_item("rows", res.rows)?;
    out.set_item("cols", res.cols)?;
    out.set_item("regularization", res.regularization)?;
    out.set_item("residual_fro", res.residual_fro)?;
    out.set_item("train_mean_mahalanobis_sq", res.train_mean_mahalanobis_sq)?;
    out.set_item("train_max_mahalanobis_sq", res.train_max_mahalanobis_sq)?;
    out.set_item("eval_mean_mahalanobis_sq", res.eval_mean_mahalanobis_sq)?;
    out.set_item("coverage_ratio", res.coverage_ratio)?;
    out.set_item("ood_fraction", res.ood_fraction)?;
    out.set_item("condition_number", res.condition_number)?;
    out.set_item("fallback_used", res.fallback_used)?;
    out.set_item("fallback_reason", res.fallback_reason)?;
    Ok(out.unbind())
}

#[pyfunction(name = "affine_ridge_align")]
#[pyo3(signature = (a, b, lam = 1e-2, eval_a = None, max_mahalanobis_ratio = DEFAULT_MAX_MAHALOBIS_RATIO, procrustes_fallback = true))]
fn py_affine_ridge_align(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    lam: f64,
    eval_a: Option<&Bound<'_, PyAny>>,
    max_mahalanobis_ratio: f64,
    procrustes_fallback: bool,
) -> PyResult<Py<PyDict>> {
    let res = with_f64_slice_2d(py, a, |aslice, na, da| {
        with_f64_slice_2d(py, b, |bslice, nb, db| {
            if na != nb {
                return Err(PyValueError::new_err(format!(
                    "Sample count mismatch (a={na}, b={nb})"
                )));
            }
            match eval_a {
                Some(ea_obj) => with_f64_slice_2d(py, ea_obj, |eslice, ne, de| {
                    if de != da {
                        return Err(PyValueError::new_err(format!(
                            "Eval dim mismatch (eval_a={de}, a={da})"
                        )));
                    }
                    affine_ridge_align(
                        aslice,
                        bslice,
                        na,
                        da,
                        db,
                        lam,
                        Some(eslice),
                        ne,
                        max_mahalanobis_ratio,
                        procrustes_fallback,
                    )
                    .map_err(map_latent_err)
                }),
                None => affine_ridge_align(
                    aslice,
                    bslice,
                    na,
                    da,
                    db,
                    lam,
                    None,
                    0,
                    max_mahalanobis_ratio,
                    procrustes_fallback,
                )
                .map_err(map_latent_err),
            }
        })
    })?;
    affine_ridge_to_dict(py, res)
}

fn isometry_report_to_dict(py: Python<'_>, rep: IsometryErrorReport) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("error", rep.error)?;
    out.set_item("diff_fro", rep.diff_fro)?;
    out.set_item("ref_fro", rep.ref_fro)?;
    out.set_item("diff_meta", rep.diff_meta)?;
    out.set_item("ref_meta", rep.ref_meta)?;
    out.set_item("diff_base_exp", rep.diff_base_exp)?;
    out.set_item("ref_base_exp", rep.ref_base_exp)?;
    out.set_item("count", rep.count)?;
    out.set_item("has_quire_issue", rep.has_quire_issue)?;
    Ok(out.unbind())
}

fn handle_isometry_quire_policy(
    py: Python<'_>,
    rep: IsometryErrorReport,
    on_quire_issue: &str,
) -> PyResult<Py<PyDict>> {
    match on_quire_issue {
        "raise" => {
            if rep.has_quire_issue {
                return Err(QuirePrecisionError::new_err(format!(
                    "VrcQuire64 reported precision/saturation flags (diff_meta={}, ref_meta={})",
                    rep.diff_meta, rep.ref_meta
                )));
            }
            isometry_report_to_dict(py, rep)
        }
        "report" => isometry_report_to_dict(py, rep),
        _ => Err(PyValueError::new_err(
            "on_quire_issue must be 'raise' or 'report'",
        )),
    }
}

#[pyfunction(name = "pairwise_isometry_error_exact")]
#[pyo3(signature = (d_orig, d_desp, on_quire_issue = "raise"))]
fn py_pairwise_isometry_error_exact(
    py: Python<'_>,
    d_orig: &Bound<'_, PyAny>,
    d_desp: &Bound<'_, PyAny>,
    on_quire_issue: &str,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_1d(py, d_orig, |os| {
        with_f64_slice_1d(py, d_desp, |ds| {
            pairwise_isometry_error_exact(os, ds).map_err(map_latent_err)
        })
    })?;
    handle_isometry_quire_policy(py, rep, on_quire_issue)
}

#[pyfunction(name = "pairwise_isometry_error_with_base_exp")]
#[pyo3(signature = (d_orig, d_desp, base_exp = -128, on_quire_issue = "raise"))]
fn py_pairwise_isometry_error_with_base_exp(
    py: Python<'_>,
    d_orig: &Bound<'_, PyAny>,
    d_desp: &Bound<'_, PyAny>,
    base_exp: i16,
    on_quire_issue: &str,
) -> PyResult<Py<PyDict>> {
    let rep = with_f64_slice_1d(py, d_orig, |os| {
        with_f64_slice_1d(py, d_desp, |ds| {
            pairwise_isometry_error_with_base_exp(os, ds, base_exp).map_err(map_latent_err)
        })
    })?;
    handle_isometry_quire_policy(py, rep, on_quire_issue)
}

#[pyclass(from_py_object, name = "WalshSpectralField64")]
#[derive(Clone)]
pub struct PyWalshSpectralField64 {
    inner: WalshSpectralField64,
}

#[pymethods]
impl PyWalshSpectralField64 {
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.inner.block_size
    }

    #[getter]
    fn top_k(&self) -> usize {
        self.inner.top_k
    }

    #[getter]
    fn use_scrambler(&self) -> bool {
        self.inner.use_scrambler
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn interp_mode(&self) -> u32 {
        self.inner.interp_mode.to_u32()
    }

    #[getter]
    fn indices(&self) -> Vec<u32> {
        self.inner.indices.clone()
    }

    #[getter]
    fn coeffs_a(&self) -> PyResult<VersorBufferF64> {
        VersorBufferF64::from_vec_2d(
            self.inner.coeffs_a.clone(),
            self.inner.rows,
            self.inner.top_k,
        )
    }

    #[getter]
    fn coeffs_b(&self) -> PyResult<VersorBufferF64> {
        VersorBufferF64::from_vec_2d(
            self.inner.coeffs_b.clone(),
            self.inner.rows,
            self.inner.top_k,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (a, top_k, use_scrambler = false, seed = 0x5645_5253_4F52_4331))]
    fn from_dense(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        top_k: usize,
        use_scrambler: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = with_f64_slice_2d(py, a, |slice, rows, dim| {
            WalshSpectralField64::from_dense(slice, rows, dim, top_k, use_scrambler, seed)
                .map_err(map_spectral_err)
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (a, b, top_k, use_scrambler = false, seed = 0x5645_5253_4F52_4331, interp_mode = "linear"))]
    #[allow(clippy::too_many_arguments)]
    fn from_dense_pair(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        top_k: usize,
        use_scrambler: bool,
        seed: u64,
        interp_mode: &str,
    ) -> PyResult<Self> {
        let mode = SpectralInterpMode::parse(interp_mode).map_err(map_spectral_err)?;
        let inner = with_f64_slice_2d(py, a, |aslice, ra, da| {
            with_f64_slice_2d(py, b, |bslice, rb, db| {
                if ra != rb || da != db {
                    return Err(PyValueError::new_err(format!(
                        "Shape mismatch (a=({ra},{da}), b=({rb},{db}))"
                    )));
                }
                WalshSpectralField64::from_dense_pair(
                    aslice,
                    bslice,
                    ra,
                    da,
                    top_k,
                    use_scrambler,
                    seed,
                    mode,
                )
                .map_err(map_spectral_err)
            })
        })?;
        Ok(Self { inner })
    }

    fn deploy_coeffs(&self, alpha: f64) -> PyResult<VersorBufferF64> {
        let c = self.inner.deploy_coeffs(alpha).map_err(map_spectral_err)?;
        VersorBufferF64::from_vec_2d(c, self.inner.rows, self.inner.top_k)
    }

    fn deploy_at(&self, alpha: f64) -> PyResult<VersorBufferF64> {
        let data = self.inner.deploy_at(alpha).map_err(map_spectral_err)?;
        VersorBufferF64::from_vec_2d(data, self.inner.rows, self.inner.dim)
    }

    fn eval_point(&self, row: usize, col: usize, alpha: f64) -> PyResult<f64> {
        self.inner
            .eval_point(row, col, alpha)
            .map_err(map_spectral_err)
    }

    fn original_bytes_f64(&self) -> usize {
        self.inner.original_bytes_f64()
    }

    fn single_model_bytes(&self) -> usize {
        self.inner.single_model_bytes()
    }

    fn pair_bytes(&self) -> usize {
        self.inner.pair_bytes()
    }

    fn pair_bytes_f32(&self) -> usize {
        self.inner.pair_bytes_f32()
    }

    fn compression_ratio_single(&self) -> f64 {
        self.inner.compression_ratio_single()
    }

    fn compression_ratio_pair(&self) -> f64 {
        self.inner.compression_ratio_pair()
    }

    /// Returns `(a_buf_f32, b_buf_f32, flags)` ready for `GpuComputeContext.dispatch_spectral_align_batch(..., op_code=0)`.
    fn gpu_pack_f32(&self) -> (Vec<f32>, Vec<f32>, u32) {
        let mut a_buf = Vec::with_capacity(self.inner.top_k + self.inner.coeffs_a.len());
        for &idx in &self.inner.indices {
            a_buf.push(idx as f32);
        }
        for &v in &self.inner.coeffs_a {
            a_buf.push(v as f32);
        }
        let mut b_buf = Vec::with_capacity(
            self.inner.coeffs_b.len() + self.inner.signs().map_or(0, |s| s.len()),
        );
        for &v in &self.inner.coeffs_b {
            b_buf.push(v as f32);
        }
        let flags = if let Some(s) = self.inner.signs() {
            for &v in s {
                b_buf.push(v as f32);
            }
            1u32
        } else {
            0u32
        };
        (a_buf, b_buf, flags)
    }
}

#[pyclass(from_py_object, name = "DctSpectralField2D")]
#[derive(Clone)]
pub struct PyDctSpectralField2D {
    inner: DctSpectralField2D,
}

#[pymethods]
impl PyDctSpectralField2D {
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }

    #[getter]
    fn modes_r(&self) -> usize {
        self.inner.modes_r
    }

    #[getter]
    fn modes_c(&self) -> usize {
        self.inner.modes_c
    }

    #[getter]
    fn interp_mode(&self) -> u32 {
        self.inner.interp_mode.to_u32()
    }

    #[getter]
    fn coeffs_a(&self) -> PyResult<VersorBufferF64> {
        VersorBufferF64::from_vec_2d(
            self.inner.coeffs_a.clone(),
            self.inner.modes_r,
            self.inner.modes_c,
        )
    }

    #[getter]
    fn coeffs_b(&self) -> PyResult<VersorBufferF64> {
        VersorBufferF64::from_vec_2d(
            self.inner.coeffs_b.clone(),
            self.inner.modes_r,
            self.inner.modes_c,
        )
    }

    #[staticmethod]
    fn from_grid(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        modes_r: usize,
        modes_c: usize,
    ) -> PyResult<Self> {
        let inner = with_f64_slice_2d(py, a, |slice, rows, cols| {
            DctSpectralField2D::from_grid(slice, rows, cols, modes_r, modes_c)
                .map_err(map_spectral_err)
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (a, b, modes_r, modes_c, interp_mode = "linear"))]
    fn from_grid_pair(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        modes_r: usize,
        modes_c: usize,
        interp_mode: &str,
    ) -> PyResult<Self> {
        let mode = SpectralInterpMode::parse(interp_mode).map_err(map_spectral_err)?;
        let inner = with_f64_slice_2d(py, a, |aslice, ra, ca| {
            with_f64_slice_2d(py, b, |bslice, rb, cb| {
                if ra != rb || ca != cb {
                    return Err(PyValueError::new_err(format!(
                        "Grid shape mismatch (a=({ra},{ca}), b=({rb},{cb}))"
                    )));
                }
                DctSpectralField2D::from_grid_pair(aslice, bslice, ra, ca, modes_r, modes_c, mode)
                    .map_err(map_spectral_err)
            })
        })?;
        Ok(Self { inner })
    }

    fn deploy_coeffs(&self, alpha: f64) -> PyResult<VersorBufferF64> {
        let c = self.inner.deploy_coeffs(alpha).map_err(map_spectral_err)?;
        VersorBufferF64::from_vec_2d(c, self.inner.modes_r, self.inner.modes_c)
    }

    fn deploy_at(&self, alpha: f64) -> PyResult<VersorBufferF64> {
        let data = self.inner.deploy_at(alpha).map_err(map_spectral_err)?;
        VersorBufferF64::from_vec_2d(data, self.inner.rows, self.inner.cols)
    }

    fn eval_uv(&self, r_coord: f64, c_coord: f64, alpha: f64) -> PyResult<f64> {
        self.inner
            .eval_uv(r_coord, c_coord, alpha)
            .map_err(map_spectral_err)
    }

    fn original_bytes_f64(&self) -> usize {
        self.inner.original_bytes_f64()
    }

    fn single_model_bytes(&self) -> usize {
        self.inner.single_model_bytes()
    }

    fn pair_bytes(&self) -> usize {
        self.inner.pair_bytes()
    }

    fn pair_bytes_f32(&self) -> usize {
        self.inner.pair_bytes_f32()
    }

    fn compression_ratio_single(&self) -> f64 {
        self.inner.compression_ratio_single()
    }

    fn compression_ratio_pair(&self) -> f64 {
        self.inner.compression_ratio_pair()
    }

    /// Returns `(coeffs_a_f32, coeffs_b_f32)` ready for `GpuComputeContext.dispatch_spectral_align_batch(..., op_code=1)`.
    fn gpu_pack_f32(&self) -> (Vec<f32>, Vec<f32>) {
        let a_buf: Vec<f32> = self.inner.coeffs_a.iter().map(|&v| v as f32).collect();
        let b_buf: Vec<f32> = self.inner.coeffs_b.iter().map(|&v| v as f32).collect();
        (a_buf, b_buf)
    }
}
