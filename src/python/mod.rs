// ============================================================================
// VERSORC-MATH: PURE PYO3 NATIVE BINDINGS & PEP 3118 BUFFER BRIDGE
// License: Apache-2.0
// ============================================================================

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{
    PyAttributeError, PyBufferError, PyIndexError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyTuple, PyType};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

mod manifold_bindings;

use crate::cga::{CgaCircle, CgaConformalMotor, CgaPoint, CgaSphere};
use crate::gpu::shaders::CgaTransformPushConstants;
use crate::gpu::universal::{probe_compute_devices, UniversalComputeContext};
use crate::kernels::vrc_line64::VrcLine64;
use crate::kernels::vrc_subkernels::VrcQuire64;
use crate::lattice::E8Lattice;
use crate::multivector::{Cl2, Cl3};
use crate::pga::{PgaLine, PgaMotor, PgaPlane, PgaPoint};
use crate::poincare::cayley_klein::CayleyKleinSpace;
use crate::poincare::{PoincarePoint, PoincarePoint64};
use crate::quantization::clifford_3bit::{
    Clifford3BitCacheLine64, Clifford3BitTensor, LLOYD_MAX_3BIT_CENTROIDS,
};
use crate::rotor_basis::Cl3Rotor;
use crate::sp2::sp2::{solve_sp2_bcsr, Sp2Config};
use crate::sta::{LounestoClass, StaSpinor, StaVector};
use crate::versor::{DualQuaternion, DyadicWalshVersor, Quaternion};

// ============================================================================
// PEP 3118 BUFFER PROTOCOL & ARRAY INTERFACE HELPERS
// ============================================================================

struct ExportedBufferMeta {
    shape: Box<[isize]>,
    strides: Box<[isize]>,
}

trait BufferElement: Copy {
    const FORMAT: &'static CStr;
    const NUMPY_TYPESTR: &'static str;
    const DTYPE_NAME: &'static str;

    fn itemsize() -> isize {
        std::mem::size_of::<Self>() as isize
    }
}

impl BufferElement for f64 {
    const FORMAT: &'static CStr = c"d";
    #[cfg(target_endian = "little")]
    const NUMPY_TYPESTR: &'static str = "<f8";
    #[cfg(target_endian = "big")]
    const NUMPY_TYPESTR: &'static str = ">f8";
    const DTYPE_NAME: &'static str = "float64";
}

impl BufferElement for f32 {
    const FORMAT: &'static CStr = c"f";
    #[cfg(target_endian = "little")]
    const NUMPY_TYPESTR: &'static str = "<f4";
    #[cfg(target_endian = "big")]
    const NUMPY_TYPESTR: &'static str = ">f4";
    const DTYPE_NAME: &'static str = "float32";
}

impl BufferElement for i32 {
    const FORMAT: &'static CStr = c"i";
    #[cfg(target_endian = "little")]
    const NUMPY_TYPESTR: &'static str = "<i4";
    #[cfg(target_endian = "big")]
    const NUMPY_TYPESTR: &'static str = ">i4";
    const DTYPE_NAME: &'static str = "int32";
}

unsafe fn fill_readonly_py_buffer<T: BufferElement>(
    obj: Py<PyAny>,
    data: &[T],
    shape: &[usize],
    view: *mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    if view.is_null() {
        return Err(PyBufferError::new_err("Py_buffer view pointer is null"));
    }
    if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
        return Err(PyBufferError::new_err(
            "VersorC buffer objects are read-only",
        ));
    }

    let expected_elems = shape
        .iter()
        .copied()
        .try_fold(1usize, |acc, d| acc.checked_mul(d))
        .ok_or_else(|| PyBufferError::new_err("Buffer shape overflow"))?;
    if expected_elems != data.len() {
        return Err(PyBufferError::new_err(
            "Buffer shape does not match backing storage length",
        ));
    }

    let itemsize = T::itemsize();
    let byte_len = (data.len() as isize)
        .checked_mul(itemsize)
        .ok_or_else(|| PyBufferError::new_err("Buffer byte length overflow"))?;

    let mut shape_vec = Vec::with_capacity(shape.len());
    for &d in shape {
        shape_vec.push(d as isize);
    }
    let mut strides_vec = vec![0isize; shape.len()];
    let mut stride = itemsize;
    for i in (0..shape.len()).rev() {
        strides_vec[i] = stride;
        stride = stride.saturating_mul(shape_vec[i].max(1));
    }

    let mut meta = Box::new(ExportedBufferMeta {
        shape: shape_vec.into_boxed_slice(),
        strides: strides_vec.into_boxed_slice(),
    });

    unsafe {
        (*view).buf = data.as_ptr() as *mut c_void;
        (*view).obj = obj.into_ptr();
        (*view).len = byte_len;
        (*view).readonly = 1;
        (*view).itemsize = itemsize;
        (*view).format = T::FORMAT.as_ptr() as *mut c_char;
        (*view).ndim = shape.len() as c_int;
        (*view).shape = meta.shape.as_mut_ptr();
        (*view).strides = meta.strides.as_mut_ptr();
        (*view).suboffsets = ptr::null_mut();
        (*view).internal = Box::into_raw(meta) as *mut c_void;
    }

    Ok(())
}

unsafe fn release_py_buffer(view: *mut ffi::Py_buffer) {
    if !view.is_null() {
        let internal = unsafe { (*view).internal };
        if !internal.is_null() {
            unsafe {
                drop(Box::from_raw(internal as *mut ExportedBufferMeta));
                (*view).internal = ptr::null_mut();
                (*view).shape = ptr::null_mut();
                (*view).strides = ptr::null_mut();
            }
        }
    }
}

fn build_array_interface<T: BufferElement>(
    py: Python<'_>,
    data: &[T],
    shape: &[usize],
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    let py_shape = PyTuple::new(py, shape)?;
    dict.set_item("shape", py_shape)?;
    dict.set_item("typestr", T::NUMPY_TYPESTR)?;
    dict.set_item("data", (data.as_ptr() as usize, true))?;
    dict.set_item("version", 3)?;
    Ok(dict.unbind())
}

fn with_f32_slice_1d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f32]) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        if buf.dimensions() != 1 {
            return Err(PyValueError::new_err(format!(
                "Expected a 1D float32 buffer, got {}D",
                buf.dimensions()
            )));
        }
        // Zero-copy borrow for C-contiguous PEP 3118 buffers while GIL is held and `f` never calls Python.
        if let Some(cells) = buf.as_slice(py) {
            const _: () = assert!(
                std::mem::size_of::<pyo3::buffer::ReadOnlyCell<f32>>()
                    == std::mem::size_of::<f32>()
                    && std::mem::align_of::<pyo3::buffer::ReadOnlyCell<f32>>()
                        == std::mem::align_of::<f32>()
            );
            let slice =
                unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<f32>(), cells.len()) };
            return f(slice);
        }
        let mut out = vec![0.0f32; buf.item_count()];
        if !out.is_empty() {
            buf.copy_to_slice(py, &mut out)?;
        }
        return f(&out);
    }

    // Reject incompatible PEP 3118 typed buffers explicitly rather than coercing via iteration.
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f32>::get(obj)?;
        return Err(PyValueError::new_err(format!(
            "Expected a 1D float32 buffer, got {}D",
            buf.dimensions()
        )));
    }

    let owned = obj.extract::<Vec<f32>>()?;
    f(&owned)
}

fn with_f32_slice_2d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f32], usize, usize) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        let shape = buf.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "Expected a 2D float32 buffer, got {}D",
                shape.len()
            )));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| PyValueError::new_err("2D buffer size overflow"))?;
        if let Some(cells) = buf.as_slice(py) {
            if cells.len() == total {
                let slice =
                    unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<f32>(), total) };
                return f(slice, rows, cols);
            }
        }
        let mut out = vec![0.0f32; total];
        if !out.is_empty() {
            buf.copy_to_slice(py, &mut out)?;
        }
        return f(&out, rows, cols);
    }

    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } == 1 {
        let buf = PyBuffer::<f32>::get(obj)?;
        return Err(PyValueError::new_err(format!(
            "Expected a 2D float32 buffer, got {}D",
            buf.shape().len()
        )));
    }

    let rows_vec: Vec<Vec<f32>> = obj.extract()?;
    let rows = rows_vec.len();
    let cols = rows_vec.first().map(|r| r.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.saturating_mul(cols));
    for (r_idx, row) in rows_vec.iter().enumerate() {
        if row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "Ragged 2D sequence at row {}: expected {} columns, got {}",
                r_idx,
                cols,
                row.len()
            )));
        }
        flat.extend_from_slice(row);
    }
    f(&flat, rows, cols)
}

#[inline]
fn cast_fixed_chunks<const K: usize>(flat: &[f32], rows: usize) -> &[[f32; K]] {
    debug_assert_eq!(flat.len(), rows * K);
    unsafe { std::slice::from_raw_parts(flat.as_ptr().cast::<[f32; K]>(), rows) }
}

fn extract_f32_1d(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    with_f32_slice_1d(py, obj, |s| Ok(s.to_vec()))
}

fn extract_f32_2d(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, usize, usize)> {
    with_f32_slice_2d(py, obj, |s, r, c| Ok((s.to_vec(), r, c)))
}

fn normalize_index(idx: isize, len: usize) -> PyResult<usize> {
    let len_isize = len as isize;
    let resolved = if idx < 0 { len_isize + idx } else { idx };
    if resolved < 0 || resolved >= len_isize {
        Err(PyIndexError::new_err(format!(
            "Index {} is out of bounds for axis with size {}",
            idx, len
        )))
    } else {
        Ok(resolved as usize)
    }
}

fn collect_stepped_range(
    slice: &Bound<'_, PySlice>,
    len: usize,
) -> PyResult<(isize, isize, usize)> {
    let indices = slice.indices(len as isize)?;
    Ok((indices.start, indices.step, indices.slicelength))
}

// ============================================================================
// NATIVE ZERO-DEPENDENCY BUFFER OUTPUT TYPES (PEP 3118 + __array_interface__)
// ============================================================================

/// Read-only 1D or 2D `float32` buffer exposing PEP 3118 (`memoryview`) and `__array_interface__`.
#[pyclass(from_py_object, name = "VersorBufferF32")]
#[derive(Clone)]
pub struct VersorBufferF32 {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl VersorBufferF32 {
    pub fn from_vec_1d(data: Vec<f32>) -> Self {
        let len = data.len();
        Self {
            data,
            shape: vec![len],
        }
    }

    pub fn from_vec_2d(data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(PyValueError::new_err("2D buffer shape mismatch"));
        }
        Ok(Self {
            data,
            shape: vec![rows, cols],
        })
    }
}

#[pymethods]
impl VersorBufferF32 {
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
        f32::DTYPE_NAME
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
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
        let mut bytes = Vec::with_capacity(self.data.len() * 4);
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
        format!("VersorBufferF32(shape={:?}, dtype='float32')", self.shape)
    }
}

/// Read-only 1D or 2D `int32` buffer exposing PEP 3118 (`memoryview`) and `__array_interface__`.
#[pyclass(from_py_object, name = "VersorBufferI32")]
#[derive(Clone)]
pub struct VersorBufferI32 {
    data: Vec<i32>,
    shape: Vec<usize>,
}

impl VersorBufferI32 {
    pub fn from_vec_1d(data: Vec<i32>) -> Self {
        let len = data.len();
        Self {
            data,
            shape: vec![len],
        }
    }
}

#[pymethods]
impl VersorBufferI32 {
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
        i32::DTYPE_NAME
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<i32>()
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.data, &self.shape)
    }

    fn tolist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyList::new(py, &self.data)?.into_any().unbind())
    }

    fn to_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.tolist(py)
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut bytes = Vec::with_capacity(self.data.len() * 4);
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
        let len = self.data.len();
        if let Ok(idx_raw) = key.extract::<isize>() {
            let idx = normalize_index(idx_raw, len)?;
            return Ok(self.data[idx].into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(slice) = key.cast::<PySlice>() {
            let (start, step, count) = collect_stepped_range(slice, len)?;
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
        format!("VersorBufferI32(shape={:?}, dtype='int32')", self.shape)
    }
}

// ============================================================================
// FORMATTING HELPERS
// ============================================================================

fn format_cl3(c: &[f32; 8]) -> String {
    let names = ["", "e1", "e2", "e12", "e3", "e13", "e23", "e123"];
    let mut parts = Vec::new();
    for (i, (&coeff, &name)) in c.iter().zip(names.iter()).enumerate() {
        if coeff.abs() > 1e-6 {
            if i == 0 {
                parts.push(format!("{:.4}", coeff));
            } else if (coeff - 1.0).abs() < 1e-6 {
                parts.push(name.to_string());
            } else if (coeff + 1.0).abs() < 1e-6 {
                parts.push(format!("-{}", name));
            } else {
                parts.push(format!("{:.4}*{}", coeff, name));
            }
        }
    }
    if parts.is_empty() {
        "0.0".to_string()
    } else {
        parts.join(" + ").replace("+ -", "- ")
    }
}

fn format_cl2(c: &[f32; 4]) -> String {
    let names = ["", "e1", "e2", "e12"];
    let mut parts = Vec::new();
    for (i, (&coeff, &name)) in c.iter().zip(names.iter()).enumerate() {
        if coeff.abs() > 1e-6 {
            if i == 0 {
                parts.push(format!("{:.4}", coeff));
            } else if (coeff - 1.0).abs() < 1e-6 {
                parts.push(name.to_string());
            } else if (coeff + 1.0).abs() < 1e-6 {
                parts.push(format!("-{}", name));
            } else {
                parts.push(format!("{:.4}*{}", coeff, name));
            }
        }
    }
    if parts.is_empty() {
        "0.0".to_string()
    } else {
        parts.join(" + ").replace("+ -", "- ")
    }
}

// ============================================================================
// PYO3 WRAPPER: Cl3 (3D EUCLIDEAN GEOMETRIC ALGEBRA)
// ============================================================================

#[pyclass(from_py_object, name = "Cl3")]
#[derive(Clone, Copy)]
pub struct PyCl3 {
    pub inner: Cl3,
}

#[pymethods]
impl PyCl3 {
    #[new]
    #[pyo3(signature = (coords = None))]
    fn new(coords: Option<Vec<f32>>) -> PyResult<Self> {
        let mut arr = [0.0f32; 8];
        if let Some(c) = coords {
            if c.len() > 8 {
                return Err(PyValueError::new_err(format!(
                    "Cl3 expects at most 8 coordinates, got {}",
                    c.len()
                )));
            }
            for (i, &v) in c.iter().enumerate() {
                arr[i] = v;
            }
        }
        Ok(Self {
            inner: Cl3 { coords: arr },
        })
    }

    #[classmethod]
    fn from_scalar(_cls: &Bound<'_, PyType>, s: f32) -> Self {
        Self {
            inner: Cl3::from_scalar(s),
        }
    }

    #[classmethod]
    fn vector(_cls: &Bound<'_, PyType>, x: f32, y: f32, z: f32) -> Self {
        Self {
            inner: Cl3::from_vector(&[x, y, z]),
        }
    }

    #[classmethod]
    fn from_vector(_cls: &Bound<'_, PyType>, x: f32, y: f32, z: f32) -> Self {
        Self {
            inner: Cl3::from_vector(&[x, y, z]),
        }
    }

    #[classmethod]
    fn bivector(_cls: &Bound<'_, PyType>, e12: f32, e13: f32, e23: f32) -> Self {
        let mut arr = [0.0f32; 8];
        arr[3] = e12;
        arr[5] = e13;
        arr[6] = e23;
        Self {
            inner: Cl3 { coords: arr },
        }
    }

    #[classmethod]
    fn e1_basis(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl3::basis(1),
        }
    }

    #[classmethod]
    #[pyo3(name = "e1")]
    fn cls_e1(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl3::basis(1),
        }
    }

    #[classmethod]
    #[pyo3(name = "e2")]
    fn cls_e2(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl3::basis(2),
        }
    }

    #[classmethod]
    #[pyo3(name = "e3")]
    fn cls_e3(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl3::basis(3),
        }
    }

    #[classmethod]
    #[allow(non_snake_case)]
    fn I(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl3::pseudoscalar(),
        }
    }

    #[classmethod]
    fn from_buffer(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        buf: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let slice = extract_f32_1d(py, buf)?;
        if slice.len() != 8 {
            return Err(PyValueError::new_err(format!(
                "Cl3 requires 8 coordinates, got {}",
                slice.len()
            )));
        }
        let coords: [f32; 8] = slice.try_into().unwrap();
        Ok(Self {
            inner: Cl3 { coords },
        })
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.inner.coords.to_vec())
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        self.inner.coords.to_vec()
    }

    fn tolist(&self) -> Vec<f32> {
        self.inner.coords.to_vec()
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.inner.coords, &[8])
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.coords.as_ptr();
        drop(borrow);
        let slice = unsafe { std::slice::from_raw_parts(ptr, 8) };
        unsafe { fill_readonly_py_buffer(slf.into_any().unbind(), slice, &[8], view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_py_buffer(view) };
    }

    // Dunder operators
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl3>() {
            Ok(Self {
                inner: self.inner + other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner + Cl3::from_scalar(s),
            })
        } else {
            Err(PyValueError::new_err(
                "Addition only supported with Cl3 or float",
            ))
        }
    }

    fn __radd__(&self, other: f32) -> Self {
        Self {
            inner: self.inner + Cl3::from_scalar(other),
        }
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl3>() {
            Ok(Self {
                inner: self.inner - other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner - Cl3::from_scalar(s),
            })
        } else {
            Err(PyValueError::new_err(
                "Subtraction only supported with Cl3 or float",
            ))
        }
    }

    fn __rsub__(&self, other: f32) -> Self {
        Self {
            inner: Cl3::from_scalar(other) - self.inner,
        }
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl3>() {
            Ok(Self {
                inner: self.inner * other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner * s,
            })
        } else {
            Err(PyValueError::new_err(
                "Multiplication only supported with Cl3 or float",
            ))
        }
    }

    fn __rmul__(&self, scalar: f32) -> Self {
        Self {
            inner: self.inner * scalar,
        }
    }

    fn __xor__(&self, other: &PyCl3) -> Self {
        Self {
            inner: self.inner.wedge(&other.inner),
        }
    }

    fn __or__(&self, other: &PyCl3) -> Self {
        Self {
            inner: self.inner.left_contraction(&other.inner),
        }
    }

    fn __invert__(&self) -> Self {
        Self {
            inner: self.inner.reverse(),
        }
    }

    fn __repr__(&self) -> String {
        format!("Cl3({})", format_cl3(&self.inner.coords))
    }

    fn __str__(&self) -> String {
        format_cl3(&self.inner.coords)
    }

    fn grade(&self, k: usize) -> Self {
        Self {
            inner: self.inner.grade_projection(k),
        }
    }

    #[getter]
    fn scalar(&self) -> f32 {
        self.inner.scalar()
    }

    #[getter]
    fn x(&self) -> f32 {
        self.inner.coords[1]
    }

    #[getter]
    fn y(&self) -> f32 {
        self.inner.coords[2]
    }

    #[getter]
    fn z(&self) -> f32 {
        self.inner.coords[4]
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f32> {
        let len = 8isize;
        let norm = if idx < 0 { len + idx } else { idx };
        if norm < 0 || norm >= len {
            return Err(PyIndexError::new_err("Cl3 index out of range"));
        }
        Ok(self.inner.coords[norm as usize])
    }

    #[getter]
    fn e12(&self) -> f32 {
        self.inner.coords[3]
    }

    #[getter]
    fn e13(&self) -> f32 {
        self.inner.coords[5]
    }

    #[getter]
    fn e23(&self) -> f32 {
        self.inner.coords[6]
    }

    #[getter]
    fn e123(&self) -> f32 {
        self.inner.coords[7]
    }

    fn reverse(&self) -> Self {
        Self {
            inner: self.inner.reverse(),
        }
    }

    fn involution(&self) -> Self {
        Self {
            inner: self.inner.grade_involution(),
        }
    }

    fn conjugation(&self) -> Self {
        Self {
            inner: self.inner.conjugation(),
        }
    }

    fn dual(&self) -> PyResult<Self> {
        self.inner
            .dual()
            .map(|inner| Self { inner })
            .ok_or_else(|| PyValueError::new_err("Dual not invertible"))
    }

    fn undual(&self) -> Self {
        Self {
            inner: self.inner.undual(),
        }
    }

    fn commutator(&self, other: &PyCl3) -> Self {
        Self {
            inner: self.inner.commutator(&other.inner),
        }
    }

    fn anticommutator(&self, other: &PyCl3) -> Self {
        Self {
            inner: self.inner.anticommutator(&other.inner),
        }
    }

    fn regressive(&self, other: &PyCl3) -> PyResult<Self> {
        self.inner
            .regressive_product(&other.inner)
            .map(|inner| Self { inner })
            .ok_or_else(|| {
                PyValueError::new_err("Regressive product requires invertible pseudoscalar")
            })
    }

    fn hestenes_dot(&self, other: &PyCl3) -> Self {
        Self {
            inner: self.inner.hestenes_inner_product(&other.inner),
        }
    }

    fn inverse(&self) -> PyResult<Self> {
        self.inner
            .inverse()
            .map(|inner| Self { inner })
            .ok_or_else(|| PyValueError::new_err("Multivector is singular (det == 0)"))
    }

    fn norm(&self) -> f32 {
        self.inner.norm()
    }

    fn norm_sq(&self) -> f32 {
        self.inner.norm_sq()
    }

    fn normalize(&self) -> Self {
        Self {
            inner: self.inner.normalize(),
        }
    }

    fn sandwich(&self, x: &PyCl3) -> Self {
        Self {
            inner: self.inner.sandwich(&x.inner),
        }
    }
}

// ============================================================================
// PYO3 WRAPPER: Cl2 (2D PLANAR GEOMETRIC ALGEBRA)
// ============================================================================

#[pyclass(from_py_object, name = "Cl2")]
#[derive(Clone, Copy)]
pub struct PyCl2 {
    pub inner: Cl2,
}

#[pymethods]
impl PyCl2 {
    #[new]
    #[pyo3(signature = (coords = None))]
    fn new(coords: Option<Vec<f32>>) -> PyResult<Self> {
        let mut arr = [0.0f32; 4];
        if let Some(c) = coords {
            if c.len() > 4 {
                return Err(PyValueError::new_err(format!(
                    "Cl2 expects at most 4 coordinates, got {}",
                    c.len()
                )));
            }
            for (i, &v) in c.iter().enumerate() {
                arr[i] = v;
            }
        }
        Ok(Self {
            inner: Cl2 { coords: arr },
        })
    }

    #[classmethod]
    fn from_scalar(_cls: &Bound<'_, PyType>, s: f32) -> Self {
        Self {
            inner: Cl2::from_scalar(s),
        }
    }

    #[classmethod]
    fn vector(_cls: &Bound<'_, PyType>, x: f32, y: f32) -> Self {
        Self {
            inner: Cl2::from_vector(&[x, y]),
        }
    }

    #[classmethod]
    fn from_vector(_cls: &Bound<'_, PyType>, x: f32, y: f32) -> Self {
        Self {
            inner: Cl2::from_vector(&[x, y]),
        }
    }

    #[classmethod]
    #[pyo3(name = "e1")]
    fn cls_e1(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl2::basis(1),
        }
    }

    #[classmethod]
    #[pyo3(name = "e2")]
    fn cls_e2(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl2::basis(2),
        }
    }

    #[classmethod]
    #[allow(non_snake_case)]
    fn I(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: Cl2::pseudoscalar(),
        }
    }

    #[classmethod]
    fn from_buffer(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        buf: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let slice = extract_f32_1d(py, buf)?;
        if slice.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "Cl2 requires 4 coordinates, got {}",
                slice.len()
            )));
        }
        let coords: [f32; 4] = slice.try_into().unwrap();
        Ok(Self {
            inner: Cl2 { coords },
        })
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.inner.coords.to_vec())
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        self.inner.coords.to_vec()
    }

    fn tolist(&self) -> Vec<f32> {
        self.inner.coords.to_vec()
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.inner.coords, &[4])
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.coords.as_ptr();
        drop(borrow);
        let slice = unsafe { std::slice::from_raw_parts(ptr, 4) };
        unsafe { fill_readonly_py_buffer(slf.into_any().unbind(), slice, &[4], view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_py_buffer(view) };
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl2>() {
            Ok(Self {
                inner: self.inner + other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner + Cl2::from_scalar(s),
            })
        } else {
            Err(PyValueError::new_err(
                "Addition only supported with Cl2 or float",
            ))
        }
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl2>() {
            Ok(Self {
                inner: self.inner - other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner - Cl2::from_scalar(s),
            })
        } else {
            Err(PyValueError::new_err(
                "Subtraction only supported with Cl2 or float",
            ))
        }
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other_cl) = other.extract::<PyCl2>() {
            Ok(Self {
                inner: self.inner * other_cl.inner,
            })
        } else if let Ok(s) = other.extract::<f32>() {
            Ok(Self {
                inner: self.inner * s,
            })
        } else {
            Err(PyValueError::new_err(
                "Multiplication only supported with Cl2 or float",
            ))
        }
    }

    fn __rmul__(&self, scalar: f32) -> Self {
        Self {
            inner: self.inner * scalar,
        }
    }

    fn __xor__(&self, other: &PyCl2) -> Self {
        Self {
            inner: self.inner.wedge(&other.inner),
        }
    }

    fn __or__(&self, other: &PyCl2) -> Self {
        Self {
            inner: self.inner.left_contraction(&other.inner),
        }
    }

    fn __invert__(&self) -> Self {
        Self {
            inner: self.inner.reverse(),
        }
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __repr__(&self) -> String {
        format!("Cl2({})", format_cl2(&self.inner.coords))
    }

    fn __str__(&self) -> String {
        format_cl2(&self.inner.coords)
    }

    #[getter]
    fn scalar(&self) -> f32 {
        self.inner.scalar()
    }

    #[getter]
    fn x(&self) -> f32 {
        self.inner.coords[1]
    }

    #[getter]
    fn y(&self) -> f32 {
        self.inner.coords[2]
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f32> {
        let len = 4isize;
        let norm = if idx < 0 { len + idx } else { idx };
        if norm < 0 || norm >= len {
            return Err(PyIndexError::new_err("Cl2 index out of range"));
        }
        Ok(self.inner.coords[norm as usize])
    }

    #[getter]
    fn e12(&self) -> f32 {
        self.inner.coords[3]
    }

    fn norm(&self) -> f32 {
        self.inner.norm()
    }

    fn norm_sq(&self) -> f32 {
        self.inner.norm_sq()
    }

    fn dual(&self) -> PyResult<Self> {
        self.inner
            .dual()
            .map(|inner| Self { inner })
            .ok_or_else(|| PyValueError::new_err("Dual not invertible"))
    }

    fn inverse(&self) -> PyResult<Self> {
        self.inner
            .inverse()
            .map(|inner| Self { inner })
            .ok_or_else(|| PyValueError::new_err("Multivector is singular"))
    }
}

// ============================================================================
// PYO3 WRAPPER: 3D PROJECTIVE GEOMETRIC ALGEBRA (PGA)
// ============================================================================

#[pyclass(from_py_object, name = "PgaMotor")]
#[derive(Clone)]
pub struct PyPgaMotor {
    pub inner: Box<PgaMotor>,
}

#[pymethods]
impl PyPgaMotor {
    #[new]
    #[pyo3(signature = (translation = [0.0, 0.0, 0.0], rotation_axis = [0.0, 0.0, 1.0], angle_rad = 0.0))]
    fn new(translation: [f32; 3], rotation_axis: [f32; 3], angle_rad: f32) -> Self {
        Self {
            inner: Box::new(PgaMotor::from_rotation_translation(
                &rotation_axis,
                angle_rad,
                &translation,
            )),
        }
    }

    #[getter]
    fn s(&self) -> f32 {
        self.inner.s
    }
    #[getter]
    fn b23(&self) -> f32 {
        self.inner.b23
    }
    #[getter]
    fn b31(&self) -> f32 {
        self.inner.b31
    }
    #[getter]
    fn b12(&self) -> f32 {
        self.inner.b12
    }
    #[getter]
    fn d01(&self) -> f32 {
        self.inner.d01
    }
    #[getter]
    fn d02(&self) -> f32 {
        self.inner.d02
    }
    #[getter]
    fn d03(&self) -> f32 {
        self.inner.d03
    }
    #[getter]
    fn e0123(&self) -> f32 {
        self.inner.e0123
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![
            self.inner.s,
            self.inner.b23,
            self.inner.b31,
            self.inner.b12,
            self.inner.d01,
            self.inner.d02,
            self.inner.d03,
            self.inner.e0123,
        ]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn transform_point(&self, pt: [f32; 3]) -> [f32; 3] {
        let p = PgaPoint::new(pt[0], pt[1], pt[2]);
        let transformed = self.inner.transform_point(&p);
        transformed.to_euclidean()
    }

    fn sclerp(&self, other: &PyPgaMotor, t: f32) -> Self {
        Self {
            inner: Box::new(self.inner.sclerp(&other.inner, t)),
        }
    }

    fn inverse(&self) -> Self {
        Self {
            inner: Box::new(self.inner.inverse()),
        }
    }

    /// Extracts the invariant Plücker screw axis parameters `(point_on_axis, direction, angle_rad, pitch)`
    /// of this SE(3) motor according to Chasles' Theorem.
    fn screw_parameters(&self) -> ([f32; 3], [f32; 3], f32, f32) {
        let m = self.inner.normalized();
        let half_ang = m.s.clamp(-1.0, 1.0).acos();
        let sin_half = half_ang.sin();
        if sin_half.abs() < 1e-6 {
            let tx = -2.0 * m.d01;
            let ty = -2.0 * m.d02;
            let tz = -2.0 * m.d03;
            let d = (tx * tx + ty * ty + tz * tz).sqrt();
            let dir = if d > 1e-6 {
                [tx / d, ty / d, tz / d]
            } else {
                [0.0, 0.0, 1.0]
            };
            ([0.0, 0.0, 0.0], dir, 0.0, d)
        } else {
            let inv_sin = 1.0 / sin_half;
            let vx = -m.b23 * inv_sin;
            let vy = -m.b31 * inv_sin;
            let vz = -m.b12 * inv_sin;
            let half_d = m.e0123 * inv_sin;
            let cos_half = m.s;
            let mx = (-m.d01 - half_d * cos_half * vx) * inv_sin;
            let my = (-m.d02 - half_d * cos_half * vy) * inv_sin;
            let mz = (-m.d03 - half_d * cos_half * vz) * inv_sin;
            let line = PgaLine::from_direction_and_moment([vx, vy, vz], [mx, my, mz]);
            let p0 = line.closest_point_to_origin().to_euclidean();
            let angle = 2.0 * half_ang;
            let pitch = if angle.abs() > 1e-6 {
                (2.0 * half_d) / angle
            } else {
                0.0
            };
            (p0, [vx, vy, vz], angle, pitch)
        }
    }

    fn __mul__(&self, other: &PyPgaMotor) -> Self {
        Self {
            inner: Box::new(self.inner.geometric_product(&other.inner)),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PgaMotor(s={:.4}, b23={:.4}, b31={:.4}, b12={:.4}, d01={:.4}, d02={:.4}, d03={:.4}, e0123={:.4})",
            self.inner.s,
            self.inner.b23,
            self.inner.b31,
            self.inner.b12,
            self.inner.d01,
            self.inner.d02,
            self.inner.d03,
            self.inner.e0123
        )
    }
}

// ============================================================================
// PYO3 WRAPPER: 3D CONFORMAL GEOMETRIC ALGEBRA (CGA)
// ============================================================================

#[pyclass(from_py_object, name = "CgaPoint")]
#[derive(Clone)]
pub struct PyCgaPoint {
    pub inner: Box<CgaPoint>,
}

#[pymethods]
impl PyCgaPoint {
    #[new]
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self {
            inner: Box::new(CgaPoint::point(x, y, z)),
        }
    }

    fn distance(&self, other: &PyCgaPoint) -> f32 {
        self.inner.distance(&other.inner)
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_euclidean(&self) -> [f32; 3] {
        self.inner.to_euclidean()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![
            self.inner.x,
            self.inner.y,
            self.inner.z,
            self.inner.no,
            self.inner.ni,
        ]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.inner.to_euclidean();
        format!("CgaPoint(x={:.3}, y={:.3}, z={:.3})", x, y, z)
    }
}

#[pyclass(from_py_object, name = "CgaSphere")]
#[derive(Clone)]
pub struct PyCgaSphere {
    pub inner: Box<CgaSphere>,
}

#[pymethods]
impl PyCgaSphere {
    #[new]
    fn new(cx: f32, cy: f32, cz: f32, radius: f32) -> PyResult<Self> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(PyValueError::new_err(format!(
                "Sphere radius must be finite and non-negative, got {}",
                radius
            )));
        }
        Ok(Self {
            inner: Box::new(CgaSphere::sphere(cx, cy, cz, radius)),
        })
    }

    #[getter]
    fn radius(&self) -> Option<f32> {
        self.inner.sphere_radius()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![
            self.inner.x,
            self.inner.y,
            self.inner.z,
            self.inner.no,
            self.inner.ni,
        ]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn invert_in_sphere(&self, py: Python<'_>, pt: &Bound<'_, PyAny>) -> PyResult<PyCgaPoint> {
        let p = if let Ok(cp) = pt.extract::<PyRef<'_, PyCgaPoint>>() {
            *cp.inner
        } else {
            let coords = extract_f32_1d(py, pt)?;
            if coords.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected CgaPoint or 3-element coordinate sequence, got length {}",
                    coords.len()
                )));
            }
            CgaPoint::point(coords[0], coords[1], coords[2])
        };
        Ok(PyCgaPoint {
            inner: Box::new(p.invert_in_sphere(&self.inner)),
        })
    }

    fn __repr__(&self) -> String {
        let [cx, cy, cz] = self.inner.to_euclidean();
        let r = self.inner.sphere_radius().unwrap_or(0.0);
        format!(
            "CgaSphere(center=[{:.3}, {:.3}, {:.3}], radius={:.3})",
            cx, cy, cz, r
        )
    }
}

#[pyclass(from_py_object, name = "CgaCircle")]
#[derive(Clone)]
pub struct PyCgaCircle {
    pub inner: Box<CgaCircle>,
}

#[pymethods]
impl PyCgaCircle {
    #[new]
    fn new(center: [f32; 3], normal: [f32; 3], radius: f32) -> Self {
        Self {
            inner: Box::new(CgaCircle::new(center, normal, radius)),
        }
    }

    #[classmethod]
    fn from_sphere_plane(
        _cls: &Bound<'_, PyType>,
        sphere: &PyCgaSphere,
        plane_normal: [f32; 3],
        plane_d: f32,
    ) -> PyResult<Self> {
        let plane =
            crate::cga::CgaPlane::plane(plane_normal[0], plane_normal[1], plane_normal[2], plane_d);
        CgaCircle::from_sphere_plane_intersection(&sphere.inner, &plane)
            .map(|inner| Self {
                inner: Box::new(inner),
            })
            .ok_or_else(|| {
                PyValueError::new_err("Sphere and Plane do not intersect in a real circle")
            })
    }

    #[getter]
    fn center(&self) -> [f32; 3] {
        self.inner.center
    }
    #[getter]
    fn normal(&self) -> [f32; 3] {
        self.inner.normal
    }
    #[getter]
    fn radius(&self) -> f32 {
        self.inner.radius
    }
    #[getter]
    fn area(&self) -> f32 {
        self.inner.area()
    }
    #[getter]
    fn circumference(&self) -> f32 {
        self.inner.circumference()
    }

    fn __repr__(&self) -> String {
        format!(
            "CgaCircle(center={:?}, normal={:?}, radius={:.3})",
            self.inner.center, self.inner.normal, self.inner.radius
        )
    }
}

fn validate_conformal_axis(axis: [f32; 3]) -> PyResult<()> {
    let norm_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(PyValueError::new_err(format!(
            "Rotation axis must be finite and non-zero, got {:?}",
            axis
        )));
    }
    Ok(())
}

fn validate_dilation_factor(dilation_factor: f32) -> PyResult<()> {
    if !dilation_factor.is_finite() || dilation_factor <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "dilation_factor must be finite and strictly positive, got {}",
            dilation_factor
        )));
    }
    Ok(())
}

#[pyclass(from_py_object, name = "CgaConformalMotor")]
#[derive(Clone, Copy)]
pub struct PyCgaConformalMotor {
    pub inner: CgaConformalMotor,
}

#[pymethods]
impl PyCgaConformalMotor {
    #[new]
    #[pyo3(signature = (translation = [0.0, 0.0, 0.0], rotation_axis = [0.0, 0.0, 1.0], rotation_angle_rad = 0.0, dilation_factor = 1.0))]
    fn new(
        translation: [f32; 3],
        rotation_axis: [f32; 3],
        rotation_angle_rad: f32,
        dilation_factor: f32,
    ) -> PyResult<Self> {
        validate_conformal_axis(rotation_axis)?;
        validate_dilation_factor(dilation_factor)?;
        Ok(Self {
            inner: CgaConformalMotor::new(
                rotation_axis,
                rotation_angle_rad,
                translation,
                dilation_factor,
            ),
        })
    }

    #[classmethod]
    fn from_translation(_cls: &Bound<'_, PyType>, dx: f32, dy: f32, dz: f32) -> Self {
        Self {
            inner: CgaConformalMotor::from_translation(dx, dy, dz),
        }
    }

    #[classmethod]
    fn from_rotation(_cls: &Bound<'_, PyType>, axis: [f32; 3], angle_rad: f32) -> PyResult<Self> {
        validate_conformal_axis(axis)?;
        Ok(Self {
            inner: CgaConformalMotor::from_rotation(axis, angle_rad),
        })
    }

    #[classmethod]
    fn from_dilation(_cls: &Bound<'_, PyType>, lambda: f32) -> PyResult<Self> {
        validate_dilation_factor(lambda)?;
        Ok(Self {
            inner: CgaConformalMotor::from_dilation(lambda),
        })
    }

    fn transform_point(&self, py: Python<'_>, pt: &Bound<'_, PyAny>) -> PyResult<PyCgaPoint> {
        let p = if let Ok(cp) = pt.extract::<PyRef<'_, PyCgaPoint>>() {
            *cp.inner
        } else {
            let coords = extract_f32_1d(py, pt)?;
            if coords.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected CgaPoint or 3-element coordinate sequence, got length {}",
                    coords.len()
                )));
            }
            CgaPoint::point(coords[0], coords[1], coords[2])
        };
        Ok(PyCgaPoint {
            inner: Box::new(self.inner.transform_point(&p)),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CgaConformalMotor(trans={:?}, rot_axis={:?}, theta={:.3}, dilation={:.3})",
            self.inner.translation,
            self.inner.rotation_axis,
            self.inner.rotation_angle_rad,
            self.inner.dilation_factor
        )
    }
}

// ============================================================================
// PYO3 WRAPPER: 4D SPACETIME ALGEBRA (STA) & LOUNESTO SPINORS
// ============================================================================

#[pyclass(from_py_object, name = "StaVector")]
#[derive(Clone, Copy)]
pub struct PyStaVector {
    pub inner: StaVector,
}

#[pymethods]
impl PyStaVector {
    #[new]
    fn new(ct: f32, x: f32, y: f32, z: f32) -> Self {
        Self {
            inner: StaVector::new(ct, x, y, z),
        }
    }

    #[getter]
    fn ct(&self) -> f32 {
        self.inner.ct
    }
    #[getter]
    fn x(&self) -> f32 {
        self.inner.x
    }
    #[getter]
    fn y(&self) -> f32 {
        self.inner.y
    }
    #[getter]
    fn z(&self) -> f32 {
        self.inner.z
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![self.inner.ct, self.inner.x, self.inner.y, self.inner.z]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn interval_sq(&self) -> f32 {
        self.inner.interval_sq()
    }
    fn is_timelike(&self) -> bool {
        self.inner.is_timelike()
    }
    fn is_spacelike(&self) -> bool {
        self.inner.is_spacelike()
    }
    fn is_lightlike(&self) -> bool {
        self.inner.is_lightlike()
    }
    fn proper_time(&self) -> Option<f32> {
        self.inner.proper_time()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaVector(ct={:.3}, x={:.3}, y={:.3}, z={:.3})",
            self.inner.ct, self.inner.x, self.inner.y, self.inner.z
        )
    }
}

#[pyclass(from_py_object, name = "StaSpinor")]
#[derive(Clone)]
pub struct PyStaSpinor {
    pub inner: Box<StaSpinor>,
}

#[pymethods]
impl PyStaSpinor {
    #[new]
    #[pyo3(signature = (scalar = 0.0, ex = 0.0, ey = 0.0, ez = 0.0, bx = 0.0, by = 0.0, bz = 0.0, pseudoscalar = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        scalar: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        bx: f32,
        by: f32,
        bz: f32,
        pseudoscalar: f32,
    ) -> Self {
        Self {
            inner: Box::new(StaSpinor::new(scalar, ex, ey, ez, bx, by, bz, pseudoscalar)),
        }
    }

    #[pyo3(signature = (tol = None))]
    fn lounesto_class(&self, tol: Option<f32>) -> String {
        let t = tol.unwrap_or(1e-4);
        match self.inner.lounesto_class(t) {
            LounestoClass::Class1DiracGeneral => "Class1_DiracGeneral".to_string(),
            LounestoClass::Class2DiracElectron => "Class2_DiracElectron".to_string(),
            LounestoClass::Class3DiracPseudoscalar => "Class3_DiracPseudoscalar".to_string(),
            LounestoClass::Class4FlagDipole => "Class4_FlagDipole".to_string(),
            LounestoClass::Class5MajoranaFlagPole => "Class5_MajoranaFlagPole".to_string(),
            LounestoClass::Class6WeylDipole => "Class6_WeylDipole".to_string(),
        }
    }

    fn bilinear_covariants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let cov = self.inner.bilinear_covariants();
        let dict = PyDict::new(py);
        dict.set_item("sigma", cov.sigma)?;
        dict.set_item("omega", cov.omega)?;
        dict.set_item("j", [cov.j.ct, cov.j.x, cov.j.y, cov.j.z])?;
        dict.set_item(
            "s",
            [cov.s.ex, cov.s.ey, cov.s.ez, cov.s.bx, cov.s.by, cov.s.bz],
        )?;
        dict.set_item("k", [cov.k.ct, cov.k.x, cov.k.y, cov.k.z])?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "StaSpinor(scalar={:.3}, ex={:.3}, ey={:.3}, ez={:.3}, bx={:.3}, by={:.3}, bz={:.3}, p={:.3})",
            self.inner.scalar,
            self.inner.ex,
            self.inner.ey,
            self.inner.ez,
            self.inner.bx,
            self.inner.by,
            self.inner.bz,
            self.inner.pseudoscalar
        )
    }
}

// ============================================================================
// PYO3 WRAPPER: VERSORS & CLIFFORD 3-BIT QUANTIZATION
// ============================================================================

/// Python wrapper for Dyadic Walsh-Hadamard Versor with Rademacher scrambling.
#[pyclass(name = "DyadicWalshVersor")]
pub struct PyDyadicWalshVersor {
    inner: DyadicWalshVersor,
}

#[pymethods]
impl PyDyadicWalshVersor {
    #[new]
    #[pyo3(signature = (dim, seed = 0x5645_5253_4F52_4331))]
    fn new(dim: usize, seed: u64) -> PyResult<Self> {
        if dim == 0 || !dim.is_multiple_of(64) {
            return Err(PyValueError::new_err(format!(
                "Dimension {} must be a positive multiple of 64",
                dim
            )));
        }
        Ok(Self {
            inner: DyadicWalshVersor::new(dim, seed),
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dimension()
    }

    /// Applies isotropic randomized Hadamard rotation to a 1D float32 buffer in `O(N log N)`.
    #[pyo3(signature = (x))]
    fn apply(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferF32> {
        let mut buf = extract_f32_1d(py, x)?;
        if buf.len() != self.inner.dimension() {
            return Err(PyValueError::new_err(format!(
                "Dimension mismatch: expected {}, got {}",
                self.inner.dimension(),
                buf.len()
            )));
        }

        self.inner.apply_in_place(&mut buf);
        Ok(VersorBufferF32::from_vec_1d(buf))
    }

    /// Inverts the randomized Hadamard rotation.
    fn invert(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferF32> {
        let mut buf = extract_f32_1d(py, x)?;
        if buf.len() != self.inner.dimension() {
            return Err(PyValueError::new_err(format!(
                "Dimension mismatch: expected {}, got {}",
                self.inner.dimension(),
                buf.len()
            )));
        }

        self.inner.invert_in_place(&mut buf);
        Ok(VersorBufferF32::from_vec_1d(buf))
    }
}

/// Python wrapper for Clifford 3-bit CacheLine64 Quantized Tensor with cached rotation versor.
#[pyclass(name = "Clifford3BitTensor")]
pub struct PyClifford3BitTensor {
    inner: Clifford3BitTensor,
    versor: DyadicWalshVersor,
    seed: u64,
}

#[pymethods]
impl PyClifford3BitTensor {
    /// Compiles a 2D float32 buffer (PEP 3118 or nested sequence) into Clifford 3-bit representation.
    #[classmethod]
    #[pyo3(signature = (weights, seed = 0x5645_5253_4F52_4331))]
    fn from_buffer(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        seed: u64,
    ) -> PyResult<Self> {
        let (flat, rows, cols) = extract_f32_2d(py, weights)?;
        if cols == 0 || !cols.is_multiple_of(128) {
            return Err(PyValueError::new_err(format!(
                "Column count {} must be a positive multiple of 128 (Clifford3BitCacheLine64)",
                cols
            )));
        }

        let versor = DyadicWalshVersor::new(cols, seed);
        let tensor = Clifford3BitTensor::compile_aot(&flat, rows, cols, &versor);

        Ok(Self {
            inner: tensor,
            versor,
            seed,
        })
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
    fn seed(&self) -> u64 {
        self.seed
    }

    #[getter]
    fn bytes_per_row(&self) -> usize {
        (self.inner.cols / 128) * std::mem::size_of::<Clifford3BitCacheLine64>()
    }

    #[getter]
    fn effective_bpw(&self) -> f32 {
        let total_bits =
            self.inner.cache_lines.len() * std::mem::size_of::<Clifford3BitCacheLine64>() * 8;
        let total_weights = self.inner.rows * self.inner.cols;
        if total_weights > 0 {
            total_bits as f32 / total_weights as f32
        } else {
            0.0
        }
    }

    #[pyo3(signature = (x))]
    fn matvec(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferF32> {
        let slice = extract_f32_1d(py, x)?;
        if slice.len() != self.inner.cols {
            return Err(PyValueError::new_err(format!(
                "Dimension mismatch: matrix has {} cols, vector has {}",
                self.inner.cols,
                slice.len()
            )));
        }

        let mut out = vec![0.0f32; self.inner.rows];
        self.inner.matvec(&slice, &mut out, &self.versor);
        Ok(VersorBufferF32::from_vec_1d(out))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = Clifford3BitCacheLine64::slice_to_le_bytes(&self.inner.cache_lines);
        PyBytes::new(py, &bytes)
    }
}

/// Returns the 240 minimal roots of the E8 lattice as a `(240, 8)` `VersorBufferF32`.
#[pyfunction]
pub fn get_e8_roots() -> PyResult<VersorBufferF32> {
    let roots = E8Lattice::generate_240_roots();
    let mut data = Vec::with_capacity(240 * 8);
    for r in &roots {
        data.extend_from_slice(r);
    }
    VersorBufferF32::from_vec_2d(data, 240, 8)
}

/// Returns the 8 Lloyd-Max 3-bit centroids (`+` and `-` levels) as an `(8,)` `VersorBufferF32`.
#[pyfunction]
pub fn get_lloyd_max_3bit_centroids() -> VersorBufferF32 {
    let centroids = vec![
        LLOYD_MAX_3BIT_CENTROIDS[0],
        LLOYD_MAX_3BIT_CENTROIDS[1],
        LLOYD_MAX_3BIT_CENTROIDS[2],
        LLOYD_MAX_3BIT_CENTROIDS[3],
        -LLOYD_MAX_3BIT_CENTROIDS[0],
        -LLOYD_MAX_3BIT_CENTROIDS[1],
        -LLOYD_MAX_3BIT_CENTROIDS[2],
        -LLOYD_MAX_3BIT_CENTROIDS[3],
    ];
    VersorBufferF32::from_vec_1d(centroids)
}

/// Fast Walsh-Hadamard Transform directly on a 1D float32 buffer in `O(N log N)`.
#[pyfunction]
pub fn fwht(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferF32> {
    let mut data = extract_f32_1d(py, x)?;
    if !data.len().is_power_of_two() {
        return Err(PyValueError::new_err(format!(
            "FWHT requires length to be a power of 2, got {}",
            data.len()
        )));
    }
    DyadicWalshVersor::fwht_in_place(&mut data);
    Ok(VersorBufferF32::from_vec_1d(data))
}

/// Python wrapper for Conformal Hyperbolic Poincaré Ball Point (B^d).
#[pyclass(from_py_object, name = "PoincarePoint")]
#[derive(Clone)]
pub struct PyPoincarePoint {
    pub inner: PoincarePoint,
}

#[pymethods]
impl PyPoincarePoint {
    #[new]
    fn new(coords: Vec<f32>) -> Self {
        Self {
            inner: PoincarePoint::new(coords),
        }
    }

    #[getter]
    fn coords(&self) -> Vec<f32> {
        self.inner.coords.clone()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        self.inner.coords.clone()
    }

    fn tolist(&self) -> Vec<f32> {
        self.inner.coords.clone()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.inner.coords.clone())
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.inner.coords, &[self.inner.coords.len()])
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.coords.as_ptr();
        let len = borrow.inner.coords.len();
        drop(borrow);
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        unsafe { fill_readonly_py_buffer(slf.into_any().unbind(), slice, &[len], view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_py_buffer(view) };
    }

    fn norm(&self) -> f32 {
        self.inner.norm()
    }

    fn lambda_factor(&self) -> f32 {
        self.inner.lambda()
    }

    fn geodesic_distance(&self, other: &PyPoincarePoint) -> PyResult<f32> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err(
                "Dimension mismatch in geodesic_distance",
            ));
        }
        Ok(self.inner.geodesic_distance(&other.inner))
    }

    fn mobius_add(&self, other: &PyPoincarePoint) -> PyResult<Self> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err("Dimension mismatch in mobius_add"));
        }
        Ok(Self {
            inner: self.inner.mobius_add(&other.inner),
        })
    }

    fn to_klein(&self) -> Vec<f32> {
        self.inner.to_klein()
    }

    #[classmethod]
    fn from_klein(_cls: &Bound<'_, PyType>, k: Vec<f32>) -> Self {
        Self {
            inner: PoincarePoint::from_klein(&k),
        }
    }

    #[classmethod]
    fn einstein_midpoint(
        _cls: &Bound<'_, PyType>,
        points: Vec<PyPoincarePoint>,
        weights: Vec<f32>,
    ) -> PyResult<Self> {
        if points.len() != weights.len() {
            return Err(PyValueError::new_err("Points and weights length mismatch"));
        }
        let inner_pts: Vec<PoincarePoint> = points.into_iter().map(|p| p.inner).collect();
        Ok(Self {
            inner: PoincarePoint::einstein_midpoint(&inner_pts, &weights),
        })
    }

    /// Samples `num_steps` points along the exact hyperbolic geodesic connecting `self` and `other`
    /// via projective interpolation in the Beltrami-Klein model mapped back to the conformal Poincaré ball.
    fn geodesic_arc(&self, other: &PyPoincarePoint, num_steps: usize) -> PyResult<Vec<Vec<f32>>> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err("Dimension mismatch in geodesic_arc"));
        }
        let k0 = self.inner.to_klein();
        let k1 = other.inner.to_klein();
        let steps = num_steps.max(2);
        let mut arc = Vec::with_capacity(steps);
        for i in 0..steps {
            let t = (i as f32) / ((steps - 1) as f32);
            let kt: Vec<f32> = k0
                .iter()
                .zip(k1.iter())
                .map(|(&a, &b)| a * (1.0 - t) + b * t)
                .collect();
            let pt = PoincarePoint::from_klein(&kt);
            arc.push(pt.coords);
        }
        Ok(arc)
    }

    fn __repr__(&self) -> String {
        format!("PoincarePoint(coords={:?})", self.inner.coords)
    }
}

// ============================================================================
// PYO3 WRAPPERS: PGA GEOMETRIC ENTITIES (POINT, PLANE, LINE)
// ============================================================================

/// Python wrapper for 3D PGA point (tri-vector).
#[pyclass(from_py_object, name = "PgaPoint")]
#[derive(Clone, Copy)]
pub struct PyPgaPoint {
    pub inner: PgaPoint,
    coords_xyz: [f32; 3],
}

impl PyPgaPoint {
    fn from_inner(inner: PgaPoint) -> Self {
        let [x, y, z] = inner.to_euclidean();
        Self {
            inner,
            coords_xyz: [x, y, z],
        }
    }
}

#[pymethods]
impl PyPgaPoint {
    #[new]
    #[pyo3(signature = (x = 0.0, y = 0.0, z = 0.0))]
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self::from_inner(PgaPoint::new(x, y, z))
    }

    #[classmethod]
    fn origin(_cls: &Bound<'_, PyType>) -> Self {
        Self::from_inner(PgaPoint::origin())
    }

    #[getter]
    fn x(&self) -> f32 {
        self.inner.x
    }
    #[getter]
    fn y(&self) -> f32 {
        self.inner.y
    }
    #[getter]
    fn z(&self) -> f32 {
        self.inner.z
    }
    #[getter]
    fn w(&self) -> f32 {
        self.inner.w
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_tuple(&self) -> (f32, f32, f32) {
        (self.inner.x, self.inner.y, self.inner.z)
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        self.coords_xyz.to_vec()
    }

    fn tolist(&self) -> Vec<f32> {
        self.coords_xyz.to_vec()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.coords_xyz.to_vec())
    }

    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        build_array_interface(py, &self.coords_xyz, &[3])
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let ptr = borrow.coords_xyz.as_ptr();
        drop(borrow);
        let slice = unsafe { std::slice::from_raw_parts(ptr, 3) };
        unsafe { fill_readonly_py_buffer(slf.into_any().unbind(), slice, &[3], view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_py_buffer(view) };
    }

    fn __repr__(&self) -> String {
        format!(
            "PgaPoint(x={:.3}, y={:.3}, z={:.3})",
            self.inner.x, self.inner.y, self.inner.z
        )
    }
}

/// Python wrapper for 3D PGA plane (1-vector: `a*e1 + b*e2 + c*e3 + d*e0`).
#[pyclass(from_py_object, name = "PgaPlane")]
#[derive(Clone, Copy)]
pub struct PyPgaPlane {
    pub inner: PgaPlane,
}

#[pymethods]
impl PyPgaPlane {
    #[new]
    fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
        Self {
            inner: PgaPlane::new(a, b, c, d),
        }
    }

    #[getter]
    fn a(&self) -> f32 {
        self.inner.a
    }
    #[getter]
    fn b(&self) -> f32 {
        self.inner.b
    }
    #[getter]
    fn c(&self) -> f32 {
        self.inner.c
    }
    #[getter]
    fn d(&self) -> f32 {
        self.inner.d
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![self.inner.a, self.inner.b, self.inner.c, self.inner.d]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn distance_to_point(&self, p: &PyPgaPoint) -> f32 {
        self.inner.distance_to_point(&p.inner)
    }

    fn reflect_point(&self, p: &PyPgaPoint) -> PyPgaPoint {
        PyPgaPoint::from_inner(self.inner.reflect_point(&p.inner))
    }

    fn __repr__(&self) -> String {
        format!(
            "PgaPlane({:.3}*x + {:.3}*y + {:.3}*z + {:.3} = 0)",
            self.inner.a, self.inner.b, self.inner.c, self.inner.d
        )
    }
}

/// Python wrapper for 3D PGA line (bi-vector / Plücker coordinates).
#[pyclass(from_py_object, name = "PgaLine")]
#[derive(Clone)]
pub struct PyPgaLine {
    pub inner: Box<PgaLine>,
}

#[pymethods]
impl PyPgaLine {
    #[new]
    fn new(vx: f32, vy: f32, vz: f32, mx: f32, my: f32, mz: f32) -> Self {
        Self {
            inner: Box::new(PgaLine::new(vx, vy, vz, mx, my, mz)),
        }
    }

    #[classmethod]
    fn from_points(_cls: &Bound<'_, PyType>, p1: &PyPgaPoint, p2: &PyPgaPoint) -> Self {
        Self {
            inner: Box::new(p1.inner.join(&p2.inner)),
        }
    }

    fn distance_to_point(&self, p: &PyPgaPoint) -> f32 {
        self.inner.distance_to_point(&p.inner)
    }

    fn project_point(&self, p: &PyPgaPoint) -> PyPgaPoint {
        PyPgaPoint::from_inner(self.inner.project_point(&p.inner))
    }

    fn __repr__(&self) -> String {
        format!(
            "PgaLine(dir=[{:.3}, {:.3}, {:.3}], mom=[{:.3}, {:.3}, {:.3}])",
            self.inner.vx,
            self.inner.vy,
            self.inner.vz,
            self.inner.mx,
            self.inner.my,
            self.inner.mz
        )
    }
}

// ============================================================================
// PYO3 WRAPPERS: QUATERNIONS & DUAL QUATERNIONS
// ============================================================================

/// Python wrapper for Hamilton Quaternions (H).
#[pyclass(from_py_object, name = "Quaternion")]
#[derive(Clone, Copy)]
pub struct PyQuaternion {
    pub inner: Quaternion,
}

#[pymethods]
impl PyQuaternion {
    #[new]
    #[pyo3(signature = (w = 1.0, x = 0.0, y = 0.0, z = 0.0))]
    fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Self {
            inner: Quaternion::new(w, x, y, z),
        }
    }

    #[classmethod]
    fn from_axis_angle(_cls: &Bound<'_, PyType>, axis: [f32; 3], angle_rad: f32) -> Self {
        Self {
            inner: Quaternion::from_axis_angle(&axis, angle_rad),
        }
    }

    #[getter]
    fn w(&self) -> f32 {
        self.inner.w
    }
    #[getter]
    fn x(&self) -> f32 {
        self.inner.x
    }
    #[getter]
    fn y(&self) -> f32 {
        self.inner.y
    }
    #[getter]
    fn z(&self) -> f32 {
        self.inner.z
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f32> {
        vec![self.inner.w, self.inner.x, self.inner.y, self.inner.z]
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_buffer(&self) -> VersorBufferF32 {
        VersorBufferF32::from_vec_1d(self.to_list())
    }

    fn rotate_vector(&self, v: [f32; 3]) -> [f32; 3] {
        self.inner.rotate_vector3(&v)
    }

    fn slerp(&self, other: &PyQuaternion, t: f32) -> Self {
        Self {
            inner: Quaternion::slerp(self.inner, other.inner, t),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Quaternion(w={:.4}, x={:.4}, y={:.4}, z={:.4})",
            self.inner.w, self.inner.x, self.inner.y, self.inner.z
        )
    }
}

/// Python wrapper for Dual Quaternions (`H (x) D ~= Cl+(3, 0, 1)`).
#[pyclass(from_py_object, name = "DualQuaternion")]
#[derive(Clone)]
pub struct PyDualQuaternion {
    pub inner: Box<DualQuaternion>,
}

#[pymethods]
impl PyDualQuaternion {
    #[new]
    fn new(real: &PyQuaternion, dual: &PyQuaternion) -> Self {
        Self {
            inner: Box::new(DualQuaternion::new(real.inner, dual.inner)),
        }
    }

    #[classmethod]
    fn from_rotation_translation(
        _cls: &Bound<'_, PyType>,
        rot: &PyQuaternion,
        trans: [f32; 3],
    ) -> Self {
        Self {
            inner: Box::new(DualQuaternion::from_rotation_translation(
                &rot.inner, &trans,
            )),
        }
    }

    #[getter]
    fn real(&self) -> PyQuaternion {
        PyQuaternion {
            inner: self.inner.real,
        }
    }
    #[getter]
    fn dual(&self) -> PyQuaternion {
        PyQuaternion {
            inner: self.inner.dual,
        }
    }

    fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        self.inner.transform_point(&p)
    }

    fn sclerp(&self, other: &PyDualQuaternion, t: f32) -> Self {
        Self {
            inner: Box::new(self.inner.sclerp(&other.inner, t)),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "DualQuaternion(real=({:.3}, {:.3}, {:.3}, {:.3}), dual=({:.3}, {:.3}, {:.3}, {:.3}))",
            self.inner.real.w,
            self.inner.real.x,
            self.inner.real.y,
            self.inner.real.z,
            self.inner.dual.w,
            self.inner.dual.x,
            self.inner.dual.y,
            self.inner.dual.z
        )
    }
}

/// Python wrapper for double-precision conformal hyperbolic Poincaré Ball Point (B^d).
#[pyclass(from_py_object, name = "PoincarePoint64")]
#[derive(Clone)]
pub struct PyPoincarePoint64 {
    pub inner: PoincarePoint64,
}

#[pymethods]
impl PyPoincarePoint64 {
    #[new]
    fn new(coords: Vec<f64>) -> Self {
        Self {
            inner: PoincarePoint64::new(coords),
        }
    }

    #[classmethod]
    fn origin(_cls: &Bound<'_, PyType>, dim: usize) -> Self {
        Self {
            inner: PoincarePoint64::origin(dim),
        }
    }

    #[getter]
    fn coords(&self) -> Vec<f64> {
        self.inner.coords.clone()
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn norm(&self) -> f64 {
        self.inner.norm()
    }

    fn norm_sq(&self) -> f64 {
        self.inner.norm_sq()
    }

    fn lambda_factor(&self) -> f64 {
        self.inner.lambda()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_list(&self) -> Vec<f64> {
        self.inner.coords.clone()
    }

    fn to_klein(&self) -> Vec<f64> {
        self.inner.to_klein()
    }

    #[classmethod]
    fn from_klein(_cls: &Bound<'_, PyType>, k: Vec<f64>) -> Self {
        Self {
            inner: PoincarePoint64::from_klein(&k),
        }
    }

    fn geodesic_distance(&self, other: &PyPoincarePoint64) -> PyResult<f64> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err(
                "Dimension mismatch in geodesic_distance",
            ));
        }
        Ok(self.inner.geodesic_distance(&other.inner))
    }

    fn mobius_add(&self, other: &PyPoincarePoint64) -> PyResult<Self> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err("Dimension mismatch in mobius_add"));
        }
        Ok(Self {
            inner: self.inner.mobius_add(&other.inner),
        })
    }

    #[classmethod]
    fn einstein_midpoint(
        _cls: &Bound<'_, PyType>,
        points: Vec<PyPoincarePoint64>,
        weights: Vec<f64>,
    ) -> PyResult<Self> {
        if points.len() != weights.len() {
            return Err(PyValueError::new_err("Points and weights length mismatch"));
        }
        let inner_pts: Vec<PoincarePoint64> = points.into_iter().map(|p| p.inner).collect();
        Ok(Self {
            inner: PoincarePoint64::einstein_midpoint(&inner_pts, &weights),
        })
    }

    #[classmethod]
    fn exp_map_zero(_cls: &Bound<'_, PyType>, tangent: Vec<f64>) -> Self {
        Self {
            inner: PoincarePoint64::exp_map_zero(&tangent),
        }
    }

    fn log_map_zero(&self) -> Vec<f64> {
        self.inner.log_map_zero()
    }

    fn log_map(&self, other: &PyPoincarePoint64) -> PyResult<Vec<f64>> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err("Dimension mismatch in log_map"));
        }
        Ok(self.inner.log_map(&other.inner))
    }

    fn exp_map(&self, tangent: Vec<f64>) -> PyResult<Self> {
        if self.inner.dim() != tangent.len() {
            return Err(PyValueError::new_err("Dimension mismatch in exp_map"));
        }
        Ok(Self {
            inner: self.inner.exp_map(&tangent),
        })
    }

    fn geodesic_arc(&self, other: &PyPoincarePoint64, num_steps: usize) -> PyResult<Vec<Self>> {
        if self.inner.dim() != other.inner.dim() {
            return Err(PyValueError::new_err("Dimension mismatch in geodesic_arc"));
        }
        Ok(self
            .inner
            .geodesic_arc(&other.inner, num_steps)
            .into_iter()
            .map(|inner| Self { inner })
            .collect())
    }

    #[classmethod]
    #[pyo3(signature = (points, weights, tol = 1e-12, max_iter = 32))]
    fn karcher_mean(
        _cls: &Bound<'_, PyType>,
        points: Vec<PyPoincarePoint64>,
        weights: Vec<f64>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        if points.len() != weights.len() {
            return Err(PyValueError::new_err("Points and weights length mismatch"));
        }
        let inner_pts: Vec<PoincarePoint64> = points.into_iter().map(|p| p.inner).collect();
        Ok(Self {
            inner: PoincarePoint64::karcher_mean(&inner_pts, &weights, tol, max_iter),
        })
    }

    #[classmethod]
    #[pyo3(signature = (points, weights, tol = 1e-12, max_iter = 32))]
    fn karcher_mean_with_report(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        points: Vec<PyPoincarePoint64>,
        weights: Vec<f64>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Py<PyDict>> {
        if points.len() != weights.len() {
            return Err(PyValueError::new_err("Points and weights length mismatch"));
        }
        let inner_pts: Vec<PoincarePoint64> = points.into_iter().map(|p| p.inner).collect();
        let rep = PoincarePoint64::karcher_mean_with_report(&inner_pts, &weights, tol, max_iter);
        let out = PyDict::new(py);
        out.set_item("point", Self { inner: rep.point })?;
        out.set_item("converged", rep.converged)?;
        out.set_item("iterations", rep.iterations)?;
        out.set_item("residual_norm", rep.residual_norm)?;
        Ok(out.unbind())
    }
}

// ============================================================================
// PYO3 WRAPPER: CAYLEY-KLEIN UNIFIED METRIC GEOMETRY
// ============================================================================

/// Python wrapper for continuous Cayley-Klein space parametrized by `tau`.
#[pyclass(from_py_object, name = "CayleyKleinSpace")]
#[derive(Clone, Copy)]
pub struct PyCayleyKleinSpace {
    pub inner: CayleyKleinSpace,
}

#[pymethods]
impl PyCayleyKleinSpace {
    #[new]
    fn new(tau: f32) -> Self {
        Self {
            inner: CayleyKleinSpace::new(tau),
        }
    }

    #[classmethod]
    fn hyperbolic(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: CayleyKleinSpace::hyperbolic(),
        }
    }
    #[classmethod]
    fn euclidean(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: CayleyKleinSpace::euclidean(),
        }
    }
    #[classmethod]
    fn elliptic(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: CayleyKleinSpace::elliptic(),
        }
    }

    #[getter]
    fn tau(&self) -> f32 {
        self.inner.tau
    }

    fn distance(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let sx = extract_f32_1d(py, x)?;
        let sy = extract_f32_1d(py, y)?;
        if sx.len() != sy.len() {
            return Err(PyValueError::new_err(
                "Dimension mismatch in Cayley-Klein distance",
            ));
        }
        Ok(self.inner.geodesic_distance(&sx, &sy))
    }

    fn conformal_factor(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f32> {
        let sx = extract_f32_1d(py, x)?;
        Ok(self.inner.conformal_factor(&sx))
    }

    fn __repr__(&self) -> String {
        format!("CayleyKleinSpace(tau={:.4})", self.inner.tau)
    }
}

// ============================================================================
// PYO3 FUNCTIONS: CONWAY-SLOANE E8 LATTICE PROJECTION
// ============================================================================

/// Projects an 8D continuous vector onto the closest point in the Gosset E8 lattice.
#[pyfunction]
pub fn project_to_e8(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferF32> {
    let slice = extract_f32_1d(py, x)?;
    if slice.len() != 8 {
        return Err(PyValueError::new_err(
            "E8 lattice projection requires an 8-dimensional vector",
        ));
    }
    let arr: [f32; 8] = slice.try_into().unwrap();
    let projected = E8Lattice::project_to_e8(&arr);
    Ok(VersorBufferF32::from_vec_1d(projected.to_vec()))
}

/// Projects an 8D continuous vector onto the closest point in the D8 checkerboard lattice.
#[pyfunction]
pub fn project_to_d8(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<VersorBufferI32> {
    let slice = extract_f32_1d(py, x)?;
    if slice.len() != 8 {
        return Err(PyValueError::new_err(
            "D8 lattice projection requires an 8-dimensional vector",
        ));
    }
    let arr: [f32; 8] = slice.try_into().unwrap();
    let projected = E8Lattice::project_to_d8(&arr);
    Ok(VersorBufferI32::from_vec_1d(projected.to_vec()))
}

// ============================================================================
// PYO3 WRAPPER: UNIVERSAL GPU/CPU COMPUTE CONTEXT (CUDA / VULKAN / CPU-SIMD)
// ============================================================================

fn caps_to_pydict(
    py: Python<'_>,
    caps: &crate::gpu::universal::ComputeDeviceCapabilities,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &caps.device_name)?;
    dict.set_item("device_name", &caps.device_name)?;
    dict.set_item("backend", caps.backend.to_string())?;
    dict.set_item("device_index", caps.device_index)?;
    dict.set_item("is_discrete", caps.is_discrete)?;
    dict.set_item("supports_float64", caps.supports_float64)?;
    dict.set_item(
        "total_vram_mb",
        (caps.total_vram_bytes as f64) / (1024.0 * 1024.0),
    )?;
    dict.set_item("memory_tier", caps.memory_tier.to_string())?;
    dict.set_item("supports_rebar", caps.supports_rebar)?;
    dict.set_item("is_unified_memory", caps.supports_unified_memory)?;
    dict.set_item("supports_pinned_async", caps.supports_pinned_async)?;
    dict.set_item("api_version", &caps.api_version)?;
    dict.set_item("driver_version", 0u32)?;
    Ok(dict.unbind())
}

enum DeviceBufferStorage {
    #[cfg(feature = "cuda")]
    Cuda {
        runtime: std::sync::Arc<UniversalComputeContext>,
        buf: std::sync::Mutex<crate::gpu::universal::cuda::SmartCudaBuffer<f32>>,
        len: usize,
    },
    #[cfg(feature = "vulkan")]
    Vulkan {
        runtime: std::sync::Arc<UniversalComputeContext>,
        buf: std::sync::Mutex<crate::gpu::vulkan::VulkanRawBuffer>,
        len: usize,
    },
    Host {
        data: std::sync::Mutex<Vec<f32>>,
    },
}

/// Persistent float32 buffer for chained GPU/host dispatches without per-op H2D/D2H copies.
/// Uses `SmartCudaBuffer` VRAM on CUDA, `DEVICE_LOCAL`/UMA buffers on Vulkan, and host RAM on CPU.
#[pyclass(name = "DeviceBufferF32")]
pub struct PyDeviceBufferF32 {
    storage: DeviceBufferStorage,
}

impl Drop for PyDeviceBufferF32 {
    fn drop(&mut self) {
        #[cfg(feature = "vulkan")]
        if let DeviceBufferStorage::Vulkan { runtime, buf, .. } = &mut self.storage {
            if let UniversalComputeContext::Vulkan(vk, _) = runtime.as_ref() {
                if let Ok(guard) = buf.get_mut() {
                    vk.destroy_persistent_f32(guard);
                }
            }
        }
    }
}

#[pymethods]
impl PyDeviceBufferF32 {
    fn __len__(&self) -> usize {
        match &self.storage {
            #[cfg(feature = "cuda")]
            DeviceBufferStorage::Cuda { len, .. } => *len,
            #[cfg(feature = "vulkan")]
            DeviceBufferStorage::Vulkan { len, .. } => *len,
            DeviceBufferStorage::Host { data } => data.lock().map(|d| d.len()).unwrap_or(0),
        }
    }

    fn is_on_gpu(&self) -> bool {
        match &self.storage {
            #[cfg(feature = "cuda")]
            DeviceBufferStorage::Cuda { .. } => true,
            #[cfg(feature = "vulkan")]
            DeviceBufferStorage::Vulkan { .. } => true,
            DeviceBufferStorage::Host { .. } => false,
        }
    }

    fn backend_name(&self) -> &'static str {
        match &self.storage {
            #[cfg(feature = "cuda")]
            DeviceBufferStorage::Cuda { .. } => "CUDA",
            #[cfg(feature = "vulkan")]
            DeviceBufferStorage::Vulkan { buf, .. } => match buf.lock() {
                Ok(g) if g.is_device_local => "Vulkan (DEVICE_LOCAL)",
                _ => "Vulkan (UMA)",
            },
            DeviceBufferStorage::Host { .. } => "CPU-SIMD (host buffer)",
        }
    }

    fn download(&self) -> PyResult<VersorBufferF32> {
        match &self.storage {
            #[cfg(feature = "cuda")]
            DeviceBufferStorage::Cuda { runtime, buf, len } => {
                let UniversalComputeContext::Cuda(rt) = runtime.as_ref() else {
                    return Err(PyValueError::new_err(
                        "Invalid CUDA device buffer runtime state",
                    ));
                };
                let mut guard = buf
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut out = vec![0.0f32; *len];
                guard
                    .download(&rt.stream, &mut out)
                    .map_err(|e| PyValueError::new_err(format!("Device download failed: {}", e)))?;
                Ok(VersorBufferF32::from_vec_1d(out))
            }
            #[cfg(feature = "vulkan")]
            DeviceBufferStorage::Vulkan { runtime, buf, len } => {
                let UniversalComputeContext::Vulkan(vk, _) = runtime.as_ref() else {
                    return Err(PyValueError::new_err(
                        "Invalid Vulkan device buffer runtime state",
                    ));
                };
                let guard = buf
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let mut out = vec![0.0f32; *len];
                vk.download_persistent_f32(&guard, &mut out)
                    .map_err(|e| PyValueError::new_err(format!("Vulkan download failed: {}", e)))?;
                Ok(VersorBufferF32::from_vec_1d(out))
            }
            DeviceBufferStorage::Host { data } => {
                let guard = data
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                Ok(VersorBufferF32::from_vec_1d(guard.clone()))
            }
        }
    }

    #[getter]
    #[allow(non_snake_case)]
    fn __cuda_array_interface__(
        &self,
        #[allow(unused_variables)] py: Python<'_>,
    ) -> PyResult<Py<PyDict>> {
        match &self.storage {
            #[cfg(feature = "cuda")]
            DeviceBufferStorage::Cuda { runtime, buf, len } => {
                let UniversalComputeContext::Cuda(rt) = runtime.as_ref() else {
                    return Err(PyAttributeError::new_err(
                        "Invalid CUDA device buffer runtime state",
                    ));
                };
                let guard = buf
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let ptr = guard
                    .raw_device_ptr(&rt.stream)
                    .map_err(|e| PyRuntimeError::new_err(format!("CUDA device_ptr failed: {}", e)))?;
                let dict = PyDict::new(py);
                dict.set_item("shape", (*len,))?;
                dict.set_item("typestr", f32::NUMPY_TYPESTR)?;
                dict.set_item("data", (ptr, false))?;
                dict.set_item("version", 3)?;
                Ok(dict.unbind())
            }
            #[cfg(feature = "vulkan")]
            DeviceBufferStorage::Vulkan { .. } => Err(PyAttributeError::new_err(
                "__cuda_array_interface__ is only available on CUDA-resident DeviceBufferF32 instances",
            )),
            DeviceBufferStorage::Host { .. } => Err(PyAttributeError::new_err(
                "__cuda_array_interface__ is only available on CUDA-resident DeviceBufferF32 instances",
            )),
        }
    }
}

fn check_no_alias(
    a: &Bound<'_, PyDeviceBufferF32>,
    b: &Bound<'_, PyDeviceBufferF32>,
    label: &str,
) -> PyResult<()> {
    if a.as_ptr() == b.as_ptr() {
        return Err(PyValueError::new_err(format!(
            "Aliased DeviceBufferF32 arguments are not allowed ({})",
            label
        )));
    }
    Ok(())
}

fn dispatch_vec_add_with_ctx(
    inner: &UniversalComputeContext,
    a: &[f32],
    b: &[f32],
) -> PyResult<VersorBufferF32> {
    let res = inner
        .dispatch_vec_add(a, b)
        .map_err(|e| PyValueError::new_err(format!("GPU vec_add failed: {}", e)))?;
    Ok(VersorBufferF32::from_vec_1d(res))
}

#[pyclass(name = "GpuComputeContext")]
pub struct PyGpuComputeContext {
    inner: std::sync::Arc<UniversalComputeContext>,
}

#[pymethods]
impl PyGpuComputeContext {
    #[classmethod]
    fn probe_devices(_cls: &Bound<'_, PyType>, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let gpus = probe_compute_devices();
        let mut out = Vec::with_capacity(gpus.len());
        for gpu in &gpus {
            out.push(caps_to_pydict(py, gpu)?);
        }
        Ok(out)
    }

    #[classmethod]
    #[pyo3(signature = (backend = "auto", warn_on_fallback = true, strict = false))]
    fn init(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        backend: &str,
        warn_on_fallback: bool,
        strict: bool,
    ) -> PyResult<Self> {
        let mode = backend.trim().to_ascii_lowercase();
        let ctx = match mode.as_str() {
            "auto" => UniversalComputeContext::init_auto(),
            "prefer_vulkan" => UniversalComputeContext::init_prefer_vulkan(),
            "cpu" | "cpu_fallback" | "cpu-simd" => UniversalComputeContext::init_cpu(),
            #[cfg(feature = "cuda")]
            "cuda" => UniversalComputeContext::init_cuda(0)
                .map_err(|e| PyValueError::new_err(format!("CUDA initialization failed: {}", e)))?,
            #[cfg(not(feature = "cuda"))]
            "cuda" => {
                return Err(PyValueError::new_err(
                    "versorc-math was compiled without the 'cuda' feature",
                ));
            }
            #[cfg(feature = "vulkan")]
            "vulkan" => UniversalComputeContext::init_vulkan().map_err(|e| {
                PyValueError::new_err(format!("Vulkan initialization failed: {}", e))
            })?,
            #[cfg(not(feature = "vulkan"))]
            "vulkan" => {
                return Err(PyValueError::new_err(
                    "versorc-math was compiled without the 'vulkan' feature",
                ));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown backend '{}': expected 'auto', 'cuda', 'vulkan', 'prefer_vulkan', or 'cpu'",
                    other
                )));
            }
        };
        if (mode == "auto" || mode == "prefer_vulkan") && !ctx.is_gpu_active() {
            if strict {
                return Err(PyRuntimeError::new_err(
                    "No CUDA or Vulkan GPU backend available; fallback disabled by strict=True",
                ));
            }
            if warn_on_fallback {
                PyErr::warn(
                    py,
                    &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                    c"No CUDA or Vulkan GPU backend available; falling back to CPU-SIMD.",
                    1,
                )?;
            }
        }
        Ok(Self {
            inner: std::sync::Arc::new(ctx),
        })
    }

    fn backend_name(&self) -> String {
        self.inner.backend().to_string()
    }

    fn is_gpu_active(&self) -> bool {
        self.inner.is_gpu_active()
    }

    fn capabilities(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        caps_to_pydict(py, self.inner.capabilities())
    }

    /// Synchronize pending asynchronous device kernels (no-op on synchronous backends).
    fn sync(&self) -> PyResult<()> {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            UniversalComputeContext::Cuda(rt) => rt
                .synchronize()
                .map_err(|e| PyValueError::new_err(format!("CUDA sync failed: {}", e))),
            #[cfg(feature = "vulkan")]
            UniversalComputeContext::Vulkan(vk, _) => vk
                .flush_persistent()
                .map_err(|e| PyValueError::new_err(format!("Vulkan sync failed: {}", e))),
            _ => Ok(()),
        }
    }

    /// Upload a 1D float32 buffer into a persistent `DeviceBufferF32` (VRAM on CUDA/Vulkan, host otherwise).
    fn upload(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyDeviceBufferF32> {
        with_f32_slice_1d(py, data, |slice| match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            UniversalComputeContext::Cuda(rt) => {
                let mut dev = rt
                    .alloc_smart::<f32>(slice.len().max(1))
                    .map_err(|e| PyValueError::new_err(format!("Device alloc failed: {}", e)))?;
                if !slice.is_empty() {
                    dev.upload(&rt.stream, slice).map_err(|e| {
                        PyValueError::new_err(format!("Device upload failed: {}", e))
                    })?;
                }
                Ok(PyDeviceBufferF32 {
                    storage: DeviceBufferStorage::Cuda {
                        runtime: self.inner.clone(),
                        buf: std::sync::Mutex::new(dev),
                        len: slice.len(),
                    },
                })
            }
            #[cfg(feature = "vulkan")]
            UniversalComputeContext::Vulkan(vk, _) => {
                let dev = vk
                    .alloc_persistent_f32(slice.len())
                    .map_err(|e| PyValueError::new_err(format!("Vulkan alloc failed: {}", e)))?;
                if !slice.is_empty() {
                    if let Err(e) = vk.upload_persistent_f32(&dev, slice) {
                        let mut owned = dev;
                        vk.destroy_persistent_f32(&mut owned);
                        return Err(PyValueError::new_err(format!(
                            "Vulkan upload failed: {}",
                            e
                        )));
                    }
                }
                Ok(PyDeviceBufferF32 {
                    storage: DeviceBufferStorage::Vulkan {
                        runtime: self.inner.clone(),
                        buf: std::sync::Mutex::new(dev),
                        len: slice.len(),
                    },
                })
            }
            _ => Ok(PyDeviceBufferF32 {
                storage: DeviceBufferStorage::Host {
                    data: std::sync::Mutex::new(slice.to_vec()),
                },
            }),
        })
    }

    /// Allocate a zero-initialized persistent `DeviceBufferF32` of length `length`.
    fn alloc(&self, length: usize) -> PyResult<PyDeviceBufferF32> {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            UniversalComputeContext::Cuda(rt) => {
                let dev = rt
                    .alloc_smart::<f32>(length.max(1))
                    .map_err(|e| PyValueError::new_err(format!("Device alloc failed: {}", e)))?;
                Ok(PyDeviceBufferF32 {
                    storage: DeviceBufferStorage::Cuda {
                        runtime: self.inner.clone(),
                        buf: std::sync::Mutex::new(dev),
                        len: length,
                    },
                })
            }
            #[cfg(feature = "vulkan")]
            UniversalComputeContext::Vulkan(vk, _) => {
                let dev = vk
                    .alloc_persistent_f32(length)
                    .map_err(|e| PyValueError::new_err(format!("Vulkan alloc failed: {}", e)))?;
                Ok(PyDeviceBufferF32 {
                    storage: DeviceBufferStorage::Vulkan {
                        runtime: self.inner.clone(),
                        buf: std::sync::Mutex::new(dev),
                        len: length,
                    },
                })
            }
            _ => Ok(PyDeviceBufferF32 {
                storage: DeviceBufferStorage::Host {
                    data: std::sync::Mutex::new(vec![0.0f32; length]),
                },
            }),
        }
    }

    /// Persistent device-resident `y += x` (zero H2D/D2H copy on CUDA/Vulkan contexts).
    #[pyo3(signature = (x, y, synchronize = false))]
    fn dispatch_vec_add_device(
        &self,
        x: &Bound<'_, PyDeviceBufferF32>,
        y: &Bound<'_, PyDeviceBufferF32>,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(x, y, "x vs y")?;
        let x_ref = x.borrow();
        let y_ref = y.borrow();
        let n = x_ref.__len__();
        if y_ref.__len__() != n {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 length mismatch: {} vs {}",
                n,
                y_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(n)
            .map_err(|_| PyValueError::new_err("Device buffer length exceeds u32"))?;
        let _sync = synchronize;
        match (self.inner.as_ref(), &x_ref.storage, &y_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: xb, .. },
                DeviceBufferStorage::Cuda { buf: yb, .. },
            ) => {
                let xg = xb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut yg = yb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_vec_add_device(&xg, &mut yg, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("vec_add_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: xb, .. },
                DeviceBufferStorage::Vulkan { buf: yb, .. },
            ) => {
                if _n_u32 == 0 {
                    return Ok(());
                }
                let xg = xb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let yg = yb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::VecAddPushConstants::new(_n_u32);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::VecAdd,
                    &[&xg, &yg],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("vec_add_device failed: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: xd }, DeviceBufferStorage::Host { data: yd }) => {
                let xg = xd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut yg = yd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                for (dst, &src) in yg.iter_mut().zip(xg.iter()) {
                    *dst += src;
                }
                Ok(())
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent device-resident `out = silu(gate) * up` (zero H2D/D2H copy on CUDA/Vulkan contexts).
    #[pyo3(signature = (gate, up, out, synchronize = false))]
    fn dispatch_silu_mul_device(
        &self,
        gate: &Bound<'_, PyDeviceBufferF32>,
        up: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(gate, out, "gate vs out")?;
        check_no_alias(up, out, "up vs out")?;
        let g_ref = gate.borrow();
        let u_ref = up.borrow();
        let o_ref = out.borrow();
        let n = g_ref.__len__();
        if u_ref.__len__() != n || o_ref.__len__() != n {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 length mismatch: gate={}, up={}, out={}",
                n,
                u_ref.__len__(),
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(n)
            .map_err(|_| PyValueError::new_err("Device buffer length exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &g_ref.storage,
            &u_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: gb, .. },
                DeviceBufferStorage::Cuda { buf: ub, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let gg = gb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let ug = ub
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_silu_mul_device(&gg, &ug, &mut og, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("silu_mul_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: gb, .. },
                DeviceBufferStorage::Vulkan { buf: ub, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if _n_u32 == 0 {
                    return Ok(());
                }
                let gg = gb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let ug = ub
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::SiluMulPushConstants::new(_n_u32);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::SiluMul,
                    &[&gg, &ug, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("silu_mul_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: gd },
                DeviceBufferStorage::Host { data: ud },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let gg = gd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let ug = ud
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                crate::gpu::common::cpu_silu_mul_into(&gg, &ug, &mut og)
                    .map_err(|e| PyValueError::new_err(format!("silu_mul_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent device-resident RMSNorm (zero H2D/D2H copy on CUDA/Vulkan contexts).
    #[pyo3(signature = (x, gamma, out, eps = 1e-5, synchronize = false))]
    fn dispatch_rmsnorm_device(
        &self,
        x: &Bound<'_, PyDeviceBufferF32>,
        gamma: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        eps: f32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(x, out, "x vs out")?;
        check_no_alias(gamma, out, "gamma vs out")?;
        let x_ref = x.borrow();
        let g_ref = gamma.borrow();
        let o_ref = out.borrow();
        let n = x_ref.__len__();
        if g_ref.__len__() != n || o_ref.__len__() != n {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 length mismatch: x={}, gamma={}, out={}",
                n,
                g_ref.__len__(),
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(n)
            .map_err(|_| PyValueError::new_err("Device buffer length exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &x_ref.storage,
            &g_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: xb, .. },
                DeviceBufferStorage::Cuda { buf: gb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let xg = xb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let gg = gb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_rmsnorm_device(&xg, &gg, &mut og, _n_u32, eps, _sync)
                    .map_err(|e| PyValueError::new_err(format!("rmsnorm_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: xb, .. },
                DeviceBufferStorage::Vulkan { buf: gb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if _n_u32 == 0 {
                    return Ok(());
                }
                let xg = xb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let gg = gb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::RmsNormPushConstants::new(_n_u32, eps, 0);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::RmsNorm,
                    &[&xg, &gg, &og],
                    bytemuck::bytes_of(&pc),
                    [1, 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("rmsnorm_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: xd },
                DeviceBufferStorage::Host { data: gd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let xg = xd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let gg = gd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                crate::gpu::common::cpu_rmsnorm_into(&xg, &gg, eps, &mut og)
                    .map_err(|e| PyValueError::new_err(format!("rmsnorm_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent device-resident `Cl(3, 0)` batch op (`0..=12`) on flat `[N*8]` buffers.
    #[pyo3(signature = (a, b, out, op_code = 0, synchronize = false))]
    fn dispatch_cl3_batch_device(
        &self,
        a: &Bound<'_, PyDeviceBufferF32>,
        b: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(a, out, "a vs out")?;
        check_no_alias(b, out, "b vs out")?;
        let a_ref = a.borrow();
        let b_ref = b.borrow();
        let o_ref = out.borrow();
        let len_a = a_ref.__len__();
        if !len_a.is_multiple_of(8) || o_ref.__len__() != len_a {
            return Err(PyValueError::new_err(format!(
                "Cl3 device buffers must match length divisible by 8 (a={}, out={})",
                len_a,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len_a / 8)
            .map_err(|_| PyValueError::new_err("Cl3 device batch exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &a_ref.storage,
            &b_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ab, .. },
                DeviceBufferStorage::Cuda { buf: bb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_cl3_batch_device(&ag, &bg, op_code, &mut og, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("cl3_batch_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ab, .. },
                DeviceBufferStorage::Vulkan { buf: bb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 12 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid Cl(3, 0) batch op_code {} (expected 0..=12)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                if !(8..=12).contains(&op_code) && bg.len < len_a {
                    return Err(PyValueError::new_err(format!(
                        "Binary Cl3 device op requires b.len() >= a.len() ({} vs {})",
                        bg.len, len_a
                    )));
                }
                let pc = crate::gpu::shaders::GaCl3BatchPushConstants::new(_n_u32, op_code);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::Cl3Batch,
                    &[&ag, &bg, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("cl3_batch_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ad },
                DeviceBufferStorage::Host { data: bd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ag = ad
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let bg = bd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len_a / 8;
                let a_mv = cast_fixed_chunks::<8>(&ag, rows);
                let b_mv = if (8..=12).contains(&op_code) {
                    &[][..]
                } else {
                    if bg.len() != len_a {
                        return Err(PyValueError::new_err(format!(
                            "Binary Cl3 device op requires b.len() == a.len() ({} vs {})",
                            bg.len(),
                            len_a
                        )));
                    }
                    cast_fixed_chunks::<8>(&bg, rows)
                };
                let o_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 8]>(), rows)
                };
                crate::gpu::common::cpu_cl3_batch_into(a_mv, b_mv, op_code, o_mv)
                    .map_err(|e| PyValueError::new_err(format!("cl3_batch_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent in-place RoPE on a flat `[n_heads * head_dim]` `DeviceBufferF32`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (q, pos, n_heads, head_dim, rope_theta = 10000.0, is_neox = true, synchronize = false))]
    fn dispatch_rope_device(
        &self,
        q: &Bound<'_, PyDeviceBufferF32>,
        pos: u32,
        n_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_neox: bool,
        synchronize: bool,
    ) -> PyResult<()> {
        let q_ref = q.borrow();
        let _sync = synchronize;
        match (self.inner.as_ref(), &q_ref.storage) {
            #[cfg(feature = "cuda")]
            (UniversalComputeContext::Cuda(rt), DeviceBufferStorage::Cuda { buf: qb, .. }) => {
                let mut qg = qb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_rope_device(&mut qg, pos, n_heads, head_dim, rope_theta, is_neox, _sync)
                    .map_err(|e| PyValueError::new_err(format!("rope_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: qb, .. },
            ) => {
                let qg = qb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let total_pairs = crate::gpu::common::validate_rope(qg.len, n_heads, head_dim)
                    .map_err(|e| PyValueError::new_err(format!("rope_device failed: {}", e)))?;
                if total_pairs == 0 {
                    return Ok(());
                }
                let pc = crate::gpu::shaders::RopePushConstants::new(
                    pos, n_heads, head_dim, rope_theta, is_neox,
                );
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::Rope,
                    &[&qg],
                    bytemuck::bytes_of(&pc),
                    [total_pairs.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("rope_device failed: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: qd }) => {
                let mut qg = qd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                crate::gpu::common::cpu_rope(&mut qg, pos, n_heads, head_dim, rope_theta, is_neox)
                    .map_err(|e| PyValueError::new_err(format!("rope_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent PGA rigid transform on homogeneous `[N*4]` (`xyzw`) `DeviceBufferF32` buffers.
    #[pyo3(signature = (points_xyzw, out_xyzw, motor, synchronize = false))]
    fn dispatch_pga_transform_device(
        &self,
        points_xyzw: &Bound<'_, PyDeviceBufferF32>,
        out_xyzw: &Bound<'_, PyDeviceBufferF32>,
        motor: &PyPgaMotor,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(points_xyzw, out_xyzw, "points_xyzw vs out_xyzw")?;
        let p_ref = points_xyzw.borrow();
        let o_ref = out_xyzw.borrow();
        let len = p_ref.__len__();
        if !len.is_multiple_of(4) || o_ref.__len__() != len {
            return Err(PyValueError::new_err(format!(
                "PGA device buffers must match length divisible by 4 (in={}, out={})",
                len,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len / 4)
            .map_err(|_| PyValueError::new_err("PGA device batch exceeds u32"))?;
        let _sync = synchronize;
        match (self.inner.as_ref(), &p_ref.storage, &o_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: pb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let pg = pb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_pga_transform_device(&pg, &mut og, &motor.inner, _n_u32, _sync)
                    .map_err(|e| {
                        PyValueError::new_err(format!("pga_transform_device failed: {}", e))
                    })
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: pb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if _n_u32 == 0 {
                    return Ok(());
                }
                let pg = pb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::PgaTransformPushConstants::new(_n_u32, &motor.inner);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::PgaTransform,
                    &[&pg, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("pga_transform_device failed: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: pd }, DeviceBufferStorage::Host { data: od }) => {
                let pg = pd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len / 4;
                let in_pts = cast_fixed_chunks::<4>(&pg, rows);
                let out_pts = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 4]>(), rows)
                };
                crate::gpu::common::cpu_pga_transform_homogeneous_into(
                    in_pts,
                    &motor.inner,
                    out_pts,
                )
                .map_err(|e| PyValueError::new_err(format!("pga_transform_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent CGA conformal transform on homogeneous `[N*4]` (`xyzw`) `DeviceBufferF32` buffers.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (points_xyzw, out_xyzw, op_type = 0, sphere_center = [0.0, 0.0, 0.0], sphere_radius = 1.0, params = [1.0, 0.0, 0.0], synchronize = false))]
    fn dispatch_cga_transform_device(
        &self,
        points_xyzw: &Bound<'_, PyDeviceBufferF32>,
        out_xyzw: &Bound<'_, PyDeviceBufferF32>,
        op_type: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
        params: [f32; 3],
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(points_xyzw, out_xyzw, "points_xyzw vs out_xyzw")?;
        let p_ref = points_xyzw.borrow();
        let o_ref = out_xyzw.borrow();
        let len = p_ref.__len__();
        if !len.is_multiple_of(4) || o_ref.__len__() != len {
            return Err(PyValueError::new_err(format!(
                "CGA device buffers must match length divisible by 4 (in={}, out={})",
                len,
                o_ref.__len__()
            )));
        }
        let n_u32 = u32::try_from(len / 4)
            .map_err(|_| PyValueError::new_err("CGA device batch exceeds u32"))?;
        let pc = match op_type {
            0 => {
                CgaTransformPushConstants::spherical_inversion(n_u32, sphere_center, sphere_radius)
            }
            1 => CgaTransformPushConstants::dilation(n_u32, params[0]),
            2 => CgaTransformPushConstants::translation(n_u32, params),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid CGA op_type {}: expected 0 (inversion), 1 (dilation), or 2 (translation)",
                    op_type
                )));
            }
        };
        let _sync = synchronize;
        match (self.inner.as_ref(), &p_ref.storage, &o_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: pb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let pg = pb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_cga_transform_device(&pg, &mut og, &pc, n_u32, _sync)
                    .map_err(|e| {
                        PyValueError::new_err(format!("cga_transform_device failed: {}", e))
                    })
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: pb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if n_u32 == 0 {
                    return Ok(());
                }
                let pg = pb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::CgaTransform,
                    &[&pg, &og],
                    bytemuck::bytes_of(&pc),
                    [n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("cga_transform_device failed: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: pd }, DeviceBufferStorage::Host { data: od }) => {
                let pg = pd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len / 4;
                let in_pts = cast_fixed_chunks::<4>(&pg, rows);
                let out_pts = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 4]>(), rows)
                };
                crate::gpu::common::cpu_cga_transform_homogeneous_into(in_pts, &pc, out_pts)
                    .map_err(|e| {
                        PyValueError::new_err(format!("cga_transform_device failed: {}", e))
                    })
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent `Cl(2, 0)` batch op (`0..=4`) on flat `[N*4]` `DeviceBufferF32` buffers.
    #[pyo3(signature = (a, b, out, op_code = 0, synchronize = false))]
    fn dispatch_cl2_batch_device(
        &self,
        a: &Bound<'_, PyDeviceBufferF32>,
        b: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(a, out, "a vs out")?;
        check_no_alias(b, out, "b vs out")?;
        let a_ref = a.borrow();
        let b_ref = b.borrow();
        let o_ref = out.borrow();
        let len_a = a_ref.__len__();
        if !len_a.is_multiple_of(4) || o_ref.__len__() != len_a {
            return Err(PyValueError::new_err(format!(
                "Cl2 device buffers must match length divisible by 4 (a={}, out={})",
                len_a,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len_a / 4)
            .map_err(|_| PyValueError::new_err("Cl2 device batch exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &a_ref.storage,
            &b_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ab, .. },
                DeviceBufferStorage::Cuda { buf: bb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_cl2_batch_device(&ag, &bg, op_code, &mut og, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("cl2_batch_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ab, .. },
                DeviceBufferStorage::Vulkan { buf: bb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 4 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid Cl(2, 0) batch op_code {} (expected 0..=4)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                if op_code < 2 && bg.len < len_a {
                    return Err(PyValueError::new_err(format!(
                        "Binary Cl2 device op requires b.len() >= a.len() ({} vs {})",
                        bg.len, len_a
                    )));
                }
                let pc = crate::gpu::shaders::Cl2BatchPushConstants::new(_n_u32, op_code);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::Cl2Batch,
                    &[&ag, &bg, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("cl2_batch_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ad },
                DeviceBufferStorage::Host { data: bd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ag = ad
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let bg = bd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len_a / 4;
                let a_mv = cast_fixed_chunks::<4>(&ag, rows);
                let b_mv = if op_code >= 2 {
                    &[][..]
                } else {
                    if bg.len() != len_a {
                        return Err(PyValueError::new_err(format!(
                            "Binary Cl2 device op requires b.len() == a.len() ({} vs {})",
                            bg.len(),
                            len_a
                        )));
                    }
                    cast_fixed_chunks::<4>(&bg, rows)
                };
                let o_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 4]>(), rows)
                };
                crate::gpu::common::cpu_cl2_batch_into(a_mv, b_mv, op_code, o_mv)
                    .map_err(|e| PyValueError::new_err(format!("cl2_batch_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent Quaternion / DualQuaternion batch op (`0=rotate, 1=mul, 2=dual_quat`).
    #[pyo3(signature = (a, b, out, op_code = 0, synchronize = false))]
    fn dispatch_quat_batch_device(
        &self,
        a: &Bound<'_, PyDeviceBufferF32>,
        b: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(a, out, "a vs out")?;
        check_no_alias(b, out, "b vs out")?;
        let a_ref = a.borrow();
        let b_ref = b.borrow();
        let o_ref = out.borrow();
        let len_a = a_ref.__len__();
        if !len_a.is_multiple_of(4) || o_ref.__len__() != len_a {
            return Err(PyValueError::new_err(format!(
                "Quat device buffers must match length divisible by 4 (a={}, out={})",
                len_a,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len_a / 4)
            .map_err(|_| PyValueError::new_err("Quat device batch exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &a_ref.storage,
            &b_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ab, .. },
                DeviceBufferStorage::Cuda { buf: bb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_quat_batch_device(&ag, &bg, op_code, &mut og, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("quat_batch_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ab, .. },
                DeviceBufferStorage::Vulkan { buf: bb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 2 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid Quaternion batch op_code {} (expected 0..=2)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let bg = bb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let expected_b = if op_code == 2 { len_a * 2 } else { len_a };
                if bg.len < expected_b {
                    return Err(PyValueError::new_err(format!(
                        "Quat device op {} requires b.len() >= {} (got {})",
                        op_code, expected_b, bg.len
                    )));
                }
                let pc = crate::gpu::shaders::QuatBatchPushConstants::new(_n_u32, op_code);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::QuatBatch,
                    &[&ag, &bg, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("quat_batch_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ad },
                DeviceBufferStorage::Host { data: bd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ag = ad
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let bg = bd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len_a / 4;
                let a_mv = cast_fixed_chunks::<4>(&ag, rows);
                let o_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 4]>(), rows)
                };
                crate::gpu::common::cpu_quat_batch_into(a_mv, &bg, op_code, o_mv)
                    .map_err(|e| PyValueError::new_err(format!("quat_batch_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent Poincare batch op (`0..=5`) on flat `[N*3]` `DeviceBufferF32` buffers.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (u, v, out, op_code = 0, sphere_center = [0.0, 0.0, 0.0], sphere_radius = 1.0, synchronize = false))]
    fn dispatch_poincare_batch_device(
        &self,
        u: &Bound<'_, PyDeviceBufferF32>,
        v: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(u, out, "u vs out")?;
        check_no_alias(v, out, "v vs out")?;
        let u_ref = u.borrow();
        let v_ref = v.borrow();
        let o_ref = out.borrow();
        let len_u = u_ref.__len__();
        if !len_u.is_multiple_of(3) || o_ref.__len__() != len_u {
            return Err(PyValueError::new_err(format!(
                "Poincare device buffers must match length divisible by 3 (u={}, out={})",
                len_u,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len_u / 3)
            .map_err(|_| PyValueError::new_err("Poincare device batch exceeds u32"))?;
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &u_ref.storage,
            &v_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ub, .. },
                DeviceBufferStorage::Cuda { buf: vb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ug = ub
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let vg = vb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_poincare_batch_device(
                    &ug,
                    &vg,
                    op_code,
                    sphere_center,
                    sphere_radius,
                    &mut og,
                    _n_u32,
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("poincare_batch_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ub, .. },
                DeviceBufferStorage::Vulkan { buf: vb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 5 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid Poincare batch op_code {} (expected 0..=5)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ug = ub
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let vg = vb
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let is_binary = matches!(op_code, 0 | 1 | 5);
                if is_binary && vg.len < len_u {
                    return Err(PyValueError::new_err(format!(
                        "Binary Poincare device op requires v.len() >= u.len() ({} vs {})",
                        vg.len, len_u
                    )));
                }
                let pc = crate::gpu::shaders::PoincareBatchPushConstants::new(
                    _n_u32,
                    op_code,
                    sphere_center,
                    sphere_radius,
                );
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::PoincareBatch,
                    &[&ug, &vg, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("poincare_batch_device failed: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ud },
                DeviceBufferStorage::Host { data: vd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ug = ud
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let vg = vd
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len_u / 3;
                let u_pts = cast_fixed_chunks::<3>(&ug, rows);
                let v_pts = if (2..=4).contains(&op_code) {
                    &[][..]
                } else {
                    if vg.len() != len_u {
                        return Err(PyValueError::new_err(format!(
                            "Binary Poincare device op requires v.len() == u.len() ({} vs {})",
                            vg.len(),
                            len_u
                        )));
                    }
                    cast_fixed_chunks::<3>(&vg, rows)
                };
                let o_pts = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 3]>(), rows)
                };
                crate::gpu::common::cpu_poincare_batch_into(
                    u_pts,
                    v_pts,
                    op_code,
                    sphere_center,
                    sphere_radius,
                    o_pts,
                )
                .map_err(|e| PyValueError::new_err(format!("poincare_batch_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent STA `Cl(1, 3)` batch op (`0=interval_sq, 1=bilinear_covariants`) on flat `[N*8]` buffers.
    #[pyo3(signature = (input, out, op_code = 0, synchronize = false))]
    fn dispatch_sta_batch_device(
        &self,
        input: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(input, out, "input vs out")?;
        let i_ref = input.borrow();
        let o_ref = out.borrow();
        let len = i_ref.__len__();
        if !len.is_multiple_of(8) || o_ref.__len__() != len {
            return Err(PyValueError::new_err(format!(
                "STA device buffers must match length divisible by 8 (in={}, out={})",
                len,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len / 8)
            .map_err(|_| PyValueError::new_err("STA device batch exceeds u32"))?;
        let _sync = synchronize;
        match (self.inner.as_ref(), &i_ref.storage, &o_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ib, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_sta_batch_device(&ig, op_code, &mut og, _n_u32, _sync)
                    .map_err(|e| PyValueError::new_err(format!("sta_batch_device failed: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ib, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 1 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid STA batch op_code {} (expected 0..=1)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::StaBatchPushConstants::new(_n_u32, op_code);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::StaBatch,
                    &[&ig, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("sta_batch_device failed: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: id }, DeviceBufferStorage::Host { data: od }) => {
                let ig = id
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len / 8;
                let in_mv = cast_fixed_chunks::<8>(&ig, rows);
                let out_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 8]>(), rows)
                };
                crate::gpu::common::cpu_sta_batch_into(in_mv, op_code, out_mv)
                    .map_err(|e| PyValueError::new_err(format!("sta_batch_device failed: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent E8/D8/FWHT8 batch op (`0=E8, 1=D8, 2=FWHT8`) on flat `[N*8]` buffers.
    #[pyo3(signature = (input, out, op_code = 0, synchronize = false))]
    fn dispatch_quant_lattice_batch_device(
        &self,
        input: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(input, out, "input vs out")?;
        let i_ref = input.borrow();
        let o_ref = out.borrow();
        let len = i_ref.__len__();
        if !len.is_multiple_of(8) || o_ref.__len__() != len {
            return Err(PyValueError::new_err(format!(
                "Quant/lattice device buffers must match length divisible by 8 (in={}, out={})",
                len,
                o_ref.__len__()
            )));
        }
        let _n_u32 = u32::try_from(len / 8)
            .map_err(|_| PyValueError::new_err("Quant/lattice device batch exceeds u32"))?;
        let _sync = synchronize;
        match (self.inner.as_ref(), &i_ref.storage, &o_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ib, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_quant_lattice_batch_device(&ig, op_code, &mut og, _n_u32, _sync)
                    .map_err(|e| {
                        PyValueError::new_err(format!("quant_lattice_batch_device failed: {}", e))
                    })
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ib, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if op_code > 2 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid quant/lattice batch op_code {} (expected 0..=2)",
                        op_code
                    )));
                }
                if _n_u32 == 0 {
                    return Ok(());
                }
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::QuantLatticeBatchPushConstants::new(_n_u32, op_code);
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::QuantLatticeBatch,
                    &[&ig, &og],
                    bytemuck::bytes_of(&pc),
                    [_n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| {
                    PyValueError::new_err(format!("quant_lattice_batch_device failed: {}", e))
                })
            }
            (_, DeviceBufferStorage::Host { data: id }, DeviceBufferStorage::Host { data: od }) => {
                let ig = id
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let rows = len / 8;
                let in_mv = cast_fixed_chunks::<8>(&ig, rows);
                let out_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 8]>(), rows)
                };
                crate::gpu::common::cpu_quant_lattice_batch_into(in_mv, op_code, out_mv).map_err(
                    |e| PyValueError::new_err(format!("quant_lattice_batch_device failed: {}", e)),
                )
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    fn dispatch_vec_add(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_1d(py, a, |sa| {
            with_f32_slice_1d(py, b, |sb| dispatch_vec_add_with_ctx(&self.inner, sa, sb))
        })
    }

    fn dispatch_silu_mul(
        &self,
        py: Python<'_>,
        gate: &Bound<'_, PyAny>,
        up: &Bound<'_, PyAny>,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_1d(py, gate, |sg| {
            with_f32_slice_1d(py, up, |su| {
                let res = self
                    .inner
                    .dispatch_silu_mul(sg, su)
                    .map_err(|e| PyValueError::new_err(format!("GPU silu_mul failed: {}", e)))?;
                Ok(VersorBufferF32::from_vec_1d(res))
            })
        })
    }

    fn dispatch_rmsnorm(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        gamma: &Bound<'_, PyAny>,
        eps: f32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_1d(py, x, |sx| {
            with_f32_slice_1d(py, gamma, |sg| {
                let res = self
                    .inner
                    .dispatch_rmsnorm(sx, sg, eps)
                    .map_err(|e| PyValueError::new_err(format!("GPU rmsnorm failed: {}", e)))?;
                Ok(VersorBufferF32::from_vec_1d(res))
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rope(
        &self,
        py: Python<'_>,
        q: &Bound<'_, PyAny>,
        pos: u32,
        n_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_neox: bool,
    ) -> PyResult<VersorBufferF32> {
        let mut data = with_f32_slice_1d(py, q, |s| Ok(s.to_vec()))?;
        self.inner
            .dispatch_rope(&mut data, pos, n_heads, head_dim, rope_theta, is_neox)
            .map_err(|e| PyValueError::new_err(format!("GPU rope failed: {}", e)))?;
        Ok(VersorBufferF32::from_vec_1d(data))
    }

    /// Dispatches a batch of `Cl(3, 0)` multivector operations (`op_code` `0..=12`) on GPU VRAM.
    #[pyo3(signature = (a, b = None, op_code = 0))]
    fn dispatch_cl3_batch(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: Option<&Bound<'_, PyAny>>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, a, |a_flat, rows, cols| {
            if cols != 8 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 8] Cl3 batch buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let a_pts = cast_fixed_chunks::<8>(a_flat, rows);
            let run = |b_pts: &[[f32; 8]]| -> PyResult<VersorBufferF32> {
                let res = self
                    .inner
                    .dispatch_cl3_batch(a_pts, b_pts, op_code)
                    .map_err(|e| PyValueError::new_err(format!("GPU cl3_batch failed: {}", e)))?;
                let mut flat = Vec::with_capacity(rows * 8);
                for mv in res {
                    flat.extend_from_slice(&mv);
                }
                VersorBufferF32::from_vec_2d(flat, rows, 8)
            };
            match b {
                Some(b_obj) => with_f32_slice_2d(py, b_obj, |b_flat, br, bc| {
                    if bc != 8 {
                        return Err(PyValueError::new_err(format!(
                            "Expected [N, 8] Cl3 batch buffer, got shape [{}, {}]",
                            br, bc
                        )));
                    }
                    run(cast_fixed_chunks::<8>(b_flat, br))
                }),
                None => run(&[]),
            }
        })
    }

    /// Dispatches Poincare/Hyperbolic batch operations (`0=Mobius Add`, `1=Geodesic Distance`,
    /// `2=Spherical Inversion`, `3=Poincare to Klein`, `4=Klein to Poincare`, `5=Einstein Midpoint`).
    #[pyo3(signature = (u, v = None, op_code = 0, sphere_center = [0.0, 0.0, 0.0], sphere_radius = 1.0))]
    fn dispatch_poincare_batch(
        &self,
        py: Python<'_>,
        u: &Bound<'_, PyAny>,
        v: Option<&Bound<'_, PyAny>>,
        op_code: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, u, |u_flat, rows, cols| {
            if cols != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let u_pts = cast_fixed_chunks::<3>(u_flat, rows);
            let run = |v_pts: &[[f32; 3]]| -> PyResult<VersorBufferF32> {
                let res = self
                    .inner
                    .dispatch_poincare_batch(u_pts, v_pts, op_code, sphere_center, sphere_radius)
                    .map_err(|e| {
                        PyValueError::new_err(format!("GPU poincare_batch failed: {}", e))
                    })?;
                let mut flat = Vec::with_capacity(rows * 3);
                for pt in res {
                    flat.extend_from_slice(&pt);
                }
                VersorBufferF32::from_vec_2d(flat, rows, 3)
            };
            match v {
                Some(v_obj) => with_f32_slice_2d(py, v_obj, |v_flat, vr, vc| {
                    if vc != 3 {
                        return Err(PyValueError::new_err(format!(
                            "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                            vr, vc
                        )));
                    }
                    run(cast_fixed_chunks::<3>(v_flat, vr))
                }),
                None => run(&[]),
            }
        })
    }

    /// Dispatches Poincare geodesic distances over `[N, 3]` batches and returns `[N]` `VersorBufferF32`.
    fn dispatch_poincare_distance(
        &self,
        py: Python<'_>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, u, |u_flat, ur, uc| {
            if uc != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                    ur, uc
                )));
            }
            with_f32_slice_2d(py, v, |v_flat, vr, vc| {
                if vc != 3 {
                    return Err(PyValueError::new_err(format!(
                        "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                        vr, vc
                    )));
                }
                let res = self
                    .inner
                    .dispatch_poincare_distance(
                        cast_fixed_chunks::<3>(u_flat, ur),
                        cast_fixed_chunks::<3>(v_flat, vr),
                    )
                    .map_err(|e| {
                        PyValueError::new_err(format!("GPU poincare_distance failed: {}", e))
                    })?;
                Ok(VersorBufferF32::from_vec_1d(res))
            })
        })
    }

    /// Dispatches 3D PGA rigid motor transformation over an `[N, 3]` point batch in GPU VRAM.
    fn dispatch_pga_transform(
        &self,
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        motor: &PyPgaMotor,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, points, |flat, rows, cols| {
            if cols != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let res = self
                .inner
                .dispatch_pga_transform(cast_fixed_chunks::<3>(flat, rows), &motor.inner)
                .map_err(|e| PyValueError::new_err(format!("GPU pga_transform failed: {}", e)))?;
            let mut out = Vec::with_capacity(rows * 3);
            for pt in res {
                out.extend_from_slice(&pt);
            }
            VersorBufferF32::from_vec_2d(out, rows, 3)
        })
    }

    /// Dispatches 3D CGA conformal transformations over an `[N, 3]` batch in GPU VRAM.
    /// `op_type`: `0` = spherical inversion, `1` = dilation (`params[0] = lambda`), `2` = translation (`params = [dx, dy, dz]`).
    #[pyo3(signature = (points, op_type = 0, sphere_center = [0.0, 0.0, 0.0], sphere_radius = 1.0, params = [1.0, 0.0, 0.0]))]
    fn dispatch_cga_transform(
        &self,
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        op_type: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
        params: [f32; 3],
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, points, |flat, rows, cols| {
            if cols != 3 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 3] float32 buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let n_u32 = u32::try_from(rows)
                .map_err(|_| PyValueError::new_err("Point batch exceeds u32 dispatch limit"))?;
            let pc = match op_type {
                0 => CgaTransformPushConstants::spherical_inversion(
                    n_u32,
                    sphere_center,
                    sphere_radius,
                ),
                1 => CgaTransformPushConstants::dilation(n_u32, params[0]),
                2 => CgaTransformPushConstants::translation(n_u32, params),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Invalid CGA op_type {}: expected 0 (inversion), 1 (dilation), or 2 (translation)",
                        op_type
                    )));
                }
            };
            let res = self
                .inner
                .dispatch_cga_transform(cast_fixed_chunks::<3>(flat, rows), &pc)
                .map_err(|e| PyValueError::new_err(format!("GPU cga_transform failed: {}", e)))?;
            let mut out = Vec::with_capacity(rows * 3);
            for pt in res {
                out.extend_from_slice(&pt);
            }
            VersorBufferF32::from_vec_2d(out, rows, 3)
        })
    }

    /// Dispatches batch `Cl(2, 0)` planar multivector operators (`0=gp, 1=wedge, 2=dual, 3=reverse, 4=inverse`) on `[N, 4]`.
    #[pyo3(signature = (a, b = None, op_code = 0))]
    fn dispatch_cl2_batch(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: Option<&Bound<'_, PyAny>>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, a, |a_flat, rows, cols| {
            if cols != 4 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 4] Cl2 batch buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let a_pts = cast_fixed_chunks::<4>(a_flat, rows);
            let run = |b_pts: &[[f32; 4]]| -> PyResult<VersorBufferF32> {
                let res = self
                    .inner
                    .dispatch_cl2_batch(a_pts, b_pts, op_code)
                    .map_err(|e| PyValueError::new_err(format!("cl2_batch failed: {}", e)))?;
                let mut flat = Vec::with_capacity(rows * 4);
                for v in res {
                    flat.extend_from_slice(&v);
                }
                VersorBufferF32::from_vec_2d(flat, rows, 4)
            };
            match b {
                Some(b_obj) => with_f32_slice_2d(py, b_obj, |b_flat, br, bc| {
                    if bc != 4 {
                        return Err(PyValueError::new_err(format!(
                            "Expected [N, 4] Cl2 b buffer, got shape [{}, {}]",
                            br, bc
                        )));
                    }
                    run(cast_fixed_chunks::<4>(b_flat, br))
                }),
                None => run(&[]),
            }
        })
    }

    /// Dispatches batch Quaternion / DualQuaternion ops (`0=rotate vec3, 1=quat mul, 2=dual_quat transform`).
    #[pyo3(signature = (a, b, op_code = 0))]
    fn dispatch_quat_batch(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, a, |a_flat, rows, cols| {
            if cols != 4 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 4] input buffer a, got shape [{}, {}]",
                    rows, cols
                )));
            }
            with_f32_slice_2d(py, b, |b_flat, _, _| {
                let res = self
                    .inner
                    .dispatch_quat_batch(cast_fixed_chunks::<4>(a_flat, rows), b_flat, op_code)
                    .map_err(|e| PyValueError::new_err(format!("quat_batch failed: {}", e)))?;
                let mut flat = Vec::with_capacity(rows * 4);
                for v in res {
                    flat.extend_from_slice(&v);
                }
                VersorBufferF32::from_vec_2d(flat, rows, 4)
            })
        })
    }

    /// Dispatches batch Spacetime Algebra `Cl(1, 3)` ops (`0=interval_sq, 1=bilinear_covariants`) on `[N, 8]`.
    #[pyo3(signature = (input, op_code = 0))]
    fn dispatch_sta_batch(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, input, |in_flat, rows, cols| {
            if cols != 8 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 8] STA batch buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let res = self
                .inner
                .dispatch_sta_batch(cast_fixed_chunks::<8>(in_flat, rows), op_code)
                .map_err(|e| PyValueError::new_err(format!("sta_batch failed: {}", e)))?;
            let mut flat = Vec::with_capacity(rows * 8);
            for v in res {
                flat.extend_from_slice(&v);
            }
            VersorBufferF32::from_vec_2d(flat, rows, 8)
        })
    }

    /// Dispatches batch E8/D8 lattice projections and 8-pt FWHT (`0=E8, 1=D8, 2=FWHT8`) on `[N, 8]`.
    #[pyo3(signature = (input, op_code = 0))]
    fn dispatch_quant_lattice_batch(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, input, |in_flat, rows, cols| {
            if cols != 8 {
                return Err(PyValueError::new_err(format!(
                    "Expected [N, 8] quant/lattice batch buffer, got shape [{}, {}]",
                    rows, cols
                )));
            }
            let res = self
                .inner
                .dispatch_quant_lattice_batch(cast_fixed_chunks::<8>(in_flat, rows), op_code)
                .map_err(|e| PyValueError::new_err(format!("quant_lattice_batch failed: {}", e)))?;
            let mut flat = Vec::with_capacity(rows * 8);
            for v in res {
                flat.extend_from_slice(&v);
            }
            VersorBufferF32::from_vec_2d(flat, rows, 8)
        })
    }

    /// Persistent 2D manifold grid batch op (`0=K/H, 1=pullback, 2=spectral`).
    #[pyo3(signature = (input, out, rows, cols, dim = 1, op_code = 0, dr = 1.0, dc = 1.0, synchronize = false))]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_manifold_grid_batch_device(
        &self,
        input: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        rows: u32,
        cols: u32,
        dim: u32,
        op_code: u32,
        dr: f32,
        dc: f32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(input, out, "input vs out")?;
        if op_code > 2 {
            return Err(PyValueError::new_err(format!(
                "Invalid manifold_grid_batch op_code {} (expected 0..=2)",
                op_code
            )));
        }
        if !dr.is_finite() || !dc.is_finite() || dr <= 0.0 || dc <= 0.0 {
            return Err(PyValueError::new_err(
                "Grid spacing dr and dc must be finite and > 0",
            ));
        }
        let eff_dim = if op_code == 0 { 1usize } else { dim as usize };
        if eff_dim == 0 {
            return Err(PyValueError::new_err("Descriptor dim must be > 0"));
        }
        let total = (rows as usize)
            .checked_mul(cols as usize)
            .ok_or_else(|| PyValueError::new_err("Grid cell count overflow"))?;
        let in_need = total
            .checked_mul(eff_dim)
            .ok_or_else(|| PyValueError::new_err("Grid input size overflow"))?;
        let out_need = total
            .checked_mul(4)
            .ok_or_else(|| PyValueError::new_err("Grid output size overflow"))?;
        let i_ref = input.borrow();
        let o_ref = out.borrow();
        if i_ref.__len__() < in_need || o_ref.__len__() < out_need {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 too small (in={} < {}, out={} < {})",
                i_ref.__len__(),
                in_need,
                o_ref.__len__(),
                out_need
            )));
        }
        let _sync = synchronize;
        match (self.inner.as_ref(), &i_ref.storage, &o_ref.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ib, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                rt.dispatch_manifold_grid_batch_device(
                    &ig,
                    rows,
                    cols,
                    eff_dim as u32,
                    op_code,
                    dr,
                    dc,
                    &mut og,
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("manifold_grid_batch_device: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ib, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if total == 0 {
                    return Ok(());
                }
                let n_u32 = u32::try_from(total)
                    .map_err(|_| PyValueError::new_err("Grid cells exceed u32"))?;
                let ig = ib
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::ManifoldGridBatchPushConstants::new(
                    rows,
                    cols,
                    eff_dim as u32,
                    op_code,
                    dr,
                    dc,
                );
                vk.execute_kernel_persistent(
                    crate::gpu::vulkan::ComputeKernel::ManifoldGridBatch,
                    &[&ig, &og],
                    bytemuck::bytes_of(&pc),
                    [n_u32.div_ceil(64), 1, 1],
                    _sync,
                )
                .map_err(|e| PyValueError::new_err(format!("manifold_grid_batch_device: {}", e)))
            }
            (_, DeviceBufferStorage::Host { data: id }, DeviceBufferStorage::Host { data: od }) => {
                let ig = id
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let out_mv = unsafe {
                    std::slice::from_raw_parts_mut(og.as_mut_ptr().cast::<[f32; 4]>(), total)
                };
                crate::gpu::common::cpu_manifold_grid_batch_into(
                    &ig[..in_need],
                    rows as usize,
                    cols as usize,
                    eff_dim,
                    op_code,
                    dr,
                    dc,
                    out_mv,
                )
                .map_err(|e| PyValueError::new_err(format!("manifold_grid_batch_device: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Persistent statistical-manifold Fisher-Rao / pairwise L2 batch op (`0=gauss FR, 1=cauchy FR, 2=pairwise L2`).
    #[pyo3(signature = (a, b, out, n_a, n_b = 0, dim = 2, op_code = 0, synchronize = false))]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_stat_latent_batch_device(
        &self,
        a: &Bound<'_, PyDeviceBufferF32>,
        b: &Bound<'_, PyDeviceBufferF32>,
        out: &Bound<'_, PyDeviceBufferF32>,
        n_a: u32,
        n_b: u32,
        dim: u32,
        op_code: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        check_no_alias(a, out, "a vs out")?;
        check_no_alias(b, out, "b vs out")?;
        if op_code > 2 {
            return Err(PyValueError::new_err(format!(
                "Invalid stat_latent_batch op_code {} (expected 0..=2)",
                op_code
            )));
        }
        let (in_a_need, in_b_need, out_need, eff_dim) = if op_code == 2 {
            if dim == 0 {
                return Err(PyValueError::new_err(
                    "dim must be > 0 for pairwise Euclidean distance",
                ));
            }
            (
                (n_a as usize)
                    .checked_mul(dim as usize)
                    .ok_or_else(|| PyValueError::new_err("a size overflow"))?,
                (n_b as usize)
                    .checked_mul(dim as usize)
                    .ok_or_else(|| PyValueError::new_err("b size overflow"))?,
                (n_a as usize)
                    .checked_mul(n_b as usize)
                    .ok_or_else(|| PyValueError::new_err("out size overflow"))?,
                dim,
            )
        } else {
            let p = (n_a as usize)
                .checked_mul(2)
                .ok_or_else(|| PyValueError::new_err("pair input overflow"))?;
            (p, p, n_a as usize, 2)
        };
        let a_ref = a.borrow();
        let b_ref = b.borrow();
        let o_ref = out.borrow();
        if a_ref.__len__() < in_a_need || b_ref.__len__() < in_b_need || o_ref.__len__() < out_need
        {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 too small (a={} < {}, b={} < {}, out={} < {})",
                a_ref.__len__(),
                in_a_need,
                b_ref.__len__(),
                in_b_need,
                o_ref.__len__(),
                out_need
            )));
        }
        let _sync = synchronize;
        match (
            self.inner.as_ref(),
            &a_ref.storage,
            &b_ref.storage,
            &o_ref.storage,
        ) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ab, .. },
                DeviceBufferStorage::Cuda { buf: bb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                if std::ptr::eq(ab, bb) {
                    rt.dispatch_stat_latent_batch_device(
                        &ag, &ag, n_a, n_b, eff_dim, op_code, &mut og, _sync,
                    )
                } else {
                    let bg = bb
                        .lock()
                        .map_err(|_| PyValueError::new_err("Device buffer mutex poisoned"))?;
                    rt.dispatch_stat_latent_batch_device(
                        &ag, &bg, n_a, n_b, eff_dim, op_code, &mut og, _sync,
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("stat_latent_batch_device: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ab, .. },
                DeviceBufferStorage::Vulkan { buf: bb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if out_need == 0 {
                    return Ok(());
                }
                let n_out_u32 = u32::try_from(out_need)
                    .map_err(|_| PyValueError::new_err("Output elements exceed u32"))?;
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::StatLatentBatchPushConstants::new(
                    n_a, n_b, eff_dim, op_code,
                );
                if std::ptr::eq(ab, bb) {
                    vk.execute_kernel_persistent(
                        crate::gpu::vulkan::ComputeKernel::StatLatentBatch,
                        &[&ag, &ag, &og],
                        bytemuck::bytes_of(&pc),
                        [n_out_u32.div_ceil(64), 1, 1],
                        _sync,
                    )
                } else {
                    let bg = bb
                        .lock()
                        .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                    vk.execute_kernel_persistent(
                        crate::gpu::vulkan::ComputeKernel::StatLatentBatch,
                        &[&ag, &bg, &og],
                        bytemuck::bytes_of(&pc),
                        [n_out_u32.div_ceil(64), 1, 1],
                        _sync,
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("stat_latent_batch_device: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ad },
                DeviceBufferStorage::Host { data: bd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ag = ad
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                if std::ptr::eq(ad, bd) {
                    crate::gpu::common::cpu_stat_latent_batch_into(
                        &ag[..in_a_need],
                        &ag[..in_b_need],
                        n_a as usize,
                        n_b as usize,
                        eff_dim as usize,
                        op_code,
                        &mut og[..out_need],
                    )
                } else {
                    let bg = bd
                        .lock()
                        .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                    crate::gpu::common::cpu_stat_latent_batch_into(
                        &ag[..in_a_need],
                        &bg[..in_b_need],
                        n_a as usize,
                        n_b as usize,
                        eff_dim as usize,
                        op_code,
                        &mut og[..out_need],
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("stat_latent_batch_device: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// Dispatches NaN-masked 2D curvature (`0`), pullback metric (`1`), or spectral conditioning (`2`).
    /// Accepts a C-contiguous flat 1D `float32` buffer of length `rows*cols` (`op=0`) or `rows*cols*dim` (`op=1,2`).
    #[pyo3(signature = (input, rows, cols, dim = 1, op_code = 0, dr = 1.0, dc = 1.0))]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_manifold_grid_batch(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        rows: usize,
        cols: usize,
        dim: usize,
        op_code: u32,
        dr: f32,
        dc: f32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_1d(py, input, |in_flat| {
            let res = self
                .inner
                .dispatch_manifold_grid_batch(in_flat, rows, cols, dim, op_code, dr, dc)
                .map_err(|e| PyValueError::new_err(format!("manifold_grid_batch failed: {}", e)))?;
            let mut flat = Vec::with_capacity(res.len() * 4);
            for v in res {
                flat.extend_from_slice(&v);
            }
            VersorBufferF32::from_vec_2d(flat, rows * cols, 4)
        })
    }

    /// Dispatches Fisher-Rao Gaussian (`0`), Fisher-Rao Cauchy (`1`), or pairwise Euclidean L2 (`2`).
    /// For `op_code` `0`/`1`, `a` and `b` are `[N, 2]` (or flat `[2*N]`) and output is `[N]`.
    /// For `op_code` `2`, `a` is `[n_a, dim]`, `b` is `[n_b, dim]` (defaults to `a`), and output is `[n_a, n_b]`.
    #[pyo3(signature = (a, b = None, op_code = 0))]
    fn dispatch_stat_latent_batch(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: Option<&Bound<'_, PyAny>>,
        op_code: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_2d(py, a, |a_flat, n_a, dim_a| {
            if let Some(b_obj) = b {
                with_f32_slice_2d(py, b_obj, |b_flat, n_b, dim_b| {
                    if dim_a != dim_b {
                        return Err(PyValueError::new_err(format!(
                            "Feature dimension mismatch (a={}, b={})",
                            dim_a, dim_b
                        )));
                    }
                    let out = self
                        .inner
                        .dispatch_stat_latent_batch(a_flat, b_flat, n_a, n_b, dim_a, op_code)
                        .map_err(|e| {
                            PyValueError::new_err(format!("stat_latent_batch failed: {}", e))
                        })?;
                    if op_code == 2 {
                        VersorBufferF32::from_vec_2d(out, n_a, n_b)
                    } else {
                        Ok(VersorBufferF32::from_vec_1d(out))
                    }
                })
            } else if op_code == 2 {
                let out = self
                    .inner
                    .dispatch_stat_latent_batch(a_flat, a_flat, n_a, n_a, dim_a, 2)
                    .map_err(|e| {
                        PyValueError::new_err(format!("stat_latent_batch failed: {}", e))
                    })?;
                VersorBufferF32::from_vec_2d(out, n_a, n_a)
            } else {
                Err(PyValueError::new_err(
                    "Second argument 'b' is required for Fisher-Rao pair op_code 0 or 1",
                ))
            }
        })
    }

    /// Persistent device-resident dispatch for `spectral_align_batch` (`0..=3`):
    /// `0=walsh_deploy`, `1=dct2_deploy`, `2=procrustes_apply`, `3=isometry_partials`.
    #[pyo3(signature = (a, b, out, n_a, n_b = 0, param0 = 0, param1 = 0, alpha = 0.0, op_code = 0, interp_mode = 0, flags = 0, synchronize = false))]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_spectral_align_batch_device(
        &self,
        a: &PyDeviceBufferF32,
        b: &PyDeviceBufferF32,
        out: &PyDeviceBufferF32,
        n_a: u32,
        n_b: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        op_code: u32,
        interp_mode: u32,
        flags: u32,
        synchronize: bool,
    ) -> PyResult<()> {
        let (in_a_need, in_b_need, out_need, work_items) = match op_code {
            0 => {
                if interp_mode > 1 || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err(PyValueError::new_err(
                        "Invalid walsh_deploy alpha or interp_mode",
                    ));
                }
                let (rows, dim, k, blk) =
                    (n_a as usize, n_b as usize, param0 as usize, param1 as usize);
                if blk < 2
                    || !blk.is_power_of_two()
                    || !dim.is_multiple_of(blk)
                    || k == 0
                    || k > dim
                {
                    return Err(PyValueError::new_err(
                        "Invalid walsh_deploy block_size or top_k",
                    ));
                }
                let rk = rows
                    .checked_mul(k)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let na = k
                    .checked_add(rk)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let nb = rk
                    .checked_add(if (flags & 1) != 0 { dim } else { 0 })
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let on = rows
                    .checked_mul(dim)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                (na, nb, on, on)
            }
            1 => {
                if interp_mode > 1 || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err(PyValueError::new_err(
                        "Invalid dct2_deploy alpha or interp_mode",
                    ));
                }
                let (rows, cols, mr, mc) =
                    (n_a as usize, n_b as usize, param0 as usize, param1 as usize);
                if rows < 2 || cols < 2 || mr == 0 || mc == 0 || mr > rows || mc > cols {
                    return Err(PyValueError::new_err("Invalid dct2_deploy dimensions"));
                }
                let modes = mr
                    .checked_mul(mc)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let on = rows
                    .checked_mul(cols)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                (modes, modes, on, on)
            }
            2 => {
                let (ns, da, db) = (n_a as usize, n_b as usize, param0 as usize);
                let na = ns
                    .checked_mul(da)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let nb = da
                    .checked_mul(db)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                let on = ns
                    .checked_mul(db)
                    .ok_or_else(|| PyValueError::new_err("size overflow"))?;
                if da == 0 || db == 0 {
                    return Err(PyValueError::new_err("dim_a and dim_b must be > 0"));
                }
                (na, nb, on, on)
            }
            3 => {
                let len = n_a as usize;
                let ng = len.div_ceil(64);
                (len, len, ng * 2, len)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid spectral_align_batch op_code {} (expected 0..=3)",
                    op_code
                )));
            }
        };
        if a.__len__() < in_a_need || b.__len__() < in_b_need || out.__len__() < out_need {
            return Err(PyValueError::new_err(format!(
                "DeviceBufferF32 too small (a={} < {}, b={} < {}, out={} < {})",
                a.__len__(),
                in_a_need,
                b.__len__(),
                in_b_need,
                out.__len__(),
                out_need
            )));
        }
        if std::ptr::eq(a, out) || std::ptr::eq(b, out) {
            return Err(PyValueError::new_err(
                "Output buffer must not alias input buffers",
            ));
        }
        match (self.inner.as_ref(), &a.storage, &b.storage, &out.storage) {
            #[cfg(feature = "cuda")]
            (
                UniversalComputeContext::Cuda(rt),
                DeviceBufferStorage::Cuda { buf: ab, .. },
                DeviceBufferStorage::Cuda { buf: bb, .. },
                DeviceBufferStorage::Cuda { buf: ob, .. },
            ) => {
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("CUDA buffer mutex poisoned"))?;
                let mut og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("CUDA buffer mutex poisoned"))?;
                if std::ptr::eq(ab, bb) {
                    rt.dispatch_spectral_align_batch_device(
                        &ag,
                        &ag,
                        n_a,
                        n_b,
                        param0,
                        param1,
                        alpha,
                        op_code,
                        interp_mode,
                        flags,
                        &mut og,
                        synchronize,
                    )
                } else {
                    let bg = bb
                        .lock()
                        .map_err(|_| PyValueError::new_err("CUDA buffer mutex poisoned"))?;
                    rt.dispatch_spectral_align_batch_device(
                        &ag,
                        &bg,
                        n_a,
                        n_b,
                        param0,
                        param1,
                        alpha,
                        op_code,
                        interp_mode,
                        flags,
                        &mut og,
                        synchronize,
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("spectral_align_batch_device: {}", e)))
            }
            #[cfg(feature = "vulkan")]
            (
                UniversalComputeContext::Vulkan(vk, _),
                DeviceBufferStorage::Vulkan { buf: ab, .. },
                DeviceBufferStorage::Vulkan { buf: bb, .. },
                DeviceBufferStorage::Vulkan { buf: ob, .. },
            ) => {
                if work_items == 0 {
                    return Ok(());
                }
                let wi_u32 = u32::try_from(work_items)
                    .map_err(|_| PyValueError::new_err("Work items exceed u32"))?;
                let ag = ab
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let og = ob
                    .lock()
                    .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                let pc = crate::gpu::shaders::SpectralAlignBatchPushConstants::new(
                    n_a,
                    n_b,
                    param0,
                    param1,
                    alpha,
                    op_code,
                    interp_mode,
                    flags,
                );
                if std::ptr::eq(ab, bb) {
                    vk.execute_kernel_persistent(
                        crate::gpu::vulkan::ComputeKernel::SpectralAlignBatch,
                        &[&ag, &ag, &og],
                        bytemuck::bytes_of(&pc),
                        [wi_u32.div_ceil(64), 1, 1],
                        synchronize,
                    )
                } else {
                    let bg = bb
                        .lock()
                        .map_err(|_| PyValueError::new_err("Vulkan buffer mutex poisoned"))?;
                    vk.execute_kernel_persistent(
                        crate::gpu::vulkan::ComputeKernel::SpectralAlignBatch,
                        &[&ag, &bg, &og],
                        bytemuck::bytes_of(&pc),
                        [wi_u32.div_ceil(64), 1, 1],
                        synchronize,
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("spectral_align_batch_device: {}", e)))
            }
            (
                _,
                DeviceBufferStorage::Host { data: ad },
                DeviceBufferStorage::Host { data: bd },
                DeviceBufferStorage::Host { data: od },
            ) => {
                let ag = ad
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                let mut og = od
                    .lock()
                    .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                if std::ptr::eq(ad, bd) {
                    crate::gpu::common::cpu_spectral_align_batch_into(
                        &ag[..in_a_need],
                        &ag[..in_b_need],
                        n_a as usize,
                        n_b as usize,
                        param0 as usize,
                        param1 as usize,
                        alpha,
                        op_code,
                        interp_mode,
                        flags,
                        &mut og[..out_need],
                    )
                } else {
                    let bg = bd
                        .lock()
                        .map_err(|_| PyValueError::new_err("Host buffer mutex poisoned"))?;
                    crate::gpu::common::cpu_spectral_align_batch_into(
                        &ag[..in_a_need],
                        &bg[..in_b_need],
                        n_a as usize,
                        n_b as usize,
                        param0 as usize,
                        param1 as usize,
                        alpha,
                        op_code,
                        interp_mode,
                        flags,
                        &mut og[..out_need],
                    )
                }
                .map_err(|e| PyValueError::new_err(format!("spectral_align_batch_device: {}", e)))
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Err(PyValueError::new_err(
                "Mismatched DeviceBufferF32 storage tier or backend",
            )),
        }
    }

    /// One-shot dispatch for `spectral_align_batch` (`0=walsh_deploy`, `1=dct2_deploy`,
    /// `2=procrustes_apply`, `3=isometry_partials`).
    #[pyo3(signature = (a, b, n_a, n_b = 0, param0 = 0, param1 = 0, alpha = 0.0, op_code = 0, interp_mode = 0, flags = 0))]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_spectral_align_batch(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        n_a: usize,
        n_b: usize,
        param0: usize,
        param1: usize,
        alpha: f32,
        op_code: u32,
        interp_mode: u32,
        flags: u32,
    ) -> PyResult<VersorBufferF32> {
        with_f32_slice_1d(py, a, |a_flat| {
            with_f32_slice_1d(py, b, |b_flat| {
                let out = self
                    .inner
                    .dispatch_spectral_align_batch(
                        a_flat,
                        b_flat,
                        n_a,
                        n_b,
                        param0,
                        param1,
                        alpha,
                        op_code,
                        interp_mode,
                        flags,
                    )
                    .map_err(|e| {
                        PyValueError::new_err(format!("spectral_align_batch failed: {}", e))
                    })?;
                match op_code {
                    0 | 1 => VersorBufferF32::from_vec_2d(out, n_a, n_b),
                    2 => VersorBufferF32::from_vec_2d(out, n_a, param0),
                    3 => VersorBufferF32::from_vec_2d(out, n_a.div_ceil(64), 2),
                    _ => Ok(VersorBufferF32::from_vec_1d(out)),
                }
            })
        })
    }
}

// ============================================================================
// LOW-LEVEL KERNEL, ROTOR, AND SP2 BINDINGS
// ============================================================================

fn extract_f64_2d(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize, usize)> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let rows = shape[0];
            let cols = shape[1];
            let slice = buf
                .as_slice(py)
                .ok_or_else(|| PyBufferError::new_err("Failed to read 2D f64 buffer"))?;
            let out: Vec<f64> = slice.iter().map(|cell| cell.get()).collect();
            return Ok((out, rows, cols));
        }
    }
    let mut flat = Vec::new();
    let mut rows = 0usize;
    let mut expected_cols: Option<usize> = None;
    for row_res in obj.try_iter()? {
        let row_obj = row_res?;
        let mut row_len = 0usize;
        for item_res in row_obj.try_iter()? {
            flat.push(item_res?.extract::<f64>()?);
            row_len += 1;
        }
        if let Some(cols) = expected_cols {
            if row_len != cols {
                return Err(PyValueError::new_err(format!(
                    "Ragged 2D input at row {}: expected {} columns, got {}",
                    rows, cols, row_len
                )));
            }
        } else {
            expected_cols = Some(row_len);
        }
        rows += 1;
    }
    Ok((flat, rows, expected_cols.unwrap_or(0)))
}

/// 64-byte cache-line aligned SoA Clifford block (`scales: [i16; 8]`, Q2.30 magnitudes).
#[pyclass(from_py_object, name = "VrcLine64")]
#[derive(Clone)]
pub struct PyVrcLine64 {
    inner: VrcLine64,
}

#[pymethods]
impl PyVrcLine64 {
    #[new]
    fn new(values: [f64; 8], basis_masks: [u8; 8]) -> Self {
        Self {
            inner: VrcLine64::from_f64_slice(&values, &basis_masks),
        }
    }

    #[classmethod]
    fn from_f32(_cls: &Bound<'_, PyType>, values: [f32; 8], basis_masks: [u8; 8]) -> Self {
        Self {
            inner: VrcLine64::from_f32_slice(&values, &basis_masks),
        }
    }

    fn to_f64_list(&self) -> Vec<f64> {
        self.inner.to_f64_array().to_vec()
    }

    fn to_f32_list(&self) -> Vec<f32> {
        self.inner.to_f32_array().to_vec()
    }

    #[getter]
    fn scales(&self) -> Vec<i16> {
        self.inner.scales.to_vec()
    }

    #[getter]
    fn blades(&self) -> Vec<u8> {
        self.inner.blades.to_vec()
    }

    #[getter]
    fn meta(&self) -> Vec<u8> {
        self.inner.meta.to_vec()
    }

    fn geo_mul(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.geo_mul_auto(&other.inner),
        }
    }

    fn wedge(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.wedge(&other.inner),
        }
    }

    fn left_contraction(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.left_contraction(&other.inner),
        }
    }

    fn add_same_blade(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.add_same_blade(&other.inner),
        }
    }

    fn add_arbitrary_scale(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.add_arbitrary_scale_slow(&other.inner),
        }
    }

    fn versor_sandwich_unit(&self, x: &Self) -> Self {
        Self {
            inner: self.inner.versor_sandwich_unit(&x.inner),
        }
    }
}

/// 64-byte 448-bit exact two's-complement super-accumulator (Kulisch / Mini-Quire).
#[pyclass(from_py_object, name = "VrcQuire64")]
#[derive(Clone)]
pub struct PyVrcQuire64 {
    inner: VrcQuire64,
}

#[pymethods]
impl PyVrcQuire64 {
    #[new]
    #[pyo3(signature = (base_exp = -128))]
    fn new(base_exp: i16) -> Self {
        Self {
            inner: VrcQuire64::with_base_exp(base_exp),
        }
    }

    fn accumulate_f64(&mut self, value: f64) {
        self.inner.accumulate_f64(value);
    }

    fn accumulate_line(&mut self, line: &PyVrcLine64) {
        self.inner.accumulate_line(&line.inner);
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        if self.inner.base_exp != other.inner.base_exp {
            return Err(PyValueError::new_err(format!(
                "VrcQuire64::merge requires matching base_exp ({} vs {})",
                self.inner.base_exp, other.inner.base_exp
            )));
        }
        self.inner.merge(&other.inner);
        Ok(())
    }

    fn to_f64(&self) -> f64 {
        self.inner.to_f64()
    }

    #[getter]
    fn meta(&self) -> u8 {
        self.inner.meta
    }

    #[getter]
    fn count(&self) -> u32 {
        self.inner.count
    }

    #[getter]
    fn base_exp(&self) -> i16 {
        self.inner.base_exp
    }

    #[staticmethod]
    fn dot_f32_exact(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(Self::dot_f32_exact_checked(py, a, b)?.0)
    }

    #[staticmethod]
    fn dot_f32_exact_checked(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, u8)> {
        with_f32_slice_1d(py, a, |sa| {
            with_f32_slice_1d(py, b, |sb| {
                if sa.len() != sb.len() {
                    return Err(PyValueError::new_err(format!(
                        "dot_f32_exact slice length mismatch ({} vs {})",
                        sa.len(),
                        sb.len()
                    )));
                }
                Ok(VrcQuire64::dot_f32_exact_checked(sa, sb))
            })
        })
    }

    #[staticmethod]
    fn sum_f64_exact(values: Vec<f64>) -> f64 {
        VrcQuire64::sum_f64_exact(&values)
    }

    #[staticmethod]
    fn sum_f64_exact_checked(values: Vec<f64>) -> (f64, u8) {
        VrcQuire64::sum_f64_exact_checked(&values)
    }
}

/// Branchless, trigonometry-free `Cl(3, 0)` rotor aligning local `e3` to an internuclear vector.
#[pyclass(from_py_object, name = "Cl3Rotor")]
#[derive(Clone)]
pub struct PyCl3Rotor {
    inner: Cl3Rotor,
}

#[pymethods]
impl PyCl3Rotor {
    #[new]
    #[pyo3(signature = (s = 1.0, b23 = 0.0, b31 = 0.0, b12 = 0.0))]
    fn new(s: f64, b23: f64, b31: f64, b12: f64) -> Self {
        Self {
            inner: Cl3Rotor { s, b23, b31, b12 },
        }
    }

    #[getter]
    fn s(&self) -> f64 {
        self.inner.s
    }

    #[getter]
    fn b23(&self) -> f64 {
        self.inner.b23
    }

    #[getter]
    fn b31(&self) -> f64 {
        self.inner.b31
    }

    #[getter]
    fn b12(&self) -> f64 {
        self.inner.b12
    }

    #[classmethod]
    fn align_z_to_vec(_cls: &Bound<'_, PyType>, dx: f64, dy: f64, dz: f64) -> (Self, f64) {
        let (rotor, r) = Cl3Rotor::align_z_to_vec(dx, dy, dz);
        (Self { inner: rotor }, r)
    }

    #[classmethod]
    fn align_z_to_unit_vec(_cls: &Bound<'_, PyType>, ux: f64, uy: f64, uz: f64) -> Self {
        Self {
            inner: Cl3Rotor::align_z_to_unit_vec(ux, uy, uz),
        }
    }

    fn compose(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.compose(&other.inner),
        }
    }

    fn renormalize(&mut self) {
        self.inner.renormalize();
    }

    fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        self.inner.rotate_vec(v)
    }

    fn to_basis_vectors(&self) -> [[f64; 3]; 3] {
        self.inner.to_basis_vectors()
    }

    fn to_mopac_p_matrix(&self) -> [[f64; 3]; 3] {
        self.inner.to_mopac_p_matrix()
    }

    fn to_d_orbital_matrix(&self) -> [[f64; 5]; 5] {
        self.inner.to_d_orbital_matrix()
    }

    #[staticmethod]
    fn mopac_p_from_vec_with_r(dx: f64, dy: f64, dz: f64, r: f64) -> [[f64; 3]; 3] {
        Cl3Rotor::mopac_p_from_vec_with_r(dx, dy, dz, r)
    }

    #[staticmethod]
    fn mopac_pd_from_vec_with_r(
        dx: f64,
        dy: f64,
        dz: f64,
        r: f64,
    ) -> ([[f64; 3]; 3], [[f64; 5]; 5]) {
        Cl3Rotor::mopac_pd_from_vec_with_r(dx, dy, dz, r)
    }
}

/// Runs Niklasson SP2 spectral purification on a symmetric dense matrix using BCSR sparse algebra.
/// Returns `(density_matrix_2d, diagnostics_dict)`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (fock, atom_orb_offsets, n_occ, tau = 1e-9, max_iter = 40, diff_tol = 1e-7, trace_tol = 2e-9, parallel = true))]
fn solve_sp2_dense(
    py: Python<'_>,
    fock: &Bound<'_, PyAny>,
    atom_orb_offsets: Vec<u32>,
    n_occ: usize,
    tau: f64,
    max_iter: usize,
    diff_tol: f64,
    trace_tol: f64,
    parallel: bool,
) -> PyResult<(Vec<Vec<f64>>, Py<PyDict>)> {
    let (flat, rows, cols) = extract_f64_2d(py, fock)?;
    if rows == 0 || rows != cols {
        return Err(PyValueError::new_err(format!(
            "solve_sp2_dense requires a non-empty square matrix, got [{}, {}]",
            rows, cols
        )));
    }
    if flat.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "solve_sp2_dense requires all finite entries in fock",
        ));
    }
    if atom_orb_offsets.len() < 2 {
        return Err(PyValueError::new_err(
            "atom_orb_offsets must contain at least 2 entries",
        ));
    }
    if atom_orb_offsets[0] != 0 {
        return Err(PyValueError::new_err("atom_orb_offsets must start at 0"));
    }
    for pair in atom_orb_offsets.windows(2) {
        if pair[1] <= pair[0] {
            return Err(PyValueError::new_err(
                "atom_orb_offsets must be strictly increasing",
            ));
        }
    }
    if *atom_orb_offsets.last().unwrap() as usize != rows {
        return Err(PyValueError::new_err(format!(
            "atom_orb_offsets final entry ({}) must match matrix dimension ({})",
            atom_orb_offsets.last().unwrap(),
            rows
        )));
    }
    if n_occ > rows {
        return Err(PyValueError::new_err(format!(
            "n_occ ({}) cannot exceed matrix dimension ({})",
            n_occ, rows
        )));
    }

    let cfg = Sp2Config {
        tau,
        max_iter,
        diff_tol,
        trace_tol,
        parallel,
    };
    let res = solve_sp2_bcsr(&flat, &atom_orb_offsets, rows, n_occ, &cfg);
    let dense = res.density.to_dense_row_major();
    let matrix: Vec<Vec<f64>> = dense.chunks_exact(rows).map(|r| r.to_vec()).collect();
    let diag = PyDict::new(py);
    diag.set_item("iterations", res.diagnostics.iterations)?;
    diag.set_item("converged", res.diagnostics.converged)?;
    diag.set_item("gershgorin_min", res.diagnostics.gershgorin_min)?;
    diag.set_item("gershgorin_max", res.diagnostics.gershgorin_max)?;
    diag.set_item("final_diff_frob", res.diagnostics.final_diff_frob)?;
    diag.set_item("final_trace", res.diagnostics.final_trace)?;
    diag.set_item("final_nnz_blocks", res.diagnostics.final_nnz_blocks)?;
    diag.set_item("final_block_density", res.diagnostics.final_block_density)?;
    Ok((matrix, diag.unbind()))
}

/// Native PyO3 module definition for `versorc_math`.
#[pymodule]
pub fn _versorc_math(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VersorBufferF32>()?;
    m.add_class::<VersorBufferI32>()?;
    m.add_class::<manifold_bindings::VersorBufferF64>()?;
    m.add_class::<PyCl3>()?;
    m.add_class::<PyCl2>()?;
    m.add_class::<PyPgaMotor>()?;
    m.add_class::<PyPgaPoint>()?;
    m.add_class::<PyPgaPlane>()?;
    m.add_class::<PyPgaLine>()?;
    m.add_class::<PyQuaternion>()?;
    m.add_class::<PyDualQuaternion>()?;
    m.add_class::<PyCgaPoint>()?;
    m.add_class::<PyCgaSphere>()?;
    m.add_class::<PyCgaCircle>()?;
    m.add_class::<PyCgaConformalMotor>()?;
    m.add_class::<PyStaVector>()?;
    m.add_class::<PyStaSpinor>()?;
    m.add_class::<PyDyadicWalshVersor>()?;
    m.add_class::<PyClifford3BitTensor>()?;
    m.add_class::<PyPoincarePoint>()?;
    m.add_class::<PyPoincarePoint64>()?;
    m.add_class::<PyCayleyKleinSpace>()?;
    m.add_class::<PyVrcLine64>()?;
    m.add_class::<PyVrcQuire64>()?;
    m.add_class::<PyCl3Rotor>()?;
    m.add_function(wrap_pyfunction!(get_e8_roots, m)?)?;
    m.add_function(wrap_pyfunction!(project_to_e8, m)?)?;
    m.add_function(wrap_pyfunction!(project_to_d8, m)?)?;
    m.add_function(wrap_pyfunction!(get_lloyd_max_3bit_centroids, m)?)?;
    m.add_function(wrap_pyfunction!(fwht, m)?)?;
    m.add_function(wrap_pyfunction!(solve_sp2_dense, m)?)?;

    m.add_class::<PyGpuComputeContext>()?;
    m.add_class::<PyDeviceBufferF32>()?;
    m.add("UniversalComputeContext", m.getattr("GpuComputeContext")?)?;

    manifold_bindings::register_submodules(_py, m)?;

    Ok(())
}
