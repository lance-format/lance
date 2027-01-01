// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use arrow::array::{Array, UInt64Array, make_array};
use arrow::compute::kernels::cast::cast_with_options;
use arrow::compute::{CastOptions, cast};
use arrow::datatypes::DataType;
use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_data::ArrayData;
use lance_table::format::RowIdMeta;
use lance_table::rowids::{RowIdSequence, read_row_ids, write_row_ids};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyRange, PyRangeMethods, PySequence, PyString, PyTuple};
use pyo3::{CastError, IntoPyObjectExt, PyTypeInfo, ffi, intern};

use crate::error::PythonErrorExt;
use crate::fragment::PyRowIdMeta;

/// The number of row ids shown in `RowIdSequence.__repr__` before eliding.
const REPR_PREVIEW_LEN: usize = 10;

/// A sequence of stable row ids belonging to a single fragment.
#[pyclass(name = "RowIdSequence", module = "lance.fragment")]
pub struct PyRowIdSequence(pub RowIdSequence);

#[pymethods]
impl PyRowIdSequence {
    #[new]
    fn new(row_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let sequence = match contiguous_range(row_ids)? {
            // A `Range` segment is the most compact encoding, and taking it
            // directly avoids materializing the ids of a large range.
            Some(range) if range.is_empty() => RowIdSequence::new(),
            Some(range) => RowIdSequence::from(range),
            None => RowIdSequence::try_from_iter(extract_row_ids(row_ids)?).infer_error()?,
        };
        Ok(Self(sequence))
    }

    /// Read back the sequence stored inline in fragment row id metadata.
    #[staticmethod]
    fn from_inline_metadata(metadata: PyRef<'_, PyRowIdMeta>) -> PyResult<Self> {
        match &metadata.0 {
            RowIdMeta::Inline(data) => read_row_ids(data).infer_error().map(Self),
            RowIdMeta::Column => Err(PyNotImplementedError::new_err(
                "Row ids stored outside the manifest cannot be read into a RowIdSequence",
            )),
        }
    }

    /// Encode the sequence as row id metadata stored inline in the manifest.
    fn to_inline_metadata(&self) -> PyRowIdMeta {
        PyRowIdMeta(RowIdMeta::Inline(write_row_ids(&self.0).into()))
    }

    fn to_pyarrow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let array = UInt64Array::from(self.0.iter().collect::<Vec<u64>>());
        array.into_data().to_pyarrow(py)
    }

    fn __len__(&self) -> usize {
        self.0.len() as usize
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyRowIdSequenceIterator>> {
        let row_ids: Vec<u64> = self.0.iter().collect();
        Py::new(py, PyRowIdSequenceIterator(row_ids.into_iter()))
    }

    fn __repr__(&self) -> String {
        let len = self.0.len();
        let preview = self
            .0
            .iter()
            .take(REPR_PREVIEW_LEN)
            .map(|row_id| row_id.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        if len > REPR_PREVIEW_LEN as u64 {
            format!("RowIdSequence([{}, ...], len={})", preview, len)
        } else {
            format!("RowIdSequence([{}])", preview)
        }
    }

    fn __richcmp__(
        &self,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        let equal = self.0 == other.borrow().0;
        match op {
            CompareOp::Eq => equal.into_py_any(py),
            CompareOp::Ne => (!equal).into_py_any(py),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let from_inline_metadata = PyModule::import(py, "lance.fragment")?
            .getattr("RowIdSequence")?
            .getattr("from_inline_metadata")?
            .extract()?;
        let metadata = Py::new(py, self.to_inline_metadata())?;
        let state = PyTuple::new(py, [metadata])?.extract()?;
        Ok((from_inline_metadata, state))
    }
}

/// The row ids are materialized up front because `RowIdSequence::iter` borrows
/// the sequence and a `#[pyclass]` cannot hold a borrowing iterator.
///
/// Refilling a bounded buffer from `RowIdSequence::slice` looks like the way to
/// avoid that, but it is quadratic: slicing takes an absolute offset, and for
/// the gapped `RangeWithHoles` and `RangeWithBitmap` encodings the slice skips
/// its prefix one element at a time. Making iteration both lazy and linear
/// needs a forward cursor over the private segments, which belongs in
/// `lance-table` rather than here. Bulk callers should use `to_pyarrow`.
#[pyclass(name = "RowIdSequenceIterator", module = "lance.fragment")]
pub struct PyRowIdSequenceIterator(std::vec::IntoIter<u64>);

#[pymethods]
impl PyRowIdSequenceIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<u64> {
        slf.0.next()
    }
}

/// Recognize a `range` with a step of one, whose row ids need no materialization.
///
/// Returns `None` for anything else, including strided and descending ranges,
/// which are handled by the general iterable path.
fn contiguous_range(ob: &Bound<'_, PyAny>) -> PyResult<Option<Range<u64>>> {
    let Ok(range) = ob.cast::<PyRange>() else {
        return Ok(None);
    };
    // Bounds are read as `isize`. A range reaching past that is well beyond any
    // dataset's row count, so it falls through to the element-wise path, which
    // reads each value as a u64, rather than failing.
    let (Ok(start), Ok(stop), Ok(step)) = (range.start(), range.stop(), range.step()) else {
        return Ok(None);
    };
    if step != 1 {
        return Ok(None);
    }
    if start < 0 {
        return Err(PyValueError::new_err(format!(
            "Row ids must be non-negative, but the range starts at {}",
            start
        )));
    }
    if stop <= start {
        return Ok(Some(0..0));
    }
    Ok(Some(start as u64..stop as u64))
}

// For shorter lists, transferring the allocation costs more than it saves.
const MIN_PREPARED_POSITIONS: usize = 1024;

/// Transfer the validated buffer to take without copying it across Python.
#[pyclass(name = "_TakePositions", module = "lance.lance")]
struct TakePositions(Option<Vec<u64>>);

/// Return a prepared buffer, None for a validated list, or the first index
/// that needs Python validation. Never invoke a custom __index__ here.
#[pyfunction(name = "_validate_take_list")]
pub(crate) fn validate_take_list(values: &Bound<'_, PyList>, prepare: bool) -> PyResult<Py<PyAny>> {
    let py = values.py();
    let mut checked = values.iter().map(|value| {
        if value.is_exact_instance_of::<PyInt>() {
            // Defer overflow until Python has checked for nulls and negatives.
            value.extract::<u64>().ok()
        } else {
            None
        }
    });
    if !prepare || values.len() < MIN_PREPARED_POSITIONS {
        return checked.position(|v| v.is_none()).into_py_any(py);
    }

    let mut positions = Vec::new();
    for value in checked {
        let Some(value) = value else {
            return positions.len().into_py_any(py);
        };
        // Avoid allocating for lists that start with a non-integer.
        if positions.is_empty() && positions.try_reserve_exact(values.len()).is_err() {
            return validate_take_list(values, false);
        }
        positions.push(value);
    }
    TakePositions(Some(positions)).into_py_any(py)
}

pub(crate) fn extract_sequence_positions(ob: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(prepared) = ob.cast::<TakePositions>() {
        return prepared
            .try_borrow_mut()?
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("take positions already consumed"));
    }
    ob.extract()
}

fn extract_row_ids(ob: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let py = ob.py();
    if ob.hasattr(intern!(py, "__arrow_c_array__"))? {
        return row_ids_from_arrow(ob);
    }
    // A `pyarrow.ChunkedArray`, such as a `_rowid` column taken from a table.
    let chunks = intern!(py, "chunks");
    if ob.hasattr(chunks)? {
        let mut row_ids = Vec::new();
        for chunk in ob.getattr(chunks)?.try_iter()? {
            row_ids.extend(row_ids_from_arrow(&chunk?)?);
        }
        return Ok(row_ids);
    }

    let iter = ob.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "Row ids must be an iterable of integers or an Arrow array, but got {}",
            ob.get_type().name().map_or_else(
                |_| "an object of unknown type".to_string(),
                |name| name.to_string()
            )
        ))
    })?;
    iter.map(|row_id| row_id?.extract::<u64>()).collect()
}

fn row_ids_from_arrow(array: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let array = make_array(ArrayData::from_pyarrow_bound(array)?);
    if !array.data_type().is_integer() {
        return Err(PyTypeError::new_err(format!(
            "Row ids must be an array of integers, but got an array of type {}",
            array.data_type()
        )));
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "Row ids must not be null, but the array has {} null values",
            array.null_count()
        )));
    }

    // `safe: false` so that negative values raise instead of wrapping around
    // into the top of the row id space.
    let cast_options = CastOptions {
        safe: false,
        ..Default::default()
    };
    let array = cast_with_options(&array, &DataType::UInt64, &cast_options)
        .map_err(|err| PyValueError::new_err(format!("Row ids must fit in a uint64: {}", err)))?;
    Ok(array.as_primitive::<UInt64Type>().values().to_vec())
}

/// Read absolute positions from Arrow integer buffers; keep PyO3's sequence
/// conversion for other inputs, including extension scalars with `__index__`.
pub(crate) fn extract_take_positions(ob: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if ob.is_instance_of::<PyList>()
        || ob.is_instance_of::<PyTuple>()
        || ob.is_instance_of::<TakePositions>()
    {
        return extract_sequence_positions(ob);
    }
    let py = ob.py();
    let pyarrow = PyModule::import(py, "pyarrow")?;
    let ty = ob.get_type();
    let chunked = ty.is_subclass(&pyarrow.getattr("ChunkedArray")?)?;
    if chunked {
        if !pyarrow
            .getattr("types")?
            .call_method1("is_integer", (ob.getattr("type")?,))?
            .is_truthy()?
        {
            return ob.extract();
        }
    } else if !ty.is_subclass(&pyarrow.getattr("IntegerArray")?)? {
        return ob.extract();
    }

    let mut positions = Vec::with_capacity(ob.len()?);
    if chunked {
        for chunk in ob.call_method0("iterchunks")?.try_iter()? {
            append_arrow_row_ids(&chunk?, &mut positions)?;
        }
    } else {
        append_arrow_row_ids(ob, &mut positions)?;
    }
    Ok(positions)
}

/// Read the row ids passed to `take_rows`: a `pyarrow.Array` or
/// `pyarrow.ChunkedArray` of integers, or a sequence of integers. Arrow integers
/// are read from their buffers, without a Python call per value. Errors match
/// PyO3's `Vec<u64>` conversion, not [`extract_row_ids`]: a null row id raises
/// a `TypeError` and a negative one an `OverflowError`, both with its position.
pub(crate) fn extract_take_row_ids(ob: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let py = ob.py();
    let pyarrow = PyModule::import(py, "pyarrow")?;
    let scalar_type = pyarrow.getattr("Scalar")?;
    // The actual type, as `isinstance` may read a sequence's `__class__`.
    let ob_type = ob.get_type();
    let chunks = if ob_type.is_subclass(&pyarrow.getattr("Array")?)? {
        None
    } else if ob_type.is_subclass(&pyarrow.getattr("ChunkedArray")?)? {
        Some(ob.getattr(intern!(py, "chunks"))?)
    } else {
        return extract_sequence_row_ids(ob, &scalar_type);
    };
    let len = ob.len()?;
    if len == 0 {
        return Ok(Vec::new());
    }
    // An extension array's storage need not hold its row ids, which its
    // scalars' `__index__`, if any, defines instead.
    let data_type = ob.getattr(intern!(py, "type"))?;
    if data_type.is_instance(&pyarrow.getattr("BaseExtensionType")?)? {
        return extract_sequence_row_ids(ob, &scalar_type);
    }
    let mut row_ids = Vec::with_capacity(len);
    match chunks {
        None => append_arrow_row_ids(ob, &mut row_ids)?,
        Some(chunks) => {
            for chunk in chunks.try_iter()? {
                append_arrow_row_ids(&chunk?, &mut row_ids)?;
            }
        }
    }
    Ok(row_ids)
}

/// Convert a sequence as PyO3 converts a `Vec<u64>` argument, reading each
/// element's integer once, and name the position of a null or negative element.
fn extract_sequence_row_ids(
    ob: &Bound<'_, PyAny>,
    scalar_type: &Bound<'_, PyAny>,
) -> PyResult<Vec<u64>> {
    let py = ob.py();
    if ob.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
    }
    // SAFETY: `ob` is a live object, and `PySequence_Check` cannot fail. Unlike
    // a `PySequence` cast, it accepts NumPy arrays, as PyO3's `Vec` conversion does.
    if unsafe { ffi::PySequence_Check(ob.as_ptr()) } == 0 {
        return Err(
            CastError::new(ob.as_borrowed(), PySequence::type_object(py).into_any()).into(),
        );
    }
    let mut row_ids = Vec::with_capacity(ob.len().unwrap_or(0));
    for (position, row_id) in ob.try_iter()?.enumerate() {
        let row_id = row_id?;
        // An exact `int` is its own integer, so a plain list skips these checks.
        let index = if row_id.is_exact_instance_of::<PyInt>() {
            row_id
        } else {
            // A null Arrow scalar is checked first, as an extension scalar's
            // `__index__` may still return an integer for it.
            let is_null_scalar = row_id.get_type().is_subclass(scalar_type)?
                && !row_id.getattr(intern!(py, "is_valid"))?.is_truthy()?;
            if row_id.is_none() || is_null_scalar {
                return Err(null_row_id_error(position));
            }
            // SAFETY: `row_id` is a live object, and `PyNumber_Index` returns a
            // new reference or null with a Python error set.
            unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(row_id.as_ptr())) }?
        };
        match index.extract::<u64>() {
            Ok(value) => row_ids.push(value),
            Err(_) if index.lt(0)? => return Err(negative_row_id_error(position, index)),
            Err(err) => return Err(err),
        }
    }
    Ok(row_ids)
}

/// Append an Arrow integer array's values to `row_ids`. Error positions count
/// from the start of `row_ids`, so they stay correct across chunks.
fn append_arrow_row_ids(array: &Bound<'_, PyAny>, row_ids: &mut Vec<u64>) -> PyResult<()> {
    let array = make_array(ArrayData::from_pyarrow_bound(array)?);
    // PyArrow infers the null type for empty or all-null input, such as
    // `pa.array([])` or `pa.array([None])`, so both are checked before the type.
    if array.is_empty() {
        return Ok(());
    }
    let start = row_ids.len();
    if let Some(offset) = array
        .logical_nulls()
        .and_then(|nulls| nulls.iter().position(|is_valid| !is_valid))
    {
        return Err(null_row_id_error(start + offset));
    }
    let data_type = array.data_type();
    if !data_type.is_integer() {
        return Err(PyTypeError::new_err(format!(
            "Row ids must be an array of integers, but got an array of type {data_type}"
        )));
    }

    // Widening to the 64-bit type of the same signedness is lossless.
    let signed = data_type.is_signed_integer();
    let widened_type = if signed {
        DataType::Int64
    } else {
        DataType::UInt64
    };
    let array = cast(&array, &widened_type).map_err(|err| {
        PyValueError::new_err(format!(
            "Row ids of type {data_type} could not be read as {widened_type}: {err}"
        ))
    })?;
    if signed {
        let values = array.as_primitive::<Int64Type>().values();
        if let Some(offset) = values.iter().position(|&value| value < 0) {
            return Err(negative_row_id_error(start + offset, values[offset]));
        }
        row_ids.extend(values.iter().map(|&value| value as u64));
    } else {
        row_ids.extend_from_slice(array.as_primitive::<UInt64Type>().values());
    }
    Ok(())
}

fn null_row_id_error(position: usize) -> PyErr {
    PyTypeError::new_err(format!(
        "Row ids must not be null, but the row id at position {position} is null"
    ))
}

fn negative_row_id_error(position: usize, value: impl std::fmt::Display) -> PyErr {
    PyOverflowError::new_err(format!(
        "Row ids must be non-negative, but the row id at position {position} is {value}"
    ))
}
