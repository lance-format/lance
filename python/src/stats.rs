// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Python binding for the Arrow statistics accumulator.
//!
//! The math stays in `lance_arrow::stats`. This module only converts PyArrow
//! arrays and scalars.

use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::{Array, make_array};
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field};
use lance_arrow::bfloat16::BFLOAT16_EXT_NAME;
use lance_arrow::scalar::ArrowScalar;
use lance_arrow::stats::Statistics as ArrowStatistics;
use lance_arrow::stats::StatisticsAccumulator as ArrowAccumulator;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Snapshot of accumulated Arrow statistics.
///
/// `min` and `max` are PyArrow scalars. They are ``None`` when no value
/// contributes to the extrema (every value was null or NaN). ``nan_count``
/// and ``negative_nan_count`` are ``None`` for types that do not track a NaN
/// sign split; that is not the same as zero. ``item_nulls`` is ``None`` for
/// non-list types.
#[pyclass(
    name = "Statistics",
    module = "lance.arrow",
    get_all,
    skip_from_py_object
)]
pub struct Statistics {
    /// Minimum non-null, non-NaN value, or ``None``.
    pub min: Option<Py<PyAny>>,
    /// Maximum non-null, non-NaN value, or ``None``.
    pub max: Option<Py<PyAny>>,
    /// Logical null count.
    pub null_count: u64,
    /// NaN count. ``None`` for non-float types.
    pub nan_count: Option<u64>,
    /// NaNs with the sign bit set. ``None`` when the sign split is not tracked.
    pub negative_nan_count: Option<u64>,
    /// Null items inside list values. ``None`` for non-list types.
    pub item_nulls: Option<u64>,
    /// Arrow buffer bytes seen by the accumulator.
    pub buffer_memory: u64,
}

#[pymethods]
impl Statistics {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Statistics(min={}, max={}, null_count={}, nan_count={:?}, negative_nan_count={:?}, item_nulls={:?}, buffer_memory={})",
            format_optional(py, &self.min)?,
            format_optional(py, &self.max)?,
            self.null_count,
            self.nan_count,
            self.negative_nan_count,
            self.item_nulls,
            self.buffer_memory,
        ))
    }
}

/// Accumulate min, max, null, and NaN statistics for arrays of one data type.
///
/// Wraps the accumulator the writer uses for zone statistics. NaNs of either
/// sign are excluded from min and max. Negative NaNs are counted separately.
/// Logical nulls are counted, and list arrays also count null items.
///
/// ``statistics`` returns a snapshot and leaves this object usable, so later
/// ``update`` calls keep accumulating. ``finish`` returns the same snapshot
/// and consumes the accumulator.
///
/// Examples
/// --------
/// ```python
/// import pyarrow as pa
/// import lance.arrow as la
///
/// acc = la.StatisticsAccumulator(pa.float64())
/// acc.update(pa.array([1.0, None, float("nan")]))
/// stats = acc.statistics()
/// ```
#[pyclass(
    name = "StatisticsAccumulator",
    module = "lance.arrow",
    skip_from_py_object
)]
pub struct StatisticsAccumulator {
    inner: Option<ArrowAccumulator>,
}

#[pymethods]
impl StatisticsAccumulator {
    /// Create an accumulator for arrays of ``data_type``.
    ///
    /// Lance ``BFloat16Type`` keeps that extension identity. The storage type
    /// is ``fixed_size_binary[2]``, which is a different accumulator type.
    #[new]
    fn new(data_type: &Bound<'_, PyAny>) -> PyResult<Self> {
        let field = field_from_pyarrow_type(data_type)?;
        Ok(Self {
            inner: Some(ArrowAccumulator::new_for_field(&field)),
        })
    }

    /// Fold ``array`` into the accumulator.
    ///
    /// An empty array is a no-op. A data type other than the constructor type
    /// raises ``ValueError``. Lance bfloat16 and plain two-byte binary are
    /// different types.
    fn update(&mut self, array: &Bound<'_, PyAny>) -> PyResult<()> {
        let field = field_from_pyarrow_type(&array.getattr("type")?)?;
        let data = ArrayData::from_pyarrow_bound(array)?;
        let array = make_array(data);
        self.inner_mut()?
            .update_for_field(&array, &field)
            .map_err(arrow_to_py)
    }

    /// Return the current statistics without consuming this accumulator.
    fn statistics(&self, py: Python<'_>) -> PyResult<Statistics> {
        let inner = self.inner_ref()?;
        statistics_to_py(py, &inner.statistics(), inner.is_bfloat16())
    }

    /// Return the current statistics and consume this accumulator.
    ///
    /// Further ``update``, ``statistics``, or ``finish`` calls raise
    /// ``ValueError``.
    fn finish(&mut self, py: Python<'_>) -> PyResult<Statistics> {
        let bfloat16 = self.inner_ref()?.is_bfloat16();
        let inner = self.inner.take().ok_or_else(consumed_err)?;
        statistics_to_py(py, &inner.finish(), bfloat16)
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(inner)
                if inner.is_bfloat16()
                    && matches!(inner.data_type(), DataType::FixedSizeBinary(2)) =>
            {
                format!("StatisticsAccumulator(data_type={BFLOAT16_EXT_NAME})")
            }
            Some(inner) => format!("StatisticsAccumulator(data_type={})", inner.data_type()),
            None => "StatisticsAccumulator(finished)".to_string(),
        }
    }
}

impl StatisticsAccumulator {
    fn inner_mut(&mut self) -> PyResult<&mut ArrowAccumulator> {
        self.inner.as_mut().ok_or_else(consumed_err)
    }

    fn inner_ref(&self) -> PyResult<&ArrowAccumulator> {
        self.inner.as_ref().ok_or_else(consumed_err)
    }
}

fn consumed_err() -> PyErr {
    PyValueError::new_err("StatisticsAccumulator.finish() has already consumed this accumulator")
}

fn arrow_to_py(err: ArrowError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn field_from_pyarrow_type(data_type: &Bound<'_, PyAny>) -> PyResult<Field> {
    let py = data_type.py();
    let field = py
        .import("pyarrow")?
        .call_method1("field", ("", data_type))?;
    Field::from_pyarrow_bound(&field).map_err(|err| PyValueError::new_err(err.to_string()))
}

fn statistics_to_py(
    py: Python<'_>,
    stats: &ArrowStatistics,
    bfloat16: bool,
) -> PyResult<Statistics> {
    Ok(Statistics {
        min: scalar_to_py(py, stats.min.as_ref(), bfloat16)?,
        max: scalar_to_py(py, stats.max.as_ref(), bfloat16)?,
        null_count: stats.null_count,
        nan_count: stats.nan_count,
        negative_nan_count: stats.negative_nan_count,
        item_nulls: stats.item_nulls,
        buffer_memory: stats.buffer_memory,
    })
}

fn scalar_to_py(
    py: Python<'_>,
    scalar: Option<&ArrowScalar>,
    bfloat16: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let Some(scalar) = scalar else {
        return Ok(None);
    };
    let py_array = scalar.as_array().to_data().to_pyarrow(py)?;
    let py_array = if bfloat16 {
        let bf16_type = py.import("lance.arrow")?.getattr("BFloat16Type")?.call0()?;
        py.import("pyarrow")?
            .getattr("ExtensionArray")?
            .call_method1("from_storage", (bf16_type, py_array))?
    } else {
        py_array
    };
    Ok(Some(py_array.get_item(0)?.unbind()))
}

fn format_optional(py: Python<'_>, value: &Option<Py<PyAny>>) -> PyResult<String> {
    match value {
        Some(value) => value.bind(py).repr()?.extract(),
        None => Ok("None".to_string()),
    }
}
