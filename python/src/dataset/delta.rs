// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Python dataset delta bindings.

use std::future::Future;

use arrow::pyarrow::IntoPyArrow;
use arrow_array::RecordBatchReader;
use chrono::{DateTime, Utc};
use lance::dataset::delta::DeltaScanOptions;
use lance::dataset::scanner::DatasetRecordBatchStream;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use crate::error::PythonErrorExt;
use crate::reader::LanceReader;
use crate::rt;
use crate::utils::PyLance;

// -------------------- Delta API Bindings --------------------

#[pyclass(name = "DatasetDelta", module = "_lib", subclass)]
pub struct DatasetDelta {
    inner: lance::dataset::delta::DatasetDelta,
}

fn delta_scan_options(columns: Option<Vec<String>>) -> DeltaScanOptions {
    let options = DeltaScanOptions::default();
    match columns {
        Some(columns) => options.with_columns(columns),
        None => options,
    }
}

fn read_rows(
    py: Python<'_>,
    scan: impl Future<Output = lance::Result<DatasetRecordBatchStream>> + Send,
) -> PyResult<Bound<'_, PyAny>> {
    let stream = rt().block_on(None, scan)?.infer_error()?;
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(LanceReader::from_stream(stream));
    reader.into_pyarrow(py)
}

#[pymethods]
impl DatasetDelta {
    /// List transactions between begin_version+1 and end_version.
    fn list_transactions(
        &self,
    ) -> PyResult<Vec<PyLance<lance::dataset::transaction::Transaction>>> {
        let txs = rt()
            .block_on(None, self.inner.list_transactions())?
            .infer_error()?;
        Ok(txs.into_iter().map(PyLance).collect())
    }

    /// Count row changes without reading user columns.
    fn change_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = rt()
            .block_on(None, self.inner.change_counts())?
            .infer_error()?;
        let result = PyDict::new(py);
        result.set_item("inserted", counts.inserted)?;
        result.set_item("updated", counts.updated)?;
        result.set_item("deleted", counts.deleted)?;
        Ok(result)
    }

    /// Get inserted rows between begin_version (exclusive) and end_version (inclusive) as a stream reader.
    #[pyo3(signature = (columns=None))]
    fn get_inserted_rows<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = delta_scan_options(columns);
        read_rows(py, self.inner.get_inserted_rows_with_options(&options))
    }

    /// Get updated rows between begin_version (exclusive) and end_version (inclusive) as a stream reader.
    #[pyo3(signature = (columns=None))]
    fn get_updated_rows<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = delta_scan_options(columns);
        read_rows(py, self.inner.get_updated_rows_with_options(&options))
    }

    /// Get inserted and updated rows between begin_version (exclusive) and end_version (inclusive).
    ///
    /// Requires stable row ids on the dataset.
    #[pyo3(signature = (columns=None))]
    fn get_upserted_rows<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = delta_scan_options(columns);
        read_rows(py, self.inner.get_upserted_rows_with_options(&options))
    }

    /// Get the row ids deleted between begin_version (exclusive) and end_version (inclusive) as a stream reader.
    ///
    /// Requires stable row ids on the dataset.
    fn get_deleted_row_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        read_rows(py, self.inner.get_deleted_row_ids())
    }

    /// Get the deleted rows as of begin_version (exclusive) as a stream reader.
    ///
    /// Requires stable row ids and a retained begin version.
    #[pyo3(signature = (columns=None))]
    fn get_deleted_rows<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = delta_scan_options(columns);
        read_rows(py, self.inner.get_deleted_rows_with_options(&options))
    }
}

#[pyclass(
    name = "DatasetDeltaBuilder",
    module = "_lib",
    subclass,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct DatasetDeltaBuilder {
    builder: lance::dataset::delta::DatasetDeltaBuilder,
}

impl DatasetDeltaBuilder {
    pub(super) fn new(builder: lance::dataset::delta::DatasetDeltaBuilder) -> Self {
        Self { builder }
    }
}

#[pymethods]
impl DatasetDeltaBuilder {
    #[pyo3(signature = (version))]
    fn compared_against_version(&self, version: u64) -> Self {
        Self {
            builder: self.builder.clone().compared_against_version(version),
        }
    }

    #[pyo3(signature = (begin_version))]
    fn with_begin_version(&self, begin_version: u64) -> Self {
        Self {
            builder: self.builder.clone().with_begin_version(begin_version),
        }
    }

    #[pyo3(signature = (end_version))]
    fn with_end_version(&self, end_version: u64) -> Self {
        Self {
            builder: self.builder.clone().with_end_version(end_version),
        }
    }

    fn with_expected_begin_version(&self, version: u64) -> Self {
        Self {
            builder: self.builder.clone().with_expected_begin_version(version),
        }
    }

    fn with_expected_end_version(&self, version: u64) -> Self {
        Self {
            builder: self.builder.clone().with_expected_end_version(version),
        }
    }

    #[pyo3(signature = (timestamp))]
    fn with_begin_date(&self, timestamp: DateTime<Utc>) -> Self {
        // Chronology uses the caller's instant. Expanding first would turn
        // equal dates into (t + 1000ns, t + 999ns) and the range check would
        // reject that window. The next microsecond is the exclusive start, so
        // every commit in this one is dropped.
        let expanded = lance::dataset::delta::exclusive_begin_for_microsecond(timestamp);
        Self {
            builder: self
                .builder
                .clone()
                .with_caller_begin_date(timestamp)
                .with_begin_date(expanded),
        }
    }

    #[pyo3(signature = (timestamp))]
    fn with_end_date(&self, timestamp: DateTime<Utc>) -> Self {
        // Same order as `with_begin_date`. One nanosecond before the next
        // microsecond keeps every commit in this one. Python datetime cannot
        // represent that nanosecond.
        let expanded = lance::dataset::delta::inclusive_end_for_microsecond(timestamp);
        Self {
            builder: self
                .builder
                .clone()
                .with_caller_end_date(timestamp)
                .with_end_date(expanded),
        }
    }

    fn build(&self) -> PyResult<DatasetDelta> {
        let delta = self.builder.clone().build().infer_error()?;
        Ok(DatasetDelta { inner: delta })
    }
}
