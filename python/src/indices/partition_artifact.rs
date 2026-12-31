// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroUsize;

use arrow::pyarrow::PyArrowType;
use arrow_array::RecordBatch;
use lance::index::vector::PartitionArtifactBuilder;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;
use tokio::sync::Mutex;

use crate::dataset::extract_in_range;
use crate::error::PythonErrorExt;
use crate::rt;

fn extract_non_bool_usize(key: &str, value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{key} must be an integer, not bool"
        )));
    }
    extract_in_range(key, value)
}

/// Write encoded IVF-PQ partitions as an artifact for index creation.
///
/// Supply a dedicated, empty URI with exclusive access until ``finish``
/// completes. Dropping or closing an unfinished builder discards its staging
/// state without publishing a manifest, though bucket files already written
/// may remain on disk for the caller to clean up.
#[pyclass(name = "PartitionArtifactBuilder", module = "lance.indices")]
pub(super) struct PyPartitionArtifactBuilder {
    inner: Mutex<Option<PartitionArtifactBuilder>>,
}

impl PyPartitionArtifactBuilder {
    fn busy_error() -> PyErr {
        PyRuntimeError::new_err("partition artifact builder already has an operation in progress")
    }

    fn closed_error() -> PyErr {
        PyRuntimeError::new_err("partition artifact builder is closed")
    }
}

#[pymethods]
impl PyPartitionArtifactBuilder {
    #[new]
    #[pyo3(signature = (uri, num_partitions, pq_code_width, *, storage_options=None, flush_workers=None, grouped_partitions=false, bucket_buffer_rows=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: String,
        num_partitions: &Bound<'_, PyAny>,
        pq_code_width: &Bound<'_, PyAny>,
        storage_options: Option<HashMap<String, String>>,
        flush_workers: Option<&Bound<'_, PyAny>>,
        grouped_partitions: bool,
        bucket_buffer_rows: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if uri.trim().is_empty() {
            return Err(PyValueError::new_err("uri must be non-empty"));
        }
        let num_partitions = extract_non_bool_usize("num_partitions", num_partitions)?;
        let pq_code_width = extract_non_bool_usize("pq_code_width", pq_code_width)?;
        let flush_workers = if let Some(value) = flush_workers {
            let workers = extract_non_bool_usize("flush_workers", value)?;
            Some(
                NonZeroUsize::new(workers)
                    .ok_or_else(|| PyValueError::new_err("flush_workers must be positive"))?,
            )
        } else {
            None
        };
        let bucket_buffer_rows = if let Some(value) = bucket_buffer_rows {
            let rows = extract_non_bool_usize("bucket_buffer_rows", value)?;
            Some(
                NonZeroUsize::new(rows)
                    .ok_or_else(|| PyValueError::new_err("bucket_buffer_rows must be positive"))?,
            )
        } else {
            None
        };

        let mut builder = rt()
            .block_on(
                Some(py),
                PartitionArtifactBuilder::try_new(
                    &uri,
                    num_partitions,
                    pq_code_width,
                    storage_options.as_ref(),
                ),
            )?
            .infer_error()?;
        if let Some(workers) = flush_workers {
            builder = builder.with_flush_workers(workers).infer_error()?;
        }
        if grouped_partitions {
            builder = builder.with_grouped_partitions().infer_error()?;
        }
        if let Some(rows) = bucket_buffer_rows {
            builder = builder.with_bucket_buffer_rows(rows).infer_error()?;
        }
        Ok(Self {
            inner: Mutex::new(Some(builder)),
        })
    }

    /// Append one Arrow record batch with ``_rowid`` (UInt64),
    /// ``__ivf_part_id`` (UInt32), and ``__pq_code``
    /// (FixedSizeList<UInt8, pq_code_width>).
    fn append_batch(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<()> {
        rt().block_on(Some(py), async {
            let mut guard = self.inner.try_lock().map_err(|_| Self::busy_error())?;
            let builder = guard.as_mut().ok_or_else(Self::closed_error)?;
            builder.append_batch(&batch.0).await.infer_error()
        })?
    }

    /// Finish all bucket files, publish the manifest, and release the handle.
    #[pyo3(signature = (metadata_file, total_loss=None))]
    fn finish(
        &self,
        py: Python<'_>,
        metadata_file: &str,
        total_loss: Option<f64>,
    ) -> PyResult<Vec<String>> {
        rt().block_on(Some(py), async {
            let mut guard = self.inner.try_lock().map_err(|_| Self::busy_error())?;
            let builder = guard.as_mut().ok_or_else(Self::closed_error)?;
            let files = builder
                .finish(metadata_file, total_loss)
                .await
                .infer_error()?;
            // Only release the handle after Rust reports success so a
            // rejected non-finite loss or retryable error stays usable.
            guard.take();
            Ok(files)
        })?
    }

    /// Release the builder without calling ``finish``. Idempotent.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = self.inner.try_lock().map_err(|_| Self::busy_error())?;
        let builder = guard.take();
        drop(guard);
        // Always drop staging even when a Python signal is pending.
        py.detach(move || drop(builder));
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: &Bound<'_, PyAny>,
        _exc_val: &Bound<'_, PyAny>,
        _exc_tb: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}
