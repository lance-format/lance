// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::*;
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    StructArray, make_array,
};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::common::ScalarValue;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use lance::dataset::Dataset as LanceDataset;
use lance::dataset::mem_wal::scanner::{
    LsmDataSourceCollector, LsmPointLookupPlanner, LsmVectorSearchPlanner,
    parse_filter_expr as parse_lsm_filter_expr,
};
use lance::dataset::mem_wal::write::{
    MemTableStats, ShardMemory, WriteBatchBuffer, WriteStatsSnapshot,
};
use lance::dataset::mem_wal::{
    DatasetMemWalExt, LsmScanner, ShardSnapshot, ShardWriter, arrow_schema_with_field_ids,
    evaluate_sharding_spec,
};
use lance::dataset::scanner::{ColumnOrdering, DatasetRecordBatchStream};
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_index::mem_wal::{
    CompactedSsTable as LanceCompactedSsTable, ShardingField, ShardingSpec,
};
use lance_index::scalar::FullTextSearchQuery;
use pyo3::exceptions::{
    PyException, PyGeneratorExit, PyIOError, PyRuntimeError, PySystemExit, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tokio::sync::Mutex as TokioMutex;
use uuid::Uuid;

use crate::dataset::Dataset as PyDataset;
use crate::reader::LanceReader;
use crate::rt;
use crate::scanner::PyFullTextQuery;
use crate::schema::{LanceSchema as PyLanceSchema, logical_arrow_schema};
use crate::utils::{PyLance, parse_distance_type};

/// Evaluate a MemWAL sharding spec against one PyArrow RecordBatch.
#[pyfunction(name = "_evaluate_sharding_spec", signature = (batch, spec, schema))]
pub fn py_evaluate_sharding_spec<'py>(
    py: Python<'py>,
    batch: PyArrowType<RecordBatch>,
    spec: &Bound<'_, PyAny>,
    schema: &PyLanceSchema,
) -> PyResult<Bound<'py, PyAny>> {
    let PyArrowType(batch) = batch;
    let spec = sharding_spec_from_py(spec)?;
    let result = evaluate_sharding_spec(&batch, &spec, &schema.0)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    result.to_pyarrow(py)
}

/// Write a primary-key dedup sidecar (`_pk_index/`) for an SSTable
/// dataset already written at `gen_path`, mirroring what production flush emits.
///
/// Test-support only: lets Python tests stage a *faithful* SSTable
/// (dataset + sidecar). Production always writes the sidecar during flush, so a
/// dataset-without-sidecar is not a state the system otherwise produces.
#[pyfunction(name = "_write_pk_sidecar", signature = (gen_path, data, pk_columns))]
pub fn py_write_pk_sidecar(
    py: Python<'_>,
    gen_path: String,
    data: &Bound<'_, PyAny>,
    pk_columns: Vec<String>,
) -> PyResult<()> {
    let reader = ArrowArrayStreamReader::from_pyarrow_bound(data)
        .map_err(|e| PyValueError::new_err(format!("Cannot read data as Arrow: {}", e)))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<_, _>>()
        .map_err(|e| PyIOError::new_err(format!("Failed to read batches: {}", e)))?;
    rt().block_on(Some(py), async move {
        let pk_refs: Vec<&str> = pk_columns.iter().map(String::as_str).collect();
        lance::dataset::mem_wal::scanner::write_pk_sidecar(&gen_path, &batches, &pk_refs).await
    })?
    .map_err(|e: lance::Error| PyIOError::new_err(e.to_string()))
}

fn sharding_spec_from_py(spec: &Bound<'_, PyAny>) -> PyResult<ShardingSpec> {
    let spec_id = get_py_value(spec, "spec_id")?.extract::<u32>()?;
    let fields_obj = get_py_value(spec, "fields")?;
    let mut fields = Vec::new();
    for field_obj in fields_obj.try_iter()? {
        fields.push(sharding_field_from_py(&field_obj?)?);
    }
    Ok(ShardingSpec { spec_id, fields })
}

fn sharding_field_from_py(field: &Bound<'_, PyAny>) -> PyResult<ShardingField> {
    Ok(ShardingField {
        field_id: get_py_value(field, "field_id")?.extract::<String>()?,
        source_ids: get_py_value(field, "source_ids")?.extract::<Vec<i32>>()?,
        transform: optional_string(get_py_value(field, "transform")?)?,
        expression: optional_string(get_py_value(field, "expression")?)?,
        result_type: get_py_value(field, "result_type")?.extract::<String>()?,
        parameters: get_py_value(field, "parameters")?.extract::<HashMap<String, String>>()?,
    })
}

fn get_py_value<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        dict.get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("Missing sharding spec field '{name}'")))
    } else {
        obj.getattr(name)
    }
}

fn optional_string(value: Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if value.is_none() {
        Ok(None)
    } else {
        value.extract::<String>().map(Some)
    }
}

/// Points to an SSTable compacted into the base table.
///
/// Used with `MergeInsertBuilder.mark_sstables_as_compacted()`.
#[pyclass(name = "_CompactedSsTable", module = "_lib")]
pub struct PyCompactedSsTable {
    pub shard_id: String,
    pub generation: u64,
}

#[pymethods]
impl PyCompactedSsTable {
    #[new]
    pub fn new(shard_id: String, generation: u64) -> Self {
        Self {
            shard_id,
            generation,
        }
    }

    #[getter]
    pub fn shard_id(&self) -> &str {
        &self.shard_id
    }

    #[getter]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn __repr__(&self) -> String {
        format!(
            "_CompactedSsTable(shard_id='{}', generation={})",
            self.shard_id, self.generation
        )
    }
}

impl PyCompactedSsTable {
    pub fn to_lance(&self) -> PyResult<LanceCompactedSsTable> {
        let uuid = Uuid::parse_str(&self.shard_id)
            .map_err(|e| PyValueError::new_err(format!("Invalid shard_id UUID: {}", e)))?;
        Ok(LanceCompactedSsTable::new(uuid, self.generation))
    }
}

/// Snapshot of a MemWAL shard's state at a point in time.
///
/// Used to specify which SSTables to include when creating an
/// `_LsmScanner`. Supports a builder pattern for adding generations.
#[pyclass(name = "_ShardSnapshot", module = "_lib", skip_from_py_object)]
#[derive(Clone)]
pub struct PyShardSnapshot {
    pub inner: ShardSnapshot,
}

#[pymethods]
impl PyShardSnapshot {
    #[new]
    pub fn new(shard_id: String) -> PyResult<Self> {
        let uuid = Uuid::parse_str(&shard_id)
            .map_err(|e| PyValueError::new_err(format!("Invalid shard_id UUID: {}", e)))?;
        Ok(Self {
            inner: ShardSnapshot::new(uuid),
        })
    }

    /// Set the sharding spec ID for this snapshot.
    pub fn with_spec_id(mut slf: PyRefMut<'_, Self>, spec_id: u32) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_spec_id(spec_id);
        slf
    }

    /// Set the current (active) generation number.
    pub fn with_current_generation(
        mut slf: PyRefMut<'_, Self>,
        generation: u64,
    ) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_current_generation(generation);
        slf
    }

    /// Add an SSTable by its generation number and storage path.
    pub fn with_sstable(
        mut slf: PyRefMut<'_, Self>,
        generation: u64,
        path: String,
    ) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_sstable(generation, path);
        slf
    }

    #[getter]
    pub fn shard_id(&self) -> String {
        self.inner.shard_id.to_string()
    }

    #[getter]
    pub fn spec_id(&self) -> u32 {
        self.inner.spec_id
    }

    #[getter]
    pub fn current_generation(&self) -> u64 {
        self.inner.current_generation
    }

    /// The SSTables as `(generation, path)` pairs.
    #[getter]
    pub fn sstables(&self) -> Vec<(u64, String)> {
        self.inner
            .sstables
            .iter()
            .map(|sstable| (sstable.generation, sstable.path.clone()))
            .collect()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "_ShardSnapshot(shard_id='{}', current_gen={}, sstables={})",
            self.inner.shard_id,
            self.inner.current_generation,
            self.inner.sstables.len()
        )
    }
}

/// Long-lived stateful writer for a MemWAL shard.
///
/// Supports writing batches, querying statistics, creating LSM scanners,
/// and graceful shutdown. Supports the Python context manager protocol.
#[pyclass(name = "_ShardWriter", module = "_lib")]
pub struct PyShardWriter {
    inner: Arc<TokioMutex<Option<ShardWriter>>>,
    closed_state: Arc<TokioMutex<Option<ClosedShardWriterState>>>,
    /// The error of a `close()` that took the writer and did not finish cleanly.
    close_error: Arc<TokioMutex<Option<String>>>,
    shard_id: Uuid,
    dataset: Arc<LanceDataset>,
}

#[derive(Clone)]
struct ClosedShardWriterState {
    stats: WriteStatsSnapshot,
    memtable_stats: MemTableStats,
}

/// Why a `close()` call did not return cleanly.
enum CloseFailure {
    /// This call's flush failed.
    Flush(String),
    /// An earlier call gave the writer up; this is the error it recorded.
    Recorded(String),
}

impl CloseFailure {
    fn into_py_err(self) -> PyErr {
        let (Self::Flush(message) | Self::Recorded(message)) = self;
        PyIOError::new_err(message)
    }
}

const DEFAULT_MAX_WRITE_BYTES: usize = 256 * 1024 * 1024;

impl PyShardWriter {
    fn collect_record_batches(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        max_bytes: usize,
    ) -> PyResult<Vec<RecordBatch>> {
        let inner = self.inner.clone();
        let mut buffer = rt()
            .block_on(Some(py), async move {
                let guard = inner.lock().await;
                let writer = guard.as_ref().ok_or_else(|| {
                    lance_core::Error::invalid_input("ShardWriter is already closed")
                })?;
                WriteBatchBuffer::new(writer.config(), max_bytes)
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        // Iterating Python readers directly preserves their exceptions, including
        // KeyboardInterrupt; exporting through the C stream turns them into strings.
        let mut reader: Box<dyn Iterator<Item = PyResult<RecordBatch>> + '_> = if data
            .is_instance(&py.import("pyarrow")?.getattr("RecordBatchReader")?)?
        {
            Box::new(
                data.try_iter()?
                    .map(|batch| RecordBatch::from_pyarrow_bound(&batch?)),
            )
        } else {
            let reader = ArrowArrayStreamReader::from_pyarrow_bound(data)
                .map_err(|e| PyValueError::new_err(format!("Cannot read data as Arrow: {}", e)))?;
            Box::new(reader.map(|batch| {
                batch.map_err(|e| PyIOError::new_err(format!("Failed to read batches: {}", e)))
            }))
        };
        loop {
            py.check_signals()?;
            let Some(batch) = reader.next() else {
                break;
            };
            buffer
                .push_copy(&batch?)
                .map_err(|e| PyIOError::new_err(e.to_string()))?;
        }
        py.check_signals()?;
        Ok(buffer.into_batches())
    }

    async fn flush_pending(inner: &TokioMutex<Option<ShardWriter>>) -> lance::Result<()> {
        // Let other calls use the new MemTable while the captured generations flush.
        let fence = {
            let guard = inner.lock().await;
            let writer = guard
                .as_ref()
                .ok_or_else(|| lance_core::Error::invalid_input("ShardWriter is already closed"))?;
            writer.force_freeze_active().await?
        };
        fence.wait().await
    }

    fn close_writer(&self, py: Python<'_>) -> PyResult<Result<(), CloseFailure>> {
        rt().block_on(
            Some(py),
            Self::close_and_record(
                self.inner.clone(),
                self.closed_state.clone(),
                self.close_error.clone(),
            ),
        )
    }

    /// The body of `close_writer`, apart from the interrupt handling `block_on` adds, which
    /// drops this future wherever it is waiting.
    async fn close_and_record(
        inner: Arc<TokioMutex<Option<ShardWriter>>>,
        closed_state: Arc<TokioMutex<Option<ClosedShardWriterState>>>,
        close_error: Arc<TokioMutex<Option<String>>>,
    ) -> Result<(), CloseFailure> {
        let mut guard = inner.lock().await;
        let mut close_error = close_error.lock().await;
        let Some(writer) = guard.take() else {
            // The writer is gone: Ok after a clean close, the stored error otherwise.
            return close_error
                .clone()
                .map_or(Ok(()), |message| Err(CloseFailure::Recorded(message)));
        };
        // Recorded before the drain, so a close() cancelled by an interrupt is not
        // reported as clean by the next call.
        *close_error = Some(
            "ShardWriter.close() was interrupted before it finished; \
             unflushed rows may be lost"
                .to_string(),
        );
        let result: lance::Result<()> = async {
            let stats_handle = writer.stats_handle();
            // Snapshot stats before close so the captured state reflects
            // what was written, not any internal bookkeeping done by close().
            let stats_snapshot = stats_handle.snapshot();
            let memtable_stats_before_close = writer.memtable_stats().await?;
            // Locked before the drain so that nothing awaits between a successful close
            // and clearing the interrupted marker.
            let mut closed_guard = closed_state.lock().await;
            writer.close().await?;
            let closed_memtable_stats = closed_memtable_stats(memtable_stats_before_close);
            *closed_guard = Some(ClosedShardWriterState {
                stats: stats_snapshot,
                memtable_stats: closed_memtable_stats,
            });
            Ok(())
        }
        .await;
        *close_error = result.err().map(|err| err.to_string());
        close_error
            .clone()
            .map_or(Ok(()), |message| Err(CloseFailure::Flush(message)))
    }
}

#[pymethods]
impl PyShardWriter {
    /// Write data batches to the MemWAL.
    ///
    /// Accepts any PyArrow-compatible data source (RecordBatch, Table,
    /// or an Arrow stream reader).
    #[pyo3(signature = (data, *, max_bytes=DEFAULT_MAX_WRITE_BYTES))]
    pub fn put(&self, py: Python<'_>, data: &Bound<'_, PyAny>, max_bytes: usize) -> PyResult<()> {
        let batches = self.collect_record_batches(py, data, max_bytes)?;

        if batches.is_empty() {
            return Ok(());
        }

        let inner = self.inner.clone();
        rt().block_on(Some(py), async move {
            let guard = inner.lock().await;
            match guard.as_ref() {
                Some(writer) => writer.put(batches).await.map(|_| ()),
                None => Err(lance_core::Error::invalid_input(
                    "ShardWriter is already closed",
                )),
            }
        })?
        .map_err(|e: lance::Error| PyIOError::new_err(e.to_string()))
    }

    /// Delete rows from the MemWAL by primary key.
    ///
    /// Accepts any PyArrow-compatible data source carrying the shard's primary
    /// key column(s). Rust core validates that primary keys exist and builds the
    /// tombstone rows.
    #[pyo3(signature = (keys, *, max_bytes=DEFAULT_MAX_WRITE_BYTES))]
    pub fn delete(
        &self,
        py: Python<'_>,
        keys: &Bound<'_, PyAny>,
        max_bytes: usize,
    ) -> PyResult<()> {
        let batches = self.collect_record_batches(py, keys, max_bytes)?;

        if batches.is_empty() {
            return Ok(());
        }

        let inner = self.inner.clone();
        rt().block_on(Some(py), async move {
            let guard = inner.lock().await;
            match guard.as_ref() {
                Some(writer) => writer.delete(batches).await.map(|_| ()),
                None => Err(lance_core::Error::invalid_input(
                    "ShardWriter is already closed",
                )),
            }
        })?
        .map_err(|e: lance::Error| PyIOError::new_err(e.to_string()))
    }

    /// Publish pending MemTables as SSTables without closing the writer.
    pub fn flush(&self, py: Python<'_>) -> PyResult<()> {
        rt().block_on(Some(py), Self::flush_pending(&self.inner))?
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Flush pending data and close the writer.
    ///
    /// After close() returns, or raises IOError for a failed flush or a recorded error, calling
    /// put() will raise an error. A close() that failed, or was interrupted after it took the
    /// writer, is reported again by every later close(); one interrupted before that leaves the
    /// writer as it was. An interrupted close() raises whatever the signal handler raised.
    /// Leaving a `with` block closes the writer too; see `__exit__` for which errors it raises.
    pub fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.close_writer(py)?.map_err(CloseFailure::into_py_err)
    }

    /// Return a snapshot of current write statistics.
    ///
    /// Returns a dict with keys: put_count, put_time_ms, wal_flush_count,
    /// wal_flush_bytes, memtable_flush_count, memtable_flush_rows,
    /// memtable_flush_failures.
    pub fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.clone();
        let closed_state = self.closed_state.clone();
        let stats = rt()
            .block_on(Some(py), async move {
                let guard = inner.lock().await;
                if let Some(writer) = guard.as_ref() {
                    Ok(writer.stats())
                } else {
                    let closed_guard = closed_state.lock().await;
                    closed_guard
                        .as_ref()
                        .map(|state| state.stats.clone())
                        .ok_or_else(|| {
                            lance_core::Error::invalid_input("ShardWriter is already closed")
                        })
                }
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        write_stats_to_pydict(py, &stats)
    }

    /// Return current MemTable statistics.
    ///
    /// Returns a dict with keys: row_count, batch_count, estimated_size_bytes,
    /// index_bytes, frozen_bytes, generation.
    pub fn memtable_stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.clone();
        let closed_state = self.closed_state.clone();
        let (stats, bytes) = rt()
            .block_on(Some(py), async move {
                let guard = inner.lock().await;
                match guard.as_ref() {
                    // Byte totals come from `memory()`, the lock-free view;
                    // `memtable_stats` carries none.
                    Some(w) => w
                        .memtable_stats()
                        .await
                        .map(|stats| (stats, Some(w.memory()))),
                    None => {
                        let closed_guard = closed_state.lock().await;
                        closed_guard
                            .as_ref()
                            // A closed writer holds nothing, so the byte totals
                            // are zero by construction rather than stale.
                            .map(|state| (state.memtable_stats.clone(), None))
                            .ok_or_else(|| {
                                lance_core::Error::invalid_input("ShardWriter is already closed")
                            })
                    }
                }
            })?
            .map_err(|e: lance::Error| PyIOError::new_err(e.to_string()))?;

        memtable_stats_to_pydict(py, &stats, bytes.as_ref())
    }

    /// Create an LSM scanner that includes this writer's in-memory MemTables
    /// for strong consistency.
    ///
    /// The scanner covers: base table + given SSTables + the active MemTable
    /// and every frozen MemTable still awaiting flush.
    #[pyo3(signature = (shard_snapshots=vec![]))]
    pub fn lsm_scanner(
        &self,
        py: Python<'_>,
        shard_snapshots: Vec<Bound<'_, PyShardSnapshot>>,
    ) -> PyResult<PyLsmScanner> {
        let mut snapshots: Vec<ShardSnapshot> = shard_snapshots
            .iter()
            .map(|s| s.borrow().inner.clone())
            .collect();

        let pk_columns = get_pk_columns(&self.dataset)?;
        let inner = self.inner.clone();
        let shard_id = self.shard_id;

        let (in_memory_memtables, writer_snapshot, dir_id) = rt()
            .block_on(Some(py), async move {
                let guard = inner.lock().await;
                match guard.as_ref() {
                    Some(w) => {
                        // Capture the active memtable *and* any frozen-awaiting-flush
                        // memtables so a concurrent flush rollover cannot hide
                        // acknowledged writes from this read-your-writes scanner.
                        let in_memory_memtables = w.in_memory_memtable_refs().await?;
                        let writer_snapshot = w
                            .manifest()
                            .await?
                            .map(ShardSnapshot::from)
                            .unwrap_or_else(|| ShardSnapshot::new(shard_id));
                        Ok((
                            in_memory_memtables,
                            writer_snapshot,
                            w.config().dir_id.clone(),
                        ))
                    }
                    None => Err(lance_core::Error::invalid_input(
                        "ShardWriter is already closed",
                    )),
                }
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        snapshots.retain(|snapshot| snapshot.shard_id != shard_id);
        snapshots.push(writer_snapshot);

        // Read the base after the snapshots: a base newer than a snapshot skips
        // the SSTables it already holds, but an older one lacks their rows.
        let dataset = rt()
            .block_on(Some(py), latest_writer_base(&self.dataset, &dir_id))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        let scanner = LsmScanner::new(dataset, snapshots, pk_columns)
            .with_mem_wal_dir_id(dir_id)
            .with_in_memory_memtables(shard_id, in_memory_memtables);

        Ok(PyLsmScanner {
            inner: Some(scanner),
        })
    }

    /// Return the shard ID as a UUID string.
    #[getter]
    pub fn shard_id(&self) -> String {
        self.shard_id.to_string()
    }

    pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    pub fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: &Bound<'_, PyAny>,
        exc_val: &Bound<'_, PyAny>,
        _exc_tb: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let Err(failure) = self.close_writer(py)? else {
            return Ok(false);
        };
        // With an exception propagating, raise only this call's own flush failure, and only
        // over an `Exception`, `SystemExit` or `GeneratorExit`. Over KeyboardInterrupt or a
        // cancellation, an OSError would let `except Exception` swallow it; not raising over
        // SystemExit would let `sys.exit(0)` succeed with the rows unflushed. An error not
        // raised here stays recorded for the next close().
        let propagating = !exc_val.is_none();
        let raise = match failure {
            CloseFailure::Flush(_) => {
                !propagating
                    || exc_val.is_instance_of::<PyException>()
                    || exc_val.is_instance_of::<PySystemExit>()
                    || exc_val.is_instance_of::<PyGeneratorExit>()
            }
            CloseFailure::Recorded(_) => !propagating,
        };
        if raise {
            Err(failure.into_py_err())
        } else {
            Ok(false)
        }
    }
}

impl PyShardWriter {
    /// Create from a Rust ShardWriter and dataset reference.
    pub fn new(writer: ShardWriter, shard_id: Uuid, dataset: Arc<LanceDataset>) -> Self {
        Self {
            inner: Arc::new(TokioMutex::new(Some(writer))),
            closed_state: Arc::new(TokioMutex::new(None)),
            close_error: Arc::new(TokioMutex::new(None)),
            shard_id,
            dataset,
        }
    }
}

/// Python wrapper around a DataFusion physical execution plan.
#[pyclass(name = "_ExecutionPlan", module = "_lib", skip_from_py_object)]
#[derive(Clone)]
pub struct PyExecutionPlan {
    plan: Arc<dyn ExecutionPlan>,
    dataset_schema: Arc<ArrowSchema>,
}

impl PyExecutionPlan {
    pub fn new(plan: Arc<dyn ExecutionPlan>, dataset_schema: Arc<ArrowSchema>) -> Self {
        Self {
            plan,
            dataset_schema,
        }
    }
}

#[pymethods]
impl PyExecutionPlan {
    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        logical_arrow_schema(self.plan.schema().as_ref()).to_pyarrow(py)
    }

    #[getter]
    fn dataset_schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.dataset_schema.to_pyarrow(py)
    }

    fn explain(&self) -> String {
        format!("{}", displayable(self.plan.as_ref()).indent(true))
    }

    fn to_batches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let py_batches: Vec<Bound<'py, PyAny>> = self
            .collect_logical(py)?
            .into_iter()
            .map(|batch| {
                PyArrowType(batch)
                    .into_pyobject(py)
                    .map(|batch| batch.into_any())
                    .map_err(|e| PyIOError::new_err(e.to_string()))
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, py_batches)
    }

    fn to_reader<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batches = self.collect_logical(py)?;
        let schema = Arc::new(logical_arrow_schema(self.plan.schema().as_ref()));
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            batches.into_iter().map(Ok),
            schema,
        ));
        reader.into_pyarrow(py)
    }
}

impl PyExecutionPlan {
    /// Run the plan and return its batches with Lance JSON columns as Arrow
    /// JSON, as dataset scans and `LsmScanner` return them.
    fn collect_logical(&self, py: Python<'_>) -> PyResult<Vec<RecordBatch>> {
        let plan = self.plan.clone();
        let batches = rt()
            .block_on(Some(py), async move {
                let ctx = SessionContext::new();
                collect(plan, ctx.task_ctx()).await
            })?
            .map_err(|e| PyIOError::new_err(format!("Plan execution failed: {}", e)))?;
        batches
            .iter()
            .map(|batch| {
                convert_lance_json_to_arrow(batch).map_err(|e| PyIOError::new_err(e.to_string()))
            })
            .collect()
    }
}

/// LSM-aware scanner covering base table, SSTables, and active MemTable.
///
/// Provides deduplication by primary key, always returning the newest version
/// of each row across all LSM levels.
#[pyclass(name = "_LsmScanner", module = "_lib")]
pub struct PyLsmScanner {
    inner: Option<LsmScanner>,
}

#[pymethods]
impl PyLsmScanner {
    /// Create a scanner from dataset and shard snapshots (without active MemTable).
    #[staticmethod]
    pub fn from_snapshots(
        dataset: &Bound<'_, PyDataset>,
        shard_snapshots: Vec<Bound<'_, PyShardSnapshot>>,
    ) -> PyResult<Self> {
        let ds = dataset.borrow().ds.clone();
        let snapshots: Vec<ShardSnapshot> = shard_snapshots
            .iter()
            .map(|s| s.borrow().inner.clone())
            .collect();
        let pk_columns = get_pk_columns(&ds)?;
        let dir_id = mem_wal_dir_id(&ds)?;
        Ok(Self {
            inner: Some(LsmScanner::new(ds, snapshots, pk_columns).with_mem_wal_dir_id(dir_id)),
        })
    }

    /// Create a scanner over the dataset and every SSTable its MemWAL shards
    /// have flushed, discovered from the shard manifests.
    #[staticmethod]
    pub fn latest(py: Python<'_>, dataset: &Bound<'_, PyDataset>) -> PyResult<Self> {
        let ds = dataset.borrow().ds.clone();
        get_pk_columns(&ds)?;
        let scanner = rt()
            .block_on(Some(py), LsmScanner::latest(ds))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Some(scanner),
        })
    }

    /// Select specific columns to return.
    pub fn project(
        mut slf: PyRefMut<'_, Self>,
        columns: Vec<String>,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        let cols: Vec<&str> = columns.iter().map(|s| s.as_str()).collect();
        slf.inner = Some(
            scanner
                .project(&cols)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        Ok(slf)
    }

    /// Set a SQL filter expression.
    pub fn filter(mut slf: PyRefMut<'_, Self>, expr: String) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        slf.inner = Some(
            scanner
                .filter(&expr)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        Ok(slf)
    }

    /// Set the lexicographic ordering of visible rows before pagination.
    pub fn order_by(
        mut slf: PyRefMut<'_, Self>,
        orderings: Option<Vec<PyLance<ColumnOrdering>>>,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        let orderings = orderings.map(|keys| keys.into_iter().map(|key| key.0).collect());
        slf.inner = Some(
            scanner
                .order_by(orderings)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        Ok(slf)
    }

    /// Find the nearest neighbors across the scanner's LSM sources.
    #[pyo3(signature = (column, q, k=10, *, metric=None))]
    pub fn nearest<'py>(
        mut slf: PyRefMut<'py, Self>,
        column: &str,
        q: PyArrowType<ArrayData>,
        k: usize,
        metric: Option<&str>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let metric = metric.map(parse_distance_type).transpose()?;
        let key = make_array(q.0);
        slf.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?
            .set_nearest(column, key.as_ref(), k, metric)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(slf)
    }

    /// Find rows matching a full-text query across all LSM levels.
    pub fn full_text_search(
        mut slf: PyRefMut<'_, Self>,
        query: PyFullTextQuery,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        slf.inner = Some(
            scanner
                .full_text_search(FullTextSearchQuery::new_query(query.inner))
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        Ok(slf)
    }

    /// Limit the number of rows returned, optionally with an offset.
    #[pyo3(signature = (n=None, offset=None))]
    pub fn limit(
        mut slf: PyRefMut<'_, Self>,
        n: Option<usize>,
        offset: Option<usize>,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        slf.inner = Some(
            scanner
                .limit(n.map(|n| n as i64), offset.map(|o| o as i64))
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        Ok(slf)
    }

    /// Include the `_rowaddr` internal column in results.
    pub fn with_row_address(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        slf.inner = Some(scanner.with_row_address());
        Ok(slf)
    }

    /// Include the `_memtable_gen` internal column in results.
    pub fn with_memtable_gen(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        let scanner = slf
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        slf.inner = Some(scanner.with_memtable_gen());
        Ok(slf)
    }

    /// Execute the scan and return a single PyArrow RecordBatch.
    pub fn to_batch<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let scanner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        let batch = rt()
            .block_on(Some(py), scanner.try_into_batch())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        PyArrowType(batch).into_pyobject(py).map(|b| b.into_any())
    }

    /// Execute the scan and return all batches as a Python list.
    pub fn to_batches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let scanner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        let stream = rt()
            .block_on(Some(py), scanner.try_into_stream())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        let batches: Vec<RecordBatch> = rt()
            .block_on(Some(py), stream.try_collect())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        let py_batches: Vec<Bound<'py, PyAny>> = batches
            .into_iter()
            .map(|b| {
                PyArrowType(b)
                    .into_pyobject(py)
                    .map(|b| b.into_any())
                    .map_err(|e| PyIOError::new_err(e.to_string()))
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, py_batches)
    }

    /// Execute the scan and return a PyArrow RecordBatchReader that yields
    /// batches as the scan produces them, instead of collecting them first.
    pub fn to_reader(
        &self,
        py: Python<'_>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let scanner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        let stream = rt()
            .block_on(Some(py), scanner.try_into_stream())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(PyArrowType(Box::new(LanceReader::from_stream(
            DatasetRecordBatchStream::new(stream),
        ))))
    }

    /// Return the row count without loading all data.
    pub fn count_rows(&self, py: Python<'_>) -> PyResult<u64> {
        let scanner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Scanner has already been consumed"))?;
        rt().block_on(Some(py), scanner.count_rows())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

/// Plans and executes primary key point lookups across all LSM levels.
///
/// More efficient than `_LsmScanner` for known-PK lookups due to bloom filter
/// optimizations and short-circuit evaluation.
#[pyclass(name = "_LsmPointLookupPlanner", module = "_lib")]
pub struct PyLsmPointLookupPlanner {
    planner: LsmPointLookupPlanner,
    dataset_schema: Arc<ArrowSchema>,
    pk_columns: Vec<String>,
}

#[pymethods]
impl PyLsmPointLookupPlanner {
    #[new]
    #[pyo3(signature = (dataset, shard_snapshots, pk_columns=None))]
    pub fn new(
        dataset: &Bound<'_, PyDataset>,
        shard_snapshots: Vec<Bound<'_, PyShardSnapshot>>,
        pk_columns: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let ds = dataset.borrow().ds.clone();
        let snapshots: Vec<ShardSnapshot> = shard_snapshots
            .iter()
            .map(|s| s.borrow().inner.clone())
            .collect();
        let pk_cols = match pk_columns {
            Some(cols) => cols,
            None => get_pk_columns(&ds)?,
        };
        let base_schema = Arc::new(ArrowSchema::from(ds.schema()));
        // A flushed generation stores the names it was written with, so the
        // planner resolves its columns by id; `base_schema` carries none.
        let identity_schema = Arc::new(arrow_schema_with_field_ids(ds.schema()));
        let collector = LsmDataSourceCollector::new(ds.clone(), snapshots)
            .with_mem_wal_dir_id(mem_wal_dir_id(&ds)?);
        let planner = LsmPointLookupPlanner::new(collector, pk_cols.clone(), base_schema.clone())
            .map_err(|e| PyIOError::new_err(e.to_string()))?
            .with_identity_schema(identity_schema);
        Ok(Self {
            planner,
            dataset_schema: base_schema,
            pk_columns: pk_cols,
        })
    }

    /// Plan a single-row point lookup by primary key.
    ///
    /// For single-column primary keys, `pk_value` should be a PyArrow array
    /// with exactly one element. For composite primary keys, `pk_value` must
    /// be a StructArray with exactly one row and one field per PK column.
    #[pyo3(signature = (pk_value, columns=None))]
    pub fn plan_lookup(
        &self,
        py: Python<'_>,
        pk_value: PyArrowType<ArrayData>,
        columns: Option<Vec<String>>,
    ) -> PyResult<PyExecutionPlan> {
        let array = make_array(pk_value.0);
        let pk_values = scalar_values_from_pk_value(array.as_ref(), &self.pk_columns)?;
        let proj: Option<Vec<String>> = columns;
        let planner_ref = &self.planner;
        let plan = rt()
            .block_on(Some(py), async {
                planner_ref.plan_lookup(&pk_values, proj.as_deref()).await
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        Ok(PyExecutionPlan::new(plan, self.dataset_schema.clone()))
    }
}

/// Plans and executes vector KNN search across all LSM levels.
///
/// Only supports IVF-PQ vector indexes maintained in MemWAL.
/// Results include staleness filtering to return only the latest version of each row.
#[pyclass(name = "_LsmVectorSearchPlanner", module = "_lib")]
pub struct PyLsmVectorSearchPlanner {
    planner: LsmVectorSearchPlanner,
    vector_dim: usize,
    dataset_schema: Arc<ArrowSchema>,
}

#[pymethods]
impl PyLsmVectorSearchPlanner {
    #[new]
    #[pyo3(signature = (dataset, shard_snapshots, vector_column, pk_columns=None, distance_type=None, filter=None))]
    pub fn new(
        dataset: &Bound<'_, PyDataset>,
        shard_snapshots: Vec<Bound<'_, PyShardSnapshot>>,
        vector_column: String,
        pk_columns: Option<Vec<String>>,
        distance_type: Option<String>,
        filter: Option<String>,
    ) -> PyResult<Self> {
        let ds = dataset.borrow().ds.clone();
        let snapshots: Vec<ShardSnapshot> = shard_snapshots
            .iter()
            .map(|s| s.borrow().inner.clone())
            .collect();
        let pk_cols = match pk_columns {
            Some(cols) => cols,
            None => get_pk_columns(&ds)?,
        };
        let base_schema = Arc::new(ArrowSchema::from(ds.schema()));
        // See the point-lookup planner: a rename moves a name and keeps the id.
        let identity_schema = Arc::new(arrow_schema_with_field_ids(ds.schema()));

        let distance_type = distance_type.as_deref().unwrap_or("l2");
        // MemWAL callers historically used `inner_product` for dot. Keep that
        // alias here instead of broadening the shared DistanceType parser.
        let normalized_distance_type = if distance_type.eq_ignore_ascii_case("inner_product") {
            "dot"
        } else {
            distance_type
        };
        let dist_type = parse_distance_type(normalized_distance_type).map_err(|_| {
            PyValueError::new_err(format!(
                "Unknown distance_type '{}'. Valid values: 'l2', 'cosine', 'dot', 'hamming'",
                distance_type
            ))
        })?;

        let vector_dim = get_vector_dim(&ds, &vector_column)?;
        let filter = filter
            .as_deref()
            .map(|filter| {
                parse_lsm_filter_expr(base_schema.as_ref(), filter)
                    .map_err(|e| PyValueError::new_err(e.to_string()))
            })
            .transpose()?;

        let collector = LsmDataSourceCollector::new(ds.clone(), snapshots)
            .with_mem_wal_dir_id(mem_wal_dir_id(&ds)?);
        let mut planner = LsmVectorSearchPlanner::new(
            collector,
            pk_cols,
            base_schema.clone(),
            vector_column,
            dist_type,
        )
        .with_identity_schema(identity_schema)
        .with_dataset(ds);
        if let Some(filter) = filter {
            planner = planner.with_filter(Some(filter));
        }

        Ok(Self {
            planner,
            vector_dim,
            dataset_schema: base_schema,
        })
    }

    /// Plan a KNN vector search.
    ///
    /// `query` should be a flat PyArrow Float32Array with `vector_dim` elements.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query, k=10, nprobes=20, columns=None, refine_base_table=false, overfetch_factor=1.0))]
    pub fn plan_search(
        &self,
        py: Python<'_>,
        query: PyArrowType<ArrayData>,
        k: usize,
        nprobes: usize,
        columns: Option<Vec<String>>,
        refine_base_table: bool,
        overfetch_factor: f64,
    ) -> PyResult<PyExecutionPlan> {
        let query_array = make_array(query.0);
        let float32_array = query_array
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                PyValueError::new_err(
                    "query must be a Float32Array. Use pa.array(values, type=pa.float32())",
                )
            })?;

        if float32_array.len() != self.vector_dim {
            return Err(PyValueError::new_err(format!(
                "Query vector has {} dimensions, expected {}",
                float32_array.len(),
                self.vector_dim
            )));
        }

        // Wrap the flat array into a FixedSizeListArray with one row
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl = FixedSizeListArray::try_new(
            field,
            self.vector_dim as i32,
            Arc::new(float32_array.clone()),
            None,
        )
        .map_err(|e| PyValueError::new_err(format!("Cannot create query vector: {}", e)))?;

        let planner_ref = &self.planner;
        let plan = rt()
            .block_on(Some(py), async {
                planner_ref
                    .plan_search(
                        &fsl,
                        k,
                        nprobes,
                        columns.as_deref(),
                        refine_base_table,
                        overfetch_factor,
                    )
                    .await
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        Ok(PyExecutionPlan::new(plan, self.dataset_schema.clone()))
    }
}

/// The latest version of the table a writer opened on, for its scanner to read.
///
/// `opened` stays at the version the writer was opened on, which lacks the rows
/// compacted since. It is kept only when the table's MemWAL is no longer the
/// writer's `dir_id`, so the writer's rows are never laid over another table's.
async fn latest_writer_base(
    opened: &Arc<LanceDataset>,
    dir_id: &str,
) -> lance::Result<Arc<LanceDataset>> {
    let mut latest = opened.as_ref().clone();
    latest.checkout_latest().await?;
    let is_same_mem_wal = latest
        .mem_wal_index_details()
        .await?
        .is_some_and(|details| details.dir_id == dir_id);
    Ok(if is_same_mem_wal {
        Arc::new(latest)
    } else {
        opened.clone()
    })
}

/// The dataset's MemWAL `dir_id`; empty when it has no MemWAL.
fn mem_wal_dir_id(ds: &Arc<LanceDataset>) -> PyResult<String> {
    let ds = ds.clone();
    let details = rt()
        .block_on(None, async move { ds.mem_wal_index_details().await })?
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(details.map(|details| details.dir_id).unwrap_or_default())
}

/// Extract primary key column names from dataset schema.
pub(crate) fn get_pk_columns(ds: &LanceDataset) -> PyResult<Vec<String>> {
    let pk_fields = ds.schema().unenforced_primary_key();
    if pk_fields.is_empty() {
        return Err(PyValueError::new_err(
            "Dataset has no primary key. Set 'lance-schema:unenforced-primary-key' metadata \
             on the primary key field(s).",
        ));
    }
    Ok(pk_fields.iter().map(|f| f.name.clone()).collect())
}

/// Get the vector dimension from the dataset schema for a given column.
fn get_vector_dim(ds: &LanceDataset, column: &str) -> PyResult<usize> {
    let schema = ArrowSchema::from(ds.schema());
    let field = schema.field_with_name(column).map_err(|_| {
        PyValueError::new_err(format!("Column '{}' not found in dataset schema", column))
    })?;
    match field.data_type() {
        DataType::FixedSizeList(_, size) => Ok(*size as usize),
        other => Err(PyValueError::new_err(format!(
            "Column '{}' is not a FixedSizeList (got {:?}). \
             Vector columns must be FixedSizeList<float32>.",
            column, other
        ))),
    }
}

fn write_stats_to_pydict(py: Python<'_>, stats: &WriteStatsSnapshot) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("put_count", stats.put_count)?;
    dict.set_item("put_time_ms", stats.put_time.as_millis() as u64)?;
    dict.set_item("wal_flush_count", stats.wal_flush_count)?;
    dict.set_item("wal_flush_bytes", stats.wal_flush_bytes)?;
    dict.set_item("wal_flush_time_ms", stats.wal_flush_time.as_millis() as u64)?;
    dict.set_item("memtable_flush_count", stats.memtable_flush_count)?;
    dict.set_item("memtable_flush_rows", stats.memtable_flush_rows)?;
    dict.set_item("memtable_flush_failures", stats.memtable_flush_failures)?;
    dict.set_item(
        "memtable_flush_time_ms",
        stats.memtable_flush_time.as_millis() as u64,
    )?;
    Ok(dict.into_any().unbind())
}

fn memtable_stats_to_pydict(
    py: Python<'_>,
    stats: &MemTableStats,
    bytes: Option<&ShardMemory>,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("row_count", stats.row_count)?;
    dict.set_item("batch_count", stats.batch_count)?;
    // Row data only, as this key has always meant; `index_bytes` below is the
    // rest of the active memtable's footprint.
    dict.set_item(
        "estimated_size_bytes",
        bytes.map_or(0, ShardMemory::row_bytes),
    )?;
    dict.set_item("index_bytes", bytes.map_or(0, ShardMemory::index_bytes))?;
    dict.set_item("generation", stats.generation)?;
    dict.set_item(
        "max_buffered_batch_position",
        stats.max_buffered_batch_position,
    )?;
    dict.set_item("durable_batch_count", stats.durable_batch_count)?;
    dict.set_item("global_offset", stats.global_offset)?;
    dict.set_item(
        "pending_wal_start_batch_position",
        stats.pending_wal_start_batch_position,
    )?;
    dict.set_item(
        "pending_wal_end_batch_position",
        stats.pending_wal_end_batch_position,
    )?;
    dict.set_item("pending_wal_batch_count", stats.pending_wal_batch_count)?;
    dict.set_item("pending_wal_row_count", stats.pending_wal_row_count)?;
    dict.set_item(
        "pending_wal_estimated_bytes",
        stats.pending_wal_estimated_bytes,
    )?;
    dict.set_item("frozen_count", stats.frozen_count)?;
    dict.set_item("frozen_bytes", bytes.map_or(0, ShardMemory::frozen_bytes))?;
    // Flushed generations still lingering out `frozen_memtable_grace`. Resident,
    // but no flush reclaims them, so they are not in `frozen_bytes`.
    dict.set_item("grace_bytes", bytes.map_or(0, ShardMemory::grace_bytes))?;
    // The whole footprint: what a process-wide budget meters, as opposed to
    // `frozen_bytes` + active, which is only what a flush can give back.
    dict.set_item(
        "retained_bytes",
        bytes.map_or(0, ShardMemory::retained_bytes),
    )?;
    Ok(dict.into_any().unbind())
}

fn scalar_values_from_pk_value(
    pk_value: &dyn Array,
    pk_columns: &[String],
) -> PyResult<Vec<ScalarValue>> {
    if pk_value.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "pk_value must contain exactly one row, got {}",
            pk_value.len()
        )));
    }

    if pk_columns.len() == 1 {
        let scalar = ScalarValue::try_from_array(pk_value, 0)
            .map_err(|e| PyValueError::new_err(format!("Cannot convert pk_value: {}", e)))?;
        return Ok(vec![scalar]);
    }

    let struct_array = pk_value.as_any().downcast_ref::<StructArray>().ok_or_else(|| {
        PyValueError::new_err(format!(
            "Composite primary key lookup requires a StructArray with exactly one row and {} fields",
            pk_columns.len()
        ))
    })?;

    if struct_array.num_columns() != pk_columns.len() {
        return Err(PyValueError::new_err(format!(
            "Composite primary key lookup expected {} fields, got {}",
            pk_columns.len(),
            struct_array.num_columns()
        )));
    }

    let mut pk_values = Vec::with_capacity(pk_columns.len());
    for column_name in pk_columns {
        let column = struct_array.column_by_name(column_name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Composite primary key lookup requires field '{}' in pk_value",
                column_name
            ))
        })?;
        let scalar = ScalarValue::try_from_array(column.as_ref(), 0).map_err(|e| {
            PyValueError::new_err(format!("Cannot convert composite pk_value: {}", e))
        })?;
        pk_values.push(scalar);
    }
    Ok(pk_values)
}

fn closed_memtable_stats(stats_before_close: MemTableStats) -> MemTableStats {
    // Close awaits every frozen memtable's flush, so nothing is owed afterwards
    // regardless of whether the active memtable had buffered batches.
    let stats_before_close = MemTableStats {
        frozen_count: 0,
        ..stats_before_close
    };

    if stats_before_close.batch_count == 0 {
        return stats_before_close;
    }

    // After a successful close every buffered batch is flushed and WAL-durable,
    // so the synthesized empty memtable starts at the writer's global end and the
    // durable cursor has caught up to it.
    let global_end = stats_before_close.global_offset + stats_before_close.batch_count;
    MemTableStats {
        row_count: 0,
        batch_count: 0,
        generation: stats_before_close.generation.saturating_add(1),
        max_buffered_batch_position: None,
        durable_batch_count: global_end,
        global_offset: global_end,
        pending_wal_start_batch_position: None,
        pending_wal_end_batch_position: None,
        pending_wal_batch_count: 0,
        pending_wal_row_count: 0,
        pending_wal_estimated_bytes: 0,
        frozen_count: 0,
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, record_batch};
    use futures::FutureExt;
    use lance::dataset::mem_wal::WriterOptions;
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;

    use super::*;

    async fn open_writer(options: WriterOptions) -> (ShardWriter, RecordBatch) {
        let batch = record_batch!(("id", Int32, [1])).unwrap();
        let mut dataset = LanceDataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset.initialize_mem_wal().execute().await.unwrap();
        let writer = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_options(options)
            .open()
            .await
            .unwrap();
        (writer, batch)
    }

    #[tokio::test]
    async fn flush_releases_writer_and_excludes_later_generations() {
        let (writer, batch) = open_writer(WriterOptions {
            durable_write: Some(false),
            ..Default::default()
        })
        .await;
        writer.put(vec![batch.clone()]).await.unwrap();
        let inner = TokioMutex::new(Some(writer));
        {
            // On this single-thread runtime the background flush cannot run until we yield.
            let mut flush = std::pin::pin!(PyShardWriter::flush_pending(&inner));
            tokio::task::yield_now().await;
            assert!(futures::poll!(&mut flush).is_pending());
            let guard = inner.try_lock().unwrap();
            let writer = guard.as_ref().unwrap();
            let first = writer.force_freeze_active().await.unwrap();
            assert_eq!(first.frozen_generation(), None);
            writer.put(vec![batch]).await.unwrap();
            first.wait().await.unwrap();

            // The original wait must finish even with another flush outstanding.
            let second = writer.force_freeze_active().await.unwrap();
            assert!(second.frozen_generation().is_some());
            let mut later = std::pin::pin!(second.wait());
            assert!(futures::poll!(&mut later).is_pending());
            flush.now_or_never().unwrap().unwrap();
            later.await.unwrap();
        }
        inner.into_inner().unwrap().close().await.unwrap();
    }

    #[tokio::test]
    async fn flush_rejects_wal_only_writer() {
        let (writer, _) = open_writer(WriterOptions {
            enable_memtable: Some(false),
            ..Default::default()
        })
        .await;
        let inner = TokioMutex::new(Some(writer));
        let err = PyShardWriter::flush_pending(&inner).await.unwrap_err();
        assert!(matches!(err, lance::Error::InvalidInput { .. }));
        assert!(err.to_string().contains("WAL-only mode"));
        inner.into_inner().unwrap().close().await.unwrap();
    }

    #[test]
    fn interrupted_close_is_reported_only_after_it_took_the_writer() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let primary_key = HashMap::from([(
                LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
                "true".to_string(),
            )]);
            let schema = Arc::new(ArrowSchema::new(vec![
                Field::new("id", DataType::Int32, false).with_metadata(primary_key),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1]))],
            )
            .unwrap();
            let uri = format!("memory://{}", Uuid::new_v4());
            let mut dataset = LanceDataset::write(
                RecordBatchIterator::new([Ok(batch.clone())], schema),
                &uri,
                None,
            )
            .await
            .unwrap();
            dataset
                .initialize_mem_wal()
                .unsharded()
                .execute()
                .await
                .unwrap();
            let writer = dataset
                .mem_wal_writer_builder(Uuid::new_v4()).open()
                .await
                .unwrap();
            writer.put(vec![batch]).await.unwrap();

            let inner = Arc::new(TokioMutex::new(Some(writer)));
            let closed_state = Arc::new(TokioMutex::new(None));
            let close_error = Arc::new(TokioMutex::new(None));

            // A close dropped before it takes the writer records nothing and leaves the
            // writer in place. Boxed so that dropping it drops the future, not only a
            // reference to it. First it waits for `inner`, which another call holds.
            let busy = inner.lock().await;
            let mut close = Box::pin(PyShardWriter::close_and_record(
                inner.clone(),
                closed_state.clone(),
                close_error.clone(),
            ));
            // A fresh coop budget, so the poll below reaches `inner` and waits there.
            tokio::task::yield_now().await;
            assert!(futures::poll!(close.as_mut()).is_pending());
            drop(close);
            drop(busy);
            assert!(inner.lock().await.is_some());
            assert!(close_error.lock().await.is_none());

            // Then it holds `inner` but has not taken the writer, and waits for close_error.
            let recording = close_error.lock().await;
            let mut close = Box::pin(PyShardWriter::close_and_record(
                inner.clone(),
                closed_state.clone(),
                close_error.clone(),
            ));
            // A fresh coop budget, so the poll below gets past `inner`.
            tokio::task::yield_now().await;
            assert!(futures::poll!(close.as_mut()).is_pending());
            // The released lock goes to the close only if it is queued there.
            drop(recording);
            assert!(close_error.try_lock().is_err());
            drop(close);
            assert!(inner.lock().await.is_some());
            assert!(close_error.lock().await.is_none());

            // Holding closed_state parks the close after it has taken the writer.
            let held = closed_state.lock().await;
            let mut close = Box::pin(PyShardWriter::close_and_record(
                inner.clone(),
                closed_state.clone(),
                close_error.clone(),
            ));
            // The close holds close_error from the moment it takes the writer.
            while close_error.try_lock().is_ok() {
                assert!(futures::poll!(close.as_mut()).is_pending());
                tokio::task::yield_now().await;
            }
            // Dropped where it waits, as `block_on` does on an interrupt.
            drop(close);
            drop(held);

            let next = PyShardWriter::close_and_record(inner, closed_state.clone(), close_error)
                .await;
            assert!(
                matches!(&next, Err(CloseFailure::Recorded(message)) if message.contains("interrupted")),
                "the next close must report the interrupted one"
            );
            assert!(closed_state.lock().await.is_none());
        });
    }
}
