// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction of MemWAL SSTables by reference, planned in one process and
//! joined anywhere.

use lance::dataset::mem_wal::{
    ByReferenceCompactionPlan, ByReferenceCompactionTask, ByReferenceTaskResult,
    CompactByReferenceOutcome, CompactSsTablesByReference, commit_compaction_by_reference,
};
use lance_index::mem_wal::SsTable;
use pyo3::types::PyTuple;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::optimize::unwrap_dataset;
use super::*;

/// Options of a pass, as Python passes them.
#[derive(Default)]
pub(crate) struct ByReferenceOptions {
    pub adopt_indexes: Option<bool>,
    pub max_batch_sstables: Option<usize>,
    pub max_batch_keys: Option<u64>,
    pub max_batch_key_bytes: Option<u64>,
    pub split_rows: Option<u64>,
}

pub(crate) fn by_reference_builder(
    ds: Arc<LanceDataset>,
    dir_id: String,
    shard_id: &str,
    sstables: Vec<(u64, String)>,
    options: ByReferenceOptions,
) -> PyResult<CompactSsTablesByReference> {
    let shard_id = Uuid::parse_str(shard_id)
        .map_err(|e| PyValueError::new_err(format!("Invalid shard_id UUID: {e}")))?;
    let sstables = sstables
        .into_iter()
        .map(|(generation, path)| SsTable::unmeasured(generation, path))
        .collect();
    let mut builder = CompactSsTablesByReference::new(ds, dir_id, shard_id, sstables);
    if let Some(adopt_indexes) = options.adopt_indexes {
        builder = builder.adopt_indexes(adopt_indexes);
    }
    if let Some(value) = options.max_batch_sstables {
        builder = builder.max_batch_sstables(value);
    }
    if let Some(value) = options.max_batch_keys {
        builder = builder.max_batch_keys(value);
    }
    if let Some(value) = options.max_batch_key_bytes {
        builder = builder.max_batch_key_bytes(value);
    }
    if let Some(value) = options.split_rows {
        builder = builder.split_rows(value);
    }
    Ok(builder)
}

pub(crate) fn by_reference_error(error: lance::Error) -> PyErr {
    match error {
        lance::Error::NotSupported { .. } => PyNotImplementedError::new_err(error.to_string()),
        lance::Error::InvalidInput { .. } => PyValueError::new_err(error.to_string()),
        _ => PyIOError::new_err(error.to_string()),
    }
}

/// The outcome of a pass as the dict `compact_sstables_by_reference` returns.
pub(crate) fn outcome_to_dict<'py>(
    py: Python<'py>,
    outcome: CompactByReferenceOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match outcome {
        CompactByReferenceOutcome::Committed(stats) => {
            dict.set_item("status", "committed")?;
            dict.set_item("version", stats.version)?;
            dict.set_item("index_version", stats.index_version)?;
            dict.set_item("compacted_generation", stats.compacted_generation)?;
            dict.set_item("batch_sstables", stats.batch_sstables)?;
            dict.set_item("remaining_sstables", stats.remaining_sstables)?;
            dict.set_item("batch_keys", stats.batch_keys)?;
            dict.set_item("adopted_fragments", stats.adopted_fragments)?;
            dict.set_item("adopted_rows", stats.adopted_rows)?;
            dict.set_item("deleted_base_rows", stats.deleted_base_rows)?;
            dict.set_item("deleted_sstable_rows", stats.deleted_sstable_rows)?;
            dict.set_item("join_tasks", stats.join_tasks)?;
            dict.set_item("scanned_base_rows", stats.scanned_base_rows)?;
            dict.set_item("adopted_index_segments", stats.adopted_index_segments)?;
            dict.set_item("removed_bases", stats.removed_bases)?;
            let timings = PyDict::new(py);
            timings.set_item("read_keys", stats.timings.read_keys_ms)?;
            timings.set_item("register_bases", stats.timings.register_bases_ms)?;
            timings.set_item("lookup", stats.timings.lookup_ms)?;
            timings.set_item("commit", stats.timings.commit_ms)?;
            timings.set_item("adopt_indexes", stats.timings.adopt_indexes_ms)?;
            dict.set_item("timings_ms", timings)?;
            dict.set_item("attempts", stats.attempts)?;
        }
        CompactByReferenceOutcome::Skipped {
            compacted_generation,
        } => {
            dict.set_item("status", "skipped")?;
            dict.set_item("compacted_generation", compacted_generation)?;
        }
    }
    Ok(dict)
}

fn to_json<T: Serialize>(value: &T, what: &str) -> PyResult<String> {
    serde_json::to_string(value)
        .map_err(|err| PyValueError::new_err(format!("Could not dump {what}: {err}")))
}

fn from_json<T: DeserializeOwned>(json: &str, what: &str) -> PyResult<T> {
    serde_json::from_str(json)
        .map_err(|err| PyValueError::new_err(format!("Could not load {what}: {err}")))
}

fn reduce(py: Python<'_>, class: &str, state: String) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let state = PyTuple::new(py, vec![state])?.extract()?;
    let from_json = PyModule::import(py, "lance.optimize")?
        .getattr(class)?
        .getattr("from_json")?
        .extract()?;
    Ok((from_json, state))
}

/// The plan of one batch of a shard's SSTables: the bases registered for them
/// and the join tasks the table is split into.
///
/// Created by :py:meth:`lance.optimize.SsTableCompactionByReference.plan`.
/// Run each of :py:attr:`tasks` anywhere the table can be opened, then pass
/// the plan and every result to
/// :py:meth:`lance.optimize.SsTableCompactionByReference.commit`. The plan is
/// pickle-able.
#[pyclass(
    name = "ByReferenceCompactionPlan",
    module = "lance.optimize",
    from_py_object
)]
#[derive(Clone)]
pub struct PyByReferenceCompactionPlan(ByReferenceCompactionPlan);

#[pymethods]
impl PyByReferenceCompactionPlan {
    pub fn __repr__(&self) -> String {
        format!(
            "ByReferenceCompactionPlan(read_version={}, compacted_generation={}, \
             batch_sstables={}, remaining_sstables={}, batch_keys={}, tasks={})",
            self.0.read_version(),
            self.0.compacted_generation(),
            self.0.batch_sstables(),
            self.0.remaining_sstables(),
            self.0.batch_keys(),
            self.0.tasks().len()
        )
    }

    /// List[ByReferenceCompactionTask] : The join tasks.
    #[getter]
    pub fn tasks(&self) -> Vec<PyByReferenceCompactionTask> {
        self.0
            .tasks()
            .iter()
            .cloned()
            .map(PyByReferenceCompactionTask)
            .collect()
    }

    /// int : The table version the plan was made at.
    #[getter]
    pub fn read_version(&self) -> u64 {
        self.0.read_version()
    }

    /// int : The generation the shard is compacted through once the plan commits.
    #[getter]
    pub fn compacted_generation(&self) -> u64 {
        self.0.compacted_generation()
    }

    /// int : SSTables of the plan's batch.
    #[getter]
    pub fn batch_sstables(&self) -> usize {
        self.0.batch_sstables()
    }

    /// int : Requested SSTables left for later batches.
    #[getter]
    pub fn remaining_sstables(&self) -> usize {
        self.0.remaining_sstables()
    }

    /// int : Distinct primary keys of the batch.
    #[getter]
    pub fn batch_keys(&self) -> u64 {
        self.0.batch_keys()
    }

    /// Get a JSON representation of the plan. It is not guaranteed to be
    /// stable across versions.
    pub fn json(&self) -> PyResult<String> {
        to_json(&self.0, "ByReferenceCompactionPlan")
    }

    /// Load a plan from its JSON representation.
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        Ok(Self(from_json(&json, "ByReferenceCompactionPlan")?))
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        reduce(py, "ByReferenceCompactionPlan", self.json()?)
    }
}

/// One join task of a :py:class:`ByReferenceCompactionPlan`: a range of the
/// table's fragments to join with the batch's primary keys. Pickle-able.
#[pyclass(
    name = "ByReferenceCompactionTask",
    module = "lance.optimize",
    from_py_object
)]
#[derive(Clone)]
pub struct PyByReferenceCompactionTask(ByReferenceCompactionTask);

#[pymethods]
impl PyByReferenceCompactionTask {
    pub fn __repr__(&self) -> String {
        format!(
            "ByReferenceCompactionTask(fragment_ids={:?})",
            self.0.fragment_ids()
        )
    }

    /// List[int] : The fragments the task joins.
    #[getter]
    pub fn fragment_ids(&self) -> Vec<u64> {
        self.0.fragment_ids().to_vec()
    }

    /// Read the batch's keys from its SSTables and join them with the task's
    /// fragments. Returns the :py:class:`ByReferenceTaskResult` to pass to
    /// :py:meth:`lance.optimize.SsTableCompactionByReference.commit`.
    pub fn execute(&self, dataset: Bound<PyAny>) -> PyResult<PyByReferenceTaskResult> {
        let dataset = unwrap_dataset(dataset)?;
        let ds = dataset.borrow().ds.clone();
        let task = self.0.clone();
        let result = rt()
            .block_on(None, async move { task.execute(ds.as_ref()).await })?
            .map_err(by_reference_error)?;
        Ok(PyByReferenceTaskResult(result))
    }

    /// Get a JSON representation of the task.
    pub fn json(&self) -> PyResult<String> {
        to_json(&self.0, "ByReferenceCompactionTask")
    }

    /// Load a task from its JSON representation.
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        Ok(Self(from_json(&json, "ByReferenceCompactionTask")?))
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        reduce(py, "ByReferenceCompactionTask", self.json()?)
    }
}

/// The table rows one join task found holding a key of the batch. Pickle-able.
#[pyclass(
    name = "ByReferenceTaskResult",
    module = "lance.optimize",
    from_py_object
)]
#[derive(Clone)]
pub struct PyByReferenceTaskResult(ByReferenceTaskResult);

#[pymethods]
impl PyByReferenceTaskResult {
    pub fn __repr__(&self) -> String {
        format!(
            "ByReferenceTaskResult(deleted_rows={}, scanned_rows={}, join_ms={})",
            self.0.deleted_rows(),
            self.0.scanned_rows(),
            self.0.join_ms()
        )
    }

    /// int : Table rows the task found holding a key of the batch.
    #[getter]
    pub fn deleted_rows(&self) -> u64 {
        self.0.deleted_rows()
    }

    /// int : Table rows the task scanned.
    #[getter]
    pub fn scanned_rows(&self) -> u64 {
        self.0.scanned_rows()
    }

    /// int : Milliseconds the task took.
    #[getter]
    pub fn join_ms(&self) -> u64 {
        self.0.join_ms()
    }

    /// Get a JSON representation of the result.
    pub fn json(&self) -> PyResult<String> {
        to_json(&self.0, "ByReferenceTaskResult")
    }

    /// Load a result from its JSON representation.
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        Ok(Self(from_json(&json, "ByReferenceTaskResult")?))
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        reduce(py, "ByReferenceTaskResult", self.json()?)
    }
}

/// Compaction of a shard's MemWAL SSTables by reference, split across
/// workers: :py:meth:`plan` a batch, run its tasks anywhere, and
/// :py:meth:`commit` their results.
#[pyclass(name = "SsTableCompactionByReference", module = "lance.optimize")]
pub struct PySsTableCompactionByReference;

#[pymethods]
impl PySsTableCompactionByReference {
    /// Plan the oldest batch of ``sstables`` and register its generations'
    /// base paths. Returns ``None`` when every requested generation is
    /// already compacted.
    ///
    /// The arguments and options are those of
    /// :py:meth:`lance.LanceDataset.compact_sstables_by_reference`.
    #[staticmethod]
    #[pyo3(signature = (dataset, dir_id, shard_id, sstables, *, adopt_indexes=None, max_batch_sstables=None, max_batch_keys=None, max_batch_key_bytes=None, split_rows=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        dataset: Bound<PyAny>,
        dir_id: String,
        shard_id: String,
        sstables: Vec<(u64, String)>,
        adopt_indexes: Option<bool>,
        max_batch_sstables: Option<usize>,
        max_batch_keys: Option<u64>,
        max_batch_key_bytes: Option<u64>,
        split_rows: Option<u64>,
    ) -> PyResult<Option<PyByReferenceCompactionPlan>> {
        let dataset = unwrap_dataset(dataset)?;
        let ds = dataset.borrow().ds.clone();
        let builder = by_reference_builder(
            ds,
            dir_id,
            &shard_id,
            sstables,
            ByReferenceOptions {
                adopt_indexes,
                max_batch_sstables,
                max_batch_keys,
                max_batch_key_bytes,
                split_rows,
            },
        )?;
        let plan = rt()
            .block_on(None, builder.plan())?
            .map_err(by_reference_error)?;
        Ok(plan.map(PyByReferenceCompactionPlan))
    }

    /// Commit ``plan`` with the result of every one of its tasks, and return
    /// the dict :py:meth:`lance.LanceDataset.compact_sstables_by_reference`
    /// returns.
    ///
    /// Base fragments added or rewritten since the plan are joined again here.
    /// Raises ``OSError`` for a conflict that needs a new plan: the shard was
    /// compacted concurrently, or a concurrent writer inserted a key of the
    /// batch.
    #[staticmethod]
    pub fn commit<'py>(
        py: Python<'py>,
        dataset: Bound<'py, PyAny>,
        plan: PyByReferenceCompactionPlan,
        results: Vec<PyByReferenceTaskResult>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dataset_ref = unwrap_dataset(dataset)?;
        let ds = dataset_ref.borrow().ds.clone();
        let results = results.into_iter().map(|result| result.0).collect();
        let (outcome, latest) = rt()
            .block_on(Some(py), async move {
                let outcome = commit_compaction_by_reference(ds.clone(), plan.0, results).await?;
                let mut latest = ds.as_ref().clone();
                latest.checkout_latest().await?;
                Ok::<_, lance::Error>((outcome, latest))
            })?
            .map_err(by_reference_error)?;
        set_committed_dataset(&dataset_ref, Arc::new(latest));
        outcome_to_dict(py, outcome)
    }
}
