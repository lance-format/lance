// Copyright 2023 Lance Developers.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use lance::dataset::{
    index::DatasetIndexRemapperOptions,
    optimize::{
        CompactionCommitError, CompactionMetrics, CompactionMode, CompactionOptions,
        CompactionPhaseOutcome, CompactionPlan, CompactionPlanningResult, CompactionScope,
        CompactionTask, CompactionTaskKind, DefaultCompactionPlanner, PackEvacuationMetrics,
        PackEvacuationOptions, RewriteResult, SourceBudgetMode, commit_compaction_with_outcome,
        compact_files, compact_files_with_planner,
    },
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyTypeError},
    pyclass::CompareOp,
    types::{PyBool, PyBytes, PyString, PyTuple, PyTypeMethods},
};

use super::*;

fn extract_optional_int<'py, T: FromPyObjectOwned<'py>>(
    key: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<T>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{key} must be an integer, not bool"
        )));
    }
    extract_in_range::<T>(key, value).map(Some)
}

fn extract_optional_float<'py, T: FromPyObjectOwned<'py>>(
    key: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<T>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{key} must be a real number, not bool"
        )));
    }
    extract_in_range::<T>(key, value).map(Some)
}

fn extract_excluded_fragment_ids(key: &str, value: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{key} must be a sequence of integers, not bool"
        )));
    }
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{key} must be a sequence of integers, not {}",
            value.get_type().name()?
        )));
    }
    let mut ids = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{key} entries must be integers, not bool"
            )));
        }
        ids.push(extract_in_range::<u32>(key, &item)?);
    }
    Ok(ids)
}

fn parse_compaction_options(
    options: &Bound<'_, PyDict>,
    config: &std::collections::HashMap<String, String>,
) -> PyResult<(CompactionOptions, bool)> {
    let mut opts = CompactionOptions::from_dataset_config(config)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut reclaim_dead_columns = false;
    let mut transaction_properties: Option<std::collections::HashMap<String, String>> = None;
    let mut commit_message: Option<String> = None;

    for (key, value) in options.into_iter() {
        let key: String = key.extract()?;

        match key.as_str() {
            "target_rows_per_fragment" => {
                if let Some(value) = extract_optional_int(&key, &value)? {
                    opts.target_rows_per_fragment = value;
                }
            }
            "max_rows_per_group" => {
                if let Some(value) = extract_optional_int(&key, &value)? {
                    opts.max_rows_per_group = value;
                }
            }
            "max_bytes_per_file" => {
                opts.max_bytes_per_file = extract_optional_int(&key, &value)?;
            }
            "min_bytes_per_file" => {
                if let Some(bytes) = extract_optional_int(&key, &value)? {
                    opts.min_bytes_per_file = Some(bytes);
                }
            }
            "materialize_deletions" => {
                if let Some(value) = extract_in_range(&key, &value)? {
                    opts.materialize_deletions = value;
                }
            }
            "materialize_deletions_threshold" => {
                if let Some(value) = extract_optional_float(&key, &value)? {
                    opts.materialize_deletions_threshold = value;
                }
            }
            "defer_index_remap" => {
                if let Some(value) = extract_in_range(&key, &value)? {
                    opts.defer_index_remap = value;
                }
            }
            "num_threads" => {
                opts.num_threads = extract_optional_int(&key, &value)?;
            }
            "batch_size" => {
                opts.batch_size = extract_optional_int(&key, &value)?;
            }
            "data_cache_bytes" => {
                opts.data_cache_bytes = extract_optional_int(&key, &value)?;
            }
            "io_buffer_size" => {
                opts.io_buffer_size = extract_optional_int(&key, &value)?;
            }
            "compaction_mode" => {
                let mode_str: Option<String> = extract_in_range(&key, &value)?;
                if let Some(mode_str) = mode_str {
                    opts.compaction_mode = Some(
                        CompactionMode::try_from(mode_str.as_str())
                            .map_err(|e| PyValueError::new_err(e.to_string()))?,
                    );
                }
            }
            "binary_copy_read_batch_bytes" => {
                opts.binary_copy_read_batch_bytes = extract_optional_int(&key, &value)?;
            }
            "max_source_fragments" => {
                opts.max_source_fragments = extract_optional_int(&key, &value)?;
            }
            "max_source_rows" => {
                opts.max_source_rows = extract_optional_int(&key, &value)?;
            }
            "max_source_bytes" => {
                opts.max_source_bytes = extract_optional_int(&key, &value)?;
            }
            "source_budget_mode" => {
                let mode_str: Option<String> = extract_in_range(&key, &value)?;
                if let Some(mode_str) = mode_str {
                    opts.source_budget_mode = SourceBudgetMode::try_from(mode_str.as_str())
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                }
            }
            "excluded_fragment_ids" => {
                opts.excluded_fragment_ids = extract_excluded_fragment_ids(&key, &value)?;
            }
            "data_storage_version" => {
                let version: Option<String> = extract_in_range(&key, &value)?;
                if let Some(version) = version {
                    opts.data_storage_version = Some(version.parse().infer_error()?);
                }
            }
            "max_overlays_per_fragment" => {
                if value.is_instance_of::<PyBool>() {
                    return Err(PyTypeError::new_err(format!(
                        "{key} must be an integer, not bool"
                    )));
                }
                // `None` means "keep the manifest config value", not "disable the
                // trigger"; only the config string "none" disables it.
                if let Some(limit) = extract_in_range::<Option<usize>>(&key, &value)? {
                    opts.max_overlays_per_fragment = Some(limit);
                }
            }
            "max_data_files_per_fragment" => {
                opts.max_data_files_per_fragment = extract_optional_int(&key, &value)?;
            }
            "reclaim_dead_columns" => {
                reclaim_dead_columns = extract_in_range(&key, &value)?;
            }
            "scope" => {
                let scope: Option<String> = extract_in_range(&key, &value)?;
                if let Some(scope) = scope {
                    opts.scope = CompactionScope::try_from(scope.as_str())
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                }
            }
            "transaction_properties" => {
                transaction_properties = extract_in_range(&key, &value)?;
            }
            "commit_message" => {
                commit_message = extract_in_range(&key, &value)?;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid compaction option: {}",
                    key
                )));
            }
        }
    }

    if transaction_properties.is_some() || commit_message.is_some() {
        let mut props = transaction_properties.unwrap_or_default();
        if let Some(message) = commit_message {
            props.insert(LANCE_COMMIT_MESSAGE_KEY.to_string(), message);
        }
        opts.transaction_properties = Some(Arc::new(props));
    }

    Ok((opts, reclaim_dead_columns))
}

pub(crate) fn unwrap_dataset(dataset: Bound<PyAny>) -> PyResult<Bound<Dataset>> {
    let ds = dataset.getattr("_ds")?;
    Ok(ds.cast::<Dataset>()?.clone())
}

fn wrap_fragment<'py>(py: Python<'py>, fragment: &Fragment) -> PyResult<Bound<'py, PyAny>> {
    // Build the dataclass directly. The JSON form of a fragment describes
    // overlay coverage differently from the Python dataclass, so a round-trip
    // fails on any fragment that carries overlays.
    PyLance(fragment).into_pyobject(py)
}

#[pyclass(name = "CompactionMetrics", module = "lance.optimize")]
pub struct PyCompactionMetrics {
    /// int : The number of fragments that have been overwritten.
    #[pyo3(get)]
    pub fragments_removed: usize,
    /// int : The number of new fragments that have been added.
    #[pyo3(get)]
    pub fragments_added: usize,
    /// int : The number of files that have been removed, including deletion files.
    #[pyo3(get)]
    pub files_removed: usize,
    /// int : The number of data files that have been added. A rewrite adds one
    /// per new fragment, a column repack one per new file.
    #[pyo3(get)]
    pub files_added: usize,
}

#[pymethods]
impl PyCompactionMetrics {
    #[new]
    fn new(
        fragments_removed: usize,
        fragments_added: usize,
        files_removed: usize,
        files_added: usize,
    ) -> Self {
        Self {
            fragments_removed,
            fragments_added,
            files_removed,
            files_added,
        }
    }

    fn __getnewargs__(&self) -> (usize, usize, usize, usize) {
        (
            self.fragments_removed,
            self.fragments_added,
            self.files_removed,
            self.files_added,
        )
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "CompactionMetrics(fragments_removed={}, fragments_added={}, files_removed={}, files_added={})",
            self.fragments_removed, self.fragments_added, self.files_removed, self.files_added
        ))
    }
}

impl From<CompactionMetrics> for PyCompactionMetrics {
    fn from(metrics: CompactionMetrics) -> Self {
        Self {
            fragments_removed: metrics.fragments_removed,
            fragments_added: metrics.fragments_added,
            files_removed: metrics.files_removed,
            files_added: metrics.files_added,
        }
    }
}

fn compaction_commit_error(py: Python<'_>, error: CompactionCommitError) -> PyResult<PyErr> {
    let module = py.import("lance.optimize")?;
    let outcome = module.getattr("CompactionPhaseOutcome")?;
    let phase = |value| {
        let fields = match value {
            CompactionPhaseOutcome::NotPublished => ("not_published", None, None),
            CompactionPhaseOutcome::Unknown => ("unknown", None, None),
            CompactionPhaseOutcome::Published { version, metrics } => (
                "published",
                Some(version),
                Some(PyCompactionMetrics::from(metrics)),
            ),
        };
        outcome.call1(fields)
    };
    let cause = crate::error::io_or_commit_conflict(error.source);
    let exception = module.getattr("CompactionCommitError")?.call1((
        cause.value(py),
        phase(error.rewrite)?,
        phase(error.repack)?,
    ))?;
    Ok(PyErr::from_value(exception))
}

/// A plan to compact small dataset fragments into larger ones.
///
/// Created by :py:meth:`lance.optimize.Compaction.plan`.
#[pyclass(name = "CompactionPlan", module = "lance.optimize")]
pub struct PyCompactionPlan(CompactionPlan);

#[pymethods]
impl PyCompactionPlan {
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "CompactionPlan(read_version={}, tasks=<{} compaction tasks>)",
            self.0.read_version(),
            self.num_tasks()
        ))
    }

    /// int : The read version of the dataset that this plan was created from.
    #[getter]
    pub fn read_version(&self) -> u64 {
        self.0.read_version()
    }

    /// int : The number of compaction tasks in the plan.
    pub fn num_tasks(&self) -> usize {
        self.0.num_tasks()
    }

    /// List[CompactionTask] : The individual tasks in the plan.
    #[getter]
    pub fn tasks(&self) -> Vec<PyCompactionTask> {
        self.0.compaction_tasks().map(PyCompactionTask).collect()
    }

    /// Get a JSON representation of the plan.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Warning
    /// -------
    /// The JSON representation is not guaranteed to be stable across versions.
    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not dump CompactionPlan due to error: {}",
                err
            ))
        })
    }

    /// Load a plan from a JSON representation.
    ///
    /// Parameters
    /// ----------
    /// json : str
    ///     The JSON representation of the plan.
    ///
    /// Returns
    /// -------
    /// CompactionPlan
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let task = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not load CompactionPlan due to error: {}",
                err
            ))
        })?;
        Ok(Self(task))
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.optimize")?
            .getattr("CompactionPlan")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for CompactionTask",
            )),
        }
    }
}

#[pyclass(name = "CompactionTask", module = "lance.optimize", from_py_object)]
#[derive(Clone)]
pub struct PyCompactionTask(CompactionTask);

#[pymethods]
impl PyCompactionTask {
    pub fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let fragment_reprs: String = self
            .fragments(py)?
            .iter()
            .map(|f| f.call_method0("__repr__")?.extract())
            .collect::<PyResult<Vec<String>>>()?
            .join(", ");
        Ok(format!(
            "CompactionTask(read_version={}, kind={}, fragments=[{}])",
            self.0.read_version,
            self.kind(),
            fragment_reprs
        ))
    }

    /// int : The read version of the dataset that this task was created from.
    #[getter]
    pub fn read_version(&self) -> u64 {
        self.0.read_version
    }

    /// str : ``"rewrite_fragments"`` for a task that rewrites its fragments,
    /// ``"repack_columns"`` for one that repacks its fragment's columns.
    #[getter]
    pub fn kind(&self) -> &'static str {
        match self.0.task.kind {
            CompactionTaskKind::RewriteFragments => "rewrite_fragments",
            CompactionTaskKind::RepackColumns { .. } => "repack_columns",
        }
    }

    /// Optional[List[List[int]]] : For a column repack, the new data files it
    /// writes, each the field ids of the top-level columns it holds. ``None``
    /// for a task that rewrites its fragments.
    #[getter]
    pub fn repack_files(&self) -> Option<Vec<Vec<i32>>> {
        match &self.0.task.kind {
            CompactionTaskKind::RewriteFragments => None,
            CompactionTaskKind::RepackColumns { files } => Some(files.clone()),
        }
    }

    /// List[lance.fragment.FragmentMetadata] : The fragments that will be compacted.
    #[getter]
    pub fn fragments<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.0
            .task
            .fragments
            .iter()
            .map(|f| wrap_fragment(py, f))
            .collect()
    }

    /// Execute the compaction task and return the :py:class:`RewriteResult`.
    ///
    /// The rewrite result should be passed onto :py:meth:`lance.optimize.Compaction.commit`.
    pub fn execute(&self, dataset: Bound<PyAny>) -> PyResult<PyRewriteResult> {
        let dataset = unwrap_dataset(dataset)?;
        let dataset = dataset.borrow().clone();
        let result = rt()
            .block_on(
                None,
                async move { self.0.execute(dataset.ds.as_ref()).await },
            )?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;

        Ok(PyRewriteResult(result))
    }

    /// Get a JSON representation of the task.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Warning
    /// -------
    /// The JSON representation is not guaranteed to be stable across versions.
    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not dump CompactionTask due to error: {}",
                err
            ))
        })
    }

    /// Load a task from a JSON representation.
    ///
    /// Parameters
    /// ----------
    /// json : str
    ///     The JSON representation of the task.
    ///
    /// Returns
    /// -------
    /// CompactionTask
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let task = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not load CompactionTask due to error: {}",
                err
            ))
        })?;
        Ok(Self(task))
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.optimize")?
            .getattr("CompactionTask")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: Self, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for CompactionTask",
            )),
        }
    }
}

/// The result of a single compaction task.
///
/// Created by :py:meth:`lance.optimize.CompactionTask.execute`.
///
/// This result is pickle-able, so it can be serialized and sent back to the
/// main process to be passed to :py:meth:`lance.optimize.Compaction.commit`.
#[pyclass(name = "RewriteResult", module = "lance.optimize", from_py_object)]
#[derive(Clone)]
pub struct PyRewriteResult(RewriteResult);

#[pymethods]
impl PyRewriteResult {
    pub fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let orig_fragment_reprs: String = self
            .original_fragments(py)?
            .iter()
            .map(|f| f.call_method0("__repr__")?.extract())
            .collect::<PyResult<Vec<String>>>()?
            .join(", ");
        let new_fragment_reprs: String = self
            .new_fragments(py)?
            .iter()
            .map(|f| f.call_method0("__repr__")?.extract())
            .collect::<PyResult<Vec<String>>>()?
            .join(", ");

        Ok(format!(
            "RewriteResult(read_version={}, new_fragments=[{}], old_fragments=[{}])",
            self.0.read_version, new_fragment_reprs, orig_fragment_reprs,
        ))
    }

    /// int : The version of the dataset the optimize operation is based on.
    #[getter]
    pub fn read_version(&self) -> u64 {
        self.0.read_version
    }

    /// List[lance.fragment.FragmentMetadata] : The metadata for fragments that are being replaced.
    #[getter]
    pub fn original_fragments<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.0
            .original_fragments
            .iter()
            .map(|f| wrap_fragment(py, f))
            .collect()
    }

    /// List[lance.fragment.FragmentMetadata] : The metadata for fragments that are being added.
    #[getter]
    pub fn new_fragments<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.0
            .new_fragments
            .iter()
            .map(|f| wrap_fragment(py, f))
            .collect()
    }

    /// Get a JSON representation of the result.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Warning
    /// -------
    /// The JSON representation is not guaranteed to be stable across versions.
    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not dump RewriteResult due to error: {}",
                err
            ))
        })
    }

    /// Load a result from a JSON representation.
    ///
    /// Parameters
    /// ----------
    /// json : str
    ///     The JSON representation of the result.
    ///
    /// Returns
    /// -------
    /// RewriteResult
    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let result = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not load RewriteResult due to error: {}",
                err
            ))
        })?;
        Ok(Self(result))
    }

    /// CompactionMetrics : The metrics from this compaction task.
    #[getter]
    pub fn metrics(&self) -> PyResult<PyCompactionMetrics> {
        Ok(self.0.metrics.clone().into())
    }

    pub fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.optimize")?
            .getattr("RewriteResult")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: Self, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for RewriteResult",
            )),
        }
    }
}

fn plan_compaction(
    dataset: Bound<PyAny>,
    options: Bound<PyAny>,
) -> PyResult<CompactionPlanningResult> {
    let dataset = Arc::clone(&unwrap_dataset(dataset)?.borrow().ds);
    let (opts, reclaim_dead_columns) =
        parse_compaction_options(options.cast::<PyDict>()?, &dataset.manifest.config)?;
    let planner = if reclaim_dead_columns {
        DefaultCompactionPlanner::new_with_reclaim_dead_columns(opts).infer_error()?
    } else {
        DefaultCompactionPlanner::new(opts).map_err(|err| PyIOError::new_err(err.to_string()))?
    };
    rt().block_on(None, planner.plan_with_budget(&dataset))?
        .map_err(|err| PyIOError::new_err(err.to_string()))
}

/// File compaction operation.
///
/// To run with multiple threads in a single process, just use :py:meth:`execute()`.
///
/// To run with multiple processes, first use :py:meth:`plan()` to construct a
/// plan, then execute the tasks in parallel, and finally use :py:meth:`commit()`.
/// The :py:class:`CompactionPlan` contains many :py:class:`CompactionTask` objects,
/// which can be pickled and sent to other processes. The tasks produce
/// :py:class:`RewriteResult` objects, which can be pickled and sent back to the
/// main process to be passed to :py:meth:`commit()`.
#[pyclass(name = "Compaction", module = "lance.optimize")]
pub struct PyCompaction;

#[pymethods]
impl PyCompaction {
    /// Execute a full compaction operation.
    ///
    /// Parameters
    /// ----------
    /// dataset : lance.Dataset
    ///    The dataset to compact. The dataset instance will be updated to the
    ///    new version once complete, unless another thread is using it at that
    ///    moment; then it stays at its previous version and a warning is logged.
    ///    Rewrites and repacks commit separately, so after an error it may be at
    ///    a version the rewrites made.
    /// options : CompactionOptions
    ///    The compaction options.
    ///
    /// Returns
    /// -------
    /// CompactionMetrics
    ///     The metrics from the compaction operation.
    #[staticmethod]
    pub fn execute(dataset: Bound<PyAny>, options: Bound<PyAny>) -> PyResult<PyCompactionMetrics> {
        let dataset_ref = unwrap_dataset(dataset)?;
        let dataset = dataset_ref.borrow().clone();
        // Make sure we parse the options within a scoped GIL context, so we
        // aren't holding the GIL while blocking the thread on the operation.
        let options = options.cast::<PyDict>()?;
        let config = dataset.ds.manifest.config.clone();
        let (opts, reclaim_dead_columns) = parse_compaction_options(options, &config)?;
        let mut new_ds = dataset.ds.as_ref().clone();
        let result = if reclaim_dead_columns {
            let remapper = Arc::new(DatasetIndexRemapperOptions::default());
            let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(opts)
                .infer_error()?
                .with_index_remapper(remapper.as_ref());
            rt().block_on(
                None,
                compact_files_with_planner(&mut new_ds, Some(remapper), &planner),
            )
        } else {
            rt().block_on(None, compact_files(&mut new_ds, opts, None))
        };
        // A run that rewrites and repacks commits them separately. If the
        // repack commit fails or is interrupted, `new_ds` is at the rewrite's
        // version, which has landed.
        if new_ds.manifest.version != dataset.ds.manifest.version {
            set_committed_dataset(&dataset_ref, Arc::new(new_ds));
        }
        let metrics = result?.io_or_commit_conflict_error()?;
        Ok(metrics.into())
    }

    /// Plan a compaction operation.
    ///
    /// This is intended for users who want to run compaction in a distributed
    /// fashion. For running on a single process, use :py:meth:`execute()`
    /// instead.
    ///
    /// Parameters
    /// ----------
    /// dataset : lance.Dataset
    ///   The dataset to compact.
    /// options : CompactionOptions
    ///   The compaction options.
    ///
    /// Returns
    /// -------
    /// CompactionPlan
    #[staticmethod]
    pub fn plan(dataset: Bound<PyAny>, options: Bound<PyAny>) -> PyResult<PyCompactionPlan> {
        Ok(PyCompactionPlan(plan_compaction(dataset, options)?.plan))
    }

    /// Plan compaction and report which tasks fit the source budgets.
    ///
    /// Returns a :py:class:`lance.optimize.CompactionPlanningResult` containing
    /// the usual worker plan and a source-budget summary from the same pass.
    /// A scheduler can read the minimum row budget for a blocked first task:
    ///
    /// .. code-block:: python
    ///
    ///     result = Compaction.plan_with_budget(ds, {"max_source_rows": 500_000})
    ///     budget = result.source_budget
    ///     if budget.is_blocked and "rows" in budget.limiting_budgets:
    ///         print(budget.next_task_source_rows)
    #[staticmethod]
    pub fn plan_with_budget<'py>(
        py: Python<'py>,
        dataset: Bound<PyAny>,
        options: Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = plan_compaction(dataset, options)?;
        let summary = result.source_budget;
        let module = py.import("lance.optimize")?;
        let limits = pythonize::pythonize(py, &summary.limiting_budgets)?;
        let budget = module.getattr("SourceBudgetSummary")?.call1((
            summary.candidate_tasks,
            summary.selected_tasks,
            summary.selected_source_rows,
            summary.selected_source_fragments,
            summary.selected_source_bytes,
            summary.next_task_source_rows,
            summary.next_task_source_fragments,
            summary.next_task_source_bytes,
            limits.cast::<PyList>()?.to_tuple(),
            summary.is_blocked(),
            summary.budget_exhausted(),
        ))?;
        module
            .getattr("CompactionPlanningResult")?
            .call1((PyCompactionPlan(result.plan), budget))
    }

    /// Commit a compaction operation.
    ///
    /// Once tasks from :py:meth:`plan()` have been executed, the results can
    /// be passed to this method to commit the compaction. It is not required
    /// that all of the original tasks are passed. For example, if only a subset
    /// were successful or completed before a deadline, you can pass just those.
    ///
    /// Parameters
    /// ----------
    /// dataset : lance.Dataset
    ///     The dataset to compact. The dataset instance will be updated to the
    ///     new version once committed, unless another thread is using it at that
    ///     moment; then it stays at its previous version and a warning is logged.
    ///     Rewrites and repacks commit separately,
    ///     so after an error it may be at a version the rewrites made; plan
    ///     again rather than passing the same results back.
    /// rewrites : List[RewriteResult]
    ///     The results of the compaction tasks to include in the commit.
    /// options : dict, optional
    ///     Compaction options to apply at commit time.
    ///     When absent or ``None``, defaults to ``CompactionOptions::default()``.
    ///
    /// Returns
    /// -------
    /// CompactionMetrics
    ///
    /// Raises
    /// ------
    /// lance.optimize.CompactionCommitError
    ///     Inspect the ``rewrite`` and ``repack`` outcomes to see which phases
    ///     published. Only confirmed phases carry metrics and a version.
    ///     For example, ``error.rewrite.version`` may be set after a repack fails.
    #[staticmethod]
    #[pyo3(signature = (dataset, rewrites, options = None))]
    pub fn commit(
        dataset: Bound<PyAny>,
        rewrites: Vec<PyRewriteResult>,
        options: Option<Bound<PyDict>>,
    ) -> PyResult<PyCompactionMetrics> {
        let dataset_ref = unwrap_dataset(dataset)?;
        let dataset = dataset_ref.borrow().clone();
        let config = dataset.ds.manifest.config.clone();
        let opts = match options {
            Some(ref dict) => parse_compaction_options(dict, &config)?.0,
            None => CompactionOptions::default(),
        };
        let rewrites: Vec<RewriteResult> = rewrites.into_iter().map(|r| r.0).collect();
        let mut new_ds = dataset.ds.as_ref().clone();
        let fut = commit_compaction_with_outcome(
            &mut new_ds,
            rewrites,
            Arc::new(DatasetIndexRemapperOptions::default()),
            &opts,
        );
        let result = rt().block_on(None, fut);
        // See `execute`: the rewrites may have landed even on an error.
        if new_ds.manifest.version != dataset.ds.manifest.version {
            set_committed_dataset(&dataset_ref, Arc::new(new_ds));
        }
        match result? {
            Ok(metrics) => Ok(metrics.into()),
            Err(error) => Err(compaction_commit_error(dataset_ref.py(), *error)?),
        }
    }
}

/// Payload accounting returned by :py:meth:`lance.dataset.DatasetOptimizer.evacuate_blob_packs`.
#[pyclass(name = "PackEvacuationMetrics", module = "lance.optimize")]
pub struct PyPackEvacuationMetrics {
    /// int : Distinct fragments with replacement files.
    #[pyo3(get)]
    pub fragments_rewritten: usize,
    /// int : Distinct source objects selected, including fully dead objects.
    #[pyo3(get)]
    pub objects_evacuated: usize,
    /// int : Relocated pack bytes after coalescing shared ranges, excluding Inline values.
    #[pyo3(get)]
    pub live_bytes_rewritten: u64,
    /// int : Source bytes minus copied bytes, assuming all old references expire.
    #[pyo3(get)]
    pub estimated_bytes_reclaimed: u64,
    /// int : New independently addressed payload objects.
    #[pyo3(get)]
    pub packs_written: usize,
}

#[pymethods]
impl PyPackEvacuationMetrics {
    #[new]
    fn new(
        fragments_rewritten: usize,
        objects_evacuated: usize,
        live_bytes_rewritten: u64,
        estimated_bytes_reclaimed: u64,
        packs_written: usize,
    ) -> Self {
        Self {
            fragments_rewritten,
            objects_evacuated,
            live_bytes_rewritten,
            estimated_bytes_reclaimed,
            packs_written,
        }
    }

    fn __getnewargs__(&self) -> (usize, usize, u64, u64, usize) {
        (
            self.fragments_rewritten,
            self.objects_evacuated,
            self.live_bytes_rewritten,
            self.estimated_bytes_reclaimed,
            self.packs_written,
        )
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "PackEvacuationMetrics(fragments_rewritten={}, objects_evacuated={}, live_bytes_rewritten={}, estimated_bytes_reclaimed={}, packs_written={})",
            self.fragments_rewritten,
            self.objects_evacuated,
            self.live_bytes_rewritten,
            self.estimated_bytes_reclaimed,
            self.packs_written
        ))
    }

    fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        let eq = self.fragments_rewritten == other.fragments_rewritten
            && self.objects_evacuated == other.objects_evacuated
            && self.live_bytes_rewritten == other.live_bytes_rewritten
            && self.estimated_bytes_reclaimed == other.estimated_bytes_reclaimed
            && self.packs_written == other.packs_written;
        match op {
            CompareOp::Eq => Ok(eq),
            CompareOp::Ne => Ok(!eq),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for PackEvacuationMetrics",
            )),
        }
    }
}

impl From<PackEvacuationMetrics> for PyPackEvacuationMetrics {
    fn from(metrics: PackEvacuationMetrics) -> Self {
        Self {
            fragments_rewritten: metrics.fragments_rewritten,
            objects_evacuated: metrics.objects_evacuated,
            live_bytes_rewritten: metrics.live_bytes_rewritten,
            estimated_bytes_reclaimed: metrics.estimated_bytes_reclaimed,
            packs_written: metrics.packs_written,
        }
    }
}

fn extract_evacuation_columns(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "columns must be an iterable of str, not a single str or bytes",
        ));
    }
    let mut columns = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        if !item.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!(
                "columns entries must be str, got {}",
                item.get_type().name()?
            )));
        }
        columns.push(item.extract::<String>()?);
    }
    Ok(columns)
}

fn extract_ratio(py: Python<'_>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a real number, not bool"
        )));
    }
    let real_type = py.import("numbers")?.getattr("Real")?;
    if !value.is_instance(&real_type)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a real number, got {}",
            value.get_type().name()?
        )));
    }
    value.extract::<f64>()
}

fn extract_max_bytes_to_rewrite(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<u64> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "max_bytes_to_rewrite must be an integer, not bool",
        ));
    }
    let integral_type = py.import("numbers")?.getattr("Integral")?;
    if !value.is_instance(&integral_type)? {
        return Err(PyTypeError::new_err(format!(
            "max_bytes_to_rewrite must be an integer, got {}",
            value.get_type().name()?
        )));
    }
    let index = py.import("operator")?.call_method1("index", (value,))?;
    extract_in_range::<u64>("max_bytes_to_rewrite", &index)
}

fn extract_strict_bool(name: &str, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a bool, got {}",
            value.get_type().name()?
        )));
    }
    value.extract::<bool>()
}

fn parse_pack_evacuation_options(
    py: Python<'_>,
    columns: Option<&Bound<'_, PyAny>>,
    min_dead_bytes_ratio: Option<&Bound<'_, PyAny>>,
    min_reclaim_to_rewrite_ratio: Option<&Bound<'_, PyAny>>,
    max_bytes_to_rewrite: Option<&Bound<'_, PyAny>>,
    force: Option<&Bound<'_, PyAny>>,
) -> PyResult<PackEvacuationOptions> {
    let force = match force {
        Some(val) if !val.is_none() => extract_strict_bool("force", val)?,
        _ => false,
    };
    let mut opts = PackEvacuationOptions {
        force,
        ..PackEvacuationOptions::default()
    };
    if let Some(cols) = columns
        && !cols.is_none()
    {
        opts.columns = extract_evacuation_columns(cols)?;
    }
    if let Some(val) = min_dead_bytes_ratio
        && !val.is_none()
    {
        opts.min_dead_bytes_ratio = extract_ratio(py, "min_dead_bytes_ratio", val)?;
    }
    if let Some(val) = min_reclaim_to_rewrite_ratio
        && !val.is_none()
    {
        opts.min_reclaim_to_rewrite_ratio = extract_ratio(py, "min_reclaim_to_rewrite_ratio", val)?;
    }
    if let Some(val) = max_bytes_to_rewrite
        && !val.is_none()
    {
        opts.max_bytes_to_rewrite = Some(extract_max_bytes_to_rewrite(py, val)?);
    }
    Ok(opts)
}

#[pyfunction]
#[pyo3(
    name = "_evacuate_blob_packs",
    signature = (
        dataset,
        *,
        columns = None,
        min_dead_bytes_ratio = None,
        min_reclaim_to_rewrite_ratio = None,
        max_bytes_to_rewrite = None,
        force = None,
    )
)]
pub(crate) fn evacuate_blob_packs(
    py: Python<'_>,
    dataset: Bound<'_, PyAny>,
    columns: Option<Bound<'_, PyAny>>,
    min_dead_bytes_ratio: Option<Bound<'_, PyAny>>,
    min_reclaim_to_rewrite_ratio: Option<Bound<'_, PyAny>>,
    max_bytes_to_rewrite: Option<Bound<'_, PyAny>>,
    force: Option<Bound<'_, PyAny>>,
) -> PyResult<PyPackEvacuationMetrics> {
    let opts = parse_pack_evacuation_options(
        py,
        columns.as_ref(),
        min_dead_bytes_ratio.as_ref(),
        min_reclaim_to_rewrite_ratio.as_ref(),
        max_bytes_to_rewrite.as_ref(),
        force.as_ref(),
    )?;
    let dataset_ref = unwrap_dataset(dataset)?;
    let dataset = dataset_ref.try_borrow()?.clone();
    let mut new_ds = dataset.ds.as_ref().clone();
    let metrics = rt()
        .block_on(Some(py), new_ds.evacuate_blob_packs(opts))?
        .infer_error()?;
    if !Arc::ptr_eq(&new_ds.manifest, &dataset.ds.manifest) {
        set_committed_dataset(&dataset_ref, Arc::new(new_ds));
    }
    Ok(metrics.into())
}
