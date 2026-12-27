// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::str;
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};

use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::*;
use arrow_array::Array;
use arrow_array::{RecordBatch, RecordBatchReader, UInt64Array, make_array};
use arrow_cast::cast_with_options;
use arrow_data::ArrayData;
use arrow_schema::{DataType, Schema as ArrowSchema};
use async_trait::async_trait;
use blob::LanceBlobFile;
use chrono::{DateTime, Duration, Utc};
use datafusion_common::ScalarValue;
use futures::StreamExt;
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::bq::storage::RabitQuantizationMetadata;
use lance_index::vector::kmeans::KMeansAlgorithm;
use lance_index::vector::kmeans::emeans::EMeansParams;
use lance_io::storage::Path;
use log::error;
use pyo3::exceptions::{
    PyAttributeError, PyOverflowError, PyRuntimeError, PyStopIteration, PyTypeError,
};
use pyo3::types::{PyBool, PyBytes, PyInt, PyList, PyString, PyTuple};
use pyo3::{IntoPyObjectExt, prelude::*};
use pyo3::{
    PyResult,
    exceptions::{PyIOError, PyKeyError, PyValueError},
    intern,
    pybacked::PyBackedStr,
    pyclass,
    types::{IntoPyDict, PyDict},
};
use tokio::sync::{Notify, oneshot};
use uuid::Uuid;

use lance::dataset::cleanup::{CleanupFileKind, CleanupPolicyBuilder, parse_cleanup_policy};
use lance::dataset::mem_wal::WriterOptions;
use lance::dataset::refs::{
    BranchContents, BranchDeletionBlockers, BranchIdentifier, BranchLocation, Ref, TagContents,
};
use lance::dataset::rowids::row_ids_to_row_addrs;
use lance::dataset::scanner::{
    AggregateExpr, ColumnOrdering, DatasetRecordBatchStream, ExecutionStatsCallback, ExprFilter,
    MaterializationStyle, OrderedIndexMode, RowAddrMask, RowAddrTreeMap, ScalarIndexPolicy,
};
use lance::dataset::statistics::{DataStatistics, DatasetStatisticsExt};
use lance::dataset::{
    ColumnAlteration, ColumnGroupKey, ColumnGroupSpec, ColumnGroupWriteMode, MissingRowPolicy,
    ProjectionRequest, RegroupColumnGroupsRequest, RegroupGroup, TakeBuilder,
    validate_dataset_root_for_drop,
};
use lance::dataset::{CommitBuilder, NewColumnTransform, WriteDestination};
use lance::dataset::{
    Dataset as LanceDataset, DatasetRuntimeConfig, DeleteBuilder, ReadParams, UpdateBuilder,
    Version, VersionRef,
    fragment::FileFragment as LanceFileFragment,
    scanner::Scanner as LanceScanner,
    transaction::{Operation, Transaction},
};
use lance::index::vector::utils::{get_vector_type, validate_vector_index};
use lance::index::vector::vector_index_row_addrs_to_row_ids;
use lance::index::{
    DatasetIndexExt, DatasetIndexInternalExt, IndexMergePlan, IndexMergeResult,
    IndexScanStatisticsOptions, vector::VectorIndexParams,
};
use lance::{dataset::builder::DatasetBuilder, index::vector::IndexFileVersion};
use lance_arrow::as_fixed_size_list_array;
use lance_core::Error;
use lance_core::datatypes::BlobHandling;
use lance_core::memory::MemorySnapshot;
use lance_encoding::decoder::DecoderConfig;
use lance_file::reader::FileReaderOptions;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery, PhraseQuery};
use lance_index::{
    FtsPrewarmOptions, IndexParams, IndexType, PrewarmOptions,
    progress::IndexBuildProgress,
    scalar::inverted::{DocumentGranularity, InvertedListFormatVersion},
    scalar::{FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams},
    vector::{
        hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, pq::PQBuildParams,
        sq::builder::SQBuildParams,
    },
};
use lance_io::storage::{
    LanceNamespaceStorageOptionsProvider, StorageOptionsAccessor, StorageParams,
};
use lance_linalg::distance::MetricType;
use lance_table::format::{Fragment, IndexMetadata, Manifest, pb};
use lance_table::io::commit::CommitHandler;
use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
use lance_table::transaction::resolve_arrow_field_ids;

use crate::error::{PythonErrorExt, io_or_commit_conflict};
use crate::executor::attach_callback;
use crate::file::storage_from_uri_or_path;
use crate::fragment::FileFragment;
use crate::fts::FtsTokenizerOptions;
use crate::indices::{
    PyIndexConfig, PyIndexDescription, PyIndexLabelStatistics, PyIndexNGramStatistics,
    PyIndexScanStatistics, PyIndexTermStatistics, extract_index_segments, parse_index_segment_ids,
};
use crate::namespace::extract_namespace_arc;
use crate::rowids::{extract_take_positions, extract_take_row_ids};
use crate::rt;
use crate::scanner::{
    PyFullTextQuery, PySearchFilter, ScanStatistics, vector_query_params_from_dict,
};
use crate::schema::{LanceSchema, logical_schema_from_lance};
use crate::session::Session;
use crate::storage_options::PyStorageOptionsAccessor;
use crate::utils::{PyJson, PyLance};
use crate::{LanceReader, Scanner};
use lance::io::commit::namespace_manifest::LanceNamespaceExternalManifestStore;

use self::base_path::DatasetBasePath;
use self::cleanup::{
    CleanupCandidateFile, CleanupExplanation, CleanupReferencedBranch, CleanupStats,
    ExpireVersionsPlan, ExpireVersionsStats,
};
use self::commit::PyCommitLock;
use self::delta::DatasetDeltaBuilder;
use self::io_stats::IoStats;
use self::manifest_info::ManifestInfo;
use self::read_snapshot::PyReadSnapshot;
use self::sql::SqlQueryBuilder;
use self::write::{PyWriteDest, transforms_from_python};

pub(crate) mod base_path;
pub mod blob;
pub mod cleanup;
pub mod commit;
pub(crate) mod delta;
pub mod io_stats;
pub(crate) mod manifest_info;
pub(crate) mod merge_insert;
pub mod optimize;
pub mod optimize_indices;
pub(crate) mod read_snapshot;
mod replayable;
pub(crate) mod sql;
pub mod stats;
pub(crate) mod write;

pub(crate) const LANCE_COMMIT_MESSAGE_KEY: &str = "__lance_commit_message";
const INDEX_PROGRESS_QUEUE_SIZE: usize = 1024;

type PyBlobBytes = Option<Py<PyBytes>>;
type PyReadBlob = (u64, PyBlobBytes);
type PyReadBlobRange = (usize, u64, PyBlobBytes);

/// The table root of a dataset opened at `uri`. A branch dataset is reopened at
/// its branch uri, so the branch recorded in the serialized manifest is stripped.
fn table_root_uri(uri: &str, manifest: Option<&[u8]>) -> PyResult<String> {
    let Some(bytes) = manifest else {
        return Ok(uri.to_string());
    };
    let manifest = <pb::Manifest as prost::Message>::decode(bytes)
        .map_err(|e| PyValueError::new_err(e.to_string()))
        .and_then(|m| Manifest::try_from(m).infer_error())?;
    BranchLocation::root_uri(uri, manifest.branch.as_deref()).infer_error()
}

fn read_blobs_to_python(py: Python<'_>, blobs: Vec<lance::dataset::ReadBlob>) -> Vec<PyReadBlob> {
    blobs
        .into_iter()
        .map(|blob| {
            (
                blob.row_address,
                blob.data.map(|data| PyBytes::new(py, &data).unbind()),
            )
        })
        .collect()
}

fn read_blob_ranges_to_python(
    py: Python<'_>,
    ranges: Vec<lance::dataset::ReadBlobRange>,
) -> Vec<PyReadBlobRange> {
    ranges
        .into_iter()
        .map(|range| {
            (
                range.request_index,
                range.row_address,
                range.data.map(|data| PyBytes::new(py, &data).unbind()),
            )
        })
        .collect()
}

fn blob_range_requests_from_tuples(
    requests: Vec<(u64, u64, u64)>,
) -> Vec<lance::dataset::BlobRangeRequest> {
    requests
        .into_iter()
        .map(|(row, offset, length)| lance::dataset::BlobRangeRequest::new(row, offset, length))
        .collect()
}

fn configure_read_blobs_builder(
    mut builder: lance::dataset::ReadBlobsBuilder,
    io_buffer_size: Option<u64>,
    preserve_order: Option<bool>,
) -> lance::dataset::ReadBlobsBuilder {
    if let Some(bytes) = io_buffer_size {
        builder = builder.with_io_buffer_size_bytes(bytes);
    }
    if let Some(preserve) = preserve_order {
        builder = builder.preserve_order(preserve);
    }
    builder
}

fn configure_read_blob_ranges_builder(
    mut builder: lance::dataset::ReadBlobRangesBuilder,
    io_buffer_size: Option<u64>,
    preserve_order: Option<bool>,
) -> lance::dataset::ReadBlobRangesBuilder {
    if let Some(bytes) = io_buffer_size {
        builder = builder.with_io_buffer_size_bytes(bytes);
    }
    if let Some(preserve) = preserve_order {
        builder = builder.preserve_order(preserve);
    }
    builder
}

#[allow(clippy::too_many_arguments)]
fn writer_options_from_kwargs(
    durable_write: Option<bool>,
    max_wal_buffer_size: Option<usize>,
    max_wal_flush_interval_ms: Option<u64>,
    max_memtable_size: Option<usize>,
    max_memtable_rows: Option<usize>,
    max_memtable_batches: Option<usize>,
    max_unflushed_memtable_bytes: Option<usize>,
    manifest_scan_batch_size: Option<usize>,
    backpressure_log_interval_ms: Option<u64>,
    stats_log_interval_ms: Option<u64>,
    hnsw_params: Option<HashMap<String, HashMap<String, u32>>>,
) -> PyResult<WriterOptions> {
    use std::time::Duration;

    let mut options = WriterOptions {
        durable_write,
        max_wal_buffer_size,
        max_wal_flush_interval: max_wal_flush_interval_ms.map(|ms| Some(Duration::from_millis(ms))),
        max_memtable_size,
        max_memtable_rows,
        max_memtable_batches,
        max_unflushed_memtable_bytes,
        manifest_scan_batch_size,
        backpressure_log_interval: backpressure_log_interval_ms.map(Duration::from_millis),
        stats_log_interval: stats_log_interval_ms
            .map(|ms| (ms != 0).then(|| Duration::from_millis(ms))),
        ..Default::default()
    };
    if let Some(overrides) = hnsw_params {
        // {index_name: {param: value}} -> HnswBuildParams, rejecting unknown
        // keys so typos surface instead of being silently ignored.
        for (index_name, params) in overrides {
            let mut build = HnswBuildParams::default();
            for (key, value) in params {
                match key.as_str() {
                    "num_edges" => build = build.num_edges(value as usize),
                    "ef_construction" => build = build.ef_construction(value as usize),
                    "max_level" => build = build.max_level(value as u16),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown HNSW build param '{}' for index '{}'; \
                             expected one of 'num_edges', 'ef_construction', 'max_level'",
                            other, index_name
                        )));
                    }
                }
            }
            options.hnsw_params.insert(index_name, build);
        }
    }
    Ok(options)
}

fn convert_reader(reader: &Bound<PyAny>) -> PyResult<Box<dyn RecordBatchReader + Send>> {
    let py = reader.py();
    if reader.is_instance_of::<Scanner>() {
        let scanner: Scanner = reader.extract()?;
        Ok(Box::new(
            rt().spawn(Some(py), async move { scanner.to_reader().await })?
                .map_err(|err| PyValueError::new_err(err.to_string()))?,
        ))
    } else {
        Ok(Box::new(ArrowArrayStreamReader::from_pyarrow_bound(
            reader,
        )?))
    }
}

/// Lance Dataset that will be wrapped by another class in Python
#[pyclass(name = "_Dataset", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct Dataset {
    #[pyo3(get)]
    uri: String,
    pub(crate) ds: Arc<LanceDataset>,
}

/// Point the handle at `new_ds` after a commit that has already landed.
///
/// Another thread may be inside a method of the same handle. Then the handle stays
/// at its previous version, as it would after a commit by another writer, instead of
/// failing after the commit went through.
pub(crate) fn set_committed_dataset(dataset: &Bound<'_, Dataset>, new_ds: Arc<LanceDataset>) {
    match dataset.try_borrow_mut() {
        Ok(mut handle) => handle.ds = new_ds,
        Err(_) => log::warn!(
            "Committed version {}, but another thread is using this dataset handle, so it \
             stays at its previous version",
            new_ds.version().version
        ),
    }
}

impl Dataset {
    #[allow(clippy::too_many_arguments)]
    async fn cleanup_operation(
        &self,
        older_than_micros: Option<i64>,
        before_timestamp: Option<DateTime<Utc>>,
        retain_versions: Option<usize>,
        delete_unverified: Option<bool>,
        error_if_tagged_old_versions: Option<bool>,
        versions: Option<Vec<u64>>,
        keep_one_micros: Option<(i64, i64)>,
        policy_json: Option<String>,
        unverified_min_age: Option<std::time::Duration>,
    ) -> lance_core::Result<lance::dataset::cleanup::CleanupOperation<'_>> {
        let mut builder = CleanupPolicyBuilder::default();
        if let Some(v) = older_than_micros
            && v < 0
        {
            // A negative age moves the cutoff into the future.
            return Err(lance::Error::invalid_input(format!(
                "older_than must be non-negative, got {v} microseconds"
            )));
        }
        if let Some(timestamp) = before_timestamp {
            builder = builder.before_timestamp(timestamp);
        }
        if let Some(v) = retain_versions {
            builder = builder.retain_n_versions(self.ds.as_ref(), v).await?;
        }
        if let Some(v) = delete_unverified {
            builder = builder.delete_unverified(v);
        }
        if let Some(v) = error_if_tagged_old_versions {
            builder = builder.error_if_tagged_old_versions(v);
        }
        if let Some(v) = versions {
            builder = builder.versions(v)?;
        }
        let mut operation = self.ds.cleanup(builder.build());
        if let Some(age) = unverified_min_age {
            if delete_unverified == Some(true) {
                return Err(lance::Error::invalid_input(
                    "unverified_min_age cannot be combined with delete_unverified=True",
                ));
            }
            operation = operation.with_unverified_min_age(age);
        }
        if let Some((value, age)) = keep_one_micros {
            let period = std::time::Duration::from_micros(u64::try_from(value).map_err(|_| {
                lance::Error::invalid_input(format!(
                    "keep_one.per_interval must be positive, got {value} microseconds"
                ))
            })?);
            let age = u64::try_from(age).map_err(|_| {
                lance::Error::invalid_input(format!(
                    "keep_one.older_than must be at least 2 days, got {age} microseconds"
                ))
            })?;
            operation = operation.with_keep_one(period, std::time::Duration::from_micros(age))?;
        }
        if let Some(value) = policy_json {
            if older_than_micros.is_some() || keep_one_micros.is_some() {
                return Err(lance::Error::invalid_input(
                    "policy cannot be combined with older_than or keep_one",
                ));
            }
            operation = operation.with_retention_policy(parse_cleanup_policy(&value)?)?;
        }
        Ok(operation)
    }
}

/// The time `age_micros` microseconds before now, for the cleanup and expire cutoffs.
///
/// An age that reaches past the earliest timestamp chrono can represent is rejected
/// instead of panicking.
fn cutoff_before_now(age_micros: i64, name: &str) -> lance_core::Result<DateTime<Utc>> {
    let age = Duration::microseconds(age_micros);
    Utc::now().checked_sub_signed(age).ok_or_else(|| {
        lance::Error::invalid_input(format!(
            "{name} {age} reaches past the earliest representable timestamp"
        ))
    })
}

fn cleanup_stats(stats: lance::dataset::cleanup::RemovalStats) -> CleanupStats {
    CleanupStats {
        bytes_removed: stats.bytes_removed,
        bytes_removed_is_estimate: stats.bytes_removed_is_estimate,
        old_versions: stats.old_versions,
        data_files_removed: stats.data_files_removed,
        transaction_files_removed: stats.transaction_files_removed,
        index_files_removed: stats.index_files_removed,
        deletion_files_removed: stats.deletion_files_removed,
        column_manifests_removed: stats.column_manifests_removed,
        failed_deletes: stats.failed_deletes,
    }
}

/// Build an `ExpireVersionsPolicy` from the Python-facing arguments.
///
/// `keep_one_per_micros` is microseconds rather than seconds: `timedelta` resolves to
/// microseconds, so this is lossless, whereas truncating to seconds would silently widen a
/// sub-second width and delete more history than asked for.
fn expire_versions_policy(
    before_micros: Option<i64>,
    before_version: Option<u64>,
    keep_one_per_micros: Option<u64>,
    error_if_tagged_old_versions: Option<bool>,
    delete_rate_limit: Option<u64>,
) -> PyResult<lance::dataset::expire::ExpireVersionsPolicy> {
    let mut builder = lance::dataset::expire::ExpireVersionsPolicyBuilder::default();
    if let Some(micros) = before_micros {
        if micros < 0 {
            // A negative age moves the cutoff into the future.
            return Err(PyValueError::new_err(format!(
                "before must be non-negative, got {micros} microseconds"
            )));
        }
        // A duration, not an absolute time, matching `cleanup_policy`: the caller says
        // "older than this" and the cutoff is computed here against one clock.
        builder = builder.before_timestamp(cutoff_before_now(micros, "before").infer_error()?);
    }
    if let Some(version) = before_version {
        builder = builder.before_version(version);
    }
    if let Some(micros) = keep_one_per_micros {
        builder = builder.keep_one_per(std::time::Duration::from_micros(micros));
    }
    if let Some(error) = error_if_tagged_old_versions {
        builder = builder.error_if_tagged_old_versions(error);
    }
    if let Some(rate) = delete_rate_limit {
        builder = builder.delete_rate_limit(rate);
    }
    Ok(builder.build())
}

fn expire_versions_stats(
    stats: lance::dataset::expire::ExpireVersionsStats,
) -> ExpireVersionsStats {
    ExpireVersionsStats {
        versions_removed: stats.versions_removed,
        versions_retained: stats.versions_retained,
        bytes_removed: stats.bytes_removed,
        failed_deletes: stats.failed_deletes,
    }
}

fn expire_versions_plan(plan: lance::dataset::expire::ExpireVersionsPlan) -> ExpireVersionsPlan {
    ExpireVersionsPlan {
        versions: plan.versions,
        stats: expire_versions_stats(plan.stats),
        tagged_but_kept: plan.tagged_but_kept,
    }
}

fn cleanup_file_kind(kind: CleanupFileKind) -> &'static str {
    match kind {
        CleanupFileKind::Manifest => "manifest",
        CleanupFileKind::GroupManifest => "column_manifest",
        CleanupFileKind::Data => "data",
        CleanupFileKind::Transaction => "transaction",
        CleanupFileKind::Index => "index",
        CleanupFileKind::Deletion => "deletion",
        CleanupFileKind::TemporaryManifest => "temporary_manifest",
    }
}

fn cleanup_explanation(
    explanation: lance::dataset::cleanup::CleanupExplanation,
) -> CleanupExplanation {
    CleanupExplanation {
        read_version: explanation.read_version,
        stats: cleanup_stats(explanation.stats),
        candidate_files: explanation
            .candidate_files
            .into_iter()
            .map(|file| CleanupCandidateFile {
                path: file.path,
                kind: cleanup_file_kind(file.kind).to_string(),
                unverified: file.unverified,
                size_bytes: file.size_bytes,
            })
            .collect(),
        candidate_files_truncated: explanation.candidate_files_truncated,
        candidate_file_limit: explanation.candidate_file_limit,
        referenced_branches: explanation
            .referenced_branches
            .into_iter()
            .map(|branch| CleanupReferencedBranch {
                name: branch.name,
                referenced_version: branch.referenced_version,
                cleanup_candidate: branch.cleanup_candidate,
            })
            .collect(),
        warnings: explanation.warnings,
    }
}

/// Whether `value` names a version number: a Python `int` or another integer
/// type, such as a NumPy integer, that converts through `__index__`.
fn is_version_number(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.cast::<PyInt>().is_ok() || value.hasattr(intern!(value.py(), "__index__"))?)
}

/// Extract a version number, raising `ValueError` instead of `OverflowError`
/// for negative (or too large) integers.
fn extract_version_number(value: &Bound<'_, PyAny>) -> PyResult<u64> {
    value.extract::<u64>().map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(value.py()) {
            PyValueError::new_err(format!(
                "version number must be a non-negative integer, got {value}"
            ))
        } else {
            err
        }
    })
}

fn version_to_py(py: Python<'_>, version: &Version) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("version", version.version)?;
    dict.set_item(
        "timestamp",
        version.timestamp.timestamp_nanos_opt().unwrap_or_default(),
    )?;
    let tup: Vec<(&String, &String)> = version.metadata.iter().collect();
    dict.set_item("metadata", tup.into_py_dict(py)?)?;
    dict.set_item("manifest_size", version.manifest_size)?;
    dict.into_py_any(py)
}

fn tag_to_py(py: Python<'_>, tag: TagContents) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("branch", tag.branch)?;
    dict.set_item("version", tag.version)?;
    dict.set_item("created_at", tag.created_at)?;
    dict.set_item("updated_at", tag.updated_at)?;
    dict.set_item("manifest_size", tag.manifest_size)?;
    dict.set_item("metadata", tag.metadata)?;
    dict.into_py_any(py)
}

fn branch_read_error(err: Error) -> PyErr {
    match err {
        Error::InvalidRef { .. } | Error::RefNotFound { .. } => {
            PyValueError::new_err(err.to_string())
        }
        _ => PyIOError::new_err(err.to_string()),
    }
}

fn blockers_to_py(py: Python<'_>, blockers: BranchDeletionBlockers) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("branches", blockers.branches)?;
    result.set_item("tags", blockers.tags)?;
    Ok(result)
}

fn branch_to_py(py: Python<'_>, branch: BranchContents) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("parent_branch", branch.parent_branch)?;
    dict.set_item("branch_identifier", branch.identifier.version_mapping)?;
    dict.set_item("parent_version", branch.parent_version)?;
    dict.set_item("create_at", branch.create_at)?;
    dict.set_item("manifest_size", branch.manifest_size)?;
    dict.set_item("metadata", branch.metadata)?;
    dict.into_py_any(py)
}

fn ref_page_to_py<T>(
    py: Python<'_>,
    (mut entries, next): (Vec<(String, T)>, Option<String>),
    convert: fn(Python<'_>, T) -> PyResult<Py<PyAny>>,
) -> PyResult<(Py<PyDict>, Option<String>)> {
    // The runtime selects keys in name order but reads their metadata concurrently.
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let page = PyDict::new(py);
    for (name, contents) in entries {
        page.set_item(name, convert(py, contents)?)?;
    }
    Ok((page.unbind(), next))
}

fn tag_update_result<T>(result: lance::Result<T>) -> PyResult<T> {
    match result {
        Err(err @ Error::RefConflict { .. }) => Err(PyValueError::new_err(err.to_string())),
        result => result.infer_error(),
    }
}

#[pyclass(name = "TagSnapshot", module = "lance.lance")]
pub struct PyTagSnapshot(Option<lance::dataset::refs::TagSnapshot>);

#[pymethods]
impl PyTagSnapshot {
    /// The tag record read when the observation was made.
    #[getter]
    fn contents(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let snapshot = self
            .0
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Tag observation is closed"))?;
        tag_to_py(py, snapshot.contents().clone())
    }

    /// Consume the observation and update its tag if the generation still matches.
    fn update(&mut self, reference: Bound<PyAny>) -> PyResult<()> {
        let target = parse_explicit_ref(reference)?;
        let snapshot = self
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("Tag observation is closed"))?;
        tag_update_result(rt().block_on(None, snapshot.update(target))?)
    }

    /// Publish a checked-out LanceDataset and replace all metadata in one
    /// conditional write. Keep the target unchanged after validation.
    /// For example, ``observed.publish(target, {"qa": "passed"})``.
    fn publish(
        &mut self,
        target: &Bound<'_, PyAny>,
        metadata: HashMap<String, String>,
    ) -> PyResult<()> {
        let dataset = target.getattr("_ds")?.cast_into::<Dataset>()?;
        let target = dataset.try_borrow()?.ds.clone();
        let snapshot = self
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("Tag observation is closed"))?;
        tag_update_result(rt().block_on(None, snapshot.publish(target.as_ref(), metadata))?)
    }

    /// Consume the observation and delete this generation on supported local filesystems.
    fn delete(&mut self) -> PyResult<()> {
        let snapshot = self
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("Tag observation is closed"))?;
        tag_update_result(rt().block_on(None, snapshot.delete())?)
    }

    /// Release the observation without updating the tag.
    fn close(&mut self) {
        self.0 = None;
    }
}

fn allow_external_blob_outside_bases_from_read_params(
    read_params: Option<&Bound<PyDict>>,
) -> PyResult<Option<bool>> {
    let Some(read_params_dict) = read_params else {
        return Ok(None);
    };
    let Some(value) = read_params_dict.get_item("allow_external_blob_outside_bases")? else {
        return Ok(None);
    };
    Ok(Some(value.extract::<bool>()?))
}

fn file_reader_options_from_read_params(
    read_params: Option<&Bound<PyDict>>,
) -> Option<FileReaderOptions> {
    let read_params_dict = read_params?;
    let mut decoder_config = DecoderConfig::default();

    if let Some(cache_repetition_index) = read_params_dict
        .get_item("cache_repetition_index")
        .unwrap_or(None)
        .and_then(|v| v.extract::<bool>().ok())
    {
        decoder_config.cache_repetition_index = cache_repetition_index;
    }

    if let Some(validate_on_decode) = read_params_dict
        .get_item("validate_on_decode")
        .unwrap_or(None)
        .and_then(|v| v.extract::<bool>().ok())
    {
        decoder_config.validate_on_decode = validate_on_decode;
    }

    Some(FileReaderOptions {
        decoder_config,
        ..Default::default()
    })
}

/// Convert a DataFusion scalar to a Python value.
///
/// Exact values become Python scalars. ``as_py()`` truncates ``time64[ns]`` to
/// microseconds, and a truncated maximum can sit below every live value. Keep
/// the PyArrow scalar when the conversion does not round-trip.
fn index_scan_options(
    include_segment_stats: bool,
    resolve_data_file_sizes: bool,
    include_scalar_stats: bool,
    include_fts_stats: bool,
    include_hnsw_stats: bool,
    include_partition_bytes: bool,
    include_coverage_gaps: bool,
) -> IndexScanStatisticsOptions {
    IndexScanStatisticsOptions::default()
        .with_segment_stats(include_segment_stats)
        .with_data_file_size_resolution(resolve_data_file_sizes)
        .with_scalar_stats(include_scalar_stats)
        .with_fts_stats(include_fts_stats)
        .with_hnsw_stats(include_hnsw_stats)
        .with_partition_bytes(include_partition_bytes)
        .with_coverage_gaps(include_coverage_gaps)
}

fn scan_statistics_error<T>(result: lance::Result<T>) -> PyResult<T> {
    match result {
        Err(lance::Error::IndexNotFound { identity, .. }) => {
            let name = identity.strip_prefix("name=").unwrap_or(&identity);
            Err(PyKeyError::new_err(format!("Index \"{name}\" not found")))
        }
        result => result.infer_error(),
    }
}

pub(crate) fn scalar_value_to_py(py: Python<'_>, value: ScalarValue) -> PyResult<Py<PyAny>> {
    if value.is_null() {
        return Ok(py.None());
    }
    let array = value
        .to_array()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let py_array = array.to_data().to_pyarrow(py)?;
    let scalar = py_array.get_item(0)?;
    let Ok(py_value) = scalar.call_method0("as_py") else {
        return Ok(scalar.unbind());
    };
    if python_value_round_trips(py, &py_array, &py_value)? {
        Ok(py_value.unbind())
    } else {
        Ok(scalar.unbind())
    }
}

fn python_value_round_trips(
    py: Python<'_>,
    original: &Bound<'_, PyAny>,
    py_value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let pyarrow = py.import("pyarrow")?;
    let dtype = original.getattr("type")?;
    let values = PyList::new(py, [py_value.clone()])?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("type", dtype)?;
    let Ok(roundtrip) = pyarrow.call_method("array", (values,), Some(&kwargs)) else {
        return Ok(false);
    };
    roundtrip.call_method1("equals", (original,))?.extract()
}

#[pymethods]
impl Dataset {
    #[allow(clippy::too_many_arguments)]
    #[allow(deprecated)]
    #[new]
    #[pyo3(signature=(uri, version=None, block_size=None, index_cache_size=None, metadata_cache_size=None, commit_handler=None, storage_options=None, manifest=None, metadata_cache_size_bytes=None, index_cache_size_bytes=None, read_params=None, session=None, namespace_client=None, table_id=None, namespace_client_managed_versioning=false, base_store_params=None, *, caller_option_keys=None))]
    fn new(
        py: Python,
        uri: String,
        version: Option<Bound<PyAny>>,
        block_size: Option<usize>,
        index_cache_size: Option<usize>,
        metadata_cache_size: Option<usize>,
        commit_handler: Option<Py<PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        manifest: Option<&[u8]>,
        metadata_cache_size_bytes: Option<usize>,
        index_cache_size_bytes: Option<usize>,
        read_params: Option<&Bound<PyDict>>,
        session: Option<Session>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        namespace_client_managed_versioning: bool,
        base_store_params: Option<HashMap<String, HashMap<String, String>>>,
        caller_option_keys: Option<HashSet<String>>,
    ) -> PyResult<Self> {
        let mut params = ReadParams::default();
        if let Some(metadata_cache_size_bytes) = metadata_cache_size_bytes {
            params.metadata_cache_size_bytes(metadata_cache_size_bytes);
        } else if let Some(metadata_cache_size) = metadata_cache_size {
            #[allow(deprecated)]
            params.metadata_cache_size(metadata_cache_size);
        }
        if let Some(index_cache_size_bytes) = index_cache_size_bytes {
            params.index_cache_size_bytes(index_cache_size_bytes);
        } else if let Some(index_cache_size) = index_cache_size {
            // Convert from number of entries to bytes (assuming 20 MiB per entry)
            // This matches the Rust deprecated method's behavior
            let index_cache_size_bytes = index_cache_size * 20 * 1024 * 1024;
            params.index_cache_size_bytes(index_cache_size_bytes);
        }
        // Set up store options (block size)
        if let Some(block_size) = block_size {
            let mut store_params = params.store_params.take().unwrap_or_default();
            store_params.block_size = Some(block_size);
            params.store_params = Some(store_params);
        }
        if let Some(commit_handler) = commit_handler {
            let py_commit_lock = PyCommitLock::new(commit_handler);
            params.set_commit_lock(Arc::new(py_commit_lock));
        }

        // Handle read_params dict
        params.file_reader_options = file_reader_options_from_read_params(read_params);
        if let Some(allow) = allow_external_blob_outside_bases_from_read_params(read_params)? {
            params.allow_external_blob_outside_bases(allow);
        }

        let mut builder = DatasetBuilder::from_uri(&uri).with_read_params(params);

        if let Some(ver) = version {
            if is_version_number(&ver)? {
                builder = builder.with_version(extract_version_number(&ver)?);
            } else if let Ok(v) = ver.cast::<PyString>() {
                let t: &str = &v.to_string_lossy();
                builder = builder.with_tag(t);
            } else {
                return Err(PyIOError::new_err(
                    "version must be an integer or a string.",
                ));
            };
        }
        // Save a copy of storage options for potential namespace-based credential refresh
        let initial_storage_options = storage_options.clone();

        if let Some(mut storage_options) = storage_options {
            if let Some(user_agent) = storage_options.get_mut("user_agent") {
                user_agent.push_str(&format!(" pylance/{}", env!("CARGO_PKG_VERSION")));
            } else {
                storage_options.insert(
                    "user_agent".to_string(),
                    format!("pylance/{}", env!("CARGO_PKG_VERSION")),
                );
            }

            builder = builder.with_storage_options(storage_options);
        }
        if let Some(manifest) = manifest {
            builder = builder.with_serialized_manifest(manifest).infer_error()?;
        }

        if let Some(session) = session {
            builder = builder.with_session(session.inner.clone());
        }

        // Set up namespace-based features if namespace_client and table_id are provided
        if let (Some(ns_client), Some(tid)) = (&namespace_client, &table_id) {
            let ns_client = extract_namespace_arc(py, ns_client)?;

            // Auto-create storage options provider from namespace client
            // when storage_options are present (meaning credentials came from namespace.describe_table)
            if initial_storage_options.is_some() {
                let provider: Arc<dyn lance_io::storage::StorageOptionsProvider> = Arc::new(
                    LanceNamespaceStorageOptionsProvider::new(ns_client.clone(), tid.clone()),
                );
                // Create accessor with initial options and provider for credential refresh
                let accessor = Arc::new(StorageOptionsAccessor::with_initial_and_provider(
                    initial_storage_options.clone().unwrap_or_default(),
                    provider,
                ));
                builder = builder.with_storage_options_accessor(accessor);
            }

            // Set up commit handler only if namespace manages versioning
            if namespace_client_managed_versioning {
                // The store derives the branch a request targets from the base
                // path it is handed, resolved against the table root.
                // A pickled branch dataset reopens at its branch uri; the store
                // must be rooted at the table root to target the right branch.
                let table_uri = table_root_uri(&uri, manifest)?;
                let external_store = LanceNamespaceExternalManifestStore::for_table_uri(
                    ns_client,
                    tid.clone(),
                    &table_uri,
                )
                .infer_error()?
                .with_caller_option_keys(caller_option_keys.unwrap_or_default());
                let commit_handler: Arc<dyn CommitHandler> =
                    Arc::new(ExternalManifestCommitHandler {
                        external_manifest_store: Arc::new(external_store),
                    });
                builder = builder.with_commit_handler(commit_handler);
            }
        }

        if let Some(base_store_params) = base_store_params {
            for (base_path, opts) in base_store_params {
                let accessor = Arc::new(StorageOptionsAccessor::with_static_options(opts));
                let store_params = StorageParams {
                    storage_options_accessor: Some(accessor),
                    ..Default::default()
                };
                builder = builder.with_base_store_params(base_path, store_params);
            }
        }

        let dataset = rt().block_on(Some(py), builder.load())?;

        match dataset {
            Ok(ds) => Ok(Self {
                uri: ds.uri().to_string(),
                ds: Arc::new(ds),
            }),
            Err(err) => Err(PyValueError::new_err(err.to_string())),
        }
    }

    pub fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Internal: apply dataset-level file reader defaults to this handle.
    ///
    /// Used by Python wrapper methods that derive a handle from an existing
    /// native dataset without reopening it.
    #[pyo3(signature = (read_params=None))]
    fn _with_read_params(&self, read_params: Option<&Bound<PyDict>>) -> PyResult<Self> {
        let mut ds = self
            .ds
            .with_file_reader_options(file_reader_options_from_read_params(read_params));
        if let Some(allow) = allow_external_blob_outside_bases_from_read_params(read_params)? {
            ds = ds
                .with_allow_external_blob_outside_bases(allow)
                .infer_error()?;
        }
        Ok(Self {
            ds: Arc::new(ds),
            uri: self.uri.clone(),
        })
    }

    /// Internal: apply constructor-only configuration to this native handle.
    ///
    /// The manifest, object stores, session, and inherited base bindings are kept
    /// unless the corresponding argument explicitly replaces them.
    #[allow(clippy::too_many_arguments)]
    #[allow(deprecated)]
    #[pyo3(signature = (block_size=None, index_cache_size_bytes=None, metadata_cache_size_bytes=None, commit_lock=None, session=None, namespace_client=None, table_id=None, namespace_client_managed_versioning=false, base_store_params=None, storage_options=None))]
    fn _reconfigure(
        &self,
        py: Python,
        block_size: Option<usize>,
        index_cache_size_bytes: Option<usize>,
        metadata_cache_size_bytes: Option<usize>,
        commit_lock: Option<Py<PyAny>>,
        session: Option<Session>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        namespace_client_managed_versioning: bool,
        base_store_params: Option<HashMap<String, HashMap<String, String>>>,
        storage_options: Option<HashMap<String, String>>,
    ) -> PyResult<Self> {
        let mut config = DatasetRuntimeConfig {
            block_size,
            index_cache_size_bytes,
            metadata_cache_size_bytes,
            session: session.map(|session| session.inner),
            ..Default::default()
        };

        if let Some(commit_handler) = commit_lock {
            config.commit_handler = Some(Arc::new(PyCommitLock::new(commit_handler)));
        }

        if let (Some(ns_client), Some(tid)) = (&namespace_client, &table_id) {
            let ns_client = extract_namespace_arc(py, ns_client)?;

            // Mirror the open path: create a refreshable accessor only when the
            // caller supplied initial storage options.
            if let Some(storage_options) = storage_options.as_ref() {
                let provider: Arc<dyn lance_io::storage::StorageOptionsProvider> = Arc::new(
                    LanceNamespaceStorageOptionsProvider::new(ns_client.clone(), tid.clone()),
                );
                config.storage_options_accessor =
                    Some(Arc::new(StorageOptionsAccessor::with_initial_and_provider(
                        storage_options.clone(),
                        provider,
                    )));
            }

            if namespace_client_managed_versioning {
                let external_store = LanceNamespaceExternalManifestStore::for_table_uri(
                    ns_client,
                    tid.clone(),
                    &self.uri,
                )
                .infer_error()?;
                config.commit_handler = Some(Arc::new(ExternalManifestCommitHandler {
                    external_manifest_store: Arc::new(external_store),
                }));
            }
        }

        if let Some(base_store_params) = base_store_params {
            for (base_path, opts) in base_store_params {
                config.base_store_params.insert(
                    base_path,
                    StorageParams {
                        storage_options_accessor: Some(Arc::new(
                            StorageOptionsAccessor::with_static_options(opts),
                        )),
                        ..Default::default()
                    },
                );
            }
        }

        let ds = rt()
            .block_on(Some(py), self.ds.reconfigure(config))?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        Ok(Self {
            uri: ds.uri().to_string(),
            ds: Arc::new(ds),
        })
    }

    #[getter(max_field_id)]
    fn max_field_id(self_: PyRef<'_, Self>) -> PyResult<i32> {
        Ok(self_.ds.manifest().max_field_id())
    }

    #[getter(schema)]
    fn schema<'py>(self_: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let logical_schema = logical_schema_from_lance(self_.ds.schema());
        logical_schema.to_pyarrow(self_.py())
    }

    #[getter(lance_schema)]
    fn lance_schema(self_: PyRef<'_, Self>) -> LanceSchema {
        LanceSchema(self_.ds.schema().clone())
    }

    fn replace_schema_metadata(&mut self, metadata: HashMap<String, String>) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let metadata_options: HashMap<String, Option<String>> =
            metadata.into_iter().map(|(k, v)| (k, Some(v))).collect();
        rt().block_on(None, async {
            new_self
                .update_schema_metadata(metadata_options)
                .replace()
                .await
        })?
        .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    fn replace_field_metadata(
        &mut self,
        field_name: &str,
        metadata: HashMap<String, String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let future = async move {
            new_self
                .update_field_metadata()
                .replace(field_name, metadata)?
                .await?;
            Ok(new_self)
        };

        let new_self = rt()
            .block_on(None, future)?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[getter(data_storage_version)]
    fn data_storage_version(&self) -> PyResult<String> {
        Ok(self
            .ds
            .manifest()
            .data_storage_format
            .version
            .to_manifest_string()
            .to_string())
    }

    #[getter(has_stable_row_ids)]
    fn has_stable_row_ids(&self) -> bool {
        self.ds.manifest().uses_stable_row_ids()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (index_name, *, include_segment_stats = false, resolve_data_file_sizes = false, include_scalar_stats = false, include_fts_stats = false, include_hnsw_stats = false, include_partition_bytes = false, include_coverage_gaps = false))]
    fn index_scan_statistics(
        &self,
        index_name: &str,
        include_segment_stats: bool,
        resolve_data_file_sizes: bool,
        include_scalar_stats: bool,
        include_fts_stats: bool,
        include_hnsw_stats: bool,
        include_partition_bytes: bool,
        include_coverage_gaps: bool,
    ) -> PyResult<PyIndexScanStatistics> {
        let options = index_scan_options(
            include_segment_stats,
            resolve_data_file_sizes,
            include_scalar_stats,
            include_fts_stats,
            include_hnsw_stats,
            include_partition_bytes,
            include_coverage_gaps,
        );
        scan_statistics_error(
            rt().block_on(None, self.ds.index_scan_statistics(index_name, options))?,
        )
        .map(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (index_names, *, include_segment_stats = false, resolve_data_file_sizes = false, include_scalar_stats = false, include_fts_stats = false, include_hnsw_stats = false, include_partition_bytes = false, include_coverage_gaps = false))]
    fn index_scan_statistics_many(
        &self,
        index_names: Vec<String>,
        include_segment_stats: bool,
        resolve_data_file_sizes: bool,
        include_scalar_stats: bool,
        include_fts_stats: bool,
        include_hnsw_stats: bool,
        include_partition_bytes: bool,
        include_coverage_gaps: bool,
    ) -> PyResult<Vec<PyIndexScanStatistics>> {
        let options = index_scan_options(
            include_segment_stats,
            resolve_data_file_sizes,
            include_scalar_stats,
            include_fts_stats,
            include_hnsw_stats,
            include_partition_bytes,
            include_coverage_gaps,
        );
        scan_statistics_error(rt().block_on(
            None,
            self.ds.index_scan_statistics_many(&index_names, options),
        )?)
        .map(|results| results.into_iter().map(Into::into).collect())
    }

    fn index_term_statistics(
        &self,
        index_name: &str,
        terms: Vec<String>,
    ) -> PyResult<Vec<PyIndexTermStatistics>> {
        scan_statistics_error(
            rt().block_on(None, self.ds.index_term_statistics(index_name, &terms))?,
        )
        .map(|results| results.into_iter().map(Into::into).collect())
    }

    fn index_top_terms(
        &self,
        index_name: &str,
        limit: usize,
    ) -> PyResult<Vec<PyIndexTermStatistics>> {
        scan_statistics_error(rt().block_on(None, self.ds.index_top_terms(index_name, limit))?)
            .map(|results| results.into_iter().map(Into::into).collect())
    }

    fn index_label_statistics(
        &self,
        py: Python<'_>,
        index_name: &str,
        labels: Vec<Py<PyAny>>,
    ) -> PyResult<Vec<PyIndexLabelStatistics>> {
        let label_type = scan_statistics_error(
            rt().block_on(None, self.ds.index_label_statistics_key_type(index_name))?,
        )?;
        let arrow = py.import("pyarrow")?;
        let target = label_type.to_pyarrow(py)?;
        let scalar_type = arrow.getattr("Scalar")?;
        let to_scalar_value = |scalar, dtype: &Bound<'_, PyAny>| {
            let single = PyList::new(py, [scalar])?;
            let array = arrow.call_method1("array", (single, dtype))?;
            let data = make_array(ArrayData::from_pyarrow_bound(&array)?);
            ScalarValue::try_from_array(&data, 0)
                .map_err(|error| PyValueError::new_err(error.to_string()))
        };
        let labels = labels
            .into_iter()
            .map(|label| -> PyResult<ScalarValue> {
                let label = label.into_bound(py);
                let convert = || -> PyResult<ScalarValue> {
                    let scalar = if label.is_instance(&scalar_type)? {
                        label.clone()
                    } else if label_type.is_integer()
                        && label.is_instance_of::<PyInt>()
                        && !label.is_instance_of::<PyBool>()
                    {
                        arrow.call_method1("scalar", (&label, &target))?
                    } else {
                        arrow.call_method1("scalar", (&label,))?
                    };
                    let source = DataType::from_pyarrow_bound(&scalar.getattr("type")?)?;
                    let [source_value_type, target_value_type] =
                        [&source, &label_type].map(|mut data_type| {
                            while let DataType::Dictionary(_, value_type) = data_type {
                                data_type = value_type.as_ref();
                            }
                            data_type
                        });
                    if target_value_type.is_integer() && !source_value_type.is_integer() {
                        return Err(PyValueError::new_err("expected an integer label"));
                    }
                    if matches!(
                        target_value_type,
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    ) && !matches!(
                        source_value_type,
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    ) {
                        return Err(PyValueError::new_err("expected a string label"));
                    }
                    let converted = if source == label_type {
                        scalar
                    } else if (*source_value_type == DataType::Boolean)
                        != (*target_value_type == DataType::Boolean)
                    {
                        return Err(PyValueError::new_err(format!(
                            "cannot use a {source} key for {label_type} labels"
                        )));
                    } else {
                        let converted = scalar.call_method1("cast", (&target,))?;
                        let is_exact = match (
                            source_value_type.is_floating(),
                            target_value_type.is_floating(),
                        ) {
                            (true, true) => {
                                let mut original = scalar;
                                let mut data_type = &source;
                                while let DataType::Dictionary(_, value_type) = data_type {
                                    original = original.getattr("value")?;
                                    data_type = value_type.as_ref();
                                }
                                // ScalarValue equality checks float bits. as_py() can quiet a NaN.
                                let original_type = source_value_type.to_pyarrow(py)?;
                                let roundtrip =
                                    converted.call_method1("cast", (&original_type,))?;
                                to_scalar_value(original, &original_type)?
                                    == to_scalar_value(roundtrip, &original_type)?
                            }
                            (true, false) | (false, true) => {
                                let original = scalar.call_method0("as_py")?;
                                let result = converted.call_method0("as_py")?;
                                // Python compares integers and floats without rounding the integer.
                                original.eq(&result)?
                            }
                            (false, false) => true,
                        };
                        if !is_exact {
                            return Err(PyValueError::new_err(format!(
                                "key cannot be represented exactly as {label_type}"
                            )));
                        }
                        converted
                    };
                    to_scalar_value(converted, &target)
                };
                convert().map_err(|error| PyValueError::new_err(format!(
                "LabelList index '{index_name}' expects labels of type {label_type}: {error}"
            )))
            })
            .collect::<PyResult<Vec<_>>>()?;
        scan_statistics_error(
            rt().block_on(None, self.ds.index_label_statistics(index_name, &labels))?,
        )
        .map(|results| results.into_iter().map(PyIndexLabelStatistics).collect())
    }

    fn index_ngram_statistics(
        &self,
        index_name: &str,
        ngrams: Vec<String>,
    ) -> PyResult<Vec<PyIndexNGramStatistics>> {
        scan_statistics_error(
            rt().block_on(None, self.ds.index_ngram_statistics(index_name, &ngrams))?,
        )
        .map(|results| results.into_iter().map(Into::into).collect())
    }

    /// Get index statistics
    fn index_statistics(&self, index_name: String) -> PyResult<String> {
        rt().block_on(None, self.ds.index_statistics(&index_name))?
            .map_err(|err| match err {
                lance::Error::IndexNotFound { .. } => {
                    PyKeyError::new_err(format!("Index \"{}\" not found", index_name))
                }
                _ => PyIOError::new_err(format!(
                    "Failed to get index statistics for index {}: {}",
                    index_name, err
                )),
            })
    }

    #[getter]
    fn snapshot_identity(&self) -> Option<String> {
        self.ds
            .snapshot_identity()
            .map(|identity| identity.to_string())
    }

    #[pyo3(signature = (query, *, index_name = None))]
    fn fts_global_statistics<'py>(
        &self,
        py: Python<'py>,
        query: PyFullTextQuery,
        index_name: Option<String>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let dataset = self.ds.clone();
        let query = FullTextSearchQuery::new_query(query.inner);
        let statistics = rt()
            .block_on(Some(py), async move {
                let mut scanner = dataset.scan();
                scanner.full_text_search(query)?;
                if let Some(index_name) = index_name {
                    scanner.with_fts_index_name(index_name)?;
                }
                scanner.fts_global_statistics().await
            })?
            .infer_error()?;
        Ok(PyBytes::new(py, &statistics))
    }

    #[pyo3(signature = (query, *, index_name, statistics, expected_snapshot_identity, max_import_bytes))]
    #[allow(clippy::too_many_arguments)]
    fn checked_indexed_bm25(
        &self,
        py: Python<'_>,
        query: PyFullTextQuery,
        index_name: String,
        statistics: &Bound<'_, PyBytes>,
        expected_snapshot_identity: &str,
        max_import_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<crate::fts::PyCheckedIndexedBm25> {
        crate::fts::PyCheckedIndexedBm25::import(
            py,
            self.ds.clone(),
            query,
            index_name,
            statistics,
            expected_snapshot_identity,
            max_import_bytes,
        )
    }

    #[pyo3(signature = (filter, *, index_name, expected_snapshot_identity, scope_fragments, assigned_segments))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate_assigned_scalar_filter(
        &self,
        py: Python<'_>,
        filter: String,
        index_name: String,
        expected_snapshot_identity: &str,
        scope_fragments: &Bound<'_, PyAny>,
        assigned_segments: &Bound<'_, PyAny>,
    ) -> PyResult<crate::indices::scalar::PyScalarIndexEvaluation> {
        crate::indices::scalar::PyScalarIndexEvaluation::evaluate(
            py,
            self.ds.clone(),
            filter,
            index_name,
            expected_snapshot_identity,
            scope_fragments,
            assigned_segments,
        )
    }

    /// Remap row addresses across compactions still recorded in the
    /// fragment-reuse index. Rows a compaction dropped become null. The index
    /// retains only recent rounds (older ones are pruned as index remap catches
    /// up), so remap promptly: an address whose round was pruned is returned
    /// unchanged, not remapped. Returns None when there is no fragment-reuse
    /// index.
    fn remap_row_addrs(
        &self,
        py: Python,
        addrs: PyArrowType<ArrayData>,
    ) -> PyResult<Option<PyArrowType<ArrayData>>> {
        use lance_index::metrics::NoOpMetricsCollector;

        let array = make_array(addrs.0);
        if array.as_any().downcast_ref::<UInt64Array>().is_none() {
            return Err(PyValueError::new_err(format!(
                "row addresses must be uint64, got {}",
                array.data_type()
            )));
        }
        let frag_reuse_index = rt()
            .block_on(
                Some(py),
                self.ds.open_frag_reuse_index(&NoOpMetricsCollector),
            )?
            .map_err(|err| {
                PyIOError::new_err(format!("failed to open fragment reuse index: {err}"))
            })?;

        frag_reuse_index
            .map(|fri| {
                fri.try_remap_row_ids_array(array)
                    .infer_error()
                    .map(|remapped| PyArrowType(remapped.to_data()))
            })
            .transpose()
    }

    /// Look up the current row address of each row id. Null ids and ids that
    /// aren't live in this version come back as null. Without stable row ids,
    /// row ids are row addresses, so non-null ids are returned unchanged.
    fn row_ids_to_row_addrs(
        &self,
        py: Python,
        row_ids: PyArrowType<ArrayData>,
    ) -> PyResult<PyArrowType<ArrayData>> {
        let array = make_array(row_ids.0);
        let row_ids = array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                PyValueError::new_err(format!("row ids must be uint64, got {}", array.data_type()))
            })?;
        let valid: Vec<u64> = row_ids.iter().flatten().collect();
        let mut addrs = rt()
            .block_on(Some(py), row_ids_to_row_addrs(self.ds.as_ref(), &valid))?
            .infer_error()?
            .into_iter();
        let result: UInt64Array = row_ids
            .iter()
            .map(|id| id.and_then(|_| addrs.next().flatten()))
            .collect();
        Ok(PyArrowType(result.to_data()))
    }

    /// Translate the identifiers a vector index stores into live row ids,
    /// exactly as a search's hits are translated. An identifier whose row has
    /// been deleted, or whose fragment is gone, comes back as null, since no
    /// search reports such a row either. For an index that stores row ids the
    /// input is returned unchanged.
    fn vector_index_row_addrs_to_row_ids(
        &self,
        py: Python,
        index_name: String,
        row_addrs: PyArrowType<ArrayData>,
    ) -> PyResult<PyArrowType<ArrayData>> {
        let array = make_array(row_addrs.0);
        let row_addrs = array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "row addresses must be uint64, got {}",
                    array.data_type()
                ))
            })?;
        let ids = rt()
            .block_on(
                Some(py),
                vector_index_row_addrs_to_row_ids(self.ds.as_ref(), &index_name, row_addrs.iter()),
            )?
            .infer_error()?;
        Ok(PyArrowType(UInt64Array::from_iter(ids).to_data()))
    }

    fn serialized_manifest(&self, py: Python) -> PyResult<Py<PyAny>> {
        // This is the in-memory, fully reassembled manifest, used by pickle and
        // byte-oriented transports. For ungrouped tables the files are all
        // present in `fragments`, so the bytes round-trip without touching
        // storage. `without_column_groups` refuses grouped tables: stripping
        // refs, schema sharding and group-owned indices would lose group state.
        let manifest = self.ds.manifest().without_column_groups().infer_error()?;
        let manifest_bytes = manifest.serialized();
        Ok(PyBytes::new(py, &manifest_bytes).into())
    }

    /// Get base paths from the manifest.
    ///
    /// Returns a dictionary mapping base_id to DatasetBasePath objects.
    fn base_paths(&self, py: Python) -> PyResult<Py<PyAny>> {
        let manifest = self.ds.manifest();
        let dict = pyo3::types::PyDict::new(py);

        for (base_id, base_path) in manifest.base_paths.iter() {
            let py_base_path = DatasetBasePath::from(base_path.clone());
            dict.set_item(base_id, py_base_path.into_py_any(py)?)?;
        }

        Ok(dict.into())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(columns=None, columns_with_transform=None, filter=None, search_filter=None, prefilter=None, limit=None, offset=None, nearest=None, batch_size=None, batch_size_bytes=None, io_buffer_size=None, batch_readahead=None, fragment_readahead=None, scan_in_order=None, fragments=None, index_segments=None, with_row_id=None, with_row_address=None, use_stats=None, substrait_filter=None, fast_search=None, full_text_query=None, late_materialization=None, blob_handling=None, use_scalar_index=None, ignored_scalar_indices=None, include_deleted_rows=None, scan_stats_callback=None, strict_batch_size=None, order_by=None, disable_scoring_autoprojection=None, substrait_aggregate=None, row_addr_allowlist=None, row_addr_blocklist=None, minhash_query=None, ordered_results=None, ordered_index=None, fragment_slices=None, scalar_index_policy=None))]
    fn scanner(
        self_: PyRef<'_, Self>,
        columns: Option<Vec<String>>,
        columns_with_transform: Option<Vec<(String, String)>>,
        filter: Option<String>,
        search_filter: Option<PySearchFilter>,
        prefilter: Option<bool>,
        limit: Option<i64>,
        offset: Option<i64>,
        nearest: Option<&Bound<PyDict>>,
        batch_size: Option<usize>,
        batch_size_bytes: Option<u64>,
        io_buffer_size: Option<u64>,
        batch_readahead: Option<usize>,
        fragment_readahead: Option<usize>,
        scan_in_order: Option<bool>,
        fragments: Option<Vec<FileFragment>>,
        index_segments: Option<Vec<String>>,
        with_row_id: Option<bool>,
        with_row_address: Option<bool>,
        use_stats: Option<bool>,
        substrait_filter: Option<Vec<u8>>,
        fast_search: Option<bool>,
        full_text_query: Option<&Bound<'_, PyAny>>,
        late_materialization: Option<Bound<PyAny>>,
        blob_handling: Option<Bound<PyAny>>,
        use_scalar_index: Option<bool>,
        ignored_scalar_indices: Option<Vec<String>>,
        include_deleted_rows: Option<bool>,
        scan_stats_callback: Option<&Bound<'_, PyAny>>,
        strict_batch_size: Option<bool>,
        order_by: Option<Vec<PyLance<ColumnOrdering>>>,
        disable_scoring_autoprojection: Option<bool>,
        substrait_aggregate: Option<Vec<u8>>,
        row_addr_allowlist: Option<Vec<u8>>,
        row_addr_blocklist: Option<Vec<u8>>,
        minhash_query: Option<&Bound<PyDict>>,
        ordered_results: Option<bool>,
        ordered_index: Option<String>,
        fragment_slices: Option<Vec<(u32, u64, u64)>>,
        scalar_index_policy: Option<String>,
    ) -> PyResult<Scanner> {
        let mut scanner: LanceScanner = self_.ds.scan();
        if let Some(ordered) = ordered_results {
            scanner.ordered_results(ordered);
        }

        if with_row_id.unwrap_or(false) {
            scanner.with_row_id();
        }

        if with_row_address.unwrap_or(false) {
            scanner.with_row_address();
        }

        if let Some(true) = disable_scoring_autoprojection {
            scanner.disable_scoring_autoprojection();
        }

        match (columns, columns_with_transform) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "Cannot specify both columns and columns_with_transform",
                ));
            }
            (Some(c), None) => {
                scanner
                    .project(&c)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            (None, Some(ct)) => {
                scanner
                    .project_with_transform(&ct)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            (None, None) => {}
        }
        if let Some(f) = filter {
            if substrait_filter.is_some() {
                return Err(PyValueError::new_err(
                    "cannot specify both a string filter and a substrait filter",
                ));
            }
            scanner
                .filter(f.as_str())
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(qf) = search_filter {
            if let Some(index_name) = qf.index_name {
                scanner
                    .with_fts_index_name(index_name)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            scanner
                .filter_query(qf.inner)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(full_text_query) = full_text_query {
            let fts_query = if let Ok(full_text_query) = full_text_query.cast::<PyDict>() {
                if let Some(index_name) = full_text_query.get_item("index_name")?
                    && !index_name.is_none()
                {
                    scanner
                        .with_fts_index_name(index_name.extract::<String>()?)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?;
                }
                if let Some(minimum) = full_text_query.get_item("minimum_should_match")?
                    && !minimum.is_none()
                {
                    scanner.with_minimum_should_match(Some(minimum.extract::<usize>()?));
                }
                let query_value = full_text_query
                    .get_item("query")?
                    .ok_or_else(|| PyKeyError::new_err("query must be specified"))?;
                if let Ok(query) = query_value.cast::<PyFullTextQuery>() {
                    let query = query.borrow();
                    FullTextSearchQuery::new_query(query.inner.clone())
                } else {
                    let mut query = query_value.extract::<String>()?;
                    let columns = if let Some(columns) = full_text_query.get_item("columns")? {
                        if columns.is_none() {
                            None
                        } else {
                            Some(
                                columns
                                    .cast::<PyList>()?
                                    .iter()
                                    .map(|c| c.extract::<String>())
                                    .collect::<PyResult<Vec<String>>>()?,
                            )
                        }
                    } else {
                        None
                    };

                    let is_phrase =
                        query.len() >= 2 && query.starts_with('"') && query.ends_with('"');
                    let is_multi_match =
                        columns.as_ref().map(|cols| cols.len() > 1).unwrap_or(false);
                    let document_granularity =
                        match full_text_query.get_item("document_granularity")? {
                            Some(value) if !value.is_none() => Some(
                                DocumentGranularity::try_from(value.extract::<String>()?.as_str())
                                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
                            ),
                            _ => None,
                        };

                    if is_phrase {
                        // Remove the surrounding quotes for phrase queries
                        query = query[1..query.len() - 1].to_string();
                    }

                    let query: FtsQuery = match (is_phrase, is_multi_match) {
                        (false, _) => {
                            let mut query = MatchQuery::new(query);
                            if let Some(document_granularity) = document_granularity {
                                query = query.with_document_granularity(document_granularity);
                            }
                            query.into()
                        }
                        (true, false) => {
                            let mut query = PhraseQuery::new(query);
                            if let Some(document_granularity) = document_granularity {
                                query = query.with_document_granularity(document_granularity);
                            }
                            query.into()
                        }
                        (true, true) => {
                            return Err(PyValueError::new_err(
                                "Phrase queries cannot be used with multiple columns.",
                            ));
                        }
                    };
                    let mut query = FullTextSearchQuery::new_query(query);
                    if let Some(cols) = columns {
                        query = query.with_columns(&cols).map_err(|e| {
                            PyValueError::new_err(format!(
                                "Failed to set full text search columns: {}",
                                e
                            ))
                        })?;
                    }
                    query
                }
            } else if let Ok(query) = full_text_query.cast::<PyFullTextQuery>() {
                let query = query.borrow();
                FullTextSearchQuery::new_query(query.inner.clone())
            } else {
                return Err(PyValueError::new_err(
                    "query must be a string or a Query object",
                ));
            };

            scanner
                .full_text_search(fts_query)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(f) = substrait_filter {
            scanner.filter_substrait(f.as_slice()).infer_error()?;
        }
        if let Some(prefilter) = prefilter {
            scanner.prefilter(prefilter);
        }
        // Serialized RowAddrTreeMap payloads rather than an object: a mask built by
        // another extension module cannot hand over a Rust value, but both sides
        // agree on this encoding. RowAddrMask::from_serialized_parts is the shared
        // entry point, so no binding has to reimplement the allow/block combination.
        if let Some(mask) = RowAddrMask::from_serialized_parts(
            row_addr_allowlist.as_deref(),
            row_addr_blocklist.as_deref(),
        )
        .infer_error()?
        {
            scanner.with_row_id_prefilter(mask);
        }

        scanner
            .limit(limit, offset)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        if let Some(batch_size) = batch_size {
            scanner.batch_size(batch_size);
        }
        if let Some(batch_size_bytes) = batch_size_bytes {
            scanner.batch_size_bytes(batch_size_bytes);
        }
        if let Some(io_buffer_size) = io_buffer_size {
            scanner.io_buffer_size(io_buffer_size);
        }
        if let Some(batch_readahead) = batch_readahead {
            scanner.batch_readahead(batch_readahead);
        }

        if let Some(fragment_readahead) = fragment_readahead {
            scanner.fragment_readahead(fragment_readahead);
        }

        scanner.scan_in_order(scan_in_order.unwrap_or(true));

        if let Some(use_stats) = use_stats {
            scanner.use_stats(use_stats);
        }

        if let Some(true) = fast_search {
            scanner.fast_search();
        }

        if let Some(true) = include_deleted_rows {
            scanner.include_deleted_rows();
        }

        if let Some(fragments) = fragments {
            let fragments = fragments
                .into_iter()
                .map(|f| {
                    let file_fragment = LanceFileFragment::from(f);
                    file_fragment.into()
                })
                .collect();
            scanner.with_fragments(fragments);
        }

        if let Some(fragment_slices) = fragment_slices {
            let fragment_slices = crate::scanner::fragment_slices(fragment_slices);
            rt().block_on(
                Some(self_.py()),
                scanner.with_fragment_slices(&fragment_slices),
            )?
            .infer_error()?;
        }

        if let Some(index_segments) = index_segments {
            let index_segments = index_segments
                .into_iter()
                .map(|segment| {
                    Uuid::parse_str(&segment).map_err(|err| {
                        PyValueError::new_err(format!(
                            "invalid index segment uuid '{segment}': {err}"
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            scanner
                .with_index_segments(index_segments)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }

        if let Some(scan_stats_callback) = scan_stats_callback {
            let callback = Self::make_scan_stats_callback(scan_stats_callback.clone())?;
            scanner.scan_stats_callback(callback);
        }

        if let Some(late_materialization) = late_materialization {
            if let Ok(style_as_bool) = late_materialization.extract::<bool>() {
                if style_as_bool {
                    scanner.materialization_style(MaterializationStyle::AllLate);
                } else {
                    scanner.materialization_style(MaterializationStyle::AllEarly);
                }
            } else if let Ok(columns) = late_materialization.extract::<Vec<String>>() {
                scanner.materialization_style(
                    MaterializationStyle::all_early_except(&columns, self_.ds.schema())
                        .infer_error()?,
                );
            } else {
                return Err(PyValueError::new_err(
                    "late_materialization must be a bool or a list of strings",
                ));
            }
        }

        if let Some(blob_handling) = blob_handling {
            let handling = if let Ok(handling) = blob_handling.extract::<String>() {
                match handling.as_str() {
                    "all_binary" => BlobHandling::AllBinary,
                    "blobs_descriptions" => BlobHandling::BlobsDescriptions,
                    "all_descriptions" => BlobHandling::AllDescriptions,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "Invalid blob_handling: {other}. Expected one of: all_binary, blobs_descriptions, all_descriptions"
                        )));
                    }
                }
            } else {
                return Err(PyTypeError::new_err("blob_handling must be a str"));
            };

            scanner.blob_handling(handling);
        }

        if let Some(use_scalar_index) = use_scalar_index {
            scanner.use_scalar_index(use_scalar_index);
        }

        if let Some(ignored_scalar_indices) = ignored_scalar_indices {
            scanner.with_ignored_scalar_indices(ignored_scalar_indices);
        }

        if let Some(policy) = scalar_index_policy {
            scanner.scalar_index_policy(policy.parse::<ScalarIndexPolicy>().infer_error()?);
        }
        if let Some(ordered_index) = ordered_index {
            scanner.ordered_index(ordered_index.parse::<OrderedIndexMode>().infer_error()?);
        }

        if let Some(strict_batch_size) = strict_batch_size {
            scanner.strict_batch_size(strict_batch_size);
        }

        if let Some(nearest) = nearest {
            let default_k: usize = limit.unwrap_or(10) as usize;
            let (
                column,
                q,
                k,
                minimum_nprobes,
                maximum_nprobes,
                metric_type,
                refine_factor,
                quantized_refine_factor,
                use_index,
                ef,
                query_parallelism,
                approx_mode,
                search_effort,
                rq_graph_scoring,
            ) = vector_query_params_from_dict(nearest, default_k)?;

            let (_, element_type) = get_vector_type(self_.ds.schema(), &column)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let scanner = match element_type {
                DataType::UInt8 => {
                    let query_type = match q.data_type() {
                        DataType::List(field) => DataType::List(Arc::new(
                            field.as_ref().clone().with_data_type(DataType::UInt8),
                        )),
                        DataType::LargeList(field) => DataType::LargeList(Arc::new(
                            field.as_ref().clone().with_data_type(DataType::UInt8),
                        )),
                        DataType::FixedSizeList(field, dimension) => DataType::FixedSizeList(
                            Arc::new(field.as_ref().clone().with_data_type(DataType::UInt8)),
                            *dimension,
                        ),
                        _ => DataType::UInt8,
                    };
                    let q = arrow::compute::cast(&q, &query_type).map_err(|e| {
                        PyValueError::new_err(format!("Failed to cast q to binary vector: {}", e))
                    })?;
                    scanner.nearest(&column, q.as_ref(), k)
                }
                _ => scanner.nearest(&column, &q, k),
            };
            let distance_range: Option<(Option<f32>, Option<f32>)> =
                if let Some(dr) = nearest.get_item("distance_range")? {
                    if dr.is_none() {
                        None
                    } else {
                        let tuple = dr
                            .cast::<PyTuple>()
                            .map_err(|err| PyValueError::new_err(err.to_string()))?;
                        if tuple.len() != 2 {
                            return Err(PyValueError::new_err(
                                "distance_range must be a tuple of (lower_bound, upper_bound)",
                            ));
                        }
                        let lower_any = tuple.get_item(0)?;
                        let lower = if lower_any.is_none() {
                            None
                        } else {
                            Some(lower_any.extract()?)
                        };
                        let upper_any = tuple.get_item(1)?;
                        let upper = if upper_any.is_none() {
                            None
                        } else {
                            Some(upper_any.extract()?)
                        };
                        Some((lower, upper))
                    }
                } else {
                    None
                };

            let warp_imputation_rank: Option<usize> =
                match nearest.get_item("warp_imputation_rank")? {
                    Some(rank) if !rank.is_none() => Some(rank.extract()?),
                    _ => None,
                };

            let scanner = scanner
                .and_then(|s| {
                    let mut s = s.minimum_nprobes(minimum_nprobes);
                    if let Some(maximum_nprobes) = maximum_nprobes {
                        s = s.maximum_nprobes(maximum_nprobes);
                    }
                    if let Some(factor) = refine_factor {
                        s = s.refine(factor);
                    }
                    if let Some(factor) = quantized_refine_factor {
                        s = s.quantized_refine(factor);
                    }
                    if let Some(m) = metric_type {
                        s = s.distance_metric(m);
                    }
                    if let Some(ef) = ef {
                        s = s.ef(ef);
                    }
                    s = s.query_parallelism(query_parallelism);
                    s = s.approx_mode(approx_mode);
                    s = s.rq_graph_scoring(rq_graph_scoring);
                    s = s.search_effort(search_effort)?;
                    if let Some(rank) = warp_imputation_rank {
                        s = s.warp_imputation_rank(rank);
                    }
                    s.use_index(use_index);
                    if let Some((lower, upper)) = distance_range {
                        s.distance_range(lower, upper);
                    }
                    Ok(s)
                })
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            let refine_column = nearest.get_item("refine_column")?.filter(|v| !v.is_none());
            let refine_q = nearest.get_item("refine_q")?.filter(|v| !v.is_none());
            let refine_metric = nearest.get_item("refine_metric")?.filter(|v| !v.is_none());
            match (refine_column, refine_q, refine_metric) {
                (None, None, None) => {}
                (Some(column), Some(query), Some(metric)) => {
                    let column: String = column.extract()?;
                    let key = make_array(ArrayData::from_pyarrow_bound(&query)?);
                    let metric: String = metric.extract()?;
                    let metric = MetricType::try_from(metric.to_lowercase().as_str())
                        .map_err(|err| PyValueError::new_err(err.to_string()))?;
                    scanner
                        .with_refine_column(&column, key.as_ref(), metric)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?;
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "refine_column, refine_q, and refine_metric must be provided together",
                    ));
                }
            }
        }
        if let Some(orderings) = order_by {
            scanner
                .order_by(Some(orderings.into_iter().map(|o| o.0).collect()))
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(aggregate_bytes) = substrait_aggregate {
            scanner
                .aggregate(AggregateExpr::substrait(aggregate_bytes))
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(minhash_query) = minhash_query {
            let column: String = minhash_query
                .get_item("column")?
                .ok_or_else(|| PyKeyError::new_err("MinHash query must specify a column"))?
                .extract()?;
            let text: String = minhash_query
                .get_item("text")?
                .ok_or_else(|| PyKeyError::new_err("MinHash query must specify text"))?
                .extract()?;
            if limit.is_none() {
                // Same default as the vector `nearest` path when no limit is given
                scanner
                    .limit(Some(10), offset)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            scanner
                .minhash_search(MinHashQuery::new(text, column))
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        let scan = Arc::new(scanner);
        Ok(Scanner::new(scan))
    }

    #[pyo3(signature=(filter=None))]
    fn count_rows(&self, filter: Option<String>) -> PyResult<usize> {
        rt().block_on(None, self.ds.count_rows(filter))?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    #[pyo3(signature=(row_indices, columns = None, columns_with_transform = None, io_parallelism = None))]
    fn take<'py>(
        self_: PyRef<'py, Self>,
        #[pyo3(from_py_with = extract_take_positions)] row_indices: Vec<u64>,
        columns: Option<Vec<String>>,
        columns_with_transform: Option<Vec<(String, String)>>,
        io_parallelism: Option<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let projection = match (columns, columns_with_transform) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "Cannot specify both columns and columns_with_transform",
                ));
            }
            (Some(columns), None) => {
                ProjectionRequest::try_from_columns(columns, self_.ds.schema())
                    .map_err(|err| PyValueError::new_err(err.to_string()))
            }
            (None, Some(sql_exprs)) => Ok(ProjectionRequest::from_sql(sql_exprs)),
            (None, None) => Ok(ProjectionRequest::from_schema(self_.ds.schema().clone())),
        }?;
        let ds = self_.ds.clone();
        let read = async move {
            match io_parallelism {
                Some(io_parallelism) => {
                    ds.take_with_io_parallelism(&row_indices, projection, io_parallelism)
                        .await
                }
                None => ds.take(&row_indices, projection).await,
            }
        };
        let batch = rt()
            .block_on(Some(self_.py()), read)?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;

        batch.to_pyarrow(self_.py())
    }

    #[pyo3(signature=(row_indices, columns = None, columns_with_transform = None, ignore_deletions = false, missing_row_policy = "ignore"))]
    fn take_rows<'py>(
        self_: PyRef<'py, Self>,
        row_indices: &Bound<'py, PyAny>,
        columns: Option<Vec<String>>,
        columns_with_transform: Option<Vec<(String, String)>>,
        ignore_deletions: bool,
        missing_row_policy: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let missing_row_policy = parse_missing_row_policy(missing_row_policy)?;
        let row_ids = extract_take_row_ids(row_indices)?;
        let projection = build_take_projection(self_.ds.schema(), columns, columns_with_transform)?;
        let builder = self_
            .ds
            .take_builder(&row_ids, projection)
            .infer_error()?
            .with_ignore_deletions(ignore_deletions)
            .with_missing_row_policy(missing_row_policy);
        execute_take_builder(self_.py(), builder, missing_row_policy)
    }

    #[pyo3(signature=(row_addrs, columns = None, columns_with_transform = None, ignore_deletions = false, missing_row_policy = "ignore"))]
    fn take_row_addrs<'py>(
        self_: PyRef<'py, Self>,
        row_addrs: &Bound<'py, PyAny>,
        columns: Option<Vec<String>>,
        columns_with_transform: Option<Vec<(String, String)>>,
        ignore_deletions: bool,
        missing_row_policy: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let missing_row_policy = parse_missing_row_policy(missing_row_policy)?;
        let addrs = extract_take_row_ids(row_addrs)?;
        let projection = build_take_projection(self_.ds.schema(), columns, columns_with_transform)?;
        let builder = self_
            .ds
            .take_by_addresses_builder(&addrs, projection)
            .infer_error()?
            .with_ignore_deletions(ignore_deletions)
            .with_missing_row_policy(missing_row_policy);
        execute_take_builder(self_.py(), builder, missing_row_policy)
    }

    fn take_blobs(
        self_: PyRef<'_, Self>,
        row_ids: Vec<u64>,
        blob_column: &str,
    ) -> PyResult<Vec<Option<LanceBlobFile>>> {
        let blobs = rt()
            .block_on(Some(self_.py()), self_.ds.take_blobs(&row_ids, blob_column))?
            .infer_error()?;
        Ok(blobs
            .into_iter()
            .map(|blob| blob.map(LanceBlobFile::from))
            .collect())
    }

    fn take_blobs_by_addresses(
        self_: PyRef<'_, Self>,
        row_addresses: Vec<u64>,
        blob_column: &str,
    ) -> PyResult<Vec<Option<LanceBlobFile>>> {
        let blobs = rt()
            .block_on(
                Some(self_.py()),
                self_
                    .ds
                    .take_blobs_by_addresses(&row_addresses, blob_column),
            )?
            .infer_error()?;
        Ok(blobs
            .into_iter()
            .map(|blob| blob.map(LanceBlobFile::from))
            .collect())
    }

    fn take_blobs_by_indices(
        self_: PyRef<'_, Self>,
        row_indices: Vec<u64>,
        blob_column: &str,
    ) -> PyResult<Vec<Option<LanceBlobFile>>> {
        let blobs = rt()
            .block_on(
                Some(self_.py()),
                self_.ds.take_blobs_by_indices(&row_indices, blob_column),
            )?
            .infer_error()?;
        Ok(blobs
            .into_iter()
            .map(|blob| blob.map(LanceBlobFile::from))
            .collect())
    }

    #[pyo3(signature=(
        row_ids,
        blob_column,
        io_buffer_size=None,
        preserve_order=None
    ))]
    fn read_blobs(
        self_: PyRef<'_, Self>,
        row_ids: Vec<u64>,
        blob_column: &str,
        io_buffer_size: Option<u64>,
        preserve_order: Option<bool>,
    ) -> PyResult<Vec<PyReadBlob>> {
        let builder = configure_read_blobs_builder(
            self_
                .ds
                .read_blobs(blob_column)
                .infer_error()?
                .with_row_ids(row_ids),
            io_buffer_size,
            preserve_order,
        );
        let blobs = rt()
            .block_on(Some(self_.py()), builder.execute())?
            .infer_error()?;
        Ok(read_blobs_to_python(self_.py(), blobs))
    }

    #[pyo3(signature=(
        row_addresses,
        blob_column,
        io_buffer_size=None,
        preserve_order=None
    ))]
    fn read_blobs_by_addresses(
        self_: PyRef<'_, Self>,
        row_addresses: Vec<u64>,
        blob_column: &str,
        io_buffer_size: Option<u64>,
        preserve_order: Option<bool>,
    ) -> PyResult<Vec<PyReadBlob>> {
        let builder = configure_read_blobs_builder(
            self_
                .ds
                .read_blobs(blob_column)
                .infer_error()?
                .with_row_addresses(row_addresses),
            io_buffer_size,
            preserve_order,
        );
        let blobs = rt()
            .block_on(Some(self_.py()), builder.execute())?
            .infer_error()?;
        Ok(read_blobs_to_python(self_.py(), blobs))
    }

    #[pyo3(signature=(
        row_indices,
        blob_column,
        io_buffer_size=None,
        preserve_order=None
    ))]
    fn read_blobs_by_indices(
        self_: PyRef<'_, Self>,
        row_indices: Vec<u64>,
        blob_column: &str,
        io_buffer_size: Option<u64>,
        preserve_order: Option<bool>,
    ) -> PyResult<Vec<PyReadBlob>> {
        let builder = configure_read_blobs_builder(
            self_
                .ds
                .read_blobs(blob_column)
                .infer_error()?
                .with_row_indices(row_indices),
            io_buffer_size,
            preserve_order,
        );
        let blobs = rt()
            .block_on(Some(self_.py()), builder.execute())?
            .infer_error()?;
        Ok(read_blobs_to_python(self_.py(), blobs))
    }

    #[pyo3(signature=(
        requests,
        blob_column,
        selector,
        io_buffer_size=None,
        preserve_order=None
    ))]
    fn read_blob_ranges(
        self_: PyRef<'_, Self>,
        requests: Vec<(u64, u64, u64)>,
        blob_column: &str,
        selector: &str,
        io_buffer_size: Option<u64>,
        preserve_order: Option<bool>,
    ) -> PyResult<Vec<PyReadBlobRange>> {
        let requests = blob_range_requests_from_tuples(requests);
        let builder = self_.ds.read_blob_ranges(blob_column).infer_error()?;
        let builder = match selector {
            "ids" => builder.with_row_ids(requests),
            "addresses" => builder.with_row_addresses(requests),
            "indices" => builder.with_row_indices(requests),
            selector => {
                return Err(PyValueError::new_err(format!(
                    "selector must be one of 'ids', 'addresses', or 'indices', got {selector:?}"
                )));
            }
        };
        let builder = configure_read_blob_ranges_builder(builder, io_buffer_size, preserve_order);
        let ranges = rt()
            .block_on(Some(self_.py()), builder.execute())?
            .infer_error()?;
        Ok(read_blob_ranges_to_python(self_.py(), ranges))
    }

    #[pyo3(signature = (row_slices, columns = None, batch_readahead = 10))]
    fn take_scan(
        &self,
        py: Python<'_>,
        row_slices: Py<PyAny>,
        columns: Option<Vec<String>>,
        batch_readahead: usize,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let projection = if let Some(columns) = columns {
            Arc::new(
                self.ds
                    .schema()
                    .project_preserve_system_columns(&columns)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )
        } else {
            Arc::new(self.ds.schema().clone())
        };

        // Call into the Python iterable, only holding the GIL as necessary.
        let py_iter = row_slices.call_method0(py, "__iter__")?;
        let slice_iter = std::iter::from_fn(move || {
            attach_callback(|py| {
                match py_iter
                    .call_method0(py, "__next__")
                    .and_then(|range| range.extract::<(u64, u64)>(py))
                {
                    Ok((start, end)) => Some(Ok(start..end)),
                    Err(err) if err.is_instance_of::<PyStopIteration>(py) => None,
                    // Text only: the stream's consumer may drop the error without the GIL.
                    Err(err) => Some(Err(lance::Error::invalid_input(err.to_string()))),
                }
            })
        });

        let slice_stream = futures::stream::iter(slice_iter).boxed();

        let stream = self.ds.take_scan(slice_stream, projection, batch_readahead);

        Ok(PyArrowType(Box::new(LanceReader::from_stream(stream))))
    }

    #[pyo3(signature = (alterations, *, commit_message = None))]
    fn alter_columns(
        &mut self,
        alterations: &Bound<'_, PyList>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let alterations = alterations
            .iter()
            .map(|obj| {
                let obj = obj.cast::<PyDict>()?;
                let path: String = obj
                    .get_item("path")?
                    .ok_or_else(|| PyValueError::new_err("path is required"))?
                    .extract()?;
                let name: Option<String> =
                    obj.get_item("name")?.map(|n| n.extract()).transpose()?;
                let nullable: Option<bool> =
                    obj.get_item("nullable")?.map(|n| n.extract()).transpose()?;
                let data_type: Option<PyArrowType<DataType>> = obj
                    .get_item("data_type")?
                    .map(|n| n.extract())
                    .transpose()?;

                for key in obj.keys().iter().map(|k| k.extract::<String>()) {
                    let k = key?;
                    if k != "path" && k != "name" && k != "nullable" && k != "data_type" {
                        return Err(PyValueError::new_err(format!(
                            "Unknown key: {}. Valid keys are name, nullable, and data_type.",
                            k
                        )));
                    }
                }

                if name.is_none() && nullable.is_none() && data_type.is_none() {
                    return Err(PyValueError::new_err(
                        "At least one of name, nullable, or data_type must be specified",
                    ));
                }

                let mut alteration = ColumnAlteration::new(path);
                if let Some(name) = name {
                    alteration = alteration.rename(name);
                }
                if let Some(nullable) = nullable {
                    alteration = alteration.set_nullable(nullable);
                }
                if let Some(data_type) = data_type {
                    alteration = alteration.cast_to(data_type.0);
                }
                Ok(alteration)
            })
            .collect::<PyResult<Vec<_>>>()?;

        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        new_self = rt()
            .spawn(None, async move {
                new_self
                    .alter_columns_with_transaction_properties(&alterations, props)
                    .await
                    .map(|_| new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (reader, left_on, right_on, *, commit_message = None))]
    fn merge(
        &mut self,
        reader: PyArrowType<ArrowArrayStreamReader>,
        left_on: String,
        right_on: String,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .merge_with_transaction_properties(reader.0, &left_on, &right_on, props)
                    .await
                    .map(|_| new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature=(predicate, conflict_retries=None, retry_timeout=None, commit_message=None))]
    fn delete(
        &mut self,
        py: Python<'_>,
        predicate: &Bound<'_, PyAny>,
        conflict_retries: Option<u32>,
        retry_timeout: Option<std::time::Duration>,
        commit_message: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let mut builder = if let Ok(sql) = predicate.cast::<PyString>() {
            DeleteBuilder::new(self.ds.clone(), sql.to_str()?)
        } else if let Ok(bytes) = predicate.cast::<PyBytes>() {
            let expr = ExprFilter::Substrait(bytes.as_bytes().to_vec())
                .to_datafusion(self.ds.schema(), self.ds.schema())
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            DeleteBuilder::from_expr(self.ds.clone(), expr)
        } else {
            return Err(PyTypeError::new_err("predicate must be a string or bytes"));
        };

        if let Some(retries) = conflict_retries {
            builder = builder.conflict_retries(retries);
        }

        if let Some(timeout) = retry_timeout {
            builder = builder.retry_timeout(timeout);
        }

        if let Some(message) = commit_message {
            builder = builder.with_transaction_properties(HashMap::from([(
                LANCE_COMMIT_MESSAGE_KEY.to_string(),
                message,
            )]));
        }

        let result = rt()
            .block_on(None, builder.execute())?
            .io_or_commit_conflict_error()?;
        self.ds = result.new_dataset;
        let dict = PyDict::new(py);
        dict.set_item("num_deleted_rows", result.num_deleted_rows)?;
        Ok(dict.into())
    }

    #[pyo3(signature=(updates, predicate=None, conflict_retries=None, retry_timeout=None, data_storage_version=None, commit_message=None))]
    fn update(
        &mut self,
        updates: &Bound<'_, PyDict>,
        predicate: Option<&Bound<'_, PyAny>>,
        conflict_retries: Option<u32>,
        retry_timeout: Option<std::time::Duration>,
        data_storage_version: Option<&str>,
        commit_message: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let mut builder = UpdateBuilder::new(self.ds.clone());
        if let Some(predicate) = predicate {
            builder = if let Ok(sql) = predicate.cast::<PyString>() {
                builder.update_where(sql.to_str()?)
            } else if let Ok(bytes) = predicate.cast::<PyBytes>() {
                let expr = ExprFilter::Substrait(bytes.as_bytes().to_vec())
                    .to_datafusion(self.ds.schema(), self.ds.schema())
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                builder.update_where_expr(expr)
            } else {
                return Err(PyTypeError::new_err("predicate must be a string or bytes"));
            }
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }

        if let Some(retries) = conflict_retries {
            builder = builder.conflict_retries(retries);
        }

        if let Some(timeout) = retry_timeout {
            builder = builder.retry_timeout(timeout);
        }

        if let Some(version) = data_storage_version {
            builder = builder.data_storage_version(version.parse().infer_error()?);
        }

        if let Some(message) = commit_message {
            builder = builder.with_transaction_properties(HashMap::from([(
                LANCE_COMMIT_MESSAGE_KEY.to_string(),
                message,
            )]));
        }

        for (key, value) in updates {
            let column: PyBackedStr = key.cast::<PyString>()?.clone().try_into()?;
            let expr: PyBackedStr = value.cast::<PyString>()?.clone().try_into()?;

            builder = builder
                .set(column, &expr)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }

        let operation = builder
            .build()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        let new_self = rt()
            .block_on(None, operation.execute())?
            .io_or_commit_conflict_error()?;

        self.ds = new_self.new_dataset;
        let update_dict = PyDict::new(updates.py());
        let num_rows_updated = new_self.rows_updated;
        update_dict.set_item("num_rows_updated", num_rows_updated)?;
        Ok(update_dict.into())
    }

    fn count_deleted_rows(&self) -> PyResult<usize> {
        rt().block_on(None, self.ds.count_deleted_rows())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    /// Per-fragment column-layout stats, in manifest fragment order.
    fn column_layout_stats(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.ds
            .column_layout_stats()
            .into_iter()
            .map(|stats| {
                let dict = PyDict::new(py);
                dict.set_item("fragment_id", stats.fragment_id)?;
                dict.set_item("live_file_count", stats.live_file_count)?;
                dict.set_item("file_sizes", stats.file_sizes)?;
                dict.set_item("fields_per_file", stats.fields_per_file)?;
                dict.set_item("dead_slot_ratio", stats.dead_slot_ratio)?;
                dict.set_item("overlay_count", stats.overlay_count)?;
                Ok(dict.unbind())
            })
            .collect()
    }

    #[pyo3(signature=(new_bases, transaction_properties=None))]
    fn add_bases(
        &mut self,
        new_bases: Vec<DatasetBasePath>,
        transaction_properties: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        use lance_table::format::BasePath;
        let rust_bases: Vec<BasePath> = new_bases.into_iter().map(BasePath::from).collect();
        let new_dataset = rt()
            .block_on(None, self.ds.add_bases(rust_bases, transaction_properties))?
            .map_err(|err| match err {
                lance::Error::InvalidInput { .. } => PyValueError::new_err(err.to_string()),
                _ => io_or_commit_conflict(err),
            })?;

        self.ds = Arc::new(new_dataset);
        Ok(())
    }

    #[pyo3(signature = (offset = 0, limit = None, descending = false))]
    fn versions(
        self_: PyRef<'_, Self>,
        offset: usize,
        limit: Option<usize>,
        descending: bool,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let py = self_.py();
        let versions = rt()
            .block_on(
                Some(py),
                self_.ds.versions_with_options(offset, limit, descending),
            )?
            .infer_error()?;
        let pyvers: Vec<Py<PyAny>> = versions
            .iter()
            .map(|v| version_to_py(py, v))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(pyvers)
    }

    #[pyo3(signature = (before_version, limit = None))]
    fn versions_before(
        &self,
        py: Python<'_>,
        before_version: u64,
        limit: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let versions = rt()
            .block_on(Some(py), self.ds.versions_before(before_version, limit))?
            .infer_error()?;
        versions.iter().map(|v| version_to_py(py, v)).collect()
    }

    fn _checkout_as_of(
        &self,
        py: Python<'_>,
        matches_timestamp: Py<PyAny>,
    ) -> PyResult<Option<Self>> {
        let lookup = self.ds.checkout_as_of_matching(move |timestamp| {
            // A comparison can run Python code, including calls back into Lance.
            attach_callback(|py| {
                matches_timestamp
                    .bind(py)
                    .call1((timestamp.timestamp_nanos_opt().unwrap_or_default(),))?
                    .is_truthy()
            })
        });
        let snapshot = rt().block_on(Some(py), lookup)?.infer_error()??;
        Ok(snapshot.map(|ds| Self {
            uri: ds.uri().to_string(),
            ds: Arc::new(ds),
        }))
    }

    fn count_versions(self_: PyRef<'_, Self>) -> PyResult<u64> {
        rt().block_on(Some(self_.py()), self_.ds.count_versions())?
            .infer_error()
    }

    #[pyo3(signature = (limit, before_version = None, property_keys = None))]
    fn transaction_history(
        &self,
        py: Python<'_>,
        limit: usize,
        before_version: Option<u64>,
        property_keys: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let page = rt()
            .block_on(
                Some(py),
                self.ds.transaction_history(
                    limit,
                    before_version,
                    property_keys.as_deref().unwrap_or_default(),
                ),
            )?
            .infer_error()?;
        let entries = PyList::empty(py);
        for row in page.entries {
            let entry = PyDict::new(py);
            entry.set_item("version", row.version)?;
            entry.set_item(
                "timestamp",
                row.timestamp.timestamp_nanos_opt().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "Timestamp out of range for version {}",
                        row.version
                    ))
                })?,
            )?;
            entry.set_item("operation", row.operation)?;
            entry.set_item("transaction_properties", row.transaction_properties)?;
            entries.append(entry)?;
        }
        let result = PyDict::new(py);
        result.set_item("entries", entries)?;
        result.set_item(
            "gaps",
            page.gaps
                .into_iter()
                .map(|gap| gap.into_inner())
                .collect::<Vec<_>>(),
        )?;
        result.into_py_any(py)
    }

    /// Fetches the currently checked out version of the dataset, with its
    /// timestamp and the summary of its manifest.
    fn current_version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        version_to_py(py, &self.ds.version())
    }

    fn version_refs(self_: PyRef<'_, Self>) -> PyResult<Vec<Py<PyAny>>> {
        let py = self_.py();
        self_
            .list_version_refs()?
            .iter()
            .map(|version| {
                let dict = PyDict::new(py);
                dict.set_item("version", version.version)?;
                dict.into_py_any(py)
            })
            .collect()
    }

    fn uuid(&self) -> Option<String> {
        self.ds.uuid().map(|id| id.to_string())
    }

    /// Structured fields from the opened manifest.
    ///
    /// Reads the snapshot already in memory. Does not parse
    /// [`Self::serialized_manifest`].
    fn manifest_info(&self) -> ManifestInfo {
        ManifestInfo::from(self.ds.manifest())
    }

    /// Fetches the currently checked out version of the dataset.
    fn version(&self) -> PyResult<u64> {
        Ok(self.ds.version_id())
    }

    /// Identify the opened version, so that a later commit can check that it
    /// lands on the same table and branch.
    fn read_snapshot(self_: PyRef<'_, Self>) -> PyResult<PyReadSnapshot> {
        rt().block_on(Some(self_.py()), self_.ds.read_snapshot())?
            .infer_error()
            .map(PyReadSnapshot)
    }

    fn latest_version(self_: PyRef<'_, Self>) -> PyResult<u64> {
        rt().block_on(Some(self_.py()), self_.ds.latest_version_id())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    /// Get the initial storage options used to open this dataset.
    ///
    /// This returns the options that were provided when the dataset was opened,
    /// without any refresh from the provider. Returns None if no storage options
    /// were provided.
    fn initial_storage_options(&self) -> Option<HashMap<String, String>> {
        self.ds.initial_storage_options().cloned()
    }

    /// Get the latest storage options, potentially refreshed from the provider.
    ///
    /// If a storage options provider was configured and credentials are expiring,
    /// this will refresh them. Returns the current valid storage options, or None
    /// if no storage options accessor is configured.
    fn latest_storage_options(self_: PyRef<'_, Self>) -> PyResult<Option<HashMap<String, String>>> {
        let result = rt()
            .block_on(Some(self_.py()), self_.ds.latest_storage_options())?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        Ok(result.map(|opts| opts.0))
    }

    /// Get the storage options accessor for this dataset.
    ///
    /// The accessor bundles static storage options and optional dynamic provider,
    /// handling caching and refresh logic internally.
    fn storage_options_accessor(&self) -> Option<PyStorageOptionsAccessor> {
        self.ds
            .storage_options_accessor()
            .map(PyStorageOptionsAccessor::new)
    }

    fn checkout_version(&self, version: Bound<PyAny>) -> PyResult<Self> {
        let reference = self.transform_ref(Some(version))?;
        self._checkout_version(reference)
    }

    /// Restore the current version
    #[pyo3(signature = (target_path, reference, storage_options=None))]
    fn shallow_clone(
        &mut self,
        py: Python,
        target_path: String,
        reference: Option<Bound<PyAny>>,
        storage_options: Option<HashMap<String, String>>,
    ) -> PyResult<Self> {
        // Perform a shallow clone of the dataset into the target path.
        // `version` can be a version number or a tag name.
        // `storage_options` will be forwarded to the object store params for the new dataset.
        let store_params = storage_options.as_ref().map(|opts| StorageParams {
            storage_options_accessor: Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_static_options(opts.clone()),
            )),
            ..Default::default()
        });

        // Use a mutable clone of the inner dataset for operations that require &mut self
        let mut new_self = self.ds.as_ref().clone();
        let reference = self.transform_ref(reference)?;

        let ds = rt()
            .block_on(
                Some(py),
                new_self.shallow_clone(&target_path, reference, store_params),
            )?
            .map_err(|err: Error| PyIOError::new_err(err.to_string()))?;

        let uri = ds.uri().to_string();
        Ok(Self {
            ds: Arc::new(ds),
            uri,
        })
    }

    /// Deep clone the selected version into a new dataset.
    #[pyo3(signature = (target_path, reference, storage_options=None, *, resume=false))]
    fn deep_clone(
        &mut self,
        py: Python,
        target_path: String,
        reference: Option<Bound<PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        resume: bool,
    ) -> PyResult<Self> {
        let store_params = storage_options.as_ref().map(|opts| StorageParams {
            storage_options_accessor: Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_static_options(opts.clone()),
            )),
            ..Default::default()
        });

        let mut new_self = self.ds.as_ref().clone();
        let reference = self.transform_ref(reference)?;
        let ds = rt()
            .block_on(
                Some(py),
                new_self.deep_clone_with_resume(&target_path, reference, store_params, resume),
            )?
            .map_err(|err: Error| PyIOError::new_err(err.to_string()))?;

        let uri = ds.uri().to_string();
        Ok(Self {
            ds: Arc::new(ds),
            uri,
        })
    }

    #[pyo3(signature = (*, commit_message = None))]
    fn restore(&mut self, commit_message: Option<String>) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(None, new_self.restore_with_transaction_properties(props))?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (expected_latest_version, *, commit_message = None))]
    fn restore_from(
        &mut self,
        expected_latest_version: u64,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(
            None,
            new_self.restore_from_with_transaction_properties(expected_latest_version, props),
        )?
        .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Truncate the dataset by deleting all rows. The schema is preserved and a new version is created.
    fn truncate_table(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.truncate_table())?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Cleanup old versions from the dataset
    #[pyo3(signature = (older_than_micros = None, retain_versions = None, delete_unverified = None, error_if_tagged_old_versions = None, delete_rate_limit = None, versions = None, delete_concurrency = None, keep_one_micros = None, policy_json = None, unverified_min_age = None))]
    #[allow(clippy::too_many_arguments)]
    fn cleanup_old_versions(
        &self,
        older_than_micros: Option<i64>,
        retain_versions: Option<usize>,
        delete_unverified: Option<bool>,
        error_if_tagged_old_versions: Option<bool>,
        delete_rate_limit: Option<u64>,
        versions: Option<Vec<u64>>,
        delete_concurrency: Option<usize>,
        keep_one_micros: Option<(i64, i64)>,
        policy_json: Option<String>,
        unverified_min_age: Option<std::time::Duration>,
    ) -> PyResult<CleanupStats> {
        // A negative age is rejected inside the cleanup operation.
        let before_timestamp = older_than_micros
            .filter(|micros| *micros >= 0)
            .map(|micros| cutoff_before_now(micros, "older_than"))
            .transpose()
            .infer_error()?;
        let stats = rt()
            .block_on(None, async {
                let mut operation = self
                    .cleanup_operation(
                        older_than_micros,
                        before_timestamp,
                        retain_versions,
                        delete_unverified,
                        error_if_tagged_old_versions,
                        versions,
                        keep_one_micros,
                        policy_json,
                        unverified_min_age,
                    )
                    .await?;
                if let Some(value) = delete_concurrency {
                    operation = operation.with_delete_concurrency(value)?;
                }
                if let Some(value) = delete_rate_limit {
                    operation = operation.with_delete_rate_limit(value)?;
                }
                operation.execute().await
            })?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        Ok(cleanup_stats(stats))
    }

    /// Remove version history without deleting any data files.
    ///
    /// Data files that only an expired version referenced are left behind for
    /// `cleanup_old_versions` to reclaim.
    #[pyo3(signature = (before_micros = None, before_version = None, keep_one_per_micros = None, error_if_tagged_old_versions = None, delete_rate_limit = None))]
    fn expire_versions(
        &self,
        before_micros: Option<i64>,
        before_version: Option<u64>,
        keep_one_per_micros: Option<u64>,
        error_if_tagged_old_versions: Option<bool>,
        delete_rate_limit: Option<u64>,
    ) -> PyResult<ExpireVersionsStats> {
        let policy = expire_versions_policy(
            before_micros,
            before_version,
            keep_one_per_micros,
            error_if_tagged_old_versions,
            delete_rate_limit,
        )?;
        let stats = rt()
            .block_on(None, async {
                lance::dataset::expire::expire_versions(self.ds.as_ref(), policy).await
            })?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        Ok(expire_versions_stats(stats))
    }

    /// Report what `expire_versions` would remove, without removing it.
    #[pyo3(signature = (before_micros = None, before_version = None, keep_one_per_micros = None, error_if_tagged_old_versions = None, delete_rate_limit = None))]
    fn explain_expire_versions(
        &self,
        before_micros: Option<i64>,
        before_version: Option<u64>,
        keep_one_per_micros: Option<u64>,
        error_if_tagged_old_versions: Option<bool>,
        delete_rate_limit: Option<u64>,
    ) -> PyResult<ExpireVersionsPlan> {
        let policy = expire_versions_policy(
            before_micros,
            before_version,
            keep_one_per_micros,
            error_if_tagged_old_versions,
            delete_rate_limit,
        )?;
        let plan = rt()
            .block_on(None, async {
                lance::dataset::expire::explain_expire_versions(self.ds.as_ref(), &policy).await
            })?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        Ok(expire_versions_plan(plan))
    }

    /// Explain cleanup old versions from the dataset without deleting files
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (older_than_micros = None, retain_versions = None, delete_unverified = None, error_if_tagged_old_versions = None, delete_rate_limit = None, versions = None, include_files = false, max_files = 1000, keep_one_micros = None, policy_json = None, unverified_min_age = None))]
    fn explain_cleanup_old_versions(
        &self,
        older_than_micros: Option<i64>,
        retain_versions: Option<usize>,
        delete_unverified: Option<bool>,
        error_if_tagged_old_versions: Option<bool>,
        delete_rate_limit: Option<u64>,
        versions: Option<Vec<u64>>,
        include_files: bool,
        max_files: usize,
        keep_one_micros: Option<(i64, i64)>,
        policy_json: Option<String>,
        unverified_min_age: Option<std::time::Duration>,
    ) -> PyResult<CleanupExplanation> {
        let _ = delete_rate_limit; // Retained in the signature for existing callers.
        // A negative age is rejected inside the cleanup operation.
        let before_timestamp = older_than_micros
            .filter(|micros| *micros >= 0)
            .map(|micros| cutoff_before_now(micros, "older_than"))
            .transpose()
            .infer_error()?;
        let explanation = rt()
            .block_on(None, async {
                let operation = self
                    .cleanup_operation(
                        older_than_micros,
                        before_timestamp,
                        retain_versions,
                        delete_unverified,
                        error_if_tagged_old_versions,
                        versions,
                        keep_one_micros,
                        policy_json,
                        unverified_min_age,
                    )
                    .await?;
                operation
                    .with_max_candidate_files(max_files)
                    .explain()
                    .await
            })?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        let mut explanation = cleanup_explanation(explanation);
        if !include_files {
            explanation.candidate_files.clear();
            explanation.candidate_files_truncated = false;
            explanation.warnings.clear();
        }
        Ok(explanation)
    }

    fn tags_ordered(self_: PyRef<'_, Self>, order: Option<String>) -> PyResult<Py<PyAny>> {
        let py = self_.py();
        let tags = self_.list_tags_ordered(order.as_deref())?;

        let pylist = PyList::empty(py);

        for (tag_name, tag_content) in tags {
            pylist.append((tag_name, tag_to_py(py, tag_content)?))?;
        }

        Ok(pylist.unbind().as_any().clone())
    }

    fn tags(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = self_.py();
        let tags = self_.list_tags()?;

        let pytags = PyDict::new(py);
        for (tag_name, tag_content) in tags {
            pytags.set_item(tag_name, tag_to_py(py, tag_content)?)?;
        }
        pytags.into_py_any(py)
    }

    fn tags_page(
        &self,
        py: Python<'_>,
        limit: usize,
        start_after: Option<&str>,
    ) -> PyResult<(Py<PyDict>, Option<String>)> {
        let page = rt()
            .block_on(
                Some(py),
                self.ds.tags().fetch_page(start_after, Some(limit)),
            )?
            .infer_error()?;
        ref_page_to_py(py, page, tag_to_py)
    }

    fn get_tag(self_: PyRef<'_, Self>, tag: String) -> PyResult<Py<PyAny>> {
        let tag_content =
            rt().block_on(None, self_.ds.tags().get(&tag))?
                .map_err(|err| match err {
                    Error::InvalidRef { .. }
                    | Error::NotFound { .. }
                    | Error::RefNotFound { .. } => PyValueError::new_err(err.to_string()),
                    _ => PyIOError::new_err(err.to_string()),
                })?;
        tag_to_py(self_.py(), tag_content)
    }

    fn get_version(self_: PyRef<'_, Self>, tag: String) -> PyResult<u64> {
        let inner_result = rt().block_on(None, self_.ds.tags().get_version(&tag))?;

        inner_result.map_err(|err: lance::Error| match err {
            lance::Error::NotFound { .. } => {
                PyValueError::new_err(format!("Tag not found: {}", err))
            }
            lance::Error::RefNotFound { .. } => {
                PyValueError::new_err(format!("Ref not found: {}", err))
            }
            _ => PyIOError::new_err(format!("Storage error: {}", err)),
        })
    }

    #[pyo3(signature = (tag, reference=None, *, metadata=None))]
    fn create_tag(
        &mut self,
        tag: String,
        reference: Option<Bound<PyAny>>,
        metadata: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        let reference = reference.map(parse_explicit_ref).transpose()?;
        rt().block_on(
            None,
            self.ds
                .table_view()
                .create_tag(tag.as_str(), reference, metadata.unwrap_or_default()),
        )?
        .map_err(|err| match err {
            Error::NotFound { .. } => PyValueError::new_err(err.to_string()),
            Error::RefConflict { .. } => PyValueError::new_err(err.to_string()),
            Error::VersionNotFound { .. } => PyValueError::new_err(err.to_string()),
            _ => PyIOError::new_err(err.to_string()),
        })?;
        Ok(())
    }

    fn delete_tag(&mut self, tag: String) -> PyResult<()> {
        let new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.tags().delete(tag.as_str()))?
            .map_err(|err| match err {
                Error::NotFound { .. } | Error::RefNotFound { .. } | Error::RefConflict { .. } => {
                    PyValueError::new_err(err.to_string())
                }
                _ => PyIOError::new_err(err.to_string()),
            })?;
        Ok(())
    }

    fn update_tag(&self, tag: String, reference: Option<Bound<PyAny>>) -> PyResult<()> {
        let reference = reference.map(parse_explicit_ref).transpose()?;
        tag_update_result(rt().block_on(
            None,
            self.ds.table_view().update_tag(tag.as_str(), reference),
        )?)
    }

    fn observe_tag(&self, tag: &str) -> PyResult<PyTagSnapshot> {
        let result = rt().block_on(None, self.ds.tags().observe(tag))?;
        match result {
            Err(e @ Error::InvalidRef { .. }) => Err(PyValueError::new_err(e.to_string())),
            result => tag_update_result(result).map(|snapshot| PyTagSnapshot(Some(snapshot))),
        }
    }

    fn replace_tag_metadata(&self, tag: String, metadata: HashMap<String, String>) -> PyResult<()> {
        tag_update_result(rt().block_on(
            None,
            self.ds.as_ref().tags().replace_metadata(&tag, metadata),
        )?)
    }

    /// Check out the latest version of the current branch
    fn checkout_latest(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.checkout_latest())?
            .map_err(|err| match err {
                Error::NotFound { .. } => PyValueError::new_err(err.to_string()),
                _ => PyIOError::new_err(err.to_string()),
            })?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Create a branch from a specific version reference (version number or tag)
    #[pyo3(signature = (branch, reference=None, storage_options=None, *, metadata=None))]
    fn create_branch(
        &mut self,
        branch: String,
        reference: Option<Bound<PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        metadata: Option<HashMap<String, String>>,
    ) -> PyResult<Self> {
        let mut new_self = self.ds.as_ref().clone();
        let reference = reference.map(parse_explicit_ref).transpose()?;
        let store_params = storage_options.map(|opts| StorageParams {
            storage_options_accessor: Some(Arc::new(
                lance::io::StorageOptionsAccessor::with_static_options(opts),
            )),
            ..Default::default()
        });
        let created = rt()
            .block_on(
                None,
                new_self.create_branch_from_ref(
                    branch.as_str(),
                    reference,
                    store_params,
                    metadata.unwrap_or_default(),
                ),
            )?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        // Update self to reflect any metadata changes; return the new branch dataset
        self.ds = Arc::new(new_self);
        Ok(Self {
            uri: created.uri().to_string(),
            ds: Arc::new(created),
        })
    }

    /// Delete a branch
    fn delete_branch(&mut self, branch: String) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.delete_branch(branch.as_str()))?
            .map_err(|err| match err {
                Error::RefNotFound { .. } => PyValueError::new_err(err.to_string()),
                _ => PyIOError::new_err(err.to_string()),
            })?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    fn get_branch(&self, py: Python<'_>, branch: &str) -> PyResult<Py<PyAny>> {
        let contents = rt()
            .block_on(None, self.ds.branches().get(branch))?
            .map_err(branch_read_error)?;
        branch_to_py(py, contents)
    }

    fn branch_deletion_blockers(&self, py: Python<'_>, branch: &str) -> PyResult<Py<PyDict>> {
        let blockers = rt()
            .block_on(None, self.ds.branches().deletion_blockers(branch))?
            .map_err(branch_read_error)?;
        Ok(blockers_to_py(py, blockers)?.unbind())
    }

    fn inspect_branch_deletion(&self, py: Python<'_>, branch: &str) -> PyResult<Py<PyDict>> {
        let (id, blockers) = rt()
            .block_on(None, self.ds.branches().inspect_deletion(branch))?
            .map_err(branch_read_error)?;
        let result = blockers_to_py(py, blockers)?;
        result.set_item("branch_identifier", id.version_mapping)?;
        Ok(result.unbind())
    }

    fn delete_branch_if_matches(
        &self,
        branch: &str,
        branch_identifier: Vec<(u64, String)>,
    ) -> PyResult<()> {
        let expected = BranchIdentifier {
            version_mapping: branch_identifier,
        };
        match rt().block_on(
            None,
            self.ds.branches().delete_if_matches(branch, &expected),
        )? {
            Err(err @ (Error::InvalidRef { .. } | Error::RefConflict { .. })) => {
                Err(PyValueError::new_err(err.to_string()))
            }
            result => result.infer_error(),
        }
    }

    /// List branches as a Python dictionary mapping name -> metadata
    fn branches(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = self_.py();
        let branches = rt()
            .block_on(None, self_.ds.branches().list())?
            .infer_error()?;
        let pybranches = PyDict::new(py);
        for (name, meta) in branches {
            pybranches.set_item(name, branch_to_py(py, meta)?)?;
        }
        Ok(pybranches.into())
    }

    fn branches_page(
        &self,
        py: Python<'_>,
        limit: usize,
        start_after: Option<&str>,
    ) -> PyResult<(Py<PyDict>, Option<String>)> {
        let page = rt()
            .block_on(
                Some(py),
                self.ds.branches().fetch_page(start_after, Some(limit)),
            )?
            .infer_error()?;
        ref_page_to_py(py, page, branch_to_py)
    }

    fn replace_branch_metadata(
        &self,
        branch: String,
        metadata: HashMap<String, String>,
    ) -> PyResult<()> {
        rt().block_on(
            None,
            self.ds
                .as_ref()
                .branches()
                .replace_metadata(&branch, metadata),
        )?
        .infer_error()?;
        Ok(())
    }

    /// List branches ordered by parent_version
    fn branches_ordered(
        &self,
        py: Python<'_>,
        order: Option<&str>,
    ) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let ordering = match order {
            Some("asc") => Some(std::cmp::Ordering::Less),
            Some("desc") => Some(std::cmp::Ordering::Greater),
            Some(invalid) => {
                return Err(PyValueError::new_err(format!(
                    "Invalid sort order '{}'. Valid values are: asc, desc",
                    invalid
                )));
            }
            None => None,
        };
        let ordered = rt()
            .block_on(None, async {
                self.ds.branches().list_ordered(ordering).await
            })?
            .infer_error()?;
        ordered
            .into_iter()
            .map(|(name, meta)| Ok((name, branch_to_py(py, meta)?)))
            .collect()
    }

    #[pyo3(signature = (**kwargs))]
    fn optimize_indices(&mut self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let options = optimize_indices::optimize_options(kwargs)?;
        rt().block_on(None, new_self.optimize_indices(&options))?
            .io_or_commit_conflict_error()?;

        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (*, commit_message = None))]
    fn cleanup_frag_reuse_index(
        &mut self,
        py: Python<'_>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(
            Some(py),
            lance::dataset::index::frag_reuse::cleanup_frag_reuse_index_with_transaction_properties(
                &mut new_self,
                props,
            ),
        )?
        .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    fn validate_vector_index(&self, column: &str, index_type: &str, metric: &str) -> PyResult<()> {
        let field = self
            .ds
            .schema()
            .field_case_insensitive(column)
            .ok_or_else(|| PyKeyError::new_err(format!("{column} not found in schema")))?;
        let index_type = IndexType::try_from(index_type.to_uppercase().as_str())
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let metric = MetricType::try_from(metric.to_lowercase().as_str())
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        validate_vector_index(index_type, metric, &field.data_type())
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[pyo3(signature = (columns, index_type, name = None, replace = None, train = None, storage_options = None, kwargs = None, *, commit_message = None, base_id = None, column_group_id = None))]
    #[allow(clippy::too_many_arguments)]
    fn create_index(
        &mut self,
        columns: Vec<PyBackedStr>,
        index_type: &str,
        name: Option<String>,
        replace: Option<bool>,
        train: Option<bool>,
        storage_options: Option<HashMap<String, String>>,
        kwargs: Option<&Bound<PyDict>>,
        commit_message: Option<String>,
        base_id: Option<u32>,
        column_group_id: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyLance<IndexMetadata>> {
        let owner = parse_index_owner_arg(column_group_id.as_ref())?;
        // An external encoder can release Python while it reads a pinned snapshot.
        if let Some(kwargs) = kwargs
            && let Some(expected) = get_dict_opt::<u64>(kwargs, "_expected_dataset_version")?
        {
            let current = self.ds.version_id();
            if current != expected {
                return Err(PyRuntimeError::new_err(format!(
                    "The dataset changed during cuVS index preparation from version {expected} to {current}. Retry create_index on the current dataset."
                )));
            }
        }

        let columns: Vec<&str> = columns.iter().map(|s| &**s).collect();
        let index_type = index_type.to_uppercase();
        let idx_type = match index_type.as_str() {
            "SCALAR" => IndexType::Scalar,
            "BTREE" => IndexType::Scalar,
            "BITMAP" => IndexType::Bitmap,
            "NGRAM" => IndexType::NGram,
            "ZONEMAP" => IndexType::ZoneMap,
            "BLOOMFILTER" => IndexType::BloomFilter,
            "MINHASHLSH" => IndexType::MinHashLsh,
            "LABEL_LIST" => IndexType::LabelList,
            "RTREE" => IndexType::RTree,
            "INVERTED" | "FTS" => IndexType::Inverted,
            "FM" => IndexType::Fm,
            "IVF_FLAT" | "IVF_PQ" | "IVF_SQ" | "IVF_RQ" | "IVF_HNSW_FLAT" | "IVF_HNSW_PQ"
            | "IVF_HNSW_SQ" | "IVF_HNSW_RQ" => IndexType::Vector,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Index type '{index_type}' is not supported."
                )));
            }
        };

        log::info!("Creating index: type={}", index_type);
        let params: Box<dyn IndexParams> = match index_type.as_str() {
            "BTREE" => Box::new(ScalarIndexParams {
                index_type: "btree".to_string(),
                params: None,
            }),
            "BITMAP" => Box::new(ScalarIndexParams {
                index_type: "bitmap".to_string(),
                params: None,
            }),
            "NGRAM" => Box::new(ScalarIndexParams {
                index_type: "ngram".to_string(),
                params: None,
            }),
            "ZONEMAP" => Box::new(ScalarIndexParams {
                index_type: "zonemap".to_string(),
                params: None,
            }),
            "LABEL_LIST" => Box::new(ScalarIndexParams {
                index_type: "label_list".to_string(),
                params: None,
            }),
            "BLOOMFILTER" => Box::new(ScalarIndexParams {
                index_type: "bloomfilter".to_string(),
                params: None,
            }),
            "MINHASHLSH" => Box::new(ScalarIndexParams {
                index_type: "minhashlsh".to_string(),
                params: None,
            }),
            "RTREE" => Box::new(ScalarIndexParams {
                index_type: "rtree".to_string(),
                params: None,
            }),
            "FM" => {
                let mut params_json = serde_json::Map::new();
                if let Some(kwargs) = kwargs
                    && let Some(num_segments) = kwargs.get_item("num_segments")?
                {
                    let n: u32 = num_segments.extract()?;
                    params_json.insert(
                        "num_segments".to_string(),
                        serde_json::Value::Number(n.into()),
                    );
                }
                let params = if params_json.is_empty() {
                    None
                } else {
                    Some(serde_json::Value::Object(params_json).to_string())
                };
                Box::new(ScalarIndexParams {
                    index_type: "fm".to_string(),
                    params,
                })
            }
            "SCALAR" => {
                let Some(kwargs) = kwargs else {
                    return Err(PyValueError::new_err(
                        "SCALAR index type specified by no kwargs provided",
                    ));
                };
                let Some(config) = kwargs.get_item("config")? else {
                    return Err(PyValueError::new_err(
                        "SCALAR index type specified by no `config` in kwargs",
                    ));
                };
                let config: PyIndexConfig = config.extract()?;
                Box::new(ScalarIndexParams {
                    index_type: config.index_type.clone(),
                    params: Some(config.config.clone()),
                })
            }
            "INVERTED" | "FTS" => {
                let mut params = InvertedIndexParams::default();
                if let Some(kwargs) = kwargs {
                    let allowed_kwargs = [
                        "analyzer",
                        "document_granularity",
                        "covering_columns",
                        "with_position",
                        "base_tokenizer",
                        "language",
                        "max_token_length",
                        "lower_case",
                        "stem",
                        "remove_stop_words",
                        "custom_stop_words",
                        "ascii_folding",
                        "min_ngram_length",
                        "max_ngram_length",
                        "prefix_only",
                        "block_size",
                        "split_identifiers",
                        "split_on_numerics",
                        "preserve_original",
                        "index_operators",
                        "memory_limit",
                        "num_workers",
                        "format_version",
                        "fragment_ids",
                        "index_uuid",
                        "progress_callback",
                    ];
                    for (key, _) in kwargs.iter() {
                        let key: String = key.extract()?;
                        if !allowed_kwargs.contains(&key.as_str()) {
                            return Err(PyValueError::new_err(format!(
                                "unknown FTS index parameter '{}'",
                                key
                            )));
                        }
                    }

                    params = FtsTokenizerOptions::from_kwargs(kwargs)?.apply(params)?;
                    if let Some(columns) = kwargs.get_item("covering_columns")? {
                        params = params.with_covering_columns(columns.extract()?);
                    }
                    if let Some(document_granularity) = kwargs.get_item("document_granularity")? {
                        let document_granularity: String = document_granularity.extract()?;
                        params = params.document_granularity(
                            DocumentGranularity::try_from(document_granularity.as_str())
                                .map_err(|err| PyValueError::new_err(err.to_string()))?,
                        );
                    }
                    if let Some(with_position) = kwargs.get_item("with_position")? {
                        params = params.with_position(with_position.extract()?);
                    }
                    if let Some(block_size) = kwargs.get_item("block_size")? {
                        params = params
                            .block_size(block_size.extract()?)
                            .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    }
                    if let Some(memory_limit) = kwargs.get_item("memory_limit")? {
                        params = params.memory_limit_mb(memory_limit.extract()?);
                    }
                    if let Some(num_workers) = kwargs.get_item("num_workers")? {
                        params = params.num_workers(num_workers.extract()?);
                    }
                    if let Some(format_version) = kwargs.get_item("format_version")?
                        && !format_version.is_none()
                    {
                        let value = if let Ok(value) = format_version.cast::<PyString>() {
                            value.to_string_lossy().to_string()
                        } else if let Ok(value) = format_version.extract::<u32>() {
                            value.to_string()
                        } else {
                            return Err(PyValueError::new_err(
                                "format_version must be 1, 2, 3, 'v1', 'v2', or 'v3'",
                            ));
                        };
                        let format_version = value
                            .parse::<InvertedListFormatVersion>()
                            .map_err(|err| PyValueError::new_err(err.to_string()))?;
                        params = params.format_version(format_version);
                    }
                }
                Box::new(params)
            }
            _ => {
                let column_type = match self.ds.schema().field(columns[0]) {
                    Some(f) => f.data_type().clone(),
                    None => {
                        return Err(PyValueError::new_err("Column not found in dataset schema."));
                    }
                };
                prepare_vector_index_params(&index_type, &column_type, storage_options, kwargs)?
            }
        };

        let replace = replace.unwrap_or(true);
        let train = train.unwrap_or(true); // Default to true for backward compatibility

        let mut progress_handler = Self::make_index_progress_handler_from_kwargs(kwargs)?;
        let mut new_self = self.ds.as_ref().clone();
        // `create_group_index` semantics: without an explicit base, a group-owned
        // build is placed on the owning group's data base (the dataset root for a
        // root group). An explicit base is used as given, which covers both
        // co-located placement and an explicit fast base.
        let target_base = match (owner, base_id) {
            (IndexOwnerArg::Group(group_id), None) => new_self
                .list_column_groups()
                .infer_error()?
                .into_iter()
                .find(|group| group.group_id == group_id)
                .and_then(|group| group.base_id),
            _ => base_id,
        };
        let mut builder = new_self
            .create_index_builder(&columns, idx_type, params.as_ref())
            .replace(replace)
            .train(train)
            .base_id(target_base);
        match owner {
            IndexOwnerArg::Auto => {}
            IndexOwnerArg::Global => builder = builder.column_group_id(None),
            IndexOwnerArg::Group(group_id) => builder = builder.column_group_id(Some(group_id)),
        }
        if let Some(name) = name {
            builder = builder.name(name);
        }

        // Extract fragment_ids and index_uuid from kwargs
        let fragment_ids: Option<Vec<u32>> = if let Some(kwargs) = kwargs {
            kwargs
                .get_item("fragment_ids")?
                .and_then(|v| if v.is_none() { None } else { Some(v.extract()) })
                .transpose()?
        } else {
            None
        };

        let index_uuid: Option<Uuid> = if let Some(kwargs) = kwargs {
            kwargs
                .get_item("index_uuid")?
                .and_then(|v| {
                    if v.is_none() {
                        None
                    } else {
                        Some(v.extract::<String>())
                    }
                })
                .transpose()?
                .map(|s| {
                    Uuid::parse_str(&s).map_err(|e| {
                        PyValueError::new_err(format!("Invalid UUID string for index_uuid: {e}"))
                    })
                })
                .transpose()?
        } else {
            None
        };

        // Add fragment_ids and index_uuid support
        let has_fragment_ids = fragment_ids.is_some();
        if has_fragment_ids && commit_message.is_some() {
            return Err(PyValueError::new_err(
                "commit_message cannot be set when fragment_ids is provided because fragment-level index builds are uncommitted; pass commit_message to commit_existing_index_segments instead.",
            ));
        }
        if let Some(fragment_ids) = fragment_ids {
            builder = builder.fragments(fragment_ids);
        }
        if let Some(index_uuid) = index_uuid {
            builder = builder.index_uuid(index_uuid);
        }
        if let Some(progress_handler) = progress_handler.as_ref() {
            builder = builder.progress(progress_handler.progress.clone());
        }
        if let Some(message) = commit_message {
            builder = builder.transaction_properties(HashMap::from([(
                LANCE_COMMIT_MESSAGE_KEY.to_string(),
                message,
            )]));
        }

        use std::future::IntoFuture;

        // Use execute_uncommitted if fragment_ids is provided, otherwise use execute
        let index_metadata = if has_fragment_ids {
            // For fragment-level indexing, use execute_uncommitted
            // Note: We don't update self.ds here as the index is not committed
            Self::run_index_future(builder.execute_uncommitted(), progress_handler.as_mut())?
                .infer_error()?
        } else {
            // For regular indexing, use the standard execute path
            let index_metadata =
                Self::run_index_future(builder.into_future(), progress_handler.as_mut())?
                    .infer_error()?;
            self.ds = Arc::new(new_self);
            index_metadata
        };

        Ok(PyLance(index_metadata))
    }

    fn merge_existing_index_segments(
        &self,
        segments: Vec<PyLance<IndexMetadata>>,
    ) -> PyResult<PyLance<IndexMetadata>> {
        let merged = rt()
            .block_on(
                None,
                self.ds
                    .merge_existing_index_segments(segments.into_iter().map(|s| s.0).collect()),
            )?
            .infer_error()?;
        Ok(PyLance(merged))
    }

    #[pyo3(signature = (index_name, column, segments, *, commit_message = None))]
    fn commit_existing_index_segments(
        &mut self,
        index_name: &str,
        column: &str,
        segments: &Bound<'_, PyAny>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let segments = extract_index_segments(segments)?;
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(
            None,
            new_self.commit_existing_index_segments_with_transaction_properties(
                index_name, column, segments, props,
            ),
        )?
        .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Plan a distributed merge and return the plan as JSON.
    ///
    /// JSON rather than Python objects because the plan crosses a
    /// driver-to-executor boundary: a string pickles and ships without a
    /// shared object graph, and all validation stays in the Rust core.
    #[pyo3(signature = (index_name, segments_per_task, max_segments_to_merge = None))]
    fn plan_index_segment_merge(
        &self,
        index_name: &str,
        segments_per_task: usize,
        max_segments_to_merge: Option<usize>,
    ) -> PyResult<String> {
        let plan = rt()
            .block_on(
                None,
                self.ds.plan_index_segment_merge(
                    index_name,
                    segments_per_task,
                    max_segments_to_merge,
                ),
            )?
            .infer_error()?;
        serde_json::to_string(&plan).map_err(|err| {
            PyValueError::new_err(format!("failed to serialize index merge plan: {err}"))
        })
    }

    /// Run one task of a merge plan and return the result as JSON.
    fn execute_index_merge_task(&self, plan: &str, task_id: u32) -> PyResult<String> {
        let plan: IndexMergePlan = serde_json::from_str(plan).map_err(|err| {
            PyValueError::new_err(format!("failed to parse index merge plan: {err}"))
        })?;
        let result = rt()
            .block_on(None, self.ds.execute_index_merge_task(&plan, task_id))?
            .infer_error()?;
        serde_json::to_string(&result).map_err(|err| {
            PyValueError::new_err(format!("failed to serialize index merge result: {err}"))
        })
    }

    /// Publish the merged segments reported by one fan-out round.
    fn commit_index_merge_results(&mut self, plan: &str, results: Vec<String>) -> PyResult<()> {
        let plan: IndexMergePlan = serde_json::from_str(plan).map_err(|err| {
            PyValueError::new_err(format!("failed to parse index merge plan: {err}"))
        })?;
        let results = results
            .iter()
            .map(|result| {
                serde_json::from_str::<IndexMergeResult>(result).map_err(|err| {
                    PyValueError::new_err(format!("failed to parse index merge result: {err}"))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.commit_index_merge_results(&plan, results))?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (name, *, commit_message = None))]
    fn drop_index(&mut self, name: &str, commit_message: Option<String>) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(
            None,
            new_self.drop_index_with_transaction_properties(name, props),
        )?
        .infer_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    #[pyo3(signature = (name, *, with_position = false, index_segments = None))]
    fn prewarm_index(
        &self,
        name: &str,
        with_position: bool,
        index_segments: Option<Vec<String>>,
    ) -> PyResult<()> {
        let index_segments = parse_index_segment_ids(index_segments)?;

        rt().block_on(None, async {
            if with_position {
                let options = PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true));
                if let Some(index_segments) = index_segments.as_deref() {
                    self.ds
                        .prewarm_index_segments_with_options(name, index_segments, &options)
                        .await
                } else {
                    self.ds.prewarm_index_with_options(name, &options).await
                }
            } else {
                if let Some(index_segments) = index_segments.as_deref() {
                    self.ds.prewarm_index_segments(name, index_segments).await
                } else {
                    self.ds.prewarm_index(name).await
                }
            }
        })?
        .infer_error()
    }

    fn count_fragments(&self) -> usize {
        self.ds.count_fragments()
    }

    #[pyo3(signature = (filter=None))]
    fn fragment_ids(&self, filter: Option<&Bound<'_, PyAny>>) -> PyResult<crate::bitmap::PyBitmap> {
        let Some(filter) = filter else {
            return Ok(crate::bitmap::PyBitmap(self.ds.fragment_bitmap().clone()));
        };
        let filter = if let Ok(sql) = filter.cast::<PyString>() {
            ExprFilter::Sql(sql.to_str()?.to_owned())
        } else if let Ok(bytes) = filter.cast::<PyBytes>() {
            ExprFilter::Substrait(bytes.as_bytes().to_vec())
        } else {
            return Err(PyTypeError::new_err("filter must be a string or bytes"));
        };
        let candidates = rt()
            .block_on(None, self.ds.candidate_fragment_ids(filter))?
            .infer_error()?;
        Ok(crate::bitmap::PyBitmap::new(candidates))
    }

    fn serialize_partial_state(
        &self,
        py: Python<'_>,
        slices: Vec<(u32, u64, u64)>,
    ) -> PyResult<Vec<u8>> {
        let slices = crate::scanner::fragment_slices(slices);
        py.detach(|| self.ds.serialize_partial_state(&slices))
            .infer_error()
    }

    fn num_small_files(&self, max_rows_per_group: usize) -> PyResult<usize> {
        rt().block_on(None, self.ds.num_small_files(max_rows_per_group))
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    #[pyo3(signature = (*, include_blob_objects = false))]
    fn data_stats(
        &self,
        include_blob_objects: bool,
    ) -> PyResult<PyLance<(DataStatistics, Option<u64>)>> {
        rt().block_on(None, async {
            let fields = self.ds.calculate_data_stats().await?;
            let bytes = if include_blob_objects {
                Some(self.ds.referenced_blob_object_bytes().await?)
            } else {
                None
            };
            Ok::<_, lance::Error>((fields, bytes))
        })?
        .infer_error()
        .map(PyLance)
    }

    /// Global `[min, max]` for `column` from its ZoneMap index, without a scan.
    ///
    /// `None` when the column has no ZoneMap, the index does not cover every
    /// live fragment, a newer data overlay can move values outside the
    /// summaries, or the column contains NaN.
    #[pyo3(signature = (column))]
    fn column_value_range(
        &self,
        py: Python<'_>,
        column: String,
    ) -> PyResult<Option<(Py<PyAny>, Py<PyAny>)>> {
        let range = rt()
            .block_on(None, self.ds.statistics().column_value_range(&column))?
            .infer_error()?;
        range
            .map(|(lo, hi)| Ok((scalar_value_to_py(py, lo)?, scalar_value_to_py(py, hi)?)))
            .transpose()
    }

    /// Per-zone statistics for a ZoneMap index, as one Arrow record batch.
    #[pyo3(signature = (index_name))]
    fn zone_statistics<'py>(
        &self,
        py: Python<'py>,
        index_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batch = rt()
            .block_on(None, self.ds.statistics().zone_statistics(&index_name))?
            .infer_error()?;
        batch.to_pyarrow(py)
    }

    /// Exact ZoneMap null row positions, or ``None`` when no null bitmap is persisted.
    #[pyo3(signature = (index_name))]
    fn zone_null_rows<'py>(
        &self,
        py: Python<'py>,
        index_name: String,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let rows = rt()
            .block_on(None, self.ds.statistics().zone_null_rows(&index_name))?
            .infer_error()?;
        rows.map(|array| array.to_data().to_pyarrow(py)).transpose()
    }

    /// Per-fragment value counts for a BITMAP index, as one Arrow record batch.
    #[pyo3(signature = (index_name, fragment_ids=None))]
    fn bitmap_value_counts<'py>(
        &self,
        py: Python<'py>,
        index_name: String,
        fragment_ids: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batch = rt()
            .block_on(
                None,
                self.ds
                    .statistics()
                    .bitmap_value_counts(&index_name, fragment_ids.as_deref()),
            )?
            .infer_error()?;
        batch.to_pyarrow(py)
    }

    #[pyo3(signature = (filter=None))]
    fn get_fragments(&self, filter: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<FileFragment>> {
        let candidates = filter
            .map(|filter| self.fragment_ids(Some(filter)))
            .transpose()?;
        Ok(self
            .ds
            .iter_fragments()
            .filter(|fragment| {
                candidates
                    .as_ref()
                    .is_none_or(|ids| ids.0.contains(fragment.id as u32))
            })
            .map(|fragment| {
                FileFragment::new(LanceFileFragment::new(self.ds.clone(), fragment.clone()))
            })
            .collect())
    }

    fn get_fragment(self_: PyRef<'_, Self>, fragment_id: usize) -> PyResult<Option<FileFragment>> {
        if let Some(fragment) = self_.ds.get_fragment(fragment_id) {
            Ok(Some(FileFragment::new(fragment)))
        } else {
            Ok(None)
        }
    }

    fn index_cache_entry_count(&self) -> PyResult<usize> {
        rt().block_on(None, self.ds.index_cache_entry_count())
    }

    fn index_cache_hit_rate(&self) -> PyResult<f32> {
        rt().block_on(None, self.ds.index_cache_hit_rate())
    }

    fn session(&self) -> Session {
        Session::new(self.ds.session())
    }

    /// Get a snapshot of current IO statistics without resetting counters
    fn io_stats_snapshot(&self) -> IoStats {
        IoStats::from_lance(self.ds.io_stats_snapshot())
    }

    /// Get incremental IO statistics for this dataset
    fn io_stats_incremental(&self) -> IoStats {
        IoStats::from_lance(self.ds.io_stats_incremental())
    }

    #[staticmethod]
    #[pyo3(signature = (dest, storage_options = None, ignore_not_found = None))]
    fn drop(
        dest: String,
        storage_options: Option<HashMap<String, String>>,
        ignore_not_found: Option<bool>,
    ) -> PyResult<()> {
        rt().spawn(None, async move {
            let (storage, path) = storage_from_uri_or_path(&dest, storage_options).await?;
            validate_dataset_root_for_drop(&storage, &path)
                .await
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let result = storage.remove_dir_all(path).await;

            match result {
                Ok(_) => Ok(()),
                Err(e) => {
                    let is_not_found = matches!(&e, lance_io::storage::Error::NotFound { .. });

                    if let Some(true) = ignore_not_found {
                        if is_not_found {
                            Ok(())
                        } else {
                            Err(PyIOError::new_err(e.to_string()))
                        }
                    } else {
                        Err(PyIOError::new_err(e.to_string()))
                    }
                }
            }
        })?
    }

    #[allow(clippy::too_many_arguments)]
    #[staticmethod]
    #[pyo3(signature = (dest, operation, read_version = None, commit_lock = None, storage_options = None, enable_v2_manifest_paths = None, detached = None, max_retries = None, commit_message = None, enable_stable_row_ids = None, namespace_client = None, table_id = None, namespace_client_managed_versioning = false, commit_timeout = None, base_store_params = None, enable_table_uuid = false, read_snapshot = None))]
    fn commit(
        dest: PyWriteDest,
        operation: &Bound<'_, PyAny>,
        read_version: Option<u64>,
        commit_lock: Option<&Bound<'_, PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        enable_v2_manifest_paths: Option<bool>,
        detached: Option<bool>,
        max_retries: Option<u32>,
        commit_message: Option<String>,
        enable_stable_row_ids: Option<bool>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        namespace_client_managed_versioning: bool,
        commit_timeout: Option<std::time::Duration>,
        base_store_params: Option<HashMap<String, HashMap<String, String>>>,
        enable_table_uuid: bool,
        read_snapshot: Option<PyRef<'_, PyReadSnapshot>>,
    ) -> PyResult<Self> {
        let transaction = operation
            .py()
            .import(intern!(operation.py(), "lance"))?
            .getattr("Transaction")?
            .call1((read_version.unwrap_or_default(), operation))?;

        if let Some(commit_message) = commit_message {
            transaction.setattr(
                "transaction_properties",
                HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), commit_message)]),
            )?;
        }

        Self::commit_transaction(
            dest,
            &transaction,
            commit_lock,
            storage_options,
            enable_v2_manifest_paths,
            detached,
            max_retries,
            enable_stable_row_ids,
            namespace_client,
            table_id,
            namespace_client_managed_versioning,
            commit_timeout,
            None,
            base_store_params,
            enable_table_uuid,
            read_snapshot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(deprecated)]
    #[staticmethod]
    #[pyo3(signature = (dest, transaction, commit_lock = None, storage_options = None, enable_v2_manifest_paths = None, detached = None, max_retries = None, enable_stable_row_ids = None, namespace_client = None, table_id = None, namespace_client_managed_versioning = false, commit_timeout = None, append_idempotency_property = None, base_store_params = None, enable_table_uuid = false, read_snapshot = None))]
    fn commit_transaction(
        dest: PyWriteDest,
        transaction: &Bound<'_, PyAny>,
        commit_lock: Option<&Bound<'_, PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        enable_v2_manifest_paths: Option<bool>,
        detached: Option<bool>,
        max_retries: Option<u32>,
        enable_stable_row_ids: Option<bool>,
        namespace_client: Option<&Bound<'_, PyAny>>,
        table_id: Option<Vec<String>>,
        namespace_client_managed_versioning: bool,
        commit_timeout: Option<std::time::Duration>,
        append_idempotency_property: Option<String>,
        base_store_params: Option<HashMap<String, HashMap<String, String>>>,
        enable_table_uuid: bool,
        read_snapshot: Option<PyRef<'_, PyReadSnapshot>>,
    ) -> PyResult<Self> {
        let base_store_params =
            crate::storage_options::base_store_params_from_options(base_store_params);
        let mut rust_transaction = transaction.extract::<PyLance<Transaction>>()?.0;
        let operation = transaction.getattr("operation")?;
        let input_schema = match &rust_transaction.operation {
            Operation::Overwrite { .. } => Some(operation.getattr("new_schema")?),
            Operation::Merge { .. } | Operation::Project { .. } => {
                Some(operation.getattr("schema")?)
            }
            _ => None,
        };
        let is_arrow = input_schema.is_some_and(|schema| !schema.is_instance_of::<LanceSchema>());
        let accessor =
            crate::storage_options::create_accessor_from_storage_options(storage_options.clone())?;

        let storage_params = if accessor.is_some() {
            Some(StorageParams {
                storage_options_accessor: accessor,
                ..Default::default()
            })
        } else {
            None
        };

        // Create commit_handler: prefer user-provided commit_lock, then namespace client-based handler
        // (only if namespace_client_managed_versioning is true)
        let commit_handler: Option<Arc<dyn CommitHandler>> =
            if let Some(commit_lock) = commit_lock.as_ref() {
                // User provided a commit_lock
                Some(
                    commit_lock
                        .into_py_any(commit_lock.py())
                        .map(|cl| Arc::new(PyCommitLock::new(cl)) as Arc<dyn CommitHandler>)?,
                )
            } else if namespace_client_managed_versioning
                && let (Some(ns_client), Some(tid)) = (namespace_client, table_id)
            {
                // Create ExternalManifestCommitHandler from namespace client and table_id
                // only when namespace manages versioning. The store derives the
                // branch a request targets from the base path it is handed,
                // resolved against the table root.
                let ns_client = extract_namespace_arc(ns_client.py(), ns_client)?;
                let external_store = LanceNamespaceExternalManifestStore::for_table_uri(
                    ns_client,
                    tid,
                    &dest.table_root_uri()?,
                )
                .infer_error()?;
                Some(Arc::new(ExternalManifestCommitHandler {
                    external_manifest_store: Arc::new(external_store),
                }) as Arc<dyn CommitHandler>)
            } else {
                None
            };

        // Resolve Arrow IDs while the Python input type is still available.
        // The core commit path receives only ordinary Lance operations.
        let has_read_snapshot = read_snapshot.is_some();
        let read_dataset = if is_arrow {
            rt().block_on(Some(transaction.py()), async {
                let dataset = match &dest {
                    PyWriteDest::Dataset(dataset) => Some(dataset.ds.clone()),
                    PyWriteDest::Uri(uri) => {
                        let mut builder =
                            DatasetBuilder::from_uri(&**uri).with_read_params(ReadParams {
                                store_params: storage_params.clone(),
                                commit_handler: commit_handler.clone(),
                                ..Default::default()
                            });
                        if let Some(params) = &base_store_params {
                            for (path, options) in params {
                                builder = builder.with_base_store_params(path, options.clone());
                            }
                        }
                        match builder.load().await {
                            Ok(dataset) => Some(Arc::new(dataset)),
                            Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => None,
                            Err(error) => return Err(error),
                        }
                    }
                };
                let dataset = match dataset {
                    Some(dataset)
                        if rust_transaction.read_version != 0
                            && dataset.version_id() != rust_transaction.read_version =>
                    {
                        match dataset
                            .checkout_version(rust_transaction.read_version)
                            .await
                        {
                            Ok(dataset) => Some(Arc::new(dataset)),
                            // The version or branch is gone, so the commit fails too.
                            // With a snapshot it can tell what was recreated.
                            Err(
                                Error::DatasetNotFound { .. }
                                | Error::NotFound { .. }
                                | Error::RefNotFound { .. }
                                | Error::VersionNotFound { .. },
                            ) if has_read_snapshot => Some(dataset),
                            Err(error) => return Err(error),
                        }
                    }
                    dataset => dataset,
                };
                resolve_arrow_field_ids(
                    dataset.as_ref().map(|dataset| dataset.manifest()),
                    &mut rust_transaction.operation,
                )?;
                Ok::<_, Error>(dataset)
            })?
            .infer_error()?
        } else {
            None
        };
        let destination = read_dataset
            .map(WriteDestination::Dataset)
            .unwrap_or_else(|| dest.as_dest());
        let mut builder = CommitBuilder::new(destination)
            .enable_table_uuid(enable_table_uuid)
            .enable_v2_manifest_paths(enable_v2_manifest_paths.unwrap_or(true))
            .with_detached(detached.unwrap_or(false))
            .with_max_retries(max_retries.unwrap_or(20))
            .with_timeout(commit_timeout)
            .with_base_store_params(base_store_params);

        if let Some(property) = append_idempotency_property {
            builder = builder.with_append_idempotency_property(property);
        }

        if let Some(snapshot) = read_snapshot {
            builder = builder.with_read_snapshot(snapshot.0.clone());
        }

        match transaction.getattr("_staged_merge_write") {
            Ok(write) if !write.is_none() => {
                let (rows, count): (Option<Bound<'_, PyBytes>>, u64) = write.extract()?;
                builder = builder.with_inserted_row_count(count);
                if let Some(rows) = rows {
                    builder = builder.with_affected_rows(
                        RowAddrTreeMap::deserialize_from(rows.as_bytes()).infer_error()?,
                    );
                }
            }
            Ok(_) => {}
            Err(err) if err.is_instance_of::<PyAttributeError>(transaction.py()) => {}
            Err(err) => return Err(err),
        }

        if let Some(enable) = enable_stable_row_ids {
            builder = builder.use_stable_row_ids(enable);
        }

        if let Some(store_params) = storage_params {
            builder = builder.with_store_params(store_params);
        }

        if let Some(commit_handler) = commit_handler {
            builder = builder.with_commit_handler(commit_handler);
        }

        let ds = rt()
            .block_on(
                commit_lock.map(|cl| cl.py()),
                builder.execute(rust_transaction),
            )?
            .io_or_timeout_error()?;

        let uri = ds.uri().to_string();
        Ok(Self {
            ds: Arc::new(ds),
            uri,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(deprecated)]
    #[staticmethod]
    #[pyo3(signature = (dest, transactions, commit_lock = None, storage_options = None, enable_v2_manifest_paths = None, detached = None, max_retries = None, commit_timeout = None, base_store_params = None))]
    fn commit_batch(
        dest: PyWriteDest,
        transactions: Vec<PyLance<Transaction>>,
        commit_lock: Option<&Bound<'_, PyAny>>,
        storage_options: Option<HashMap<String, String>>,
        enable_v2_manifest_paths: Option<bool>,
        detached: Option<bool>,
        max_retries: Option<u32>,
        commit_timeout: Option<std::time::Duration>,
        base_store_params: Option<HashMap<String, HashMap<String, String>>>,
    ) -> PyResult<(Self, PyLance<Transaction>)> {
        let accessor =
            crate::storage_options::create_accessor_from_storage_options(storage_options.clone())?;

        let storage_params = if accessor.is_some() {
            Some(StorageParams {
                storage_options_accessor: accessor,
                ..Default::default()
            })
        } else {
            None
        };

        let commit_handler = commit_lock
            .map(|commit_lock| {
                commit_lock
                    .into_py_any(commit_lock.py())
                    .map(|cl| Arc::new(PyCommitLock::new(cl)) as Arc<dyn CommitHandler>)
            })
            .transpose()?;

        let mut builder = CommitBuilder::new(dest.as_dest())
            .enable_v2_manifest_paths(enable_v2_manifest_paths.unwrap_or(true))
            .with_detached(detached.unwrap_or(false))
            .with_max_retries(max_retries.unwrap_or(20))
            .with_timeout(commit_timeout)
            .with_base_store_params(crate::storage_options::base_store_params_from_options(
                base_store_params,
            ));

        if let Some(store_params) = storage_params {
            builder = builder.with_store_params(store_params);
        }

        if let Some(commit_handler) = commit_handler {
            builder = builder.with_commit_handler(commit_handler);
        }

        let transactions = transactions
            .into_iter()
            .map(|transaction| transaction.0)
            .collect();

        let res = rt()
            .block_on(None, builder.execute_batch(transactions))?
            .io_or_timeout_error()?;
        let uri = res.dataset.uri().to_string();
        let ds = Self {
            ds: Arc::new(res.dataset),
            uri,
        };

        Ok((ds, PyLance(res.merged)))
    }

    fn validate(&self) -> PyResult<()> {
        rt().block_on(None, self.ds.validate())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    fn migrate_manifest_paths_v2(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.migrate_manifest_paths_v2())?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    fn migrate_to_stable_row_ids(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.migrate_to_stable_row_ids())?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    fn migrate_to_non_reusable_field_ids(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.migrate_to_non_reusable_field_ids())?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (columns, *, commit_message = None))]
    fn drop_columns(
        &mut self,
        columns: Vec<String>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let columns: Vec<_> = columns.iter().map(|s| s.as_str()).collect();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        rt().block_on(
            None,
            new_self.drop_columns_with_transaction_properties(&columns, props),
        )?
        .map_err(|err| match err {
            lance::Error::InvalidInput { source, .. } => PyValueError::new_err(source.to_string()),
            _ => io_or_commit_conflict(err),
        })?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (reader, batch_size = None, *, commit_message = None))]
    fn add_columns_from_reader(
        &mut self,
        reader: &Bound<'_, PyAny>,
        batch_size: Option<u32>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let batches = ArrowArrayStreamReader::from_pyarrow_bound(reader)?;

        let transforms = NewColumnTransform::Reader(Box::new(batches));

        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_transaction_properties(transforms, None, batch_size, props)
                    .await?;
                Ok(new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    #[pyo3(signature = (transforms, read_columns = None, batch_size = None, *, commit_message = None))]
    fn add_columns(
        &mut self,
        py: Python<'_>,
        transforms: &Bound<'_, PyAny>,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let transforms = transforms_from_python(py, transforms)?;

        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_transaction_properties(
                        transforms,
                        read_columns,
                        batch_size,
                        props,
                    )
                    .await?;
                Ok(new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    /// Add new columns read from an Arrow stream and place them in a
    /// business-named column group.
    #[pyo3(signature = (reader, group_name, group_version, mode, columns = None, base_id = None, batch_size = None))]
    fn add_columns_from_reader_with_groups(
        &mut self,
        reader: &Bound<'_, PyAny>,
        group_name: String,
        group_version: String,
        mode: &str,
        columns: Option<Vec<String>>,
        base_id: Option<u32>,
        batch_size: Option<u32>,
    ) -> PyResult<()> {
        let batches = ArrowArrayStreamReader::from_pyarrow_bound(reader)?;
        let transforms = NewColumnTransform::Reader(Box::new(batches));
        let column_group = column_group_spec(group_name, group_version, mode, columns, base_id)?;
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_groups(transforms, None, batch_size, column_group)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    /// Add new columns and place them in a business-named column group.
    #[pyo3(signature = (transforms, group_name, group_version, mode, columns = None, base_id = None, read_columns = None, batch_size = None))]
    fn add_columns_with_groups(
        &mut self,
        py: Python<'_>,
        transforms: &Bound<'_, PyAny>,
        group_name: String,
        group_version: String,
        mode: &str,
        columns: Option<Vec<String>>,
        base_id: Option<u32>,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> PyResult<()> {
        let transforms = transforms_from_python(py, transforms)?;
        let column_group = column_group_spec(group_name, group_version, mode, columns, base_id)?;
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_groups(transforms, read_columns, batch_size, column_group)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    /// Add new columns read from an Arrow stream into several business-named
    /// column groups in one commit.
    #[pyo3(signature = (reader, group_specs, batch_size = None))]
    fn add_columns_from_reader_with_group_specs(
        &mut self,
        reader: &Bound<'_, PyAny>,
        group_specs: &Bound<'_, PyAny>,
        batch_size: Option<u32>,
    ) -> PyResult<()> {
        let batches = ArrowArrayStreamReader::from_pyarrow_bound(reader)?;
        let transforms = NewColumnTransform::Reader(Box::new(batches));
        let group_specs = column_group_specs_from_python(group_specs)?;
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_group_specs(transforms, None, batch_size, group_specs)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    /// Add new columns into several business-named column groups in one commit.
    #[pyo3(signature = (transforms, group_specs, read_columns = None, batch_size = None))]
    fn add_columns_with_group_specs(
        &mut self,
        py: Python<'_>,
        transforms: &Bound<'_, PyAny>,
        group_specs: &Bound<'_, PyAny>,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> PyResult<()> {
        let transforms = transforms_from_python(py, transforms)?;
        let group_specs = column_group_specs_from_python(group_specs)?;
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_group_specs(transforms, read_columns, batch_size, group_specs)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);

        Ok(())
    }

    /// List persisted column groups with their business names when present.
    fn list_column_groups(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let groups = self.ds.list_column_groups().infer_error()?;
        groups
            .into_iter()
            .map(|group| {
                let dict = PyDict::new(py);
                dict.set_item("name", group.name)?;
                dict.set_item("version", group.version)?;
                dict.set_item("base_id", group.base_id)?;
                dict.set_item("group_id", group.group_id)?;
                dict.set_item("field_ids", group.field_ids)?;
                dict.set_item("field_names", group.field_names)?;
                dict.set_item("manifest_path", group.manifest_path)?;
                dict.set_item("manifest_size", group.manifest_size)?;
                Ok(dict.into_any().unbind())
            })
            .collect()
    }

    /// Drop every field of a business-named column group.
    fn drop_column_group(&mut self, name: String, version: String) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self.drop_column_group(&name, &version).await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Name an anonymous group without moving its data.
    fn name_column_group(&mut self, group_id: u32, name: String, version: String) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .name_column_group(group_id, &name, &version)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Copy an existing group's data files to another registered base.
    fn move_column_group(
        &mut self,
        name: String,
        version: String,
        target_base: u32,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .move_column_group(&name, &version, target_base)
                    .await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Apply an explicit regroup/split/merge/rename/rebase plan.
    ///
    /// `request` is the normalized mapping produced by
    /// `LanceDataset.regroup_column_groups`: `source_groups` plus `groups` with
    /// `columns` and optional `retain`/`name`/`version`/`base_id`/`clear_base`.
    /// Returns `None` for an identity plan, otherwise the rewrite counts.
    #[pyo3(signature = (request))]
    fn regroup_column_groups(
        &mut self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let request = regroup_request_from_python(request)?;
        let mut new_self = self.ds.as_ref().clone();
        let metrics = rt()
            .block_on(None, new_self.regroup_column_groups(request))?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        match metrics {
            Some(metrics) => {
                let dict = PyDict::new(py);
                dict.set_item("fragments", metrics.fragments)?;
                dict.set_item("files_added", metrics.files_added)?;
                dict.set_item("files_removed", metrics.files_removed)?;
                Ok(Some(dict.into_any().unbind()))
            }
            None => Ok(None),
        }
    }

    /// Move an existing index's files to another registered base.
    ///
    /// Ownership, UUID and content digest are preserved: a root/global index
    /// stays root/global and a group-owned index stays owned by its group. The
    /// move is a same-UUID relocation, so a digest-less legacy/imported segment
    /// or a `true` (`is_dataset_root=true`) target base is rejected.
    fn move_index_to_base(&mut self, name: String, base_id: u32) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self.move_index_to_base(&name, base_id).await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Move an existing index's files back to the dataset root.
    ///
    /// A root/global index or a root group's co-located index may return to the
    /// root; a non-root group's index has no root placement and is rejected.
    /// Ownership, UUID and content digest are preserved.
    fn move_index_to_root(&mut self, name: String) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let new_self = rt()
            .spawn(None, async move {
                new_self.move_index_to_root(&name).await?;
                Ok(new_self)
            })?
            .infer_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    /// Add NULL columns with only ArrowSchema.
    #[pyo3(signature = (schema, *, commit_message = None))]
    fn add_columns_with_schema(
        &mut self,
        schema: PyArrowType<ArrowSchema>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let arrow_schema: &ArrowSchema = &schema.0;
        let transform = NewColumnTransform::AllNulls(Arc::new(arrow_schema.clone()));

        let mut new_self = self.ds.as_ref().clone();
        let props = commit_message
            .map(|message| HashMap::from([(LANCE_COMMIT_MESSAGE_KEY.to_string(), message)]));
        let new_self = rt()
            .spawn(None, async move {
                new_self
                    .add_columns_with_transaction_properties(transform, None, None, props)
                    .await?;
                Ok(new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (index_name,partition_id, with_vector=false))]
    fn read_index_partition(
        &self,
        index_name: String,
        partition_id: usize,
        with_vector: bool,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let stream = rt()
            .block_on(
                None,
                self.ds
                    .read_index_partition(&index_name, partition_id, with_vector),
            )?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        let reader = Box::new(LanceReader::from_stream(DatasetRecordBatchStream::new(
            stream,
        )));
        Ok(PyArrowType(reader))
    }

    #[pyo3(signature = (column, distance_threshold, *, memory_limit=None, max_concurrency=None))]
    fn find_duplicate_pairs(
        &self,
        py: Python<'_>,
        column: &str,
        distance_threshold: f32,
        memory_limit: Option<usize>,
        max_concurrency: Option<usize>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let mut options = lance::index::vector::dedup::DuplicatePairsOptions::default();
        if let Some(size) = memory_limit {
            options = options.with_memory_limit(size);
        }
        if let Some(concurrency) = max_concurrency {
            options = options.with_max_concurrency(concurrency);
        }
        let stream = rt()
            .block_on(
                Some(py),
                lance::index::vector::dedup::find_duplicate_pairs_with_options(
                    self.ds.clone(),
                    column,
                    distance_threshold,
                    options,
                ),
            )?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(PyArrowType(Box::new(LanceReader::from_stream(
            DatasetRecordBatchStream::new(stream),
        ))))
    }

    #[pyo3(signature = (column, segment_id, partition_id, distance_threshold, *, memory_limit=None, max_concurrency=None))]
    // Keep the binding aligned with the Python utility's keyword-only controls.
    #[allow(clippy::too_many_arguments)]
    fn find_duplicate_pairs_in_partition(
        &self,
        py: Python<'_>,
        column: &str,
        segment_id: &str,
        partition_id: usize,
        distance_threshold: f32,
        memory_limit: Option<usize>,
        max_concurrency: Option<usize>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let mut options = lance::index::vector::dedup::DuplicatePairsOptions::default();
        if let Some(size) = memory_limit {
            options = options.with_memory_limit(size);
        }
        if let Some(concurrency) = max_concurrency {
            options = options.with_max_concurrency(concurrency);
        }
        let segment_id = uuid::Uuid::parse_str(segment_id).map_err(|err| {
            PyValueError::new_err(format!("invalid segment_id '{segment_id}': {err}"))
        })?;
        let stream = rt()
            .block_on(
                Some(py),
                lance::index::vector::dedup::find_duplicate_pairs_in_partition_with_options(
                    self.ds.clone(),
                    column,
                    segment_id,
                    partition_id,
                    distance_threshold,
                    options,
                ),
            )?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(PyArrowType(Box::new(LanceReader::from_stream(
            DatasetRecordBatchStream::new(stream),
        ))))
    }

    #[pyo3(signature = (*, min_version=None, progress=None))]
    fn tracked_files(
        &self,
        min_version: Option<u64>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        use lance::dataset::files::{TrackedFilesOptions, TrackedFilesProgress};

        let progress_cb: Option<Box<dyn Fn(TrackedFilesProgress) + Send + Sync>> =
            if let Some(cb) = progress {
                if !cb.is_callable() {
                    return Err(PyValueError::new_err("progress must be callable"));
                }
                let cb = cb.clone().unbind();
                Some(Box::new(move |p: TrackedFilesProgress| {
                    attach_callback(|py| {
                        let total: Option<usize> = p.manifests_total;
                        match cb.call1(py, (p.manifests_processed, total)) {
                            Ok(_) => (),
                            Err(e) => {
                                log::error!("Error in tracked_files progress callback: {}", e);
                            }
                        }
                    });
                }))
            } else {
                None
            };

        let options = TrackedFilesOptions {
            min_version,
            progress: progress_cb,
        };
        let stream = rt().block_on(None, self.ds.tracked_files_with_options(options))?;
        let reader = Box::new(LanceReader::from_stream(DatasetRecordBatchStream::new(
            stream,
        )));
        Ok(PyArrowType(reader))
    }

    fn all_files(&self) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let stream = rt().block_on(None, self.ds.all_files())?;
        let reader = Box::new(LanceReader::from_stream(DatasetRecordBatchStream::new(
            stream,
        )));
        Ok(PyArrowType(reader))
    }

    #[pyo3(signature = (keys, *, commit_message = None))]
    fn delete_config_keys(
        &mut self,
        keys: Vec<String>,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        let delete_updates: HashMap<String, Option<String>> =
            keys.into_iter().map(|k| (k, None)).collect();
        rt().block_on(None, async {
            let mut builder = new_self.update_config(delete_updates);
            if let Some(message) = commit_message {
                builder = builder.with_transaction_properties(HashMap::from([(
                    LANCE_COMMIT_MESSAGE_KEY.to_string(),
                    message,
                )]));
            }
            builder.await
        })?
        .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = ())]
    fn config(&self) -> HashMap<String, String> {
        self.ds.config().clone()
    }

    // Unified metadata APIs

    #[pyo3(signature = ())]
    fn get_table_metadata(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let new_self = self.ds.as_ref().clone();

        let table_metadata = new_self.metadata().clone();

        self.ds = Arc::new(new_self);

        let dict = PyDict::new(py);
        for (k, v) in table_metadata {
            dict.set_item(k, v)?;
        }
        Ok(dict.into())
    }

    #[pyo3(signature = ())]
    fn metadata(&self) -> HashMap<String, String> {
        self.ds.metadata().clone()
    }

    #[pyo3(signature = (values, *, replace = false, commit_message = None))]
    fn update_metadata(
        &mut self,
        values: HashMap<String, Option<String>>,
        replace: bool,
        commit_message: Option<String>,
    ) -> PyResult<HashMap<String, String>> {
        let mut new_self = self.ds.as_ref().clone();
        let result = rt()
            .block_on(None, async {
                let mut builder = new_self.update_metadata(values);
                if replace {
                    builder = builder.replace();
                }
                if let Some(message) = commit_message {
                    builder = builder.with_transaction_properties(HashMap::from([(
                        LANCE_COMMIT_MESSAGE_KEY.to_string(),
                        message,
                    )]));
                }
                builder.await
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(result)
    }

    fn inline_deletions(&mut self) -> PyResult<usize> {
        let mut new_self = self.ds.as_ref().clone();
        let changed = rt()
            .block_on(None, new_self.inline_deletions())?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(changed)
    }

    fn start_tracking_index_minor_versions(&mut self) -> PyResult<()> {
        let mut new_self = self.ds.as_ref().clone();
        rt().block_on(None, new_self.start_tracking_index_minor_versions())?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (values, *, replace = false, commit_message = None))]
    fn update_config(
        &mut self,
        values: HashMap<String, Option<String>>,
        replace: bool,
        commit_message: Option<String>,
    ) -> PyResult<HashMap<String, String>> {
        let mut new_self = self.ds.as_ref().clone();
        let new_config = rt()
            .block_on(None, async {
                let mut builder = new_self.update_config(values);
                if replace {
                    builder = builder.replace();
                }
                if let Some(message) = commit_message {
                    builder = builder.with_transaction_properties(HashMap::from([(
                        LANCE_COMMIT_MESSAGE_KEY.to_string(),
                        message,
                    )]));
                }
                builder.await
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(new_config)
    }

    #[pyo3(signature = (values, *, replace = false, commit_message = None))]
    fn update_schema_metadata(
        &mut self,
        values: HashMap<String, Option<String>>,
        replace: bool,
        commit_message: Option<String>,
    ) -> PyResult<HashMap<String, String>> {
        let mut new_self = self.ds.as_ref().clone();
        let result = rt()
            .block_on(None, async {
                let mut builder = new_self.update_schema_metadata(values);
                if replace {
                    builder = builder.replace();
                }
                if let Some(message) = commit_message {
                    builder = builder.with_transaction_properties(HashMap::from([(
                        LANCE_COMMIT_MESSAGE_KEY.to_string(),
                        message,
                    )]));
                }
                builder.await
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(result)
    }

    fn schema_metadata(&self) -> PyResult<HashMap<String, String>> {
        Ok(self.ds.schema().metadata.clone())
    }

    #[pyo3(signature = (field_updates, *, replace = false, commit_message = None))]
    fn update_field_metadata(
        &mut self,
        field_updates: HashMap<u32, HashMap<String, Option<String>>>,
        replace: bool,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let ds_clone = self.ds.as_ref().clone();
        let new_self = rt()
            .block_on(None, async move {
                let mut new_self = ds_clone;
                let mut builder = new_self.update_field_metadata();
                for (field_id, metadata_updates) in field_updates {
                    let converted_updates: Vec<(String, Option<String>)> =
                        metadata_updates.into_iter().collect();
                    if replace {
                        builder = builder.replace(field_id as i32, converted_updates)?;
                    } else {
                        builder = builder.update(field_id as i32, converted_updates)?;
                    }
                }
                if let Some(message) = commit_message {
                    builder = builder.with_transaction_properties(HashMap::from([(
                        LANCE_COMMIT_MESSAGE_KEY.to_string(),
                        message,
                    )]));
                }
                builder.await?;
                Ok(new_self)
            })?
            .map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (field_updates, *, replace = false, commit_message = None))]
    fn update_field_metadata_by_path(
        &mut self,
        field_updates: HashMap<String, HashMap<String, Option<String>>>,
        replace: bool,
        commit_message: Option<String>,
    ) -> PyResult<()> {
        let ds_clone = self.ds.as_ref().clone();
        let new_self = rt()
            .block_on(None, async move {
                let mut new_self = ds_clone;
                let mut builder = new_self.update_field_metadata();
                for (field_path, metadata_updates) in field_updates {
                    let converted_updates: Vec<(String, Option<String>)> =
                        metadata_updates.into_iter().collect();
                    if replace {
                        builder = builder.replace(field_path.as_str(), converted_updates)?;
                    } else {
                        builder = builder.update(field_path.as_str(), converted_updates)?;
                    }
                }
                if let Some(message) = commit_message {
                    builder = builder.with_transaction_properties(HashMap::from([(
                        LANCE_COMMIT_MESSAGE_KEY.to_string(),
                        message,
                    )]));
                }
                builder.await?;
                Ok(new_self)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = Arc::new(new_self);
        Ok(())
    }

    #[pyo3(signature = (index_name))]
    fn get_ivf_model(
        &self,
        py: Python<'_>,
        index_name: &str,
    ) -> PyResult<Py<crate::indices::PyIvfModel>> {
        use crate::indices::PyIvfModel;
        let ivf_model = crate::rt().block_on(Some(py), async {
            use lance::index::DatasetIndexInternalExt;
            use lance_index::metrics::NoOpMetricsCollector;

            // Load index metadata and find the requested index
            let idx_metas = self.ds.load_indices().await.infer_error()?;
            let idx_meta = idx_metas
                .iter()
                .find(|idx| idx.name == index_name)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("Index \"{}\" not found", index_name))
                })?;

            if idx_meta.fields.is_empty() {
                return Err(PyValueError::new_err("Index has no fields"));
            }

            // A nested column is only found by its full path, not its leaf name.
            let column = self
                .ds
                .schema()
                .field_path(idx_meta.fields[0])
                .map_err(|_| PyValueError::new_err("Failed to resolve index field"))?;

            let vindex = self
                .ds
                .open_vector_index(&column, &idx_meta.uuid, &NoOpMetricsCollector)
                .await
                .infer_error()?;

            Ok::<lance_index::vector::ivf::storage::IvfModel, pyo3::PyErr>(
                vindex.ivf_model().clone(),
            )
        })??;

        Py::new(py, PyIvfModel { inner: ivf_model })
    }

    /// Read the transaction by specific version
    ///
    /// Returns None if the transaction file does not exist.
    #[pyo3(signature = (version))]
    fn read_transaction(&self, version: u64) -> PyResult<Option<PyLance<Transaction>>> {
        let transaction = rt()
            .block_on(None, self.ds.read_transaction_by_version(version))?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        Ok(transaction.map(PyLance))
    }

    #[pyo3(signature = (recent_transactions=10))]
    fn get_transactions(
        &self,
        recent_transactions: usize,
    ) -> PyResult<Vec<Option<PyLance<Transaction>>>> {
        let transactions = rt()
            .block_on(None, self.ds.get_transactions(recent_transactions))?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;

        Ok(transactions.into_iter().map(|t| t.map(PyLance)).collect())
    }

    #[pyo3(signature=(sql))]
    fn sql(&self, sql: String) -> PyResult<SqlQueryBuilder> {
        let builder = self.ds.sql(&sql);
        Ok(SqlQueryBuilder::new(builder))
    }

    #[pyo3(signature=())]
    fn describe_indices(&self, py: Python<'_>) -> PyResult<Vec<PyIndexDescription>> {
        let new_self = self.ds.as_ref().clone();
        let indices = rt()
            .block_on(Some(py), new_self.describe_indices(None))?
            .infer_error()?;
        indices
            .into_iter()
            .map(|desc| PyIndexDescription::new(py, desc.as_ref(), self.ds.as_ref()))
            .collect()
    }

    /// Read-only inventory of the dataset's index artifacts for one version.
    ///
    /// `version=None` reads the current committed snapshot; otherwise the
    /// committed version `version` is read without checking it out. The result
    /// is a dict matching the Rust `IndexArtifacts` serde JSON (schema
    /// version 1). The listing reads manifest metadata only: it never writes,
    /// pins objects, changes GC/retention or prewarms caches.
    #[pyo3(signature = (version = None))]
    fn index_artifacts(&self, version: Option<u64>) -> PyResult<PyJson> {
        let artifacts = rt()
            .block_on(None, self.ds.index_artifacts(version))?
            .infer_error()?;
        let json = serde_json::to_string(&artifacts).map_err(|err| {
            PyRuntimeError::new_err(format!("failed to serialize index artifacts: {err}"))
        })?;
        Ok(PyJson(json))
    }

    /// Read-only diff of index artifacts between two committed versions.
    ///
    /// Returns a dict matching the Rust `IndexArtifactDiff` serde JSON (schema
    /// version 1): `added`, `changed` (with `change_kind`), `removed`,
    /// `unchanged`, `group_changes`, `warnings` and `prewarm_plan`. The diff is
    /// advisory: it never writes, pins objects or prewarms caches. `from_version`
    /// may equal or exceed `to_version`; a missing or unreachable baseline
    /// degrades to a full listing with a warning.
    #[pyo3(signature = (from_version, to_version))]
    fn index_artifact_diff(&self, from_version: u64, to_version: u64) -> PyResult<PyJson> {
        let diff = rt()
            .block_on(None, self.ds.index_artifact_diff(from_version, to_version))?
            .infer_error()?;
        let json = serde_json::to_string(&diff).map_err(|err| {
            PyRuntimeError::new_err(format!("failed to serialize index artifact diff: {err}"))
        })?;
        Ok(PyJson(json))
    }

    /// Create a delta builder to explore changes between dataset versions.
    #[pyo3(signature=())]
    fn delta(&self) -> PyResult<DatasetDeltaBuilder> {
        let ds = self.ds.as_ref().clone();
        let builder = ds.delta();
        Ok(DatasetDeltaBuilder::new(builder))
    }

    /// Initialize MemWAL on this dataset.
    ///
    /// Must be called once before any `mem_wal_writer()` calls. Append-only
    /// tables may omit primary-key metadata; primary keys are only required
    /// for primary-key lookup and last-write-wins deduplication workflows.
    ///
    /// At most one sharding mode may be selected: bucket sharding
    /// (`bucket_column` + `num_buckets`), identity sharding (`identity_column`),
    /// or `unsharded`. With none selected, shards are managed manually.
    ///
    /// Any writer-configuration keyword arguments are recorded as the default
    /// `ShardWriter` configuration for the MemWAL index.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(
        *,
        maintained_indexes=None,
        bucket_column=None,
        num_buckets=None,
        identity_column=None,
        unsharded=false,
        durable_write=None,
        max_wal_buffer_size=None,
        max_wal_flush_interval_ms=None,
        max_memtable_size=None,
        max_memtable_rows=None,
        max_memtable_batches=None,
        max_unflushed_memtable_bytes=None,
        manifest_scan_batch_size=None,
        backpressure_log_interval_ms=None,
        stats_log_interval_ms=None,
        hnsw_params=None,
    ))]
    fn initialize_mem_wal(
        &mut self,
        py: Python<'_>,
        maintained_indexes: Option<Vec<String>>,
        bucket_column: Option<String>,
        num_buckets: Option<u32>,
        identity_column: Option<String>,
        unsharded: bool,
        durable_write: Option<bool>,
        max_wal_buffer_size: Option<usize>,
        max_wal_flush_interval_ms: Option<u64>,
        max_memtable_size: Option<usize>,
        max_memtable_rows: Option<usize>,
        max_memtable_batches: Option<usize>,
        max_unflushed_memtable_bytes: Option<usize>,
        manifest_scan_batch_size: Option<usize>,
        backpressure_log_interval_ms: Option<u64>,
        stats_log_interval_ms: Option<u64>,
        hnsw_params: Option<HashMap<String, HashMap<String, u32>>>,
    ) -> PyResult<()> {
        use lance::dataset::mem_wal::DatasetMemWalExt;

        let bucket = match (bucket_column.as_deref(), num_buckets) {
            (Some(_), Some(_)) => true,
            (None, None) => false,
            _ => {
                return Err(PyValueError::new_err(
                    "bucket sharding requires both `bucket_column` and `num_buckets`",
                ));
            }
        };
        let modes = [bucket, identity_column.is_some(), unsharded]
            .into_iter()
            .filter(|&m| m)
            .count();
        if modes > 1 {
            return Err(PyValueError::new_err(
                "at most one of bucket sharding, `identity_column`, or `unsharded` may be set",
            ));
        }

        let options = writer_options_from_kwargs(
            durable_write,
            max_wal_buffer_size,
            max_wal_flush_interval_ms,
            max_memtable_size,
            max_memtable_rows,
            max_memtable_batches,
            max_unflushed_memtable_bytes,
            manifest_scan_batch_size,
            backpressure_log_interval_ms,
            stats_log_interval_ms,
            hnsw_params,
        )?;

        let mut ds = Arc::clone(&self.ds);
        let new_ds = rt()
            .block_on(Some(py), async move {
                let dataset = Arc::make_mut(&mut ds);
                let mut builder = dataset.initialize_mem_wal();
                if let (Some(column), Some(n)) = (bucket_column, num_buckets) {
                    builder = builder.bucket_sharding(column, n);
                } else if let Some(column) = identity_column {
                    builder = builder.identity_sharding(column);
                } else if unsharded {
                    builder = builder.unsharded();
                }
                // Flattening `None` to an empty list here would ask for no
                // index at all rather than every one.
                if let Some(maintained_indexes) = maintained_indexes {
                    builder = builder.maintained_indexes(maintained_indexes);
                }
                if options != WriterOptions::default() {
                    builder = builder.writer_defaults(options.with_builtin_defaults());
                }
                builder.execute().await?;
                Ok::<Arc<LanceDataset>, lance_core::Error>(ds)
            })?
            .io_or_commit_conflict_error()?;
        self.ds = new_ds;
        Ok(())
    }

    /// Return the MemWAL index details for this dataset, or `None` if MemWAL
    /// has not been initialized.
    ///
    /// The returned dict has `num_shards`, `maintained_indexes`,
    /// `maintain_all_indexes`, `writer_config_defaults`, `sharding_specs`, and
    /// `dir_id`.
    ///
    /// `maintain_all_indexes` is what distinguishes maintaining every index
    /// the table has from maintaining none: both leave `maintained_indexes`
    /// empty.
    fn mem_wal_shard_snapshots(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<crate::mem_wal::PyShardSnapshot>> {
        use lance::dataset::mem_wal::DatasetMemWalExt;

        let ds = self.ds.clone();
        let snapshots = rt()
            .block_on(Some(py), async move { ds.mem_wal_shard_snapshots().await })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(snapshots
            .into_iter()
            .map(|inner| crate::mem_wal::PyShardSnapshot { inner })
            .collect())
    }

    fn mem_wal_index_details<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        use lance::dataset::mem_wal::DatasetMemWalExt;

        let ds = self.ds.clone();
        let details = rt()
            .block_on(Some(py), async move { ds.mem_wal_index_details().await })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        let Some(details) = details else {
            return Ok(None);
        };

        let dict = PyDict::new(py);
        dict.set_item("num_shards", details.num_shards)?;
        dict.set_item("maintained_indexes", details.maintained_indexes)?;
        dict.set_item("maintain_all_indexes", details.maintain_all_indexes)?;
        dict.set_item("writer_config_defaults", details.writer_config_defaults)?;
        dict.set_item("dir_id", details.dir_id)?;

        let specs = PyList::empty(py);
        for spec in &details.sharding_specs {
            let spec_dict = PyDict::new(py);
            spec_dict.set_item("spec_id", spec.spec_id)?;
            let fields = PyList::empty(py);
            for field in &spec.fields {
                let field_dict = PyDict::new(py);
                field_dict.set_item("field_id", &field.field_id)?;
                field_dict.set_item("source_ids", field.source_ids.clone())?;
                field_dict.set_item("transform", field.transform.clone())?;
                field_dict.set_item("expression", field.expression.clone())?;
                field_dict.set_item("result_type", &field.result_type)?;
                field_dict.set_item("parameters", field.parameters.clone())?;
                fields.append(field_dict)?;
            }
            spec_dict.set_item("fields", fields)?;
            specs.append(spec_dict)?;
        }
        dict.set_item("sharding_specs", specs)?;
        Ok(Some(dict))
    }

    /// Get a ShardWriter for the specified shard.
    ///
    /// `initialize_mem_wal()` must be called before using this method.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(
        shard_id,
        *,
        durable_write=None,
        max_wal_buffer_size=None,
        max_wal_flush_interval_ms=None,
        max_memtable_size=None,
        max_memtable_rows=None,
        max_memtable_batches=None,
        max_unflushed_memtable_bytes=None,
        manifest_scan_batch_size=None,
        backpressure_log_interval_ms=None,
        stats_log_interval_ms=None,
        hnsw_params=None,
    ))]
    fn mem_wal_writer(
        &self,
        py: Python<'_>,
        shard_id: String,
        durable_write: Option<bool>,
        max_wal_buffer_size: Option<usize>,
        max_wal_flush_interval_ms: Option<u64>,
        max_memtable_size: Option<usize>,
        max_memtable_rows: Option<usize>,
        max_memtable_batches: Option<usize>,
        max_unflushed_memtable_bytes: Option<usize>,
        manifest_scan_batch_size: Option<usize>,
        backpressure_log_interval_ms: Option<u64>,
        stats_log_interval_ms: Option<u64>,
        hnsw_params: Option<HashMap<String, HashMap<String, u32>>>,
    ) -> PyResult<crate::mem_wal::PyShardWriter> {
        let uuid = uuid::Uuid::parse_str(&shard_id)
            .map_err(|e| PyValueError::new_err(format!("Invalid shard_id UUID: {}", e)))?;

        let options = writer_options_from_kwargs(
            durable_write,
            max_wal_buffer_size,
            max_wal_flush_interval_ms,
            max_memtable_size,
            max_memtable_rows,
            max_memtable_batches,
            max_unflushed_memtable_bytes,
            manifest_scan_batch_size,
            backpressure_log_interval_ms,
            stats_log_interval_ms,
            hnsw_params,
        )?;
        let ds = self.ds.clone();
        let writer = rt()
            .block_on(Some(py), async move {
                ds.mem_wal_writer_builder(uuid)
                    .with_options(options)
                    .open()
                    .await
            })?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;

        Ok(crate::mem_wal::PyShardWriter::new(
            writer,
            uuid,
            self.ds.clone(),
        ))
    }

    /// Perform pairwise hamming distance clustering on a partition of an IVF_FLAT index.
    ///
    /// This function loads a specific partition from every segment of an IVF_FLAT
    /// index on a hash column, computes pairwise hamming distances between all
    /// hashes in the combined partition, filters by threshold, and clusters the
    /// results using union-find.
    ///
    /// Parameters
    /// ----------
    /// index_name : str
    ///     Name of the IVF_FLAT index on the hash column
    /// partition_id : int
    ///     The partition ID within the IVF_FLAT index
    /// hamming_threshold : int
    ///     Maximum hamming distance to consider as similar
    /// index_segments : list of str, optional
    ///     If specified, only these physical index segment UUIDs of the named
    ///     logical index contribute rows. Defaults to all segments.
    ///
    /// Returns
    /// -------
    /// pyarrow.RecordBatchReader
    ///     A reader yielding batches with columns:
    ///     - 'representative': uint64 - The representative row ID for each cluster
    ///     - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    #[pyo3(signature = (index_name, partition_id, hamming_threshold, index_segments=None))]
    fn hamming_clustering_for_ivf_partition(
        &self,
        py: Python<'_>,
        index_name: &str,
        partition_id: usize,
        hamming_threshold: u32,
        index_segments: Option<Vec<String>>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        use lance::index::vector::hamming::{
            hamming_clustering_for_ivf_partition, hamming_clustering_for_ivf_partition_segments,
        };

        let segment_ids = parse_index_segment_ids(index_segments)?;
        let ds = self.ds.as_ref();
        let reader = rt()
            .block_on(Some(py), async {
                match segment_ids.as_deref() {
                    Some(segment_ids) => {
                        hamming_clustering_for_ivf_partition_segments(
                            ds,
                            index_name,
                            segment_ids,
                            partition_id,
                            hamming_threshold,
                        )
                        .await
                    }
                    None => {
                        hamming_clustering_for_ivf_partition(
                            ds,
                            index_name,
                            partition_id,
                            hamming_threshold,
                        )
                        .await
                    }
                }
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(PyArrowType(reader))
    }

    /// Get partition information for an IVF_FLAT index.
    ///
    /// Partition sizes are aggregated across all segments of the logical index
    /// unless a subset is selected via ``index_segments``.
    ///
    /// Parameters
    /// ----------
    /// index_name : str
    ///     Name of the IVF_FLAT index
    /// index_segments : list of str, optional
    ///     If specified, only these physical index segment UUIDs of the named
    ///     logical index contribute to the sizes. Defaults to all segments.
    ///
    /// Returns
    /// -------
    /// List[dict]
    ///     List of partition info dicts with 'partition_id' and 'size'
    #[pyo3(signature = (index_name, index_segments=None))]
    fn get_ivf_partition_info(
        &self,
        py: Python<'_>,
        index_name: &str,
        index_segments: Option<Vec<String>>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        use lance::index::vector::hamming::{
            get_ivf_partition_info, get_ivf_partition_info_segments,
        };

        let segment_ids = parse_index_segment_ids(index_segments)?;
        let ds = self.ds.as_ref();
        let result = rt()
            .block_on(Some(py), async {
                match segment_ids.as_deref() {
                    Some(segment_ids) => {
                        get_ivf_partition_info_segments(ds, index_name, segment_ids).await
                    }
                    None => get_ivf_partition_info(ds, index_name).await,
                }
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        let partitions: PyResult<Vec<_>> = result
            .iter()
            .map(|p| {
                let dict = PyDict::new(py);
                dict.set_item("partition_id", p.partition_id)?;
                dict.set_item("size", p.size)?;
                Ok(dict.into())
            })
            .collect();

        partitions
    }

    /// Perform pairwise hamming distance clustering on sampled rows from a dataset.
    ///
    /// This function samples N rows randomly from the dataset, extracts hashes,
    /// computes pairwise hamming distances, and clusters the results.
    /// It's useful for benchmarking and testing without requiring an IVF index.
    ///
    /// Parameters
    /// ----------
    /// column : str
    ///     Name of the hash column (must be FixedSizeList<UInt8, N> where N is
    ///     a positive multiple of 8 bytes)
    /// sample_size : int, optional
    ///     Number of rows to sample (if None or >= total rows, uses all rows)
    /// hamming_threshold : int
    ///     Maximum hamming distance to consider as similar
    ///
    /// Returns
    /// -------
    /// pyarrow.RecordBatchReader
    ///     A reader yielding batches with columns:
    ///     - 'representative': uint64 - The representative row ID for each cluster
    ///     - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    #[pyo3(signature = (column, sample_size, hamming_threshold))]
    fn hamming_clustering_for_sample(
        &self,
        py: Python<'_>,
        column: &str,
        sample_size: Option<usize>,
        hamming_threshold: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        use lance::index::vector::hamming::hamming_clustering_for_sample;

        let ds = self.ds.as_ref();
        let reader = rt()
            .block_on(
                Some(py),
                hamming_clustering_for_sample(ds, column, sample_size, hamming_threshold),
            )?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(PyArrowType(reader))
    }

    /// Perform pairwise hamming distance clustering on a contiguous range of rows from a fragment.
    ///
    /// This function reads a contiguous range of rows from a specific fragment,
    /// extracts hashes, computes pairwise hamming distances, and clusters the results.
    /// Unlike sampling, this reads sequential rows which is useful for distributed
    /// processing where each worker handles a specific range of a fragment.
    ///
    /// Parameters
    /// ----------
    /// column : str
    ///     Name of the hash column (must be FixedSizeList<UInt8, N> where N is
    ///     a positive multiple of 8 bytes)
    /// fragment_id : int
    ///     The fragment ID to read from
    /// start_row : int
    ///     The starting row offset within the fragment
    /// num_rows : int
    ///     Number of rows to read from the start position
    /// hamming_threshold : int
    ///     Maximum hamming distance to consider as similar
    ///
    /// Returns
    /// -------
    /// pyarrow.RecordBatchReader
    ///     A reader yielding batches with columns:
    ///     - 'representative': uint64 - The representative row ID for each cluster
    ///     - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    #[pyo3(signature = (column, fragment_id, start_row, num_rows, hamming_threshold))]
    fn hamming_clustering_for_range(
        &self,
        py: Python<'_>,
        column: &str,
        fragment_id: usize,
        start_row: usize,
        num_rows: usize,
        hamming_threshold: u32,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        use lance::index::vector::hamming::hamming_clustering_for_range;

        let ds = self.ds.as_ref();
        let reader = rt()
            .block_on(
                Some(py),
                hamming_clustering_for_range(
                    ds,
                    column,
                    fragment_id,
                    start_row,
                    num_rows,
                    hamming_threshold,
                ),
            )?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(PyArrowType(reader))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum IndexProgressEventType {
    Start,
    Progress,
    Complete,
}

impl IndexProgressEventType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Progress => "progress",
            Self::Complete => "complete",
        }
    }
}

#[derive(Debug)]
struct IndexProgressEvent {
    event: IndexProgressEventType,
    stage: String,
    completed: Option<u64>,
    total: Option<u64>,
    unit: String,
    memory: Option<MemorySnapshot>,
    /// Signaled once the callback has returned without raising, for a producer
    /// that must not continue before then.
    ack: Option<oneshot::Sender<()>>,
}

#[derive(Debug, Default)]
struct ActiveIndexProgressStage {
    stage: Option<String>,
    completed: Option<u64>,
    total: Option<u64>,
    unit: String,
}

#[derive(Debug)]
struct PyIndexBuildProgress {
    sender: SyncSender<IndexProgressEvent>,
    /// Wakes the dispatching thread, which otherwise drains the queue only
    /// every `SIGNAL_CHECK_INTERVAL`.
    wake: Notify,
    active_stage: Mutex<ActiveIndexProgressStage>,
}

impl PyIndexBuildProgress {
    fn new(sender: SyncSender<IndexProgressEvent>) -> Self {
        Self {
            sender,
            wake: Notify::new(),
            active_stage: Mutex::new(ActiveIndexProgressStage::default()),
        }
    }

    /// Send a lifecycle event (start/complete), waiting while the queue is full.
    ///
    /// The queue is drained by the thread that also polls the build future,
    /// so a blocking send made from that future would wait on itself forever
    /// once progress events fill the queue. Yielding instead lets the
    /// dispatcher run and make room.
    async fn send_event(&self, mut event: IndexProgressEvent) -> lance::Result<()> {
        loop {
            match self.sender.try_send(event) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    event = returned;
                    self.wake.notify_one();
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(Error::invalid_input(
                        "Index progress callback receiver disconnected".to_string(),
                    ));
                }
            }
        }
    }

    fn try_send_progress_event(&self, event: IndexProgressEvent) -> lance::Result<()> {
        match self.sender.try_send(event) {
            Ok(()) | Err(TrySendError::Full(_)) => Ok(()),
            Err(TrySendError::Disconnected(_)) => Err(Error::invalid_input(
                "Index progress callback receiver disconnected".to_string(),
            )),
        }
    }
}

#[async_trait]
impl IndexBuildProgress for PyIndexBuildProgress {
    fn wants_memory_snapshots(&self) -> bool {
        true
    }

    async fn stage_start(&self, stage: &str, total: Option<u64>, unit: &str) -> lance::Result<()> {
        self.stage_start_with_memory(stage, total, unit, None).await
    }

    async fn stage_progress(&self, stage: &str, completed: u64) -> lance::Result<()> {
        self.stage_progress_with_memory(stage, completed, None)
            .await
    }

    async fn stage_complete(&self, stage: &str) -> lance::Result<()> {
        self.stage_complete_with_memory(stage, None).await
    }

    async fn stage_start_with_memory(
        &self,
        stage: &str,
        total: Option<u64>,
        unit: &str,
        memory: Option<MemorySnapshot>,
    ) -> lance::Result<()> {
        {
            let mut active_stage = self.active_stage.lock().unwrap();
            *active_stage = ActiveIndexProgressStage {
                stage: Some(stage.to_string()),
                completed: Some(0),
                total,
                unit: unit.to_string(),
            };
        }

        // Waiting for the callback means a callback that raises aborts the
        // build at this stage, before it can finish or commit, however fast
        // the remaining work would be.
        let (ack, acked) = oneshot::channel();
        self.send_event(IndexProgressEvent {
            event: IndexProgressEventType::Start,
            stage: stage.to_string(),
            completed: Some(0),
            total,
            unit: unit.to_string(),
            memory,
            ack: Some(ack),
        })
        .await?;
        self.wake.notify_one();
        acked.await.map_err(|_| {
            Error::invalid_input(format!(
                "Index progress callback did not acknowledge the start of stage '{stage}'"
            ))
        })
    }

    async fn stage_progress_with_memory(
        &self,
        stage: &str,
        completed: u64,
        memory: Option<MemorySnapshot>,
    ) -> lance::Result<()> {
        let event = {
            let mut active_stage = self.active_stage.lock().unwrap();
            if active_stage.stage.is_none() {
                active_stage.stage = Some(stage.to_string());
            }
            active_stage.completed = Some(completed);
            IndexProgressEvent {
                event: IndexProgressEventType::Progress,
                stage: stage.to_string(),
                completed: Some(completed),
                total: active_stage.total,
                unit: active_stage.unit.clone(),
                memory,
                ack: None,
            }
        };

        self.try_send_progress_event(event)
    }

    async fn stage_complete_with_memory(
        &self,
        stage: &str,
        memory: Option<MemorySnapshot>,
    ) -> lance::Result<()> {
        let event = {
            let mut active_stage = self.active_stage.lock().unwrap();
            let completed = active_stage.completed.or(active_stage.total);
            let total = active_stage.total;
            let unit = active_stage.unit.clone();
            *active_stage = ActiveIndexProgressStage::default();
            IndexProgressEvent {
                event: IndexProgressEventType::Complete,
                stage: stage.to_string(),
                completed,
                total,
                unit,
                memory,
                ack: None,
            }
        };

        self.send_event(event).await
    }
}

struct IndexProgressDispatcher {
    callback: Py<PyAny>,
    index_progress_cls: Py<PyAny>,
    memory_snapshot_cls: Py<PyAny>,
    receiver: Receiver<IndexProgressEvent>,
}

impl IndexProgressDispatcher {
    fn new(
        py: Python<'_>,
        callback: Py<PyAny>,
        receiver: Receiver<IndexProgressEvent>,
    ) -> PyResult<Self> {
        let progress_module = py.import("lance.progress")?;
        let index_progress_cls = progress_module.getattr("IndexProgress")?.unbind();
        let memory_snapshot_cls = progress_module.getattr("MemorySnapshot")?.unbind();
        Ok(Self {
            callback,
            index_progress_cls,
            memory_snapshot_cls,
            receiver,
        })
    }

    fn drain(&mut self) -> PyResult<()> {
        while let Ok(mut event) = self.receiver.try_recv() {
            let is_complete = event.event == IndexProgressEventType::Complete;
            // Dropped unsent when the callback raises, which fails the waiting
            // producer instead of releasing it.
            let ack = event.ack.take();
            if let Err(err) = self.dispatch(event) {
                if is_complete {
                    // Complete events are purely informational — the stage's work
                    // is already done. Propagating a callback error here would
                    // abort the operation after the real work has succeeded.
                    log::warn!(
                        "Ignoring progress callback error on stage-complete event: {}",
                        err
                    );
                } else {
                    return Err(err);
                }
            } else if let Some(ack) = ack {
                // A closed ack means the producer was dropped and waits no more.
                ack.send(()).ok();
            }
        }
        Ok(())
    }

    fn dispatch(&self, event: IndexProgressEvent) -> PyResult<()> {
        Python::attach(|py| {
            let memory = match event.memory {
                Some(memory) => self.memory_snapshot_cls.call1(
                    py,
                    (
                        memory.rss_bytes,
                        memory.cgroup_bytes,
                        memory.cgroup_limit_bytes,
                        memory.peak_bytes,
                    ),
                )?,
                None => py.None(),
            };
            let progress = self.index_progress_cls.call1(
                py,
                (
                    event.event.as_str(),
                    event.stage,
                    event.completed,
                    event.total,
                    event.unit,
                    memory,
                ),
            )?;
            self.callback.call1(py, (progress,))?;
            Ok(())
        })
    }
}

struct IndexProgressHandler {
    progress: Arc<PyIndexBuildProgress>,
    dispatcher: IndexProgressDispatcher,
}

fn parse_explicit_ref(reference: Bound<PyAny>) -> PyResult<Ref> {
    if is_version_number(&reference)? {
        Ok(extract_version_number(&reference)?.into())
    } else if let Ok(tag_name) = reference.cast::<PyString>() {
        let tag: &str = &tag_name.to_string_lossy();
        Ok(tag.into())
    } else if let Ok(tuple) = reference.cast::<PyTuple>() {
        if tuple.len() == 2 {
            let (branch_name, version_number) =
                tuple.extract::<(Option<String>, Option<Bound<PyAny>>)>()?;
            let version_number = version_number
                .map(|v| extract_version_number(&v))
                .transpose()?;
            Ok((branch_name.as_deref(), version_number).into())
        } else {
            Err(PyValueError::new_err(
                "Version tuple should be Tuple[Optional[str], Optional[int]]",
            ))
        }
    } else {
        Err(PyValueError::new_err(
            "Version must be an int, a str or a (int, str) tuple.",
        ))
    }
}

impl Dataset {
    fn transform_ref(&self, reference: Option<Bound<PyAny>>) -> PyResult<Ref> {
        if let Some(reference) = reference {
            parse_explicit_ref(reference)
        } else {
            Ok(Ref::Version(
                self.ds.manifest.branch.clone(),
                Some(self.ds.version_id()),
            ))
        }
    }

    fn _checkout_version(&self, version: impl Into<Ref> + std::marker::Send) -> PyResult<Self> {
        let ds = rt()
            .block_on(None, self.ds.checkout_version(version))?
            .map_err(|err| match err {
                lance::Error::NotFound { .. } => PyValueError::new_err(err.to_string()),
                _ => PyIOError::new_err(err.to_string()),
            })?;

        Ok(Self {
            uri: ds.uri().to_string(),
            ds: Arc::new(ds),
        })
    }

    fn list_version_refs(&self) -> PyResult<Vec<VersionRef>> {
        rt().block_on(None, self.ds.version_refs())?.infer_error()
    }

    fn list_tags(&self) -> PyResult<HashMap<String, TagContents>> {
        rt().block_on(None, self.ds.tags().list())?.infer_error()
    }

    fn list_tags_ordered(&self, order: Option<&str>) -> PyResult<Vec<(String, TagContents)>> {
        let ordering = match order {
            Some("asc") => Some(std::cmp::Ordering::Less),
            Some("desc") => Some(std::cmp::Ordering::Greater),
            Some(invalid_order) => {
                return Err(PyValueError::new_err(format!(
                    "Invalid sort order '{}'. Valid values are: asc, desc",
                    invalid_order
                )));
            }
            None => None,
        };
        rt().block_on(None, async {
            self.ds.tags().list_tags_ordered(ordering).await
        })?
        .infer_error()
    }

    pub(crate) fn make_scan_stats_callback(
        callback: Bound<'_, PyAny>,
    ) -> PyResult<ExecutionStatsCallback> {
        if !callback.is_callable() {
            return Err(PyValueError::new_err("Callback must be callable"));
        }

        let callback = callback.unbind();

        Ok(Arc::new(move |stats| {
            attach_callback(|py| {
                let stats = ScanStatistics::from_lance(stats);
                match callback.call1(py, (stats,)) {
                    Ok(_) => (),
                    Err(e) => {
                        // Don't fail scan if callback fails
                        error!("Error in scan stats callback: {}", e);
                    }
                }
            });
        }))
    }

    fn make_index_progress_handler(
        py: Python<'_>,
        callback: Py<PyAny>,
    ) -> PyResult<IndexProgressHandler> {
        if !callback.bind(py).is_callable() {
            return Err(PyValueError::new_err("Progress callback must be callable"));
        }

        let (sender, receiver) = mpsc::sync_channel(INDEX_PROGRESS_QUEUE_SIZE);
        let progress = Arc::new(PyIndexBuildProgress::new(sender));
        let dispatcher = IndexProgressDispatcher::new(py, callback, receiver)?;
        Ok(IndexProgressHandler {
            progress,
            dispatcher,
        })
    }

    fn make_index_progress_handler_from_kwargs(
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<IndexProgressHandler>> {
        let Some(kwargs) = kwargs else {
            return Ok(None);
        };

        let Some(callback) = get_dict_opt::<Py<PyAny>>(kwargs, "progress_callback")? else {
            return Ok(None);
        };

        Self::make_index_progress_handler(kwargs.py(), callback).map(Some)
    }

    fn run_index_future<F>(
        future: F,
        progress_handler: Option<&mut IndexProgressHandler>,
    ) -> PyResult<F::Output>
    where
        F: std::future::Future + Send,
        F::Output: Send,
    {
        if let Some(progress_handler) = progress_handler {
            rt().block_on_pumping(None, future, &progress_handler.progress.wake, || {
                progress_handler.dispatcher.drain()
            })
        } else {
            rt().block_on(None, future)
        }
    }
}

/// Extract `value`, raising `ValueError` naming `key` instead of
/// `OverflowError` when an integer is out of range for the target type
/// (e.g. a negative value for an unsigned option).
pub(crate) fn extract_in_range<'py, T: FromPyObjectOwned<'py>>(
    key: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<T> {
    value.extract::<T>().map_err(|err| {
        let err: PyErr = err.into();
        if err.is_instance_of::<PyOverflowError>(value.py()) {
            PyValueError::new_err(format!("{key} is out of range: {value}"))
        } else {
            err
        }
    })
}

// Gets a value from the dictionary and attempts to extract it to
// the desired type.  If the value is None then it treats it as if
// it were never present in the dictionary.  If the value is not
// None it will try and parse it and parsing failures will be
// returned (e.g. a parsing failure is not considered `None`)
fn get_dict_opt<'py, D: FromPyObjectOwned<'py>>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<D>> {
    let value = dict.get_item(key)?;
    value
        .and_then(|v| {
            if v.is_none() {
                None
            } else {
                Some(extract_in_range::<D>(key, &v))
            }
        })
        .transpose()
}

/// How `create_index(..., column_group_id=...)` decides ownership.
#[derive(Clone, Copy, Debug)]
enum IndexOwnerArg {
    /// Omitted: automatic ownership (root/global for a root build; the single
    /// covering group for a base-pinned build).
    Auto,
    /// Explicitly root/global (`column_group_id=None`).
    Global,
    /// Explicitly owned by one column group.
    Group(u32),
}

fn parse_index_owner_arg(column_group_id: Option<&Bound<'_, PyAny>>) -> PyResult<IndexOwnerArg> {
    let Some(value) = column_group_id else {
        return Ok(IndexOwnerArg::Auto);
    };
    if value.is_none() {
        return Ok(IndexOwnerArg::Global);
    }
    // The Python wrapper maps an explicit `column_group_id=None` to the
    // internal `"global"` marker so that omitting the argument (automatic
    // ownership) and passing `None` (forced root/global ownership) stay
    // distinguishable across the PyO3 boundary.
    if let Ok(marker) = value.extract::<String>() {
        return match marker.as_str() {
            "global" => Ok(IndexOwnerArg::Global),
            "auto" => Ok(IndexOwnerArg::Auto),
            other => Err(PyValueError::new_err(format!(
                "column_group_id must be an unsigned integer, None to force root/global \
                 ownership, or omitted for automatic ownership; got {other:?}"
            ))),
        };
    }
    let group_id: u32 = extract_in_range("column_group_id", value)?;
    Ok(IndexOwnerArg::Group(group_id))
}

/// Convert a normalized regroup mapping into the Rust request.
fn regroup_request_from_python(request: &Bound<'_, PyAny>) -> PyResult<RegroupColumnGroupsRequest> {
    if request.is_none() {
        return Err(PyValueError::new_err(
            "regroup_column_groups requires an explicit RegroupColumnGroupsRequest; automatic \
             regrouping was removed. Pass which existing groups take part (`source_groups`) and \
             how their fields are partitioned (`groups`), for example \
             RegroupColumnGroupsRequest(source_groups=[g], groups=[RegroupGroup(...)])",
        ));
    }
    let dict = request.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "regroup request must be a mapping with `source_groups` and `groups`; the Python \
             wrapper normalizes RegroupColumnGroupsRequest and RegroupGroup objects to mappings",
        )
    })?;
    let source_groups = get_dict_opt::<Vec<u32>>(dict, "source_groups")?
        .ok_or_else(|| PyValueError::new_err("regroup request must include `source_groups`"))?;
    let groups_obj = dict
        .get_item("groups")?
        .ok_or_else(|| PyValueError::new_err("regroup request must include `groups`"))?;
    let mut groups = Vec::new();
    for item in groups_obj.try_iter()? {
        let item = item?;
        let group = item.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(
                "each regroup group must be a mapping; the Python wrapper normalizes \
                 RegroupGroup objects to mappings",
            )
        })?;
        for (key, _) in group.iter() {
            let key: String = key.extract()?;
            if ![
                "columns",
                "retain",
                "name",
                "version",
                "base_id",
                "clear_base",
            ]
            .contains(&key.as_str())
            {
                return Err(PyValueError::new_err(format!(
                    "regroup group has unknown field `{key}`; expected columns, retain, name, \
                     version, base_id, clear_base"
                )));
            }
        }
        let columns = get_dict_opt::<Vec<String>>(group, "columns")?
            .ok_or_else(|| PyValueError::new_err("each regroup group must include `columns`"))?;
        let retain = get_dict_opt::<u32>(group, "retain")?;
        let name = get_dict_opt::<String>(group, "name")?;
        let version = get_dict_opt::<String>(group, "version")?;
        let base_id = get_dict_opt::<u32>(group, "base_id")?;
        let clear_base = get_dict_opt::<bool>(group, "clear_base")?.unwrap_or(false);
        groups.push(RegroupGroup {
            columns,
            retain,
            name,
            version,
            base_id,
            clear_base,
        });
    }
    Ok(RegroupColumnGroupsRequest {
        source_groups,
        groups,
    })
}

fn prepare_vector_index_params(
    index_type: &str,
    column_type: &DataType,
    storage_options: Option<HashMap<String, String>>,
    kwargs: Option<&Bound<PyDict>>,
) -> PyResult<Box<dyn IndexParams>> {
    let mut m_type = MetricType::L2;
    let mut ivf_params = IvfBuildParams::default();
    let mut hnsw_params = HnswBuildParams::default();
    let mut pq_params = PQBuildParams::default();
    let mut sq_params = SQBuildParams::default();
    let mut rq_params = RQBuildParams::default();
    let mut index_file_version = IndexFileVersion::V3;
    let mut skip_transpose = false;

    if let Some(kwargs) = kwargs {
        // Parse metric type
        if let Some(mt) = kwargs.get_item("metric_type")? {
            m_type = MetricType::try_from(mt.to_string().to_lowercase().as_str())
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }

        // Parse sample rate
        if let Some(sample_rate) = kwargs.get_item("sample_rate")? {
            let sample_rate: usize = extract_in_range("sample_rate", &sample_rate)?;
            ivf_params.sample_rate = sample_rate;
            pq_params.sample_rate = sample_rate;
            sq_params.sample_rate = sample_rate;
        }
        if let Some(rate) = kwargs.get_item("sq_sample_rate")?
            && !rate.is_none()
        {
            if !matches!(index_type, "IVF_SQ" | "IVF_HNSW_SQ") {
                return Err(PyValueError::new_err(
                    "sq_sample_rate requires an IVF_SQ or IVF_HNSW_SQ index",
                ));
            }
            if rate.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("sq_sample_rate must be an integer"));
            }
            sq_params.sample_rate = extract_in_range("sq_sample_rate", &rate)?;
            if sq_params.sample_rate == 0 {
                return Err(PyValueError::new_err("sq_sample_rate must be positive"));
            }
        }

        if let Some(max_iters) = kwargs.get_item("max_iters")? {
            let max_iters: usize = extract_in_range("max_iters", &max_iters)?;
            ivf_params.max_iters = max_iters;
            pq_params.max_iters = max_iters;
        }

        if let Some(streaming_sample_rate) = kwargs.get_item("streaming_sample_rate")? {
            ivf_params.streaming_sample_rate = Some(extract_in_range(
                "streaming_sample_rate",
                &streaming_sample_rate,
            )?);
        }
        if let Some(streaming_coreset_rate) = kwargs.get_item("streaming_coreset_rate")? {
            ivf_params.streaming_coreset_rate = Some(extract_in_range(
                "streaming_coreset_rate",
                &streaming_coreset_rate,
            )?);
        }
        if let Some(streaming_refine_passes) = kwargs.get_item("streaming_refine_passes")? {
            ivf_params.streaming_refine_passes =
                extract_in_range("streaming_refine_passes", &streaming_refine_passes)?;
        }
        if let Some(kmeans_algorithm) = kwargs.get_item("kmeans_algorithm")? {
            let kmeans_algorithm: String = kmeans_algorithm.extract()?;
            let kmeans_algorithm = match kmeans_algorithm.to_lowercase().as_str() {
                "emeans" => KMeansAlgorithm::EMeans(EMeansParams::default()),
                "lloyd" => KMeansAlgorithm::Lloyd,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "kmeans_algorithm must be 'emeans' or 'lloyd', got '{kmeans_algorithm}'"
                    )));
                }
            };
            ivf_params.kmeans_algorithm = kmeans_algorithm.clone();
            pq_params.kmeans_algorithm = kmeans_algorithm;
        }

        // Parse IVF params
        if let Some(n) = kwargs.get_item("num_partitions")? {
            ivf_params.num_partitions = Some(extract_in_range("num_partitions", &n)?)
        };

        if let Some(n) = kwargs.get_item("target_partition_size")? {
            ivf_params.target_partition_size = Some(extract_in_range("target_partition_size", &n)?)
        };

        if let Some(n) = kwargs.get_item("shuffle_partition_concurrency")? {
            ivf_params.shuffle_partition_concurrency =
                extract_in_range("shuffle_partition_concurrency", &n)?
        };

        if let Some(c) = kwargs.get_item("ivf_centroids")? {
            let batch = RecordBatch::from_pyarrow_bound(&c)?;
            if "_ivf_centroids" != batch.schema().field(0).name() {
                return Err(PyValueError::new_err(
                    "Expected '_ivf_centroids' as the first column name.",
                ));
            }

            let centroid_type = match column_type {
                DataType::List(field)
                    if matches!(field.data_type(), DataType::FixedSizeList(_, _)) =>
                {
                    field.data_type()
                }
                _ => column_type,
            };

            // It's important that the centroids are the same data type
            // as the vectors that will be indexed. Int8 vectors are the
            // exception: their centroids are Float32.
            let centroid_type = match centroid_type {
                DataType::FixedSizeList(field, dim) if field.data_type() == &DataType::Int8 => {
                    let field = field.as_ref().clone().with_data_type(DataType::Float32);
                    DataType::FixedSizeList(Arc::new(field), *dim)
                }
                centroid_type => centroid_type.clone(),
            };
            let mut centroids: Arc<dyn Array> = batch.column(0).clone();
            if centroids.data_type() != &centroid_type {
                centroids =
                    cast_with_options(centroids.as_ref(), &centroid_type, &Default::default())
                        .map_err(|e| {
                            PyValueError::new_err(format!(
                                "Failed to cast centroids to vector type: {}",
                                e
                            ))
                        })?;
            }
            let centroids = as_fixed_size_list_array(centroids.as_ref());

            ivf_params.centroids = Some(Arc::new(centroids.clone()))
        };

        if let Some(f) = kwargs.get_item("precomputed_partitions_file")? {
            ivf_params.precomputed_partitions_file = Some(f.to_string());
        };

        ivf_params.precomputed_partition_artifact_uri =
            get_dict_opt(kwargs, "precomputed_partition_artifact_uri")?;
        if ivf_params.precomputed_partition_artifact_uri.is_some() {
            ivf_params.retrain = get_dict_opt(kwargs, "retrain")?.unwrap_or_default();
        }

        if let Some(storage_options) = storage_options {
            ivf_params.storage_options = Some(storage_options);
        }

        match (
            kwargs.get_item("precomputed_shuffle_buffers")?,
            kwargs.get_item("precomputed_shuffle_buffers_path")?,
        ) {
            (Some(l), Some(p)) => {
                let path = Path::parse(p.to_string()).map_err(|e| {
                    PyValueError::new_err(format!(
                        "Failed to parse precomputed_shuffle_buffers_path: {}",
                        e
                    ))
                })?;
                let list = l.cast::<PyList>()?.iter().map(|f| f.to_string()).collect();
                ivf_params.precomputed_shuffle_buffers = Some((path, list));
            }
            (None, None) => {}
            _ => {
                return Err(PyValueError::new_err(
                    "precomputed_shuffle_buffers and precomputed_shuffle_buffers_path must be specified together.",
                ));
            }
        }

        // Parse HNSW params
        if let Some(max_level) = kwargs.get_item("max_level")? {
            hnsw_params.max_level = extract_in_range("max_level", &max_level)?;
        }

        if let Some(m) = kwargs.get_item("m")? {
            hnsw_params.m = extract_in_range("m", &m)?;
        }

        if let Some(ef_c) = kwargs.get_item("ef_construction")? {
            hnsw_params.ef_construction = extract_in_range("ef_construction", &ef_c)?;
        }

        // Parse PQ/RQ params
        if let Some(n) = kwargs.get_item("num_bits")? {
            let num_bits: u8 = extract_in_range("num_bits", &n)?;
            pq_params.num_bits = num_bits as usize;
            rq_params.num_bits = num_bits;
        };

        if let Some(n) = kwargs.get_item("num_sub_vectors")? {
            pq_params.num_sub_vectors = extract_in_range("num_sub_vectors", &n)?
        };

        if let Some(c) = kwargs.get_item("pq_codebook")? {
            let batch = RecordBatch::from_pyarrow_bound(&c)?;
            if "_pq_codebook" != batch.schema().field(0).name() {
                return Err(PyValueError::new_err(
                    "Expected '_pq_codebook' as the first column name.",
                ));
            }
            let codebook = as_fixed_size_list_array(batch.column(0));
            pq_params.codebook = Some(codebook.values().clone())
        };

        if let Some(r) = kwargs.get_item("rabitq_model")? {
            let json: String = r.extract()?;
            let meta: RabitQuantizationMetadata = serde_json::from_str(&json)
                .map_err(|e| PyValueError::new_err(format!("Invalid rabitq_model JSON: {e}")))?;
            rq_params.rotation = Some(meta);
        };

        if let Some(version) = kwargs.get_item("index_file_version")? {
            let version: String = version.extract()?;
            index_file_version = IndexFileVersion::try_from(&version)
                .map_err(|e| PyValueError::new_err(format!("Invalid index_file_version: {e}")))?;
        }

        if let Some(value) = kwargs.get_item("skip_transpose")? {
            skip_transpose = value.extract()?;
        }

        if let Some(value) = kwargs.get_item("merge_write_pipeline_depth")? {
            ivf_params.merge_write_pipeline_depth =
                extract_in_range("merge_write_pipeline_depth", &value)?;
        }
    }

    let mut params = match index_type {
        "IVF_FLAT" => Ok(Box::new(VectorIndexParams::with_ivf_flat_params(
            m_type, ivf_params,
        ))),

        "IVF_PQ" => Ok(Box::new(VectorIndexParams::with_ivf_pq_params(
            m_type, ivf_params, pq_params,
        ))),

        "IVF_SQ" => Ok(Box::new(VectorIndexParams::with_ivf_sq_params(
            m_type, ivf_params, sq_params,
        ))),

        "IVF_RQ" => Ok(Box::new(VectorIndexParams::with_ivf_rq_params(
            m_type, ivf_params, rq_params,
        ))),

        "IVF_HNSW_FLAT" => Ok(Box::new(VectorIndexParams::ivf_hnsw(
            m_type,
            ivf_params,
            hnsw_params,
        ))),

        "IVF_HNSW_PQ" => Ok(Box::new(VectorIndexParams::with_ivf_hnsw_pq_params(
            m_type,
            ivf_params,
            hnsw_params,
            pq_params,
        ))),

        "IVF_HNSW_SQ" => Ok(Box::new(VectorIndexParams::with_ivf_hnsw_sq_params(
            m_type,
            ivf_params,
            hnsw_params,
            sq_params,
        ))),

        "IVF_HNSW_RQ" => Ok(Box::new(VectorIndexParams::with_ivf_hnsw_rq_params(
            m_type,
            ivf_params,
            hnsw_params,
            rq_params,
        ))),

        _ => Err(PyValueError::new_err(format!(
            "Index type '{index_type}' is not supported."
        ))),
    }?;
    params.version(index_file_version);
    params.skip_transpose(skip_transpose);
    if let Some(kwargs) = kwargs
        && let Some(acc) = kwargs.get_item("accelerator")?
    {
        params
            .runtime_hints
            .insert("lancedb.accelerator".to_string(), acc.to_string());
    }
    Ok(params)
}

fn parse_missing_row_policy(missing_row_policy: &str) -> PyResult<MissingRowPolicy> {
    match missing_row_policy {
        "ignore" => Ok(MissingRowPolicy::Ignore),
        "error" => Ok(MissingRowPolicy::Error),
        value => Err(PyValueError::new_err(format!(
            "missing_row_policy must be one of 'ignore' or 'error', got '{value}'"
        ))),
    }
}

fn parse_column_group_write_mode(mode: &str) -> PyResult<ColumnGroupWriteMode> {
    match mode {
        "new_generation" => Ok(ColumnGroupWriteMode::NewGeneration),
        "append" => Ok(ColumnGroupWriteMode::Append),
        "ensure" => Ok(ColumnGroupWriteMode::Ensure),
        other => Err(PyValueError::new_err(format!(
            "unknown column group mode `{other}`; expected new_generation, append, or ensure"
        ))),
    }
}

fn build_take_projection(
    schema: &lance_core::datatypes::Schema,
    columns: Option<Vec<String>>,
    columns_with_transform: Option<Vec<(String, String)>>,
) -> PyResult<ProjectionRequest> {
    match (columns, columns_with_transform) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "Cannot specify both columns and columns_with_transform",
        )),
        (Some(columns), None) => ProjectionRequest::try_from_columns(columns, schema)
            .map_err(|err| PyValueError::new_err(err.to_string())),
        (None, Some(sql_exprs)) => Ok(ProjectionRequest::from_sql(sql_exprs)),
        (None, None) => Ok(ProjectionRequest::from_schema(schema.clone())),
    }
}

fn execute_take_builder<'py>(
    py: Python<'py>,
    builder: TakeBuilder,
    missing_row_policy: MissingRowPolicy,
) -> PyResult<Bound<'py, PyAny>> {
    let result = rt().block_on(Some(py), builder.execute())?;
    // Default takes keep their historical OSError; the opt-in strict
    // policy reports invalid input, including missing rows, as ValueError.
    // A deleted row in an output that needs one row per address fails the
    // take with NotSupported, which strict mode also reports as missing.
    let batch = match missing_row_policy {
        MissingRowPolicy::Ignore => {
            result.map_err(|err: lance::Error| PyIOError::new_err(err.to_string()))?
        }
        MissingRowPolicy::Error => match result {
            Err(err @ lance::Error::NotSupported { .. }) => {
                return Err(PyValueError::new_err(err.to_string()));
            }
            result => result.infer_error()?,
        },
    };

    batch.to_pyarrow(py)
}

fn column_group_spec(
    group_name: String,
    group_version: String,
    mode: &str,
    columns: Option<Vec<String>>,
    base_id: Option<u32>,
) -> PyResult<ColumnGroupSpec> {
    Ok(ColumnGroupSpec {
        key: ColumnGroupKey {
            name: group_name,
            version: group_version,
        },
        mode: parse_column_group_write_mode(mode)?,
        columns: columns.unwrap_or_default(),
        base_id,
    })
}

fn column_group_specs_from_python(specs: &Bound<'_, PyAny>) -> PyResult<Vec<ColumnGroupSpec>> {
    let mut result = Vec::new();
    for item in specs.try_iter()? {
        let item = item?;
        let dict = item.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(
                "group_specs entries must be mappings (or ColumnGroupSpec objects, \
                 which the Python wrapper normalizes to mappings)",
            )
        })?;
        let name = get_dict_opt::<String>(dict, "name")?
            .ok_or_else(|| PyValueError::new_err("each column group spec must include `name`"))?;
        let version = get_dict_opt::<String>(dict, "version")?.ok_or_else(|| {
            PyValueError::new_err("each column group spec must include `version`")
        })?;
        let mode = get_dict_opt::<String>(dict, "mode")?.unwrap_or_else(|| "ensure".to_string());
        let columns = get_dict_opt::<Vec<String>>(dict, "columns")?.ok_or_else(|| {
            PyValueError::new_err("each column group spec must include `columns`")
        })?;
        let base_id = get_dict_opt::<u32>(dict, "base_id")?;
        result.push(ColumnGroupSpec {
            key: ColumnGroupKey { name, version },
            mode: parse_column_group_write_mode(&mode)?,
            columns,
            base_id,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::time::{Duration, Instant};

    use pyo3::types::{PyCFunction, PyDictMethods};

    use crate::executor::SIGNAL_CHECK_INTERVAL;

    /// Builds a handler that passes `callback` each event as converted by the
    /// `progress_cls` expression, with memory readings converted to tuples.
    fn progress_handler(callback: Bound<'_, PyAny>, progress_cls: &CStr) -> IndexProgressHandler {
        let py = callback.py();
        let eval = |expr| py.eval(expr, None, None).unwrap().unbind();
        let (sender, receiver) = mpsc::sync_channel(INDEX_PROGRESS_QUEUE_SIZE);
        IndexProgressHandler {
            progress: Arc::new(PyIndexBuildProgress::new(sender)),
            dispatcher: IndexProgressDispatcher {
                callback: callback.unbind(),
                index_progress_cls: eval(progress_cls),
                // Constructors require all fields, including absent readings. The
                // dispatcher must convert the payload, never read process memory.
                memory_snapshot_cls: eval(
                    c"lambda rss, cgroup, limit, peak: (rss, cgroup, limit, peak)",
                ),
                receiver,
            },
        }
    }

    /// Builds a progress handler whose callback records each event as an
    /// `event:stage` tag and raises on `fail_on_tag`.
    fn recording_progress_handler(
        fail_on_tag: Option<&'static str>,
    ) -> (IndexProgressHandler, Arc<Mutex<Vec<String>>>) {
        Python::initialize();
        let tags = Arc::new(Mutex::new(Vec::new()));
        let recorded = tags.clone();
        let handler = Python::attach(|py| {
            let record = PyCFunction::new_closure(py, None, None, move |args, _| {
                let tag: String = args.get_item(0)?.extract()?;
                let fail = fail_on_tag == Some(tag.as_str());
                recorded.lock().unwrap().push(tag);
                if fail {
                    return Err(PyRuntimeError::new_err("progress callback failed"));
                }
                Ok(())
            })
            .unwrap();
            progress_handler(
                record.into_any(),
                c"lambda event, stage, completed, total, unit, memory: f'{event}:{stage}'",
            )
        });
        (handler, tags)
    }

    /// A build future that overfills the progress queue and then completes a
    /// stage must not block: the thread polling it is the one that drains the
    /// queue, so a blocking send there would wait on itself forever.
    #[test]
    fn test_index_progress_complete_after_queue_overflow() {
        let (finished_tx, finished_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut handler, tags) = recording_progress_handler(None);
            let progress = handler.progress.clone();
            let result = Dataset::run_index_future(
                async {
                    progress
                        .stage_start("merge_partitions", None, "partitions")
                        .await?;
                    for completed in 0..2 * INDEX_PROGRESS_QUEUE_SIZE as u64 {
                        progress
                            .stage_progress("merge_partitions", completed)
                            .await?;
                    }
                    progress.stage_complete("merge_partitions").await
                },
                Some(&mut handler),
            );
            finished_tx.send((result.map(|r| r.is_ok()), tags)).unwrap();
        });
        let (result, tags) = finished_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("index build deadlocked after the progress queue overflowed");
        assert!(matches!(result, Ok(true)));
        assert_eq!(
            tags.lock().unwrap().last().map(String::as_str),
            Some("complete:merge_partitions")
        );
    }

    #[test]
    fn test_index_progress_queue_preserves_snapshots() {
        let snapshots = [
            None,
            Some(MemorySnapshot {
                rss_bytes: Some(123),
                cgroup_bytes: None,
                cgroup_limit_bytes: Some(789),
                peak_bytes: None,
            }),
            Some(MemorySnapshot {
                rss_bytes: None,
                cgroup_bytes: Some(456),
                cgroup_limit_bytes: None,
                peak_bytes: Some(999),
            }),
        ];
        Python::initialize();
        let (received, mut handler) = Python::attach(|py| {
            let received = PyList::empty(py);
            let handler = progress_handler(
                received.getattr("append").unwrap(),
                c"lambda event, stage, completed, total, unit, memory: (event, stage, completed, total, unit, memory)",
            );
            (received.unbind(), handler)
        });
        let progress = handler.progress.clone();
        assert!(progress.wants_memory_snapshots());
        // Each start waits for its callback, so events are drained while the
        // stages run.
        Dataset::run_index_future(
            async {
                for memory in snapshots {
                    progress
                        .stage_start_with_memory("shuffle", Some(4), "rows", memory)
                        .await?;
                    progress
                        .stage_progress_with_memory("shuffle", 2, memory)
                        .await?;
                    progress
                        .stage_complete_with_memory("shuffle", memory)
                        .await?;
                }
                Ok::<_, lance::Error>(())
            },
            Some(&mut handler),
        )
        .unwrap()
        .unwrap();

        Python::attach(|py| {
            type Readings = (Option<u64>, Option<u64>, Option<u64>, Option<u64>);
            type Event = (
                String,
                String,
                Option<u64>,
                Option<u64>,
                String,
                Option<Readings>,
            );
            let events: Vec<Event> = received.bind(py).extract().unwrap();
            let expected: Vec<Event> = snapshots
                .into_iter()
                .flat_map(|memory| {
                    let memory = memory.map(|memory| {
                        (
                            memory.rss_bytes,
                            memory.cgroup_bytes,
                            memory.cgroup_limit_bytes,
                            memory.peak_bytes,
                        )
                    });
                    [("start", 0), ("progress", 2), ("complete", 2)].map(|(event, completed)| {
                        (
                            event.to_string(),
                            "shuffle".to_string(),
                            Some(completed),
                            Some(4),
                            "rows".to_string(),
                            memory,
                        )
                    })
                })
                .collect();
            assert_eq!(events, expected);
        });
    }

    /// The build continues past a stage start only after the callback has
    /// returned, so a callback that raises on it stops the build there.
    #[test]
    fn test_index_progress_start_callback_error_aborts_build() {
        let (mut handler, tags) = recording_progress_handler(Some("start:train"));
        let progress = handler.progress.clone();
        let mut delivered_when_continuing = Vec::new();
        let result = Dataset::run_index_future(
            async {
                for stage in ["load", "train", "write"] {
                    progress.stage_start(stage, None, "rows").await?;
                    delivered_when_continuing.push(tags.lock().unwrap().len());
                }
                Ok::<_, lance::Error>(())
            },
            Some(&mut handler),
        );

        assert_eq!(delivered_when_continuing, [1]);
        assert_eq!(*tags.lock().unwrap(), ["start:load", "start:train"]);
        let err = result.unwrap_err();
        Python::attach(|py| {
            assert!(err.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(err.value(py).to_string(), "progress callback failed");
        });
    }

    /// A `progress` event queued in the poll that finishes the build is only
    /// delivered after it, so a callback raising on it leaves the result as is.
    #[test]
    fn test_index_progress_late_callback_error_keeps_result() {
        for output in [Ok(42), Err("commit failed")] {
            let (mut handler, tags) = recording_progress_handler(Some("progress:train"));
            let progress = handler.progress.clone();
            let result = Dataset::run_index_future(
                async move {
                    progress.stage_progress("train", 1).await.unwrap();
                    output
                },
                Some(&mut handler),
            )
            .unwrap();
            assert_eq!(*tags.lock().unwrap(), ["progress:train"]);
            assert_eq!(result, output);
        }
    }

    /// A stage start wakes the dispatcher, so the build does not wait up to
    /// `SIGNAL_CHECK_INTERVAL` at every stage.
    #[test]
    fn test_index_progress_start_wakes_dispatcher() {
        const STAGES: u32 = 20;
        let (mut handler, tags) = recording_progress_handler(None);
        let progress = handler.progress.clone();
        let started = Instant::now();
        Dataset::run_index_future(
            async {
                for _ in 0..STAGES {
                    progress.stage_start("stage", None, "rows").await?;
                }
                Ok::<_, lance::Error>(())
            },
            Some(&mut handler),
        )
        .unwrap()
        .unwrap();

        let elapsed = started.elapsed();
        assert_eq!(tags.lock().unwrap().len(), STAGES as usize);
        assert!(
            elapsed < SIGNAL_CHECK_INTERVAL * STAGES / 2,
            "{STAGES} stage starts took {elapsed:?}"
        );
    }

    #[test]
    fn test_read_params_are_parsed_into_native_file_reader_options() {
        Python::initialize();
        let options = Python::attach(|py| {
            let read_params = PyDict::new(py);
            read_params
                .set_item("cache_repetition_index", false)
                .unwrap();
            read_params.set_item("validate_on_decode", true).unwrap();
            file_reader_options_from_read_params(Some(&read_params)).unwrap()
        });

        assert!(!options.decoder_config.cache_repetition_index);
        assert!(options.decoder_config.validate_on_decode);
    }
}
