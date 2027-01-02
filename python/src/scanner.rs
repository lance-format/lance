// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Python scanner configuration and search filter bindings.

use std::collections::HashMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use arrow::compute::take;
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::*;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    RecordBatch, RecordBatchIterator, RecordBatchReader, StructArray, UInt64Array, make_array,
};
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType};
use futures::{FutureExt, Stream, StreamExt, TryStreamExt};
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::scanner::{
    AggregateSplitPlan, ColumnOrdering, ExecutionSummaryCounts, FragmentSlice, IndexSplitPolicy,
    LateMaterialization, MetadataExecutionError, MetadataRequest, PageRequest, PaginationError,
    PartialScanOptions, QueryFilter, QueryMetadata, RowAddrMask, RowAddrTreeMap, RowSetOps,
    SplitOptions, TrackTotalHits, scan_partial_state_with_options,
};
use lance_arrow::RecordBatchExt;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::query::Occur;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery, MatchQuery, MultiMatchQuery, Operator,
    PhraseQuery,
};
use lance_index::vector::{
    ApproxMode, DEFAULT_QUERY_PARALLELISM, ProbeParams, Query as VectorQuery, RqGraphScoring,
};
use lance_io::stream::{RecordBatchStream, reader_to_stream};
use lance_linalg::distance::MetricType;
use pyo3::exceptions::{
    PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::pyclass;
use pyo3::types::{PyBytes, PyDict};
use pyo3::{import_exception, intern};
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::oneshot;

use ::lance::dataset::scanner::Scanner as LanceScanner;

use crate::dataset::Dataset;
use crate::error::PythonErrorExt;
use crate::reader::LanceReader;
use crate::rt;
use crate::schema::logical_arrow_schema;
use crate::session::Session;
use crate::utils::PyLance;

import_exception!(pyarrow, ArrowInvalid);

type PyBatchReader = PyArrowType<Box<dyn RecordBatchReader + Send>>;

fn read_with_metadata(
    py: Python<'_>,
    scanner: Arc<LanceScanner>,
    request: MetadataRequest,
) -> PyResult<(PyBatchReader, QueryMetadata)> {
    let (schema, batches, metadata) = rt().spawn(Some(py), async move {
        let mut result = scanner
            .try_into_stream_with_metadata(request)
            .await
            .or_else(|error| match error {
                MetadataExecutionError::Execution(error) => Err(error).infer_error(),
                MetadataExecutionError::UnsupportedMetadata(_)
                | MetadataExecutionError::Pagination(PaginationError::Unsupported { .. }) => {
                    Err(PyNotImplementedError::new_err(error.to_string()))
                }
                _ => Err(PyValueError::new_err(error.to_string())),
            })?;
        let schema = result.schema();
        let batches: Vec<RecordBatch> = result.by_ref().try_collect().await.infer_error()?;
        let metadata = result
            .metadata()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .clone();
        Ok::<_, PyErr>((schema, batches, metadata))
    })??;
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Ok((PyArrowType(Box::new(reader)), metadata))
}

pub(crate) fn fragment_slices(slices: Vec<(u32, u64, u64)>) -> Vec<FragmentSlice> {
    slices
        .into_iter()
        .map(|(fragment_id, row_offset, row_count)| FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        })
        .collect()
}

fn index_split_policy(
    indexed_max_fragments: Option<u64>,
    unindexed_max_fragments: Option<u64>,
    unindexed_max_rows: Option<u64>,
    unindexed_max_bytes: Option<u64>,
) -> IndexSplitPolicy {
    let mut policy = IndexSplitPolicy::default();
    if let Some(limit) = indexed_max_fragments {
        policy = policy.with_indexed_max_fragments(limit);
    }
    if let Some(limit) = unindexed_max_fragments {
        policy = policy.with_unindexed_max_fragments(limit);
    }
    if let Some(limit) = unindexed_max_rows {
        policy = policy.with_unindexed_max_rows(limit);
    }
    if let Some(limit) = unindexed_max_bytes {
        policy = policy.with_unindexed_max_bytes(limit);
    }
    policy
}

fn split_tuples(splits: &[Vec<FragmentSlice>]) -> Vec<Vec<(u32, u64, u64)>> {
    splits
        .iter()
        .map(|split| {
            split
                .iter()
                .map(|slice| (slice.fragment_id, slice.row_offset, slice.row_count))
                .collect()
        })
        .collect()
}

#[pyclass(name = "_AggregateSplitPlan", module = "_lib", skip_from_py_object)]
pub(crate) struct PyAggregateSplitPlan {
    plan: Arc<AggregateSplitPlan>,
}

#[pymethods]
impl PyAggregateSplitPlan {
    #[getter]
    fn splits(&self) -> Vec<Vec<(u32, u64, u64)>> {
        split_tuples(self.plan.splits())
    }

    #[getter]
    fn partial_schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.plan.partial_schema().as_ref().to_pyarrow(py)
    }

    fn merge(
        &self,
        py: Python<'_>,
        partials: PyArrowType<ArrowArrayStreamReader>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let plan = self.plan.clone();
        let reader = rt()
            .spawn(Some(py), async move {
                // A final aggregate can keep polling its input while the output
                // reader is closing. Stop at the input boundary too, before
                // scheduling another blocking call into Python.
                let (cancel, cancelled) = oneshot::channel();
                let cancelled = cancelled.shared();
                let input = reader_to_stream(partials.0).take_until(cancelled.clone());
                plan.merge(input)
                    .map(|stream| LanceReader::from_stream_with_cancel(stream, (cancel, cancelled)))
            })?
            .infer_error()?;
        Ok(PyArrowType(Box::new(reader)))
    }
}

/// This will be wrapped by a python class to provide
/// additional functionality
#[pyclass(name = "_Scanner", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct Scanner {
    scanner: Arc<LanceScanner>,
}

impl Scanner {
    pub fn new(scanner: Arc<LanceScanner>) -> Self {
        Self { scanner }
    }

    pub(crate) async fn to_reader(&self) -> ::lance::Result<LanceReader> {
        LanceReader::try_new(self.scanner.clone()).await
    }
}

#[pyclass(name = "ScanStatistics", module = "_lib", get_all, skip_from_py_object)]
#[derive(Clone)]
/// Statistics about the scan.
pub struct ScanStatistics {
    /// Number of IO operations performed.  This may be slightly higher than
    /// the actual number due to coalesced I/O
    pub iops: usize,
    /// Number of requests made to the storage layer
    pub requests: usize,
    /// Number of bytes read from disk
    pub bytes_read: usize,
    /// Number of indices loaded
    pub indices_loaded: usize,
    /// Number of index partitions loaded
    pub parts_loaded: usize,
    /// Number of index comparisons performed
    pub index_comparisons: usize,
    /// Number of index cache page lookups that were served from memory
    pub index_cache_hits: usize,
    /// Number of index cache page lookups that had to load from storage
    pub index_cache_misses: usize,
    /// Additional metrics for more detailed statistics. These are subject to change in the future
    /// and should only be used for debugging purposes.
    pub all_counts: HashMap<String, usize>,
    /// Additional debugging timings in nanoseconds. Keys may change; nested and
    /// concurrent stages overlap and must not be summed as query wall time.
    pub all_times: HashMap<String, usize>,
}

impl ScanStatistics {
    pub fn from_lance(stats: &ExecutionSummaryCounts) -> Self {
        Self {
            iops: stats.iops,
            requests: stats.requests,
            bytes_read: stats.bytes_read,
            indices_loaded: stats.indices_loaded,
            parts_loaded: stats.parts_loaded,
            index_comparisons: stats.index_comparisons,
            index_cache_hits: stats.index_cache_hits(),
            index_cache_misses: stats.index_cache_misses(),
            all_counts: stats.all_counts.clone(),
            // Keep Python callbacks consistent with native execution summaries.
            all_times: stats.all_times.clone(),
        }
    }
}

#[pymethods]
impl ScanStatistics {
    fn __repr__(&self) -> String {
        format!(
            "ScanStatistics(iops={}, requests={}, bytes_read={}, indices_loaded={}, parts_loaded={}, index_comparisons={}, index_cache_hits={}, index_cache_misses={}, all_counts={:?}, all_times={:?})",
            self.iops,
            self.requests,
            self.bytes_read,
            self.indices_loaded,
            self.parts_loaded,
            self.index_comparisons,
            self.index_cache_hits,
            self.index_cache_misses,
            self.all_counts,
            self.all_times
        )
    }
}

#[pymethods]
impl Scanner {
    #[getter(schema)]
    fn schema<'py>(self_: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let scanner = self_.scanner.clone();
        let schema = rt()
            .spawn(Some(self_.py()), async move { scanner.schema().await })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let logical_schema = logical_arrow_schema(schema.as_ref());
        logical_schema.to_pyarrow(self_.py())
    }

    #[pyo3(signature = (*, verbose = false))]
    fn explain_plan(self_: PyRef<'_, Self>, verbose: bool) -> PyResult<String> {
        let scanner = self_.scanner.clone();
        let res = rt()
            .spawn(Some(self_.py()), async move {
                scanner.explain_plan(verbose).await
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(res)
    }

    #[pyo3(signature = (*, count_rows = false))]
    fn analyze_plan(self_: PyRef<'_, Self>, count_rows: bool) -> PyResult<String> {
        let scanner = self_.scanner.clone();
        let res = rt()
            .spawn(Some(self_.py()), async move {
                if count_rows {
                    scanner.analyze_count_plan().await
                } else {
                    scanner.analyze_plan().await
                }
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(res)
    }

    fn count_rows(self_: PyRef<'_, Self>) -> PyResult<u64> {
        let scanner = self_.scanner.clone();
        rt().spawn(Some(self_.py()), async move { scanner.count_rows().await })?
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Clone this scan without limit, offset, and ordering.
    ///
    /// The clone reads the dataset version this scanner captured.
    fn without_pagination_and_ordering(&self) -> PyResult<Self> {
        let mut scanner = self.scanner.as_ref().clone();
        scanner.limit(None, None).infer_error()?;
        scanner.order_by(None).infer_error()?;
        Ok(Self::new(Arc::new(scanner)))
    }

    fn take_sorted_positions(
        self_: PyRef<'_, Self>,
        positions: Vec<u64>,
    ) -> PyResult<(Vec<PyArrowType<RecordBatch>>, u64)> {
        if !positions.is_sorted() {
            return Err(PyValueError::new_err("positions must be sorted"));
        }
        let scanner = self_.scanner.clone();
        let scan = async move {
            let stream = scanner
                .try_into_stream()
                .await
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            take_sorted_positions(stream, &positions)
                .await
                .map_err(|err| ArrowInvalid::new_err(err.to_string()))
        };
        let py = Some(self_.py());
        // Drive the scan from the caller thread when possible. A consumer task
        // on the runtime competes with the workers producing the batches.
        let (batches, matched) = match Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| rt().spawn(py, scan))
            }
            Ok(_) => rt().spawn(py, scan),
            Err(_) => rt().block_on(py, scan),
        }??;
        Ok((batches.into_iter().map(PyArrowType).collect(), matched))
    }

    fn _with_fragment_id(&self) -> PyResult<(Self, String)> {
        let mut scanner = self.clone();
        let name = Arc::make_mut(&mut scanner.scanner)
            .with_fragment_id()
            .infer_error()?;
        Ok((scanner, name))
    }

    /// Plan splits as `(fragment_id, row_offset, row_count)` slices.
    #[pyo3(signature = (
        max_rows=None, max_bytes=None, *,
        indexed_max_fragments=None, unindexed_max_fragments=None,
        unindexed_max_rows=None, unindexed_max_bytes=None,
    ))]
    fn plan_splits(
        self_: PyRef<'_, Self>,
        max_rows: Option<u64>,
        max_bytes: Option<u64>,
        indexed_max_fragments: Option<u64>,
        unindexed_max_fragments: Option<u64>,
        unindexed_max_rows: Option<u64>,
        unindexed_max_bytes: Option<u64>,
    ) -> PyResult<Vec<Vec<(u32, u64, u64)>>> {
        let scanner = self_.scanner.clone();
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        let policy = index_split_policy(
            indexed_max_fragments,
            unindexed_max_fragments,
            unindexed_max_rows,
            unindexed_max_bytes,
        );
        let splits = rt()
            .spawn(Some(self_.py()), async move {
                scanner.plan_splits_by_index(&options, &policy).await
            })?
            .infer_error()?;
        Ok(split_tuples(&splits))
    }

    #[pyo3(signature = (
        max_rows=None, max_bytes=None, *,
        indexed_max_fragments=None, unindexed_max_fragments=None,
        unindexed_max_rows=None, unindexed_max_bytes=None,
    ))]
    fn plan_aggregate_splits(
        self_: PyRef<'_, Self>,
        max_rows: Option<u64>,
        max_bytes: Option<u64>,
        indexed_max_fragments: Option<u64>,
        unindexed_max_fragments: Option<u64>,
        unindexed_max_rows: Option<u64>,
        unindexed_max_bytes: Option<u64>,
    ) -> PyResult<PyAggregateSplitPlan> {
        let scanner = self_.scanner.clone();
        let options = SplitOptions {
            max_rows,
            max_bytes,
        };
        let policy = index_split_policy(
            indexed_max_fragments,
            unindexed_max_fragments,
            unindexed_max_rows,
            unindexed_max_bytes,
        );
        let plan = rt()
            .spawn(Some(self_.py()), async move {
                scanner
                    .plan_aggregate_splits_by_index(&options, &policy)
                    .await
            })?
            .infer_error()?;
        Ok(PyAggregateSplitPlan {
            plan: Arc::new(plan),
        })
    }

    fn execute_aggregate_split(
        &self,
        py: Python<'_>,
        split: Vec<(u32, u64, u64)>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let scanner = self.scanner.clone();
        let reader = rt()
            .spawn(Some(py), async move {
                scanner
                    .execute_aggregate_split(&fragment_slices(split))
                    .await
                    .map(LanceReader::from_stream)
            })?
            .infer_error()?;
        Ok(PyArrowType(Box::new(reader)))
    }

    #[pyo3(signature = (page_size, page_token=None))]
    fn _read_page(
        &self,
        py: Python<'_>,
        page_size: usize,
        page_token: Option<String>,
    ) -> PyResult<(PyBatchReader, Option<String>)> {
        let page_size = NonZeroUsize::new(page_size)
            .ok_or_else(|| PyValueError::new_err("page_size must be positive"))?;
        let mut request = PageRequest::new(page_size);
        if let Some(token) = page_token {
            request = request.with_page_token(token);
        }
        let mut scanner = self.scanner.as_ref().clone();
        scanner.paginate(request);

        let (reader, metadata) = read_with_metadata(py, Arc::new(scanner), MetadataRequest::new())?;
        Ok((reader, metadata.next_page_token))
    }

    #[pyo3(signature = (up_to=None))]
    fn _read_with_total_hits(
        &self,
        py: Python<'_>,
        up_to: Option<NonZeroU64>,
    ) -> PyResult<(PyBatchReader, u64, &'static str)> {
        let mode = up_to.map_or(TrackTotalHits::Exact, TrackTotalHits::UpTo);
        let (reader, metadata) = read_with_metadata(
            py,
            self.scanner.clone(),
            MetadataRequest::new().track_total_hits(mode),
        )?;
        let hits = metadata.total_hits.ok_or_else(|| {
            PyRuntimeError::new_err("requested total_hits missing after end of stream")
        })?;
        Ok((reader, hits.value, hits.relation.as_str()))
    }

    /// Schema of `to_logical_blobs`. This plans the scan but does not start it.
    fn logical_blob_schema<'py>(self_: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let scanner = self_.scanner.clone();
        let schema = rt()
            .spawn(Some(self_.py()), async move {
                scanner
                    .try_into_logical_blob_stream()
                    .await
                    .map(|stream| stream.schema())
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        schema.to_pyarrow(self_.py())
    }

    /// Read this scan with its blobs as values that another dataset can be written from.
    fn to_logical_blobs(
        self_: PyRef<'_, Self>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let scanner = self_.scanner.clone();
        let reader = rt()
            .spawn(Some(self_.py()), async move {
                scanner
                    .try_into_logical_blob_stream()
                    .await
                    .map(LanceReader::from_stream)
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(PyArrowType(Box::new(reader)))
    }

    #[pyo3(signature = (output_limit=None))]
    fn to_pyarrow(
        self_: PyRef<'_, Self>,
        output_limit: Option<usize>,
    ) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
        let scanner = self_.scanner.clone();
        let reader = rt()
            .spawn(Some(self_.py()), async move {
                scanner
                    .try_into_stream_with_output_limit(output_limit)
                    .await
                    .map(LanceReader::from_stream)
            })?
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(PyArrowType(Box::new(reader)))
    }
}

async fn take_sorted_positions(
    mut stream: impl Stream<Item = ::lance::Result<RecordBatch>> + Unpin,
    mut positions: &[u64],
) -> Result<(Vec<RecordBatch>, u64), ArrowError> {
    let mut selected = Vec::new();
    let mut matched = 0;
    while let Some(batch) = stream.try_next().await? {
        let batch_end = matched + batch.num_rows() as u64;
        let count = positions.partition_point(|position| *position < batch_end);
        if count != 0 {
            let offsets =
                UInt64Array::from_iter_values(positions[..count].iter().map(|pos| pos - matched));
            let rows = take(&StructArray::from(batch.clone()), &offsets, None)?;
            selected.push(batch.try_new_from_struct_array(rows.as_struct().clone())?);
            positions = &positions[count..];
            if positions.is_empty() {
                return Ok((selected, batch_end));
            }
        }
        matched = batch_end;
    }
    Ok((selected, matched))
}

impl FromPyObject<'_, '_> for PyLance<ColumnOrdering> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let ascending: bool = ob.getattr("ascending")?.extract()?;
        let nulls_first: bool = ob.getattr("nulls_first")?.extract()?;
        let column_name: String = ob.getattr("column_name")?.extract()?;
        Ok(Self(ColumnOrdering {
            ascending,
            nulls_first,
            column_name,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&ColumnOrdering> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let cls = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceScanner")))
            .and_then(|cls| cls.getattr(intern!(py, "ColumnOrdering")))
            .expect("Failed to get RewrittenIndex class");

        let column_name = self.0.column_name.clone();
        let ascending = self.0.ascending;
        let nulls_first = self.0.nulls_first;
        cls.call1((column_name, ascending, nulls_first))
    }
}

/// Serialize row addresses into the payload the scanner's `row_addr_allowlist` /
/// `row_addr_blocklist` parameters accept.
///
/// Without this those parameters are unusable from Python: they take the roaring
/// `RowAddrTreeMap` encoding, which nothing else exposed here can produce. The
/// result stays plain bytes, so a mask may equally be built by another extension
/// module and handed in.
#[pyfunction(name = "_serialize_row_addrs")]
pub fn serialize_row_addrs(py: Python<'_>, addrs: Vec<u64>) -> PyResult<Py<PyBytes>> {
    let treemap = RowAddrTreeMap::from_iter(addrs);
    let mut buf = Vec::with_capacity(treemap.serialized_size());
    treemap.serialize_into(&mut buf).infer_error()?;
    Ok(PyBytes::new(py, &buf).unbind())
}

#[pyfunction(name = "_scan_partial_state")]
#[pyo3(signature = (uri, state, columns, filter=None, *, storage_options=None, base_store_params=None, session=None, batch_size=None, batch_readahead=None, fragment_readahead=None, io_buffer_size=None, late_materialization=None, scan_stats_callback=None))]
#[allow(clippy::too_many_arguments)]
pub fn scan_partial_state(
    py: Python<'_>,
    uri: &str,
    state: &[u8],
    columns: Vec<String>,
    filter: Option<&str>,
    storage_options: Option<HashMap<String, String>>,
    base_store_params: Option<HashMap<String, HashMap<String, String>>>,
    session: Option<Session>,
    batch_size: Option<usize>,
    batch_readahead: Option<usize>,
    fragment_readahead: Option<usize>,
    io_buffer_size: Option<u64>,
    late_materialization: Option<Bound<'_, PyAny>>,
    scan_stats_callback: Option<Bound<'_, PyAny>>,
) -> PyResult<PyArrowType<Box<dyn RecordBatchReader + Send>>> {
    let mut builder = DatasetBuilder::from_uri(uri);
    if let Some(storage_options) = storage_options {
        builder = builder.with_storage_options(storage_options);
    }
    for (base_path, store_params) in
        crate::storage_options::base_store_params_from_options(base_store_params)
            .into_iter()
            .flatten()
    {
        builder = builder.with_base_store_params(base_path, store_params);
    }
    if let Some(session) = session {
        builder = builder.with_session(session.inner);
    }
    let late_materialization = late_materialization
        .map(|value| {
            if let Ok(late) = value.extract::<bool>() {
                Ok(if late {
                    LateMaterialization::All
                } else {
                    LateMaterialization::None
                })
            } else if let Ok(names) = value.extract::<Vec<String>>() {
                Ok(LateMaterialization::Columns(names))
            } else {
                Err(PyValueError::new_err(
                    "late_materialization must be a bool or a list of strings",
                ))
            }
        })
        .transpose()?;
    let options = PartialScanOptions {
        batch_size,
        batch_readahead,
        fragment_readahead,
        io_buffer_size,
        late_materialization,
        scan_stats_callback: scan_stats_callback
            .map(Dataset::make_scan_stats_callback)
            .transpose()?,
    };
    let result = rt().block_on(
        Some(py),
        scan_partial_state_with_options(builder, state, &columns, filter, &options),
    )?;
    // The core decodes the state's embedded manifest with the IO conversion for protobuf errors.
    if let Err(error) = &result
        && let lance::Error::IO { source, .. } = error.find_root()
        && source.is::<prost::DecodeError>()
    {
        return Err(PyValueError::new_err(error.to_string()));
    }
    Ok(PyArrowType(Box::new(LanceReader::from_stream(
        result.infer_error()?,
    ))))
}

/// Pre-parsed, immutable external row-address prefilter mask backed by
/// `Arc<RowAddrMask>`.
///
/// Passing a `RowAddrMask` to `scanner(row_addr_allowlist=...)` or
/// `scanner(row_addr_blocklist=...)` shares the underlying roaring treemap via
/// `Arc::clone` with zero byte copies and zero per-query deserialization.
///
/// Examples
/// --------
/// >>> import lance, pyarrow as pa
/// >>> mask = lance.RowAddrMask.from_arrow(pa.array([0, 2, 4], type=pa.uint64()))
/// >>> mask.selected(2), mask.cardinality()
/// (True, 3)
#[pyclass(name = "RowAddrMask", module = "lance", frozen, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRowAddrMask {
    pub(crate) inner: Arc<RowAddrMask>,
}

fn decode_treemap(bytes: &[u8], which: &str) -> PyResult<RowAddrTreeMap> {
    RowAddrTreeMap::deserialize_from(bytes).map_err(|e| {
        PyValueError::new_err(format!(
            "Invalid row address mask ({which}): not a serialized RowAddrTreeMap: {e}"
        ))
    })
}

fn validate_uint64_chunk(mut data: ArrayData) -> PyResult<ArrayData> {
    if data.data_type() != &DataType::UInt64 {
        return Err(PyValueError::new_err(format!(
            "RowAddrMask.from_arrow expects a uint64 array, got {:?}",
            data.data_type()
        )));
    }
    if data.null_count() > 0 {
        return Err(PyValueError::new_err(
            "RowAddrMask.from_arrow does not accept null row addresses",
        ));
    }
    // Ensure native alignment before `make_array` (sliced C-Data-Interface
    // buffers such as `pa.py_buffer` may be under-aligned and panic across FFI).
    data.align_buffers();
    Ok(data)
}

impl PyRowAddrMask {
    fn treemap(&self) -> &RowAddrTreeMap {
        match self.inner.as_ref() {
            RowAddrMask::AllowList(tm) | RowAddrMask::BlockList(tm) => tm,
        }
    }
}

#[pymethods]
impl PyRowAddrMask {
    /// Deserialize a roaring treemap payload (from `_serialize_row_addrs` /
    /// `RowAddrTreeMap::serialize_into`) into a reusable allowlist mask.
    #[staticmethod]
    pub fn from_allowlist_bytes(py: Python<'_>, data: PyBackedBytes) -> PyResult<Self> {
        let tm = py.detach(|| decode_treemap(&data, "allowlist"))?;
        Ok(Self {
            inner: Arc::new(RowAddrMask::from_allowed(tm)),
        })
    }

    /// Deserialize a roaring treemap payload into a reusable blocklist mask.
    #[staticmethod]
    pub fn from_blocklist_bytes(py: Python<'_>, data: PyBackedBytes) -> PyResult<Self> {
        let tm = py.detach(|| decode_treemap(&data, "blocklist"))?;
        Ok(Self {
            inner: Arc::new(RowAddrMask::from_block(tm)),
        })
    }

    /// Build a reusable mask directly from any iterable of uint64 row addresses.
    #[staticmethod]
    #[pyo3(signature = (addrs, *, allow=true))]
    pub fn from_row_addrs(py: Python<'_>, addrs: &Bound<'_, PyAny>, allow: bool) -> PyResult<Self> {
        let iter = addrs.try_iter()?;
        let mut values = Vec::with_capacity(addrs.len().unwrap_or(0));
        for item in iter {
            values.push(item?.extract::<u64>()?);
        }
        let mask = py.detach(move || {
            let tm = RowAddrTreeMap::from_iter(values);
            if allow {
                RowAddrMask::from_allowed(tm)
            } else {
                RowAddrMask::from_block(tm)
            }
        });
        Ok(Self {
            inner: Arc::new(mask),
        })
    }

    /// Build a reusable mask directly from a PyArrow `uint64` Array or ChunkedArray
    /// without converting elements to Python ints or concatenating chunks.
    #[staticmethod]
    #[pyo3(signature = (array, *, allow=true))]
    pub fn from_arrow(py: Python<'_>, array: &Bound<'_, PyAny>, allow: bool) -> PyResult<Self> {
        let chunks: Vec<ArrayData> = match ArrayData::from_pyarrow_bound(array) {
            Ok(data) => vec![validate_uint64_chunk(data)?],
            Err(_) => {
                let pyarrow = PyModule::import(py, "pyarrow")?;
                let chunked_array_type = pyarrow.getattr("ChunkedArray")?;
                if !array.is_instance(&chunked_array_type)? {
                    return Err(PyTypeError::new_err(format!(
                        "RowAddrMask.from_arrow expects a pyarrow Array or ChunkedArray, got {}",
                        array.get_type().name()?
                    )));
                }
                let chunked_dtype = DataType::from_pyarrow_bound(&array.getattr("type")?)?;
                if chunked_dtype != DataType::UInt64 {
                    return Err(PyValueError::new_err(format!(
                        "RowAddrMask.from_arrow expects a uint64 array, got {chunked_dtype:?}"
                    )));
                }
                let py_chunks = array.getattr("chunks")?;
                let mut out = Vec::with_capacity(py_chunks.len()?);
                for chunk in py_chunks.try_iter()? {
                    let data = ArrayData::from_pyarrow_bound(&chunk?)?;
                    out.push(validate_uint64_chunk(data)?);
                }
                out
            }
        };

        let mask = py.detach(move || {
            let mut tm = RowAddrTreeMap::new();
            for data in chunks {
                let arr = make_array(data);
                let u64_arr = arr.as_primitive::<UInt64Type>();
                for &v in u64_arr.values().iter() {
                    tm.insert(v);
                }
            }
            if allow {
                RowAddrMask::from_allowed(tm)
            } else {
                RowAddrMask::from_block(tm)
            }
        });

        Ok(Self {
            inner: Arc::new(mask),
        })
    }

    /// Serialize the underlying roaring treemap to bytes.
    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let tm = self.treemap();
        let buf = py.detach(|| -> PyResult<Vec<u8>> {
            let mut buf = Vec::with_capacity(tm.serialized_size());
            tm.serialize_into(&mut buf).infer_error()?;
            Ok(buf)
        })?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Serialized byte size of the underlying roaring treemap.
    pub fn serialized_size(&self) -> usize {
        self.treemap().serialized_size()
    }

    #[getter]
    pub fn is_allowlist(&self) -> bool {
        self.inner.allow_list().is_some()
    }

    #[getter]
    pub fn is_blocklist(&self) -> bool {
        self.inner.block_list().is_some()
    }

    /// Number of row addresses stored in this mask, or `None` if it contains
    /// whole-fragment wildcard entries.
    pub fn cardinality(&self) -> Option<u64> {
        self.treemap().len()
    }

    /// Whether `row_id` is selected by this mask (present in an allowlist, or
    /// absent from a blocklist). Matches Rust `RowAddrMask::selected`.
    pub fn selected(&self, row_id: u64) -> bool {
        self.inner.selected(row_id)
    }

    /// Immutable mask: `copy.copy(mask)` returns the same handle in O(1).
    pub fn __copy__<'py>(slf: PyRef<'py, Self>) -> PyRef<'py, Self> {
        slf
    }

    /// Immutable mask: `copy.deepcopy(mask)` returns the same handle in O(1).
    pub fn __deepcopy__<'py>(slf: PyRef<'py, Self>, _memo: &Bound<'py, PyAny>) -> PyRef<'py, Self> {
        slf
    }

    /// Pickle support: round-trip through serialized `RowAddrTreeMap` bytes so
    /// datasets storing a `RowAddrMask` in `default_scan_options` can be
    /// pickled to spawned worker processes.
    pub fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let ctor_name = if self.is_allowlist() {
            "from_allowlist_bytes"
        } else {
            "from_blocklist_bytes"
        };
        let ctor = py.get_type::<Self>().getattr(ctor_name)?.unbind();
        let bytes = self.to_bytes(py)?;
        Ok((ctor, (bytes,)))
    }

    pub fn __repr__(&self) -> String {
        let kind = if self.is_allowlist() {
            "allowlist"
        } else {
            "blocklist"
        };
        match self.cardinality() {
            Some(n) => format!(
                "RowAddrMask({kind}, cardinality={n}, bytes={})",
                self.serialized_size()
            ),
            None => format!(
                "RowAddrMask({kind}, cardinality=wildcard, bytes={})",
                self.serialized_size()
            ),
        }
    }
}

pub(crate) enum RowAddrPrefilterInput {
    Mask(Arc<RowAddrMask>),
    Bytes(PyBackedBytes),
}

fn extract_prefilter_input(
    obj: &Bound<'_, PyAny>,
    param_name: &str,
    expect_allow: bool,
) -> PyResult<RowAddrPrefilterInput> {
    if let Ok(mask) = obj.extract::<PyRef<'_, PyRowAddrMask>>() {
        let ok = if expect_allow {
            mask.inner.allow_list().is_some()
        } else {
            mask.inner.block_list().is_some()
        };
        if !ok {
            let (expected, got) = if expect_allow {
                ("an allowlist", "a blocklist")
            } else {
                ("a blocklist", "an allowlist")
            };
            return Err(PyValueError::new_err(format!(
                "{param_name} expects {expected} RowAddrMask, got {got}"
            )));
        }
        return Ok(RowAddrPrefilterInput::Mask(Arc::clone(&mask.inner)));
    }
    if let Ok(bytes) = obj.extract::<PyBackedBytes>() {
        return Ok(RowAddrPrefilterInput::Bytes(bytes));
    }
    Err(PyTypeError::new_err(format!(
        "{param_name} must be bytes or RowAddrMask, got {}",
        obj.get_type().name()?
    )))
}

/// Resolve `row_addr_allowlist` / `row_addr_blocklist` arguments into an
/// `Arc<RowAddrMask>`.
///
/// When a single pre-parsed `RowAddrMask` is supplied, its `Arc` is cloned in
/// O(1) without copying or deserializing any bytes. Any byte deserialization
/// or allow/block intersection runs with the Python GIL released.
pub(crate) fn resolve_row_addr_prefilter(
    py: Python<'_>,
    allow: Option<&Bound<'_, PyAny>>,
    block: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Arc<RowAddrMask>>> {
    let allow = allow
        .map(|o| extract_prefilter_input(o, "row_addr_allowlist", true))
        .transpose()?;
    let block = block
        .map(|o| extract_prefilter_input(o, "row_addr_blocklist", false))
        .transpose()?;

    match (allow, block) {
        (None, None) => Ok(None),
        (Some(RowAddrPrefilterInput::Mask(m)), None)
        | (None, Some(RowAddrPrefilterInput::Mask(m))) => Ok(Some(m)),
        (Some(RowAddrPrefilterInput::Bytes(a)), None) => py.detach(|| {
            let tm = decode_treemap(&a, "allowlist")?;
            Ok(Some(Arc::new(RowAddrMask::from_allowed(tm))))
        }),
        (None, Some(RowAddrPrefilterInput::Bytes(b))) => py.detach(|| {
            let tm = decode_treemap(&b, "blocklist")?;
            Ok(Some(Arc::new(RowAddrMask::from_block(tm))))
        }),
        (Some(a), Some(b)) => py.detach(|| {
            let allow_arc = match &a {
                RowAddrPrefilterInput::Mask(m) => Arc::clone(m),
                RowAddrPrefilterInput::Bytes(bytes) => Arc::new(RowAddrMask::from_allowed(
                    decode_treemap(bytes, "allowlist")?,
                )),
            };
            let block_arc = match &b {
                RowAddrPrefilterInput::Mask(m) => Arc::clone(m),
                RowAddrPrefilterInput::Bytes(bytes) => {
                    Arc::new(RowAddrMask::from_block(decode_treemap(bytes, "blocklist")?))
                }
            };
            Ok(Some(Arc::new(allow_arc.intersect_ref(&block_arc))))
        }),
    }
}

#[pyclass(name = "PyFullTextQuery", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyFullTextQuery {
    pub(crate) inner: FtsQuery,
}

#[pymethods]
impl PyFullTextQuery {
    #[staticmethod]
    #[pyo3(signature = (query, column, boost=1.0, fuzziness=Some(0), max_expansions=50, operator="OR", prefix_length=0, document_granularity=None, json_path=None, last_as_prefix=false))]
    #[allow(clippy::too_many_arguments)]
    fn match_query(
        query: String,
        column: String,
        boost: f32,
        fuzziness: Option<u32>,
        max_expansions: usize,
        operator: &str,
        prefix_length: u32,
        document_granularity: Option<&str>,
        json_path: Option<&str>,
        last_as_prefix: bool,
    ) -> PyResult<Self> {
        let mut query = MatchQuery::new(query)
            .with_column(Some(column))
            .with_boost(boost)
            .with_fuzziness(fuzziness)
            .with_max_expansions(max_expansions)
            .with_operator(
                Operator::try_from(operator)
                    .map_err(|e| PyValueError::new_err(format!("Invalid operator: {}", e)))?,
            )
            .with_prefix_length(prefix_length)
            .with_last_as_prefix(last_as_prefix);
        if let Some(document_granularity) = document_granularity {
            query = query.with_document_granularity(
                DocumentGranularity::try_from(document_granularity)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            );
        }
        if let Some(json_path) = json_path {
            query = query.with_json_path(json_path).infer_error()?;
        }
        Ok(Self {
            inner: query.into(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (query, column, slop, document_granularity=None, allow_text_fallback=false))]
    fn phrase_query(
        query: String,
        column: String,
        slop: u32,
        document_granularity: Option<&str>,
        allow_text_fallback: bool,
    ) -> PyResult<Self> {
        let mut query = PhraseQuery::new(query)
            .with_column(Some(column))
            .with_slop(slop)
            .with_allow_text_fallback(allow_text_fallback);
        if let Some(document_granularity) = document_granularity {
            query = query.with_document_granularity(
                DocumentGranularity::try_from(document_granularity)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            );
        }
        Ok(Self {
            inner: query.into(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (positive, negative,negative_boost=None))]
    fn boost_query(positive: Self, negative: Self, negative_boost: Option<f32>) -> PyResult<Self> {
        Ok(Self {
            inner: BoostQuery::new(positive.inner, negative.inner, negative_boost).into(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (query, columns, boosts=None, operator="OR"))]
    fn multi_match_query(
        query: String,
        columns: Vec<String>,
        boosts: Option<Vec<f32>>,
        operator: &str,
    ) -> PyResult<Self> {
        let q = MultiMatchQuery::try_new(query, columns)
            .map_err(|e| PyValueError::new_err(format!("Invalid query: {}", e)))?;
        let q = if let Some(boosts) = boosts {
            q.try_with_boosts(boosts)
                .map_err(|e| PyValueError::new_err(format!("Invalid boosts: {}", e)))?
        } else {
            q
        };

        let op = Operator::try_from(operator)
            .map_err(|e| PyValueError::new_err(format!("Invalid operator: {}", e)))?;

        Ok(Self {
            inner: q.with_operator(op).into(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (query, columns, boosts=None, operator="OR"))]
    fn combined_fields_query(
        query: String,
        columns: Vec<String>,
        boosts: Option<Vec<f32>>,
        operator: &str,
    ) -> PyResult<Self> {
        let q = CombinedFieldsQuery::try_new(query, columns)
            .map_err(|e| PyValueError::new_err(format!("Invalid query: {}", e)))?;
        let q = if let Some(boosts) = boosts {
            q.try_with_boosts(boosts)
                .map_err(|e| PyValueError::new_err(format!("Invalid boosts: {}", e)))?
        } else {
            q
        };

        let op = Operator::try_from(operator)
            .map_err(|e| PyValueError::new_err(format!("Invalid operator: {}", e)))?;

        Ok(Self {
            inner: q.with_operator(op).into(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (queries))]
    fn boolean_query(queries: Vec<(String, Self)>) -> PyResult<Self> {
        let mut sub_queries = Vec::with_capacity(queries.len());
        for (occur, q) in queries {
            let occur = Occur::try_from(occur.as_str())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            sub_queries.push((occur, q.inner));
        }

        Ok(Self {
            inner: BooleanQuery::new(sub_queries).into(),
        })
    }
}

pub(crate) type VectorQueryParams = (
    String,
    arrow_array::ArrayRef,
    usize,
    usize,
    Option<usize>,
    Option<MetricType>,
    Option<u32>,
    Option<u32>,
    bool,
    Option<usize>,
    i32,
    ApproxMode,
    f64,
    RqGraphScoring,
);

fn extract_query_parallelism(value: &Bound<'_, PyAny>) -> PyResult<i32> {
    let query_parallelism = value.extract()?;
    if query_parallelism < -1 {
        Err(PyValueError::new_err("query_parallelism must be >= -1"))
    } else {
        Ok(query_parallelism)
    }
}

fn vector_query_query_parallelism_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<i32> {
    if let Some(query_parallelism) = dict.get_item("query_parallelism")?
        && !query_parallelism.is_none()
    {
        extract_query_parallelism(&query_parallelism)
    } else {
        Ok(DEFAULT_QUERY_PARALLELISM)
    }
}

fn vector_query_approx_mode_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<ApproxMode> {
    if let Some(approx_mode) = dict.get_item("approx_mode")?
        && !approx_mode.is_none()
    {
        match approx_mode.to_string().to_lowercase().as_str() {
            "fast" => Ok(ApproxMode::Fast),
            "normal" => Ok(ApproxMode::Normal),
            "accurate" => Ok(ApproxMode::Accurate),
            value => Err(PyValueError::new_err(format!(
                "approx_mode must be one of 'fast', 'normal', or 'accurate', got '{value}'"
            ))),
        }
    } else {
        Ok(ApproxMode::Normal)
    }
}

fn vector_query_rq_graph_scoring_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<RqGraphScoring> {
    if let Some(scoring) = dict.get_item("rq_graph_scoring")?
        && !scoring.is_none()
    {
        match scoring.to_string().to_lowercase().as_str() {
            "multi_bit" => Ok(RqGraphScoring::MultiBit),
            "one_bit_rerank" => Ok(RqGraphScoring::OneBitRerank),
            value => Err(PyValueError::new_err(format!(
                "rq_graph_scoring must be one of 'multi_bit' or 'one_bit_rerank', got '{value}'"
            ))),
        }
    } else {
        Ok(RqGraphScoring::MultiBit)
    }
}

pub(crate) fn vector_query_params_from_dict(
    dict: &Bound<'_, PyDict>,
    default_k: usize,
) -> PyResult<VectorQueryParams> {
    let column = dict
        .get_item("column")?
        .ok_or_else(|| PyKeyError::new_err("Need column for nearest"))?
        .to_string();

    let qval = dict
        .get_item("q")?
        .ok_or_else(|| PyKeyError::new_err("Need q for nearest"))?;
    let data = ArrayData::from_pyarrow_bound(&qval)?;
    let key = make_array(data);

    let k: usize = if let Some(k) = dict.get_item("k")? {
        if k.is_none() {
            // Use limit if k is not specified, default to 10.
            default_k
        } else {
            k.extract()?
        }
    } else {
        default_k
    };

    let search_effort = dict
        .get_item("search_effort")?
        .filter(|value| !value.is_none())
        .map(|value| value.extract::<f64>())
        .transpose()?;
    let mut probes = ProbeParams {
        search_effort,
        ..Default::default()
    };

    if search_effort.is_none()
        && let Some(nprobes) = dict.get_item("nprobes")?
        && !nprobes.is_none()
    {
        probes.nprobes = Some(nprobes.extract()?);
    }

    if let Some(min_nprobes) = dict.get_item("minimum_nprobes")?
        && !min_nprobes.is_none()
    {
        probes.minimum_nprobes = Some(min_nprobes.extract()?);
    }

    if let Some(max_nprobes) = dict.get_item("maximum_nprobes")?
        && !max_nprobes.is_none()
    {
        probes.maximum_nprobes = Some(max_nprobes.extract()?);
    }
    let (minimum_nprobes, maximum_nprobes, search_effort) = probes.resolve();

    if let Some(maximum_nprobes_val) = maximum_nprobes
        && minimum_nprobes > maximum_nprobes_val
    {
        return Err(PyValueError::new_err(
            "minimum_nprobes must be <= maximum_nprobes",
        ));
    }

    if minimum_nprobes < 1 {
        return Err(PyValueError::new_err("minimum_nprobes must be >= 1"));
    }

    if let Some(maximum_nprobes_val) = maximum_nprobes
        && maximum_nprobes_val < 1
    {
        return Err(PyValueError::new_err("maximum_nprobes must be >= 1"));
    }

    let metric_type: Option<MetricType> = if let Some(metric) = dict.get_item("metric")? {
        if metric.is_none() {
            None
        } else {
            Some(
                MetricType::try_from(metric.to_string().to_lowercase().as_str())
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )
        }
    } else {
        None
    };

    // When refine factor is specified, a final Refine stage will be added to the I/O plan,
    // and use Flat index over the raw vectors to refine the results.
    // By default, `refine_factor` is None to not involve extra I/O exec node and random access.
    let refine_factor: Option<u32> = if let Some(rf) = dict.get_item("refine_factor")? {
        if rf.is_none() { None } else { rf.extract()? }
    } else {
        None
    };

    let quantized_refine_factor: Option<u32> =
        if let Some(factor) = dict.get_item("quantized_refine_factor")? {
            if factor.is_none() {
                None
            } else {
                let factor: u32 = factor.extract()?;
                if factor == 0 {
                    return Err(PyValueError::new_err(
                        "quantized_refine_factor must be greater than zero",
                    ));
                }
                Some(factor)
            }
        } else {
            None
        };

    let use_index: bool = if let Some(idx) = dict.get_item("use_index")? {
        idx.extract()?
    } else {
        true
    };

    let ef: Option<usize> = if let Some(ef_obj) = dict.get_item("ef")? {
        if ef_obj.is_none() {
            None
        } else {
            ef_obj.extract()?
        }
    } else {
        None
    };

    let query_parallelism = vector_query_query_parallelism_from_dict(dict)?;
    let approx_mode = vector_query_approx_mode_from_dict(dict)?;
    let rq_graph_scoring = vector_query_rq_graph_scoring_from_dict(dict)?;

    Ok((
        column,
        key,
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
    ))
}

#[pyclass(name = "PySearchFilter", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySearchFilter {
    pub(crate) inner: QueryFilter,
    pub(crate) index_name: Option<String>,
}

#[pymethods]
impl PySearchFilter {
    /// Create a search filter from a full text query.
    #[staticmethod]
    #[pyo3(signature = (query, index_name=None))]
    fn from_full_text_query(query: PyFullTextQuery, index_name: Option<String>) -> PyResult<Self> {
        Ok(Self {
            inner: QueryFilter::Fts(FullTextSearchQuery::new_query(query.inner.clone())),
            index_name,
        })
    }

    /// Create a query filter from a vector search query dict.
    #[staticmethod]
    #[pyo3(signature = (query))]
    fn from_vector_search_query(query: &Bound<'_, PyDict>) -> PyResult<Self> {
        let default_k = 10;
        let (
            column,
            key,
            k,
            minimum_nprobes,
            maximum_nprobes,
            metric_type_opt,
            refine_factor,
            quantized_refine_factor,
            use_index,
            ef,
            query_parallelism,
            approx_mode,
            search_effort,
            rq_graph_scoring,
        ) = vector_query_params_from_dict(query, default_k)?;

        if quantized_refine_factor.is_some() {
            return Err(PyValueError::new_err(
                "quantized_refine_factor is only supported on dataset scanners",
            ));
        }

        // Leave an unset metric to the core, which takes it from the index the
        // search picks, as the `nearest` path does.
        let metric_type = metric_type_opt;

        let vector_query = VectorQuery {
            column,
            key,
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes,
            maximum_nprobes,
            ef,
            refine_factor,
            metric_type,
            use_index,
            query_parallelism,
            dist_q_c: 0.0,
            approx_mode,
            rq_graph_scoring,
            search_effort,
            segment_ef: Default::default(),
        };
        vector_query
            .validate_search_effort()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        Ok(Self {
            inner: QueryFilter::Vector(vector_query),
            index_name: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::task::Poll;

    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use futures::stream;

    use super::take_sorted_positions;

    #[tokio::test]
    async fn take_positions_skips_empty_batches_and_stops() {
        let values = Arc::new(Int64Array::from(vec![0, 1, 2, 3])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", values)]).unwrap();
        let batches = [
            batch.slice(0, 0),
            batch.slice(0, 2),
            batch.slice(2, 0),
            batch.slice(2, 2),
        ];
        let mut batches = batches.into_iter();
        let stream = stream::poll_fn(|_| {
            Poll::Ready(Some(Ok(batches
                .next()
                .expect("polled past the last requested row"))))
        });

        let (selected, matched) = take_sorted_positions(stream, &[0, 2]).await.unwrap();
        assert_eq!(selected, vec![batch.slice(0, 1), batch.slice(2, 1)]);
        assert_eq!(matched, 4);
    }
}
