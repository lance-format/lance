// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve a flushed primary key before reading its projected payload.

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use futures::future::BoxFuture;
use futures::stream::FuturesOrdered;
use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_datafusion::projection::ProjectionPlan;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{SargableQuery, SearchResult};
use lance_select::{RowAddrSelection, RowAddrTreeMap};

use crate::Dataset;
use crate::dataset::fragment::{FileFragment, FragReadConfig};
use crate::dataset::mem_wal::scanner::block_list::{load_pk_index, on_disk_pk_key};

/// The primary-key probe keys of a lookup arm.
#[derive(Debug, Clone)]
enum PkLookupKeys {
    /// One key, or the tuple-encoded composite key; `ScalarValue::Null` never
    /// matches.
    Single(ScalarValue),
    /// Several typed values for a single-column primary key.
    Many(Vec<ScalarValue>),
}

/// A lazy PK-sidecar probe followed by fragment takes of live matching rows.
/// Kept below the bloom guard and newest-first coalesce so skipped generations
/// perform neither index probes nor payload reads.
#[derive(Debug)]
pub(in crate::dataset::mem_wal::scanner) struct SsTablePointLookupExec {
    dataset: Arc<Dataset>,
    keys: PkLookupKeys,
    projection: Arc<ProjectionPlan>,
    properties: Arc<PlanProperties>,
    /// Optional per-exec fragment concurrency cap used when multiple SSTables
    /// share the backing store's `io_parallelism` budget.
    frag_concurrency_cap: Option<usize>,
}

impl SsTablePointLookupExec {
    pub fn try_new(
        dataset: Arc<Dataset>,
        values: &[ScalarValue],
        projection: Schema,
    ) -> Result<Self> {
        // SQL equality never matches a NULL, including a component of a tuple.
        let key = if values.iter().any(ScalarValue::is_null) {
            ScalarValue::Null
        } else {
            on_disk_pk_key(values)?
        };
        Self::with_keys(dataset, PkLookupKeys::Single(key), projection)
    }

    /// Probe several keys of a single-column primary key with one BTree
    /// `IsIn` query and one payload read per fragment that holds a match.
    pub fn try_new_many(
        dataset: Arc<Dataset>,
        keys: &[ScalarValue],
        projection: Schema,
    ) -> Result<Self> {
        // SQL `IN` never matches a NULL.
        let mut keys: Vec<ScalarValue> = keys.iter().filter(|k| !k.is_null()).cloned().collect();
        let keys = if keys.is_empty() {
            PkLookupKeys::Single(ScalarValue::Null)
        } else if keys.len() == 1 {
            PkLookupKeys::Single(keys.remove(0))
        } else {
            PkLookupKeys::Many(keys)
        };
        Self::with_keys(dataset, keys, projection)
    }

    /// Cap fragment-level concurrency for multi-key lookups (clamped to the
    /// SSTable's own `io_parallelism`).
    pub(in crate::dataset::mem_wal::scanner) fn with_io_parallelism_cap(
        mut self,
        cap: usize,
    ) -> Self {
        self.frag_concurrency_cap = Some(cap.max(1));
        self
    }

    fn with_keys(dataset: Arc<Dataset>, keys: PkLookupKeys, projection: Schema) -> Result<Self> {
        let projection = Arc::new(ProjectionPlan::from_schema(dataset.clone(), &projection)?);
        let schema = Arc::new(projection.output_schema()?);
        Ok(Self {
            dataset,
            keys,
            projection,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
            frag_concurrency_cap: None,
        })
    }
}

impl DisplayAs for SsTablePointLookupExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.keys {
            PkLookupKeys::Single(key) => write!(
                f,
                "SsTablePointLookupExec: uri={}, key={}",
                self.dataset.uri(),
                key
            ),
            PkLookupKeys::Many(keys) => match t {
                DisplayFormatType::Verbose => write!(
                    f,
                    "SsTablePointLookupExec: uri={}, keys={} ({keys:?})",
                    self.dataset.uri(),
                    keys.len(),
                ),
                DisplayFormatType::Default | DisplayFormatType::TreeRender => write!(
                    f,
                    "SsTablePointLookupExec: uri={}, keys={}",
                    self.dataset.uri(),
                    keys.len(),
                ),
            },
        }
    }
}

type BatchStream = Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>>;
type MatchedFragment = (FileFragment, Vec<u32>);

impl ExecutionPlan for SsTablePointLookupExec {
    fn name(&self) -> &str {
        "SsTablePointLookupExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "SsTablePointLookupExec requires no children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "SsTablePointLookupExec expected partition 0, got {partition}"
            )));
        }
        let dataset = self.dataset.clone();
        let keys = self.keys.clone();
        let projection = self.projection.clone();
        let schema = self.schema();
        // Stop stream adapters' Send proofs at a trait object rather than
        // repeatedly traversing the row read's nested future types.
        let stream: BatchStream = match keys {
            PkLookupKeys::Single(key) => {
                let lookup: futures::future::BoxFuture<'static, DFResult<RecordBatch>> =
                    Box::pin(async move {
                        take_matching_row(dataset, key, projection)
                            .await
                            .map_err(Into::into)
                    });
                Box::pin(futures::stream::once(lookup))
            }
            PkLookupKeys::Many(keys) => {
                let empty_schema = schema.clone();
                let frag_concurrency =
                    effective_frag_concurrency(&dataset, self.frag_concurrency_cap);
                let plan_stream: BoxFuture<'static, DFResult<BatchStream>> = Box::pin(async move {
                    let matched = matching_fragments(dataset, &keys, frag_concurrency)
                        .await
                        .map_err(DataFusionError::from)?;
                    let inner: BatchStream = if matched.is_empty() {
                        let empty = RecordBatch::new_empty(empty_schema);
                        Box::pin(futures::stream::once(async move { Ok(empty) }))
                    } else {
                        stream_matched_fragments(matched, projection, frag_concurrency)
                    };
                    Ok(inner)
                });
                Box::pin(futures::stream::once(plan_stream).try_flatten())
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

fn effective_frag_concurrency(dataset: &Dataset, cap: Option<usize>) -> usize {
    let store_cap = dataset.table_state.storage.io_parallelism().max(1);
    cap.map_or(store_cap, |c| c.min(store_cap)).max(1)
}

async fn fragment_physical_rows(fragment: &FileFragment) -> Result<u64> {
    match fragment.metadata().physical_rows {
        Some(rows) => Ok(rows as u64),
        None => Ok(fragment.physical_rows().await? as u64),
    }
}

fn next_fragment_end(fragment_start: u64, physical_rows: u64) -> Result<u64> {
    fragment_start
        .checked_add(physical_rows)
        .ok_or_else(|| Error::internal("SSTable physical row count overflow"))
}

fn fragment_row_offset(position: u64, fragment_start: u64) -> Result<u32> {
    u32::try_from(position - fragment_start)
        .map_err(|e| Error::internal(format!("SSTable row offset: {e}")))
}

fn positions_out_of_range(dataset: &Dataset, position: u64, total_rows: u64) -> Error {
    Error::corrupt_file(
        dataset.table_state.base.clone(),
        format!("SSTable PK row position {position} exceeds {total_rows} physical rows"),
    )
}

async fn take_matching_row(
    dataset: Arc<Dataset>,
    key: ScalarValue,
    projection: Arc<ProjectionPlan>,
) -> Result<RecordBatch> {
    let empty = || {
        projection
            .output_schema()
            .map(|s| RecordBatch::new_empty(Arc::new(s)))
    };
    if key.is_null() {
        return empty();
    }
    let index = load_pk_index(&dataset).await?;
    let SearchResult::Exact(matches) = index
        .search(&SargableQuery::Equals(key), &NoOpMetricsCollector)
        .await?
    else {
        return Err(Error::internal(
            "SSTable PK BTree returned an inexact result",
        ));
    };
    let row_addrs = matches.true_rows();
    let mut positions = row_addrs
        .row_addrs()
        .ok_or_else(|| Error::internal("SSTable PK BTree returned unbounded row positions"))?
        .map(u64::from)
        .peekable();

    // The sidecar holds global physical positions, not logical offsets (which
    // exclude superseded versions) or dataset row IDs. Translate using physical
    // fragment lengths, and skip deleted versions before reading any payload.
    let mut fragment_start = 0u64;
    for fragment in dataset.get_fragments() {
        if positions.peek().is_none() {
            return empty();
        }
        let physical_rows = fragment_physical_rows(&fragment).await?;
        let fragment_end = next_fragment_end(fragment_start, physical_rows)?;
        if positions.peek().is_some_and(|p| *p < fragment_end) {
            let deleted = if fragment.metadata().deletion_file.is_some() {
                fragment.get_deletion_vector().await?
            } else {
                None
            };
            while let Some(position) = positions.next_if(|p| *p < fragment_end) {
                let offset = fragment_row_offset(position, fragment_start)?;
                if deleted.as_ref().is_some_and(|d| d.contains(offset)) {
                    continue;
                }
                // Dataset-level takes convert JSONB to Arrow JSON. Keep the
                // storage representation here for generation reconciliation.
                let batch = fragment
                    .take_rows(
                        &[offset],
                        &projection.physical_projection.to_bare_schema(),
                        FragReadConfig::default(),
                    )
                    .await?;
                return projection.project_batch(batch).await;
            }
        }
        fragment_start = fragment_end;
    }
    if let Some(position) = positions.next() {
        return Err(positions_out_of_range(&dataset, position, fragment_start));
    }
    empty()
}

fn fragment_row_bounds(
    hi: u32,
    start_hi: u32,
    end_hi: u32,
    fragment_start: u64,
    fragment_end: u64,
) -> (u32, u32) {
    let lo_min = if hi == start_hi {
        fragment_start as u32
    } else {
        0
    };
    let lo_max = if hi == end_hi {
        (fragment_end - 1) as u32
    } else {
        u32::MAX
    };
    (lo_min, lo_max)
}

fn fragment_overlaps_positions(
    row_addrs: &RowAddrTreeMap,
    fragment_start: u64,
    fragment_end: u64,
) -> bool {
    if fragment_start >= fragment_end {
        return false;
    }
    let start_hi = (fragment_start >> 32) as u32;
    let end_hi = ((fragment_end - 1) >> 32) as u32;
    for (&hi, sel) in row_addrs.iter() {
        if hi < start_hi {
            continue;
        }
        if hi > end_hi {
            break;
        }
        let (lo_min, lo_max) =
            fragment_row_bounds(hi, start_hi, end_hi, fragment_start, fragment_end);
        if let RowAddrSelection::Partial(bitmap) = sel
            && bitmap.range(lo_min..=lo_max).next().is_some()
        {
            return true;
        }
    }
    false
}

/// Load the fragment's deletion vector (if present) first, then filter matching
/// positions straight out of the roaring bitmap so deleted offsets are never
/// buffered into a temporary `Vec<u32>`.
async fn filter_fragment_positions(
    fragment: FileFragment,
    row_addrs: Arc<RowAddrTreeMap>,
    fragment_start: u64,
    fragment_end: u64,
) -> Result<Option<(FileFragment, Vec<u32>)>> {
    let deleted = if fragment.metadata().deletion_file.is_some() {
        fragment.get_deletion_vector().await?
    } else {
        None
    };
    let start_hi = (fragment_start >> 32) as u32;
    let end_hi = ((fragment_end - 1) >> 32) as u32;
    let mut offsets = Vec::new();
    for (&hi, sel) in row_addrs.iter() {
        if hi < start_hi {
            continue;
        }
        if hi > end_hi {
            break;
        }
        let (lo_min, lo_max) =
            fragment_row_bounds(hi, start_hi, end_hi, fragment_start, fragment_end);
        if let RowAddrSelection::Partial(bitmap) = sel {
            for lo in bitmap.range(lo_min..=lo_max) {
                let position = ((hi as u64) << 32) | (lo as u64);
                let offset = fragment_row_offset(position, fragment_start)?;
                if deleted.as_ref().is_some_and(|d| d.contains(offset)) {
                    continue;
                }
                offsets.push(offset);
            }
        }
    }
    Ok((!offsets.is_empty()).then_some((fragment, offsets)))
}

/// Resolve every matched key against one BTree `IsIn` query, returning the
/// live offsets per fragment in manifest (physical) order. Flush masks
/// superseded earlier offsets in the generation's deletion vector so each key
/// has at most one live row; walking fragments in physical order also matches
/// `take_matching_row` if un-deduped test data leaves multiple live copies.
async fn matching_fragments(
    dataset: Arc<Dataset>,
    keys: &[ScalarValue],
    io_parallelism: usize,
) -> Result<Vec<(FileFragment, Vec<u32>)>> {
    let index = load_pk_index(&dataset).await?;
    let needles = ScalarValue::iter_to_array(keys.iter().cloned())?;
    let SearchResult::Exact(matches) = index
        .search(&SargableQuery::IsIn(needles), &NoOpMetricsCollector)
        .await?
    else {
        return Err(Error::internal(
            "SSTable PK BTree returned an inexact result",
        ));
    };
    let row_addrs = matches.true_rows();
    if row_addrs
        .iter()
        .any(|(_, sel)| matches!(sel, RowAddrSelection::Full))
    {
        return Err(Error::internal(
            "SSTable PK BTree returned unbounded row positions",
        ));
    }
    let Some(max_position) = row_addrs
        .iter_runs()
        .last()
        .map(|(hi, range)| ((hi as u64) << 32) | (*range.end() as u64))
    else {
        return Ok(Vec::new());
    };
    let row_addrs = Arc::new(row_addrs);

    let fragments = dataset.get_fragments();
    let max_in_flight = io_parallelism.max(1);
    let mut matched = Vec::new();
    let mut fragment_start = 0u64;
    // Fast-path when every fragment carries cached `physical_rows` (all v2
    // SSTables): zero async count calls, and bound concurrent DV loading and
    // filtering directly via `FuturesOrdered` in manifest order without
    // pre-collecting candidates. Otherwise walk fragments serially so an
    // earlier deletion error is never delayed behind a trailing count read.
    if fragments
        .iter()
        .all(|fragment| fragment.metadata().physical_rows.is_some())
    {
        let mut in_flight: FuturesOrdered<BoxFuture<'static, Result<Option<MatchedFragment>>>> =
            FuturesOrdered::new();
        for fragment in fragments {
            if fragment_start > max_position {
                break;
            }
            let rows = fragment.metadata().physical_rows.unwrap() as u64;
            let fragment_end = match next_fragment_end(fragment_start, rows) {
                Ok(end) => end,
                Err(err) => {
                    while let Some(item) = in_flight.next().await {
                        item?;
                    }
                    return Err(err);
                }
            };
            if fragment_overlaps_positions(&row_addrs, fragment_start, fragment_end) {
                if in_flight.len() >= max_in_flight
                    && let Some(entry) = in_flight.next().await.transpose()?.flatten()
                {
                    matched.push(entry);
                }
                in_flight.push_back(Box::pin(filter_fragment_positions(
                    fragment,
                    row_addrs.clone(),
                    fragment_start,
                    fragment_end,
                )));
            }
            fragment_start = fragment_end;
        }
        while let Some(item) = in_flight.next().await {
            if let Some(entry) = item? {
                matched.push(entry);
            }
        }
    } else {
        for fragment in fragments {
            if fragment_start > max_position {
                break;
            }
            let rows = fragment_physical_rows(&fragment).await?;
            let fragment_end = next_fragment_end(fragment_start, rows)?;
            if fragment_overlaps_positions(&row_addrs, fragment_start, fragment_end)
                && let Some(entry) = filter_fragment_positions(
                    fragment,
                    row_addrs.clone(),
                    fragment_start,
                    fragment_end,
                )
                .await?
            {
                matched.push(entry);
            }
            fragment_start = fragment_end;
        }
    }
    if max_position >= fragment_start {
        let first_oob = row_addrs
            .row_addrs()
            .and_then(|it| it.map(u64::from).find(|&p| p >= fragment_start))
            .unwrap_or(max_position);
        return Err(positions_out_of_range(&dataset, first_oob, fragment_start));
    }
    Ok(matched)
}

/// Take each matched fragment's live offsets as one projected batch, in
/// manifest order, with bounded concurrency. Stops and drops remaining
/// in-flight work immediately on the first error.
fn stream_matched_fragments(
    matched: Vec<(FileFragment, Vec<u32>)>,
    projection: Arc<ProjectionPlan>,
    take_concurrency: usize,
) -> Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>> {
    let futs = matched.into_iter().map(move |(fragment, offsets)| {
        let projection = projection.clone();
        let fut: BoxFuture<'static, DFResult<RecordBatch>> = Box::pin(async move {
            // Dataset-level takes convert JSONB to Arrow JSON. Keep the
            // storage representation here for generation reconciliation.
            let batch = fragment
                .take_rows(
                    &offsets,
                    &projection.physical_projection.to_bare_schema(),
                    FragReadConfig::default(),
                )
                .await
                .map_err(DataFusionError::from)?;
            projection
                .project_batch(batch)
                .await
                .map_err(DataFusionError::from)
        });
        fut
    });
    let buffered = futures::stream::iter(futs).buffered(take_concurrency.max(1));
    Box::pin(futures::stream::try_unfold(
        buffered,
        |mut stream| async move {
            match stream.next().await {
                Some(Ok(batch)) => Ok(Some((batch, stream))),
                Some(Err(err)) => Err(err),
                None => Ok(None),
            }
        },
    ))
}

#[cfg(test)]
impl SsTablePointLookupExec {
    pub(in crate::dataset::mem_wal::scanner) fn concurrency_probe(
        match_substr: &'static str,
        barrier_count: usize,
        io_parallelism: usize,
    ) -> (
        lance_io::storage::StorageParams,
        Arc<std::sync::atomic::AtomicUsize>,
    ) {
        let probe = tests::ConcurrencyProbe::new(match_substr, barrier_count);
        let peak = probe.peak_counter();
        (probe.store_params(io_parallelism), peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::fmt::{Display, Formatter};
    use std::ops::Range;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{Int32Array, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use bytes::Bytes;
    use futures::stream::BoxStream;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
        ObjectMeta, PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult, StorageBackend,
        StorageParams,
    };
    use tokio::sync::Notify;
    use url::Url;
    use uuid::Uuid;

    use crate::dataset::{DatasetBuilder, WriteParams};

    /// Test-only store wrapper that records peak distinct-file concurrency for
    /// paths containing `match_substr`, and optionally holds the first
    /// `barrier_count` distinct matching files until all overlap in flight.
    #[derive(Debug)]
    pub(in crate::dataset::mem_wal::scanner) struct ConcurrencyProbe {
        match_substr: &'static str,
        barrier_count: usize,
        delay: Duration,
        in_flight: Mutex<HashMap<String, usize>>,
        seen_distinct: Mutex<HashSet<String>>,
        peak_files: Arc<AtomicUsize>,
        notify: Notify,
    }

    impl ConcurrencyProbe {
        pub fn new(match_substr: &'static str, barrier_count: usize) -> Arc<Self> {
            Arc::new(Self {
                match_substr,
                barrier_count,
                delay: Duration::ZERO,
                in_flight: Mutex::new(HashMap::new()),
                seen_distinct: Mutex::new(HashSet::new()),
                peak_files: Arc::new(AtomicUsize::new(0)),
                notify: Notify::new(),
            })
        }

        pub fn with_delay(mut self: Arc<Self>, delay: Duration) -> Arc<Self> {
            Arc::get_mut(&mut self).unwrap().delay = delay;
            self
        }

        pub fn peak_files(&self) -> usize {
            self.peak_files.load(Ordering::SeqCst)
        }

        pub fn peak_counter(&self) -> Arc<AtomicUsize> {
            self.peak_files.clone()
        }

        pub fn store_params(self: &Arc<Self>, io_parallelism: usize) -> StorageParams {
            StorageParams {
                io_parallelism: Some(io_parallelism),
                backend_wrappers: vec![Arc::new(ProbeWrapper(self.clone()))],
                ..Default::default()
            }
        }

        async fn enter(&self, location: &Path) -> Option<ProbeGuard<'_>> {
            let loc = location.as_ref();
            if !loc.contains(self.match_substr) {
                return None;
            }
            let key = loc.to_string();
            {
                let mut active = self.in_flight.lock().unwrap();
                *active.entry(key.clone()).or_insert(0) += 1;
                let len = active.len();
                self.peak_files.fetch_max(len, Ordering::SeqCst);
            }
            let guard = ProbeGuard { probe: self, key };
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if self.barrier_count > 1 {
                let notified = self.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let reached = {
                    let mut seen = self.seen_distinct.lock().unwrap();
                    seen.insert(guard.key.clone());
                    seen.len() >= self.barrier_count
                };
                if reached {
                    self.notify.notify_waiters();
                } else {
                    tokio::time::timeout(Duration::from_secs(5), notified)
                        .await
                        .unwrap_or_else(|_| {
                            panic!(
                                "timed out waiting for {} concurrent '{}' reads (saw {})",
                                self.barrier_count,
                                self.match_substr,
                                self.seen_distinct.lock().unwrap().len()
                            )
                        });
                }
            }
            Some(guard)
        }
    }

    struct ProbeGuard<'a> {
        probe: &'a ConcurrencyProbe,
        key: String,
    }

    impl Drop for ProbeGuard<'_> {
        fn drop(&mut self) {
            let mut active = self.probe.in_flight.lock().unwrap();
            if let Some(count) = active.get_mut(&self.key) {
                *count -= 1;
                if *count == 0 {
                    active.remove(&self.key);
                }
            }
        }
    }

    #[derive(Debug)]
    struct ProbeWrapper(Arc<ConcurrencyProbe>);

    impl BackendWrapper for ProbeWrapper {
        fn wrap(
            &self,
            _prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(ProbeBackend {
                inner: original,
                probe: self.0.clone(),
            })
        }
    }

    #[derive(Debug)]
    struct ProbeBackend {
        inner: Arc<dyn StorageBackend>,
        probe: Arc<ConcurrencyProbe>,
    }

    impl Display for ProbeBackend {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "ProbeBackend({})", self.inner)
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for ProbeBackend {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            let _guard = if options.head {
                None
            } else {
                self.probe.enter(location).await
            };
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
            let _guard = self.probe.enter(location).await;
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }
        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
            self.inner.copy_opts(from, to, opts).await
        }
        async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> OSResult<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }

    fn assert_send<T: Send>(_: &T) {}

    fn pk_schema() -> Arc<ArrowSchema> {
        let meta = HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]);
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(meta),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    async fn write_four_frag_sstable_with_dvs() -> (tempfile::TempDir, String) {
        let schema = pk_schema();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 1, 20, 2, 30, 3, 40, 4])),
                Arc::new(StringArray::from(vec![
                    "del0", "f0", "del1", "f1", "del2", "f2", "del3", "f3",
                ])),
            ],
        )
        .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = Url::from_directory_path(temp.path())
            .unwrap()
            .to_string()
            .trim_end_matches('/')
            .to_string();
        let uri = format!("{base_uri}/_mem_wal/{}/gen_1", Uuid::new_v4());
        let reader = RecordBatchIterator::new([Ok(batch.clone())], schema);
        let mut ds = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.get_fragments().len(), 4);
        super::super::super::block_list::write_pk_sidecar(&uri, &[batch], &["id"])
            .await
            .unwrap();
        ds.delete("id IN (10, 20, 30, 40)").await.unwrap();
        (temp, uri)
    }

    #[tokio::test]
    async fn test_sstable_lookup_exec_overlaps_dv_and_take_in_manifest_order() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let dv_probe = ConcurrencyProbe::new("_deletions/", 2);
        let ds = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_store_params(dv_probe.store_params(2))
                .load()
                .await
                .unwrap(),
        );
        let schema = ds.schema().clone();
        let keys: Vec<ScalarValue> = [10, 1, 20, 2, 30, 3, 40, 4]
            .into_iter()
            .map(|i| ScalarValue::Int32(Some(i)))
            .collect();
        let exec = SsTablePointLookupExec::try_new_many(ds.clone(), &keys, schema.clone()).unwrap();
        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx.clone()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert!(
            dv_probe.peak_files() >= 2,
            "DV loads did not overlap: peak={}",
            dv_probe.peak_files()
        );
        assert!(dv_probe.peak_files() <= 2);
        let got: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                let ids = b
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                (0..ids.len()).map(|i| ids.value(i)).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(got, vec![1, 2, 3, 4], "manifest order preserved");

        // Prove data-file takes overlap across fragments and respect cap=1 clamping.
        let data_probe = ConcurrencyProbe::new("/data/", 2);
        let ds_data = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_store_params(data_probe.store_params(4))
                .load()
                .await
                .unwrap(),
        );
        let exec = SsTablePointLookupExec::try_new_many(ds_data.clone(), &keys, schema.clone())
            .unwrap()
            .with_io_parallelism_cap(2);
        let batches: Vec<RecordBatch> = exec
            .execute(0, ctx.clone())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 4);
        assert!(
            data_probe.peak_files() >= 2,
            "fragment takes did not overlap: peak={}",
            data_probe.peak_files()
        );
        assert!(data_probe.peak_files() <= 2);

        let cap1_probe = ConcurrencyProbe::new("/data/", 0).with_delay(Duration::from_millis(25));
        let ds_one = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_store_params(cap1_probe.store_params(4))
                .load()
                .await
                .unwrap(),
        );
        let exec_one = SsTablePointLookupExec::try_new_many(ds_one, &keys, schema)
            .unwrap()
            .with_io_parallelism_cap(1);
        let batches_one: Vec<RecordBatch> = exec_one
            .execute(0, ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches_one.len(), 4);
        assert_eq!(cap1_probe.peak_files(), 1);
    }

    #[tokio::test]
    async fn test_sstable_lookup_exec_corrupt_position_and_empty_inputs() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let ds = Arc::new(DatasetBuilder::from_uri(&uri).load().await.unwrap());
        let schema = ds.schema().clone();
        let ctx = Arc::new(TaskContext::default());

        // NULL keys and empty key set yield an empty batch.
        let exec_null = SsTablePointLookupExec::try_new_many(
            ds.clone(),
            &[ScalarValue::Int32(None)],
            schema.clone(),
        )
        .unwrap();
        let fut = exec_null
            .execute(0, ctx.clone())
            .unwrap()
            .try_collect::<Vec<_>>();
        assert_send(&fut);
        let out = fut.await.unwrap();
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        // Overwrite sidecar with an out-of-range position to verify corrupt-file error.
        let bad_schema = pk_schema();
        let mut bad_batches = Vec::new();
        for i in 0..20 {
            bad_batches.push(
                RecordBatch::try_new(
                    bad_schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![900 + i])),
                        Arc::new(StringArray::from(vec!["bad"])),
                    ],
                )
                .unwrap(),
            );
        }
        super::super::super::block_list::write_pk_sidecar(&uri, &bad_batches, &["id"])
            .await
            .unwrap();
        let ds_bad = Arc::new(DatasetBuilder::from_uri(&uri).load().await.unwrap());
        let err = matching_fragments(ds_bad, &[ScalarValue::Int32(Some(919))], 2)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "got {err:?}");
    }

    #[tokio::test]
    async fn test_matching_fragments_ignores_trailing_uncached_metadata_error() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let ds = Arc::new(DatasetBuilder::from_uri(&uri).load().await.unwrap());
        let mut manifest = (*ds.manifest).clone();
        // Force all fragments to miss cached physical_rows, then break only the
        // trailing fragment's data file so resolving its count fails.
        for frag in Arc::make_mut(&mut manifest.fragments) {
            frag.physical_rows = None;
        }
        let trailing_file = &manifest.fragments.last().unwrap().files[0].path;
        let trailing_path = ds
            .table_state
            .base
            .clone()
            .join("data")
            .join(trailing_file.as_str());
        ds.table_state.storage.delete(&trailing_path).await.unwrap();
        let mut ds_uncached = (*ds).clone();
        ds_uncached.manifest = Arc::new(manifest);
        let matched = matching_fragments(Arc::new(ds_uncached), &[ScalarValue::Int32(Some(1))], 2)
            .await
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].0.id(), 0);
        assert_eq!(matched[0].1, vec![1]);
    }

    #[tokio::test]
    async fn test_stream_matched_fragments_terminates_on_first_error() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let ds = Arc::new(DatasetBuilder::from_uri(&uri).load().await.unwrap());
        let fragments = ds.get_fragments();
        let first_file = &fragments[0].metadata().files[0].path;
        let first_path = ds
            .table_state
            .base
            .clone()
            .join("data")
            .join(first_file.as_str());
        ds.table_state.storage.delete(&first_path).await.unwrap();

        let matched = vec![
            (fragments[0].clone(), vec![1]),
            (fragments[1].clone(), vec![1]),
        ];
        let projection = Arc::new(ProjectionPlan::from_schema(ds.clone(), ds.schema()).unwrap());
        for concurrency in [1, 2] {
            let mut stream =
                stream_matched_fragments(matched.clone(), projection.clone(), concurrency);
            let first = stream.next().await;
            assert!(
                matches!(first, Some(Err(_))),
                "concurrency={concurrency}: expected Err, got {first:?}"
            );
            assert!(
                stream.next().await.is_none(),
                "concurrency={concurrency}: stream must terminate after first Err"
            );
        }
    }

    #[tokio::test]
    async fn test_matching_fragments_all_deleted_returns_empty() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let ds = Arc::new(DatasetBuilder::from_uri(&uri).load().await.unwrap());
        let keys: Vec<ScalarValue> = [10, 20, 30, 40]
            .into_iter()
            .map(|i| ScalarValue::Int32(Some(i)))
            .collect();
        let matched = matching_fragments(ds, &keys, 2).await.unwrap();
        assert!(
            matched.is_empty(),
            "all-deleted matches must yield empty vec"
        );
    }
}
