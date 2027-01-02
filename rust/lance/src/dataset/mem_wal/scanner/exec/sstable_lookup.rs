// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve a flushed primary key before reading its projected payload.

use std::fmt;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{
    DataType, Field as ArrowField, Schema as ArrowSchema, SchemaBuilder, SchemaRef,
};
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
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::{Field as LanceField, Schema};
use lance_core::{Error, Result};
use lance_core::{ROW_ADDR, ROW_ADDR_FIELD};
use lance_datafusion::projection::ProjectionPlan;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{SargableQuery, SearchResult};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_select::{RowAddrSelection, RowAddrTreeMap};

use crate::Dataset;
use crate::dataset::blob::BlobV2BatchRewritePlan;
use crate::dataset::fragment::{BaseSchedulers, FileFragment, FragReadConfig};
use crate::dataset::mem_wal::scanner::block_list::{load_pk_index_with_scheduler, on_disk_pk_key};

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
    /// Set to return blob columns writer-prepared rather than as descriptors.
    prepared_blobs: Option<Arc<BlobV2BatchRewritePlan>>,
    properties: Arc<PlanProperties>,
    /// Optional per-exec fragment concurrency cap used when multiple SSTables
    /// share the backing store's `io_parallelism` budget.
    frag_concurrency_cap: Option<usize>,
    /// Optional per-exec read-ahead buffer budget used when multiple SSTables
    /// share the scan's default read-ahead allowance.
    io_buffer_size: Option<u64>,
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

    /// Override the shared scheduler's read-ahead buffer budget (in bytes).
    pub(in crate::dataset::mem_wal::scanner) fn with_io_buffer_size(mut self, bytes: u64) -> Self {
        self.io_buffer_size = Some(bytes.max(1));
        self
    }

    fn with_keys(dataset: Arc<Dataset>, keys: PkLookupKeys, projection: Schema) -> Result<Self> {
        let projection = Arc::new(ProjectionPlan::from_schema(dataset.clone(), &projection)?);
        let schema = Arc::new(projection.output_schema()?);
        Ok(Self {
            dataset,
            keys,
            projection,
            prepared_blobs: None,
            properties: Arc::new(lookup_properties(schema)),
            frag_concurrency_cap: None,
            io_buffer_size: None,
        })
    }

    /// Return blob columns in the writer-prepared layout: an inline payload as
    /// bytes, any other as a reference to its stored payload.
    pub(in crate::dataset::mem_wal::scanner) fn with_prepared_blobs(mut self) -> Result<Self> {
        let output_schema = self.schema();
        // Narrow non-blob struct children to what this lookup projects while
        // keeping every dataset field's id and Blob v2 metadata intact.
        let projected_schema = narrow_lance_schema(self.dataset.schema(), output_schema.as_ref());
        // Skip the `_rowaddr` read and rewrite pass when no Blob v2 column is projected.
        if !projected_schema.fields_pre_order().any(|f| f.is_blob_v2()) {
            return Ok(self);
        }
        let mut scanned = SchemaBuilder::from(output_schema.as_ref());
        scanned.push(ROW_ADDR_FIELD.clone());
        let plan =
            BlobV2BatchRewritePlan::try_new(&projected_schema, &scanned.finish(), false, true)?;
        self.properties = Arc::new(lookup_properties(plan.output_schema().clone()));
        self.prepared_blobs = Some(Arc::new(plan));
        Ok(self)
    }

    /// Whether this exec rewrites projected Blob v2 columns during execution.
    pub(in crate::dataset::mem_wal::scanner) fn has_prepared_blob_rewrite(&self) -> bool {
        self.prepared_blobs.is_some()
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
        let prepared_blobs = self.prepared_blobs.clone();
        let schema = self.schema();
        // Stop stream adapters' Send proofs at a trait object rather than
        // repeatedly traversing the row read's nested future types.
        let has_budget_cap = self.frag_concurrency_cap.is_some() || self.io_buffer_size.is_some();
        let stream: BatchStream = match keys {
            PkLookupKeys::Single(key) => {
                let io_cap = effective_frag_concurrency(&dataset, self.frag_concurrency_cap);
                let io_buffer_size = self
                    .io_buffer_size
                    .unwrap_or_else(SchedulerConfig::default_io_buffer_bytes);
                let lookup: futures::future::BoxFuture<'static, DFResult<RecordBatch>> =
                    Box::pin(async move {
                        take_matching_row(
                            dataset,
                            key,
                            projection,
                            prepared_blobs,
                            io_cap,
                            io_buffer_size,
                            has_budget_cap,
                        )
                        .await
                        .map_err(Into::into)
                    });
                Box::pin(futures::stream::once(lookup))
            }
            PkLookupKeys::Many(keys) => {
                let empty_schema = schema.clone();
                let frag_concurrency =
                    effective_frag_concurrency(&dataset, self.frag_concurrency_cap);
                let io_buffer_size = self
                    .io_buffer_size
                    .unwrap_or_else(SchedulerConfig::default_io_buffer_bytes);
                let plan_stream: BoxFuture<'static, DFResult<BatchStream>> = Box::pin(async move {
                    let read_config = shared_frag_read_config(
                        dataset.table_state.storage.clone(),
                        frag_concurrency,
                        io_buffer_size,
                    );
                    let index_scheduler = has_budget_cap
                        .then(|| read_config.scan_scheduler.clone())
                        .flatten();
                    let matched = matching_fragments(
                        dataset.clone(),
                        &keys,
                        frag_concurrency,
                        index_scheduler,
                    )
                    .await
                    .map_err(DataFusionError::from)?;
                    let inner: BatchStream = if matched.is_empty() {
                        let empty = RecordBatch::new_empty(empty_schema);
                        Box::pin(futures::stream::once(async move { Ok(empty) }))
                    } else {
                        stream_matched_fragments(
                            dataset,
                            matched,
                            projection,
                            prepared_blobs,
                            frag_concurrency,
                            read_config,
                        )
                    };
                    Ok(inner)
                });
                Box::pin(futures::stream::once(plan_stream).try_flatten())
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

fn lookup_properties(schema: SchemaRef) -> PlanProperties {
    PlanProperties::new(
        EquivalenceProperties::new(schema),
        Partitioning::UnknownPartitioning(1),
        EmissionType::Incremental,
        Boundedness::Bounded,
    )
}

/// Narrow non-blob `Struct` children in `dataset_schema` to match the fields
/// projected in `projected`, preserving every dataset field id and Blob v2
/// extension metadata verbatim.
fn narrow_lance_schema(dataset_schema: &Schema, projected: &ArrowSchema) -> Schema {
    fn narrow_field(field: &LanceField, projected: &ArrowField) -> LanceField {
        if field.is_blob_v2() || field.is_blob() {
            return field.clone();
        }
        match (field.data_type(), projected.data_type()) {
            (DataType::Struct(_), DataType::Struct(projected_children)) => {
                let mut narrowed = field.clone();
                narrowed.children = projected_children
                    .iter()
                    .filter_map(|proj_child| {
                        field
                            .children
                            .iter()
                            .find(|c| c.name == *proj_child.name())
                            .map(|child| narrow_field(child, proj_child))
                    })
                    .collect();
                narrowed
            }
            (DataType::List(_), DataType::List(proj_item))
            | (DataType::LargeList(_), DataType::LargeList(proj_item)) => {
                let mut narrowed = field.clone();
                if let Some(child) = narrowed.children.first_mut() {
                    *child = narrow_field(child, proj_item);
                }
                narrowed
            }
            _ => field.clone(),
        }
    }

    let mut narrowed = dataset_schema.clone();
    narrowed.fields = projected
        .fields()
        .iter()
        .filter_map(|proj_field| {
            // Match top-level field names literally rather than via
            // `Schema::field`, which parses `.` as a nested path.
            dataset_schema
                .fields
                .iter()
                .find(|field| field.name == *proj_field.name())
                .map(|field| narrow_field(field, proj_field))
        })
        .collect();
    narrowed
}

/// Take `offsets` of `fragment` as one projected batch.
async fn take_projected(
    dataset: &Arc<Dataset>,
    fragment: &FileFragment,
    offsets: &[u32],
    projection: &ProjectionPlan,
    prepared_blobs: Option<&BlobV2BatchRewritePlan>,
    read_config: FragReadConfig,
) -> Result<RecordBatch> {
    // Dataset-level takes convert JSONB to Arrow JSON. Keep the storage
    // representation here for generation reconciliation.
    let physical = projection.physical_projection.to_bare_schema();
    let Some(prepared_blobs) = prepared_blobs else {
        let batch = fragment.take_rows(offsets, &physical, read_config).await?;
        return projection.project_batch(batch).await;
    };
    // A descriptor only locates its payload together with the row's address.
    let batch = fragment
        .take_rows(offsets, &physical, read_config.with_row_address(true))
        .await?;
    let row_addrs = batch
        .column_by_name(ROW_ADDR)
        .ok_or_else(|| Error::internal(format!("missing {ROW_ADDR} column in SSTable take batch")))?
        .clone();
    let projected = projection
        .project_batch(batch.drop_column(ROW_ADDR)?)
        .await?;
    let scanned = projected.try_with_column(ROW_ADDR_FIELD.clone(), row_addrs)?;
    prepared_blobs.transform_batch(dataset, scanned).await
}

fn effective_frag_concurrency(dataset: &Dataset, cap: Option<usize>) -> usize {
    let store_cap = dataset.table_state.storage.io_parallelism().max(1);
    cap.map_or(store_cap, |c| c.min(store_cap)).max(1)
}

/// Build a [`FragReadConfig`] backed by one shared [`ScanScheduler`] enforcing
/// both `io_parallelism` (using the standard scheduler even when
/// `LANCE_USE_LITE_SCHEDULER` is set) and `io_buffer_size` across all fragment
/// takes in this exec.
fn shared_frag_read_config(
    storage: Arc<Storage>,
    io_parallelism: usize,
    io_buffer_size: u64,
) -> FragReadConfig {
    let cap = NonZeroU32::new(u32::try_from(io_parallelism.max(1)).unwrap_or(u32::MAX))
        .expect("io_parallelism is clamped to >= 1");
    let scheduler =
        ScanScheduler::new_with_io_parallelism(storage, SchedulerConfig::new(io_buffer_size), cap);
    FragReadConfig::default()
        .with_scan_scheduler(scheduler)
        .with_base_schedulers(BaseSchedulers::new(io_buffer_size))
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
    prepared_blobs: Option<Arc<BlobV2BatchRewritePlan>>,
    io_parallelism: usize,
    io_buffer_size: u64,
    use_shared_index_scheduler: bool,
) -> Result<RecordBatch> {
    let empty = || -> Result<RecordBatch> {
        let schema = match &prepared_blobs {
            Some(plan) => plan.output_schema().clone(),
            None => Arc::new(projection.output_schema()?),
        };
        Ok(RecordBatch::new_empty(schema))
    };
    if key.is_null() {
        return empty();
    }
    let read_config = if use_shared_index_scheduler {
        shared_frag_read_config(
            dataset.table_state.storage.clone(),
            io_parallelism,
            io_buffer_size,
        )
    } else {
        FragReadConfig::default()
    };
    let index_scheduler = use_shared_index_scheduler
        .then(|| read_config.scan_scheduler.clone())
        .flatten();
    let index = load_pk_index_with_scheduler(&dataset, index_scheduler).await?;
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
    for fragment in dataset.load_file_fragments().await? {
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
                return take_projected(
                    &dataset,
                    &fragment,
                    &[offset],
                    &projection,
                    prepared_blobs.as_deref(),
                    read_config,
                )
                .await;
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
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<Vec<(FileFragment, Vec<u32>)>> {
    let index = load_pk_index_with_scheduler(&dataset, scheduler).await?;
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

    let fragments = dataset.load_file_fragments().await?;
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
    dataset: Arc<Dataset>,
    matched: Vec<(FileFragment, Vec<u32>)>,
    projection: Arc<ProjectionPlan>,
    prepared_blobs: Option<Arc<BlobV2BatchRewritePlan>>,
    take_concurrency: usize,
    read_config: FragReadConfig,
) -> Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>> {
    let futs = matched.into_iter().map(move |(fragment, offsets)| {
        let (dataset, projection) = (dataset.clone(), projection.clone());
        let prepared_blobs = prepared_blobs.clone();
        let read_config = read_config.clone();
        let fut: BoxFuture<'static, DFResult<RecordBatch>> = Box::pin(async move {
            take_projected(
                &dataset,
                &fragment,
                &offsets,
                &projection,
                prepared_blobs.as_deref(),
                read_config,
            )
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

    pub(in crate::dataset::mem_wal::scanner) fn concurrency_requests_probe(
        match_substr: &'static str,
        group_before: Option<&'static str>,
        barrier_count: usize,
        delay: std::time::Duration,
        io_parallelism: usize,
    ) -> (
        lance_io::storage::StorageParams,
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    ) {
        let probe = tests::ConcurrencyProbe::new(match_substr, barrier_count)
            .with_delay(delay)
            .with_group_before(group_before);
        let peak_files = probe.peak_counter();
        let peak_requests = probe.peak_requests_counter();
        (
            probe.store_params(io_parallelism),
            peak_files,
            peak_requests,
        )
    }

    pub(in crate::dataset::mem_wal::scanner) fn concurrency_total_requests_probe(
        match_substr: &'static str,
        io_parallelism: usize,
    ) -> (
        lance_io::storage::StorageParams,
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    ) {
        let probe = tests::ConcurrencyProbe::new(match_substr, 0);
        let peak_requests = probe.peak_requests_counter();
        let total_requests = probe.total_requests_counter();
        (
            probe.store_params(io_parallelism),
            peak_requests,
            total_requests,
        )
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

    /// Test-only store wrapper that records peak distinct-file concurrency and
    /// peak active-request concurrency (including multiple reads of one file)
    /// for paths containing `match_substr`, and optionally holds the first
    /// `barrier_count` distinct matching files until all overlap in flight.
    #[derive(Debug)]
    pub(in crate::dataset::mem_wal::scanner) struct ConcurrencyProbe {
        match_substr: &'static str,
        group_before: Option<&'static str>,
        barrier_count: usize,
        delay: Duration,
        in_flight: Mutex<HashMap<String, usize>>,
        seen_distinct: Mutex<HashSet<String>>,
        active_requests: AtomicUsize,
        total_requests: Arc<AtomicUsize>,
        peak_files: Arc<AtomicUsize>,
        peak_requests: Arc<AtomicUsize>,
        notify: Notify,
    }

    impl ConcurrencyProbe {
        pub fn new(match_substr: &'static str, barrier_count: usize) -> Arc<Self> {
            Arc::new(Self {
                match_substr,
                group_before: None,
                barrier_count,
                delay: Duration::ZERO,
                in_flight: Mutex::new(HashMap::new()),
                seen_distinct: Mutex::new(HashSet::new()),
                active_requests: AtomicUsize::new(0),
                total_requests: Arc::new(AtomicUsize::new(0)),
                peak_files: Arc::new(AtomicUsize::new(0)),
                peak_requests: Arc::new(AtomicUsize::new(0)),
                notify: Notify::new(),
            })
        }

        pub fn with_delay(mut self: Arc<Self>, delay: Duration) -> Arc<Self> {
            Arc::get_mut(&mut self).unwrap().delay = delay;
            self
        }

        pub fn with_group_before(mut self: Arc<Self>, marker: Option<&'static str>) -> Arc<Self> {
            Arc::get_mut(&mut self).unwrap().group_before = marker;
            self
        }

        pub fn peak_files(&self) -> usize {
            self.peak_files.load(Ordering::SeqCst)
        }

        pub fn peak_requests(&self) -> usize {
            self.peak_requests.load(Ordering::SeqCst)
        }

        pub fn total_requests(&self) -> usize {
            self.total_requests.load(Ordering::SeqCst)
        }

        pub fn peak_counter(&self) -> Arc<AtomicUsize> {
            self.peak_files.clone()
        }

        pub fn peak_requests_counter(&self) -> Arc<AtomicUsize> {
            self.peak_requests.clone()
        }

        pub fn total_requests_counter(&self) -> Arc<AtomicUsize> {
            self.total_requests.clone()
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
            let key = match self.group_before {
                Some(marker) => loc
                    .split_once(marker)
                    .map_or(loc, |(prefix, _)| prefix)
                    .to_string(),
                None => loc.to_string(),
            };
            self.total_requests.fetch_add(1, Ordering::SeqCst);
            let reqs = self.active_requests.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_requests.fetch_max(reqs, Ordering::SeqCst);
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
            self.probe.active_requests.fetch_sub(1, Ordering::SeqCst);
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
        let err = matching_fragments(ds_bad, &[ScalarValue::Int32(Some(919))], 2, None)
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
        let matched = matching_fragments(
            Arc::new(ds_uncached),
            &[ScalarValue::Int32(Some(1))],
            2,
            None,
        )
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
            let read_config = shared_frag_read_config(
                ds.table_state.storage.clone(),
                concurrency,
                SchedulerConfig::default_io_buffer_bytes(),
            );
            let mut stream = stream_matched_fragments(
                ds.clone(),
                matched.clone(),
                projection.clone(),
                None,
                concurrency,
                read_config,
            );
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
    async fn test_sstable_lookup_exec_wide_take_respects_request_budget() {
        let meta = HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]);
        let mut fields = vec![Field::new("id", DataType::Int32, false).with_metadata(meta)];
        for i in 0..8 {
            fields.push(Field::new(format!("c{i}"), DataType::Utf8, true));
        }
        let schema = Arc::new(ArrowSchema::new(fields));
        let mut columns: Vec<Arc<dyn arrow_array::Array>> =
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))];
        for i in 0..8 {
            let vals: Vec<String> = (1..=4).map(|r| format!("col{i}_row{r}")).collect();
            columns.push(Arc::new(StringArray::from(vals)));
        }
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();

        let temp = tempfile::tempdir().unwrap();
        let base_uri = Url::from_directory_path(temp.path())
            .unwrap()
            .to_string()
            .trim_end_matches('/')
            .to_string();
        let uri = format!("{base_uri}/_mem_wal/{}/gen_wide", Uuid::new_v4());
        let reader = RecordBatchIterator::new([Ok(batch.clone())], schema);
        let ds = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.get_fragments().len(), 2);
        super::super::super::block_list::write_pk_sidecar(&uri, &[batch], &["id"])
            .await
            .unwrap();

        let keys: Vec<ScalarValue> = [1, 2, 3, 4]
            .into_iter()
            .map(|i| ScalarValue::Int32(Some(i)))
            .collect();
        let ctx = Arc::new(TaskContext::default());

        for cap in [1usize, 2usize] {
            let probe = ConcurrencyProbe::new("/data/", 0).with_delay(Duration::from_millis(25));
            let ds = Arc::new(
                DatasetBuilder::from_uri(&uri)
                    .with_store_params(probe.store_params(2))
                    .load()
                    .await
                    .unwrap(),
            );
            let exec = SsTablePointLookupExec::try_new_many(ds.clone(), &keys, ds.schema().clone())
                .unwrap()
                .with_io_parallelism_cap(cap);
            let fut = exec
                .execute(0, ctx.clone())
                .unwrap()
                .try_collect::<Vec<_>>();
            assert_send(&fut);
            let batches = fut.await.unwrap();
            let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, 4, "cap={cap}: expected all 4 rows");
            let peak_reqs = probe.peak_requests();
            assert!(
                peak_reqs <= cap,
                "cap={cap}: wide 2-frag x 8-col take exceeded request budget: peak_requests={peak_reqs}"
            );
            assert!(
                peak_reqs >= 1,
                "cap={cap}: expected at least 1 data read request"
            );
        }
    }

    #[tokio::test]
    async fn test_sstable_lookup_reuses_warm_pk_index_state_cache() {
        let (_temp, uri) = write_four_frag_sstable_with_dvs().await;
        let keys: Vec<ScalarValue> = [1, 2, 3, 4]
            .into_iter()
            .map(|i| ScalarValue::Int32(Some(i)))
            .collect();
        let ctx = Arc::new(TaskContext::default());

        let run_lookup = |session: Arc<crate::session::Session>,
                          probe: Arc<ConcurrencyProbe>,
                          capped: bool| {
            let uri = uri.clone();
            let keys = keys.clone();
            let ctx = ctx.clone();
            async move {
                let ds = Arc::new(
                    DatasetBuilder::from_uri(&uri)
                        .with_session(session)
                        .with_store_params(probe.store_params(2))
                        .load()
                        .await
                        .unwrap(),
                );
                let mut exec =
                    SsTablePointLookupExec::try_new_many(ds.clone(), &keys, ds.schema().clone())
                        .unwrap();
                if capped {
                    exec = exec.with_io_parallelism_cap(1);
                }
                let batches: Vec<RecordBatch> =
                    exec.execute(0, ctx).unwrap().try_collect().await.unwrap();
                let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(total_rows, 4);
            }
        };

        for capped in [false, true] {
            let session = Arc::new(crate::session::Session::default());
            // Reuse one probe across cold and warm runs so reads issued through
            // any cached reader holding the cold store remain observable.
            let probe = ConcurrencyProbe::new("_pk_index", 0);

            run_lookup(session.clone(), probe.clone(), capped).await;
            let after_cold = probe.total_requests();
            assert!(
                after_cold >= 1,
                "capped={capped}: expected cold _pk_index read"
            );

            run_lookup(session.clone(), probe.clone(), capped).await;
            assert_eq!(
                probe.total_requests() - after_cold,
                0,
                "capped={capped}: warm lookup must reuse cached BTreeIndexState with 0 _pk_index reads"
            );

            run_lookup(session, probe.clone(), !capped).await;
            assert_eq!(
                probe.total_requests() - after_cold,
                0,
                "capped={capped} -> {}: cross-arm warm lookup must reuse cached BTreeIndexState",
                !capped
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
        let matched = matching_fragments(ds, &keys, 2, None).await.unwrap();
        assert!(
            matched.is_empty(),
            "all-deleted matches must yield empty vec"
        );
    }
}
