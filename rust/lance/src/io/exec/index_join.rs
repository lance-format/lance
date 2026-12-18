// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Equi-join a stream against a Lance table through scalar index lookups.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::compute::take;
use arrow_array::{
    Array, ArrayRef, RecordBatch, UInt32Array, UInt64Array,
    cast::AsArray,
    types::{UInt32Type, UInt64Type},
};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::JoinType;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
    execution_plan::{Boundedness, EmissionType},
    metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time},
    stream::{RecordBatchReceiverStream, RecordBatchStreamAdapter},
};
use datafusion_physical_expr::EquivalenceProperties;
use futures::{StreamExt, TryStreamExt};
use lance_arrow::DataTypeExt;
use lance_core::{
    Result,
    utils::{address::RowAddress, deletion::DeletionVector},
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;
use tokio::sync::mpsc::Sender;

use super::scalar_index::DistinctRowAddrs;
use super::utils::IndexMetrics;
use crate::Dataset;
use crate::datafusion::lookup_index::LookupIndex;
use crate::dataset::fragment::FileFragment;
use crate::dataset::write::merge_insert::analysis::AnalysisScope;
use crate::index::prefilter::DatasetPreFilter;

/// Distinct target rows the index matched, counted only during structured merge
/// analysis. Matches of rows the index does not cover, found through the
/// in-memory map, are not included, as the legacy path's index probe leaves
/// out its unindexed fragments; the scan of those rows is reported as target
/// reads instead.
pub const MAPPED_ROWS_METRIC: &str = "mapped_rows";

/// Number of index segments the join's lookups search.
pub const INDEX_SEGMENTS_METRIC: &str = "index_segments";

/// What [`IndexJoinExec`] joins against: a Lance table whose join column has
/// a lookup index.
#[derive(Debug)]
pub struct IndexJoinSpec {
    pub dataset: Arc<Dataset>,
    /// [`JoinType::Inner`] or [`JoinType::Right`], with the table on the left.
    pub join_type: JoinType,
    /// The index on the table's join column.
    pub key: Arc<LookupIndex>,
    /// The table columns the join emits ahead of the input's columns.
    pub output_columns: Vec<TargetColumn>,
}

/// A table column emitted by [`IndexJoinExec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetColumn {
    /// The join key. A matched row's key equals the input's, so it is copied
    /// from the input rather than read.
    Key,
    RowId,
    RowAddr,
}

/// Joins each input batch against a Lance table by looking its keys up in the
/// table's scalar index, so no table data is read for rows the index covers.
///
/// Output is the table's [`TargetColumn`]s followed by the input's columns,
/// the same as a hash join with the table on the left. Unmatched input rows
/// are kept, with null table columns, for [`JoinType::Right`]. Null keys never
/// match.
#[derive(Debug)]
pub struct IndexJoinExec {
    input: Arc<dyn ExecutionPlan>,
    spec: Arc<IndexJoinSpec>,
    /// Column of the join key in `input`.
    input_key: usize,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl IndexJoinExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        spec: Arc<IndexJoinSpec>,
        input_key: usize,
        schema: SchemaRef,
    ) -> Result<Self> {
        let expected_columns = spec.output_columns.len() + input.schema().fields().len();
        if schema.fields().len() != expected_columns {
            return Err(lance_core::Error::internal(format!(
                "IndexJoinExec output schema has {} columns, expected {expected_columns}",
                schema.fields().len()
            )));
        }
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            spec,
            input_key,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for IndexJoinExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "IndexJoin: type={}, index={}({})",
                    self.spec.join_type, self.spec.key.index_name, self.spec.key.column
                )?;
                Ok(())
            }
        }
    }
}

impl ExecutionPlan for IndexJoinExec {
    fn name(&self) -> &str {
        "IndexJoinExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        // TODO: Restore parallel probes once all workers share a byte budget
        // for expanded output, including batches waiting on the writer.
        vec![Distribution::SinglePartition]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "IndexJoinExec requires exactly one child".to_string(),
            ));
        }
        Ok(Arc::new(Self::try_new(
            children.remove(0),
            self.spec.clone(),
            self.input_key,
            self.schema.clone(),
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0
            || self
                .input
                .properties()
                .output_partitioning()
                .partition_count()
                != 1
        {
            return Err(DataFusionError::Internal(
                "IndexJoinExec requires one input partition and runs on partition 0".into(),
            ));
        }
        let batch_size = context.session_config().batch_size();
        let memory_pool = context.memory_pool().clone();
        let analysis = context.session_config().get_extension::<AnalysisScope>();
        let input = self.input.clone();
        let joiner = BatchJoiner {
            spec: self.spec.clone(),
            input_key: self.input_key,
            schema: self.schema.clone(),
            batch_size,
            index_metrics: IndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.spec.dataset.session, &context),
            mapped_rows: MetricBuilder::new(&self.metrics).counter(MAPPED_ROWS_METRIC, partition),
            join_time: MetricBuilder::new(&self.metrics).subset_time("join_time", partition),
            send_wait: Time::new(),
        };
        MetricBuilder::new(&self.metrics)
            .gauge(INDEX_SEGMENTS_METRIC, partition)
            .set(self.spec.key.segments);
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let spec = self.spec.clone();
        // The joiner runs in its own task because each lookup stream borrows
        // the index and metrics the task owns.
        let mut builder = RecordBatchReceiverStream::builder(self.schema.clone(), 2);
        let output = builder.tx();
        builder.spawn(async move {
            let mut prepared = Prepared::load(spec, &memory_pool, analysis).await?;
            let mut input = input.execute(0, context)?;
            while let Some(batch) = input.try_next().await? {
                joiner.join(batch, &mut prepared, &output).await?;
            }
            joiner.index_metrics.flush_io();
            Ok(())
        });
        let stream = builder.build().map(move |batch| {
            if let Ok(batch) = &batch {
                baseline.record_output(batch.num_rows());
            }
            batch
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[derive(Debug)]
struct Prepared {
    fragments: FragmentStates,
    lookup_filter: LookupFilter,
    // Only structured analysis needs to deduplicate hits across batches.
    mapped: Option<DistinctRowAddrs>,
}

/// Which index hits may match: deleted rows, rows outside
/// [`LookupIndex::coverage`] and overlay-stale rows may not.
#[derive(Debug)]
enum LookupFilter {
    /// For an index that reports row ids: the rows blocked, or `None` when
    /// nothing is.
    RowIds(Option<Arc<RowAddrMask>>),
    /// For an index that reports row addresses.
    RowAddrs(AddressFilter),
}

/// Filters the row addresses an index reports, loading a fragment's deletion
/// vector and row count only once a lookup hits it, so a sparse merge reads
/// the state of the fragments it touches rather than of the whole table.
#[derive(Debug)]
struct AddressFilter {
    /// The live fragments the index covers. A hit anywhere else is dropped:
    /// live fragments outside coverage are matched through the uncovered map,
    /// and a segment can still hold entries for fragments retired since,
    /// which neither the table nor the coverage lists.
    trusted: RoaringBitmap,
    key: Arc<LookupIndex>,
}

impl AddressFilter {
    fn new(fragments: &FragmentStates, key: Arc<LookupIndex>) -> Self {
        let trusted = fragments
            .ids()
            .filter(|&id| key.coverage.contains(id))
            .collect();
        Self { trusted, key }
    }

    /// Keep the hits that name a live, covered, undeleted and not stale row.
    /// A hit past its fragment's end means the index and the table disagree:
    /// dropping it would turn its source row into an insert of a duplicate
    /// key, so `unknown_row` builds the error returned instead.
    async fn retain(
        &self,
        fragments: &FragmentStates,
        input_rows: Vec<u32>,
        rows: Vec<u64>,
        unknown_row: impl Fn(RowAddress, &str) -> lance_core::Error,
    ) -> Result<(Vec<u32>, Vec<u64>)> {
        let hit = rows
            .iter()
            .map(|&row| RowAddress::from(row).fragment_id())
            .filter(|&id| self.trusted.contains(id))
            .collect::<RoaringBitmap>();
        let loaded = fragments.rows(&hit).await?;
        let mut kept = (
            Vec::with_capacity(rows.len()),
            Vec::with_capacity(rows.len()),
        );
        for (input_row, row) in input_rows.into_iter().zip(rows) {
            let addr = RowAddress::from(row);
            let Some(fragment) = loaded.get(&addr.fragment_id()) else {
                continue;
            };
            let offset = addr.row_offset();
            if u64::from(offset) >= fragment.physical_rows {
                return Err(unknown_row(
                    addr,
                    &format!("fragment has {} rows", fragment.physical_rows),
                ));
            }
            let deleted = fragment
                .deletion_vector
                .as_ref()
                .is_some_and(|deletions| deletions.contains(offset));
            let stale = self
                .key
                .stale_rows
                .get(&addr.fragment_id())
                .is_some_and(|offsets| offsets.contains(offset));
            if !deleted && !stale {
                kept.0.push(input_row);
                kept.1.push(row);
            }
        }
        Ok(kept)
    }
}

/// What the join reads about a live fragment, loaded the first time a match
/// lands in it.
#[derive(Debug)]
struct FragmentStates {
    dataset: Arc<Dataset>,
    /// Fragment id to its position in `dataset.fragments()` and `slots`.
    positions: HashMap<u32, usize>,
    slots: Vec<FragmentSlot>,
}

#[derive(Debug, Default)]
struct FragmentSlot {
    rows: OnceCell<Arc<LoadedFragment>>,
}

#[derive(Debug)]
struct LoadedFragment {
    physical_rows: u64,
    deletion_vector: Option<Arc<DeletionVector>>,
}

impl FragmentStates {
    fn new(dataset: Arc<Dataset>) -> Self {
        let positions = dataset
            .fragments()
            .iter()
            .enumerate()
            .map(|(position, fragment)| (fragment.id as u32, position))
            .collect();
        let slots = std::iter::repeat_with(FragmentSlot::default)
            .take(dataset.fragments().len())
            .collect();
        Self {
            dataset,
            positions,
            slots,
        }
    }

    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.positions.keys().copied()
    }

    /// The fragment's metadata and cells.
    fn get(&self, position: usize) -> (&Fragment, &FragmentSlot) {
        (&self.dataset.fragments()[position], &self.slots[position])
    }

    /// The row count and deletions of each live fragment in `ids`.
    async fn rows(&self, ids: &RoaringBitmap) -> Result<HashMap<u32, Arc<LoadedFragment>>> {
        let has_writer_version = self.dataset.manifest.writer_version.is_some();
        let positions = ids
            .iter()
            .filter_map(|id| Some((id, *self.positions.get(&id)?)))
            .collect::<Vec<_>>();
        futures::stream::iter(positions)
            .map(|(id, position)| async move {
                let (fragment, slot) = self.get(position);
                let loaded = slot
                    .rows
                    .get_or_try_init(|| async {
                        let fragment = FileFragment::new(self.dataset.clone(), fragment.clone());
                        // Older writers could record a wrong physical row count.
                        let physical_rows =
                            match (has_writer_version, fragment.metadata().physical_rows) {
                                (true, Some(rows)) => rows as u64,
                                _ => fragment.physical_rows().await? as u64,
                            };
                        let deletion_vector = if fragment.metadata().deletion_file.is_some() {
                            fragment.get_deletion_vector().await?
                        } else {
                            None
                        };
                        Ok::<_, lance_core::Error>(Arc::new(LoadedFragment {
                            physical_rows,
                            deletion_vector,
                        }))
                    })
                    .await?;
                Ok::<_, lance_core::Error>((id, loaded.clone()))
            })
            .buffer_unordered(self.dataset.table_state.object_store.io_parallelism())
            .try_collect()
            .await
    }
}

impl Prepared {
    async fn load(
        spec: Arc<IndexJoinSpec>,
        memory_pool: &Arc<dyn MemoryPool>,
        analysis: Option<Arc<AnalysisScope>>,
    ) -> DFResult<Self> {
        let fragments = FragmentStates::new(spec.dataset.clone());
        let lookup_filter = if spec.key.index.results_are_row_addresses() {
            LookupFilter::RowAddrs(AddressFilter::new(&fragments, spec.key.clone()))
        } else {
            LookupFilter::RowIds(Self::row_id_mask(&spec).await?)
        };
        let mapped = analysis.as_ref().map(|_| {
            DistinctRowAddrs::new(
                MemoryConsumer::new("IndexJoinExec mapped rows").register(memory_pool),
            )
        });
        Ok(Self {
            fragments,
            lookup_filter,
            mapped,
        })
    }

    async fn row_id_mask(spec: &IndexJoinSpec) -> Result<Option<Arc<RowAddrMask>>> {
        let dataset = spec.dataset.clone();
        let deletion_mask = match DatasetPreFilter::create_restricted_deletion_mask(
            dataset.clone(),
            spec.key.coverage.clone(),
            // Only indices whose results are row ids reach this mask.
            /*address_domain=*/
            false,
        ) {
            Some(mask) => Some(mask.await?),
            None => None,
        };
        let stale_block = if spec.key.stale_rows.is_empty() {
            None
        } else {
            Some(RowAddrMask::from_block(stale_row_addrs(spec)))
        };
        Ok(match (deletion_mask, stale_block) {
            (None, None) => None,
            (Some(mask), None) => Some(mask),
            (None, Some(block)) => Some(Arc::new(block)),
            (Some(mask), Some(block)) => Some(Arc::new(mask.as_ref().clone() & block)),
        })
    }
}

/// [`LookupIndex::stale_rows`] as row addresses.
fn stale_row_addrs(spec: &IndexJoinSpec) -> RowAddrTreeMap {
    let mut stale = RowAddrTreeMap::new();
    for (&fragment_id, offsets) in &spec.key.stale_rows {
        stale.insert_bitmap(fragment_id, offsets.clone());
    }
    stale
}

/// Bound the source data copied by each take, including repeated rows.
/// As in merge's sort path, an indivisible larger row travels alone.
const MAX_BATCH_BYTES: usize = 25 * 1024 * 1024;

struct ProbeBatch<'a> {
    input: RecordBatch,
    row_bytes: &'a [usize],
}

/// Bytes copied by a take of this range. View arrays share their backing
/// buffers even inside lists and structs, so only their descriptors count.
fn take_bytes(column: &dyn Array, rows: Range<usize>) -> Result<usize> {
    let n = rows.len();
    let start = rows.start;
    let end = rows.end;
    let data_type = column.data_type();
    if let Some(width) = data_type.byte_width_opt() {
        return Ok(n * width.max(1));
    }
    Ok(match data_type {
        DataType::Boolean | DataType::Null => n,
        DataType::Utf8View | DataType::BinaryView => n * 16,
        DataType::Dictionary(key, _) => n * key.byte_width_opt().unwrap_or(8),
        DataType::Utf8 | DataType::Binary => {
            let offsets = if *data_type == DataType::Utf8 {
                column.as_string::<i32>().value_offsets()
            } else {
                column.as_binary::<i32>().value_offsets()
            };
            n * 4 + (offsets[end] - offsets[start]) as usize
        }
        DataType::LargeUtf8 | DataType::LargeBinary => {
            let offsets = if *data_type == DataType::LargeUtf8 {
                column.as_string::<i64>().value_offsets()
            } else {
                column.as_binary::<i64>().value_offsets()
            };
            n * 8 + (offsets[end] - offsets[start]) as usize
        }
        DataType::Struct(_) => {
            let mut size = n;
            for child in column.as_struct().columns() {
                size += take_bytes(child.as_ref(), rows.clone())?;
            }
            size
        }
        DataType::List(_) => {
            let list = column.as_list::<i32>();
            let offsets = list.value_offsets();
            n * 4
                + take_bytes(
                    list.values().as_ref(),
                    offsets[start] as usize..offsets[end] as usize,
                )?
        }
        DataType::LargeList(_) => {
            let list = column.as_list::<i64>();
            let offsets = list.value_offsets();
            n * 8
                + take_bytes(
                    list.values().as_ref(),
                    offsets[start] as usize..offsets[end] as usize,
                )?
        }
        DataType::Map(_, _) => {
            let map = column.as_map();
            let offsets = map.value_offsets();
            n * 4
                + take_bytes(
                    map.entries(),
                    offsets[start] as usize..offsets[end] as usize,
                )?
        }
        DataType::FixedSizeList(_, width) => {
            let width = *width as usize;
            take_bytes(
                column.as_fixed_size_list().values().as_ref(),
                start * width..end * width,
            )?
        }
        _ => super::take::batch::array_size(column.slice(start, n).as_ref())?,
    })
}

/// A row limit alone cannot prevent repeated copies of a string from reaching 2 GiB.
/// Arrow uses signed 32-bit (`i32`) byte offsets for `Utf8` arrays, so the largest
/// possible end offset is 2 GiB minus one byte.
fn source_row_bytes(batch: &RecordBatch) -> Result<Vec<usize>> {
    let mut sizes = vec![0; batch.num_rows()];
    let mut fixed = 0;
    for column in batch.columns() {
        if let Some(width) = column.data_type().byte_width_opt() {
            fixed += width;
        } else {
            for (row, size) in sizes.iter_mut().enumerate() {
                *size += take_bytes(column.as_ref(), row..row + 1)?;
            }
        }
    }
    for size in &mut sizes {
        *size += fixed;
    }
    Ok(sizes)
}

fn batch_ranges(
    sizes: impl Iterator<Item = usize>,
    max_rows: usize,
) -> impl Iterator<Item = Range<usize>> {
    let mut sizes = sizes.peekable();
    let mut end = 0;
    std::iter::from_fn(move || {
        let start = end;
        let mut bytes = sizes.next()?;
        end += 1;
        while end - start < max_rows
            && let Some(&next) = sizes.peek()
        {
            if bytes.saturating_add(next) > MAX_BATCH_BYTES {
                break;
            }
            bytes += next;
            sizes.next();
            end += 1;
        }
        Some(start..end)
    })
}

struct BatchJoiner {
    spec: Arc<IndexJoinSpec>,
    input_key: usize,
    schema: SchemaRef,
    /// The most matches one output batch holds.
    batch_size: usize,
    index_metrics: IndexMetrics,
    mapped_rows: Count,
    /// Time spent joining, as the structured merge analysis reports it.
    join_time: Time,
    /// Time spent waiting for the consumer to take output.
    send_wait: Time,
}

impl BatchJoiner {
    /// Join one input batch, sending the output to `output` as it is built,
    /// and add the time it took, less any wait for the consumer, to
    /// `join_time`.
    async fn join(
        &self,
        batch: RecordBatch,
        prepared: &mut Prepared,
        output: &Sender<DFResult<RecordBatch>>,
    ) -> Result<()> {
        let start = Instant::now();
        let waited = self.send_wait.value();
        // Streaming inputs may ignore the session batch size. Limit the
        // lookup groups each index segment builds, even for one huge batch.
        for offset in (0..batch.num_rows()).step_by(self.batch_size) {
            let len = self.batch_size.min(batch.num_rows() - offset);
            let input = if len == batch.num_rows() {
                batch.clone()
            } else {
                batch.slice(offset, len)
            };
            let sizes = source_row_bytes(&input)?;
            for range in batch_ranges(sizes.iter().copied(), self.batch_size) {
                let probe = ProbeBatch {
                    input: if range.len() == len {
                        input.clone()
                    } else {
                        input.slice(range.start, range.len())
                    },
                    row_bytes: &sizes[range],
                };
                self.join_batch(probe, prepared, output).await?;
            }
        }
        let send_wait = Duration::from_nanos((self.send_wait.value() - waited) as u64);
        self.join_time
            .add_duration(start.elapsed().saturating_sub(send_wait));
        Ok(())
    }

    /// Matches arrive from the index in no particular order and are emitted
    /// in batches of at most [`Self::batch_size`] rows. For a right join, the
    /// input rows nothing matched follow once every match is known.
    async fn join_batch(
        &self,
        probe: ProbeBatch<'_>,
        prepared: &mut Prepared,
        output: &Sender<DFResult<RecordBatch>>,
    ) -> Result<()> {
        let batch = &probe.input;
        let keys = batch.column(self.input_key).clone();
        let mut matched = vec![false; batch.num_rows()];

        // (input row, row in the index's domain), not yet filtered or
        // resolved. Matches are resolved and sent once `batch_size` of them
        // are pending, so a key matching many rows is never held whole.
        let mut input_rows = Vec::new();
        let mut rows = Vec::new();
        let mut lookups = self
            .spec
            .key
            .index
            .lookup(keys.clone(), &self.index_metrics)?;
        while let Some(found) = lookups.try_next().await? {
            input_rows.extend_from_slice(found.column(0).as_primitive::<UInt32Type>().values());
            rows.extend_from_slice(found.column(1).as_primitive::<UInt64Type>().values());
            if rows.len() >= self.batch_size {
                let (input_rows, targets) = self
                    .resolve(
                        std::mem::take(&mut input_rows),
                        std::mem::take(&mut rows),
                        prepared,
                    )
                    .await?;
                self.send_matches(&probe, input_rows, targets, &mut matched, output)
                    .await?;
            }
        }
        drop(lookups);
        let (input_rows, targets) = self.resolve(input_rows, rows, prepared).await?;
        self.send_matches(&probe, input_rows, targets, &mut matched, output)
            .await?;

        if self.spec.join_type == JoinType::Right {
            let unmatched = (0..batch.num_rows() as u32)
                .filter(|&row| !matched[row as usize])
                .collect::<Vec<_>>();
            for unmatched in unmatched.chunks(self.batch_size) {
                let targets = vec![None; unmatched.len()];
                self.send(
                    output,
                    self.build_output(batch, &keys, unmatched, &targets)?,
                )
                .await?;
            }
        }
        Ok(())
    }

    /// Drop the matches the lookup filter blocks and give each remaining one
    /// its `(row id, row address)`.
    async fn resolve(
        &self,
        input_rows: Vec<u32>,
        rows: Vec<u64>,
        prepared: &mut Prepared,
    ) -> Result<(Vec<u32>, Vec<(u64, u64)>)> {
        let (input_rows, rows) = match &prepared.lookup_filter {
            LookupFilter::RowIds(mask) => input_rows
                .into_iter()
                .zip(rows)
                .filter(|(_, row)| mask.as_ref().is_none_or(|mask| mask.selected(*row)))
                .unzip(),
            LookupFilter::RowAddrs(filter) => {
                filter
                    .retain(&prepared.fragments, input_rows, rows, |addr, reason| {
                        self.unknown_row_error(addr, reason)
                    })
                    .await?
            }
        };

        // TODO: When integrating this join with merge insert, resolve stable row IDs
        // separately from physical addresses, since they can differ.
        let targets = rows.into_iter().map(|row| (row, row)).collect::<Vec<_>>();
        if let Some(mapped) = &mut prepared.mapped
            && !targets.is_empty()
        {
            // DistinctRowAddrs budgets one insertion per candidate, so pass
            // it a set even when many input rows matched the same target.
            let mut addresses = targets.iter().map(|&(_, addr)| addr).collect::<Vec<_>>();
            addresses.sort_unstable();
            addresses.dedup();
            self.mapped_rows
                .add(mapped.retain_unseen(&UInt64Array::from(addresses))?.len());
        }
        Ok((input_rows, targets))
    }

    /// Send `batch` downstream, timing any wait for the consumer.
    async fn send(&self, output: &Sender<DFResult<RecordBatch>>, batch: RecordBatch) -> Result<()> {
        let _wait = self.send_wait.timer();
        output
            .send(Ok(batch))
            .await
            .map_err(|_| lance_core::Error::internal("index join output was dropped".to_string()))
    }

    fn unknown_row_error(&self, addr: RowAddress, reason: &str) -> lance_core::Error {
        lance_core::Error::internal(format!(
            "index join: index '{}' matched fragment_id={} at physical_offset={}, \
             which is not a row of the table ({reason})",
            self.spec.key.index_name,
            addr.fragment_id(),
            addr.row_offset(),
        ))
    }

    async fn send_matches(
        &self,
        probe: &ProbeBatch<'_>,
        input_rows: Vec<u32>,
        targets: Vec<(u64, u64)>,
        matched: &mut [bool],
        output: &Sender<DFResult<RecordBatch>>,
    ) -> Result<()> {
        let batch = &probe.input;
        let keys = batch.column(self.input_key);
        for &row in &input_rows {
            matched[row as usize] = true;
        }
        let sizes = input_rows
            .iter()
            .copied()
            .map(|row| probe.row_bytes[row as usize]);
        for range in batch_ranges(sizes, self.batch_size) {
            let input_rows = &input_rows[range.clone()];
            let targets = &targets[range];
            let targets = targets.iter().copied().map(Some).collect::<Vec<_>>();
            self.send(
                output,
                self.build_output(batch, keys, input_rows, &targets)?,
            )
            .await?;
        }
        Ok(())
    }

    /// Output rows pairing input row `input_rows[i]` with table row
    /// `targets[i]`, given as `(row id, row address)`, or with nulls.
    fn build_output(
        &self,
        batch: &RecordBatch,
        keys: &ArrayRef,
        input_rows: &[u32],
        targets: &[Option<(u64, u64)>],
    ) -> Result<RecordBatch> {
        let input_rows = UInt32Array::from(input_rows.to_vec());
        let target_rows = input_rows
            .iter()
            .zip(targets)
            .map(|(row, target)| target.as_ref().and(row))
            .collect::<UInt32Array>();
        let mut columns = Vec::with_capacity(self.schema.fields().len());
        for column in &self.spec.output_columns {
            columns.push(match column {
                TargetColumn::Key => take(keys.as_ref(), &target_rows, None)?,
                TargetColumn::RowId => Arc::new(
                    targets
                        .iter()
                        .map(|target| target.map(|(row_id, _)| row_id))
                        .collect::<UInt64Array>(),
                ) as ArrayRef,
                TargetColumn::RowAddr => Arc::new(
                    targets
                        .iter()
                        .map(|target| target.map(|(_, row_addr)| row_addr))
                        .collect::<UInt64Array>(),
                ) as ArrayRef,
            });
        }
        for column in batch.columns() {
            columns.push(take(column.as_ref(), &input_rows, None)?);
        }
        Ok(RecordBatch::try_new(self.schema.clone(), columns)?)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Int64Type;
    use lance_datagen::array;

    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::prelude::{SessionConfig, SessionContext};

    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    use super::*;

    fn addr(fragment_id: u32, offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(fragment_id, offset))
    }

    /// A lookup index on `id` with the given coverage and stale rows.
    async fn lookup_index(
        dataset: &mut Dataset,
        coverage: RoaringBitmap,
        stale_rows: HashMap<u32, RoaringBitmap>,
    ) -> Arc<LookupIndex> {
        dataset
            .create_index(
                &["id"],
                lance_index::IndexType::BTree,
                None,
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let mut key =
            crate::datafusion::lookup_index::load_lookup_index(&Arc::new(dataset.clone()), "id")
                .await
                .unwrap()
                .unwrap();
        assert_eq!(key.column, "id");
        assert_eq!(key.index_name, "id_idx");
        assert_eq!(key.segments, 1);
        assert_eq!(
            key.coverage,
            dataset
                .fragments()
                .iter()
                .map(|f| f.id as u32)
                .collect::<RoaringBitmap>()
        );
        assert!(key.stale_rows.is_empty());
        assert!(
            key.index
                .lookup(
                    arrow_array::new_empty_array(&arrow_schema::DataType::Int64),
                    &lance_index::metrics::NoOpMetricsCollector
                )
                .is_ok()
        );
        assert!(key.measured_key_bytes.is_none_or(|width| width > 0.0));
        key.coverage = coverage;
        key.stale_rows = stale_rows;
        Arc::new(key)
    }

    #[rstest::rstest]
    #[case::null_keys_never_match(
        JoinType::Right,
        vec![None, Some(2)],
        None,
        vec![None, Some(2)],
        vec![(None, None, None), (Some(2), Some(2), Some(addr(0, 1)))],
    )]
    #[case::right_join_only_deleted_matches(
        JoinType::Right,
        vec![Some(1), Some(2)],
        Some("id = 1"),
        vec![Some(1), Some(2)],
        vec![(Some(1), None, None), (Some(2), Some(2), Some(addr(0, 1)))],
    )]
    #[case::one_source_multiple_target_matches(
        JoinType::Right,
        vec![Some(1), Some(2), Some(1)],
        None,
        vec![Some(1)],
        vec![(Some(1), Some(1), Some(addr(0, 0))), (Some(1), Some(1), Some(addr(0, 2)))],
    )]
    #[case::inner_join_excludes_unmatched(
        JoinType::Inner,
        vec![Some(1), Some(2)],
        None,
        vec![Some(3), Some(2)],
        vec![(Some(2), Some(2), Some(addr(0, 1)))],
    )]
    #[tokio::test]
    async fn test_index_join_rows(
        #[case] join_type: JoinType,
        #[case] target_ids: Vec<Option<i64>>,
        #[case] delete: Option<&str>,
        #[case] source_ids: Vec<Option<i64>>,
        #[case] expected: Vec<(Option<i64>, Option<i64>, Option<u64>)>,
    ) {
        use arrow_array::{RecordBatchIterator, record_batch};
        use arrow_schema::{Field, Schema};

        let target = record_batch!(("id", Int64, target_ids)).unwrap();
        let schema = target.schema();
        let reader = RecordBatchIterator::new([Ok(target)], schema);
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        let key = lookup_index(&mut dataset, RoaringBitmap::from_iter([0]), HashMap::new()).await;
        // Keep the hit in the index so the join must filter it before marking a match.
        if let Some(predicate) = delete {
            dataset.delete(predicate).await.unwrap();
        }
        let spec = Arc::new(IndexJoinSpec {
            dataset: Arc::new(dataset),
            key,
            join_type,
            output_columns: vec![TargetColumn::Key, TargetColumn::RowAddr],
        });
        let source = record_batch!(("id", Int64, source_ids)).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("addr", DataType::UInt64, true),
            source.schema().field(0).clone(),
        ]));
        let input =
            MemorySourceConfig::try_new_exec(&[vec![source.clone()]], source.schema(), None)
                .unwrap();
        let join = IndexJoinExec::try_new(input, spec, 0, schema).unwrap();
        let mut output = join.execute(0, SessionContext::new().task_ctx()).unwrap();
        let mut actual = Vec::new();
        while let Some(batch) = output.try_next().await.unwrap() {
            let source = batch["id"].as_primitive::<Int64Type>();
            let key = batch["key"].as_primitive::<Int64Type>();
            let addr = batch["addr"].as_primitive::<UInt64Type>();
            actual.extend(
                source
                    .iter()
                    .zip(key)
                    .zip(addr)
                    .map(|((s, k), a)| (s, k, a)),
            );
        }
        // Index hits can arrive in any order.
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_oversized_row_travels_alone() {
        let sizes = [1, MAX_BATCH_BYTES + 1, 1, 1];
        let ranges = batch_ranges(sizes.into_iter(), sizes.len()).collect::<Vec<_>>();
        assert_eq!(ranges, vec![0..1, 1..2, 2..4]);
    }

    #[test]
    fn test_wide_row_fanout() {
        let payload = "x".repeat(256 * 1024);
        let batch = arrow_array::record_batch!(("payload", Utf8, [payload.as_str()])).unwrap();
        let sizes = source_row_bytes(&batch).unwrap();
        let ranges = batch_ranges(std::iter::repeat_n(sizes[0], 8192), 8192).collect::<Vec<_>>();
        assert!(
            ranges
                .iter()
                .all(|range| range.len() * sizes[0] <= MAX_BATCH_BYTES)
        );
        assert_eq!(ranges.iter().map(Range::len).sum::<usize>(), 8192);
    }

    #[tokio::test]
    async fn test_analysis_reserves_only_distinct_index_hits() {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(10))
            .await
            .unwrap();
        let key = lookup_index(
            &mut dataset,
            RoaringBitmap::from_iter([0, 1]),
            HashMap::new(),
        )
        .await;
        let scope = Arc::new(AnalysisScope::new(dataset.uri()));
        // Charging each of 1024 occurrences would require 256 KiB.
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(128 * 1024)))
            .build_arc()
            .unwrap();
        let ctx = SessionContext::new_with_config_rt(
            SessionConfig::new()
                .with_batch_size(1024)
                .with_extension(scope.clone()),
            runtime,
        )
        .task_ctx();
        let spec = Arc::new(IndexJoinSpec {
            key,
            join_type: JoinType::Right,
            output_columns: vec![
                TargetColumn::Key,
                TargetColumn::RowId,
                TargetColumn::RowAddr,
            ],
            dataset: Arc::new(dataset),
        });
        let batch = arrow_array::record_batch!(("id", Int64, vec![1; 1024])).unwrap();
        let tail = arrow_array::record_batch!(("id", Int64, [1, 2, 21, 22])).unwrap();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone(), tail]], batch.schema(), None)
                .unwrap();
        use arrow_schema::{Field, Schema};
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("row_id", DataType::UInt64, true),
            Field::new("addr", DataType::UInt64, true),
            batch.schema().field(0).clone(),
        ]));
        let join = IndexJoinExec::try_new(input, spec, 0, schema).unwrap();
        let output = join
            .execute(0, ctx.clone())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            output.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1028
        );
        assert_eq!(
            join.metrics()
                .unwrap()
                .sum_by_name(MAPPED_ROWS_METRIC)
                .unwrap()
                .as_usize(),
            2
        );
        let unmatched = output.last().unwrap();
        assert_eq!(unmatched.num_rows(), 2);
        for column in &unmatched.columns()[..3] {
            assert_eq!(column.null_count(), 2);
        }
        assert_eq!(ctx.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn test_address_filter_keeps_only_live_covered_rows() {
        // Three fragments of 10 rows; fragment 1 is then deleted whole, and
        // row 3 of fragment 2 is deleted.
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(10))
            .await
            .unwrap();
        dataset
            .delete("id >= 10 AND id < 20 OR id = 23")
            .await
            .unwrap();
        assert_eq!(
            dataset.fragments().iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        // Coverage pruned of the retired fragment 1, as publication leaves
        // it, though the index still holds that fragment's entries.
        let key = lookup_index(
            &mut dataset,
            RoaringBitmap::from_iter([0, 2]),
            HashMap::from([(0, RoaringBitmap::from_iter([4]))]),
        )
        .await;
        let fragments = FragmentStates::new(Arc::new(dataset));
        let filter = AddressFilter::new(&fragments, key);

        let rows = vec![
            addr(0, 1),
            addr(0, 4), // overlay-stale
            addr(1, 2), // retired fragment
            addr(2, 3), // deleted
            addr(2, 9),
            addr(5, 0), // never existed
        ];
        let input_rows = (0..rows.len() as u32).collect();
        let (input_rows, rows) = filter
            .retain(&fragments, input_rows, rows, |addr, reason| {
                panic!("unexpected unknown row {addr:?}: {reason}")
            })
            .await
            .unwrap();
        assert_eq!(input_rows, vec![0, 4]);
        assert_eq!(rows, vec![addr(0, 1), addr(2, 9)]);
        // Only the fragments hit, and trusted, were loaded.
        let mut loaded = fragments
            .positions
            .iter()
            .filter(|&(_, &position)| fragments.slots[position].rows.initialized())
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        loaded.sort_unstable();
        assert_eq!(loaded, vec![0, 2]);

        let err = filter
            .retain(&fragments, vec![0], vec![addr(0, 10)], |addr, reason| {
                lance_core::Error::internal(format!("{addr:?} {reason}"))
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("fragment has 10 rows"), "{err}");
    }
}
