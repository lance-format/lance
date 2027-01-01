// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Equi-join a stream against a Lance table through scalar index lookups.

use std::collections::HashMap;
use std::hash::BuildHasher;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::compute::take;
use arrow_array::{
    Array, ArrayRef, RecordBatch, UInt32Array, UInt64Array,
    cast::AsArray,
    types::{UInt32Type, UInt64Type},
};
use arrow_row::{Row, RowConverter, Rows, SortField};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{JoinSide, JoinType};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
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
    ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, Result,
    datatypes::{Projection, escape_field_path_for_project},
    utils::{address::RowAddress, deletion::DeletionVector},
};
use lance_index::metrics::MetricsCollector;
use lance_io::scheduler::ScanStats;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::Fragment;
use lance_table_runtime::rowids::resolve::resolve_row_ids;
use lance_table_runtime::{TakeOptions, TakeSelection};
use roaring::RoaringBitmap;
use rustc_hash::FxBuildHasher;
use tokio::sync::OnceCell;
use tokio::sync::mpsc::Sender;

use super::scalar_index::DistinctRowAddrs;
use super::utils::IndexMetrics;
use crate::Dataset;
use crate::datafusion::LanceTableProvider;
use crate::datafusion::lookup_index::LookupIndex;
use crate::dataset::fragment::FileFragment;
use crate::dataset::scanner::Scanner;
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
    /// Keep the original target scan's batch and I/O limits for the uncovered scan.
    pub provider: Arc<LanceTableProvider>,
    /// An inner join or an outer join that preserves only the probe input.
    pub join_type: JoinType,
    /// Position of the indexed table in the original output schema.
    pub target_side: JoinSide,
    /// The index on the table's join column.
    pub key: Arc<LookupIndex>,
    /// The table columns in their original projection order.
    pub output_columns: Vec<TargetColumn>,
    /// Rows the lookups cannot see, which are matched through an in-memory map
    /// instead: the live fragments outside the index's coverage, and the
    /// index's overlay-stale rows ([`LookupIndex::stale_rows`]).
    pub uncovered_fragments: Vec<Fragment>,
    /// How many rows those are, as the manifest records them.
    pub uncovered_rows: u64,
}

/// A table column emitted by [`IndexJoinExec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetColumn {
    /// The join key. A matched row's key equals the input's, so it is copied
    /// from the input rather than read.
    Key,
    RowId,
    RowAddr,
    /// The dataset version the row first appeared at, read from the row
    /// lineage of the fragments that hold matches only.
    RowCreatedAtVersion,
}

impl IndexJoinSpec {
    fn has_uncovered_rows(&self) -> bool {
        !self.uncovered_fragments.is_empty() || !self.key.stale_rows.is_empty()
    }

    fn uncovered_scanner(&self) -> Result<Scanner> {
        let mut scanner = self.provider.dataset_scanner();
        if self.key.stale_rows.is_empty() {
            scanner.with_fragments(self.uncovered_fragments.clone());
        } else {
            // Read only the stale rows of covered fragments, as the legacy
            // indexed path does.
            let mut rows = stale_row_addrs(self);
            for fragment in &self.uncovered_fragments {
                rows.insert_fragment(fragment.id as u32);
            }
            scanner.with_physical_row_addr_prefilter(rows);
        }
        scanner
            .project_with_transform(&[(
                &self.key.column,
                escape_field_path_for_project(&self.key.column_path),
            )])?
            .with_row_id()
            .with_row_address();
        Ok(scanner)
    }
}

/// Joins each input batch against a Lance table by looking its keys up in the
/// table's scalar index, so no table data is read for rows the index covers.
///
/// Output follows the original join's column order. Outer joins keep unmatched
/// input rows with null table columns. Null keys never match.
///
/// Rows the index does not cover (see [`IndexJoinSpec::uncovered_fragments`]
/// and [`LookupIndex::stale_rows`]) are matched through an in-memory map.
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
    pub(crate) fn join_type(&self) -> JoinType {
        self.spec.join_type
    }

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
                if matches!(t, DisplayFormatType::Verbose) {
                    write!(
                        f,
                        ", segments={}, estimated_uncovered_rows={}",
                        self.spec.key.segments, self.spec.uncovered_rows
                    )?;
                }
                if !self.spec.uncovered_fragments.is_empty() {
                    write!(
                        f,
                        ", unindexed_fragments={}",
                        self.spec.uncovered_fragments.len()
                    )?;
                }
                if !self.spec.key.stale_rows.is_empty() {
                    let stale_rows: u64 = self.spec.key.stale_rows.values().map(|r| r.len()).sum();
                    write!(f, ", overlay_stale_rows={stale_rows}")?;
                }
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
        let has_stable_row_ids = self.spec.key.dataset().manifest.uses_stable_row_ids();
        let joiner = BatchJoiner {
            spec: self.spec.clone(),
            input_key: self.input_key,
            schema: self.schema.clone(),
            batch_size,
            index_metrics: IndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.spec.provider.dataset().session, &context),
            index_matches: MetricBuilder::new(&self.metrics).counter("index_matches", partition),
            matched_rows: MetricBuilder::new(&self.metrics).counter("matched_rows", partition),
            join_time: MetricBuilder::new(&self.metrics).subset_time("join_time", partition),
            index_candidates: MetricBuilder::new(&self.metrics)
                .counter("index_candidates", partition),
            lineage_take_time: has_stable_row_ids.then(|| {
                MetricBuilder::new(&self.metrics).subset_time("lineage_take_time", partition)
            }),
            send_wait: Time::new(),
        };
        MetricBuilder::new(&self.metrics)
            .gauge(INDEX_SEGMENTS_METRIC, partition)
            .set(self.spec.key.segments);
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let metrics = self.metrics.clone();
        // The joiner runs in its own task because each lookup stream borrows
        // the index and metrics the task owns.
        let mut builder = RecordBatchReceiverStream::builder(self.schema.clone(), 2);
        let output = builder.tx();
        builder.spawn(lance_core::cache::with_current_admission(async move {
            // Finish the uncovered scan before starting a source scan that
            // may compete for the same session's read budget.
            let mut prepared =
                Prepared::load(&joiner, &memory_pool, analysis, &metrics, partition).await?;
            let mut input = input.execute(0, context)?;
            while let Some(batch) = input.try_next().await? {
                joiner.join(batch, &mut prepared, &output).await?;
            }
            joiner.index_metrics.flush_io();
            Ok(())
        }));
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
    uncovered: Option<UncoveredRows>,
    // Only structured analysis needs to deduplicate hits across batches.
    mapped: Option<(DistinctRowAddrs, Count)>,
}

/// Which index hits may match: deleted rows, rows outside
/// [`LookupIndex::coverage`] and overlay-stale rows may not.
#[derive(Debug)]
enum LookupFilter {
    /// Resolve stable IDs before checking coverage and overlay staleness.
    StableRowIds { resolution_time: Time },
    /// On tables without stable IDs, the rows blocked, or `None` when nothing is.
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
    fragments: Arc<Vec<Fragment>>,
    /// Fragment id to its position in `fragments` and `slots`.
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
    async fn load(dataset: Arc<Dataset>) -> Result<Self> {
        let fragments = dataset.load_all_fragments().await?;
        let positions = fragments
            .iter()
            .enumerate()
            .map(|(position, fragment)| (fragment.id as u32, position))
            .collect();
        let slots = std::iter::repeat_with(FragmentSlot::default)
            .take(fragments.len())
            .collect();
        Ok(Self {
            dataset,
            fragments,
            positions,
            slots,
        })
    }

    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.positions.keys().copied()
    }

    /// The fragment's metadata and cells.
    fn get(&self, position: usize) -> (&Fragment, &FragmentSlot) {
        (&self.fragments[position], &self.slots[position])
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
            .buffer_unordered(self.dataset.table_state.storage.io_parallelism())
            .try_collect()
            .await
    }
}

/// The keys of the rows the indices cannot see, for probing in memory.
///
/// Stored flat, one entry per row, so loading allocates per batch rather
/// than per row: the encoded keys share one buffer, and rows with the same
/// key hash are chained through `next`.
#[derive(Debug)]
struct UncoveredRows {
    converter: RowConverter,
    /// Encoded keys, one `Rows` per scanned batch, each allocated once at its
    /// exact size.
    keys: Vec<Rows>,
    /// The entry number of each `keys` batch's first row.
    batch_starts: Vec<u32>,
    row_ids: Vec<u64>,
    row_addrs: Vec<u64>,
    /// Key hash to the last entry with that hash.
    heads: HashMap<u64, u32, FxBuildHasher>,
    /// The previous entry with the same key hash, or [`END_OF_CHAIN`].
    next: Vec<u32>,
    /// What the map holds, reserved from the memory pool before it is
    /// allocated.
    reservation: MemoryReservation,
}

const END_OF_CHAIN: u32 = u32::MAX;

/// Bytes the map of uncovered rows holds for `rows` rows whose keys encode
/// to `encoded_key_bytes` each. The planner sizes the map with this before
/// choosing an index join, so it must match what [`UncoveredRows`] reserves.
pub fn uncovered_map_bytes(rows: u64, encoded_key_bytes: u64) -> u64 {
    let fixed = fixed_bytes(usize::try_from(rows).unwrap_or(usize::MAX)) as u64;
    // Each encoded key also has an offset into its batch's `Rows`.
    let key = encoded_key_bytes.saturating_add(std::mem::size_of::<usize>() as u64);
    fixed.saturating_add(rows.saturating_mul(key))
}

/// The bytes the map's row encoding takes for one key of `key_type`, whose
/// Arrow values take `value_bytes` each when that is variable. Mirrors
/// `arrow_row`: a fixed-width value takes a null byte plus its width, and a
/// variable-width one a sentinel byte plus 8-byte mini-blocks, then 32-byte
/// blocks, each followed by a continuation byte.
pub fn encoded_key_bytes(key_type: &DataType, value_bytes: u64) -> u64 {
    const BLOCK: u64 = 32;
    const MINI_BLOCK: u64 = 8;
    match key_type {
        DataType::Boolean => 2,
        DataType::FixedSizeBinary(width) => 1 + *width as u64,
        _ => match key_type.primitive_width() {
            Some(width) => 1 + width as u64,
            None if value_bytes <= BLOCK => 1 + value_bytes.div_ceil(MINI_BLOCK) * (MINI_BLOCK + 1),
            None => BLOCK / MINI_BLOCK + value_bytes.div_ceil(BLOCK) * (BLOCK + 1),
        },
    }
}

/// The bytes `keys` take once row encoded, computed from their value lengths
/// so they can be reserved before encoding; `None` for a key type whose
/// encoding is not computed here.
fn encoded_batch_bytes(keys: &dyn Array) -> Option<usize> {
    let data_type = keys.data_type();
    let encoded = |len: usize| encoded_key_bytes(data_type, len as u64) as usize;
    // A null value encodes as one byte, as an empty one does.
    let lengths = |len: &dyn Fn(usize) -> usize| -> usize {
        (0..keys.len())
            .map(|row| encoded(if keys.is_null(row) { 0 } else { len(row) }))
            .sum()
    };
    let values = match data_type {
        DataType::Utf8 => {
            let keys = keys.as_string::<i32>();
            lengths(&|row| keys.value_length(row) as usize)
        }
        DataType::LargeUtf8 => {
            let keys = keys.as_string::<i64>();
            lengths(&|row| keys.value_length(row) as usize)
        }
        DataType::Binary => {
            let keys = keys.as_binary::<i32>();
            lengths(&|row| keys.value_length(row) as usize)
        }
        DataType::LargeBinary => {
            let keys = keys.as_binary::<i64>();
            lengths(&|row| keys.value_length(row) as usize)
        }
        DataType::Utf8View => {
            let keys = keys.as_string_view();
            lengths(&|row| keys.value(row).len())
        }
        DataType::BinaryView => {
            let keys = keys.as_binary_view();
            lengths(&|row| keys.value(row).len())
        }
        DataType::Boolean | DataType::FixedSizeBinary(_) => keys.len() * encoded(0),
        _ if data_type.primitive_width().is_some() => keys.len() * encoded(0),
        _ => return None,
    };
    // `Rows` also holds one offset per row, plus one.
    Some(std::mem::size_of::<Rows>() + values + (keys.len() + 1) * std::mem::size_of::<usize>())
}

/// Bytes the map holds for `rows` rows besides their keys: the row id and
/// address, the chain link and the hash table, sized as `HashMap::reserve`
/// sizes it (a power of two of buckets at most 7/8 full, each holding an
/// entry and a control byte).
fn fixed_bytes(rows: usize) -> usize {
    let buckets = rows
        .saturating_mul(8)
        .div_ceil(7)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX);
    let bucket = std::mem::size_of::<(u64, u32)>() + 1;
    rows.saturating_mul(2 * std::mem::size_of::<u64>() + std::mem::size_of::<u32>())
        .saturating_add(buckets.saturating_mul(bucket))
}

impl Prepared {
    async fn load(
        joiner: &BatchJoiner,
        memory_pool: &Arc<dyn MemoryPool>,
        analysis: Option<Arc<AnalysisScope>>,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
    ) -> DFResult<Self> {
        let spec = &joiner.spec;
        let fragments = FragmentStates::load(spec.provider.dataset()).await?;
        let lookup_filter = if spec.key.index.results_are_row_addresses() {
            LookupFilter::RowAddrs(AddressFilter::new(&fragments, spec.key.clone()))
        } else if fragments.dataset.manifest.uses_stable_row_ids() {
            // A restricted stable-ID mask would read the lineage of every
            // covered fragment even when the source probes only a few keys.
            LookupFilter::StableRowIds {
                resolution_time: MetricBuilder::new(metrics)
                    .subset_time("row_id_resolution_time", partition),
            }
        } else {
            LookupFilter::RowIds(Self::row_id_mask(spec).await?)
        };
        let mapped = analysis.as_ref().map(|_| {
            let distinct = DistinctRowAddrs::new(
                MemoryConsumer::new("IndexJoinExec mapped rows").register(memory_pool),
            );
            (
                distinct,
                MetricBuilder::new(metrics).counter(MAPPED_ROWS_METRIC, partition),
            )
        });
        let uncovered = if spec.has_uncovered_rows() {
            let time =
                MetricBuilder::new(metrics).subset_time("uncovered_map_build_time", partition);
            let _timer = time.timer();
            let mut scanner = spec.uncovered_scanner()?;
            if let Some(scope) = analysis {
                let io = joiner.index_metrics.io_stats();
                scanner.scan_stats_callback(Arc::new(move |summary| {
                    scope.record_uncovered_reads(summary);
                    if let Some(io) = &io {
                        io.add_scan_stats(&ScanStats {
                            bytes_read: summary.bytes_read as u64,
                            iops: summary.iops as u64,
                            requests: summary.requests as u64,
                        });
                    }
                }));
            }
            let map = UncoveredRows::load(spec, memory_pool, scanner).await?;
            // Publish the completed scan before a source error can skip the
            // final flush. Both flushes report cumulative I/O.
            joiner.index_metrics.flush_io();
            MetricBuilder::new(metrics)
                .gauge("uncovered_map_bytes", partition)
                .set(map.reservation.size());
            MetricBuilder::new(metrics)
                .gauge("uncovered_rows", partition)
                .set(map.row_ids.len());
            Some(map)
        } else {
            None
        };
        // Only analysis needs a second pass over the manifest. The scan already
        // removed deleted rows, including any deleted overlay-stale offsets.
        if mapped.is_some()
            && let Some(indexed_rows) = spec
                .key
                .fragments
                .iter()
                .map(Fragment::num_rows)
                .sum::<Option<usize>>()
                .and_then(|live| {
                    live.checked_sub(uncovered.as_ref().map_or(0, |map| map.row_ids.len()))
                })
        {
            MetricBuilder::new(metrics)
                .gauge("indexed_rows", partition)
                .set(indexed_rows);
        }
        Ok(Self {
            fragments,
            lookup_filter,
            uncovered,
            mapped,
        })
    }

    async fn row_id_mask(spec: &IndexJoinSpec) -> Result<Option<Arc<RowAddrMask>>> {
        let dataset = spec.provider.dataset();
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

impl UncoveredRows {
    fn reserve(&self, bytes: usize) -> DFResult<()> {
        self.reservation.try_grow(bytes).map_err(|err| match err {
            DataFusionError::ResourcesExhausted(message) => {
                DataFusionError::ResourcesExhausted(format!(
                    "{message}. To reduce the IndexJoin uncovered map, run optimize_indices \
                     or retry the merge with use_index_join(false) to use the legacy index probe."
                ))
            }
            other => other,
        })
    }

    async fn load(
        spec: &IndexJoinSpec,
        memory_pool: &Arc<dyn MemoryPool>,
        scanner: Scanner,
    ) -> Result<Self> {
        let dataset = spec.provider.dataset();
        let column = &spec.key.column;
        let field = dataset
            .schema()
            .field(&spec.key.column_path)
            .ok_or_else(|| {
                lance_core::Error::internal(format!(
                    "index join column '{column}' is missing from the dataset schema"
                ))
            })?;
        let converter = RowConverter::new(vec![SortField::new(field.data_type())])?;

        let mut stream = scanner.try_into_stream().await?;
        // The manifest records how many rows there are, so everything but the
        // keys is reserved and allocated once, at its final size.
        let rows = usize::try_from(spec.uncovered_rows).unwrap_or(usize::MAX);
        let mut uncovered = Self {
            converter,
            keys: Vec::new(),
            batch_starts: Vec::new(),
            row_ids: Vec::new(),
            row_addrs: Vec::new(),
            heads: HashMap::default(),
            next: Vec::new(),
            reservation: MemoryConsumer::new("IndexJoinExec uncovered rows").register(memory_pool),
        };
        uncovered.reserve(fixed_bytes(rows))?;
        uncovered.row_ids.reserve_exact(rows);
        uncovered.row_addrs.reserve_exact(rows);
        uncovered.next.reserve_exact(rows);
        uncovered.heads.reserve(rows);
        while let Some(batch) = stream.try_next().await? {
            let keys = batch.column_by_name(column).cloned().ok_or_else(|| {
                lance_core::Error::internal(format!(
                    "index join scan is missing key column '{column}'"
                ))
            })?;
            uncovered.insert(
                keys,
                column_u64(&batch, ROW_ID)?,
                column_u64(&batch, ROW_ADDR)?,
            )?;
        }
        Ok(uncovered)
    }

    fn insert(
        &mut self,
        keys: ArrayRef,
        row_ids: &UInt64Array,
        row_addrs: &UInt64Array,
    ) -> Result<()> {
        let first = self.row_ids.len();
        // Entries are numbered in a u32 below `END_OF_CHAIN`.
        if u32::try_from(first + row_ids.len()).is_err() {
            return Err(lance_core::Error::internal(format!(
                "index join holds more than {} unindexed rows",
                u32::MAX
            )));
        }
        if first + row_ids.len() > self.row_ids.capacity() {
            // More rows than the manifest recorded: reserve the growth of the
            // fixed-size buffers too.
            let rows = (first + row_ids.len()).max(self.row_ids.capacity() * 2);
            self.reserve(fixed_bytes(rows).saturating_sub(fixed_bytes(self.row_ids.capacity())))?;
            let additional = rows - first;
            self.row_ids.reserve_exact(additional);
            self.row_addrs.reserve_exact(additional);
            self.next.reserve_exact(additional);
            self.heads.reserve(additional);
        }
        // Reserve the encoded keys before encoding them, then settle the
        // reservation on their exact size.
        let estimate = encoded_batch_bytes(keys.as_ref());
        self.reserve(estimate.unwrap_or_default())?;
        let encoded = self
            .converter
            .convert_columns(std::slice::from_ref(&keys))?;
        let reserved = estimate.unwrap_or_default();
        if encoded.size() > reserved {
            self.reserve(encoded.size() - reserved)?;
        } else {
            self.reservation.shrink(reserved - encoded.size());
        }
        self.batch_starts.push(first as u32);
        self.row_ids.extend_from_slice(row_ids.values());
        self.row_addrs.extend_from_slice(row_addrs.values());
        for row in 0..row_ids.len() {
            let entry = (first + row) as u32;
            // Null keys never match, so they are kept out of the chains.
            if keys.is_null(row) {
                self.next.push(END_OF_CHAIN);
                continue;
            }
            let hash = FxBuildHasher.hash_one(encoded.row(row).as_ref());
            let previous = self.heads.insert(hash, entry).unwrap_or(END_OF_CHAIN);
            self.next.push(previous);
        }
        self.keys.push(encoded);
        Ok(())
    }

    fn key(&self, entry: u32) -> Row<'_> {
        let batch = self.batch_starts.partition_point(|&start| start <= entry) - 1;
        self.keys[batch].row((entry - self.batch_starts[batch]) as usize)
    }

    /// The `(row id, row address)` of every row whose key is `key`.
    fn get<'a>(&'a self, key: Row<'a>) -> impl Iterator<Item = (u64, u64)> + 'a {
        let mut entry = self
            .heads
            .get(&FxBuildHasher.hash_one(key.as_ref()))
            .copied()
            .unwrap_or(END_OF_CHAIN);
        std::iter::from_fn(move || {
            while entry != END_OF_CHAIN {
                let current = entry as usize;
                entry = self.next[current];
                if self.key(current as u32) == key {
                    return Some((self.row_ids[current], self.row_addrs[current]));
                }
            }
            None
        })
    }
}

fn column_u64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt64Array> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| {
            lance_core::Error::internal(format!("index join scan is missing a u64 '{name}' column"))
        })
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

/// Live matches in lookup order. The uncovered scan and legacy stable-ID
/// indices already supply IDs. Address indices can defer reading them until
/// the output projection needs them.
#[derive(Default)]
struct Matches {
    input_rows: Vec<u32>,
    row_addrs: Vec<u64>,
    row_ids: Option<Vec<u64>>,
}

struct BatchJoiner {
    spec: Arc<IndexJoinSpec>,
    input_key: usize,
    schema: SchemaRef,
    /// The most matches one output batch holds.
    batch_size: usize,
    index_metrics: IndexMetrics,
    // Match pairs count repeated probes, including duplicate source keys.
    index_matches: Count,
    matched_rows: Count,
    // Raw index postings. Those missing from `index_matches` were deleted,
    // moved out of coverage or stale.
    index_candidates: Count,
    lineage_take_time: Option<Time>,
    /// Time spent joining, as the structured merge analysis reports it.
    join_time: Time,
    /// Time spent waiting for the consumer to take output.
    send_wait: Time,
}

// A missing match can turn an update into an insert. Validate both the
// lookup and the resolver before pairing their results by position.
fn check_posting_count(postings: usize, column: &str, values: usize) -> Result<()> {
    if values != postings {
        return Err(lance_core::Error::internal(format!(
            "index join: {values} {column} for {postings} index postings"
        )));
    }
    Ok(())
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
    /// in batches of at most [`Self::batch_size`] rows. For an outer join, the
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
                let matches = self
                    .resolve(
                        std::mem::take(&mut input_rows),
                        std::mem::take(&mut rows),
                        prepared,
                    )
                    .await?;
                self.send_matches(&probe, matches, &mut matched, output)
                    .await?;
            }
        }
        drop(lookups);
        let matches = self.resolve(input_rows, rows, prepared).await?;
        self.send_matches(&probe, matches, &mut matched, output)
            .await?;

        if let Some(uncovered) = &prepared.uncovered {
            let encoded = uncovered
                .converter
                .convert_columns(std::slice::from_ref(&keys))?;
            let keep_ids = self.spec.key.dataset().manifest.uses_stable_row_ids()
                && self.spec.output_columns.contains(&TargetColumn::RowId);
            let mut matches = Matches::default();
            for row in 0..batch.num_rows() {
                if keys.is_null(row) {
                    continue;
                }
                for (id, addr) in uncovered.get(encoded.row(row)) {
                    matches.input_rows.push(row as u32);
                    matches.row_addrs.push(addr);
                    if keep_ids {
                        matches.row_ids.get_or_insert_default().push(id);
                    }
                    if matches.input_rows.len() >= self.batch_size {
                        self.send_matches(
                            &probe,
                            std::mem::take(&mut matches),
                            &mut matched,
                            output,
                        )
                        .await?;
                    }
                }
            }
            self.send_matches(&probe, matches, &mut matched, output)
                .await?;
        }

        if matches!(self.spec.join_type, JoinType::Left | JoinType::Right) {
            let unmatched = (0..batch.num_rows() as u32)
                .filter(|&row| !matched[row as usize])
                .collect::<Vec<_>>();
            if !unmatched.is_empty() {
                let input = UInt32Array::from(unmatched);
                self.send(output, self.build_output(batch, &input, None, None, None)?)
                    .await?;
            }
        }
        Ok(())
    }

    /// Resolve index hits to live physical addresses before marking matches.
    async fn resolve(
        &self,
        input_rows: Vec<u32>,
        rows: Vec<u64>,
        prepared: &mut Prepared,
    ) -> Result<Matches> {
        check_posting_count(rows.len(), "source positions", input_rows.len())?;
        if rows.is_empty() {
            return Ok(Matches::default());
        }
        self.index_candidates.add(rows.len());
        let mut matches = Matches::default();
        match &prepared.lookup_filter {
            LookupFilter::StableRowIds { resolution_time } => {
                // Deleted IDs resolve to None. An update can also move a live
                // ID outside coverage, where the uncovered scan handles it.
                let key = &self.spec.key;
                let addrs = {
                    let _timer = resolution_time.timer();
                    resolve_row_ids(key.dataset().table_view(), &rows, true).await?
                }
                .ok_or_else(|| {
                    lance_core::Error::internal("index join: missing stable row ID resolver")
                })?;
                check_posting_count(rows.len(), "resolved addresses", addrs.len())?;
                // Compact both owned buffers in lookup order. The write position
                // never passes the read position, even for repeated IDs.
                let mut inputs = input_rows;
                let mut ids = rows;
                let mut addresses = Vec::with_capacity(addrs.len());
                for (read, addr) in addrs.into_iter().enumerate() {
                    let Some(addr) = addr else { continue };
                    let fragment = addr.fragment_id();
                    if key.coverage.contains(fragment)
                        && !key
                            .stale_rows
                            .get(&fragment)
                            .is_some_and(|offsets| offsets.contains(addr.row_offset()))
                    {
                        let write = addresses.len();
                        if write != read {
                            inputs[write] = inputs[read];
                            ids[write] = ids[read];
                        }
                        addresses.push(addr.into());
                    }
                }
                inputs.truncate(addresses.len());
                ids.truncate(addresses.len());
                matches = Matches {
                    input_rows: inputs,
                    row_addrs: addresses,
                    row_ids: Some(ids),
                };
            }
            LookupFilter::RowIds(mask) => {
                (matches.input_rows, matches.row_addrs) = input_rows
                    .into_iter()
                    .zip(rows)
                    .filter(|(_, row)| mask.as_ref().is_none_or(|mask| mask.selected(*row)))
                    .unzip();
            }
            LookupFilter::RowAddrs(filter) => {
                (matches.input_rows, matches.row_addrs) = filter
                    .retain(&prepared.fragments, input_rows, rows, |addr, reason| {
                        self.unknown_row_error(addr, reason)
                    })
                    .await?;
            }
        }
        self.index_matches.add(matches.row_addrs.len());
        if let Some((mapped, mapped_rows)) = &mut prepared.mapped
            && !matches.row_addrs.is_empty()
        {
            // DistinctRowAddrs budgets one insertion per candidate, so pass
            // it a set even when many input rows matched the same target.
            let mut addresses = matches.row_addrs.clone();
            addresses.sort_unstable();
            addresses.dedup();
            mapped_rows.add(mapped.retain_unseen(&UInt64Array::from(addresses))?.len());
        }
        Ok(matches)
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
        matches: Matches,
        matched: &mut [bool],
        output: &Sender<DFResult<RecordBatch>>,
    ) -> Result<()> {
        if matches.input_rows.is_empty() {
            return Ok(());
        }
        self.matched_rows.add(matches.input_rows.len());
        for &row in &matches.input_rows {
            matched[row as usize] = true;
        }
        let input = UInt32Array::from(matches.input_rows);
        let addresses = UInt64Array::from(matches.row_addrs);
        let dataset = self.spec.key.dataset();
        let mut ids = matches.row_ids.map(UInt64Array::from);
        if !dataset.manifest.uses_stable_row_ids() {
            ids = Some(addresses.clone());
        }
        let mut projection = Projection::empty(dataset.manifest.clone());
        projection.with_row_id =
            ids.is_none() && self.spec.output_columns.contains(&TargetColumn::RowId);
        projection.with_row_created_at_version = self
            .spec
            .output_columns
            .contains(&TargetColumn::RowCreatedAtVersion);

        // Read only the missing system columns. The physical take preserves
        // order and duplicates and supports sparse reads of spilled lineage.
        let mut created_at = None;
        if !projection.is_empty() {
            let timer = self.lineage_take_time.as_ref().map(Time::timer);
            let lineage = dataset
                .table_view()
                .take_physical_with_io_stats(
                    TakeSelection::RowAddresses(addresses.values()),
                    &projection,
                    false,
                    TakeOptions {
                        ignore_deletions: true,
                        ..Default::default()
                    },
                    self.index_metrics.io_stats().map(|io| io.recorder()),
                )
                .await?
                .ok_or_else(|| {
                    lance_core::Error::internal("index join: missing matched lineage")
                })?;
            drop(timer);
            let column = |name| -> Result<UInt64Array> {
                let values = column_u64(&lineage, name)?;
                if values.len() != addresses.len() || values.null_count() != 0 {
                    return Err(lance_core::Error::internal(format!(
                        "index join: expected {} live values for {name}, got {} rows with {} nulls",
                        addresses.len(),
                        values.len(),
                        values.null_count()
                    )));
                }
                Ok(values.clone())
            };
            if projection.with_row_id {
                ids = Some(column(ROW_ID)?);
            }
            if projection.with_row_created_at_version {
                created_at = Some(column(ROW_CREATED_AT_VERSION)?);
            }
        }

        let sizes = input
            .values()
            .iter()
            .copied()
            .map(|row| probe.row_bytes[row as usize]);
        for range in batch_ranges(sizes, self.batch_size) {
            let (start, len) = (range.start, range.len());
            let batch = self.build_output(
                &probe.input,
                &input.slice(start, len),
                Some(addresses.slice(start, len)),
                ids.as_ref().map(|values| values.slice(start, len)),
                created_at.as_ref().map(|values| values.slice(start, len)),
            )?;
            self.send(output, batch).await?;
        }
        Ok(())
    }

    /// Unmatched outer rows have no target address and get null target columns.
    fn build_output(
        &self,
        batch: &RecordBatch,
        input_rows: &UInt32Array,
        addresses: Option<UInt64Array>,
        ids: Option<UInt64Array>,
        created_at: Option<UInt64Array>,
    ) -> Result<RecordBatch> {
        let mut columns = Vec::with_capacity(self.schema.fields().len());
        for column in &self.spec.output_columns {
            let values: ArrayRef = match column {
                TargetColumn::Key => {
                    let keys = batch.column(self.input_key);
                    if addresses.is_some() {
                        take(keys.as_ref(), input_rows, None)?
                    } else {
                        arrow_array::new_null_array(keys.data_type(), input_rows.len())
                    }
                }
                TargetColumn::RowId => Arc::new(
                    ids.clone()
                        .unwrap_or_else(|| UInt64Array::new_null(input_rows.len())),
                ),
                TargetColumn::RowAddr => Arc::new(
                    addresses
                        .clone()
                        .unwrap_or_else(|| UInt64Array::new_null(input_rows.len())),
                ),
                TargetColumn::RowCreatedAtVersion => Arc::new(
                    created_at
                        .clone()
                        .unwrap_or_else(|| UInt64Array::new_null(input_rows.len())),
                ),
            };
            columns.push(values);
        }
        for column in batch.columns() {
            columns.push(take(column.as_ref(), input_rows, None)?);
        }
        if self.spec.target_side == JoinSide::Right {
            // Reorder only array handles, including for null-extended rows.
            columns.rotate_left(self.spec.output_columns.len());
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

    use crate::dataset::scanner::test_dataset::find_filtered_read;
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    use super::*;

    #[rstest::rstest]
    #[case::short(1)]
    #[case::long(3)]
    fn test_index_join_rejects_misaligned_postings(#[case] actual: usize) {
        let error = check_posting_count(2, "resolved addresses", actual).unwrap_err();
        assert!(matches!(error, lance_core::Error::Internal { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("{actual} resolved addresses for 2 index postings"))
        );
    }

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
            provider: Arc::new(LanceTableProvider::new(Arc::new(dataset), true, true)),
            key,
            join_type,
            target_side: JoinSide::Left,
            output_columns: vec![TargetColumn::Key, TargetColumn::RowAddr],
            uncovered_fragments: vec![],
            uncovered_rows: 0,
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
        let metrics = join.metrics().unwrap();
        assert!(metrics.sum_by_name(MAPPED_ROWS_METRIC).is_none());
        assert!(metrics.sum_by_name("index_candidates").is_some());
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

    #[rstest::rstest]
    #[case::unindexed_fragment(false)]
    #[case::unindexed_fragment_and_stale_row(true)]
    #[tokio::test]
    async fn test_uncovered_scan_preserves_target_budget(#[case] with_stale_row: bool) {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(10))
            .await
            .unwrap();
        let mut stale_rows = HashMap::new();
        if with_stale_row {
            stale_rows.insert(0, RoaringBitmap::from_iter([3]));
        }
        let key = lookup_index(&mut dataset, RoaringBitmap::from_iter([0]), stale_rows).await;
        let spec = IndexJoinSpec {
            key,
            join_type: JoinType::Inner,
            target_side: JoinSide::Left,
            output_columns: vec![],
            uncovered_fragments: vec![dataset.fragments()[1].clone()],
            uncovered_rows: 10 + u64::from(with_stale_row),
            provider: Arc::new(
                LanceTableProvider::new(Arc::new(dataset), true, true)
                    .with_batch_size(4)
                    .with_batch_size_bytes(4096)
                    .with_io_buffer_size(1024 * 1024),
            ),
        };
        let scanner = spec.uncovered_scanner().unwrap();
        let plan = scanner.create_plan().await.unwrap();
        let options = find_filtered_read(plan.as_ref()).unwrap().options();
        assert_eq!(options.batch_size, Some(4));
        assert_eq!(
            options
                .file_reader_options
                .as_ref()
                .unwrap()
                .batch_size_bytes,
            Some(4096)
        );
        assert_eq!(options.io_buffer_size_bytes, Some(1024 * 1024));

        let ctx = SessionContext::new().task_ctx();
        let rows = UncoveredRows::load(&spec, ctx.memory_pool(), scanner)
            .await
            .unwrap();
        assert_eq!(rows.row_addrs.len() as u64, spec.uncovered_rows);
        assert_eq!(rows.row_addrs.contains(&addr(0, 3)), with_stale_row);
        assert!(rows.keys.iter().all(|batch| batch.num_rows() <= 4));
    }

    #[tokio::test]
    async fn test_analysis_reserves_only_distinct_index_hits() {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(10))
            .await
            .unwrap();
        let key = lookup_index(&mut dataset, RoaringBitmap::from_iter([0]), HashMap::new()).await;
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
            join_type: JoinType::Inner,
            target_side: JoinSide::Left,
            output_columns: vec![],
            uncovered_fragments: vec![dataset.fragments()[1].clone()],
            uncovered_rows: 10,
            provider: Arc::new(LanceTableProvider::new(Arc::new(dataset), true, true)),
        });
        let batch = arrow_array::record_batch!(("id", Int64, vec![1; 1024])).unwrap();
        let tail = arrow_array::record_batch!(("id", Int64, [1, 2, 11, 12])).unwrap();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone(), tail]], batch.schema(), None)
                .unwrap();
        let join = IndexJoinExec::try_new(input, spec, 0, batch.schema()).unwrap();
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
        assert_eq!(scope.target_reads(), (Some(10), Some(1)));
        let metrics = join.metrics().unwrap();
        let value = |name| metrics.sum_by_name(name).unwrap().as_usize();
        assert_eq!(value(MAPPED_ROWS_METRIC), 2);
        assert_eq!(value("indexed_rows"), 10);
        // The fixture indexes both fragments but only trusts the first.
        // Hits for 11 and 12 are rejected and recovered by the uncovered map.
        assert_eq!(value("index_candidates"), 1028);
        assert_eq!(value("index_matches"), 1026);
        assert_eq!(value("matched_rows"), 1028);
        assert_eq!(value("uncovered_rows"), 10);
        assert!(value("uncovered_map_bytes") > 0);
        assert!(metrics.sum_by_name("uncovered_map_build_time").is_some());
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
        let fragments = FragmentStates::load(Arc::new(dataset)).await.unwrap();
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

    /// The planner's per-key size, and the size reserved before a batch is
    /// encoded, match the row encoding the map stores.
    #[test]
    fn test_encoded_key_bytes_matches_row_encoding() {
        let strings = (0..100).map(|len| "x".repeat(len)).collect::<Vec<_>>();
        let columns: [(DataType, ArrayRef, Vec<u64>); 2] = [
            (
                DataType::Int64,
                Arc::new(arrow_array::Int64Array::from(vec![1, -2])),
                vec![0, 0],
            ),
            (
                DataType::Utf8,
                Arc::new(arrow_array::StringArray::from_iter_values(&strings)),
                (0..100).collect(),
            ),
        ];
        for (data_type, values, lengths) in columns {
            let converter = RowConverter::new(vec![SortField::new(data_type.clone())]).unwrap();
            let rows = converter
                .convert_columns(std::slice::from_ref(&values))
                .unwrap();
            assert_eq!(encoded_batch_bytes(values.as_ref()), Some(rows.size()));
            for (row, length) in lengths.into_iter().enumerate() {
                assert_eq!(
                    rows.row(row).as_ref().len() as u64,
                    encoded_key_bytes(&data_type, length),
                    "{data_type} of {length} bytes"
                );
            }
        }
    }
}
