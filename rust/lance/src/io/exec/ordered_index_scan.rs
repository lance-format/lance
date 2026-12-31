// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read a B-tree index in key order.
//!
//! [`OrderedIndexScanExec`] streams
//! [`OrderedScalarIndex::search_ordered`](lance_index::scalar::OrderedScalarIndex::search_ordered)
//! and keeps only the rows the dataset still serves. Each index row falls in
//! one of three groups, and only live rows count toward `fetch`:
//!
//! ```text
//! index row      fragment            offset         result
//! (key, addr) -> outside the scope                -> rows_excluded
//!                in the scope, gone               -> rows_deleted
//!                in the scope     -> deleted      -> rows_deleted
//!                                 -> not deleted  -> emitted
//! ```
//!
//! The scope is the segment's fragment coverage, narrowed by an optional
//! fragment allow-list.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow_array::{Array, RecordBatch, UInt32Array, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use arrow_select::take::take_record_batch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::{TaskContext, memory_pool::MemoryConsumer};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
    execution_plan::{Boundedness, EmissionType},
    metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricsSet},
    sorts::sort::SortExec,
    sorts::streaming_merge::StreamingMergeBuilder,
    stream::RecordBatchStreamAdapter,
};
use datafusion::scalar::ScalarValue;
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalSortExpr, expressions::Column,
};
use futures::future::try_join_all;
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_core::{Error, ROW_ADDR, ROW_ADDR_FIELD, Result, utils::address::RowAddress};
use lance_datafusion::utils::{
    ExecutionPlanMetricsSetExt, ROWS_SCANNED_METRIC, SCALAR_INDEX_EVALUATIONS_METRIC,
    SCALAR_INDEX_SEARCH_TIME_METRIC,
};
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::scalar::btree::{BTreeIndex, DEFAULT_BTREE_BATCH_SIZE};
use lance_index::scalar::expression::{ScalarIndexExpr, ScalarIndexLoader};
use lance_index::scalar::{AnyQuery, ScalarIndex};
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap, RowSetOps};
use lance_table::format::IndexMetadata;
use lance_table::format::overlay::staleness::overlay_exclusion_offsets;
use roaring::RoaringBitmap;

use super::scalar_index::finalize_to_row_addrs;
use super::utils::{IndexMetrics, InstrumentedRecordBatchStreamAdapter, query_read_budget};
use super::{LanceFilterExec, Planner};
use crate::dataset::overlay::{collect_overlay_stale_rows_for_segment, overlaid_fragments};
use crate::dataset::{ProjectionRequest, TakeBuilder};
use crate::io::deletion::read_dataset_deletion_file;
use crate::{Dataset, index::DatasetIndexInternalExt};

mod adaptive_filter;
use adaptive_filter::{
    AdaptiveControl, AdaptiveFilterPlan, PreloadedIndexLoader, execute_adaptive_indexed_stream,
};

/// Streams the segments of a B-tree index in key order as two columns: the
/// key, named after the indexed column, then `_rowaddr`.
///
/// Deleted rows and rows outside the fragment scope never reach the output, so
/// they do not use up `fetch`. Rows with equal keys come in the order the
/// index yields them within a segment. Merging several segments compares only
/// the next row of each, by key and then by ascending `_rowaddr`, so tied rows
/// come in address order only where each segment yields them in address order.
/// A fragment's deletion vector loads the first time the scan reaches one of
/// its rows. Without a `fetch`, the scan reaches whole batches. With one, it
/// first reaches the in-scope rows of a batch that the fetch still needs, then
/// doubles the in-scope rows it has reached each time deleted rows use them up.
///
/// No output batch has more rows than the task context's batch size. The scan
/// slices a longer run of live rows from one index batch without copying it.
///
/// ```
/// # use std::sync::Arc;
/// # use lance::deps::arrow_schema::SortOptions;
/// # use lance::deps::datafusion::physical_plan::ExecutionPlan;
/// # use lance::index::DatasetIndexExt;
/// # use lance::io::exec::ordered_index_scan::OrderedIndexScanExec;
/// # use lance::{Dataset, Result};
/// # async fn test(dataset: Arc<Dataset>) -> Result<()> {
/// let segments = dataset.load_indices_by_name("ts_idx").await?;
/// let newest_first = SortOptions { descending: true, nulls_first: false };
/// let scan =
///     OrderedIndexScanExec::try_new_with_segments(dataset, segments, None, newest_first, None)
///         .await?;
/// let newest_ten = scan.with_fetch(Some(10));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct OrderedIndexScanExec {
    dataset: Arc<Dataset>,
    segments: Vec<SegmentScan>,
    extra_sorted_inputs: Vec<Arc<dyn ExecutionPlan>>,
    column: String,
    query: Option<Arc<dyn AnyQuery>>,
    filter_expr: Option<ScalarIndexExpr>,
    cached_filter_mask: Arc<tokio::sync::OnceCell<Arc<RowAddrMask>>>,
    allow_filter_takes: bool,
    options: SortOptions,
    resume_after: Option<ScalarValue>,
    fetch: Option<usize>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

#[derive(Clone, Debug)]
struct SegmentScan {
    metadata: IndexMetadata,
    index: Arc<dyn ScalarIndex>,
    scope: RoaringBitmap,
}

impl OrderedIndexScanExec {
    /// Plans an ordered read of `segment`, one segment of a single-column
    /// B-tree index on `dataset`. A segment that also declares carried columns
    /// is read by its key; the carried values stay out of the output.
    ///
    /// `query` limits the read to the rows it selects, and `options` is the key
    /// order. `fragments`, when set, limits the output to rows in those
    /// fragments.
    ///
    /// This opens the segment and checks that it can stream in key order
    /// without reading a data page, so a planner that gets an error can keep
    /// its sort. [`Self::try_new_with_segments`] reads several segments of the
    /// index as one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when the segment is keyed on more or
    /// fewer than one column, names a field the dataset does not have, or
    /// records no fragment coverage, or when the index rejects `query`.
    ///
    /// Returns [`Error::NotSupported`] in these cases:
    ///
    /// - The dataset uses stable row ids and the segment stores them instead
    ///   of row addresses. Segments written before the row address migration
    ///   do.
    /// - A data overlay committed after the segment changes a keyed column in
    ///   a fragment the scan reads.
    /// - The index cannot search in key order, because it is not a B-tree or
    ///   its pages are not in key order.
    ///
    /// Returns [`Error::Index`] when the index returns a key type other than
    /// the column's.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::deps::arrow_schema::SortOptions;
    /// # use lance::index::DatasetIndexExt;
    /// # use lance::io::exec::ordered_index_scan::OrderedIndexScanExec;
    /// # use lance::{Dataset, Result};
    /// # async fn test(dataset: Arc<Dataset>) -> Result<()> {
    /// let segment = dataset.load_indices_by_name("ts_idx").await?.remove(0);
    /// let newest_first = SortOptions { descending: true, nulls_first: false };
    /// let scan =
    ///     OrderedIndexScanExec::try_new(dataset, segment, None, newest_first, None).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn try_new(
        dataset: Arc<Dataset>,
        segment: IndexMetadata,
        query: Option<Arc<dyn AnyQuery>>,
        options: SortOptions,
        fragments: Option<&RoaringBitmap>,
    ) -> Result<Self> {
        Self::try_new_with_segments(dataset, vec![segment], query, options, fragments).await
    }

    /// Plans an ordered read of `segments`, the segments of a single-column
    /// B-tree index on `dataset`. A segment that also declares carried columns
    /// is read by its key; the carried values stay out of the output.
    ///
    /// `query` limits the read to the rows it selects, and `options` is the key
    /// order. `fragments`, when set, limits the output to rows in those
    /// fragments.
    ///
    /// This opens every segment and checks that each can stream in key order
    /// without reading a data page, so a planner that gets an error can keep
    /// its sort.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `segments` is empty or holds
    /// segments of different indices, when a segment is keyed on more or
    /// fewer than one column, names a field the dataset does not have, or
    /// records no fragment coverage, or when the index rejects `query`.
    ///
    /// Returns [`Error::NotSupported`] in these cases:
    ///
    /// - Two segments index the same fragment the scan reads.
    /// - The dataset uses stable row ids and a segment stores them instead
    ///   of row addresses. Segments written before the row address migration
    ///   do.
    /// - A data overlay committed after a segment changes a keyed column in
    ///   a fragment the scan reads.
    /// - The index cannot search in key order, because it is not a B-tree or
    ///   its pages are not in key order.
    ///
    /// Returns [`Error::Index`] when the index returns a key type other than
    /// the column's.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::deps::arrow_schema::SortOptions;
    /// # use lance::index::DatasetIndexExt;
    /// # use lance::io::exec::ordered_index_scan::OrderedIndexScanExec;
    /// # use lance::{Dataset, Result};
    /// # async fn test(dataset: Arc<Dataset>) -> Result<()> {
    /// let segments = dataset.load_indices_by_name("ts_idx").await?;
    /// let newest_first = SortOptions { descending: true, nulls_first: false };
    /// let scan =
    ///     OrderedIndexScanExec::try_new_with_segments(dataset, segments, None, newest_first, None)
    ///         .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn try_new_with_segments(
        dataset: Arc<Dataset>,
        segments: Vec<IndexMetadata>,
        query: Option<Arc<dyn AnyQuery>>,
        options: SortOptions,
        fragments: Option<&RoaringBitmap>,
    ) -> Result<Self> {
        Self::try_new_with_segments_from(dataset, segments, query, options, fragments, None).await
    }

    /// Like [`Self::try_new_with_segments`], with an optional orthogonal key-order
    /// resume bound (`resume_after`) passed through
    /// [`lance_index::scalar::OrderedScalarIndex::search_ordered_from`].
    pub async fn try_new_with_segments_from(
        dataset: Arc<Dataset>,
        segments: Vec<IndexMetadata>,
        query: Option<Arc<dyn AnyQuery>>,
        options: SortOptions,
        fragments: Option<&RoaringBitmap>,
        resume_after: Option<ScalarValue>,
    ) -> Result<Self> {
        let Some(first) = segments.first() else {
            return Err(Error::invalid_input(
                "ordered index scan needs at least one index segment",
            ));
        };
        let Some(field_id) = first.keyed_field() else {
            return Err(Error::invalid_input(format!(
                "ordered index scan reads a single-column index, but segment {} of index '{}' \
                 is keyed on field ids {:?}",
                first.uuid,
                first.name,
                first.keyed_fields()
            )));
        };
        let schema = dataset.schema();
        let ancestry = schema.field_ancestry_by_id(field_id).unwrap_or_default();
        let [.., key] = ancestry.as_slice() else {
            return Err(Error::invalid_input(format!(
                "ordered index scan reads field id {field_id}, but segment {} of index '{}' \
                 names a field the dataset schema does not have",
                first.uuid, first.name
            )));
        };
        let column = schema.field_path_minimal(field_id)?;
        let nullable = ancestry.iter().any(|field| field.nullable);
        let output_schema = Arc::new(Schema::new(vec![
            Field::from(*key).with_name(&column).with_nullable(nullable),
            ROW_ADDR_FIELD.clone(),
        ]));
        let ordering = PhysicalSortExpr::new(Arc::new(Column::new(&column, 0)), options);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new_with_orderings(output_schema, [[ordering]]),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        let mut scanned = RoaringBitmap::new();
        let mut scopes = Vec::with_capacity(segments.len());
        for segment in &segments {
            if segment.name != first.name || segment.keyed_fields() != first.keyed_fields() {
                return Err(Error::invalid_input(format!(
                    "ordered index scan merges the segments of one index, but segment {} is of \
                     index '{}' keyed on field ids {:?} and segment {} is of index '{}' keyed on \
                     field ids {:?}",
                    first.uuid,
                    first.name,
                    first.keyed_fields(),
                    segment.uuid,
                    segment.name,
                    segment.keyed_fields()
                )));
            }
            let Some(coverage) = &segment.fragment_bitmap else {
                return Err(Error::invalid_input(format!(
                    "ordered index scan needs fragment coverage, but segment {} of index '{}' \
                     records none",
                    segment.uuid, segment.name
                )));
            };
            let ids_are_addresses =
                !dataset.manifest.uses_stable_row_ids() || segment.results_are_row_addrs();
            if !ids_are_addresses {
                return Err(Error::not_supported(format!(
                    "ordered index scan needs row addresses, but segment {} of index '{}' stores \
                     stable row ids; rebuild the index to read it in order",
                    segment.uuid, segment.name
                )));
            }
            let scope = match fragments {
                Some(fragments) => coverage & fragments,
                None => coverage.clone(),
            };
            if !scanned.is_disjoint(&scope) {
                return Err(Error::not_supported(format!(
                    "ordered index scan cannot merge segment {} of index '{}': it indexes \
                     fragments {:?} that another segment also indexes",
                    segment.uuid,
                    segment.name,
                    (&scanned & &scope).iter().collect::<Vec<_>>()
                )));
            }
            scanned |= &scope;

            // Dropping the stale rows is not enough: a row whose overlay moved its
            // key into the requested range would be missing from the output.
            if let Some((version, fragment_id)) = newer_key_overlay(&dataset, segment, &scope)? {
                return Err(Error::not_supported(format!(
                    "ordered index scan cannot read segment {} of index '{}' in key order: a \
                     data overlay committed at version {version} changed column '{column}' in \
                     fragment {fragment_id} after the segment was built at version {}; sort \
                     the rows instead",
                    segment.uuid, segment.name, segment.dataset_version
                )));
            }
            scopes.push(scope);
        }

        let segments = try_join_all(segments.into_iter().zip(scopes).map(|(metadata, scope)| {
            let (dataset, column) = (&dataset, &column);
            async move {
                let index = dataset
                    .open_scalar_index(column, &metadata.uuid, &NoOpMetricsCollector)
                    .await?;
                Result::Ok(SegmentScan {
                    metadata,
                    index,
                    scope,
                })
            }
        }))
        .await?;
        let plan = Self {
            dataset,
            segments,
            extra_sorted_inputs: Vec::new(),
            column,
            query,
            filter_expr: None,
            cached_filter_mask: Arc::new(tokio::sync::OnceCell::new()),
            allow_filter_takes: false,
            options,
            resume_after,
            fetch: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        };
        let preflights = plan
            .segments
            .iter()
            .map(|segment| plan.checked_ordered_stream(segment, Arc::new(NoOpMetricsCollector)));
        try_join_all(preflights).await?;
        Ok(plan)
    }

    /// Attach an exact [`ScalarIndexExpr`] filter. Under automatic mode
    /// (`allow_filter_takes = true`), the scan may adaptively probe a bounded
    /// ordered prefix for dense filters or take sparse matches directly;
    /// otherwise it resolves one row-address mask shared across segments.
    pub(crate) fn with_filter_expr(
        mut self,
        filter_expr: ScalarIndexExpr,
        allow_filter_takes: bool,
    ) -> Self {
        self.filter_expr = Some(filter_expr);
        self.cached_filter_mask = Arc::new(tokio::sync::OnceCell::new());
        self.allow_filter_takes = allow_filter_takes;
        self
    }

    /// A conservative bound on ties after merging the index segments.
    pub(crate) fn max_equal_key_rows(&self) -> Result<Option<u64>> {
        let mut total = 0_u64;
        for segment in &self.segments {
            let Some(index) = segment.index.as_any().downcast_ref::<BTreeIndex>() else {
                return Ok(None);
            };
            let Some(rows) = index.max_equal_key_rows()? else {
                return Ok(None);
            };
            total = total.saturating_add(rows);
        }
        Ok(Some(total))
    }

    /// Merge additional sorted inputs (such as bounded `SortExec` streams over
    /// unindexed fragments) producing `(key, _rowaddr)` in `(options, _rowaddr ASC)`
    /// order alongside the B-tree segment streams.
    pub fn with_extra_sorted_inputs(mut self, inputs: Vec<Arc<dyn ExecutionPlan>>) -> Result<Self> {
        let expected = self.schema();
        let expected_types = [expected.field(0).data_type(), &DataType::UInt64];
        for input in &inputs {
            let input_schema = input.schema();
            let actual_types = input_schema.fields().iter().map(|field| field.data_type());
            if !actual_types.eq(expected_types) {
                return Err(Error::invalid_input(format!(
                    "OrderedIndexScanExec extra sorted input schema {input_schema:?} does not \
                     match expected ({}, UInt64)",
                    expected.field(0).data_type()
                )));
            }
        }
        self.extra_sorted_inputs = inputs;
        Ok(self)
    }

    async fn resolve_filter_mask(
        &self,
        partition: usize,
        expr: &ScalarIndexExpr,
        loader: &dyn ScalarIndexLoader,
        index_metrics: &IndexMetrics,
    ) -> Result<Arc<RowAddrMask>> {
        let mask = self
            .cached_filter_mask
            .get_or_try_init(|| async {
                let search_time = self
                    .metrics
                    .new_time(SCALAR_INDEX_SEARCH_TIME_METRIC, partition);
                let _timer = search_time.timer();
                let raw = expr.evaluate(loader, index_metrics).await?;
                let result = finalize_to_row_addrs(self.dataset.as_ref(), raw).await?;
                if !result.is_exact() {
                    return Err(Error::internal(
                        "OrderedIndexScanExec received a non-exact filter index result",
                    ));
                }
                Ok(Arc::new(result.upper))
            })
            .await?;
        Ok(mask.clone())
    }

    async fn checked_ordered_stream(
        &self,
        segment: &SegmentScan,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(index) = segment.index.as_ordered() else {
            return Err(Error::not_supported(format!(
                "ordered index scan cannot read segment {} of index '{}' in key order: its {} \
                 index on column '{}' cannot stream rows in key order",
                segment.metadata.uuid,
                segment.metadata.name,
                segment.index.index_type(),
                self.column
            )));
        };
        let batches = index.search_ordered_from(
            self.query.as_deref(),
            self.options,
            self.resume_after.as_ref(),
            metrics,
        )?;
        let schema = self.schema();
        let key_type = schema.field(0).data_type();
        let returned = batches.schema();
        let returned_types = returned.fields().iter().map(|field| field.data_type());
        if !returned_types.eq([key_type, &DataType::UInt64]) {
            let returned_fields = returned
                .fields()
                .iter()
                .map(|field| format!("{}: {}", field.name(), field.data_type()))
                .collect::<Vec<_>>();
            return Err(Error::index(format!(
                "ordered index scan expects segment {} of index '{}' to return column '{}' as \
                 {key_type} and row ids as UInt64, but it returned [{}]",
                segment.metadata.uuid,
                segment.metadata.name,
                self.column,
                returned_fields.join(", ")
            )));
        }
        Ok(batches)
    }

    /// Enumerate up to one default B-tree page's worth of matching addresses.
    /// The bound limits the take, independently of the query's fetch and output
    /// batch size. A whole-fragment selection keeps the streaming index path.
    fn small_filter_matches(&self, filter: &RowAddrMask) -> Option<Vec<u64>> {
        let selected = filter.allow_list()?;
        let max_rows = if self.allow_filter_takes {
            DEFAULT_BTREE_BATCH_SIZE
        } else {
            0
        };
        let visible_fragments = self.dataset.fragment_bitmap();
        let mut addrs = Vec::new();
        for (&fragment_id, selection) in selected.iter() {
            // Index coverage can still include fragments removed by a delete.
            if !visible_fragments.contains(fragment_id)
                || !self.segments.iter().any(|s| s.scope.contains(fragment_id))
            {
                continue;
            }
            let RowAddrSelection::Partial(offsets) = selection else {
                return None;
            };
            if offsets.len() > max_rows - addrs.len() as u64 {
                return None;
            }
            addrs.extend(
                offsets
                    .iter()
                    .map(|offset| u64::from(RowAddress::new_from_parts(fragment_id, offset))),
            );
        }
        Some(addrs)
    }

    async fn take_and_sort(
        &self,
        addrs: Vec<u64>,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Project the row address so that deletions filter it along with the key.
        let projection = ProjectionRequest::try_from_columns(
            [self.column.as_str(), ROW_ADDR],
            self.dataset.schema(),
        )?
        .into_projection_plan(self.dataset.clone())?;
        let batch =
            TakeBuilder::try_new_from_addresses(self.dataset.clone(), addrs, Arc::new(projection))?
                .execute()
                .await?;
        let schema = self.schema();
        let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec())?;
        let mut input: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![batch]], schema.clone(), None)?;
        // The mask accounts for the remaining predicates. A conjunct extracted
        // for B-tree page pruning still has to be evaluated on the fetched key.
        if let Some(query) = &self.query {
            let expr = Planner::new(schema).optimize_expr(query.to_expr(self.column.clone()))?;
            input = Arc::new(LanceFilterExec::try_new(expr, input)?);
        }
        Ok(SortExec::new(self.merge_order(), input)
            .with_fetch(self.fetch)
            .execute(0, context)?)
    }

    fn merge_order(&self) -> LexOrdering {
        LexOrdering::from([
            PhysicalSortExpr::new(Arc::new(Column::new(&self.column, 0)), self.options),
            PhysicalSortExpr::new(Arc::new(Column::new(ROW_ADDR, 1)), SortOptions::default()),
        ])
    }

    async fn ordered_segment_streams(
        &self,
        filter_mask: Option<Arc<RowAddrMask>>,
        adaptive: Option<Arc<AdaptiveControl>>,
        pages_loaded: Arc<dyn MetricsCollector>,
        metrics: RowMetrics,
    ) -> Result<Vec<SendableRecordBatchStream>> {
        let schema = self.schema();
        // Under adaptive probing, `LiveRows` tracks its yield budget through
        // `adaptive` and switches to `remaining_after_fallback` once a mask is
        // published; normal paths bound each segment directly by `self.fetch`.
        let initial_remaining = if adaptive.is_some() { None } else { self.fetch };
        try_join_all(self.segments.iter().map(|segment| {
            let (plan, schema) = (self, schema.clone());
            let (pages_loaded, metrics) = (pages_loaded.clone(), metrics.clone());
            let filter_mask = filter_mask.clone();
            let adaptive = adaptive.clone();
            async move {
                let batches = plan.checked_ordered_stream(segment, pages_loaded).await?;
                let rows = LiveRows {
                    schema: schema.clone(),
                    batches,
                    pending_batch: None,
                    dataset: plan.dataset.clone(),
                    scope: segment.scope.clone(),
                    filter_mask,
                    adaptive,
                    loaded_fragments: RoaringBitmap::new(),
                    deleted: RowAddrTreeMap::new(),
                    remaining: initial_remaining,
                    index_name: segment.metadata.name.clone(),
                    metrics,
                }
                .into_stream()
                .map_err(DataFusionError::from);
                Result::Ok(Box::pin(RecordBatchStreamAdapter::new(schema, rows))
                    as SendableRecordBatchStream)
            }
        }))
        .await
    }

    async fn ordered_indexed_stream(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
        filter_mask: Option<Arc<RowAddrMask>>,
        adaptive: Option<Arc<AdaptiveControl>>,
        merge_batch_size: usize,
    ) -> Result<SendableRecordBatchStream> {
        let pages_loaded = PagesLoaded(
            self.metrics.new_count("pages_loaded", partition),
            query_read_budget(&self.dataset.session, &context),
        );
        let metrics = RowMetrics::new(&self.metrics, partition);
        if self.query.is_some() {
            self.metrics
                .new_count(SCALAR_INDEX_EVALUATIONS_METRIC, partition)
                .add(1);
        }
        let mut streams = self
            .ordered_segment_streams(
                filter_mask,
                adaptive.clone(),
                Arc::new(pages_loaded),
                metrics,
            )
            .await?;
        let schema = self.schema();
        match streams.len() {
            0 => Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            ))),
            1 => Ok(streams.remove(0)),
            _ => {
                let unreported = ExecutionPlanMetricsSet::new();
                let merge_fetch = if adaptive.is_some() { None } else { self.fetch };
                Ok(StreamingMergeBuilder::new()
                    .with_streams(streams)
                    .with_schema(schema)
                    .with_expressions(&self.merge_order())
                    .with_metrics(BaselineMetrics::new(&unreported, partition))
                    .with_batch_size(merge_batch_size)
                    .with_fetch(merge_fetch)
                    .with_reservation(
                        MemoryConsumer::new("OrderedIndexScanExec").register(context.memory_pool()),
                    )
                    .build()?)
            }
        }
    }

    async fn masked_indexed_stream(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
        mask: Arc<RowAddrMask>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        if let Some(addrs) = self.small_filter_matches(&mask) {
            if addrs.is_empty() || self.fetch == Some(0) {
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    stream::empty(),
                )));
            }
            self.metrics
                .new_count("sparse_take_rows", partition)
                .add(addrs.len());
            return self.take_and_sort(addrs, context).await;
        }
        let batch_size = context.session_config().batch_size();
        self.ordered_indexed_stream(partition, context, Some(mask), None, batch_size)
            .await
    }

    async fn live_rows(
        self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let indexed_streams: Vec<SendableRecordBatchStream> = if let Some(expr) = &self.filter_expr
        {
            let index_metrics = IndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.dataset.session, &context);
            let mut loader = PreloadedIndexLoader::new(self.dataset.as_ref());
            if let Some(fetch) = self.fetch
                && let Some(plan) =
                    AdaptiveFilterPlan::try_plan(&self, expr, fetch, &mut loader, &index_metrics)
                        .await?
            {
                vec![
                    execute_adaptive_indexed_stream(
                        &self,
                        partition,
                        context.clone(),
                        expr,
                        plan,
                        &loader,
                        &index_metrics,
                    )
                    .await?,
                ]
            } else {
                let mask = self
                    .resolve_filter_mask(partition, expr, &loader, &index_metrics)
                    .await?;
                if let Some(addrs) = self.small_filter_matches(&mask) {
                    if addrs.is_empty() || self.fetch == Some(0) {
                        Vec::new()
                    } else {
                        self.metrics
                            .new_count("sparse_take_rows", partition)
                            .add(addrs.len());
                        vec![self.take_and_sort(addrs, context.clone()).await?]
                    }
                } else {
                    let pages_loaded = PagesLoaded(
                        self.metrics.new_count("pages_loaded", partition),
                        query_read_budget(&self.dataset.session, &context),
                    );
                    let metrics = RowMetrics::new(&self.metrics, partition);
                    // The ordered walk bypasses the scalar index evaluator.
                    if self.query.is_some() {
                        self.metrics
                            .new_count(SCALAR_INDEX_EVALUATIONS_METRIC, partition)
                            .add(1);
                    }
                    self.ordered_segment_streams(Some(mask), None, Arc::new(pages_loaded), metrics)
                        .await?
                }
            }
        } else {
            let pages_loaded = PagesLoaded(
                self.metrics.new_count("pages_loaded", partition),
                query_read_budget(&self.dataset.session, &context),
            );
            let metrics = RowMetrics::new(&self.metrics, partition);
            if self.query.is_some() {
                self.metrics
                    .new_count(SCALAR_INDEX_EVALUATIONS_METRIC, partition)
                    .add(1);
            }
            self.ordered_segment_streams(None, None, Arc::new(pages_loaded), metrics)
                .await?
        };

        let mut streams = indexed_streams;
        for child in &self.extra_sorted_inputs {
            let num_partitions = child.properties().output_partitioning().partition_count();
            for child_partition in 0..num_partitions {
                streams.push(child.execute(child_partition, context.clone())?);
            }
        }
        match streams.len() {
            0 => {
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    stream::empty(),
                )));
            }
            1 => return Ok(streams.remove(0)),
            _ => {}
        }
        let unreported = ExecutionPlanMetricsSet::new();
        Ok(StreamingMergeBuilder::new()
            .with_streams(streams)
            .with_schema(schema)
            .with_expressions(&self.merge_order())
            .with_metrics(BaselineMetrics::new(&unreported, partition))
            .with_batch_size(context.session_config().batch_size())
            .with_fetch(self.fetch)
            .with_reservation(
                MemoryConsumer::new("OrderedIndexScanExec").register(context.memory_pool()),
            )
            .build()?)
    }
}

/// The version and fragment of the newest data overlay that was committed
/// after `segment` and changes indexed rows in a fragment in `scope`.
fn newer_key_overlay(
    dataset: &Dataset,
    segment: &IndexMetadata,
    scope: &RoaringBitmap,
) -> Result<Option<(u64, u32)>> {
    let mut overlaid = overlaid_fragments(dataset.fragments());
    overlaid.retain(|fragment_id, _| scope.contains(*fragment_id));
    let mut stale = HashMap::new();
    collect_overlay_stale_rows_for_segment(segment, &overlaid, &mut stale, dataset.schema())?;
    let mut newest = None;
    for (&fragment_id, fragment) in &overlaid {
        if !stale.contains_key(&fragment_id) {
            continue;
        }
        for overlay in &fragment.overlays {
            // The scan emits keyed columns only, so a carried column cannot
            // move its row in key order. `collect_overlay_stale_rows_for_segment`
            // above stays dependency-wide, because the segment is stale as a
            // whole; this check asks only whether the key order changed.
            let changed_rows = overlay_exclusion_offsets(
                std::slice::from_ref(overlay),
                segment.keyed_fields(),
                segment.dataset_version,
                dataset.schema(),
            )?;
            if !changed_rows.is_empty() {
                newest = newest.max(Some((overlay.committed_version, fragment_id)));
            }
        }
    }
    Ok(newest)
}

/// Counts the pages an ordered walk loads, under the query's read budget.
struct PagesLoaded(Count, Option<lance_io::read_budget::BudgetReader>);

impl MetricsCollector for PagesLoaded {
    fn record_parts_loaded(&self, num_parts: usize) {
        self.0.add(num_parts);
    }
    fn record_index_loads(&self, _num_indexes: usize) {}
    fn record_comparisons(&self, _num_comparisons: usize) {}
    fn read_budget(&self) -> Option<lance_io::read_budget::BudgetReader> {
        self.1
            .as_ref()
            .map(lance_io::read_budget::BudgetReader::sibling)
    }
}

#[derive(Clone)]
struct RowMetrics {
    scanned: Count,
    deleted: Count,
    excluded: Count,
    deletion_vectors_loaded: Count,
}

impl RowMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            scanned: metrics.new_count(ROWS_SCANNED_METRIC, partition),
            deleted: metrics.new_count("rows_deleted", partition),
            excluded: metrics.new_count("rows_excluded", partition),
            deletion_vectors_loaded: metrics.new_count("deletion_vectors_loaded", partition),
        }
    }
}

struct LiveRows {
    batches: SendableRecordBatchStream,
    /// Unconsumed tail of the current B-tree page when adaptive probing yields
    /// sub-page chunks, so scanning resumes in place without re-reading pages.
    pending_batch: Option<(RecordBatch, usize)>,
    dataset: Arc<Dataset>,
    scope: RoaringBitmap,
    filter_mask: Option<Arc<RowAddrMask>>,
    adaptive: Option<Arc<AdaptiveControl>>,
    loaded_fragments: RoaringBitmap,
    deleted: RowAddrTreeMap,
    remaining: Option<usize>,
    schema: SchemaRef,
    index_name: String,
    metrics: RowMetrics,
}

impl LiveRows {
    fn sync_adaptive_mask(&mut self) {
        if self.filter_mask.is_none()
            && let Some(adaptive) = &self.adaptive
            && let Some(mask) = adaptive.mask.get()
        {
            self.filter_mask = Some(mask.clone());
            self.remaining = Some(adaptive.remaining_after_fallback.load(Ordering::Acquire));
        }
    }

    fn into_stream(self) -> impl Stream<Item = Result<RecordBatch>> + Send {
        stream::try_unfold(self, |mut rows| async move {
            while rows.remaining != Some(0) {
                rows.sync_adaptive_mask();
                if rows.remaining == Some(0) {
                    break;
                }
                let (batch, start_offset) = match rows.pending_batch.take() {
                    Some(pending) => pending,
                    None => {
                        let Some(batch) = rows.batches.try_next().await? else {
                            break;
                        };
                        (batch, 0)
                    }
                };
                let live = rows.filter_from(batch, start_offset).await?;
                if live.num_rows() > 0 {
                    return Ok(Some((live, rows)));
                }
            }
            Ok(None)
        })
    }

    async fn load_deletions(&mut self, addrs: &[u64]) -> Result<()> {
        let reached = RoaringBitmap::from_iter(
            addrs
                .iter()
                .map(|&addr| RowAddress::from(addr).fragment_id()),
        );
        let unloaded = (reached & &self.scope) - &self.loaded_fragments;
        let mut deletion_files = Vec::new();
        for fragment_id in &unloaded {
            match self.dataset.find_fragment(fragment_id.into()) {
                None => self.deleted.insert_fragment(fragment_id),
                Some(fragment) => {
                    if let Some(deletion_file) = &fragment.deletion_file {
                        deletion_files.push((fragment_id, deletion_file.clone()));
                    }
                }
            }
        }
        let mut vectors = stream::iter(deletion_files)
            .map(|(fragment_id, deletion_file)| {
                let dataset = self.dataset.clone();
                async move {
                    let vector =
                        read_dataset_deletion_file(&dataset, fragment_id.into(), &deletion_file)
                            .await?;
                    Result::Ok((fragment_id, vector))
                }
            })
            .buffer_unordered(self.dataset.table_state.storage.io_parallelism());
        while let Some((fragment_id, vector)) = vectors.try_next().await? {
            self.deleted
                .insert_bitmap(fragment_id, RoaringBitmap::from(vector.as_ref()));
            self.metrics.deletion_vectors_loaded.add(1);
        }
        self.loaded_fragments |= unloaded;
        Ok(())
    }

    async fn filter_from(
        &mut self,
        batch: RecordBatch,
        start_offset: usize,
    ) -> Result<RecordBatch> {
        let addrs = batch.column(1).as_primitive::<UInt64Type>();
        if start_offset == 0 && addrs.null_count() > 0 {
            return Err(Error::index(format!(
                "index '{}' returned a null row address in the batch that starts at key {}",
                self.index_name,
                ScalarValue::try_from_array(batch.column(0), 0)?
            )));
        }
        let addrs = addrs.values();
        let yield_limit = if self.filter_mask.is_none()
            && let Some(adaptive) = &self.adaptive
        {
            Some(adaptive.probe_yield_rows.load(Ordering::Relaxed).max(1))
        } else {
            self.remaining
        };
        let mut live = Vec::new();
        let (mut num_deleted, mut num_excluded) = (0, 0);
        let mut next_offset = start_offset;
        let mut prefix_end = start_offset;
        for row in start_offset..addrs.len() {
            if yield_limit == Some(live.len()) {
                break;
            }
            next_offset = row + 1;
            let addr = addrs[row];
            if !self.scope.contains(RowAddress::from(addr).fragment_id())
                || self
                    .filter_mask
                    .as_ref()
                    .is_some_and(|mask| !mask.selected(addr))
            {
                num_excluded += 1;
                continue;
            }
            if row >= prefix_end {
                prefix_end = match yield_limit {
                    None => addrs.len(),
                    Some(limit) => {
                        let checked = live.len() + num_deleted;
                        let window = if checked == 0 { limit } else { checked };
                        addrs[row..]
                            .iter()
                            .enumerate()
                            .filter(|&(_, &addr)| {
                                self.scope.contains(RowAddress::from(addr).fragment_id())
                                    && self
                                        .filter_mask
                                        .as_ref()
                                        .is_none_or(|mask| mask.selected(addr))
                            })
                            .nth(window - 1)
                            .map_or(addrs.len(), |(offset, _)| row + offset + 1)
                    }
                };
                self.load_deletions(&addrs[row..prefix_end]).await?;
            }
            if self.deleted.contains(addr) {
                num_deleted += 1;
            } else {
                live.push(row as u32);
            }
        }
        self.metrics
            .scanned
            .add(live.len() + num_deleted + num_excluded);
        self.metrics.deleted.add(num_deleted);
        self.metrics.excluded.add(num_excluded);
        if self.filter_mask.is_some() || self.adaptive.is_none() {
            self.remaining = self.remaining.map(|remaining| remaining - live.len());
        }
        let result = if live.is_empty() {
            RecordBatch::new_empty(self.schema.clone())
        } else {
            let live = take_record_batch(&batch, &UInt32Array::from(live))?;
            RecordBatch::try_new(self.schema.clone(), live.columns().to_vec())?
        };
        if next_offset < addrs.len() && self.remaining != Some(0) {
            self.pending_batch = Some((batch, next_offset));
        }
        Ok(result)
    }
}

impl DisplayAs for OrderedIndexScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let separator = match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "OrderedIndexScan: ")?;
                ", "
            }
            DisplayFormatType::TreeRender => {
                writeln!(f, "OrderedIndexScan")?;
                "\n"
            }
        };
        write!(f, "index={}", self.segments[0].metadata.name)?;
        if self.segments.len() > 1 {
            write!(f, "{separator}segments={}", self.segments.len())?;
        }
        write!(f, "{separator}order=[{} {}]", self.column, self.options)?;
        if let Some(fetch) = self.fetch {
            write!(f, "{separator}fetch={fetch}")?;
        }
        if let Some(query) = &self.query {
            write!(f, "{separator}query={}", query.format(&self.column))?;
        }
        if let Some(filter) = &self.filter_expr {
            write!(f, "{separator}filter={filter}")?;
        }
        Ok(())
    }
}

impl ExecutionPlan for OrderedIndexScanExec {
    fn name(&self) -> &str {
        "OrderedIndexScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.extra_sorted_inputs.iter().collect()
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != self.extra_sorted_inputs.len() {
            return Err(DataFusionError::Internal(format!(
                "OrderedIndexScanExec expected {} children, got {}",
                self.extra_sorted_inputs.len(),
                children.len()
            )));
        }
        if children
            .iter()
            .zip(&self.extra_sorted_inputs)
            .all(|(new, old)| Arc::ptr_eq(new, old))
        {
            return Ok(self);
        }
        Ok(Arc::new(Self {
            extra_sorted_inputs: children,
            cached_filter_mask: Arc::new(tokio::sync::OnceCell::new()),
            metrics: ExecutionPlanMetricsSet::new(),
            ..self.as_ref().clone()
        }))
    }

    fn reset_state(self: Arc<Self>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let extra_sorted_inputs = self
            .extra_sorted_inputs
            .iter()
            .map(|child| Arc::clone(child).reset_state())
            .collect::<DataFusionResult<Vec<_>>>()?;
        Ok(Arc::new(Self {
            extra_sorted_inputs,
            cached_filter_mask: Arc::new(tokio::sync::OnceCell::new()),
            metrics: ExecutionPlanMetricsSet::new(),
            ..self.as_ref().clone()
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let batch_size = context.session_config().batch_size();
        let rows = stream::once(self.clone().live_rows(partition, context))
            .map_err(DataFusionError::from)
            .try_flatten()
            .map_ok(move |batch| {
                let num_rows = batch.num_rows();
                stream::iter((0..num_rows).step_by(batch_size).map(move |offset| {
                    DataFusionResult::Ok(batch.slice(offset, batch_size.min(num_rows - offset)))
                }))
            })
            .try_flatten();
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            self.schema(),
            rows,
            partition,
            &self.metrics,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn with_fetch(&self, fetch: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let extra_sorted_inputs = self
            .extra_sorted_inputs
            .iter()
            .map(|child| child.with_fetch(fetch).unwrap_or_else(|| child.clone()))
            .collect();
        Some(Arc::new(Self {
            extra_sorted_inputs,
            fetch,
            ..self.clone()
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::collections::{HashMap, HashSet};
    use std::iter::StepBy;
    use std::ops::{Bound, Range};

    use arrow_array::{
        ArrayRef, Int32Array, RecordBatchIterator, StringArray, StructArray, UInt64Array,
        types::Int32Type,
    };
    use arrow_buffer::NullBuffer;
    use datafusion::physical_plan::metrics::MetricValue;
    use datafusion::physical_plan::{
        ExecutionPlanProperties, displayable, stream::RecordBatchStreamAdapter,
    };
    use datafusion_physical_expr::LexOrdering;
    use lance_core::ROW_ADDR;
    use lance_datafusion::exec::{LanceExecutionOptions, analyze_plan};
    use lance_index::IndexType;
    use lance_index::scalar::btree::{
        BTreeParameters, DEFAULT_BTREE_BATCH_SIZE, train_btree_index,
    };
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::registry::VALUE_COLUMN_NAME;
    use lance_index::scalar::{BuiltinIndexType, SargableQuery, ScalarIndexParams};
    use rstest::rstest;
    use uuid::Uuid;

    use super::*;
    use crate::dataset::index::LanceIndexStoreExt;
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{WriteDestination, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::copy_test_data_to_tmp;

    const ROWS: i32 = 240;
    const FRAGMENT_ROWS: usize = 60;
    const PAGE_ROWS: u64 = 16;
    const INDEX_NAME: &str = "key_idx";

    const ASC_NULLS_FIRST: SortOptions = SortOptions {
        descending: false,
        nulls_first: true,
    };
    const ASC_NULLS_LAST: SortOptions = SortOptions {
        descending: false,
        nulls_first: false,
    };
    const DESC_NULLS_FIRST: SortOptions = SortOptions {
        descending: true,
        nulls_first: true,
    };
    const DESC_NULLS_LAST: SortOptions = SortOptions {
        descending: true,
        nulls_first: false,
    };

    type Row = (Option<i32>, u64);

    fn fixture_key(row: i32, nulls: bool) -> Option<i32> {
        let unique_key_out_of_address_order = row * 7 % ROWS;
        let null_row = nulls && row % 20 == 3;
        (!null_row).then_some(unique_key_out_of_address_order)
    }

    fn fixture_addr(row: i32) -> u64 {
        let (fragment, offset) = (row as usize / FRAGMENT_ROWS, row as usize % FRAGMENT_ROWS);
        RowAddress::new_from_parts(fragment as u32, offset as u32).into()
    }

    async fn fixture(stable_row_ids: bool, nulls: bool, delete: Option<&str>) -> Arc<Dataset> {
        let keys = Int32Array::from_iter((0..ROWS).map(|row| fixture_key(row, nulls)));
        let mut dataset = indexed_dataset(key_column("key", keys), "key", stable_row_ids).await;
        if let Some(predicate) = delete {
            dataset.delete(predicate).await.unwrap();
        }
        Arc::new(dataset)
    }

    fn key_column(name: &str, keys: Int32Array) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int32, true)]));
        RecordBatch::try_new(schema, vec![Arc::new(keys)]).unwrap()
    }

    async fn indexed_dataset(batch: RecordBatch, column: &str, stable_row_ids: bool) -> Dataset {
        let params = WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        };
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        let btree = BTreeParameters {
            zone_size: Some(PAGE_ROWS),
            ..Default::default()
        };
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)
            .with_params(&serde_json::to_value(btree).unwrap());
        dataset
            .create_index(
                &[column],
                IndexType::BTree,
                Some(INDEX_NAME.into()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn key_segment(dataset: &Dataset) -> IndexMetadata {
        dataset
            .load_indices_by_name(INDEX_NAME)
            .await
            .unwrap()
            .remove(0)
    }

    async fn live_keys(dataset: &Dataset) -> HashMap<u64, Option<i32>> {
        let batch = dataset
            .scan()
            .project(&["key"])
            .unwrap()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let keys = batch["key"].as_primitive::<Int32Type>();
        let addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>();
        addrs.values().iter().copied().zip(keys).collect()
    }

    fn key_order(a: &Option<i32>, b: &Option<i32>, options: SortOptions) -> Ordering {
        match (a, b) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) if options.nulls_first => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) if options.nulls_first => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(a), Some(b)) if options.descending => b.cmp(a),
            (Some(a), Some(b)) => a.cmp(b),
        }
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Vec<Row> {
        let batches: Vec<RecordBatch> = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        batches
            .iter()
            .flat_map(|batch| {
                let keys = batch.column(0).as_primitive::<Int32Type>();
                let addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>();
                keys.iter()
                    .zip(addrs.values().iter().copied())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
        plan.metrics()
            .unwrap()
            .sum_by_name(name)
            .map_or(0, |value| value.as_usize())
    }

    #[rstest]
    #[case::deletes_in_first_page(Some("key < 4"), None, None, ASC_NULLS_LAST, Some(10), false)]
    #[case::deletes_across_pages(Some("key % 3 = 0"), None, None, DESC_NULLS_LAST, Some(50), false)]
    #[case::fetch_zero(None, None, None, ASC_NULLS_FIRST, Some(0), false)]
    #[case::fetch_past_end(Some("key % 5 = 1"), None, None, ASC_NULLS_LAST, Some(1000), false)]
    #[case::every_row_deleted(Some("key >= 0"), None, None, ASC_NULLS_LAST, Some(10), false)]
    #[case::allow_list(
        Some("key < 30"),
        Some(&[0, 2][..]),
        None,
        ASC_NULLS_LAST,
        Some(30),
        false
    )]
    #[case::asc_nulls_first(None, None, None, ASC_NULLS_FIRST, None, true)]
    #[case::asc_nulls_last(None, None, None, ASC_NULLS_LAST, None, true)]
    #[case::desc_nulls_first(None, None, None, DESC_NULLS_FIRST, None, true)]
    #[case::desc_nulls_last(None, None, None, DESC_NULLS_LAST, None, true)]
    #[case::range_query(
        Some("key % 3 = 0"),
        None,
        Some(40..120),
        DESC_NULLS_LAST,
        Some(20),
        false
    )]
    #[tokio::test]
    async fn scan_returns_live_rows_in_key_order(
        #[case] delete: Option<&str>,
        #[case] fragments: Option<&[u32]>,
        #[case] range: Option<Range<i32>>,
        #[case] options: SortOptions,
        #[case] fetch: Option<usize>,
        #[case] nulls: bool,
        #[values(false, true)] stable_row_ids: bool,
    ) {
        let dataset = fixture(stable_row_ids, nulls, delete).await;
        let allowed = fragments.map(|ids| RoaringBitmap::from_iter(ids.iter().copied()));
        let query = range.clone().map(|range| {
            Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(range.start))),
                Bound::Excluded(ScalarValue::Int32(Some(range.end))),
            )) as Arc<dyn AnyQuery>
        });
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            query,
            options,
            allowed.as_ref(),
        )
        .await
        .unwrap()
        .with_fetch(fetch)
        .unwrap();

        let in_scope = |addr: u64| {
            allowed
                .as_ref()
                .is_none_or(|ids| ids.contains(RowAddress::from(addr).fragment_id()))
        };
        let selected = |key: Option<i32>| {
            range
                .as_ref()
                .is_none_or(|range| key.is_some_and(|key| range.contains(&key)))
        };
        let live = live_keys(&dataset).await;
        let mut expected = live
            .iter()
            .filter(|(addr, key)| in_scope(**addr) && selected(**key))
            .map(|(_, key)| *key)
            .collect::<Vec<_>>();
        expected.sort_by(|a, b| key_order(a, b, options));
        expected.truncate(fetch.unwrap_or(usize::MAX));

        let rows = run(plan.clone()).await;
        let keys = rows.iter().map(|(key, _)| *key).collect::<Vec<_>>();
        assert_eq!(keys, expected, "keys differ from the sorted scan");
        for (key, addr) in &rows {
            assert_eq!(
                live.get(addr),
                Some(key),
                "row {addr} is not live with key {key:?}"
            );
            assert!(in_scope(*addr), "row {addr} is outside the allow-list");
        }
        let addrs = rows.iter().map(|(_, addr)| *addr).collect::<HashSet<_>>();
        assert_eq!(addrs.len(), rows.len(), "a row was emitted twice");

        let mut index_rows = (0..ROWS)
            .map(|row| (fixture_key(row, nulls), fixture_addr(row)))
            .filter(|(key, _)| selected(*key))
            .collect::<Vec<_>>();
        index_rows.sort_by(|a, b| key_order(&a.0, &b.0, options));
        let (mut emitted, mut deleted, mut excluded) = (0, 0, 0);
        for (_, addr) in index_rows {
            if fetch == Some(emitted) {
                break;
            }
            if !in_scope(addr) {
                excluded += 1;
            } else if !live.contains_key(&addr) {
                deleted += 1;
            } else {
                emitted += 1;
            }
        }
        assert_eq!(metric(plan.as_ref(), "rows_deleted"), deleted);
        assert_eq!(metric(plan.as_ref(), "rows_excluded"), excluded);
        assert_eq!(
            metric(plan.as_ref(), "rows_scanned"),
            rows.len() + deleted + excluded
        );
    }

    #[tokio::test]
    async fn fetch_backfills_past_deleted_rows() {
        let dataset = fixture(false, false, Some("key < 4")).await;
        let segment = key_segment(&dataset).await;
        let plan = || async {
            OrderedIndexScanExec::try_new(
                dataset.clone(),
                segment.clone(),
                None,
                ASC_NULLS_LAST,
                None,
            )
            .await
            .unwrap()
            .with_fetch(Some(10))
            .unwrap()
        };

        let keys = run(plan().await)
            .await
            .into_iter()
            .map(|(key, _)| key)
            .collect::<Vec<_>>();
        assert_eq!(keys, (4..14).map(Some).collect::<Vec<_>>());

        let analyzed = analyze_plan(plan().await, LanceExecutionOptions::default())
            .await
            .unwrap();
        let line = analyzed
            .lines()
            .find(|line| line.contains("OrderedIndexScan"))
            .unwrap();
        assert!(
            line.contains("index=key_idx, order=[key ASC NULLS LAST], fetch=10"),
            "{analyzed}"
        );
        let metrics = line
            .split_once("metrics=[")
            .unwrap()
            .1
            .trim_end_matches(']')
            .split(", ")
            .collect::<HashSet<_>>();
        for expected in [
            "output_rows=10",
            "rows_deleted=4",
            "rows_scanned=14",
            "pages_loaded=1",
        ] {
            assert!(metrics.contains(expected), "{expected} in {analyzed}");
        }
    }

    #[rstest]
    #[case::asc_nulls_first(ASC_NULLS_FIRST, "key ASC NULLS FIRST")]
    #[case::asc_nulls_last(ASC_NULLS_LAST, "key ASC NULLS LAST")]
    #[case::desc_nulls_first(DESC_NULLS_FIRST, "key DESC NULLS FIRST")]
    #[case::desc_nulls_last(DESC_NULLS_LAST, "key DESC NULLS LAST")]
    #[tokio::test]
    async fn plan_declares_requested_order_and_fetch(
        #[case] options: SortOptions,
        #[case] order: &str,
    ) {
        let dataset = fixture(false, false, None).await;
        let segment = key_segment(&dataset).await;
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            OrderedIndexScanExec::try_new(dataset.clone(), segment.clone(), None, options, None)
                .await
                .unwrap(),
        );
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            Arc::new(Column::new("key", 0)),
            options,
        )]);
        assert_eq!(plan.output_ordering(), ordering.as_ref());
        assert_eq!(
            plan.schema().field(0),
            &Field::new("key", DataType::Int32, true)
        );
        assert_eq!(plan.schema().field(1), &*ROW_ADDR_FIELD);
        assert_eq!(plan.fetch(), None);

        let limited = plan.with_fetch(Some(7)).unwrap();
        assert_eq!(limited.fetch(), Some(7));
        assert_eq!(limited.output_ordering(), ordering.as_ref());
        assert_eq!(limited.schema(), plan.schema());
        assert_eq!(limited.with_fetch(None).unwrap().fetch(), None);
        assert_eq!(
            displayable(limited.as_ref()).one_line().to_string().trim(),
            format!("OrderedIndexScan: index=key_idx, order=[{order}], fetch=7")
        );

        let range = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(40))),
            Bound::Excluded(ScalarValue::Int32(Some(120))),
        );
        let filtered =
            OrderedIndexScanExec::try_new(dataset, segment, Some(Arc::new(range)), options, None)
                .await
                .unwrap();
        assert_eq!(
            displayable(&filtered).one_line().to_string().trim(),
            format!(
                "OrderedIndexScan: index=key_idx, order=[{order}], query=key >= 40 && key < 120"
            )
        );
    }

    #[rstest]
    #[case::no_fragment_coverage(|segment: &mut IndexMetadata| segment.fragment_bitmap = None)]
    #[case::two_columns(|segment: &mut IndexMetadata| segment.fields.push(segment.fields[0]))]
    #[case::unknown_field(|segment: &mut IndexMetadata| segment.fields = vec![999])]
    #[tokio::test]
    async fn malformed_segment_is_rejected(#[case] malform: fn(&mut IndexMetadata)) {
        let dataset = fixture(false, false, None).await;
        let mut segment = key_segment(&dataset).await;
        malform(&mut segment);
        let error =
            OrderedIndexScanExec::try_new(dataset, segment.clone(), None, ASC_NULLS_FIRST, None)
                .await
                .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("index 'key_idx'"), "{error}");
        assert!(
            error.to_string().contains(&segment.uuid.to_string()),
            "{error}"
        );
    }

    /// A covered index names its carried columns after its key. Reading it by
    /// key keeps the key a single keyed field, and an overlay on a carried
    /// column cannot move a row in the key order the node streams.
    #[tokio::test]
    async fn carried_columns_are_not_keys_and_do_not_block_key_order() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, true),
            Field::new("carried", DataType::Int32, true),
        ]));
        let keys = Int32Array::from_iter((0..ROWS).map(|row| fixture_key(row, false)));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(keys),
                Arc::new(Int32Array::from_iter_values(0..ROWS)),
            ],
        )
        .unwrap();
        let mut dataset = indexed_dataset(batch, "key", false).await;
        let (key_id, carried_id) =
            crate::utils::test::covering::declare_covering(&mut dataset, "key", "carried").await;
        let segment = key_segment(&dataset).await;
        assert_eq!(
            segment.fields,
            vec![key_id, carried_id],
            "the fixture must store the carried column as a suffix of `fields`"
        );
        assert_eq!(segment.keyed_fields(), [key_id]);

        let plan = |dataset: Arc<Dataset>| async move {
            OrderedIndexScanExec::try_new(
                dataset.clone(),
                key_segment(&dataset).await,
                None,
                ASC_NULLS_LAST,
                None,
            )
            .await
        };

        let dataset = Arc::new(dataset);
        let mut expected = live_keys(&dataset)
            .await
            .into_iter()
            .map(|(addr, key)| (key, addr))
            .collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(
            run(Arc::new(plan(dataset.clone()).await.unwrap())).await,
            expected
        );

        let dataset = overlay_value(dataset, "carried", 10, 1000).await;
        assert_eq!(
            run(Arc::new(plan(dataset.clone()).await.unwrap())).await,
            expected
        );

        let dataset = overlay_value(dataset, "key", 20, 100).await;
        let error = plan(dataset).await.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("column 'key'"), "{error}");
    }

    #[tokio::test]
    async fn key_type_mismatch_names_the_index_segment_column_and_types() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, true),
            Field::new("name", DataType::Utf8, true),
        ]));
        let names = StringArray::from_iter_values((0..ROWS).map(|row| row.to_string()));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS)),
                Arc::new(names),
            ],
        )
        .unwrap();
        let dataset = Arc::new(indexed_dataset(batch, "key", false).await);
        let mut segment = key_segment(&dataset).await;
        segment.fields = vec![dataset.schema().field("name").unwrap().id];

        let error =
            OrderedIndexScanExec::try_new(dataset, segment.clone(), None, ASC_NULLS_FIRST, None)
                .await
                .unwrap_err();
        assert!(matches!(error, Error::Index { .. }), "{error}");
        for expected in [
            "index 'key_idx'",
            &segment.uuid.to_string(),
            "column 'name' as Utf8",
            "it returned [value: Int32, ",
        ] {
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }
    }

    #[tokio::test]
    async fn stable_row_id_segment_is_rejected() {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let dataset = Arc::new(Dataset::open(&dir.path_str()).await.unwrap());
        let segment = dataset
            .load_indices_by_name("value_idx")
            .await
            .unwrap()
            .remove(0);
        let error = OrderedIndexScanExec::try_new(dataset, segment, None, ASC_NULLS_FIRST, None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("index 'value_idx'"), "{error}");
    }

    #[tokio::test]
    async fn unordered_index_segment_is_rejected() {
        let batch = key_column("key", Int32Array::from_iter_values(0..ROWS));
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::Bitmap,
                Some(INDEX_NAME.into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                false,
            )
            .await
            .unwrap();
        let segment = key_segment(&dataset).await;

        let error = OrderedIndexScanExec::try_new(
            Arc::new(dataset),
            segment.clone(),
            None,
            ASC_NULLS_FIRST,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        for expected in [
            "index 'key_idx'",
            &segment.uuid.to_string(),
            "Bitmap index on column 'key'",
        ] {
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }
    }

    #[tokio::test]
    async fn pages_out_of_key_order_fail_at_construction() {
        let dataset = fixture(false, false, None).await;
        let segment = key_segment(&dataset).await;
        let mut rows = live_keys(&dataset)
            .await
            .into_iter()
            .map(|(addr, key)| (key.unwrap(), addr))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        let (low_partition, high_partition) = rows.split_at(8 * PAGE_ROWS as usize);
        let merged_out_of_order = [high_partition, low_partition].concat();
        let page_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let pages = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    merged_out_of_order.iter().map(|row| row.0),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    merged_out_of_order.iter().map(|row| row.1),
                )),
            ],
        )
        .unwrap();
        let uuid = Uuid::new_v4();
        let store = LanceIndexStore::from_dataset_for_new(&dataset, &uuid).unwrap();
        train_btree_index(
            Box::pin(RecordBatchStreamAdapter::new(
                page_schema,
                stream::iter([Ok(pages)]),
            )),
            &store,
            PAGE_ROWS,
            None,
            None,
        )
        .await
        .unwrap();
        let out_of_order = IndexMetadata {
            uuid,
            files: None,
            ..segment.clone()
        };
        let mut dataset = dataset.as_ref().clone();
        let operation = Operation::CreateIndex {
            new_indices: vec![out_of_order],
            removed_indices: vec![segment],
        };
        dataset
            .apply_commit(
                Transaction::new(dataset.manifest.version, operation, None),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        let segment = key_segment(&dataset).await;
        let error =
            OrderedIndexScanExec::try_new(Arc::new(dataset), segment, None, ASC_NULLS_LAST, None)
                .await
                .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().contains("previous max above current min"),
            "{error}"
        );
    }

    async fn overlay_value(
        dataset: Arc<Dataset>,
        column: &str,
        row_key: i32,
        new_value: i32,
    ) -> Arc<Dataset> {
        let (addr, _) = live_keys(&dataset)
            .await
            .into_iter()
            .find(|(_, key)| *key == Some(row_key))
            .unwrap();
        let fragment_id = RowAddress::from(addr).fragment_id() as usize;
        let field_id = dataset.schema().field(column).unwrap().id;
        let mut overlay = dataset
            .get_fragment(fragment_id)
            .unwrap()
            .write_overlay(&dataset.schema().project_by_ids(&[field_id], true))
            .await
            .unwrap();
        let values = Arc::new(Schema::new(vec![
            ROW_ADDR_FIELD.clone(),
            Field::new(column, DataType::Int32, true),
        ]));
        let values = RecordBatch::try_new(
            values,
            vec![
                Arc::new(UInt64Array::from(vec![addr])),
                Arc::new(Int32Array::from(vec![new_value])),
            ],
        )
        .unwrap();
        overlay.write_batch(&values).await.unwrap();
        let group = overlay.finish().await.unwrap().unwrap();
        let read_version = dataset.version().version;
        let dataset = Dataset::commit(
            WriteDestination::Dataset(dataset),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
        Arc::new(dataset)
    }

    #[rstest]
    #[case::key_moves_into_range(10, 50)]
    #[case::key_moves_out_of_range(50, 10)]
    #[tokio::test]
    async fn newer_key_overlay_is_not_supported(#[case] old_key: i32, #[case] new_key: i32) {
        let dataset =
            overlay_value(fixture(false, false, None).await, "key", old_key, new_key).await;
        let segment = key_segment(&dataset).await;
        let range = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(40))),
            Bound::Excluded(ScalarValue::Int32(Some(120))),
        );
        let error = OrderedIndexScanExec::try_new(
            dataset.clone(),
            segment.clone(),
            Some(Arc::new(range)),
            ASC_NULLS_LAST,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        for expected in [
            "index 'key_idx'".to_string(),
            segment.uuid.to_string(),
            "column 'key'".to_string(),
            format!("version {}", dataset.version().version),
        ] {
            assert!(error.to_string().contains(&expected), "{expected}: {error}");
        }
    }

    #[tokio::test]
    async fn key_overlay_outside_the_fragment_scope_is_read() {
        let dataset = overlay_value(fixture(false, false, None).await, "key", 10, 50).await;
        let overlaid = dataset
            .fragments()
            .iter()
            .find(|fragment| !fragment.overlays.is_empty())
            .unwrap()
            .id as u32;
        let mut allowed = dataset.fragment_bitmap().as_ref().clone();
        allowed.remove(overlaid);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            ASC_NULLS_LAST,
            Some(&allowed),
        )
        .await
        .unwrap();

        let rows = run(Arc::new(plan)).await;
        let mut expected = (0..ROWS)
            .filter(|row| allowed.contains(RowAddress::from(fixture_addr(*row)).fragment_id()))
            .map(|row| (fixture_key(row, false), fixture_addr(row)))
            .collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(rows, expected);
    }

    #[rstest]
    #[case::other_column("other", false)]
    #[case::index_rebuilt_after_the_overlay("key", true)]
    #[tokio::test]
    async fn overlay_the_segment_already_reflects_is_read(
        #[case] column: &str,
        #[case] rebuild_index: bool,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, true),
            Field::new("other", DataType::Int32, true),
        ]));
        let keys = Int32Array::from_iter((0..ROWS).map(|row| fixture_key(row, false)));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(keys),
                Arc::new(Int32Array::from_iter_values(0..ROWS)),
            ],
        )
        .unwrap();
        let dataset = Arc::new(indexed_dataset(batch, "key", false).await);
        let mut dataset = overlay_value(dataset, column, 10, 1000)
            .await
            .as_ref()
            .clone();
        if rebuild_index {
            dataset
                .create_index(
                    &["key"],
                    IndexType::BTree,
                    Some(INDEX_NAME.into()),
                    &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                    true,
                )
                .await
                .unwrap();
        }
        let dataset = Arc::new(dataset);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            ASC_NULLS_LAST,
            None,
        )
        .await
        .unwrap();

        let mut expected = live_keys(&dataset)
            .await
            .into_iter()
            .map(|(addr, key)| (key, addr))
            .collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(run(Arc::new(plan)).await, expected);
    }

    #[rstest]
    #[case::asc_nulls_first(ASC_NULLS_FIRST)]
    #[case::asc_nulls_last(ASC_NULLS_LAST)]
    #[case::desc_nulls_first(DESC_NULLS_FIRST)]
    #[case::desc_nulls_last(DESC_NULLS_LAST)]
    #[tokio::test]
    async fn key_under_a_nullable_parent_is_nullable(#[case] options: SortOptions) {
        let null_parent = |row: i32| row % 20 == 3;
        let parent = StructArray::new(
            vec![Field::new("key", DataType::Int32, false)].into(),
            vec![Arc::new(Int32Array::from_iter_values(0..ROWS)) as ArrayRef],
            Some(NullBuffer::from_iter(
                (0..ROWS).map(|row| !null_parent(row)),
            )),
        );
        let schema = Schema::new(vec![Field::new("parent", parent.data_type().clone(), true)]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(parent)]).unwrap();
        let dataset = Arc::new(indexed_dataset(batch, "parent.key", false).await);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            options,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            plan.schema().field(0),
            &Field::new("parent.key", DataType::Int32, true)
        );

        let mut expected = (0..ROWS)
            .map(|row| (!null_parent(row)).then_some(row))
            .collect::<Vec<_>>();
        expected.sort_by(|a, b| key_order(a, b, options));
        let keys = run(Arc::new(plan))
            .await
            .into_iter()
            .map(|(key, _)| key)
            .collect::<Vec<_>>();
        assert_eq!(keys, expected);
    }

    #[tokio::test]
    async fn hyphenated_column_keeps_its_name() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "my-col",
            DataType::Int32,
            false,
        )]));
        let keys = Int32Array::from_iter_values((0..ROWS).rev());
        let batch = RecordBatch::try_new(schema, vec![Arc::new(keys)]).unwrap();
        let dataset = Arc::new(indexed_dataset(batch, "my-col", false).await);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            ASC_NULLS_LAST,
            None,
        )
        .await
        .unwrap()
        .with_fetch(Some(3))
        .unwrap();

        assert_eq!(
            plan.schema().field(0),
            &Field::new("my-col", DataType::Int32, false)
        );
        assert_eq!(
            displayable(plan.as_ref()).one_line().to_string().trim(),
            "OrderedIndexScan: index=key_idx, order=[my-col ASC NULLS LAST], fetch=3"
        );
        let keys = run(plan)
            .await
            .into_iter()
            .map(|(key, _)| key)
            .collect::<Vec<_>>();
        assert_eq!(keys, [Some(0), Some(1), Some(2)]);
    }

    fn count_metrics(plan: &dyn ExecutionPlan) -> Vec<(String, usize)> {
        let mut counts = plan
            .metrics()
            .unwrap()
            .aggregate_by_name()
            .iter()
            .map(|metric| metric.value())
            .filter(|value| {
                matches!(
                    value,
                    MetricValue::OutputRows(_)
                        | MetricValue::OutputBatches(_)
                        | MetricValue::Count { .. }
                )
            })
            .map(|value| (value.name().to_string(), value.as_usize()))
            .collect::<Vec<_>>();
        counts.sort_unstable();
        counts
    }

    #[tokio::test]
    async fn reset_state_starts_fresh_metrics() {
        let dataset = fixture(false, false, Some("key < 4")).await;
        let segment = key_segment(&dataset).await;
        let plan = || async {
            OrderedIndexScanExec::try_new(
                dataset.clone(),
                segment.clone(),
                None,
                ASC_NULLS_LAST,
                None,
            )
            .await
            .unwrap()
            .with_fetch(Some(10))
            .unwrap()
        };

        let fresh = plan().await;
        run(fresh.clone()).await;
        let executed = plan().await;
        run(executed.clone()).await;
        let reset = executed.reset_state().unwrap();
        run(reset.clone()).await;

        assert_eq!(metric(fresh.as_ref(), "rows_deleted"), 4);
        assert_eq!(count_metrics(reset.as_ref()), count_metrics(fresh.as_ref()));
    }

    fn key_in_fragment_order(row: i32) -> i32 {
        row
    }

    fn key_interleaving_the_first_two_fragments(row: i32) -> i32 {
        let fragment_rows = FRAGMENT_ROWS as i32;
        if row < 2 * fragment_rows {
            row % fragment_rows * 2 + row / fragment_rows
        } else {
            row
        }
    }

    #[rstest]
    #[case::fetch_zero(key_in_fragment_order, Some(0), 0)]
    #[case::keys_in_fragment_order(key_in_fragment_order, Some(10), 1)]
    #[case::keys_interleaving_two_fragments(key_interleaving_the_first_two_fragments, Some(10), 2)]
    #[case::no_fetch(key_in_fragment_order, None, 4)]
    #[tokio::test]
    async fn deletion_vectors_load_when_a_batch_first_reaches_their_fragment(
        #[case] key: fn(i32) -> i32,
        #[case] fetch: Option<usize>,
        #[case] vectors_loaded: usize,
    ) {
        let keys = Int32Array::from_iter_values((0..ROWS).map(key));
        let mut dataset = indexed_dataset(key_column("key", keys), "key", false).await;
        dataset.delete("key % 5 = 0").await.unwrap();
        let dataset = Arc::new(dataset);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            ASC_NULLS_LAST,
            None,
        )
        .await
        .unwrap()
        .with_fetch(fetch)
        .unwrap();

        let keys = run(plan.clone())
            .await
            .into_iter()
            .map(|(key, _)| key.unwrap())
            .collect::<Vec<_>>();
        let expected = (0..ROWS)
            .filter(|key| key % 5 != 0)
            .take(fetch.unwrap_or(usize::MAX))
            .collect::<Vec<_>>();
        assert_eq!(keys, expected);
        assert_eq!(
            metric(plan.as_ref(), "deletion_vectors_loaded"),
            vectors_loaded
        );
    }

    #[rstest]
    #[case::fetch_one(0, None, Some(1), 2)]
    #[case::fetch_ten(0, None, Some(10), 20)]
    #[case::fetch_hundred(0, None, Some(100), 64)]
    #[case::no_fetch(0, None, None, 64)]
    #[case::fetch_one_after_five_deleted_keys(5, None, Some(1), 8)]
    #[case::fetch_one_after_excluded_fragments(0, Some((32..64).step_by(1)), Some(1), 1)]
    #[case::fetch_one_with_every_other_fragment_excluded(3, Some((0..64).step_by(2)), Some(1), 4)]
    #[tokio::test]
    async fn deletion_vectors_load_for_the_rows_a_fetch_needs(
        #[case] deleted_below: i32,
        #[case] allowed: Option<StepBy<Range<u32>>>,
        #[case] fetch: Option<usize>,
        #[case] vectors_loaded: usize,
    ) {
        const FRAGMENTS: i32 = 64;
        let fragment_rows = DEFAULT_BTREE_BATCH_SIZE as i32 / FRAGMENTS;
        assert_eq!(
            fragment_rows, FRAGMENTS,
            "each fragment holds as many rows as there are fragments"
        );
        let keys = Int32Array::from_iter_values((0..FRAGMENTS).flat_map(|fragment| {
            (0..fragment_rows).map(move |offset| offset * FRAGMENTS + fragment)
        }));
        let batch = key_column("key", keys);
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: fragment_rows as usize,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::BTree,
                Some(INDEX_NAME.into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        let one_per_fragment = FRAGMENTS + 1;
        dataset
            .delete(&format!(
                "key % {one_per_fragment} = 0 OR key < {deleted_below}"
            ))
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let allowed = allowed.map(RoaringBitmap::from_iter);
        let plan = OrderedIndexScanExec::try_new(
            dataset.clone(),
            key_segment(&dataset).await,
            None,
            ASC_NULLS_LAST,
            allowed.as_ref(),
        )
        .await
        .unwrap()
        .with_fetch(fetch)
        .unwrap();

        let keys = run(plan.clone())
            .await
            .into_iter()
            .map(|(key, _)| key.unwrap())
            .collect::<Vec<_>>();
        let live = live_keys(&dataset).await;
        let in_scope = |addr: u64| {
            allowed
                .as_ref()
                .is_none_or(|ids| ids.contains(RowAddress::from(addr).fragment_id()))
        };
        let mut expected = live
            .iter()
            .filter(|(addr, _)| in_scope(**addr))
            .map(|(_, key)| key.unwrap())
            .collect::<Vec<_>>();
        expected.sort_unstable();
        expected.truncate(fetch.unwrap_or(usize::MAX));
        assert_eq!(keys, expected);

        let (mut emitted, mut deleted, mut excluded) = (0, 0, 0);
        for key in 0..FRAGMENTS * fragment_rows {
            if fetch == Some(emitted) {
                break;
            }
            let addr = u64::from(RowAddress::new_from_parts(
                (key % FRAGMENTS) as u32,
                (key / FRAGMENTS) as u32,
            ));
            if !in_scope(addr) {
                excluded += 1;
            } else if live.contains_key(&addr) {
                emitted += 1;
            } else {
                deleted += 1;
            }
        }
        assert_eq!(metric(plan.as_ref(), "rows_excluded"), excluded);
        assert_eq!(metric(plan.as_ref(), "rows_deleted"), deleted);
        assert_eq!(
            metric(plan.as_ref(), "rows_scanned"),
            emitted + deleted + excluded
        );
        assert_eq!(
            metric(plan.as_ref(), "pages_loaded"),
            1,
            "the index is one page"
        );
        assert_eq!(
            metric(plan.as_ref(), "deletion_vectors_loaded"),
            vectors_loaded
        );
    }

    #[rstest]
    #[case::nothing_deleted(RowAddrTreeMap::new())]
    #[case::rows_deleted(RowAddrTreeMap::from_iter([5_u64]))]
    #[tokio::test]
    async fn null_row_address_is_an_error_naming_the_index(#[case] deleted: RowAddrTreeMap) {
        let page_schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, true),
        ]));
        let page = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![11, 12])),
                Arc::new(UInt64Array::from(vec![None, Some(7)])),
            ],
        )
        .unwrap();
        let rows = LiveRows {
            batches: Box::pin(RecordBatchStreamAdapter::new(
                page_schema,
                stream::iter([Ok(page)]),
            )),
            pending_batch: None,
            dataset: fixture(false, false, None).await,
            scope: RoaringBitmap::from_iter([0]),
            filter_mask: None,
            adaptive: None,
            loaded_fragments: RoaringBitmap::from_iter([0]),
            deleted,
            remaining: Some(1),
            schema: Arc::new(Schema::new(vec![
                Field::new("key", DataType::Int32, true),
                ROW_ADDR_FIELD.clone(),
            ])),
            index_name: "key_idx".into(),
            metrics: RowMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        };
        let error = rows
            .into_stream()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(
                "index 'key_idx' returned a null row address in the batch that starts at key 11"
            ),
            "{error}"
        );
    }

    const SEGMENTED_FRAGMENTS: u32 = 5;
    const SEGMENTED_ROWS: i32 = SEGMENTED_FRAGMENTS as i32 * FRAGMENT_ROWS as i32;
    const _: () = assert!(
        SEGMENTED_ROWS as u64 <= DEFAULT_BTREE_BATCH_SIZE,
        "each segment fits in one default page, so its equal keys come in address order"
    );

    #[derive(Clone, Copy, Debug)]
    enum Keys {
        OverlappingRanges,
        DuplicatedAcrossSegments,
        DuplicatedAcrossPages,
    }

    impl Keys {
        fn of(self, row: i32) -> Option<i32> {
            let key = match self {
                Self::OverlappingRanges => row * 7 % SEGMENTED_ROWS,
                Self::DuplicatedAcrossSegments | Self::DuplicatedAcrossPages => row % 37,
            };
            (row % 20 != 3).then_some(key)
        }

        fn spans_pages(self) -> bool {
            matches!(self, Self::DuplicatedAcrossPages)
        }
    }

    async fn segmented_fixture(keys: Keys, segments: u32) -> Dataset {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, true),
            Field::new("id", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter(
                    (0..SEGMENTED_ROWS).map(|row| keys.of(row)),
                )),
                Arc::new(Int32Array::from_iter_values(0..SEGMENTED_ROWS)),
            ],
        )
        .unwrap();
        let params = WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        let btree = BTreeParameters {
            zone_size: keys.spans_pages().then_some(PAGE_ROWS),
            ..Default::default()
        };
        let btree = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)
            .with_params(&serde_json::to_value(btree).unwrap());
        let mut built = Vec::new();
        for segment in 0..segments {
            let fragments = (segment..SEGMENTED_FRAGMENTS).step_by(segments as usize);
            built.push(
                dataset
                    .create_index_builder(&["key"], IndexType::BTree, &btree)
                    .name(INDEX_NAME.into())
                    .fragments(fragments.collect())
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(INDEX_NAME, "key", built)
            .await
            .unwrap();
        dataset
    }

    #[rstest]
    #[tokio::test]
    async fn segments_merge_live_rows_by_key_then_address(
        #[values(1, 2, 5)] segments: u32,
        #[values(
            Keys::OverlappingRanges,
            Keys::DuplicatedAcrossSegments,
            Keys::DuplicatedAcrossPages
        )]
        keys: Keys,
        #[values(false, true)] empty_last_segment: bool,
        #[values(ASC_NULLS_FIRST, ASC_NULLS_LAST, DESC_NULLS_FIRST, DESC_NULLS_LAST)]
        options: SortOptions,
        #[values(None, Some(25))] fetch: Option<usize>,
    ) {
        let mut dataset = segmented_fixture(keys, segments).await;
        let last_segment = if empty_last_segment {
            format!(" OR id / {FRAGMENT_ROWS} % {segments} = {}", segments - 1)
        } else {
            String::new()
        };
        dataset
            .delete(&format!("key % 7 = 3{last_segment}"))
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let index_segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let shown_segments = match index_segments.len() {
            1 => String::new(),
            count => format!(", segments={count}"),
        };
        let plan = OrderedIndexScanExec::try_new_with_segments(
            dataset.clone(),
            index_segments,
            None,
            options,
            None,
        )
        .await
        .unwrap()
        .with_fetch(fetch)
        .unwrap();

        let live = live_keys(&dataset).await;
        let mut expected = live
            .iter()
            .map(|(addr, key)| (*key, *addr))
            .collect::<Vec<_>>();
        expected.sort_by(|a, b| key_order(&a.0, &b.0, options).then(a.1.cmp(&b.1)));
        let deleted = SEGMENTED_ROWS as usize - expected.len();
        expected.truncate(fetch.unwrap_or(usize::MAX));
        let rows = run(plan.clone()).await;
        if keys.spans_pages() {
            let row_keys = |rows: &[Row]| rows.iter().map(|(key, _)| *key).collect::<Vec<_>>();
            assert_eq!(
                row_keys(&rows),
                row_keys(&expected),
                "keys differ from the sorted scan"
            );
            for (key, addr) in &rows {
                assert_eq!(
                    live.get(addr),
                    Some(key),
                    "row {addr} is not live with key {key:?}"
                );
            }
            let addrs = rows.iter().map(|(_, addr)| *addr).collect::<HashSet<_>>();
            assert_eq!(addrs.len(), rows.len(), "a row was emitted twice");
            if let Some(window) = fetch {
                let read = |fetch| run(plan.with_fetch(fetch).unwrap().reset_state().unwrap());
                let mut windows = Vec::new();
                for offset in (0..).step_by(window) {
                    let prefix = read(Some(offset + window)).await;
                    windows.extend_from_slice(&prefix[offset..]);
                    if prefix.len() < offset + window {
                        break;
                    }
                }
                assert_eq!(windows, read(None).await);
            }
        } else {
            assert_eq!(rows, expected);
        }
        assert_eq!(plan.metrics().unwrap().output_rows(), Some(expected.len()));

        if fetch.is_none() && !empty_last_segment {
            assert_eq!(
                metric(plan.as_ref(), "rows_scanned"),
                SEGMENTED_ROWS as usize
            );
            assert_eq!(metric(plan.as_ref(), "rows_deleted"), deleted);
        }
        let shown_fetch = fetch.map_or(String::new(), |fetch| format!(", fetch={fetch}"));
        assert_eq!(
            displayable(plan.as_ref()).one_line().to_string().trim(),
            format!(
                "OrderedIndexScan: index=key_idx{shown_segments}, order=[key {options}]{shown_fetch}"
            )
        );
    }

    #[rstest]
    #[case::no_segments(
        |segments: &mut Vec<IndexMetadata>| segments.clear(),
        |error: &Error| matches!(error, Error::InvalidInput { .. }),
        "needs at least one index segment"
    )]
    #[case::segments_of_two_indices(
        |segments: &mut Vec<IndexMetadata>| segments[1].name = "other_idx".into(),
        |error: &Error| matches!(error, Error::InvalidInput { .. }),
        "is of index 'other_idx'"
    )]
    #[case::segment_keyed_on_two_columns(
        |segments: &mut Vec<IndexMetadata>| segments[1].fields.extend_from_within(..),
        |error: &Error| matches!(error, Error::InvalidInput { .. }),
        "field ids [0, 0]"
    )]
    #[case::fragments_in_two_segments(
        |segments: &mut Vec<IndexMetadata>| {
            segments[1].fragment_bitmap = segments[0].fragment_bitmap.clone();
        },
        |error: &Error| matches!(error, Error::NotSupported { .. }),
        "that another segment also indexes"
    )]
    #[tokio::test]
    async fn segments_that_cannot_merge_are_rejected(
        #[case] malform: fn(&mut Vec<IndexMetadata>),
        #[case] is_expected_kind: fn(&Error) -> bool,
        #[case] message: &str,
    ) {
        let dataset = Arc::new(segmented_fixture(Keys::OverlappingRanges, 2).await);
        let mut segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        malform(&mut segments);
        let error = OrderedIndexScanExec::try_new_with_segments(
            dataset,
            segments,
            None,
            ASC_NULLS_LAST,
            None,
        )
        .await
        .unwrap_err();
        assert!(is_expected_kind(&error), "{error}");
        assert!(error.to_string().contains(message), "{message}: {error}");
    }

    #[tokio::test]
    async fn segments_overlapping_outside_the_allow_list_merge() {
        let dataset = Arc::new(segmented_fixture(Keys::OverlappingRanges, 2).await);
        let mut segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let first_fragments = segments[0].fragment_bitmap.clone().unwrap();
        *segments[1].fragment_bitmap.as_mut().unwrap() |= &first_fragments;
        let allowed = segments[1].fragment_bitmap.as_ref().unwrap() - &first_fragments;
        let plan = OrderedIndexScanExec::try_new_with_segments(
            dataset.clone(),
            segments,
            None,
            ASC_NULLS_LAST,
            Some(&allowed),
        )
        .await
        .unwrap();

        let mut expected = live_keys(&dataset)
            .await
            .into_iter()
            .filter(|(addr, _)| allowed.contains(RowAddress::from(*addr).fragment_id()))
            .map(|(addr, key)| (key, addr))
            .collect::<Vec<_>>();
        expected.sort_by(|a, b| key_order(&a.0, &b.0, ASC_NULLS_LAST).then(a.1.cmp(&b.1)));
        assert_eq!(run(Arc::new(plan)).await, expected);
    }
}
