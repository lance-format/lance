// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical execution plans and streaming orchestration for snapshot-bound
//! cursor pagination (`ScanKeyset` and `OrderKeyset`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, ready};

use arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch, StructArray, UInt64Array, cast::AsArray,
    types::UInt64Type,
};
use arrow_ord::ord::make_comparator;
use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef, SortOptions};
use arrow_select::filter::filter_record_batch;
use datafusion::common::DataFusionError;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Volatility};
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::projection::ProjectionExec as DFProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, expressions,
};
use futures::{Stream, TryStreamExt, stream};
use lance_core::datatypes::{BlobHandling, OnMissing};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{ROW_ADDR, ROW_ADDR_FIELD};
use lance_datafusion::exec::{
    LanceExecutionOptions, RecordBatchExec, execute_plan_with_context, get_session_context,
    get_task_context,
};
use lance_file::version::ConcreteFileVersion;
use lance_select::RowAddrTreeMap;
use lance_table::format::Fragment;
use roaring::RoaringBitmap;

use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::io::exec::{AddRowOffsetExec, get_physical_optimizer};
use crate::{Error, Result};

use super::metadata::{
    CountSource, MetadataExecutionError, MetadataRequest, QueryResult, TrackTotalHits,
};
use super::pagination::{
    CursorState, EncodedSortKey, PageRequest, PageTokenV1, PaginationError, ScanResumePoint,
    compute_query_fingerprint, decode_page_token, encode_page_token, is_supported_sort_key_type,
};
use super::source::TakeOperation;
use super::{ColumnOrdering, DatasetRecordBatchStream, OrderedIndexMode, Scanner};

/// Physical filter keeping rows strictly after `(resume_keys..., resume_row_addr)`
/// under Arrow's exact `make_comparator` (`total_cmp`) lexicographic order.
#[derive(Debug)]
struct KeysetAfterExec {
    input: Arc<dyn ExecutionPlan>,
    ordering: Vec<ColumnOrdering>,
    resume_arrays: Vec<ArrayRef>,
    resume_row_addr: u64,
    properties: Arc<PlanProperties>,
}

impl KeysetAfterExec {
    fn try_new(
        input: Arc<dyn ExecutionPlan>,
        ordering: Vec<ColumnOrdering>,
        resume_arrays: Vec<ArrayRef>,
        resume_row_addr: u64,
    ) -> Result<Self> {
        if ordering.len() != resume_arrays.len() {
            return Err(Error::invalid_input(
                "KeysetAfterExec ordering length does not match resume key count",
            ));
        }
        let schema = input.schema();
        for (ord, arr) in ordering.iter().zip(&resume_arrays) {
            let field = schema.field_with_name(&ord.column_name)?;
            if field.data_type() != arr.data_type() {
                return Err(Error::invalid_input(format!(
                    "KeysetAfterExec type mismatch for '{}': input {:?} vs resume {:?}",
                    ord.column_name,
                    field.data_type(),
                    arr.data_type()
                )));
            }
        }
        let _ = schema.field_with_name(ROW_ADDR)?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            input.properties().output_partitioning().clone(),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            ordering,
            resume_arrays,
            resume_row_addr,
            properties,
        })
    }

    fn filter_batch(
        batch: &RecordBatch,
        ordering: &[ColumnOrdering],
        resume_arrays: &[ArrayRef],
        resume_row_addr: u64,
    ) -> std::result::Result<RecordBatch, DataFusionError> {
        if batch.num_rows() == 0 {
            return Ok(batch.clone());
        }
        let schema = batch.schema();
        let mut comparators = Vec::with_capacity(ordering.len());
        for (ord, resume_arr) in ordering.iter().zip(resume_arrays) {
            let col_idx = schema.index_of(&ord.column_name)?;
            let col = batch.column(col_idx);
            let opts = SortOptions {
                descending: !ord.ascending,
                nulls_first: ord.nulls_first,
            };
            comparators.push(make_comparator(col.as_ref(), resume_arr.as_ref(), opts)?);
        }
        let row_addr_idx = schema.index_of(ROW_ADDR)?;
        let row_addrs = batch.column(row_addr_idx).as_primitive::<UInt64Type>();

        let mut keep = Vec::with_capacity(batch.num_rows());
        let mut any_kept = false;
        let mut all_kept = true;
        for row in 0..batch.num_rows() {
            let mut ord = Ordering::Equal;
            for cmp in &comparators {
                let c = cmp(row, 0);
                if c != Ordering::Equal {
                    ord = c;
                    break;
                }
            }
            if ord == Ordering::Equal {
                ord = row_addrs.value(row).cmp(&resume_row_addr);
            }
            let gt = ord == Ordering::Greater;
            keep.push(gt);
            any_kept |= gt;
            all_kept &= gt;
        }
        if all_kept {
            return Ok(batch.clone());
        }
        if !any_kept {
            return Ok(RecordBatch::new_empty(schema));
        }
        let mask = BooleanArray::from(keep);
        Ok(filter_record_batch(batch, &mask)?)
    }
}

impl DisplayAs for KeysetAfterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "KeysetAfterExec: cols=[{}], row_addr>{}",
            self.ordering
                .iter()
                .map(|o| o.column_name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            self.resume_row_addr
        )
    }
}

impl ExecutionPlan for KeysetAfterExec {
    fn name(&self) -> &str {
        "KeysetAfterExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "KeysetAfterExec expects exactly one child".to_owned(),
            ));
        }
        Ok(Arc::new(
            Self::try_new(
                children[0].clone(),
                self.ordering.clone(),
                self.resume_arrays.clone(),
                self.resume_row_addr,
            )
            .map_err(|e| DataFusionError::External(Box::new(e)))?,
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = self.schema();
        let ordering = self.ordering.clone();
        let resume_arrays = self.resume_arrays.clone();
        let resume_row_addr = self.resume_row_addr;
        let filtered = input.try_filter_map(move |batch| {
            let res = Self::filter_batch(&batch, &ordering, &resume_arrays, resume_row_addr);
            std::future::ready(res.map(|b| (b.num_rows() > 0).then_some(b)))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, filtered)))
    }
}

/// Consumes a single-partition key-ordered `(key, _rowaddr)` stream (for example
/// from [`crate::io::exec::ordered_index_scan::OrderedIndexScanExec`] with
/// `fetch = None`), orders each equal-key run deterministically by `_rowaddr ASC`
/// using strictly `O(fetch)` memory, and stops immediately once `fetch` rows
/// have been emitted.
#[derive(Debug)]
struct EqualKeyTieSortExec {
    input: Arc<dyn ExecutionPlan>,
    sort_options: SortOptions,
    resume_key: Option<ArrayRef>,
    resume_row_addr: Option<u64>,
    fetch: usize,
    properties: Arc<PlanProperties>,
}

impl EqualKeyTieSortExec {
    fn try_new(
        input: Arc<dyn ExecutionPlan>,
        sort_options: SortOptions,
        resume_key: Option<ArrayRef>,
        resume_row_addr: Option<u64>,
        fetch: usize,
    ) -> Result<Self> {
        let schema = input.schema();
        if schema.fields().len() < 2 || schema.field(1).name() != ROW_ADDR {
            return Err(Error::invalid_input(
                "EqualKeyTieSortExec expects schema (key, _rowaddr)",
            ));
        }
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            sort_options,
            resume_key,
            resume_row_addr,
            fetch,
            properties,
        })
    }
}

impl DisplayAs for EqualKeyTieSortExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EqualKeyTieSortExec: fetch={}", self.fetch)
    }
}

impl ExecutionPlan for EqualKeyTieSortExec {
    fn name(&self) -> &str {
        "EqualKeyTieSortExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "EqualKeyTieSortExec expects exactly one child".to_owned(),
            ));
        }
        Ok(Arc::new(
            Self::try_new(
                children[0].clone(),
                self.sort_options,
                self.resume_key.clone(),
                self.resume_row_addr,
                self.fetch,
            )
            .map_err(|e| DataFusionError::External(Box::new(e)))?,
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "EqualKeyTieSortExec only supports partition 0, got {partition}"
            )));
        }
        let schema = self.schema();
        if self.fetch == 0 {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            )));
        }
        let input = self.input.execute(0, context)?;
        let sort_options = self.sort_options;
        let resume_key = self.resume_key.clone();
        let resume_row_addr = self.resume_row_addr;
        let fetch = self.fetch;
        let out_schema = schema.clone();

        let output = futures::stream::try_unfold(
            EqualKeyTieState {
                input: Some(input),
                schema: out_schema,
                sort_options,
                resume_key,
                resume_row_addr,
                remaining: fetch,
                current_key: None,
                tie_heap: BinaryHeap::new(),
                pending_batches: Vec::new(),
            },
            |mut state| async move {
                loop {
                    if let Some(batch) = state.pending_batches.pop() {
                        return Ok(Some((batch, state)));
                    }
                    if state.remaining == 0 {
                        return Ok(None);
                    }
                    let Some(input) = state.input.as_mut() else {
                        return Ok(None);
                    };
                    match input.try_next().await? {
                        Some(batch) => {
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            state.process_batch(&batch)?;
                            if state.remaining == 0 {
                                // Drop upstream stream immediately so no more B-tree pages are read.
                                state.input = None;
                            }
                            if !state.pending_batches.is_empty() {
                                state.pending_batches.reverse();
                                let next = state.pending_batches.pop().unwrap();
                                return Ok(Some((next, state)));
                            }
                        }
                        None => {
                            state.input = None;
                            if let Some(batch) = state.flush_current_run()? {
                                return Ok(Some((batch, state)));
                            }
                            return Ok(None);
                        }
                    }
                }
            },
        );
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, output)))
    }
}

struct EqualKeyTieState {
    input: Option<SendableRecordBatchStream>,
    schema: SchemaRef,
    sort_options: SortOptions,
    resume_key: Option<ArrayRef>,
    resume_row_addr: Option<u64>,
    remaining: usize,
    current_key: Option<ArrayRef>,
    /// Max-heap of smallest `_rowaddr` values seen for `current_key`, bounded to `<= remaining`.
    tie_heap: BinaryHeap<u64>,
    pending_batches: Vec<RecordBatch>,
}

impl EqualKeyTieState {
    fn flush_current_run(&mut self) -> datafusion::error::Result<Option<RecordBatch>> {
        let Some(key_arr) = self.current_key.take() else {
            return Ok(None);
        };
        if self.tie_heap.is_empty() || self.remaining == 0 {
            self.tie_heap.clear();
            return Ok(None);
        }
        let mut addrs = std::mem::take(&mut self.tie_heap).into_sorted_vec();
        if addrs.len() > self.remaining {
            addrs.truncate(self.remaining);
        }
        let n = addrs.len();
        self.remaining -= n;

        let indices = arrow_array::UInt32Array::from(vec![0_u32; n]);
        let repeated_keys = arrow_select::take::take(key_arr.as_ref(), &indices, None)?;
        let addr_col: ArrayRef = Arc::new(UInt64Array::from(addrs));
        let batch = RecordBatch::try_new(self.schema.clone(), vec![repeated_keys, addr_col])?;
        Ok(Some(batch))
    }

    fn process_batch(&mut self, batch: &RecordBatch) -> datafusion::error::Result<()> {
        let key_col = batch.column(0);
        let addr_col = batch.column(1).as_primitive::<UInt64Type>();
        let resume_cmp = match &self.resume_key {
            Some(rk) => Some(make_comparator(
                key_col.as_ref(),
                rk.as_ref(),
                self.sort_options,
            )?),
            None => None,
        };

        let mut cur_cmp = match &self.current_key {
            Some(ck) => Some(make_comparator(
                key_col.as_ref(),
                ck.as_ref(),
                self.sort_options,
            )?),
            None => None,
        };

        for row in 0..batch.num_rows() {
            if self.remaining == 0 {
                break;
            }
            let addr = addr_col.value(row);
            if let Some(ref cmp) = resume_cmp {
                match cmp(row, 0) {
                    Ordering::Less => continue,
                    Ordering::Equal => {
                        if let Some(last_addr) = self.resume_row_addr
                            && addr <= last_addr
                        {
                            continue;
                        }
                    }
                    Ordering::Greater => {}
                }
            }

            let same_key = match &cur_cmp {
                Some(cmp) => cmp(row, 0) == Ordering::Equal,
                None => false,
            };
            if same_key {
                if self.tie_heap.len() < self.remaining {
                    self.tie_heap.push(addr);
                } else if let Some(&max_addr) = self.tie_heap.peek()
                    && addr < max_addr
                {
                    self.tie_heap.pop();
                    self.tie_heap.push(addr);
                }
            } else {
                if let Some(flushed) = self.flush_current_run()? {
                    self.pending_batches.push(flushed);
                    if self.remaining == 0 {
                        break;
                    }
                }
                let slice = key_col.slice(row, 1);
                cur_cmp = Some(make_comparator(
                    key_col.as_ref(),
                    slice.as_ref(),
                    self.sort_options,
                )?);
                self.current_key = Some(slice);
                self.tie_heap.push(addr);
            }
        }
        Ok(())
    }
}

/// Stream wrapper that yields a bounded page of batches and records the
/// continuation token into `token_slot` ONLY upon clean stream EOF.
struct PaginatedStream {
    inner: Pin<Box<dyn Stream<Item = datafusion::error::Result<RecordBatch>> + Send>>,
    schema: SchemaRef,
    token_slot: Arc<OnceLock<Option<String>>>,
    next_token: Option<String>,
    done: bool,
}

impl Stream for PaginatedStream {
    type Item = datafusion::error::Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match ready!(self.inner.as_mut().poll_next(cx)) {
            Some(Ok(batch)) => Poll::Ready(Some(Ok(batch))),
            Some(Err(err)) => {
                self.done = true;
                Poll::Ready(Some(Err(err)))
            }
            None => {
                self.done = true;
                let token = self.next_token.take();
                let _ = self.token_slot.set(token);
                Poll::Ready(None)
            }
        }
    }
}

impl RecordBatchStream for PaginatedStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn pagination_err(err: PaginationError) -> MetadataExecutionError {
    MetadataExecutionError::Pagination(err)
}

fn unsupported(reason: impl Into<String>) -> MetadataExecutionError {
    pagination_err(PaginationError::Unsupported {
        reason: reason.into(),
    })
}

fn ensure_deterministic_expr(expr: &Expr) -> std::result::Result<(), MetadataExecutionError> {
    let unsupported_node = expr
        .exists(|node| {
            Ok(match node {
                Expr::ScalarFunction(f) => f.func.signature().volatility != Volatility::Immutable,
                Expr::HigherOrderFunction(f) => {
                    f.func.signature().volatility != Volatility::Immutable
                }
                Expr::ScalarVariable(..)
                | Expr::Exists(_)
                | Expr::ScalarSubquery(_)
                | Expr::InSubquery(_)
                | Expr::SetComparison(_)
                | Expr::OuterReferenceColumn(..) => true,
                _ => false,
            })
        })
        .map_err(Error::from)?;
    if unsupported_node {
        return Err(unsupported(
            "cursor pagination requires a deterministic row-level predicate without volatile functions or subqueries",
        ));
    }
    Ok(())
}

/// Compute a sound-superset DataFusion filter predicate on `k_1` ONLY for
/// certified non-float types so scalar indices can prune rows before
/// `KeysetAfterExec` runs exact Arrow `total_cmp` filtering.
fn sound_superset_first_key_filter(
    col_name: &str,
    col_type: &DataType,
    ordering: &ColumnOrdering,
    key: &EncodedSortKey,
) -> Option<Expr> {
    // Never push IEEE SQL comparisons for floats (signed zero / NaN semantics differ from total_cmp).
    if matches!(
        col_type,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    ) {
        return None;
    }
    let col_expr =
        datafusion::logical_expr::col(datafusion::common::Column::new_unqualified(col_name));
    if matches!(key, EncodedSortKey::Null) {
        return if !ordering.nulls_first {
            // NULLS LAST and cursor is already NULL: only NULLs remain.
            Some(col_expr.is_null())
        } else {
            // NULLS FIRST and cursor is NULL: both remaining NULLs and all non-nulls can match.
            None
        };
    }
    let scalar = key.to_scalar_value(col_type).ok()?;
    let lit_expr = datafusion::logical_expr::lit(scalar);
    let cmp = if ordering.ascending {
        col_expr.clone().gt_eq(lit_expr)
    } else {
        col_expr.clone().lt_eq(lit_expr)
    };
    if !ordering.nulls_first {
        // NULLS LAST: rows after non-null `v` include both `col >=/<= v` AND trailing `col IS NULL`.
        Some(cmp.or(col_expr.is_null()))
    } else {
        Some(cmp)
    }
}

/// Estimate the payload byte size of a single row `row` in `batch` without
/// counting shared backing buffer capacity of the parent array.
fn approx_row_bytes(batch: &RecordBatch, row: usize) -> usize {
    let mut total = 0usize;
    let n = batch.num_rows().max(1);
    for col in batch.columns() {
        if col.is_null(row) {
            continue;
        }
        let col_bytes = match col.data_type() {
            DataType::Utf8 => {
                let a = col.as_string::<i32>();
                a.value(row).len() + 4
            }
            DataType::LargeUtf8 => {
                let a = col.as_string::<i64>();
                a.value(row).len() + 8
            }
            DataType::Utf8View => col.as_string_view().value(row).len() + 16,
            DataType::Binary => {
                let a = col.as_binary::<i32>();
                a.value(row).len() + 4
            }
            DataType::LargeBinary => {
                let a = col.as_binary::<i64>();
                a.value(row).len() + 8
            }
            DataType::BinaryView => col.as_binary_view().value(row).len() + 16,
            dt => dt
                .primitive_width()
                .unwrap_or_else(|| col.get_array_memory_size().div_ceil(n)),
        };
        total = total.saturating_add(col_bytes);
    }
    total
}

impl Scanner {
    fn has_materialized_blob_v2_projection(&self) -> bool {
        let proj = &self.projection_plan.physical_projection;
        self.dataset.schema().fields_pre_order().any(|field| {
            field.is_blob_v2()
                && proj.contains_field_id(field.id)
                && !proj.blob_handling.returns_description(field)
        })
    }

    fn pagination_query_fingerprint(
        &self,
        cursor_kind: &str,
        page_req: &PageRequest,
        expr_filter: Option<&Expr>,
        order_by: Option<&[(ColumnOrdering, DataType)]>,
    ) -> String {
        let mut owned: Vec<(&str, Vec<u8>)> = Vec::new();
        owned.push(("cursor_kind", cursor_kind.as_bytes().to_vec()));
        if let Some(ctx) = &page_req.query_fingerprint_context {
            owned.push(("ctx", ctx.clone()));
        }
        if let Some(expr) = expr_filter {
            owned.push(("filter", expr.to_string().into_bytes()));
        }
        if let Some(order_by) = order_by {
            let mut buf = Vec::new();
            for (col, dt) in order_by {
                buf.extend_from_slice(col.column_name.as_bytes());
                buf.push(0);
                buf.extend_from_slice(format!("{dt:?}").as_bytes());
                buf.push(u8::from(col.ascending));
                buf.push(u8::from(col.nulls_first));
                buf.push(0xff);
            }
            owned.push(("order_by", buf));
        }
        if let Some(max_results) = page_req.max_results {
            owned.push(("max_results", (max_results as u64).to_le_bytes().to_vec()));
        }
        owned.push(("ordered", vec![u8::from(self.ordered)]));
        owned.push(("ordered_results", vec![u8::from(self.ordered_results)]));
        owned.push(("fast_search", vec![u8::from(self.fast_search)]));
        owned.push(("prefilter", vec![u8::from(self.prefilter)]));

        let refs: Vec<(&str, &[u8])> = owned.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        compute_query_fingerprint(&refs)
    }

    /// Execute a paginated scan and publish `next_page_token` (plus optional
    /// full-snapshot `total_hits`) into [`QueryMetadata`] ONLY at clean EOF.
    pub(super) async fn execute_paginated_with_metadata(
        &self,
        page_req: &PageRequest,
        meta_req: MetadataRequest,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        // 1. D1 mutual exclusion with limit/offset.
        if self.limit.is_some() || self.offset.is_some() {
            return Err(Error::invalid_input(
                "paginate() cannot be combined with limit() or offset(); use max_results() for a total cap",
            )
            .into());
        }

        // 2. Closed-world scope allowlist (PR 2A-1 admits ScanKeyset and OrderKeyset).
        if self.nearest.is_some() {
            return Err(unsupported(
                "vector search cursor pagination is not supported in Phase 2",
            ));
        }
        if self.full_text_query.is_some() {
            return Err(unsupported(
                "full-text search cursor pagination lands in PR 2A-2",
            ));
        }
        if self.minhash_query.is_some() {
            return Err(unsupported(
                "minhash_search does not support cursor pagination",
            ));
        }
        if self.aggregate.is_some() {
            return Err(unsupported(
                "aggregate queries do not support cursor pagination",
            ));
        }
        if self.include_deleted_rows {
            return Err(unsupported(
                "include_deleted_rows does not support cursor pagination",
            ));
        }
        if self.filter.query_filter.is_some() {
            return Err(unsupported(
                "vector/FTS query filters do not support cursor pagination",
            ));
        }
        if self.fragments.is_some() {
            return Err(unsupported(
                "custom fragment subsets do not support cursor pagination in v1",
            ));
        }
        if self.external_row_mask.is_some() || self.physical_row_addr_prefilter.is_some() {
            return Err(unsupported(
                "external row masks and physical row-address prefilters do not support cursor pagination in v1",
            ));
        }
        if !self.ordered || !self.ordered_results {
            return Err(Error::invalid_input(
                "cursor pagination requires deterministic ordering (scan_in_order=true and ordered_results=true)",
            )
            .into());
        }
        if self.fast_search {
            return Err(unsupported(
                "fast_search is not supported with cursor pagination",
            ));
        }
        if self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == ConcreteFileVersion::V1
        {
            return Err(unsupported(
                "cursor pagination is not supported on legacy V1 storage format datasets",
            ));
        }
        if self.dataset.mem_wal_index_details().await?.is_some() {
            return Err(unsupported(
                "cursor pagination is not supported on Realtime/MemWAL datasets in Phase 2",
            ));
        }

        // 3. Validate snapshot identity.
        let snapshot_id = self.dataset.snapshot_identity().ok_or_else(|| {
            unsupported(
                "dataset snapshot lacks a non-reused transaction identity required for cursor pagination",
            )
        })?;
        let snapshot_version = self.dataset.manifest().version;

        // 4. Freeze and certify deterministic row-level predicate.
        let expr_filter = self.get_expr_filter()?;
        if let Some(expr) = &expr_filter {
            ensure_deterministic_expr(expr)?;
            if TakeOperation::try_from_expr(expr).is_some() {
                return Err(unsupported(
                    "direct row-id/row-address/row-offset take filters do not support cursor pagination",
                ));
            }
        }

        // 5. Resolve cursor mode (`OrderKeyset` vs `ScanKeyset`) and validate order_by schema.
        let order_cols: Option<Vec<(ColumnOrdering, DataType)>> = match self.ordering.as_deref() {
            Some(ordering) if !ordering.is_empty() => {
                let schema = self.dataset.schema();
                let mut resolved = Vec::with_capacity(ordering.len());
                for col in ordering {
                    let field = schema
                        .fields
                        .iter()
                        .find(|f| f.name == col.column_name)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "order_by column '{}' not found in dataset schema",
                                col.column_name
                            ))
                        })?;
                    let dt = field.data_type();
                    if !is_supported_sort_key_type(&dt) {
                        return Err(unsupported(format!(
                            "order_by column '{}' has unsupported type {dt:?} for cursor pagination",
                            col.column_name
                        )));
                    }
                    resolved.push((col.clone(), dt));
                }
                Some(resolved)
            }
            _ => None,
        };
        let cursor_kind = if order_cols.is_some() {
            "order_keyset"
        } else {
            "scan_keyset"
        };
        let query_fp = self.pagination_query_fingerprint(
            cursor_kind,
            page_req,
            expr_filter.as_ref(),
            order_cols.as_deref(),
        );

        // 6. Decode and validate incoming page_token (if non-empty).
        let incoming_token = match page_req.page_token.as_deref() {
            Some(raw) => decode_page_token(raw).map_err(pagination_err)?,
            None => None,
        };
        let emitted_before: u64 = if let Some(ref tok) = incoming_token {
            if tok.snapshot_version != snapshot_version || tok.snapshot_id != snapshot_id.as_str() {
                return Err(pagination_err(PaginationError::SnapshotMismatch {
                    message: format!(
                        "token snapshot (version={}, id={}) does not match opened dataset (version={}, id={})",
                        tok.snapshot_version,
                        tok.snapshot_id,
                        snapshot_version,
                        snapshot_id.as_str()
                    ),
                }));
            }
            if tok.query_fp != query_fp {
                return Err(pagination_err(PaginationError::QueryMismatch {
                    message: "query parameters do not match the supplied page_token".to_owned(),
                }));
            }
            if let Some(max_res) = page_req.max_results
                && tok.emitted > max_res as u64
            {
                return Err(pagination_err(PaginationError::InvalidPageToken {
                    message: format!(
                        "token emitted count ({}) exceeds max_results ({max_res})",
                        tok.emitted
                    ),
                }));
            }
            tok.emitted
        } else {
            0
        };

        // Compute effective row budget for this page.
        let page_limit = match page_req.max_results {
            Some(max_res) => {
                let remaining = (max_res as u64).saturating_sub(emitted_before);
                usize::try_from(remaining)
                    .unwrap_or(usize::MAX)
                    .min(page_req.page_size.get())
            }
            None => page_req.page_size.get(),
        };

        // Prepare optional full-snapshot `total_hits` counter BEFORE applying cursor bounds.
        let mut base_scanner = self.clone();
        if let Some(expr) = expr_filter.clone() {
            base_scanner.filter_expr(expr);
        }
        let options = base_scanner.execution_options();
        let context = get_task_context(&get_session_context(&options), &options)?;
        let counter = if meta_req.total_hits != TrackTotalHits::Off {
            let mut count_scanner = base_scanner.clone();
            count_scanner.pagination = None;
            Some(CountSource::Deferred(
                count_scanner.scalar_hit_counter(meta_req.total_hits, context.clone())?,
            ))
        } else {
            None
        };

        // Handle `max_results(0)` or already-exhausted `max_results` cleanly.
        if page_limit == 0 {
            let out_schema = self.paginated_output_schema(&base_scanner).await?;
            let token_slot = Arc::new(OnceLock::new());
            let stream = PaginatedStream {
                inner: Box::pin(stream::empty()),
                schema: out_schema,
                token_slot: token_slot.clone(),
                next_token: None,
                done: false,
            };
            return Ok(QueryResult::new_with_page_token(
                DatasetRecordBatchStream::new(Box::pin(stream)),
                counter,
                token_slot,
            ));
        }

        match order_cols {
            None => {
                let resume = match incoming_token.as_ref().map(|t| &t.cursor) {
                    None => None,
                    Some(CursorState::ScanKeyset(pt)) => Some(*pt),
                    Some(_) => {
                        return Err(pagination_err(PaginationError::QueryMismatch {
                            message: "page_token cursor kind does not match scan query".to_owned(),
                        }));
                    }
                };
                self.execute_scan_keyset_page(
                    &base_scanner,
                    page_req,
                    page_limit,
                    emitted_before,
                    resume,
                    snapshot_version,
                    &snapshot_id,
                    query_fp,
                    counter,
                    options,
                    context,
                )
                .await
            }
            Some(order_cols) => {
                let resume = match incoming_token.as_ref().map(|t| &t.cursor) {
                    None => None,
                    Some(CursorState::OrderKeyset { keys, row_addr }) => {
                        if keys.len() != order_cols.len() {
                            return Err(pagination_err(PaginationError::InvalidPageToken {
                                message: format!(
                                    "order_keyset has {} keys, expected {}",
                                    keys.len(),
                                    order_cols.len()
                                ),
                            }));
                        }
                        Some((keys.clone(), *row_addr))
                    }
                    Some(_) => {
                        return Err(pagination_err(PaginationError::QueryMismatch {
                            message: "page_token cursor kind does not match order_by query"
                                .to_owned(),
                        }));
                    }
                };
                self.execute_order_keyset_page(
                    &base_scanner,
                    page_req,
                    page_limit,
                    emitted_before,
                    &order_cols,
                    resume,
                    snapshot_version,
                    &snapshot_id,
                    query_fp,
                    counter,
                    options,
                    context,
                )
                .await
            }
        }
    }

    async fn paginated_output_schema(&self, base_scanner: &Self) -> Result<SchemaRef> {
        let mut schema_scanner = base_scanner.clone();
        schema_scanner.pagination = None;
        schema_scanner.limit = Some(0);
        schema_scanner.offset = None;
        schema_scanner.schema().await
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_scan_keyset_page(
        &self,
        base_scanner: &Self,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        resume: Option<ScanResumePoint>,
        snapshot_version: u64,
        snapshot_id: &crate::dataset::SnapshotIdentity,
        query_fp: String,
        counter: Option<CountSource>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        let manifest_frags = self.dataset.fragments();
        let frag_id_to_ord: HashMap<u64, u32> = manifest_frags
            .iter()
            .enumerate()
            .map(|(ord, frag)| (frag.id, ord as u32))
            .collect();

        // Validate resume coordinates and prune preceding fragments.
        let (selected_frags, boundary_prefilter): (Vec<Fragment>, Option<Arc<RowAddrTreeMap>>) =
            match resume {
                None => (manifest_frags.as_ref().clone(), None),
                Some(pt) => {
                    let Some(frag) = manifest_frags.get(pt.frag_ord as usize) else {
                        return Err(pagination_err(PaginationError::InvalidPageToken {
                            message: format!(
                                "scan_keyset frag_ord {} out of range ({} fragments)",
                                pt.frag_ord,
                                manifest_frags.len()
                            ),
                        }));
                    };
                    if frag.id != pt.frag_id {
                        return Err(pagination_err(PaginationError::InvalidPageToken {
                            message: format!(
                                "scan_keyset frag_id {} does not match manifest fragment {} at ordinal {}",
                                pt.frag_id, frag.id, pt.frag_ord
                            ),
                        }));
                    }
                    let tail_after_boundary = manifest_frags
                        .get((pt.frag_ord as usize) + 1..)
                        .unwrap_or(&[]);
                    match pt.row_off.checked_add(1) {
                        None => (tail_after_boundary.to_vec(), None),
                        Some(min_off) => {
                            if let Some(phys_rows) = frag.physical_rows {
                                let min_off_usize = min_off as usize;
                                if min_off_usize >= phys_rows {
                                    (tail_after_boundary.to_vec(), None)
                                } else {
                                    let mut map = RowAddrTreeMap::new();
                                    let mut bm = RoaringBitmap::from_sorted_iter(
                                        min_off..(phys_rows as u32),
                                    )
                                    .expect("sorted range");
                                    bm.optimize();
                                    map.insert_bitmap(frag.id as u32, bm);
                                    for f in tail_after_boundary {
                                        map.insert_fragment(f.id as u32);
                                    }
                                    (
                                        manifest_frags[pt.frag_ord as usize..].to_vec(),
                                        Some(Arc::new(map)),
                                    )
                                }
                            } else {
                                // Fallback when fragment physical_rows metadata is absent:
                                // stream the boundary fragment and skip `row_off <= pt.row_off` below.
                                (manifest_frags[pt.frag_ord as usize..].to_vec(), None)
                            }
                        }
                    }
                }
            };

        if selected_frags.is_empty() {
            let out_schema = self.paginated_output_schema(base_scanner).await?;
            let token_slot = Arc::new(OnceLock::new());
            let stream = PaginatedStream {
                inner: Box::pin(stream::empty()),
                schema: out_schema,
                token_slot: token_slot.clone(),
                next_token: None,
                done: false,
            };
            return Ok(QueryResult::new_with_page_token(
                DatasetRecordBatchStream::new(Box::pin(stream)),
                counter,
                token_slot,
            ));
        }

        // Phase A: resolve up to `page_limit + 1` matching `_rowaddr`s in strict manifest
        // order WITHOUT hydrating Blob or wide payload columns.
        let mut addr_scanner = base_scanner.clone();
        addr_scanner.pagination = None;
        addr_scanner.limit = None;
        addr_scanner.offset = None;
        addr_scanner.fragments = Some(selected_frags.clone());
        addr_scanner.physical_row_addr_prefilter = boundary_prefilter;
        addr_scanner.ordered = true;
        // If any candidate fragment carries a data overlay, disable scalar index so
        // `new_filtered_read` never appends an out-of-order stale-row UnionExec branch.
        if selected_frags.iter().any(|f| !f.overlays.is_empty()) {
            addr_scanner.use_scalar_index = false;
        }
        addr_scanner.empty_project()?.with_row_address();

        let probe_limit = page_limit.saturating_add(1);
        let addr_plan = addr_scanner.create_plan().await?;
        let mut addr_stream =
            execute_plan_with_context(addr_plan, options.clone(), context.clone())?;
        let mut matched_addrs: Vec<u64> = Vec::with_capacity(probe_limit.min(1024));
        while let Some(batch) = addr_stream.try_next().await.map_err(Error::from)? {
            let col = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("missing _rowaddr in scan keyset address probe"))?
                .as_primitive::<UInt64Type>();
            for &raw_addr in col.values() {
                if let Some(pt) = resume {
                    let ra = RowAddress::from(raw_addr);
                    if ra.fragment_id() as u64 == pt.frag_id && ra.row_offset() <= pt.row_off {
                        continue;
                    }
                }
                matched_addrs.push(raw_addr);
                if matched_addrs.len() >= probe_limit {
                    break;
                }
            }
            if matched_addrs.len() >= probe_limit {
                break;
            }
        }
        // Drop upstream stream immediately so remaining fragments are never read.
        drop(addr_stream);

        let has_more_after_probe = matched_addrs.len() > page_limit;
        matched_addrs.truncate(page_limit);

        // Phase B: respect soft `max_page_bytes` before Blob hydration (if applicable)
        // and hydrate projected user columns ONLY for the deliverable prefix.
        let (deliverable_addrs, truncated_by_bytes) = self
            .trim_addrs_by_blob_descriptions(
                &matched_addrs,
                page_req.max_page_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;

        let (batches, delivered_rows, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs(
                base_scanner,
                &deliverable_addrs,
                page_req.max_page_bytes,
                options,
                context,
            )
            .await?;

        let truncated_early = truncated_by_bytes || truncated_during_stream;
        let new_emitted = emitted_before.saturating_add(delivered_rows as u64);
        let reached_max_results = page_req
            .max_results
            .is_some_and(|cap| new_emitted >= cap as u64);
        let has_more =
            !reached_max_results && delivered_rows > 0 && (has_more_after_probe || truncated_early);

        let next_token = if has_more {
            let last_addr = deliverable_addrs[delivered_rows - 1];
            let ra = RowAddress::from(last_addr);
            let frag_id = ra.fragment_id() as u64;
            let frag_ord = *frag_id_to_ord.get(&frag_id).ok_or_else(|| {
                Error::internal(format!(
                    "delivered row fragment {frag_id} missing from manifest"
                ))
            })?;
            let tok = PageTokenV1::new(
                snapshot_version,
                snapshot_id,
                query_fp,
                new_emitted,
                CursorState::ScanKeyset(ScanResumePoint {
                    frag_ord,
                    frag_id,
                    row_off: ra.row_offset(),
                }),
            );
            Some(encode_page_token(&tok).map_err(pagination_err)?)
        } else {
            None
        };

        let token_slot = Arc::new(OnceLock::new());
        let stream = PaginatedStream {
            inner: Box::pin(stream::iter(batches.into_iter().map(Ok))),
            schema: out_schema,
            token_slot: token_slot.clone(),
            next_token,
            done: false,
        };
        Ok(QueryResult::new_with_page_token(
            DatasetRecordBatchStream::new(Box::pin(stream)),
            counter,
            token_slot,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_order_keyset_page(
        &self,
        base_scanner: &Self,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        order_cols: &[(ColumnOrdering, DataType)],
        resume: Option<(Vec<EncodedSortKey>, u64)>,
        snapshot_version: u64,
        snapshot_id: &crate::dataset::SnapshotIdentity,
        query_fp: String,
        counter: Option<CountSource>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        let probe_limit = page_limit.saturating_add(1);

        // Reconstruct typed 1-row Arrow arrays for the resume key (if resuming).
        let resume_arrays: Option<(Vec<ArrayRef>, u64)> = match &resume {
            Some((keys, row_addr)) => {
                let mut arrs = Vec::with_capacity(keys.len());
                for (k, (_, dt)) in keys.iter().zip(order_cols) {
                    arrs.push(k.to_single_row_array(dt).map_err(pagination_err)?);
                }
                Some((arrs, *row_addr))
            }
            None => None,
        };

        // Sub-Path 2A: attempt single-column B-tree ordered scan with orthogonal resume_after
        // and NO premature inner `with_fetch` before `EqualKeyTieSortExec`.
        let key_batches = if let Some(batches) = self
            .try_execute_btree_order_keyset(
                base_scanner,
                order_cols,
                resume.as_ref(),
                resume_arrays.as_ref(),
                probe_limit,
                options.clone(),
                context.clone(),
            )
            .await?
        {
            batches
        } else {
            // Sub-Path 2B: FilteredReadExec (+ optional certified non-float sound-superset
            // filter) -> KeysetAfterExec (Arrow total_cmp) -> SortExec(fetch = page_limit + 1).
            self.execute_sort_order_keyset(
                base_scanner,
                order_cols,
                resume.as_ref(),
                resume_arrays.as_ref(),
                probe_limit,
                options.clone(),
                context.clone(),
            )
            .await?
        };

        // Flatten ordered `(key_0, ..., key_m-1, _rowaddr)` winners (at most `probe_limit` rows).
        let mut winner_addrs: Vec<u64> = Vec::with_capacity(probe_limit.min(1024));
        let mut winner_keys: Vec<Vec<EncodedSortKey>> = Vec::with_capacity(probe_limit.min(1024));
        for batch in &key_batches {
            let addr_col = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("missing _rowaddr in order_keyset result"))?
                .as_primitive::<UInt64Type>();
            let key_cols: Vec<&dyn Array> = order_cols
                .iter()
                .map(|(col, _)| {
                    batch
                        .column_by_name(&col.column_name)
                        .map(|c| c.as_ref())
                        .ok_or_else(|| {
                            Error::internal(format!(
                                "missing sort column '{}' in order_keyset result",
                                col.column_name
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()?;

            for row in 0..batch.num_rows() {
                if winner_addrs.len() >= probe_limit {
                    break;
                }
                let mut encoded_row = Vec::with_capacity(key_cols.len());
                for col in &key_cols {
                    encoded_row
                        .push(EncodedSortKey::from_array_row(*col, row).map_err(pagination_err)?);
                }
                winner_addrs.push(addr_col.value(row));
                winner_keys.push(encoded_row);
            }
            if winner_addrs.len() >= probe_limit {
                break;
            }
        }

        let has_more_after_probe = winner_addrs.len() > page_limit;
        winner_addrs.truncate(page_limit);
        winner_keys.truncate(page_limit);

        // Phase B: hydrate full user projection ONLY for deliverable prefix `0..k`,
        // keeping exact sorted order and applying soft `max_page_bytes` after global sort.
        let (deliverable_addrs, truncated_by_bytes) = self
            .trim_addrs_by_blob_descriptions(
                &winner_addrs,
                page_req.max_page_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;

        let (batches, delivered_rows, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs(
                base_scanner,
                &deliverable_addrs,
                page_req.max_page_bytes,
                options,
                context,
            )
            .await?;

        let truncated_early = truncated_by_bytes || truncated_during_stream;
        let new_emitted = emitted_before.saturating_add(delivered_rows as u64);
        let reached_max_results = page_req
            .max_results
            .is_some_and(|cap| new_emitted >= cap as u64);
        let has_more =
            !reached_max_results && delivered_rows > 0 && (has_more_after_probe || truncated_early);

        let next_token = if has_more {
            let last_idx = delivered_rows - 1;
            let tok = PageTokenV1::new(
                snapshot_version,
                snapshot_id,
                query_fp,
                new_emitted,
                CursorState::OrderKeyset {
                    keys: winner_keys[last_idx].clone(),
                    row_addr: winner_addrs[last_idx],
                },
            );
            Some(encode_page_token(&tok).map_err(pagination_err)?)
        } else {
            None
        };

        let token_slot = Arc::new(OnceLock::new());
        let stream = PaginatedStream {
            inner: Box::pin(stream::iter(batches.into_iter().map(Ok))),
            schema: out_schema,
            token_slot: token_slot.clone(),
            next_token,
            done: false,
        };
        Ok(QueryResult::new_with_page_token(
            DatasetRecordBatchStream::new(Box::pin(stream)),
            counter,
            token_slot,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_execute_btree_order_keyset(
        &self,
        base_scanner: &Self,
        order_cols: &[(ColumnOrdering, DataType)],
        resume: Option<&(Vec<EncodedSortKey>, u64)>,
        resume_arrays: Option<&(Vec<ArrayRef>, u64)>,
        probe_limit: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<Option<Vec<RecordBatch>>, MetadataExecutionError> {
        let [(ordering, col_type)] = order_cols else {
            return Ok(None);
        };
        let mut filter_plan = base_scanner
            .create_filter_plan(base_scanner.use_scalar_index, None, None)
            .await?;
        let resume_scalar = match resume {
            Some((keys, _)) => Some(keys[0].to_scalar_value(col_type).map_err(pagination_err)?),
            None => None,
        };
        let index_plan = match base_scanner
            .try_ordered_read_unbounded(
                std::slice::from_ref(ordering),
                &mut filter_plan,
                resume_scalar,
            )
            .await
        {
            Ok(plan) => plan,
            Err(decline) if base_scanner.ordered_index == OrderedIndexMode::Required => {
                return Err(Error::invalid_input_source(decline.into()).into());
            }
            Err(_) => return Ok(None),
        };
        let sort_options = SortOptions {
            descending: !ordering.ascending,
            nulls_first: ordering.nulls_first,
        };
        let (resume_key, resume_row_addr) = match resume_arrays {
            Some((arrs, addr)) => (Some(arrs[0].clone()), Some(*addr)),
            None => (None, None),
        };
        let tie_sorted = Arc::new(EqualKeyTieSortExec::try_new(
            index_plan,
            sort_options,
            resume_key,
            resume_row_addr,
            probe_limit,
        )?);
        let stream = execute_plan_with_context(tie_sorted, options, context)?;
        let batches: Vec<RecordBatch> = stream.try_collect().await.map_err(Error::from)?;
        Ok(Some(batches))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_sort_order_keyset(
        &self,
        base_scanner: &Self,
        order_cols: &[(ColumnOrdering, DataType)],
        resume: Option<&(Vec<EncodedSortKey>, u64)>,
        resume_arrays: Option<&(Vec<ArrayRef>, u64)>,
        probe_limit: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<Vec<RecordBatch>, MetadataExecutionError> {
        // Build a lightweight scan reading ONLY `(order_cols..., _rowaddr)` (+ filter cols).
        let mut scan = base_scanner.clone();
        scan.pagination = None;
        scan.limit = None;
        scan.offset = None;
        scan.ordering = None;

        // Add optional sound-superset filter on `k_1` for certified non-float types.
        if let Some((keys, _)) = resume
            && let Some(superset) = sound_superset_first_key_filter(
                &order_cols[0].0.column_name,
                &order_cols[0].1,
                &order_cols[0].0,
                &keys[0],
            )
        {
            let combined = match scan.get_expr_filter()? {
                Some(existing) => existing.and(superset),
                None => superset,
            };
            scan.filter_expr(combined);
        }

        let order_col_names: Vec<&str> = order_cols
            .iter()
            .map(|(col, _)| col.column_name.as_str())
            .collect();
        scan.project(&order_col_names)?.with_row_address();

        let mut plan = scan.create_plan().await?;
        let schema = plan.schema();

        if let Some((arrs, row_addr)) = resume_arrays {
            let orderings: Vec<ColumnOrdering> =
                order_cols.iter().map(|(c, _)| c.clone()).collect();
            plan = Arc::new(KeysetAfterExec::try_new(
                plan,
                orderings,
                arrs.clone(),
                *row_addr,
            )?);
        }

        let mut sort_exprs = Vec::with_capacity(order_cols.len() + 1);
        for (col, _) in order_cols {
            let expr = expressions::col(&col.column_name, schema.as_ref()).map_err(Error::from)?;
            sort_exprs.push(PhysicalSortExpr {
                expr,
                options: SortOptions {
                    descending: !col.ascending,
                    nulls_first: col.nulls_first,
                },
            });
        }
        sort_exprs.push(PhysicalSortExpr {
            expr: expressions::col(ROW_ADDR, schema.as_ref()).map_err(Error::from)?,
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        });
        let lex = LexOrdering::new(sort_exprs).expect("non-empty order_by");
        plan = Arc::new(SortExec::new(lex, plan).with_fetch(Some(probe_limit)));

        // Optimize physical plan (single-partition TopK merge).
        let optimizer = get_physical_optimizer();
        let mut cfg = ConfigOptions::default();
        cfg.execution.target_partitions = self
            .target_parallelism
            .unwrap_or_else(get_num_compute_intensive_cpus);
        for rule in optimizer.rules {
            plan = rule.optimize(plan, &cfg).map_err(Error::from)?;
        }

        let stream = execute_plan_with_context(plan, options, context)?;
        let batches: Vec<RecordBatch> = stream.try_collect().await.map_err(Error::from)?;
        Ok(batches)
    }

    /// When `max_page_bytes` is set AND the query materializes Blob v2 columns,
    /// inspect the tiny inline `(position, size)` Blob v2 descriptions BEFORE
    /// hydrating any Blob bytes so an oversized row `k+1` is never reserved on page `k`.
    async fn trim_addrs_by_blob_descriptions(
        &self,
        addrs: &[u64],
        max_page_bytes: Option<usize>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<u64>, bool)> {
        let Some(budget) = max_page_bytes else {
            return Ok((addrs.to_vec(), false));
        };
        if addrs.len() <= 1 || !self.has_materialized_blob_v2_projection() {
            return Ok((addrs.to_vec(), false));
        }
        let blob_field_names: Vec<String> = self
            .dataset
            .schema()
            .fields_pre_order()
            .filter(|f| {
                f.is_blob_v2()
                    && self
                        .projection_plan
                        .physical_projection
                        .contains_field_id(f.id)
                    && !self
                        .projection_plan
                        .physical_projection
                        .blob_handling
                        .returns_description(f)
            })
            .map(|f| f.name.clone())
            .collect();
        if blob_field_names.is_empty() {
            return Ok((addrs.to_vec(), false));
        }

        let desc_proj = self
            .dataset
            .empty_projection()
            .union_columns(&blob_field_names, OnMissing::Error)?
            .with_blob_handling(BlobHandling::BlobsDescriptions);

        let addr_schema = Arc::new(ArrowSchema::new(vec![ROW_ADDR_FIELD.clone()]));
        let addr_batch = RecordBatch::try_new(
            addr_schema.clone(),
            vec![Arc::new(UInt64Array::from(addrs.to_vec())) as ArrayRef],
        )?;
        let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;
        let desc_plan = self.take(source, desc_proj)?;
        let desc_stream = execute_plan_with_context(desc_plan, options, context)?;
        let desc_batches: Vec<RecordBatch> = desc_stream.try_collect().await?;

        let mut cumulative: usize = 0;
        let mut keep_count: usize = 0;
        for batch in &desc_batches {
            let size_cols: Vec<&UInt64Array> = blob_field_names
                .iter()
                .filter_map(|name| batch.column_by_name(name))
                .filter_map(|col| col.as_any().downcast_ref::<StructArray>())
                .filter_map(|s| s.column_by_name("size"))
                .map(|c| c.as_primitive::<UInt64Type>())
                .collect();
            for row in 0..batch.num_rows() {
                let mut row_bytes: usize = 0;
                for sc in &size_cols {
                    if !sc.is_null(row) {
                        row_bytes = row_bytes
                            .saturating_add(usize::try_from(sc.value(row)).unwrap_or(usize::MAX));
                    }
                }
                if keep_count > 0 && cumulative.saturating_add(row_bytes) > budget {
                    return Ok((addrs[..keep_count].to_vec(), true));
                }
                cumulative = cumulative.saturating_add(row_bytes);
                keep_count += 1;
                if cumulative >= budget && keep_count < addrs.len() {
                    return Ok((addrs[..keep_count].to_vec(), true));
                }
            }
        }
        Ok((addrs.to_vec(), false))
    }

    /// Hydrate projected user columns (including dynamic expressions and Blobs)
    /// for an exact ordered slice of physical `_rowaddr`s, honoring optional soft
    /// `max_page_bytes` truncation without dropping forward progress on row 0.
    async fn hydrate_ordered_addrs(
        &self,
        base_scanner: &Self,
        addrs: &[u64],
        max_page_bytes: Option<usize>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<RecordBatch>, usize, bool, SchemaRef)> {
        if addrs.is_empty() {
            let schema = self.paginated_output_schema(base_scanner).await?;
            return Ok((Vec::new(), 0, false, schema));
        }

        let addr_schema = Arc::new(ArrowSchema::new(vec![ROW_ADDR_FIELD.clone()]));
        let addr_batch = RecordBatch::try_new(
            addr_schema.clone(),
            vec![Arc::new(UInt64Array::from(addrs.to_vec())) as ArrayRef],
        )?;
        let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;

        let mut plan = self.take(source, self.projection_plan.physical_projection.clone())?;
        if self.projection_plan.must_add_row_offset {
            plan = Arc::new(AddRowOffsetExec::try_new(plan, self.dataset.clone()).await?);
        }
        let final_projection = self.calculate_final_projection(plan.schema().as_ref())?;
        plan = Arc::new(DFProjectionExec::try_new(final_projection, plan)?);
        let out_schema = plan.schema();

        let mut stream = execute_plan_with_context(plan, options, context)?;
        let mut batches = Vec::new();
        let mut delivered_rows: usize = 0;
        let mut cumulative_bytes: usize = 0;
        let mut truncated_by_bytes = false;

        while let Some(batch) = stream.try_next().await? {
            if batch.num_rows() == 0 {
                continue;
            }
            if let Some(budget) = max_page_bytes {
                let batch_bytes: usize = (0..batch.num_rows())
                    .map(|r| approx_row_bytes(&batch, r))
                    .fold(0usize, usize::saturating_add);
                if delivered_rows > 0 && cumulative_bytes.saturating_add(batch_bytes) > budget {
                    let mut fit_rows = 0usize;
                    let mut partial_bytes = 0usize;
                    for r in 0..batch.num_rows() {
                        let rb = approx_row_bytes(&batch, r);
                        if cumulative_bytes
                            .saturating_add(partial_bytes)
                            .saturating_add(rb)
                            > budget
                        {
                            break;
                        }
                        partial_bytes = partial_bytes.saturating_add(rb);
                        fit_rows += 1;
                    }
                    if fit_rows > 0 {
                        batches.push(batch.slice(0, fit_rows));
                        delivered_rows += fit_rows;
                    }
                    truncated_by_bytes = true;
                    break;
                }
                if delivered_rows == 0 && batch_bytes > budget && batch.num_rows() > 1 {
                    let mut fit_rows = 1usize;
                    let mut partial_bytes = approx_row_bytes(&batch, 0);
                    for r in 1..batch.num_rows() {
                        let rb = approx_row_bytes(&batch, r);
                        if partial_bytes.saturating_add(rb) > budget {
                            break;
                        }
                        partial_bytes = partial_bytes.saturating_add(rb);
                        fit_rows += 1;
                    }
                    batches.push(batch.slice(0, fit_rows));
                    delivered_rows += fit_rows;
                    if fit_rows < batch.num_rows() || delivered_rows < addrs.len() {
                        truncated_by_bytes = true;
                        break;
                    }
                    cumulative_bytes = partial_bytes;
                    continue;
                }
                cumulative_bytes = cumulative_bytes.saturating_add(batch_bytes);
                delivered_rows += batch.num_rows();
                batches.push(batch);
                if cumulative_bytes >= budget && delivered_rows < addrs.len() {
                    truncated_by_bytes = true;
                    break;
                }
            } else {
                delivered_rows += batch.num_rows();
                batches.push(batch);
            }
        }

        Ok((batches, delivered_rows, truncated_by_bytes, out_schema))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow_array::{
        Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
        StringArray, TimestampNanosecondArray, cast::AsArray, types::Int32Type,
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::ScalarIndexParams;
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::scanner::{HitRelation, MetadataAccessError, TotalHits};
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

    async fn collect_all_pages(
        dataset: &Arc<Dataset>,
        page_size: usize,
        configure: impl Fn(&mut Scanner),
        max_results: Option<usize>,
        max_page_bytes: Option<usize>,
    ) -> (Vec<RecordBatch>, usize) {
        let mut token: Option<String> = None;
        let mut all_batches = Vec::new();
        let mut pages = 0usize;
        loop {
            let mut scan = dataset.scan();
            configure(&mut scan);
            let mut req = PageRequest::new(NonZeroUsize::new(page_size).unwrap());
            if let Some(tok) = token.take() {
                req = req.with_page_token(tok);
            }
            if let Some(cap) = max_results {
                req = req.with_max_results(cap);
            }
            if let Some(bytes) = max_page_bytes {
                req = req.with_max_page_bytes(bytes);
            }
            scan.paginate(req);
            let mut res = scan
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .expect("paginated execution succeeds");
            while let Some(batch) = res.try_next().await.expect("page batch") {
                if batch.num_rows() > 0 {
                    all_batches.push(batch);
                }
            }
            pages += 1;
            let meta = res.metadata().expect("EOF metadata published");
            token = meta.next_page_token.clone();
            if token.is_none() {
                break;
            }
            assert!(pages < 500, "pagination loop did not terminate");
        }
        (all_batches, pages)
    }

    fn extract_i32_col(batches: &[RecordBatch], col_name: &str) -> Vec<Option<i32>> {
        let mut out = Vec::new();
        for batch in batches {
            let arr = batch
                .column_by_name(col_name)
                .unwrap()
                .as_primitive::<Int32Type>();
            for i in 0..arr.len() {
                out.push(if arr.is_null(i) {
                    None
                } else {
                    Some(arr.value(i))
                });
            }
        }
        out
    }

    fn init_test_clock() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
    }

    async fn oracle_order_keyset_ids(
        dataset: &Arc<Dataset>,
        filter: Option<&str>,
        orderings: &[ColumnOrdering],
    ) -> Vec<Option<i32>> {
        let mut cols: Vec<&str> = vec!["id"];
        for ord in orderings {
            if !cols.contains(&ord.column_name.as_str()) {
                cols.push(ord.column_name.as_str());
            }
        }
        let mut scan = dataset.scan();
        if let Some(f) = filter {
            scan.filter(f).unwrap();
        }
        scan.project(&cols).unwrap().with_row_address();
        let batches: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        if batches.is_empty() {
            return Vec::new();
        }
        let schema = batches[0].schema();
        let merged = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        if merged.num_rows() == 0 {
            return Vec::new();
        }
        let mut sort_cols: Vec<arrow_ord::sort::SortColumn> = orderings
            .iter()
            .map(|ord| arrow_ord::sort::SortColumn {
                values: merged.column_by_name(&ord.column_name).unwrap().clone(),
                options: Some(SortOptions {
                    descending: !ord.ascending,
                    nulls_first: ord.nulls_first,
                }),
            })
            .collect();
        sort_cols.push(arrow_ord::sort::SortColumn {
            values: merged.column_by_name(ROW_ADDR).unwrap().clone(),
            options: Some(SortOptions {
                descending: false,
                nulls_first: false,
            }),
        });
        let indices = arrow_ord::sort::lexsort_to_indices(&sort_cols, None).unwrap();
        let sorted_ids = arrow_select::take::take(
            merged.column_by_name("id").unwrap().as_ref(),
            &indices,
            None,
        )
        .unwrap();
        let id_arr = sorted_ids.as_primitive::<Int32Type>();
        (0..id_arr.len())
            .map(|i| (!id_arr.is_null(i)).then(|| id_arr.value(i)))
            .collect()
    }

    async fn write_multi_fragment_dataset(uri: &str, enable_stable_row_ids: bool) -> Arc<Dataset> {
        init_test_clock();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tenant", DataType::Int32, false),
            Field::new("ts", DataType::Int64, true),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let mut ds = None;
        for frag in 0..3_i32 {
            let start = frag * 10;
            let ids: Vec<i32> = (start..start + 10).collect();
            let tenants: Vec<i32> = ids.iter().map(|i| i % 3).collect();
            let ts: Vec<Option<i64>> = ids
                .iter()
                .map(|i| {
                    if i % 5 == 0 {
                        None
                    } else {
                        Some((i % 4) as i64 * 100)
                    }
                })
                .collect();
            let payloads: Vec<String> = ids.iter().map(|i| format!("row-{i:04}-payload")).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(Int32Array::from(tenants)),
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
            let mut params = WriteParams {
                mode: if frag == 0 {
                    WriteMode::Create
                } else {
                    WriteMode::Append
                },
                enable_stable_row_ids,
                ..Default::default()
            };
            if frag > 0 {
                params.max_rows_per_file = 10;
            }
            ds = Some(Dataset::write(reader, uri, Some(params)).await.unwrap());
        }
        let mut ds = ds.unwrap();
        // Delete rows across fragments to test deletion vector handling.
        ds.delete("id IN (2, 11, 15, 29)").await.unwrap();
        Arc::new(ds)
    }

    #[rstest]
    #[tokio::test]
    async fn scan_keyset_matches_oracle_across_fragments_deletions_and_stable_ids(
        #[values(false, true)] stable_ids: bool,
        #[values(1, 3, 26)] page_size: usize,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("scan_ds").to_string_lossy().to_string();
        let ds = write_multi_fragment_dataset(&uri, stable_ids).await;

        // Oracle: full unfiltered manifest-order scan.
        let oracle_batches: Vec<RecordBatch> = ds
            .scan()
            .project(&["id"])
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let oracle_ids = extract_i32_col(&oracle_batches, "id");
        assert_eq!(oracle_ids.len(), 26);

        let (paged_batches, pages) = collect_all_pages(
            &ds,
            page_size,
            |s| {
                s.project(&["id"]).unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(extract_i32_col(&paged_batches, "id"), oracle_ids);
        // Exact multiple EOF (`page_size = 26`, 26 rows) must finish in 1 page with no trailing empty page.
        if page_size == 26 {
            assert_eq!(pages, 1);
        }

        // Filtered ScanKeyset + max_results cap.
        let filtered_oracle: Vec<RecordBatch> = ds
            .scan()
            .filter("tenant = 1")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let expected_filtered = extract_i32_col(&filtered_oracle, "id");
        let (paged_filtered, _) = collect_all_pages(
            &ds,
            2,
            |s| {
                s.filter("tenant = 1").unwrap().project(&["id"]).unwrap();
            },
            Some(5),
            None,
        )
        .await;
        assert_eq!(
            extract_i32_col(&paged_filtered, "id"),
            expected_filtered[..5.min(expected_filtered.len())].to_vec()
        );
    }

    #[tokio::test]
    async fn default_options_eof_token_and_cancel_semantics_three_rows() {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("three_rows").to_string_lossy().to_string();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![10, 20, 30]))],
        )
        .unwrap();
        let ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap(),
        );

        // Page 1 with default MetadataRequest (TrackTotalHits::Off).
        let mut s1 = ds.scan();
        s1.paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let mut r1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        assert!(matches!(r1.metadata(), Err(MetadataAccessError::Pending)));
        let b1: Vec<RecordBatch> = (&mut r1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b1, "id"), vec![Some(10)]);
        let tok1 = r1
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("page 1 token");

        // Cancel before EOF must NOT publish a token.
        let mut s_cancel = ds.scan();
        s_cancel.paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok1));
        let mut r_cancel = s_cancel
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let handle = r_cancel.metadata_handle();
        r_cancel.close();
        assert!(matches!(
            handle.metadata(),
            Err(MetadataAccessError::Cancelled)
        ));

        // Page 2 -> token; Page 3 -> None.
        let mut s2 = ds.scan();
        s2.paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok1));
        let mut r2 = s2
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b2: Vec<RecordBatch> = (&mut r2).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b2, "id"), vec![Some(20)]);
        let tok2 = r2
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("page 2 token");

        let mut s3 = ds.scan();
        s3.paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok2));
        let mut r3 = s3
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b3: Vec<RecordBatch> = (&mut r3).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b3, "id"), vec![Some(30)]);
        assert_eq!(r3.metadata().unwrap().next_page_token, None);
    }

    #[tokio::test]
    async fn total_hits_counts_full_snapshot_not_page_and_projection_or_page_size_can_vary() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("meta_ds").to_string_lossy().to_string();
        let ds = write_multi_fragment_dataset(&uri, false).await;

        let mut s1 = ds.scan();
        s1.filter("tenant = 0")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let mut r1 = s1
            .try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
            )
            .await
            .unwrap();
        let b1: Vec<RecordBatch> = (&mut r1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b1, "id").len(), 2);
        let m1 = r1.metadata().unwrap().clone();
        let expected_total = m1.total_hits.expect("total_hits present");
        assert!(
            expected_total.value > 2,
            "must count full snapshot, not just page"
        );
        assert_eq!(expected_total.relation, HitRelation::Exact);
        let tok1 = m1.next_page_token.expect("token present");

        // Page 2 changes both page_size (2 -> 4) AND projection (id -> id, payload), and must succeed.
        let mut s2 = ds.scan();
        s2.filter("tenant = 0")
            .unwrap()
            .project(&["id", "payload"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(4).unwrap()).with_page_token(&tok1));
        let mut r2 = s2
            .try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
            )
            .await
            .unwrap();
        let b2: Vec<RecordBatch> = (&mut r2).try_collect().await.unwrap();
        assert_eq!(b2[0].num_columns(), 2);
        assert_eq!(
            r2.metadata().unwrap().total_hits,
            Some(TotalHits {
                value: expected_total.value,
                relation: HitRelation::Exact
            })
        );

        // Mutating filter must fail with QueryMismatch.
        let mut s_bad = ds.scan();
        s_bad
            .filter("tenant = 1")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(&tok1));
        let err = s_bad
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .err()
            .expect("query mismatch");
        assert!(matches!(
            err,
            MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn snapshot_mismatch_on_version_drift_and_drop_recreate() {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("snap_ds").to_string_lossy().to_string();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        let ds_v1 = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(b1.clone())], schema.clone()),
                &uri,
                None,
            )
            .await
            .unwrap(),
        );

        let mut s1 = ds_v1.scan();
        s1.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let mut r1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let _: Vec<_> = (&mut r1).try_collect().await.unwrap();
        let tok = r1.metadata().unwrap().next_page_token.clone().unwrap();

        // Append v2 -> applying v1 token to v2 fails with SnapshotMismatch.
        let ds_v2 = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(b1.clone())], schema.clone()),
                &uri,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let mut s_v2 = ds_v2.scan();
        s_v2.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(&tok));
        assert!(matches!(
            s_v2.try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::SnapshotMismatch { .. }
            ))
        ));

        // Drop & recreate at same version = 1 -> SnapshotMismatch.
        std::fs::remove_dir_all(&uri).unwrap();
        let ds_recreated = Arc::new(
            Dataset::write(RecordBatchIterator::new(vec![Ok(b1)], schema), &uri, None)
                .await
                .unwrap(),
        );
        assert_eq!(ds_recreated.version().version, 1);
        let mut s_rec = ds_recreated.scan();
        s_rec.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(&tok));
        assert!(matches!(
            s_rec
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::SnapshotMismatch { .. }
            ))
        ));
    }

    #[tokio::test]
    async fn closed_world_rejections_and_max_page_bytes_short_page() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("guards_ds").to_string_lossy().to_string();
        let ds = write_multi_fragment_dataset(&uri, false).await;

        // D1: limit / offset combined with paginate -> InvalidInput.
        let mut s_lim = ds.scan();
        s_lim
            .limit(Some(5), None)
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_lim
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Execution(
                Error::InvalidInput { .. }
            ))
        ));

        // Legacy try_into_stream on paginated scanner -> InvalidInput.
        let mut s_legacy = ds.scan();
        s_legacy.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(s_legacy.try_into_stream().await.is_err());

        // Volatile filter -> Unsupported.
        let mut s_vol = ds.scan();
        s_vol
            .filter("random() > 0.5")
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_vol
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // include_deleted_rows -> Unsupported.
        let mut s_del = ds.scan();
        s_del
            .with_row_id()
            .include_deleted_rows()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_del
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Soft max_page_bytes causes short pages yet still returns all 26 rows with 0 dups/skips.
        let oracle: Vec<RecordBatch> = ds
            .scan()
            .project(&["id", "payload"])
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let expected_ids = extract_i32_col(&oracle, "id");
        let (short_batches, pages) = collect_all_pages(
            &ds,
            10,
            |s| {
                s.project(&["id", "payload"]).unwrap();
            },
            None,
            Some(40),
        )
        .await;
        assert!(pages > 3, "soft max_page_bytes should split pages early");
        assert_eq!(extract_i32_col(&short_batches, "id"), expected_ids);
    }

    #[rstest]
    #[tokio::test]
    async fn order_keyset_btree_multi_segment_ties_nulls_and_filter(
        #[values(true, false)] ascending: bool,
        #[values(true, false)] nulls_first: bool,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("btree_ds").to_string_lossy().to_string();
        let ds_mut = write_multi_fragment_dataset(&uri, false).await;
        let mut ds = Arc::try_unwrap(ds_mut).unwrap();
        ds.create_index(
            &["ts"],
            IndexType::BTree,
            Some("ts_btree".to_owned()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        // Append another fragment and build a second B-tree segment to exercise multi-segment merge.
        let schema = Arc::new(Schema::from(ds.schema()));
        let extra = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![100, 101, 102, 103])),
                Arc::new(Int32Array::from(vec![1, 1, 2, 0])),
                Arc::new(Int64Array::from(vec![
                    Some(100),
                    None,
                    Some(100),
                    Some(300),
                ])),
                Arc::new(StringArray::from(vec!["e0", "e1", "e2", "e3"])),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(extra)], schema),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let ds = Arc::new(ds);

        let ordering = ColumnOrdering {
            column_name: "ts".to_owned(),
            ascending,
            nulls_first,
        };

        // Full-sort Oracle on (ts, _rowaddr ASC).
        let expected_ids =
            oracle_order_keyset_ids(&ds, None, std::slice::from_ref(&ordering)).await;

        // Page with page_size = 1 (worst-case equal-key tie boundary across segments & NULLs),
        // requiring OrderedIndexScanExec + EqualKeyTieSortExec (no silent sort fallback).
        let (paged, _) = collect_all_pages(
            &ds,
            1,
            |s| {
                s.project(&["id", "ts"])
                    .unwrap()
                    .order_by(Some(vec![ordering.clone()]))
                    .unwrap()
                    .ordered_index(OrderedIndexMode::Required);
            },
            None,
            None,
        )
        .await;
        assert_eq!(extract_i32_col(&paged, "id"), expected_ids);

        // Filtered B-tree OrderKeyset (`ts >= 100`) intersecting user SargableQuery with resume_after.
        let expected_filtered_ids =
            oracle_order_keyset_ids(&ds, Some("ts >= 100"), std::slice::from_ref(&ordering)).await;
        let (paged_filtered, _) = collect_all_pages(
            &ds,
            3,
            |s| {
                s.filter("ts >= 100")
                    .unwrap()
                    .project(&["id", "ts"])
                    .unwrap()
                    .order_by(Some(vec![ordering.clone()]))
                    .unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(
            extract_i32_col(&paged_filtered, "id"),
            expected_filtered_ids
        );
    }

    #[rstest]
    #[tokio::test]
    async fn order_keyset_float_signed_zero_nan_decimal_and_timestamp(
        #[values(true, false)] ascending: bool,
        #[values(true, false)] nulls_first: bool,
    ) {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("float_ds").to_string_lossy().to_string();
        let dec_type = DataType::Decimal128(20, 4);
        let ts_type = DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("f", DataType::Float64, true),
            Field::new("d", dec_type.clone(), true),
            Field::new("t", ts_type.clone(), true),
        ]));
        // Includes Gate 1 #6 counterexample: (+0.0 at earlier addr, -0.0 at later addr),
        // plus -Inf, +Inf, -NaN, +NaN, and NULLs.
        let floats = vec![
            Some(0.0_f64),
            Some(-0.0_f64),
            Some(f64::NEG_INFINITY),
            Some(f64::INFINITY),
            Some(-f64::NAN),
            Some(f64::NAN),
            None,
            Some(-0.0_f64),
            Some(0.0_f64),
            None,
        ];
        let ids: Vec<i32> = (0..floats.len() as i32).collect();
        let decs = Decimal128Array::from(
            ids.iter()
                .map(|i| (*i % 3 != 0).then_some((*i as i128) * 10_000_000_000 + 7))
                .collect::<Vec<_>>(),
        )
        .with_data_type(dec_type);
        let tss = TimestampNanosecondArray::from(
            ids.iter()
                .map(|i| (*i % 4 != 0).then_some(1_700_000_000_000_000_000_i64 + (*i as i64) * 17))
                .collect::<Vec<_>>(),
        )
        .with_timezone("UTC");
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Float64Array::from(floats)),
                Arc::new(decs),
                Arc::new(tss),
            ],
        )
        .unwrap();
        let ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap(),
        );

        for col_name in ["f", "d", "t"] {
            let ordering = ColumnOrdering {
                column_name: col_name.to_owned(),
                ascending,
                nulls_first,
            };
            let expected_ids =
                oracle_order_keyset_ids(&ds, None, std::slice::from_ref(&ordering)).await;
            let (paged, _) = collect_all_pages(
                &ds,
                1,
                |s| {
                    s.project(&["id", col_name])
                        .unwrap()
                        .order_by(Some(vec![ordering.clone()]))
                        .unwrap();
                },
                None,
                None,
            )
            .await;
            assert_eq!(
                extract_i32_col(&paged, "id"),
                expected_ids,
                "mismatch on col={col_name}, asc={ascending}, nulls_first={nulls_first}"
            );
        }
    }

    #[tokio::test]
    async fn order_keyset_multi_column_filtered_and_stable_row_ids() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("reevo_ds").to_string_lossy().to_string();
        let ds = write_multi_fragment_dataset(&uri, true).await;

        let orderings = vec![
            ColumnOrdering::asc_nulls_first("tenant".to_owned()),
            ColumnOrdering::desc_nulls_last("ts".to_owned()),
        ];
        let expected_ids = oracle_order_keyset_ids(&ds, Some("tenant >= 1"), &orderings).await;
        let (paged, _) = collect_all_pages(
            &ds,
            2,
            |s| {
                s.filter("tenant >= 1")
                    .unwrap()
                    .project(&["id", "tenant", "ts"])
                    .unwrap()
                    .order_by(Some(orderings.clone()))
                    .unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(extract_i32_col(&paged, "id"), expected_ids);
    }
}
