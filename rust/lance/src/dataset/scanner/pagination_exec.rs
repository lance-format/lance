// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical execution plans and streaming orchestration for snapshot-bound
//! cursor pagination (`ScanKeyset`, `OrderKeyset`, and `FtsSearchAfter`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, ready};

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, RecordBatch, RecordBatchOptions, StructArray,
    UInt64Array,
    cast::AsArray,
    types::{
        Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
        UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_ord::ord::make_comparator;
use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef, SortOptions};
use arrow_select::filter::filter_record_batch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion, TreeNodeVisitor};
use datafusion::common::{DataFusionError, ScalarValue};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Volatility};
use datafusion::physical_expr::utils::collect_columns;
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
use futures::{FutureExt, Stream, TryStreamExt, stream};
use lance_core::datatypes::{BlobHandling, BlobKind, Field as LanceField};
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ADDR_FIELD, ROW_ID_FIELD, ROW_OFFSET_FIELD};
use lance_datafusion::chunker::StrictBatchSizeStream;
use lance_datafusion::exec::{
    LanceExecutionOptions, RecordBatchExec, execute_plan_with_context, get_session_context,
    get_task_context,
};
use lance_file::version::ConcreteFileVersion;
use lance_index::scalar::inverted::query::FtsSearchAfter;
use lance_index::scalar::inverted::{DOC_INDEX_COL, SCORE_COL, SCORE_FIELD};
use lance_index::vector::DIST_COL;
use lance_select::RowAddrTreeMap;
use lance_table::format::Fragment;
use roaring::RoaringBitmap;

use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::io::exec::{AddRowOffsetExec, optimizer_config, physical_optimizer};
use crate::{Error, Result};

use super::fts::validate_fts_query_contract;
use super::metadata::{
    CountSource, MetadataExecutionError, MetadataRequest, QueryResult, TrackTotalHits,
};
use super::pagination::{
    CursorState, EncodedSortKey, PageRequest, PageTokenV1, PaginationError, ScanResumePoint,
    compute_query_fingerprint, decode_page_token, encode_page_token, is_supported_sort_key_type,
};
use super::pagination_fts::encode_fts_query_canonical;
use super::source::TakeOperation;
use super::total_order::total_order_key;
use super::{ColumnOrdering, DatasetRecordBatchStream, OrderedIndexMode, Scanner};

/// Physical filter keeping rows strictly after `(resume_keys..., resume_row_addr)`
/// under Arrow's exact `make_comparator` (`total_cmp`) lexicographic order.
///
/// Input batches must lay out the flattened sort key columns at positional indices
/// `0..ordering.len()`, followed by `_rowaddr`.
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
        if schema.fields().len() < ordering.len() + 1 {
            return Err(Error::invalid_input(format!(
                "KeysetAfterExec input schema has {} columns, expected at least {}",
                schema.fields().len(),
                ordering.len() + 1
            )));
        }
        for (idx, (ord, arr)) in ordering.iter().zip(&resume_arrays).enumerate() {
            let field = schema.field(idx);
            if field.data_type() != arr.data_type() {
                return Err(Error::invalid_input(format!(
                    "KeysetAfterExec type mismatch for '{}' (col {idx}): input {:?} vs resume {:?}",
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
        for (idx, (ord, resume_arr)) in ordering.iter().zip(resume_arrays).enumerate() {
            let col = batch.column(idx);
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

pub(super) fn pagination_err(err: PaginationError) -> MetadataExecutionError {
    MetadataExecutionError::Pagination(err)
}

pub(super) fn unsupported(reason: impl Into<String>) -> MetadataExecutionError {
    pagination_err(PaginationError::Unsupported {
        reason: reason.into(),
    })
}

fn ensure_deterministic_expr(expr: &Expr) -> std::result::Result<(), MetadataExecutionError> {
    let unsupported_node = expr
        .exists(|node| {
            Ok(match node {
                Expr::ScalarFunction(f) => {
                    f.func.signature().volatility != Volatility::Immutable
                        || !lance_datafusion::udf::is_builtin_scalar_udf(f.func.as_ref())
                }
                Expr::HigherOrderFunction(f) => {
                    f.func.signature().volatility != Volatility::Immutable
                        || !lance_datafusion::udf::is_builtin_higher_order_udf(f.func.as_ref())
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
            "cursor pagination requires a deterministic row-level predicate using built-in immutable functions without volatile functions, custom UDFs, or subqueries",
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

/// Estimate the payload byte size of a single value `row` in `col` without
/// smearing shared backing buffer capacity across rows.
fn approx_array_value_bytes(col: &dyn Array, row: usize) -> usize {
    if col.is_null(row) {
        return 0;
    }
    match col.data_type() {
        DataType::Null => 0,
        DataType::Boolean => 1,
        DataType::FixedSizeBinary(w) => (*w).max(0) as usize,
        DataType::Utf8 => col.as_string::<i32>().value(row).len().saturating_add(4),
        DataType::LargeUtf8 => col.as_string::<i64>().value(row).len().saturating_add(8),
        DataType::Utf8View => col.as_string_view().value(row).len().saturating_add(16),
        DataType::Binary => col.as_binary::<i32>().value(row).len().saturating_add(4),
        DataType::LargeBinary => col.as_binary::<i64>().value(row).len().saturating_add(8),
        DataType::BinaryView => col.as_binary_view().value(row).len().saturating_add(16),
        DataType::Struct(_) => {
            let s = col.as_struct();
            s.columns()
                .iter()
                .map(|child| approx_array_value_bytes(child.as_ref(), row))
                .fold(0usize, usize::saturating_add)
        }
        DataType::List(_) => {
            let l = col.as_list::<i32>();
            let val = l.value(row);
            (0..val.len())
                .map(|i| approx_array_value_bytes(val.as_ref(), i))
                .fold(4usize, usize::saturating_add)
        }
        DataType::LargeList(_) => {
            let l = col.as_list::<i64>();
            let val = l.value(row);
            (0..val.len())
                .map(|i| approx_array_value_bytes(val.as_ref(), i))
                .fold(8usize, usize::saturating_add)
        }
        DataType::FixedSizeList(_, _) => {
            let l = col.as_fixed_size_list();
            let val = l.value(row);
            (0..val.len())
                .map(|i| approx_array_value_bytes(val.as_ref(), i))
                .fold(0usize, usize::saturating_add)
        }
        dt => dt
            .primitive_width()
            .unwrap_or_else(|| col.get_array_memory_size().div_ceil(col.len().max(1))),
    }
}

/// Exact per-row upper bound matching [`approx_array_value_bytes`] for strictly
/// fixed-width Arrow types (`None` for any variable-width, dictionary, or
/// unsupported nested type).
fn fixed_datatype_approx_bytes(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::Null => Some(0),
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(w) => usize::try_from(*w).ok(),
        DataType::FixedSizeList(item, len) => {
            let len = usize::try_from(*len).ok()?;
            fixed_datatype_approx_bytes(item.data_type())?.checked_mul(len)
        }
        DataType::Struct(children) => {
            let mut sum = 0usize;
            for child in children.iter() {
                sum = sum.checked_add(fixed_datatype_approx_bytes(child.data_type())?)?;
            }
            Some(sum)
        }
        dt => dt.primitive_width(),
    }
}

/// Exact per-row upper bound matching [`approx_row_bytes`] when every field in
/// `schema` is strictly fixed-width (`None` if any field is variable-width or
/// overflows `usize`).
fn fixed_schema_approx_row_bytes(schema: &ArrowSchema) -> Option<usize> {
    let mut sum = 0usize;
    for field in schema.fields() {
        sum = sum.checked_add(fixed_datatype_approx_bytes(field.data_type())?)?;
    }
    Some(sum)
}

#[cfg(test)]
#[derive(Default)]
struct TestHydrationProbe {
    waves: std::sync::atomic::AtomicUsize,
    saw_filtered_read_exec: std::sync::atomic::AtomicBool,
    saw_take_exec: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
tokio::task_local! {
    static TEST_HYDRATION_PROBE: Arc<TestHydrationProbe>;
}

#[cfg(test)]
fn record_test_hydration_plan(plan: &Arc<dyn ExecutionPlan>) {
    fn inspect_plan(plan: &Arc<dyn ExecutionPlan>, probe: &TestHydrationProbe) {
        let name = plan.name();
        if name == "FilteredReadExec" {
            probe
                .saw_filtered_read_exec
                .store(true, std::sync::atomic::Ordering::Relaxed);
        } else if name == "Take" || name == "TakeExec" {
            probe
                .saw_take_exec
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for child in plan.children() {
            inspect_plan(child, probe);
        }
    }

    let _ = TEST_HYDRATION_PROBE.try_with(|probe| {
        probe
            .waves
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        inspect_plan(plan, probe);
    });
}

/// Estimate the payload byte size of a single row `row` in `batch`.
pub(super) fn approx_row_bytes(batch: &RecordBatch, row: usize) -> usize {
    batch
        .columns()
        .iter()
        .map(|col| approx_array_value_bytes(col.as_ref(), row))
        .fold(0usize, usize::saturating_add)
}

fn eval_projection_batch(
    batch: &RecordBatch,
    exprs: &[(Arc<dyn PhysicalExpr>, String)],
    schema: &SchemaRef,
) -> Result<RecordBatch> {
    let arrays = exprs
        .iter()
        .map(|(expr, _)| {
            expr.evaluate(batch)
                .and_then(|v| v.into_array(batch.num_rows()))
        })
        .collect::<datafusion::error::Result<Vec<_>>>()
        .map_err(Error::from)?;
    RecordBatch::try_new_with_options(
        schema.clone(),
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .map_err(Error::from)
}

/// Non-failing lower bound for row `row` in `phys_batch` under `final_projection`.
/// Sums exact byte sizes of direct `Column` passthrough outputs and fixed widths of
/// non-nullable primitive outputs without evaluating fallible expressions.
fn min_projected_row_bytes(
    phys_batch: &RecordBatch,
    row: usize,
    exprs: &[(Arc<dyn PhysicalExpr>, String)],
    schema: &SchemaRef,
) -> usize {
    let mut total = 0usize;
    for ((expr, _), field) in exprs.iter().zip(schema.fields()) {
        if let Some(col_expr) = expr.downcast_ref::<expressions::Column>() {
            total = total.saturating_add(approx_array_value_bytes(
                phys_batch.column(col_expr.index()).as_ref(),
                row,
            ));
        } else if !field.is_nullable()
            && let Some(width) = field.data_type().primitive_width()
        {
            total = total.saturating_add(width);
        }
    }
    total
}

enum SingleRowEval {
    Batch { batch: RecordBatch, bytes: usize },
    ExceedsBudget,
}

/// Evaluate `final_projection` on a 1-row physical batch with budget-aware error
/// isolation: when `allow_truncate` is true (`delivered_rows > 0`), checks direct
/// non-failing column lower bounds first and evaluates remaining expressions so an
/// excluded row whose non-failing output columns already exceed `remaining_budget`
/// truncates the current page instead of failing it.
fn eval_single_row_with_budget(
    single_phys: &RecordBatch,
    exprs: &[(Arc<dyn PhysicalExpr>, String)],
    schema: &SchemaRef,
    allow_truncate: bool,
    remaining_budget: usize,
) -> Result<SingleRowEval> {
    if allow_truncate {
        let min_bytes = min_projected_row_bytes(single_phys, 0, exprs, schema);
        if min_bytes > remaining_budget {
            return Ok(SingleRowEval::ExceedsBudget);
        }
    }
    let mut arrays: Vec<Option<ArrayRef>> = Vec::with_capacity(exprs.len());
    let mut known_bytes = 0usize;
    let mut first_err: Option<Error> = None;
    for (expr, _) in exprs {
        match expr
            .evaluate(single_phys)
            .and_then(|v| v.into_array(single_phys.num_rows()))
        {
            Ok(arr) => {
                known_bytes = known_bytes.saturating_add(approx_array_value_bytes(arr.as_ref(), 0));
                if allow_truncate && known_bytes > remaining_budget {
                    return Ok(SingleRowEval::ExceedsBudget);
                }
                arrays.push(Some(arr));
            }
            Err(e) => {
                if !allow_truncate {
                    return Err(Error::from(e));
                }
                if first_err.is_none() {
                    first_err = Some(Error::from(e));
                }
                arrays.push(None);
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    let final_arrays: Vec<ArrayRef> = arrays
        .into_iter()
        .map(|a| a.expect("all expressions succeeded"))
        .collect();
    let batch = RecordBatch::try_new_with_options(
        schema.clone(),
        final_arrays,
        &RecordBatchOptions::new().with_row_count(Some(single_phys.num_rows())),
    )
    .map_err(Error::from)?;
    Ok(SingleRowEval::Batch {
        batch,
        bytes: known_bytes,
    })
}

/// Estimate the hydrated byte size of a single row `row` from a batch taken with
/// `BlobHandling::AllDescriptions`, paired with the original Lance schema field.
/// Returns `(known_bytes, has_unknown_external_blob)`.
pub(super) fn field_contains_blob(field: &LanceField) -> bool {
    field.is_blob() || field.is_blob_v2() || field.children.iter().any(field_contains_blob)
}

fn is_fixed_width_type(dt: &DataType) -> bool {
    dt.primitive_width().is_some()
        || matches!(dt, DataType::Boolean | DataType::FixedSizeBinary(_))
        || match dt {
            DataType::FixedSizeList(f, _) => is_fixed_width_type(f.data_type()),
            DataType::Struct(fields) => fields.iter().all(|f| is_fixed_width_type(f.data_type())),
            _ => false,
        }
}

fn fixed_type_min_bytes(dt: &DataType) -> usize {
    if let Some(w) = dt.primitive_width() {
        w
    } else {
        match dt {
            DataType::Boolean => 1,
            DataType::Utf8 | DataType::Binary | DataType::List(_) => std::mem::size_of::<i32>(),
            DataType::LargeUtf8 | DataType::LargeBinary | DataType::LargeList(_) => {
                std::mem::size_of::<i64>()
            }
            DataType::Utf8View | DataType::BinaryView => 16,
            DataType::FixedSizeBinary(n) => (*n).max(0) as usize,
            DataType::FixedSizeList(f, n) => {
                fixed_type_min_bytes(f.data_type()).saturating_mul((*n).max(0) as usize)
            }
            DataType::Struct(fields) => fields
                .iter()
                .map(|f| fixed_type_min_bytes(f.data_type()))
                .fold(0usize, usize::saturating_add),
            _ => 0,
        }
    }
}

fn estimate_described_value_bytes(
    col: &dyn Array,
    row: usize,
    field: &LanceField,
    orig_handling: &BlobHandling,
) -> (usize, bool) {
    if col.is_null(row) {
        return (0, false);
    }
    if field.is_blob()
        && !orig_handling.returns_description(field)
        && let Some(desc) = col.as_any().downcast_ref::<StructArray>()
    {
        let size = desc
            .column_by_name("size")
            .and_then(|c| c.as_primitive_opt::<UInt64Type>())
            .filter(|c| !c.is_null(row))
            .map(|c| c.value(row))
            .unwrap_or(0);
        let is_unknown_external = desc
            .column_by_name("kind")
            .and_then(|c| c.as_primitive_opt::<UInt8Type>())
            .filter(|c| !c.is_null(row))
            .is_some_and(|c| c.value(row) == BlobKind::External as u8 && size == 0);
        if is_unknown_external {
            // Even when payload length is unknown (`size == 0`), a non-null `LargeBinary`
            // entry still incurs its 8-byte Arrow offset cost (`approx_array_value_bytes`).
            return (8, true);
        }
        let bytes = usize::try_from(size)
            .unwrap_or(usize::MAX)
            .saturating_add(8);
        return (bytes, false);
    }
    match col.data_type() {
        DataType::Struct(_) => {
            let s = col.as_struct();
            let mut total = 0usize;
            let mut has_unknown = false;
            for (child_arr, child_field) in s.columns().iter().zip(&field.children) {
                let (b, u) = estimate_described_value_bytes(
                    child_arr.as_ref(),
                    row,
                    child_field,
                    orig_handling,
                );
                total = total.saturating_add(b);
                has_unknown |= u;
            }
            (total, has_unknown)
        }
        DataType::List(_) if !field.children.is_empty() => {
            let l = col.as_list::<i32>();
            let val = l.value(row);
            let child_field = &field.children[0];
            let mut total = 4usize;
            let mut has_unknown = false;
            for i in 0..val.len() {
                let (b, u) =
                    estimate_described_value_bytes(val.as_ref(), i, child_field, orig_handling);
                total = total.saturating_add(b);
                has_unknown |= u;
            }
            (total, has_unknown)
        }
        DataType::LargeList(_) if !field.children.is_empty() => {
            let l = col.as_list::<i64>();
            let val = l.value(row);
            let child_field = &field.children[0];
            let mut total = 8usize;
            let mut has_unknown = false;
            for i in 0..val.len() {
                let (b, u) =
                    estimate_described_value_bytes(val.as_ref(), i, child_field, orig_handling);
                total = total.saturating_add(b);
                has_unknown |= u;
            }
            (total, has_unknown)
        }
        DataType::FixedSizeList(_, _) if !field.children.is_empty() => {
            let l = col.as_fixed_size_list();
            let val = l.value(row);
            let child_field = &field.children[0];
            let mut total = 0usize;
            let mut has_unknown = false;
            for i in 0..val.len() {
                let (b, u) =
                    estimate_described_value_bytes(val.as_ref(), i, child_field, orig_handling);
                total = total.saturating_add(b);
                has_unknown |= u;
            }
            (total, has_unknown)
        }
        _ => (approx_array_value_bytes(col, row), false),
    }
}

/// Split any batch larger than `max_rows` via zero-copy `RecordBatch::slice`
/// without merging across batches.
fn split_batches_by_max_rows(batches: Vec<RecordBatch>, max_rows: usize) -> Vec<RecordBatch> {
    let chunk_size = max_rows.max(1);
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        if batch.num_rows() <= chunk_size {
            out.push(batch);
        } else {
            let mut offset = 0usize;
            while offset < batch.num_rows() {
                let len = (batch.num_rows() - offset).min(chunk_size);
                out.push(batch.slice(offset, len));
                offset += len;
            }
        }
    }
    out
}

pub(super) fn encode_len_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn build_addr_source_batch_with_column(
    addrs: &[u64],
    metric_col: Option<(&str, &[f32])>,
) -> Result<RecordBatch> {
    if let Some((col_name, values)) = metric_col {
        debug_assert_eq!(addrs.len(), values.len());
        let metric_field = if col_name == SCORE_COL {
            SCORE_FIELD.clone()
        } else {
            arrow_schema::Field::new(col_name, DataType::Float32, true)
        };
        let schema = Arc::new(ArrowSchema::new(vec![ROW_ADDR_FIELD.clone(), metric_field]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(addrs.to_vec())) as ArrayRef,
                Arc::new(Float32Array::from(values.to_vec())) as ArrayRef,
            ],
        )
        .map_err(Error::from)
    } else {
        let schema = Arc::new(ArrowSchema::new(vec![ROW_ADDR_FIELD.clone()]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(UInt64Array::from(addrs.to_vec())) as ArrayRef],
        )
        .map_err(Error::from)
    }
}

/// Lossless, boundary-preserving canonical encoding of an Arrow array so
/// nested literals such as `List(["a, b"])` vs `List(["a", "b"])` never collide.
fn encode_arrow_array_canonical(arr: &dyn Array, out: &mut Vec<u8>) {
    encode_len_bytes(out, format!("{:?}", arr.data_type()).as_bytes());
    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for row in 0..arr.len() {
        if arr.is_null(row) {
            out.push(0);
            continue;
        }
        out.push(1);
        match arr.data_type() {
            DataType::Boolean => out.push(u8::from(arr.as_boolean().value(row))),
            DataType::Int8 => {
                out.extend_from_slice(&arr.as_primitive::<Int8Type>().value(row).to_le_bytes())
            }
            DataType::Int16 => {
                out.extend_from_slice(&arr.as_primitive::<Int16Type>().value(row).to_le_bytes())
            }
            DataType::Int32 => {
                out.extend_from_slice(&arr.as_primitive::<Int32Type>().value(row).to_le_bytes())
            }
            DataType::Int64 => {
                out.extend_from_slice(&arr.as_primitive::<Int64Type>().value(row).to_le_bytes())
            }
            DataType::UInt8 => {
                out.extend_from_slice(&arr.as_primitive::<UInt8Type>().value(row).to_le_bytes())
            }
            DataType::UInt16 => {
                out.extend_from_slice(&arr.as_primitive::<UInt16Type>().value(row).to_le_bytes())
            }
            DataType::UInt32 => {
                out.extend_from_slice(&arr.as_primitive::<UInt32Type>().value(row).to_le_bytes())
            }
            DataType::UInt64 => {
                out.extend_from_slice(&arr.as_primitive::<UInt64Type>().value(row).to_le_bytes())
            }
            DataType::Float16 => out.extend_from_slice(
                &arr.as_primitive::<Float16Type>()
                    .value(row)
                    .to_bits()
                    .to_le_bytes(),
            ),
            DataType::Float32 => out.extend_from_slice(
                &arr.as_primitive::<Float32Type>()
                    .value(row)
                    .to_bits()
                    .to_le_bytes(),
            ),
            DataType::Float64 => out.extend_from_slice(
                &arr.as_primitive::<Float64Type>()
                    .value(row)
                    .to_bits()
                    .to_le_bytes(),
            ),
            DataType::Utf8 => encode_len_bytes(out, arr.as_string::<i32>().value(row).as_bytes()),
            DataType::LargeUtf8 => {
                encode_len_bytes(out, arr.as_string::<i64>().value(row).as_bytes())
            }
            DataType::Utf8View => encode_len_bytes(out, arr.as_string_view().value(row).as_bytes()),
            DataType::Binary => encode_len_bytes(out, arr.as_binary::<i32>().value(row)),
            DataType::LargeBinary => encode_len_bytes(out, arr.as_binary::<i64>().value(row)),
            DataType::BinaryView => encode_len_bytes(out, arr.as_binary_view().value(row)),
            DataType::FixedSizeBinary(_) => {
                encode_len_bytes(out, arr.as_fixed_size_binary().value(row))
            }
            DataType::List(_) => {
                let elem = arr.as_list::<i32>().value(row);
                encode_arrow_array_canonical(elem.as_ref(), out);
            }
            DataType::LargeList(_) => {
                let elem = arr.as_list::<i64>().value(row);
                encode_arrow_array_canonical(elem.as_ref(), out);
            }
            DataType::FixedSizeList(_, _) => {
                let elem = arr.as_fixed_size_list().value(row);
                encode_arrow_array_canonical(elem.as_ref(), out);
            }
            DataType::Struct(_) => {
                let s = arr.as_struct();
                out.extend_from_slice(&(s.num_columns() as u64).to_le_bytes());
                for (field, child) in s.fields().iter().zip(s.columns()) {
                    encode_len_bytes(out, field.name().as_bytes());
                    let single = child.slice(row, 1);
                    encode_arrow_array_canonical(single.as_ref(), out);
                }
            }
            DataType::Map(_, _) => {
                let entries = arr.as_map().value(row);
                encode_arrow_array_canonical(&entries, out);
            }
            _ => {
                if let Ok(sv) = ScalarValue::try_from_array(arr, row) {
                    encode_len_bytes(out, format!("{sv:?}").as_bytes());
                } else {
                    encode_len_bytes(out, format!("{:?}", arr.slice(row, 1)).as_bytes());
                }
            }
        }
    }
}

fn encode_scalar_canonical(scalar: &ScalarValue, out: &mut Vec<u8>) {
    encode_len_bytes(out, format!("{:?}", scalar.data_type()).as_bytes());
    match scalar.to_array_of_size(1) {
        Ok(arr) => {
            out.push(1);
            encode_arrow_array_canonical(arr.as_ref(), out);
        }
        Err(_) => {
            out.push(0);
            encode_len_bytes(out, format!("{scalar:?}").as_bytes());
        }
    }
}

struct CanonicalExprEncoder<'a> {
    out: &'a mut Vec<u8>,
}

impl<'n> TreeNodeVisitor<'n> for CanonicalExprEncoder<'_> {
    type Node = Expr;

    fn f_down(&mut self, node: &'n Expr) -> datafusion::error::Result<TreeNodeRecursion> {
        self.out.push(b'(');
        match node {
            Expr::Literal(sv, meta) => {
                encode_len_bytes(self.out, b"Lit");
                encode_scalar_canonical(sv, self.out);
                encode_len_bytes(self.out, format!("{meta:?}").as_bytes());
            }
            Expr::Column(c) => {
                encode_len_bytes(self.out, b"Col");
                match &c.relation {
                    Some(rel) => {
                        self.out.push(1);
                        encode_len_bytes(self.out, format!("{rel:?}").as_bytes());
                    }
                    None => self.out.push(0),
                }
                encode_len_bytes(self.out, c.name.as_bytes());
            }
            Expr::BinaryExpr(b) => {
                encode_len_bytes(self.out, b"Bin");
                encode_len_bytes(self.out, format!("{:?}", b.op).as_bytes());
            }
            Expr::ScalarFunction(f) => {
                encode_len_bytes(self.out, b"Fn");
                encode_len_bytes(self.out, f.func.name().as_bytes());
                self.out
                    .extend_from_slice(&(f.args.len() as u64).to_le_bytes());
            }
            Expr::Alias(a) => {
                encode_len_bytes(self.out, b"Alias");
                match &a.relation {
                    Some(rel) => {
                        self.out.push(1);
                        encode_len_bytes(self.out, format!("{rel:?}").as_bytes());
                    }
                    None => self.out.push(0),
                }
                encode_len_bytes(self.out, a.name.as_bytes());
                encode_len_bytes(self.out, format!("{:?}", a.metadata).as_bytes());
            }
            Expr::Cast(c) => {
                encode_len_bytes(self.out, b"Cast");
                encode_len_bytes(self.out, format!("{:?}", c.field).as_bytes());
            }
            Expr::TryCast(c) => {
                encode_len_bytes(self.out, b"TryCast");
                encode_len_bytes(self.out, format!("{:?}", c.field).as_bytes());
            }
            Expr::InList(il) => {
                encode_len_bytes(self.out, b"InList");
                self.out.push(u8::from(il.negated));
                self.out
                    .extend_from_slice(&(il.list.len() as u64).to_le_bytes());
            }
            Expr::Between(b) => {
                encode_len_bytes(self.out, b"Between");
                self.out.push(u8::from(b.negated));
            }
            Expr::Like(l) => {
                encode_len_bytes(self.out, b"Like");
                self.out.push(u8::from(l.negated));
                self.out.push(u8::from(l.case_insensitive));
                encode_len_bytes(self.out, format!("{:?}", l.escape_char).as_bytes());
            }
            Expr::SimilarTo(l) => {
                encode_len_bytes(self.out, b"SimilarTo");
                self.out.push(u8::from(l.negated));
                self.out.push(u8::from(l.case_insensitive));
                encode_len_bytes(self.out, format!("{:?}", l.escape_char).as_bytes());
            }
            Expr::Not(_) => encode_len_bytes(self.out, b"Not"),
            Expr::Negative(_) => encode_len_bytes(self.out, b"Neg"),
            Expr::IsNull(_) => encode_len_bytes(self.out, b"IsNull"),
            Expr::IsNotNull(_) => encode_len_bytes(self.out, b"IsNotNull"),
            Expr::IsTrue(_) => encode_len_bytes(self.out, b"IsTrue"),
            Expr::IsFalse(_) => encode_len_bytes(self.out, b"IsFalse"),
            Expr::IsNotTrue(_) => encode_len_bytes(self.out, b"IsNotTrue"),
            Expr::IsNotFalse(_) => encode_len_bytes(self.out, b"IsNotFalse"),
            Expr::IsUnknown(_) => encode_len_bytes(self.out, b"IsUnknown"),
            Expr::IsNotUnknown(_) => encode_len_bytes(self.out, b"IsNotUnknown"),
            Expr::Case(case) => {
                encode_len_bytes(self.out, b"Case");
                self.out.push(u8::from(case.expr.is_some()));
                self.out
                    .extend_from_slice(&(case.when_then_expr.len() as u64).to_le_bytes());
                self.out.push(u8::from(case.else_expr.is_some()));
            }
            Expr::Unnest(u) => {
                encode_len_bytes(self.out, b"Unnest");
                self.out.push(u8::from(u.outer));
            }
            other => {
                encode_len_bytes(self.out, b"Other");
                encode_len_bytes(self.out, format!("{other:?}").as_bytes());
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn f_up(&mut self, _node: &'n Expr) -> datafusion::error::Result<TreeNodeRecursion> {
        self.out.push(b')');
        Ok(TreeNodeRecursion::Continue)
    }
}

#[doc(hidden)]
pub fn encode_expr_canonical(expr: &Expr) -> Vec<u8> {
    let mut out = Vec::new();
    let mut visitor = CanonicalExprEncoder { out: &mut out };
    let _ = expr.visit(&mut visitor);
    out
}

#[derive(Clone, Debug)]
struct ResolvedOrderColumn {
    ordering: ColumnOrdering,
    data_type: DataType,
    /// Unescaped top-level field name when safe for scalar filter pushdown
    /// (`fields.len() == 1` and not a Blob column).
    pushdown_field_name: Option<String>,
}

impl Scanner {
    fn has_materialized_blob_projection(&self) -> bool {
        let proj = &self.projection_plan.physical_projection;
        self.dataset.schema().fields_pre_order().any(|field| {
            field.is_blob()
                && proj.contains_field_id(field.id)
                && !proj.blob_handling.returns_description(field)
        })
    }

    fn has_blob_projection(&self) -> bool {
        let proj = &self.projection_plan.physical_projection;
        self.dataset.schema().fields_pre_order().any(|field| {
            (field.is_blob() || field.is_blob_v2()) && proj.contains_field_id(field.id)
        })
    }

    /// Returns `Some(exact_max_row_bytes)` when this scanner's projection is
    /// strictly fixed-width, non-blob, and consists solely of direct
    /// non-fallible column passthroughs, allowing `hydrate_ordered_addrs_with_budget`
    /// to hydrate the full page upfront in `max_batch`-sized waves whenever
    /// `addrs.len() * exact_max_row_bytes` fits within the remaining `max_page_bytes`
    /// budget (covering both default V2 `FilteredReadExec` and legacy V1 `TakeExec`).
    fn fixed_width_single_wave_row_bytes(
        &self,
        metric_col_name: Option<&str>,
    ) -> Result<Option<usize>> {
        if self.has_blob_projection() {
            return Ok(None);
        }
        let phys_arrow = self.projection_plan.physical_projection.to_arrow_schema();
        let mut probe_fields: Vec<Arc<arrow_schema::Field>> = phys_arrow.fields().to_vec();
        let mut push_unique = |field: arrow_schema::Field| {
            if !probe_fields.iter().any(|f| f.name() == field.name()) {
                probe_fields.push(Arc::new(field));
            }
        };
        push_unique(ROW_ADDR_FIELD.clone());
        push_unique(ROW_ID_FIELD.clone());
        if self.projection_plan.must_add_row_offset {
            push_unique(ROW_OFFSET_FIELD.clone());
        }
        if let Some(col_name) = metric_col_name {
            let metric_field = if col_name == SCORE_COL {
                SCORE_FIELD.clone()
            } else {
                arrow_schema::Field::new(col_name, DataType::Float32, true)
            };
            push_unique(metric_field);
        }
        let probe_schema = ArrowSchema::new(probe_fields);
        if fixed_schema_approx_row_bytes(&probe_schema).is_none() {
            return Ok(None);
        }
        let final_projection = self.calculate_final_projection(&probe_schema)?;
        let mut out_fields = Vec::with_capacity(final_projection.len());
        for (expr, name) in &final_projection {
            let Some(col) = expr.downcast_ref::<expressions::Column>() else {
                return Ok(None);
            };
            let Some(src_field) = probe_schema.fields().get(col.index()) else {
                return Ok(None);
            };
            out_fields.push(Arc::new(src_field.as_ref().clone().with_name(name)));
        }
        let probe_out_schema = ArrowSchema::new(out_fields);
        Ok(fixed_schema_approx_row_bytes(&probe_out_schema))
    }

    pub(super) fn build_paginated_query_result(
        &self,
        batches: Vec<RecordBatch>,
        out_schema: SchemaRef,
        counter: Option<CountSource>,
        next_token: Option<String>,
    ) -> QueryResult {
        let batch_size = self.get_batch_size().max(1);
        let inner: Pin<Box<dyn Stream<Item = datafusion::error::Result<RecordBatch>> + Send>> =
            if self.strict_batch_size {
                Box::pin(StrictBatchSizeStream::new(
                    stream::iter(batches.into_iter().map(Ok)),
                    batch_size,
                ))
            } else {
                let split = split_batches_by_max_rows(batches, batch_size);
                Box::pin(stream::iter(split.into_iter().map(Ok)))
            };
        let token_slot = Arc::new(OnceLock::new());
        let stream = PaginatedStream {
            inner,
            schema: out_schema,
            token_slot: token_slot.clone(),
            next_token,
            done: false,
        };
        QueryResult::new_with_page_token(
            DatasetRecordBatchStream::new(Box::pin(stream)),
            counter,
            token_slot,
        )
    }

    fn pagination_query_fingerprint(
        &self,
        cursor_kind: &str,
        page_req: &PageRequest,
        expr_filter: Option<&Expr>,
        order_by: Option<&[ResolvedOrderColumn]>,
        fts_query_fp: Option<&[u8]>,
        vector_query_fp: Option<&[u8]>,
    ) -> String {
        let mut owned: Vec<(&str, Vec<u8>)> = Vec::new();
        owned.push(("cursor_kind", cursor_kind.as_bytes().to_vec()));
        if let Some(ctx) = &page_req.query_fingerprint_context {
            owned.push(("ctx", ctx.clone()));
        }
        if let Some(expr) = expr_filter {
            owned.push(("filter", encode_expr_canonical(expr)));
        }
        if let Some(order_by) = order_by {
            let mut buf = Vec::new();
            for col in order_by {
                buf.extend_from_slice(col.ordering.column_name.as_bytes());
                buf.push(0);
                buf.extend_from_slice(format!("{:?}", col.data_type).as_bytes());
                buf.push(u8::from(col.ordering.ascending));
                buf.push(u8::from(col.ordering.nulls_first));
                buf.push(0xff);
            }
            owned.push(("order_by", buf));
        }
        if let Some(fts_bytes) = fts_query_fp {
            owned.push(("fts_query", fts_bytes.to_vec()));
            if let Some(index_name) = self.fts_index_name() {
                owned.push(("fts_index_name", index_name.as_bytes().to_vec()));
            }
        }
        if let Some(vec_bytes) = vector_query_fp {
            owned.push(("vector_query", vec_bytes.to_vec()));
        }
        if let Some(max_results) = page_req.max_results {
            owned.push(("max_results", (max_results as u64).to_le_bytes().to_vec()));
        }
        owned.push(("ordered", vec![u8::from(self.ordered)]));
        owned.push(("ordered_results", vec![u8::from(self.ordered_results)]));
        owned.push(("fast_search", vec![u8::from(self.fast_search)]));
        owned.push(("prefilter", vec![u8::from(self.prefilter)]));
        // Under `fast_search`, scalar index selection determines which unindexed
        // fragments are skipped during filter planning; bind the cursor token to it.
        if self.fast_search {
            let mut scalar_buf = Vec::new();
            scalar_buf.push(u8::from(self.use_scalar_index));
            let mut ignored: Vec<&str> = self
                .ignored_scalar_index_names
                .iter()
                .map(String::as_str)
                .collect();
            ignored.sort_unstable();
            scalar_buf.extend_from_slice(&(ignored.len() as u64).to_le_bytes());
            for name in ignored {
                encode_len_bytes(&mut scalar_buf, name.as_bytes());
            }
            match &self.scalar_index_selection {
                Some(sel) => {
                    scalar_buf.push(1);
                    encode_len_bytes(&mut scalar_buf, sel.index_name.as_bytes());
                    let mut seg_uuids: Vec<uuid::Uuid> =
                        sel.segments.iter().map(|s| s.uuid).collect();
                    seg_uuids.sort_unstable();
                    scalar_buf.extend_from_slice(&(seg_uuids.len() as u64).to_le_bytes());
                    for uuid in seg_uuids {
                        scalar_buf.extend_from_slice(uuid.as_bytes());
                    }
                    match &sel.segment_uuids {
                        Some(explicit) => {
                            scalar_buf.push(1);
                            let mut ids: Vec<uuid::Uuid> = explicit.iter().copied().collect();
                            ids.sort_unstable();
                            scalar_buf.extend_from_slice(&(ids.len() as u64).to_le_bytes());
                            for uuid in ids {
                                scalar_buf.extend_from_slice(uuid.as_bytes());
                            }
                        }
                        None => scalar_buf.push(0),
                    }
                }
                None => scalar_buf.push(0),
            }
            owned.push(("fast_search_scalar_index_scope", scalar_buf));
        }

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
        // 1. D1 mutual exclusion with limit/offset and shared scanner option validation.
        if self.limit.is_some() || self.offset.is_some() {
            return Err(Error::invalid_input(
                "paginate() cannot be combined with limit() or offset(); use max_results() for a total cap",
            )
            .into());
        }
        self.validate_options().await?;

        // 2. Closed-world scope allowlist (ScanKeyset, OrderKeyset, FtsSearchAfter, VectorFrontier).
        if self.nearest.is_some() {
            if self.full_text_query.is_some() {
                return Err(unsupported(
                    "hybrid vector + full-text search cursor pagination is not supported yet",
                ));
            }
            if self.ordering.as_deref().is_some_and(|o| !o.is_empty()) {
                return Err(unsupported(
                    "combining nearest with order_by is not supported for cursor pagination",
                ));
            }
            if self.is_batch_nearest || self.nearest_query_count > 1 {
                return Err(unsupported(
                    "batch vector search does not support cursor pagination",
                ));
            }
            if self.nearest_refine.is_some() || self.quantized_refine_factor.is_some() {
                return Err(unsupported(
                    "cross-column or quantized_refine_factor vector search does not support cursor pagination",
                ));
            }
            if meta_req.total_hits != TrackTotalHits::Off {
                return Err(MetadataExecutionError::UnsupportedMetadata(
                    "total_hits requires a visible row-level scalar or simple lexical scan".into(),
                ));
            }
        }
        if self.full_text_query.is_some() && self.ordering.as_deref().is_some_and(|o| !o.is_empty())
        {
            return Err(unsupported(
                "combining full_text_search with order_by is not supported for cursor pagination",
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
        if self.fast_search && self.full_text_query.is_none() {
            return Err(unsupported(
                "fast_search is not supported with cursor pagination",
            ));
        }
        if self.fast_search && meta_req.total_hits != TrackTotalHits::Off {
            return Err(MetadataExecutionError::UnsupportedMetadata(
                "total_hits is not supported with fast_search".into(),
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

        // 4. Certify deterministic row-level predicate BEFORE constant folding
        // (so SQL/Substrait `now()`, `current_timestamp()`, etc. are rejected rather than
        // silently folded into unstable timestamp literals), then freeze the optimized AST.
        if let Some(raw_expr) = self.get_raw_expr_filter()? {
            ensure_deterministic_expr(&raw_expr)?;
        }
        let expr_filter = self.get_expr_filter()?;
        if let Some(expr) = &expr_filter {
            ensure_deterministic_expr(expr)?;
            if TakeOperation::try_from_expr(expr).is_some() {
                return Err(unsupported(
                    "direct row-id/row-address/row-offset take filters do not support cursor pagination",
                ));
            }
        }

        // 5. Resolve vector query, FTS query, or `order_by` schema.
        let (resolved_vector, vector_query_fp) = match &self.nearest {
            Some(q) => {
                if !self.prefilter && !self.filter.is_none() {
                    return Err(unsupported(
                        "vector search cursor pagination with a filter requires prefilter(true)",
                    ));
                }
                if let Some(expr) = &expr_filter
                    && expr
                        .column_refs()
                        .iter()
                        .any(|column| column.name == DIST_COL)
                {
                    return Err(unsupported(
                        "vector search cursor pagination cannot filter on _distance",
                    ));
                }
                let resolved = self.resolve_vector_frontier_query(q, page_req).await?;
                let fp = resolved.encode_canonical_fingerprint();
                (Some(resolved), Some(fp))
            }
            None => (None, None),
        };

        let (resolved_fts, fts_query_fp) = match &self.full_text_query {
            Some(fts) => {
                if fts.limit.is_some() {
                    return Err(unsupported(
                        "paginate() cannot be combined with FullTextSearchQuery::limit; use page_size or max_results() instead",
                    ));
                }
                if fts.wand_factor.is_some_and(|w| w != 1.0) {
                    return Err(unsupported(
                        "full-text search cursor pagination requires exact scoring (wand_factor == 1.0)",
                    ));
                }
                if !self.prefilter && !self.filter.is_none() {
                    return Err(unsupported(
                        "full-text search cursor pagination with a filter requires prefilter(true)",
                    ));
                }
                if let Some(expr) = &expr_filter
                    && expr
                        .column_refs()
                        .iter()
                        .any(|column| matches!(column.name.as_str(), SCORE_COL | DOC_INDEX_COL))
                {
                    return Err(unsupported(
                        "full-text search cursor pagination cannot filter on _score or _doc_index",
                    ));
                }
                let resolved = self.resolve_full_text_search_query(fts).await?;
                validate_fts_query_contract(&resolved.query)?;
                let granularity = self.fts_document_granularity(&resolved.query)?;
                if granularity.is_list_element() {
                    return Err(unsupported(
                        "ListElement full-text search cursor pagination is not supported in v1",
                    ));
                }
                let mut fts_fp = Vec::new();
                // The cursor stores the last score. Even a rounding change can move
                // a hit across that boundary, so bind the scoring rule to the query.
                encode_len_bytes(&mut fts_fp, b"bm25_v2");
                encode_fts_query_canonical(&resolved.query, &mut fts_fp);
                (Some(resolved), Some(fts_fp))
            }
            None => (None, None),
        };

        let order_cols: Option<Vec<ResolvedOrderColumn>> = match self.ordering.as_deref() {
            Some(ordering) if !ordering.is_empty() => {
                let (ordering_projection, content_projection) =
                    self.ordering_projections(ordering)?;
                let descriptor_schema = self.ordering_descriptor_schema();
                let ordering_schema = ordering_projection.to_schema();
                let content_schema = content_projection.to_schema();
                let bare_content_schema = content_projection.to_bare_schema();
                let mut resolved = Vec::with_capacity(ordering.len());
                for col in ordering {
                    let is_descriptor_key =
                        Self::sort_key_blob_id(&descriptor_schema, &col.column_name).is_some();
                    let target_schema = if is_descriptor_key {
                        &ordering_schema
                    } else {
                        &content_schema
                    };
                    let fields = target_schema
                        .resolve_case_insensitive(&col.column_name)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "order_by column '{}' not found in dataset schema",
                                col.column_name
                            ))
                        })?;
                    if fields
                        .iter()
                        .take(fields.len().saturating_sub(1))
                        .any(|ancestor| !ancestor.logical_type.is_struct())
                    {
                        return Err(unsupported(format!(
                            "order_by column '{}' traverses a non-struct ancestor which is not supported for cursor pagination",
                            col.column_name
                        )));
                    }
                    let leaf = fields[fields.len() - 1];
                    let dt = leaf.data_type();
                    if !is_supported_sort_key_type(&dt) {
                        return Err(unsupported(format!(
                            "order_by column '{}' has unsupported type {dt:?} for cursor pagination",
                            col.column_name
                        )));
                    }
                    let is_blob_leaf = is_descriptor_key
                        || bare_content_schema
                            .resolve_case_insensitive(&col.column_name)
                            .is_some_and(|bare| bare.last().is_some_and(|f| f.is_blob()));
                    let pushdown_field_name = if fields.len() == 1 && !is_blob_leaf {
                        Some(fields[0].name.clone())
                    } else {
                        None
                    };
                    resolved.push(ResolvedOrderColumn {
                        ordering: col.clone(),
                        data_type: dt,
                        pushdown_field_name,
                    });
                }
                Some(resolved)
            }
            _ => None,
        };
        let cursor_kind = if resolved_vector.is_some() {
            "vector_frontier"
        } else if resolved_fts.is_some() {
            "fts_search_after"
        } else if order_cols.is_some() {
            "order_keyset"
        } else {
            "scan_keyset"
        };
        let query_fp = self.pagination_query_fingerprint(
            cursor_kind,
            page_req,
            expr_filter.as_ref(),
            order_cols.as_deref(),
            fts_query_fp.as_deref(),
            vector_query_fp.as_deref(),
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
        // Clear `pagination` on `base_scanner` so internal sub-plans and counts may call
        // `create_plan()` / `scalar_hit_counter()` cleanly.
        let mut base_scanner = self.clone();
        base_scanner.pagination = None;
        if let Some(expr) = expr_filter.clone() {
            base_scanner.filter_expr(expr);
        }
        let options = base_scanner.execution_options();
        let context = get_task_context(&get_session_context(&options), &options)?;
        let counter = if meta_req.total_hits != TrackTotalHits::Off {
            let mut count_scanner = base_scanner.clone();
            count_scanner.pagination = None;
            if resolved_fts.is_some() {
                Some(CountSource::Deferred(
                    count_scanner
                        .fts_hit_counter(meta_req.total_hits, context.clone())
                        .await?,
                ))
            } else {
                Some(CountSource::Deferred(
                    count_scanner.scalar_hit_counter(meta_req.total_hits, context.clone())?,
                ))
            }
        } else {
            None
        };

        // Handle `max_results(0)`, already-exhausted `max_results`, or a query that
        // matches no row cleanly.
        if page_limit == 0
            || resolved_vector
                .as_ref()
                .is_some_and(|resolved| resolved.is_cosine_zero_query())
        {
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

        if let Some(resolved_vector) = resolved_vector {
            let resume = match incoming_token.as_ref().map(|t| &t.cursor) {
                None => None,
                Some(CursorState::VectorFrontier(vf)) => Some((**vf).clone()),
                Some(_) => {
                    return Err(pagination_err(PaginationError::QueryMismatch {
                        message: "page_token cursor kind does not match vector search query"
                            .to_owned(),
                    }));
                }
            };
            return self
                .execute_vector_frontier_page(
                    &base_scanner,
                    resolved_vector,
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
                .boxed()
                .await;
        }

        if let Some(resolved_fts) = resolved_fts {
            let after = match incoming_token.as_ref().map(|t| &t.cursor) {
                None => None,
                Some(CursorState::FtsSearchAfter {
                    score_bits,
                    row_addr,
                }) => Some(FtsSearchAfter::from_raw(*score_bits, *row_addr)),
                Some(_) => {
                    return Err(pagination_err(PaginationError::QueryMismatch {
                        message: "page_token cursor kind does not match full-text search query"
                            .to_owned(),
                    }));
                }
            };
            return self
                .execute_fts_search_after_page(
                    &base_scanner,
                    &resolved_fts,
                    page_req,
                    page_limit,
                    emitted_before,
                    after,
                    snapshot_version,
                    &snapshot_id,
                    query_fp,
                    counter,
                    options,
                    context,
                )
                .boxed()
                .await;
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

    pub(super) async fn paginated_output_schema(&self, base_scanner: &Self) -> Result<SchemaRef> {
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
        let manifest_frags = self.dataset.load_all_fragments().await?;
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
                    if let Some(phys_rows) = frag.physical_rows {
                        if (pt.row_off as usize) >= phys_rows {
                            return Err(pagination_err(PaginationError::InvalidPageToken {
                                message: format!(
                                    "scan_keyset row_off {} out of bounds for fragment {} (physical_rows={phys_rows})",
                                    pt.row_off, pt.frag_id
                                ),
                            }));
                        }
                        let next_off = (pt.row_off as usize) + 1;
                        if next_off >= phys_rows {
                            (tail_after_boundary.to_vec(), None)
                        } else {
                            let min_off = next_off as u32;
                            let mut map = RowAddrTreeMap::new();
                            let mut bm = RoaringBitmap::new();
                            bm.insert_range(min_off..(phys_rows as u32));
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
                        match pt.row_off.checked_add(1) {
                            None => (tail_after_boundary.to_vec(), None),
                            Some(_) => (manifest_frags[pt.frag_ord as usize..].to_vec(), None),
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
        addr_scanner.fragments = Some(Arc::new(selected_frags.clone()));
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
        let (deliverable_addrs, row_known_bytes, truncated_by_bytes, incremental_hydration) = self
            .inspect_blob_page_plan(
                &matched_addrs,
                None,
                page_req.max_page_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;

        let (batches, delivered_rows, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs(
                base_scanner,
                &deliverable_addrs,
                None,
                &row_known_bytes,
                page_req.max_page_bytes,
                incremental_hydration,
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

        Ok(self.build_paginated_query_result(batches, out_schema, counter, next_token))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_order_keyset_page(
        &self,
        base_scanner: &Self,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        order_cols: &[ResolvedOrderColumn],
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
                for (k, col) in keys.iter().zip(order_cols) {
                    arrs.push(
                        k.to_single_row_array(&col.data_type)
                            .map_err(pagination_err)?,
                    );
                }
                Some((arrs, *row_addr))
            }
            None => None,
        };

        // Sub-Path 2A: attempt B-tree ordered scan with orthogonal resume_after
        // and NO premature inner `with_fetch` before `EqualKeyTieSortExec`.
        // Note: multi-column ORDER BY still calls into `try_ordered_read_unbounded`
        // so `OrderedIndexMode::Required` surfaces `MultipleOrderKeys` instead of
        // silently falling back to full sort.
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
            // filter) -> flat key projection -> KeysetAfterExec (Arrow total_cmp) ->
            // SortExec(fetch = page_limit + 1).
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
        // Both Sub-Path 2A (`EqualKeyTieSortExec`) and Sub-Path 2B (`execute_sort_order_keyset`)
        // emit keys at positional indices `0..order_cols.len()` followed by `_rowaddr`.
        let mut winner_addrs: Vec<u64> = Vec::with_capacity(probe_limit.min(1024));
        let mut winner_keys: Vec<Vec<EncodedSortKey>> = Vec::with_capacity(probe_limit.min(1024));
        for batch in &key_batches {
            if batch.num_columns() < order_cols.len() + 1 {
                return Err(Error::internal(format!(
                    "order_keyset batch has {} columns, expected at least {}",
                    batch.num_columns(),
                    order_cols.len() + 1
                ))
                .into());
            }
            let addr_col = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("missing _rowaddr in order_keyset result"))?
                .as_primitive::<UInt64Type>();
            let key_cols: Vec<&dyn Array> = (0..order_cols.len())
                .map(|idx| batch.column(idx).as_ref())
                .collect();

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
        let (deliverable_addrs, row_known_bytes, truncated_by_bytes, incremental_hydration) = self
            .inspect_blob_page_plan(
                &winner_addrs,
                None,
                page_req.max_page_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;

        let (batches, delivered_rows, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs(
                base_scanner,
                &deliverable_addrs,
                None,
                &row_known_bytes,
                page_req.max_page_bytes,
                incremental_hydration,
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

        Ok(self.build_paginated_query_result(batches, out_schema, counter, next_token))
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_execute_btree_order_keyset(
        &self,
        base_scanner: &Self,
        order_cols: &[ResolvedOrderColumn],
        resume: Option<&(Vec<EncodedSortKey>, u64)>,
        resume_arrays: Option<&(Vec<ArrayRef>, u64)>,
        probe_limit: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<Option<Vec<RecordBatch>>, MetadataExecutionError> {
        let orderings: Vec<ColumnOrdering> =
            order_cols.iter().map(|c| c.ordering.clone()).collect();
        let mut filter_plan = base_scanner
            .create_filter_plan(base_scanner.use_scalar_index, None, None)
            .await?;
        let resume_scalar = match (order_cols, resume) {
            ([single], Some((keys, _))) => Some(
                keys[0]
                    .to_scalar_value(&single.data_type)
                    .map_err(pagination_err)?,
            ),
            _ => None,
        };
        let index_plan = match base_scanner
            .try_ordered_read_unbounded(&orderings, &mut filter_plan, resume_scalar)
            .await
        {
            Ok(plan) => plan,
            Err(decline) if base_scanner.ordered_index == OrderedIndexMode::Required => {
                return Err(Error::invalid_input_source(decline.into()).into());
            }
            Err(_) => return Ok(None),
        };
        let ordering = &order_cols[0].ordering;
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
        order_cols: &[ResolvedOrderColumn],
        resume: Option<&(Vec<EncodedSortKey>, u64)>,
        resume_arrays: Option<&(Vec<ArrayRef>, u64)>,
        probe_limit: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<Vec<RecordBatch>, MetadataExecutionError> {
        // Build a lightweight scan reading ONLY the physical columns needed for
        // `(order_cols..., _rowaddr)` (+ filter cols), supporting nested struct paths
        // and blob descriptor sort keys without hydrating blob payloads.
        let orderings: Vec<ColumnOrdering> =
            order_cols.iter().map(|c| c.ordering.clone()).collect();
        let (ordering_projection, content_projection) =
            base_scanner.ordering_projections(&orderings)?;
        let ordering_schema = ordering_projection.to_bare_schema();
        let needs_both_representations = self.dataset.schema().fields_pre_order().any(|field| {
            field.is_blob_v2()
                && content_projection.contains_field_id(field.id)
                && !content_projection.blob_handling.returns_description(field)
                && ordering_projection.blob_handling.returns_description(field)
        });

        let mut scan = base_scanner.clone();
        scan.pagination = None;
        scan.limit = None;
        scan.offset = None;
        scan.ordering = None;
        scan.ordered_index = OrderedIndexMode::Auto;

        // Add optional sound-superset filter on `k_1` for certified top-level non-float,
        // non-blob columns using the unescaped physical field name.
        if let Some(field_name) = order_cols[0].pushdown_field_name.as_deref()
            && let Some((keys, _)) = resume
            && let Some(superset) = sound_superset_first_key_filter(
                field_name,
                &order_cols[0].data_type,
                &order_cols[0].ordering,
                &keys[0],
            )
        {
            let combined = match scan.get_expr_filter()? {
                Some(existing) => existing.and(superset),
                None => superset,
            };
            scan.filter_expr(combined);
        }

        scan.blob_handling = ordering_projection.blob_handling.clone();
        scan.project_with_schema(&ordering_schema)?
            .with_row_address();

        let mut plan = scan.create_plan().await?;
        let mut metadata_aliases = vec![None; order_cols.len()];
        if needs_both_representations {
            // Preserve descriptor sort keys as separate columns before fetching the same
            // Blob column as binary content (mirrors `Scanner::sort_plan`).
            let input_schema = plan.schema();
            let mut projection_exprs = input_schema
                .fields()
                .iter()
                .map(|field| {
                    Ok((
                        expressions::col(field.name(), input_schema.as_ref())?,
                        field.name().clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            for (index, (col, metadata_alias)) in
                order_cols.iter().zip(&mut metadata_aliases).enumerate()
            {
                if Self::sort_key_blob_id(&ordering_schema, &col.ordering.column_name).is_none() {
                    continue;
                }
                let mut alias = format!("__lance_blob_sort_{index}");
                while projection_exprs.iter().any(|(_, name)| name == &alias) {
                    alias.push('_');
                }
                projection_exprs.push((
                    Self::create_column_expr(
                        &col.ordering.column_name,
                        &ordering_schema,
                        input_schema.as_ref(),
                    )?,
                    alias.clone(),
                ));
                *metadata_alias = Some(alias);
            }
            plan =
                Arc::new(DFProjectionExec::try_new(projection_exprs, plan).map_err(Error::from)?);
            plan = base_scanner.take(plan, content_projection)?;
        }
        let input_schema = plan.schema();

        // Project each (possibly nested) sort key into flat positional columns
        // `(__lance_order_key_0, ..., _rowaddr)` for `KeysetAfterExec` and `SortExec`.
        let mut key_proj_exprs = Vec::with_capacity(order_cols.len() + 1);
        for (idx, (col, metadata_alias)) in order_cols.iter().zip(metadata_aliases).enumerate() {
            let expr = match metadata_alias {
                Some(alias) => {
                    expressions::col(&alias, input_schema.as_ref()).map_err(Error::from)?
                }
                None => Self::create_column_expr(
                    &col.ordering.column_name,
                    &ordering_schema,
                    input_schema.as_ref(),
                )?,
            };
            key_proj_exprs.push((expr, format!("__lance_order_key_{idx}")));
        }
        key_proj_exprs.push((
            expressions::col(ROW_ADDR, input_schema.as_ref()).map_err(Error::from)?,
            ROW_ADDR.to_owned(),
        ));
        plan = Arc::new(DFProjectionExec::try_new(key_proj_exprs, plan).map_err(Error::from)?);
        let schema = plan.schema();

        if let Some((arrs, row_addr)) = resume_arrays {
            plan = Arc::new(KeysetAfterExec::try_new(
                plan,
                orderings.clone(),
                arrs.clone(),
                *row_addr,
            )?);
        }

        let mut sort_exprs = Vec::with_capacity(order_cols.len() + 1);
        for (idx, col) in order_cols.iter().enumerate() {
            let field = schema.field(idx);
            let expr = expressions::col(field.name(), schema.as_ref()).map_err(Error::from)?;
            let expr = total_order_key(expr, field.data_type());
            sort_exprs.push(PhysicalSortExpr {
                expr,
                options: SortOptions {
                    descending: !col.ordering.ascending,
                    nulls_first: col.ordering.nulls_first,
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
        let cfg = optimizer_config(self.target_parallelism, true, false);
        for rule in &physical_optimizer().rules {
            plan = rule.optimize(plan, cfg.as_ref()).map_err(Error::from)?;
        }

        let stream = execute_plan_with_context(plan, options, context)?;
        let batches: Vec<RecordBatch> = stream.try_collect().await.map_err(Error::from)?;
        Ok(batches)
    }

    /// When `max_page_bytes` is set AND the query materializes any Blob columns
    /// (top-level or nested, Blob v1 or v2), inspect all projected non-blob columns
    /// alongside lightweight Blob descriptions (`BlobHandling::AllDescriptions`)
    /// BEFORE hydrating any Blob payload bytes.
    ///
    /// Returns `(deliverable_addrs, row_known_bytes, truncated_early, requires_incremental_hydration)`.
    /// When `requires_incremental_hydration` is true (at least one surviving candidate
    /// row contains an External Blob whose descriptor recorded `size == 0`, or the final
    /// projection duplicates/transforms columns), the caller hydrates row-by-row and checks
    /// `cumulative_bytes + row_known_bytes[idx] > budget` BEFORE touching row `idx`.
    pub(super) async fn inspect_blob_page_plan(
        &self,
        addrs: &[u64],
        scores: Option<&[f32]>,
        max_page_bytes: Option<usize>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<u64>, Vec<usize>, bool, bool)> {
        self.inspect_blob_page_plan_with_budget(
            addrs,
            scores.map(|s| (SCORE_COL, s)),
            max_page_bytes,
            false,
            0,
            options,
            context,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn inspect_blob_page_plan_with_budget(
        &self,
        addrs: &[u64],
        metric_col: Option<(&str, &[f32])>,
        max_page_bytes: Option<usize>,
        page_already_has_rows: bool,
        initial_used_bytes: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<u64>, Vec<usize>, bool, bool)> {
        let Some(budget) = max_page_bytes else {
            return Ok((addrs.to_vec(), Vec::new(), false, false));
        };
        if addrs.is_empty()
            || (!page_already_has_rows && addrs.len() <= 1)
            || !self.has_materialized_blob_projection()
        {
            return Ok((addrs.to_vec(), Vec::new(), false, false));
        }
        if page_already_has_rows && initial_used_bytes >= budget {
            return Ok((Vec::new(), Vec::new(), true, false));
        }

        let orig_proj = &self.projection_plan.physical_projection;
        let bare_schema = orig_proj.to_bare_schema();
        let desc_proj = orig_proj
            .clone()
            .with_blob_handling(BlobHandling::AllDescriptions);

        let addr_batch = build_addr_source_batch_with_column(addrs, metric_col)?;
        let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;
        let mut desc_plan = self.take(source.clone(), desc_proj)?;
        if self.projection_plan.must_add_row_offset {
            desc_plan = Arc::new(AddRowOffsetExec::try_new(desc_plan, self.dataset.clone()).await?);
        }
        let desc_schema = desc_plan.schema();

        // Build the exact post-take hydrated schema (without running I/O) in
        // `desc_schema`'s column order so `calculate_final_projection` compiles
        // every output expression (including `scoring_exprs`, casts, auto-projected
        // `_score`, `fragment_id_column`, and `_rowoffset`) against the real
        // hydrated types while keeping column indices aligned with `desc_batches`.
        let mut hydrated_plan = self.take(source, orig_proj.clone())?;
        if self.projection_plan.must_add_row_offset {
            hydrated_plan =
                Arc::new(AddRowOffsetExec::try_new(hydrated_plan, self.dataset.clone()).await?);
        }
        let hydrated_plan_schema = hydrated_plan.schema();
        let hydrated_fields: Vec<Arc<arrow_schema::Field>> = desc_schema
            .fields()
            .iter()
            .map(|f| {
                hydrated_plan_schema
                    .field_with_name(f.name())
                    .map(|hf| Arc::new(hf.clone()))
                    .unwrap_or_else(|_| Arc::clone(f))
            })
            .collect();
        let hydrated_schema = Arc::new(ArrowSchema::new_with_metadata(
            hydrated_fields,
            desc_schema.metadata().clone(),
        ));
        let final_projection = self.calculate_final_projection(hydrated_schema.as_ref())?;

        enum OutExprPlan<'a> {
            DescribedField {
                col_idx: usize,
                field: &'a LanceField,
            },
            DirectCol {
                col_idx: usize,
            },
            EvalNonBlob {
                expr: Arc<dyn PhysicalExpr>,
                min_bytes: usize,
            },
            OpaqueBlobExpr {
                min_bytes: usize,
                is_fixed_width: bool,
            },
        }

        let mut col_counts: HashMap<usize, usize> = HashMap::new();
        let mut has_custom_output_exprs = false;
        let mut out_plans: Vec<OutExprPlan<'_>> = Vec::with_capacity(final_projection.len());
        for (phys_expr, _) in &final_projection {
            let direct_col = phys_expr.downcast_ref::<expressions::Column>().or_else(|| {
                phys_expr
                    .downcast_ref::<expressions::CastExpr>()
                    .and_then(|cast| cast.expr().downcast_ref::<expressions::Column>())
                    .filter(|col| {
                        bare_schema
                            .field(col.name())
                            .is_some_and(field_contains_blob)
                    })
            });
            if let Some(col) = direct_col {
                let count = col_counts.entry(col.index()).or_insert(0);
                *count += 1;
                if *count > 1 {
                    has_custom_output_exprs = true;
                }
                if let Some(lance_field) = bare_schema.field(col.name()) {
                    out_plans.push(OutExprPlan::DescribedField {
                        col_idx: col.index(),
                        field: lance_field,
                    });
                } else {
                    out_plans.push(OutExprPlan::DirectCol {
                        col_idx: col.index(),
                    });
                }
            } else {
                has_custom_output_exprs = true;
                let (min_bytes, is_fixed_width) = phys_expr
                    .data_type(hydrated_schema.as_ref())
                    .map(|dt| (fixed_type_min_bytes(&dt), is_fixed_width_type(&dt)))
                    .unwrap_or((0, false));
                let refs_blob = collect_columns(phys_expr)
                    .iter()
                    .any(|c| bare_schema.field(c.name()).is_some_and(field_contains_blob));
                if refs_blob {
                    out_plans.push(OutExprPlan::OpaqueBlobExpr {
                        min_bytes,
                        is_fixed_width,
                    });
                } else {
                    out_plans.push(OutExprPlan::EvalNonBlob {
                        expr: Arc::clone(phys_expr),
                        min_bytes,
                    });
                }
            }
        }

        let desc_stream = execute_plan_with_context(desc_plan, options, context)?;
        let desc_batches: Vec<RecordBatch> = desc_stream.try_collect().await?;

        let mut cumulative: usize = initial_used_bytes;
        let mut keep_count: usize = 0;
        let mut row_known_bytes: Vec<usize> = Vec::with_capacity(addrs.len());
        let mut incremental_hydration = has_custom_output_exprs;
        for batch in &desc_batches {
            for row in 0..batch.num_rows() {
                let mut row_bytes: usize = 0;
                let mut row_has_unknown_ext = false;
                let mut row_cannot_establish_fit = false;
                let mut single_row_batch: Option<RecordBatch> = None;
                for plan in &out_plans {
                    match plan {
                        OutExprPlan::DescribedField { col_idx, field } => {
                            let (b, u) = estimate_described_value_bytes(
                                batch.column(*col_idx).as_ref(),
                                row,
                                field,
                                &orig_proj.blob_handling,
                            );
                            row_bytes = row_bytes.saturating_add(b);
                            row_has_unknown_ext |= u;
                        }
                        OutExprPlan::DirectCol { col_idx } => {
                            row_bytes = row_bytes.saturating_add(approx_array_value_bytes(
                                batch.column(*col_idx).as_ref(),
                                row,
                            ));
                        }
                        OutExprPlan::EvalNonBlob { expr, min_bytes } => {
                            let single =
                                single_row_batch.get_or_insert_with(|| batch.slice(row, 1));
                            let b = match expr.evaluate(single).and_then(|v| v.into_array(1)) {
                                Ok(arr) => approx_array_value_bytes(arr.as_ref(), 0),
                                // Never let a Page 2 runtime evaluation error (e.g. CAST)
                                // abort Page 1 lookahead; fall back to fixed output width.
                                Err(_) => *min_bytes,
                            };
                            row_bytes = row_bytes.saturating_add(b);
                        }
                        OutExprPlan::OpaqueBlobExpr {
                            min_bytes,
                            is_fixed_width,
                        } => {
                            row_bytes = row_bytes.saturating_add(*min_bytes);
                            if !*is_fixed_width {
                                // Variable-width expression over a Blob (e.g. `encode(payload, 'hex')`):
                                // output size cannot be established without opening the Blob.
                                row_cannot_establish_fit = true;
                            }
                        }
                    }
                }
                if (page_already_has_rows || keep_count > 0)
                    && (row_cannot_establish_fit || cumulative.saturating_add(row_bytes) > budget)
                {
                    return Ok((
                        addrs[..keep_count].to_vec(),
                        row_known_bytes,
                        true,
                        incremental_hydration,
                    ));
                }
                cumulative = cumulative.saturating_add(row_bytes);
                row_known_bytes.push(row_bytes);
                keep_count += 1;
                incremental_hydration |= row_has_unknown_ext;
                if cumulative >= budget && keep_count < addrs.len() {
                    return Ok((
                        addrs[..keep_count].to_vec(),
                        row_known_bytes,
                        true,
                        incremental_hydration,
                    ));
                }
            }
        }
        Ok((
            addrs.to_vec(),
            row_known_bytes,
            false,
            incremental_hydration,
        ))
    }

    async fn hydrate_addr_slice(
        &self,
        addrs: &[u64],
        metric_col: Option<(&str, &[f32])>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<RecordBatch>, SchemaRef)> {
        let addr_batch = build_addr_source_batch_with_column(addrs, metric_col)?;
        let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;

        let mut plan = self.take(source, self.projection_plan.physical_projection.clone())?;
        if self.projection_plan.must_add_row_offset {
            plan = Arc::new(AddRowOffsetExec::try_new(plan, self.dataset.clone()).await?);
        }
        let final_projection = self.calculate_final_projection(plan.schema().as_ref())?;
        plan = Arc::new(DFProjectionExec::try_new(final_projection, plan)?);
        let out_schema = plan.schema();
        let stream = execute_plan_with_context(plan, options, context)?;
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        Ok((batches, out_schema))
    }

    /// Hydrate projected user columns (including dynamic expressions and Blobs)
    /// for an exact ordered slice of physical `_rowaddr`s, honoring optional soft
    /// `max_page_bytes` truncation without dropping forward progress on row 0.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn hydrate_ordered_addrs(
        &self,
        base_scanner: &Self,
        addrs: &[u64],
        scores: Option<&[f32]>,
        row_known_bytes: &[usize],
        max_page_bytes: Option<usize>,
        incremental_hydration: bool,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<RecordBatch>, usize, bool, SchemaRef)> {
        let (batches, delivered_rows, _bytes, truncated, schema) = self
            .hydrate_ordered_addrs_with_budget(
                base_scanner,
                addrs,
                scores.map(|s| (SCORE_COL, s)),
                row_known_bytes,
                max_page_bytes,
                false,
                0,
                incremental_hydration,
                options,
                context,
            )
            .await?;
        Ok((batches, delivered_rows, truncated, schema))
    }

    /// Hydrate projected user columns for an exact ordered slice of physical
    /// `_rowaddr`s carrying an optional metric column (`_score` or `_distance`),
    /// propagating outer page progress (`page_already_has_rows`, `initial_used_bytes`)
    /// so cross-band hydration never breaches `max_page_bytes` once row 0 of the
    /// overall page has been admitted.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn hydrate_ordered_addrs_with_budget(
        &self,
        base_scanner: &Self,
        addrs: &[u64],
        metric_col: Option<(&str, &[f32])>,
        row_known_bytes: &[usize],
        max_page_bytes: Option<usize>,
        page_already_has_rows: bool,
        initial_used_bytes: usize,
        incremental_hydration: bool,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<RecordBatch>, usize, usize, bool, SchemaRef)> {
        if addrs.is_empty() {
            let schema = self.paginated_output_schema(base_scanner).await?;
            return Ok((Vec::new(), 0, initial_used_bytes, false, schema));
        }

        let mut batches = Vec::new();
        let mut delivered_rows: usize = 0;
        let mut cumulative_bytes: usize = initial_used_bytes;
        let mut truncated_by_bytes = false;
        let out_schema: SchemaRef;

        if incremental_hydration
            && let Some(budget) = max_page_bytes
            && (page_already_has_rows || addrs.len() > 1)
        {
            let mut resolved_schema: Option<SchemaRef> = None;
            for (idx, &addr) in addrs.iter().enumerate() {
                let next_min_bytes = row_known_bytes.get(idx).copied().unwrap_or(0);
                if (page_already_has_rows || idx > 0)
                    && (cumulative_bytes >= budget
                        || cumulative_bytes.saturating_add(next_min_bytes) > budget)
                {
                    truncated_by_bytes = true;
                    break;
                }
                let addr_batch = build_addr_source_batch_with_column(
                    &[addr],
                    metric_col.map(|(n, s)| (n, &s[idx..idx + 1])),
                )?;
                let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;
                let mut take_plan =
                    self.take(source, self.projection_plan.physical_projection.clone())?;
                if self.projection_plan.must_add_row_offset {
                    take_plan =
                        Arc::new(AddRowOffsetExec::try_new(take_plan, self.dataset.clone()).await?);
                }
                let final_projection =
                    self.calculate_final_projection(take_plan.schema().as_ref())?;
                let row_schema =
                    DFProjectionExec::try_new(final_projection.clone(), take_plan.clone())?
                        .schema();
                if resolved_schema.is_none() {
                    resolved_schema = Some(row_schema.clone());
                }
                let mut take_stream =
                    execute_plan_with_context(take_plan, options.clone(), context.clone())?;
                let mut row_truncated = false;
                while let Some(phys_batch) = take_stream.try_next().await? {
                    for r in 0..phys_batch.num_rows() {
                        let single_phys = phys_batch.slice(r, 1);
                        let allow_truncate = page_already_has_rows || delivered_rows > 0;
                        let remaining_budget = budget.saturating_sub(cumulative_bytes);
                        match eval_single_row_with_budget(
                            &single_phys,
                            &final_projection,
                            &row_schema,
                            allow_truncate,
                            remaining_budget,
                        )? {
                            SingleRowEval::ExceedsBudget => {
                                truncated_by_bytes = true;
                                row_truncated = true;
                                break;
                            }
                            SingleRowEval::Batch {
                                batch: row_batch,
                                bytes: row_bytes,
                            } => {
                                cumulative_bytes = cumulative_bytes.saturating_add(row_bytes);
                                delivered_rows += row_batch.num_rows();
                                batches.push(row_batch);
                            }
                        }
                    }
                    if row_truncated {
                        break;
                    }
                }
                if row_truncated {
                    break;
                }
            }
            out_schema = match resolved_schema {
                Some(s) => s,
                None => self.paginated_output_schema(base_scanner).await?,
            };
        } else if let Some(budget) = max_page_bytes {
            // Stream physical `Take` in adaptive bounded chunks and evaluate final projection
            // batch-by-batch, falling back to budget-aware per-row evaluation on error so an
            // excluded row whose non-failing output columns already exceed the remaining budget
            // cleanly truncates the current page instead of failing it.
            let max_batch = self.get_batch_size().max(1);
            let fixed_full_page_fits = self
                .fixed_width_single_wave_row_bytes(metric_col.map(|(name, _)| name))?
                .is_some_and(|row_bytes| {
                    addrs
                        .len()
                        .checked_mul(row_bytes)
                        .is_some_and(|total| total <= budget.saturating_sub(initial_used_bytes))
                });
            let mut offset = 0usize;
            let mut chunk_cap = if self.has_materialized_blob_projection() {
                // Known-size direct-column Blob projections were already bounded by
                // `inspect_blob_page_plan`; still stream batch-by-batch without `try_collect`.
                max_batch
            } else {
                1
            };
            let mut resolved_schema: Option<SchemaRef> = None;

            while offset < addrs.len() {
                if (page_already_has_rows || delivered_rows > 0) && cumulative_bytes >= budget {
                    truncated_by_bytes = true;
                    break;
                }
                let remaining = addrs.len() - offset;
                // Only bypass adaptive probing when the entire page is proven to fit
                // within `max_page_bytes` at worst-case non-null fixed-width schema size.
                // Otherwise retain the baseline adaptive ramp (`1, 4, 16, 64, ...`) so
                // tight budgets and sparse nullable `FixedSizeList` columns never regress
                // in wave count or retained buffer memory.
                let chunk_len = if fixed_full_page_fits {
                    remaining.min(max_batch).max(1)
                } else {
                    let local_bytes = cumulative_bytes.saturating_sub(initial_used_bytes);
                    let est_remaining_rows = local_bytes
                        .checked_div(delivered_rows)
                        .map(|avg| (budget.saturating_sub(cumulative_bytes) / avg.max(1)).max(1))
                        .unwrap_or(chunk_cap);
                    remaining
                        .min(chunk_cap)
                        .min(est_remaining_rows)
                        .min(max_batch)
                        .max(1)
                };
                let chunk = &addrs[offset..offset + chunk_len];
                let metric_chunk = metric_col.map(|(n, s)| (n, &s[offset..offset + chunk_len]));

                let addr_batch = build_addr_source_batch_with_column(chunk, metric_chunk)?;
                let source = Arc::new(RecordBatchExec::new(addr_batch)) as Arc<dyn ExecutionPlan>;
                let mut take_plan =
                    self.take(source, self.projection_plan.physical_projection.clone())?;
                if self.projection_plan.must_add_row_offset {
                    take_plan =
                        Arc::new(AddRowOffsetExec::try_new(take_plan, self.dataset.clone()).await?);
                }
                #[cfg(test)]
                record_test_hydration_plan(&take_plan);
                let final_projection =
                    self.calculate_final_projection(take_plan.schema().as_ref())?;
                let chunk_schema =
                    DFProjectionExec::try_new(final_projection.clone(), take_plan.clone())?
                        .schema();
                if resolved_schema.is_none() {
                    resolved_schema = Some(chunk_schema.clone());
                }

                let mut take_stream =
                    execute_plan_with_context(take_plan, options.clone(), context.clone())?;
                let mut chunk_truncated = false;
                while let Some(phys_batch) = take_stream.try_next().await? {
                    if phys_batch.num_rows() == 0 {
                        continue;
                    }
                    if (page_already_has_rows || delivered_rows > 0) && cumulative_bytes >= budget {
                        truncated_by_bytes = true;
                        chunk_truncated = true;
                        break;
                    }
                    match eval_projection_batch(&phys_batch, &final_projection, &chunk_schema) {
                        Ok(proj_batch) => {
                            let mut fit_rows = 0usize;
                            let mut partial_bytes = 0usize;
                            for r in 0..proj_batch.num_rows() {
                                let rb = approx_row_bytes(&proj_batch, r);
                                if (page_already_has_rows || delivered_rows > 0 || fit_rows > 0)
                                    && cumulative_bytes
                                        .saturating_add(partial_bytes)
                                        .saturating_add(rb)
                                        > budget
                                {
                                    chunk_truncated = true;
                                    break;
                                }
                                partial_bytes = partial_bytes.saturating_add(rb);
                                fit_rows += 1;
                                if cumulative_bytes.saturating_add(partial_bytes) >= budget
                                    && delivered_rows + fit_rows < addrs.len()
                                {
                                    chunk_truncated = true;
                                    break;
                                }
                            }
                            if fit_rows > 0 {
                                let kept = if fit_rows == proj_batch.num_rows() {
                                    proj_batch
                                } else {
                                    proj_batch.slice(0, fit_rows)
                                };
                                batches.push(kept);
                                delivered_rows += fit_rows;
                                cumulative_bytes = cumulative_bytes.saturating_add(partial_bytes);
                            }
                            if chunk_truncated {
                                truncated_by_bytes = true;
                                break;
                            }
                        }
                        Err(_) => {
                            for r in 0..phys_batch.num_rows() {
                                if (page_already_has_rows || delivered_rows > 0)
                                    && cumulative_bytes >= budget
                                {
                                    truncated_by_bytes = true;
                                    chunk_truncated = true;
                                    break;
                                }
                                let single_phys = phys_batch.slice(r, 1);
                                let allow_truncate = page_already_has_rows || delivered_rows > 0;
                                let remaining_budget = budget.saturating_sub(cumulative_bytes);
                                match eval_single_row_with_budget(
                                    &single_phys,
                                    &final_projection,
                                    &chunk_schema,
                                    allow_truncate,
                                    remaining_budget,
                                )? {
                                    SingleRowEval::ExceedsBudget => {
                                        truncated_by_bytes = true;
                                        chunk_truncated = true;
                                        break;
                                    }
                                    SingleRowEval::Batch {
                                        batch: row_batch,
                                        bytes: rb,
                                    } => {
                                        batches.push(row_batch);
                                        delivered_rows += 1;
                                        cumulative_bytes = cumulative_bytes.saturating_add(rb);
                                        if cumulative_bytes >= budget
                                            && delivered_rows < addrs.len()
                                        {
                                            truncated_by_bytes = true;
                                            chunk_truncated = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if chunk_truncated {
                                break;
                            }
                        }
                    }
                }
                if chunk_truncated {
                    break;
                }
                offset += chunk_len;
                chunk_cap = chunk_cap.saturating_mul(4).min(max_batch);
            }
            out_schema = match resolved_schema {
                Some(s) => s,
                None => self.paginated_output_schema(base_scanner).await?,
            };
        } else {
            let (raw_batches, schema) = self
                .hydrate_addr_slice(addrs, metric_col, options, context)
                .await?;
            out_schema = schema;
            for batch in raw_batches {
                if batch.num_rows() > 0 {
                    delivered_rows += batch.num_rows();
                    batches.push(batch);
                }
            }
        }

        Ok((
            batches,
            delivered_rows,
            cumulative_bytes,
            truncated_by_bytes,
            out_schema,
        ))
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
    use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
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
    async fn fts_page_boundary_depends_on_scoring() {
        let ds = write_multi_fragment_dataset("memory://", false).await;
        let mut scan = ds.scan();
        let query = FullTextSearchQuery::new("payload".to_owned())
            .with_column("payload".to_owned())
            .unwrap();
        let page = PageRequest::new(NonZeroUsize::new(1).unwrap());
        scan.full_text_search(query.clone())
            .unwrap()
            .paginate(page.clone());

        // The old FTS component encoded only the resolved query.
        let resolved = scan.resolve_full_text_search_query(&query).await.unwrap();
        let mut unversioned = Vec::new();
        encode_fts_query_canonical(&resolved.query, &mut unversioned);
        let previous = scan.pagination_query_fingerprint(
            "fts_search_after",
            &page,
            None,
            None,
            Some(&unversioned),
            None,
        );
        let token = scan
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap()
            .finish()
            .await
            .unwrap()
            .next_page_token
            .unwrap();
        assert_ne!(
            decode_page_token(&token).unwrap().unwrap().query_fp,
            previous
        );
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

    /// The top-k sort drops rows early only from its second input batch on, so
    /// this reads small batches that each hold zeros of both signs.
    #[rstest]
    #[tokio::test]
    async fn order_keyset_returns_signed_zeros_from_every_batch(
        #[values(DataType::Float32, DataType::Float64)] key_type: DataType,
        #[values(true, false)] ascending: bool,
    ) {
        init_test_clock();
        let num_rows = 64;
        let keys = Float64Array::from_iter((0..num_rows).map(|i| match i % 8 {
            0 | 3 | 5 => Some(0.0),
            1 | 4 | 6 => Some(-0.0),
            2 => Some(-1.0),
            _ => None,
        }));
        let keys = arrow_cast::cast(&keys, &key_type).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("f", key_type, true),
            Field::new("tie", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows)),
                keys,
                Arc::new(Int32Array::from_iter_values((0..num_rows).rev())),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let dataset = Arc::new(dataset);

        let by_key = ColumnOrdering {
            column_name: "f".to_owned(),
            ascending,
            nulls_first: false,
        };
        let by_tie = ColumnOrdering::asc_nulls_first("tie".to_owned());
        for orderings in [vec![by_key.clone()], vec![by_key, by_tie]] {
            let expected_ids = oracle_order_keyset_ids(&dataset, None, &orderings).await;
            let (paged, _) = collect_all_pages(
                &dataset,
                5,
                |scan| {
                    scan.project(&["id"])
                        .unwrap()
                        .batch_size(8)
                        .order_by(Some(orderings.clone()))
                        .unwrap();
                },
                None,
                None,
            )
            .await;
            assert_eq!(
                extract_i32_col(&paged, "id"),
                expected_ids,
                "mismatch for {orderings:?}"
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

    #[tokio::test]
    async fn gate2_structural_filter_fingerprint_and_pre_folding_now_rejection() {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("expr_fp_ds").to_string_lossy().to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Int64, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                false,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![5, 10, 20])),
                Arc::new(Int64Array::from(vec![4, 1, 1])),
                Arc::new(Int64Array::from(vec![2, 1, 1])),
                Arc::new(
                    TimestampNanosecondArray::from(vec![
                        1_700_000_000_000_000_000_i64,
                        1_700_000_001_000_000_000_i64,
                        1_700_000_002_000_000_000_i64,
                    ])
                    .with_timezone("UTC"),
                ),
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

        // Blocking #1: `(a - b) - c > 0` vs `a - (b - c) > 0` format identically under
        // DataFusion `Display`, yet evaluate differently on `(5, 4, 2)` (false vs true).
        let a = datafusion::logical_expr::col("a");
        let b = datafusion::logical_expr::col("b");
        let c = datafusion::logical_expr::col("c");
        let zero = datafusion::logical_expr::lit(0_i64);
        let expr_left_assoc = ((a.clone() - b.clone()) - c.clone()).gt(zero.clone());
        let expr_right_assoc = (a - (b - c)).gt(zero);
        assert_eq!(expr_left_assoc.to_string(), expr_right_assoc.to_string());

        let mut s1 = ds.scan();
        s1.filter_expr(expr_left_assoc)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let mut r1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b1: Vec<RecordBatch> = (&mut r1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b1, "id"), vec![Some(2)]);
        let tok1 = r1
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("page 1 token");

        let mut s2 = ds.scan();
        s2.filter_expr(expr_right_assoc)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok1));
        let err = s2
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .err()
            .expect("different AST must be rejected as QueryMismatch");
        assert!(matches!(
            err,
            MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
        ));

        // Blocking #2: SQL `ts < now()` must be rejected BEFORE constant folding turns `now()`
        // into a timestamp literal.
        let mut s_now = ds.scan();
        s_now
            .filter("ts < now()")
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let err_now = s_now
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .err()
            .expect("SQL now() must be rejected");
        assert!(matches!(
            err_now,
            MetadataExecutionError::Pagination(PaginationError::Unsupported { .. })
        ));
    }

    #[tokio::test]
    async fn gate2_external_blob_unknown_size_and_nested_blob_max_page_bytes() {
        use crate::blob::{BlobArrayBuilder, blob_field};
        use crate::dataset::blob::test_util::nested_blob_v2_batch;
        use lance_file::version::LanceFileVersion;

        init_test_clock();
        let dir = tempfile::tempdir().unwrap();

        // Blocking #3 (Subcase A: Row 0 regular Utf8 > soft cap; Row 1 unknown-size External Blob
        // pointing to a deleted file must NEVER be accessed on Page 1, only on Page 2).
        let ext_dir = dir.path().join("ext_blobs");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let row0_ext_path = ext_dir.join("row0.bin");
        let row1_ext_path = ext_dir.join("row1.bin");
        std::fs::write(&row0_ext_path, [b'A'; 128]).unwrap();
        std::fs::write(&row1_ext_path, b"second-row-external-payload").unwrap();
        let row0_uri = format!("file://{}", row0_ext_path.display());
        let row1_uri = format!("file://{}", row1_ext_path.display());

        for (case_idx, row0_is_unknown_ext) in [false, true].into_iter().enumerate() {
            std::fs::write(&row1_ext_path, b"second-row-external-payload").unwrap();
            let ds_uri = dir
                .path()
                .join(format!("ext_blob_case_{case_idx}"))
                .to_string_lossy()
                .to_string();
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("payload", DataType::Utf8, false),
                blob_field("blob", true),
            ]));
            let mut blobs = BlobArrayBuilder::new(2);
            let row0_payload = if row0_is_unknown_ext {
                blobs.push_uri(&row0_uri).unwrap();
                "tiny".to_owned()
            } else {
                blobs.push_bytes(b"ok").unwrap();
                "x".repeat(120)
            };
            blobs.push_uri(&row1_uri).unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0, 1])),
                    Arc::new(StringArray::from(vec![row0_payload, "y".to_owned()])),
                    blobs.finish().unwrap(),
                ],
            )
            .unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &ds_uri,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_2),
                        allow_external_blob_outside_bases: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let ds = Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&ds).await);
            // Remove Row 1's external file BEFORE Page 1: Page 1 must NOT touch Row 1.
            std::fs::remove_file(&row1_ext_path).unwrap();

            let mut s1 = ds.scan();
            s1.blob_handling(BlobHandling::AllBinary)
                .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
            let mut r1 = s1
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .expect("page 1 must succeed without touching row 1's missing external blob");
            let b1: Vec<RecordBatch> = (&mut r1).try_collect().await.unwrap();
            assert_eq!(extract_i32_col(&b1, "id"), vec![Some(0)]);
            let tok1 = r1
                .metadata()
                .unwrap()
                .next_page_token
                .clone()
                .expect("page 1 must emit next_page_token");

            // Page 2 is the FIRST time Row 1's missing external file is accessed, so it fails now.
            let mut s2_fail = ds.scan();
            s2_fail.blob_handling(BlobHandling::AllBinary).paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_page_token(&tok1)
                    .with_max_page_bytes(64),
            );
            assert!(
                s2_fail
                    .try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .is_err(),
                "page 2 must fail when accessing missing row 1 external blob"
            );

            // Restore Row 1's external file and retry Page 2 with `tok1`: succeeds cleanly.
            std::fs::write(&row1_ext_path, b"second-row-external-payload").unwrap();
            let mut s2_ok = ds.scan();
            s2_ok.blob_handling(BlobHandling::AllBinary).paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_page_token(&tok1)
                    .with_max_page_bytes(64),
            );
            let mut r2 = s2_ok
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let b2: Vec<RecordBatch> = (&mut r2).try_collect().await.unwrap();
            assert_eq!(extract_i32_col(&b2, "id"), vec![Some(1)]);
            assert_eq!(r2.metadata().unwrap().next_page_token, None);
        }

        // Blocking #4: Nested Blob `info.blob` with binary materialization + `max_page_bytes`.
        let nested_uri = dir
            .path()
            .join("nested_blob_ds")
            .to_string_lossy()
            .to_string();
        let mut nested_blobs = BlobArrayBuilder::new(3);
        nested_blobs.push_bytes([b'a'; 100]).unwrap();
        nested_blobs.push_bytes([b'b'; 100]).unwrap();
        nested_blobs.push_bytes([b'c'; 100]).unwrap();
        let (nested_schema, nested_batch) = nested_blob_v2_batch(nested_blobs.finish().unwrap());
        let nested_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(nested_batch)], nested_schema),
                &nested_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let (paged_nested, pages) = collect_all_pages(
            &nested_ds,
            3,
            |s| {
                s.blob_handling(BlobHandling::AllBinary);
            },
            None,
            Some(80),
        )
        .await;
        assert_eq!(
            pages, 3,
            "each 100-byte nested blob should split onto its own page"
        );
        let total_rows: usize = paged_nested.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 3);
    }

    #[tokio::test]
    async fn gate2_required_index_validate_options_create_plan_count_rows_and_bounds() {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("g2_guards").to_string_lossy().to_string();
        let ds = write_multi_fragment_dataset(&uri, false).await;

        // Blocking #5a: multi-column ORDER BY with OrderedIndexMode::Required must fail (no fallback).
        let mut s_req = ds.scan();
        s_req
            .order_by(Some(vec![
                ColumnOrdering::asc_nulls_first("tenant".to_owned()),
                ColumnOrdering::asc_nulls_first("ts".to_owned()),
            ]))
            .unwrap()
            .ordered_index(OrderedIndexMode::Required)
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_req
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Execution(
                Error::InvalidInput { .. }
            ))
        ));

        // Blocking #5b: validate_options() must reject `with_index_segments` on non-vector scans.
        let mut s_seg = ds.scan();
        s_seg
            .with_index_segments(vec![uuid::Uuid::new_v4()])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_seg
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Execution(
                Error::NotSupported { .. }
            ))
        ));

        // Blocking #6: create_plan() and count_rows() must reject paginated scanners.
        let mut s_plan = ds.scan();
        s_plan.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_plan.create_plan().await,
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            s_plan.count_rows().await,
            Err(Error::InvalidInput { .. })
        ));

        // Blocking #8: ScanKeyset valid last row_off (phys_rows - 1) advances cleanly, while
        // out-of-bounds row_off == phys_rows returns InvalidPageToken.
        let mut s_seed = ds.scan();
        s_seed
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let mut r_seed = s_seed
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let _: Vec<_> = (&mut r_seed).try_collect().await.unwrap();
        let seed_tok_str = r_seed.metadata().unwrap().next_page_token.clone().unwrap();
        let seed_tok = decode_page_token(&seed_tok_str).unwrap().unwrap();
        let first_frag = &ds.manifest().fragments[0];
        let phys_rows = first_frag.physical_rows.unwrap() as u32;

        // Valid last row (`phys_rows - 1`) -> advances cleanly to fragment 1.
        let mut valid_last = seed_tok.clone();
        valid_last.cursor = CursorState::ScanKeyset(ScanResumePoint {
            frag_ord: 0,
            frag_id: first_frag.id,
            row_off: phys_rows - 1,
        });
        let valid_last_str = encode_page_token(&valid_last).unwrap();
        let mut s_last = ds.scan();
        s_last.project(&["id"]).unwrap().paginate(
            PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&valid_last_str),
        );
        let mut r_last = s_last
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b_last: Vec<RecordBatch> = (&mut r_last).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b_last, "id"), vec![Some(10)]);

        // Out-of-bounds (`phys_rows`) -> InvalidPageToken.
        let mut oob = seed_tok;
        oob.cursor = CursorState::ScanKeyset(ScanResumePoint {
            frag_ord: 0,
            frag_id: first_frag.id,
            row_off: phys_rows,
        });
        let oob_str = encode_page_token(&oob).unwrap();
        let mut s_oob = ds.scan();
        s_oob
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&oob_str));
        assert!(matches!(
            s_oob
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::InvalidPageToken { .. }
            ))
        ));

        // Blocking #9: `_rowaddr`-only projection honors `batch_size` and `strict_batch_size`.
        for strict in [false, true] {
            let mut s_bs = ds.scan();
            s_bs.empty_project()
                .unwrap()
                .with_row_address()
                .batch_size(2)
                .strict_batch_size(strict)
                .paginate(PageRequest::new(NonZeroUsize::new(8).unwrap()));
            let mut r_bs = s_bs
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let batches: Vec<RecordBatch> = (&mut r_bs).try_collect().await.unwrap();
            let lens: Vec<usize> = batches.iter().map(|b| b.num_rows()).collect();
            assert_eq!(lens, vec![2, 2, 2, 2], "strict={strict}");
        }
    }

    #[tokio::test]
    async fn gate2_nested_scalar_order_by_and_float_btree_isin_pagination() {
        init_test_clock();
        let dir = tempfile::tempdir().unwrap();

        // Blocking #7: nested struct scalar path `info.ts` in ORDER BY across pages.
        let nested_uri = dir
            .path()
            .join("nested_ord_ds")
            .to_string_lossy()
            .to_string();
        let info_fields = vec![
            Field::new("ts", DataType::Int64, true),
            Field::new("label", DataType::Utf8, false),
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("info", DataType::Struct(info_fields.clone().into()), false),
        ]));
        let ts_vals = vec![Some(30), None, Some(10), Some(30), Some(20), None, Some(10)];
        let ids: Vec<i32> = (0..ts_vals.len() as i32).collect();
        let labels: Vec<String> = ids.iter().map(|i| format!("l-{i}")).collect();
        let info_arr = Arc::new(
            StructArray::try_new(
                info_fields.into(),
                vec![
                    Arc::new(Int64Array::from(ts_vals.clone())) as ArrayRef,
                    Arc::new(StringArray::from(labels)) as ArrayRef,
                ],
                None,
            )
            .unwrap(),
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids.clone())), info_arr],
        )
        .unwrap();
        let ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &nested_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let ordering = ColumnOrdering::desc_nulls_last("info.ts".to_owned());
        let (paged, pages) = collect_all_pages(
            &ds,
            2,
            |s| {
                s.project(&["id"])
                    .unwrap()
                    .order_by(Some(vec![ordering.clone()]))
                    .unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(pages, 4);
        // Expected order for ts DESC NULLS LAST with _rowaddr ASC tie-breaker:
        // 30 -> ids [0, 3]; 20 -> [4]; 10 -> [2, 6]; NULL -> [1, 5]
        assert_eq!(
            extract_i32_col(&paged, "id"),
            vec![
                Some(0),
                Some(3),
                Some(4),
                Some(2),
                Some(6),
                Some(1),
                Some(5)
            ]
        );

        // Non-blocking bonus: Float B-tree OrderKeyset (`-0.0`, `+0.0`, `-NaN`, `+NaN`, `NULL`)
        // with `OrderedIndexMode::Required` + `IsIn` B-tree filter across pages.
        let f_uri = dir
            .path()
            .join("float_btree_ds")
            .to_string_lossy()
            .to_string();
        let f_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("f", DataType::Float64, true),
        ]));
        let floats = vec![
            Some(0.0_f64),
            Some(-0.0_f64),
            Some(1.5_f64),
            Some(-f64::NAN),
            Some(f64::NAN),
            None,
            Some(-0.0_f64),
            Some(0.0_f64),
        ];
        let f_ids: Vec<i32> = (0..floats.len() as i32).collect();
        let f_batch = RecordBatch::try_new(
            f_schema.clone(),
            vec![
                Arc::new(Int32Array::from(f_ids)),
                Arc::new(Float64Array::from(floats)),
            ],
        )
        .unwrap();
        let mut f_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(f_batch)], f_schema),
            &f_uri,
            None,
        )
        .await
        .unwrap();
        f_ds.create_index(
            &["f"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        let f_ds = Arc::new(f_ds);

        let f_ord = ColumnOrdering::asc_nulls_first("f".to_owned());
        let expected_f = oracle_order_keyset_ids(&f_ds, None, std::slice::from_ref(&f_ord)).await;
        let (paged_f, _) = collect_all_pages(
            &f_ds,
            1,
            |s| {
                s.project(&["id", "f"])
                    .unwrap()
                    .order_by(Some(vec![f_ord.clone()]))
                    .unwrap()
                    .ordered_index(OrderedIndexMode::Required);
            },
            None,
            None,
        )
        .await;
        assert_eq!(extract_i32_col(&paged_f, "id"), expected_f);

        // `IsIn` B-tree filter across pages (4+ elements so DataFusion keeps `InList` -> `SargableQuery::IsIn`).
        let isin_uri = dir
            .path()
            .join("isin_btree_ds")
            .to_string_lossy()
            .to_string();
        let ds_mut = write_multi_fragment_dataset(&isin_uri, false).await;
        let mut ds_owned = (*ds_mut).clone();
        ds_owned
            .create_index(
                &["ts"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let ds_isin = Arc::new(ds_owned);
        let ts_ord = ColumnOrdering::asc_nulls_last("ts".to_owned());
        let expected_isin = oracle_order_keyset_ids(
            &ds_isin,
            Some("ts IN (0, 100, 200, 999)"),
            std::slice::from_ref(&ts_ord),
        )
        .await;
        let (paged_isin, _) = collect_all_pages(
            &ds_isin,
            2,
            |s| {
                s.filter("ts IN (0, 100, 200, 999)")
                    .unwrap()
                    .project(&["id", "ts"])
                    .unwrap()
                    .order_by(Some(vec![ts_ord.clone()]))
                    .unwrap()
                    .ordered_index(OrderedIndexMode::Required);
            },
            None,
            None,
        )
        .await;
        assert_eq!(extract_i32_col(&paged_isin, "id"), expected_isin);
    }

    #[tokio::test]
    async fn gate2_r2_list_literal_fp_alias_now_backtick_order_and_blob_order() {
        use crate::blob::{BlobArrayBuilder, blob_field};
        use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
        use arrow_array::ListArray;
        use arrow_buffer::OffsetBuffer;
        use lance_file::version::LanceFileVersion;

        init_test_clock();
        let dir = tempfile::tempdir().unwrap();

        // R2 #1: `ScalarValue::List(["a, b"])` vs `ScalarValue::List(["a", "b"])` format identically
        // under DataFusion `Debug`, yet must produce distinct query fingerprints and `QueryMismatch`.
        let list_field = Arc::new(Field::new("item", DataType::Utf8, true));
        let list_one = ScalarValue::List(Arc::new(ListArray::new(
            list_field.clone(),
            OffsetBuffer::from_lengths([1]),
            Arc::new(StringArray::from(vec!["a, b"])),
            None,
        )));
        let list_two = ScalarValue::List(Arc::new(ListArray::new(
            list_field.clone(),
            OffsetBuffer::from_lengths([2]),
            Arc::new(StringArray::from(vec!["a", "b"])),
            None,
        )));
        let expr_one = datafusion::functions_nested::expr_fn::array_has_any(
            datafusion::logical_expr::col("tags"),
            datafusion::logical_expr::lit(list_one),
        );
        let expr_two = datafusion::functions_nested::expr_fn::array_has_any(
            datafusion::logical_expr::col("tags"),
            datafusion::logical_expr::lit(list_two),
        );
        assert_eq!(
            format!("{expr_one:?}"),
            format!("{expr_two:?}"),
            "DataFusion Debug collides on List([\"a, b\"]) vs List([\"a\", \"b\"])"
        );
        assert_ne!(
            encode_expr_canonical(&expr_one),
            encode_expr_canonical(&expr_two),
            "canonical AST encoder must preserve list element boundaries"
        );

        let list_uri = dir.path().join("list_fp_ds").to_string_lossy().to_string();
        let list_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tags", DataType::List(list_field.clone()), false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                false,
            ),
        ]));
        let tags_arr = ListArray::new(
            list_field,
            OffsetBuffer::from_lengths([1, 1, 2]),
            Arc::new(StringArray::from(vec!["a, b", "a, b", "a", "b"])),
            None,
        );
        let list_batch = RecordBatch::try_new(
            list_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(tags_arr),
                Arc::new(
                    TimestampNanosecondArray::from(vec![
                        1_700_000_000_000_000_000_i64,
                        1_700_000_001_000_000_000_i64,
                        1_700_000_002_000_000_000_i64,
                    ])
                    .with_timezone("UTC"),
                ),
            ],
        )
        .unwrap();
        let list_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(list_batch)], list_schema),
                &list_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let mut s_l1 = list_ds.scan();
        s_l1.filter_expr(expr_one)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let mut r_l1 = s_l1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b_l1: Vec<RecordBatch> = (&mut r_l1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b_l1, "id"), vec![Some(1)]);
        let tok_l1 = r_l1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s_l2 = list_ds.scan();
        s_l2.filter_expr(expr_two)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok_l1));
        assert!(matches!(
            s_l2.try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // R2 #2: projection alias `cutoff = now()` referenced in `.filter("ts < cutoff")`
        // must be rejected as `PaginationError::Unsupported` on Page 1.
        let mut s_alias_now = list_ds.scan();
        s_alias_now
            .project_with_transform(&[("id", "id"), ("cutoff", "now()")])
            .unwrap()
            .filter("ts < cutoff")
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        assert!(matches!(
            s_alias_now
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // R2 #3: (a) Row 0 unknown-size External Blob (actual 40B -> 48B) + Row 1 known-size
        // 32B External range (40B) under `max_page_bytes = 64`: Row 1 must NOT be opened on Page 1;
        // (b) duplicated projection alias `p1 = payload, p2 = payload` exceeding budget before Row 1.
        let ext_dir = dir.path().join("r2_ext_blobs");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let f0 = ext_dir.join("r0.bin");
        let f1 = ext_dir.join("r1.bin");
        std::fs::write(&f0, [b'X'; 40]).unwrap();
        std::fs::write(&f1, [b'Y'; 64]).unwrap();
        let u0 = format!("file://{}", f0.display());
        let u1 = format!("file://{}", f1.display());

        let r2_blob_uri = dir
            .path()
            .join("r2_ext_range_ds")
            .to_string_lossy()
            .to_string();
        let r2_blob_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Utf8, false),
            complete_blob_v2_field("blob", true),
        ]));
        let r2_blob_arr = complete_blob_v2_array(
            vec![None, None],
            vec![Some(u0), Some(u1)],
            vec![None, Some(0)],
            vec![None, Some(32)],
            None,
        );
        let r2_blob_batch = RecordBatch::try_new(
            r2_blob_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StringArray::from(vec!["p".repeat(40), "q".to_owned()])),
                r2_blob_arr,
            ],
        )
        .unwrap();
        let r2_blob_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(r2_blob_batch)], r2_blob_schema),
                &r2_blob_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    allow_external_blob_outside_bases: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let r2_blob_ds =
            Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&r2_blob_ds).await);
        // Delete Row 1's external file before Page 1.
        std::fs::remove_file(&f1).unwrap();

        // Case 3a: Blob-only projection (Row 0 actual = 48B, Row 1 known = 40B, 48+40 > 64).
        let mut s_ext1 = r2_blob_ds.scan();
        s_ext1
            .project(&["blob"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
        let mut r_ext1 = s_ext1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .expect("page 1 must not open row 1 known-size external blob after row 0 leaves < 40B");
        let b_ext1: Vec<RecordBatch> = (&mut r_ext1).try_collect().await.unwrap();
        assert_eq!(b_ext1.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        let tok_ext1 = r_ext1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s_ext2_fail = r2_blob_ds.scan();
        s_ext2_fail
            .project(&["blob"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_page_token(&tok_ext1)
                    .with_max_page_bytes(64),
            );
        assert!(
            s_ext2_fail
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .is_err(),
            "page 2 must attempt to read row 1's deleted external file"
        );

        // Case 3b: duplicated alias projection (`p1 = payload, p2 = payload`) pushing Row 0
        // over budget even though single physical `payload` (44B) fits under 64B.
        let mut s_dup = r2_blob_ds.scan();
        s_dup
            .project_with_transform(&[("p1", "payload"), ("p2", "payload"), ("blob", "blob")])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
        let mut r_dup = s_dup
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .expect("duplicated alias exceeding budget on row 0 must not open row 1");
        let b_dup: Vec<RecordBatch> = (&mut r_dup).try_collect().await.unwrap();
        assert_eq!(b_dup.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert!(r_dup.metadata().unwrap().next_page_token.is_some());

        // Restore f1 and confirm Page 2 succeeds cleanly.
        std::fs::write(&f1, [b'Y'; 64]).unwrap();
        let mut s_ext2_ok = r2_blob_ds.scan();
        s_ext2_ok
            .project(&["blob"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_page_token(&tok_ext1)
                    .with_max_page_bytes(64),
            );
        let mut r_ext2_ok = s_ext2_ok
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b_ext2_ok: Vec<RecordBatch> = (&mut r_ext2_ok).try_collect().await.unwrap();
        assert_eq!(b_ext2_ok.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert_eq!(r_ext2_ok.metadata().unwrap().next_page_token, None);

        // R2 #4: top-level column containing a backtick in ORDER BY across pages.
        let bt_uri = dir
            .path()
            .join("backtick_ord_ds")
            .to_string_lossy()
            .to_string();
        let bt_col = "a`b";
        let bt_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(bt_col, DataType::Int64, true),
        ]));
        let bt_batch = RecordBatch::try_new(
            bt_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![
                    Some(30),
                    Some(10),
                    None,
                    Some(20),
                    Some(10),
                ])),
            ],
        )
        .unwrap();
        let bt_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(bt_batch)], bt_schema),
                &bt_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let bt_ord = ColumnOrdering::asc_nulls_last("`a``b`".to_owned());
        let (paged_bt, bt_pages) = collect_all_pages(
            &bt_ds,
            2,
            |s| {
                s.project(&["id"])
                    .unwrap()
                    .order_by(Some(vec![bt_ord.clone()]))
                    .unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(bt_pages, 3);
        assert_eq!(
            extract_i32_col(&paged_bt, "id"),
            vec![Some(1), Some(4), Some(3), Some(0), Some(2)]
        );

        // R2 #5: `ORDER BY blob` under `BlobHandling::AllBinary` with unprojected blob column.
        let blob_ord_uri = dir.path().join("blob_ord_ds").to_string_lossy().to_string();
        let mut ord_blobs = BlobArrayBuilder::new(4);
        ord_blobs.push_bytes(b"c").unwrap();
        ord_blobs.push_bytes(b"a").unwrap();
        ord_blobs.push_null().unwrap();
        ord_blobs.push_bytes(b"b").unwrap();
        let blob_ord_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blob", true),
        ]));
        let blob_ord_batch = RecordBatch::try_new(
            blob_ord_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                ord_blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let blob_ord_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(blob_ord_batch)], blob_ord_schema),
                &blob_ord_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::Stable),
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let (paged_blob_ord, blob_ord_pages) = collect_all_pages(
            &blob_ord_ds,
            2,
            |s| {
                s.project(&["id"])
                    .unwrap()
                    .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                        "blob".to_owned(),
                    )]))
                    .unwrap()
                    .blob_handling(BlobHandling::AllBinary);
            },
            None,
            None,
        )
        .await;
        assert_eq!(blob_ord_pages, 2);
        assert_eq!(
            extract_i32_col(&paged_blob_ord, "id"),
            vec![Some(1), Some(3), Some(0), Some(2)]
        );
    }

    #[tokio::test]
    async fn gate2_r3_case_fp_unknown_ext_offset_dual_blob_order_and_streaming_budget() {
        use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
        use arrow_buffer::NullBuffer;
        use datafusion::logical_expr::{Case, col};
        use lance_file::version::LanceFileVersion;

        init_test_clock();
        let dir = tempfile::tempdir().unwrap();

        // R3 #1: `CASE a WHEN b THEN c END` vs `CASE WHEN a THEN b ELSE c END` must produce
        // distinct canonical fingerprints and reject cross-query token reuse with `QueryMismatch`.
        let case_uri = dir.path().join("case_fp_ds").to_string_lossy().to_string();
        let case_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("a", DataType::Boolean, false),
            Field::new("b", DataType::Boolean, false),
            Field::new("c", DataType::Boolean, false),
        ]));
        let case_batch = RecordBatch::try_new(
            case_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(BooleanArray::from(vec![true, true, true])),
                Arc::new(BooleanArray::from(vec![true, true, true])),
                Arc::new(BooleanArray::from(vec![true, true, false])),
            ],
        )
        .unwrap();
        let case_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(case_batch)], case_schema),
                &case_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let case_operand = Expr::Case(Case::new(
            Some(Box::new(col("a"))),
            vec![(Box::new(col("b")), Box::new(col("c")))],
            None,
        ));
        let case_searched = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("a")), Box::new(col("b")))],
            Some(Box::new(col("c"))),
        ));
        assert_ne!(
            encode_expr_canonical(&case_operand),
            encode_expr_canonical(&case_searched),
            "CASE operand/ELSE optional positions must produce distinct canonical bytes"
        );
        let mut s_case1 = case_ds.scan();
        s_case1
            .filter_expr(case_operand)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let mut r_case1 = s_case1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let b_case1: Vec<RecordBatch> = (&mut r_case1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b_case1, "id"), vec![Some(1)]);
        let tok_case1 = r_case1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s_case2 = case_ds.scan();
        s_case2
            .filter_expr(case_searched)
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()).with_page_token(&tok_case1));
        assert!(matches!(
            s_case2
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // R3 #2: (a) Row 0 payload = 52 B (60 B with 8 B offset), Row 1 = non-null unknown-size
        // External Blob (minimum 8 B offset cost), budget = 64 B -> 60 + 8 = 68 > 64, so Row 1
        // must NOT be opened on Page 1; (b) duplicated Blob alias `b1 = blob, b2 = blob` on a
        // 20 B Blob (28 * 2 = 56 B) + unknown-size Row 1 (8 * 2 = 16 B) under budget = 64 B ->
        // 56 + 16 = 72 > 64, so Row 1 must NOT be opened on Page 1.
        let ext_dir = dir.path().join("r3_ext_blobs");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let missing_f1 = ext_dir.join("row1_unknown.bin");
        let unk_r0 = ext_dir.join("row0_unknown_52b.bin");
        std::fs::write(&unk_r0, [b'A'; 52]).unwrap();
        std::fs::write(&missing_f1, [b'B'; 16]).unwrap();
        let u_r0 = format!("file://{}", unk_r0.display());
        let u_f1 = format!("file://{}", missing_f1.display());

        let r3_blob_uri = dir.path().join("r3_ext_ds").to_string_lossy().to_string();
        let r3_blob_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            complete_blob_v2_field("blob_known", true),
            complete_blob_v2_field("blob_unk", true),
            complete_blob_v2_field("blob_dup", true),
        ]));
        let r3_blob_batch = RecordBatch::try_new(
            r3_blob_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                // Known 52B inline row 0 (60B) + unknown-size external row 1 (min 8B)
                complete_blob_v2_array(
                    vec![Some(vec![b'K'; 52]), None],
                    vec![None, Some(u_f1.clone())],
                    vec![None, None],
                    vec![None, None],
                    None,
                ),
                // Unknown-size external row 0 (actual 52B -> 60B) + unknown-size external row 1 (min 8B)
                complete_blob_v2_array(
                    vec![None, None],
                    vec![Some(u_r0), Some(u_f1.clone())],
                    vec![None, None],
                    vec![None, None],
                    None,
                ),
                // Known 20B inline row 0 (28B * 2 = 56B) + unknown-size external row 1 (8B * 2 = 16B)
                complete_blob_v2_array(
                    vec![Some(vec![b'D'; 20]), None],
                    vec![None, Some(u_f1)],
                    vec![None, None],
                    vec![None, None],
                    None,
                ),
            ],
        )
        .unwrap();
        let r3_blob_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(r3_blob_batch)], r3_blob_schema),
                &r3_blob_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    allow_external_blob_outside_bases: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let r3_blob_ds =
            Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&r3_blob_ds).await);
        // Delete row 1's external file to prove Page 1 never opens it.
        std::fs::remove_file(&missing_f1).unwrap();

        for col_name in ["blob_known", "blob_unk"] {
            let mut s = r3_blob_ds.scan();
            s.project(&[col_name])
                .unwrap()
                .blob_handling(BlobHandling::AllBinary)
                .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
            let mut r = s
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap_or_else(|e| {
                    panic!("page 1 for {col_name} must not open row 1 unknown-size blob: {e}")
                });
            let batches: Vec<RecordBatch> = (&mut r).try_collect().await.unwrap();
            assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
            assert!(r.metadata().unwrap().next_page_token.is_some());
        }

        // Duplicated Blob alias `b1 = blob_dup, b2 = blob_dup` (56B + 16B > 64B).
        let mut s_dup_blob = r3_blob_ds.scan();
        s_dup_blob
            .project_with_transform(&[("b1", "blob_dup"), ("b2", "blob_dup")])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
        let mut r_dup_blob = s_dup_blob
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .expect(
                "duplicated Blob alias must count 8B offset * multiplicity before opening row 1",
            );
        let b_dup_blob: Vec<RecordBatch> = (&mut r_dup_blob).try_collect().await.unwrap();
        assert_eq!(b_dup_blob.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert!(r_dup_blob.metadata().unwrap().next_page_token.is_some());

        // R3 #3: `ORDER BY blob.size, blob` under `BlobHandling::AllBinary` must match
        // non-paginated `Scanner::order_by` oracle across multiple pages.
        let dual_uri = dir
            .path()
            .join("dual_blob_ord_ds")
            .to_string_lossy()
            .to_string();
        let dual_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            complete_blob_v2_field("blob", true),
        ]));
        let dual_batch = RecordBatch::try_new(
            dual_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                complete_blob_v2_array(
                    vec![
                        Some(b"bb".to_vec()),
                        Some(b"ccc".to_vec()),
                        Some(b"aa".to_vec()),
                        None,
                        Some(b"z".to_vec()),
                    ],
                    vec![None; 5],
                    vec![None; 5],
                    vec![None; 5],
                    Some(NullBuffer::from(vec![true, true, true, false, true])),
                ),
            ],
        )
        .unwrap();
        let dual_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(dual_batch)], dual_schema),
                &dual_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let dual_ordering = vec![
            ColumnOrdering::asc_nulls_last("blob.size".to_owned()),
            ColumnOrdering::asc_nulls_last("blob".to_owned()),
        ];
        let mut oracle_scan = dual_ds.scan();
        oracle_scan
            .project(&["id"])
            .unwrap()
            .order_by(Some(dual_ordering.clone()))
            .unwrap()
            .blob_handling(BlobHandling::AllBinary);
        let oracle_batches: Vec<RecordBatch> = oracle_scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let expected_dual_ids = extract_i32_col(&oracle_batches, "id");
        assert_eq!(
            expected_dual_ids,
            vec![Some(4), Some(2), Some(0), Some(1), Some(3)]
        );
        let (paged_dual, dual_pages) = collect_all_pages(
            &dual_ds,
            2,
            |s| {
                s.project(&["id"])
                    .unwrap()
                    .order_by(Some(dual_ordering.clone()))
                    .unwrap()
                    .blob_handling(BlobHandling::AllBinary);
            },
            None,
            None,
        )
        .await;
        assert_eq!(dual_pages, 3);
        assert_eq!(extract_i32_col(&paged_dual, "id"), expected_dual_ids);

        // R3 #4: Non-Blob `max_page_bytes = 64` with `CAST(text AS INT)` where Row 0 exceeds
        // budget and casts cleanly while Row 1 fails cast -> Page 1 returns Row 0 + token,
        // and Page 2 surfaces Row 1's cast error; also test multi-row batch error isolation
        // where Row 0 (10 B) + Row 1 (54 B) fill budget = 64 B and Row 2 fails cast.
        let cast_uri = dir
            .path()
            .join("non_blob_cast_ds")
            .to_string_lossy()
            .to_string();
        let cast_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("pad", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let cast_batch = RecordBatch::try_new(
            cast_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StringArray::from(vec!["x".repeat(80), "y".to_owned()])),
                Arc::new(StringArray::from(vec!["42", "not_an_int"])),
            ],
        )
        .unwrap();
        let cast_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(cast_batch)], cast_schema.clone()),
                &cast_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let mut s_cast1 = cast_ds.scan();
        s_cast1
            .project_with_transform(&[("pad", "pad"), ("parsed", "CAST(text AS INT)")])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(64));
        let mut r_cast1 = s_cast1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .expect(
                "page 1 must stop after row 0 exceeds 64B without evaluating row 1's failing CAST",
            );
        let b_cast1: Vec<RecordBatch> = (&mut r_cast1).try_collect().await.unwrap();
        assert_eq!(extract_i32_col(&b_cast1, "parsed"), vec![Some(42)]);
        let tok_cast1 = r_cast1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s_cast2 = cast_ds.scan();
        s_cast2
            .project_with_transform(&[("pad", "pad"), ("parsed", "CAST(text AS INT)")])
            .unwrap()
            .paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_page_token(&tok_cast1)
                    .with_max_page_bytes(64),
            );
        assert!(
            s_cast2
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .is_err(),
            "page 2 must evaluate row 1 and surface the CAST error"
        );

        // Multi-row chunk error isolation: Row 0 (12 B) + Row 1 (52 B) == 64 B budget,
        // Row 2 fails CAST -> Page 1 returns [Row 0, Row 1] + token without failing on Row 2.
        let cast3_uri = dir
            .path()
            .join("non_blob_cast3_ds")
            .to_string_lossy()
            .to_string();
        let cast3_batch = RecordBatch::try_new(
            cast_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec![
                    "aaaa".to_owned(), // 4+4=8 B + Int32 4 B = 12 B
                    "b".repeat(44),    // 44+4=48 B + Int32 4 B = 52 B -> total 64 B
                    "c".to_owned(),
                ])),
                Arc::new(StringArray::from(vec!["10", "20", "not_an_int"])),
            ],
        )
        .unwrap();
        let cast3_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(cast3_batch)], cast_schema),
                &cast3_uri,
                None,
            )
            .await
            .unwrap(),
        );
        let mut s_cast3 = cast3_ds.scan();
        s_cast3
            .project_with_transform(&[("pad", "pad"), ("parsed", "CAST(text AS INT)")])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()).with_max_page_bytes(64));
        let mut r_cast3 = s_cast3
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .expect(
                "multi-row chunk fallback must stop at row 1 (64B) before row 2's failing CAST",
            );
        let b_cast3: Vec<RecordBatch> = (&mut r_cast3).try_collect().await.unwrap();
        assert_eq!(
            extract_i32_col(&b_cast3, "parsed"),
            vec![Some(10), Some(20)]
        );
        assert!(r_cast3.metadata().unwrap().next_page_token.is_some());
    }

    #[tokio::test]
    async fn gate2_r4_custom_udf_rejection_and_partial_budget_cast_isolation() {
        use datafusion::logical_expr::{ColumnarValue, col, create_udf};

        init_test_clock();
        let dir = tempfile::tempdir().unwrap();

        // R4 #1: 3-row non-Blob dataset with `max_page_bytes = 64` where Row 0 (12 B) +
        // Row 1 (51 B) = 63 B (1 byte remaining) and Row 2 has `pad = "c"` (5 B > 1 B left)
        // + failing `CAST("not_an_int" AS INT)`. Across normal column order, reversed column
        // order, and computed wide expression (`concat(pad, 'x')`), Page 1 must return
        // `[10, 20]` + token and Page 2 must surface Row 2's CAST error.
        let cast_uri = dir
            .path()
            .join("r4_partial_budget_cast_ds")
            .to_string_lossy()
            .to_string();
        let cast_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("pad", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let cast_batch = RecordBatch::try_new(
            cast_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec![
                    "aaaa".to_owned(), // 4+4=8 B + Int32 4 B = 12 B
                    "b".repeat(43),    // 43+4=47 B + Int32 4 B = 51 B -> total 63 B (1 B left)
                    "c".to_owned(),    // 1+4=5 B > 1 B remaining
                ])),
                Arc::new(StringArray::from(vec!["10", "20", "not_an_int"])),
            ],
        )
        .unwrap();
        let cast_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(cast_batch)], cast_schema),
                &cast_uri,
                None,
            )
            .await
            .unwrap(),
        );

        let cases: [(&[(&str, &str)], usize); 3] = [
            (&[("pad", "pad"), ("parsed", "CAST(text AS INT)")], 64), // 12 + 51 = 63 B (1 B left)
            (&[("parsed", "CAST(text AS INT)"), ("pad", "pad")], 64), // 12 + 51 = 63 B (1 B left)
            (
                &[
                    ("parsed", "CAST(text AS INT)"),
                    ("wide", "concat(pad, 'x')"),
                ],
                66, // 13 + 52 = 65 B (1 B left); row 2 wide = "cx" (6 B > 1 B)
            ),
        ];
        for (proj, budget) in cases {
            let mut s1 = cast_ds.scan();
            s1.project_with_transform(proj).unwrap().paginate(
                PageRequest::new(NonZeroUsize::new(3).unwrap()).with_max_page_bytes(budget),
            );
            let mut r1 = s1
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap_or_else(|e| {
                    panic!("page 1 for projection {proj:?} must not fail on excluded row 2: {e}")
                });
            let b1: Vec<RecordBatch> = (&mut r1).try_collect().await.unwrap();
            assert_eq!(extract_i32_col(&b1, "parsed"), vec![Some(10), Some(20)]);
            let tok = r1
                .metadata()
                .unwrap()
                .next_page_token
                .clone()
                .expect("page 1 must emit next_page_token");

            let mut s2 = cast_ds.scan();
            s2.project_with_transform(proj).unwrap().paginate(
                PageRequest::new(NonZeroUsize::new(3).unwrap())
                    .with_page_token(&tok)
                    .with_max_page_bytes(budget),
            );
            assert!(
                s2.try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .is_err(),
                "page 2 for projection {proj:?} must surface row 2's CAST error"
            );
        }

        // R4 #2: Custom immutable Rust `ScalarUDF`s (including two distinct implementations
        // sharing the name `"eligible"` or spoofing a built-in name `"lower"`) must be rejected
        // with `PaginationError::Unsupported`, while built-in DataFusion/Lance SQL functions
        // (`lower(...)`) continue to paginate cleanly.
        let udf_uri = dir
            .path()
            .join("r4_custom_udf_ds")
            .to_string_lossy()
            .to_string();
        let udf_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let udf_batch = RecordBatch::try_new(
            udf_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec!["Alice", "Bob", "alice", "Carol"])),
            ],
        )
        .unwrap();
        let udf_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(udf_batch)], udf_schema),
                &udf_uri,
                None,
            )
            .await
            .unwrap(),
        );

        let even_udf = create_udf(
            "eligible",
            vec![DataType::Int32],
            DataType::Boolean,
            Volatility::Immutable,
            Arc::new(|args: &[ColumnarValue]| {
                let arr = args[0].clone().into_array(1)?;
                let ints = arr.as_primitive::<Int32Type>();
                let mask: BooleanArray = ints.iter().map(|v| v.map(|x| x % 2 == 0)).collect();
                Ok(ColumnarValue::Array(Arc::new(mask)))
            }),
        );
        let spoof_lower_udf = create_udf(
            "lower",
            vec![DataType::Utf8],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
        );

        for custom_expr in [
            even_udf.call(vec![col("id")]),
            spoof_lower_udf
                .call(vec![col("name")])
                .eq(datafusion::logical_expr::lit("alice")),
        ] {
            let mut s = udf_ds.scan();
            s.filter_expr(custom_expr)
                .project(&["id"])
                .unwrap()
                .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
            assert!(
                matches!(
                    s.try_into_stream_with_metadata(MetadataRequest::new())
                        .await,
                    Err(MetadataExecutionError::Pagination(
                        PaginationError::Unsupported { .. }
                    ))
                ),
                "custom immutable ScalarUDF must be rejected as PaginationError::Unsupported"
            );
        }

        // Built-in immutable DataFusion SQL function (`lower`) still paginates cleanly.
        let (paged_builtin, builtin_pages) = collect_all_pages(
            &udf_ds,
            1,
            |s| {
                s.filter("lower(name) = 'alice'")
                    .unwrap()
                    .project(&["id"])
                    .unwrap();
            },
            None,
            None,
        )
        .await;
        assert_eq!(builtin_pages, 2);
        assert_eq!(
            extract_i32_col(&paged_builtin, "id"),
            vec![Some(1), Some(3)]
        );
    }

    #[tokio::test]
    async fn test_fixed_width_single_wave_hydration_v2_filtered_read_and_v1_take() {
        init_test_clock();
        use arrow_array::{
            BooleanArray, FixedSizeBinaryArray, FixedSizeListArray, Float32Array, NullArray,
            StructArray,
        };
        use lance_file::version::LanceFileVersion;
        use std::sync::atomic::Ordering as AtomicOrdering;

        // Verify exact slice-safe `approx_array_value_bytes` on FixedSizeList<Boolean, 1024>
        // and FixedSizeList<FixedSizeBinary(16), 64> at n=1000 (zero O(n^2) buffer smearing).
        let n_slice = 1000usize;
        let bool_item = Arc::new(Field::new("item", DataType::Boolean, true));
        let bool_vals = Arc::new(BooleanArray::from(vec![true; n_slice * 1024]));
        let bool_fsl = Arc::new(FixedSizeListArray::new(
            bool_item.clone(),
            1024,
            bool_vals,
            None,
        ));
        let fsb_item = Arc::new(Field::new("item", DataType::FixedSizeBinary(16), true));
        let fsb_vals = Arc::new(
            FixedSizeBinaryArray::try_from_iter((0..n_slice * 64).map(|_| [7u8; 16])).unwrap(),
        );
        let fsb_fsl = Arc::new(FixedSizeListArray::new(
            fsb_item.clone(),
            64,
            fsb_vals,
            None,
        ));
        let struct_fields: arrow_schema::Fields = vec![
            Arc::new(Field::new("a", DataType::Int64, true)),
            Arc::new(Field::new("b", DataType::Null, true)),
        ]
        .into();
        let struct_arr = Arc::new(StructArray::new(
            struct_fields.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n_slice as i64)) as ArrayRef,
                Arc::new(NullArray::new(n_slice)) as ArrayRef,
            ],
            None,
        ));
        let slice_schema = Arc::new(Schema::new(vec![
            Field::new("bits", DataType::FixedSizeList(bool_item, 1024), false),
            Field::new("digests", DataType::FixedSizeList(fsb_item, 64), false),
            Field::new("meta", DataType::Struct(struct_fields), false),
        ]));
        let slice_batch =
            RecordBatch::try_new(slice_schema.clone(), vec![bool_fsl, fsb_fsl, struct_arr])
                .unwrap();
        let expected_bound = fixed_schema_approx_row_bytes(&slice_schema).unwrap();
        assert_eq!(expected_bound, 1024 + 64 * 16 + 8);
        for r in [0, 1, 500, n_slice - 1] {
            let measured = approx_row_bytes(&slice_batch, r);
            assert_eq!(
                measured, expected_bound,
                "row {r} must be O(1) exact without smearing unsliced backing buffer"
            );
        }

        // Test Default V2 (`V2_0` and `V2_2` -> `FilteredReadExec`) end-to-end cursor pagination.
        for (label, file_version) in [
            ("v2_0_filtered_read", LanceFileVersion::V2_0),
            ("v2_2_filtered_read", LanceFileVersion::V2_2),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir
                .path()
                .join(format!("single_wave_{label}.lance"))
                .to_string_lossy()
                .to_string();

            let dim = 8i32;
            let total_rows = 220i32;
            let vec_item = Arc::new(Field::new("item", DataType::Float32, true));
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("score_key", DataType::Int64, false),
                Field::new("vec", DataType::FixedSizeList(vec_item.clone(), dim), false),
                Field::new("payload", DataType::Utf8, false),
            ]));
            let mut ds_opt: Option<Dataset> = None;
            for frag_idx in 0..4i32 {
                let start = frag_idx * 55;
                let end = (start + 55).min(total_rows);
                let len = (end - start) as usize;
                let ids: Vec<i32> = (start..end).collect();
                let keys: Vec<i64> = (start..end).map(|i| (total_rows - i) as i64).collect();
                let vec_vals = Arc::new(Float32Array::from(vec![1.5_f32; len * dim as usize]));
                let vec_arr = Arc::new(FixedSizeListArray::new(
                    vec_item.clone(),
                    dim,
                    vec_vals,
                    None,
                ));
                let payloads: Vec<String> = (start..end).map(|i| format!("row-{i:04}")).collect();
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(ids)),
                        Arc::new(Int64Array::from(keys)),
                        vec_arr,
                        Arc::new(StringArray::from(payloads)),
                    ],
                )
                .unwrap();
                let mode = if ds_opt.is_none() {
                    WriteMode::Create
                } else {
                    WriteMode::Append
                };
                ds_opt = Some(
                    Dataset::write(
                        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                        &uri,
                        Some(WriteParams {
                            mode,
                            data_storage_version: Some(file_version),
                            ..Default::default()
                        }),
                    )
                    .await
                    .unwrap(),
                );
            }
            let ds = Arc::new(ds_opt.unwrap());

            // 1) Fixed-width projection with max_page_bytes -> EXACTLY 1 wave per page of 100!
            // Also verify system-column deduplication (`_rowid`, `_rowaddr`).
            let probe = Arc::new(TestHydrationProbe::default());
            let (fixed_batches, fixed_pages) = TEST_HYDRATION_PROBE
                .scope(probe.clone(), async {
                    collect_all_pages(
                        &ds,
                        100,
                        |s| {
                            s.order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                                "score_key".to_string(),
                            )]))
                            .unwrap()
                            .project(&["id", "score_key", "vec", "_rowid", "_rowaddr"])
                            .unwrap();
                        },
                        None,
                        Some(16 * 1024 * 1024),
                    )
                    .await
                })
                .await;
            assert_eq!(
                fixed_pages, 3,
                "{label}: 220 rows at page_size=100 -> 3 pages"
            );
            assert_eq!(
                probe.waves.load(AtomicOrdering::Relaxed),
                3,
                "{label}: fixed-width single-wave fast path must execute 1 hydration wave per page (3 total, not 5/page)"
            );
            assert!(
                probe.saw_filtered_read_exec.load(AtomicOrdering::Relaxed),
                "{label}: V2 dataset must hydrate via FilteredReadExec"
            );
            let got_ids = extract_i32_col(&fixed_batches, "id");
            let expected_ids: Vec<Option<i32>> = (0..total_rows).rev().map(Some).collect();
            assert_eq!(
                got_ids, expected_ids,
                "{label}: exact row-for-row order parity"
            );

            // 2) Cross-band/tight max_page_bytes truncation preserves exact cursor & zero skips/dups.
            let (trunc_batches, trunc_pages) = collect_all_pages(
                &ds,
                100,
                |s| {
                    s.order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                        "score_key".to_string(),
                    )]))
                    .unwrap()
                    .project(&["id", "vec"])
                    .unwrap();
                },
                None,
                Some(360), // ~10 rows of (id:4 + vec:32 = 36 B/row)
            )
            .await;
            assert!(
                trunc_pages >= 20,
                "{label}: tight max_page_bytes must split pages"
            );
            assert_eq!(extract_i32_col(&trunc_batches, "id"), expected_ids);

            // 3) Negative control: variable-width Utf8 column stays on multi-wave 1+4+16+64+15 (5 waves for page 1).
            let var_probe = Arc::new(TestHydrationProbe::default());
            let mut var_scan = ds.scan();
            var_scan
                .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                    "score_key".to_string(),
                )]))
                .unwrap()
                .project(&["id", "payload"])
                .unwrap()
                .paginate(
                    PageRequest::new(NonZeroUsize::new(100).unwrap())
                        .with_max_page_bytes(16 * 1024 * 1024),
                );
            let var_rows = TEST_HYDRATION_PROBE
                .scope(var_probe.clone(), async {
                    let mut stream = var_scan
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let mut count = 0usize;
                    while let Some(b) = stream.try_next().await.unwrap() {
                        count += b.num_rows();
                    }
                    count
                })
                .await;
            assert_eq!(var_rows, 100);
            assert_eq!(
                var_probe.waves.load(AtomicOrdering::Relaxed),
                5,
                "{label}: variable-width Utf8 projection must remain on safe 1+4+16+64+15 (5 waves)"
            );

            // 4) Negative control: fallible projection expression `1 / id` stays off fast path
            // and preserves budget-aware error isolation (row 0 has id=219 != 0, row 219 has id=0).
            let expr_probe = Arc::new(TestHydrationProbe::default());
            let mut expr_scan = ds.scan();
            expr_scan
                .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                    "score_key".to_string(),
                )]))
                .unwrap()
                .project_with_transform(&[("id", "id"), ("inv", "1 / id")])
                .unwrap()
                .paginate(
                    PageRequest::new(NonZeroUsize::new(100).unwrap())
                        .with_max_page_bytes(16 * 1024 * 1024),
                );
            let expr_rows = TEST_HYDRATION_PROBE
                .scope(expr_probe.clone(), async {
                    let mut stream = expr_scan
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let mut count = 0usize;
                    while let Some(b) = stream.try_next().await.unwrap() {
                        count += b.num_rows();
                    }
                    count
                })
                .await;
            assert_eq!(expr_rows, 100);
            assert_eq!(
                expr_probe.waves.load(AtomicOrdering::Relaxed),
                5,
                "{label}: non-column expression must remain on adaptive multi-wave path"
            );
        }

        // Test Legacy V1 (`TakeExec`) directly:
        // (a) Top-level cursor pagination still rejects V1 with PaginationError::Unsupported.
        // (b) `hydrate_ordered_addrs_with_budget` directly exercises `TakeExec` and collapses
        //     fixed-width 100-row hydration to 1 wave (while Utf8 stays at 5 waves).
        let v1_dir = tempfile::tempdir().unwrap();
        let v1_uri = v1_dir
            .path()
            .join("single_wave_v1_legacy_take.lance")
            .to_string_lossy()
            .to_string();
        let v1_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let v1_batch = RecordBatch::try_new(
            v1_schema.clone(),
            vec![
                Arc::new(Int32Array::from((0..100i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..100i32).map(|i| format!("v1-{i}")).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let v1_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(v1_batch)], v1_schema),
                &v1_uri,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::Legacy),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let mut v1_rejected = v1_ds.scan();
        v1_rejected
            .project(&["id"])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        assert!(matches!(
            v1_rejected
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        let v1_addrs: Vec<u64> = (0..100u64).collect();
        let v1_fixed_probe = Arc::new(TestHydrationProbe::default());
        let mut v1_fixed_scan = v1_ds.scan();
        v1_fixed_scan.project(&["id"]).unwrap();
        let v1_opts = LanceExecutionOptions::default();
        let v1_session = get_session_context(&v1_opts);
        let v1_ctx = get_task_context(&v1_session, &v1_opts).unwrap();
        let (v1_batches, v1_rows, _, v1_trunc, _) = TEST_HYDRATION_PROBE
            .scope(v1_fixed_probe.clone(), async {
                v1_fixed_scan
                    .hydrate_ordered_addrs_with_budget(
                        &v1_fixed_scan,
                        &v1_addrs,
                        None,
                        &[],
                        Some(16 * 1024 * 1024),
                        false,
                        0,
                        false,
                        v1_opts.clone(),
                        v1_ctx.clone(),
                    )
                    .await
                    .unwrap()
            })
            .await;
        assert_eq!(v1_rows, 100);
        assert!(!v1_trunc);
        assert_eq!(
            extract_i32_col(&v1_batches, "id"),
            (0..100).map(Some).collect::<Vec<_>>()
        );
        assert_eq!(v1_fixed_probe.waves.load(AtomicOrdering::Relaxed), 1);
        assert!(v1_fixed_probe.saw_take_exec.load(AtomicOrdering::Relaxed));

        let v1_var_probe = Arc::new(TestHydrationProbe::default());
        let mut v1_var_scan = v1_ds.scan();
        v1_var_scan.project(&["id", "payload"]).unwrap();
        let (_, v1_var_rows, _, _, _) = TEST_HYDRATION_PROBE
            .scope(v1_var_probe.clone(), async {
                v1_var_scan
                    .hydrate_ordered_addrs_with_budget(
                        &v1_var_scan,
                        &v1_addrs,
                        None,
                        &[],
                        Some(16 * 1024 * 1024),
                        false,
                        0,
                        false,
                        v1_opts,
                        v1_ctx,
                    )
                    .await
                    .unwrap()
            })
            .await;
        assert_eq!(v1_var_rows, 100);
        assert_eq!(v1_var_probe.waves.load(AtomicOrdering::Relaxed), 5);
        assert!(v1_var_probe.saw_take_exec.load(AtomicOrdering::Relaxed));
    }

    #[tokio::test]
    async fn test_fixed_width_single_wave_rejects_blob_projection() {
        init_test_clock();
        use std::sync::atomic::Ordering as AtomicOrdering;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("blob_neg_ctrl.lance")
            .to_string_lossy()
            .to_string();
        let mut blob_meta = std::collections::HashMap::new();
        blob_meta.insert("lance-encoding:blob".to_string(), "true".to_string());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("blob", DataType::LargeBinary, true).with_metadata(blob_meta),
        ]));
        let ids: Vec<i32> = (0..10).collect();
        let blobs: Vec<Option<&[u8]>> = (0..10).map(|_| Some(b"hello-blob".as_slice())).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(arrow_array::LargeBinaryArray::from(blobs)),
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
        let mut scan = ds.scan();
        scan.project(&["id", "blob"]).unwrap();
        assert!(scan.has_blob_projection());
        assert_eq!(scan.fixed_width_single_wave_row_bytes(None).unwrap(), None);

        // Even with BlobDescriptions handling, blob column must never trigger fixed-width fast path.
        let probe = Arc::new(TestHydrationProbe::default());
        scan.paginate(
            PageRequest::new(NonZeroUsize::new(10).unwrap()).with_max_page_bytes(1024 * 1024),
        );
        let rows = TEST_HYDRATION_PROBE
            .scope(probe.clone(), async {
                let mut stream = scan
                    .try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .unwrap();
                let mut count = 0usize;
                while let Some(b) = stream.try_next().await.unwrap() {
                    count += b.num_rows();
                }
                count
            })
            .await;
        assert_eq!(rows, 10);
        // Materialized blob projection runs via inspect_blob_page_plan (1 chunk_cap=max_batch)
        // or multi-wave; critically fixed_width_single_wave_row_bytes stayed None.
        assert!(probe.waves.load(AtomicOrdering::Relaxed) >= 1);
    }

    #[tokio::test]
    async fn test_fixed_width_nullable_fsl_uses_adaptive_growth_instead_of_single_row_waves() {
        init_test_clock();
        use arrow_array::{FixedSizeListArray, Float32Array};
        use arrow_buffer::NullBuffer;
        use std::sync::atomic::Ordering as AtomicOrdering;

        let dim = 1536i32;
        let fsl_item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", DataType::FixedSizeList(fsl_item.clone(), dim), true),
        ]));
        let dir = tempfile::tempdir().unwrap();

        async fn run_case(
            dir: &tempfile::TempDir,
            name: &str,
            schema: &Arc<Schema>,
            fsl_item: &Arc<Field>,
            dim: i32,
            max_page_bytes: usize,
            nulls: NullBuffer,
        ) -> (Vec<Option<i32>>, Option<String>, usize) {
            let num_rows = nulls.len();
            let uri = dir.path().join(name).to_string_lossy().to_string();
            let values = Arc::new(Float32Array::from(vec![1.0f32; num_rows * dim as usize]));
            let fsl = Arc::new(
                FixedSizeListArray::try_new(fsl_item.clone(), dim, values, Some(nulls)).unwrap(),
            );
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((0..num_rows as i32).collect::<Vec<_>>())),
                    fsl,
                ],
            )
            .unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                    &uri,
                    None,
                )
                .await
                .unwrap(),
            );

            let probe = Arc::new(TestHydrationProbe::default());
            let mut scan = ds.scan();
            scan.batch_size(1024)
                .project(&["id", "vec"])
                .unwrap()
                .paginate(
                    PageRequest::new(NonZeroUsize::new(num_rows).unwrap())
                        .with_max_page_bytes(max_page_bytes),
                );
            assert_eq!(
                scan.fixed_width_single_wave_row_bytes(None).unwrap(),
                Some(4 + dim as usize * 4)
            );
            let (ids, next_token) = TEST_HYDRATION_PROBE
                .scope(probe.clone(), async {
                    let mut stream = scan
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let mut batches = Vec::new();
                    while let Some(b) = stream.try_next().await.unwrap() {
                        if b.num_rows() > 0 {
                            batches.push(b);
                        }
                    }
                    let meta = stream.metadata().unwrap();
                    (
                        extract_i32_col(&batches, "id"),
                        meta.next_page_token.clone(),
                    )
                })
                .await;
            (ids, next_token, probe.waves.load(AtomicOrdering::Relaxed))
        }

        // Case 1: All-NULL nullable FixedSizeList<Float32, 1536> with max_page_bytes = 8192
        // and batch_size >= 1000. Non-null schema width is 6,148 B (total 6.1 MiB > 8 KiB),
        // whereas `approx_array_value_bytes` charges 4 B/row (all 1,000 rows fit in 4,000 B).
        // Must take 6 adaptive waves (1, 4, 16, 64, 256, 659), never 1,000 1-row waves.
        let (all_null_ids, all_null_next, all_null_waves) = run_case(
            &dir,
            "nullable_fsl_all_null.lance",
            &schema,
            &fsl_item,
            dim,
            8192,
            NullBuffer::new_null(1000),
        )
        .await;
        assert_eq!(all_null_ids, (0..1000i32).map(Some).collect::<Vec<_>>());
        assert!(all_null_next.is_none());
        assert_eq!(
            all_null_waves, 6,
            "all-NULL FixedSizeList must follow 6 adaptive waves (1, 4, 16, 64, 256, 659)"
        );

        // Case 2: Mixed NULL/non-null — first 25 rows NULL (4 B each = 100 B), rows 25..100
        // non-null (6,148 B each). Under max_page_bytes = 8192, wave 0 (1), wave 1 (4),
        // wave 2 (16), and wave 3 (64 -> stops cleanly at row 26 because 100 + 6148 <= 8192
        // while 100 + 2*6148 > 8192) must deliver exactly 26 rows in 4 waves with a valid cursor.
        let validity: Vec<bool> = (0..100usize).map(|i| i >= 25).collect();
        let (mixed_ids, mixed_next, mixed_waves) = run_case(
            &dir,
            "nullable_fsl_mixed.lance",
            &schema,
            &fsl_item,
            dim,
            8192,
            NullBuffer::from(validity),
        )
        .await;
        assert_eq!(mixed_ids, (0..26i32).map(Some).collect::<Vec<_>>());
        assert!(mixed_next.is_some());
        assert_eq!(mixed_waves, 4);

        // Case 3: Sparse-to-dense-to-sparse band — 1,000 rows with max_page_bytes = 1 MiB
        // where only rows [400, 570) are non-null (total 830*4 + 170*6148 = 1,048,480 <= 1 MiB).
        // Because full non-null page (6.15 MiB) does not fit upfront, retaining baseline
        // adaptive sizing completes in 6 waves (1, 4, 16, 64, 256, 659) instead of falling
        // into 430 waves after hitting the dense band.
        let band_validity: Vec<bool> = (0..1000usize).map(|i| (400..570).contains(&i)).collect();
        let (band_ids, band_next, band_waves) = run_case(
            &dir,
            "nullable_fsl_sparse_band.lance",
            &schema,
            &fsl_item,
            dim,
            1024 * 1024,
            NullBuffer::from(band_validity),
        )
        .await;
        assert_eq!(band_ids, (0..1000i32).map(Some).collect::<Vec<_>>());
        assert!(band_next.is_none());
        assert_eq!(band_waves, 6);
    }
}
