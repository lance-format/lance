// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::{RowAddrTranslator, RowAddrTranslatorRef};
use std::collections::{BTreeMap, BTreeSet};
use std::{
    ops::{Bound, Range},
    sync::{Arc, Mutex, OnceLock},
};

use arrow_array::Array;
use arrow_array::{
    ArrayRef, BooleanArray, RecordBatch, UInt32Array, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_ord::{ord::make_comparator, sort::sort_to_indices};
use arrow_schema::{DataType, SortOptions};

use datafusion_common::DFSchema;
use datafusion_expr::execution_props::ExecutionProps;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_physical_expr::{
    PhysicalExpr, create_physical_expr,
    expressions::{InListExpr, col, lit},
};
use lance_arrow::RecordBatchExt;
use lance_core::cache::{CacheCodecImpl, CacheEntryReader, CacheEntryWriter};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_select::{NullableRowAddrSet, RowAddrTreeMap};
use roaring::RoaringBitmap;
use tracing::instrument;

use datafusion_common::ScalarValue;

use super::lookup::U64Lookup;
use super::sorted_col;
use crate::metrics::MetricsCollector;
use crate::scalar::btree::{BTREE_VALUES_COLUMN, OrderableScalarValue};
use crate::scalar::{AnyQuery, SargableQuery};

const VALUES_COL_IDX: usize = 0;
const IDS_COL_IDX: usize = 1;

pub(super) fn compile_page_predicate(
    query: &SargableQuery,
    schema: &DFSchema,
) -> Result<Arc<dyn PhysicalExpr>> {
    if let SargableQuery::IsIn(values) = query {
        // An empty IN list has no comparisons and evaluates to false even for a null key.
        if values.is_empty() {
            return Ok(lit(false));
        }
        let schema = schema.as_arrow();
        return Ok(Arc::new(InListExpr::try_new_from_array(
            col(BTREE_VALUES_COLUMN, schema)?,
            values.clone(),
            false,
            schema,
        )?));
    }
    if let SargableQuery::LikePrefix(prefix) = query
        && let Ok(field) = schema.as_arrow().field_with_name(BTREE_VALUES_COLUMN)
    {
        // `SargableQuery::LikePrefix::to_expr` emits `LargeUtf8` patterns only for
        // `LargeUtf8` prefixes and normalizes `Utf8`/`Utf8View` to `Utf8`. DataFusion's
        // `LikeExpr` rejects `Utf8View LIKE Utf8` as well as `Dictionary(_, LargeUtf8|Utf8View)`.
        // Coerce the prefix and cast the column so `expr_type == pattern_type`.
        let (target_type, cast_col_to) = match field.data_type() {
            DataType::Utf8 => (Some(DataType::Utf8), None),
            DataType::LargeUtf8 => (Some(DataType::LargeUtf8), None),
            DataType::Utf8View => (Some(DataType::Utf8), Some(DataType::Utf8)),
            DataType::Dictionary(_, val_ty) => match val_ty.as_ref() {
                DataType::LargeUtf8 => (Some(DataType::LargeUtf8), Some(DataType::LargeUtf8)),
                DataType::Utf8 | DataType::Utf8View => (Some(DataType::Utf8), Some(DataType::Utf8)),
                _ => (None, None),
            },
            _ => (None, None),
        };
        let coerced = match (prefix, target_type) {
            (
                ScalarValue::Utf8(s) | ScalarValue::LargeUtf8(s) | ScalarValue::Utf8View(s),
                Some(DataType::Utf8),
            ) => Some(ScalarValue::Utf8(s.clone())),
            (
                ScalarValue::Utf8(s) | ScalarValue::LargeUtf8(s) | ScalarValue::Utf8View(s),
                Some(DataType::LargeUtf8),
            ) => Some(ScalarValue::LargeUtf8(s.clone())),
            _ => None,
        };
        if let Some(coerced_prefix) = coerced {
            let mut expr =
                SargableQuery::LikePrefix(coerced_prefix).to_expr(BTREE_VALUES_COLUMN.to_string());
            if let Some(cast_ty) = cast_col_to
                && let datafusion_expr::Expr::Like(like) = &mut expr
            {
                let inner = std::mem::replace(
                    like.expr.as_mut(),
                    datafusion_expr::Expr::Literal(ScalarValue::Null, None),
                );
                *like.expr = datafusion_expr::cast(inner, cast_ty);
            }
            return Ok(create_physical_expr(
                &expr,
                schema,
                &ExecutionProps::default(),
                &PhysicalPlanningContext::default(),
            )?);
        }
    }
    Ok(create_physical_expr(
        &query.to_expr(BTREE_VALUES_COLUMN.to_string()),
        schema,
        &ExecutionProps::default(),
        &PhysicalPlanningContext::default(),
    )?)
}

/// Shared per-query state reused across all `Matches::Some` pages in a BTree search.
pub(super) struct PreparedPageQuery<'a> {
    query: &'a SargableQuery,
    sorted_in_indices: Option<Vec<u32>>,
    in_list_null_count: usize,
    fallback_expr: OnceLock<Arc<dyn PhysicalExpr>>,
}

impl<'a> PreparedPageQuery<'a> {
    pub(super) fn new(
        query: &'a SargableQuery,
        column_type: &DataType,
        multi_some_pages: bool,
    ) -> Self {
        let (sorted_in_indices, in_list_null_count) = match query {
            SargableQuery::IsIn(values) => {
                let null_count = values.logical_null_count();
                let sorted = if multi_some_pages && values.len() > 1 {
                    sorted_col::prepare_sorted_in_indices(values.as_ref(), column_type)
                } else {
                    None
                };
                (sorted, null_count)
            }
            _ => (None, 0),
        };
        Self {
            query,
            sorted_in_indices,
            in_list_null_count,
            fallback_expr: OnceLock::new(),
        }
    }

    fn fallback_expr(&self, df_schema: &DFSchema) -> Result<&Arc<dyn PhysicalExpr>> {
        if let Some(expr) = self.fallback_expr.get() {
            return Ok(expr);
        }
        let compiled = compile_page_predicate(self.query, df_schema)?;
        Ok(self.fallback_expr.get_or_init(|| compiled))
    }
}

/// Ordering classification of a page's `ids` column.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum IdsOrder {
    /// `ids[i] == start + i` within a single fragment (no 32-bit offset wrap).
    Contiguous { start: u64 },
    /// Sorted ascending, not a single contiguous run.
    Sorted,
    /// Unsorted because the page was kept zero-copy in on-disk value-sorted order.
    Unsorted,
}

fn classify_sorted_ids(ids: &[u64]) -> Option<IdsOrder> {
    let Some(&first) = ids.first() else {
        return Some(IdsOrder::Sorted);
    };
    let mut contiguous = true;
    let frag = first >> 32;
    let first_off = first as u32;
    for (i, &id) in ids.iter().enumerate().skip(1) {
        if id < ids[i - 1] {
            return None;
        }
        if contiguous
            && ((id >> 32) != frag
                || u32::try_from(i)
                    .ok()
                    .and_then(|off| first_off.checked_add(off))
                    != Some(id as u32))
        {
            contiguous = false;
        }
    }
    Some(if contiguous {
        IdsOrder::Contiguous { start: first }
    } else {
        IdsOrder::Sorted
    })
}

#[derive(Debug, Clone)]
enum RowIds {
    Contiguous { start: u64, len: u32 },
    Sorted(UInt64Array),
}

impl RowIds {
    fn empty() -> Self {
        Self::Sorted(empty_ids())
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Contiguous { len, .. } => *len == 0,
            Self::Sorted(ids) => ids.is_empty(),
        }
    }
}

/// The rows of one page that matched a query, before they are assembled into
/// a [`NullableRowAddrSet`].
///
/// Every entry is guaranteed ascending because [`FlatIndex`] always keeps its
/// `ids` column sorted ascending.
#[derive(Debug, Clone)]
pub struct PageMatches {
    selected: RowIds,
    nulls: RowIds,
}

impl PageMatches {
    fn new(selected: RowIds, nulls: RowIds) -> Self {
        Self { selected, nulls }
    }

    pub fn empty() -> Self {
        Self::new(RowIds::empty(), RowIds::empty())
    }

    /// Build a match containing every row id from an `ids`-only projected page.
    pub fn from_all_ids(ids: UInt64Array) -> Self {
        Self::new(Self::row_ids_from_all(ids), RowIds::empty())
    }

    /// Build a match marking every row id from an `ids`-only projected page as UNKNOWN (NULL).
    pub(super) fn from_all_ids_as_nulls(ids: UInt64Array) -> Self {
        Self::new(RowIds::empty(), Self::row_ids_from_all(ids))
    }

    fn row_ids_from_all(ids: UInt64Array) -> RowIds {
        match classify_sorted_ids(ids.values()) {
            Some(IdsOrder::Contiguous { start }) if u32::try_from(ids.len()).is_ok() => {
                RowIds::Contiguous {
                    start,
                    len: ids.len() as u32,
                }
            }
            Some(_) => RowIds::Sorted(ids),
            None => {
                let mut vals = ids.values().to_vec();
                vals.sort_unstable();
                RowIds::Sorted(UInt64Array::from(vals))
            }
        }
    }

    /// Assemble many pages' matches into a single [`NullableRowAddrSet`].
    pub fn assemble_row_addr_set(results: &[Self], track_nulls: bool) -> NullableRowAddrSet {
        let selected = assemble_row_addr_treemap(results.iter().map(|m| &m.selected));
        let nulls = if track_nulls {
            assemble_row_addr_treemap(results.iter().map(|m| &m.nulls))
        } else {
            RowAddrTreeMap::new()
        };
        NullableRowAddrSet::new(selected, nulls)
    }

    /// Build the set for this page alone.
    pub fn into_row_addr_set(self) -> Result<NullableRowAddrSet> {
        let track_nulls = !self.nulls.is_empty();
        Ok(Self::assemble_row_addr_set(&[self], track_nulls))
    }
}

fn assemble_row_addr_treemap<'a>(
    items: impl Iterator<Item = &'a RowIds> + Clone,
) -> RowAddrTreeMap {
    let mut non_empty = 0_usize;
    let mut single_contiguous: Option<(u64, u32)> = None;
    let mut all_sorted_arrays = true;
    for item in items.clone() {
        if item.is_empty() {
            continue;
        }
        non_empty += 1;
        match *item {
            RowIds::Contiguous { start, len } => {
                all_sorted_arrays = false;
                if non_empty == 1 {
                    single_contiguous = Some((start, len));
                }
            }
            RowIds::Sorted(_) => {}
        }
    }
    if non_empty == 0 {
        return RowAddrTreeMap::new();
    }
    if non_empty == 1
        && let Some((start, len)) = single_contiguous
    {
        let frag = (start >> 32) as u32;
        let lo = start as u32;
        let hi = lo + (len - 1);
        let mut bm = RoaringBitmap::new();
        bm.insert_range(lo..=hi);
        let mut map = RowAddrTreeMap::new();
        map.insert_bitmap(frag, bm);
        return map;
    }
    if all_sorted_arrays {
        return RowAddrTreeMap::from_sorted_runs(items.filter_map(|item| match item {
            RowIds::Sorted(ids) if !ids.is_empty() => Some(ids.values().as_ref()),
            _ => None,
        }));
    }

    let mut by_frag: BTreeMap<u32, RoaringBitmap> = BTreeMap::new();
    for item in items {
        match item {
            RowIds::Contiguous { start, len } if *len > 0 => {
                let frag = (*start >> 32) as u32;
                let lo = *start as u32;
                let hi = lo + (*len - 1);
                by_frag.entry(frag).or_default().insert_range(lo..=hi);
            }
            RowIds::Contiguous { .. } => {}
            RowIds::Sorted(ids) => {
                let vals = ids.values();
                if vals.is_empty() {
                    continue;
                }
                let mut cur_frag = (vals[0] >> 32) as u32;
                let mut bm = by_frag.entry(cur_frag).or_default();
                for &addr in vals {
                    let frag = (addr >> 32) as u32;
                    if frag != cur_frag {
                        cur_frag = frag;
                        bm = by_frag.entry(cur_frag).or_default();
                    }
                    bm.insert(addr as u32);
                }
            }
        }
    }
    let mut map = RowAddrTreeMap::new();
    for (frag, bitmap) in by_frag {
        map.insert_bitmap(frag, bitmap);
    }
    map
}

fn empty_ids() -> UInt64Array {
    UInt64Array::from(Vec::<u64>::new())
}

fn logical_array_bytes(array: &dyn Array) -> usize {
    let len = array.len();
    let null_bytes = if array.null_count() > 0 {
        len.div_ceil(8)
    } else {
        0
    };
    let data_bytes = match array.data_type() {
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().offsets();
            let val_bytes = (offsets[len] - offsets[0]).max(0) as usize;
            val_bytes + (len + 1) * std::mem::size_of::<i32>()
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().offsets();
            let val_bytes = (offsets[len] - offsets[0]).max(0) as usize;
            val_bytes + (len + 1) * std::mem::size_of::<i64>()
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().offsets();
            let val_bytes = (offsets[len] - offsets[0]).max(0) as usize;
            val_bytes + (len + 1) * std::mem::size_of::<i32>()
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().offsets();
            let val_bytes = (offsets[len] - offsets[0]).max(0) as usize;
            val_bytes + (len + 1) * std::mem::size_of::<i64>()
        }
        DataType::Boolean => len.div_ceil(8),
        dt => dt
            .primitive_width()
            .map(|w| len.saturating_mul(w))
            .unwrap_or_else(|| array.get_array_memory_size()),
    };
    data_bytes.saturating_add(null_bytes)
}

/// A flat index is just a batch of value/row-id pairs
///
/// The batch always has two columns. The first column "values" contains
/// the values. The second column "row_ids" contains the row ids.
///
/// When the incoming batch is already value-sorted (the on-disk order for BTree
/// pages) on a fast-path non-float type, `try_new` keeps the batch zero-copy in
/// value order so lookups use O(log N) binary search without sorting/copying the
/// page. Only the matched `ids` slices are sorted when `ids` are unsorted.
/// Fallback types or unsorted pages are sorted by row id for cheap bitmap assembly.
#[derive(Debug)]
pub struct FlatIndex {
    /// Kept zero-copy in value order when value-sorted, otherwise sorted by row id.
    data: Arc<RecordBatch>,
    /// Ordering of `ids` (`Contiguous` enables O(1) `RoaringBitmap::insert_range`;
    /// `Unsorted` sorts only matched slices on output).
    ids_order: IdsOrder,
    /// True when `values` is also sorted ascending (nulls first) for a fast-path type.
    is_value_sorted: bool,
    null_prefix_len: usize,
    /// Reuse the address-sort permutation until lookup needs value order.
    lookup_order: Mutex<LookupOrder>,
    lookup_u64: OnceLock<Option<Arc<U64Lookup>>>,
    /// Built lazily only when a query takes the DataFusion `PhysicalExpr` fallback.
    df_schema: OnceLock<DFSchema>,
}

#[derive(Debug)]
enum LookupOrder {
    /// Maps address-sorted positions to positions in the original input page.
    Source(UInt32Array),
    /// Cached IPC only contains address-sorted data, without its input order.
    Unsorted,
    /// Positions of non-null values in ascending value order.
    Values(UInt32Array),
}

impl DeepSizeOf for FlatIndex {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        let lookup_extra = if self.values().as_primitive_opt::<UInt64Type>().is_some() {
            U64Lookup::extra_size(self.data.num_rows())
        } else {
            0
        };
        self.data.get_array_memory_size()
            + self.data.num_rows() * std::mem::size_of::<u32>()
            + lookup_extra
    }
}

impl FlatIndex {
    #[instrument(name = "FlatIndex::try_new", level = "debug", skip_all)]
    pub fn try_new(data: RecordBatch) -> Result<Self> {
        Self::try_new_with_sorted_search(data, true)
    }

    pub(super) fn from_remapped_batch(data: RecordBatch) -> Result<Self> {
        Self::try_new_with_sorted_search(data, true)
    }

    fn try_new_with_sorted_search(data: RecordBatch, allow_sorted_search: bool) -> Result<Self> {
        let ids = data.column(IDS_COL_IDX).as_primitive::<UInt64Type>();
        let values = data.column(VALUES_COL_IDX);
        let null_count = values.logical_null_count();
        if let Some(ids_order) = classify_sorted_ids(ids.values()) {
            // Row ids are already sorted: skip sorting/copying the batch and check
            // whether `values` is also value-sorted for O(log N) binary search.
            let is_value_sorted = allow_sorted_search
                && sorted_col::try_is_sorted_asc_nulls_first(values.as_ref(), null_count)
                    .unwrap_or(false);
            return Ok(Self {
                data: Arc::new(data),
                ids_order,
                is_value_sorted,
                null_prefix_len: if is_value_sorted { null_count } else { 0 },
                lookup_order: Mutex::new(LookupOrder::Unsorted),
                lookup_u64: OnceLock::new(),
                df_schema: OnceLock::new(),
            });
        }

        // Row ids are unsorted (common for non-monotonic / multi-fragment keys).
        // If `values` is verified value-sorted ascending (nulls first) on a fast-path
        // non-float type, keep the batch zero-copy in value order for O(log N) binary
        // search and sort only the matched `ids` on output (no retained heap growth).
        if allow_sorted_search
            && sorted_col::try_is_sorted_asc_nulls_first(values.as_ref(), null_count)
                .unwrap_or(false)
        {
            return Ok(Self {
                data: Arc::new(data),
                ids_order: IdsOrder::Unsorted,
                is_value_sorted: true,
                null_prefix_len: null_count,
                lookup_order: Mutex::new(LookupOrder::Unsorted),
                lookup_u64: OnceLock::new(),
                df_schema: OnceLock::new(),
            });
        }

        // Fallback for non-fast-path types (floats, decimals, dicts, booleans) or
        // unsorted pages: sort by row id so filtered views remain sorted.
        let row_order = sort_to_indices(data.column(IDS_COL_IDX), None, None)?;
        let data = data.take(&row_order)?;
        Ok(Self {
            data: Arc::new(data),
            ids_order: IdsOrder::Sorted,
            is_value_sorted: false,
            null_prefix_len: 0,
            lookup_order: Mutex::new(LookupOrder::Source(row_order)),
            lookup_u64: OnceLock::new(),
            df_schema: OnceLock::new(),
        })
    }

    /// Compact a multi-page slice before caching so a zero-copy page never pins a
    /// large shared decode buffer.
    pub(crate) fn compact_batch_for_cache(batch: RecordBatch) -> Result<RecordBatch> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(batch);
        }
        let needs_compact = batch.columns().iter().any(|col| {
            let logical = logical_array_bytes(col.as_ref());
            col.get_array_memory_size() > logical.saturating_mul(2).max(4096)
        });
        if !needs_compact {
            return Ok(batch);
        }
        let cols: Vec<ArrayRef> = batch
            .columns()
            .iter()
            .map(|col| {
                let logical = logical_array_bytes(col.as_ref());
                if col.get_array_memory_size() <= logical.saturating_mul(2).max(4096) {
                    return Ok(col.clone());
                }
                let data = col.to_data();
                let mut mutable = arrow::array::MutableArrayData::new(vec![&data], false, num_rows);
                mutable.try_extend(0, 0, num_rows)?;
                Ok(arrow_array::make_array(mutable.freeze()))
            })
            .collect::<Result<_>>()?;
        Ok(RecordBatch::try_new(batch.schema(), cols)?)
    }

    fn df_schema(&self) -> Result<&DFSchema> {
        if let Some(s) = self.df_schema.get() {
            return Ok(s);
        }
        let built = DFSchema::try_from(self.data.schema())?;
        Ok(self.df_schema.get_or_init(|| built))
    }

    pub(crate) fn ids(&self) -> &UInt64Array {
        self.data.column(IDS_COL_IDX).as_primitive::<UInt64Type>()
    }

    pub(crate) fn values(&self) -> &ArrayRef {
        self.data.column(VALUES_COL_IDX)
    }

    /// The non-null rows when the page was verified to be in value order.
    pub(super) fn sorted_rows(&self) -> Option<Range<usize>> {
        self.is_value_sorted
            .then_some(self.null_prefix_len..self.data.num_rows())
    }

    pub(crate) fn value_order(&self) -> Result<UInt32Array> {
        let mut order = self
            .lookup_order
            .lock()
            .map_err(|_| Error::internal("BTree lookup order lock poisoned"))?;
        if let LookupOrder::Values(order) = &*order {
            return Ok(order.clone());
        }
        let values = self.values();
        let value_order = if values.len() == values.logical_null_count() {
            UInt32Array::from(Vec::<u32>::new())
        } else if self.is_value_sorted {
            UInt32Array::from_iter_values(self.null_prefix_len as u32..self.data.num_rows() as u32)
        } else if let LookupOrder::Source(row_order) = &*order {
            let mut positions = vec![0; row_order.len()];
            for (position, &source) in row_order.values().iter().enumerate() {
                positions[source as usize] = position as u32;
            }
            let logical_nulls = values.logical_nulls();
            positions.retain(|&position| {
                logical_nulls
                    .as_ref()
                    .is_none_or(|nulls| nulls.is_valid(position as usize))
            });
            let compare = make_comparator(values, values, SortOptions::default())?;
            // Current writers persist value order. Remapped or older pages
            // may not, so validate it before using the inverse permutation.
            if !positions
                .windows(2)
                .all(|pair| !compare(pair[0] as usize, pair[1] as usize).is_gt())
            {
                positions.sort_unstable_by(|&a, &b| compare(a as usize, b as usize));
            }
            UInt32Array::from(positions)
        } else {
            let order = sort_to_indices(values, None, None)?;
            let null_count = values.logical_null_count();
            order.slice(null_count, values.len() - null_count)
        };
        *order = LookupOrder::Values(value_order.clone());
        Ok(value_order)
    }

    pub(super) fn lookup_u64(&self) -> Result<Option<&Arc<U64Lookup>>> {
        let Some(values) = self.values().as_primitive_opt::<UInt64Type>() else {
            return Ok(None);
        };
        if let Some(lookup) = self.lookup_u64.get() {
            return Ok(lookup.as_ref());
        }
        let order = self.value_order()?;
        Ok(self
            .lookup_u64
            .get_or_init(|| U64Lookup::try_new(values, self.ids(), order).map(Arc::new))
            .as_ref())
    }

    fn has_nulls(&self) -> bool {
        self.values().logical_null_count() > 0
    }

    /// Slice `[lo..hi)` from the page's sorted `ids` column.
    ///
    /// Returns an O(1) contiguous range when `ids_order` is `Contiguous`, and copies
    /// sparse slices (`len * 4 < total`) so multi-page queries never pin full page buffers.
    fn ids_slice(&self, lo: usize, hi: usize) -> RowIds {
        let len = hi.saturating_sub(lo);
        if len == 0 {
            return RowIds::empty();
        }
        match self.ids_order {
            IdsOrder::Contiguous { start } if u32::try_from(len).is_ok() => RowIds::Contiguous {
                start: start + lo as u64,
                len: len as u32,
            },
            IdsOrder::Contiguous { .. } | IdsOrder::Sorted => {
                let ids = self.ids();
                let arr = if len.saturating_mul(4) < ids.len() {
                    UInt64Array::from(ids.values()[lo..hi].to_vec())
                } else {
                    ids.slice(lo, len)
                };
                RowIds::Sorted(arr)
            }
            IdsOrder::Unsorted => {
                let ids = self.ids().values();
                if len == 1 {
                    RowIds::Sorted(UInt64Array::from_value(ids[lo], 1))
                } else {
                    let mut out = ids[lo..hi].to_vec();
                    out.sort_unstable();
                    RowIds::Sorted(UInt64Array::from(out))
                }
            }
        }
    }

    fn all_ids_match(&self) -> RowIds {
        self.ids_slice(0, self.data.num_rows())
    }

    fn union_row_ids(a: RowIds, b: RowIds) -> RowIds {
        if a.is_empty() {
            return b;
        }
        if b.is_empty() {
            return a;
        }
        let mut out = Vec::new();
        for item in [a, b] {
            match item {
                RowIds::Contiguous { start, len } => {
                    out.extend((0..len as u64).map(|off| start + off));
                }
                RowIds::Sorted(arr) => out.extend_from_slice(arr.values()),
            }
        }
        out.sort_unstable();
        out.dedup();
        RowIds::Sorted(UInt64Array::from(out))
    }

    fn collect_ranges(&self, ranges: &[(usize, usize)]) -> RowIds {
        match ranges {
            [] => RowIds::empty(),
            &[(lo, hi)] => self.ids_slice(lo, hi),
            _ => {
                let ids = self.ids().values();
                let total: usize = ranges.iter().map(|(lo, hi)| hi - lo).sum();
                let mut out = Vec::with_capacity(total);
                for &(lo, hi) in ranges {
                    out.extend_from_slice(&ids[lo..hi]);
                }
                if self.ids_order == IdsOrder::Unsorted && out.len() > 1 {
                    out.sort_unstable();
                }
                RowIds::Sorted(UInt64Array::from(out))
            }
        }
    }

    /// The id column restricted to the rows where `mask` is true.
    fn filter_ids(&self, mask: &BooleanArray) -> Result<RowIds> {
        let filtered = arrow_select::filter::filter(self.ids(), mask)?;
        let arr = filtered
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("Result of arrow_select::filter::filter did not match input type");
        if self.ids_order == IdsOrder::Unsorted && arr.len() > 1 {
            let mut out = arr.values().to_vec();
            out.sort_unstable();
            return Ok(RowIds::Sorted(UInt64Array::from(out)));
        }
        Ok(RowIds::Sorted(arr.clone()))
    }

    /// Row ids whose value is NULL.
    fn null_ids(&self) -> Result<RowIds> {
        if !self.has_nulls() {
            return Ok(RowIds::empty());
        }
        if self.is_value_sorted {
            return Ok(self.ids_slice(0, self.null_prefix_len));
        }
        self.filter_ids(&arrow::compute::is_null(self.values())?)
    }

    /// Row ids whose value is not NULL.
    fn non_null_ids(&self) -> Result<RowIds> {
        if !self.has_nulls() {
            return Ok(self.all_ids_match());
        }
        if self.is_value_sorted {
            return Ok(self.ids_slice(self.null_prefix_len, self.data.num_rows()));
        }
        self.filter_ids(&arrow::compute::is_not_null(self.values())?)
    }

    pub(crate) fn contains_values(
        &self,
        needles: ArrayRef,
    ) -> Result<BTreeSet<OrderableScalarValue>> {
        if needles.is_empty() {
            return Ok(BTreeSet::new());
        }
        let expr = compile_page_predicate(&SargableQuery::IsIn(needles), self.df_schema()?)?;
        let predicate = expr.evaluate(&self.data)?;
        let predicate = predicate.into_array(self.data.num_rows())?;
        let predicate = predicate
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("Predicate should return boolean array");
        let matched = arrow_select::filter::filter(self.values(), predicate)?;
        (0..matched.len())
            .map(|i| {
                Ok(OrderableScalarValue(ScalarValue::try_from_array(
                    &matched, i,
                )?))
            })
            .collect()
    }

    /// Every row as TRUE, with the NULL rows also reported as NULL.
    pub fn all_matches(&self) -> Result<PageMatches> {
        Ok(PageMatches::new(self.all_ids_match(), self.null_ids()?))
    }

    /// Every row as TRUE, NULL rows included, without reporting any NULLs.
    pub fn all_ignore_nulls_matches(&self) -> PageMatches {
        PageMatches::new(self.all_ids_match(), RowIds::empty())
    }

    /// Every row as UNKNOWN (NULL), with zero TRUE rows.
    pub(super) fn all_as_nulls_matches(&self) -> PageMatches {
        PageMatches::new(RowIds::empty(), self.all_ids_match())
    }

    /// Every non-null row as TRUE without preserving NULL rows.
    pub fn all_non_null_matches(&self) -> Result<PageMatches> {
        Ok(PageMatches::new(self.non_null_ids()?, RowIds::empty()))
    }

    pub fn all(&self) -> Result<NullableRowAddrSet> {
        self.all_matches()?.into_row_addr_set()
    }

    pub fn all_ignore_nulls(&self) -> Result<NullableRowAddrSet> {
        self.all_ignore_nulls_matches().into_row_addr_set()
    }

    /// Return every non-null row as TRUE without preserving NULL rows.
    pub fn all_non_null(&self) -> Result<NullableRowAddrSet> {
        self.all_non_null_matches()?.into_row_addr_set()
    }

    /// [`Self::remap_batch`] through a [`RowAddrTranslator`]: the page's
    /// addresses are translated first, so a batch translator performs one
    /// bounded translation per page without building a per-page `HashMap`.
    pub async fn remap_batch_with(
        batch: RecordBatch,
        translator: &RowAddrTranslator,
    ) -> Result<RecordBatch> {
        match translator.as_ref() {
            RowAddrTranslatorRef::Sync(mapping) => Self::remap_batch(batch, mapping),
            other => {
                let old_ids = batch
                    .column(IDS_COL_IDX)
                    .as_primitive::<UInt64Type>()
                    .values();
                let mapped = other.remap_row_addrs(old_ids).await?;
                Self::remap_batch_from_mapped(batch, &mapped)
            }
        }
    }

    fn collect_remapped_mapped<I: Copy>(
        mapped: &[Option<u64>],
        cast: impl Fn(usize) -> I,
    ) -> (Option<Vec<I>>, Vec<u64>) {
        let mut new_ids = Vec::with_capacity(mapped.len());
        let mut take_indices: Option<Vec<I>> = None;
        for (idx, &mapped_id) in mapped.iter().enumerate() {
            match mapped_id {
                Some(new_id) => {
                    if let Some(indices) = &mut take_indices {
                        indices.push(cast(idx));
                    }
                    new_ids.push(new_id);
                }
                None => {
                    if take_indices.is_none() {
                        let mut indices = Vec::with_capacity(idx);
                        indices.extend((0..idx).map(&cast));
                        take_indices = Some(indices);
                    }
                }
            }
        }
        (take_indices, new_ids)
    }

    fn remap_batch_from_mapped(batch: RecordBatch, mapped: &[Option<u64>]) -> Result<RecordBatch> {
        let vals_col = batch.column(VALUES_COL_IDX);
        let num_rows = batch.num_rows();
        if mapped.len() != num_rows {
            return Err(Error::internal(format!(
                "row-address translator returned {} results for {} BTree page rows",
                mapped.len(),
                num_rows
            )));
        }
        if num_rows == 0 {
            return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
        }

        let (new_vals, new_ids) = if u32::try_from(num_rows).is_ok() {
            let (take_indices, new_ids) = Self::collect_remapped_mapped(mapped, |idx| idx as u32);
            if new_ids.is_empty() {
                return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
            }
            let new_vals = match take_indices {
                None => vals_col.clone(),
                Some(indices) => {
                    let new_val_indices = UInt32Array::from(indices);
                    arrow_select::take::take(vals_col, &new_val_indices, None)?
                }
            };
            (new_vals, new_ids)
        } else {
            let (take_indices, new_ids) = Self::collect_remapped_mapped(mapped, |idx| idx as u64);
            if new_ids.is_empty() {
                return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
            }
            let new_vals = match take_indices {
                None => vals_col.clone(),
                Some(indices) => {
                    let new_val_indices = UInt64Array::from(indices);
                    arrow_select::take::take(vals_col, &new_val_indices, None)?
                }
            };
            (new_vals, new_ids)
        };

        let new_ids_col: ArrayRef = Arc::new(UInt64Array::from(new_ids));

        Ok(RecordBatch::try_new(
            batch.schema(),
            vec![new_vals, new_ids_col],
        )?)
    }

    fn collect_remapped<I: Copy>(
        old_ids: &[u64],
        mapping: &RowAddrRemap,
        cast: impl Fn(usize) -> I,
    ) -> (Option<Vec<I>>, Vec<u64>) {
        let mut new_ids = Vec::new();
        let mut take_indices: Option<Vec<I>> = None;
        for (idx, &old_id) in old_ids.iter().enumerate() {
            match mapping.get(old_id).unwrap_or(Some(old_id)) {
                Some(new_id) => {
                    if let Some(indices) = &mut take_indices {
                        indices.push(cast(idx));
                    }
                    new_ids.push(new_id);
                }
                None => {
                    if take_indices.is_none() {
                        let mut indices = Vec::with_capacity(idx);
                        indices.extend((0..idx).map(&cast));
                        take_indices = Some(indices);
                    }
                }
            }
        }
        (take_indices, new_ids)
    }

    fn empty_batch_with_schema(
        schema: arrow_schema::SchemaRef,
        values_type: &DataType,
    ) -> Result<RecordBatch> {
        let new_vals = arrow_array::new_empty_array(values_type);
        let new_ids = Arc::new(UInt64Array::from(Vec::<u64>::new()));
        Ok(RecordBatch::try_new(schema, vec![new_vals, new_ids])?)
    }

    /// Remap row addresses in `batch` according to `mapping`, dropping deleted rows.
    ///
    /// When all rows are retained, the values column is reused zero-copy
    /// (preserving the input column's backing buffers).
    pub fn remap_batch(batch: RecordBatch, mapping: &RowAddrRemap) -> Result<RecordBatch> {
        let vals_col = batch.column(VALUES_COL_IDX);
        let row_ids = batch.column(IDS_COL_IDX).as_primitive::<UInt64Type>();
        let old_ids = row_ids.values();
        let num_rows = old_ids.len();

        if num_rows == 0 {
            return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
        }

        let (new_vals, new_ids) = if u32::try_from(num_rows).is_ok() {
            let (take_indices, new_ids) =
                Self::collect_remapped(old_ids, mapping, |idx| idx as u32);
            if new_ids.is_empty() {
                return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
            }
            let new_vals = match take_indices {
                None => vals_col.clone(),
                Some(indices) => {
                    let new_val_indices = UInt32Array::from(indices);
                    arrow_select::take::take(vals_col, &new_val_indices, None)?
                }
            };
            (new_vals, new_ids)
        } else {
            let (take_indices, new_ids) =
                Self::collect_remapped(old_ids, mapping, |idx| idx as u64);
            if new_ids.is_empty() {
                return Self::empty_batch_with_schema(batch.schema(), vals_col.data_type());
            }
            let new_vals = match take_indices {
                None => vals_col.clone(),
                Some(indices) => {
                    let new_val_indices = UInt64Array::from(indices);
                    arrow_select::take::take(vals_col, &new_val_indices, None)?
                }
            };
            (new_vals, new_ids)
        };

        let new_ids_col: ArrayRef = Arc::new(UInt64Array::from(new_ids));

        Ok(RecordBatch::try_new(
            batch.schema(),
            vec![new_vals, new_ids_col],
        )?)
    }

    /// Evaluate `query` against this page, returning the matched row ids.
    pub fn search_matches(
        &self,
        query: &dyn AnyQuery,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<PageMatches> {
        let query = query.as_any().downcast_ref::<SargableQuery>().unwrap();
        let prepared = PreparedPageQuery::new(query, self.values().data_type(), false);
        self.search_prepared_matches(&prepared, track_nulls, metrics)
    }

    pub(super) fn search_prepared_matches(
        &self,
        prepared: &PreparedPageQuery<'_>,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<PageMatches> {
        metrics.record_comparisons(self.data.num_rows());
        if self.data.num_rows() == 0 {
            return Ok(PageMatches::empty());
        }

        let everything_is_null = |this: &Self| {
            if track_nulls {
                PageMatches::new(RowIds::empty(), this.all_ids_match())
            } else {
                PageMatches::empty()
            }
        };

        let query = prepared.query;
        match query {
            SargableQuery::Equals(value) if value.is_null() => {
                return Ok(everything_is_null(self));
            }
            SargableQuery::IsNull() => {
                return Ok(PageMatches::new(self.null_ids()?, RowIds::empty()));
            }
            SargableQuery::IsIn(values) if values.is_empty() => {
                return Ok(PageMatches::empty());
            }
            SargableQuery::Range(lower_bound, upper_bound) => match (lower_bound, upper_bound) {
                (Bound::Unbounded, Bound::Unbounded) => {
                    return Ok(self.all_ignore_nulls_matches());
                }
                (Bound::Unbounded, Bound::Included(upper) | Bound::Excluded(upper))
                    if upper.is_null() =>
                {
                    return Ok(everything_is_null(self));
                }
                (Bound::Included(lower) | Bound::Excluded(lower), Bound::Unbounded)
                    if lower.is_null() =>
                {
                    return Ok(everything_is_null(self));
                }
                (
                    Bound::Included(lower) | Bound::Excluded(lower),
                    Bound::Included(upper) | Bound::Excluded(upper),
                ) if lower.is_null() && upper.is_null() => {
                    return Ok(everything_is_null(self));
                }
                // Half-NULL range (e.g. `col >= 10 AND col <= NULL`):
                // rows failing the non-null bound are FALSE (FALSE AND UNKNOWN = FALSE),
                // while rows satisfying it or with NULL key are UNKNOWN.
                (
                    Bound::Included(_) | Bound::Excluded(_),
                    Bound::Included(upper) | Bound::Excluded(upper),
                ) if upper.is_null() => {
                    if !track_nulls {
                        return Ok(PageMatches::empty());
                    }
                    let half = SargableQuery::Range(lower_bound.clone(), Bound::Unbounded);
                    let half_prepared =
                        PreparedPageQuery::new(&half, self.values().data_type(), false);
                    let m = self.search_prepared_matches(&half_prepared, true, metrics)?;
                    return Ok(PageMatches::new(
                        RowIds::empty(),
                        Self::union_row_ids(m.selected, m.nulls),
                    ));
                }
                (
                    Bound::Included(lower) | Bound::Excluded(lower),
                    Bound::Included(_) | Bound::Excluded(_),
                ) if lower.is_null() => {
                    if !track_nulls {
                        return Ok(PageMatches::empty());
                    }
                    let half = SargableQuery::Range(Bound::Unbounded, upper_bound.clone());
                    let half_prepared =
                        PreparedPageQuery::new(&half, self.values().data_type(), false);
                    let m = self.search_prepared_matches(&half_prepared, true, metrics)?;
                    return Ok(PageMatches::new(
                        RowIds::empty(),
                        Self::union_row_ids(m.selected, m.nulls),
                    ));
                }
                _ => {}
            },
            SargableQuery::LikePrefix(prefix) if prefix.is_null() => {
                return Ok(everything_is_null(self));
            }
            _ => {}
        }

        if self.is_value_sorted
            && let Some(matches) = self.try_search_sorted(prepared, track_nulls)
        {
            return Ok(matches);
        }

        let expr = prepared.fallback_expr(self.df_schema()?)?;
        self.eval_expr(expr, track_nulls)
    }

    fn try_search_sorted(
        &self,
        prepared: &PreparedPageQuery<'_>,
        track_nulls: bool,
    ) -> Option<PageMatches> {
        let values = self.values().as_ref();
        let np = self.null_prefix_len;
        let selected = match prepared.query {
            SargableQuery::Equals(scalar) => {
                let (lo, hi) = sorted_col::search_page_eq(values, np, scalar)?;
                self.ids_slice(lo, hi)
            }
            SargableQuery::Range(lower, upper) => {
                let (lo, hi) =
                    sorted_col::search_page_range(values, np, lower.as_ref(), upper.as_ref())?;
                self.ids_slice(lo, hi)
            }
            SargableQuery::LikePrefix(prefix) => {
                let (lo, hi) = sorted_col::search_page_like_prefix(values, np, prefix)?;
                self.ids_slice(lo, hi)
            }
            SargableQuery::IsIn(needles) => {
                if track_nulls && prepared.in_list_null_count > 0 {
                    return None;
                }
                let ranges = sorted_col::search_page_is_in(
                    values,
                    np,
                    needles.as_ref(),
                    prepared.sorted_in_indices.as_deref(),
                )?;
                self.collect_ranges(&ranges)
            }
            _ => return None,
        };

        let nulls = if track_nulls && np > 0 {
            self.ids_slice(0, np)
        } else {
            RowIds::empty()
        };
        Some(PageMatches::new(selected, nulls))
    }

    pub fn search(
        &self,
        query: &dyn AnyQuery,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        self.search_matches(query, track_nulls, metrics)?
            .into_row_addr_set()
    }

    pub fn search_prebuilt_matches(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<PageMatches> {
        metrics.record_comparisons(self.data.num_rows());
        self.eval_expr(expr, track_nulls)
    }

    pub fn search_prebuilt(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        self.search_prebuilt_matches(expr, track_nulls, metrics)?
            .into_row_addr_set()
    }

    fn eval_expr(&self, expr: &Arc<dyn PhysicalExpr>, track_nulls: bool) -> Result<PageMatches> {
        let predicate = expr.evaluate(&self.data)?;
        let predicate = predicate.into_array(self.data.num_rows())?;
        let predicate = predicate
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("Predicate should return boolean array");

        let selected = self.filter_ids(predicate)?;

        if !track_nulls {
            return Ok(PageMatches::new(selected, RowIds::empty()));
        }

        let nulls = if predicate.null_count() == 0 {
            RowIds::empty()
        } else {
            self.filter_ids(&arrow::compute::is_null(&predicate)?)?
        };

        Ok(PageMatches::new(selected, nulls))
    }

    pub fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut frag_ids = self
            .ids()
            .values()
            .iter()
            .map(|row_id| RowAddress::from(*row_id).fragment_id())
            .collect::<Vec<_>>();
        frag_ids.sort();
        frag_ids.dedup();
        Ok(RoaringBitmap::from_sorted_iter(frag_ids).unwrap())
    }
}

impl CacheCodecImpl for FlatIndex {
    const TYPE_ID: &'static str = "lance.scalar.FlatIndex";
    const CURRENT_VERSION: u32 = 2;

    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        w.write_ipc(self.data.as_ref())?;
        Ok(())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self>
    where
        Self: Sized,
    {
        // `try_new_with_sorted_search(_, true)` verifies the actual `values`
        // array in O(n) before enabling binary search, so both legacy
        // address-sorted v2 IPC entries and value-sorted entries decode safely.
        let batch = r.read_ipc()?;
        Self::try_new_with_sorted_search(batch, true)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        metrics::NoOpMetricsCollector,
        scalar::btree::{BTREE_IDS_COLUMN, BTREE_VALUES_COLUMN},
    };
    use lance_select::RowSetOps;

    use super::*;
    use arrow_array::{NullArray, record_batch, types::Int32Type};
    use datafusion_common::ScalarValue;
    use lance_core::utils::row_addr_remap::GroupInput;
    use lance_datagen::{RowCount, array, gen_batch};
    use roaring::RoaringTreemap;
    use rstest::rstest;
    use std::collections::HashMap;

    fn example_index() -> FlatIndex {
        let batch = gen_batch()
            .col(
                "values",
                array::cycle::<Int32Type>(vec![10, 100, 1000, 1234]),
            )
            .col("ids", array::cycle::<UInt64Type>(vec![5, 0, 3, 100]))
            .into_batch_rows(RowCount::from(4))
            .unwrap();

        FlatIndex::try_new(batch).unwrap()
    }

    async fn check_index(query: &SargableQuery, expected: &[u64]) {
        let index = example_index();
        let actual = index.search(query, true, &NoOpMetricsCollector).unwrap();
        let expected =
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter(expected), Default::default());
        assert_eq!(actual, expected);
    }

    fn assert_roundtrips(index: &FlatIndex) {
        let mut buf = Vec::new();
        index
            .serialize(&mut CacheEntryWriter::new(&mut buf))
            .unwrap();
        let data = bytes::Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, FlatIndex::CURRENT_VERSION);
        let restored = FlatIndex::deserialize(&mut reader).unwrap();

        assert_eq!(restored.data, index.data);
        assert_eq!(restored.all().unwrap(), index.all().unwrap());
        let ordered_values = |index: &FlatIndex| {
            let charged_size = index.deep_size_of();
            let order = index.value_order().unwrap();
            assert_eq!(index.deep_size_of(), charged_size);
            assert_eq!(index.value_order().unwrap(), order);
            arrow_select::take::take(index.values(), &order, None).unwrap()
        };
        assert_eq!(
            ordered_values(&restored).to_data(),
            ordered_values(index).to_data()
        );
    }

    /// The per-page primitives hand back sorted, filtered views of the id
    /// column; `all_matches` keeps NULL rows in `selected` (null trumps true),
    /// the other two drop or keep them as their names say.
    #[test]
    fn test_page_matches_views() {
        // ids are deliberately unsorted on input; try_new sorts by id.
        let batch = record_batch!(
            (
                BTREE_VALUES_COLUMN,
                Int32,
                [Some(3), None, Some(1), None, Some(2)]
            ),
            (BTREE_IDS_COLUMN, UInt64, [40, 10, 30, 50, 20])
        )
        .unwrap();
        let index = FlatIndex::try_new(batch).unwrap();

        let all = index.all_matches().unwrap();
        assert_eq!(
            all.into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter([10, 20, 30, 40, 50]),
                RowAddrTreeMap::from_iter([10, 50])
            )
        );

        let ignore = index.all_ignore_nulls_matches();
        assert_eq!(
            ignore.into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter([10, 20, 30, 40, 50]),
                RowAddrTreeMap::new()
            )
        );

        let non_null = index.all_non_null_matches().unwrap();
        assert_eq!(
            non_null.into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter([20, 30, 40]),
                RowAddrTreeMap::new()
            )
        );

        // Predicate path, with and without null tracking.
        let query = SargableQuery::Range(Bound::Included(ScalarValue::from(2)), Bound::Unbounded);
        let tracked = index
            .search_matches(&query, true, &NoOpMetricsCollector)
            .unwrap();
        assert_eq!(
            tracked.into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter([20, 40]),
                RowAddrTreeMap::from_iter([10, 50])
            )
        );
        let untracked = index
            .search_matches(&query, false, &NoOpMetricsCollector)
            .unwrap();
        assert_eq!(
            untracked.into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter([20, 40]), RowAddrTreeMap::new())
        );

        // A page without nulls answers the null shortcuts without scanning.
        let no_nulls = example_index();
        assert!(no_nulls.all_matches().unwrap().nulls.is_empty());
        assert_eq!(
            no_nulls
                .all_non_null_matches()
                .unwrap()
                .into_row_addr_set()
                .unwrap(),
            no_nulls
                .all_ignore_nulls_matches()
                .into_row_addr_set()
                .unwrap()
        );
        assert!(
            no_nulls
                .search_matches(&SargableQuery::IsNull(), true, &NoOpMetricsCollector)
                .unwrap()
                .selected
                .is_empty()
        );
    }

    #[test]
    fn test_cache_codec_roundtrip() {
        // No nulls
        assert_roundtrips(&example_index());

        // With nulls in the values column
        let batch = record_batch!(
            (BTREE_VALUES_COLUMN, Int32, [None, Some(0), Some(5)]),
            (BTREE_IDS_COLUMN, UInt64, [0, 1, 2])
        )
        .unwrap();
        assert_roundtrips(&FlatIndex::try_new(batch).unwrap());

        let nulls = RecordBatch::try_from_iter_with_nullable([
            (
                BTREE_VALUES_COLUMN,
                Arc::new(NullArray::new(3)) as ArrayRef,
                true,
            ),
            (
                BTREE_IDS_COLUMN,
                Arc::new(UInt64Array::from(vec![2, 0, 1])) as ArrayRef,
                false,
            ),
        ])
        .unwrap();
        assert_roundtrips(&FlatIndex::try_new(nulls).unwrap());

        // Empty index
        let empty = RecordBatch::new_empty(example_index().data.schema());
        assert_roundtrips(&FlatIndex::try_new(empty).unwrap());
    }

    #[rstest]
    #[case::range(vec![Some(103), Some(100), Some(102), Some(101)], Some(vec![73, 70, 72, 71]), true)]
    #[case::dense(vec![Some(103), Some(100), Some(102), Some(101)], Some(vec![15, 0, 8, 20]), true)]
    #[case::sparse_word_boundaries((0..130).filter(|key| key % 3 != 1).map(Some).collect(), None, true)]
    #[case::nullable(vec![Some(102), None, Some(100), Some(101)], None, true)]
    #[case::high_keys((u64::MAX-7..=u64::MAX).rev().map(Some).collect(), None, true)]
    #[case::duplicate_and_hole(vec![Some(10), Some(11), Some(11), Some(13)], None, false)]
    #[case::huge_span(vec![Some(0), Some(u64::MAX)], None, false)]
    #[case::all_null(vec![None, None], None, false)]
    #[case::empty(vec![], None, false)]
    fn test_u64_mapping_preserves_pairs_and_cache(
        #[case] values: Vec<Option<u64>>,
        #[case] addresses: Option<Vec<u64>>,
        #[case] specialized: bool,
    ) {
        let addresses =
            addresses.unwrap_or_else(|| (0..values.len()).rev().map(|i| (i * 2) as u64).collect());
        let batch = record_batch!(
            (BTREE_VALUES_COLUMN, UInt64, values.clone()),
            (BTREE_IDS_COLUMN, UInt64, addresses.clone())
        )
        .unwrap();
        let index = FlatIndex::try_new(batch).unwrap();
        let mut bytes = Vec::new();
        index
            .serialize(&mut CacheEntryWriter::new(&mut bytes))
            .unwrap();
        let bytes = bytes::Bytes::from(bytes);
        let restored = FlatIndex::deserialize(&mut CacheEntryReader::new(
            &bytes,
            0,
            FlatIndex::CURRENT_VERSION,
        ))
        .unwrap();
        let mut queries = values.clone();
        queries.extend([
            Some(0),
            Some(12),
            Some(63),
            Some(64),
            Some(65),
            Some(127),
            Some(128),
            Some(u64::MAX),
            None,
        ]);
        let mut expected = Vec::new();
        for (key_index, key) in queries.iter().enumerate() {
            if let Some(key) = key {
                for (value, address) in values.iter().zip(&addresses) {
                    if value == &Some(*key) {
                        expected.push((key_index as u32, *address));
                    }
                }
            }
        }
        expected.sort_unstable();
        for page in [&index, &restored] {
            let charged = page.deep_size_of();
            assert_eq!(page.lookup_u64().unwrap().is_some(), specialized);
            let keys = crate::scalar::btree::LookupKeys::try_new(Arc::new(UInt64Array::from(
                queries.clone(),
            )))
            .unwrap();
            let mut actual = keys
                .match_page(page, None, &NoOpMetricsCollector)
                .unwrap()
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected);
            assert_eq!(page.deep_size_of(), charged);
        }
    }

    /// The data batch must decode zero-copy through the full envelope-bearing
    /// [`CacheCodec`], even though the envelope pushes the IPC section to a
    /// non-aligned starting offset.
    #[test]
    fn test_flat_index_data_is_zero_copy() {
        use lance_core::cache::CacheCodec;
        const ALIGN: usize = 64;

        let index = example_index();
        let codec = CacheCodec::from_impl::<FlatIndex>();
        let any: Arc<dyn std::any::Any + Send + Sync> = Arc::new(index);
        let mut buf = Vec::new();
        codec.serialize(&any, &mut buf).unwrap();

        let mut v = vec![0u8; buf.len() + ALIGN];
        let pad = (ALIGN - (v.as_ptr() as usize % ALIGN)) % ALIGN;
        v[pad..pad + buf.len()].copy_from_slice(&buf);
        let data = bytes::Bytes::from(v).slice(pad..pad + buf.len());

        let restored = codec.deserialize(&data).hit().unwrap();
        let restored = restored.downcast::<FlatIndex>().unwrap();

        let base = data.as_ptr() as usize;
        let end = base + data.len();
        for col in restored.data.columns() {
            for buffer in col.to_data().buffers() {
                let ptr = buffer.as_ptr() as usize;
                assert!(
                    ptr >= base && ptr < end,
                    "data batch buffer was realigned out of the input — misaligned IPC section",
                );
            }
        }
    }

    #[rstest]
    #[case::sorted([0, 1, 1_u64 << 32, (1_u64 << 32) + 1], true)]
    #[case::shuffled([1_u64 << 32, 0, (1_u64 << 32) + 1, 1], false)]
    fn test_sorted_search_preserves_value_order_and_cache_weight(
        #[case] ids: [u64; 4],
        #[case] ids_sorted: bool,
    ) {
        let batch = record_batch!(
            (BTREE_VALUES_COLUMN, Int32, [10, 10, 20, 20]),
            (BTREE_IDS_COLUMN, UInt64, ids.to_vec())
        )
        .unwrap();
        let page = FlatIndex::try_new(batch.clone()).unwrap();
        // Value-sorted fast-path pages stay zero-copy in value order even when IDs are shuffled.
        assert!(page.is_value_sorted);
        assert!(Arc::ptr_eq(page.values(), &batch[BTREE_VALUES_COLUMN]));
        if ids_sorted {
            assert_eq!(page.ids_order, IdsOrder::Sorted);
        } else {
            assert_eq!(page.ids_order, IdsOrder::Unsorted);
        }

        let initial_weight = page.deep_size_of();
        let eq_query = SargableQuery::Equals(ScalarValue::Int32(Some(10)));
        let expected_eq = NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter(ids[..2].iter().copied()),
            RowAddrTreeMap::new(),
        );
        assert_eq!(
            page.search(&eq_query, true, &NoOpMetricsCollector).unwrap(),
            expected_eq
        );
        // Point-then-whole-page-range on the same resident page must not grow DeepSizeOf.
        let expected_all = NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter(ids.iter().copied()),
            RowAddrTreeMap::new(),
        );
        assert_eq!(
            page.all_matches().unwrap().into_row_addr_set().unwrap(),
            expected_all
        );
        assert_eq!(
            page.all_as_nulls_matches().into_row_addr_set().unwrap(),
            NullableRowAddrSet::new(
                RowAddrTreeMap::new(),
                RowAddrTreeMap::from_iter(ids.iter().copied()),
            )
        );
        assert_eq!(
            page.deep_size_of(),
            initial_weight,
            "point-then-range must not retain post-admission heap on FlatIndex"
        );

        // CacheCodec v2 IPC round-trip restores value-sorted binary search cleanly.
        let mut bytes = Vec::new();
        page.serialize(&mut CacheEntryWriter::new(&mut bytes))
            .unwrap();
        let bytes = bytes::Bytes::from(bytes);
        let cached = FlatIndex::deserialize(&mut CacheEntryReader::new(
            &bytes,
            0,
            FlatIndex::CURRENT_VERSION,
        ))
        .unwrap();
        assert!(cached.is_value_sorted);
        assert_eq!(
            cached
                .search(&eq_query, true, &NoOpMetricsCollector)
                .unwrap(),
            expected_eq
        );

        // Legacy address-sorted v2 IPC (unsorted values) safely decodes with is_value_sorted=false.
        let legacy_batch = record_batch!(
            (BTREE_VALUES_COLUMN, Int32, [20, 10, 20, 10]),
            (BTREE_IDS_COLUMN, UInt64, [0u64, 1, 2, 3])
        )
        .unwrap();
        let legacy_page = FlatIndex::try_new(legacy_batch).unwrap();
        assert!(!legacy_page.is_value_sorted);
        let mut legacy_bytes = Vec::new();
        legacy_page
            .serialize(&mut CacheEntryWriter::new(&mut legacy_bytes))
            .unwrap();
        let legacy_bytes = bytes::Bytes::from(legacy_bytes);
        let legacy_cached = FlatIndex::deserialize(&mut CacheEntryReader::new(
            &legacy_bytes,
            0,
            FlatIndex::CURRENT_VERSION,
        ))
        .unwrap();
        assert!(!legacy_cached.is_value_sorted);
        assert_eq!(
            legacy_cached
                .search(&eq_query, true, &NoOpMetricsCollector)
                .unwrap(),
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter([1u64, 3]), RowAddrTreeMap::new())
        );

        // Remapped batch preserving value order also enables sorted search.
        let remapped = FlatIndex::from_remapped_batch(batch).unwrap();
        assert!(remapped.is_value_sorted);
        assert_eq!(
            remapped
                .search(&eq_query, true, &NoOpMetricsCollector)
                .unwrap(),
            expected_eq
        );
    }

    #[tokio::test]
    async fn test_equality() {
        check_index(&SargableQuery::Equals(ScalarValue::from(100)), &[0]).await;
        check_index(&SargableQuery::Equals(ScalarValue::from(10)), &[5]).await;
        check_index(&SargableQuery::Equals(ScalarValue::from(5)), &[]).await;
    }

    #[tokio::test]
    async fn test_range() {
        check_index(
            &SargableQuery::Range(
                Bound::Included(ScalarValue::from(100)),
                Bound::Excluded(ScalarValue::from(1234)),
            ),
            &[0, 3],
        )
        .await;
        check_index(
            &SargableQuery::Range(Bound::Unbounded, Bound::Excluded(ScalarValue::from(1000))),
            &[5, 0],
        )
        .await;
        check_index(
            &SargableQuery::Range(Bound::Included(ScalarValue::from(0)), Bound::Unbounded),
            &[5, 0, 3, 100],
        )
        .await;
        check_index(
            &SargableQuery::Range(Bound::Included(ScalarValue::from(100000)), Bound::Unbounded),
            &[],
        )
        .await;
    }

    #[tokio::test]
    async fn test_is_in() {
        check_index(
            &SargableQuery::IsIn(
                ScalarValue::iter_to_array([
                    ScalarValue::from(100),
                    ScalarValue::from(1234),
                    ScalarValue::from(3000),
                ])
                .unwrap(),
            ),
            &[0, 100],
        )
        .await;
    }

    #[tokio::test]
    async fn test_remap() {
        let index = example_index();
        // 0 -> 2000
        // 3 -> delete
        // Keep remaining as is
        let mapping = HashMap::<u64, Option<u64>>::from_iter(vec![(0, Some(2000)), (3, None)]);
        let remapped = FlatIndex::try_new(
            FlatIndex::remap_batch((*index.data).clone(), &RowAddrRemap::direct(mapping)).unwrap(),
        )
        .unwrap();

        let expected = FlatIndex::try_new(
            gen_batch()
                .col("values", array::cycle::<Int32Type>(vec![10, 100, 1234]))
                .col("ids", array::cycle::<UInt64Type>(vec![5, 2000, 100]))
                .into_batch_rows(RowCount::from(3))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(remapped.data, expected.data);
    }

    // An entire page (frag 0) is deleted during compaction. remap_batch must
    // drop every row regardless of which RowAddrRemap mode expresses it.
    // example_index holds row ids 5, 0, 3, 100, all in frag 0.
    #[rstest]
    #[case::compact(RowAddrRemap::compact([GroupInput {
        rewritten_old_row_addrs: RoaringTreemap::new(),
        old_frag_ids: vec![0],
        new_frags: vec![],
    }])
    .unwrap())]
    #[case::explicit(RowAddrRemap::direct(
        [5u64, 0, 3, 100].into_iter().map(|id| (id, None)).collect(),
    ))]
    fn test_remap_to_nothing(#[case] remap: RowAddrRemap) {
        let index = example_index();
        let remapped = FlatIndex::remap_batch((*index.data).clone(), &remap).unwrap();
        assert_eq!(remapped.num_rows(), 0);
    }

    #[test]
    fn test_null_handling() {
        // [null, 0, 5]
        let batch = record_batch!(
            (BTREE_VALUES_COLUMN, Int32, [None, Some(0), Some(5)]),
            (BTREE_IDS_COLUMN, UInt64, [0, 1, 2])
        )
        .unwrap();
        let index = FlatIndex::try_new(batch).unwrap();

        let check = |query: SargableQuery, true_ids: &[u64], null_ids: &[u64]| {
            let actual = index.search(&query, true, &NoOpMetricsCollector).unwrap();
            let expected = NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter(true_ids),
                RowAddrTreeMap::from_iter(null_ids),
            );
            assert_eq!(actual, expected, "query: {:?}", query);
        };

        let null = ScalarValue::Int32(None);
        let zero = ScalarValue::Int32(Some(0));
        let three = ScalarValue::Int32(Some(3));

        check(SargableQuery::Equals(zero), &[1], &[0]);
        // x = NULL returns all rows as NULL and nothing as TRUE
        check(SargableQuery::Equals(null.clone()), &[], &[0, 1, 2]);

        check(
            SargableQuery::IsIn(Arc::new(arrow_array::Int32Array::from(vec![0]))),
            &[1],
            &[0],
        );
        // x IN (0, NULL) promotes all FALSE to NULL
        check(
            SargableQuery::IsIn(Arc::new(arrow_array::Int32Array::from(vec![Some(0), None]))),
            &[1],
            &[0, 2],
        );
        check(
            SargableQuery::IsIn(Arc::new(NullArray::new(1))),
            &[],
            &[0, 1, 2],
        );
        check(SargableQuery::IsIn(Arc::new(NullArray::new(0))), &[], &[]);

        check(SargableQuery::IsNull(), &[0], &[]);

        check(
            SargableQuery::Range(Bound::Included(three.clone()), Bound::Unbounded),
            &[2],
            &[0],
        );

        // x < NULL or x > NULL returns everything as NULL
        check(
            SargableQuery::Range(Bound::Unbounded, Bound::Included(null.clone())),
            &[],
            &[0, 1, 2],
        );

        check(
            SargableQuery::Range(Bound::Excluded(null.clone()), Bound::Unbounded),
            &[],
            &[0, 1, 2],
        );

        // x BETWEEN 3 AND NULL returns everything as NULL unless we know it is FALSE
        check(
            SargableQuery::Range(
                Bound::Included(three.clone()),
                Bound::Included(null.clone()),
            ),
            &[],
            &[0, 2],
        );
        check(
            SargableQuery::Range(Bound::Included(null.clone()), Bound::Included(three)),
            &[],
            &[0, 1],
        );
        check(
            SargableQuery::Range(Bound::Included(null.clone()), Bound::Included(null)),
            &[],
            &[0, 1, 2],
        );
    }

    /// Row addresses pack `(fragment_id << 32) | offset`, so a page spanning
    /// several fragments must report exactly those fragments, deduped and
    /// sorted. Every other test in this module uses offsets inside fragment 0,
    /// which never exercises the shift.
    #[test]
    fn test_calculate_included_frags_spans_fragments() {
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));
        let batch = record_batch!(
            (
                BTREE_VALUES_COLUMN,
                Int32,
                [Some(1), Some(2), Some(3), Some(4)]
            ),
            (
                BTREE_IDS_COLUMN,
                UInt64,
                [addr(0, 0), addr(2, 7), addr(0, 1), addr(5, 3)]
            )
        )
        .unwrap();
        let index = FlatIndex::try_new(batch).unwrap();

        assert_eq!(
            index.calculate_included_frags().unwrap(),
            RoaringBitmap::from_iter([0u32, 2, 5])
        );

        // A hit still carries the full 64-bit address, not a bare offset.
        let hit = index
            .search(
                &SargableQuery::Equals(ScalarValue::from(2)),
                true,
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(
            hit,
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter(&[addr(2, 7)]), Default::default())
        );
    }

    /// A zero-row page has to answer queries with empty sets rather than
    /// panicking inside the Arrow predicate evaluation. The roundtrip test
    /// builds an empty index but never queries one. Both `track_nulls` modes
    /// take different shortcuts, and neither has any row to return here.
    #[test]
    fn test_empty_index_answers_queries_with_empty_sets() {
        let empty = RecordBatch::new_empty(example_index().data.schema());
        let index = FlatIndex::try_new(empty).unwrap();
        let nothing = NullableRowAddrSet::new(RowAddrTreeMap::new(), RowAddrTreeMap::new());

        for query in [
            SargableQuery::Equals(ScalarValue::from(10)),
            SargableQuery::Equals(ScalarValue::Int32(None)),
            SargableQuery::IsNull(),
            SargableQuery::IsIn(
                ScalarValue::iter_to_array([ScalarValue::from(10), ScalarValue::from(20)]).unwrap(),
            ),
            SargableQuery::Range(Bound::Unbounded, Bound::Unbounded),
        ] {
            for track_nulls in [true, false] {
                assert_eq!(
                    index
                        .search(&query, track_nulls, &NoOpMetricsCollector)
                        .unwrap(),
                    nothing,
                    "query: {query:?}, track_nulls: {track_nulls}"
                );
            }
        }

        assert!(index.all().unwrap().true_rows().is_empty());
        assert_eq!(
            index.calculate_included_frags().unwrap(),
            RoaringBitmap::new()
        );
    }

    #[test]
    fn test_page_matches_from_all_ids_sorts_unsorted_ids() {
        let sorted = PageMatches::from_all_ids(UInt64Array::from(vec![1, 5, 9]))
            .into_row_addr_set()
            .unwrap();
        assert_eq!(
            sorted
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect::<Vec<_>>(),
            vec![1, 5, 9]
        );

        let unsorted = PageMatches::from_all_ids(UInt64Array::from(vec![9, 1, 5, 3]))
            .into_row_addr_set()
            .unwrap();
        assert_eq!(
            unsorted
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect::<Vec<_>>(),
            vec![1, 3, 5, 9]
        );
    }

    fn remap_batch_baseline(batch: &RecordBatch, mapping: &RowAddrRemap) -> RecordBatch {
        let row_ids = batch.column(IDS_COL_IDX).as_primitive::<UInt64Type>();
        let val_idx_and_new_id = row_ids
            .values()
            .iter()
            .enumerate()
            .filter_map(|(idx, old_id)| {
                mapping
                    .get(*old_id)
                    .unwrap_or(Some(*old_id))
                    .map(|new_id| (idx, new_id))
            })
            .collect::<Vec<_>>();
        let new_ids = Arc::new(UInt64Array::from_iter_values(
            val_idx_and_new_id.iter().copied().map(|(_, new_id)| new_id),
        ));
        let new_val_indices = UInt64Array::from_iter_values(
            val_idx_and_new_id
                .into_iter()
                .map(|(val_idx, _)| val_idx as u64),
        );
        let new_vals =
            arrow_select::take::take(batch.column(VALUES_COL_IDX), &new_val_indices, None).unwrap();
        RecordBatch::try_new(batch.schema(), vec![new_vals, new_ids]).unwrap()
    }

    fn assert_remap_parity(batch: RecordBatch, mapping: &RowAddrRemap) -> RecordBatch {
        let expected = remap_batch_baseline(&batch, mapping);
        let actual = FlatIndex::remap_batch(batch, mapping).unwrap();
        assert_eq!(actual.schema(), expected.schema());
        assert_eq!(actual, expected);
        actual
    }

    #[test]
    fn test_remap_batch_edge_cases_and_parity() {
        use arrow_array::{Int64Array, StringArray};
        use arrow_schema::{Field, Schema};

        let i64_schema = Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, DataType::Int64, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ]));
        let utf8_schema = Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, DataType::Utf8, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ]));

        // Empty batch
        let empty_i64 = RecordBatch::try_new(
            i64_schema.clone(),
            vec![
                Arc::new(Int64Array::from(Vec::<Option<i64>>::new())),
                Arc::new(UInt64Array::from(Vec::<u64>::new())),
            ],
        )
        .unwrap();
        let out = assert_remap_parity(empty_i64, &RowAddrRemap::empty());
        assert_eq!(out.num_rows(), 0);

        let i64_batch = RecordBatch::try_new(
            i64_schema,
            vec![
                Arc::new(Int64Array::from(vec![
                    None,
                    Some(10),
                    Some(20),
                    None,
                    Some(40),
                ])),
                Arc::new(UInt64Array::from(vec![100, 101, 102, 103, 104])),
            ],
        )
        .unwrap();
        let utf8_batch = RecordBatch::try_new(
            utf8_schema,
            vec![
                Arc::new(StringArray::from(vec![
                    Some("alpha"),
                    None,
                    Some("gamma"),
                    None,
                    Some("epsilon"),
                ])),
                Arc::new(UInt64Array::from(vec![100, 101, 102, 103, 104])),
            ],
        )
        .unwrap();

        let mappings = [
            // No deletions, unchanged IDs
            RowAddrRemap::empty(),
            // No deletions, all IDs remapped
            RowAddrRemap::direct(
                [
                    (100, Some(200)),
                    (101, Some(201)),
                    (102, Some(202)),
                    (103, Some(203)),
                    (104, Some(204)),
                ]
                .into_iter()
                .collect(),
            ),
            // Delete beginning
            RowAddrRemap::direct([(100, None), (102, Some(302))].into_iter().collect()),
            // Delete middle
            RowAddrRemap::direct([(102, None)].into_iter().collect()),
            // Delete end
            RowAddrRemap::direct([(104, None), (100, Some(300))].into_iter().collect()),
            // All deleted
            RowAddrRemap::direct((100u64..=104).map(|id| (id, None)).collect()),
        ];

        for (i, mapping) in mappings.iter().enumerate() {
            let i64_out = assert_remap_parity(i64_batch.clone(), mapping);
            let utf8_out = assert_remap_parity(utf8_batch.clone(), mapping);
            if i == 0 || i == 1 {
                // Zero-copy values reuse when no rows are deleted
                assert!(Arc::ptr_eq(
                    i64_out.column(VALUES_COL_IDX),
                    i64_batch.column(VALUES_COL_IDX)
                ));
                assert!(Arc::ptr_eq(
                    utf8_out.column(VALUES_COL_IDX),
                    utf8_batch.column(VALUES_COL_IDX)
                ));
                assert!(!Arc::ptr_eq(
                    i64_out.column(IDS_COL_IDX),
                    i64_batch.column(IDS_COL_IDX)
                ));
            }
        }

        // Verify nullable row_ids with nulls matches baseline (non-null output ids)
        let nullable_ids_schema = Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, DataType::Int64, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, true),
        ]));
        let nullable_ids_batch = RecordBatch::try_new(
            nullable_ids_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(UInt64Array::from(vec![Some(10), None])),
            ],
        )
        .unwrap();
        let out = assert_remap_parity(nullable_ids_batch, &RowAddrRemap::empty());
        assert_eq!(out.column(IDS_COL_IDX).null_count(), 0);
    }

    #[tokio::test]
    async fn test_remap_batch_with_sync_vs_batch_parity_and_chunking() {
        use arrow_array::Int64Array;
        use arrow_schema::{Field, Schema};
        use lance_index_core::remapping::BatchRowIdRemapper;
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct RecordingBatchRemapper {
            mapping: HashMap<u64, Option<u64>>,
            max_chunk_seen: AtomicUsize,
            call_count: AtomicUsize,
            corrupt_len: bool,
        }

        #[async_trait::async_trait]
        impl BatchRowIdRemapper for RecordingBatchRemapper {
            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.call_count.fetch_add(1, Ordering::Relaxed);
                self.max_chunk_seen
                    .fetch_max(row_ids.len(), Ordering::Relaxed);
                if self.corrupt_len {
                    return Ok(Vec::new());
                }
                Ok(row_ids
                    .iter()
                    .map(|id| self.mapping.get(id).copied().unwrap_or(Some(*id)))
                    .collect())
            }
        }

        // > 65,536 rows to exercise `RowAddrTranslatorRef::remap_row_addrs` chunking.
        const N: usize = 70_000;
        let schema = Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, DataType::Int64, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ]));
        let values = Arc::new(Int64Array::from_iter(
            (0..N).map(|i| if i % 11 == 0 { None } else { Some(i as i64) }),
        ));
        let ids = Arc::new(UInt64Array::from_iter_values(
            (0..N).map(|i| ((i as u64 % 3) << 32) | (i as u64)),
        ));
        let batch = RecordBatch::try_new(schema.clone(), vec![values, ids]).unwrap();

        let mut map = HashMap::new();
        for i in 0..N {
            let old = ((i as u64 % 3) << 32) | (i as u64);
            match i % 5 {
                0 => {
                    map.insert(old, None);
                }
                1 => {
                    map.insert(old, Some((9u64 << 32) | (i as u64)));
                }
                _ => {}
            }
        }

        let sync_t = RowAddrTranslator::sync(RowAddrRemap::direct(map.clone()));
        let rec = Arc::new(RecordingBatchRemapper {
            mapping: map.clone(),
            max_chunk_seen: AtomicUsize::new(0),
            call_count: AtomicUsize::new(0),
            corrupt_len: false,
        });
        let batch_t = RowAddrTranslator::batch(rec.clone());

        let expected = FlatIndex::remap_batch_with(batch.clone(), &sync_t)
            .await
            .unwrap();
        let actual = FlatIndex::remap_batch_with(batch.clone(), &batch_t)
            .await
            .unwrap();
        assert_eq!(actual, expected);
        assert!(rec.call_count.load(Ordering::Relaxed) >= 2);
        assert!(rec.max_chunk_seen.load(Ordering::Relaxed) <= 64 * 1024);

        // Zero-copy values reuse when no rows are deleted under Batch translator.
        let move_only: HashMap<u64, Option<u64>> = (0..16u64)
            .map(|i| (i, Some((7u64 << 32) | (i + 100))))
            .collect();
        let small = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..16i64)),
                Arc::new(UInt64Array::from_iter_values(0..16u64)),
            ],
        )
        .unwrap();
        let move_batch_t = RowAddrTranslator::batch(Arc::new(RecordingBatchRemapper {
            mapping: move_only.clone(),
            max_chunk_seen: AtomicUsize::new(0),
            call_count: AtomicUsize::new(0),
            corrupt_len: false,
        }));
        let move_sync_t = RowAddrTranslator::sync(RowAddrRemap::direct(move_only));
        let out_b = FlatIndex::remap_batch_with(small.clone(), &move_batch_t)
            .await
            .unwrap();
        let out_s = FlatIndex::remap_batch_with(small.clone(), &move_sync_t)
            .await
            .unwrap();
        assert_eq!(out_b, out_s);
        assert!(Arc::ptr_eq(
            out_b.column(VALUES_COL_IDX),
            small.column(VALUES_COL_IDX)
        ));

        // All-deleted batch under Batch translator.
        let del_all: HashMap<u64, Option<u64>> = (0..16u64).map(|i| (i, None)).collect();
        let del_t = RowAddrTranslator::batch(Arc::new(RecordingBatchRemapper {
            mapping: del_all,
            max_chunk_seen: AtomicUsize::new(0),
            call_count: AtomicUsize::new(0),
            corrupt_len: false,
        }));
        let empty_out = FlatIndex::remap_batch_with(small.clone(), &del_t)
            .await
            .unwrap();
        assert_eq!(empty_out.num_rows(), 0);
        assert_eq!(empty_out.schema(), small.schema());

        // Length mismatch from a buggy BatchRowIdRemapper fails cleanly.
        let bad_t = RowAddrTranslator::batch(Arc::new(RecordingBatchRemapper {
            mapping: HashMap::new(),
            max_chunk_seen: AtomicUsize::new(0),
            call_count: AtomicUsize::new(0),
            corrupt_len: true,
        }));
        let err = FlatIndex::remap_batch_with(small, &bad_t)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("returned 0 results for 16 inputs"));
    }
}
