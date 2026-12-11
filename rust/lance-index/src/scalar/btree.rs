// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arc_swap::ArcSwapOption;
use lance_core::utils::row_addr_remap::RowAddrRemap;
pub use lance_datafusion::OrderableScalarValue;
use lance_index_core::remapping::RowAddrTranslator;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_record_batch_async};
use lance_index_core::scalar::OrderedScalarIndex;
use std::{
    any::Any,
    cmp::Ordering,
    collections::HashMap,
    fmt::{Debug, Display},
    ops::Bound,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
};

use super::{
    AnyQuery, BuiltinIndexType, IndexFile, IndexReader, IndexStore, IndexWriter, LOOKUP_BATCH_SIZE,
    MetricsCollector, OldIndexDataFilter, SargableQuery, ScalarIndex, ScalarIndexParams,
    SearchOptions, SearchResult, compute_next_prefix, lookup_batch,
};
use crate::cache_pb::{BTreeIndexHeader, RangeToFile};
use crate::scalar::registry::TrainingCriteria;
use crate::{Index, IndexType};
use crate::{
    pbold,
    scalar::btree::flat::{FlatIndex, PageMatches, PreparedPageQuery},
};
use crate::{
    progress::{IndexBuildProgress, noop_progress, stage_until_first_batch},
    scalar::{
        CreatedIndex, RowIdRemapper, UpdateCriteria,
        expression::{SargableQueryParser, ScalarQueryParser},
        registry::{
            BasicTrainer, IndexOrderingCapability, QueryDomain, ScalarIndexLoad, ScalarIndexPlugin,
            TrainingOrdering, TrainingRequest, VALUE_COLUMN_NAME, single_flight_open,
        },
    },
};
use arrow::compute::cast;
use arrow_arith::numeric::add;
use arrow_array::{
    Array, ArrayAccessor, ArrayRef, ArrowNativeTypeOp, PrimitiveArray, RecordBatch, UInt32Array,
    UInt64Array,
    cast::AsArray,
    new_empty_array,
    types::{
        ArrowPrimitiveType, Decimal128Type, Decimal256Type, Float16Type, Float32Type, Float64Type,
        Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_ord::ord::make_comparator;
use arrow_schema::{DataType, Field, IntervalUnit, Schema, SortOptions};
use datafusion_common::hash_utils::{RandomState, with_hashes};
use datafusion_common::utils::normalize_float_zero;
use datafusion_common::{DFSchema, DataFusionError, ScalarValue};
use datafusion_physical_expr::{PhysicalExpr, PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::{
    ExecutionPlan, SendableRecordBatchStream,
    sorts::sort_preserving_merge::SortPreservingMergeExec, stream::RecordBatchStreamAdapter,
    union::UnionExec,
};
use futures::{Stream, StreamExt, TryStreamExt, stream, stream::BoxStream};
use hashbrown::{HashTable, hash_table::Entry};
use lance_core::cache::CacheLoadOrigin;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{
    Error, ROW_ADDR, Result,
    cache::{
        CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
        KeyBuilder, LanceCache, PreparedCacheKey, WeakLanceCache,
    },
    error::LanceOptionExt,
    utils::{
        tokio::{get_num_compute_intensive_cpus, spawn_cpu},
        tracing::{IO_TYPE_LOAD_SCALAR_PART, TRACE_IO_EVENTS},
    },
};
use lance_datafusion_exec::{
    chunker::chunk_concat_stream,
    exec::{LanceExecutionOptions, OneShotExec, execute_plan},
};
use lance_derive::async_trait;
use lance_select::NullableRowAddrSet;
use log::{debug, warn};
use object_store::Error as ObjectStoreError;
use rangemap::RangeInclusiveMap;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize, Serializer};
use tracing::{info, instrument};

pub mod arrow_row;
mod flat;
pub mod key;
mod lookup;
mod matching;
mod merge;
mod ordered;
mod page_reader;
mod result_cache;
mod sorted_col;
#[cfg(test)]
mod three_vl_tests;

use lookup::LookupPage;
use page_reader::LazyIndexReader;
use result_cache::{CachedResult, MIN_MATCHED_PAGES, QueryResultKey, ResultCacheState};

pub const BTREE_LOOKUP_NAME: &str = "page_lookup.lance";
/// The first column of [`BTREE_LOOKUP_NAME`]: each page's minimum key. Its type
/// is the type every key in the index is stored as, which is what
/// [`BTreeIndex::load`] and [`BTreeIndexPlugin::recover_query_domain`] both read
/// the key type from.
const BTREE_LOOKUP_MIN_COLUMN: &str = "min";
const BTREE_PAGES_NAME: &str = "page_data.lance";

/// Floor for a merge source's share: one storage page, so a source fetches a whole page
/// rather than trickling. Throughput only — the scheduler admits a pending request whenever
/// nothing of lower priority is in flight, so a source progresses at any budget.
const MERGE_MIN_BYTES_PER_SOURCE: u64 = 32 * 1024 * 1024;
pub const DEFAULT_BTREE_BATCH_SIZE: u64 = 4096;
const BATCH_SIZE_META_KEY: &str = "batch_size";
const DEFAULT_RANGE_PARTITIONED: bool = false;
const RANGE_PARTITIONED_META_KEY: &str = "range_partitioned";
const PAGE_NUM_PER_RANGE_PARTITION_META_KEY: &str = "page_num_per_range_partition";
/// BTree index format version 0: the `ids` column stores row ids (`_rowid`).
///
/// A row id and a row address are the same value on a dataset that does not
/// use stable row ids, so a freshly built index is still labeled this
/// version there even though training always scans addresses -- see
/// `build_scalar_index`'s BTree-specific override of the trained version.
/// That keeps a user who never turns on stable row ids from seeing any
/// forward-compatibility impact from the row-address-domain migration: old
/// builds already understand this version.
pub const BTREE_ROW_ID_DOMAIN_VERSION: u32 = 0;
/// BTree index format version 1: the `ids` column stores physical row
/// addresses (`_rowaddr`).
///
/// The older version (0) stored row ids (`_rowid`).
pub const BTREE_ROW_ADDR_DOMAIN_VERSION: u32 = 1;
/// The latest index format version (mainly used in tests that don't want to target
/// a specific version)
pub const BTREE_INDEX_VERSION: u32 = BTREE_ROW_ADDR_DOMAIN_VERSION;
pub(crate) const BTREE_VALUES_COLUMN: &str = "values";
pub(crate) const BTREE_IDS_COLUMN: &str = "ids";

fn checked_batch_size(batch_size: u64) -> std::result::Result<usize, String> {
    if batch_size == 0 {
        return Err("BTree batch_size must be greater than zero, got 0".to_string());
    }
    usize::try_from(batch_size)
        .map_err(|_| format!("BTree batch_size {batch_size} does not fit in usize"))
}

fn parse_batch_size(metadata: &HashMap<String, String>, source: &str) -> Result<u64> {
    let Some(raw_batch_size) = metadata.get(BATCH_SIZE_META_KEY) else {
        return Ok(DEFAULT_BTREE_BATCH_SIZE);
    };
    let batch_size = raw_batch_size.parse::<u64>().map_err(|error| {
        Error::corrupt_file_named(
            source,
            format!("invalid BTree batch_size metadata {raw_batch_size:?}: {error}"),
        )
    })?;
    checked_batch_size(batch_size)
        .map(|_| batch_size)
        .map_err(|error| Error::corrupt_file_named(source, error))
}

/// Returns the first index `i` in `[lo, hi)` for which `pred(i)` is `false`.
///
/// `pred` must be `true` for a (possibly empty) prefix of the range and `false`
/// for the rest, i.e. the range is partitioned by `pred`.
fn partition_point(lo: usize, hi: usize, mut pred: impl FnMut(usize) -> bool) -> usize {
    let mut lo = lo;
    let mut hi = hi;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Builds a comparator over two array accessors of the same `Ord` item type,
/// matching arrow's NULLs-first ascending order (`null < non-null`, `null == null`).
///
/// Unlike [`make_comparator`], the returned closure is generic (not boxed), so the
/// element comparison inlines into the scan instead of dispatching through a vtable
/// on every call.
fn accessor_cmp<'a, T, L, R>(left: L, right: R) -> impl Fn(usize, usize) -> Ordering + 'a
where
    T: Ord,
    L: ArrayAccessor<Item = T> + 'a,
    R: ArrayAccessor<Item = T> + 'a,
{
    move |i, j| match (left.is_null(i), right.is_null(j)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => left.value(i).cmp(&right.value(j)),
    }
}

/// Views `arr` as `PrimitiveArray<K>` for comparison. Zero-copy (shared buffers)
/// when `arr` already has type `K`; otherwise — a logical type whose physical
/// storage is `K::Native`, e.g. `Date32`/`Time32` over `i32` or `Timestamp`/
/// `Duration` over `i64` — the array data is relabeled to `K` without copying the
/// values, so all such logical types share one comparison path.
fn reinterpret_primitive<K: ArrowPrimitiveType>(arr: &dyn Array) -> Result<PrimitiveArray<K>> {
    if let Some(arr) = arr.as_primitive_opt::<K>() {
        return Ok(arr.clone());
    }
    let data = arr
        .to_data()
        .into_builder()
        .data_type(K::DATA_TYPE)
        .build()
        .map_err(|e| {
            Error::internal(format!(
                "failed to reinterpret {} as {}: {e}",
                arr.data_type(),
                K::DATA_TYPE
            ))
        })?;
    Ok(PrimitiveArray::<K>::from(data))
}

/// Timezone labels and decimal precision do not change the number represented by
/// a stored epoch count or unscaled integer, provided their unit or scale agrees.
fn comparable_key_types(left: &DataType, right: &DataType) -> bool {
    use DataType::*;
    match (left, right) {
        (Timestamp(a, _), Timestamp(b, _)) => a == b,
        (Decimal32(_, a), Decimal32(_, b))
        | (Decimal64(_, a), Decimal64(_, b))
        | (Decimal128(_, a), Decimal128(_, b))
        | (Decimal256(_, a), Decimal256(_, b)) => a == b,
        (Dictionary(lk, lv), Dictionary(rk, rv)) => lk == rk && comparable_key_types(lv, rv),
        (RunEndEncoded(lk, lv), RunEndEncoded(rk, rv)) => {
            lk.data_type() == rk.data_type() && comparable_key_types(lv.data_type(), rv.data_type())
        }
        _ => left == right,
    }
}

/// Like [`accessor_cmp`] but for primitive columns, comparing native values with
/// [`ArrowNativeTypeOp::compare`] (total order, so floats match arrow's NaN-last
/// `make_comparator` ordering).
fn primitive_cmp<'a, T>(
    left: &'a PrimitiveArray<T>,
    right: &'a PrimitiveArray<T>,
) -> impl Fn(usize, usize) -> Ordering + 'a
where
    T: ArrowPrimitiveType,
{
    move |i, j| match (left.is_null(i), right.is_null(j)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => left.value(i).compare(right.value(j)),
    }
}

/// Comparator for floating-point page bounds. DataFusion normalizes `-0.0` to
/// `+0.0` before comparison, so the page search must use the same equality.
fn primitive_float_cmp<'a, T>(
    left: &'a PrimitiveArray<T>,
    right: &'a PrimitiveArray<T>,
) -> impl Fn(usize, usize) -> Ordering + 'a
where
    T: ArrowPrimitiveType,
{
    let canonical = |value: T::Native| {
        if value.is_zero() {
            T::Native::ZERO
        } else {
            value
        }
    };
    move |i, j| match (left.is_null(i), right.is_null(j)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => canonical(left.value(i)).compare(canonical(right.value(j))),
    }
}

#[derive(Debug, Default)]
struct NullPageSet(RoaringBitmap);

impl DeepSizeOf for NullPageSet {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.0.serialized_size()
    }
}

/// Searches the `page_lookup.lance` batch for pages whose value ranges can
/// match a query. The directory is normally sorted by `min` with NULLs first
/// and non-overlapping `max[i-1] <= min[i]`; legacy or range-partitioned
/// directories that violate that order automatically fall back to linear scan.
#[derive(Debug, DeepSizeOf)]
pub struct BTreeLookup {
    /// One row per page (`min | max | null_count | page_idx`).
    batch: RecordBatch,
    /// Pages with at least one null value (does not include `all_null_pages`).
    null_pages: Vec<u32>,
    /// Pages that are proven entirely null (`min IS NULL AND max IS NULL`).
    all_null_pages: Vec<u32>,
    /// Bitmap membership index over `null_pages ∪ all_null_pages`.
    null_page_set: NullPageSet,
    /// Index of the first non-all-null row. Entirely-null pages normally sort to
    /// the front (NULLs first) and are skipped when searching value ranges.
    search_start: usize,
    /// True iff all-null pages strictly precede `search_start`, no row has
    /// `!min.is_null && max.is_null`, at most one partial-null page appears at
    /// `search_start`, every value page satisfies `min <= max`, and every
    /// adjacent value page pair satisfies `max[i-1] <= min[i]`.
    is_directory_ordered: bool,
    /// True iff row `i` has `page_idx == i as u32` for every row in the lookup batch.
    has_consecutive_page_numbers: bool,
    page_order: ordered::PageOrderVerdict,
}

impl PartialEq for BTreeLookup {
    fn eq(&self, other: &Self) -> bool {
        self.batch == other.batch
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Matches {
    Some(u32),
    All(u32),
    /// Every row on the page evaluates to SQL `UNKNOWN` (NULL) with zero `TRUE` rows.
    AllUnknown(u32),
}

fn dedup_matches(pages: &mut Vec<Matches>) {
    let rank = |m: Matches| match m {
        Matches::All(_) => 0u8,
        Matches::Some(_) => 1u8,
        Matches::AllUnknown(_) => 2u8,
    };
    pages.sort_unstable_by_key(|m| (m.page_id(), rank(*m)));
    pages.dedup_by_key(|m| m.page_id());
}

trait PageQuery: Copy + Send + Sync + 'static {
    fn page_id(&self) -> u32;
}

impl PageQuery for Matches {
    fn page_id(&self) -> u32 {
        match self {
            Self::Some(page_id) => *page_id,
            Self::All(page_id) => *page_id,
            Self::AllUnknown(page_id) => *page_id,
        }
    }
}

impl PageQuery for LookupPage {
    fn page_id(&self) -> u32 {
        self.page_id
    }
}

impl BTreeLookup {
    /// Build a lookup over the `page_lookup.lance` batch. The batch is retained as
    /// the source of truth; only the small null-page index lists are precomputed.
    fn try_new(batch: RecordBatch) -> Result<Self> {
        let mut null_pages = Vec::new();
        let mut all_null_pages = Vec::new();
        let mut null_page_set = RoaringBitmap::new();
        let num_rows = batch.num_rows();
        let mut search_start = num_rows;
        let mut is_directory_ordered = true;
        let mut has_consecutive_page_numbers = true;

        if num_rows > 0 {
            let mins = batch.column(0);
            let maxs = batch.column(1);
            let min_nulls = mins.logical_nulls();
            let max_nulls = maxs.logical_nulls();
            let null_counts = batch
                .column(2)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| Error::internal("BTree lookup null_count column must be UInt32"))?;
            let page_numbers = batch
                .column(3)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| Error::internal("BTree lookup page_idx column must be UInt32"))?;

            for idx in 0..num_rows {
                let page_number = page_numbers.values()[idx];
                if page_number as usize != idx {
                    has_consecutive_page_numbers = false;
                }
                let min_is_null = min_nulls.as_ref().is_some_and(|n| n.is_null(idx));
                let max_is_null = max_nulls.as_ref().is_some_and(|n| n.is_null(idx));
                // Only pages with BOTH `min` and `max` NULL are proven all-null.
                // Legacy mixed pages like `[8, 9, NULL, NULL]` record `min = 8, max = NULL`
                // and must remain searchable as `null_pages` / `Matches::Some`.
                if min_is_null && max_is_null {
                    all_null_pages.push(page_number);
                    null_page_set.insert(page_number);
                    if search_start < num_rows {
                        is_directory_ordered = false;
                    }
                    continue;
                }
                if search_start == num_rows {
                    search_start = idx;
                }
                if max_is_null {
                    null_pages.push(page_number);
                    null_page_set.insert(page_number);
                    is_directory_ordered = false;
                    continue;
                }
                if min_is_null && idx > search_start {
                    is_directory_ordered = false;
                }
                if null_counts.values()[idx] > 0 || min_is_null {
                    null_pages.push(page_number);
                    null_page_set.insert(page_number);
                }
            }

            if is_directory_ordered && search_start < num_rows {
                let opts = SortOptions {
                    descending: false,
                    nulls_first: true,
                };
                let cmp_min_max = make_comparator(mins.as_ref(), maxs.as_ref(), opts)?;
                let cmp_max_min = make_comparator(maxs.as_ref(), mins.as_ref(), opts)?;
                for idx in search_start..num_rows {
                    let min_is_null = min_nulls.as_ref().is_some_and(|n| n.is_null(idx));
                    if !min_is_null && cmp_min_max(idx, idx) == Ordering::Greater {
                        is_directory_ordered = false;
                        break;
                    }
                    if idx > search_start && cmp_max_min(idx - 1, idx) == Ordering::Greater {
                        is_directory_ordered = false;
                        break;
                    }
                }
            }
        } else {
            search_start = 0;
        }

        Ok(Self {
            batch,
            null_pages,
            all_null_pages,
            null_page_set: NullPageSet(null_page_set),
            search_start,
            is_directory_ordered,
            has_consecutive_page_numbers,
            page_order: Default::default(),
        })
    }

    fn has_any_nulls(&self) -> bool {
        !self.null_page_set.0.is_empty()
    }

    fn page_has_no_nulls(&self, page_id: u32) -> bool {
        !self.null_page_set.0.contains(page_id)
    }

    fn all_page_ids(&self) -> Result<Vec<u32>> {
        let mut ids = self.page_numbers()?.values().to_vec();
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    fn non_all_null_page_ids(&self) -> Result<Vec<u32>> {
        let mins = self.batch.column(0);
        let maxs = self.batch.column(1);
        let min_nulls = mins.logical_nulls();
        let max_nulls = maxs.logical_nulls();
        let page_numbers = self.page_numbers()?.values();
        let mut ids = Vec::with_capacity(self.batch.num_rows());
        for (idx, &page_id) in page_numbers.iter().enumerate() {
            let min_is_null = min_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            let max_is_null = max_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            if !(min_is_null && max_is_null) {
                ids.push(page_id);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    fn value_bounds(&self) -> Result<(Option<ScalarValue>, Option<ScalarValue>)> {
        let num_pages = self.batch.num_rows();
        if self.search_start >= num_pages {
            return Ok((None, None));
        }
        let mins = self.batch.column(0);
        let maxs = self.batch.column(1);
        if self.is_directory_ordered {
            // Value pages are sorted by minimum, with all-null pages first.
            return Ok((
                Some(ScalarValue::try_from_array(mins, self.search_start)?),
                Some(ScalarValue::try_from_array(maxs, num_pages - 1)?),
            ));
        }

        // Unordered, overlapping, or legacy mixed directory: aggregate provable
        // bounds across all non-all-null pages and return `None` whenever any page
        // leaves a bound unprovable (null min/max or inverted min > max).
        let min_nulls = mins.logical_nulls();
        let max_nulls = maxs.logical_nulls();
        let opts = SortOptions {
            descending: false,
            nulls_first: true,
        };
        let cmp_min = make_comparator(mins.as_ref(), mins.as_ref(), opts)?;
        let cmp_max = make_comparator(maxs.as_ref(), maxs.as_ref(), opts)?;
        let cmp_min_max = make_comparator(mins.as_ref(), maxs.as_ref(), opts)?;
        let mut best_min: Option<usize> = None;
        let mut best_max: Option<usize> = None;
        let mut min_unprovable = false;
        let mut max_unprovable = false;
        for idx in 0..num_pages {
            let min_is_null = min_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            let max_is_null = max_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            if min_is_null && max_is_null {
                continue;
            }
            if !min_is_null && !max_is_null && cmp_min_max(idx, idx) == Ordering::Greater {
                min_unprovable = true;
                max_unprovable = true;
                break;
            }
            if min_is_null {
                min_unprovable = true;
            } else if !min_unprovable
                && best_min.is_none_or(|cur| cmp_min(idx, cur) == Ordering::Less)
            {
                best_min = Some(idx);
            }
            if max_is_null {
                max_unprovable = true;
            } else if !max_unprovable
                && best_max.is_none_or(|cur| cmp_max(idx, cur) == Ordering::Greater)
            {
                best_max = Some(idx);
            }
        }
        let min = if min_unprovable {
            None
        } else {
            best_min
                .map(|idx| ScalarValue::try_from_array(mins, idx))
                .transpose()?
        };
        let max = if max_unprovable {
            None
        } else {
            best_max
                .map(|idx| ScalarValue::try_from_array(maxs, idx))
                .transpose()?
        };
        Ok((min, max))
    }

    fn page_numbers(&self) -> Result<&UInt32Array> {
        self.batch
            .column(3)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Error::internal("BTree lookup page_idx column must be UInt32"))
    }

    // All pages that could have a value equal to val
    fn pages_eq(&self, query: &OrderableScalarValue) -> Result<Vec<Matches>> {
        if query.0.is_null() {
            return Ok(self.pages_null());
        }
        let mins = self.batch.column(0).as_ref();
        let maxs = self.batch.column(1).as_ref();
        let page_ids = self.page_numbers()?.values();
        if self.is_directory_ordered
            && let Some(matches) =
                sorted_col::pages_eq_sorted(mins, maxs, page_ids, self.search_start, &query.0)
        {
            return Ok(matches);
        }
        let query_arr = query.0.to_array_of_size(1)?;
        self.candidate_matches_for_values(query_arr.as_ref())
    }

    // All pages that could have a value equal to one of the values
    fn pages_in(&self, values: &dyn Array) -> Result<Vec<Matches>> {
        let mut pages = self.candidate_matches_for_values(values)?;
        if values.logical_null_count() > 0 {
            pages.extend(
                self.pages_null()
                    .into_iter()
                    .map(|page| Matches::Some(page.page_id())),
            );
            dedup_matches(&mut pages);
        }
        Ok(pages)
    }

    fn candidate_pages_for_values(&self, query: &dyn Array) -> Result<Vec<u32>> {
        Ok(self
            .candidate_matches_for_values(query)?
            .into_iter()
            .map(|m| m.page_id())
            .collect())
    }

    fn candidate_matches_for_values(&self, query: &dyn Array) -> Result<Vec<Matches>> {
        let num_rows = self.batch.num_rows();
        if self.search_start >= num_rows || query.logical_null_count() == query.len() {
            return Ok(vec![]);
        }

        let mins = self.batch.column(0).as_ref();
        let maxs = self.batch.column(1).as_ref();
        if !comparable_key_types(query.data_type(), mins.data_type()) {
            return Err(Error::invalid_input(format!(
                "BTree query values have type {} but page bounds have type {}",
                query.data_type(),
                mins.data_type()
            )));
        }
        let page_ids = self.page_numbers()?.values();

        use DataType::*;
        match query.data_type() {
            Int8 => self.scan_native::<Int8Type>(mins, maxs, query, page_ids),
            Int16 => self.scan_native::<Int16Type>(mins, maxs, query, page_ids),
            Int32 | Date32 | Time32(_) | Decimal32(_, _) | Interval(IntervalUnit::YearMonth) => {
                self.scan_native::<Int32Type>(mins, maxs, query, page_ids)
            }
            Int64 | Date64 | Time64(_) | Timestamp(_, _) | Duration(_) | Decimal64(_, _) => {
                self.scan_native::<Int64Type>(mins, maxs, query, page_ids)
            }
            UInt8 => self.scan_native::<UInt8Type>(mins, maxs, query, page_ids),
            UInt16 => self.scan_native::<UInt16Type>(mins, maxs, query, page_ids),
            UInt32 => self.scan_native::<UInt32Type>(mins, maxs, query, page_ids),
            UInt64 => self.scan_native::<UInt64Type>(mins, maxs, query, page_ids),
            Float16 => self.scan_float::<Float16Type>(mins, maxs, query, page_ids),
            Float32 => self.scan_float::<Float32Type>(mins, maxs, query, page_ids),
            Float64 => self.scan_float::<Float64Type>(mins, maxs, query, page_ids),
            Decimal128(_, _) => self.scan_native::<Decimal128Type>(mins, maxs, query, page_ids),
            Decimal256(_, _) => self.scan_native::<Decimal256Type>(mins, maxs, query, page_ids),
            Utf8 => Ok(self.scan_accessor(
                mins.as_string::<i32>(),
                maxs.as_string::<i32>(),
                query.as_string::<i32>(),
                page_ids,
            )),
            LargeUtf8 => Ok(self.scan_accessor(
                mins.as_string::<i64>(),
                maxs.as_string::<i64>(),
                query.as_string::<i64>(),
                page_ids,
            )),
            Binary => Ok(self.scan_accessor(
                mins.as_binary::<i32>(),
                maxs.as_binary::<i32>(),
                query.as_binary::<i32>(),
                page_ids,
            )),
            LargeBinary => Ok(self.scan_accessor(
                mins.as_binary::<i64>(),
                maxs.as_binary::<i64>(),
                query.as_binary::<i64>(),
                page_ids,
            )),
            FixedSizeBinary(_) => Ok(self.scan_accessor(
                mins.as_fixed_size_binary(),
                maxs.as_fixed_size_binary(),
                query.as_fixed_size_binary(),
                page_ids,
            )),
            _ => self.scan_fallback(mins, maxs, query, page_ids),
        }
    }

    fn scan_native<K: ArrowPrimitiveType>(
        &self,
        mins: &dyn Array,
        maxs: &dyn Array,
        query: &dyn Array,
        page_ids: &[u32],
    ) -> Result<Vec<Matches>> {
        let mins = reinterpret_primitive::<K>(mins)?;
        let maxs = reinterpret_primitive::<K>(maxs)?;
        let query = reinterpret_primitive::<K>(query)?;
        Ok(self.scan_equality_pages(
            &query,
            page_ids,
            true,
            |idx| mins.is_null(idx),
            |idx| maxs.is_null(idx),
            primitive_cmp(&mins, &query),
            primitive_cmp(&maxs, &query),
            primitive_cmp(&mins, &mins),
        ))
    }

    fn scan_float<K: ArrowPrimitiveType>(
        &self,
        mins: &dyn Array,
        maxs: &dyn Array,
        query: &dyn Array,
        page_ids: &[u32],
    ) -> Result<Vec<Matches>> {
        let mins = reinterpret_primitive::<K>(mins)?;
        let maxs = reinterpret_primitive::<K>(maxs)?;
        let query = reinterpret_primitive::<K>(query)?;
        Ok(self.scan_equality_pages(
            &query,
            page_ids,
            false,
            |idx| mins.is_null(idx),
            |idx| maxs.is_null(idx),
            primitive_float_cmp(&mins, &query),
            primitive_float_cmp(&maxs, &query),
            primitive_float_cmp(&mins, &mins),
        ))
    }

    fn scan_accessor<T, A>(&self, mins: A, maxs: A, query: A, page_ids: &[u32]) -> Vec<Matches>
    where
        T: Ord,
        A: ArrayAccessor<Item = T> + Copy,
    {
        self.scan_equality_pages(
            &query,
            page_ids,
            true,
            |idx| mins.is_null(idx),
            |idx| maxs.is_null(idx),
            accessor_cmp(mins, query),
            accessor_cmp(maxs, query),
            accessor_cmp(mins, mins),
        )
    }

    fn scan_fallback(
        &self,
        mins: &dyn Array,
        maxs: &dyn Array,
        query: &dyn Array,
        page_ids: &[u32],
    ) -> Result<Vec<Matches>> {
        let opts = SortOptions {
            descending: false,
            nulls_first: true,
        };
        let cmp_min = make_comparator(mins, query, opts)?;
        let cmp_max = make_comparator(maxs, query, opts)?;
        let cmp_min_min = make_comparator(mins, mins, opts)?;
        let min_nulls = mins.logical_nulls();
        let max_nulls = maxs.logical_nulls();
        Ok(self.scan_equality_pages(
            query,
            page_ids,
            true,
            |idx| min_nulls.as_ref().is_some_and(|n| n.is_null(idx)),
            |idx| max_nulls.as_ref().is_some_and(|n| n.is_null(idx)),
            cmp_min,
            cmp_max,
            cmp_min_min,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_equality_pages(
        &self,
        query: &dyn Array,
        page_ids: &[u32],
        allow_all: bool,
        min_is_null: impl Fn(usize) -> bool,
        max_is_null: impl Fn(usize) -> bool,
        cmp_min: impl Fn(usize, usize) -> Ordering,
        cmp_max: impl Fn(usize, usize) -> Ordering,
        cmp_min_min: impl Fn(usize, usize) -> Ordering,
    ) -> Vec<Matches> {
        let num_rows = self.batch.num_rows();
        let mut pages = Vec::with_capacity(query.len().min(num_rows));
        let nulls = query.logical_nulls();
        if !self.is_directory_ordered {
            // Unordered, overlapping, or legacy `min != NULL, max == NULL` directory:
            // iterate page-first so temporary matches are bounded by O(num_rows) even
            // for large IN lists, and short-circuit each page on its highest match tier.
            for (idx, &page_id) in page_ids.iter().enumerate() {
                let min_null = min_is_null(idx);
                let max_null = max_is_null(idx);
                if min_null && max_null {
                    continue;
                }
                if max_null {
                    pages.push(Matches::Some(page_id));
                    continue;
                }
                if min_null {
                    for j in 0..query.len() {
                        if nulls.as_ref().is_some_and(|nulls| nulls.is_null(j)) {
                            continue;
                        }
                        if cmp_max(idx, j) != Ordering::Less {
                            pages.push(Matches::Some(page_id));
                            break;
                        }
                    }
                    continue;
                }
                for j in 0..query.len() {
                    if nulls.as_ref().is_some_and(|nulls| nulls.is_null(j)) {
                        continue;
                    }
                    let c_min = cmp_min(idx, j);
                    if c_min == Ordering::Greater {
                        continue;
                    }
                    let c_max = cmp_max(idx, j);
                    if c_max == Ordering::Less {
                        continue;
                    }
                    if allow_all && c_min == Ordering::Equal && c_max == Ordering::Equal {
                        pages.push(Matches::All(page_id));
                    } else {
                        // Since `min <= q[j] <= max` and not (`min == q[j] == max`),
                        // either `!allow_all` or `min < max`, so no other query value
                        // can upgrade this page to `Matches::All`.
                        pages.push(Matches::Some(page_id));
                    }
                    break;
                }
            }
            dedup_matches(&mut pages);
            return pages;
        }

        let compact_threshold = num_rows.saturating_mul(2).max(256);
        for j in 0..query.len() {
            if nulls.as_ref().is_some_and(|nulls| nulls.is_null(j)) {
                continue;
            }
            let p = partition_point(0, num_rows, |i| cmp_min(i, j) == Ordering::Less);
            let start = if p == 0 {
                self.search_start
            } else {
                let anchor = p - 1;
                partition_point(0, p, |i| cmp_min_min(i, anchor) == Ordering::Less)
            }
            .max(self.search_start);

            let end = partition_point(start, num_rows, |i| cmp_min(i, j) != Ordering::Greater);

            let bulk_start = p.max(start);
            for (offset, &page_id) in page_ids[start..bulk_start].iter().enumerate() {
                let idx = start + offset;
                if max_is_null(idx) {
                    continue;
                }
                if cmp_max(idx, j) != Ordering::Less {
                    pages.push(Matches::Some(page_id));
                }
            }
            for (offset, &page_id) in page_ids[bulk_start..end].iter().enumerate() {
                let idx = bulk_start + offset;
                if allow_all && cmp_max(idx, j) == Ordering::Equal {
                    pages.push(Matches::All(page_id));
                } else {
                    pages.push(Matches::Some(page_id));
                }
            }
            if pages.len() >= compact_threshold {
                dedup_matches(&mut pages);
            }
        }

        dedup_matches(&mut pages);
        pages
    }

    // All pages that could have a value in the range
    fn pages_between(
        &self,
        range: (Bound<&OrderableScalarValue>, Bound<&OrderableScalarValue>),
    ) -> Result<Vec<Matches>> {
        let num_rows = self.batch.num_rows();
        if self.search_start >= num_rows {
            return Ok(vec![]);
        }

        let mins = self.batch.column(0).as_ref();
        let maxs = self.batch.column(1).as_ref();
        let page_numbers = self.page_numbers()?;

        let lower_scalar = match range.0 {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(v) => Bound::Included(&v.0),
            Bound::Excluded(v) => Bound::Excluded(&v.0),
        };
        let upper_scalar = match range.1 {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(v) => Bound::Included(&v.0),
            Bound::Excluded(v) => Bound::Excluded(&v.0),
        };
        if self.is_directory_ordered
            && let Some(matches) = sorted_col::pages_between_sorted(
                mins,
                maxs,
                page_numbers.values(),
                self.search_start,
                lower_scalar,
                upper_scalar,
            )
        {
            return Ok(matches);
        }

        // The batch is sorted ascending by `min` with NULLs first; compare bounds
        // the same way so the binary searches and the null `min` of a straddling
        // page are handled consistently.
        let opts = SortOptions {
            descending: false,
            nulls_first: true,
        };
        // Bounds become 1-row arrays of the column type so arrow's type-dispatched
        // comparator can compare them against the `min`/`max` columns. The bounds
        // of a LIKE prefix on a dictionary column are plain values of the
        // dictionary's value type, so only those are wrapped in the dictionary
        // type of the statistics. Any other mismatched bound is left as is and
        // the comparator rejects it.
        let bound_array = |value: &OrderableScalarValue| -> Result<ArrayRef> {
            let array = value.0.to_array_of_size(1)?;
            match mins.data_type() {
                DataType::Dictionary(_, value_type)
                    if !value.0.is_null() && array.data_type() == value_type.as_ref() =>
                {
                    Ok(cast(&array, mins.data_type())?)
                }
                _ => Ok(array),
            }
        };
        let lower_arr = match range.0 {
            Bound::Unbounded => None,
            Bound::Included(v) | Bound::Excluded(v) => Some(bound_array(v)?),
        };
        let upper_arr = match range.1 {
            Bound::Unbounded => None,
            Bound::Included(v) | Bound::Excluded(v) => Some(bound_array(v)?),
        };

        let (start, end) = if self.is_directory_ordered {
            // Start row: peek a little to the left of the lower bound. A query for 7
            // must still reach a page like [5, 10], so we include every page whose
            // `min` equals the largest `min` strictly less than the lower bound.
            let start = match &lower_arr {
                None => self.search_start,
                Some(lower) => {
                    let cmp = make_comparator(mins, lower.as_ref(), opts)?;
                    // first row with min >= lower
                    let p = partition_point(0, num_rows, |i| cmp(i, 0) == Ordering::Less);
                    if p == 0 {
                        self.search_start
                    } else {
                        // first row sharing the straddling page's `min`
                        let straddle = mins.slice(p - 1, 1);
                        let cmp = make_comparator(mins, straddle.as_ref(), opts)?;
                        partition_point(0, p, |i| cmp(i, 0) == Ordering::Less)
                    }
                }
            }
            .max(self.search_start);

            // End row: pages whose `min` exceeds the upper bound cannot match. The
            // upper bound is treated as inclusive even when the query bound is
            // exclusive, so an [x, x) query still reaches a page whose `min` == x.
            let end = match &upper_arr {
                None => num_rows,
                Some(upper) => {
                    let cmp = make_comparator(mins, upper.as_ref(), opts)?;
                    partition_point(start, num_rows, |i| cmp(i, 0) != Ordering::Greater)
                }
            };
            (start, end)
        } else {
            (0, num_rows)
        };

        if start >= end {
            return Ok(vec![]);
        }

        // Comparators reused across the candidate rows.
        let cmp_max_lower = lower_arr
            .as_ref()
            .map(|l| make_comparator(maxs, l.as_ref(), opts))
            .transpose()?;
        let cmp_min_lower = lower_arr
            .as_ref()
            .map(|l| make_comparator(mins, l.as_ref(), opts))
            .transpose()?;
        let cmp_min_upper = upper_arr
            .as_ref()
            .map(|u| make_comparator(mins, u.as_ref(), opts))
            .transpose()?;
        let cmp_max_upper = upper_arr
            .as_ref()
            .map(|u| make_comparator(maxs, u.as_ref(), opts))
            .transpose()?;

        let min_nulls = mins.logical_nulls();
        let max_nulls = maxs.logical_nulls();
        let mut matches = Vec::new();
        for idx in start..end {
            let min_is_null = min_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            let max_is_null = max_nulls.as_ref().is_some_and(|n| n.is_null(idx));
            // Proven all-null pages are only matched by IS NULL / unbounded-true queries.
            if min_is_null && max_is_null {
                continue;
            }
            let page_number = page_numbers.values()[idx];
            // Legacy mixed page (`min != NULL, max == NULL`): cannot upper-bound values.
            if max_is_null {
                matches.push(Matches::Some(page_number));
                continue;
            }

            // Candidate filter: the page's `max` reaches the lower bound and `min` reaches upper.
            let lower_ok = match (range.0, &cmp_max_lower) {
                (Bound::Unbounded, _) => true,
                (Bound::Included(_), Some(cmp)) => cmp(idx, 0) != Ordering::Less, // max >= lower
                (Bound::Excluded(_), Some(cmp)) => cmp(idx, 0) == Ordering::Greater, // max > lower
                _ => unreachable!("lower bound and its comparator are constructed together"),
            };
            if !lower_ok {
                continue;
            }
            if !min_is_null {
                let upper_ok = match (range.1, &cmp_min_upper) {
                    (Bound::Unbounded, _) => true,
                    (Bound::Included(_), Some(cmp)) => cmp(idx, 0) != Ordering::Greater,
                    (Bound::Excluded(_), Some(cmp)) => cmp(idx, 0) != Ordering::Greater,
                    _ => unreachable!("upper bound and its comparator are constructed together"),
                };
                if !upper_ok {
                    continue;
                }
            }

            // A page with a null `min` straddles the NULL/non-NULL boundary, so it
            // is only ever a partial match.
            if min_is_null {
                matches.push(Matches::Some(page_number));
                continue;
            }

            // Full match requires the page to sit entirely within the query range.
            let lower_full = match (range.0, &cmp_min_lower) {
                (Bound::Unbounded, _) => true,
                (Bound::Included(_), Some(cmp)) => cmp(idx, 0) != Ordering::Less, // min >= lower
                (Bound::Excluded(_), Some(cmp)) => cmp(idx, 0) == Ordering::Greater, // min > lower
                _ => unreachable!("lower bound and its comparator are constructed together"),
            };
            let upper_full = match (range.1, &cmp_max_upper) {
                (Bound::Unbounded, _) => true,
                (Bound::Included(_), Some(cmp)) => cmp(idx, 0) != Ordering::Greater, // max <= upper
                (Bound::Excluded(_), Some(cmp)) => cmp(idx, 0) == Ordering::Less,    // max < upper
                _ => unreachable!("upper bound and its comparator are constructed together"),
            };
            if lower_full && upper_full {
                matches.push(Matches::All(page_number));
            } else {
                matches.push(Matches::Some(page_number));
            }
        }

        if !self.is_directory_ordered {
            dedup_matches(&mut matches);
        }
        Ok(matches)
    }

    fn pages_null(&self) -> Vec<Matches> {
        self.null_pages
            .iter()
            .copied()
            .map(Matches::Some)
            .chain(self.all_null_pages.iter().copied().map(Matches::All))
            .collect()
    }
}

/// Pages read and materialized together per chunk of [`BTreeIndex::evaluate_missing_pages`].
///
/// Loading pages one at a time costs a request per page, which dominates any
/// query whose predicate spans many pages: a range covering most of a column
/// touches one page per `batch_size` values.  Handing a chunk of the missing
/// set to [`IndexReader::read_record_batches`] at once lets the reader merge
/// neighbouring pages into shared requests.
///
/// Reading (and retaining) the *whole* missing set in one call would let peak
/// memory and in-flight I/O scale with the entire predicate, which is
/// unbounded for the billion-row scale `BTreeIndex` targets. Chunking keeps
/// the coalescing benefit within a chunk while capping the working set to a
/// fixed budget - each chunk's serialized pages are turned into cached
/// [`FlatIndex`]es and dropped before the next chunk is read, at the cost of
/// a few more requests than reading everything at once.
const PAGE_PREFETCH_CHUNK_SIZE: usize = 128;

/// A btree index satisfies scalar queries using a b tree
///
/// The upper layers of the btree are expected to be cached and, when unloaded,
/// are stored in a btree structure in memory.  The leaves of the btree are left
/// to be searched by some other kind of index (currently a flat search).
///
/// This strikes a balance between an expensive memory structure containing all
/// of the values and an expensive disk structure that can't be efficiently searched.
///
/// For example, given 1Bi values we can store 256Ki leaves of size 4Ki.  We only
/// need memory space for 256Ki leaves (depends on the data type but usually a few MiB
/// at most) and can narrow our search to 4Ki values.
///
// Cache key implementation for type-safe cache access
#[derive(Debug, Clone, DeepSizeOf)]
pub struct CachedScalarIndex(Arc<dyn ScalarIndex>);

impl CachedScalarIndex {
    pub fn new(index: Arc<dyn ScalarIndex>) -> Self {
        Self(index)
    }

    pub fn into_inner(self) -> Arc<dyn ScalarIndex> {
        self.0
    }
}

#[derive(Debug, Clone)]
pub struct BTreePageKey {
    pub page_number: u32,
}

impl CacheKey for BTreePageKey {
    type ValueType = FlatIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("page-{}", self.page_number).into()
    }

    fn type_name() -> &'static str {
        "BTreePage"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.btree-page-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.page_number);
    }

    fn codec() -> Option<CacheCodec> {
        // Pages are cached as `FlatIndex` values (see `ValueType` above).
        Some(CacheCodec::from_impl::<FlatIndex>())
    }
}

/// Number of prepared page-cache key slots per lazily allocated chunk.
///
/// Chunked allocation keeps point-lookup setup O(1) even on multi-million-page
/// segments while preserving direct slice indexing for repeated page probes.
const PAGE_KEY_CHUNK_SIZE: usize = 256;

/// Maximum number of prepared page-key chunks retained per BTree segment
/// (`64 * 256 = 16,384` pages, ~900 KiB worst case).
///
/// Bounding chunk allocations keeps `BTreeIndexState` cache memory predictable
/// even after a full-index scan over a multi-million-page segment. Lookups
/// hitting unallocated chunks beyond the cap fall back to hashing `BTreePageKey`
/// directly on the stack.
const MAX_PAGE_KEY_CHUNKS: usize = 64;

type PageKeyChunk = Box<[OnceLock<PreparedCacheKey<BTreePageKey>>]>;

#[derive(Debug)]
enum PageKeyLayout {
    /// Page numbers are `0..num_pages`, indexed directly without sorting.
    Consecutive { num_pages: usize },
    /// Non-consecutive or unsorted page numbers (merged or externally built roots).
    Sparse { page_ids: Box<[u32]> },
}

/// Lazily chunked table of prepared [`BTreePageKey`] digests shared across warm opens.
#[derive(Debug)]
struct PageKeySlots {
    layout: PageKeyLayout,
    chunks: Box<[OnceLock<PageKeyChunk>]>,
    allocated_chunks: AtomicUsize,
}

impl PageKeySlots {
    fn from_lookup(page_lookup: &BTreeLookup) -> Result<Self> {
        let (layout, num_pages) = if page_lookup.has_consecutive_page_numbers {
            let num_pages = page_lookup.batch.num_rows();
            (PageKeyLayout::Consecutive { num_pages }, num_pages)
        } else {
            let mut page_ids = page_lookup.page_numbers()?.values().to_vec();
            page_ids.sort_unstable();
            page_ids.dedup();
            let num_pages = page_ids.len();
            (
                PageKeyLayout::Sparse {
                    page_ids: page_ids.into_boxed_slice(),
                },
                num_pages,
            )
        };
        let num_chunks = num_pages.div_ceil(PAGE_KEY_CHUNK_SIZE);
        let chunks = (0..num_chunks).map(|_| OnceLock::new()).collect();
        Ok(Self {
            layout,
            chunks,
            allocated_chunks: AtomicUsize::new(0),
        })
    }

    fn get_or_prepare(
        &self,
        page_number: u32,
        index_cache: &WeakLanceCache,
    ) -> Result<Option<&PreparedCacheKey<BTreePageKey>>> {
        let (position, num_pages) = match &self.layout {
            PageKeyLayout::Consecutive { num_pages } => {
                let position = page_number as usize;
                if position >= *num_pages {
                    return Err(Error::internal(format!(
                        "BTree directory has no page {page_number}"
                    )));
                }
                (position, *num_pages)
            }
            PageKeyLayout::Sparse { page_ids } => {
                let position = page_ids.binary_search(&page_number).map_err(|_| {
                    Error::internal(format!("BTree directory has no page {page_number}"))
                })?;
                (position, page_ids.len())
            }
        };
        let chunk_idx = position / PAGE_KEY_CHUNK_SIZE;
        let slot_idx = position % PAGE_KEY_CHUNK_SIZE;
        let chunk = if let Some(chunk) = self.chunks[chunk_idx].get() {
            chunk
        } else if self
            .allocated_chunks
            .fetch_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |count| {
                (count < MAX_PAGE_KEY_CHUNKS).then_some(count + 1)
            })
            .is_ok()
        {
            let mut initialized = false;
            let chunk = self.chunks[chunk_idx].get_or_init(|| {
                initialized = true;
                let chunk_start = chunk_idx * PAGE_KEY_CHUNK_SIZE;
                let chunk_len = (num_pages - chunk_start).min(PAGE_KEY_CHUNK_SIZE);
                (0..chunk_len).map(|_| OnceLock::new()).collect()
            });
            if !initialized {
                // Another thread initialized this chunk concurrently; release our reservation.
                self.allocated_chunks.fetch_sub(1, AtomicOrdering::Relaxed);
            }
            chunk
        } else if let Some(chunk) = self.chunks[chunk_idx].get() {
            chunk
        } else {
            return Ok(None);
        };
        Ok(Some(chunk[slot_idx].get_or_init(|| {
            index_cache.prepare_key(BTreePageKey { page_number })
        })))
    }

    fn max_deep_size(page_lookup: &BTreeLookup) -> usize {
        let num_pages = page_lookup.batch.num_rows();
        let num_chunks = num_pages.div_ceil(PAGE_KEY_CHUNK_SIZE);
        let max_cached_pages = num_pages.min(MAX_PAGE_KEY_CHUNKS * PAGE_KEY_CHUNK_SIZE);
        let sparse_ids = if page_lookup.has_consecutive_page_numbers {
            0
        } else {
            num_pages * std::mem::size_of::<u32>()
        };
        std::mem::size_of::<OnceLock<Self>>()
            + num_chunks * std::mem::size_of::<OnceLock<PageKeyChunk>>()
            + sparse_ids
            + max_cached_pages * std::mem::size_of::<OnceLock<PreparedCacheKey<BTreePageKey>>>()
    }
}

fn compute_regular_u64_pages(
    page_lookup: &BTreeLookup,
    results_are_row_addresses: bool,
) -> Option<lookup::RegularU64Pages> {
    if results_are_row_addresses && page_lookup.is_directory_ordered {
        lookup::RegularU64Pages::try_new(&page_lookup.batch, page_lookup.search_start)
    } else {
        None
    }
}

/// Reusable remote page-file reader tied to the storage binding that opened it.
///
/// Retained in [`BTreeIndexState`] only for stores whose readers do not pin
/// local file descriptors and that opt into [`IndexStore::is_same_storage_binding`].
/// If storage bindings or credentials rotate, reconstruction detects the mismatch
/// and replaces this entry with a reader bound to the new store.
#[derive(Debug)]
struct CachedPageReader {
    store: Arc<dyn IndexStore>,
    reader: LazyIndexReader,
}

/// The serializable state of a [`BTreeIndex`].
///
/// A `BTreeIndex` holds non-serializable infrastructure (an `IndexStore`, a
/// cache handle, a fragment-reuse index). `BTreeIndexState` captures the data
/// needed to rebuild it—the page lookup, derived lookup metadata, lazy prepared
/// page-key table, and (for remote stores with stable storage bindings) the
/// shared lazy page reader—so warm cache hits do not re-walk lookup rows,
/// reallocate page-key tables, or reopen remote page files.
#[derive(Debug, Clone)]
struct BTreeIndexState {
    page_lookup: Arc<BTreeLookup>,
    result_cache: Arc<ResultCacheState>,
    regular_u64_pages: Option<lookup::RegularU64Pages>,
    page_keys: Arc<OnceLock<PageKeySlots>>,
    cached_page_reader: Arc<ArcSwapOption<CachedPageReader>>,
    batch_size: u64,
    ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
    results_are_row_addresses: bool,
}

impl DeepSizeOf for BTreeIndexState {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `ranges_to_files` is tiny and `RangeInclusiveMap` is not `DeepSizeOf`;
        // precharge the bounded page-key slots so lazy chunk initialization
        // cannot outgrow cache admission.
        let page_keys_size = if context.mark_seen(Arc::as_ptr(&self.page_keys) as usize) {
            PageKeySlots::max_deep_size(&self.page_lookup)
        } else {
            0
        };
        self.page_lookup.deep_size_of_children(context)
            + self.result_cache.deep_size_of_children(context)
            + page_keys_size
    }
}

impl BTreeIndexState {
    fn new(
        page_lookup: Arc<BTreeLookup>,
        batch_size: u64,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        results_are_row_addresses: bool,
    ) -> Self {
        let regular_u64_pages = compute_regular_u64_pages(&page_lookup, results_are_row_addresses);
        Self {
            page_lookup,
            result_cache: Arc::default(),
            regular_u64_pages,
            page_keys: Arc::new(OnceLock::new()),
            cached_page_reader: Arc::new(ArcSwapOption::empty()),
            batch_size,
            ranges_to_files,
            results_are_row_addresses,
        }
    }

    fn can_cache_page_reader(store: &dyn IndexStore) -> bool {
        !store.readers_may_pin_local_files() && store.is_same_storage_binding(store)
    }

    fn page_reader_for_store(&self, store: &Arc<dyn IndexStore>) -> LazyIndexReader {
        if !Self::can_cache_page_reader(store.as_ref()) {
            return LazyIndexReader::new(store.clone(), self.ranges_to_files.clone());
        }
        let current = self.cached_page_reader.load_full();
        if let Some(cached) = current.as_ref()
            && store.is_same_storage_binding(cached.store.as_ref())
        {
            return cached.reader.clone();
        }
        let replacement = Arc::new(CachedPageReader {
            store: store.clone(),
            reader: LazyIndexReader::new(store.clone(), self.ranges_to_files.clone()),
        });
        let previous = self
            .cached_page_reader
            .compare_and_swap(&current, Some(replacement.clone()));
        if let Some(prev) = previous.as_ref()
            && store.is_same_storage_binding(prev.store.as_ref())
        {
            return prev.reader.clone();
        }
        replacement.reader.clone()
    }

    fn from_index(index: &dyn ScalarIndex) -> Result<Self> {
        let btree = index.as_any().downcast_ref::<BTreeIndex>().ok_or_else(|| {
            Error::internal("BTreeIndexState::from_index called with a non-BTree index")
        })?;
        let cached_page_reader = if Self::can_cache_page_reader(btree.store.as_ref()) {
            Arc::new(ArcSwapOption::from(Some(Arc::new(CachedPageReader {
                store: btree.store.clone(),
                reader: btree.page_reader.clone(),
            }))))
        } else {
            Arc::new(ArcSwapOption::empty())
        };
        Ok(Self {
            page_lookup: btree.page_lookup.clone(),
            result_cache: btree.result_cache.clone(),
            regular_u64_pages: btree.regular_u64_pages,
            page_keys: btree.page_keys.clone(),
            cached_page_reader,
            batch_size: btree.batch_size,
            ranges_to_files: btree.ranges_to_files.clone(),
            results_are_row_addresses: btree.results_are_row_addresses,
        })
    }

    fn reconstruct(
        &self,
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let data_type = self.page_lookup.batch.column(0).data_type().clone();
        let page_reader = self.page_reader_for_store(&store);
        let index = BTreeIndex::from_parts(
            self.page_lookup.clone(),
            store,
            data_type,
            WeakLanceCache::from(index_cache),
            self.batch_size,
            self.ranges_to_files.clone(),
            frag_reuse_index,
            self.results_are_row_addresses,
            self.result_cache.clone(),
            self.regular_u64_pages,
            self.page_keys.clone(),
            page_reader,
        );
        Ok(Arc::new(index) as Arc<dyn ScalarIndex>)
    }
}

impl CacheCodecImpl for BTreeIndexState {
    const TYPE_ID: &'static str = "lance.scalar.BTreeIndexState";
    const CURRENT_VERSION: u32 = 1;

    /// Wire format:
    /// ```text
    /// HEADER    : BTreeIndexHeader proto (batch_size + page-range mapping)
    /// ARROW_IPC : page-lookup batch
    /// ```
    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        let ranges_to_files = match &self.ranges_to_files {
            None => Vec::new(),
            Some(ranges) => ranges
                .iter()
                .map(|(range, (path, page_offset))| RangeToFile {
                    start: *range.start(),
                    end: *range.end(),
                    page_offset: *page_offset,
                    path: path.clone(),
                })
                .collect(),
        };
        let header = BTreeIndexHeader {
            batch_size: self.batch_size,
            has_ranges_to_files: self.ranges_to_files.is_some(),
            ranges_to_files,
            results_are_row_addresses: self.results_are_row_addresses,
        };
        w.write_header(&header)?;
        w.write_ipc(&self.page_lookup.batch)?;
        Ok(())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        let header: BTreeIndexHeader = r.read_header()?;
        let batch_size = header.batch_size;
        checked_batch_size(header.batch_size)
            .map_err(|error| Error::corrupt_file_named("BTree index cache metadata", error))?;
        let ranges_to_files = if header.has_ranges_to_files {
            let map: RangeInclusiveMap<u32, (String, u32)> = header
                .ranges_to_files
                .into_iter()
                .map(|entry| (entry.start..=entry.end, (entry.path, entry.page_offset)))
                .collect();
            Some(Arc::new(map))
        } else {
            None
        };
        let page_lookup = Arc::new(BTreeLookup::try_new(r.read_ipc()?)?);
        Ok(Self::new(
            page_lookup,
            batch_size,
            ranges_to_files,
            header.results_are_row_addresses,
        ))
    }
}

/// Cache key for a [`BTreeIndexState`]. The cache it is used with is already
/// namespaced per-index, so the key string is a constant.
struct BTreeIndexStateKey;

impl CacheKey for BTreeIndexStateKey {
    type ValueType = BTreeIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }

    fn type_name() -> &'static str {
        "BTreeIndexState"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.btree-index-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<BTreeIndexState>())
    }
}

/// UInt64 input positions grouped by page or sorted by value.
struct LookupKeys {
    keys: ArrayRef,
    order: UInt32Array,
    is_value_sorted: bool,
}

impl LookupKeys {
    fn try_new(keys: ArrayRef) -> Result<Self> {
        let order = arrow_ord::sort::sort_to_indices(&keys, None, None)?;
        let order = order.slice(keys.null_count(), keys.len() - keys.null_count());
        Ok(Self {
            keys,
            order,
            is_value_sorted: true,
        })
    }

    /// Keep repeated keys and values as ranges until the output is consumed.
    /// A page matching many repeated keys must not materialize their product.
    fn match_page(
        &self,
        page: &FlatIndex,
        key_range: Option<(usize, usize)>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Box<dyn Iterator<Item = (u32, u64)> + Send>> {
        let order = match key_range {
            Some((start, end)) => self.order.slice(start, end - start),
            None => self.order.clone(),
        };
        if (self.is_value_sorted || key_range.is_some())
            && let Some(keys) = self.keys.as_primitive_opt::<UInt64Type>()
            && let Some(lookup) = page.lookup_u64()?
        {
            let comparisons = std::cell::Cell::new(0);
            let (start, end) = if key_range.is_some() {
                (0, order.len())
            } else {
                let start = order.values().partition_point(|&position| {
                    comparisons.set(comparisons.get() + 1);
                    keys.value(position as usize) < lookup.first()
                });
                let end = start
                    + order.values()[start..].partition_point(|&position| {
                        comparisons.set(comparisons.get() + 1);
                        keys.value(position as usize) <= lookup.last()
                    });
                (start, end)
            };
            metrics.record_comparisons(comparisons.get() + 2 * (end - start));
            let keys = keys.clone();
            let addresses = page.ids().clone();
            let lookup = lookup.clone();
            return Ok(Box::new((start..end).filter_map(move |i| {
                let position = order.value(i);
                lookup
                    .get(keys.value(position as usize), &addresses)
                    .map(|address| (position, address))
            })));
        }

        // Page bucketing leaves inputs unsorted. Duplicate or sparse page
        // values need the ordered matcher instead of the direct mapping.
        let keys = if self.is_value_sorted {
            order
        } else {
            let mut sorted = order.values().to_vec();
            let compare = make_comparator(&self.keys, &self.keys, SortOptions::default())?;
            sorted.sort_unstable_by(|&a, &b| compare(a as usize, b as usize));
            UInt32Array::from(sorted)
        };
        let order = page.value_order()?;
        if order.is_empty() || keys.is_empty() {
            return Ok(Box::new(std::iter::empty()));
        }
        let comparator = make_comparator(page.values(), &self.keys, SortOptions::default())?;
        let comparisons = std::cell::Cell::new(0);
        let compare = |row: u32, key: u32| {
            comparisons.set(comparisons.get() + 1);
            comparator(row as usize, key as usize)
        };
        let start = keys
            .values()
            .partition_point(|&key| compare(order.value(0), key).is_gt());
        let end = start
            + keys.values()[start..]
                .partition_point(|&key| !compare(order.value(order.len() - 1), key).is_lt());
        let dense = (end - start).saturating_mul(order.len().ilog2() as usize + 1) >= order.len();
        let mut groups = Vec::new();
        let mut row = 0;
        let mut key = start;
        while key < end && row < order.len() {
            if dense {
                while row < order.len() && compare(order.value(row), keys.value(key)).is_lt() {
                    row += 1;
                }
            } else {
                row += order.values()[row..]
                    .partition_point(|&row| compare(row, keys.value(key)).is_lt());
            }
            if row == order.len() {
                break;
            }
            if !compare(order.value(row), keys.value(key)).is_eq() {
                key += 1;
                continue;
            }
            let mut row_end = row + 1;
            while row_end < order.len() && compare(order.value(row_end), keys.value(key)).is_eq() {
                row_end += 1;
            }
            let key_start = key;
            while key < end && compare(order.value(row), keys.value(key)).is_eq() {
                key += 1;
            }
            groups.push((key_start..key, row..row_end));
            row = row_end;
        }
        metrics.record_comparisons(comparisons.get());
        let addresses = page.ids().clone();
        Ok(Box::new(groups.into_iter().flat_map(
            move |(key_range, row_range)| {
                let keys = keys.clone();
                let order = order.clone();
                let addresses = addresses.clone();
                key_range.flat_map(move |key| {
                    let key = keys.value(key);
                    let order = order.clone();
                    let addresses = addresses.clone();
                    row_range
                        .clone()
                        .map(move |row| (key, addresses.value(order.value(row) as usize)))
                })
            },
        )))
    }
}

/// Lookup keys grouped by value, so a page value finds the positions of every
/// key equal to it with one hash probe.
///
/// This is the hash set behind DataFusion's generic IN-list filter, except each
/// entry carries its key positions: an IN-list only says whether a value
/// matched, and recovering which keys it matched would take a second lookup.
/// Keys are grouped, and page values matched, with comparators from the same
/// `make_comparator` ordering, so grouping and matching cannot disagree.
struct KeysByValue {
    keys: ArrayRef,
    random_state: RandomState,
    /// `(hash, index into groups)` of each distinct key value.
    table: HashTable<(u64, u32)>,
    /// For each distinct key value, the positions in `keys` of every key equal
    /// to it, ascending.
    groups: Vec<Vec<u32>>,
}

/// The rows of one page that matched lookup keys, each with the index of its
/// key group in [`KeysByValue::groups`]. One entry per row, however many
/// keys share its value, so a page's matches stay as small as the page.
struct PageKeyMatches {
    rows: Vec<u64>,
    groups: Vec<u32>,
}

impl KeysByValue {
    /// Group the non-null entries of `keys` by value; null keys match nothing.
    fn try_new(keys: ArrayRef) -> Result<Self> {
        // DataFusion normalizes signed zeros before equality comparisons. Doing
        // the same here keeps both the hash and comparator consistent with
        // `search(Equals)`.
        let keys = normalize_float_zero(&keys);
        let random_state = RandomState::default();
        let mut table: HashTable<(u64, u32)> = HashTable::new();
        let mut groups: Vec<Vec<u32>> = Vec::new();
        let key_eq = make_comparator(&keys, &keys, SortOptions::default())?;
        with_hashes([&keys], &random_state, |hashes| {
            for idx in (0..keys.len()).filter(|idx| keys.is_valid(*idx)) {
                let hash = hashes[idx];
                match table.entry(
                    hash,
                    |&(_, group)| key_eq(groups[group as usize][0] as usize, idx).is_eq(),
                    |&(hash, _)| hash,
                ) {
                    Entry::Occupied(entry) => groups[entry.get().1 as usize].push(idx as u32),
                    Entry::Vacant(entry) => {
                        entry.insert((hash, groups.len() as u32));
                        groups.push(vec![idx as u32]);
                    }
                }
            }
            Ok(())
        })?;
        Ok(Self {
            keys,
            random_state,
            table,
            groups,
        })
    }

    /// The page rows whose value equals some key.
    fn match_page(&self, values: &ArrayRef, rows: &UInt64Array) -> Result<PageKeyMatches> {
        let values = normalize_float_zero(values);
        let value_eq = make_comparator(&values, &self.keys, SortOptions::default())?;
        let mut matches = PageKeyMatches {
            rows: Vec::new(),
            groups: Vec::new(),
        };
        with_hashes([&values], &self.random_state, |hashes| {
            for idx in (0..values.len()).filter(|idx| values.is_valid(*idx)) {
                if let Some(&(_, group)) = self.table.find(hashes[idx], |&(_, group)| {
                    value_eq(idx, self.groups[group as usize][0] as usize).is_eq()
                }) {
                    matches.rows.push(rows.value(idx));
                    matches.groups.push(group);
                }
            }
            Ok(())
        })?;
        Ok(matches)
    }

    /// Lookup batches of at most [`LOOKUP_BATCH_SIZE`] rows pairing each
    /// matched row with every key position in its group, built as they are
    /// consumed.
    fn expand(
        self: Arc<Self>,
        matches: PageKeyMatches,
        results_are_row_addresses: bool,
    ) -> impl Iterator<Item = Result<RecordBatch>> {
        let mut next_match = 0;
        let mut next_position = 0;
        std::iter::from_fn(move || {
            let mut key_indices = Vec::new();
            let mut rows = Vec::new();
            while key_indices.len() < LOOKUP_BATCH_SIZE && next_match < matches.rows.len() {
                let positions = &self.groups[matches.groups[next_match] as usize];
                let taken =
                    (positions.len() - next_position).min(LOOKUP_BATCH_SIZE - key_indices.len());
                key_indices.extend_from_slice(&positions[next_position..next_position + taken]);
                rows.extend(std::iter::repeat_n(matches.rows[next_match], taken));
                next_position += taken;
                if next_position == positions.len() {
                    next_match += 1;
                    next_position = 0;
                }
            }
            (!key_indices.is_empty())
                .then(|| lookup_batch(results_are_row_addresses, key_indices, rows))
        })
    }
}

/// Note: this is very similar to the IVF index except we store the IVF part in a btree
/// for faster lookup
#[derive(Clone, Debug)]
pub struct BTreeIndex {
    page_lookup: Arc<BTreeLookup>,
    /// Shared only by opens of one immutable index state in the same cache namespace.
    result_cache: Arc<ResultCacheState>,
    regular_u64_pages: Option<lookup::RegularU64Pages>,
    /// Digests are populated on demand in bounded chunks and never retain cached pages.
    page_keys: Arc<OnceLock<PageKeySlots>>,
    /// Shared page-file reader reused across queries on remote stores.
    page_reader: LazyIndexReader,
    index_cache: WeakLanceCache,
    store: Arc<dyn IndexStore>,
    data_type: DataType,
    batch_size: u64,

    /// A map that translates a global_page_idx stored in the single lookup file into the
    /// specific page file and local_page_idx.
    ///
    /// This is the key data structure used for efficiently reading data from a merged,
    /// range-partitioned index. It stores mappings from a contiguous range of global page
    /// indices to a tuple containing:
    ///
    /// 1. The path to the corresponding page file (e.g., `part_i_page_file.lance`).
    /// 2. The start offset that was used to calculate the local_page_idx for that partition.
    ///
    /// When a query needs to access a specific page using its `global_page_idx`:
    ///
    /// 1. The `global_page_idx` is used to look up its range in this `RangeInclusiveMap`,
    ///    and the map returns the `(file_path, start_offset)` tuple for that range.
    /// 3. The `local_page_idx` is calculated using the formula:
    ///    `local_page_idx = global_page_idx - start_offset`.
    /// 4. With the `file_path` and `local_page_idx`, the system can directly open the
    ///    correct partition file and read the specific page.
    ///
    /// # Example
    ///
    /// If the map contains an entry `(100..=199) => ("part_2_page_file.lance", 100)`, and we
    /// need to find `global_page_idx = 142`:
    ///
    /// - The map finds that 142 falls within the range `100..=199`, and it returns
    ///   `("part_2_page_file.lance", 100)`.
    /// - The local page_idx is calculated: `142 - 100 = 42`.
    /// - The system now knows to read page `42` from the file `part_2_page_file.lance`.
    ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    /// Whether this segment's `ids` column stores physical row addresses
    /// (`true`) or row ids directly (`false`, a legacy segment persisted
    /// before [`BTREE_ROW_ADDR_DOMAIN_VERSION`]). Passed in at load time from
    /// `IndexMetadata::index_version`; see [`ScalarIndex::results_are_row_addresses`].
    results_are_row_addresses: bool,
}

impl DeepSizeOf for BTreeIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // We don't include the index cache, or anything stored in it. For example:
        // sub_index and fri. `page_lookup` owns the lookup batch (the single source
        // of truth), so accounting for it covers the lookup data.
        // Precharge the bounded lazy key slots, just as leaf pages precharge their
        // lookup representation, so initialization cannot outgrow admission.
        let page_keys_size = if context.mark_seen(Arc::as_ptr(&self.page_keys) as usize) {
            PageKeySlots::max_deep_size(&self.page_lookup)
        } else {
            0
        };
        self.page_lookup.deep_size_of_children(context)
            + self.result_cache.deep_size_of_children(context)
            + self.store.deep_size_of_children(context)
            + page_keys_size
    }
}

impl BTreeIndex {
    /// The same index, reading through a store whose outstanding bytes are capped at
    /// `bytes`. Only the store differs; the lookup and caches are shared.
    fn with_io_buffer_size(&self, bytes: u64) -> Self {
        let store = self.store.with_io_buffer_size(bytes);
        let page_reader = LazyIndexReader::new(store.clone(), self.ranges_to_files.clone());
        Self {
            store,
            page_reader,
            ..self.clone()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        page_lookup: Arc<BTreeLookup>,
        store: Arc<dyn IndexStore>,
        data_type: DataType,
        index_cache: WeakLanceCache,
        batch_size: u64,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        results_are_row_addresses: bool,
        result_cache: Arc<ResultCacheState>,
    ) -> Self {
        let regular_u64_pages = compute_regular_u64_pages(&page_lookup, results_are_row_addresses);
        let page_reader = LazyIndexReader::new(store.clone(), ranges_to_files.clone());
        Self::from_parts(
            page_lookup,
            store,
            data_type,
            index_cache,
            batch_size,
            ranges_to_files,
            frag_reuse_index,
            results_are_row_addresses,
            result_cache,
            regular_u64_pages,
            Arc::new(OnceLock::new()),
            page_reader,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        page_lookup: Arc<BTreeLookup>,
        store: Arc<dyn IndexStore>,
        data_type: DataType,
        index_cache: WeakLanceCache,
        batch_size: u64,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        results_are_row_addresses: bool,
        result_cache: Arc<ResultCacheState>,
        regular_u64_pages: Option<lookup::RegularU64Pages>,
        page_keys: Arc<OnceLock<PageKeySlots>>,
        page_reader: LazyIndexReader,
    ) -> Self {
        Self {
            page_lookup,
            result_cache,
            regular_u64_pages,
            page_keys,
            page_reader,
            store,
            data_type,
            index_cache,
            batch_size,
            ranges_to_files,
            frag_reuse_index,
            batch_remapper: None,
            results_are_row_addresses,
        }
    }

    /// Whether the underlying index cache is active.
    ///
    /// Note that custom backends (e.g. serializing L2 caches) return `None` from
    /// `capacity_bytes()` when active, whereas `LanceCache::no_cache()` returns `Some(0)`.
    fn cache_enabled(&self) -> bool {
        self.index_cache.is_enabled()
    }

    /// Return a lazy page-file reader for this query.
    ///
    /// Remote stores reuse `self.page_reader` across queries (no OS file descriptors
    /// are pinned). Local stores create a query-scoped reader so open file descriptors
    /// are released as soon as the query completes, preventing FD exhaustion when many
    /// BTree segments are open concurrently.
    fn page_reader(&self) -> LazyIndexReader {
        if self.store.readers_may_pin_local_files() {
            LazyIndexReader::new(self.store.clone(), self.ranges_to_files.clone())
        } else {
            self.page_reader.clone()
        }
    }

    fn lookup_u64<'a>(
        &'a self,
        keys: ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        if keys.len() == keys.null_count() {
            return Ok(stream::empty().boxed());
        }
        let grouped = if let Some(directory) = &self.regular_u64_pages
            && let Some(keys) = keys.as_primitive_opt::<UInt64Type>()
        {
            directory.group_unsorted_keys(keys, self.page_lookup.page_numbers()?.values())
        } else {
            None
        };
        let (lookup_keys, pages) = if let Some((order, pages)) = grouped {
            (
                LookupKeys {
                    keys,
                    order,
                    is_value_sorted: false,
                },
                pages,
            )
        } else {
            let lookup_keys = LookupKeys::try_new(keys)?;
            let pages = if let Some(directory) = &self.regular_u64_pages
                && let Some(keys) = lookup_keys.keys.as_primitive_opt::<UInt64Type>()
            {
                directory.group_keys(
                    keys,
                    lookup_keys.order.values(),
                    self.page_lookup.page_numbers()?.values(),
                )
            } else {
                self.page_lookup
                    .candidate_pages_for_values(lookup_keys.keys.as_ref())?
                    .into_iter()
                    .map(|page_id| LookupPage {
                        page_id,
                        key_range: None,
                    })
                    .collect()
            };
            (lookup_keys, pages)
        };
        if pages.is_empty() {
            return Ok(stream::empty().boxed());
        }

        let page_matches = self.evaluate_pages_stream(pages, metrics, move |page, query| {
            let mut pairs = lookup_keys.match_page(page, query.key_range, metrics)?;
            Ok(std::iter::from_fn(move || {
                let (keys, rows): (Vec<_>, Vec<_>) = pairs.by_ref().take(LOOKUP_BATCH_SIZE).unzip();
                (!keys.is_empty()).then(|| lookup_batch(true, keys, rows))
            }))
        });
        Ok(page_matches.map_ok(stream::iter).try_flatten().boxed())
    }

    /// For each key in `keys`, whether this index contains it — a batched
    /// existence check returning a mask aligned to `keys`.
    ///
    /// The per-key sibling of `search(Equals(..))`, but one call replaces N
    /// probes: keys are grouped by page using the same page resolution as
    /// [`ScalarIndex::search`] (`pages_eq`), each touched page is loaded once
    /// (session-cached), and membership is tested against the page's values via
    /// `FlatIndex::contains_values`. Avoids the per-key `SearchResult` /
    /// `RowAddrTreeMap` allocation when the caller only wants a yes/no.
    ///
    /// Intended for primary-key dedup, where keys are non-null; a null key maps
    /// to `false`.
    pub async fn contains_keys(
        &self,
        keys: &[ScalarValue],
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<bool>> {
        // Group each key (by input position) under every page whose value range
        // could hold it. Mirrors `search`'s page selection so the two agree.
        let mut by_page: HashMap<u32, Vec<(usize, OrderableScalarValue)>> = HashMap::new();
        for (idx, key) in keys.iter().enumerate() {
            if key.is_null() {
                continue;
            }
            let ov = OrderableScalarValue(key.clone());
            for matches in self.page_lookup.pages_eq(&ov)? {
                by_page
                    .entry(matches.page_id())
                    .or_default()
                    .push((idx, ov.clone()));
            }
        }

        let index_reader = self.page_reader();
        let page_tasks = by_page.into_iter().map(|(page_number, entries)| {
            let index_reader = index_reader.clone();
            async move {
                let page = self.lookup_page(page_number, index_reader, metrics).await?;
                // Encoding a dictionary position per probe can overflow narrow key types.
                let needles = ScalarValue::iter_to_array(entries.iter().map(|(_, key)| {
                    let mut value = &key.0;
                    while let ScalarValue::Dictionary(_, inner) = value {
                        value = inner;
                    }
                    value.clone()
                }))?;
                let present = page.contains_values(needles)?;
                Result::Ok((entries, present))
            }
        });

        let mut result = vec![false; keys.len()];
        let page_results: Vec<_> = stream::iter(page_tasks)
            .buffer_unordered(get_num_compute_intensive_cpus())
            .try_collect()
            .await?;
        for (entries, present) in page_results {
            for (idx, ov) in entries {
                if present.contains(&ov) {
                    result[idx] = true;
                }
            }
        }
        Ok(result)
    }

    /// Look up a page, reading and caching it on its own if it is not already
    /// cached.
    async fn lookup_page(
        &self,
        page_number: u32,
        index_reader: LazyIndexReader,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<FlatIndex>> {
        let result = self
            .index_cache
            .get_or_insert_with_key_hit(BTreePageKey { page_number }, move || async move {
                self.read_page(page_number, index_reader, metrics).await
            })
            .await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        result.map(|(page, _)| page)
    }

    /// Read, cache, and evaluate every page in `missing`,
    /// [`PAGE_PREFETCH_CHUNK_SIZE`] pages at a time.
    ///
    /// `missing` must be sorted by page id (by [`Self::evaluate_pages`]) so each
    /// chunk's ranges are ascending
    /// and disjoint, which is what lets [`IndexReader::read_record_batches`]
    /// merge neighbours into shared requests.
    ///
    /// A page is evaluated with the [`FlatIndex`] this call itself just built,
    /// not with a follow-up cache lookup: without a warm, big-enough index
    /// cache (no cache configured, or a chunk larger than the cache's
    /// capacity) the page could already be evicted by the time a later step
    /// looked it up, forcing an extra single-page read per page and making a
    /// wide search cost *more* I/O than reading pages one at a time. The page
    /// is still offered to the cache (so a concurrent or later query can
    /// reuse it), but this call never depends on that succeeding. Each
    /// chunk's materialized pages are evaluated and dropped before the next
    /// chunk is read, which is what bounds peak memory to the chunk size
    /// rather than the whole query.
    ///
    /// Each chunk records one [`MetricsCollector::record_batch_read`], so the
    /// number of chunks a query actually took (as opposed to the number of
    /// pages it materialized, via `record_parts_loaded`) is visible to
    /// callers without needing `MetricsCollector::io_stats`.
    async fn evaluate_missing_pages<T: Send, Q: PageQuery>(
        &self,
        missing: &[Q],
        index_reader: &LazyIndexReader,
        metrics: &dyn MetricsCollector,
        evaluate: &mut (impl FnMut(&FlatIndex, Q) -> Result<T> + Send),
    ) -> Result<Vec<T>> {
        let mut results = Vec::with_capacity(missing.len());
        for chunk in missing.chunks(PAGE_PREFETCH_CHUNK_SIZE) {
            let reader = index_reader.get().await?;
            let batch_numbers = chunk
                .iter()
                .map(|matches| matches.page_id() as u64)
                .collect::<Vec<_>>();
            let batches = reader
                .read_record_batches(&batch_numbers, self.batch_size)
                .await?;
            metrics.record_batch_read();
            if batches.len() != chunk.len() {
                return Err(Error::internal(format!(
                    "index reader returned {} batches for {} requested pages",
                    batches.len(),
                    chunk.len()
                )));
            }

            let cache_enabled = self.cache_enabled();
            if !cache_enabled && self.batch_remapper.is_none() {
                for (&matches, serialized_page) in chunk.iter().zip(batches) {
                    let page_number = matches.page_id();
                    metrics.record_index_cache_miss();
                    metrics.record_part_load();
                    info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="btree", part_id=page_number);
                    let page =
                        Self::decode_page(serialized_page, self.frag_reuse_index.as_deref())?;
                    results.push(evaluate(&page, matches)?);
                }
                continue;
            }
            let page_tasks =
                chunk
                    .iter()
                    .copied()
                    .zip(batches)
                    .map(|(matches, serialized_page)| async move {
                        let page_number = matches.page_id();
                        if !cache_enabled {
                            metrics.record_index_cache_miss();
                            let subindex = self
                                .build_page(page_number, serialized_page, metrics)
                                .await?;
                            return Ok::<_, Error>((Arc::new(subindex), matches));
                        }
                        let (subindex, was_cached) = self
                            .index_cache
                            .get_or_insert_with_key_hit(
                                BTreePageKey { page_number },
                                move || async move {
                                    let compacted =
                                        FlatIndex::compact_batch_for_cache(serialized_page)?;
                                    self.build_page(page_number, compacted, metrics).await
                                },
                            )
                            .await?;
                        if was_cached {
                            metrics.record_index_cache_hit();
                        } else {
                            metrics.record_index_cache_miss();
                        }
                        Ok::<_, Error>((subindex, matches))
                    });
            // Build concurrently within one bounded chunk, then consume each
            // page before polling the next result. The callback can therefore
            // append to shared buffers without retaining all missing pages.
            let mut loaded_pages =
                stream::iter(page_tasks).buffered(get_num_compute_intensive_cpus());
            while let Some((page, query)) = loaded_pages.try_next().await? {
                results.push(evaluate(&page, query)?);
            }
        }
        Ok(results)
    }

    #[instrument(level = "debug", skip_all)]
    async fn read_page(
        &self,
        page_number: u32,
        index_reader: LazyIndexReader,
        metrics: &dyn MetricsCollector,
    ) -> Result<FlatIndex> {
        let index_reader = index_reader.get().await?;
        let serialized_page = index_reader
            .read_record_batch(page_number as u64, self.batch_size)
            .await?;
        metrics.record_single_page_read();
        let serialized_page = if self.cache_enabled() {
            FlatIndex::compact_batch_for_cache(serialized_page)?
        } else {
            serialized_page
        };
        self.build_page(page_number, serialized_page, metrics).await
    }

    /// Turn a page's serialized batch into a searchable page, applying
    /// whichever row id remap is configured.
    ///
    /// Tagged async remap must run in this async context; the legacy
    /// synchronous remap is handled by `decode_page` (also used off the CPU
    /// pool in `prewarm`).
    async fn build_page(
        &self,
        page_number: u32,
        serialized_page: RecordBatch,
        metrics: &dyn MetricsCollector,
    ) -> Result<FlatIndex> {
        metrics.record_part_load();
        info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="btree", part_id=page_number);
        if let Some(remapper) = self.batch_remapper.as_ref() {
            let serialized_page =
                remap_record_batch_async(remapper.as_ref(), serialized_page, 1).await?;
            return FlatIndex::from_remapped_batch(serialized_page);
        }
        Self::decode_page(serialized_page, self.frag_reuse_index.as_deref())
    }

    /// Decode a page, applying the legacy synchronous row id remapping if present.
    fn decode_page(
        serialized_page: RecordBatch,
        frag_reuse_index: Option<&dyn RowIdRemapper>,
    ) -> Result<FlatIndex> {
        if let Some(frag_reuse_index) = frag_reuse_index {
            let remapped = frag_reuse_index.remap_row_ids_record_batch(serialized_page, 1)?;
            return FlatIndex::from_remapped_batch(remapped);
        }
        FlatIndex::try_new(serialized_page)
    }

    /// Stream every serialized page of `reader` in page order as
    /// `(page_idx, page)`.
    ///
    /// Unlike [`Self::read_page`], which is the right tool for a single page
    /// lookup, this issues one sequential read per page file (via
    /// [`IndexReader::read_record_batch_stream`]) so that whole-index passes
    /// (update / merge, remap, prewarm, `calculate_included_frags`) cost
    /// O(files) IO scheduling passes instead of O(pages) random reads. Page
    /// `i` of the stream is the same batch `read_record_batch(i, batch_size)`
    /// would return.
    async fn page_stream(
        reader: Arc<dyn IndexReader>,
        batch_size: u64,
        batch_readahead: usize,
    ) -> Result<impl Stream<Item = Result<(u32, RecordBatch)>> + Send + 'static> {
        let batch_readahead = u32::try_from(batch_readahead.max(1)).unwrap_or(u32::MAX);
        let batches = reader
            .read_record_batch_stream(batch_size, batch_readahead)
            .await?;
        Ok(batches.enumerate().map(move |(page_idx, batch)| {
            let batch = batch?;
            if batch.num_rows() == 0 || batch.num_rows() as u64 > batch_size {
                return Err(Error::internal(format!(
                    "btree page stream yielded a batch of {} rows for page {} (page size {})",
                    batch.num_rows(),
                    page_idx,
                    batch_size
                )));
            }
            Ok((page_idx as u32, batch))
        }))
    }

    fn page_schema(&self) -> Schema {
        Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, self.data_type.clone(), true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ])
    }

    /// Compile a sargable predicate into a physical expr against the per-page
    /// schema ([values, ids]). Built once in `search` and shared across pages so
    /// a large IN-list is not re-materialized for every page.
    fn compile_predicate(&self, query: &SargableQuery) -> Result<Arc<dyn PhysicalExpr>> {
        let df_schema = DFSchema::try_from(self.page_schema())?;
        flat::compile_page_predicate(query, &df_schema)
    }

    fn page_cache_key(&self, page_number: u32) -> Result<Option<&PreparedCacheKey<BTreePageKey>>> {
        let slots = if let Some(slots) = self.page_keys.get() {
            slots
        } else {
            let built = PageKeySlots::from_lookup(&self.page_lookup)?;
            self.page_keys.get_or_init(|| built)
        };
        slots.get_or_prepare(page_number, &self.index_cache)
    }

    async fn get_cached_page(&self, page_number: u32) -> Result<Option<Arc<FlatIndex>>> {
        match self.page_cache_key(page_number)? {
            Some(key) => Ok(self.index_cache.get_with_key(key).await),
            None => Ok(self
                .index_cache
                .get_with_key(&BTreePageKey { page_number })
                .await),
        }
    }

    fn evaluate_pages_stream<'a, T: Send + 'a, Q: PageQuery + 'a>(
        &'a self,
        pages: Vec<Q>,
        metrics: &'a dyn MetricsCollector,
        evaluate: impl FnMut(&FlatIndex, Q) -> Result<T> + Send + 'a,
    ) -> BoxStream<'a, Result<T>> {
        let reader = self.page_reader();
        let cache_enabled = self.cache_enabled();
        let state = (
            pages.into_iter(),
            Vec::<Q>::new(),
            None::<usize>,
            Vec::<T>::new().into_iter(),
            evaluate,
        );
        stream::try_unfold(
            state,
            move |(mut pages, mut missing, mut offset, mut results, mut evaluate)| {
                let reader = reader.clone();
                async move {
                    loop {
                        if let Some(result) = results.next() {
                            return Ok(Some((result, (pages, missing, offset, results, evaluate))));
                        }
                        if cache_enabled {
                            if let Some(query) = pages.next() {
                                if let Some(page) = self.get_cached_page(query.page_id()).await? {
                                    metrics.record_index_cache_hit();
                                    let result = evaluate(&page, query)?;
                                    return Ok(Some((
                                        result,
                                        (pages, missing, offset, results, evaluate),
                                    )));
                                }
                                missing.push(query);
                                continue;
                            }
                        } else if offset.is_none() {
                            missing.extend(pages.by_ref());
                        }
                        let start = match offset {
                            Some(offset) => offset,
                            None => {
                                missing.sort_unstable_by_key(PageQuery::page_id);
                                0
                            }
                        };
                        if start == missing.len() {
                            return Ok(None);
                        }
                        let end = (start + PAGE_PREFETCH_CHUNK_SIZE).min(missing.len());
                        results = self
                            .evaluate_missing_pages(
                                &missing[start..end],
                                &reader,
                                metrics,
                                &mut evaluate,
                            )
                            .await?
                            .into_iter();
                        offset = Some(end);
                    }
                }
            },
        )
        .boxed()
    }

    /// Evaluate `matches` against an already-loaded page.
    ///
    /// Each page hands back plain id arrays; the caller assembles the final
    /// `RowAddrTreeMap` once across all pages (see `search_with_options`).
    fn evaluate_page_matches(
        subindex: &FlatIndex,
        matches: Matches,
        query: &SargableQuery,
        prepared: &PreparedPageQuery<'_>,
        track_nulls: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<PageMatches> {
        match matches {
            Matches::Some(_) => subindex.search_prepared_matches(prepared, track_nulls, metrics),
            Matches::AllUnknown(_) => Ok(subindex.all_as_nulls_matches()),
            Matches::All(_) => match query {
                SargableQuery::IsNull()
                | SargableQuery::Range(Bound::Unbounded, Bound::Unbounded) => {
                    Ok(subindex.all_ignore_nulls_matches())
                }
                _ if track_nulls => subindex.all_matches(),
                _ => subindex.all_non_null_matches(),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    fn try_from_serialized(
        data: RecordBatch,
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        batch_size: u64,
        ranges_to_files: Option<Arc<RangeInclusiveMap<u32, (String, u32)>>>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        results_are_row_addresses: bool,
        result_cache: Arc<ResultCacheState>,
    ) -> Result<Self> {
        checked_batch_size(batch_size)
            .map_err(|error| Error::corrupt_file_named("BTree index metadata", error))?;
        let data_type = data.column(0).data_type().clone();
        let page_lookup = Arc::new(BTreeLookup::try_new(data)?);

        Ok(Self::new(
            page_lookup,
            store,
            data_type,
            WeakLanceCache::from(index_cache),
            batch_size,
            ranges_to_files,
            frag_reuse_index,
            results_are_row_addresses,
            result_cache,
        ))
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let mut index = Self::load(store, None, index_cache, results_are_row_addresses)
            .await?
            .as_ref()
            .clone();
        index.batch_remapper = remapping;
        debug_assert!(index.frag_reuse_index.is_none() || index.batch_remapper.is_none());
        Ok(Arc::new(index))
    }

    async fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        // The same file selection the type reader uses, so loading the index and
        // reading its key type cannot disagree about where the metadata lives.
        let (page_lookup_file, standalone_partition_page_file) =
            open_lookup(store.as_ref()).await?;
        let num_rows_in_lookup = page_lookup_file.num_rows();
        let serialized_lookup = page_lookup_file
            .read_range(0..num_rows_in_lookup, None)
            .await?;
        let file_schema = page_lookup_file.schema();
        let batch_size = parse_batch_size(&file_schema.metadata, "BTree lookup metadata")?;

        let range_partitioned = file_schema
            .metadata
            .get(RANGE_PARTITIONED_META_KEY)
            .map(|bs| bs.parse().unwrap_or(DEFAULT_RANGE_PARTITIONED))
            .unwrap_or(DEFAULT_RANGE_PARTITIONED);
        // For range-partitioned indices, construct the `ranges_to_files` map.
        // This converts the list of (partition ID, page count) from metadata into a map
        // from a global page range to its corresponding file and starting offset.
        let ranges_to_files = if let Some(page_file_name) = standalone_partition_page_file {
            let page_numbers = serialized_lookup
                .column(3)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap();
            let max_page_number = page_numbers.values().iter().copied().max().unwrap_or(0);
            let mut range_map = RangeInclusiveMap::new();
            range_map.insert(0..=max_page_number, (page_file_name, 0));
            Some(Arc::new(range_map))
        } else if range_partitioned {
            let part_sizes_str = file_schema
            .metadata
            .get(PAGE_NUM_PER_RANGE_PARTITION_META_KEY)
            .expect("Range-partitioned Btree lookup file must have page-number-per-range-file metadata!");
            let part_sizes_vec: Vec<(u64, u32)> = serde_json::from_str(part_sizes_str)?;
            let mut offset: u32 = 0;

            let range_map = part_sizes_vec
                .into_iter()
                .map(|(id, size)| {
                    let range = offset..=(offset + size - 1);
                    let file_with_size = (part_page_data_file_path(id), offset);
                    offset += size;
                    (range, file_with_size)
                })
                .collect();

            Some(Arc::new(range_map))
        } else {
            None
        };

        Ok(Arc::new(Self::try_from_serialized(
            serialized_lookup,
            store,
            index_cache,
            batch_size,
            ranges_to_files,
            frag_reuse_index,
            results_are_row_addresses,
            Arc::default(),
        )?))
    }

    // The training input uses value/_rowaddr: the `ids` column stores physical
    // row addresses, not row ids.
    fn train_schema(&self) -> Schema {
        let value_field = Field::new(VALUE_COLUMN_NAME, self.data_type.clone(), true);
        let row_addr_field = Field::new(ROW_ADDR, DataType::UInt64, false);
        Schema::new(vec![value_field, row_addr_field])
    }
}

/// Filter a stream of record batches using the selection semantics encapsulated
/// by `old_data_filter`.
fn filter_row_ids(
    stream: SendableRecordBatchStream,
    old_data_filter: OldIndexDataFilter,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let filtered = stream.map(move |batch_result| {
        let batch = batch_result?;
        let row_ids = batch[ROW_ADDR]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| Error::internal("expected UInt64Array for row_addr column"))?;
        let mask = old_data_filter.filter_row_ids(row_ids);
        Ok(arrow_select::filter::filter_record_batch(&batch, &mask)?)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, filtered))
}

/// One merge source's share of the byte budget a single scan would have been given.
///
/// The aggregate is `max(one scan's budget, num_sources * MERGE_MIN_BYTES_PER_SOURCE)`, so
/// the division conserves one scan's budget until the per-source floor binds.
fn merge_io_buffer_size(total: u64, num_sources: u64) -> u64 {
    (total / num_sources.max(1)).max(MERGE_MIN_BYTES_PER_SOURCE)
}

fn remap_row_ids(
    stream: SendableRecordBatchStream,
    frag_reuse_index: Arc<dyn RowIdRemapper>,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let remapped = stream.map(move |batch_result| {
        let batch = batch_result?;
        Ok(frag_reuse_index.remap_row_ids_record_batch(batch, 1)?)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, remapped))
}

fn remap_row_ids_batch(
    stream: SendableRecordBatchStream,
    remapper: Arc<dyn BatchRowIdRemapper>,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let remapped = stream.and_then(move |batch| {
        let remapper = remapper.clone();
        async move { Ok(remap_record_batch_async(remapper.as_ref(), batch, 1).await?) }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, remapped))
}

fn wrap_bound(bound: &Bound<ScalarValue>) -> Bound<OrderableScalarValue> {
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(val) => Bound::Included(OrderableScalarValue(val.clone())),
        Bound::Excluded(val) => Bound::Excluded(OrderableScalarValue(val.clone())),
    }
}

fn serialize_with_display<T: Display, S: Serializer>(
    value: &Option<T>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    if let Some(value) = value {
        serializer.collect_str(value)
    } else {
        serializer.collect_str("N/A")
    }
}

#[derive(Serialize)]
struct BTreeStatistics {
    #[serde(serialize_with = "serialize_with_display")]
    min: Option<OrderableScalarValue>,
    #[serde(serialize_with = "serialize_with_display")]
    max: Option<OrderableScalarValue>,
    num_pages: u32,
}

#[async_trait]
impl Index for BTreeIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        let index_reader = self.page_reader();
        let reader = index_reader.get().await?;
        // One sequential pass over the page file(s); pages are decoded
        // concurrently on the compute pool as they arrive.
        let mut pages = Self::page_stream(reader, self.batch_size, self.store.io_parallelism())
            .await?
            .map(|page| {
                let frag_reuse_index = self.frag_reuse_index.clone();
                let batch_remapper = self.batch_remapper.clone();
                async move {
                    let (page_idx, mut serialized_page) = page?;
                    info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="btree", part_id=page_idx);
                    if let Some(remapper) = batch_remapper.as_ref() {
                        serialized_page =
                            remap_record_batch_async(remapper.as_ref(), serialized_page, 1).await?;
                    }
                    let page = spawn_cpu(move || {
                        let serialized_page = FlatIndex::compact_batch_for_cache(serialized_page)?;
                        if batch_remapper.is_some() {
                            FlatIndex::from_remapped_batch(serialized_page)
                        } else {
                            Self::decode_page(serialized_page, frag_reuse_index.as_deref())
                        }
                    })
                    .await?;
                    Result::Ok((page_idx, page))
                }
            })
            .buffered(get_num_compute_intensive_cpus());

        while let Some((page_idx, page)) = pages.try_next().await? {
            let inserted = self
                .index_cache
                .with_load_origin(CacheLoadOrigin::Warm)
                .insert_with_key(
                    &BTreePageKey {
                        page_number: page_idx,
                    },
                    Arc::new(page),
                )
                .await;

            if !inserted {
                return Err(Error::internal(
                    "Failed to prewarm index: cache is no longer available".to_string(),
                ));
            }
        }

        Ok(())
    }

    fn index_type(&self) -> IndexType {
        IndexType::BTree
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let (min, max) = self.page_lookup.value_bounds()?;
        serde_json::to_value(&BTreeStatistics {
            num_pages: self.page_lookup.batch.num_rows() as u32,
            min: min.map(OrderableScalarValue),
            max: max.map(OrderableScalarValue),
        })
        .map_err(|err| err.into())
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut frag_ids = RoaringBitmap::default();

        let lazy_reader = LazyIndexReader::new(self.store.clone(), self.ranges_to_files.clone());
        let sub_index_reader = lazy_reader.get().await?;
        let mut pages = Self::page_stream(
            sub_index_reader,
            self.batch_size,
            self.store.io_parallelism(),
        )
        .await?;
        while let Some((_, serialized)) = pages.try_next().await? {
            let page = FlatIndex::try_new(serialized)?;
            frag_ids |= page.calculate_included_frags()?;
        }

        Ok(frag_ids)
    }
}

impl BTreeIndex {
    /// The one remap implementation behind the legacy `remap` and
    /// `remap_streaming`: retrains each part from its pages, translating one
    /// page's addresses at a time.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        // (part_id, path)
        // The part_id is None for a basic index
        // For a range-based index we use Some(0), Some(1), ...
        //   even if those weren't the original part ids
        let part_page_files: Vec<(Option<u32>, &str)> =
            if let Some(ranges_to_files) = &self.ranges_to_files {
                // Range-based Index: Directly collect references to the file paths.
                ranges_to_files
                    .iter()
                    .enumerate()
                    .map(|(part_id, (_, (path, _)))| (Some(part_id as u32), path.as_str()))
                    .collect()
            } else {
                // Basic Index: There is only one source page file.
                vec![(None, BTREE_PAGES_NAME)]
            };

        let mapping = mapping.clone();
        let train_schema = Arc::new(self.train_schema());
        let mut remapped_files = Vec::new();

        // TODO: Could potentially parallelize this across parts, unclear it would be worth it
        for (part_id, page_file) in part_page_files {
            // Retrain on the remapped pages
            let sub_index_reader = self.store.open_index_file(page_file).await?;
            let mapping = mapping.clone();

            let train_schema_clone = train_schema.clone();
            let train_schema = train_schema.clone();

            let remapped_stream = Self::page_stream(
                sub_index_reader,
                self.batch_size,
                self.store.io_parallelism(),
            )
            .await?
            .map_ok(|(_, batch)| batch)
            .map_err(DataFusionError::from)
            .and_then(move |batch| {
                let mapping = mapping.clone();
                let train_schema = train_schema.clone();
                async move {
                    // Translate one page's addresses, then convert from the
                    // serialized schema to the training input schema.
                    let remapped = FlatIndex::remap_batch_with(batch, &mapping)
                        .await
                        .map_err(DataFusionError::from)?;
                    RecordBatch::try_new(train_schema, remapped.columns().to_vec())
                        .map_err(DataFusionError::from)
                }
            });

            let remapped_stream = Box::pin(RecordBatchStreamAdapter::new(
                train_schema_clone,
                remapped_stream,
            ));

            let mut files =
                train_btree_index(remapped_stream, dest_store, self.batch_size, None, part_id)
                    .await?;
            remapped_files.append(&mut files);
        }

        if let Some(ranges_to_files) = &self.ranges_to_files {
            let num_parts = ranges_to_files.len();
            // Merge the lookups if we are a range-based index
            let page_files = (0..num_parts)
                .map(|part_id| part_page_data_file_path((part_id as u64) << 32))
                .collect::<Vec<_>>();
            let lookup_files = (0..num_parts)
                .map(|part_id| part_lookup_file_path((part_id as u64) << 32))
                .collect::<Vec<_>>();
            let merged_files = merge_metadata_files(
                dest_store,
                &page_files,
                &lookup_files,
                None,
                noop_progress(),
            )
            .await?;
            remapped_files.retain(|file| file.path.ends_with("_page_data.lance"));
            remapped_files.extend(merged_files);
        }

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default())
                .unwrap(),
            // Preserve this segment's own domain rather than the latest
            // version this build can write: remapping a row-id-domain
            // segment (valid on a dataset without stable row ids, where a
            // row id already is a row address) must not silently flip it to
            // address-domain.
            index_version: if self.results_are_row_addresses {
                BTREE_ROW_ADDR_DOMAIN_VERSION
            } else {
                BTREE_ROW_ID_DOMAIN_VERSION
            },
            files: remapped_files,
        })
    }
}

impl BTreeIndex {
    async fn search_pages(
        &self,
        query: &SargableQuery,
        options: SearchOptions,
        pages: Vec<Matches>,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableRowAddrSet> {
        if pages.is_empty() {
            return Ok(NullableRowAddrSet::empty());
        }

        let track_nulls = options.track_nulls();
        let cache_enabled = self.cache_enabled();
        let all_pages_include_nulls = matches!(
            query,
            SargableQuery::Range(Bound::Unbounded, Bound::Unbounded)
        );
        let can_project_all_ids = !cache_enabled
            && self.frag_reuse_index.is_none()
            && self.batch_remapper.is_none()
            && !matches!(query, SargableQuery::IsNull());

        if pages.len() == 1 {
            let m = pages[0];
            let page_id = m.page_id();
            let prepared = PreparedPageQuery::new(query, &self.data_type, false);
            if cache_enabled && let Some(page) = self.get_cached_page(page_id).await? {
                metrics.record_index_cache_hit();
                return Self::evaluate_page_matches(
                    &page,
                    m,
                    query,
                    &prepared,
                    track_nulls,
                    metrics,
                )?
                .into_row_addr_set();
            }
            let page_reader = self.page_reader();
            let single_ids_only = match m {
                Matches::AllUnknown(_) => true,
                Matches::All(_) => {
                    all_pages_include_nulls || self.page_lookup.page_has_no_nulls(page_id)
                }
                Matches::Some(_) => false,
            };
            if can_project_all_ids && single_ids_only {
                let mut ids_results =
                    page_reader::read_ids_only_pages(&page_reader, &[m], self.batch_size, metrics)
                        .await?;
                return ids_results
                    .pop()
                    .unwrap_or_else(PageMatches::empty)
                    .into_row_addr_set();
            }
            let mut results = self
                .evaluate_missing_pages(&[m], &page_reader, metrics, &mut |subindex, m| {
                    Self::evaluate_page_matches(subindex, m, query, &prepared, track_nulls, metrics)
                })
                .await?;
            return results
                .pop()
                .unwrap_or_else(PageMatches::empty)
                .into_row_addr_set();
        }

        let multi_some_pages = pages
            .iter()
            .filter(|m| matches!(m, Matches::Some(_)))
            .take(2)
            .count()
            > 1;
        let prepared = PreparedPageQuery::new(query, &self.data_type, multi_some_pages);

        let mut results = Vec::with_capacity(pages.len());
        let mut missing: Vec<Matches> = Vec::new();
        for m in pages {
            let page_id = m.page_id();
            if cache_enabled && let Some(page) = self.get_cached_page(page_id).await? {
                metrics.record_index_cache_hit();
                results.push(Self::evaluate_page_matches(
                    &page,
                    m,
                    query,
                    &prepared,
                    track_nulls,
                    metrics,
                )?);
                continue;
            }
            missing.push(m);
        }

        let (missing_ids_only, missing_full) = self.page_lookup.split_ids_only_pages(
            missing,
            can_project_all_ids,
            all_pages_include_nulls,
        );

        if !missing_ids_only.is_empty() || !missing_full.is_empty() {
            let page_reader = self.page_reader();
            let ids_only_fut = page_reader::read_ids_only_pages(
                &page_reader,
                &missing_ids_only,
                self.batch_size,
                metrics,
            );
            let full_fut = async {
                if missing_full.is_empty() {
                    return Ok::<_, Error>(Vec::new());
                }
                self.evaluate_missing_pages(
                    &missing_full,
                    &page_reader,
                    metrics,
                    &mut |subindex, m| {
                        Self::evaluate_page_matches(
                            subindex,
                            m,
                            query,
                            &prepared,
                            track_nulls,
                            metrics,
                        )
                    },
                )
                .await
            };
            let (mut ids_results, mut full_results) = futures::try_join!(ids_only_fut, full_fut)?;
            results.append(&mut ids_results);
            results.append(&mut full_results);
        }

        Ok(PageMatches::assemble_row_addr_set(&results, track_nulls))
    }
}

#[async_trait]
impl ScalarIndex for BTreeIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query
            .as_any()
            .downcast_ref::<SargableQuery>()
            .ok_or_else(|| Error::invalid_input("BTree index requires a SargableQuery"))?;
        let pages = self.matching_pages(query, options)?;
        if pages.len() < MIN_MATCHED_PAGES
            || !self.results_are_row_addresses
            || self.frag_reuse_index.is_some()
            || self.batch_remapper.is_some()
        {
            return self
                .search_pages(query, options, pages, metrics)
                .await
                .map(SearchResult::Exact);
        }

        let capacity = self.index_cache.capacity_bytes().unwrap_or(0);
        let selector = (capacity > 0)
            .then(|| QueryResultKey::new(&self.result_cache.identity, query, options))
            .flatten();
        let key = selector.map(|key| self.index_cache.prepare_key(key));
        if let Some(key) = &key {
            if let Some(result) = self.index_cache.get_with_key(key).await
                && Arc::ptr_eq(&result.identity, &self.result_cache.identity)
            {
                metrics.record_index_cache_hit();
                return Ok(SearchResult::Exact(result.rows.clone()));
            }
            metrics.record_index_cache_miss();
        }

        let rows = self.search_pages(query, options, pages, metrics).await?;
        if let (Some(key), Some(selector)) = (key, selector)
            && self.result_cache.should_admit(&selector)
            && CachedResult::fits(&rows, capacity)
        {
            let result = Arc::new(CachedResult {
                rows: rows.clone(),
                identity: self.result_cache.identity.clone(),
            });
            self.index_cache.insert_with_key(&key, result).await;
        }
        Ok(SearchResult::Exact(rows))
    }

    fn as_ordered(&self) -> Option<&dyn OrderedScalarIndex> {
        Some(self)
    }

    fn lookup<'a>(
        &'a self,
        keys: ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        if keys.data_type() != &self.data_type {
            return Err(Error::invalid_input(format!(
                "btree lookup keys have type {} but the index has type {}",
                keys.data_type(),
                self.data_type
            )));
        }
        if u32::try_from(keys.len()).is_err() {
            return Err(Error::invalid_input(format!(
                "btree lookup takes at most {} keys per call, got {}",
                u32::MAX,
                keys.len()
            )));
        }
        if self.results_are_row_addresses && self.data_type == DataType::UInt64 {
            return self.lookup_u64(keys, metrics);
        }
        let pages = self.page_lookup.candidate_pages_for_values(keys.as_ref())?;

        // FlatIndex re-sorts each loaded page by row id (search builds row
        // masks from that order), so its values can't be binary searched and
        // each candidate page is scanned in full.
        // TODO: benchmark whether value-ordered pages, searched by binary
        // search, would be worth it here.
        let keys_by_value = Arc::new(KeysByValue::try_new(keys)?);
        let results_are_row_addresses = self.results_are_row_addresses;
        // Pages are evaluated (and, when cold, read) a chunk at a time, so each
        // page only records its matched rows; the expansion to one row per
        // matching key happens as the output is consumed.
        let page_matches =
            self.evaluate_pages_stream(pages.into_iter().map(Matches::Some).collect(), metrics, {
                let keys_by_value = keys_by_value.clone();
                move |page, _| {
                    metrics.record_comparisons(page.values().len());
                    keys_by_value.match_page(page.values(), page.ids())
                }
            });
        Ok(page_matches
            .map_ok(move |matches| {
                stream::iter(
                    keys_by_value
                        .clone()
                        .expand(matches, results_are_row_addresses),
                )
            })
            .try_flatten()
            .boxed())
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        // The page streams are `'static`, so the map is shared through an
        // owned translator (the same clone this method always made).
        self.remap_with(RowAddrTranslator::sync(mapping.clone()), dest_store)
            .await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.clone(), dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        // Updating is the single-segment case of a segment merge: union this
        // index's data with `new_data`, re-sort on value, and retrain.
        Self::merge_segments(
            &[Arc::new(self.clone())],
            new_data,
            dest_store,
            &[old_data_filter],
        )
        .await
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(
            TrainingCriteria::new(TrainingOrdering::Values).with_row_addr(),
        )
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        let params = serde_json::to_value(BTreeParameters {
            zone_size: Some(self.batch_size),
            range_id: None,
        })?;
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::BTree).with_params(&params))
    }

    fn training_data_type(&self) -> Option<DataType> {
        Some(self.data_type.clone())
    }
}

struct BatchStats {
    min: ScalarValue,
    max: ScalarValue,
    null_count: u32,
}

fn analyze_batch(batch: &RecordBatch) -> Result<BatchStats> {
    let values = batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?;
    if values.is_empty() {
        return Err(Error::internal(
            "received an empty batch in btree training".to_string(),
        ));
    }
    let min = ScalarValue::try_from_array(&values, 0)
        .map_err(|e| Error::internal(format!("failed to get min value from batch: {}", e)))?;
    let max = ScalarValue::try_from_array(&values, values.len() - 1)
        .map_err(|e| Error::internal(format!("failed to get max value from batch: {}", e)))?;

    Ok(BatchStats {
        min,
        max,
        null_count: values.logical_null_count() as u32,
    })
}

/// A trait that must be implemented by anything that wishes to act as a btree subindex
#[async_trait]
pub trait BTreeSubIndex: Debug + Send + Sync + DeepSizeOf {
    /// Trains the subindex on a single batch of data and serializes it to Arrow
    async fn train(&self, batch: RecordBatch) -> Result<RecordBatch>;

    /// Deserialize a subindex from Arrow
    async fn load_subindex(&self, serialized: RecordBatch) -> Result<Arc<dyn ScalarIndex>>;

    /// Retrieve the data used to originally train this page
    ///
    /// In order to perform an update we need to merge the old data in with the new data which
    /// means we need to access the new data.  Right now this is convenient for flat indices but
    /// we may need to take a different approach if we ever decide to use a sub-index other than
    /// flat
    async fn retrieve_data(&self, serialized: RecordBatch) -> Result<RecordBatch>;

    /// The schema of the subindex when serialized to Arrow
    fn schema(&self) -> &Arc<Schema>;

    /// Given a serialized page, deserialize it, remap the row ids, and re-serialize it
    async fn remap_subindex(
        &self,
        serialized: RecordBatch,
        mapping: &RowAddrRemap,
    ) -> Result<RecordBatch>;
}

struct EncodedBatch {
    stats: BatchStats,
    page_number: u32,
}

async fn train_btree_page(
    batch: RecordBatch,
    batch_idx: u32,
    writer: &mut dyn IndexWriter,
    schema: Arc<Schema>,
) -> Result<EncodedBatch> {
    let stats = analyze_batch(&batch)?;

    // Renames from value/_rowaddr to values/ids
    let trained = RecordBatch::try_new(
        schema.clone(),
        vec![
            batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?.clone(),
            batch.column_by_name(ROW_ADDR).expect_ok()?.clone(),
        ],
    )?;

    writer.write_record_batch(trained).await?;
    Ok(EncodedBatch {
        stats,
        page_number: batch_idx,
    })
}

fn btree_stats_as_batch(stats: Vec<EncodedBatch>, value_type: &DataType) -> Result<RecordBatch> {
    let mins = if stats.is_empty() {
        new_empty_array(value_type)
    } else {
        ScalarValue::iter_to_array(stats.iter().map(|stat| stat.stats.min.clone()))?
    };
    let maxs = if stats.is_empty() {
        new_empty_array(value_type)
    } else {
        ScalarValue::iter_to_array(stats.iter().map(|stat| stat.stats.max.clone()))?
    };
    let null_counts = UInt32Array::from_iter_values(stats.iter().map(|stat| stat.stats.null_count));
    let page_numbers = UInt32Array::from_iter_values(stats.iter().map(|stat| stat.page_number));

    let schema = Arc::new(Schema::new(vec![
        // min and max can be null if the entire batch is null values
        Field::new(BTREE_LOOKUP_MIN_COLUMN, mins.data_type().clone(), true),
        Field::new("max", maxs.data_type().clone(), true),
        Field::new("null_count", null_counts.data_type().clone(), false),
        Field::new("page_idx", page_numbers.data_type().clone(), false),
    ]));

    let columns = vec![
        mins,
        maxs,
        Arc::new(null_counts) as Arc<dyn Array>,
        Arc::new(page_numbers) as Arc<dyn Array>,
    ];

    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Train a btree index from a stream of sorted page-size batches of values and row ids
pub async fn train_btree_index(
    batches_source: SendableRecordBatchStream,
    index_store: &dyn IndexStore,
    batch_size: u64,
    fragment_ids: Option<Vec<u32>>,
    range_id: Option<u32>,
) -> Result<Vec<IndexFile>> {
    let batch_size_usize = checked_batch_size(batch_size).map_err(Error::invalid_input)?;
    // Create `partition_id` for distributed index building.
    // This ID serves as a high-level mask (first 32 bits of a u64) to ensure
    // that index partitions generated by different workers do not conflict.
    // Lance supports two strategies for distributed training: fragment-based and range-based.
    let partition_id = fragment_ids
        .as_ref()
        // --- Fragment-based Partitioning ---
        // Used when training sub-indexes on a fragment-level-split basis. The `partition_id` is
        // derived from `fragment_ids` to associate the index pages with their source fragment.
        .and_then(|frag_ids| frag_ids.first())
        .map(|&first_frag_id| (first_frag_id as u64) << 32)
        // --- Range-based Partitioning ---
        // Built upon data globally sorted by an external compute engine. The `range_id` creates
        // a unique name for the index pages generated by each worker.
        .or_else(|| range_id.map(|id| (id as u64) << 32));

    let flat_schema = Arc::new(Schema::new(vec![
        Field::new(
            BTREE_VALUES_COLUMN,
            batches_source.schema().field(0).data_type().clone(),
            true,
        ),
        Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
    ]));

    let mut sub_index_file = match partition_id {
        None => {
            index_store
                .new_index_file(BTREE_PAGES_NAME, flat_schema.clone())
                .await?
        }
        Some(partition_id) => {
            index_store
                .new_index_file(
                    part_page_data_file_path(partition_id).as_str(),
                    flat_schema.clone(),
                )
                .await?
        }
    };

    let mut encoded_batches = Vec::new();
    let mut batch_idx = 0;

    let value_type = batches_source
        .schema()
        .field_with_name(VALUE_COLUMN_NAME)?
        .data_type()
        .clone();

    let mut batches_source = chunk_concat_stream(batches_source, batch_size_usize);

    while let Some(batch) = batches_source.try_next().await? {
        encoded_batches.push(
            train_btree_page(
                batch,
                batch_idx,
                sub_index_file.as_mut(),
                flat_schema.clone(),
            )
            .await?,
        );
        batch_idx += 1;
    }
    let pages_file = sub_index_file.finish().await?;
    let record_batch = btree_stats_as_batch(encoded_batches, &value_type)?;
    let mut file_schema = record_batch.schema().as_ref().clone();
    file_schema
        .metadata
        .insert(BATCH_SIZE_META_KEY.to_string(), batch_size.to_string());
    file_schema.metadata.insert(
        RANGE_PARTITIONED_META_KEY.to_string(),
        range_id.is_some().to_string(),
    );
    let mut btree_index_file = match partition_id {
        None => {
            index_store
                .new_index_file(BTREE_LOOKUP_NAME, Arc::new(file_schema))
                .await?
        }
        Some(partition_id) => {
            index_store
                .new_index_file(
                    part_lookup_file_path(partition_id).as_str(),
                    Arc::new(file_schema),
                )
                .await?
        }
    };
    btree_index_file.write_record_batch(record_batch).await?;
    let lookup_file = btree_index_file.finish().await?;
    Ok(vec![pages_file, lookup_file])
}

/// The key type a written lookup file declares: the type of its first column,
/// the page minimum.
///
/// `BTreeIndex::load` takes the key type from column 0 of a batch read through
/// this schema, and the lookup merger does the same, so a file whose first
/// column is not `min` is not a layout this build understands. Requiring the
/// name keeps the type reader from answering out of an unrelated column if the
/// layout ever changes.
fn lookup_key_type(lookup: &dyn IndexReader) -> Option<DataType> {
    let schema = lookup.schema();
    let field = schema.fields.first()?;
    (field.name == BTREE_LOOKUP_MIN_COLUMN).then(|| field.data_type())
}

/// The lookup file [`BTreeIndex::load`] reads, with the page file of a
/// single-partition build when that is the layout the segment was written with.
///
/// The second item is only meaningful to `load`, which needs the page file to
/// resolve page numbers. A segment whose files do not match either layout keeps
/// the original `NotFound` rather than resolving to an unrelated file.
async fn open_lookup(store: &dyn IndexStore) -> Result<(Arc<dyn IndexReader>, Option<String>)> {
    match store.open_index_file(BTREE_LOOKUP_NAME).await {
        Ok(page_lookup_file) => Ok((page_lookup_file, None)),
        Err(original_err) if is_missing_lookup_error(&original_err) => {
            let files = store.list_files_with_sizes().await?;
            let Some((lookup_file, page_file)) = find_single_partition_files(&files)? else {
                return Err(original_err);
            };
            Ok((
                store.open_index_file(lookup_file).await?,
                Some(page_file.to_string()),
            ))
        }
        Err(other_err) => Err(other_err),
    }
}

/// Physical summary of a BTree segment read from the lookup and page footers.
#[derive(Debug)]
#[non_exhaustive]
pub struct BTreeScanSummary {
    pub num_pages: u64,
    pub min: Option<ScalarValue>,
    pub max: Option<ScalarValue>,
    pub stored_rows: Option<u64>,
}

/// Read a BTree lookup and, for the current layout, the row count in each page file footer.
pub async fn read_btree_scan_summary(
    store: &dyn IndexStore,
    index_version: u32,
    key_type: &DataType,
) -> Result<Option<BTreeScanSummary>> {
    let (reader, standalone_page) = open_lookup(store).await?;
    if lookup_key_type(reader.as_ref()).as_ref() != Some(key_type) {
        return Ok(None);
    }
    let batch = reader.read_range(0..reader.num_rows(), None).await?;
    if batch.num_columns() < 4 || batch.column(1).data_type() != key_type {
        return Err(Error::corrupt_file_named(
            BTREE_LOOKUP_NAME,
            "invalid BTree lookup columns",
        ));
    }
    let lookup = BTreeLookup::try_new(batch)?;
    let (min, max) = lookup.value_bounds()?;
    let num_pages = lookup.batch.num_rows() as u64;
    // Tables with stable row IDs still write the row-ID domain version.
    // The row key domain does not change how leaf rows are counted.
    let stored_rows = if !matches!(
        index_version,
        BTREE_ROW_ID_DOMAIN_VERSION | BTREE_ROW_ADDR_DOMAIN_VERSION
    ) {
        None
    } else {
        let metadata = &reader.schema().metadata;
        let range_partitioned = metadata
            .get(RANGE_PARTITIONED_META_KEY)
            .map(|value| value.parse::<bool>())
            .transpose()
            .map_err(|error| Error::corrupt_file_named(BTREE_LOOKUP_NAME, error.to_string()))?
            .unwrap_or(DEFAULT_RANGE_PARTITIONED);
        let page_files = if let Some(page) = standalone_page {
            vec![page]
        } else if range_partitioned {
            let counts = metadata
                .get(PAGE_NUM_PER_RANGE_PARTITION_META_KEY)
                .ok_or_else(|| {
                    Error::corrupt_file_named(
                        BTREE_LOOKUP_NAME,
                        "missing range partition page counts",
                    )
                })?;
            let counts: Vec<(u64, u32)> = serde_json::from_str(counts)?;
            let mut ids = std::collections::HashSet::with_capacity(counts.len());
            if !counts.iter().all(|(id, _)| ids.insert(*id))
                || counts
                    .iter()
                    .map(|(_, count)| u64::from(*count))
                    .sum::<u64>()
                    != num_pages
            {
                return Err(Error::corrupt_file_named(
                    BTREE_LOOKUP_NAME,
                    "invalid range partition page counts",
                ));
            }
            counts
                .into_iter()
                .map(|(id, _)| part_page_data_file_path(id))
                .collect()
        } else {
            vec![BTREE_PAGES_NAME.to_owned()]
        };
        let mut rows = 0u64;
        for path in page_files {
            let reader = store.open_index_file(&path).await?;
            rows = rows.checked_add(reader.num_rows() as u64).ok_or_else(|| {
                Error::corrupt_file_named(&path, "BTree leaf row count overflows u64")
            })?;
        }
        Some(rows)
    };
    Ok(Some(BTreeScanSummary {
        num_pages,
        min,
        max,
        stored_rows,
    }))
}

fn find_single_partition_files(files: &[super::IndexFile]) -> Result<Option<(&str, &str)>> {
    let lookup_files = files
        .iter()
        .filter_map(|file| {
            (file.path.starts_with("part_") && file.path.ends_with("_page_lookup.lance"))
                .then_some(file.path.as_str())
        })
        .collect::<Vec<_>>();
    let page_files = files
        .iter()
        .filter_map(|file| {
            (file.path.starts_with("part_") && file.path.ends_with("_page_data.lance"))
                .then_some(file.path.as_str())
        })
        .collect::<Vec<_>>();

    if lookup_files.len() != 1 || page_files.len() != 1 {
        return Ok(None);
    }

    let lookup_partition_id = extract_partition_id(lookup_files[0])?;
    let page_partition_id = extract_partition_id(page_files[0])?;
    if lookup_partition_id != page_partition_id {
        return Ok(None);
    }

    Ok(Some((lookup_files[0], page_files[0])))
}

fn is_missing_lookup_error(err: &Error) -> bool {
    matches!(err, Error::NotFound { .. })
        || matches!(
            err,
            Error::IO { source, .. }
                if source
                    .downcast_ref::<ObjectStoreError>()
                    .map(|os_err| matches!(os_err, ObjectStoreError::NotFound { .. }))
                    .unwrap_or(false)
        )
}

/// Merge multiple partition page / lookup files into a complete metadata file
///
/// In a distributed environment, each worker node writes partition page / lookup file for the partitions it processes,
/// and this function merges these files into a final metadata file.
/// - For fragment-based indices, it performs a full K-way sort-merge of page files to create new global page and lookup files.
/// - For range-based indices, it concatenates lookup files, as data is already globally sorted.
async fn merge_metadata_files(
    store: &dyn IndexStore,
    part_page_files: &[String],
    part_lookup_files: &[String],
    batch_readhead: Option<usize>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    if part_lookup_files.is_empty() || part_page_files.is_empty() {
        return Err(Error::internal(
            "No partition files provided for merging".to_string(),
        ));
    }

    // Step 1: Create lookup map for page files by partition ID
    if part_lookup_files.len() != part_page_files.len() {
        return Err(Error::internal(format!(
            "Number of partition lookup files ({}) does not match number of partition page files ({})",
            part_lookup_files.len(),
            part_page_files.len()
        )));
    }
    let mut page_files_map = HashMap::new();
    for page_file in part_page_files {
        let partition_id = extract_partition_id(page_file)?;
        page_files_map.insert(partition_id, page_file);
    }

    // Step 2: Validate that all lookup files have corresponding page files
    for lookup_file in part_lookup_files {
        let partition_id = extract_partition_id(lookup_file)?;
        if !page_files_map.contains_key(&partition_id) {
            return Err(Error::internal(format!(
                "No corresponding page file found for lookup file: {} (partition_id: {})",
                lookup_file, partition_id
            )));
        }
    }

    // Step 3: Extract shared metadata and generate lookup_schema
    let first_lookup_reader = store.open_index_file(&part_lookup_files[0]).await?;
    let batch_size = parse_batch_size(
        &first_lookup_reader.schema().metadata,
        "BTree partition lookup metadata",
    )?;
    let range_partitioned = first_lookup_reader
        .schema()
        .metadata
        .get(RANGE_PARTITIONED_META_KEY)
        .map(|bs| bs.parse().unwrap_or(DEFAULT_RANGE_PARTITIONED))
        .unwrap_or(DEFAULT_RANGE_PARTITIONED);

    // Get the value type from lookup schema (min column)
    let value_type = first_lookup_reader
        .schema()
        .fields
        .first()
        .unwrap()
        .data_type();

    let mut metadata = HashMap::new();
    metadata.insert(BATCH_SIZE_META_KEY.to_string(), batch_size.to_string());
    let lookup_schema = Arc::new(Schema::new(vec![
        Field::new(BTREE_LOOKUP_MIN_COLUMN, value_type.clone(), true),
        Field::new("max", value_type.clone(), true),
        Field::new("null_count", DataType::UInt32, false),
        Field::new("page_idx", DataType::UInt32, false),
    ]));

    // Step 4: Merge pages and lookups and generate new index files
    if range_partitioned {
        merge_range_partitioned_lookups(
            store,
            part_lookup_files,
            lookup_schema,
            metadata,
            batch_size,
            batch_readhead,
            progress,
        )
        .await
        .map(|file| vec![file])
    } else {
        merge_pages_and_lookups(
            store,
            part_page_files,
            part_lookup_files,
            &page_files_map,
            lookup_schema,
            metadata,
            batch_size,
            batch_readhead,
            progress,
        )
        .await
    }
}

/// Merges multiple lookup files from a range-partitioned index into a single, unified lookup file.
///
/// A range-partitioned B-Tree index creates a separate `page_lookup.lance` file for
/// each partition. Each of these files has its own local `page_idx` column, where the indices
/// start from 0.
///
/// This function's primary goal is to combine these separate files into one large
/// `page_lookup.lance` file. To do this, it remaps the local `page_idx` from each partition
/// file into a contiguous, global `page_idx` space. It processes partition files sequentially,
/// calculating an offset based on the number of pages in all previously processed partitions.
///
/// **The reverse operation occurs when the B-Tree index is loaded**: a global `page_idx` is translated
/// back into a `(partition_id, local_page_idx)` tuple. This translation is made possible by the
/// metadata stored under the `PAGE_NUM_PER_RANGE_PARTITION_META_KEY`, which this function
/// is responsible for writing.
///
/// # Examples
///
/// If we have two partition lookup files:
/// - `part_0_page_lookup.lance`: Contains 3 pages. Its `page_idx` column is `[0, 1, 2]`.
/// - `part_1_page_lookup.lance`: Contains 4 pages. Its `page_idx` column is `[0, 1, 2, 3]`.
///
/// The merge process works as follows:
/// 1. Process `part_0`: The offset is 0. The indices `[0, 1, 2]` are written as is.
/// 2. Process `part_1`: The offset is 3 and the local indices `[0, 1, 2, 3]` are remapped
///    by adding the offset, resulting in `[3, 4, 5, 6]`.
///
/// The final, merged `_page_lookup.lance` will have a single `page_idx` column containing
/// `[0, 1, 2, 3, 4, 5, 6]`.
async fn merge_range_partitioned_lookups(
    store: &dyn IndexStore,
    part_lookup_files: &[String],
    lookup_schema: Arc<Schema>,
    mut metadata: HashMap<String, String>,
    batch_size: u64,
    batch_readhead: Option<usize>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexFile> {
    let sorted_part_lookup_files = sort_files_by_partition_id(part_lookup_files)?;
    let mut lookup_file = store
        .new_index_file(BTREE_LOOKUP_NAME, lookup_schema)
        .await?;

    // stores partition id and the number of pages in that partition
    let mut pages_per_file: Vec<(u64, u32)> = Vec::with_capacity(sorted_part_lookup_files.len());
    let mut num_pages_written = 0u32;

    progress
        .stage_start(
            "merge_lookups",
            Some(sorted_part_lookup_files.len() as u64),
            "files",
        )
        .await?;

    for (idx, (part_id, part_lookup_file)) in sorted_part_lookup_files.into_iter().enumerate() {
        let lookup_reader = store.open_index_file(&part_lookup_file).await?;
        let mut stream = lookup_reader
            .clone()
            .read_record_batch_stream(
                batch_size,
                u32::try_from(batch_readhead.unwrap_or(1)).unwrap_or(u32::MAX),
            )
            .await?;
        while let Some(original_batch) = stream.try_next().await? {
            let modified_batch = add_offset_to_page_idx(&original_batch, num_pages_written)?;
            lookup_file.write_record_batch(modified_batch).await?;
        }
        pages_per_file.push((part_id, lookup_reader.num_rows() as u32));
        num_pages_written += lookup_reader.num_rows() as u32;
        progress
            .stage_progress("merge_lookups", idx as u64 + 1)
            .await?;
    }

    metadata.insert(RANGE_PARTITIONED_META_KEY.to_string(), "true".to_string());
    metadata.insert(
        PAGE_NUM_PER_RANGE_PARTITION_META_KEY.to_string(),
        serde_json::to_string(&pages_per_file)?,
    );

    let lookup_file = lookup_file.finish_with_metadata(metadata).await?;
    progress.stage_complete("merge_lookups").await?;

    // In this mode, we only clean up lookup files, and page files are untouched.
    cleanup_partition_files(store, part_lookup_files, &[]).await;
    Ok(lookup_file)
}

/// Merges partition files using a K-way sort-merge algorithm.
///
/// This function assumes its inputs have been pre-validated. It reads from all
/// partitioned page files simultaneously, merges them into a single sorted stream,
/// writes a new global page file, and generates a corresponding global lookup file.
#[allow(clippy::too_many_arguments)]
async fn merge_pages_and_lookups(
    store: &dyn IndexStore,
    part_page_files: &[String],
    part_lookup_files: &[String],
    page_files_map: &HashMap<u64, &String>,
    lookup_schema: Arc<Schema>,
    metadata: HashMap<String, String>,
    batch_size: u64,
    batch_readhead: Option<usize>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    // Create a new global page file
    let partition_id = extract_partition_id(part_lookup_files[0].as_str())?;
    let page_file = page_files_map.get(&partition_id).unwrap();
    let page_reader = store.open_index_file(page_file).await?;
    let page_schema = page_reader.schema().clone();

    let arrow_schema = Arc::new(Schema::from(&page_schema));
    let mut page_file = store
        .new_index_file(BTREE_PAGES_NAME, arrow_schema.clone())
        .await?;
    progress.stage_start("merge_pages", None, "pages").await?;
    let lookup_entries = merge_pages(
        part_lookup_files,
        page_files_map,
        store,
        batch_size,
        &mut page_file,
        arrow_schema.clone(),
        batch_readhead,
        progress.clone(),
    )
    .await?;
    let page_file = page_file.finish().await?;
    progress.stage_complete("merge_pages").await?;

    let lookup_batch = RecordBatch::try_new(
        lookup_schema.clone(),
        vec![
            ScalarValue::iter_to_array(lookup_entries.iter().map(|(min, _, _, _)| min.clone()))?,
            ScalarValue::iter_to_array(lookup_entries.iter().map(|(_, max, _, _)| max.clone()))?,
            Arc::new(UInt32Array::from_iter_values(
                lookup_entries
                    .iter()
                    .map(|(_, _, null_count, _)| *null_count),
            )),
            Arc::new(UInt32Array::from_iter_values(
                lookup_entries.iter().map(|(_, _, _, page_idx)| *page_idx),
            )),
        ],
    )?;
    let mut lookup_file = store
        .new_index_file(BTREE_LOOKUP_NAME, lookup_schema)
        .await?;
    progress
        .stage_start("write_lookup_file", Some(1), "files")
        .await?;
    lookup_file.write_record_batch(lookup_batch).await?;
    let lookup_file = lookup_file.finish_with_metadata(metadata).await?;
    progress.stage_progress("write_lookup_file", 1).await?;
    progress.stage_complete("write_lookup_file").await?;

    // After successfully writing the merged files, delete all partition files
    // Only perform deletion after files are successfully written, ensuring debug information is not lost in case of failure
    cleanup_partition_files(store, part_lookup_files, part_page_files).await;

    Ok(vec![page_file, lookup_file])
}

// Adjust local_page_idx_ in each look-up file to create a contiguous global_page_idx
fn add_offset_to_page_idx(batch: &RecordBatch, offset: u32) -> Result<RecordBatch> {
    let (page_idx_pos, _) = batch.schema().column_with_name("page_idx").ok_or_else(|| {
        Error::internal("Column 'page_idx' not found in RecordBatch schema".to_string())
    })?;
    let page_idx_array = batch
        .column(page_idx_pos)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| {
            Error::internal("Failed to downcast 'page_idx' column to UInt32Array".to_string())
        })?;
    let offset_array = UInt32Array::from(vec![offset; page_idx_array.len()]);
    let new_page_idx_array_ref = add(page_idx_array, &offset_array)?;
    let mut new_columns = batch.columns().to_vec();
    new_columns[page_idx_pos] = new_page_idx_array_ref;
    let new_batch = RecordBatch::try_new(batch.schema(), new_columns)?;
    Ok(new_batch)
}

/// Merge pages using Datafusion's SortPreservingMergeExec
/// which implements a K-way merge algorithm with fixed-size output batches
#[allow(clippy::too_many_arguments)]
async fn merge_pages(
    part_lookup_files: &[String],
    page_files_map: &HashMap<u64, &String>,
    store: &dyn IndexStore,
    batch_size: u64,
    page_file: &mut Box<dyn IndexWriter>,
    arrow_schema: Arc<Schema>,
    batch_readhead: Option<usize>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<Vec<(ScalarValue, ScalarValue, u32, u32)>> {
    let mut lookup_entries = Vec::new();
    let mut page_idx = 0u32;

    debug!(
        "Starting SortPreservingMerge with {} partitions",
        part_lookup_files.len()
    );

    let value_field = arrow_schema.field(0).clone().with_name(VALUE_COLUMN_NAME);
    let row_addr_field = arrow_schema.field(1).clone().with_name(ROW_ADDR);
    let stream_schema = Arc::new(Schema::new(vec![value_field, row_addr_field]));

    // Create execution plans for each stream
    let mut inputs: Vec<Arc<dyn ExecutionPlan>> = Vec::new();
    for lookup_file in part_lookup_files {
        let partition_id = extract_partition_id(lookup_file)?;
        let page_file_name = (*page_files_map.get(&partition_id).ok_or_else(|| {
            Error::internal(format!(
                "Page file not found for partition ID: {}",
                partition_id
            ))
        })?)
        .clone();

        let reader = store.open_index_file(&page_file_name).await?;

        let stream = reader
            .read_record_batch_stream(
                batch_size,
                u32::try_from(batch_readhead.unwrap_or(1)).unwrap_or(u32::MAX),
            )
            .await?
            .map_err(DataFusionError::from)
            .boxed();

        let sendable_stream =
            Box::pin(RecordBatchStreamAdapter::new(stream_schema.clone(), stream));
        inputs.push(Arc::new(OneShotExec::new(sendable_stream)));
    }

    // Create Union execution plan to combine all partitions
    let union_inputs = UnionExec::try_new(inputs)?;

    // Create SortPreservingMerge execution plan
    let value_column_index = stream_schema.index_of(VALUE_COLUMN_NAME)?;
    let sort_expr = PhysicalSortExpr {
        expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_column_index)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };

    let merge_exec = Arc::new(SortPreservingMergeExec::new(
        [sort_expr].into(),
        union_inputs,
    ));

    let unchunked = execute_plan(
        merge_exec,
        LanceExecutionOptions {
            use_spilling: false,
            ..Default::default()
        },
    )?;

    // Use chunk_concat_stream to ensure fixed batch sizes
    let mut chunked_stream = chunk_concat_stream(unchunked, batch_size as usize);

    // Process chunked stream
    while let Some(batch) = chunked_stream.try_next().await? {
        let writer_batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![batch.column(0).clone(), batch.column(1).clone()],
        )?;

        page_file.write_record_batch(writer_batch).await?;

        let min_val = ScalarValue::try_from_array(batch.column(0), 0)?;
        let max_val = ScalarValue::try_from_array(batch.column(0), batch.num_rows() - 1)?;
        let null_count = batch.column(0).logical_null_count() as u32;

        lookup_entries.push((min_val, max_val, null_count, page_idx));
        page_idx += 1;
        progress
            .stage_progress("merge_pages", page_idx as u64)
            .await?;
    }

    Ok(lookup_entries)
}

// Sorts file paths by the partition ID extracted from file name.
fn sort_files_by_partition_id(part_files: &[String]) -> Result<Vec<(u64, String)>> {
    let mut files_with_ids: Vec<(u64, &String)> = part_files
        .iter()
        .map(|file| extract_partition_id(file).map(|id| (id, file)))
        .collect::<Result<Vec<_>>>()?;

    files_with_ids.sort_unstable_by_key(|k| k.0);

    let sorted_files = files_with_ids
        .into_iter()
        .map(|(id, file)| (id, file.clone()))
        .collect();

    Ok(sorted_files)
}

/// Extract partition ID from partition file name
/// Expected format: "part_{partition_id}_{suffix}.lance"
fn extract_partition_id(filename: &str) -> Result<u64> {
    if !filename.starts_with("part_") {
        return Err(Error::internal(format!(
            "Invalid partition file name format: {}",
            filename
        )));
    }

    let parts: Vec<&str> = filename.split('_').collect();
    if parts.len() < 3 {
        return Err(Error::internal(format!(
            "Invalid partition file name format: {}",
            filename
        )));
    }

    parts[1].parse::<u64>().map_err(|_| {
        Error::internal(format!(
            "Failed to parse partition ID from filename: {}",
            filename
        ))
    })
}

/// Clean up partition files after successful merge
///
/// This function safely deletes partition lookup and page files after a successful merge operation.
/// File deletion failures are logged but do not affect the overall success of the merge operation.
async fn cleanup_partition_files(
    store: &dyn IndexStore,
    part_lookup_files: &[String],
    part_page_files: &[String],
) {
    // Clean up partition lookup files
    for file_name in part_lookup_files {
        cleanup_single_file(
            store,
            file_name,
            "part_",
            "_page_lookup.lance",
            "partition lookup",
        )
        .await;
    }

    // Clean up partition page files
    for file_name in part_page_files {
        cleanup_single_file(
            store,
            file_name,
            "part_",
            "_page_data.lance",
            "partition page",
        )
        .await;
    }
}

/// Helper function to clean up a single partition file
///
/// Performs safety checks on the filename pattern before attempting deletion.
async fn cleanup_single_file(
    store: &dyn IndexStore,
    file_name: &str,
    expected_prefix: &str,
    expected_suffix: &str,
    file_type: &str,
) {
    if file_name.starts_with(expected_prefix) && file_name.ends_with(expected_suffix) {
        match store.delete_index_file(file_name).await {
            Ok(()) => {
                debug!("Successfully deleted {} file: {}", file_type, file_name);
            }
            Err(e) => {
                warn!(
                    "Failed to delete {} file '{}': {}. \
                    This does not affect the merge operation, but may leave \
                    partition files that should be cleaned up manually.",
                    file_type, file_name, e
                );
            }
        }
    } else {
        // If the filename doesn't match the expected format, log a warning but don't attempt deletion
        warn!(
            "Skipping deletion of file '{}' as it does not match the expected \
            {} file pattern ({}*{})",
            file_name, file_type, expected_prefix, expected_suffix
        );
    }
}

pub(crate) fn part_page_data_file_path(partition_id: u64) -> String {
    format!("part_{}_{}", partition_id, BTREE_PAGES_NAME)
}

pub(crate) fn part_lookup_file_path(partition_id: u64) -> String {
    format!("part_{}_{}", partition_id, BTREE_LOOKUP_NAME)
}

/// Parameters for a btree index
#[derive(Debug, Serialize, Deserialize)]
pub struct BTreeParameters {
    /// The number of rows to include in each zone
    pub zone_size: Option<u64>,

    /// DEPRECATED: range-based distributed BTree building has been retired.
    /// Setting this to `Some(..)` now emits a warning and is ignored at build time
    /// (see `BTreeIndexPlugin::train_index`). Build one segment per worker and
    /// commit them with `commit_existing_index_segments(...)`, optionally
    /// consolidating with `merge_existing_index_segments(...)`. The field is
    /// retained (rather than removed) so the plugin can detect stale `range_id`
    /// inputs and warn loudly instead of serde silently dropping an unknown field.
    ///
    /// Historically, this was the ordinal ID of a globally sorted range
    /// partition. Lance used it to write `part_*` BTree files that were later
    /// merged by `merge_index_metadata`. That flow has been retired. A
    /// pre-sorted training stream is still accepted, but this field no longer
    /// affects file names, commit behavior, or query semantics.
    pub range_id: Option<u32>,
}

struct BTreeTrainingRequest {
    parameters: BTreeParameters,
    criteria: TrainingCriteria,
}

impl BTreeTrainingRequest {
    pub fn new(parameters: BTreeParameters) -> Self {
        Self {
            parameters,
            // BTree indexes need data sorted by the value column, and store
            // physical row addresses rather than row ids, so an FRI can repair
            // them after a rewrite.
            criteria: TrainingCriteria::new(TrainingOrdering::Values).with_row_addr(),
        }
    }
}

impl TrainingRequest for BTreeTrainingRequest {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

#[derive(Debug, Default)]
pub struct BTreeIndexPlugin;

#[async_trait]
impl BasicTrainer for BTreeIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        if field.data_type().is_nested() {
            return Err(Error::invalid_input_source(
                "A btree index can only be created on a non-nested field.".into(),
            ));
        }

        let params = serde_json::from_str::<BTreeParameters>(params)?;
        if let Some(zone_size) = params.zone_size
            && zone_size == 0
        {
            return Err(Error::invalid_input_source(
                format!("BTree zone_size must be greater than zero, got {zone_size}").into(),
            ));
        }
        Ok(Box::new(BTreeTrainingRequest::new(params)))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let request = request
            .as_any()
            .downcast_ref::<BTreeTrainingRequest>()
            .unwrap();
        if request.parameters.range_id.is_some() {
            // `range_id` is deprecated and now ignored. A pre-sorted data stream is
            // still supported (pass it as the training data), but `range_id` no longer
            // needs to be set: each build now produces one canonical segment, and
            // distribution is handled by the segmented-index APIs. The field will be
            // removed in a future release.
            warn!(
                "BTree `range_id` is deprecated and now ignored; a pre-sorted data \
                 stream is still supported, but `range_id` no longer needs to be passed. \
                 Use the segmented-index APIs instead (build per-fragment segments, then \
                 commit_existing_index_segments(...) / merge_existing_index_segments(...)). \
                 The `range_id` field will be removed in a future release."
            );
        }
        let data = stage_until_first_batch(progress.as_ref(), "sort_values", data).await?;
        progress
            .stage_start("write_btree_index", None, "files")
            .await?;
        let files = train_btree_index(
            data,
            index_store,
            request
                .parameters
                .zone_size
                .unwrap_or(DEFAULT_BTREE_BATCH_SIZE),
            None,
            None,
        )
        .await?;
        progress.stage_complete("write_btree_index").await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default())
                .unwrap(),
            index_version: BTREE_INDEX_VERSION,
            files,
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for BTreeIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "BTree"
    }

    fn provides_exact_answer(&self) -> bool {
        true
    }

    fn ordering_capability(&self, _index_details: &prost_types::Any) -> IndexOrderingCapability {
        IndexOrderingCapability::Bidirectional
    }

    fn version(&self) -> u32 {
        BTREE_INDEX_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(SargableQueryParser::new(
            index_name,
            self.name().to_string(),
            false,
        )))
    }

    fn query_domain_recovery_support(&self, _index_details: &prost_types::Any) -> Option<bool> {
        Some(true)
    }

    async fn recover_query_domain(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
        _index_version: u32,
        index_store: Arc<dyn IndexStore>,
    ) -> Result<Option<(Box<dyn ScalarQueryParser>, QueryDomain)>> {
        // The key type is in the lookup file's schema, so answering costs one
        // file open and no row reads.
        let (lookup, _) = open_lookup(index_store.as_ref()).await?;
        let Some(data_type) = lookup_key_type(lookup.as_ref()) else {
            return Ok(None);
        };
        let Some(parser) = self.new_query_parser(index_name, index_details) else {
            return Ok(None);
        };
        Ok(Some((
            parser,
            QueryDomain {
                data_type,
                identity: None,
            },
        )))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= BTREE_ROW_ADDR_DOMAIN_VERSION;
        Ok(BTreeIndex::load(
            index_store,
            frag_reuse_index,
            cache,
            results_are_row_addresses,
        )
        .await? as Arc<dyn ScalarIndex>)
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= BTREE_ROW_ADDR_DOMAIN_VERSION;
        Ok(BTreeIndex::load_with_remapping(
            index_store,
            remapping,
            cache,
            results_are_row_addresses,
        )
        .await?)
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&BTreeIndexStateKey).await else {
            return Ok(None);
        };
        Ok(Some(state.reconstruct(
            index_store,
            cache,
            frag_reuse_index,
        )?))
    }

    async fn put_in_cache(
        &self,
        _index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        let state = BTreeIndexState::from_index(index.as_ref())?;
        cache
            .insert_with_key(&BTreeIndexStateKey, Arc::new(state))
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        single_flight_open(
            cache,
            BTreeIndexStateKey,
            load,
            BTreeIndexState::from_index,
            move |state| state.reconstruct(index_store, cache, frag_reuse_index),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use std::sync::atomic::Ordering;
    use std::{
        collections::{HashMap, HashSet},
        ops::Bound,
        sync::Arc,
    };

    use arrow::datatypes::{Float32Type, Float64Type, Int32Type, UInt64Type};
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float64Array, Int8DictionaryArray, Int32Array,
        Int64Array, StringArray, UInt64Array, cast::AsArray, new_empty_array, new_null_array,
        record_batch,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::{DataFusionError, ScalarValue};
    use datafusion_execution::{SendableRecordBatchStream, TaskContext};
    use datafusion_physical_expr::{PhysicalSortExpr, expressions::col};
    use datafusion_physical_plan::{
        ExecutionPlan, sorts::sort::SortExec, stream::RecordBatchStreamAdapter,
    };
    use futures::TryStreamExt;
    use futures::stream;
    use lance_core::cache::LanceCache;
    use lance_core::deepsize::DeepSizeOf;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_datafusion_exec::{chunker::break_stream, datagen::DatafusionDatagenExt};
    use lance_datagen::{ArrayGeneratorExt, BatchCount, RowCount, array, gen_batch};
    use lance_io::object_store::ObjectStore;
    use lance_select::{RowAddrTreeMap, RowSetOps};
    use object_store::path::Path;
    use roaring::RoaringTreemap;
    use uuid::Uuid;

    use crate::Index;
    use crate::frag_reuse::{
        CompactFragReuseIndex, CompactFragReuseIndexHandle, FragDigest, FragReuseGroup,
        FragReuseIndexDetails, FragReuseVersion,
    };
    use crate::metrics::LocalMetricsCollector;
    use crate::progress::{IndexBuildProgress, noop_progress};
    use crate::{
        metrics::NoOpMetricsCollector,
        pbold,
        scalar::{
            IndexStore, LOOKUP_BATCH_SIZE, OldIndexDataFilter, RowIdRemapper, SargableQuery,
            ScalarIndex, SearchOptions, SearchResult,
            btree::{
                BTREE_INDEX_VERSION, BTREE_PAGES_NAME, BTREE_ROW_ADDR_DOMAIN_VERSION, BTreeIndex,
            },
            lance_format::LanceIndexStore,
            lookup_test_util::{CompactedToFragmentOne, lookup_pairs},
        },
    };

    use super::{
        BATCH_SIZE_META_KEY, BTREE_IDS_COLUMN, BTREE_LOOKUP_NAME, BTreeIndexPlugin,
        BTreeIndexState, BTreeLookup, BTreePageKey, DEFAULT_BTREE_BATCH_SIZE, FlatIndex,
        LookupKeys, Matches, OrderableScalarValue, PAGE_PREFETCH_CHUNK_SIZE, PageQuery,
        part_lookup_file_path, part_page_data_file_path, train_btree_index,
    };
    use crate::scalar::registry::{BasicTrainer, ScalarIndexPlugin};
    use arrow_array::RecordBatch;
    use lance_core::cache::{CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey};

    /// Serialize a `BTreeIndexState` body (no envelope) for tests.
    fn serialize_state(state: &BTreeIndexState) -> Vec<u8> {
        let mut buf = Vec::new();
        state
            .serialize(&mut CacheEntryWriter::new(&mut buf))
            .unwrap();
        buf
    }

    /// Deserialize a `BTreeIndexState` body (no envelope) for tests.
    fn deserialize_state(buf: Vec<u8>) -> lance_core::Result<BTreeIndexState> {
        let data = bytes::Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, BTreeIndexState::CURRENT_VERSION);
        BTreeIndexState::deserialize(&mut reader)
    }
    use rangemap::RangeInclusiveMap;

    lance_testing::define_stage_event_progress!(
        RecordingProgress,
        IndexBuildProgress,
        lance_core::Result<()>
    );

    #[test]
    fn test_btree_rejects_zero_zone_size() {
        let params = r#"{"zone_size":0}"#;
        let field = Field::new("value", DataType::Int64, true);

        let Err(error) = BTreeIndexPlugin.new_training_request(params, &field) else {
            panic!("zero zone size must be rejected");
        };

        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("zone_size"));
    }

    #[tokio::test]
    async fn test_btree_load_rejects_zero_batch_size_metadata() {
        let tmpdir = TempObjDir::default();
        let store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.as_ref().clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let lookup_batch = sample_lookup_batch();
        let mut writer = store
            .new_index_file(BTREE_LOOKUP_NAME, lookup_batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(lookup_batch).await.unwrap();
        writer
            .finish_with_metadata(HashMap::from([(
                BATCH_SIZE_META_KEY.to_string(),
                "0".to_string(),
            )]))
            .await
            .unwrap();

        let result = BTreeIndex::load(Arc::new(store), None, &LanceCache::no_cache(), true).await;
        let Err(error) = result else {
            panic!("zero batch size metadata must be rejected");
        };

        assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
        assert!(error.to_string().contains("batch_size"));
    }

    #[tokio::test]
    async fn test_direct_writer_rejects_zero_batch_size() {
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(3), BatchCount::from(1));
        let tmpdir = TempObjDir::default();
        let store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.as_ref().clone(),
            Arc::new(LanceCache::no_cache()),
        );

        let error = train_btree_index(stream, &store, 0, None, None)
            .await
            .unwrap_err();

        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("batch_size"));
    }

    #[test]
    fn test_scalar_value_size() {
        let size_of_i32 = OrderableScalarValue(ScalarValue::Int32(Some(0))).deep_size_of();
        let size_of_many_i32 = OrderableScalarValue(ScalarValue::FixedSizeList(Arc::new(
            FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(
                vec![Some(vec![Some(0); 128])],
                128,
            ),
        )))
        .deep_size_of();

        // deep_size_of should account for the rust type overhead
        assert!(size_of_i32 > 4);
        assert!(size_of_many_i32 > 128 * 4);
    }

    #[test]
    fn test_orderable_dictionary_cmp() {
        use arrow_schema::DataType;
        use std::cmp::Ordering;

        let dict = |s: &str, key: DataType| {
            OrderableScalarValue(ScalarValue::Dictionary(
                Box::new(key),
                Box::new(ScalarValue::Utf8(Some(s.to_string()))),
            ))
        };

        // Dictionary scalars are ordered by their underlying value, regardless
        // of the key type. This is exercised when loading a scalar index built
        // on a dictionary-encoded column into a BTreeMap.
        assert_eq!(
            dict("a", DataType::Int16).cmp(&dict("b", DataType::Int16)),
            Ordering::Less
        );
        assert_eq!(
            dict("b", DataType::Int32).cmp(&dict("b", DataType::Int16)),
            Ordering::Equal
        );

        // A non-null dictionary value sorts after null.
        assert_eq!(
            dict("a", DataType::Int16).cmp(&OrderableScalarValue(ScalarValue::Null)),
            Ordering::Greater
        );
    }

    #[tokio::test]
    async fn test_null_ids() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Generate 50,000 rows of random data with 80% nulls
        let stream = gen_batch()
            .col(
                "value",
                array::rand::<Float32Type>().with_nulls(&[true, false, false, false, false]),
            )
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(5000), BatchCount::from(10));

        train_btree_index(stream, test_store.as_ref(), 5000, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(index.page_lookup.null_pages.len(), 10);

        let remap_dir = TempObjDir::default();
        let remap_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            remap_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Remap with a no-op mapping.  The remapped index should be identical to the original
        index
            .remap(&RowAddrRemap::empty(), remap_store.as_ref())
            .await
            .unwrap();

        let remap_index =
            BTreeIndex::load(remap_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        assert_eq!(remap_index.page_lookup, index.page_lookup);

        let original_pages = test_store.open_index_file(BTREE_PAGES_NAME).await.unwrap();
        let remapped_pages = remap_store.open_index_file(BTREE_PAGES_NAME).await.unwrap();

        assert_eq!(original_pages.num_rows(), remapped_pages.num_rows());

        let original_data = original_pages
            .read_record_batch(0, original_pages.num_rows() as u64)
            .await
            .unwrap();
        let remapped_data = remapped_pages
            .read_record_batch(0, remapped_pages.num_rows() as u64)
            .await
            .unwrap();

        assert_eq!(original_data, remapped_data);
    }

    #[tokio::test]
    async fn test_nan_ordering() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let values = vec![
            0.0,
            1.0,
            2.0,
            3.0,
            f64::NAN,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ];

        // This is a bit overkill but we've had bugs in the past where DF's sort
        // didn't agree with Arrow's sort so we do an end-to-end test here
        // and use DF to sort the data like we would in a real dataset.
        let data = gen_batch()
            .col("value", array::cycle::<Float64Type>(values.clone()))
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(10), BatchCount::from(100));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        for (idx, value) in values.into_iter().enumerate() {
            let query = SargableQuery::Equals(ScalarValue::Float64(Some(value)));
            let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
            assert_eq!(
                result,
                SearchResult::exact(RowAddrTreeMap::from_iter(((idx as u64)..1000).step_by(7)))
            );
        }
    }

    #[tokio::test]
    async fn test_contains_keys_matches_search() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 1000 distinct Int32 values [0, 1000), spread across many small pages
        // (batch_size 64) so the keys below exercise multi-page grouping.
        let data = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(100), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Present (range ends, mid, and adjacent values that straddle page
        // boundaries), interleaved with absent (below/above range, and a gap).
        let keys: Vec<i32> = vec![0, 999, 500, 1, 998, -1, 1000, 1500, 250, 251, 7, 64, 63, 65];
        let scalar_keys: Vec<ScalarValue> =
            keys.iter().map(|k| ScalarValue::Int32(Some(*k))).collect();

        let batched = index
            .contains_keys(&scalar_keys, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Oracle: the per-key Equals search the batched path replaces.
        let mut oracle = Vec::with_capacity(keys.len());
        for k in &scalar_keys {
            let result = index
                .search(&SargableQuery::Equals(k.clone()), &NoOpMetricsCollector)
                .await
                .unwrap();
            oracle.push(!result.row_addrs().is_empty());
        }
        assert_eq!(
            batched, oracle,
            "contains_keys must agree with per-key Equals search; keys={keys:?}"
        );

        // And both must match ground truth: [0, 1000) present, others absent.
        let expected: Vec<bool> = keys.iter().map(|k| (0..1000).contains(k)).collect();
        assert_eq!(batched, expected);

        // Empty input → empty mask.
        assert!(
            index
                .contains_keys(&[], &NoOpMetricsCollector)
                .await
                .unwrap()
                .is_empty()
        );

        // A null key maps to false (and must not panic).
        let with_null = vec![ScalarValue::Int32(Some(5)), ScalarValue::Int32(None)];
        assert_eq!(
            index
                .contains_keys(&with_null, &NoOpMetricsCollector)
                .await
                .unwrap(),
            vec![true, false]
        );
    }

    /// Every `(key position, row id)` pair where the key equals the row's value.
    fn brute_force_lookup(
        values: &dyn Array,
        row_ids: &[u64],
        keys: &dyn Array,
    ) -> Vec<(u32, u64)> {
        let mut pairs = Vec::new();
        for key_idx in (0..keys.len()).filter(|idx| keys.is_valid(*idx)) {
            let key = ScalarValue::try_from_array(keys, key_idx).unwrap();
            for (row, row_id) in row_ids.iter().enumerate() {
                if ScalarValue::try_from_array(values, row).unwrap() == key {
                    pairs.push((key_idx as u32, *row_id));
                }
            }
        }
        pairs.sort_unstable();
        pairs
    }

    /// Train a btree over `values` / `row_ids` with 64-row pages.
    async fn train_lookup_store(
        values: &ArrayRef,
        row_ids: &[u64],
    ) -> (TempObjDir, Arc<LanceIndexStore>) {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let sort_options = arrow_schema::SortOptions {
            descending: false,
            nulls_first: true,
        };
        let order = arrow::compute::sort_to_indices(values, Some(sort_options), None).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", values.data_type().clone(), true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let sorted = RecordBatch::try_new(
            schema.clone(),
            vec![
                arrow::compute::take(values, &order, None).unwrap(),
                arrow::compute::take(&UInt64Array::from(row_ids.to_vec()), &order, None).unwrap(),
            ],
        )
        .unwrap();
        let stream = break_stream(
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::once(async move { Ok(sorted) }),
            )),
            64,
        )
        .map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;
        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();
        (tmpdir, test_store)
    }

    async fn train_lookup_index(
        values: &ArrayRef,
        row_ids: &[u64],
        cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> (TempObjDir, Arc<BTreeIndex>) {
        let (tmpdir, store) = train_lookup_store(values, row_ids).await;
        let index = BTreeIndex::load(store, None, cache, results_are_row_addresses)
            .await
            .unwrap();
        (tmpdir, index)
    }

    #[rstest::rstest]
    #[case::int64_cold(DataType::Int64, false, true)]
    #[case::int64_cached(DataType::Int64, true, true)]
    #[case::utf8_cold(DataType::Utf8, false, true)]
    #[case::int64_row_ids(DataType::Int64, false, false)]
    #[tokio::test]
    async fn test_lookup_matches_brute_force(
        #[case] data_type: DataType,
        #[case] cached: bool,
        #[case] results_are_row_addresses: bool,
    ) {
        // Each value repeats on three rows, so runs straddle the 64-row pages,
        // and a few rows are null.
        let num_rows = 1000_u64;
        let values: ArrayRef = Arc::new(Int64Array::from_iter(
            (0..num_rows).map(|i| (i % 50 != 7).then_some((i / 3) as i64)),
        ));
        let values = arrow::compute::cast(&values, &data_type).unwrap();
        let row_ids: Vec<u64> = (0..num_rows).map(|i| (i * 701) % num_rows).collect();

        let cache = if cached {
            LanceCache::with_capacity(100 * 1024 * 1024)
        } else {
            LanceCache::no_cache()
        };
        let (_tmpdir, index) =
            train_lookup_index(&values, &row_ids, &cache, results_are_row_addresses).await;
        if cached {
            index.prewarm().await.unwrap();
        }

        // Present, repeated, null, absent (below, above, and a null-row value).
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(5),
            Some(0),
            None,
            Some(5),
            Some(333),
            Some(-1),
            Some(334),
            Some(21),
            Some(100),
            Some(2),
        ]));
        let keys = arrow::compute::cast(&keys, &data_type).unwrap();

        let expected = brute_force_lookup(values.as_ref(), &row_ids, keys.as_ref());
        assert!(!expected.is_empty());
        assert_eq!(lookup_pairs(index.as_ref(), keys).await, expected);

        let no_keys = new_empty_array(&data_type);
        assert!(lookup_pairs(index.as_ref(), no_keys).await.is_empty());
        let null_keys = new_null_array(&data_type, 3);
        assert!(lookup_pairs(index.as_ref(), null_keys).await.is_empty());
    }

    #[test]
    fn test_sparse_lookup_skips_unrequested_page_values() {
        let batch = record_batch!(
            ("values", UInt64, (0..4096).collect::<Vec<_>>()),
            ("ids", UInt64, (0..4096).rev().collect::<Vec<_>>())
        )
        .unwrap();
        let page = FlatIndex::try_new(batch).unwrap();
        let keys = LookupKeys::try_new(Arc::new(UInt64Array::from(vec![
            Some(3000),
            None,
            Some(17),
            Some(3000),
            Some(5000),
        ])))
        .unwrap();
        let metrics = crate::metrics::LocalMetricsCollector::default();
        let mut matches = keys
            .match_page(&page, None, &metrics)
            .unwrap()
            .collect::<Vec<_>>();
        matches.sort_unstable();
        assert_eq!(matches, vec![(0, 1095), (2, 4078), (3, 1095)]);
        assert!(
            metrics
                .comparisons
                .load(std::sync::atomic::Ordering::Relaxed)
                < 100
        );
    }

    #[rstest::rstest]
    #[case::dense(false)]
    #[case::gaps_and_nulls(true)]
    #[tokio::test]
    async fn test_u64_lookup_matches_live_pairs(
        #[case] gaps: bool,
        #[values(false, true)] cached: bool,
    ) {
        let values = Arc::new(UInt64Array::from_iter(
            (0..256).map(|i| (!gaps || i % 3 != 1).then_some(100 + i)),
        )) as ArrayRef;
        let addresses = (0..256)
            .map(|i| (7_u64 << 32) | ((i * 37) % 256))
            .collect::<Vec<_>>();
        let cache = if cached {
            LanceCache::with_capacity(1024 * 1024)
        } else {
            LanceCache::no_cache()
        };
        let (_tmpdir, index) = train_lookup_index(&values, &addresses, &cache, true).await;
        let keys =
            UInt64Array::from_iter((90..360).rev().flat_map(|key| [Some(key), None, Some(key)]));
        let expected = brute_force_lookup(values.as_ref(), &addresses, &keys);
        for _ in 0..2 {
            let actual = lookup_pairs(index.as_ref(), Arc::new(keys.clone())).await;
            assert_eq!(actual, expected);
        }
    }

    /// A page whose value matches a key repeated many times expands into
    /// several bounded batches rather than one per page.
    #[rstest::rstest]
    #[case::generic(DataType::Int64, false)]
    #[case::u64_duplicates(DataType::UInt64, false)]
    #[case::u64_unique(DataType::UInt64, true)]
    #[tokio::test]
    async fn test_lookup_bounds_batches(#[case] data_type: DataType, #[case] unique: bool) {
        let num_rows = if unique { 1 } else { 3 * 64 };
        let values: ArrayRef = Arc::new(Int64Array::from(vec![7; num_rows]));
        let values = arrow::compute::cast(&values, &data_type).unwrap();
        let row_ids: Vec<u64> = (0..num_rows as u64).collect();
        let (_tmpdir, index) =
            train_lookup_index(&values, &row_ids, &LanceCache::no_cache(), true).await;

        // Every 64-row page pairs with all 200 keys: 12,800 matches a page.
        let repeats = if unique { LOOKUP_BATCH_SIZE + 1 } else { 200 };
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![7; repeats]));
        let keys = arrow::compute::cast(&keys, &data_type).unwrap();
        let batches: Vec<RecordBatch> = index
            .lookup(keys.clone(), &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            batches
                .iter()
                .all(|batch| batch.num_rows() <= LOOKUP_BATCH_SIZE),
            "{:?}",
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>()
        );
        let expected = (0..repeats as u32)
            .flat_map(|key| row_ids.iter().map(move |&row| (key, row)))
            .collect::<Vec<_>>();
        let mut expected = expected;
        expected.sort_unstable();
        assert_eq!(lookup_pairs(index.as_ref(), keys).await, expected);
    }

    #[tokio::test]
    async fn test_lookup_applies_remapping() {
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values((0..200).map(|i| i / 2)));
        let row_ids: Vec<u64> = (0..200).collect();
        let (_tmpdir, store) = train_lookup_store(&values, &row_ids).await;
        let remapper = CompactedToFragmentOne {
            deleted: HashSet::from([4]),
        };
        let index = BTreeIndex::load(
            store,
            Some(Arc::new(remapper)),
            &LanceCache::no_cache(),
            true,
        )
        .await
        .unwrap();

        // Value 2 was on rows 4 (deleted) and 5; value 70 on rows 140 and 141.
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![2, 70]));
        let moved = CompactedToFragmentOne::moved;
        assert_eq!(
            lookup_pairs(index.as_ref(), keys).await,
            vec![(0, moved(5)), (1, moved(140)), (1, moved(141))]
        );
    }

    /// Lookup must agree with `search(Equals)` on float values whose equality
    /// is subtle: signed zeros and NaN.
    #[tokio::test]
    async fn test_lookup_float_equality_matches_search() {
        let values: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(1.0),
            None,
        ]));
        let row_ids = [10, 11, 12, 13, 14];
        let (_tmpdir, index) =
            train_lookup_index(&values, &row_ids, &LanceCache::no_cache(), true).await;

        let keys = Float64Array::from(vec![0.0, -0.0, f64::NAN, 1.0]);
        let pairs = lookup_pairs(index.as_ref(), Arc::new(keys.clone())).await;
        for (key_idx, key) in keys.values().iter().enumerate() {
            let result = index
                .search(
                    &SargableQuery::Equals(ScalarValue::Float64(Some(*key))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let searched: Vec<u64> = result
                .row_addrs()
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect();
            let looked_up: Vec<u64> = pairs
                .iter()
                .filter(|(idx, _)| *idx == key_idx as u32)
                .map(|(_, row_id)| *row_id)
                .collect();
            assert_eq!(looked_up, searched, "key {key:?}");
        }
    }

    /// Each signed zero occupies its own page, so lookup also has to select both
    /// pages before matching values.
    #[tokio::test]
    async fn test_lookup_signed_zero_across_pages() {
        let values: ArrayRef = Arc::new(Float64Array::from_iter_values(
            (0..128).map(|idx| if idx < 64 { -0.0 } else { 0.0 }),
        ));
        let row_ids = (0..128).map(|idx| 1000 + idx).collect::<Vec<u64>>();
        let (_tmpdir, index) =
            train_lookup_index(&values, &row_ids, &LanceCache::no_cache(), true).await;

        let keys: ArrayRef = Arc::new(Float64Array::from(vec![0.0, -0.0]));
        let expected = (0..2_u32)
            .flat_map(|key_idx| row_ids.iter().map(move |row_id| (key_idx, *row_id)))
            .collect::<Vec<_>>();
        assert_eq!(lookup_pairs(index.as_ref(), keys).await, expected);
    }

    #[tokio::test]
    async fn test_lookup_rejects_mismatched_key_type() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let data = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(1));
        train_btree_index(data, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let keys = Arc::new(Int64Array::from(vec![1]));
        let err = index.lookup(keys, &NoOpMetricsCollector).err().unwrap();
        assert!(
            err.to_string()
                .contains("btree lookup keys have type Int64 but the index has type Int32"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_contains_keys_records_single_page_reads() {
        // `contains_keys` looks each touched page up on its own - it never
        // goes through the chunked `read_record_batches` path search() uses -
        // so every distinct cold-cache page it touches should show up as a
        // single-page read, not a batched one.
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 1000 distinct Int32 values at 64 per page is ~16 pages.
        let data = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(100), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Five keys, each landing on a different page (64 values apart).
        let keys: Vec<ScalarValue> = [0, 64, 128, 192, 256]
            .iter()
            .map(|k| ScalarValue::Int32(Some(*k)))
            .collect();

        let metrics = LocalMetricsCollector::default();
        index.contains_keys(&keys, &metrics).await.unwrap();

        assert_eq!(
            metrics.single_page_reads(),
            5,
            "expected one single-page read per distinct page contains_keys touched"
        );
        assert_eq!(
            metrics.batch_reads(),
            0,
            "contains_keys should never use the batched read_record_batches path"
        );
    }

    #[tokio::test]
    async fn test_page_cache() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(1000), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let cache = Arc::new(LanceCache::with_capacity(100 * 1024 * 1024));
        let index = BTreeIndex::load(test_store, None, cache.as_ref(), true)
            .await
            .unwrap();

        let query = SargableQuery::Equals(ScalarValue::Float32(Some(0.0)));
        let metrics = LocalMetricsCollector::default();
        let query1 = index.search(&query, &metrics);
        let query2 = index.search(&query, &metrics);
        tokio::join!(query1, query2).0.unwrap();
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_page_cache_hit_miss_counts() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(1000), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let cache = Arc::new(LanceCache::with_capacity(100 * 1024 * 1024));
        let index = BTreeIndex::load(test_store, None, cache.as_ref(), true)
            .await
            .unwrap();

        // First search: cold cache — the page fetch must miss.
        let query = SargableQuery::Equals(ScalarValue::Float32(Some(0.0)));
        let cold = LocalMetricsCollector::default();
        index.search(&query, &cold).await.unwrap();
        assert_eq!(cold.index_cache_hits(), 0);
        assert_eq!(cold.index_cache_misses(), 1);
        assert_eq!(cold.parts_loaded.load(Ordering::Relaxed), 1);

        // Second search: same key, page must now be served from cache.
        let warm = LocalMetricsCollector::default();
        index.search(&query, &warm).await.unwrap();
        assert_eq!(warm.index_cache_hits(), 1);
        assert_eq!(warm.index_cache_misses(), 0);
        assert_eq!(warm.parts_loaded.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_range_query_coalesces_page_reads() {
        let tmpdir = TempObjDir::default();
        let object_store = Arc::new(ObjectStore::local());
        let test_store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 10k values at 64 per page is ~157 pages, enough that reading one page
        // per request would be plainly visible in the IOPS count.
        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(1000), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let cache = Arc::new(LanceCache::with_capacity(100 * 1024 * 1024));
        let index = BTreeIndex::load(test_store, None, cache.as_ref(), true)
            .await
            .unwrap();

        // Ignore the I/O that loading the index itself did.
        object_store.io_stats_incremental();

        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Float32(Some(0.0))),
            std::ops::Bound::Excluded(ScalarValue::Float32(Some(9000.0))),
        );
        let metrics = LocalMetricsCollector::default();
        let result = index.search(&query, &metrics).await.unwrap();
        let SearchResult::Exact(selection) = result else {
            panic!("expected an exact search result");
        };
        assert_eq!(selection.selected_rows().len(), Some(9000));

        let parts_loaded = metrics.parts_loaded.load(Ordering::Relaxed) as u64;
        assert!(
            parts_loaded > 100,
            "expected the range to span many pages, loaded {parts_loaded}"
        );
        // The pages are consecutive, so they should coalesce into a handful of
        // requests rather than one per page.
        let read_iops = object_store.io_stats_snapshot().read_iops;
        assert!(
            read_iops < parts_loaded / 4,
            "expected {parts_loaded} pages to coalesce, but took {read_iops} reads"
        );
    }

    #[tokio::test]
    async fn test_wide_range_query_prefetches_in_bounded_chunks() {
        let tmpdir = TempObjDir::default();
        let object_store = Arc::new(ObjectStore::local());
        let test_store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 40k values at 64 per page is ~625 pages, several times
        // PAGE_PREFETCH_CHUNK_SIZE, so a query spanning all of them must be
        // split across multiple prefetch chunks rather than handed to the
        // reader in one call.
        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(4000), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let cache = Arc::new(LanceCache::with_capacity(100 * 1024 * 1024));
        let index = BTreeIndex::load(test_store, None, cache.as_ref(), true)
            .await
            .unwrap();

        // Ignore the I/O that loading the index itself did.
        object_store.io_stats_incremental();

        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Float32(Some(0.0))),
            std::ops::Bound::Excluded(ScalarValue::Float32(Some(40000.0))),
        );
        let metrics = LocalMetricsCollector::default();
        let result = index.search(&query, &metrics).await.unwrap();
        let SearchResult::Exact(selection) = result else {
            panic!("expected an exact search result");
        };
        assert_eq!(selection.selected_rows().len(), Some(40000));

        let parts_loaded = metrics.parts_loaded.load(Ordering::Relaxed) as u64;
        let expected_chunks = parts_loaded.div_ceil(PAGE_PREFETCH_CHUNK_SIZE as u64);
        assert!(
            expected_chunks >= 3,
            "expected the query to span several prefetch chunks, got {parts_loaded} pages / \
             {PAGE_PREFETCH_CHUNK_SIZE} per chunk = {expected_chunks} chunks"
        );

        // Every page here is a cold-cache miss, so this counts
        // `read_record_batches` calls exactly: one per prefetch chunk.
        assert_eq!(
            metrics.batch_reads() as u64,
            expected_chunks,
            "expected one batched read per prefetch chunk"
        );
        assert_eq!(
            metrics.single_page_reads(),
            0,
            "a wide range query should never fall back to single-page reads"
        );

        // Each chunk still coalesces its own pages into a handful of requests,
        // but a query spanning several chunks must take at least one request
        // per chunk: a single request for the whole range would mean the
        // missing set was handed to the reader all at once, unbounded,
        // instead of PAGE_PREFETCH_CHUNK_SIZE pages at a time.
        let read_iops = object_store.io_stats_snapshot().read_iops;
        assert!(
            read_iops >= expected_chunks,
            "expected at least one request per prefetch chunk ({expected_chunks} chunks), but \
             took only {read_iops} reads for {parts_loaded} pages"
        );
        assert!(
            read_iops < parts_loaded / 4,
            "expected {parts_loaded} pages to still coalesce within each chunk, but took \
             {read_iops} reads"
        );
    }

    #[tokio::test]
    async fn test_wide_range_query_coalesces_without_index_cache() {
        // With no index cache, a page built while prefetching one chunk is
        // never findable through a later cache lookup - the search for that
        // page must use the page this call itself just built, not go back to
        // the cache, or every prefetched page gets read a second time on its
        // own and a wide search costs *more* I/O than reading pages one at a
        // time would.
        let tmpdir = TempObjDir::default();
        let object_store = Arc::new(ObjectStore::local());
        let test_store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(4000), BatchCount::from(10));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        // No index cache: a page inserted by one call is not guaranteed to
        // still be there for a later lookup.
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Ignore the I/O that loading the index itself did.
        object_store.io_stats_incremental();

        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Float32(Some(0.0))),
            std::ops::Bound::Excluded(ScalarValue::Float32(Some(40000.0))),
        );
        let metrics = LocalMetricsCollector::default();
        let result = index.search(&query, &metrics).await.unwrap();
        let SearchResult::Exact(selection) = result else {
            panic!("expected an exact search result");
        };
        assert_eq!(selection.selected_rows().len(), Some(40000));

        let parts_loaded = metrics.parts_loaded.load(Ordering::Relaxed) as u64;
        let expected_chunks = parts_loaded.div_ceil(PAGE_PREFETCH_CHUNK_SIZE as u64);
        assert!(
            expected_chunks >= 3,
            "expected the query to span several prefetch chunks, got {parts_loaded} pages / \
             {PAGE_PREFETCH_CHUNK_SIZE} per chunk = {expected_chunks} chunks"
        );
        assert_eq!(
            metrics.batch_reads() as u64,
            expected_chunks,
            "expected one batched read per prefetch chunk even with no index cache"
        );

        // Bug being guarded against: a follow-up cache lookup after
        // prefetching would always miss with no cache, falling back to one
        // single-page read per page - single_page_reads and read_iops would
        // then both track parts_loaded almost 1:1 instead of staying bounded.
        assert_eq!(
            metrics.single_page_reads(),
            0,
            "prefetched pages must be searched directly, not re-read one at a time \
             because the cache couldn't retain them"
        );
        let read_iops = object_store.io_stats_snapshot().read_iops;
        assert!(
            read_iops < parts_loaded / 4,
            "expected {parts_loaded} pages to still coalesce per chunk even with no index \
             cache, but took {read_iops} reads (a read-per-page fallback would mean the \
             prefetched page wasn't reused for the search)"
        );
    }

    #[tokio::test]
    async fn test_batched_page_read_matches_individual_reads() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // 1000 rows at 64 per page leaves a short final page, so the batched
        // read has to clamp the last range the same way a single read does.
        let data = gen_batch()
            .col("value", array::step::<Float32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_exec(RowCount::from(1000), BatchCount::from(1));
        let schema = data.schema();
        let sort_expr = PhysicalSortExpr::new_default(col("value", schema.as_ref()).unwrap());
        let plan = Arc::new(SortExec::new([sort_expr].into(), data));
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let stream = break_stream(stream, 64);
        let stream = stream.map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        train_btree_index(stream, test_store.as_ref(), 64, None, None)
            .await
            .unwrap();

        let reader = test_store.open_index_file(BTREE_PAGES_NAME).await.unwrap();
        let num_pages = reader.num_batches(64).await as u64;
        assert!(num_pages > 2, "expected several pages, got {num_pages}");

        // Out of order and with a gap, to check the batched read puts the
        // batches back in the order they were asked for.
        let requested = [num_pages - 1, 0, 2];
        let batched = reader.read_record_batches(&requested, 64).await.unwrap();
        assert_eq!(batched.len(), requested.len());
        for (page_number, batched_page) in requested.iter().zip(batched) {
            let individual = reader.read_record_batch(*page_number, 64).await.unwrap();
            assert_eq!(
                batched_page, individual,
                "page {page_number} differed between a batched and an individual read"
            );
        }
    }

    #[tokio::test]
    async fn test_like_prefix_search() {
        use arrow::datatypes::DataType;
        use arrow_array::StringArray;

        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create string data with various prefixes
        let values = vec![
            "apple",
            "app",
            "application",
            "banana",
            "band",
            "test_ns$table1",
            "test_ns$table2",
            "test_ns2$table1",
            "test",
            "testing",
        ];
        let row_ids: Vec<u64> = (0..values.len() as u64).collect();

        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("value", DataType::Utf8, false),
            arrow::datatypes::Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(values.clone())),
                Arc::new(arrow_array::UInt64Array::from(row_ids)),
            ],
        )
        .unwrap();

        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async { Ok(batch) }),
        ));

        train_btree_index(stream, test_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Test LikePrefix for "app" - should match "apple", "app", "application" (row ids 0, 1, 2)
        let query = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("app".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match &result {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert!(ids.contains(&0), "Should contain row 0 (apple)");
                assert!(ids.contains(&1), "Should contain row 1 (app)");
                assert!(ids.contains(&2), "Should contain row 2 (application)");
                assert!(!ids.contains(&3), "Should not contain row 3 (banana)");
            }
            _ => panic!("Expected Exact result"),
        }

        // Test LikePrefix for "test_ns$" - should match "test_ns$table1", "test_ns$table2" (row ids 5, 6)
        let query = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("test_ns$".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match &result {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert!(ids.contains(&5), "Should contain row 5 (test_ns$table1)");
                assert!(ids.contains(&6), "Should contain row 6 (test_ns$table2)");
                assert!(
                    !ids.contains(&7),
                    "Should not contain row 7 (test_ns2$table1)"
                );
            }
            _ => panic!("Expected Exact result"),
        }

        // Test LikePrefix for "test" - should match "test", "testing", "test_ns$table1", "test_ns$table2", "test_ns2$table1"
        let query = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("test".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match &result {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert!(
                    ids.contains(&5),
                    "Should contain row 5 (test_ns$table1): {:?}",
                    ids
                );
                assert!(
                    ids.contains(&6),
                    "Should contain row 6 (test_ns$table2): {:?}",
                    ids
                );
                assert!(
                    ids.contains(&7),
                    "Should contain row 7 (test_ns2$table1): {:?}",
                    ids
                );
                assert!(ids.contains(&8), "Should contain row 8 (test): {:?}", ids);
                assert!(
                    ids.contains(&9),
                    "Should contain row 9 (testing): {:?}",
                    ids
                );
            }
            _ => panic!("Expected Exact result"),
        }
    }

    #[tokio::test]
    async fn test_like_prefix_search_large_utf8() {
        use arrow::datatypes::DataType;
        use arrow_array::LargeStringArray;

        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let values = vec!["apple", "app", "application", "banana"];
        let row_ids: Vec<u64> = (0..values.len() as u64).collect();

        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("value", DataType::LargeUtf8, false),
            arrow::datatypes::Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(LargeStringArray::from(values)),
                Arc::new(arrow_array::UInt64Array::from(row_ids)),
            ],
        )
        .unwrap();

        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async { Ok(batch) }),
        ));

        train_btree_index(stream, test_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Test LikePrefix with LargeUtf8
        let query = SargableQuery::LikePrefix(ScalarValue::LargeUtf8(Some("app".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match &result {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert!(ids.contains(&0), "Should contain row 0 (apple)");
                assert!(ids.contains(&1), "Should contain row 1 (app)");
                assert!(ids.contains(&2), "Should contain row 2 (application)");
                assert!(!ids.contains(&3), "Should not contain row 3 (banana)");
            }
            _ => panic!("Expected Exact result"),
        }
    }

    /// Trains a BTree index with two values per page over sorted dictionary values.
    async fn train_dictionary_btree(values: ArrayRef) -> (TempObjDir, Arc<BTreeIndex>) {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let num_rows = values.len();
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", values.data_type().clone(), false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                values,
                Arc::new(arrow_array::UInt64Array::from_iter_values(
                    0..num_rows as u64,
                )),
            ],
        )
        .unwrap();
        let batches = (0..num_rows)
            .step_by(2)
            .map(|offset| Ok(batch.slice(offset, 2.min(num_rows - offset))))
            .collect::<Vec<_>>();
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)));
        train_btree_index(stream, test_store.as_ref(), 2, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        (tmpdir, index)
    }

    #[tokio::test]
    async fn test_contains_keys_repeated_dictionary_key() {
        let values: Int8DictionaryArray = ["apple"].into_iter().collect();
        let key = ScalarValue::try_from_array(&values, 0).unwrap();
        let (_tmpdir, index) = train_dictionary_btree(Arc::new(values)).await;

        // An Int8 dictionary can address 128 values, but the probe count is unbounded.
        let keys = vec![key; 129];
        let present = index
            .contains_keys(&keys, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(present, vec![true; keys.len()]);
    }

    #[tokio::test]
    async fn test_like_prefix_search_dictionary() {
        use arrow_array::{DictionaryArray, types::Int16Type};

        // Sorted, with two values per page, so the prefix prunes pages.
        let values: DictionaryArray<Int16Type> = vec!["app", "apple", "application", "banana"]
            .into_iter()
            .collect();
        let (_tmpdir, index) = train_dictionary_btree(Arc::new(values)).await;

        // The planner passes the LIKE pattern of a dictionary column as a plain string.
        let query = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("appl".to_string())));
        match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(ids, vec![1, 2]);
            }
            _ => panic!("Expected Exact result"),
        }

        // A range bound of another type is still rejected instead of being cast.
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int64(Some(5))),
            Bound::Unbounded,
        );
        assert!(index.search(&query, &NoOpMetricsCollector).await.is_err());
    }

    #[tokio::test]
    async fn test_range_search_dictionary_rejects_unrepresentable_bound() {
        use arrow_array::{DictionaryArray, types::Int16Type};

        let values: DictionaryArray<Int16Type> = DictionaryArray::new(
            arrow_array::Int16Array::from(vec![0, 1, 2, 3]),
            Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3, 4])),
        );
        let (_tmpdir, index) = train_dictionary_btree(Arc::new(values)).await;

        // A matching bound type is wrapped in the dictionary type and searched.
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(3))),
            Bound::Unbounded,
        );
        match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
            SearchResult::Exact(row_ids) => {
                let ids: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(ids, vec![2, 3]);
            }
            _ => panic!("Expected Exact result"),
        }

        // i64::MAX does not fit in Int32. A cast would turn it into NULL, which
        // sorts first and would match every page, so the bound must be rejected.
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int64(Some(i64::MAX))),
            Bound::Unbounded,
        );
        assert!(index.search(&query, &NoOpMetricsCollector).await.is_err());
    }

    #[tokio::test]
    async fn test_fragment_btree_index_consistency() {
        // Setup stores for both indexes
        let full_tmpdir = TempObjDir::default();
        let full_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            full_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let fragment_tmpdir = TempObjDir::default();
        let fragment_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            fragment_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Method 1: Build complete index directly using the same data
        // Create deterministic data for comparison - use 2 * DEFAULT_BTREE_BATCH_SIZE for testing
        let total_count = 2 * DEFAULT_BTREE_BATCH_SIZE;
        let full_data_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(total_count / 2), BatchCount::from(2));
        let full_data_source = Box::pin(RecordBatchStreamAdapter::new(
            full_data_gen.schema(),
            full_data_gen,
        ));

        train_btree_index(
            full_data_source,
            full_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            None,
        )
        .await
        .unwrap();

        // Method 2: Build fragment-based index using the same data split into fragments
        // Create fragment 1 index - first half of the data (0 to DEFAULT_BTREE_BATCH_SIZE-1)
        let half_count = DEFAULT_BTREE_BATCH_SIZE;
        let fragment1_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(half_count), BatchCount::from(1));
        let fragment1_data_source = Box::pin(RecordBatchStreamAdapter::new(
            fragment1_gen.schema(),
            fragment1_gen,
        ));

        train_btree_index(
            fragment1_data_source,
            fragment_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            Some(vec![1]), // fragment_id = 1
            None,
        )
        .await
        .unwrap();

        // Create fragment 2 index - second half of the data (DEFAULT_BTREE_BATCH_SIZE to 2*DEFAULT_BTREE_BATCH_SIZE-1)
        let start_val = DEFAULT_BTREE_BATCH_SIZE as i32;
        let end_val = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let values_second_half: Vec<i32> = (start_val..end_val).collect();
        let row_ids_second_half: Vec<u64> = (start_val as u64..end_val as u64).collect();
        let fragment2_gen = gen_batch()
            .col("value", array::cycle::<Int32Type>(values_second_half))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids_second_half))
            .into_df_stream(RowCount::from(half_count), BatchCount::from(1));
        let fragment2_data_source = Box::pin(RecordBatchStreamAdapter::new(
            fragment2_gen.schema(),
            fragment2_gen,
        ));

        train_btree_index(
            fragment2_data_source,
            fragment_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            Some(vec![2]), // fragment_id = 2
            None,
        )
        .await
        .unwrap();

        // Merge the fragment files
        let part_page_files = vec![
            part_page_data_file_path(1 << 32),
            part_page_data_file_path(2 << 32),
        ];

        let part_lookup_files = vec![
            part_lookup_file_path(1 << 32),
            part_lookup_file_path(2 << 32),
        ];

        let progress = Arc::new(RecordingProgress::default());
        super::merge_metadata_files(
            fragment_store.as_ref(),
            &part_page_files,
            &part_lookup_files,
            Option::from(1usize),
            progress.clone(),
        )
        .await
        .unwrap();

        let tags = progress
            .recorded_events()
            .iter()
            .map(|(kind, stage, _)| format!("{kind}:{stage}"))
            .collect::<Vec<_>>();
        let merge_start = tags
            .iter()
            .position(|e| e == "start:merge_pages")
            .expect("missing merge_pages start");
        let merge_complete = tags
            .iter()
            .position(|e| e == "complete:merge_pages")
            .expect("missing merge_pages complete");
        let lookup_start = tags
            .iter()
            .position(|e| e == "start:write_lookup_file")
            .expect("missing write_lookup_file start");
        let lookup_complete = tags
            .iter()
            .position(|e| e == "complete:write_lookup_file")
            .expect("missing write_lookup_file complete");
        assert!(merge_start < merge_complete);
        assert!(merge_complete < lookup_start);
        assert!(lookup_start < lookup_complete);
        assert!(
            tags.iter().any(|e| e == "progress:merge_pages"),
            "expected merge_pages progress callbacks"
        );
        assert!(
            tags.iter().any(|e| e == "progress:write_lookup_file"),
            "expected write_lookup_file progress callbacks"
        );

        // Load both indexes
        let full_index = BTreeIndex::load(full_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let merged_index =
            BTreeIndex::load(fragment_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        // Test queries one by one to identify the exact problem

        // Test 1: Query for value 0 (should be in first page)
        let query_0 = SargableQuery::Equals(ScalarValue::Int32(Some(0)));
        let full_result_0 = full_index
            .search(&query_0, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_0 = merged_index
            .search(&query_0, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(full_result_0, merged_result_0, "Query for value 0 failed");

        // Test 2: Query for value in middle of first batch (should be in first page)
        let mid_first_batch = (DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let query_mid_first = SargableQuery::Equals(ScalarValue::Int32(Some(mid_first_batch)));
        let full_result_mid_first = full_index
            .search(&query_mid_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_mid_first = merged_index
            .search(&query_mid_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_mid_first, merged_result_mid_first,
            "Query for value {} failed",
            mid_first_batch
        );

        // Test 3: Query for first value in second batch (should be in second page)
        let first_second_batch = DEFAULT_BTREE_BATCH_SIZE as i32;
        let query_first_second =
            SargableQuery::Equals(ScalarValue::Int32(Some(first_second_batch)));
        let full_result_first_second = full_index
            .search(&query_first_second, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_first_second = merged_index
            .search(&query_first_second, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_first_second, merged_result_first_second,
            "Query for value {} failed",
            first_second_batch
        );

        // Test 4: Query for value in middle of second batch (should be in second page)
        let mid_second_batch = (DEFAULT_BTREE_BATCH_SIZE + DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let query_mid_second = SargableQuery::Equals(ScalarValue::Int32(Some(mid_second_batch)));

        let full_result_mid_second = full_index
            .search(&query_mid_second, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_mid_second = merged_index
            .search(&query_mid_second, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_mid_second, merged_result_mid_second,
            "Query for value {} failed",
            mid_second_batch
        );
    }

    #[tokio::test]
    async fn test_fragment_btree_index_boundary_queries() {
        // Setup stores for both indexes
        let full_tmpdir = TempObjDir::default();
        let full_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            full_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let fragment_tmpdir = TempObjDir::default();
        let fragment_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            fragment_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Use 3 * DEFAULT_BTREE_BATCH_SIZE for more comprehensive boundary testing
        let total_count = 3 * DEFAULT_BTREE_BATCH_SIZE;

        // Method 1: Build complete index directly
        let full_data_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(total_count / 3), BatchCount::from(3));
        let full_data_source = Box::pin(RecordBatchStreamAdapter::new(
            full_data_gen.schema(),
            full_data_gen,
        ));

        train_btree_index(
            full_data_source,
            full_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            None,
        )
        .await
        .unwrap();

        // Method 2: Build fragment-based index using 3 fragments
        // Fragment 1: 0 to DEFAULT_BTREE_BATCH_SIZE-1
        let fragment_size = DEFAULT_BTREE_BATCH_SIZE;
        let fragment1_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(fragment_size), BatchCount::from(1));
        let fragment1_data_source = Box::pin(RecordBatchStreamAdapter::new(
            fragment1_gen.schema(),
            fragment1_gen,
        ));

        train_btree_index(
            fragment1_data_source,
            fragment_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            Some(vec![1]),
            None,
        )
        .await
        .unwrap();

        // Fragment 2: DEFAULT_BTREE_BATCH_SIZE to 2*DEFAULT_BTREE_BATCH_SIZE-1
        let start_val2 = DEFAULT_BTREE_BATCH_SIZE as i32;
        let end_val2 = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let values_fragment2: Vec<i32> = (start_val2..end_val2).collect();
        let row_ids_fragment2: Vec<u64> = (start_val2 as u64..end_val2 as u64).collect();
        let fragment2_gen = gen_batch()
            .col("value", array::cycle::<Int32Type>(values_fragment2))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids_fragment2))
            .into_df_stream(RowCount::from(fragment_size), BatchCount::from(1));
        let fragment2_data_source = Box::pin(RecordBatchStreamAdapter::new(
            fragment2_gen.schema(),
            fragment2_gen,
        ));

        train_btree_index(
            fragment2_data_source,
            fragment_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            Some(vec![2]),
            None,
        )
        .await
        .unwrap();

        // Fragment 3: 2*DEFAULT_BTREE_BATCH_SIZE to 3*DEFAULT_BTREE_BATCH_SIZE-1
        let start_val3 = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let end_val3 = (3 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let values_fragment3: Vec<i32> = (start_val3..end_val3).collect();
        let row_ids_fragment3: Vec<u64> = (start_val3 as u64..end_val3 as u64).collect();
        let fragment3_gen = gen_batch()
            .col("value", array::cycle::<Int32Type>(values_fragment3))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids_fragment3))
            .into_df_stream(RowCount::from(fragment_size), BatchCount::from(1));
        let fragment3_data_source = Box::pin(RecordBatchStreamAdapter::new(
            fragment3_gen.schema(),
            fragment3_gen,
        ));

        train_btree_index(
            fragment3_data_source,
            fragment_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            Some(vec![3]),
            None,
        )
        .await
        .unwrap();

        // Merge all fragment files
        let part_page_files = vec![
            part_page_data_file_path(1 << 32),
            part_page_data_file_path(2 << 32),
            part_page_data_file_path(3 << 32),
        ];

        let part_lookup_files = vec![
            part_lookup_file_path(1 << 32),
            part_lookup_file_path(2 << 32),
            part_lookup_file_path(3 << 32),
        ];

        super::merge_metadata_files(
            fragment_store.as_ref(),
            &part_page_files,
            &part_lookup_files,
            Option::from(1usize),
            noop_progress(),
        )
        .await
        .unwrap();

        // Load both indexes
        let full_index = BTreeIndex::load(full_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let merged_index =
            BTreeIndex::load(fragment_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        // === Boundary Value Tests ===

        // Test 1: Query minimum value (boundary: data start)
        let query_min = SargableQuery::Equals(ScalarValue::Int32(Some(0)));
        let full_result_min = full_index
            .search(&query_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_min = merged_index
            .search(&query_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_min, merged_result_min,
            "Query for minimum value 0 failed"
        );

        // Test 2: Query maximum value (boundary: data end)
        let max_val = (3 * DEFAULT_BTREE_BATCH_SIZE - 1) as i32;
        let query_max = SargableQuery::Equals(ScalarValue::Int32(Some(max_val)));
        let full_result_max = full_index
            .search(&query_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_max = merged_index
            .search(&query_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_max, merged_result_max,
            "Query for maximum value {} failed",
            max_val
        );

        // Test 3: Query fragment boundary value (last value of first fragment)
        let fragment1_last = (DEFAULT_BTREE_BATCH_SIZE - 1) as i32;
        let query_frag1_last = SargableQuery::Equals(ScalarValue::Int32(Some(fragment1_last)));
        let full_result_frag1_last = full_index
            .search(&query_frag1_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_frag1_last = merged_index
            .search(&query_frag1_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_frag1_last, merged_result_frag1_last,
            "Query for fragment 1 last value {} failed",
            fragment1_last
        );

        // Test 4: Query fragment boundary value (first value of second fragment)
        let fragment2_first = DEFAULT_BTREE_BATCH_SIZE as i32;
        let query_frag2_first = SargableQuery::Equals(ScalarValue::Int32(Some(fragment2_first)));
        let full_result_frag2_first = full_index
            .search(&query_frag2_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_frag2_first = merged_index
            .search(&query_frag2_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_frag2_first, merged_result_frag2_first,
            "Query for fragment 2 first value {} failed",
            fragment2_first
        );

        // Test 5: Query fragment boundary value (last value of second fragment)
        let fragment2_last = (2 * DEFAULT_BTREE_BATCH_SIZE - 1) as i32;
        let query_frag2_last = SargableQuery::Equals(ScalarValue::Int32(Some(fragment2_last)));
        let full_result_frag2_last = full_index
            .search(&query_frag2_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_frag2_last = merged_index
            .search(&query_frag2_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_frag2_last, merged_result_frag2_last,
            "Query for fragment 2 last value {} failed",
            fragment2_last
        );

        // Test 6: Query fragment boundary value (first value of third fragment)
        let fragment3_first = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let query_frag3_first = SargableQuery::Equals(ScalarValue::Int32(Some(fragment3_first)));
        let full_result_frag3_first = full_index
            .search(&query_frag3_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_frag3_first = merged_index
            .search(&query_frag3_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_frag3_first, merged_result_frag3_first,
            "Query for fragment 3 first value {} failed",
            fragment3_first
        );

        // === Non-existent Value Tests ===

        // Test 7: Query value below minimum
        let query_below_min = SargableQuery::Equals(ScalarValue::Int32(Some(-1)));
        let full_result_below = full_index
            .search(&query_below_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_below = merged_index
            .search(&query_below_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_below, merged_result_below,
            "Query for value below minimum (-1) failed"
        );

        // Test 8: Query value above maximum
        let query_above_max = SargableQuery::Equals(ScalarValue::Int32(Some(max_val + 1)));
        let full_result_above = full_index
            .search(&query_above_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_above = merged_index
            .search(&query_above_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_above,
            merged_result_above,
            "Query for value above maximum ({}) failed",
            max_val + 1
        );

        // === Range Query Tests ===

        // Test 9: Cross-fragment range query (from first fragment to second fragment)
        let range_start = (DEFAULT_BTREE_BATCH_SIZE - 100) as i32;
        let range_end = (DEFAULT_BTREE_BATCH_SIZE + 100) as i32;
        let query_cross_frag = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(range_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(range_end))),
        );
        let full_result_cross = full_index
            .search(&query_cross_frag, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_cross = merged_index
            .search(&query_cross_frag, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_cross, merged_result_cross,
            "Cross-fragment range query [{}, {}] failed",
            range_start, range_end
        );

        // Test 10: Range query within single fragment
        let single_frag_start = 100i32;
        let single_frag_end = 200i32;
        let query_single_frag = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(single_frag_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(single_frag_end))),
        );
        let full_result_single = full_index
            .search(&query_single_frag, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_single = merged_index
            .search(&query_single_frag, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_single, merged_result_single,
            "Single fragment range query [{}, {}] failed",
            single_frag_start, single_frag_end
        );

        // Test 11: Large range query spanning all fragments
        let large_range_start = 100i32;
        let large_range_end = (3 * DEFAULT_BTREE_BATCH_SIZE - 100) as i32;
        let query_large_range = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(large_range_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(large_range_end))),
        );
        let full_result_large = full_index
            .search(&query_large_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_large = merged_index
            .search(&query_large_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_large, merged_result_large,
            "Large range query [{}, {}] failed",
            large_range_start, large_range_end
        );

        // === Range Boundary Query Tests ===

        // Test 12: Less than query (implemented using range query, from minimum to specified value)
        let lt_val = (DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let query_lt = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(0))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(lt_val))),
        );
        let full_result_lt = full_index
            .search(&query_lt, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_lt = merged_index
            .search(&query_lt, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_lt, merged_result_lt,
            "Less than query (<{}) failed",
            lt_val
        );

        // Test 13: Greater than query (implemented using range query, from specified value to maximum)
        let gt_val = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let max_range_val = (3 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let query_gt = SargableQuery::Range(
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(gt_val))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(max_range_val))),
        );
        let full_result_gt = full_index
            .search(&query_gt, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_gt = merged_index
            .search(&query_gt, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_gt, merged_result_gt,
            "Greater than query (>{}) failed",
            gt_val
        );

        // Test 14: Less than or equal query (implemented using range query, including boundary value)
        let lte_val = (DEFAULT_BTREE_BATCH_SIZE - 1) as i32;
        let query_lte = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(0))),
            std::collections::Bound::Included(ScalarValue::Int32(Some(lte_val))),
        );
        let full_result_lte = full_index
            .search(&query_lte, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_lte = merged_index
            .search(&query_lte, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_lte, merged_result_lte,
            "Less than or equal query (<={}) failed",
            lte_val
        );

        // Test 15: Greater than or equal query (implemented using range query, including boundary value)
        let gte_val = (2 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let query_gte = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(gte_val))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(max_range_val))),
        );
        let full_result_gte = full_index
            .search(&query_gte, &NoOpMetricsCollector)
            .await
            .unwrap();
        let merged_result_gte = merged_index
            .search(&query_gte, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_gte, merged_result_gte,
            "Greater than or equal query (>={}) failed",
            gte_val
        );
    }

    #[test]
    fn test_extract_partition_id() {
        // Test valid partition file names
        assert_eq!(
            super::extract_partition_id("part_123_page_data.lance").unwrap(),
            123
        );
        assert_eq!(
            super::extract_partition_id("part_456_page_lookup.lance").unwrap(),
            456
        );
        assert_eq!(
            super::extract_partition_id("part_4294967296_page_data.lance").unwrap(),
            4294967296
        );

        // Test invalid file names
        assert!(super::extract_partition_id("invalid_filename.lance").is_err());
        assert!(super::extract_partition_id("part_abc_page_data.lance").is_err());
        assert!(super::extract_partition_id("part_123").is_err());
        assert!(super::extract_partition_id("part_").is_err());
    }

    #[tokio::test]
    async fn test_cleanup_partition_files() {
        // Create a test store
        let tmpdir = TempObjDir::default();
        let test_store: Arc<dyn crate::scalar::IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Test files with different patterns
        let lookup_files = vec![
            "part_123_page_lookup.lance".to_string(),
            "invalid_lookup_file.lance".to_string(),
            "part_456_page_lookup.lance".to_string(),
        ];

        let page_files = vec![
            "part_123_page_data.lance".to_string(),
            "invalid_page_file.lance".to_string(),
            "part_456_page_data.lance".to_string(),
        ];

        // Materialize every file so that deletion is observable.
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        for name in lookup_files.iter().chain(page_files.iter()) {
            let mut writer = test_store
                .new_index_file(name, schema.clone())
                .await
                .unwrap();
            writer
                .write_record_batch(record_batch!(("v", Int32, [1])).unwrap())
                .await
                .unwrap();
            writer.finish().await.unwrap();
        }

        let partition_files = [
            "part_123_page_lookup.lance",
            "part_456_page_lookup.lance",
            "part_123_page_data.lance",
            "part_456_page_data.lance",
        ];
        for name in partition_files {
            assert!(
                test_store.open_index_file(name).await.is_ok(),
                "{name} should exist before cleanup"
            );
        }

        super::cleanup_partition_files(test_store.as_ref(), &lookup_files, &page_files).await;

        // Files matching part_*_page_{lookup,data}.lance are deleted ...
        for name in partition_files {
            assert!(
                test_store.open_index_file(name).await.is_err(),
                "{name} should have been deleted"
            );
        }
        // ... while files outside the partition naming pattern are left alone.
        for name in ["invalid_lookup_file.lance", "invalid_page_file.lance"] {
            assert!(
                test_store.open_index_file(name).await.is_ok(),
                "{name} should not have been deleted"
            );
        }
    }

    #[tokio::test]
    async fn test_btree_null_handling_in_queries() {
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create test data: [null, 0, 5] at row IDs [0, 1, 2]
        // BTree expects sorted data with nulls first (or filtered out)
        let batch = record_batch!(
            ("value", Int32, [None, Some(0), Some(5)]),
            ("_rowaddr", UInt64, [0, 1, 2])
        )
        .unwrap();
        let stream = stream::once(futures::future::ok(batch.clone()));
        let stream = Box::pin(RecordBatchStreamAdapter::new(batch.schema(), stream));

        // Train the btree index with FlatIndexMetadata as sub-index
        super::train_btree_index(stream, store.as_ref(), 256, None, None)
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = super::BTreeIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        // Test 1: Search for value 5 - should return allow=[2], null=[0]
        let query = SargableQuery::Equals(ScalarValue::Int32(Some(5)));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_ids) => {
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![2], "Should find row 2 where value == 5");

                // Check that null_row_ids contains row 0
                let null_row_ids = row_ids.null_rows();
                assert!(!null_row_ids.is_empty(), "null_row_ids should be non-empty");
                let null_rows: Vec<u64> =
                    null_row_ids.row_addrs().unwrap().map(u64::from).collect();
                assert_eq!(null_rows, vec![0], "Should report row 0 as null");
            }
            _ => panic!("Expected Exact search result"),
        }

        // Test 2: Range query [0, 3] - should return allow=[1], null=[0]
        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Int32(Some(0))),
            std::ops::Bound::Included(ScalarValue::Int32(Some(3))),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_ids) => {
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![1], "Should find row 1 where value == 0");

                // Should report row 0 as null
                let null_row_ids = row_ids.null_rows();
                assert!(!null_row_ids.is_empty(), "null_row_ids should be non-empty");
                let null_rows: Vec<u64> =
                    null_row_ids.row_addrs().unwrap().map(u64::from).collect();
                assert_eq!(null_rows, vec![0], "Should report row 0 as null");
            }
            _ => panic!("Expected Exact search result"),
        }

        // Test 3: IsIn query [0, 5] - should return allow=[1, 2], null=[0]
        let query = SargableQuery::IsIn(Arc::new(arrow_array::Int32Array::from(vec![0, 5])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_ids) => {
                let mut actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                actual_rows.sort();
                assert_eq!(
                    actual_rows,
                    vec![1, 2],
                    "Should find rows 1 and 2 where value in [0, 5]"
                );

                // Should report row 0 as null
                let null_row_ids = row_ids.null_rows();
                assert!(!null_row_ids.is_empty(), "null_row_ids should be non-empty");
                let null_rows: Vec<u64> =
                    null_row_ids.row_addrs().unwrap().map(u64::from).collect();
                assert_eq!(null_rows, vec![0], "Should report row 0 as null");
            }
            _ => panic!("Expected Exact search result"),
        }
    }

    #[tokio::test]
    async fn test_range_btree_index_consistency() {
        // Setup stores for both indexes
        let full_tmpdir = TempObjDir::default();
        let full_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            full_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let range_tmpdir = TempObjDir::default();
        let range_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            range_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Method 1: Build complete index directly using the same data
        // Create deterministic data for comparison - use 4 * DEFAULT_BTREE_BATCH_SIZE for testing
        let total_count = 4 * DEFAULT_BTREE_BATCH_SIZE;
        let full_data_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(total_count / 4), BatchCount::from(4));
        let full_data_source = Box::pin(RecordBatchStreamAdapter::new(
            full_data_gen.schema(),
            full_data_gen,
        ));

        train_btree_index(
            full_data_source,
            full_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            None,
        )
        .await
        .unwrap();

        // Method 2: Build range-based index using the same data split into ranges
        // Create range 1 index, intentionally make it not divisible by DEFAULT_BTREE_BATCH_SIZE
        let range1_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(
                RowCount::from(DEFAULT_BTREE_BATCH_SIZE / 2),
                BatchCount::from(5),
            );
        let range1_data_source = Box::pin(RecordBatchStreamAdapter::new(
            range1_gen.schema(),
            range1_gen,
        ));

        train_btree_index(
            range1_data_source,
            range_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            Option::from(0u32),
        )
        .await
        .unwrap();

        // Create range 2 index, also intentionally make it not divisible by DEFAULT_BTREE_BATCH_SIZE
        let start_val = (DEFAULT_BTREE_BATCH_SIZE * 2 + DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let end_val = (4 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let values_second_half: Vec<i32> = (start_val..end_val).collect();
        let row_ids_second_half: Vec<u64> = (start_val as u64..end_val as u64).collect();
        let range2_gen = gen_batch()
            .col("value", array::cycle::<Int32Type>(values_second_half))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids_second_half))
            .into_df_stream(
                RowCount::from(DEFAULT_BTREE_BATCH_SIZE / 2),
                BatchCount::from(3),
            );
        let range2_data_source = Box::pin(RecordBatchStreamAdapter::new(
            range2_gen.schema(),
            range2_gen,
        ));

        train_btree_index(
            range2_data_source,
            range_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            Option::from(1u32),
        )
        .await
        .unwrap();

        // Merge the fragment files
        let part_page_files = vec![
            part_page_data_file_path(0 << 32),
            part_page_data_file_path(1 << 32),
        ];

        let part_lookup_files = vec![
            part_lookup_file_path(0 << 32),
            part_lookup_file_path(1 << 32),
        ];

        super::merge_metadata_files(
            range_store.as_ref(),
            &part_page_files,
            &part_lookup_files,
            Option::from(1usize),
            noop_progress(),
        )
        .await
        .unwrap();

        let full_index = BTreeIndex::load(full_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let ranged_index =
            BTreeIndex::load(range_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        // Equality Tests

        // Test 1: Query for value 0
        let query_0 = SargableQuery::Equals(ScalarValue::Int32(Some(0)));
        let full_result_0 = full_index
            .search(&query_0, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_0 = ranged_index
            .search(&query_0, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(full_result_0, ranged_result_0, "Query for value 0 failed");

        // Test 2: Query for value in middle of first batch (should be in first page)
        let mid_first_batch = (DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let query_mid_first = SargableQuery::Equals(ScalarValue::Int32(Some(mid_first_batch)));
        let full_result_mid_first = full_index
            .search(&query_mid_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_mid_first = ranged_index
            .search(&query_mid_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_mid_first, ranged_result_mid_first,
            "Query for value {} failed",
            mid_first_batch
        );

        // Test 3: Query for value in the last batch (should be in the second range file)
        let mid_last_batch = (DEFAULT_BTREE_BATCH_SIZE * 3 + (DEFAULT_BTREE_BATCH_SIZE / 2)) as i32;
        let query_mid_last = SargableQuery::Equals(ScalarValue::Int32(Some(mid_last_batch)));
        let full_result_mid_last = full_index
            .search(&query_mid_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_mid_last = ranged_index
            .search(&query_mid_last, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_mid_last, ranged_result_mid_last,
            "Query for value {} failed",
            mid_last_batch
        );

        // Test 4: Query upper bound.
        let max_val = (4 * DEFAULT_BTREE_BATCH_SIZE - 1) as i32;
        let query_max = SargableQuery::Equals(ScalarValue::Int32(Some(max_val)));
        let full_result_max = full_index
            .search(&query_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_max = ranged_index
            .search(&query_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_max, ranged_result_max,
            "Query for maximum value {} failed",
            max_val
        );

        // Test 5: Query first value of the second page file.
        let second_first_val = (DEFAULT_BTREE_BATCH_SIZE * 2 + DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let query_second_first = SargableQuery::Equals(ScalarValue::Int32(Some(second_first_val)));
        let full_result_second_first = full_index
            .search(&query_second_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_second_first = ranged_index
            .search(&query_second_first, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_second_first, ranged_result_second_first,
            "Query for first value of the second page file {} failed",
            second_first_val
        );

        // Test 6: Query value below the minimum
        let query_below_min = SargableQuery::Equals(ScalarValue::Int32(Some(-1)));
        let full_result_below = full_index
            .search(&query_below_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_below = ranged_index
            .search(&query_below_min, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_below, ranged_result_below,
            "Query for value below minimum (-1) failed"
        );

        // Test 7: Query value above the maximum
        let query_above_max = SargableQuery::Equals(ScalarValue::Int32(Some(max_val + 1)));
        let full_result_above = full_index
            .search(&query_above_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_above = ranged_index
            .search(&query_above_max, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_above,
            ranged_result_above,
            "Query for value above maximum ({}) failed",
            max_val + 1
        );

        // Range Tests

        // Test 8: Cross-range query: One range including different values from adjacent range files.
        let range_start =
            (DEFAULT_BTREE_BATCH_SIZE * 2 + DEFAULT_BTREE_BATCH_SIZE / 2 - 100) as i32;
        let range_end = range_start + 200;
        let query_cross_range = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(range_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(range_end))),
        );
        let full_result_cross = full_index
            .search(&query_cross_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_cross = ranged_index
            .search(&query_cross_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_cross, ranged_result_cross,
            "Cross-range range query [{}, {}] failed",
            range_start, range_end
        );

        // Test 9 Test simple range within a single page file
        let single_range_start = (DEFAULT_BTREE_BATCH_SIZE * 4 - 300) as i32;
        let single_range_end = single_range_start + 200;
        let query_single_range = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(single_range_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(single_range_end))),
        );
        let full_result_single = full_index
            .search(&query_single_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_single = ranged_index
            .search(&query_single_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_single, ranged_result_single,
            "Single range query [{}, {}] failed",
            single_range_start, single_range_end
        );

        // Test 10: Large range query spanning almost all values
        let large_range_start = 100_i32;
        let large_range_end = (DEFAULT_BTREE_BATCH_SIZE * 4 - 100) as i32;
        let query_large_range = SargableQuery::Range(
            std::collections::Bound::Included(ScalarValue::Int32(Some(large_range_start))),
            std::collections::Bound::Excluded(ScalarValue::Int32(Some(large_range_end))),
        );
        let full_result_single = full_index
            .search(&query_large_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ranged_result_single = ranged_index
            .search(&query_large_range, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            full_result_single, ranged_result_single,
            "Single fragment range query [{}, {}] failed",
            large_range_start, large_range_end
        );

        let remap_dir = TempObjDir::default();
        let remap_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            remap_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Remap with a no-op mapping.  The remapped index should be identical to the original
        ranged_index
            .remap(&RowAddrRemap::empty(), remap_store.as_ref())
            .await
            .unwrap();

        let remap_index =
            BTreeIndex::load(remap_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        assert_eq!(remap_index.page_lookup, ranged_index.page_lookup);

        let ranged_pages = range_store
            .open_index_file(part_page_data_file_path(1 << 32).as_str())
            .await
            .unwrap();
        let remapped_pages = remap_store
            .open_index_file(part_page_data_file_path(1 << 32).as_str())
            .await
            .unwrap();

        assert_eq!(ranged_pages.num_rows(), remapped_pages.num_rows());

        let original_data = ranged_pages
            .read_record_batch(0, ranged_pages.num_rows() as u64)
            .await
            .unwrap();
        let remapped_data = remapped_pages
            .read_record_batch(0, remapped_pages.num_rows() as u64)
            .await
            .unwrap();

        assert_eq!(original_data, remapped_data);
    }

    // Spill-enabled index builds share the cached DataFusion memory pool within the
    // test process, so keep them in one resource group.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_ranged_index() {
        // Setup stores for both indexes
        let old_tmpdir = TempObjDir::default();
        let old_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            old_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let new_tmpdir = TempObjDir::default();
        let new_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create range 1 index, intentionally make it not divisible by DEFAULT_BTREE_BATCH_SIZE
        let range1_gen = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(
                RowCount::from(DEFAULT_BTREE_BATCH_SIZE / 2),
                BatchCount::from(5),
            );
        let range1_data_source = Box::pin(RecordBatchStreamAdapter::new(
            range1_gen.schema(),
            range1_gen,
        ));

        train_btree_index(
            range1_data_source,
            old_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            Option::from(1u32),
        )
        .await
        .unwrap();

        // Create range 2 index, also intentionally make it not divisible by DEFAULT_BTREE_BATCH_SIZE
        let start_val = (DEFAULT_BTREE_BATCH_SIZE * 2 + DEFAULT_BTREE_BATCH_SIZE / 2) as i32;
        let end_val = (4 * DEFAULT_BTREE_BATCH_SIZE) as i32;
        let values_second_half: Vec<i32> = (start_val..end_val).collect();
        let row_ids_second_half: Vec<u64> = (start_val as u64..end_val as u64).collect();
        let range2_gen = gen_batch()
            .col("value", array::cycle::<Int32Type>(values_second_half))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids_second_half))
            .into_df_stream(
                RowCount::from(DEFAULT_BTREE_BATCH_SIZE / 2),
                BatchCount::from(3),
            );
        let range2_data_source = Box::pin(RecordBatchStreamAdapter::new(
            range2_gen.schema(),
            range2_gen,
        ));

        train_btree_index(
            range2_data_source,
            old_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            Option::from(2u32),
        )
        .await
        .unwrap();

        // Merge the fragment files
        let part_page_files = vec![
            part_page_data_file_path(1 << 32),
            part_page_data_file_path(2 << 32),
        ];

        let part_lookup_files = vec![
            part_lookup_file_path(1 << 32),
            part_lookup_file_path(2 << 32),
        ];

        super::merge_metadata_files(
            old_store.as_ref(),
            &part_page_files,
            &part_lookup_files,
            Option::from(1usize),
            noop_progress(),
        )
        .await
        .unwrap();

        // create some update data
        let start_val = (DEFAULT_BTREE_BATCH_SIZE * 2) as i32;
        let end_val = (DEFAULT_BTREE_BATCH_SIZE * 3) as i32;
        let row_id_delta = (DEFAULT_BTREE_BATCH_SIZE * 3) as i32;
        let values: Vec<i32> = (start_val..end_val).collect();
        let row_ids: Vec<u64> =
            ((start_val + row_id_delta) as u64..(end_val + row_id_delta) as u64).collect();
        let update_data = gen_batch()
            .col("value", array::cycle::<Int32Type>(values))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids))
            .into_df_stream(
                RowCount::from(DEFAULT_BTREE_BATCH_SIZE / 2),
                BatchCount::from(2),
            );
        let update_data_source = Box::pin(RecordBatchStreamAdapter::new(
            update_data.schema(),
            update_data,
        ));

        let ranged_index = BTreeIndex::load(old_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // update the ranged index
        ranged_index
            .update(update_data_source, new_store.as_ref(), None)
            .await
            .expect("Error in updating ranged index");

        let updated_index =
            BTreeIndex::load(new_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        assert!(
            updated_index.ranges_to_files.is_none(),
            "Updated ranged-btree-index should fall back to non-ranged"
        );

        let updated_value = (DEFAULT_BTREE_BATCH_SIZE * 2 + (DEFAULT_BTREE_BATCH_SIZE / 2)) as i32;
        let updated_query = SargableQuery::Equals(ScalarValue::Int32(Some(updated_value)));

        let query_result = updated_index
            .search(&updated_query, &NoOpMetricsCollector)
            .await
            .unwrap();
        match query_result {
            SearchResult::Exact(row_id_map) => {
                assert!(
                    row_id_map.selected(updated_value as u64),
                    "Updated index should contain original rowids."
                );
                assert!(
                    row_id_map.selected((updated_value + row_id_delta) as u64),
                    "Updated index should contain new rowids"
                );
            }
            _ => {
                panic!("Btree search result should always be Exact.");
            }
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_with_exact_row_id_filter() {
        let old_tmpdir = TempObjDir::default();
        let old_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            old_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let new_tmpdir = TempObjDir::default();
        let new_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            new_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let old_data = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(512), BatchCount::from(2));
        let old_data_source = Box::pin(RecordBatchStreamAdapter::new(old_data.schema(), old_data));
        train_btree_index(
            old_data_source,
            old_store.as_ref(),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            None,
        )
        .await
        .unwrap();

        let index = BTreeIndex::load(old_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let new_data = gen_batch()
            .col("value", array::step_custom::<Int32Type>(2000, 1))
            .col("_rowaddr", array::step_custom::<UInt64Type>(2000, 1))
            .into_df_stream(RowCount::from(100), BatchCount::from(1));
        let new_data_source = Box::pin(RecordBatchStreamAdapter::new(new_data.schema(), new_data));

        let mut retained_old_rows = RowAddrTreeMap::new();
        retained_old_rows.insert_range(0..64);
        retained_old_rows.insert_range(300..364);

        index
            .update(
                new_data_source,
                new_store.as_ref(),
                Some(OldIndexDataFilter::RowIds(retained_old_rows)),
            )
            .await
            .unwrap();

        let updated_index =
            BTreeIndex::load(new_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        let present = |value: i32| {
            let updated_index = updated_index.clone();
            async move {
                let query = SargableQuery::Equals(ScalarValue::Int32(Some(value)));
                match updated_index
                    .search(&query, &NoOpMetricsCollector)
                    .await
                    .unwrap()
                {
                    SearchResult::Exact(row_id_map) => row_id_map.selected(value as u64),
                    _ => unreachable!("Btree search result should always be Exact"),
                }
            }
        };

        assert!(present(12).await);
        assert!(present(320).await);
        assert!(!present(120).await);
        assert!(!present(420).await);
        assert!(present(2005).await);
    }

    /// Rust equivalent of Python test `test_btree_remap_big_deletions`
    ///
    /// This test verifies that btree index remapping works correctly when a large
    /// portion of the data is deleted. The Python test:
    /// 1. Writes 15K rows in 3 fragments (values 0-14999)
    /// 2. Creates a btree index (will have multiple pages)
    /// 3. Deletes rows where a > 1000 AND a < 10000 (deletes values 1001-9999)
    /// 4. Runs compaction (materializes deletions via remap)
    /// 5. Verifies the index still works for remaining values
    #[tokio::test]
    async fn test_btree_remap_big_deletions() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Generate 15000 rows with values 0-14999 and row_ids 0-14999
        // Using a smaller batch size to ensure we get multiple pages
        let batch_size = 4096;
        let total_rows = 15000;

        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(total_rows), BatchCount::from(1));

        train_btree_index(stream, test_store.as_ref(), batch_size, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Create a mapping that simulates deleting rows where value > 1000 AND value < 10000
        // Since values match row_ids in our test data:
        // - Rows 0-1000 (values 0-1000) are kept with same row_ids
        // - Rows 1001-9999 (values 1001-9999) are deleted (mapped to None)
        // - Rows 10000-14999 (values 10000-14999) are remapped to new row_ids 1001-5999
        let mut mapping: HashMap<u64, Option<u64>> = HashMap::new();

        // Mark deleted rows (values 1001-9999)
        for old_id in 1001..10000 {
            mapping.insert(old_id, None);
        }

        // Remap all other rows
        for (new_id, old_id) in (100_000..).zip((0..1000).chain(10000..15000)) {
            mapping.insert(old_id, Some(new_id));
        }

        let remap_dir = TempObjDir::default();
        let remap_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            remap_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Remap the index with our deletion mapping
        index
            .remap(&RowAddrRemap::direct(mapping), remap_store.as_ref())
            .await
            .unwrap();

        let remapped_index =
            BTreeIndex::load(remap_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

        // Verify values that should exist (values 0-1000 and 10000-14999)
        // These correspond to: original values 0-1000 at row_ids 0-1000
        // and original values 10000-14999 at new row_ids 1001-5999
        let should_exist = vec![0, 500, 1000, 10000, 13000, 14000, 14999];
        for value in should_exist {
            let query = SargableQuery::Equals(ScalarValue::Int32(Some(value)));
            let result = remapped_index
                .search(&query, &NoOpMetricsCollector)
                .await
                .unwrap();
            match result {
                SearchResult::Exact(row_id_map) => {
                    assert!(
                        !row_id_map.is_empty(),
                        "Value {} should exist in remapped index but was not found",
                        value
                    );
                }
                _ => {
                    panic!("Btree search result should always be Exact.");
                }
            }
        }

        // Verify values that should NOT exist (values 1001-9999 were deleted)
        let should_not_exist = vec![1001, 5000, 8000, 9999];
        for value in should_not_exist {
            let query = SargableQuery::Equals(ScalarValue::Int32(Some(value)));
            let result = remapped_index
                .search(&query, &NoOpMetricsCollector)
                .await
                .unwrap();
            match result {
                SearchResult::Exact(row_id_map) => {
                    assert!(
                        row_id_map.is_empty(),
                        "Value {} should NOT exist in remapped index but was found",
                        value
                    );
                }
                _ => {
                    panic!("Btree search result should always be Exact.");
                }
            }
        }
    }

    /// Regression test: BTree search skips null pages only when the caller
    /// explicitly opts out of NULL tracking.
    #[tokio::test]
    async fn test_search_null_tracking_options_for_absent_value() {
        use arrow_array::{Int32Array, UInt64Array};

        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create sorted (nulls-first) data with 80% nulls and batch_size = 1000 so
        // training produces genuine all-null pages (pages 0..3) and a non-null page
        // (page 4: [100, 1099]), where value 0 never appears.
        let num_rows = 5000u64;
        let null_rows = 4000u64;
        let values: Int32Array = (0..num_rows)
            .map(|i| {
                if i < null_rows {
                    None // 80% null -> 4 full all-null pages of 1000 rows each
                } else {
                    Some(100 + (i - null_rows) as i32) // non-null values in [100, 1099]
                }
            })
            .collect();
        let row_ids = UInt64Array::from_iter_values(0..num_rows);
        let data = arrow_array::RecordBatch::try_from_iter(vec![
            ("value", Arc::new(values) as arrow_array::ArrayRef),
            ("_rowaddr", Arc::new(row_ids) as arrow_array::ArrayRef),
        ])
        .unwrap();

        let schema = data.schema();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(data)]),
        ));
        train_btree_index(stream, test_store.as_ref(), 1000, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Verify we have all-null pages (the bug depends on this)
        assert!(
            !index.page_lookup.all_null_pages.is_empty(),
            "Test setup requires all-null pages; got null_pages={}, all_null_pages={}",
            index.page_lookup.null_pages.len(),
            index.page_lookup.all_null_pages.len(),
        );

        let query = SargableQuery::Equals(ScalarValue::Int32(Some(0)));

        // A top-level positive filter can discard NULL results. No BTree page
        // should be read when the searched value is absent.
        let metrics = LocalMetricsCollector::default();
        let result = index
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &metrics,
            )
            .await
            .unwrap();
        assert_eq!(result, SearchResult::exact(RowAddrTreeMap::default()));
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.comparisons.load(Ordering::Relaxed), 0);

        // The existing search API keeps its NULL-preserving behavior for
        // callers that need three-valued logic.
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(set) => {
                // No rows should be TRUE (value 0 doesn't exist)
                assert!(set.true_rows().is_empty(), "No rows should match Equals(0)");
                // NULL rows MUST be tracked as null
                assert!(
                    !set.null_rows().is_empty(),
                    "Null rows must be tracked even when no pages match the value"
                );
            }
            _ => panic!("BTree search should return Exact"),
        }

        // Also verify Range query tracks nulls when no values match
        let result = index
            .search(
                &SargableQuery::Range(
                    std::ops::Bound::Unbounded,
                    std::ops::Bound::Excluded(ScalarValue::Int32(Some(50))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();

        match result {
            SearchResult::Exact(set) => {
                assert!(set.true_rows().is_empty(), "No rows should be < 50");
                assert!(
                    !set.null_rows().is_empty(),
                    "Null rows must be tracked for range queries too"
                );
            }
            _ => panic!("BTree search should return Exact"),
        }
    }

    /// Regression test: disabling NULL tracking also omits NULL rows from a
    /// candidate page that contains both matching and NULL values.
    #[tokio::test]
    async fn test_search_without_null_tracking_on_mixed_page() {
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        let data = record_batch!(
            ("value", Int32, [None, Some(5), Some(7)]),
            ("_rowaddr", UInt64, [0, 1, 2])
        )
        .unwrap();
        let schema = data.schema();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async { Ok(data) }),
        ));
        train_btree_index(stream, test_store.as_ref(), 3, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(index.page_lookup.null_pages, vec![0]);

        let query = SargableQuery::Equals(ScalarValue::Int32(Some(5)));
        let result = index
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let SearchResult::Exact(row_ids) = result else {
            panic!("BTree search should be exact");
        };
        assert_eq!(row_ids.true_rows(), RowAddrTreeMap::from_iter([1]));
        assert!(row_ids.null_rows().is_empty());

        let tracked = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let SearchResult::Exact(tracked) = tracked else {
            panic!("BTree search should be exact");
        };
        assert_eq!(tracked.true_rows(), RowAddrTreeMap::from_iter([1]));
        assert_eq!(tracked.null_rows(), &RowAddrTreeMap::from_iter([0]));
    }

    /// Row ids that span many fragments, interleaved so that every page holds
    /// rows from (almost) every fragment. The search result is assembled once
    /// from all pages' id arrays rather than per page, so this checks that the
    /// bucketing by fragment reproduces exactly the expected TRUE and NULL
    /// sets for range, IN, equality and IS NULL queries, with and without null
    /// tracking.
    #[tokio::test]
    async fn test_search_assembles_rows_across_many_fragments() {
        use arrow_array::{Int32Array, UInt64Array};

        const NUM_FRAGMENTS: u64 = 200;
        const ROWS_PER_FRAGMENT: u64 = 64;
        const NUM_ROWS: u64 = NUM_FRAGMENTS * ROWS_PER_FRAGMENT;
        // Larger than NUM_FRAGMENTS so each page spans every fragment.
        const PAGE_SIZE: u64 = 256;
        const NULL_EVERY: u64 = 50;

        // Row `i` has value `i` (or NULL every 50th row) and lives at offset
        // `i / NUM_FRAGMENTS` of fragment `i % NUM_FRAGMENTS`, so consecutive
        // values sit in different fragments.
        let addr_of = |i: u64| {
            u64::from(RowAddress::new_from_parts(
                (i % NUM_FRAGMENTS) as u32,
                (i / NUM_FRAGMENTS) as u32,
            ))
        };
        let is_null = |i: u64| i.is_multiple_of(NULL_EVERY);

        let values: Int32Array = (0..NUM_ROWS)
            .map(|i| if is_null(i) { None } else { Some(i as i32) })
            .collect();
        let row_ids = UInt64Array::from_iter_values((0..NUM_ROWS).map(addr_of));
        let data = RecordBatch::try_from_iter(vec![
            ("value", Arc::new(values) as arrow_array::ArrayRef),
            ("_rowaddr", Arc::new(row_ids) as arrow_array::ArrayRef),
        ])
        .unwrap();
        // Training expects value-sorted, page-sized batches (nulls last, as
        // DataFusion's default sort would produce them).
        let data = lance_arrow::RecordBatchExt::sort_by_column(
            &data,
            0,
            Some(arrow_schema::SortOptions {
                descending: false,
                nulls_first: false,
            }),
        )
        .unwrap();
        let schema = data.schema();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::once(async { Ok(data) }),
        )) as SendableRecordBatchStream;
        let stream = break_stream(stream, PAGE_SIZE as usize).map_err(DataFusionError::from);
        let stream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)) as SendableRecordBatchStream;

        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        train_btree_index(stream, test_store.as_ref(), PAGE_SIZE, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let num_pages = index.page_lookup.batch.num_rows();
        assert!(num_pages > 40, "expected many pages, got {num_pages}");

        let expected_rows = |pred: &dyn Fn(u64) -> bool| -> RowAddrTreeMap {
            (0..NUM_ROWS)
                .filter(|&i| !is_null(i) && pred(i))
                .map(addr_of)
                .collect()
        };
        let all_nulls: RowAddrTreeMap =
            (0..NUM_ROWS).filter(|&i| is_null(i)).map(addr_of).collect();
        assert_eq!(all_nulls.len(), Some(NUM_ROWS / NULL_EVERY));

        // (query, expected TRUE rows, expected NULL rows when tracked)
        let int = |i: u64| ScalarValue::Int32(Some(i as i32));
        let cases: Vec<(SargableQuery, RowAddrTreeMap, RowAddrTreeMap)> = vec![
            (
                SargableQuery::Range(Bound::Included(int(3000)), Bound::Excluded(int(9000))),
                expected_rows(&|i| (3000..9000).contains(&i)),
                all_nulls.clone(),
            ),
            (
                SargableQuery::Range(Bound::Unbounded, Bound::Included(int(1234))),
                expected_rows(&|i| i <= 1234),
                all_nulls.clone(),
            ),
            (
                // 50 is a NULL slot and 99_999 is absent; both must be ignored.
                SargableQuery::IsIn(Arc::new(arrow_array::Int32Array::from(vec![
                    7, 100, 4999, 12_000, 50, 99_999,
                ]))),
                expected_rows(&|i| [7, 100, 4999, 12_000].contains(&i)),
                all_nulls.clone(),
            ),
            (
                SargableQuery::Equals(int(4242)),
                expected_rows(&|i| i == 4242),
                all_nulls.clone(),
            ),
            (
                // A value that only ever appears as NULL.
                SargableQuery::Equals(int(50)),
                RowAddrTreeMap::new(),
                all_nulls.clone(),
            ),
            (
                SargableQuery::IsNull(),
                all_nulls.clone(),
                RowAddrTreeMap::new(),
            ),
        ];

        for (query, expected_true, expected_nulls) in cases {
            for track_nulls in [true, false] {
                let result = index
                    .search_with_options(
                        &query,
                        SearchOptions::default().with_track_nulls(track_nulls),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                let SearchResult::Exact(rows) = result else {
                    panic!("BTree search should be exact");
                };
                assert_eq!(
                    rows.true_rows(),
                    expected_true,
                    "TRUE rows for {query:?} (track_nulls={track_nulls})"
                );
                let expected_nulls = if track_nulls {
                    expected_nulls.clone()
                } else {
                    RowAddrTreeMap::new()
                };
                assert_eq!(
                    rows.null_rows(),
                    &expected_nulls,
                    "NULL rows for {query:?} (track_nulls={track_nulls})"
                );
            }
        }

        // Sanity: the range result really did have to be stitched together
        // across fragments and pages. Fragments whose id is a multiple of
        // NULL_EVERY hold only NULL rows, so they carry no TRUE rows.
        let fragments_with_true_rows = (NUM_FRAGMENTS - NUM_FRAGMENTS / NULL_EVERY) as usize;
        let SearchResult::Exact(rows) = index
            .search(
                &SargableQuery::Range(Bound::Included(int(3000)), Bound::Excluded(int(9000))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("BTree search should be exact");
        };
        assert_eq!(rows.true_rows().iter().count(), fragments_with_true_rows);
    }

    fn sample_lookup_batch() -> RecordBatch {
        record_batch!(
            ("min", Int32, [Some(0), Some(10), Some(20)]),
            ("max", Int32, [Some(9), Some(19), Some(29)]),
            ("null_count", UInt32, [0, 2, 0]),
            ("page_idx", UInt32, [0, 1, 2])
        )
        .unwrap()
    }

    #[rstest::rstest]
    #[case::regular_origin(vec![Some(100), Some(104), Some(108)], vec![Some(103), Some(107), Some(109)], true)]
    #[case::overlap(vec![Some(100), Some(104)], vec![Some(104), Some(108)], false)]
    #[case::holes(vec![Some(100), Some(104)], vec![Some(102), Some(106)], false)]
    #[case::repeated_boundary(vec![Some(100), Some(100)], vec![Some(100), Some(103)], false)]
    #[case::null_prefix(vec![None, Some(100), Some(104)], vec![None, Some(103), Some(105)], true)]
    #[case::full_u64_span(vec![Some(0)], vec![Some(u64::MAX)], false)]
    #[case::upper_boundary(vec![Some(u64::MAX-7), Some(u64::MAX-3)], vec![Some(u64::MAX-4), Some(u64::MAX)], true)]
    #[case::empty(vec![], vec![], false)]
    fn test_u64_directory_matches_interval_membership(
        #[case] mins: Vec<Option<u64>>,
        #[case] maxs: Vec<Option<u64>>,
        #[case] regular: bool,
    ) {
        let page_ids = (0..mins.len())
            .rev()
            .map(|i| (i * 3 + 1) as u32)
            .collect::<Vec<_>>();
        let batch = record_batch!(
            ("min", UInt64, mins.clone()),
            ("max", UInt64, maxs.clone()),
            (
                "null_count",
                UInt32,
                mins.iter()
                    .map(|min| u32::from(min.is_none()))
                    .collect::<Vec<_>>()
            ),
            ("page_idx", UInt32, page_ids.clone())
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(batch).unwrap();
        let directory = super::lookup::RegularU64Pages::try_new(&lookup.batch, lookup.search_start);
        assert_eq!(directory.is_some(), regular);
        let keys = [
            None,
            Some(0),
            Some(99),
            Some(100),
            Some(102),
            Some(103),
            Some(104),
            Some(105),
            Some(107),
            Some(108),
            Some(109),
            Some(110),
            Some(u64::MAX - 7),
            Some(u64::MAX - 4),
            Some(u64::MAX - 3),
            Some(u64::MAX),
        ];
        for key in keys {
            let query = UInt64Array::from(vec![key, None, key]);
            let mut expected = mins
                .iter()
                .zip(&maxs)
                .zip(&page_ids)
                .filter_map(|((min, max), page)| match (key, min, max) {
                    (Some(key), Some(min), Some(max)) if key >= *min && key <= *max => Some(*page),
                    _ => None,
                })
                .collect::<Vec<_>>();
            expected.sort_unstable();
            assert_eq!(lookup.candidate_pages_for_values(&query).unwrap(), expected);
            if let Some(directory) = &directory {
                let order = LookupKeys::try_new(Arc::new(query.clone())).unwrap();
                let groups = directory.group_keys(&query, order.order.values(), &page_ids);
                assert_eq!(
                    groups.iter().map(|group| group.page_id).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }

    #[rstest::rstest]
    #[case::consecutive_pages(vec![0, 1, 2])]
    #[case::nonconsecutive_pages(vec![9, 2, 7])]
    #[case::repeated_page(vec![9, 2, 9])]
    fn test_grouped_lookup_preserves_input_positions(
        #[case] page_ids: Vec<u32>,
        #[values(false, true)] is_counted: bool,
        #[values(false, true)] has_duplicate_values: bool,
    ) {
        let mins = [100_u64, 104, 108];
        let maxs = [103_u64, 107, 110];
        let root = record_batch!(
            ("min", UInt64, mins.to_vec()),
            ("max", UInt64, maxs.to_vec()),
            ("null_count", UInt32, vec![0; 3]),
            ("page_idx", UInt32, page_ids.clone())
        )
        .unwrap();
        let directory = super::lookup::RegularU64Pages::try_new(&root, 0).unwrap();
        let queries = UInt64Array::from(vec![
            Some(101),
            Some(109),
            None,
            Some(100),
            Some(104),
            Some(100),
            Some(99),
            Some(108),
            Some(111),
            Some(u64::MAX),
            Some(103),
            Some(107),
            Some(102),
        ])
        .slice(1, 11);
        let (keys, groups) = if is_counted {
            let grouped = directory.group_unsorted_keys(&queries, &page_ids);
            assert_eq!(grouped.is_some(), page_ids == [0, 1, 2]);
            let Some((order, groups)) = grouped else {
                return;
            };
            (
                LookupKeys {
                    keys: Arc::new(queries.clone()),
                    order,
                    is_value_sorted: false,
                },
                groups,
            )
        } else {
            let keys = LookupKeys::try_new(Arc::new(queries.clone())).unwrap();
            let groups = directory.group_keys(&queries, keys.order.values(), &page_ids);
            (keys, groups)
        };
        let copies = if has_duplicate_values { 2 } else { 1 };
        let mut matches = Vec::new();
        for group in &groups {
            let values = mins
                .iter()
                .zip(&maxs)
                .zip(&page_ids)
                .filter(|(_, page_id)| **page_id == group.page_id)
                .flat_map(|((&min, &max), _)| min..=max)
                .flat_map(|value| std::iter::repeat_n(value, copies))
                .collect::<Vec<_>>();
            let addresses = values
                .iter()
                .enumerate()
                .map(|(position, value)| value - 100 + 500 + (position % copies) as u64 * 1000)
                .collect::<Vec<_>>();
            let batch =
                record_batch!(("values", UInt64, values), ("ids", UInt64, addresses)).unwrap();
            let page = FlatIndex::try_new(batch).unwrap();
            matches.extend(
                keys.match_page(&page, group.key_range, &NoOpMetricsCollector)
                    .unwrap(),
            );
        }
        let mut expected = Vec::new();
        for (position, value) in queries.iter().enumerate() {
            if let Some(value) = value.filter(|value| (100..=110).contains(value)) {
                for copy in 0..copies {
                    expected.push((position as u32, value - 100 + 500 + copy as u64 * 1000));
                }
            }
        }
        matches.sort_unstable();
        assert_eq!(matches, expected);
        if page_ids[0] == page_ids[2] {
            assert_eq!(groups.len(), 2);
            assert!(
                groups
                    .iter()
                    .find(|group| group.page_id == 9)
                    .unwrap()
                    .key_range
                    .is_none()
            );
        }
    }

    #[test]
    fn test_u64_page_groups_at_maximum_with_null_prefix() {
        let root = record_batch!(
            (
                "min",
                UInt64,
                [None, Some(u64::MAX - 7), Some(u64::MAX - 3)]
            ),
            ("max", UInt64, [None, Some(u64::MAX - 4), Some(u64::MAX)]),
            ("null_count", UInt32, [3, 0, 0]),
            ("page_idx", UInt32, [0, 1, 2])
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(root).unwrap();
        let directory =
            super::lookup::RegularU64Pages::try_new(&lookup.batch, lookup.search_start).unwrap();
        let queries = UInt64Array::from(vec![
            Some(u64::MAX),
            None,
            Some(u64::MAX - 7),
            Some(u64::MAX - 4),
            Some(u64::MAX - 8),
            Some(u64::MAX),
        ]);
        let (order, groups) = directory
            .group_unsorted_keys(&queries, lookup.page_numbers().unwrap().values())
            .unwrap();
        let mut actual = groups
            .iter()
            .flat_map(|group| {
                let (start, end) = group.key_range.unwrap();
                order.values()[start..end]
                    .iter()
                    .map(move |&position| (group.page_id, position))
            })
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, [(1, 2), (1, 3), (2, 0), (2, 5)]);
        assert!(
            directory
                .group_unsorted_keys(
                    &queries.slice(0, 1),
                    lookup.page_numbers().unwrap().values()
                )
                .is_none()
        );
    }

    fn osv(v: i32) -> OrderableScalarValue {
        OrderableScalarValue(ScalarValue::Int32(Some(v)))
    }

    /// The rewritten [`BTreeLookup`] searches the lookup batch directly, so this
    /// exercises the binary-search bounds, duplicate `min` values, a partial-null
    /// (null `min`) straddling page, and the `Matches::Some`/`All` classification.
    #[test]
    fn test_btree_lookup_pages_between() {
        // Pages sorted by `min`, NULLs first. Page 0 straddles the NULL/non-NULL
        // boundary; pages 2 and 3 share a `min` of 20.
        let batch = record_batch!(
            ("min", Int32, [None, Some(10), Some(20), Some(20), Some(40)]),
            (
                "max",
                Int32,
                [Some(5), Some(20), Some(20), Some(30), Some(50)]
            ),
            ("null_count", UInt32, [2, 0, 0, 0, 0]),
            ("page_idx", UInt32, [0, 1, 2, 3, 4])
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(batch).unwrap();
        assert_eq!(lookup.null_pages, vec![0]);
        assert!(lookup.all_null_pages.is_empty());
        assert_eq!(lookup.search_start, 0);

        let between = |lo: i32, hi: i32| {
            let mut m = lookup
                .pages_between((
                    std::ops::Bound::Included(&osv(lo)),
                    std::ops::Bound::Included(&osv(hi)),
                ))
                .unwrap();
            m.sort_by_key(|m| m.page_id());
            m
        };

        // Equality only ever yields partial (Some) matches.
        assert_eq!(lookup.pages_eq(&osv(15)).unwrap(), vec![Matches::Some(1)]);
        assert_eq!(
            lookup.pages_eq(&osv(20)).unwrap(),
            vec![Matches::Some(1), Matches::All(2), Matches::Some(3)]
        );
        assert!(lookup.pages_eq(&osv(35)).unwrap().is_empty());

        // [20, 25]: page 2 ([20, 20]) sits entirely inside -> All; pages 1 and 3
        // only partially overlap -> Some. The null-min page 0 (max 5) is excluded.
        assert_eq!(
            between(20, 25),
            vec![Matches::Some(1), Matches::All(2), Matches::Some(3)]
        );

        // A query below all non-null data still reaches the straddling page 0,
        // which is only ever a partial match because its `min` is NULL.
        assert_eq!(between(0, 5), vec![Matches::Some(0)]);

        // Unbounded above: page 4 ([40, 50]) is fully covered from 40 onward.
        assert_eq!(
            lookup
                .pages_between((
                    std::ops::Bound::Included(&osv(40)),
                    std::ops::Bound::Unbounded
                ))
                .unwrap(),
            vec![Matches::All(4)]
        );

        // Empty / inverted ranges select nothing.
        assert!(between(31, 39).is_empty());
        assert!(
            lookup
                .pages_between((
                    std::ops::Bound::Included(&osv(25)),
                    std::ops::Bound::Included(&osv(15))
                ))
                .unwrap()
                .is_empty()
        );
    }

    /// Exercises the native byte comparator path (`accessor_cmp`) for
    /// variable-length `Binary` and fixed-width `FixedSizeBinary` (e.g. UUID)
    /// columns, including the null-min straddle page and duplicate `min`s.
    #[test]
    fn test_btree_lookup_pages_eq_bytes() {
        use arrow_array::{
            ArrayRef, BinaryArray, FixedSizeBinaryArray, LargeBinaryArray, LargeStringArray,
            UInt32Array,
        };
        use arrow_schema::{DataType, Field, Schema};

        // 2-byte big-endian keys, so lexicographic byte order matches numeric
        // order. Same layout as the int test: page 0 is a null-min straddle,
        // pages 2 and 3 share `min` 20, and 35 falls in a gap.
        fn be(v: u16) -> [u8; 2] {
            v.to_be_bytes()
        }
        let mins = [None, Some(10u16), Some(20), Some(20), Some(40)];
        let maxs = [Some(5u16), Some(20), Some(20), Some(30), Some(50)];
        let null_count = UInt32Array::from(vec![2u32, 0, 0, 0, 0]);
        let page_idx = UInt32Array::from(vec![0u32, 1, 2, 3, 4]);

        let assert_byte_lookup =
            |min_arr: ArrayRef, max_arr: ArrayRef, sv: &dyn Fn(u16) -> ScalarValue| {
                let batch = RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("min", min_arr.data_type().clone(), true),
                        Field::new("max", max_arr.data_type().clone(), true),
                        Field::new("null_count", DataType::UInt32, false),
                        Field::new("page_idx", DataType::UInt32, false),
                    ])),
                    vec![
                        min_arr,
                        max_arr,
                        Arc::new(null_count.clone()),
                        Arc::new(page_idx.clone()),
                    ],
                )
                .unwrap();
                let lookup = BTreeLookup::try_new(batch).unwrap();

                let eq = |v: u16| {
                    let mut p: Vec<u32> = lookup
                        .pages_eq(&OrderableScalarValue(sv(v)))
                        .unwrap()
                        .into_iter()
                        .map(|m| m.page_id())
                        .collect();
                    p.sort_unstable();
                    p
                };
                assert_eq!(eq(15), vec![1]); // only page 1 ([10, 20])
                assert_eq!(eq(20), vec![1, 2, 3]); // shared min of 2 & 3, max of 1
                assert!(eq(35).is_empty()); // gap between pages 3 and 4
                assert_eq!(eq(5), vec![0]); // reaches the null-min straddle via its max

                // IN merges and dedups across values.
                let mut in_pages: Vec<u32> = lookup
                    .pages_in(
                        ScalarValue::iter_to_array([sv(5), sv(15)])
                            .unwrap()
                            .as_ref(),
                    )
                    .unwrap()
                    .into_iter()
                    .map(|m| m.page_id())
                    .collect();
                in_pages.sort_unstable();
                assert_eq!(in_pages, vec![0, 1]);
            };

        let fsb = |arr: &[Option<u16>]| -> ArrayRef {
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    arr.iter().copied().map(|o| o.map(be)),
                    2,
                )
                .unwrap(),
            )
        };
        assert_byte_lookup(fsb(&mins), fsb(&maxs), &|v| {
            ScalarValue::FixedSizeBinary(2, Some(be(v).to_vec()))
        });

        let bin = |arr: &[Option<u16>]| -> ArrayRef {
            Arc::new(BinaryArray::from_iter(
                arr.iter().copied().map(|o| o.map(|v| be(v).to_vec())),
            ))
        };
        assert_byte_lookup(bin(&mins), bin(&maxs), &|v| {
            ScalarValue::Binary(Some(be(v).to_vec()))
        });

        let lbin = |arr: &[Option<u16>]| -> ArrayRef {
            Arc::new(LargeBinaryArray::from_iter(
                arr.iter().copied().map(|o| o.map(|v| be(v).to_vec())),
            ))
        };
        assert_byte_lookup(lbin(&mins), lbin(&maxs), &|v| {
            ScalarValue::LargeBinary(Some(be(v).to_vec()))
        });

        // `LargeUtf8` over zero-padded decimal strings, whose lexicographic order
        // matches the numeric order of the keys.
        let lstr = |arr: &[Option<u16>]| -> ArrayRef {
            Arc::new(LargeStringArray::from_iter(
                arr.iter().copied().map(|o| o.map(|v| format!("{v:02}"))),
            ))
        };
        assert_byte_lookup(lstr(&mins), lstr(&maxs), &|v| {
            ScalarValue::LargeUtf8(Some(format!("{v:02}")))
        });
    }

    /// Exercises the physical-type reinterpret path: temporal columns (`Date32`
    /// over `i32`, `Timestamp` over `i64`) are compared through the integer native
    /// path without a dedicated per-type branch.
    #[test]
    fn test_btree_lookup_pages_eq_temporal() {
        use arrow_array::{ArrayRef, Date32Array, TimestampMicrosecondArray, UInt32Array};
        use arrow_schema::{DataType, Field, Schema};

        let null_count = UInt32Array::from(vec![2u32, 0, 0, 0, 0]);
        let page_idx = UInt32Array::from(vec![0u32, 1, 2, 3, 4]);

        let assert_lookup =
            |min_arr: ArrayRef, max_arr: ArrayRef, sv: &dyn Fn(i64) -> ScalarValue| {
                let batch = RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("min", min_arr.data_type().clone(), true),
                        Field::new("max", max_arr.data_type().clone(), true),
                        Field::new("null_count", DataType::UInt32, false),
                        Field::new("page_idx", DataType::UInt32, false),
                    ])),
                    vec![
                        min_arr,
                        max_arr,
                        Arc::new(null_count.clone()),
                        Arc::new(page_idx.clone()),
                    ],
                )
                .unwrap();
                let lookup = BTreeLookup::try_new(batch).unwrap();
                let eq = |v: i64| {
                    let mut p: Vec<u32> = lookup
                        .pages_eq(&OrderableScalarValue(sv(v)))
                        .unwrap()
                        .into_iter()
                        .map(|m| m.page_id())
                        .collect();
                    p.sort_unstable();
                    p
                };
                assert_eq!(eq(15), vec![1]); // only page 1 ([10, 20])
                assert_eq!(eq(20), vec![1, 2, 3]); // shared min of 2 & 3, max of 1
                assert!(eq(35).is_empty()); // gap between pages 3 and 4
                assert_eq!(eq(5), vec![0]); // reaches the null-min straddle via its max
            };

        // Timestamp (i64-backed) → Int64 native path.
        assert_lookup(
            Arc::new(TimestampMicrosecondArray::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::TimestampMicrosecond(Some(v), None),
        );

        // Date32 (i32-backed) → Int32 native path.
        assert_lookup(
            Arc::new(Date32Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(Date32Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::Date32(Some(v as i32)),
        );
    }

    #[rstest::rstest]
    #[case::timestamp_timezone(
        ScalarValue::TimestampMicrosecond(Some(42), Some("America/Los_Angeles".into())),
        ScalarValue::TimestampMicrosecond(Some(42), Some("UTC".into())),
        ScalarValue::TimestampMillisecond(Some(42), Some("UTC".into()))
    )]
    #[case::decimal_precision(
        ScalarValue::Decimal128(Some(42), 12, 2),
        ScalarValue::Decimal128(Some(42), 8, 2),
        ScalarValue::Decimal128(Some(42), 8, 1)
    )]
    fn test_lookup_with_different_key_metadata(
        #[case] stored: ScalarValue,
        #[case] equivalent: ScalarValue,
        #[case] incompatible: ScalarValue,
        #[values(false, true)] dictionary: bool,
    ) {
        let key = |value| {
            if dictionary {
                ScalarValue::Dictionary(Box::new(DataType::Int16), Box::new(value))
            } else {
                value
            }
        };
        let stored = key(stored).to_array().unwrap();
        let equivalent = key(equivalent);
        let in_list = equivalent.to_array().unwrap();
        let incompatible = key(incompatible).to_array().unwrap();
        let lookup = BTreeLookup::try_new(
            RecordBatch::try_from_iter([
                ("min", stored.clone()),
                ("max", stored.clone()),
                (
                    "null_count",
                    Arc::new(arrow_array::UInt32Array::from(vec![0])) as ArrayRef,
                ),
                (
                    "page_idx",
                    Arc::new(arrow_array::UInt32Array::from(vec![0])),
                ),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            lookup.pages_eq(&OrderableScalarValue(equivalent)).unwrap(),
            [Matches::All(0)]
        );
        assert_eq!(
            lookup.pages_in(in_list.as_ref()).unwrap(),
            [Matches::All(0)]
        );
        let error = lookup.pages_in(incompatible.as_ref()).unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains(&format!(
            "type {} but page bounds have type {}",
            incompatible.data_type(),
            stored.data_type()
        )));

        let page = FlatIndex::try_new(
            RecordBatch::try_from_iter([
                (super::BTREE_VALUES_COLUMN, stored),
                (
                    super::BTREE_IDS_COLUMN,
                    Arc::new(UInt64Array::from(vec![17])) as ArrayRef,
                ),
            ])
            .unwrap(),
        )
        .unwrap();
        let matched = page
            .search_matches(&SargableQuery::IsIn(in_list), true, &NoOpMetricsCollector)
            .unwrap();
        assert_eq!(
            matched.into_row_addr_set().unwrap(),
            lance_select::NullableRowAddrSet::new(
                lance_select::RowAddrTreeMap::from_iter([17]),
                lance_select::RowAddrTreeMap::new()
            ),
        );
    }

    /// Exercises the remaining physical-type dispatch arms that the temporal and
    /// byte tests don't reach: every integer width and signedness, `Float16`, and
    /// the 128-/256-bit decimal paths. All share the temporal test's numeric layout
    /// (mins `[_, 10, 20, 20, 40]`, maxs `[5, 20, 20, 30, 50]`) so the assertions are
    /// identical; only the array/scalar type varies.
    #[test]
    fn test_btree_lookup_pages_eq_numeric_widths() {
        use arrow::datatypes::i256;
        use arrow_array::{
            ArrayRef, Decimal128Array, Decimal256Array, Float16Array, Int8Array, Int16Array,
            UInt8Array, UInt16Array, UInt32Array, UInt64Array,
        };
        use arrow_schema::{DataType, Field, Schema};
        use half::f16;

        let null_count = UInt32Array::from(vec![2u32, 0, 0, 0, 0]);
        let page_idx = UInt32Array::from(vec![0u32, 1, 2, 3, 4]);
        let assert_lookup =
            |min_arr: ArrayRef, max_arr: ArrayRef, sv: &dyn Fn(i64) -> ScalarValue| {
                let batch = RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("min", min_arr.data_type().clone(), true),
                        Field::new("max", max_arr.data_type().clone(), true),
                        Field::new("null_count", DataType::UInt32, false),
                        Field::new("page_idx", DataType::UInt32, false),
                    ])),
                    vec![
                        min_arr,
                        max_arr,
                        Arc::new(null_count.clone()),
                        Arc::new(page_idx.clone()),
                    ],
                )
                .unwrap();
                let lookup = BTreeLookup::try_new(batch).unwrap();
                let eq = |v: i64| {
                    let mut p: Vec<u32> = lookup
                        .pages_eq(&OrderableScalarValue(sv(v)))
                        .unwrap()
                        .into_iter()
                        .map(|m| m.page_id())
                        .collect();
                    p.sort_unstable();
                    p
                };
                assert_eq!(eq(15), vec![1]); // only page 1 ([10, 20])
                assert_eq!(eq(20), vec![1, 2, 3]); // shared min of 2 & 3, max of 1
                assert!(eq(35).is_empty()); // gap between pages 3 and 4
                assert_eq!(eq(5), vec![0]); // reaches the null-min straddle via its max
            };

        assert_lookup(
            Arc::new(Int8Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(Int8Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::Int8(Some(v as i8)),
        );
        assert_lookup(
            Arc::new(Int16Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(Int16Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::Int16(Some(v as i16)),
        );
        assert_lookup(
            Arc::new(UInt8Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(UInt8Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::UInt8(Some(v as u8)),
        );
        assert_lookup(
            Arc::new(UInt16Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(UInt16Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::UInt16(Some(v as u16)),
        );
        assert_lookup(
            Arc::new(UInt32Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(UInt32Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::UInt32(Some(v as u32)),
        );
        assert_lookup(
            Arc::new(UInt64Array::from(vec![
                None,
                Some(10),
                Some(20),
                Some(20),
                Some(40),
            ])),
            Arc::new(UInt64Array::from(vec![
                Some(5),
                Some(20),
                Some(20),
                Some(30),
                Some(50),
            ])),
            &|v| ScalarValue::UInt64(Some(v as u64)),
        );

        let f = |v: f64| f16::from_f64(v);
        assert_lookup(
            Arc::new(Float16Array::from(vec![
                None,
                Some(f(10.0)),
                Some(f(20.0)),
                Some(f(20.0)),
                Some(f(40.0)),
            ])),
            Arc::new(Float16Array::from(vec![
                Some(f(5.0)),
                Some(f(20.0)),
                Some(f(20.0)),
                Some(f(30.0)),
                Some(f(50.0)),
            ])),
            &|v| ScalarValue::Float16(Some(f(v as f64))),
        );

        // Decimal128 (i128 native path). Comparison is on the raw integer, so a
        // scale of 0 lets the values double as plain integers.
        let dec128 = |vals: Vec<Option<i128>>| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(vals)
                    .with_precision_and_scale(18, 0)
                    .unwrap(),
            )
        };
        assert_lookup(
            dec128(vec![None, Some(10), Some(20), Some(20), Some(40)]),
            dec128(vec![Some(5), Some(20), Some(20), Some(30), Some(50)]),
            &|v| ScalarValue::Decimal128(Some(v as i128), 18, 0),
        );

        // Decimal256 (i256 native path).
        let dec256 = |vals: Vec<Option<i128>>| -> ArrayRef {
            Arc::new(
                Decimal256Array::from(
                    vals.into_iter()
                        .map(|o| o.map(i256::from_i128))
                        .collect::<Vec<_>>(),
                )
                .with_precision_and_scale(40, 0)
                .unwrap(),
            )
        };
        assert_lookup(
            dec256(vec![None, Some(10), Some(20), Some(20), Some(40)]),
            dec256(vec![Some(5), Some(20), Some(20), Some(30), Some(50)]),
            &|v| ScalarValue::Decimal256(Some(i256::from_i128(v as i128)), 40, 0),
        );
    }

    /// Exercises the NULL paths of the lookup directly: `pages_eq(NULL)` and
    /// `pages_in` with a NULL in the value list (and a NULL-only list), including
    /// the partial-null (`Some`) vs entirely-null (`All`) page classification.
    #[test]
    fn test_btree_lookup_pages_null() {
        // Page 0 is entirely null (null max -> All); page 1 is a partial-null
        // straddle (max 5, null_count > 0 -> Some); page 2 also carries a null.
        let batch = record_batch!(
            ("min", Int32, [None, None, Some(10), Some(20), Some(40)]),
            ("max", Int32, [None, Some(5), Some(20), Some(30), Some(50)]),
            ("null_count", UInt32, [3, 2, 1, 0, 0]),
            ("page_idx", UInt32, [0, 1, 2, 3, 4])
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(batch).unwrap();
        assert_eq!(lookup.all_null_pages, vec![0]);
        assert_eq!(lookup.null_pages, vec![1, 2]);

        // pages_eq(NULL) short-circuits to the null pages: partial-null pages are
        // `Some`, the entirely-null page is `All`.
        assert_eq!(
            lookup
                .pages_eq(&OrderableScalarValue(ScalarValue::Int32(None)))
                .unwrap(),
            vec![Matches::Some(1), Matches::Some(2), Matches::All(0)]
        );

        let in_ids = |values: &dyn Array| {
            lookup
                .pages_in(values)
                .unwrap()
                .into_iter()
                .map(|m| m.page_id())
                .collect::<Vec<_>>()
        };
        // Baseline: a non-null value only -> just its value page.
        assert_eq!(in_ids(&Int32Array::from(vec![45])), vec![4]);
        // A sliced list with NULL unions in every null page, but its non-null
        // candidates (used for ordered searches) exclude all three null pages.
        let values = Int32Array::from(vec![Some(25), None, Some(45), Some(5)]).slice(1, 2);
        assert_eq!(lookup.candidate_pages_for_values(&values).unwrap(), vec![4]);
        assert_eq!(in_ids(&values), vec![0, 1, 2, 4]);
        // A NULL-only list (empty non-null set) returns exactly the null pages.
        assert_eq!(in_ids(&Int32Array::from(vec![None])), vec![0, 1, 2]);
        assert_eq!(in_ids(&arrow_array::NullArray::new(1)), vec![0, 1, 2]);
        assert!(in_ids(&Int32Array::from(Vec::<i32>::new())).is_empty());

        let error = lookup.pages_in(&StringArray::from(vec!["45"])).unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("Utf8 but page bounds have type Int32")
        );
    }

    /// A 0-row page_lookup batch (an index over an empty dataset) must yield no
    /// candidates for any query rather than panicking on the binary-search bounds.
    #[test]
    fn test_btree_lookup_empty_batch() {
        use arrow_schema::{DataType, Field, Schema};

        let schema = Arc::new(Schema::new(vec![
            Field::new("min", DataType::Int32, true),
            Field::new("max", DataType::Int32, true),
            Field::new("null_count", DataType::UInt32, false),
            Field::new("page_idx", DataType::UInt32, false),
        ]));
        let lookup = BTreeLookup::try_new(RecordBatch::new_empty(schema)).unwrap();
        assert_eq!(lookup.search_start, 0);
        assert!(lookup.null_pages.is_empty());
        assert!(lookup.all_null_pages.is_empty());

        assert!(lookup.pages_eq(&osv(5)).unwrap().is_empty());
        assert!(
            lookup
                .pages_in(&Int32Array::from(vec![5]))
                .unwrap()
                .is_empty()
        );
        assert!(
            lookup
                .pages_between((
                    std::ops::Bound::Included(&osv(0)),
                    std::ops::Bound::Included(&osv(100)),
                ))
                .unwrap()
                .is_empty()
        );
        assert!(lookup.pages_null().is_empty());
    }

    /// A straddle page (null `min`, non-null `max`) can sort ahead of an entirely-
    /// null page within the leading NULL-`min` group. When it does, `search_start`
    /// points at the straddle and the all-null page falls inside the forward-scan
    /// window, so both the equality and range scans must skip it (it matches only
    /// IS NULL).
    #[test]
    fn test_btree_lookup_skips_all_null_page_in_scan_window() {
        // Page 0: straddle (null min, max 5). Page 1: entirely null (null min/max).
        let batch = record_batch!(
            ("min", Int32, [None, None, Some(10), Some(20), Some(40)]),
            ("max", Int32, [Some(5), None, Some(20), Some(30), Some(50)]),
            ("null_count", UInt32, [2, 3, 0, 0, 0]),
            ("page_idx", UInt32, [0, 1, 2, 3, 4])
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(batch).unwrap();
        assert_eq!(lookup.search_start, 0); // straddle page 0 has a non-null max
        assert_eq!(lookup.all_null_pages, vec![1]);
        assert_eq!(lookup.null_pages, vec![0]);

        // Equality for 5 peeks left across the all-null page 1 (index 1, inside the
        // scan window) and must skip it, reaching only the straddle page 0.
        assert_eq!(
            lookup
                .pages_eq(&osv(5))
                .unwrap()
                .into_iter()
                .map(|m| m.page_id())
                .collect::<Vec<_>>(),
            vec![0]
        );

        // The same all-null page sits inside the range scan window and is skipped:
        // page 0 (straddle) is a partial match, pages 2-4 are fully covered.
        let mut between = lookup
            .pages_between((
                std::ops::Bound::Included(&osv(0)),
                std::ops::Bound::Included(&osv(100)),
            ))
            .unwrap();
        between.sort_by_key(|m| m.page_id());
        assert_eq!(
            between,
            vec![
                Matches::Some(0),
                Matches::All(2),
                Matches::All(3),
                Matches::All(4),
            ]
        );
    }

    #[tokio::test]
    async fn test_btree_result_cache_reuses_warm_state_and_preserves_nulls() {
        let values = (0..512_i32)
            .map(|i| (i >= 32).then_some(i - 32))
            .collect::<Vec<_>>();
        let row_ids = (0..512_u32)
            .map(|i| u64::from(RowAddress::new_from_parts(i % 16, i / 16)))
            .collect::<Vec<_>>();
        let data = record_batch!(
            ("value", Int32, values),
            ("_rowaddr", UInt64, row_ids.clone())
        )
        .unwrap();
        let schema = data.schema();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::once(async move { Ok(data) }),
        )) as SendableRecordBatchStream;
        let stream = break_stream(stream, 2).map_err(DataFusionError::from);
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        // A small page size creates a broad-search fixture with only 512 rows.
        train_btree_index(stream, store.as_ref(), 2, None, None)
            .await
            .unwrap();
        let cache = LanceCache::with_capacity(32 * 1024 * 1024);
        let index = BTreeIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();
        let plugin = BTreeIndexPlugin;
        plugin
            .put_in_cache(store.clone(), &cache, index.clone())
            .await
            .unwrap();
        let reopened = plugin
            .get_from_cache(store.clone(), None, &cache)
            .await
            .unwrap()
            .unwrap();
        let fresh = BTreeIndex::load(store, None, &cache, true).await.unwrap();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(0))),
            Bound::Unbounded,
        );
        let expected_true: RowAddrTreeMap = row_ids[32..].iter().copied().collect();

        for track_nulls in [false, true] {
            let options = SearchOptions::default().with_track_nulls(track_nulls);
            let key =
                super::QueryResultKey::new(&index.result_cache.identity, &query, options).unwrap();
            assert!(index.index_cache.get_with_key(&key).await.is_none());
            let expected_nulls: RowAddrTreeMap = if track_nulls {
                row_ids[..32].iter().copied().collect()
            } else {
                RowAddrTreeMap::new()
            };
            let SearchResult::Exact(rows) = index
                .search_with_options(&query, options, &NoOpMetricsCollector)
                .await
                .unwrap()
            else {
                panic!("a BTree search must be exact");
            };
            assert_eq!(rows.true_rows(), expected_true);
            assert_eq!(rows.null_rows(), &expected_nulls);
            // The first observation stays outside the weighted cache. A warm
            // reopen shares the observation and may admit on the second search.
            assert!(index.index_cache.get_with_key(&key).await.is_none());
            assert_eq!(
                reopened
                    .search_with_options(&query, options, &NoOpMetricsCollector)
                    .await
                    .unwrap(),
                SearchResult::Exact(rows.clone()),
            );
            assert!(index.index_cache.get_with_key(&key).await.is_some());

            let warm = LocalMetricsCollector::default();
            assert_eq!(
                reopened
                    .search_with_options(&query, options, &warm)
                    .await
                    .unwrap(),
                SearchResult::Exact(rows),
            );
            // A result hit replaces hundreds of per-page cache accesses.
            assert_eq!(warm.index_cache_hits(), 1);
            assert_eq!(warm.index_cache_misses(), 0);
            let fresh_key =
                super::QueryResultKey::new(&fresh.result_cache.identity, &query, options).unwrap();
            assert!(fresh.index_cache.get_with_key(&fresh_key).await.is_none());
        }

        let point = SargableQuery::Equals(ScalarValue::Int32(Some(10)));
        let options = SearchOptions::default().with_track_nulls(false);
        assert_eq!(
            index
                .search_with_options(&point, options, &NoOpMetricsCollector)
                .await
                .unwrap()
                .row_addrs()
                .len(),
            Some(1)
        );
        let point_key =
            super::QueryResultKey::new(&index.result_cache.identity, &point, options).unwrap();
        assert!(index.index_cache.get_with_key(&point_key).await.is_none());
    }

    fn assert_state_roundtrips(state: &BTreeIndexState) {
        let restored = deserialize_state(serialize_state(state)).unwrap();
        assert_eq!(restored.page_lookup, state.page_lookup);
        assert!(!Arc::ptr_eq(&restored.result_cache, &state.result_cache));
        assert_eq!(restored.batch_size, state.batch_size);
        assert_eq!(restored.ranges_to_files, state.ranges_to_files);
        // This flag decides whether search results are translated from row
        // addresses to row ids.
        assert_eq!(
            restored.results_are_row_addresses,
            state.results_are_row_addresses
        );
    }

    #[test]
    fn test_btree_page_key_codec() {
        // FlatIndex pages can be serialized by a persistent cache backend.
        assert!(BTreePageKey::codec().is_some());
    }

    #[test]
    fn test_btree_index_state_roundtrip() {
        // Not range-partitioned.
        assert_state_roundtrips(&BTreeIndexState::new(
            Arc::new(BTreeLookup::try_new(sample_lookup_batch()).unwrap()),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            true,
        ));

        // Range-partitioned across multiple files.
        let ranges: RangeInclusiveMap<u32, (String, u32)> = [
            (0..=99, ("part_0_page_file.lance".to_string(), 0)),
            (100..=199, ("part_1_page_file.lance".to_string(), 100)),
        ]
        .into_iter()
        .collect();
        assert_state_roundtrips(&BTreeIndexState::new(
            Arc::new(BTreeLookup::try_new(sample_lookup_batch()).unwrap()),
            8192,
            Some(Arc::new(ranges)),
            true,
        ));

        // Empty index.
        assert_state_roundtrips(&BTreeIndexState::new(
            Arc::new(
                BTreeLookup::try_new(RecordBatch::new_empty(sample_lookup_batch().schema()))
                    .unwrap(),
            ),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            true,
        ));

        // Legacy (row-id domain) segment.
        assert_state_roundtrips(&BTreeIndexState::new(
            Arc::new(BTreeLookup::try_new(sample_lookup_batch()).unwrap()),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            false,
        ));
    }

    #[tokio::test]
    async fn test_btree_index_state_reconstruct_and_plugin_cache() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(1000), BatchCount::from(5));
        train_btree_index(stream, test_store.as_ref(), 1000, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Round-trip the state through the codec and reconstruct an index from it.
        let state = BTreeIndexState::new(
            index.page_lookup.clone(),
            index.batch_size,
            index.ranges_to_files.clone(),
            index.results_are_row_addresses,
        );
        let restored = deserialize_state(serialize_state(&state)).unwrap();
        let reconstructed = restored
            .reconstruct(test_store.clone(), &LanceCache::no_cache(), None)
            .unwrap();
        assert_eq!(
            reconstructed
                .as_any()
                .downcast_ref::<BTreeIndex>()
                .unwrap()
                .page_lookup,
            index.page_lookup
        );
        assert!(index.results_are_row_addresses);

        // The plugin's put/get hooks round-trip through a real cache + the codec.
        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let plugin = BTreeIndexPlugin;
        plugin
            .put_in_cache(test_store.clone(), &cache, index.clone())
            .await
            .unwrap();
        let from_cache = plugin
            .get_from_cache(test_store.clone(), None, &cache)
            .await
            .unwrap()
            .expect("index should be served from the cache");

        // Searches against the cached index match the original.
        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Int32(Some(100))),
            std::ops::Bound::Excluded(ScalarValue::Int32(Some(200))),
        );
        let expected = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let actual = from_cache
            .search(&query, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(expected, actual);
    }

    /// `BTreeIndexPlugin::load_index` derives `results_are_row_addresses` from
    /// the `index_version` its caller passes in (the segment's own persisted
    /// `IndexMetadata::index_version`, not the plugin's current max) -- not
    /// from anything read off the file itself. The same on-disk segment must
    /// come back address-domain when told it is current, and row-id-domain
    /// when told it predates address-domain support.
    #[tokio::test]
    async fn test_load_index_derives_domain_from_passed_in_version() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(1));
        train_btree_index(stream, test_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let plugin = BTreeIndexPlugin;
        let details = prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default()).unwrap();

        let modern = plugin
            .load_index(
                test_store.clone(),
                &details,
                BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        assert!(modern.results_are_row_addresses());

        // Deliberately one below the domain threshold itself, not one below
        // `BTREE_INDEX_VERSION`: those diverge the day the format version next
        // moves for an unrelated reason, and it is the threshold that must stay
        // exclusive.
        let legacy = plugin
            .load_index(
                test_store.clone(),
                &details,
                BTREE_ROW_ADDR_DOMAIN_VERSION - 1,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        assert!(!legacy.results_are_row_addresses());
    }

    /// The lookup batch must decode zero-copy through the full envelope even
    /// though the proto header pushes the IPC section to a non-aligned offset.
    #[test]
    fn test_btree_index_state_lookup_is_zero_copy() {
        use lance_core::cache::CacheCodec;
        const ALIGN: usize = 64;

        let ranges: RangeInclusiveMap<u32, (String, u32)> =
            [(0..=99, ("part_0_page_file.lance".to_string(), 0))]
                .into_iter()
                .collect();
        let state = BTreeIndexState::new(
            Arc::new(BTreeLookup::try_new(sample_lookup_batch()).unwrap()),
            8192,
            Some(Arc::new(ranges)),
            true,
        );

        let codec = CacheCodec::from_impl::<BTreeIndexState>();
        let any: Arc<dyn std::any::Any + Send + Sync> = Arc::new(state);
        let mut buf = Vec::new();
        codec.serialize(&any, &mut buf).unwrap();

        let mut v = vec![0u8; buf.len() + ALIGN];
        let pad = (ALIGN - (v.as_ptr() as usize % ALIGN)) % ALIGN;
        v[pad..pad + buf.len()].copy_from_slice(&buf);
        let data = bytes::Bytes::from(v).slice(pad..pad + buf.len());

        let restored = codec.deserialize(&data).hit().unwrap();
        let restored = restored.downcast::<BTreeIndexState>().unwrap();

        let base = data.as_ptr() as usize;
        let end = base + data.len();
        for col in restored.page_lookup.batch.columns() {
            for buffer in col.to_data().buffers() {
                let ptr = buffer.as_ptr() as usize;
                assert!(
                    ptr >= base && ptr < end,
                    "lookup batch buffer was realigned out of the input — misaligned IPC section",
                );
            }
        }
    }

    #[test]
    fn test_btree_index_state_rejects_truncated_header() {
        // A header length prefix that overruns the buffer must error rather
        // than panic or silently misread it.
        let mut buf = Vec::new();
        buf.extend_from_slice(&100u32.to_le_bytes()); // claims a 100-byte header
        buf.extend_from_slice(&[0u8; 4]); // but only 4 bytes follow
        assert!(deserialize_state(buf).is_err());
    }

    #[tokio::test]
    async fn test_btree_index_state_reconstruct_applies_frag_reuse_index() {
        use crate::frag_reuse::{FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle};
        use std::collections::HashMap;
        use uuid::Uuid;

        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // value == _rowid for all rows in [0, 1000).
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(1000), BatchCount::from(1));
        train_btree_index(stream, test_store.as_ref(), 1000, None, None)
            .await
            .unwrap();

        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let state = BTreeIndexState::new(
            index.page_lookup.clone(),
            index.batch_size,
            index.ranges_to_files.clone(),
            index.results_are_row_addresses,
        );

        // Remap row 0 -> row 5000 (outside the original [0, 1000) range so no collision).
        // Querying for value == 0 should now return row 5000, confirming reconstruct threaded
        // the FragReuseIndex through to the rebuilt BTreeIndex.
        let frag_reuse_index: Arc<dyn crate::scalar::RowIdRemapper> =
            Arc::new(FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
                Uuid::new_v4(),
                vec![HashMap::from([(0u64, Some(5000u64))])],
                FragReuseIndexDetails { versions: vec![] },
            ))));
        let reconstructed = state
            .reconstruct(
                test_store.clone(),
                &LanceCache::no_cache(),
                Some(frag_reuse_index),
            )
            .unwrap();

        let result = reconstructed
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(0))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let row_ids: Vec<u64> = match &result {
            SearchResult::Exact(set) => set
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect(),
            other => panic!("expected Exact, got {other:?}"),
        };
        assert_eq!(
            row_ids,
            vec![5000],
            "frag_reuse_index remap was not applied"
        );
    }

    /// A deferred compaction leaves B-tree pages as they were and remaps them
    /// through the fragment reuse index at query time. A page with carried
    /// columns after `values` and `ids` must answer like a scan of the
    /// compacted table.
    #[tokio::test]
    async fn test_btree_search_remaps_page_with_carried_columns() {
        const FRAGMENTS: u32 = 4;
        const ROWS_PER_FRAGMENT: u32 = 10;
        const PAGE_SIZE: u64 = 10;
        const COMPACTED_FRAGMENT: u32 = 10;
        let row_addr =
            |fragment: u32, offset: u32| u64::from(RowAddress::new_from_parts(fragment, offset));
        // Value `v` sits at offset `v / 4` of fragment `v % 4`, so every page
        // holds rows of all four fragments.
        let location = |value: u32| (value % FRAGMENTS, value / FRAGMENTS);
        let num_rows = FRAGMENTS * ROWS_PER_FRAGMENT;

        // Fragments 0 and 1, each with one deleted row, compact into one new
        // fragment in read order. Fragments 2 and 3 are not compacted.
        let deleted = [(0, 3), (1, 5)];
        let compacted: Vec<(u32, u32)> = (0..2)
            .flat_map(|fragment| (0..ROWS_PER_FRAGMENT).map(move |offset| (fragment, offset)))
            .filter(|row| !deleted.contains(row))
            .collect();
        // The row address a scan of the compacted table reads for each value.
        let scanned_addr = |value: u32| {
            let (fragment, offset) = location(value);
            if fragment >= 2 {
                return Some(row_addr(fragment, offset));
            }
            compacted
                .iter()
                .position(|&row| row == (fragment, offset))
                .map(|rank| row_addr(COMPACTED_FRAGMENT, rank as u32))
        };

        let mut changed_row_addrs = Vec::new();
        RoaringTreemap::from_iter(
            compacted
                .iter()
                .map(|&(fragment, offset)| row_addr(fragment, offset)),
        )
        .serialize_into(&mut changed_row_addrs)
        .unwrap();
        let digest = |id: u32, physical_rows: usize, num_deleted_rows: usize| FragDigest {
            id: id.into(),
            physical_rows,
            num_deleted_rows,
        };
        let frag_reuse_index = CompactFragReuseIndex::try_new(
            Uuid::new_v4(),
            FragReuseIndexDetails {
                versions: vec![FragReuseVersion {
                    dataset_version: 2,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs,
                        old_frags: vec![
                            digest(0, ROWS_PER_FRAGMENT as usize, 1),
                            digest(1, ROWS_PER_FRAGMENT as usize, 1),
                        ],
                        new_frags: vec![digest(COMPACTED_FRAGMENT, compacted.len(), 0)],
                    }],
                }],
            },
        )
        .unwrap();

        let train_dir = TempObjDir::default();
        let train_store = LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            train_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col(
                "_rowaddr",
                array::cycle::<UInt64Type>(
                    (0..num_rows)
                        .map(|value| {
                            let (fragment, offset) = location(value);
                            row_addr(fragment, offset)
                        })
                        .collect(),
                ),
            )
            .into_df_stream(RowCount::from(num_rows as u64), BatchCount::from(1));
        train_btree_index(stream, &train_store, PAGE_SIZE, None, None)
            .await
            .unwrap();

        // Rewrite the page file with a nullable Int64 and a Utf8 column after
        // `values` and `ids`, keeping the lookup file as trained.
        let page_dir = TempObjDir::default();
        let page_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            page_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        train_store
            .copy_index_file(BTREE_LOOKUP_NAME, page_store.as_ref())
            .await
            .unwrap();
        let pages = train_store.open_index_file(BTREE_PAGES_NAME).await.unwrap();
        let page = pages.read_range(0..pages.num_rows(), None).await.unwrap();
        let keys = page["values"].as_primitive::<Int32Type>();
        let carried_int: Int64Array = keys
            .iter()
            .map(|key| key.filter(|key| key % 3 != 0).map(i64::from))
            .collect();
        let carried_str: StringArray = keys
            .iter()
            .map(|key| key.filter(|key| key % 5 != 0).map(|key| format!("s{key}")))
            .collect();
        let mut fields: Vec<Field> = page
            .schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        fields.push(Field::new("x", DataType::Int64, true));
        fields.push(Field::new("s", DataType::Utf8, true));
        let mut columns = page.columns().to_vec();
        columns.push(Arc::new(carried_int));
        columns.push(Arc::new(carried_str));
        let carried_page = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let mut writer = page_store
            .new_index_file(BTREE_PAGES_NAME, carried_page.schema())
            .await
            .unwrap();
        writer.write_record_batch(carried_page).await.unwrap();
        writer
            .finish_with_metadata(pages.schema().metadata.clone())
            .await
            .unwrap();

        let frag_reuse_index: Arc<dyn RowIdRemapper> =
            Arc::new(CompactFragReuseIndexHandle(Arc::new(frag_reuse_index)));
        let index = BTreeIndex::load(
            page_store,
            Some(frag_reuse_index),
            &LanceCache::no_cache(),
            true,
        )
        .await
        .unwrap();

        // Values 5 to 29 span three pages, both deleted rows, and all four fragments.
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(5))),
            Bound::Excluded(ScalarValue::Int32(Some(30))),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        let mut row_addrs: Vec<u64> = match &result {
            SearchResult::Exact(rows) => rows
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect(),
            other => panic!("expected an exact result, got {other:?}"),
        };
        row_addrs.sort_unstable();
        let mut expected: Vec<u64> = (5..30).filter_map(scanned_addr).collect();
        expected.sort_unstable();
        assert_eq!(row_addrs, expected);
    }

    #[tokio::test]
    async fn test_btree_index_state_range_partitioned_plugin_cache_roundtrip() {
        // Build a range-partitioned BTree (two range partitions merged into one index) and
        // round-trip it through the plugin's cache hooks. This exercises the
        // `ranges_to_files = Some` path end-to-end through serialize/deserialize/reconstruct.
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let half = DEFAULT_BTREE_BATCH_SIZE;
        let total = (2 * half) as i32;

        // Partition 0: values/rowids [0, half).
        let part0 = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(half), BatchCount::from(1));
        train_btree_index(part0, store.as_ref(), half, None, Some(0u32))
            .await
            .unwrap();

        // Partition 1: values/rowids [half, 2*half).
        let values: Vec<i32> = (half as i32..total).collect();
        let row_ids: Vec<u64> = (half..total as u64).collect();
        let part1 = gen_batch()
            .col("value", array::cycle::<Int32Type>(values))
            .col("_rowaddr", array::cycle::<UInt64Type>(row_ids))
            .into_df_stream(RowCount::from(half), BatchCount::from(1));
        train_btree_index(part1, store.as_ref(), half, None, Some(1u32))
            .await
            .unwrap();

        super::merge_metadata_files(
            store.as_ref(),
            &[
                part_page_data_file_path(0 << 32),
                part_page_data_file_path(1 << 32),
            ],
            &[
                part_lookup_file_path(0 << 32),
                part_lookup_file_path(1 << 32),
            ],
            Some(1usize),
            noop_progress(),
        )
        .await
        .unwrap();

        let index = BTreeIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(
            index.ranges_to_files.is_some(),
            "test setup should produce a range-partitioned index",
        );

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let plugin = BTreeIndexPlugin;
        plugin
            .put_in_cache(store.clone(), &cache, index.clone())
            .await
            .unwrap();
        let from_cache = plugin
            .get_from_cache(store.clone(), None, &cache)
            .await
            .unwrap()
            .expect("index should be served from the cache");

        // Search a value from each range partition and confirm both paths agree.
        for value in [0i32, total - 1] {
            let query = SargableQuery::Equals(ScalarValue::Int32(Some(value)));
            let expected = index.search(&query, &NoOpMetricsCollector).await.unwrap();
            let actual = from_cache
                .search(&query, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(expected, actual, "value {value}");
        }
    }

    /// Train a two-partition (legacy range-partitioned) btree with `page_size` rows
    /// per page. Partition 0 holds 2.5 pages and partition 1 holds 1.5 pages so
    /// both partition files end in a short page, exercising the per-file page
    /// boundaries of `LazyRangedIndexReader`.
    async fn build_two_partition_btree(store: &LanceIndexStore, page_size: u64) {
        let part0_rows = page_size * 5 / 2;
        let part1_rows = page_size * 3 / 2;
        for (part_id, start, rows) in [(0u32, 0u64, part0_rows), (1u32, part0_rows, part1_rows)] {
            let data = gen_batch()
                .col("value", array::step_custom::<Int32Type>(start as i32, 1))
                .col("_rowaddr", array::step_custom::<UInt64Type>(start, 1))
                .into_df_stream(RowCount::from(rows / 2), BatchCount::from(2));
            let data = Box::pin(RecordBatchStreamAdapter::new(data.schema(), data));
            train_btree_index(data, store, page_size, None, Some(part_id))
                .await
                .unwrap();
        }
        super::merge_metadata_files(
            store,
            &[
                part_page_data_file_path(0),
                part_page_data_file_path(1 << 32),
            ],
            &[part_lookup_file_path(0), part_lookup_file_path(1 << 32)],
            Some(1),
            noop_progress(),
        )
        .await
        .unwrap();
    }

    /// Train a plain (single page file) btree with `num_pages` pages of
    /// `page_size` rows; the last page is short by half.
    async fn build_plain_btree(store: &LanceIndexStore, page_size: u64, num_pages: u64) {
        let rows = page_size * num_pages - page_size / 2;
        let data = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(rows), BatchCount::from(1));
        let data = Box::pin(RecordBatchStreamAdapter::new(data.schema(), data));
        train_btree_index(data, store, page_size, None, None)
            .await
            .unwrap();
    }

    /// Every page from the sequential page stream must be the exact batch the
    /// per-page `read_record_batch` path returns, so page numbering is unchanged.
    async fn assert_page_stream_matches_pages(
        reader: Arc<dyn crate::scalar::IndexReader>,
        page_size: u64,
        expected_pages: u32,
    ) {
        let num_pages = reader.num_batches(page_size).await;
        assert_eq!(num_pages, expected_pages);
        let streamed: Vec<(u32, RecordBatch)> =
            BTreeIndex::page_stream(reader.clone(), page_size, 3)
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
        assert_eq!(streamed.len() as u32, num_pages);
        for (page_idx, (streamed_idx, streamed_page)) in streamed.iter().enumerate() {
            assert_eq!(*streamed_idx, page_idx as u32);
            let expected = reader
                .read_record_batch(page_idx as u64, page_size)
                .await
                .unwrap();
            assert_eq!(
                streamed_page, &expected,
                "page {} from the stream differs from read_record_batch",
                page_idx
            );
        }
    }

    #[tokio::test]
    async fn test_page_stream_matches_read_record_batch() {
        let page_size = 64u64;

        // Plain index: 8 pages, last one short.
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        build_plain_btree(&store, page_size, 8).await;
        let reader = store.open_index_file(BTREE_PAGES_NAME).await.unwrap();
        assert_page_stream_matches_pages(reader, page_size, 8).await;

        // Range-partitioned index over two page files: 3 + 2 global pages, with
        // the short pages in the middle (page 2) and at the end (page 4).
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        build_two_partition_btree(&store, page_size).await;
        let index = BTreeIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let ranges_to_files = index.ranges_to_files.clone();
        assert!(ranges_to_files.is_some());
        let reader = super::LazyIndexReader::new(store.clone(), ranges_to_files)
            .get()
            .await
            .unwrap();
        assert_page_stream_matches_pages(reader.clone(), page_size, 5).await;
        let projected = reader
            .read_record_batches_projected(&[4, 0, 2, 4, 3], page_size, Some(&[BTREE_IDS_COLUMN]))
            .await
            .unwrap();
        let expected = [224..256, 0..64, 128..160, 224..256, 160..224];
        assert_eq!(projected.len(), expected.len());
        for (batch, rows) in projected.iter().zip(expected) {
            assert_eq!(batch.num_columns(), 1);
            let ids = batch[BTREE_IDS_COLUMN].as_primitive::<UInt64Type>();
            assert!(ids.values().iter().copied().eq(rows));
        }
        assert_eq!(
            reader
                .read_record_batch(2, page_size)
                .await
                .unwrap()
                .num_rows() as u64,
            page_size / 2
        );
        assert_eq!(
            reader
                .read_record_batch(4, page_size)
                .await
                .unwrap()
                .num_rows() as u64,
            page_size / 2
        );

        // The whole-index passes built on the stream still see every page.
        let frags = index.calculate_included_frags().await.unwrap();
        assert_eq!(frags.len(), 1);
        let sequential: Vec<_> = index
            .data_stream(None)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let paged: Vec<_> = index
            .data_stream(Some(Arc::new(tokio::sync::Semaphore::new(1))))
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(paged, sequential);
        let rows: usize = paged.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows as u64, page_size * 4);
    }

    /// Whole-index passes (prewarm, calculate_included_frags, data_stream) must
    /// read the page file sequentially: a handful of object store requests
    /// regardless of the page count, instead of at least one request per page.
    #[tokio::test]
    async fn test_whole_index_reads_are_sequential() {
        let page_size = 64u64;
        let num_pages = 50u64;
        let object_store = Arc::new(ObjectStore::local());
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        build_plain_btree(&store, page_size, num_pages).await;

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = BTreeIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        // Baseline: the per-page path costs at least one request per page.
        let reader = store.open_index_file(BTREE_PAGES_NAME).await.unwrap();
        object_store.io_stats_incremental();
        for page_idx in 0..num_pages {
            reader.read_record_batch(page_idx, page_size).await.unwrap();
        }
        let per_page_iops = object_store.io_stats_incremental().read_iops;
        assert!(
            per_page_iops >= num_pages,
            "expected >= {} requests for per-page reads, got {}",
            num_pages,
            per_page_iops
        );

        let budget = num_pages / 4;

        object_store.io_stats_incremental();
        index.prewarm().await.unwrap();
        let prewarm_iops = object_store.io_stats_incremental().read_iops;
        assert!(
            prewarm_iops < budget,
            "prewarm issued {} requests for {} pages (per-page path: {})",
            prewarm_iops,
            num_pages,
            per_page_iops
        );
        // Every page landed in the cache under its page number.
        for page_idx in 0..num_pages as u32 {
            let key = BTreePageKey {
                page_number: page_idx,
            };
            assert!(
                cache.get_with_key::<BTreePageKey>(&key).await.is_some(),
                "page {} was not prewarmed",
                page_idx
            );
        }

        object_store.io_stats_incremental();
        let frags = index.calculate_included_frags().await.unwrap();
        assert_eq!(frags.len(), 1);
        let frags_iops = object_store.io_stats_incremental().read_iops;
        assert!(
            frags_iops < budget,
            "calculate_included_frags issued {} requests for {} pages",
            frags_iops,
            num_pages
        );

        object_store.io_stats_incremental();
        let batches: Vec<RecordBatch> = index
            .data_stream(None)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let data_stream_iops = object_store.io_stats_incremental().read_iops;
        assert_eq!(batches.len() as u64, num_pages);
        assert!(
            data_stream_iops < budget,
            "data_stream issued {} requests for {} pages",
            data_stream_iops,
            num_pages
        );
    }

    /// Records the budget of every `with_io_buffer_size` call made against the store it
    /// wraps, so a test can assert what `merge_segments` asked each source for.
    #[derive(Debug)]
    struct RescopeRecorder {
        inner: Arc<dyn IndexStore>,
        seen: Arc<std::sync::Mutex<Vec<u64>>>,
    }

    impl RescopeRecorder {
        fn wrap(inner: Arc<dyn IndexStore>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                seen: Default::default(),
            })
        }

        /// A derived store that keeps recording into the same log.
        fn relay(&self, inner: Arc<dyn IndexStore>) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner,
                seen: self.seen.clone(),
            })
        }

        /// The budgets this store was rescoped to, in call order.
        fn seen(&self) -> Vec<u64> {
            self.seen.lock().unwrap().clone()
        }
    }

    impl DeepSizeOf for RescopeRecorder {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for RescopeRecorder {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }
        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            self.relay(self.inner.clone())
        }
        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            self.relay(self.inner.with_io_priority(io_priority))
        }
        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            self.seen.lock().unwrap().push(bytes);
            self.relay(self.inner.with_io_buffer_size(bytes))
        }
        async fn open_index_file(
            &self,
            name: &str,
        ) -> lance_core::Result<Arc<dyn crate::scalar::IndexReader>> {
            self.inner.open_index_file(name).await
        }

        // A merge only reads its sources; reaching anything below means the path under test
        // changed and the assertions no longer describe it.
        async fn new_index_file(
            &self,
            _: &str,
            _: Arc<arrow_schema::Schema>,
        ) -> lance_core::Result<Box<dyn crate::scalar::IndexWriter>> {
            unimplemented!("merge source is read-only")
        }
        async fn copy_index_file(
            &self,
            _: &str,
            _: &dyn IndexStore,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            unimplemented!("merge source is read-only")
        }
        async fn copy_index_file_to(
            &self,
            _: &str,
            _: &str,
            _: &dyn IndexStore,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            unimplemented!("merge source is read-only")
        }
        async fn rename_index_file(
            &self,
            _: &str,
            _: &str,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            unimplemented!("merge source is read-only")
        }
        async fn delete_index_file(&self, _: &str) -> lance_core::Result<()> {
            unimplemented!("merge source is read-only")
        }
        async fn list_files_with_sizes(&self) -> lance_core::Result<Vec<crate::scalar::IndexFile>> {
            unimplemented!("merge source is read-only")
        }
    }

    fn local_store(dir: &TempObjDir) -> Arc<LanceIndexStore> {
        Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            dir.as_ref().clone(),
            Arc::new(LanceCache::no_cache()),
        ))
    }

    /// `rows` sorted `(value, _rowaddr)` pairs from `start`, so segments built from different
    /// starts are disjoint.
    fn sorted_values(start: i32, rows: i32) -> SendableRecordBatchStream {
        let values: Vec<i32> = (start..start + rows).collect();
        let row_ids: Vec<u64> = values.iter().map(|v| *v as u64).collect();
        let batch = record_batch!(("value", Int32, values), ("_rowaddr", UInt64, row_ids)).unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(futures::future::ok(batch)),
        ))
    }

    #[tokio::test]
    async fn test_merge_segments_rescopes_each_source_it_reads() {
        let dirs: Vec<TempObjDir> = (0..4).map(|_| TempObjDir::default()).collect();
        let mut segments = Vec::new();
        let mut recorders = Vec::new();
        for (i, dir) in dirs[..3].iter().enumerate() {
            let backing = local_store(dir);
            train_btree_index(
                sorted_values(i as i32 * 1000, 500),
                &*backing,
                64,
                None,
                None,
            )
            .await
            .unwrap();
            let recorder = RescopeRecorder::wrap(backing);
            segments.push(
                BTreeIndex::load(recorder.clone(), None, &LanceCache::no_cache(), true)
                    .await
                    .unwrap(),
            );
            recorders.push(recorder);
        }

        // The middle filter keeps nothing, so the merge skips it and divides two ways.
        let filters = [
            None,
            Some(OldIndexDataFilter::RowIds(RowAddrTreeMap::new())),
            None,
        ];
        BTreeIndex::merge_segments(
            &segments,
            sorted_values(5000, 100),
            &*local_store(&dirs[3]),
            &filters,
        )
        .await
        .unwrap();

        let share = super::merge_io_buffer_size(
            lance_io::scheduler::SchedulerConfig::default_io_buffer_bytes(),
            2,
        );
        assert_eq!(
            [
                recorders[0].seen(),
                recorders[1].seen(),
                recorders[2].seen()
            ],
            [vec![share], vec![], vec![share]],
            "each source the merge reads is rescoped once to its share of one scan's \
             budget, and the source it skips is never rescoped"
        );
    }

    #[test]
    fn test_merge_io_buffer_size_divides_one_scans_budget() {
        use super::{MERGE_MIN_BYTES_PER_SOURCE as FLOOR, merge_io_buffer_size};

        let one_scan = 8 * FLOOR;
        assert_eq!(merge_io_buffer_size(one_scan, 1), one_scan);
        assert_eq!(merge_io_buffer_size(one_scan, 0), one_scan);
        for sources in [2, 4, 8] {
            assert_eq!(merge_io_buffer_size(one_scan, sources) * sources, one_scan);
        }
        assert_eq!(merge_io_buffer_size(one_scan, 9), FLOOR);
        assert_eq!(merge_io_buffer_size(one_scan, 1024), FLOOR);
        assert_eq!(merge_io_buffer_size(0, 0), FLOOR);
    }

    #[tokio::test]
    async fn test_btree_index_state_reconstruct_reuses_cached_lookup() {
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(1000), BatchCount::from(5));
        train_btree_index(stream, test_store.as_ref(), 1000, None, None)
            .await
            .unwrap();
        let index = BTreeIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let plugin = BTreeIndexPlugin;
        plugin
            .put_in_cache(test_store.clone(), &cache, index.clone())
            .await
            .unwrap();
        let from_cache = plugin
            .get_from_cache(test_store.clone(), None, &cache)
            .await
            .unwrap()
            .expect("index should be served from the cache");
        let from_cache = from_cache.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(Arc::ptr_eq(&from_cache.page_lookup, &index.page_lookup));
        assert!(Arc::ptr_eq(&from_cache.result_cache, &index.result_cache));
        assert!(Arc::ptr_eq(&from_cache.page_keys, &index.page_keys));
        assert_eq!(from_cache.data_type, arrow_schema::DataType::Int32);
    }

    #[test]
    fn test_btree_index_state_roundtrip_all_null_page() {
        // Page 0 is entirely null, page 1 is partially null.
        let batch = record_batch!(
            ("min", Int32, [None, Some(10), Some(20)]),
            ("max", Int32, [None, Some(19), Some(29)]),
            ("null_count", UInt32, [5, 2, 0]),
            ("page_idx", UInt32, [0, 1, 2])
        )
        .unwrap();
        let state = BTreeIndexState::new(
            Arc::new(BTreeLookup::try_new(batch).unwrap()),
            DEFAULT_BTREE_BATCH_SIZE,
            None,
            true,
        );
        assert_eq!(state.page_lookup.all_null_pages, vec![0]);
        assert_eq!(state.page_lookup.null_pages, vec![1]);
        assert_state_roundtrips(&state);
    }

    #[derive(Debug)]
    struct BindingCountingStore {
        inner: Arc<dyn IndexStore>,
        binding_id: Option<u64>,
        pins_local_files: bool,
        page_file_opens: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl BindingCountingStore {
        fn new(
            inner: Arc<dyn IndexStore>,
            binding_id: Option<u64>,
            pins_local_files: bool,
            page_file_opens: Arc<std::sync::atomic::AtomicUsize>,
        ) -> Arc<Self> {
            Arc::new(Self {
                inner,
                binding_id,
                pins_local_files,
                page_file_opens,
            })
        }
    }

    impl DeepSizeOf for BindingCountingStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for BindingCountingStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
            let Some(binding_id) = self.binding_id else {
                return false;
            };
            other
                .as_any()
                .downcast_ref::<Self>()
                .is_some_and(|other| other.binding_id == Some(binding_id))
        }

        fn readers_may_pin_local_files(&self) -> bool {
            self.pins_local_files
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                binding_id: self.binding_id,
                pins_local_files: self.pins_local_files,
                page_file_opens: self.page_file_opens.clone(),
            })
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<arrow_schema::Schema>,
        ) -> lance_core::Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(
            &self,
            name: &str,
        ) -> lance_core::Result<Arc<dyn crate::scalar::IndexReader>> {
            if name == BTREE_PAGES_NAME {
                self.page_file_opens.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> lance_core::Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> lance_core::Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> lance_core::Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[tokio::test]
    async fn test_btree_index_state_reuses_remote_page_reader_across_opens() {
        let object_store = Arc::new(ObjectStore::memory());
        let index_dir = Path::from("btree_remote_reader_reuse");
        let base_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            object_store.clone(),
            index_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = gen_batch()
            .col("value", array::step::<UInt64Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(5));
        train_btree_index(stream, base_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        let binding_a_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let binding_b_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let store_a1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(1), false, binding_a_opens.clone());
        let store_a2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(1), false, binding_a_opens.clone());
        let store_b1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(2), false, binding_b_opens.clone());
        let store_b2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(2), false, binding_b_opens.clone());

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);

        let open = |store: Arc<dyn IndexStore>| {
            let cache = cache.clone();
            async move {
                let load_store = store.clone();
                let load_cache = cache.clone();
                BTreeIndexPlugin
                    .get_or_insert_in_cache(
                        store,
                        None,
                        &cache,
                        Box::pin(async move {
                            Ok(BTreeIndex::load(load_store, None, &load_cache, true).await?
                                as Arc<dyn ScalarIndex>)
                        }),
                    )
                    .await
                    .unwrap()
            }
        };

        // First open caches BTreeIndexState and opens page_data.lance on first page miss.
        let opened_a1 = open(store_a1).await;
        let btree_a1 = opened_a1.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(btree_a1.regular_u64_pages.is_some());
        let res1 = opened_a1
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(10))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res1.row_addrs().len(), Some(1));
        assert_eq!(binding_a_opens.load(Ordering::SeqCst), 1);

        // Warm open with the same storage binding reuses page_keys, regular_u64_pages,
        // and the opened remote page reader (searching a different page does not reopen).
        let opened_a2 = open(store_a2).await;
        let btree_a2 = opened_a2.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(Arc::ptr_eq(&btree_a1.page_keys, &btree_a2.page_keys));
        assert!(btree_a2.regular_u64_pages.is_some());
        let reader_a1 = btree_a1.page_reader().get().await.unwrap();
        let reader_a2 = btree_a2.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader_a1, &reader_a2));

        let res2 = opened_a2
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(250))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res2.row_addrs().len(), Some(1));
        assert_eq!(
            binding_a_opens.load(Ordering::SeqCst),
            1,
            "warm open with same storage binding must reuse page_data.lance reader"
        );

        // Storage binding / credential rotation replaces the cached reader rather than
        // reading through the old store.
        let opened_b1 = open(store_b1).await;
        let btree_b1 = opened_b1.as_any().downcast_ref::<BTreeIndex>().unwrap();
        assert!(Arc::ptr_eq(&btree_a1.page_keys, &btree_b1.page_keys));
        let res3 = opened_b1
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(350))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res3.row_addrs().len(), Some(1));
        assert_eq!(binding_a_opens.load(Ordering::SeqCst), 1);
        assert_eq!(
            binding_b_opens.load(Ordering::SeqCst),
            1,
            "rotated storage binding must open page_data.lance through the new store"
        );
        let reader_b1 = btree_b1.page_reader().get().await.unwrap();
        assert!(!Arc::ptr_eq(&reader_a1, &reader_b1));

        // Subsequent warm opens on the rotated binding reuse the new reader.
        let opened_b2 = open(store_b2).await;
        let btree_b2 = opened_b2.as_any().downcast_ref::<BTreeIndex>().unwrap();
        let reader_b2 = btree_b2.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader_b1, &reader_b2));
        let res4 = opened_b2
            .search(
                &SargableQuery::Equals(ScalarValue::UInt64(Some(450))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(res4.row_addrs().len(), Some(1));
        assert_eq!(binding_b_opens.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_btree_index_state_does_not_cache_local_or_unbound_page_readers() {
        let object_store = Arc::new(ObjectStore::memory());
        let base_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            object_store,
            Path::from("btree_local_and_unbound_readers"),
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = gen_batch()
            .col("value", array::step::<Int32Type>())
            .col("_rowaddr", array::step::<UInt64Type>())
            .into_df_stream(RowCount::from(100), BatchCount::from(2));
        train_btree_index(stream, base_store.as_ref(), 100, None, None)
            .await
            .unwrap();

        // Local stores (readers_may_pin_local_files == true) must not pin a reader in state.
        let local_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_store: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(1), true, local_opens.clone());
        let local_index =
            BTreeIndex::load(local_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();
        let local_state = BTreeIndexState::from_index(local_index.as_ref()).unwrap();
        assert!(local_state.cached_page_reader.load().is_none());
        let local_reconstructed = local_state
            .reconstruct(local_store.clone(), &LanceCache::no_cache(), None)
            .unwrap();
        assert!(local_state.cached_page_reader.load().is_none());
        let local_btree = local_reconstructed
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .unwrap();
        let r1 = local_btree.page_reader().get().await.unwrap();
        let r2 = local_btree.page_reader().get().await.unwrap();
        assert!(!Arc::ptr_eq(&r1, &r2));
        assert_eq!(local_opens.load(Ordering::SeqCst), 2);

        // Stores that do not opt into is_same_storage_binding must not cache a reader.
        let unbound_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let unbound_store: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), None, false, unbound_opens.clone());
        let unbound_index =
            BTreeIndex::load(unbound_store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();
        let unbound_state = BTreeIndexState::from_index(unbound_index.as_ref()).unwrap();
        assert!(unbound_state.cached_page_reader.load().is_none());
        let _ = unbound_state
            .reconstruct(unbound_store, &LanceCache::no_cache(), None)
            .unwrap();
        assert!(unbound_state.cached_page_reader.load().is_none());

        // A deserialized state starts without a cached reader, then populates and shares
        // one on remote reconstruct calls.
        let remote_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let remote_1: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store.clone(), Some(7), false, remote_opens.clone());
        let remote_2: Arc<dyn IndexStore> =
            BindingCountingStore::new(base_store, Some(7), false, remote_opens.clone());
        let restored = deserialize_state(serialize_state(&local_state)).unwrap();
        assert!(restored.cached_page_reader.load().is_none());
        let idx1 = restored
            .reconstruct(remote_1, &LanceCache::no_cache(), None)
            .unwrap();
        let idx2 = restored
            .reconstruct(remote_2, &LanceCache::no_cache(), None)
            .unwrap();
        let b1 = idx1.as_any().downcast_ref::<BTreeIndex>().unwrap();
        let b2 = idx2.as_any().downcast_ref::<BTreeIndex>().unwrap();
        let reader1 = b1.page_reader().get().await.unwrap();
        let reader2 = b2.page_reader().get().await.unwrap();
        assert!(Arc::ptr_eq(&reader1, &reader2));
        assert_eq!(remote_opens.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_page_key_slots_lazy_chunks_sparse_and_cap() {
        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let weak_cache = lance_core::cache::WeakLanceCache::from(&cache);
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::memory()),
            Path::from("btree_page_key_slots"),
            Arc::new(LanceCache::no_cache()),
        ));

        // Consecutive page numbers: only touched chunks are allocated.
        let total_pages = (super::MAX_PAGE_KEY_CHUNKS + 2) * super::PAGE_KEY_CHUNK_SIZE;
        let mins = Int32Array::from_iter_values(0..total_pages as i32);
        let maxs = Int32Array::from_iter_values(0..total_pages as i32);
        let nulls = arrow_array::UInt32Array::from(vec![0u32; total_pages]);
        let page_ids = arrow_array::UInt32Array::from_iter_values(0..total_pages as u32);
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("min", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("max", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("null_count", arrow_schema::DataType::UInt32, false),
                arrow_schema::Field::new("page_idx", arrow_schema::DataType::UInt32, false),
            ])),
            vec![
                Arc::new(mins),
                Arc::new(maxs),
                Arc::new(nulls),
                Arc::new(page_ids),
            ],
        )
        .unwrap();
        let lookup = Arc::new(BTreeLookup::try_new(batch).unwrap());
        assert!(lookup.has_consecutive_page_numbers);

        let state = BTreeIndexState::new(lookup, DEFAULT_BTREE_BATCH_SIZE, None, true);
        let charged_before = state.deep_size_of();
        let reconstructed = state.reconstruct(store, &cache, None).unwrap();
        let btree = reconstructed.as_any().downcast_ref::<BTreeIndex>().unwrap();

        // Single probe allocates only chunk 0, not the rest of the directory.
        assert!(btree.page_cache_key(5).unwrap().is_some());
        let slots = btree.page_keys.get().unwrap();
        assert_eq!(slots.allocated_chunks.load(Ordering::Relaxed), 1);
        assert!(slots.chunks[0].get().is_some());
        assert!(slots.chunks[1].get().is_none());
        assert_eq!(
            state.deep_size_of(),
            charged_before,
            "deep_size_of must stay stable as lazy page-key chunks initialize"
        );

        // Out-of-range page still errors.
        let err = btree.page_cache_key(total_pages as u32).unwrap_err();
        assert!(
            matches!(err, lance_core::Error::Internal { .. }),
            "expected Internal error, got {err:?}"
        );
        assert!(err.to_string().contains("BTree directory has no page"));

        // Touching one page per chunk caps allocated chunks at MAX_PAGE_KEY_CHUNKS,
        // and pages beyond the cap fall back cleanly to BTreePageKey.
        for chunk_idx in 0..(super::MAX_PAGE_KEY_CHUNKS + 2) {
            let page_id = (chunk_idx * super::PAGE_KEY_CHUNK_SIZE) as u32;
            let key = btree.page_cache_key(page_id).unwrap();
            assert_eq!(key.is_some(), chunk_idx < super::MAX_PAGE_KEY_CHUNKS);
        }
        assert_eq!(
            slots.allocated_chunks.load(Ordering::Relaxed),
            super::MAX_PAGE_KEY_CHUNKS
        );

        let overflow_page = ((super::MAX_PAGE_KEY_CHUNKS + 1) * super::PAGE_KEY_CHUNK_SIZE) as u32;
        let flat = FlatIndex::try_new(
            record_batch!(("values", Int32, [42]), ("ids", UInt64, [7u64])).unwrap(),
        )
        .unwrap();
        cache
            .insert_with_key(
                &BTreePageKey {
                    page_number: overflow_page,
                },
                Arc::new(flat),
            )
            .await;
        assert!(
            btree
                .get_cached_page(overflow_page)
                .await
                .unwrap()
                .is_some(),
            "pages beyond the prepared-key chunk cap must still hit the page cache"
        );

        // Non-consecutive / unsorted / duplicate page numbers use the Sparse layout.
        let sparse_batch = record_batch!(
            ("min", Int32, [10, 20, 30, 40]),
            ("max", Int32, [19, 29, 39, 49]),
            ("null_count", UInt32, [0, 0, 0, 0]),
            ("page_idx", UInt32, [20, 5, 20, 100])
        )
        .unwrap();
        let sparse_lookup = Arc::new(BTreeLookup::try_new(sparse_batch).unwrap());
        assert!(!sparse_lookup.has_consecutive_page_numbers);
        let sparse_slots = super::PageKeySlots::from_lookup(&sparse_lookup).unwrap();
        assert!(
            sparse_slots
                .get_or_prepare(5, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(
            sparse_slots
                .get_or_prepare(20, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(
            sparse_slots
                .get_or_prepare(100, &weak_cache)
                .unwrap()
                .is_some()
        );
        assert!(sparse_slots.get_or_prepare(10, &weak_cache).is_err());
    }
}
