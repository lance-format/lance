// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector Storage, holding (quantized) vectors and providing distance calculation.

mod prewarm;

use crate::vector::bq::builder::RabitQuantizer;
use crate::vector::bq::ex_dot::blocked_ex_code_bytes;
use crate::vector::bq::partition_codes::{PartitionCodes, PartitionCodesKey};
use crate::vector::bq::planes::{
    EntryColumns, PlaneBatch, PlaneKey, plane_columns, plane_entry_columns,
};
use crate::vector::bq::resident::{ResidentLoadTrigger, ResidentRows, is_resident};
use crate::vector::bq::row_addresses::{SignTombstonesKey, TranslatedRowAddressesKey};
use crate::vector::bq::scan_stats;
use crate::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RabitQuantizationStorage, RabitQueryEstimator,
};
use crate::vector::bq::transform::ERROR_FACTORS_COLUMN;
use crate::vector::quantizer::QuantizerStorage;
use arrow::compute::concat_batches;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt8Array, UInt64Array,
    cast::AsArray,
    types::{UInt8Type, UInt64Type},
};
use arrow_schema::SchemaRef;
use futures::stream::{self, Stream, StreamExt, TryStreamExt};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::cache::{CacheTier, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::request_planner::RequestPlanner;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, ROW_ADDR, ROW_ID, ROW_ID_FIELD, Result};
use lance_encoding::decoder::{FilterExpression, PageEncoding};
use lance_encoding::format::metadata::{
    CompressiveEncoding, RepDefLayer, compressive_encoding::Compression, page_layout::Layout,
};
use lance_file::reader::{FileReader, ReaderProjection};
use lance_index_core::VECTOR_ROW_ADDR_DOMAIN_VERSION;
use lance_index_core::remapping::{
    BatchRowIdRemapper, remap_row_ids_async, remap_row_ids_preserving_layout_async,
};
use lance_io::ReadBatchParams;
use lance_io::scheduler::IoStats;
use lance_io::spill::SpillStore;
use lance_io::storage::Storage;
use lance_linalg::distance::DistanceType;
use lance_linalg::distance::l2::F32L2Kernel;
use lance_select::RowAddrMask;
use prost::Message;
use std::{
    any::Any,
    borrow::Cow,
    collections::{BinaryHeap, HashMap},
    hash::Hash,
    mem::size_of,
    ops::{Deref, DerefMut, Range},
    sync::{
        Arc, LazyLock, Mutex, OnceLock, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use crossbeam_queue::ArrayQueue;

use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::scalar::RowIdRemapper;
use crate::{
    pb,
    vector::{
        bq::dist_table_quant::{
            DistTableDequant, quantize_dist_table_into, quantize_dist_table_u16_into,
        },
        bq::storage::SEGMENT_NUM_CODES,
        ivf::storage::{IVF_METADATA_KEY, IvfModel},
        quantizer::Quantization,
    },
};

use super::exact_buffers::{exact_batch, exact_partition_batch};
use super::graph::OrderedFloat;
use super::graph::OrderedNode;
use super::pairwise::{
    EncodedPartition, PairwisePartition, PairwiseScorer, PairwiseSpillWriter, list_values,
};
use super::quantizer::{QuantizationType, Quantizer, QuantizerMetadata};
use super::{ApproxMode, DISTANCE_TYPE_KEY, PART_ID_COLUMN};

pub use crate::vector::bq::resident::{
    ResidentColumnStore, ResidentColumns, ResidentColumnsEntry, ResidentColumnsKey,
    ResidentStoreViews, resident_columns_bytes, resident_store_charge, resident_store_count,
    resident_store_is_live, resident_store_views, shares_resident_store,
};
pub use crate::vector::bq::row_addresses::TranslatedRowAddresses;

/// Coalesce source-index reads independently of the scoring vector batch size.
const PAIRWISE_READ_BATCH_SIZE: usize = 8192;
// Bound each scoring/spill batch in code space; very wide vectors still need
// at least one aligned group of 32 rows for packed quantizers.
const PAIRWISE_VECTOR_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Stage consecutive `batch_size` row ranges of `source` concurrently on the
/// CPU pool, yielding them in storage order.
fn stage_pairwise_batches(
    scorer: Arc<PairwiseScorer>,
    source: RecordBatch,
    batch_size: usize,
    remapper: Option<Arc<dyn RowIdRemapper>>,
) -> impl Stream<Item = Result<RecordBatch>> {
    let source = Arc::new(source);
    let num_rows = source.num_rows();
    stream::iter((0..num_rows).step_by(batch_size))
        .map(move |start| {
            let rows = start..start.saturating_add(batch_size).min(num_rows);
            let (source, scorer, remapper) = (source.clone(), scorer.clone(), remapper.clone());
            spawn_cpu(move || scorer.stage(&source, rows, remapper.as_deref()))
        })
        .buffered(get_num_compute_intensive_cpus())
}

async fn spawn_prewarm_materialization<R, F>(materialize: F) -> Result<R>
where
    R: Send + 'static,
    F: FnOnce() -> Result<R> + Send + 'static,
{
    // `spawn_cpu` work is non-cancellable. If the caller-owned cache loader is
    // dropped, this pure CPU tail may finish, but its result is dropped with
    // this future and therefore cannot be inserted into the cache. A later
    // cache lookup remains responsible for retrying the load.
    spawn_cpu(materialize).await
}

/// A prewarm's rows of one partition, slices of a read of several, copied
/// once into buffers of their own, so that the entry keeps neither the
/// whole read nor more than its values (see [`exact_batch`]).
fn compact_prewarm_batches(batches: Vec<RecordBatch>) -> Result<RecordBatch> {
    let schema = batches
        .first()
        .ok_or_else(|| Error::internal("prewarm partition has no storage batches"))?
        .schema();
    if let [batch] = batches.as_slice()
        && batch.num_rows() == 0
    {
        return Ok(batch.clone());
    }
    exact_batch(&schema, &batches, true)
}

/// Score dense windows in place and compact sparse selections into a bounded
/// batch. The callback sees only the selected offsets, in their input order.
pub(super) fn visit_selected_vectors<T: Copy>(
    values: &[T],
    dim: usize,
    base: u32,
    offsets: &[u32],
    mut score: impl FnMut(&[T], &mut [f32]),
    mut visit: impl FnMut(u32, f32),
) {
    const ROWS: usize = 64;
    // Keep sparse copies local even for wide embeddings.
    let batch_len = (64 * 1024 / (dim * size_of::<T>())).clamp(1, ROWS);
    let mut gathered = Vec::new();
    let mut scores = [0.0; ROWS * 2];
    for ids in offsets.chunks(batch_len) {
        let min = *ids.iter().min().unwrap();
        let max = *ids.iter().max().unwrap();
        let span = (max - min) as usize + 1;
        if span <= ids.len() + ids.len() / 4 {
            let start = (min - base) as usize * dim;
            score(&values[start..start + span * dim], &mut scores[..span]);
            for &id in ids {
                visit(id, scores[(id - min) as usize]);
            }
        } else {
            gathered.clear();
            gathered.reserve(ids.len() * dim);
            for &id in ids {
                let start = (id - base) as usize * dim;
                gathered.extend_from_slice(&values[start..start + dim]);
            }
            score(&gathered, &mut scores[..ids.len()]);
            for (&id, &distance) in ids.iter().zip(&scores) {
                visit(id, distance);
            }
        }
    }
}

/// <section class="warning">
///  Internal API
///
///  API stability is not guaranteed
/// </section>
pub trait DistCalculator {
    fn distance(&self, id: u32) -> f32;

    // return the distances of all rows
    // k_hint is a hint that can be used for optimization
    fn distance_all(&self, k_hint: usize) -> Vec<f32>;

    // Write the distances of all rows into caller-owned scratch buffers.
    fn distance_all_with_scratch(
        &self,
        k_hint: usize,
        dists: &mut Vec<f32>,
        _u16_scratch: &mut Vec<u16>,
        _u8_scratch: &mut Vec<u8>,
        _u32_scratch: &mut Vec<u32>,
    ) {
        *dists = self.distance_all(k_hint);
    }

    /// Visit each selected partition offset in input order, using the scoring
    /// semantics of `distance`. Only selected rows can reach the caller's heap.
    /// Return false without visiting any row when the calculator uses the
    /// scalar or a heap-specific filtered path.
    fn try_visit_selected_distances(
        &self,
        _offsets: &[u32],
        _scratch: &mut Vec<f32>,
        _visit: impl FnMut(u32, f32),
    ) -> bool {
        false
    }

    fn prefetch(&self, _id: u32) {}

    /// Whether the final score of `id`, scored `dist` by [`Self::distance`], lies
    /// in `[lower, upper)`; [`VectorStore::rerank`] may replace `dist`.
    fn in_range(&self, _id: u32, dist: f32, lower: f32, upper: f32) -> bool {
        dist >= lower && dist < upper
    }

    /// Whether [`Self::accumulate_topk_with_scratch`] can replace scoring every
    /// row with [`Self::distance_all`] and pushing each score into a top-k heap.
    ///
    /// When this returns true, `accumulate_topk_with_scratch` into an empty heap
    /// must, for any `lower_bound` and `upper_bound`, select the same rows (up
    /// to ties at the k-th distance), with bit-identical distances, as pushing
    /// every `distance_all` score that lies in `[lower_bound, upper_bound)`, or
    /// every score when both bounds are `None`. Since the accumulator treats a
    /// missing bound as `f32::MIN` or `f32::MAX`, every score must lie in
    /// `[f32::MIN, f32::MAX)`.
    fn has_exact_topk_scan(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_id: impl Fn(u32) -> u64,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        u16_scratch: &mut Vec<u16>,
        u8_scratch: &mut Vec<u8>,
        u32_scratch: &mut Vec<u32>,
    ) {
        self.accumulate_topk_with_mask(
            k,
            lower_bound,
            upper_bound,
            row_id,
            None,
            res,
            dists,
            u16_scratch,
            u8_scratch,
            u32_scratch,
        );
    }

    /// Accumulate a dense scan. A masked-out row must never contribute to the
    /// heap or to any threshold used to prune future candidates.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_topk_with_mask(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_id: impl Fn(u32) -> u64,
        mask: Option<&RowAddrMask>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        u16_scratch: &mut Vec<u16>,
        u8_scratch: &mut Vec<u8>,
        u32_scratch: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }

        self.distance_all_with_scratch(k, dists, u16_scratch, u8_scratch, u32_scratch);
        accumulate_distances_into_heap(k, lower_bound, upper_bound, row_id, mask, res, dists);
    }

    /// Score the offsets that the partition prefilter selected. Keeping the
    /// offsets separate from their row IDs lets block scorers skip ineligible
    /// lanes before fetching IDs or updating a shared heap.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_selected_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        offsets: &[u32],
        row_id: impl Fn(u32) -> u64,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        u16_scratch: &mut Vec<u16>,
        u8_scratch: &mut Vec<u8>,
        u32_scratch: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }
        let lower = OrderedFloat(lower_bound.unwrap_or(f32::MIN));
        let upper = OrderedFloat(upper_bound.unwrap_or(f32::MAX));
        if self.try_visit_selected_distances(offsets, dists, |id, distance| {
            let distance = OrderedFloat(distance);
            if distance < lower || distance >= upper {
                return;
            }
            if res.len() < k {
                res.push(OrderedNode::new(row_id(id), distance));
            } else if res.peek().is_some_and(|worst| worst.dist > distance) {
                res.pop();
                res.push(OrderedNode::new(row_id(id), distance));
            }
        }) {
            return;
        }
        self.accumulate_filtered_topk_with_scratch(
            k,
            lower_bound,
            upper_bound,
            offsets.iter().map(|&offset| (offset, row_id(offset))),
            |_| true,
            res,
            dists,
            u16_scratch,
            u8_scratch,
            u32_scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_filtered_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_ids: impl Iterator<Item = (u32, u64)>,
        accept_row: impl Fn(u64) -> bool,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        _dists: &mut Vec<f32>,
        _u16_scratch: &mut Vec<u16>,
        _u8_scratch: &mut Vec<u8>,
        _u32_scratch: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }

        let lower_bound = lower_bound.unwrap_or(f32::MIN).into();
        let upper_bound = upper_bound.unwrap_or(f32::MAX).into();
        let mut max_dist = res.peek().map(|node| node.dist);

        for (id, row_id) in row_ids {
            if !accept_row(row_id) {
                continue;
            }
            let dist = OrderedFloat(self.distance(id));
            if dist < lower_bound || dist >= upper_bound {
                continue;
            }
            if res.len() < k {
                res.push(OrderedNode::new(row_id, dist));
                if res.len() == k {
                    max_dist = res.peek().map(|node| node.dist);
                }
            } else if max_dist.is_some_and(|max_dist| max_dist > dist) {
                res.pop();
                res.push(OrderedNode::new(row_id, dist));
                max_dist = res.peek().map(|node| node.dist);
            }
        }
    }
}

/// Push rows `0..dists.len()` whose distance lies in `[lower_bound,
/// upper_bound)` into the top-`k` heap `res`.
pub(crate) fn accumulate_distances_into_heap(
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    row_id: impl Fn(u32) -> u64,
    mask: Option<&RowAddrMask>,
    res: &mut BinaryHeap<OrderedNode<u64>>,
    dists: &[f32],
) {
    let lower_bound = lower_bound.unwrap_or(f32::MIN).into();
    let upper_bound = upper_bound.unwrap_or(f32::MAX).into();
    let mut max_dist = res.peek().map(|node| node.dist);

    for (id, dist) in dists.iter().copied().enumerate() {
        // Nearly every row of a full heap loses to its worst entry; one plain
        // float compare settles those before the total-order compares below.
        // A NaN fails this test and takes the ordered path unchanged.
        if res.len() >= k && max_dist.is_some_and(|max_dist| dist >= max_dist.0) {
            continue;
        }
        let dist = OrderedFloat(dist);
        if dist < lower_bound || dist >= upper_bound {
            continue;
        }
        let row_id = row_id(id as u32);
        if mask.is_some_and(|mask| !mask.selected(row_id)) {
            continue;
        }
        if res.len() < k {
            res.push(OrderedNode::new(row_id, dist));
            if res.len() == k {
                max_dist = res.peek().map(|node| node.dist);
            }
        } else if max_dist.is_some_and(|max_dist| max_dist > dist) {
            res.pop();
            res.push(OrderedNode::new(row_id, dist));
            max_dist = res.peek().map(|node| node.dist);
        }
    }
}

pub const STORAGE_METADATA_KEY: &str = "storage_metadata";

#[derive(Debug)]
pub struct QueryScratch {
    pub distances: Vec<f32>,
    pub query_f32: Vec<f32>,
    pub u16: Vec<u16>,
    pub u8: Vec<u8>,
    pub u32: Vec<u32>,
}

impl QueryScratch {
    pub const fn new() -> Self {
        Self {
            distances: Vec::new(),
            query_f32: Vec::new(),
            u16: Vec::new(),
            u8: Vec::new(),
            u32: Vec::new(),
        }
    }

    pub fn with_capacity(capacity: QueryScratchCapacity) -> Self {
        Self {
            distances: vec![0.0; capacity.distances],
            query_f32: vec![0.0; capacity.query_f32],
            u16: vec![0; capacity.u16],
            u8: vec![0; capacity.u8],
            u32: vec![0; capacity.u32],
        }
    }

    fn allocated_buffer_bytes(&self) -> usize {
        self.distances.capacity() * size_of::<f32>()
            + self.query_f32.capacity() * size_of::<f32>()
            + self.u16.capacity() * size_of::<u16>()
            + self.u8.capacity() * size_of::<u8>()
            + self.u32.capacity() * size_of::<u32>()
    }
}

impl Default for QueryScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepSizeOf for QueryScratch {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.allocated_buffer_bytes()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueryScratchCapacity {
    pub distances: usize,
    pub query_f32: usize,
    pub u16: usize,
    pub u8: usize,
    pub u32: usize,
}

impl QueryScratchCapacity {
    pub const fn new(distances: usize, query_f32: usize, u16: usize, u8: usize) -> Self {
        Self::new_with_u32(distances, query_f32, u16, u8, 0)
    }

    pub const fn new_with_u32(
        distances: usize,
        query_f32: usize,
        u16: usize,
        u8: usize,
        u32: usize,
    ) -> Self {
        Self {
            distances,
            query_f32,
            u16,
            u8,
            u32,
        }
    }

    fn deep_size_bytes(&self) -> usize {
        self.distances * size_of::<f32>()
            + self.query_f32 * size_of::<f32>()
            + self.u16 * size_of::<u16>()
            + self.u8 * size_of::<u8>()
            + self.u32 * size_of::<u32>()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DistanceCalculatorOptions {
    pub approx_mode: ApproxMode,
}

/// A FastScan lookup table quantized from a query's f32 distance table,
/// together with the map that turns kernel sums back into distances.
#[derive(Debug)]
pub struct QuantizedDistTable {
    /// Quantized lookup table consumed by the FastScan kernel.
    pub table: Vec<u8>,
    /// Affine map from kernel sums back to distances.
    pub dequant: DistTableDequant,
    /// Number of 16-entry segments in the source f32 table. The accurate LUT is
    /// widened during transfer, so its byte length no longer reports this.
    pub num_tables: usize,
}

/// Per-query state derived from a raw query vector for RaBitQ residual
/// quantization.
///
/// Earlier releases exposed this as a six-field record that callers could
/// construct directly. The private `normal_lut`/`accurate_lut` fields added for
/// per-query FastScan reuse make struct literals invalid in this release; use
/// [`RabitRawQueryContext::new`] with the same six arguments instead.
///
/// ```
/// use lance_index::vector::storage::RabitRawQueryContext;
///
/// let context = RabitRawQueryContext::new(
///     64,
///     1,
///     vec![0.0; 64],
///     vec![0.0; 256],
///     Vec::new(),
///     0.0,
/// );
/// assert_eq!(context.dist_table().len(), 256);
/// ```
#[non_exhaustive]
#[derive(Debug)]
pub struct RabitRawQueryContext {
    pub code_dim: usize,
    pub ex_bits: u8,
    pub rotated_query: Vec<f32>,
    dist_table: Vec<f32>,
    /// The rotated query zero-padded to a 64-dim multiple for the ex-dot
    /// kernels; empty when `code_dim` is already aligned (the kernels then
    /// read `rotated_query` directly).
    pub ex_query: Vec<f32>,
    pub sum_q: f32,
    /// FastScan LUTs derived from `dist_table`. In the raw-query estimator the
    /// distance table does not depend on the partition centroid, so quantizing
    /// it is per-query work that every probed partition would otherwise repeat.
    /// Built on first use because a query only ever exercises one of the two.
    normal_lut: OnceLock<QuantizedDistTable>,
    accurate_lut: OnceLock<QuantizedDistTable>,
}

impl RabitRawQueryContext {
    /// Construct a raw-query context from the six values previously supplied
    /// directly to the record fields. `dist_table` is private because the
    /// memoized LUTs are derived from it; read it through
    /// [`RabitRawQueryContext::dist_table`].
    pub fn new(
        code_dim: usize,
        ex_bits: u8,
        rotated_query: Vec<f32>,
        dist_table: Vec<f32>,
        ex_query: Vec<f32>,
        sum_q: f32,
    ) -> Self {
        Self {
            code_dim,
            ex_bits,
            rotated_query,
            dist_table,
            ex_query,
            sum_q,
            normal_lut: OnceLock::new(),
            accurate_lut: OnceLock::new(),
        }
    }

    /// The query distance table from which the FastScan LUTs are derived.
    pub fn dist_table(&self) -> &[f32] {
        &self.dist_table
    }

    /// The `u8` FastScan LUT used by the fast and normal approx modes.
    pub fn normal_lut(&self) -> &QuantizedDistTable {
        self.normal_lut.get_or_init(|| {
            let mut table = Vec::new();
            let dequant = quantize_dist_table_into(&self.dist_table, &mut table);
            QuantizedDistTable {
                table,
                dequant,
                num_tables: self.num_tables(),
            }
        })
    }

    fn num_tables(&self) -> usize {
        self.dist_table.len() / SEGMENT_NUM_CODES
    }

    /// The widened LUT used by the accurate approx mode, already transferred
    /// into the byte layout its kernel reads.
    pub fn accurate_lut(&self) -> &QuantizedDistTable {
        self.accurate_lut.get_or_init(|| {
            let mut u16_table = Vec::new();
            let dequant = quantize_dist_table_u16_into(&self.dist_table, &mut u16_table);
            let mut table = Vec::new();
            lance_linalg::simd::dist_table::transfer_4bit_dist_table_u16(&u16_table, &mut table);
            QuantizedDistTable {
                table,
                dequant,
                num_tables: self.num_tables(),
            }
        })
    }
}

#[derive(Clone, Copy)]
pub enum QueryResidual<'a> {
    Centroid(&'a dyn arrow_array::Array),
    RabitRawQuery {
        rotated_centroid: Option<&'a [f32]>,
        query: Option<&'a RabitRawQueryContext>,
    },
}

#[derive(Debug)]
pub struct QueryScratchPool {
    scratches: ArrayQueue<QueryScratch>,
    scratch_capacity: QueryScratchCapacity,
    /// Maximum bytes of vector capacity retained per idle slot, or no limit.
    max_retained_buffer_bytes: Option<usize>,
    /// Number of pooled scratches allocated lazily up to `scratches.capacity()`.
    created: AtomicUsize,
}

impl QueryScratchPool {
    pub fn new(size: usize) -> Self {
        Self::with_capacity(size, QueryScratchCapacity::default())
    }

    pub fn with_capacity(size: usize, capacity: QueryScratchCapacity) -> Self {
        let size = size.max(1);
        Self {
            scratches: ArrayQueue::new(size),
            scratch_capacity: capacity,
            max_retained_buffer_bytes: None,
            created: AtomicUsize::new(0),
        }
    }

    /// Reserve the combined buffer capacity specified by `retained_capacity`
    /// for each pooled scratch. Active searches may grow beyond this limit.
    /// Discard oversized scratches on return so the pool can be charged its
    /// full retention budget through `DeepSizeOf` when admitted to a cache.
    #[doc(hidden)]
    pub fn with_retained_capacity(
        size: usize,
        initial_capacity: QueryScratchCapacity,
        retained_capacity: QueryScratchCapacity,
    ) -> Self {
        Self {
            max_retained_buffer_bytes: Some(retained_capacity.deep_size_bytes()),
            ..Self::with_capacity(size, initial_capacity)
        }
    }

    fn reserve_pooled_slot(&self) -> bool {
        let limit = self.scratches.capacity();
        self.created
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < limit).then_some(count + 1)
            })
            .is_ok()
    }

    pub fn scratch(&self) -> QueryScratchGuard<'_> {
        let (scratch, pooled) = if let Some(scratch) = self.scratches.pop() {
            (scratch, true)
        } else if self.reserve_pooled_slot() {
            (QueryScratch::with_capacity(self.scratch_capacity), true)
        } else {
            (QueryScratch::with_capacity(self.scratch_capacity), false)
        };
        QueryScratchGuard {
            pool: self,
            scratch: Some(scratch),
            pooled,
        }
    }

    pub fn with_scratch<T>(&self, f: impl FnOnce(&mut QueryScratch) -> T) -> T {
        let mut scratch = self.scratch();
        f(&mut scratch)
    }
}

pub struct QueryScratchGuard<'a> {
    pool: &'a QueryScratchPool,
    scratch: Option<QueryScratch>,
    pooled: bool,
}

impl Deref for QueryScratchGuard<'_> {
    type Target = QueryScratch;

    fn deref(&self) -> &Self::Target {
        self.scratch
            .as_ref()
            .expect("query scratch guard should hold scratch")
    }
}

impl DerefMut for QueryScratchGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.scratch
            .as_mut()
            .expect("query scratch guard should hold scratch")
    }
}

impl Drop for QueryScratchGuard<'_> {
    fn drop(&mut self) {
        if !self.pooled {
            return;
        }
        if let Some(scratch) = self.scratch.take() {
            if self
                .pool
                .max_retained_buffer_bytes
                .is_some_and(|max_bytes| scratch.allocated_buffer_bytes() > max_bytes)
            {
                drop(scratch);
                self.pool.created.fetch_sub(1, Ordering::AcqRel);
                return;
            }
            match self.pool.scratches.push(scratch) {
                Ok(()) => {}
                Err(_) => unreachable!("query scratch pool should not exceed its capacity"),
            }
        }
    }
}

impl DeepSizeOf for QueryScratchPool {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        let slots = self.scratches.capacity();
        // ArrayQueue allocates the scratch value and an atomic stamp per slot.
        let queue_bytes = slots * size_of::<(QueryScratch, std::sync::atomic::AtomicU64)>();
        if let Some(max_bytes) = self.max_retained_buffer_bytes {
            return queue_bytes.saturating_add(slots.saturating_mul(max_bytes));
        }

        let mut total = queue_bytes;
        let mut scratches = Vec::new();
        while let Some(scratch) = self.scratches.pop() {
            total += scratch.allocated_buffer_bytes();
            scratches.push(scratch);
        }
        let checked_out = slots.saturating_sub(scratches.len());
        total += checked_out * self.scratch_capacity.deep_size_bytes();
        for scratch in scratches {
            let _ = self.scratches.push(scratch);
        }
        total
    }
}

/// Vector Storage is the abstraction to store the vectors.
///
/// It can be in-memory or on-disk, raw vector or quantized vectors.
///
/// It abstracts away the logic to compute the distance between vectors.
///
/// TODO: should we rename this to "VectorDistance"?;
///
/// <section class="warning">
///  Internal API
///
///  API stability is not guaranteed
/// </section>
pub trait VectorStore: Send + Sync + Sized + Clone {
    type DistanceCalculator<'a>: DistCalculator
    where
        Self: 'a;

    fn as_any(&self) -> &dyn Any;

    fn schema(&self) -> &SchemaRef;

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch> + Send>;

    fn len(&self) -> usize;

    /// Select the pairwise reduction for a temporary build store.
    fn with_f32_l2(self, _kernel: F32L2Kernel) -> Self {
        self
    }

    /// Returns true if this graph is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return [DistanceType].
    fn distance_type(&self) -> DistanceType;

    /// Get the lance ROW ID from one vector.
    fn row_id(&self, id: u32) -> u64;

    fn row_ids(&self) -> impl Iterator<Item = &u64>;

    /// Borrow row IDs in storage order when they occupy one contiguous buffer.
    /// `None` keeps iterator-based filtering for other storage layouts.
    fn row_ids_slice(&self) -> Option<&[u64]> {
        None
    }

    /// Borrow raw float vectors for `IVF_FLAT` canonical cross-ISA scoring.
    #[doc(hidden)]
    fn canonical_flat_vectors(&self) -> Option<&arrow_array::FixedSizeListArray> {
        None
    }

    /// Append Raw [RecordBatch] into the Storage.
    /// The storage implement will perform quantization if necessary.
    fn append_batch(&self, batch: RecordBatch, vector_column: &str) -> Result<Self>;

    /// Create a [DistCalculator] to compute the distance between the query.
    ///
    /// Using dist calculator can be more efficient as it can pre-compute some
    /// values.
    fn dist_calculator(&self, query: ArrayRef, dist_q_c: f32) -> Self::DistanceCalculator<'_>;

    /// Create a [DistCalculator], reusing caller-owned scratch for query-time
    /// precomputed state when the storage supports it.
    fn dist_calculator_with_scratch<'a>(
        &'a self,
        query: ArrayRef,
        dist_q_c: f32,
        _residual: Option<QueryResidual<'a>>,
        _f32_scratch: &'a mut Vec<f32>,
        _options: DistanceCalculatorOptions,
    ) -> Self::DistanceCalculator<'a> {
        self.dist_calculator(query, dist_q_c)
    }

    /// Create a cross-ISA bit-identical [DistCalculator] (`CanonicalF32x8NoFma`
    /// non-FMA portable scalar arithmetic) for deterministic cursor pagination.
    #[doc(hidden)]
    fn dist_calculator_canonical_with_scratch<'a>(
        &'a self,
        query: ArrayRef,
        dist_q_c: f32,
        residual: Option<QueryResidual<'a>>,
        f32_scratch: &'a mut Vec<f32>,
        options: DistanceCalculatorOptions,
    ) -> Self::DistanceCalculator<'a> {
        self.dist_calculator_with_scratch(query, dist_q_c, residual, f32_scratch, options)
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_>;

    fn dist_between(&self, u: u32, v: u32) -> f32 {
        let dist_cal_u = self.dist_calculator_from_id(u);
        dist_cal_u.distance(v)
    }

    fn prefers_candidate(&self, candidate: &OrderedNode, selected: &[OrderedNode]) -> bool {
        let dist_cal_candidate = self.dist_calculator_from_id(candidate.id);
        selected
            .iter()
            .all(|other| candidate.dist < OrderedFloat(dist_cal_candidate.distance(other.id)))
    }

    /// The calculator a graph search walks with; [`Self::rerank`] corrects it.
    fn graph_dist_calculator(
        &self,
        query: ArrayRef,
        dist_q_c: f32,
    ) -> Self::DistanceCalculator<'_> {
        self.dist_calculator(query, dist_q_c)
    }

    /// Prepares a partition's storage for searches over its graph.
    fn for_graph_search(self) -> Self {
        self
    }

    /// Re-scores and re-sorts the candidates of a graph search. Returns
    /// `false`, the default, when the search scores are final.
    fn rerank(&self, _query: ArrayRef, _dist_q_c: f32, _results: &mut [OrderedNode]) -> bool {
        false
    }

    /// Gives a partition's storage its IVF `centroid` before a graph build; RQ
    /// stages its rows for code-to-code scoring with it.
    fn with_centroid(self, _centroid: &dyn Array) -> Result<Self> {
        Ok(self)
    }
}

pub struct StorageBuilder<Q: Quantization> {
    vector_column: String,
    distance_type: DistanceType,
    quantizer: Q,

    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
}

impl<Q: Quantization> StorageBuilder<Q> {
    pub fn new(
        vector_column: String,
        distance_type: DistanceType,
        quantizer: Q,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::new_with_remapper(vector_column, distance_type, quantizer, frag_reuse_index)
    }

    #[doc(hidden)]
    pub fn new_with_remapper(
        vector_column: String,
        distance_type: DistanceType,
        quantizer: Q,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        Ok(Self {
            vector_column,
            distance_type,
            quantizer,
            frag_reuse_index,
        })
    }

    pub fn build(&self, batches: Vec<RecordBatch>) -> Result<Q::Storage> {
        let batches = if Q::quantization_type() == QuantizationType::Rabit
            && !batches.is_empty()
            && batches
                .iter()
                .all(|b| b.column_by_name(self.quantizer.column()).is_some())
        {
            let Quantizer::Rabit(rq) = self.quantizer.clone().into() else {
                unreachable!("Rabit quantization type must convert to Quantizer::Rabit")
            };
            let mut fields = vec![(*ROW_ID_FIELD).clone(), self.quantizer.field()];
            // Preserve optional `__error_factors` compatibility: omit it from
            // the target schema unless every batch already carries it, so
            // legacy batches load with pruning disabled instead of failing or
            // fabricating error bounds.
            let keep_error_factors = batches
                .iter()
                .all(|b| b.column_by_name(ERROR_FACTORS_COLUMN).is_some());
            fields.extend(
                self.quantizer
                    .extra_fields()
                    .into_iter()
                    .filter(|f| keep_error_factors || f.name() != ERROR_FACTORS_COLUMN),
            );
            let target_schema = Arc::new(arrow_schema::Schema::new(fields));
            let rotated_dim = rq.metadata_ref().rotated_dim();
            let num_bits = rq.metadata_ref().num_bits;
            batches
                .into_iter()
                .map(|batch| {
                    crate::vector::shared::partition_writer::normalize_rq_batch_to_schema(
                        batch,
                        &target_schema,
                        rotated_dim,
                        num_bits,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            batches
        };
        let mut batch = concat_batches(batches[0].schema_ref(), batches.iter())?;
        drop(batches);

        if batch.column_by_name(self.quantizer.column()).is_none() {
            let vectors = batch
                .column_by_name(&self.vector_column)
                .ok_or(Error::index(format!(
                    "Vector column {} not found in batch",
                    self.vector_column
                )))?;
            let codes = self.quantizer.quantize(vectors)?;
            batch = batch.drop_column(&self.vector_column)?.try_with_column(
                arrow_schema::Field::new(self.quantizer.column(), codes.data_type().clone(), true),
                codes,
            )?;
        }

        debug_assert!(batch.column_by_name(ROW_ID).is_some());
        debug_assert!(batch.column_by_name(self.quantizer.column()).is_some());

        Q::Storage::try_from_batch_with_remapper(
            batch,
            &self.quantizer.metadata(None),
            self.distance_type,
            self.frag_reuse_index.clone(),
        )
    }
}

/// Identifies an index file across the process: the index's UUID, and the
/// prefix of the object store that holds the file (its scheme and bucket, or
/// whatever else tells the store apart; see [`Storage::store_prefix`])
/// with the file's path in that store. Every open of the file binds to the
/// runtime handles registered under it, so that indexes opened at once, a
/// re-open while an older index still runs, and a state read back from a
/// persistent cache tier share them: the resident store
/// ([`ResidentColumns::in_index_cache`]) and the lazy scan's far gather
/// permits (selected by its installed session factory).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IndexFileKey(Arc<IndexFileLocation>);

#[derive(Debug, PartialEq, Eq, Hash)]
struct IndexFileLocation {
    index_uuid: String,
    store_prefix: String,
    path: String,
}

impl IndexFileKey {
    /// The file at `path` in the object store with prefix `store_prefix`,
    /// of the index with UUID `index_uuid`.
    pub fn new(index_uuid: &str, store_prefix: &str, path: &str) -> Self {
        Self(Arc::new(IndexFileLocation {
            index_uuid: index_uuid.to_owned(),
            store_prefix: store_prefix.to_owned(),
            path: path.to_owned(),
        }))
    }

    /// The UUID of the index the file belongs to.
    pub(crate) fn index_uuid(&self) -> &str {
        &self.0.index_uuid
    }

    /// The prefix of the object store that holds the file.
    pub(crate) fn store_prefix(&self) -> &str {
        &self.0.store_prefix
    }

    /// The file's path in its object store.
    pub(crate) fn path(&self) -> &str {
        &self.0.path
    }
}

/// Values shared process-wide by key and held weakly: a value lives while
/// anything outside the registry holds it.
pub(crate) type WeakRegistry<K, V> = Mutex<HashMap<K, Weak<V>>>;

/// The value `registry` holds for `key` while anything else still holds it,
/// else the one `create` makes, registered for the next caller. Entries of
/// dropped values are pruned whenever a value is registered.
pub(crate) fn shared_by_key<K: Eq + Hash + Clone, V>(
    registry: &LazyLock<WeakRegistry<K, V>>,
    key: &K,
    create: impl FnOnce() -> Arc<V>,
) -> Arc<V> {
    let mut values = registry.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(value) = values.get(key).and_then(Weak::upgrade) {
        return value;
    }
    let value = create();
    values.retain(|_, held| held.strong_count() > 0);
    values.insert(key.clone(), Arc::downgrade(&value));
    value
}

/// Benchmark knob (`0` or `1`, default `0`): `1` loads a RaBitQ partition's
/// sign plane before its ex planes on backends that do not gate plane
/// admission too, as gated backends always do, instead of loading all three
/// planes at once. Read once per process.
pub const SEQUENTIAL_PLANE_LOADS_ENV: &str = "LANCE_RQ_SEQUENTIAL_PLANE_LOADS";

/// [`SEQUENTIAL_PLANE_LOADS_ENV`], read once per process.
static SEQUENTIAL_PLANE_LOADS: LazyLock<std::result::Result<bool, String>> = LazyLock::new(|| {
    sequential_plane_loads_from(std::env::var(SEQUENTIAL_PLANE_LOADS_ENV).ok().as_deref())
        .map_err(|err| err.to_string())
});

/// Whether RaBitQ partition loads read the sign plane before the ex planes on
/// every backend ([`SEQUENTIAL_PLANE_LOADS_ENV`]). The variable is read once
/// per process; an invalid value fails here and every RaBitQ partition load.
/// Call it at startup to fail before serving.
pub fn sequential_plane_loads() -> Result<bool> {
    SEQUENTIAL_PLANE_LOADS.clone().map_err(Error::invalid_input)
}

fn sequential_plane_loads_from(value: Option<&str>) -> Result<bool> {
    value.map_or(Ok(false), |value| {
        parse_flag(SEQUENTIAL_PLANE_LOADS_ENV, value)
    })
}

/// Latency class of an IVF_RQ index's origin reads, those that no cache tier
/// serves: `auto` (default), `low` or `high`. `auto` takes the class the
/// session opening the index declares, and without one the class of its
/// object store: high for a cloud object store ([`Storage::is_cloud`]) and
/// low for local files and memory. A process whose object store is wrapped in
/// a local cache that also caches index files declares `low` on its session
/// instead, since the wrapper hides that from the store's scheme; `low` or
/// `high` here overrides every session. Read once per process; the class is
/// resolved when an index opens, see [`OriginLatencyClass::resolve_with_hint`].
pub const ORIGIN_LATENCY_ENV: &str = "LANCE_RQ_ORIGIN_LATENCY";

/// How slow an index's origin reads are. Reader policies that trade extra
/// bytes or background work for fewer origin requests default to on only for
/// [`Self::High`]. On that class, native plane readers may also defer
/// small columns to partition reads under [`ResidentColumnsSetting::Auto`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum OriginLatencyClass {
    /// Local files and memory.
    #[default]
    Low,
    /// Cloud object stores, where every request costs a network round trip.
    High,
}

impl OriginLatencyClass {
    /// The class `auto` resolves to for an index read from `storage`.
    pub fn of_store(storage: &Storage) -> Self {
        if storage.is_cloud() {
            Self::High
        } else {
            Self::Low
        }
    }

    /// The class of an index read from `storage` under `setting`, the
    /// value of [`ORIGIN_LATENCY_ENV`] with `None` for `auto`, when no session
    /// declares one.
    pub fn resolve(setting: Option<Self>, storage: &Storage) -> Self {
        Self::resolve_with_hint(setting, None, storage)
    }

    /// The class of an index read from `storage` under `setting`, the
    /// value of [`ORIGIN_LATENCY_ENV`] with `None` for `auto`, opened by a
    /// session that declares `hint` for the indexes it opens (`None` when it
    /// declares none). An explicit setting wins over the hint, and the hint
    /// over the store's own class ([`Self::of_store`]): only the serving
    /// process knows whether a wrapper around the store serves index reads
    /// from a local cache.
    pub fn resolve_with_hint(setting: Option<Self>, hint: Option<Self>, storage: &Storage) -> Self {
        setting.or(hint).unwrap_or_else(|| Self::of_store(storage))
    }

    /// The knob's spelling of the class: `low` or `high`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
        }
    }

    /// Whether reading planes that the index cache holds in `tiers` makes a
    /// request to a slow origin: this class is [`Self::High`] and some plane
    /// is [`CacheTier::Absent`]. A lazy probe whose ex planes are such is
    /// counted in `s3_bound_probes`.
    pub fn reads_slow_origin(self, tiers: &[CacheTier]) -> bool {
        self == Self::High && tiers.contains(&CacheTier::Absent)
    }
}

impl std::fmt::Display for OriginLatencyClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// [`ORIGIN_LATENCY_ENV`], read once per process.
static ORIGIN_LATENCY: LazyLock<std::result::Result<Option<OriginLatencyClass>, String>> =
    LazyLock::new(|| {
        origin_latency_from(std::env::var(ORIGIN_LATENCY_ENV).ok().as_deref())
            .map_err(|err| err.to_string())
    });

/// The class [`ORIGIN_LATENCY_ENV`] sets, `None` for `auto`. The variable is
/// read once per process; an invalid value fails here and every IVF_RQ index
/// open.
pub fn origin_latency_setting() -> Result<Option<OriginLatencyClass>> {
    ORIGIN_LATENCY.clone().map_err(Error::invalid_input)
}

fn origin_latency_from(value: Option<&str>) -> Result<Option<OriginLatencyClass>> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value.trim() {
        "auto" => Ok(None),
        "low" => Ok(Some(OriginLatencyClass::Low)),
        "high" => Ok(Some(OriginLatencyClass::High)),
        _ => Err(Error::invalid_input(format!(
            "{ORIGIN_LATENCY_ENV}={value:?} is invalid, expected auto, low or high"
        ))),
    }
}

/// Whether an index keeps its small native columns resident: auto, on or off.
pub const RESIDENT_COLUMNS_ENV: &str = "LANCE_RQ_RESIDENT_COLUMNS";

/// The size of an IVF_RQ storage file's resident store, known without
/// reading it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentStoreSize {
    /// Bytes of values the store holds ([`resident_columns_bytes`]).
    pub bytes: u64,
    /// Bytes an index cache charges for the loaded store
    /// ([`resident_store_charge`]).
    pub charge: u64,
}

/// Whether a resident store an index cache charges `charge` bytes for fits
/// the largest entry the cache admits, `max_entry_bytes`
/// ([`lance_core::cache::CacheBackend::max_entry_bytes`]; `None`: the backend reports no limit). Live index handles keep their allocation even when
/// the cache evicts the entry, so this is not a bound on process memory.
pub fn resident_store_fits(charge: u64, max_entry_bytes: Option<u64>) -> bool {
    max_entry_bytes.is_none_or(|max| charge <= max)
}

/// The value of [`RESIDENT_COLUMNS_ENV`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ResidentColumnsSetting {
    /// Allow the store when its charge fits the ordinary cache entry limit
    /// ([`resident_store_fits`]). A high-latency plane reader may defer
    /// loading small columns based on the physical page layout.
    #[default]
    Auto,
    /// On whatever the store's size or cache. Cache entries stay evictable
    /// while index handles hold the store through an `Arc`. An index
    /// opened without an index cache shares an uncharged store with the
    /// file's live indexes.
    On,
    /// Off: reads fetch every column they return from the file.
    Off,
}

impl ResidentColumnsSetting {
    /// The setting an index opens with: `env`, the value of
    /// [`RESIDENT_COLUMNS_ENV`], when it is `on` or `off`, and otherwise
    /// `session`, what the opening session sets for the IVF_RQ indexes it
    /// opens (`auto` unless it sets one).
    pub fn resolve_with_session(env: Self, session: Self) -> Self {
        match env {
            Self::Auto => session,
            Self::On | Self::Off => env,
        }
    }

    /// Whether a resident store of `store`'s size may be kept in an index
    /// cache whose largest admissible entry is `max_entry_bytes`: never when
    /// `off`, and only a store with some columns otherwise; `auto` also
    /// requires the bytes the cache charges for it to fit its entry limit
    /// ([`resident_store_fits`]). The origin latency does not affect admission.
    pub fn admits(self, store: ResidentStoreSize, max_entry_bytes: Option<u64>) -> bool {
        match self {
            Self::Off => false,
            Self::On => store.bytes > 0,
            Self::Auto => store.bytes > 0 && resident_store_fits(store.charge, max_entry_bytes),
        }
    }

    /// The knob's spelling of the setting: `auto`, `on` or `off`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl std::fmt::Display for ResidentColumnsSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// [`RESIDENT_COLUMNS_ENV`], read once per process.
static RESIDENT_COLUMNS: LazyLock<std::result::Result<ResidentColumnsSetting, String>> =
    LazyLock::new(|| {
        resident_columns_from(std::env::var(RESIDENT_COLUMNS_ENV).ok().as_deref())
            .map_err(|err| err.to_string())
    });

/// The setting of [`RESIDENT_COLUMNS_ENV`]. The variable is read once per
/// process; an invalid value fails here and every IVF_RQ index open.
pub fn resident_columns_setting() -> Result<ResidentColumnsSetting> {
    RESIDENT_COLUMNS.clone().map_err(Error::invalid_input)
}

fn resident_columns_from(value: Option<&str>) -> Result<ResidentColumnsSetting> {
    let Some(value) = value else {
        return Ok(ResidentColumnsSetting::default());
    };
    match value.trim() {
        "auto" => Ok(ResidentColumnsSetting::Auto),
        "on" => Ok(ResidentColumnsSetting::On),
        "off" => Ok(ResidentColumnsSetting::Off),
        _ => Err(Error::invalid_input(format!(
            "{RESIDENT_COLUMNS_ENV}={value:?} is invalid, expected auto, on or off"
        ))),
    }
}

/// How long an IVF_RQ index file's resident store is kept in RAM: `index`
/// (default) or `process`. Read once per process; an invalid value fails
/// every IVF_RQ index open.
pub const RESIDENT_LIFETIME_ENV: &str = "LANCE_RQ_RESIDENT_LIFETIME";

/// The value of [`RESIDENT_LIFETIME_ENV`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ResidentLifetime {
    /// Held by the live indexes of the file and by an ordinary cache entry.
    /// Eviction frees the store after its last index handle drops.
    #[default]
    Index,
    /// Also held by a process-wide strong reference after loading. The
    /// cache entry remains evictable; process ownership is outside its budget.
    Process,
}

impl ResidentLifetime {
    /// The knob's spelling of the lifetime: `index` or `process`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Index => "index",
            Self::Process => "process",
        }
    }
}

impl std::fmt::Display for ResidentLifetime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// [`RESIDENT_LIFETIME_ENV`], read once per process.
static RESIDENT_LIFETIME: LazyLock<std::result::Result<ResidentLifetime, String>> =
    LazyLock::new(|| {
        resident_lifetime_from(std::env::var(RESIDENT_LIFETIME_ENV).ok().as_deref())
            .map_err(|err| err.to_string())
    });

/// The setting of [`RESIDENT_LIFETIME_ENV`].
pub fn resident_lifetime_setting() -> Result<ResidentLifetime> {
    RESIDENT_LIFETIME.clone().map_err(Error::invalid_input)
}

fn resident_lifetime_from(value: Option<&str>) -> Result<ResidentLifetime> {
    let Some(value) = value else {
        return Ok(ResidentLifetime::default());
    };
    match value.trim() {
        "index" => Ok(ResidentLifetime::Index),
        "process" => Ok(ResidentLifetime::Process),
        _ => Err(Error::invalid_input(format!(
            "{RESIDENT_LIFETIME_ENV}={value:?} is invalid, expected index or process"
        ))),
    }
}

/// What an IVF_RQ index's cache entries hold while its small columns are
/// resident (see [`RESIDENT_COLUMNS_ENV`]): `codes` (default) or `all`. With
/// `codes`, a RaBitQ index's sign, high and low plane entries and a native
/// flat index's partition entries ([`PartitionCodes`]) hold only the columns
/// reads fetch from the file, and every read attaches the resident rows:
/// views of the store for whole partitions and planes, copies for gathered
/// rows (see [`ResidentAttach`]), so the cache keeps no second copy of
/// the row ids and factors. An index without a resident store keeps `all`,
/// whatever the setting (see [`EntryColumns::resolve`]). Results are the
/// same either way. Read once per process; resolved when an index opens.
pub const ENTRY_COLUMNS_ENV: &str = "LANCE_RQ_ENTRY_COLUMNS";

/// The setting of [`ENTRY_COLUMNS_ENV`] when it is unset.
pub const DEFAULT_ENTRY_COLUMNS: EntryColumns = EntryColumns::Codes;

/// [`ENTRY_COLUMNS_ENV`], read once per process.
static ENTRY_COLUMNS: LazyLock<std::result::Result<EntryColumns, String>> = LazyLock::new(|| {
    entry_columns_from(std::env::var(ENTRY_COLUMNS_ENV).ok().as_deref())
        .map_err(|err| err.to_string())
});

/// The setting of [`ENTRY_COLUMNS_ENV`]. The variable is read once per
/// process; an invalid value fails here and every IVF_RQ index open.
pub fn entry_columns_setting() -> Result<EntryColumns> {
    ENTRY_COLUMNS.clone().map_err(Error::invalid_input)
}

fn entry_columns_from(value: Option<&str>) -> Result<EntryColumns> {
    let Some(value) = value else {
        return Ok(DEFAULT_ENTRY_COLUMNS);
    };
    match value.trim() {
        "codes" => Ok(EntryColumns::Codes),
        "all" => Ok(EntryColumns::All),
        _ => Err(Error::invalid_input(format!(
            "{ENTRY_COLUMNS_ENV}={value:?} is invalid, expected codes or all"
        ))),
    }
}

/// How a read of an IVF_RQ index with resident small columns attaches the
/// store's rows to a batch of a whole partition or plane that is never
/// cached: share (default) or copy. Gathered rows, whole reads that
/// become cache entries, and partitions streamed out of the index to its
/// caller are always copied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ResidentAttach {
    /// A whole partition or plane gets views of the store's buffers, each
    /// of exactly its rows' bytes, so the read copies nothing and the batch
    /// is charged what a copy is. A view keeps its store column's whole
    /// allocation alive until it drops, so no view may reach a cache entry
    /// or outlive the read that made it.
    #[default]
    Share,
    /// Every attach copies the store's rows into buffers of their own, as
    /// before the store was shared.
    Copy,
}

impl ResidentAttach {
    /// The mode's name in diagnostics: `share` or `copy`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Share => "share",
            Self::Copy => "copy",
        }
    }
}

impl std::fmt::Display for ResidentAttach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse a `0`/`1` (or `false`/`true`) environment flag.
fn parse_flag(name: &str, value: &str) -> Result<bool> {
    match value.trim() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(Error::invalid_input(format!(
            "{name}={value:?} is invalid, expected 0 or 1"
        ))),
    }
}

/// Bytes a cached ex-plane row stores besides its codes: add and scale factors.
const EX_PLANE_FACTOR_BYTES: usize = 2 * size_of::<f32>();

/// The planes a RaBitQ partition read through the plane cache loads: the sign
/// plane first, then the ex plane.
pub const RABIT_PARTITION_PLANES: [u8; 2] = [0, 1];

/// Where to read an ex plane of a partition from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneSource {
    /// The RAM-resident entry, read like a native memory hit. Falls back to
    /// [`Self::Whole`] if the entry was evicted since it was planned.
    Resident,
    /// The whole plane, admitted like the eager full-precision load.
    Whole,
    /// Selected rows of the persistent entry (or the origin file), without
    /// RAM admission.
    Sparse,
}

/// Sources for the high (index 0) and low (index 1) ex planes of one gather.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherPlan {
    pub planes: [PlaneSource; 2],
    /// Per plane, whether a [`PlaneSource::Sparse`] read that the persistent
    /// tier cannot serve loads the whole plane instead of reading rows from the
    /// origin file. Backends that gate plane admission ignore it: they would
    /// read the whole plane without admitting it, so every query would pay
    /// for it again.
    pub origin_whole: [bool; 2],
}

/// Physical ex-code planes available to a session-provided RaBitQ scan.
/// Native indices have one plane containing all `num_bits - 1` ex bits;
/// RaBitQ indices have the existing high and low planes.
///
/// ```
/// use lance_index::vector::storage::RabitExLayout;
/// let layout = RabitExLayout::Native {
///     rotated_dim: 2048, num_bits: 7, row_bytes: 1536,
/// };
/// assert_eq!(layout.planes().collect::<Vec<_>>(), vec![(1, 1536)]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RabitExLayout {
    /// Current blocked native storage. The sign plane is independent of this plane.
    Native {
        /// Padded vector dimension used by the quantizer.
        rotated_dim: usize,
        /// Total quantization width, including the sign bit (2 through 9).
        num_bits: u8,
        /// Bytes per persistent-cache row, respecting code-only entries.
        row_bytes: usize,
    },
}

impl RabitExLayout {
    /// Existing ex-plane identifiers and their cache row strides, in file order.
    /// No absent plane is yielded for native storage.
    pub fn planes(self) -> impl Iterator<Item = (u8, usize)> {
        let (rows, count) = match self {
            Self::Native { row_bytes, .. } => ([row_bytes, 0], 1),
        };
        [(1, rows[0]), (2, rows[1])].into_iter().take(count)
    }
}

/// `batch` as the cache entry of a plane. An entry holds buffers of its own:
/// one viewing the resident store would keep the store column's whole
/// allocation alive from the cache, charged its rows alone, so every loader
/// of a plane entry checks it in debug builds.
fn plane_cache_entry(batch: RecordBatch) -> PlaneBatch {
    debug_assert!(
        !shares_resident_store(&batch),
        "a plane cache entry holds memory of a resident store"
    );
    PlaneBatch(batch)
}

/// The file rows of the sorted offsets `rows` of a partition whose rows
/// start at file row `start`.
fn partition_file_rows(start: usize, rows: &[u32]) -> UInt64Array {
    let start = start as u64;
    UInt64Array::from_iter_values(rows.iter().map(|&row| start + u64::from(row)))
}

/// Zero-copy slices of the `len` rows that start `offset` rows into the
/// concatenation of `batches`, which may span several of them.
fn slice_rows(batches: &[RecordBatch], mut offset: usize, mut len: usize) -> Vec<RecordBatch> {
    let mut slices = Vec::new();
    for batch in batches {
        if len == 0 {
            break;
        }
        if offset >= batch.num_rows() {
            offset -= batch.num_rows();
            continue;
        }
        let take = len.min(batch.num_rows() - offset);
        slices.push(batch.slice(offset, take));
        offset = 0;
        len -= take;
    }
    slices
}

/// How stage-2 survivors address the ex rows of [`GatheredRabitEx`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExIndex {
    /// Whole ex rows: a survivor's ex index is its partition offset.
    Identity,
    /// The batches hold the gathered rows only, in gather order.
    Compact,
}

/// Gathered full-precision ex codes, preserving the index's physical layout.
#[derive(Debug)]
pub enum GatheredRabitEx {
    /// One native ex-code batch, including its full add/scale factors.
    Native {
        /// Whole-partition or compact ex rows, as identified by `index`.
        batch: RecordBatch,
        /// Whether row offsets address the partition or the compact gather.
        index: ExIndex,
        /// Source of the ex rows; absent for an empty gather.
        source: Option<PlaneSource>,
        /// Number of sparse reads served by the origin file.
        origin_row_reads: usize,
    },
}

impl GatheredRabitEx {
    /// Sources for plane 1 and plane 2. Native indices never have a plane 2.
    pub fn sources(&self) -> [Option<PlaneSource>; 2] {
        match self {
            Self::Native { source, .. } => [*source, None],
        }
    }

    /// Number of sparse plane reads served by the origin file.
    pub fn origin_row_reads(&self) -> usize {
        match self {
            Self::Native {
                origin_row_reads, ..
            } => *origin_row_reads,
        }
    }
}

/// One ex plane fetched for a gather.
struct FetchedPlane {
    batch: RecordBatch,
    source: PlaneSource,
    from_origin: bool,
}

/// Native partitions have a sign and an ex cache entry.
const ENTRY_PLANES: usize = 2;

/// The schemas a storage attaches code-only entries to, built once per
/// storage rather than on every read of an entry.
#[derive(Debug, Default)]
struct AttachSchemas {
    /// A projection of the file for each physical plane.
    planes: [OnceLock<SchemaRef>; ENTRY_PLANES],
    /// A native partition's columns, which a storage built from its
    /// code-only entry holds.
    partition: OnceLock<SchemaRef>,
}

/// The name a vector index auxiliary file gives its identity column at
/// `index_version`: [`ROW_ADDR`] from
/// [`VECTOR_ROW_ADDR_DOMAIN_VERSION`] onward, because a row address is what
/// such a segment holds, and [`ROW_ID`] below it.
///
/// This is the single rule both sides go through: a build picks the column
/// from the version it will be stamped with, and a reader checks what it
/// found against the version the manifest declares. The numbers inside are
/// `u64` either way, so without that check a disagreement would be read as
/// the wrong numbering system rather than reported.
pub fn identity_column_for_version(index_version: u32) -> &'static str {
    if index_version >= VECTOR_ROW_ADDR_DOMAIN_VERSION {
        ROW_ADDR
    } else {
        ROW_ID
    }
}

/// The name `schema`'s identity column actually carries, which is what the
/// storage has to project by. It is the observed name, not the authority on
/// the domain: [`identity_column_for_version`] is, and a file that disagrees
/// with the version declaring it is refused when the segment is opened.
///
/// Everything above [`IvfQuantizationStorage`] works in terms of [`ROW_ID`]
/// whichever name the file uses: the storage presents the file's schema with
/// this column renamed, and every read it issues goes through that schema, so
/// the batches that come back are named consistently with it.
pub fn file_identity_column(schema: &lance_core::datatypes::Schema) -> &'static str {
    if schema.field(ROW_ADDR).is_some() {
        ROW_ADDR
    } else {
        ROW_ID
    }
}

/// Drop the legacy `__ivf_part_id` (`UInt32`) column written into v3
/// `auxiliary.idx` files by pre-0.21 and single-partition 0.23-0.25 builders.
fn drop_legacy_part_id(batch: RecordBatch) -> Result<RecordBatch> {
    if batch
        .column_by_name(PART_ID_COLUMN)
        .is_some_and(|column| matches!(column.data_type(), arrow_schema::DataType::UInt32))
    {
        Ok(batch.drop_column(PART_ID_COLUMN)?)
    } else {
        Ok(batch)
    }
}

/// `batch` with its identity column renamed to [`ROW_ID`]; `batch` itself when
/// it already uses that name.
///
/// The companion of [`schema_with_row_id_identity`] for a reader that decodes
/// the auxiliary file itself: the decoded batches are named by the file, and
/// every quantizer storage reads the identity under one name.
pub fn batch_with_row_id_identity(batch: RecordBatch) -> Result<RecordBatch> {
    if batch.column_by_name(ROW_ADDR).is_none() {
        return Ok(batch);
    }
    let fields = batch
        .schema()
        .fields
        .iter()
        .map(|field| {
            if field.name() == ROW_ADDR {
                Arc::new(arrow_schema::Field::new(
                    ROW_ID,
                    field.data_type().clone(),
                    field.is_nullable(),
                ))
            } else {
                field.clone()
            }
        })
        .collect::<arrow_schema::Fields>();
    let schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        fields,
        batch.schema().metadata.clone(),
    ));
    Ok(RecordBatch::try_new(schema, batch.columns().to_vec())?)
}

/// `schema` with its identity column renamed to [`ROW_ID`]; `schema` itself
/// when it already uses that name.
///
/// Public because a few readers decode the auxiliary file without going
/// through [`IvfQuantizationStorage`] -- prewarm reads partition windows
/// straight off the reader -- and the batches they produce have to be named
/// the way every quantizer storage expects whichever name the file uses.
pub fn schema_with_row_id_identity(
    schema: &Arc<lance_core::datatypes::Schema>,
) -> Arc<lance_core::datatypes::Schema> {
    if file_identity_column(schema) == ROW_ID {
        return schema.clone();
    }
    let mut renamed = schema.as_ref().clone();
    for field in renamed.fields.iter_mut() {
        if field.name == ROW_ADDR {
            field.name = ROW_ID.to_string();
        }
    }
    Arc::new(renamed)
}

/// Loader to load partitioned PQ storage from disk.
#[derive(Debug)]
pub struct IvfQuantizationStorage<Q: Quantization> {
    reader: FileReader,
    /// The reader's schema with its identity column renamed to [`ROW_ID`];
    /// see [`file_identity_column`]. Every projection this storage builds
    /// resolves against this rather than against the reader, so one name
    /// reaches the quantizer storages, the caches and the remappers whichever
    /// name the file itself uses.
    file_schema: Arc<lance_core::datatypes::Schema>,

    distance_type: DistanceType,
    quantizer: Option<Quantizer>,
    metadata: Q::Metadata,

    ivf: IvfModel,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    /// Address-only views under the current file and translation identity.
    row_address_cache: Option<WeakLanceCache>,
    /// See [`Self::origin_latency`].
    origin_latency: OriginLatencyClass,
    /// See [`Self::resident_columns`].
    resident_columns: ResidentColumns,
    /// See [`Self::resident_columns_enabled`].
    resident_columns_enabled: bool,
    /// What the index asks its cache entries to hold; see
    /// [`Self::entry_columns`].
    entry_columns: EntryColumns,
    /// See [`Self::resident_attach`].
    resident_attach: ResidentAttach,
    /// The schemas code-only entries are attached to, built on first use:
    /// every plane's projection of the file and a
    /// native partition's; see [`Self::plane_schema`].
    attach_schemas: AttachSchemas,
    /// Missing ex-plane bytes per row when file metadata proves that whole
    /// plane reads (including cache hits) use exact, non-null buffers.
    exact_rabit_ex_row_bytes: OnceLock<Option<usize>>,
}

impl<Q: Quantization> DeepSizeOf for IvfQuantizationStorage<Q> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.quantizer.deep_size_of_children(context)
            + self.metadata.deep_size_of_children(context)
            + self.ivf.deep_size_of_children(context)
    }
}

fn fixed_width_page_has_no_nulls(encoding: &PageEncoding) -> bool {
    let PageEncoding::Structural(encoding) = encoding else {
        return false;
    };
    let (layers, values_have_no_nulls) = match encoding.layout.as_ref() {
        Some(Layout::MiniBlockLayout(layout)) if layout.dictionary.is_none() => (
            &layout.layers,
            layout
                .value_compression
                .as_ref()
                .is_some_and(fixed_width_values_have_no_nulls),
        ),
        Some(Layout::FullZipLayout(layout)) => (
            &layout.layers,
            layout
                .value_compression
                .as_ref()
                .is_some_and(fixed_width_values_have_no_nulls),
        ),
        Some(Layout::ConstantLayout(layout)) if layout.inline_value.is_some() => {
            (&layout.layers, true)
        }
        _ => return false,
    };
    !layers.is_empty()
        && layers.iter().all(|&layer| {
            layer == RepDefLayer::RepdefAllValidItem as i32
                || layer == RepDefLayer::RepdefAllValidList as i32
        })
        && values_have_no_nulls
}

fn fixed_width_values_have_no_nulls(encoding: &CompressiveEncoding) -> bool {
    match encoding.compression.as_ref() {
        // Structural fixed-size-list value encodings can keep child validity
        // in the values themselves, outside the page's definition levels.
        Some(Compression::FixedSizeList(list)) => {
            !list.has_validity
                && list
                    .values
                    .as_deref()
                    .is_some_and(fixed_width_values_have_no_nulls)
        }
        Some(Compression::Constant(value)) => value.value.is_some(),
        Some(Compression::General(compressed)) => compressed
            .values
            .as_deref()
            .is_some_and(fixed_width_values_have_no_nulls),
        Some(
            Compression::Flat(_)
            | Compression::ByteStreamSplit(_)
            | Compression::OutOfLineBitpacking(_)
            | Compression::InlineBitpacking(_)
            | Compression::Range(_)
            | Compression::Pcodec(_)
            | Compression::Alp(_),
        ) => true,
        _ => false,
    }
}

impl IvfQuantizationStorage<RabitQuantizer> {
    /// Extra bytes charged by the eager flat RaBitQ partition over its sign
    /// view. Without a proof, shared-heap scheduling must load the whole
    /// partition to preserve the partition grouping and cutoff tie order.
    #[doc(hidden)]
    pub fn fast_sign_eager_extra_bytes(&self, part_id: usize) -> Option<usize> {
        if cfg!(target_endian = "big")
            || self.frag_reuse_index.is_some()
            || self.batch_remapper.is_some()
        {
            // Remapping can rebuild the eager batch even when the sign rows survive.
            return None;
        }
        if self.resident_columns_enabled() {
            if self.entry_columns() != EntryColumns::Codes
                || self.resident_attach() != ResidentAttach::Share
            {
                return None;
            }
            // The index normally loads this store on open. Inspect only its
            // existing buffers; a scheduling decision must not initiate I/O.
            let store = self.resident_columns.loaded_store()?;
            let rows = self.ivf.row_range(part_id);
            for factor in &plane_columns(1)[1..] {
                if !store.column(factor)?.can_share_f32_rows(rows.clone()) {
                    return None;
                }
            }
        }
        (*self.exact_rabit_ex_row_bytes.get_or_init(|| {
            let file = self.reader.metadata();
            let schema = self.reader.schema();
            // Index schemas may declare nullable fields even when all encoded
            // pages are valid. Only those pages are normalized by exact reads
            // without retaining validity or padded decoder buffers.
            for plane in [0, 1] {
                let projection = lance_file::versions::reader_projection_from_column_names(
                    file.version(),
                    schema,
                    plane_columns(plane),
                )
                .ok()?;
                for column in projection.column_indices {
                    if !file
                        .column_infos
                        .get(column as usize)?
                        .page_infos
                        .iter()
                        .all(|page| fixed_width_page_has_no_nulls(&page.encoding))
                    {
                        return None;
                    }
                }
            }
            // The current blocked ex array aliases its original batch column,
            // and gated storage builds no second packed copy. The ex cache
            // codec allocates each value buffer at its exact length too.
            let mut columns = plane_columns(1).iter().map(|name| schema.field(name));
            let code = columns.next()??.data_type();
            let arrow_schema::DataType::FixedSizeList(item, width) = code else {
                return None;
            };
            if item.data_type() != &arrow_schema::DataType::UInt8
                || usize::try_from(width).ok()?
                    != blocked_ex_code_bytes(
                        self.metadata.rotated_dim(),
                        self.metadata.num_bits.checked_sub(1)?,
                    )
                || !columns.all(|field| {
                    field.is_some_and(|field| field.data_type() == arrow_schema::DataType::Float32)
                })
            {
                return None;
            }
            (width as usize).checked_add(EX_PLANE_FACTOR_BYTES)
        }))?
        .checked_mul(self.partition_size(part_id))
        // RecordBatch's DeepSizeOf charges each top-level Arc<dyn Array>
        // for the array object itself as well as its value buffers.
        .and_then(|buffers| {
            buffers.checked_add(size_of::<FixedSizeListArray>() + 2 * size_of::<Float32Array>())
        })
    }

    /// Load a Fast sign view only if physical and compacted offsets agree.
    pub async fn load_fast_sign_stage(
        &self,
        part_id: usize,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<Option<RabitQuantizationStorage>> {
        let mut sign = self.load_sign_stage(part_id, cache, io_stats).await?;
        let has_tombstones = || sign.row_ids().any(|&id| id == RowAddress::TOMBSTONE_ROW);
        let dropped = match &self.row_address_cache {
            Some(scoped) => {
                *scoped
                    .get_or_insert_with_key(SignTombstonesKey(part_id), || async {
                        Ok(has_tombstones())
                    })
                    .await?
            }
            None => has_tombstones(),
        };
        if dropped {
            return Ok(None);
        }
        // The eager scorer has the same SIMD tail when every row is live.
        sign.sign_rows_may_have_tombstones = false;
        Ok(Some(sign))
    }
}

impl<Q: Quantization> IvfQuantizationStorage<Q> {
    /// Open a Loader.
    ///
    ///
    pub async fn try_new(
        reader: FileReader,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::try_new_with_remapper(reader, frag_reuse_index).await
    }

    #[doc(hidden)]
    pub async fn try_new_with_remapper(
        mut reader: FileReader,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let schema = reader.schema();

        let distance_type = DistanceType::try_from(
            schema
                .metadata
                .get(DISTANCE_TYPE_KEY)
                .ok_or(Error::index(format!("{} not found", DISTANCE_TYPE_KEY)))?
                .as_str(),
        )?;

        let ivf_pos = schema
            .metadata
            .get(IVF_METADATA_KEY)
            .ok_or(Error::index(format!("{} not found", IVF_METADATA_KEY)))?
            .parse()
            .map_err(|e| Error::index(format!("Failed to decode IVF metadata: {}", e)))?;
        // Parsed before the reads below because it holds the position of the
        // quantizer buffer, which is what lets that read start alongside the
        // IVF one.
        let mut metadata_strs: Vec<String> = serde_json::from_str(
            schema
                .metadata
                .get(STORAGE_METADATA_KEY)
                .ok_or(Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
                .as_str(),
        )?;
        debug_assert_eq!(metadata_strs.len(), 1);
        // for now the metadata is the same for all partitions, so we just store one
        let metadata_str = metadata_strs
            .pop()
            .ok_or(Error::index("metadata is empty".to_string()))?;
        let mut metadata: Q::Metadata = serde_json::from_str(&metadata_str)?;
        let quantizer_buffer_pos = metadata.buffer_index();

        // Both positions come from the schema metadata, so the reads do not
        // depend on each other: issue them together instead of waiting for the
        // IVF protobuf before asking for the quantizer buffer.
        let (ivf_bytes, quantizer_bytes) =
            futures::try_join!(reader.read_global_buffer(ivf_pos), async {
                match quantizer_buffer_pos {
                    Some(pos) => reader.read_global_buffer(pos).await.map(Some),
                    None => Ok(None),
                }
            })?;
        let ivf = IvfModel::try_from(pb::Ivf::decode(ivf_bytes)?)?;

        // we store large metadata (e.g. PQ codebook) in global buffer,
        // and the schema metadata just contains a pointer to the buffer
        if let Some(bytes) = quantizer_bytes {
            metadata.parse_buffer(bytes)?;
        }
        // All open-time global buffers (IVF + optional quantizer codebook) have
        // been decoded; drop retained raw tail copies from the live reader.
        reader.clear_retained_global_buffers();
        let quantizer = if Q::retain_quantizer_for_partition_storage() {
            Some(Q::from_metadata(&metadata, distance_type)?)
        } else {
            None
        };

        Ok(Self {
            file_schema: schema_with_row_id_identity(reader.schema()),
            reader,
            distance_type,
            quantizer,
            metadata,
            ivf,
            frag_reuse_index,
            batch_remapper: None,
            row_address_cache: None,
            origin_latency: OriginLatencyClass::default(),
            resident_columns: ResidentColumns::default(),
            resident_columns_enabled: false,
            entry_columns: EntryColumns::default(),
            resident_attach: ResidentAttach::default(),
            attach_schemas: AttachSchemas::default(),
            exact_rabit_ex_row_bytes: OnceLock::new(),
        })
    }

    /// Construct from pre-parsed metadata, skipping global buffer reads.
    /// Used when reconstructing from a disk cache.
    pub fn from_cached(
        reader: FileReader,
        ivf: IvfModel,
        metadata: Q::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Self {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::from_cached_with_remapper(
            reader,
            ivf,
            metadata,
            distance_type,
            frag_reuse_index,
            None,
        )
    }

    /// `quantizer` is one built earlier for the same metadata, so that
    /// reconstructing an index does not rebuild it (and its prepared targets)
    /// from the metadata each time.
    #[doc(hidden)]
    pub fn from_cached_with_remapper(
        reader: FileReader,
        ivf: IvfModel,
        metadata: Q::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        quantizer: Option<Quantizer>,
    ) -> Self {
        let quantizer = if Q::retain_quantizer_for_partition_storage() {
            quantizer.or_else(|| Q::from_metadata(&metadata, distance_type).ok())
        } else {
            None
        };
        Self {
            file_schema: schema_with_row_id_identity(reader.schema()),
            reader,
            distance_type,
            quantizer,
            metadata,
            ivf,
            frag_reuse_index,
            batch_remapper: None,
            row_address_cache: None,
            origin_latency: OriginLatencyClass::default(),
            resident_columns: ResidentColumns::default(),
            resident_columns_enabled: false,
            entry_columns: EntryColumns::default(),
            resident_attach: ResidentAttach::default(),
            attach_schemas: AttachSchemas::default(),
            exact_rabit_ex_row_bytes: OnceLock::new(),
        }
    }

    /// Set the batch row-ID remapper used when decoding each partition.
    ///
    /// Only tagged fragment-reuse histories use this; the legacy remapper is
    /// supplied through the constructors instead.
    pub fn with_row_id_remapping(mut self, remapping: Arc<dyn BatchRowIdRemapper>) -> Self {
        self.frag_reuse_index = None;
        self.batch_remapper = Some(remapping);
        debug_assert!(self.frag_reuse_index.is_none() || self.batch_remapper.is_none());
        self
    }

    /// Cache translated candidate addresses without retaining encoded columns.
    ///
    /// The caller must scope `cache` to both the immutable file location and
    /// the current segment translation, including coverage and exclusions.
    /// Query filters and current deletion masks are applied after this view.
    pub fn with_row_address_cache(mut self, cache: WeakLanceCache) -> Self {
        self.row_address_cache = Some(cache);
        self
    }

    /// Set the latency class of reads from this storage's file, resolved
    /// when the index opened.
    pub fn with_origin_latency(mut self, class: OriginLatencyClass) -> Self {
        self.origin_latency = class;
        self
    }

    /// The latency class of reads from this storage's file, see
    /// [`ORIGIN_LATENCY_ENV`]. [`OriginLatencyClass::Low`] unless the index
    /// set it with [`Self::with_origin_latency`].
    pub fn origin_latency(&self) -> OriginLatencyClass {
        self.origin_latency
    }

    /// This storage's handle on the resident store of its file, which owns
    /// the store while the storage lives. It loads only while
    /// [`Self::resident_columns_enabled`], when the index opens
    /// ([`Self::load_resident_store`]).
    pub fn resident_columns(&self) -> &ResidentColumns {
        &self.resident_columns
    }

    /// Read the small columns through `store`, the handle an open binds to
    /// the store every live index of the file shares
    /// ([`ResidentColumns::in_index_cache`]), so that the store loads once.
    pub fn with_resident_columns(mut self, store: ResidentColumns) -> Self {
        self.resident_columns = store;
        self
    }

    /// Set whether reads take the file's small columns from the resident
    /// store, resolved when the index opened. Only current blocked native
    /// storage supports resident columns.
    pub fn with_resident_columns_enabled(mut self, enabled: bool) -> Self {
        self.resident_columns_enabled = enabled && self.supports_rabit_planes();
        self
    }

    /// Whether reads take the file's small columns from the resident store,
    /// see [`RESIDENT_COLUMNS_ENV`], and fetch only the others from the file.
    /// `false` unless the index set it with
    /// [`Self::with_resident_columns_enabled`].
    pub fn resident_columns_enabled(&self) -> bool {
        self.resident_columns_enabled
    }

    /// Load the resident store through this storage's handle, admitted to
    /// the index cache the handle is bound to, unless it is
    /// loaded already: an index loads its store when it opens, so that no
    /// read loads it. The load's I/O is added to `io_stats`. Nothing to load
    /// unless [`Self::resident_columns_enabled`].
    pub async fn load_resident_store(&self, io_stats: Option<&IoStats>) -> Result<()> {
        if !self.resident_columns_enabled {
            return Ok(());
        }
        self.resident_columns
            .get_or_load(
                &self.reader,
                self.file_schema(),
                io_stats,
                ResidentLoadTrigger::Open,
            )
            .await
            .map(|_| ())
    }

    /// Bytes the resident store holds for this storage's file, loaded or
    /// not; see [`resident_columns_bytes`]. Zero for unsupported storage layouts.
    pub fn resident_columns_bytes(&self) -> u64 {
        if self.supports_rabit_planes() {
            resident_columns_bytes(&self.schema(), self.num_rows())
        } else {
            0
        }
    }

    /// The size of the resident store of this storage's file, loaded or
    /// not, and what an index cache charges for it. Unsupported storage
    /// layouts report zero. It reads nothing.
    pub fn resident_store_size(&self) -> Result<ResidentStoreSize> {
        let bytes = self.resident_columns_bytes();
        if bytes == 0 {
            return Ok(ResidentStoreSize::default());
        }
        Ok(ResidentStoreSize {
            bytes,
            charge: resident_store_charge(&self.reader)?,
        })
    }

    /// Ask the cache entries to hold `entry_columns`, resolved when the
    /// index opened ([`ENTRY_COLUMNS_ENV`]); see [`Self::entry_columns`].
    pub fn with_entry_columns(mut self, entry_columns: EntryColumns) -> Self {
        self.entry_columns = entry_columns;
        self
    }

    /// What the cache entries of this storage hold: [`EntryColumns::Codes`]
    /// when the index asked for it and reads take the small columns from
    /// the resident store ([`Self::resident_columns_enabled`]), which every
    /// read of a code-only entry needs; [`EntryColumns::All`] otherwise.
    pub fn entry_columns(&self) -> EntryColumns {
        self.entry_columns.resolve(self.resident_columns_enabled)
    }

    /// Attach the resident rows to the batches of whole partitions and
    /// planes that reads build and never cache as `resident_attach`; see
    /// [`Self::resident_attach`]. This lets tests compare both ownership modes.
    pub fn with_resident_attach(mut self, resident_attach: ResidentAttach) -> Self {
        self.resident_attach = resident_attach;
        self
    }

    /// How reads attach the resident rows to a batch of a whole partition
    /// or plane that is never cached: views of the store
    /// ([`ResidentAttach::Share`]) unless the index set
    /// [`ResidentAttach::Copy`] with [`Self::with_resident_attach`].
    /// Gathered rows, whole reads that become cache entries, and partitions
    /// streamed out of the index are always copied.
    pub fn resident_attach(&self) -> ResidentAttach {
        self.resident_attach
    }

    /// The cache key of plane `plane` of `partition` under this storage's
    /// entry columns.
    pub fn plane_key(&self, partition: usize, plane: u8) -> PlaneKey {
        PlaneKey {
            partition,
            plane,
            entry_columns: self.entry_columns(),
        }
    }

    /// The tier the index cache would serve plane `plane` of `partition`
    /// from, checked without reading the plane or counting as an access.
    /// [`CacheTier::Absent`] means a read goes to this storage's file, whose
    /// latency is [`Self::origin_latency`].
    pub async fn plane_tier(
        &self,
        partition: usize,
        plane: u8,
        cache: &WeakLanceCache,
    ) -> CacheTier {
        cache
            .peek_tier_with_key(&self.plane_key(partition, plane))
            .await
    }

    pub fn reader(&self) -> &FileReader {
        &self.reader
    }

    /// Stream rows `range` of the auxiliary file in batches of `batch_size`,
    /// every column named by [`Self::file_schema`].
    ///
    /// Reading through [`Self::reader`] directly yields the identity column
    /// under the file's own name, which a row-address-domain file spells
    /// `_rowaddr`; everything downstream of this storage looks for `_rowid`.
    pub async fn read_range_stream(
        &self,
        range: Range<usize>,
        batch_size: u32,
        batch_readahead: u32,
    ) -> Result<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        let projection = if self
            .file_schema
            .field(PART_ID_COLUMN)
            .is_some_and(|field| matches!(field.data_type(), arrow_schema::DataType::UInt32))
        {
            let columns: Vec<&str> = self
                .file_schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .filter(|name| *name != PART_ID_COLUMN)
                .collect();
            self.read_projection(&columns)?.0
        } else {
            self.whole_file_projection()
        };
        self.reader
            .read_stream_projected(
                ReadBatchParams::Range(range),
                batch_size,
                batch_readahead,
                projection,
                FilterExpression::no_filter(),
            )
            .await
    }

    pub fn ivf(&self) -> &IvfModel {
        &self.ivf
    }

    pub fn num_rows(&self) -> u64 {
        self.reader.num_rows()
    }

    /// Read the row-ID column in bounded batches, applying query-time fragment
    /// reuse translation. Unmapped rows are represented by null IDs.
    pub async fn row_id_batches(&self) -> Result<stream::BoxStream<'static, Result<UInt64Array>>> {
        let mut end = 0u64;
        for (partition, (&offset, &length)) in
            self.ivf.offsets.iter().zip(&self.ivf.lengths).enumerate()
        {
            if offset as u64 != end
                || u64::from(length) > self.reader.num_rows().saturating_sub(end)
            {
                return Err(Error::index(format!(
                    "IVF partition {partition} starts at {offset} with {length} rows, expected start {end} within {} storage rows",
                    self.reader.num_rows()
                )));
            }
            end += u64::from(length);
        }
        if end != self.reader.num_rows() {
            return Err(Error::index(format!(
                "IVF partitions cover {end} of {} storage rows",
                self.reader.num_rows()
            )));
        }
        let (projection, _) = self.read_projection(&[ROW_ID])?;
        let batches = self
            .reader
            .read_stream_projected(
                ReadBatchParams::RangeFull,
                8192,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await?;
        let batch_remapper = self.batch_remapper.clone();
        let legacy_remapper = self.frag_reuse_index.clone();
        Ok(batches
            .and_then(move |batch| {
                let batch_remapper = batch_remapper.clone();
                let legacy_remapper = legacy_remapper.clone();
                async move {
                    let ids = batch
                        .column_by_name(ROW_ID)
                        .and_then(|ids| ids.as_primitive_opt::<UInt64Type>())
                        .filter(|ids| ids.null_count() == 0)
                        .ok_or_else(|| {
                            Error::index("IVF storage requires non-null uint64 row IDs")
                        })?;
                    if let Some(remapper) = batch_remapper {
                        let ids = remap_row_ids_async(remapper.as_ref(), ids.values()).await?;
                        Ok(UInt64Array::from_iter(ids))
                    } else if let Some(remapper) = legacy_remapper {
                        Ok(UInt64Array::from_iter(
                            ids.values().iter().map(|&id| remapper.remap_row_id(id)),
                        ))
                    } else {
                        Ok(ids.clone())
                    }
                }
            })
            .boxed())
    }

    pub fn partition_size(&self, part_id: usize) -> usize {
        self.ivf.partition_size(part_id)
    }

    /// The quantizer this storage keeps, if its quantization retains one.
    /// Unlike [`Self::quantizer`], never builds one from the metadata.
    pub fn retained_quantizer(&self) -> Option<&Quantizer> {
        self.quantizer.as_ref()
    }

    pub fn quantizer(&self) -> Result<Quantizer> {
        match &self.quantizer {
            Some(quantizer) => Ok(quantizer.clone()),
            None => Q::from_metadata(self.metadata(), self.distance_type),
        }
    }

    pub fn metadata(&self) -> &Q::Metadata {
        &self.metadata
    }

    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    /// The file schema, including the metadata needed to construct its storage.
    pub fn schema(&self) -> SchemaRef {
        Arc::new(self.file_schema().as_ref().into())
    }

    /// The file's schema with its identity column renamed to [`ROW_ID`]; see
    /// [`file_identity_column`]. Everything this storage reads is projected
    /// through it, so the whole crate sees one name.
    pub fn file_schema(&self) -> &Arc<lance_core::datatypes::Schema> {
        &self.file_schema
    }

    /// Every column of the file, named by [`Self::file_schema`]. A read of
    /// the whole file goes through this instead of the reader's own default
    /// projection, which is named by the file.
    fn whole_file_projection(&self) -> ReaderProjection {
        lance_file::versions::reader_projection_from_whole_schema(
            self.file_schema(),
            self.reader.metadata().version(),
        )
    }

    /// Get the number of partitions in the storage.
    pub fn num_partitions(&self) -> usize {
        self.ivf.num_partitions()
    }

    /// Translate assembled rows without changing cached encoded columns.
    async fn remap_partition_batch(
        &self,
        batch: RecordBatch,
    ) -> Result<(RecordBatch, Option<Arc<dyn RowIdRemapper>>)> {
        if let Some(remapping) = &self.batch_remapper {
            lance_index_core::remapping::check_batch_remapping_entry()?;
            let row_id_idx = batch.schema().index_of(ROW_ID)?;
            let (batch, remapper) =
                remap_row_ids_preserving_layout_async(remapping.as_ref(), batch, row_id_idx)
                    .await?;
            Ok((batch, Some(remapper)))
        } else {
            Ok((batch, self.frag_reuse_index.clone()))
        }
    }

    /// Apply the storage's active row-ID remapper (`batch_remapper` from
    /// `V1Translate` or `frag_reuse_index`) directly to a row-major batch,
    /// dropping deleted tombstones and translating moved row addresses.
    #[doc(hidden)]
    pub async fn remap_row_major_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        if batch.num_rows() == 0 {
            return Ok(batch);
        }
        let (batch, remapper) = self.remap_partition_batch(batch).await?;
        let Some(remapper) = remapper else {
            return Ok(batch);
        };
        let row_id_idx = batch.schema().index_of(ROW_ID)?;
        remapper.remap_row_ids_record_batch(batch, row_id_idx)
    }

    /// Read only the remapped [`ROW_ID`] column of partition `part_id`,
    /// skipping vector/code columns from the storage file.
    ///
    /// When [`Self::resident_columns_enabled`] and the resident store holds
    /// [`ROW_ID`], rows are copied from the store without file I/O. Active
    /// row-ID remappers (`batch_remapper` or `frag_reuse_index`) are applied
    /// identically to [`Self::load_partition`].
    pub async fn read_partition_row_ids(
        &self,
        part_id: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        let num_partitions = self.num_partitions();
        if part_id >= num_partitions {
            return Err(Error::invalid_input(format!(
                "partition id {part_id} is out of range of {num_partitions} partitions"
            )));
        }
        let range = self.ivf.row_range(part_id);
        let (_, schema) = self.read_projection(&[ROW_ID])?;
        let batch = if range.is_empty() {
            RecordBatch::new_empty(schema)
        } else if let Some(store) = self.resident_store(&schema, io_stats).await? {
            let params = ReadBatchParams::Range(range.clone());
            let reader = self.file_reader(io_stats, None);
            self.read_with_resident_columns(store, schema, range, None, params, &reader)
                .await?
        } else {
            self.read_file_columns(range, &[ROW_ID], io_stats).await?
        };
        let batch = self.remap_row_major_batch(batch).await?;
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::schema(format!("column {ROW_ID} not found")))?;
        let validity_bytes = row_ids.nulls().map_or(0, |nulls| nulls.len().div_ceil(8));
        let logical_bytes = row_ids.len() * std::mem::size_of::<u64>() + validity_bytes;
        if row_ids.get_buffer_memory_size() > logical_bytes {
            return Ok(batch.shrink_to_fit()?);
        }
        Ok(batch)
    }

    /// The bytes [`Self::read_partition_row_ids`] loads and decodes.
    pub async fn estimate_partition_row_ids(&self, part_id: usize) -> Result<u64> {
        self.estimate_file_columns(part_id, &[ROW_ID]).await
    }

    /// Where each stored row of partition `part_id` sits in the storage
    /// [`Self::load_partition`] builds: `Some(position)` for a row the
    /// row-ID remapping keeps, `None` for one it drops. Surviving rows keep
    /// their stored order, as every quantizer storage keeps them.
    ///
    /// Reads only the row-ID column. Errors if the storage has no remapping,
    /// since no row is dropped then.
    pub async fn partition_row_positions(
        &self,
        part_id: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<Vec<Option<u32>>> {
        let batch = self
            .read_file_columns(self.ivf.row_range(part_id), &[ROW_ID], io_stats)
            .await?;
        let row_ids = batch
            .column_by_name(ROW_ID)
            .and_then(|ids| ids.as_primitive_opt::<UInt64Type>())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "partition {part_id} storage needs a uint64 {ROW_ID} column"
                ))
            })?;
        let is_kept: Vec<bool> = if let Some(remapper) = &self.batch_remapper {
            // Null addresses are dropped as tombstones by the batch remapping.
            let ids: Vec<u64> = row_ids
                .iter()
                .map(|id| id.unwrap_or(RowAddress::TOMBSTONE_ROW))
                .collect();
            remap_row_ids_async(remapper.as_ref(), &ids)
                .await?
                .into_iter()
                .map(|id| id.is_some_and(|id| id != RowAddress::TOMBSTONE_ROW))
                .collect()
        } else if let Some(remapper) = &self.frag_reuse_index {
            row_ids
                .iter()
                .map(|id| id.and_then(|id| remapper.remap_row_id(id)).is_some())
                .collect()
        } else {
            return Err(Error::internal(format!(
                "partition {part_id} storage has no row-ID remapping to drop rows"
            )));
        };
        let mut num_kept = 0u32;
        Ok(is_kept
            .into_iter()
            .map(|is_kept| {
                is_kept.then(|| {
                    let position = num_kept;
                    num_kept += 1;
                    position
                })
            })
            .collect())
    }

    /// Load a partition's quantization storage, optionally measuring the exact
    /// I/O it performs into `io_stats`.
    ///
    /// When `io_stats` is `Some`, the partition is read through a reader whose
    /// scheduler also records into the sink (a cheap clone that shares all
    /// cached metadata, so no file is re-opened).  When `None`, the normal
    /// uninstrumented reader is used.
    ///
    /// With [`Self::resident_columns_enabled`], only code columns are read
    /// from the file; row ids and factors come from the resident store.
    pub async fn load_partition(
        &self,
        part_id: usize,
        io_stats: Option<IoStats>,
    ) -> Result<Q::Storage> {
        let batch = self
            .read_partition_batch(part_id, io_stats.as_ref())
            .await?;
        self.storage_from_batch(batch).await
    }

    /// Load the quantization storage of each of `part_ids` (in that order),
    /// reading every partition's rows in one request whose byte ranges
    /// `planner` turns into reads (see
    /// [`lance_core::utils::request_planner`]), where
    /// [`Self::load_partition`] issues one request per partition.
    ///
    /// Each partition's rows are copied out of the shared read, so a cached
    /// partition does not keep the other partitions' rows alive. A storage
    /// that reads RaBitQ planes or keeps columns resident loads one partition
    /// at a time instead.
    pub async fn load_partitions(
        &self,
        part_ids: &[usize],
        planner: Arc<RequestPlanner>,
        io_stats: Option<IoStats>,
    ) -> Result<Vec<Q::Storage>> {
        let num_partitions = self.num_partitions();
        if let Some(part_id) = part_ids.iter().find(|&&part_id| part_id >= num_partitions) {
            return Err(Error::invalid_input(format!(
                "partition id {part_id} is out of range of {num_partitions} partitions"
            )));
        }
        let schema = self.schema();
        if self.supports_rabit_planes()
            || self
                .resident_store(&schema, io_stats.as_ref())
                .await?
                .is_some()
        {
            let mut storages = Vec::with_capacity(part_ids.len());
            for &part_id in part_ids {
                storages.push(self.load_partition(part_id, io_stats.clone()).await?);
            }
            return Ok(storages);
        }

        // Partitions occupy disjoint row ranges, so sorting them by start
        // gives the order the read returns their rows in.
        let mut row_ranges: Vec<Range<u64>> = part_ids
            .iter()
            .map(|&part_id| {
                let range = self.ivf.row_range(part_id);
                range.start as u64..range.end as u64
            })
            .filter(|range| !range.is_empty())
            .collect();
        row_ranges.sort_unstable_by_key(|range| range.start);
        row_ranges.dedup();
        let num_rows: u64 = row_ranges.iter().map(|range| range.end - range.start).sum();
        // The whole planned read is decoded at once, since its reads cover the
        // partitions together. Partitions are copied straight out of the
        // decoded batches, without first concatenating them, so the read's
        // rows are held at most twice.
        let batches = if row_ranges.is_empty() {
            Vec::new()
        } else {
            let reader = self
                .file_reader(io_stats.as_ref(), None)
                .with_request_planner(planner);
            reader
                .read_stream(
                    ReadBatchParams::Ranges(row_ranges.clone().into()),
                    u32::MAX,
                    1,
                    FilterExpression::no_filter(),
                )
                .await?
                .try_collect::<Vec<_>>()
                .await?
        };
        let rows_read: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if rows_read as u64 != num_rows {
            return Err(Error::internal(format!(
                "reading {} partitions returned {rows_read} rows, expected {num_rows}",
                row_ranges.len(),
            )));
        }
        let mut offsets = Vec::with_capacity(row_ranges.len());
        let mut offset = 0;
        for range in &row_ranges {
            offsets.push(offset);
            offset += (range.end - range.start) as usize;
        }

        let mut storages = Vec::with_capacity(part_ids.len());
        for &part_id in part_ids {
            let range = self.ivf.row_range(part_id);
            let batch = if range.is_empty() {
                RecordBatch::new_empty(schema.clone())
            } else {
                let position = row_ranges
                    .binary_search_by_key(&(range.start as u64), |range| range.start)
                    .map_err(|_| {
                        Error::internal(format!(
                            "partition {part_id} rows {range:?} are missing from the batched read"
                        ))
                    })?;
                exact_batch(
                    &schema,
                    &slice_rows(&batches, offsets[position], range.len()),
                    true,
                )?
            };
            storages.push(self.storage_from_batch(batch).await?);
        }
        Ok(storages)
    }

    /// A partition's storage from all of its rows, as [`Self::read_partition_batch`]
    /// returns them.
    async fn storage_from_batch(&self, batch: RecordBatch) -> Result<Q::Storage> {
        let batch = drop_legacy_part_id(batch)?;
        let (batch, remapper) = self.remap_partition_batch(batch).await?;
        match &self.quantizer {
            Some(quantizer) => Q::Storage::try_from_batch_with_quantizer(
                batch,
                quantizer,
                self.metadata(),
                self.distance_type,
                remapper,
            ),
            None => Q::Storage::try_from_batch_with_remapper(
                batch,
                self.metadata(),
                self.distance_type,
                remapper,
            ),
        }
    }

    /// Every row of partition `part_id` as [`Self::schema`]'s
    /// columns, read through a reader that also records into `io_stats`:
    /// what [`Self::load_partition`] builds the partition's storage from.
    pub async fn read_partition_batch(
        &self,
        part_id: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        let range = self.ivf.row_range(part_id);
        let schema = self.schema();
        Ok(if range.is_empty() {
            RecordBatch::new_empty(schema)
        } else if let Some(store) = self.resident_store(&schema, io_stats).await? {
            let params = ReadBatchParams::Range(range.clone());
            let reader = self.file_reader(io_stats, None);
            self.read_with_resident_columns(store, schema, range, None, params, &reader)
                .await?
        } else {
            let reader = self.file_reader(io_stats, None);
            // Projected rather than read whole, so the batch is named by
            // `file_schema` and not by the file's own identity column.
            let batches = reader
                .read_stream_projected(
                    ReadBatchParams::Range(range),
                    u32::MAX,
                    1,
                    self.whole_file_projection(),
                    FilterExpression::no_filter(),
                )
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            if self.supports_rabit_planes() {
                // Keep cache charges independent of excess decoder buffer capacity.
                exact_partition_batch(&schema, &batches)?
            } else {
                concat_batches(&schema, batches.iter())?
            }
        })
    }

    /// The file columns a native partition's code-only entry
    /// ([`PartitionCodes`]) holds, in the file's order: those the resident
    /// store does not keep: the codes.
    fn partition_code_columns(&self) -> Result<Vec<String>> {
        Ok(self
            .schema()
            .fields()
            .iter()
            .filter(|field| !is_resident(field))
            .map(|field| field.name().clone())
            .collect())
    }

    /// Project the partition's code columns from a column-layout file, excluding
    /// columns kept in the resident store.
    pub fn partition_codes_projection(&self) -> Result<ReaderProjection> {
        let columns = self.partition_code_columns()?;
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        lance_file::versions::reader_projection_from_column_names(
            self.reader.metadata().version(),
            self.file_schema(),
            &columns,
        )
    }

    /// The bytes [`Self::read_partition_codes`] loads and decodes.
    pub async fn estimate_partition_codes(&self, part_id: usize) -> Result<u64> {
        let columns = self.partition_code_columns()?;
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        self.estimate_file_columns(part_id, &columns).await
    }

    /// Estimate the encoded and decoded bytes for the columns
    /// [`Self::read_plane_entry`] reads under [`Self::entry_columns`].
    pub async fn estimate_plane(&self, part_id: usize, plane: u8) -> Result<u64> {
        self.rabit_plane_columns(plane)?;
        let columns = plane_entry_columns(plane, self.entry_columns());
        self.estimate_file_columns(part_id, &columns).await
    }

    async fn estimate_file_columns(&self, part_id: usize, columns: &[&str]) -> Result<u64> {
        let range = self.ivf.row_range(part_id);
        if range.is_empty() {
            return Ok(0);
        }
        let (projection, _) = self.read_projection(columns)?;
        let estimate = self
            .reader
            .estimate_read(&[range.start as u64..range.end as u64], Some(projection))
            .await?;
        Ok(estimate.total_bytes())
    }

    /// Read the code-only entry of native partition `part_id` from the file,
    /// through a reader that also records into `io_stats`: its code columns
    /// alone, which an object store serves in one request each.
    pub async fn read_partition_codes(
        &self,
        part_id: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<PartitionCodes> {
        let columns = self.partition_code_columns()?;
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        Ok(PartitionCodes(
            self.read_file_columns(self.ivf.row_range(part_id), &columns, io_stats)
                .await?,
        ))
    }

    /// The code-only entry of a native partition from `batches`, its rows of
    /// the [`Self::partition_codes_projection`] columns that a prewarm read
    /// of several partitions decoded: copied into buffers of its own, so the
    /// entry does not keep the whole read.
    pub fn partition_codes_from_batches(
        &self,
        batches: Vec<RecordBatch>,
    ) -> Result<PartitionCodes> {
        Ok(PartitionCodes(compact_prewarm_batches(batches)?))
    }

    /// The storage of native partition `part_id` built from `codes`, its
    /// code-only entry: the columns the resident store keeps are the store's
    /// rows, attached as `attach` says, the others the entry's, in the order
    /// a storage built from a read of the file holds them, so the storage is
    /// that one, bit for bit and byte for byte. A read's own storage takes
    /// [`Self::resident_attach`] (views of the store by default); one handed
    /// out of the index, which may outlive the index and its lease on the
    /// store, takes [`ResidentAttach::Copy`]. The storage is built for one
    /// read and never cached: views of the store must not reach the cache.
    /// The index loaded the store when it opened; a storage built outside an
    /// index open loads it on its first build, as a fallback, and adds the
    /// load's I/O to `load_stats`. Counted in `code_only_partition_builds`.
    pub async fn partition_from_codes(
        &self,
        part_id: usize,
        codes: &PartitionCodes,
        attach: ResidentAttach,
        load_stats: Option<&IoStats>,
    ) -> Result<Q::Storage> {
        let range = self.ivf.row_range(part_id);
        let entry = &codes.0;
        if entry.num_rows() != range.len() {
            return Err(Error::internal(format!(
                "code-only entry of partition {part_id} holds {} rows of its {}",
                entry.num_rows(),
                range.len()
            )));
        }
        // The entries of a file all hold the same columns, so the schema
        // built for the first one serves every other.
        let schema = self
            .attach_schemas
            .partition
            .get_or_init(|| self.schema())
            .clone();
        // As a read of no rows, which loads no store.
        let store = if range.is_empty() {
            None
        } else {
            let store = self.resident_store(&schema, load_stats).await?;
            Some(store.ok_or_else(|| {
                Error::internal(format!(
                    "the code-only entry of partition {part_id} needs the resident store"
                ))
            })?)
        };
        // The build alone, without a fallback load of the store.
        let started = Instant::now();
        let batch = match store {
            None => RecordBatch::new_empty(schema),
            Some(store) => store.attach(schema, Some(entry), ResidentRows::Range(range), attach)?,
        };
        let (batch, remapper) = self.remap_partition_batch(batch).await?;
        let storage = match &self.quantizer {
            Some(quantizer) => Q::Storage::try_from_batch_with_quantizer(
                batch,
                quantizer,
                self.metadata(),
                self.distance_type,
                remapper,
            )?,
            None => Q::Storage::try_from_batch_with_remapper(
                batch,
                self.metadata(),
                self.distance_type,
                remapper,
            )?,
        };
        let stats = scan_stats::counters();
        stats.code_only_partition_builds.incr();
        stats.code_only_partition_build_ns.add_elapsed(started);
        Ok(storage)
    }

    /// The storage of native partition `part_id` read through its code-only
    /// entry in `cache` ([`PartitionCodesKey`]), loaded from the file on a
    /// miss and admitted when `write_cache`, and whether the entry was a hit.
    /// Every read attaches the resident columns as `attach` says
    /// ([`Self::partition_from_codes`]); the index loaded them when it
    /// opened, so a hit reads nothing from the file. The entry holds the
    /// codes alone; the storage, which views the store's rows under
    /// [`ResidentAttach::Share`], is built for this read and never cached.
    pub fn is_remapped(&self) -> bool {
        self.batch_remapper.is_some() || self.frag_reuse_index.is_some()
    }

    pub fn partition_row_range(&self, part_id: usize) -> Range<usize> {
        self.ivf.row_range(part_id)
    }

    /// Load the cached code-only entry of native partition `part_id` without
    /// materializing a `RecordBatch` or attaching resident views.
    pub async fn load_partition_codes_cached(
        &self,
        part_id: usize,
        cache: &WeakLanceCache,
        write_cache: bool,
        io_stats: Option<IoStats>,
    ) -> Result<(Arc<PartitionCodes>, bool)> {
        let key = PartitionCodesKey { partition: part_id };
        if write_cache {
            cache
                .get_or_insert_with_key_hit(key, || async {
                    let codes = self
                        .read_partition_codes(part_id, io_stats.as_ref())
                        .await?;
                    debug_assert!(
                        !shares_resident_store(&codes.0),
                        "a code-only partition entry holds memory of a resident store"
                    );
                    Ok(codes)
                })
                .await
        } else if let Some(codes) = cache.get_with_key(&key).await {
            Ok((codes, true))
        } else {
            let codes = self
                .read_partition_codes(part_id, io_stats.as_ref())
                .await?;
            Ok((Arc::new(codes), false))
        }
    }

    /// Synchronous fast-path lookup for cached translated FRI row IDs.
    pub fn try_get_translated_row_ids_immediate(
        &self,
        part_id: usize,
    ) -> Option<Arc<TranslatedRowAddresses>> {
        let addresses = self
            .row_address_cache
            .as_ref()?
            .try_get_immediate_with_key(&TranslatedRowAddressesKey(part_id))?;
        scan_stats::counters().row_address_cache_hits.incr();
        Some(addresses)
    }

    /// Translate the resident `_rowid` values of partition `part_id` through
    /// the active FRI remapper, caching the translated array in
    /// `row_address_cache` so repeated hits never unpack or repack codes.
    /// Deleted rows are marked with [`RowAddress::TOMBSTONE_ROW`].
    pub async fn load_translated_row_ids(
        &self,
        part_id: usize,
        raw_row_ids: &[u64],
    ) -> Result<Option<Arc<TranslatedRowAddresses>>> {
        if self.batch_remapper.is_none() && self.frag_reuse_index.is_none() {
            return Ok(None);
        }
        let translate = || async {
            let started = Instant::now();
            let ids = if let Some(remapper) = &self.batch_remapper {
                remap_row_ids_async(remapper.as_ref(), raw_row_ids)
                    .await?
                    .into_iter()
                    .map(|id| id.unwrap_or(RowAddress::TOMBSTONE_ROW))
                    .collect::<Vec<_>>()
            } else if let Some(remapper) = &self.frag_reuse_index {
                let remapper = remapper.clone();
                let owned: Vec<u64> = raw_row_ids.to_vec();
                if owned.len() <= 4096 {
                    owned
                        .into_iter()
                        .map(|id| {
                            remapper
                                .remap_row_id(id)
                                .unwrap_or(RowAddress::TOMBSTONE_ROW)
                        })
                        .collect::<Vec<_>>()
                } else {
                    spawn_cpu(move || {
                        Ok::<_, Error>(
                            owned
                                .into_iter()
                                .map(|id| {
                                    remapper
                                        .remap_row_id(id)
                                        .unwrap_or(RowAddress::TOMBSTONE_ROW)
                                })
                                .collect::<Vec<_>>(),
                        )
                    })
                    .await?
                }
            } else {
                return Err(Error::internal("row address translation has no remapper"));
            };
            let stats = scan_stats::counters();
            stats.row_address_translation_rows.add(ids.len() as u64);
            stats.row_address_translation_ns.add_elapsed(started);
            Ok(TranslatedRowAddresses(UInt64Array::from(ids)))
        };
        let addresses = match &self.row_address_cache {
            Some(cache) => {
                let (addresses, hit) = cache
                    .get_or_insert_with_key_hit(TranslatedRowAddressesKey(part_id), translate)
                    .await?;
                if hit {
                    scan_stats::counters().row_address_cache_hits.incr();
                } else {
                    scan_stats::counters().row_address_cache_misses.incr();
                }
                addresses
            }
            None => Arc::new(translate().await?),
        };
        Ok(Some(addresses))
    }

    pub async fn load_partition_cached(
        &self,
        part_id: usize,
        cache: &WeakLanceCache,
        write_cache: bool,
        attach: ResidentAttach,
        io_stats: Option<IoStats>,
    ) -> Result<(Q::Storage, bool)> {
        let (codes, hit) = self
            .load_partition_codes_cached(part_id, cache, write_cache, io_stats.clone())
            .await?;
        let storage = self
            .partition_from_codes(part_id, &codes, attach, io_stats.as_ref())
            .await?;
        Ok((storage, hit))
    }

    /// Whether this file exposes the current RaBitQ sign/ex plane primitives.
    /// Historical native encodings and one-bit indices keep their ordinary
    /// partition reader; they are not adapted into the new scan path.
    pub fn supports_rabit_planes(&self) -> bool {
        let Ok(Quantizer::Rabit(rq)) = self.quantizer() else {
            return false;
        };
        let metadata = rq.metadata_ref();
        (2..=9).contains(&metadata.num_bits)
            && metadata.packed
            && metadata.query_estimator == RabitQueryEstimator::RawQuery
            && self
                .reader
                .schema()
                .field(RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_some()
            && self.file_schema().field(ERROR_FACTORS_COLUMN).is_some()
    }

    /// Project a real plane of this file, without inventing a native low plane.
    fn rabit_plane_columns(&self, plane: u8) -> Result<&'static [&'static str]> {
        if !self.supports_rabit_planes() {
            return Err(Error::invalid_input(
                "plane reads require current blocked native multi-bit RaBitQ storage",
            ));
        }
        let columns = plane_columns(plane);
        if columns.is_empty() {
            return Err(Error::invalid_input(format!(
                "native RaBitQ storage has no plane {plane}"
            )));
        }
        Ok(columns)
    }

    /// Read an entire native partition through its sign/ex entries.
    /// This is a storage primitive for explicitly installed scan strategies;
    /// ordinary native scans keep using the partition cache.
    pub async fn load_rabit_partition_planes(
        &self,
        part_id: usize,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<Q::Storage> {
        let after_sign = &RABIT_PARTITION_PLANES[1..];
        let load_plane = |plane| self.load_plane(part_id, plane, cache, io_stats.clone());
        let planes = if sequential_plane_loads()? || cache.plane_admission_gated() {
            // Admit the sign dependency first. The other reads can then
            // overlap without changing admission policy or assembled column order.
            let sign = load_plane(0).await?;
            let rest =
                futures::future::try_join_all(after_sign.iter().copied().map(load_plane)).await?;
            std::iter::once(sign).chain(rest).collect()
        } else {
            // Admission does not depend on the sign plane's residency, so a
            // missed partition reads its planes in one round trip.
            // `try_join_all` returns them in the order requested.
            futures::future::try_join_all(RABIT_PARTITION_PLANES.iter().copied().map(load_plane))
                .await?
        };
        self.partition_from_plane_batches(planes).await
    }

    /// Assemble a RaBitQ partition from entries in [`RABIT_PARTITION_PLANES`] order.
    ///
    /// Retaining the entries across admission lets the caller reuse them even
    /// after eviction. Code-only entries get their missing columns from the
    /// resident store.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index::vector::{bq::planes::PlaneBatch, quantizer::Quantization, storage::IvfQuantizationStorage};
    /// # async fn assemble<Q: Quantization>(storage: &IvfQuantizationStorage<Q>, part_id: usize,
    /// #     sign: Arc<PlaneBatch>, extra: Arc<PlaneBatch>) -> lance_core::Result<Q::Storage> {
    /// storage.rabit_partition_from_planes(part_id, &[sign, extra], None).await
    /// # }
    /// ```
    pub async fn rabit_partition_from_planes(
        &self,
        part_id: usize,
        entries: &[Arc<PlaneBatch>],
        io_stats: Option<&IoStats>,
    ) -> Result<Q::Storage> {
        if entries.len() != RABIT_PARTITION_PLANES.len() {
            return Err(Error::internal(format!(
                "partition {part_id} needs {} planes, got {}",
                RABIT_PARTITION_PLANES.len(),
                entries.len()
            )));
        }
        let mut planes = Vec::with_capacity(entries.len());
        for (plane, entry) in RABIT_PARTITION_PLANES.into_iter().zip(entries) {
            planes.push(
                self.attach_resident(part_id, plane, &entry.0, None, io_stats)
                    .await?,
            );
        }
        self.partition_from_plane_batches(planes).await
    }

    async fn partition_from_plane_batches(&self, planes: Vec<RecordBatch>) -> Result<Q::Storage> {
        let mut fields = Vec::new();
        let mut columns = Vec::new();
        for batch in planes {
            fields.extend(batch.schema().fields().iter().cloned());
            columns.extend(batch.columns().iter().cloned());
        }
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new_with_metadata(
                fields,
                self.schema().metadata().clone(),
            )),
            columns,
        )?;
        let (batch, remapper) = self.remap_partition_batch(batch).await?;
        Q::Storage::try_from_batch_with_remapper(
            batch,
            self.metadata(),
            self.distance_type,
            remapper,
        )
    }

    /// Whether this file exposes native sign/ex planes for candidate reads.
    /// Sign preparation translates row addresses without compacting deleted
    /// slots, so candidate offsets still address the original ex planes.
    pub fn supports_candidate_reads(&self) -> bool {
        self.supports_rabit_planes()
    }

    /// Load one whole plane entry of a RaBitQ partition, which holds the
    /// plane or, under [`EntryColumns::Codes`], its file columns alone (see
    /// [`Self::read_plane_entry`]); [`Self::load_plane`] attaches the
    /// resident columns.
    ///
    /// A backend that gates lower planes on their sign plane admits a lower
    /// plane only while the partition's sign plane is resident; otherwise the
    /// plane is read without admission, from the persistent entry or the
    /// origin file. Other backends admit every plane through their ordinary
    /// policy, as native partitions are.
    pub async fn load_plane_entry(
        &self,
        part_id: usize,
        plane: u8,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<Arc<PlaneBatch>> {
        let key = self.plane_key(part_id, plane);
        if !cache.plane_admission_gated() {
            return cache
                .get_or_insert_with_key(key, || async {
                    Ok(plane_cache_entry(
                        self.read_plane_entry(part_id, plane, io_stats.clone())
                            .await?,
                    ))
                })
                .await;
        }
        let sign_resident = plane == 0
            || cache
                .peek_resident_with_key(&self.plane_key(part_id, 0))
                .await;
        let batch = if sign_resident {
            cache
                .get_or_insert_with_key_hit(key, || async {
                    Ok(plane_cache_entry(
                        self.read_plane_entry(part_id, plane, io_stats.clone())
                            .await?,
                    ))
                })
                .await?
                .0
        } else if let Some(batch) = cache.get_without_promotion_with_key(&key).await {
            batch
        } else {
            // An oversized sign plane falls back to partition streaming; do
            // not admit smaller ex entries without their sign dependency.
            Arc::new(PlaneBatch(
                self.read_plane_entry(part_id, plane, io_stats.clone())
                    .await?,
            ))
        };
        Ok(batch)
    }

    /// One whole plane of a RaBitQ partition, read through the cache: its
    /// entry ([`Self::load_plane_entry`]) with the resident columns attached
    /// ([`Self::attach_resident`]), so the batch is the plane a read of the
    /// file returns whatever the entry holds.
    pub async fn load_plane(
        &self,
        part_id: usize,
        plane: u8,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<RecordBatch> {
        let entry = self
            .load_plane_entry(part_id, plane, cache, io_stats.clone())
            .await?;
        self.attach_resident(part_id, plane, &entry.0, None, io_stats.as_ref())
            .await
    }

    /// What the cache entry of plane `plane` of `part_id` holds, read from
    /// the file: the whole plane ([`Self::read_plane`]) or, under
    /// [`EntryColumns::Codes`], only its file columns
    /// (the plane's non-resident columns), with the sign codes packed. Every loader
    /// of a plane entry reads it here.
    pub async fn read_plane_entry(
        &self,
        part_id: usize,
        plane: u8,
        io_stats: Option<IoStats>,
    ) -> Result<RecordBatch> {
        self.read_plane_entry_with(part_id, plane, self.entry_columns(), io_stats)
            .await
    }

    /// What a cache entry of plane `plane` of `part_id` holding
    /// `entry_columns` holds, read from the file whatever this storage's own
    /// entries hold ([`Self::entry_columns`]); see [`Self::read_plane_entry`].
    pub async fn read_plane_entry_with(
        &self,
        part_id: usize,
        plane: u8,
        entry_columns: EntryColumns,
        io_stats: Option<IoStats>,
    ) -> Result<RecordBatch> {
        if entry_columns == EntryColumns::All {
            return self.read_plane(part_id, plane, None, io_stats).await;
        }
        let columns: Vec<_> = self
            .rabit_plane_columns(plane)?
            .iter()
            .copied()
            .filter(|name| super::bq::resident::is_file_column(name))
            .collect();
        self.read_file_columns(self.ivf.row_range(part_id), &columns, io_stats.as_ref())
            .await
    }

    /// Plane `plane`'s projection, including the file schema metadata.
    fn plane_schema(&self, plane: u8) -> Result<SchemaRef> {
        let build = || -> Result<SchemaRef> {
            let projection = lance_file::versions::reader_projection_from_column_names(
                self.reader.metadata().version(),
                self.file_schema(),
                self.rabit_plane_columns(plane)?,
            )?;
            Ok(Arc::new(arrow_schema::Schema::from(
                projection.schema.as_ref(),
            )))
        };
        let Some(slot) = self.attach_schemas.planes.get(usize::from(plane)) else {
            return build();
        };
        if let Some(schema) = slot.get() {
            return Ok(schema.clone());
        }
        let schema = build()?;
        Ok(slot.get_or_init(|| schema).clone())
    }

    /// Plane `plane` of partition `part_id` at the sorted partition offsets
    /// `rows` (every row when `None`), assembled from `entry`, a cache entry
    /// of the plane at those rows. A full entry is the plane. A code-only
    /// entry ([`EntryColumns::Codes`]) gets the resident store's rows at the
    /// rows' file offsets, in the plane's column order, so the batch is the
    /// one, bit for bit and byte for byte, that a read of the file returns
    /// (see [`Self::read_plane`]): a whole plane as [`Self::resident_attach`]
    /// says (views of the store by default), selected rows as copies. The
    /// batch is for this read alone and must never be cached, since a view
    /// keeps its store column's whole allocation alive. The index loaded the
    /// store when it opened; a storage built outside an index open loads it
    /// on its first attach, as a fallback, and adds the load's I/O to
    /// `load_stats`.
    pub async fn attach_resident(
        &self,
        part_id: usize,
        plane: u8,
        entry: &RecordBatch,
        rows: Option<&[u32]>,
        load_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        if self.entry_columns() == EntryColumns::All {
            // Row-addressable ex bodies omit schema metadata. Reads restore
            // it from the index file, as the origin projection does.
            return RecordBatch::try_new(self.plane_schema(plane)?, entry.columns().to_vec())
                .map_err(Into::into);
        }
        let range = self.ivf.row_range(part_id);
        let expected_rows = rows.map_or(range.len(), <[u32]>::len);
        if entry.num_rows() != expected_rows {
            return Err(Error::internal(format!(
                "code-only entry of partition {part_id} plane {plane} holds {} rows, the read needs {expected_rows}",
                entry.num_rows()
            )));
        }
        let schema = self.plane_schema(plane)?;
        if expected_rows == 0 {
            // As a read of no rows, which loads no store.
            return Ok(RecordBatch::new_empty(schema));
        }
        let Some(store) = self.resident_store(&schema, load_stats).await? else {
            // No resident columns need attaching for this projection.
            return Ok(entry.clone());
        };
        let file_rows = rows.map(|rows| partition_file_rows(range.start, rows));
        let rows = match &file_rows {
            Some(file_rows) => ResidentRows::Rows(file_rows),
            None => ResidentRows::Range(range),
        };
        store
            .attach(schema, Some(entry), rows, self.resident_attach)
            .map_err(|error| {
                Error::internal(format!(
                    "attaching the resident columns of partition {part_id} plane {plane}: {error}"
                ))
            })
    }

    /// Geometry of the physical ex planes available to a session scan.
    pub fn rabit_ex_layout(&self) -> Result<RabitExLayout> {
        if !self.supports_rabit_planes() {
            return Err(Error::invalid_input(
                "native ex-plane layout requires current blocked multi-bit RaBitQ storage",
            ));
        }
        let Quantizer::Rabit(rq) = self.quantizer()? else {
            return Err(Error::invalid_input(
                "ex-plane layout requires RaBitQ storage",
            ));
        };
        let metadata = rq.metadata_ref();
        let rotated_dim = metadata.rotated_dim();
        let factors = if self.entry_columns() == EntryColumns::All {
            EX_PLANE_FACTOR_BYTES
        } else {
            0
        };
        Ok(RabitExLayout::Native {
            rotated_dim,
            num_bits: metadata.num_bits,
            row_bytes: blocked_ex_code_bytes(rotated_dim, metadata.num_bits - 1) + factors,
        })
    }

    /// Stage-1 storage of the lazy full-precision scan: the partition's sign
    /// plane alone, loaded (and admitted) like the eager load's sign plane.
    /// Addresses are translated in a private view without changing physical
    /// row positions or cached columns. Deleted rows retain their slots with
    /// [`RowAddress::TOMBSTONE_ROW`]; the scan must exclude them before scoring.
    pub async fn load_sign_stage(
        &self,
        part_id: usize,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<Q::Storage> {
        if !self.supports_candidate_reads() {
            return Err(Error::invalid_input(
                "sign preparation requires current native RaBitQ sign/ex planes",
            ));
        }
        let sign = self.load_plane(part_id, 0, cache, io_stats).await?;
        let sign = if self.batch_remapper.is_some() || self.frag_reuse_index.is_some() {
            let row_id_idx = sign.schema().index_of(ROW_ID)?;
            let row_ids = sign
                .column(row_id_idx)
                .as_primitive_opt::<UInt64Type>()
                .filter(|ids| ids.null_count() == 0)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "sign preparation requires non-null uint64 column {ROW_ID}"
                    ))
                })?;
            let translate = || async {
                let started = Instant::now();
                let ids = if let Some(remapper) = &self.batch_remapper {
                    remap_row_ids_async(remapper.as_ref(), row_ids.values())
                        .await?
                        .into_iter()
                        .map(|id| id.unwrap_or(RowAddress::TOMBSTONE_ROW))
                        .collect::<Vec<_>>()
                } else if let Some(remapper) = &self.frag_reuse_index {
                    let remapper = remapper.clone();
                    let row_ids = row_ids.clone();
                    spawn_cpu(move || {
                        Ok::<_, Error>(
                            row_ids
                                .values()
                                .iter()
                                .map(|&id| {
                                    remapper
                                        .remap_row_id(id)
                                        .unwrap_or(RowAddress::TOMBSTONE_ROW)
                                })
                                .collect::<Vec<_>>(),
                        )
                    })
                    .await?
                } else {
                    return Err(Error::internal(
                        "candidate address translation has no remapper",
                    ));
                };
                // Own precisely this partition's addresses. An identity map
                // must not pin a slice of the whole resident file store.
                let stats = scan_stats::counters();
                stats.row_address_translation_rows.add(ids.len() as u64);
                stats.row_address_translation_ns.add_elapsed(started);
                Ok(TranslatedRowAddresses(UInt64Array::from(ids)))
            };
            let addresses = match &self.row_address_cache {
                Some(cache) => {
                    let (addresses, hit) = cache
                        .get_or_insert_with_key_hit(TranslatedRowAddressesKey(part_id), translate)
                        .await?;
                    if hit {
                        scan_stats::counters().row_address_cache_hits.incr();
                    } else {
                        scan_stats::counters().row_address_cache_misses.incr();
                    }
                    addresses
                }
                None => Arc::new(translate().await?),
            };
            sign.replace_column_by_name(ROW_ID, Arc::new(addresses.0.clone()))?
        } else {
            sign
        };
        Q::Storage::try_from_sign_plane_for_full(sign, self.metadata(), self.distance_type)
    }

    /// Gather full-precision ex rows from the index's actual physical planes.
    /// Native storage consumes only slot 0 of `plan`; RaBitQ storage preserves
    /// the requested ex rows. Empty gathers perform no I/O.
    #[allow(clippy::too_many_arguments)]
    pub async fn gather_rabit_ex_rows(
        &self,
        part_id: usize,
        rows: &[u32],
        plan: GatherPlan,
        coalesce_gap: Option<u64>,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<GatheredRabitEx> {
        self.rabit_ex_layout()?;
        let partition_rows = self.partition_size(part_id);
        if rows.windows(2).any(|pair| pair[0] >= pair[1])
            || rows
                .last()
                .is_some_and(|&row| row as usize >= partition_rows)
        {
            return Err(Error::invalid_input(format!(
                "gathered offsets of partition {part_id} must be sorted, unique and below its {partition_rows} rows"
            )));
        }
        if rows.is_empty() {
            return Ok(GatheredRabitEx::Native {
                batch: self.read_plane(part_id, 1, Some(Vec::new()), None).await?,
                index: ExIndex::Compact,
                source: None,
                origin_row_reads: 0,
            });
        }
        let fetched = self
            .fetch_ex_plane(
                part_id,
                1,
                rows,
                plan.planes[0],
                plan.origin_whole[0],
                coalesce_gap,
                cache,
                io_stats,
            )
            .await?;
        Ok(GatheredRabitEx::Native {
            batch: fetched.batch,
            index: if fetched.source == PlaneSource::Sparse {
                ExIndex::Compact
            } else {
                ExIndex::Identity
            },
            source: Some(fetched.source),
            origin_row_reads: usize::from(fetched.from_origin),
        })
    }

    /// Fetch one ex plane from `source`; `origin_whole` is the plan's
    /// [`GatherPlan::origin_whole`] for the plane.
    #[allow(clippy::too_many_arguments)]
    async fn fetch_ex_plane(
        &self,
        part_id: usize,
        plane: u8,
        rows: &[u32],
        source: PlaneSource,
        origin_whole: bool,
        coalesce_gap: Option<u64>,
        cache: &WeakLanceCache,
        io_stats: Option<IoStats>,
    ) -> Result<FetchedPlane> {
        let stats = scan_stats::counters();
        let started = Instant::now();
        let key = self.plane_key(part_id, plane);
        if source == PlaneSource::Resident
            && let Some(entry) = cache.get_resident_with_key(&key).await
        {
            let batch = self
                .attach_resident(part_id, plane, &entry.0, None, io_stats.as_ref())
                .await?;
            stats.fetch_resident_ns.add_elapsed(started);
            return Ok(FetchedPlane {
                batch,
                source: PlaneSource::Resident,
                from_origin: false,
            });
        }
        if source == PlaneSource::Sparse {
            let persisted = cache.get_rows_with_key(&key, rows).await;
            if persisted.is_some() || !origin_whole || cache.plane_admission_gated() {
                let (batch, from_origin) = match persisted {
                    Some(entry) => (
                        self.attach_resident(
                            part_id,
                            plane,
                            &entry.0,
                            Some(rows),
                            io_stats.as_ref(),
                        )
                        .await?,
                        false,
                    ),
                    // An origin read returns every column of the plane.
                    None => (
                        self.read_origin_rows(
                            part_id,
                            plane,
                            rows,
                            coalesce_gap,
                            io_stats.as_ref(),
                        )
                        .await?,
                        true,
                    ),
                };
                if batch.num_rows() != rows.len() {
                    return Err(Error::internal(format!(
                        "sparse gather of partition {part_id} plane {plane} returned {} rows for {} offsets",
                        batch.num_rows(),
                        rows.len()
                    )));
                }
                stats.fetch_sparse_ns.add_elapsed(started);
                return Ok(FetchedPlane {
                    batch,
                    source: PlaneSource::Sparse,
                    from_origin,
                });
            }
            // Too many origin row runs: load the whole plane instead, which
            // this backend admits like the eager load, so later queries find
            // it cached.
            stats.origin_whole_fallbacks.incr();
        }
        let batch = self.load_plane(part_id, plane, cache, io_stats).await?;
        stats.fetch_whole_ns.add_elapsed(started);
        Ok(FetchedPlane {
            batch,
            source: PlaneSource::Whole,
            from_origin: false,
        })
    }

    /// Read only selected rows of a plane; sorted indices are coalesced by the reader.
    /// With [`Self::resident_columns_enabled`], only the plane's code (or
    /// code) column is read from the file.
    pub async fn read_plane(
        &self,
        part_id: usize,
        plane: u8,
        rows: Option<Vec<u32>>,
        io_stats: Option<IoStats>,
    ) -> Result<RecordBatch> {
        self.read_plane_with_coalesce_gap(part_id, plane, rows, io_stats, None)
            .await
    }

    /// [`Self::read_plane`], reading the file through
    /// [`FileReader::with_coalesce_gap`] when `coalesce_gap` is set: the
    /// ranges of the selected rows that are at most that many bytes apart
    /// share one request, instead of those within the object store's block
    /// size. The batch is the same for every gap; only the requests and the
    /// bytes read differ.
    pub async fn read_plane_with_coalesce_gap(
        &self,
        part_id: usize,
        plane: u8,
        rows: Option<Vec<u32>>,
        io_stats: Option<IoStats>,
        coalesce_gap: Option<u64>,
    ) -> Result<RecordBatch> {
        self.read_plane_with_stats(
            part_id,
            plane,
            rows,
            coalesce_gap,
            io_stats.as_ref(),
            io_stats.as_ref(),
        )
        .await
    }

    /// Read the sorted partition offsets `rows` of ex plane `plane` from the
    /// origin file for a sparse gather, merging row runs within `config`'s
    /// origin gap for the index's origin, and count the read's requests and
    /// bytes after coalescing and the rows it gathers. A first-use load of the
    /// resident store that the read starts is not counted; its I/O, like the
    /// read's, is added to `io_stats`.
    async fn read_origin_rows(
        &self,
        part_id: usize,
        plane: u8,
        rows: &[u32],
        coalesce_gap: Option<u64>,
        io_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        let origin = match io_stats {
            Some(io_stats) => IoStats::with_recorder(io_stats.recorder()),
            None => IoStats::new(),
        };
        let batch = self
            .read_plane_with_stats(
                part_id,
                plane,
                Some(rows.to_vec()),
                coalesce_gap,
                Some(&origin),
                io_stats,
            )
            .await;
        let read = origin.snapshot();
        let stats = scan_stats::counters();
        stats.origin_sparse_requests.add(read.iops);
        stats.origin_sparse_bytes.add(read.bytes_read);
        stats.origin_sparse_rows.add(rows.len() as u64);
        batch
    }

    /// [`Self::read_plane_with_coalesce_gap`], recording the plane's reads
    /// from the file into `read_stats` and a first-use load of the resident
    /// store into `load_stats`, so that a caller can count them apart.
    async fn read_plane_with_stats(
        &self,
        part_id: usize,
        plane: u8,
        rows: Option<Vec<u32>>,
        coalesce_gap: Option<u64>,
        read_stats: Option<&IoStats>,
        load_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        let columns = self.rabit_plane_columns(plane)?;
        let (projection, schema) = self.read_projection(columns)?;
        let range = self.ivf.row_range(part_id);
        if range.is_empty() || rows.as_ref().is_some_and(Vec::is_empty) {
            return Ok(RecordBatch::new_empty(schema));
        }
        let params = if let Some(rows) = &rows {
            let mut ranges: Vec<std::ops::Range<u64>> = Vec::new();
            for &row in rows {
                if row as usize >= range.len() {
                    return Err(Error::invalid_input(
                        "candidate offset exceeds partition length",
                    ));
                }
                let start = range.start as u64 + u64::from(row);
                if let Some(last) = ranges.last_mut()
                    && last.end == start
                {
                    last.end += 1;
                } else {
                    ranges.push(start..start + 1);
                }
            }
            ReadBatchParams::Ranges(ranges.into())
        } else {
            ReadBatchParams::Range(range.clone())
        };
        let reader = self.file_reader(read_stats, coalesce_gap);
        if let Some(store) = self.resident_store(&schema, load_stats).await? {
            return self
                .read_with_resident_columns(store, schema, range, rows.as_deref(), params, &reader)
                .await;
        }
        self.read_projected(&reader, params, projection, &schema, rows.is_none())
            .await
    }

    /// Project file columns and retain the schema metadata for the returned batch.
    fn read_projection(&self, columns: &[&str]) -> Result<(ReaderProjection, SchemaRef)> {
        let projection = lance_file::versions::reader_projection_from_column_names(
            self.reader.metadata().version(),
            self.file_schema(),
            columns,
        )?;
        let schema = Arc::new(arrow_schema::Schema::from(projection.schema.as_ref()));
        Ok((projection, schema))
    }

    /// Read `projection` ([`Self::read_projection`]) at `params` through
    /// `reader` into one batch of `schema`. A whole-partition read, which
    /// cache entries hold, returns buffers of exactly its values; a read
    /// of selected rows keeps the decoder's buffers.
    async fn read_projected(
        &self,
        reader: &FileReader,
        params: ReadBatchParams,
        projection: ReaderProjection,
        schema: &SchemaRef,
        whole: bool,
    ) -> Result<RecordBatch> {
        let batches = reader
            .read_stream_projected(
                params,
                u32::MAX,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        if whole {
            exact_partition_batch(schema, &batches)
        } else {
            concat_batches(schema, batches.iter()).map_err(Into::into)
        }
    }

    /// This storage's file reader, also recording its I/O into `io_stats`,
    /// and merging requested ranges at most `coalesce_gap` bytes apart
    /// instead of those within the object store's block size.
    fn file_reader(
        &self,
        io_stats: Option<&IoStats>,
        coalesce_gap: Option<u64>,
    ) -> Cow<'_, FileReader> {
        let reader = match io_stats {
            Some(stats) => Cow::Owned(self.reader.with_io_stats(stats.recorder())),
            None => Cow::Borrowed(&self.reader),
        };
        match coalesce_gap {
            Some(gap) => Cow::Owned(reader.with_coalesce_gap(gap)),
            None => reader,
        }
    }

    /// The resident store, when [`Self::resident_columns_enabled`] and it
    /// keeps some of `schema`'s columns. The index loaded it when it opened
    /// ([`Self::load_resident_store`]); a read loads it only as a fallback,
    /// for a storage built outside an index open, which counts
    /// `resident_columns_read_loads` and adds the load's I/O to that read's
    /// `io_stats`.
    async fn resident_store(
        &self,
        schema: &arrow_schema::Schema,
        io_stats: Option<&IoStats>,
    ) -> Result<Option<&ResidentColumnStore>> {
        let reads_resident = schema.fields().iter().any(|field| is_resident(field));
        if !self.resident_columns_enabled || !reads_resident {
            return Ok(None);
        }
        self.resident_columns
            .get_or_load(
                &self.reader,
                self.file_schema(),
                io_stats,
                ResidentLoadTrigger::Read,
            )
            .await
            .map(Some)
    }

    /// Read `schema`'s columns at the file rows `range` of a partition,
    /// either every row or the sorted partition offsets `rows`, as `params`
    /// selects them. Columns `store` keeps are copies of its rows, and only
    /// the others are read from the file, through `reader`, so the batch is
    /// the one a read of every column from the file returns. Whole reads
    /// become cache entries (plane entries holding every column, and
    /// partition entries), so they copy too: a view of the store would keep
    /// its whole column alive from the cache.
    async fn read_with_resident_columns(
        &self,
        store: &ResidentColumnStore,
        schema: SchemaRef,
        range: std::ops::Range<usize>,
        rows: Option<&[u32]>,
        params: ReadBatchParams,
        reader: &FileReader,
    ) -> Result<RecordBatch> {
        if range.end as u64 > store.num_rows() {
            return Err(Error::invalid_input(format!(
                "partition rows {range:?} exceed the {} rows of the storage file",
                store.num_rows()
            )));
        }
        let file_columns: Vec<&str> = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .filter(|name| store.column(name).is_none())
            .collect();
        let file_batch = if file_columns.is_empty() {
            None
        } else {
            let projection = lance_file::versions::reader_projection_from_column_names(
                self.reader.metadata().version(),
                self.file_schema(),
                &file_columns,
            )?;
            let file_schema = Arc::new(arrow_schema::Schema::from(projection.schema.as_ref()));
            let batches = reader
                .read_stream_projected(
                    params,
                    u32::MAX,
                    1,
                    projection,
                    FilterExpression::no_filter(),
                )
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            Some(if rows.is_none() {
                // A whole read, which entries hold: see `read_projected`.
                exact_partition_batch(&file_schema, &batches)?
            } else {
                concat_batches(&file_schema, batches.iter())?
            })
        };
        let file_rows = rows.map(|rows| partition_file_rows(range.start, rows));
        let rows = match &file_rows {
            Some(file_rows) => ResidentRows::Rows(file_rows),
            None => ResidentRows::Range(range),
        };
        // Always copied: a whole read becomes a plane entry or a partition
        // entry (`IVFPartitionKey`), which must not hold views of the store.
        store.attach(schema, file_batch.as_ref(), rows, ResidentAttach::Copy)
    }

    /// `columns` of the file at every row of the partition rows `range`,
    /// read through a reader that also records into `io_stats`: what a
    /// code-only entry holds before its codes are normalized.
    async fn read_file_columns(
        &self,
        range: std::ops::Range<usize>,
        columns: &[&str],
        io_stats: Option<&IoStats>,
    ) -> Result<RecordBatch> {
        let (projection, schema) = self.read_projection(columns)?;
        if range.is_empty() {
            return Ok(RecordBatch::new_empty(schema));
        }
        let reader = self.file_reader(io_stats, None);
        self.read_projected(
            &reader,
            ReadBatchParams::Range(range),
            projection,
            &schema,
            true,
        )
        .await
    }

    /// Read only `columns` of the given rows; the batch keeps file schema order.
    async fn read_vector_columns(
        &self,
        params: ReadBatchParams,
        columns: &[&str],
    ) -> Result<RecordBatch> {
        let projection = lance_file::versions::reader_projection_from_column_names(
            self.reader.version(),
            self.file_schema(),
            columns,
        )?;
        let schema = Arc::new(projection.schema.as_ref().into());
        let batches = self
            .reader
            .read_stream_projected(
                params,
                u32::MAX,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        Ok(concat_batches(&schema, batches.iter())?)
    }

    async fn read_vector_range(&self, range: std::ops::Range<usize>) -> Result<RecordBatch> {
        // Projected rather than read whole, so the batch is named by
        // `file_schema` and not by the file's own identity column.
        let batches = self
            .reader
            .read_stream_projected(
                ReadBatchParams::Range(range),
                u32::MAX,
                1,
                self.whole_file_projection(),
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        let schema = Arc::new(self.file_schema().as_ref().into());
        Ok(concat_batches(&schema, batches.iter())?)
    }

    /// Stage a partition's codes once for native pair scoring, in storage order.
    ///
    /// `batch_size` is a maximum; wide staged rows use smaller power-of-two
    /// batches targeting 16 MiB, with a minimum packed group of 32 rows.
    /// Partitions whose staged size exceeds `memory_limit` are written to
    /// `spill_store` one batch at a time. Row IDs are remapped during staging.
    pub async fn prepare_pairwise_partition(
        &self,
        partition_id: usize,
        batch_size: usize,
        memory_limit: usize,
        centroid: ArrayRef,
        spill_store: &dyn SpillStore,
    ) -> Result<PairwisePartition> {
        if batch_size == 0 || !batch_size.is_multiple_of(32) {
            return Err(Error::invalid_input(format!(
                "pairwise batch_size={batch_size} must be a positive multiple of 32"
            )));
        }
        if partition_id >= self.num_partitions() {
            return Err(Error::invalid_input(format!(
                "partition_id={partition_id} out of range 0..{}",
                self.num_partitions()
            )));
        }
        let num_rows = self.partition_size(partition_id);
        let quantizer = self.quantizer()?;
        let scorer = {
            let quantizer = quantizer.clone();
            let metric = self.distance_type;
            let schema = self.schema();
            Arc::new(
                spawn_cpu(move || PairwiseScorer::new(&quantizer, centroid, metric, &schema))
                    .await?,
            )
        };
        let row_bytes = scorer.row_bytes();
        let rows = PAIRWISE_VECTOR_BATCH_BYTES / row_bytes;
        let batch_size = if rows < batch_size {
            1usize << rows.max(32).ilog2()
        } else {
            batch_size
        };
        let fits = row_bytes
            .checked_mul(num_rows)
            .and_then(|bytes| bytes.checked_add(4096))
            .is_some_and(|bytes| bytes <= memory_limit);
        let encoded = if num_rows == 0 {
            EncodedPartition::Memory(Vec::new())
        } else if fits {
            let source = self
                .read_pairwise_codes(partition_id, 0..num_rows, &quantizer)
                .await?;
            let (source, remapper) = self.remap_partition_batch(source).await?;
            EncodedPartition::Memory(
                stage_pairwise_batches(scorer.clone(), source, batch_size, remapper)
                    .try_collect()
                    .await?,
            )
        } else {
            let mut writer = PairwiseSpillWriter::new(spill_store).await?;
            // Align source reads to whole vector batches so each spill range
            // still corresponds to exactly one staged batch during replay.
            let read_batch_size = PAIRWISE_READ_BATCH_SIZE.div_ceil(batch_size) * batch_size;
            for start in (0..num_rows).step_by(read_batch_size) {
                let end = start.saturating_add(read_batch_size).min(num_rows);
                let source = self
                    .read_pairwise_codes(partition_id, start..end, &quantizer)
                    .await?;
                let (source, remapper) = self.remap_partition_batch(source).await?;
                let mut batches =
                    stage_pairwise_batches(scorer.clone(), source, batch_size, remapper);
                while let Some(batch) = batches.try_next().await? {
                    writer.write(batch).await?;
                }
            }
            EncodedPartition::Spilled(writer.finish().await?)
        };
        Ok(PairwisePartition {
            encoded,
            scorer,
            batch_size,
            num_rows,
        })
    }

    /// Read a row range of a partition's index file. PQ codes are returned
    /// column-major over the range (the on-disk transposed layout), which the
    /// PQ scorer stages without transposing.
    async fn read_pairwise_codes(
        &self,
        partition_id: usize,
        range: std::ops::Range<usize>,
        quantizer: &Quantizer,
    ) -> Result<RecordBatch> {
        if partition_id >= self.num_partitions() {
            return Err(Error::invalid_input(format!(
                "partition_id={partition_id} out of range 0..{}",
                self.num_partitions()
            )));
        }
        let partition = self.ivf.row_range(partition_id);
        if range.start > range.end || range.end > partition.len() || range.is_empty() {
            return Err(Error::invalid_input(format!(
                "vector range {range:?} outside partition {partition_id} of size {}",
                partition.len()
            )));
        }
        let start = range.start;
        let rows = partition.start + start..partition.start + range.end;
        let column = quantizer.column();
        let transposed_pq =
            matches!(quantizer, Quantizer::Product(_)) && self.metadata.is_transposed();
        if !transposed_pq || range.len() == partition.len() {
            let batch = self.read_vector_range(rows).await?;
            if !matches!(quantizer, Quantizer::Product(_)) || transposed_pq {
                // Non-PQ codes are row-major, and a whole partition's
                // flattened transposed PQ rows are already column-major.
                return Ok(batch);
            }
            return spawn_cpu(move || {
                let codes = batch
                    .column_by_name(column)
                    .and_then(|codes| codes.as_fixed_size_list_opt())
                    .ok_or_else(|| Error::invalid_input(format!("missing {column}")))?;
                let code_bytes = codes.value_length() as usize;
                let values = codes
                    .values()
                    .as_primitive_opt::<UInt8Type>()
                    .ok_or_else(|| Error::invalid_input(format!("{column} must hold u8 codes")))?;
                let values = super::pq::storage::transpose(values, batch.num_rows(), code_bytes);
                let codes = FixedSizeListArray::try_new_from_values(values, code_bytes as i32)?;
                Ok(batch.replace_column_by_name(column, Arc::new(codes))?)
            })
            .await;
        }
        let schema = arrow_schema::Schema::from(self.file_schema().as_ref());
        let code_index = schema.index_of(column)?;
        let code_nullable = schema.field(code_index).is_nullable();
        let code_bytes = match schema.field(code_index).data_type() {
            arrow_schema::DataType::FixedSizeList(_, size) => *size as usize,
            other => {
                return Err(Error::invalid_input(format!(
                    "{column} must be a fixed-size list, got {other}"
                )));
            }
        };
        // The file rows at this range hold unrelated code bytes, so read only
        // the other columns (row IDs) there.
        let other_columns = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .filter(|name| *name != column)
            .collect::<Vec<_>>();
        let batch = self
            .read_vector_columns(ReadBatchParams::Range(rows), &other_columns)
            .await?;
        // The flattened column-major matrix spans the whole partition: each
        // code byte's values for this range are one contiguous span. Coalesce
        // the file rows holding all spans into a single ranged read.
        let spans = (0..code_bytes)
            .map(|byte| {
                let first = byte * partition.len() + start;
                first..first + range.len()
            })
            .collect::<Vec<_>>();
        let mut row_ranges: Vec<std::ops::Range<usize>> = Vec::new();
        let mut span_ranges = Vec::with_capacity(spans.len());
        for span in &spans {
            let rows = span.start / code_bytes..span.end.div_ceil(code_bytes);
            match row_ranges.last_mut() {
                Some(last) if last.end >= rows.start => last.end = last.end.max(rows.end),
                _ => row_ranges.push(rows),
            }
            span_ranges.push(row_ranges.len() - 1);
        }
        let encoded = self
            .read_vector_columns(
                ReadBatchParams::Ranges(
                    row_ranges
                        .iter()
                        .map(|rows| {
                            (partition.start + rows.start) as u64
                                ..(partition.start + rows.end) as u64
                        })
                        .collect::<Vec<_>>()
                        .into(),
                ),
                &[column],
            )
            .await?;
        spawn_cpu(move || {
            let values = list_values::<UInt8Type>(&encoded, column)?;
            let mut range_offsets = Vec::with_capacity(row_ranges.len());
            let mut offset = 0;
            for rows in &row_ranges {
                range_offsets.push(offset);
                offset += rows.len();
            }
            let mut codes = Vec::with_capacity(spans.len() * range.len());
            for (span, index) in spans.into_iter().zip(span_ranges) {
                let row = range_offsets[index] + span.start / code_bytes - row_ranges[index].start;
                let first = row * code_bytes + span.start % code_bytes;
                codes.extend_from_slice(&values[first..first + span.len()]);
            }
            let codes = FixedSizeListArray::try_new_from_values(
                UInt8Array::from(codes),
                code_bytes as i32,
            )?;
            let field = arrow_schema::Field::new(column, codes.data_type().clone(), code_nullable);
            Ok(batch.try_with_column_at(code_index, field, Arc::new(codes))?)
        })
        .await
    }

    /// Materialize a compact partition for the parallel prewarm path.
    ///
    /// The input may be a slice of a larger contiguous read. Deep-copying its
    /// visible rows before constructing storage prevents a cached partition
    /// from retaining the entire prewarm window's Arrow buffers.
    #[doc(hidden)]
    pub async fn materialize_partition_for_prewarm(
        &self,
        batches: Vec<RecordBatch>,
    ) -> Result<Q::Storage>
    where
        Q::Metadata: 'static,
        Q::Storage: 'static,
    {
        let metadata = self.metadata.clone();
        let distance_type = self.distance_type;
        let quantizer = self.quantizer.clone();
        if let Some(remapping) = &self.batch_remapper {
            // Tagged asynchronous path.
            lance_index_core::remapping::check_batch_remapping_entry()?;
            let batch = spawn_prewarm_materialization(move || {
                drop_legacy_part_id(compact_prewarm_batches(batches)?)
            })
            .await?;
            let row_id_idx = batch.schema().index_of(ROW_ID)?;
            // Row-map IO must finish outside the CPU-only materialization pool.
            let (batch, remapper) =
                remap_row_ids_preserving_layout_async(remapping.as_ref(), batch, row_id_idx)
                    .await?;
            let quantizer = quantizer.clone();
            return spawn_prewarm_materialization(move || match &quantizer {
                Some(quantizer) => Q::Storage::try_from_batch_with_quantizer(
                    batch,
                    quantizer,
                    &metadata,
                    distance_type,
                    Some(remapper),
                ),
                None => Q::Storage::try_from_batch_with_remapper(
                    batch,
                    &metadata,
                    distance_type,
                    Some(remapper),
                ),
            })
            .await;
        }
        // Legacy synchronous remapping path.
        let frag_reuse_index = self.frag_reuse_index.clone();
        spawn_prewarm_materialization(move || {
            let batch = drop_legacy_part_id(compact_prewarm_batches(batches)?)?;
            match &quantizer {
                Some(quantizer) => Q::Storage::try_from_batch_with_quantizer(
                    batch,
                    quantizer,
                    &metadata,
                    distance_type,
                    frag_reuse_index,
                ),
                None => Q::Storage::try_from_batch_with_remapper(
                    batch,
                    &metadata,
                    distance_type,
                    frag_reuse_index,
                ),
            }
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::{
        QueryScratchCapacity, QueryScratchPool, compact_prewarm_batches, slice_rows,
        spawn_prewarm_materialization,
    };
    use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array, record_batch};
    use lance_core::deepsize::DeepSizeOf;
    use rstest::rstest;
    use std::sync::Arc;

    /// Rows 0..10 decoded as batches of 3, 0 (empty), 4 and 3 rows.
    #[rstest]
    #[case::within_one_batch(4, 3)]
    #[case::across_batches(2, 6)]
    #[case::whole_read(0, 10)]
    #[case::last_row(9, 1)]
    #[case::empty(5, 0)]
    fn test_slice_rows(#[case] offset: usize, #[case] len: usize) {
        let batches = [0..3, 3..3, 3..7, 7..10].map(|rows| {
            record_batch!((
                "row",
                UInt64,
                rows.map(|row| row as u64).collect::<Vec<_>>()
            ))
            .unwrap()
        });
        let rows: Vec<u64> = slice_rows(&batches, offset, len)
            .iter()
            .flat_map(|batch| {
                assert_ne!(batch.num_rows(), 0, "empty slice");
                batch["row"]
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(
            rows,
            (offset as u64..(offset + len) as u64).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn test_prewarm_materialization_uses_cpu_pool() {
        let thread_name =
            spawn_prewarm_materialization(|| Ok(std::thread::current().name().map(str::to_owned)))
                .await
                .unwrap();
        assert_eq!(thread_name.as_deref(), Some("lance-cpu"));
    }

    #[test]
    fn test_prewarm_storage_batches_own_compact_buffers() {
        let parent = RecordBatch::try_from_iter([(
            "value",
            Arc::new(UInt64Array::from_iter_values(0..100)) as ArrayRef,
        )])
        .unwrap();
        let parent_array = parent
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let parent_ptr = parent_array.values().as_ptr();
        let parent_size = parent_array.get_array_memory_size();

        let compact = compact_prewarm_batches(vec![parent.slice(10, 10)]).unwrap();
        let compact_array = compact
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_ne!(compact_array.values().as_ptr(), parent_ptr);
        assert!(compact_array.get_array_memory_size() < parent_size);
        assert_eq!(compact_array.values(), &(10..20).collect::<Vec<_>>());
    }

    #[test]
    fn test_query_scratch_pool_reuses_buffers() {
        let pool = QueryScratchPool::new(1);
        let first_ptrs = pool.with_scratch(|scratch| {
            scratch.query_f32.clear();
            scratch.query_f32.resize(16, 1.0);
            scratch.distances.clear();
            scratch.distances.resize(8, 2.0);
            scratch.u16.clear();
            scratch.u16.resize(4, 3);
            scratch.u8.clear();
            scratch.u8.resize(2, 4);
            scratch.u32.clear();
            scratch.u32.resize(3, 5);
            (
                scratch.query_f32.as_ptr(),
                scratch.distances.as_ptr(),
                scratch.u16.as_ptr(),
                scratch.u8.as_ptr(),
                scratch.u32.as_ptr(),
            )
        });

        let second_ptrs = pool.with_scratch(|scratch| {
            assert_eq!(scratch.query_f32.len(), 16);
            assert!(scratch.query_f32.iter().all(|value| *value == 1.0));
            assert_eq!(scratch.distances.len(), 8);
            assert!(scratch.distances.iter().all(|value| *value == 2.0));
            assert_eq!(scratch.u16.len(), 4);
            assert!(scratch.u16.iter().all(|value| *value == 3));
            assert_eq!(scratch.u8.len(), 2);
            assert!(scratch.u8.iter().all(|value| *value == 4));
            assert_eq!(scratch.u32.len(), 3);
            assert!(scratch.u32.iter().all(|value| *value == 5));
            (
                scratch.query_f32.as_ptr(),
                scratch.distances.as_ptr(),
                scratch.u16.as_ptr(),
                scratch.u8.as_ptr(),
                scratch.u32.as_ptr(),
            )
        });

        assert_eq!(first_ptrs, second_ptrs);
    }

    #[test]
    fn test_query_scratch_pool_is_pool_owned() {
        let first_pool = QueryScratchPool::new(1);
        let second_pool = QueryScratchPool::new(1);

        let first_ptr = first_pool.with_scratch(|scratch| {
            scratch.query_f32.resize(16, 1.0);
            scratch.query_f32.as_ptr()
        });
        let second_ptr = second_pool.with_scratch(|scratch| {
            scratch.query_f32.resize(16, 1.0);
            scratch.query_f32.as_ptr()
        });

        assert_ne!(first_ptr, second_ptr);
    }

    #[test]
    fn test_query_scratch_pool_uses_temporary_scratch_when_empty() {
        let pool =
            QueryScratchPool::with_capacity(1, QueryScratchCapacity::new_with_u32(8, 16, 4, 2, 3));
        let pooled = pool.scratch();
        assert!(pooled.pooled);

        let temporary = pool.scratch();
        assert!(!temporary.pooled);
        assert_eq!(temporary.distances.len(), 8);
        assert_eq!(temporary.query_f32.len(), 16);
        assert_eq!(temporary.u16.len(), 4);
        assert_eq!(temporary.u8.len(), 2);
        assert_eq!(temporary.u32.len(), 3);
    }

    #[test]
    fn test_query_scratch_pool_deep_size_includes_buffer_capacity() {
        let empty_size = QueryScratchPool::new(1).deep_size_of();
        let pool =
            QueryScratchPool::with_capacity(1, QueryScratchCapacity::new_with_u32(8, 16, 4, 2, 3));

        assert!(pool.deep_size_of() > empty_size);

        let idle_size = pool.deep_size_of();
        let _checked_out = pool.scratch();

        assert_eq!(pool.deep_size_of(), idle_size);
    }

    #[test]
    fn test_query_scratch_pool_bounds_idle_buffer_capacity() {
        const ROWS: usize = 1024;
        let pool = QueryScratchPool::with_retained_capacity(
            2,
            QueryScratchCapacity::default(),
            QueryScratchCapacity::new(ROWS, 0, 0, 0),
        );
        let reserved = pool.deep_size_of();
        let mut first = pool.scratch();
        let mut second = pool.scratch();
        first.distances = vec![1.0; ROWS];
        second.distances = vec![2.0; ROWS];
        assert!(reserved >= first.deep_size_of() + second.deep_size_of());
        drop(first);
        drop(second);
        assert_eq!(pool.deep_size_of(), reserved);

        let mut first = pool.scratch();
        let second = pool.scratch();
        assert_eq!(first.distances.first(), Some(&1.0));
        assert_eq!(second.distances.first(), Some(&2.0));
        first.distances.reserve_exact(ROWS);
        first.distances.clear();
        drop(first);

        let replacement = pool.scratch();
        assert!(
            replacement.pooled,
            "discarding scratch must free a pooled slot"
        );
        assert_eq!(replacement.distances.capacity(), 0);
        assert_eq!(pool.deep_size_of(), reserved);
    }

    #[test]
    fn test_query_scratch_pool_initializes_buffer_capacity() {
        let pool =
            QueryScratchPool::with_capacity(1, QueryScratchCapacity::new_with_u32(8, 16, 4, 2, 3));

        pool.with_scratch(|scratch| {
            assert_eq!(scratch.distances.len(), 8);
            assert_eq!(scratch.distances.capacity(), 8);
            assert_eq!(scratch.query_f32.len(), 16);
            assert_eq!(scratch.query_f32.capacity(), 16);
            assert_eq!(scratch.u16.len(), 4);
            assert_eq!(scratch.u16.capacity(), 4);
            assert_eq!(scratch.u8.len(), 2);
            assert_eq!(scratch.u8.capacity(), 2);
            assert_eq!(scratch.u32.len(), 3);
            assert_eq!(scratch.u32.capacity(), 3);
        });
    }

    #[tokio::test]
    async fn test_ivf_quantization_storage_drops_legacy_part_id() {
        use super::{
            DISTANCE_TYPE_KEY, IVF_METADATA_KEY, IvfQuantizationStorage, STORAGE_METADATA_KEY,
            VectorStore,
        };
        use crate::vector::flat::{
            index::{FlatBinQuantizer, FlatMetadata},
            storage::FLAT_COLUMN,
        };
        use arrow_array::{FixedSizeListArray, UInt8Array, UInt32Array, cast::AsArray};
        use arrow_schema::{DataType, Field, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_core::{ROW_ID, ROW_ID_FIELD, cache::LanceCache};
        use lance_file::{
            reader::{FileReader, FileReaderOptions},
            versions::v2_1,
            writer::FileWriterOptions,
        };
        use lance_io::{
            scheduler::{ScanScheduler, SchedulerConfig},
            storage::{Path, Storage},
            utils::CachedFileSize,
        };
        use prost::Message;

        let part_col = crate::vector::PART_ID_COLUMN;
        let store = Storage::memory();
        let path = Path::from("legacy-bin-flat.idx");
        let vecs =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![1, 2, 3, 4]), 2).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ROW_ID_FIELD.as_ref().clone(),
                Field::new(part_col, DataType::UInt32, true),
                Field::new(FLAT_COLUMN, vecs.data_type().clone(), true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![10u64, 20])),
                Arc::new(UInt32Array::from(vec![0u32, 0])),
                Arc::new(vecs),
            ],
        )
        .unwrap();

        let schema = lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap();
        let mut w = v2_1::create_writer(
            store.create(&path).await.unwrap(),
            schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        w.add_schema_metadata(
            DISTANCE_TYPE_KEY,
            lance_linalg::distance::DistanceType::Hamming.to_string(),
        );
        let meta = serde_json::to_string(&FlatMetadata { dim: 16 }).unwrap();
        w.add_schema_metadata(
            STORAGE_METADATA_KEY,
            serde_json::to_string(&[meta]).unwrap(),
        );
        let ivf = crate::pb::Ivf {
            lengths: vec![2],
            offsets: vec![0],
            ..Default::default()
        };
        let pos = w
            .add_global_buffer(ivf.encode_to_vec().into())
            .await
            .unwrap();
        w.add_schema_metadata(IVF_METADATA_KEY, pos.to_string());
        w.write_batch(&batch).await.unwrap();
        w.finish().await.unwrap();

        let sched = ScanScheduler::new(
            Arc::new(store.clone()),
            SchedulerConfig::max_bandwidth(&store),
        );
        let file = sched
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let storage = IvfQuantizationStorage::<FlatBinQuantizer>::try_new(reader, None)
            .await
            .unwrap();

        let check = |out: &RecordBatch| {
            assert_eq!(out.num_columns(), 2);
            assert!(out.column_by_name(part_col).is_none());
            assert_eq!(
                out[ROW_ID]
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values(),
                &[10, 20]
            );
            assert_eq!(
                out[FLAT_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<arrow_array::types::UInt8Type>()
                    .values(),
                &[1, 2, 3, 4]
            );
        };

        let loaded = storage.load_partition(0, None).await.unwrap();
        check(&loaded.to_batches().unwrap().next().unwrap());
        let streamed: Vec<RecordBatch> = storage
            .read_range_stream(0..2, 8, 1)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(streamed.len(), 1);
        check(&streamed[0]);
        let prewarmed = storage
            .materialize_partition_for_prewarm(vec![batch])
            .await
            .unwrap();
        check(&prewarmed.to_batches().unwrap().next().unwrap());
    }

    /// Each quantizer storage applies the row-id remapper itself while it
    /// loads, so each must keep a surviving row's codes aligned with its new id.
    mod load_time_row_id_remapping {
        use std::collections::HashMap;
        use std::sync::Arc;

        use arrow::compute::concat_batches;
        use arrow_array::types::Float32Type;
        use arrow_array::{
            ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt8Array, UInt32Array,
            UInt64Array,
        };
        use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
        use lance_core::utils::address::RowAddress;
        use lance_core::{ROW_ID, Result};
        use lance_index_core::remapping::{
            BatchRowIdRemapper, remap_row_ids_preserving_layout_async,
        };
        use lance_linalg::distance::DistanceType;
        use rstest::rstest;

        use crate::frag_reuse::{FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle};
        use crate::scalar::RowIdRemapper;
        use crate::vector::bq::RQRotationType;
        use crate::vector::bq::builder::RabitQuantizer;
        use crate::vector::bq::storage::{RABIT_CODE_COLUMN, RabitQuantizationStorage};
        use crate::vector::bq::transform::{
            ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, SCALE_FACTORS_COLUMN,
        };
        use crate::vector::flat::index::FlatMetadata;
        use crate::vector::flat::storage::{FLAT_COLUMN, FlatBinStorage, FlatFloatStorage};
        use crate::vector::pq::ProductQuantizer;
        use crate::vector::pq::storage::ProductQuantizationStorage;
        use crate::vector::quantizer::{Quantization, QuantizerStorage};
        use crate::vector::sq::storage::{ScalarQuantizationMetadata, ScalarQuantizationStorage};
        use crate::vector::{PQ_CODE_COLUMN, SQ_CODE_COLUMN};

        /// Rows per fragment. Two fragments make 40 rows, more than one
        /// 32-row RabitQ block.
        const FRAGMENT_ROWS: u32 = 20;
        const NUM_ROWS: usize = 2 * FRAGMENT_ROWS as usize;

        fn row_addr(fragment_id: u32, offset: u32) -> u64 {
            u64::from(RowAddress::new_from_parts(fragment_id, offset))
        }

        fn stored_row_ids() -> Vec<u64> {
            [1, 2]
                .into_iter()
                .flat_map(|fragment_id| {
                    (0..FRAGMENT_ROWS).map(move |offset| row_addr(fragment_id, offset))
                })
                .collect()
        }

        /// Fragment 1 was compacted into fragment 5, reversing its row order and
        /// deleting every third row. Fragment 2 is untouched.
        fn compaction() -> HashMap<u64, Option<u64>> {
            (0..FRAGMENT_ROWS)
                .map(|offset| {
                    let moved_to =
                        (offset % 3 != 0).then(|| row_addr(5, FRAGMENT_ROWS - 1 - offset));
                    (row_addr(1, offset), moved_to)
                })
                .collect()
        }

        #[derive(Debug)]
        struct Compaction(HashMap<u64, Option<u64>>);

        #[lance_derive::async_trait]
        impl BatchRowIdRemapper for Compaction {
            async fn remap_row_ids(&self, ids: &[u64]) -> Result<Vec<Option<u64>>> {
                Ok(ids
                    .iter()
                    .map(|id| self.0.get(id).copied().unwrap_or(Some(*id)))
                    .collect())
            }
        }

        #[derive(Debug, Clone, Copy)]
        enum Remapping {
            None,
            /// The synchronous remapper of a loaded fragment reuse index.
            FragReuseIndex,
            /// An async batch remapper, which rewrites only the row-id column and
            /// leaves the storage to drop the tombstoned rows.
            Batch,
        }

        #[derive(Debug, Clone, Copy)]
        enum Storage {
            FlatFloat,
            FlatBin,
            Sq,
            Pq,
            Rq,
        }

        /// A storage batch with the stored row ids first, then `columns`, whose
        /// values differ from row to row.
        fn storage_batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
            let row_ids: ArrayRef = Arc::new(UInt64Array::from(stored_row_ids()));
            RecordBatch::try_from_iter(std::iter::once((ROW_ID, row_ids)).chain(columns)).unwrap()
        }

        fn codes(width: usize) -> ArrayRef {
            // 251 is prime, so no two of the 40 rows get the same codes at any width.
            let values = (0..NUM_ROWS * width).map(|i| (i % 251) as u8);
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    UInt8Array::from_iter_values(values),
                    width as i32,
                )
                .unwrap(),
            )
        }

        fn per_row_floats(start: f32) -> ArrayRef {
            Arc::new(Float32Array::from_iter_values(
                (0..NUM_ROWS).map(|i| i as f32 + start),
            ))
        }

        /// Loads `batch` with `remapping` applied, and checks it against a
        /// storage loaded without remapping from the rows compaction keeps.
        async fn check_remap<S: QuantizerStorage>(
            batch: RecordBatch,
            metadata: &S::Metadata,
            distance_type: DistanceType,
            remapping: Remapping,
        ) {
            let mapping = match remapping {
                Remapping::None => HashMap::new(),
                Remapping::FragReuseIndex | Remapping::Batch => compaction(),
            };
            let (positions, expected_row_ids): (Vec<u32>, Vec<u64>) = stored_row_ids()
                .into_iter()
                .enumerate()
                .filter_map(|(position, id)| {
                    let new_id = mapping.get(&id).copied().unwrap_or(Some(id))?;
                    Some((position as u32, new_id))
                })
                .unzip();
            let expected_batch =
                arrow_select::take::take_record_batch(&batch, &UInt32Array::from(positions))
                    .unwrap()
                    .replace_column_by_name(
                        ROW_ID,
                        Arc::new(UInt64Array::from(expected_row_ids.clone())),
                    )
                    .unwrap();
            let expected =
                S::try_from_batch_with_remapper(expected_batch, metadata, distance_type, None)
                    .unwrap();

            let (batch, remapper): (_, Option<Arc<dyn RowIdRemapper>>) = match remapping {
                Remapping::None => (batch, None),
                Remapping::FragReuseIndex => {
                    let index = FragReuseIndex::new(
                        uuid::Uuid::new_v4(),
                        vec![mapping],
                        FragReuseIndexDetails { versions: vec![] },
                    );
                    (batch, Some(Arc::new(FragReuseIndexHandle(Arc::new(index)))))
                }
                Remapping::Batch => {
                    let row_id_idx = batch.schema().index_of(ROW_ID).unwrap();
                    let (batch, remapper) = remap_row_ids_preserving_layout_async(
                        &Compaction(mapping),
                        batch,
                        row_id_idx,
                    )
                    .await
                    .unwrap();
                    (batch, Some(remapper))
                }
            };
            let actual =
                S::try_from_batch_with_remapper(batch, metadata, distance_type, remapper).unwrap();

            assert_eq!(
                actual.row_ids().copied().collect::<Vec<_>>(),
                expected_row_ids
            );
            let to_batch = |storage: &S| {
                let batches = storage.to_batches().unwrap().collect::<Vec<_>>();
                concat_batches(storage.schema(), &batches).unwrap()
            };
            assert_eq!(to_batch(&actual), to_batch(&expected));
        }

        #[rstest]
        #[tokio::test]
        async fn test_load_time_remap_keeps_codes_aligned(
            #[values(
                Storage::FlatFloat,
                Storage::FlatBin,
                Storage::Sq,
                Storage::Pq,
                Storage::Rq
            )]
            storage: Storage,
            #[values(Remapping::None, Remapping::FragReuseIndex, Remapping::Batch)]
            remapping: Remapping,
        ) {
            match storage {
                Storage::FlatFloat => {
                    let dim = 4;
                    let vectors = Float32Array::from_iter_values(
                        (0..NUM_ROWS * dim).map(|i| i as f32 * 0.25),
                    );
                    let vectors: ArrayRef = Arc::new(
                        FixedSizeListArray::try_new_from_values(vectors, dim as i32).unwrap(),
                    );
                    check_remap::<FlatFloatStorage>(
                        storage_batch(vec![(FLAT_COLUMN, vectors)]),
                        &FlatMetadata { dim },
                        DistanceType::L2,
                        remapping,
                    )
                    .await
                }
                Storage::FlatBin => {
                    check_remap::<FlatBinStorage>(
                        storage_batch(vec![(FLAT_COLUMN, codes(4))]),
                        &FlatMetadata { dim: 32 },
                        DistanceType::Hamming,
                        remapping,
                    )
                    .await
                }
                Storage::Sq => {
                    let metadata = ScalarQuantizationMetadata {
                        dim: 4,
                        num_bits: 8,
                        bounds: 0.0..1.0,
                    };
                    check_remap::<ScalarQuantizationStorage>(
                        storage_batch(vec![(SQ_CODE_COLUMN, codes(4))]),
                        &metadata,
                        DistanceType::L2,
                        remapping,
                    )
                    .await
                }
                Storage::Pq => {
                    let (dim, num_sub_vectors) = (8, 4);
                    let codebook =
                        Float32Array::from_iter_values((0..256 * dim).map(|i| (i % 17) as f32));
                    let codebook =
                        FixedSizeListArray::try_new_from_values(codebook, dim as i32).unwrap();
                    let quantizer =
                        ProductQuantizer::new(num_sub_vectors, 8, dim, codebook, DistanceType::L2);
                    check_remap::<ProductQuantizationStorage>(
                        storage_batch(vec![(PQ_CODE_COLUMN, codes(num_sub_vectors))]),
                        &quantizer.metadata(None),
                        DistanceType::L2,
                        remapping,
                    )
                    .await
                }
                Storage::Rq => {
                    let dim = 64;
                    let quantizer = RabitQuantizer::new_with_rotation::<Float32Type>(
                        1,
                        dim,
                        RQRotationType::Fast,
                    );
                    let batch = storage_batch(vec![
                        (RABIT_CODE_COLUMN, codes(dim as usize / 8)),
                        (ADD_FACTORS_COLUMN, per_row_floats(0.0)),
                        (SCALE_FACTORS_COLUMN, per_row_floats(0.5)),
                        (ERROR_FACTORS_COLUMN, per_row_floats(0.25)),
                    ]);
                    check_remap::<RabitQuantizationStorage>(
                        batch,
                        &quantizer.metadata(None),
                        DistanceType::L2,
                        remapping,
                    )
                    .await
                }
            }
        }
    }
}
