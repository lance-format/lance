// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float16Type, Float32Type};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, PrimitiveArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use lance_core::{Error, ROW_ID, Result};
use lance_linalg::distance::{DistanceType, cosine_distance, dot_distance, l2, l2_f32};

use super::graph::{ScoredPoint, cmp_distance};

/// Vector column name used by Lance's flat vector storage batches.
pub const FLAT_COLUMN: &str = "flat";

#[derive(Clone)]
struct StoredArrowBatch<T: ArrowPrimitiveType> {
    /// Keeps the Arrow buffer alive while `values_ptr` is used by readers.
    _array: Arc<FixedSizeListArray>,
    values_ptr: *const T::Native,
}

#[derive(Copy, Clone)]
struct RowLookup {
    batch_idx: u32,
    offset: u32,
}

/// Arrow element type used by the MemWAL HNSW graph.
pub trait HnswElement: ArrowPrimitiveType {
    fn distance(query: &[Self::Native], vector: &[Self::Native], metric: DistanceType) -> f32;
    fn all_finite(values: &[Self::Native]) -> bool;
    fn cosine_row_fast_eligible(values: &[Self::Native]) -> bool;
    fn row_eligible(values: &[Self::Native], metric: DistanceType) -> bool;
}

impl HnswElement for Float32Type {
    fn distance(query: &[Self::Native], vector: &[Self::Native], metric: DistanceType) -> f32 {
        compute_f32_distance(query, vector, metric)
    }

    fn all_finite(values: &[Self::Native]) -> bool {
        all_f32_slice_finite(values)
    }

    fn cosine_row_fast_eligible(values: &[Self::Native]) -> bool {
        is_f32_cosine_row_fast_eligible(values)
    }

    fn row_eligible(values: &[Self::Native], metric: DistanceType) -> bool {
        is_f32_slice_eligible(values, metric)
    }
}

impl HnswElement for Float16Type {
    fn distance(query: &[Self::Native], vector: &[Self::Native], metric: DistanceType) -> f32 {
        match metric {
            DistanceType::L2 => l2(query, vector),
            DistanceType::Cosine => cosine_distance(query, vector),
            DistanceType::Dot => dot_distance(query, vector),
            DistanceType::Hamming => f32::INFINITY,
        }
    }

    fn all_finite(values: &[Self::Native]) -> bool {
        values.iter().all(|v| v.is_finite())
    }

    fn cosine_row_fast_eligible(values: &[Self::Native]) -> bool {
        // normalize_fsl accumulates in f32. At supported dimensions, the
        // squares of finite, nonzero half values cannot underflow or overflow.
        Self::all_finite(values) && values.iter().any(|v| *v != Self::Native::ZERO)
    }

    fn row_eligible(values: &[Self::Native], metric: DistanceType) -> bool {
        match metric {
            DistanceType::Cosine => Self::cosine_row_fast_eligible(values),
            _ => Self::all_finite(values),
        }
    }
}

/// Read-only vector source used by the HNSW graph.
///
/// The graph owns neighbor connectivity only. Vector bytes and row ids stay in
/// the caller's storage so MemTables can avoid a second allocation for vector values.
pub trait VectorSource: Send + Sync {
    type Element: HnswElement;

    /// Number of vectors visible through this source.
    fn len(&self) -> usize;

    /// Number of values per vector.
    fn dim(&self) -> usize;

    /// Distance metric to use for all graph operations.
    fn distance_type(&self) -> DistanceType;

    /// Lance row id or row position for a vector id.
    fn row_id(&self, id: u32) -> u64;

    /// Borrow the vector values for a vector id.
    fn vector(&self, id: u32) -> &[<Self::Element as ArrowPrimitiveType>::Native];

    /// Returns true if no vectors are visible.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Compute distance between an external query vector and a vector id.
    fn distance_to(&self, query: &[<Self::Element as ArrowPrimitiveType>::Native], id: u32) -> f32 {
        Self::Element::distance(query, self.vector(id), self.distance_type())
    }

    /// Compute distance between two vector ids.
    fn distance_between(&self, left: u32, right: u32) -> f32 {
        Self::Element::distance(self.vector(left), self.vector(right), self.distance_type())
    }

    /// HNSW neighbor diversity heuristic. A tie keeps the candidate, unless it
    /// repeats a selected neighbor's vector: pruning ties lets a node linked to
    /// its exact copy drop every other neighbor, leaving copies linked only to
    /// each other.
    fn prefers_candidate(&self, candidate: ScoredPoint, selected: &[ScoredPoint]) -> bool {
        selected.iter().all(|other| {
            let between = self.distance_between(candidate.id, other.id);
            match cmp_distance(candidate.distance, between) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => self.vector(candidate.id) != self.vector(other.id),
                std::cmp::Ordering::Greater => false,
            }
        })
    }
}

/// SIMD-friendly chunked check that every `f32` in `slice` is finite.
#[inline]
pub fn all_f32_slice_finite(slice: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, remainder) = slice.as_chunks::<64>();
    for chunk in chunks {
        let mut non_finite = 0u32;
        for &v in chunk {
            non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
        }
        if non_finite != 0 {
            return false;
        }
    }
    remainder
        .iter()
        .all(|v| (v.to_bits() & EXP_MASK) != EXP_MASK)
}

/// Fast SIMD-friendly Cosine row-eligibility check: when `max_i |x_i|` lies in
/// `[2^-60, 2^40)`, no component is `NaN`/`±inf`, `sum(x_i^2)` cannot underflow
/// to `0` (`>= 2^-120 > f32::MIN_POSITIVE`) or overflow `f32::MAX` (`< 2^32 * 2^80
/// = 2^112 < 2^128`) for any `u32` dimension, and every `x_i / sqrt(norm_sq)` is
/// guaranteed finite. Falls back to exact `f32` accumulation on boundary rows.
#[inline]
pub fn is_f32_cosine_row_fast_eligible(row: &[f32]) -> bool {
    const ABS_MASK: u32 = 0x7fff_ffff;
    const SAFE_UPPER_BITS: u32 = 0x5380_0000; // 2^40
    const SAFE_LOWER_BITS: u32 = 0x2080_0000; // 2^-60
    let mut max_bits = 0u32;
    for &v in row {
        max_bits = max_bits.max(v.to_bits() & ABS_MASK);
    }
    if (SAFE_LOWER_BITS..SAFE_UPPER_BITS).contains(&max_bits) {
        return true;
    }
    is_f32_slice_eligible(row, DistanceType::Cosine)
}

/// Whether a single `f32` vector slice is eligible for MemWAL vector indexing
/// and search under `distance_type`, matching `IvfTransformer::with_sq` and
/// `coverage_gaps`:
/// - `Cosine`: `normalize_fsl` (`Normalizable for f32`, `Acc = f32`) produces a
///   finite normalized vector iff `norm_sq > 0.0` and every `x / sqrt(norm_sq)`
///   is finite (rejecting `NaN`, `±inf`, all-zero, and subnormal underflow).
/// - `L2` / `Dot` / `Hamming`: every component is finite.
#[inline]
pub fn is_f32_slice_eligible(slice: &[f32], distance_type: DistanceType) -> bool {
    match distance_type {
        DistanceType::Cosine => {
            let norm_sq: f32 = slice.iter().map(|&x| x * x).sum();
            if norm_sq.is_finite() {
                norm_sq > 0.0
            } else {
                let l2_norm = norm_sq.sqrt();
                slice
                    .iter()
                    .fold(true, |acc, &x| acc & (x / l2_norm).is_finite())
            }
        }
        DistanceType::L2 | DistanceType::Dot | DistanceType::Hamming => all_f32_slice_finite(slice),
    }
}

/// Whether row `row` of a fixed-size list array is eligible under
/// `distance_type`:
/// - Outer list slot must be valid.
/// - For non-`Cosine` metrics, all child value slots in `row * dim .. (row + 1) * dim`
///   must also be non-null (`lance_index::vector::utils::is_finite`).
/// - For `Cosine`, `normalize_fsl` drops component nulls and treats null elements
///   as zero, so child nulls do not disqualify a row whose zero-filled values
///   normalize to finite numbers (`coverage_gaps.rs`).
#[inline]
pub fn is_fsl_row_eligible<T: HnswElement>(
    vectors: &FixedSizeListArray,
    values: &PrimitiveArray<T>,
    dim: usize,
    row: usize,
    distance_type: DistanceType,
) -> bool {
    if !vectors.is_valid(row) {
        return false;
    }
    let start = row * dim;
    let end = start + dim;
    if let Some(child_nulls) = values.nulls()
        && !(start..end).all(|i| child_nulls.is_valid(i))
    {
        if distance_type != DistanceType::Cosine {
            return false;
        }
        let zeroed: Vec<T::Native> = (start..end)
            .map(|i| {
                if child_nulls.is_valid(i) {
                    values.value(i)
                } else {
                    T::Native::default()
                }
            })
            .collect();
        return T::row_eligible(&zeroed, distance_type);
    }
    T::row_eligible(&values.values()[start..end], distance_type)
}

/// Validate a fixed-size list batch shape, buffer bounds, and null-buffer
/// invariants in `O(1)` without scanning float values. Returns the number of
/// outer-non-null rows (`0` when empty or all outer-null).
pub fn validate_fsl_batch<T: HnswElement>(
    vectors: &FixedSizeListArray,
    dim: usize,
) -> Result<usize> {
    if vectors.is_empty() {
        return Ok(0);
    }
    if vectors.value_length() as usize != dim {
        return Err(Error::invalid_input(format!(
            "vector dimension mismatch: expected {}, got {}",
            dim,
            vectors.value_length()
        )));
    }
    if vectors.len() > u32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "vector batch length must fit in u32, got {}",
            vectors.len()
        )));
    }
    let values = vectors.values();
    let Some(values) = values.as_primitive_opt::<T>() else {
        return Err(Error::invalid_input(format!(
            "vector values must be {:?}, got {:?}",
            T::DATA_TYPE,
            values.data_type()
        )));
    };
    let expected_values = vectors.len().checked_mul(dim).ok_or_else(|| {
        Error::invalid_input(format!(
            "vector values length overflow: rows={}, dim={}",
            vectors.len(),
            dim
        ))
    })?;
    if values.len() < expected_values {
        return Err(Error::internal(format!(
            "vector values buffer too short: expected at least {}, got {}",
            expected_values,
            values.len()
        )));
    }
    let null_count = vectors.null_count();
    if null_count > vectors.len() {
        return Err(Error::internal(format!(
            "null_count {} exceeds vector batch length {}",
            null_count,
            vectors.len()
        )));
    }
    if null_count > 0 && vectors.nulls().is_none() {
        return Err(Error::internal("null_count > 0 but no null buffer"));
    }
    Ok(vectors.len() - null_count)
}

/// Whether every row is eligible, using the contiguous child buffer where possible.
pub fn all_fsl_rows_eligible<T: HnswElement>(
    vectors: &FixedSizeListArray,
    values: &PrimitiveArray<T>,
    dim: usize,
    distance_type: DistanceType,
) -> bool {
    if vectors.null_count() != 0 {
        return false;
    }
    let values_slice = &values.values()[..vectors.len() * dim];
    match distance_type {
        DistanceType::Cosine => {
            values.null_count() == 0
                && values_slice
                    .chunks_exact(dim)
                    .all(T::cosine_row_fast_eligible)
        }
        _ => values.null_count() == 0 && T::all_finite(values_slice),
    }
}

/// Count eligible rows without mutating the store.
pub fn count_fsl_eligible_rows<T: HnswElement>(
    vectors: &FixedSizeListArray,
    dim: usize,
    distance_type: DistanceType,
) -> Result<usize> {
    if validate_fsl_batch::<T>(vectors, dim)? == 0 {
        return Ok(0);
    }
    let values = vectors.values().as_primitive::<T>();
    if all_fsl_rows_eligible::<T>(vectors, values, dim, distance_type) {
        return Ok(vectors.len());
    }
    Ok((0..vectors.len())
        .filter(|&row| is_fsl_row_eligible::<T>(vectors, values, dim, row, distance_type))
        .count())
}

/// Compute a distance between two f32 vectors using Lance's SIMD-backed
/// distance kernels.
pub fn compute_f32_distance(query: &[f32], vector: &[f32], distance_type: DistanceType) -> f32 {
    match distance_type {
        DistanceType::L2 => l2_f32(query, vector),
        DistanceType::Dot => dot_distance(query, vector),
        DistanceType::Cosine => cosine_distance(query, vector),
        DistanceType::Hamming => f32::INFINITY,
    }
}

fn has_outer_valid_child_null(vectors: &FixedSizeListArray, dim: usize) -> bool {
    let Some(child_nulls) = vectors.values().nulls() else {
        return false;
    };
    if child_nulls.null_count() == 0 {
        return false;
    }
    match vectors.nulls() {
        None => true,
        Some(outer_nulls) => outer_nulls
            .valid_indices()
            .any(|row| child_nulls.slice(row * dim, dim).null_count() > 0),
    }
}

/// Zero-copy Arrow-backed vector store for active MemTables.
///
/// The store is append-only and follows a single-writer / multi-reader model;
/// an internal lock serializes accidental concurrent appends, and readers never
/// take it. Appended vector batches are retained by `Arc`, while id-to-batch
/// lookup tables make `vector(id)` O(1). Cosine batches with null components in
/// outer-valid rows allocate a zero-filled copy charged to `resident_bytes`.
pub struct ArrowFixedSizeListVectorStore<T: HnswElement = Float32Type> {
    batches: *mut MaybeUninit<StoredArrowBatch<T>>,
    row_to_batch: *mut MaybeUninit<RowLookup>,
    row_ids: *mut MaybeUninit<u64>,
    committed_batches: AtomicUsize,
    committed_len: AtomicUsize,
    copied_bytes: AtomicUsize,
    /// Held by `append_batch` while it claims, fills and publishes slots, so
    /// two callers sharing the store cannot write the same slots.
    append_lock: Mutex<()>,
    capacity: usize,
    max_batches: usize,
    dim: usize,
    distance_type: DistanceType,
    schema: SchemaRef,
}

// SAFETY: the store owns its three slot allocations. A stored batch holds an
// `Arc` of the Arrow array and a pointer into that array's immutable values, so
// both can move to another thread together with the store.
unsafe impl<T: HnswElement> Send for ArrowFixedSizeListVectorStore<T> {}
// SAFETY: `append_batch` writes only slots past the published lengths, holds
// `append_lock` while it does, and publishes them with Release stores. Readers
// load the lengths with Acquire and read only slots below them (snapshot reads
// rely on the HNSW graph passing ids below the snapshot length), and those
// slots are never written again.
unsafe impl<T: HnswElement> Sync for ArrowFixedSizeListVectorStore<T> {}

impl<T: HnswElement> Drop for ArrowFixedSizeListVectorStore<T> {
    fn drop(&mut self) {
        // SAFETY: `drop` has exclusive access to the store. Only committed
        // batch slots contain initialized `Arc` values that need dropping.
        unsafe {
            let committed_batches = self.committed_batches.load(Ordering::Acquire);
            for idx in 0..committed_batches {
                std::ptr::drop_in_place(self.batches.add(idx).cast::<StoredArrowBatch<T>>());
            }
            let _: Box<[MaybeUninit<StoredArrowBatch<T>>]> = Box::from_raw(
                std::ptr::slice_from_raw_parts_mut(self.batches, self.max_batches),
            );
            let _: Box<[MaybeUninit<RowLookup>]> = Box::from_raw(
                std::ptr::slice_from_raw_parts_mut(self.row_to_batch, self.capacity),
            );
            let _: Box<[MaybeUninit<u64>]> = Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.row_ids,
                self.capacity,
            ));
        }
    }
}

impl ArrowFixedSizeListVectorStore<Float32Type> {
    pub fn try_new(
        capacity: usize,
        max_batches: usize,
        dim: usize,
        distance_type: DistanceType,
    ) -> Result<Self> {
        Self::try_new_typed(capacity, max_batches, dim, distance_type)
    }
}

impl<T: HnswElement> ArrowFixedSizeListVectorStore<T> {
    /// Create an append-only vector store.
    pub fn try_new_typed(
        capacity: usize,
        max_batches: usize,
        dim: usize,
        distance_type: DistanceType,
    ) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::invalid_input("capacity must be greater than 0"));
        }
        if max_batches == 0 {
            return Err(Error::invalid_input("max_batches must be greater than 0"));
        }
        if dim == 0 {
            return Err(Error::invalid_input("dim must be greater than 0"));
        }
        if capacity > u32::MAX as usize {
            return Err(Error::invalid_input(format!(
                "capacity must fit in u32, got {capacity}"
            )));
        }
        if max_batches > u32::MAX as usize {
            return Err(Error::invalid_input(format!(
                "max_batches must fit in u32, got {max_batches}"
            )));
        }
        if distance_type == DistanceType::Hamming {
            return Err(Error::invalid_input(
                "ArrowFixedSizeListVectorStore does not support hamming distance",
            ));
        }

        let batches: Box<[MaybeUninit<StoredArrowBatch<T>>]> = uninit_boxed_slice(max_batches);
        let row_to_batch: Box<[MaybeUninit<RowLookup>]> = uninit_boxed_slice(capacity);
        let row_ids: Box<[MaybeUninit<u64>]> = uninit_boxed_slice(capacity);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(
                FLAT_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", T::DATA_TYPE, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));

        Ok(Self {
            batches: Box::into_raw(batches) as *mut MaybeUninit<StoredArrowBatch<T>>,
            row_to_batch: Box::into_raw(row_to_batch) as *mut MaybeUninit<RowLookup>,
            row_ids: Box::into_raw(row_ids) as *mut MaybeUninit<u64>,
            committed_batches: AtomicUsize::new(0),
            committed_len: AtomicUsize::new(0),
            copied_bytes: AtomicUsize::new(0),
            append_lock: Mutex::new(()),
            capacity,
            max_batches,
            dim,
            distance_type,
            schema,
        })
    }

    /// Heap bytes of the store's own slabs plus any zero-filled vector copies
    /// materialized for Cosine batches with null components in outer-valid rows.
    ///
    /// Null-free and outer-null-only batches are held by reference, so their
    /// bytes belong to the MemTable's batch store and counting them here would
    /// double-count.
    pub(crate) fn resident_bytes(&self) -> usize {
        Self::reserved_bytes(self.capacity, self.max_batches)
            + self.copied_bytes.load(Ordering::Acquire)
    }

    /// What [`Self::resident_bytes`] will report for a store of this shape,
    /// answerable before one exists — the slabs are sized from these two
    /// numbers alone, and `dim` never enters. Lets a memory ceiling charge for
    /// the store ahead of the first insert that allocates it.
    pub(crate) fn reserved_bytes(capacity: usize, max_batches: usize) -> usize {
        max_batches * std::mem::size_of::<StoredArrowBatch<T>>()
            + capacity * (std::mem::size_of::<RowLookup>() + std::mem::size_of::<u64>())
    }

    /// Number of committed vectors.
    pub fn committed_len(&self) -> usize {
        self.committed_len.load(Ordering::Acquire)
    }

    /// Number of values per vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Distance metric configured on this store.
    pub(crate) fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    /// Fast lock-free check whether `raw_rows` across `raw_batches` fit within
    /// remaining capacity without needing to count exact eligible rows first.
    #[inline]
    pub fn fits_upper_bound(&self, raw_rows: usize, raw_batches: usize) -> bool {
        let cur_rows = self.committed_len.load(Ordering::Acquire);
        let cur_batches = self.committed_batches.load(Ordering::Acquire);
        cur_rows
            .checked_add(raw_rows)
            .is_some_and(|end| end <= self.capacity)
            && cur_batches
                .checked_add(raw_batches)
                .is_some_and(|end| end <= self.max_batches)
    }

    /// Verify that `add_rows` eligible vectors across `add_batches` non-empty
    /// batches fit within the remaining store capacity without mutating state.
    pub fn check_capacity(&self, add_rows: usize, add_batches: usize) -> Result<()> {
        if add_rows == 0 && add_batches == 0 {
            return Ok(());
        }
        let _append_guard = self
            .append_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let start = self.committed_len.load(Ordering::Relaxed);
        let end = start.checked_add(add_rows).ok_or_else(|| {
            Error::internal(format!(
                "vector count overflow: start={start}, batch_len={add_rows}"
            ))
        })?;
        if end > self.capacity {
            return Err(Error::internal(format!(
                "HNSW vector store capacity {} exhausted: inserting rows [{}..{}); \
                 the store is sized below the memtable's row capacity",
                self.capacity, start, end
            )));
        }
        let batch_start = self.committed_batches.load(Ordering::Relaxed);
        let batch_end = batch_start.checked_add(add_batches).ok_or_else(|| {
            Error::internal(format!(
                "vector batch count overflow: start={batch_start}, add_batches={add_batches}"
            ))
        })?;
        if batch_end > self.max_batches {
            return Err(Error::internal(format!(
                "HNSW vector store max_batches {} exhausted at batch_idx {} \
                 (inserting {} batches, rows [{}..{})); the store is sized below the \
                 memtable's batch capacity",
                self.max_batches, batch_start, add_batches, start, end
            )));
        }
        Ok(())
    }

    /// Append one Arrow fixed-size list batch by reference.
    ///
    /// Null-vector rows (e.g. tombstones, or rows written without an embedding)
    /// are skipped — they get no graph node — matching base-table vector index
    /// semantics. Surviving non-null rows are assigned a contiguous node id
    /// range, while each node's `row_to_batch` offset and `row_ids` entry
    /// preserve its *original* position in the input batch so the values buffer
    /// is never copied and search still resolves a hit back to the right row.
    ///
    /// Non-empty batches with at least one valid vector retain the input array
    /// by reference (including any null-row slots or sliced-away regions of its
    /// backing Arrow buffer) until the store is dropped; inside a MemTable
    /// those buffers are already owned and charged by the `BatchStore`, while a
    /// standalone caller without a `BatchStore` keeps that backing buffer
    /// pinned after dropping its own handle. Cosine batches with null components
    /// inside outer-valid rows materialize a zero-filled copy whose bytes are
    /// added to [`Self::resident_bytes`]; outer-null-only child nulls stay
    /// zero-copy. All-null batches publish nothing and retain no reference.
    pub fn append_batch(
        &self,
        vectors: Arc<FixedSizeListArray>,
        row_id_start: u64,
    ) -> Result<Range<u32>> {
        let non_null_rows = validate_fsl_batch::<T>(&vectors, self.dim)?;
        if non_null_rows == 0 {
            let start = self.committed_len.load(Ordering::Relaxed) as u32;
            return Ok(start..start);
        }
        let (vectors, copied_values_bytes) = if self.distance_type == DistanceType::Cosine
            && has_outer_valid_child_null(&vectors, self.dim)
        {
            let raw = vectors.values().as_primitive::<T>();
            let zeroed: Vec<T::Native> = raw.iter().map(Option::unwrap_or_default).collect();
            let bytes = zeroed.len() * std::mem::size_of::<T::Native>();
            let dense_values = PrimitiveArray::<T>::new(zeroed.into(), None);
            let field = match vectors.data_type() {
                DataType::FixedSizeList(field, _) => field.clone(),
                _ => unreachable!("FixedSizeListArray must have FixedSizeList data type"),
            };
            (
                Arc::new(
                    FixedSizeListArray::try_new(
                        field,
                        vectors.value_length(),
                        Arc::new(dense_values),
                        vectors.nulls().cloned(),
                    )
                    .map_err(|e| {
                        Error::internal(format!("failed to zero-fill cosine vectors: {e}"))
                    })?,
                ),
                bytes,
            )
        } else {
            (vectors, 0)
        };
        let values = vectors.values().as_primitive::<T>();
        let values_ptr = values.values().as_ptr();
        let all_eligible =
            all_fsl_rows_eligible::<T>(&vectors, values, self.dim, self.distance_type);

        let eligible_offsets: Option<Vec<u32>> = if all_eligible {
            None
        } else {
            let mut offsets = Vec::with_capacity(non_null_rows);
            for orig_idx in 0..vectors.len() {
                if is_fsl_row_eligible::<T>(
                    &vectors,
                    values,
                    self.dim,
                    orig_idx,
                    self.distance_type,
                ) {
                    offsets.push(orig_idx as u32);
                }
            }
            if offsets.is_empty() {
                // No eligible vectors in this batch: publish nothing, retain no
                // array reference, and consume no batch slot.
                let start = self.committed_len.load(Ordering::Relaxed) as u32;
                return Ok(start..start);
            }
            Some(offsets)
        };
        let num_rows = eligible_offsets.as_ref().map_or(vectors.len(), Vec::len);

        // Held through the publishing stores at the end, so two appends never
        // claim the same slots. Every store to the lengths happens under it,
        // which makes the Relaxed loads below enough. A panicked append
        // publishes nothing and leaves only `Copy` row slots behind, so a
        // poisoned lock is still safe to take.
        let _append_guard = self
            .append_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        // Exhaustion is a shard-construction bug (store sized below the memtable),
        // not caller input — hence `internal`, not `invalid_input`.
        let start = self.committed_len.load(Ordering::Relaxed);
        let end = start.checked_add(num_rows).ok_or_else(|| {
            Error::internal(format!(
                "vector count overflow: start={}, batch_len={}",
                start, num_rows
            ))
        })?;
        if end > self.capacity {
            return Err(Error::internal(format!(
                "HNSW vector store capacity {} exhausted: inserting rows [{}..{}); \
                 the store is sized below the memtable's row capacity",
                self.capacity, start, end
            )));
        }

        let batch_idx = self.committed_batches.load(Ordering::Relaxed);
        if batch_idx >= self.max_batches {
            return Err(Error::internal(format!(
                "HNSW vector store max_batches {} exhausted at batch_idx {} \
                 (inserting rows [{}..{})); the store is sized below the \
                 memtable's batch capacity",
                self.max_batches, batch_idx, start, end
            )));
        }

        // SAFETY: `append_lock` is held, so no other append can claim
        // `batch_idx` or `start..end`, and both were bounds-checked above.
        // Readers cannot see these slots until the Release stores below.
        unsafe {
            match &eligible_offsets {
                None => {
                    for offset in 0..num_rows {
                        self.row_to_batch
                            .add(start + offset)
                            .write(MaybeUninit::new(RowLookup {
                                batch_idx: batch_idx as u32,
                                offset: offset as u32,
                            }));
                        self.row_ids
                            .add(start + offset)
                            .write(MaybeUninit::new(row_id_start + offset as u64));
                    }
                }
                Some(offsets) => {
                    for (written, &orig_idx) in offsets.iter().enumerate() {
                        self.row_to_batch
                            .add(start + written)
                            .write(MaybeUninit::new(RowLookup {
                                batch_idx: batch_idx as u32,
                                offset: orig_idx,
                            }));
                        // The node maps back to the survivor's *original* row position,
                        // so a compacted node still resolves to the right row.
                        self.row_ids
                            .add(start + written)
                            .write(MaybeUninit::new(row_id_start + orig_idx as u64));
                    }
                }
            }
            // Written after the loop, which can panic on a row id overflow, so a
            // panicked append never leaves an `Arc` in a slot that is not dropped.
            self.batches
                .add(batch_idx)
                .write(MaybeUninit::new(StoredArrowBatch {
                    _array: vectors,
                    values_ptr,
                }));
        }

        if copied_values_bytes > 0 {
            self.copied_bytes
                .fetch_add(copied_values_bytes, Ordering::Release);
        }
        self.committed_batches
            .store(batch_idx + 1, Ordering::Release);
        self.committed_len.store(end, Ordering::Release);
        Ok(start as u32..end as u32)
    }

    /// Capture a stable visible prefix of the store.
    pub fn snapshot(self: &Arc<Self>) -> VectorStoreSnapshot<T> {
        self.snapshot_after_visible_len(|| {})
    }

    fn snapshot_after_visible_len(
        self: &Arc<Self>,
        after_visible_len: impl FnOnce(),
    ) -> VectorStoreSnapshot<T> {
        // Read the length first. If it observes a newly committed batch, the
        // Acquire load also makes the preceding committed_batches publication
        // visible to the later load below. If it observes the old length, the
        // snapshot remains a valid prefix even if a writer commits meanwhile.
        let visible_len = self.committed_len();
        after_visible_len();
        let committed_batches = self.committed_batches.load(Ordering::Acquire);
        let contiguous_values_addr = if visible_len > 0 && committed_batches == 1 {
            // SAFETY: batch slot 0 is initialized before committed_batches is
            // published. The store Arc retained by the snapshot keeps it alive.
            // Because `committed_batches` is published before `committed_len`,
            // `committed_batches == 1` guarantees `visible_len` came from batch 0;
            // batch 0 is contiguous in node-id order iff zero rows were skipped
            // (`visible_len == batch0._array.len()`), covering both null rows and
            // non-null non-finite / child-null / Cosine-zero rows.
            let batch0 = unsafe { &*self.batches.cast::<StoredArrowBatch<T>>() };
            if visible_len == batch0._array.len() {
                batch0.values_ptr as usize
            } else {
                0
            }
        } else {
            0
        };
        VectorStoreSnapshot {
            store: self.clone(),
            visible_len,
            contiguous_values_addr,
        }
    }

    /// Materialize the visible vectors into Lance flat-storage format.
    pub fn to_record_batch(&self, total_rows: Option<u64>) -> Result<RecordBatch> {
        let visible_len = self.committed_len();
        self.to_record_batch_with_len(visible_len, total_rows)
    }

    fn to_record_batch_with_len(
        &self,
        visible_len: usize,
        total_rows: Option<u64>,
    ) -> Result<RecordBatch> {
        let mut row_ids = Vec::with_capacity(visible_len);
        let mut values = Vec::with_capacity(visible_len * self.dim);
        for id in 0..visible_len as u32 {
            let row_id = self.row_id_at(id);
            row_ids.push(match total_rows {
                Some(total_rows) => total_rows.checked_sub(row_id + 1).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "row id reversal underflow: total_rows={total_rows}, row_id={row_id}"
                    ))
                })?,
                None => row_id,
            });
            values.extend_from_slice(self.vector_at(id));
        }

        let row_ids = Arc::new(UInt64Array::from(row_ids)) as ArrayRef;
        let values = Arc::new(PrimitiveArray::<T>::new(values.into(), None)) as ArrayRef;
        let field = Arc::new(Field::new("item", T::DATA_TYPE, true));
        let vectors = Arc::new(FixedSizeListArray::try_new(
            field,
            self.dim as i32,
            values,
            None,
        )?) as ArrayRef;
        Ok(RecordBatch::try_new(
            self.schema.clone(),
            vec![row_ids, vectors],
        )?)
    }

    /// The row id of the last appended vector.
    pub fn last_row_id(&self) -> Option<u64> {
        let last = self.committed_len().checked_sub(1)?;
        Some(self.row_id_at(last as u32))
    }

    fn row_id_at(&self, id: u32) -> u64 {
        debug_assert!((id as usize) < self.committed_len.load(Ordering::Acquire));
        // SAFETY: callers pass committed ids. Row ids are initialized before
        // `committed_len` is published and never overwritten.
        unsafe { self.row_ids.add(id as usize).read().assume_init() }
    }

    fn vector_at(&self, id: u32) -> &[T::Native] {
        debug_assert!((id as usize) < self.committed_len.load(Ordering::Acquire));
        // SAFETY: callers pass committed ids. The lookup and batch slot were
        // initialized before publication; the retained Arc keeps values alive.
        unsafe {
            let lookup = self.row_to_batch.add(id as usize).read().assume_init();
            let batch = &*self
                .batches
                .add(lookup.batch_idx as usize)
                .cast::<StoredArrowBatch<T>>();
            let ptr = batch.values_ptr.add(lookup.offset as usize * self.dim);
            std::slice::from_raw_parts(ptr, self.dim)
        }
    }

    #[cfg(test)]
    fn stored_arrays(&self) -> Vec<Arc<FixedSizeListArray>> {
        let count = self.committed_batches.load(Ordering::Acquire);
        (0..count)
            .map(|idx| {
                // SAFETY: `count` was loaded with Acquire and every slot below
                // `committed_batches` is initialized before publication.
                unsafe {
                    (*self.batches.add(idx).cast::<StoredArrowBatch<T>>())
                        ._array
                        .clone()
                }
            })
            .collect()
    }

    #[cfg(test)]
    fn stored_values_ptrs(&self) -> Vec<*const T::Native> {
        let count = self.committed_batches.load(Ordering::Acquire);
        (0..count)
            .map(|idx| {
                // SAFETY: `count` was loaded with Acquire and every slot below
                // `committed_batches` is initialized before publication.
                unsafe { (*self.batches.add(idx).cast::<StoredArrowBatch<T>>()).values_ptr }
            })
            .collect()
    }
}

/// Snapshot of an [`ArrowFixedSizeListVectorStore`].
#[derive(Clone)]
pub struct VectorStoreSnapshot<T: HnswElement = Float32Type> {
    store: Arc<ArrowFixedSizeListVectorStore<T>>,
    visible_len: usize,
    contiguous_values_addr: usize,
}

impl<T: HnswElement> VectorStoreSnapshot<T> {
    /// Materialize the snapshot into Lance flat-storage format.
    pub fn to_record_batch(&self, total_rows: Option<u64>) -> Result<RecordBatch> {
        self.store
            .to_record_batch_with_len(self.visible_len, total_rows)
    }
}

impl<T: HnswElement> VectorSource for VectorStoreSnapshot<T> {
    type Element = T;

    fn len(&self) -> usize {
        self.visible_len
    }

    fn dim(&self) -> usize {
        self.store.dim
    }

    fn distance_type(&self) -> DistanceType {
        self.store.distance_type
    }

    fn row_id(&self, id: u32) -> u64 {
        // HNSW only requests ids from its own graph, which is built from this
        // snapshot's visible prefix. Keep this as a debug-only contract check.
        debug_assert!(
            (id as usize) < self.visible_len,
            "vector id {id} is outside snapshot length {}",
            self.visible_len
        );
        self.store.row_id_at(id)
    }

    fn vector(&self, id: u32) -> &[T::Native] {
        debug_assert!(
            (id as usize) < self.visible_len,
            "vector id {id} is outside snapshot length {}",
            self.visible_len
        );
        if self.contiguous_values_addr != 0 {
            // SAFETY: the HNSW graph passes only ids below this snapshot's
            // length: search caps neighbor ids at it, and inserts check that it
            // covers the range they build (debug builds also check above). The
            // address is set only while batch 0 was the only published batch
            // and contained no skipped null rows, so node id == row offset and
            // the whole visible prefix lies contiguously in that batch's
            // values, which the store `Arc` held by this snapshot keeps alive.
            unsafe {
                let ptr = (self.contiguous_values_addr as *const T::Native)
                    .add(id as usize * self.store.dim);
                return std::slice::from_raw_parts(ptr, self.store.dim);
            }
        }
        self.store.vector_at(id)
    }
}

fn uninit_boxed_slice<T>(len: usize) -> Box<[MaybeUninit<T>]> {
    (0..len)
        .map(|_| MaybeUninit::uninit())
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use half::f16;
    use std::sync::Barrier;

    #[test]
    fn f16_slices_retain_the_original_values_and_row_positions() {
        use arrow_array::Float16Array;

        let values = Float16Array::from(vec![
            f16::ONE,
            f16::ONE,
            f16::ONE,
            f16::ZERO,
            f16::NAN,
            f16::ONE,
            f16::ZERO,
            f16::ONE,
            f16::ONE,
            f16::ONE,
        ]);
        let ptr = values.values().as_ptr();
        let field = Arc::new(Field::new("item", DataType::Float16, true));
        let parent = FixedSizeListArray::try_new(field, 2, Arc::new(values), None).unwrap();

        let store = Arc::new(
            ArrowFixedSizeListVectorStore::<Float16Type>::try_new_typed(8, 4, 2, DistanceType::L2)
                .unwrap(),
        );
        let reserved = ArrowFixedSizeListVectorStore::<Float32Type>::reserved_bytes(8, 4);
        assert_eq!(store.resident_bytes(), reserved);
        let sliced = Arc::new(parent.slice(1, 3));
        assert_eq!(store.append_batch(sliced, 20).unwrap(), 0..2);
        let snapshot = store.snapshot();

        assert_eq!(snapshot.vector(0).as_ptr(), ptr.wrapping_add(2));
        assert_eq!(snapshot.vector(1).as_ptr(), ptr.wrapping_add(6));
        assert_eq!(snapshot.row_id(0), 20);
        assert_eq!(snapshot.row_id(1), 22);

        store
            .append_batch(Arc::new(parent.slice(4, 1)), 23)
            .unwrap();
        drop(parent);
        assert_eq!(snapshot.len(), 2);
        assert_eq!(snapshot.vector(1), &[f16::ZERO, f16::ONE]);
        assert_eq!(store.snapshot().len(), 3);
        assert_eq!(store.resident_bytes(), reserved);
    }

    fn fsl(values: Vec<f32>, dim: usize) -> Arc<FixedSizeListArray> {
        let values = Arc::new(Float32Array::from(values)) as ArrayRef;
        Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                values,
                None,
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_arrow_store_reuses_batches() {
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        let first = fsl(vec![1.0, 2.0, 3.0, 4.0], 2);
        let second = fsl(vec![5.0, 6.0], 2);

        assert_eq!(store.append_batch(first, 10).unwrap(), 0..2);
        assert_eq!(store.append_batch(second, 12).unwrap(), 2..3);

        let snapshot = store.snapshot();
        assert_eq!(snapshot.len(), 3);
        assert_eq!(snapshot.row_id(2), 12);
        assert_eq!(snapshot.vector(1), &[3.0, 4.0]);
        assert_eq!(
            compute_f32_distance(snapshot.vector(0), snapshot.vector(1), DistanceType::L2),
            8.0
        );
    }

    #[test]
    fn test_snapshot_stays_with_visible_prefix_during_commit() {
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        store
            .append_batch(fsl(vec![1.0, 2.0, 3.0, 4.0], 2), 10)
            .unwrap();

        let visible_len_loaded = Arc::new(Barrier::new(2));
        let continue_snapshot = Arc::new(Barrier::new(2));
        let snapshot_store = store.clone();
        let snapshot_visible_len_loaded = visible_len_loaded.clone();
        let snapshot_continue = continue_snapshot.clone();
        let snapshot_thread = std::thread::spawn(move || {
            snapshot_store.snapshot_after_visible_len(|| {
                snapshot_visible_len_loaded.wait();
                snapshot_continue.wait();
            })
        });

        visible_len_loaded.wait();
        store.append_batch(fsl(vec![5.0, 6.0], 2), 12).unwrap();
        continue_snapshot.wait();

        let snapshot = snapshot_thread.join().unwrap();
        assert_eq!(snapshot.len(), 2);
        assert_eq!(snapshot.row_id(1), 11);
        assert_eq!(snapshot.vector(1), &[3.0, 4.0]);
    }

    /// Build a `FixedSizeList<Float32>` where `None` rows are null at the list
    /// level (the representation a tombstone / embedding-less row produces).
    fn fsl_opt(rows: &[Option<Vec<f32>>], dim: usize) -> Arc<FixedSizeListArray> {
        let mut values: Vec<f32> = Vec::new();
        let mut validity: Vec<bool> = Vec::new();
        for r in rows {
            match r {
                Some(v) => {
                    assert_eq!(v.len(), dim);
                    values.extend_from_slice(v);
                    validity.push(true);
                }
                None => {
                    values.extend(std::iter::repeat_n(0.0f32, dim));
                    validity.push(false);
                }
            }
        }
        let values = Arc::new(Float32Array::from(values)) as ArrayRef;
        let nulls = arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from(validity));
        Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                values,
                Some(nulls),
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_append_skips_null_vectors_preserves_mapping() {
        // Mid-batch null: rows [(1,1), null, (3,3)] → two nodes that map back to
        // the *original* offsets 0 and 2 (no off-by-one after the skip).
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        let batch = fsl_opt(&[Some(vec![1.0, 1.0]), None, Some(vec![3.0, 3.0])], 2);
        assert_eq!(
            store.append_batch(batch, 0).unwrap(),
            0..2,
            "two non-null survivors → two contiguous nodes"
        );
        assert_eq!(store.committed_len(), 2);

        // `to_record_batch` exposes each node's row id = its original offset.
        let rb = store.to_record_batch(None).unwrap();
        let row_ids = rb.column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
        let got: Vec<u64> = (0..row_ids.len()).map(|i| row_ids.value(i)).collect();
        assert_eq!(got, vec![0, 2], "node→row mapping skips the null row");

        let snapshot = store.snapshot();
        assert_eq!(snapshot.vector(0), &[1.0, 1.0]);
        assert_eq!(snapshot.vector(1), &[3.0, 3.0]);
        assert_eq!(snapshot.row_id(0), 0);
        assert_eq!(snapshot.row_id(1), 2);
    }

    #[test]
    fn test_append_skips_null_vectors_offsets_with_row_id_start() {
        // The survivor's original offset is added to `row_id_start`.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        // rows at row_id_start=100: [null, (2,2)] → one node, row id 100+1.
        let batch = fsl_opt(&[None, Some(vec![2.0, 2.0])], 2);
        assert_eq!(store.append_batch(batch, 100).unwrap(), 0..1);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.row_id(0), 101);
        assert_eq!(snapshot.vector(0), &[2.0, 2.0]);
    }

    #[test]
    fn test_append_all_null_batch_is_empty_range() {
        // All-null batch (e.g. an all-tombstone memtable) adds no node.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        let batch = fsl_opt(&[None, None], 2);
        assert!(
            store.append_batch(batch, 0).unwrap().is_empty(),
            "all-null batch yields an empty node range"
        );
        assert_eq!(store.committed_len(), 0);
    }

    #[test]
    fn test_concurrent_appends_are_serialized() {
        const WRITERS: usize = 8;
        const APPENDS_PER_WRITER: usize = 50;
        const ROWS: usize = WRITERS * APPENDS_PER_WRITER;
        let store = Arc::new(
            ArrowFixedSizeListVectorStore::try_new(ROWS, ROWS, 2, DistanceType::L2).unwrap(),
        );
        let start = Arc::new(Barrier::new(WRITERS));
        let writers: Vec<_> = (0..WRITERS)
            .map(|writer| {
                let store = store.clone();
                let start = start.clone();
                std::thread::spawn(move || {
                    start.wait();
                    (0..APPENDS_PER_WRITER)
                        .map(|append| {
                            let row_id = (writer * APPENDS_PER_WRITER + append) as u64;
                            let vector = vec![row_id as f32, -(row_id as f32)];
                            (row_id, store.append_batch(fsl(vector, 2), row_id).unwrap())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let appended: Vec<_> = writers
            .into_iter()
            .flat_map(|writer| writer.join().unwrap())
            .collect();

        // Each append got its own one-row range, and the store holds what that
        // append wrote there.
        let snapshot = store.snapshot();
        assert_eq!(snapshot.len(), ROWS);
        for (row_id, ids) in appended {
            assert_eq!(ids.len(), 1);
            assert_eq!(snapshot.row_id(ids.start), row_id);
            assert_eq!(
                snapshot.vector(ids.start),
                &[row_id as f32, -(row_id as f32)]
            );
        }
    }

    // The row id overflow below panics only where overflow checks are on.
    #[cfg(debug_assertions)]
    #[test]
    fn test_append_after_a_panicked_append() {
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        // The second row's id overflows after the first row's slots are written.
        let abandoned = fsl(vec![1.0, 2.0, 3.0, 4.0], 2);
        let append = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            store.append_batch(abandoned.clone(), u64::MAX)
        }));
        assert!(append.is_err());
        assert_eq!(store.committed_len(), 0);

        // The poisoned lock does not block the next append, which reuses the slots.
        assert_eq!(store.append_batch(fsl(vec![5.0, 6.0], 2), 7).unwrap(), 0..1);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.row_id(0), 7);
        assert_eq!(snapshot.vector(0), &[5.0, 6.0]);

        drop(snapshot);
        drop(store);
        assert_eq!(
            Arc::strong_count(&abandoned),
            1,
            "the panicked append left a reference to its batch behind"
        );
    }

    fn distinct_buffer_bytes<'a>(
        arrays: impl IntoIterator<Item = &'a FixedSizeListArray>,
    ) -> usize {
        use std::collections::HashSet;

        fn walk(data: &arrow::array::ArrayData, seen: &mut HashSet<usize>, total: &mut usize) {
            for buffer in data.buffers() {
                if seen.insert(buffer.data_ptr().as_ptr() as usize) {
                    *total += buffer.capacity().max(buffer.len());
                }
            }
            if let Some(nulls) = data.nulls()
                && seen.insert(nulls.buffer().data_ptr().as_ptr() as usize)
            {
                *total += nulls.buffer().capacity().max(nulls.buffer().len());
            }
            for child in data.child_data() {
                walk(child, seen, total);
            }
        }

        let mut seen = HashSet::new();
        let mut total = 0;
        for arr in arrays {
            walk(&arr.to_data(), &mut seen, &mut total);
        }
        total
    }

    fn values_ptr_of(arr: &FixedSizeListArray) -> *const f32 {
        arr.values().as_primitive::<Float32Type>().values().as_ptr()
    }

    #[test]
    fn test_append_mixed_null_is_zero_copy_and_disables_contiguous_fast_path() {
        struct MixedNullCase<'a> {
            label: &'a str,
            rows: &'a [Option<Vec<f32>>],
            expected_row_ids: &'a [u64],
            expected_vecs: &'a [&'a [f32]],
        }
        let cases = [
            MixedNullCase {
                label: "leading null",
                rows: &[None, Some(vec![1.0, 2.0]), Some(vec![3.0, 4.0])],
                expected_row_ids: &[11, 12],
                expected_vecs: &[&[1.0, 2.0], &[3.0, 4.0]],
            },
            MixedNullCase {
                label: "interior null",
                rows: &[Some(vec![1.0, 2.0]), None, Some(vec![3.0, 4.0])],
                expected_row_ids: &[10, 12],
                expected_vecs: &[&[1.0, 2.0], &[3.0, 4.0]],
            },
            MixedNullCase {
                label: "trailing null",
                rows: &[Some(vec![1.0, 2.0]), Some(vec![3.0, 4.0]), None],
                expected_row_ids: &[10, 11],
                expected_vecs: &[&[1.0, 2.0], &[3.0, 4.0]],
            },
        ];

        for MixedNullCase {
            label,
            rows,
            expected_row_ids,
            expected_vecs,
        } in cases
        {
            let store = Arc::new(
                ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap(),
            );
            let batch = fsl_opt(rows, 2);
            let input_ptr = values_ptr_of(&batch);

            assert_eq!(
                store.append_batch(batch.clone(), 10).unwrap(),
                0..expected_vecs.len() as u32,
                "{label}"
            );
            assert_eq!(
                Arc::strong_count(&batch),
                2,
                "{label}: store must retain input Arc without copying"
            );
            assert_eq!(
                store.stored_values_ptrs(),
                vec![input_ptr],
                "{label}: stored values_ptr must alias input buffer"
            );
            assert!(
                Arc::ptr_eq(&store.stored_arrays()[0], &batch),
                "{label}: stored array must be the input Arc"
            );

            let snapshot = store.snapshot();
            assert_eq!(
                snapshot.contiguous_values_addr, 0,
                "{label}: single mixed-null batch must disable contiguous fast path"
            );
            for (id, (&expected_row_id, &expected_vec)) in expected_row_ids
                .iter()
                .zip(expected_vecs.iter())
                .enumerate()
            {
                assert_eq!(snapshot.row_id(id as u32), expected_row_id, "{label}");
                assert_eq!(snapshot.vector(id as u32), expected_vec, "{label}");
            }
        }
    }

    #[test]
    fn test_single_batch_contiguous_fast_path_preserved_for_all_valid() {
        // 1. Plain all-valid single batch.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 4, 2, DistanceType::L2).unwrap());
        let batch = fsl(vec![1.0, 2.0, 3.0, 4.0], 2);
        let ptr = values_ptr_of(&batch);
        assert_eq!(store.append_batch(batch, 0).unwrap(), 0..2);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.contiguous_values_addr, ptr as usize);
        assert_eq!(snapshot.vector(0), &[1.0, 2.0]);
        assert_eq!(snapshot.vector(1), &[3.0, 4.0]);

        // 2. All-null batch followed by all-valid batch still uses slot 0 and
        // enables the contiguous fast path.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 4, 2, DistanceType::L2).unwrap());
        assert!(
            store
                .append_batch(fsl_opt(&[None, None], 2), 0)
                .unwrap()
                .is_empty()
        );
        let valid = fsl(vec![7.0, 8.0, 9.0, 10.0], 2);
        let valid_ptr = values_ptr_of(&valid);
        assert_eq!(store.append_batch(valid, 20).unwrap(), 0..2);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.contiguous_values_addr, valid_ptr as usize);
        assert_eq!(snapshot.row_id(0), 20);
        assert_eq!(snapshot.row_id(1), 21);
        assert_eq!(snapshot.vector(1), &[9.0, 10.0]);

        // 3. All-valid slice of a nullable parent (nulls exist only outside the
        // slice, so `nulls()` is `Some` while `null_count() == 0`).
        let parent = fsl_opt(
            &[None, Some(vec![10.0, 11.0]), Some(vec![12.0, 13.0]), None],
            2,
        );
        let sliced = Arc::new(parent.slice(1, 2));
        assert!(sliced.nulls().is_some());
        assert_eq!(sliced.null_count(), 0);
        let sliced_ptr = values_ptr_of(&sliced);
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 4, 2, DistanceType::L2).unwrap());
        assert_eq!(store.append_batch(sliced, 50).unwrap(), 0..2);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.contiguous_values_addr, sliced_ptr as usize);
        assert_eq!(snapshot.row_id(0), 50);
        assert_eq!(snapshot.row_id(1), 51);
        assert_eq!(snapshot.vector(0), &[10.0, 11.0]);
        assert_eq!(snapshot.vector(1), &[12.0, 13.0]);
    }

    #[test]
    fn test_append_sliced_mixed_null_and_all_null_batches() {
        // 10-row parent with nulls at non-byte-aligned bit positions.
        let parent = fsl_opt(
            &[
                Some(vec![0.0, 0.1]), // 0
                None,                 // 1
                Some(vec![2.0, 2.1]), // 2
                None,                 // 3
                None,                 // 4
                Some(vec![5.0, 5.1]), // 5
                Some(vec![6.0, 6.1]), // 6
                None,                 // 7
                Some(vec![8.0, 8.1]), // 8
                Some(vec![9.0, 9.1]), // 9
            ],
            2,
        );
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(16, 8, 2, DistanceType::L2).unwrap());

        // Slice [1..6): [None, 2, None, None, 5] -> bit offset 1, survivors at local offsets 1 and 4.
        let slice_a = Arc::new(parent.slice(1, 5));
        let ptr_a = values_ptr_of(&slice_a);
        assert_eq!(store.append_batch(slice_a.clone(), 100).unwrap(), 0..2);
        assert_eq!(store.stored_values_ptrs(), vec![ptr_a]);
        assert_eq!(store.snapshot().contiguous_values_addr, 0);

        // Slice [3..5): all-null slice -> publishes nothing and retains no batch.
        let slice_null = Arc::new(parent.slice(3, 2));
        assert!(
            store
                .append_batch(slice_null.clone(), 200)
                .unwrap()
                .is_empty()
        );
        assert_eq!(Arc::strong_count(&slice_null), 1);
        assert_eq!(store.stored_arrays().len(), 1);

        // Slice [5..10): [5, 6, None, 8, 9] -> bit offset 5, survivors at local offsets 0, 1, 3, 4.
        let slice_b = Arc::new(parent.slice(5, 5));
        let ptr_b = values_ptr_of(&slice_b);
        assert_eq!(store.append_batch(slice_b.clone(), 300).unwrap(), 2..6);
        assert_eq!(store.stored_values_ptrs(), vec![ptr_a, ptr_b]);

        let snapshot = store.snapshot();
        assert_eq!(snapshot.len(), 6);
        let expected_ids = [101u64, 104, 300, 301, 303, 304];
        let expected_vecs: [&[f32]; 6] = [
            &[2.0, 2.1],
            &[5.0, 5.1],
            &[5.0, 5.1],
            &[6.0, 6.1],
            &[8.0, 8.1],
            &[9.0, 9.1],
        ];
        for i in 0..6 {
            assert_eq!(snapshot.row_id(i as u32), expected_ids[i]);
            assert_eq!(snapshot.vector(i as u32), expected_vecs[i]);
        }

        // Flush/save parity: `to_record_batch` matches both forward and reversed row IDs.
        let rb = store.to_record_batch(None).unwrap();
        let rb_ids = rb
            .column(0)
            .as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(rb_ids.values().as_ref(), &expected_ids);
        let rb_vecs = rb.column(1).as_fixed_size_list();
        assert_eq!(rb_vecs.null_count(), 0);
        for (i, expected) in expected_vecs.iter().enumerate() {
            let v = rb_vecs.value(i);
            assert_eq!(v.as_primitive::<Float32Type>().values().as_ref(), *expected);
        }

        let rb_rev = snapshot.to_record_batch(Some(400)).unwrap();
        let rev_ids = rb_rev
            .column(0)
            .as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(rev_ids.values().as_ref(), &[298u64, 295, 99, 98, 96, 95]);
    }

    #[test]
    fn test_mixed_null_retained_bytes_batch_store_and_standalone_post_drop() {
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;

        const ROWS: usize = 2048;
        const DIM: usize = 128;
        const EXPECTED_VALUES_BYTES: usize = ROWS * DIM * std::mem::size_of::<f32>();

        let make_batch =
            |null_pattern: &dyn Fn(usize) -> bool| -> (RecordBatch, Arc<FixedSizeListArray>) {
                let values: Vec<f32> = (0..ROWS * DIM).map(|i| (i % 97) as f32).collect();
                let validity: Vec<bool> = (0..ROWS).map(null_pattern).collect();
                let has_null = validity.iter().any(|&v| !v);
                let nulls = has_null.then(|| {
                    arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from(validity))
                });
                let fsl = Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        DIM as i32,
                        Arc::new(Float32Array::from(values)) as ArrayRef,
                        nulls,
                    )
                    .unwrap(),
                );
                let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                    "vector",
                    fsl.data_type().clone(),
                    true,
                )]));
                let rb = RecordBatch::try_new(schema, vec![fsl.clone() as ArrayRef]).unwrap();
                (rb, fsl)
            };

        // Scenario 1: MemTable / BatchStore-backed ownership.
        // BatchStore owns and charges the original buffers; ArrowFixedSizeListVectorStore
        // must add 0 duplicate vector bytes across all-valid, dense mixed-null,
        // sparse mixed-null, and all-null batches.
        for (label, pattern, expected_valid) in [
            ("all-valid", (&|_| true) as &dyn Fn(usize) -> bool, ROWS),
            ("dense-mixed-null (1 null)", &|i| i != 7, ROWS - 1),
            ("sparse-mixed-null (1 valid)", &|i| i == 1024, 1),
            ("all-null", &|_| false, 0),
        ] {
            let (rb, fsl) = make_batch(pattern);
            let input_bytes = distinct_buffer_bytes([fsl.as_ref()]);
            assert!(input_bytes >= EXPECTED_VALUES_BYTES);

            let batch_store = BatchStore::with_capacity(4);
            batch_store.append(rb).unwrap();
            let vec_store = Arc::new(
                ArrowFixedSizeListVectorStore::try_new(ROWS, 4, DIM, DistanceType::L2).unwrap(),
            );
            let stored_fsl = Arc::new(
                batch_store
                    .get_batch(0)
                    .unwrap()
                    .column(0)
                    .as_fixed_size_list()
                    .clone(),
            );
            // Drop caller's original local handle; BatchStore still owns the batch.
            drop(fsl);

            let range = vec_store.append_batch(stored_fsl, 0).unwrap();
            assert_eq!(range.len(), expected_valid, "{label}");
            assert_eq!(
                vec_store.resident_bytes(),
                ArrowFixedSizeListVectorStore::<Float32Type>::reserved_bytes(ROWS, 4),
                "{label}: resident_bytes stays slab-only"
            );

            let batch_store_fsl = batch_store
                .get_batch(0)
                .unwrap()
                .column(0)
                .as_fixed_size_list();
            let stored_arrays = vec_store.stored_arrays();
            let mut all_arrays: Vec<&FixedSizeListArray> = vec![batch_store_fsl];
            all_arrays.extend(stored_arrays.iter().map(|a| a.as_ref()));
            let combined_distinct = distinct_buffer_bytes(all_arrays);
            assert_eq!(
                combined_distinct, input_bytes,
                "{label}: combined BatchStore + VectorStore distinct buffer bytes must add 0 duplicate payload"
            );
            assert_eq!(
                batch_store.retained_bytes(),
                input_bytes,
                "{label}: BatchStore::retained_bytes already charges the full buffer"
            );
        }

        // Scenario 2: Standalone (no BatchStore) post-drop retention.
        // - All-null retains 0 bytes after caller drops input.
        // - Dense and sparse mixed-null retain the single original backing buffer
        //   by reference (0 duplicate copy bytes; sparse pins original buffer just
        //   like a 1-row slice of an all-valid batch).
        for (label, pattern, expected_batches, expected_retained) in [
            (
                "standalone all-null",
                (&|_| false) as &dyn Fn(usize) -> bool,
                0usize,
                0usize,
            ),
            (
                "standalone dense-mixed-null",
                &|i| i != 7,
                1,
                EXPECTED_VALUES_BYTES,
            ),
            (
                "standalone sparse-mixed-null",
                &|i| i == 1024,
                1,
                EXPECTED_VALUES_BYTES,
            ),
        ] {
            let (_rb, fsl) = make_batch(pattern);
            let orig_ptr = values_ptr_of(&fsl);
            let orig_total = distinct_buffer_bytes([fsl.as_ref()]);
            let vec_store = Arc::new(
                ArrowFixedSizeListVectorStore::try_new(ROWS, 4, DIM, DistanceType::L2).unwrap(),
            );
            vec_store.append_batch(fsl, 0).unwrap();
            // Drop `_rb` so only `vec_store` holds any reference.
            drop(_rb);

            let stored = vec_store.stored_arrays();
            assert_eq!(stored.len(), expected_batches, "{label}");
            let post_drop_bytes = distinct_buffer_bytes(stored.iter().map(|a| a.as_ref()));
            if expected_batches == 0 {
                assert_eq!(post_drop_bytes, expected_retained, "{label}");
            } else {
                assert_eq!(post_drop_bytes, orig_total, "{label}");
                assert!(post_drop_bytes >= expected_retained, "{label}");
                assert_eq!(vec_store.stored_values_ptrs(), vec![orig_ptr], "{label}");
            }
        }
    }

    #[test]
    fn test_snapshot_stays_with_visible_prefix_during_mixed_null_commit() {
        // Case 1: batch 0 is mixed-null, batch 1 commits concurrently.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        store
            .append_batch(
                fsl_opt(&[None, Some(vec![1.0, 2.0]), None, Some(vec![3.0, 4.0])], 2),
                10,
            )
            .unwrap();

        let visible_len_loaded = Arc::new(Barrier::new(2));
        let continue_snapshot = Arc::new(Barrier::new(2));
        let snapshot_store = store.clone();
        let snapshot_visible_len_loaded = visible_len_loaded.clone();
        let snapshot_continue = continue_snapshot.clone();
        let snapshot_thread = std::thread::spawn(move || {
            snapshot_store.snapshot_after_visible_len(|| {
                snapshot_visible_len_loaded.wait();
                snapshot_continue.wait();
            })
        });

        visible_len_loaded.wait();
        store
            .append_batch(fsl_opt(&[Some(vec![5.0, 6.0]), None], 2), 20)
            .unwrap();
        continue_snapshot.wait();

        let snapshot = snapshot_thread.join().unwrap();
        assert_eq!(snapshot.len(), 2);
        assert_eq!(snapshot.contiguous_values_addr, 0);
        assert_eq!(snapshot.row_id(0), 11);
        assert_eq!(snapshot.row_id(1), 13);
        assert_eq!(snapshot.vector(0), &[1.0, 2.0]);
        assert_eq!(snapshot.vector(1), &[3.0, 4.0]);

        // Case 2: empty store when snapshot loads visible_len == 0 while mixed-null
        // batch 0 commits concurrently; snapshot stays empty with fast path off.
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        let visible_len_loaded = Arc::new(Barrier::new(2));
        let continue_snapshot = Arc::new(Barrier::new(2));
        let snapshot_store = store.clone();
        let snapshot_visible_len_loaded = visible_len_loaded.clone();
        let snapshot_continue = continue_snapshot.clone();
        let snapshot_thread = std::thread::spawn(move || {
            snapshot_store.snapshot_after_visible_len(|| {
                snapshot_visible_len_loaded.wait();
                snapshot_continue.wait();
            })
        });

        visible_len_loaded.wait();
        store.append_batch(fsl(vec![1.0, 2.0], 2), 0).unwrap();
        continue_snapshot.wait();

        let snapshot = snapshot_thread.join().unwrap();
        assert_eq!(snapshot.len(), 0);
        assert_eq!(snapshot.contiguous_values_addr, 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn test_append_mixed_null_after_a_panicked_append() {
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        // First valid row is at offset 1 -> `u64::MAX + 1` panics on overflow.
        let abandoned = fsl_opt(&[None, Some(vec![1.0, 2.0]), Some(vec![3.0, 4.0])], 2);
        let append = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            store.append_batch(abandoned.clone(), u64::MAX)
        }));
        assert!(append.is_err());
        assert_eq!(store.committed_len(), 0);
        assert!(store.stored_arrays().is_empty());

        // Subsequent append reuses slot 0 cleanly.
        assert_eq!(
            store
                .append_batch(fsl_opt(&[None, Some(vec![5.0, 6.0])], 2), 7)
                .unwrap(),
            0..1
        );
        let snapshot = store.snapshot();
        assert_eq!(snapshot.row_id(0), 8);
        assert_eq!(snapshot.vector(0), &[5.0, 6.0]);

        drop(snapshot);
        drop(store);
        assert_eq!(
            Arc::strong_count(&abandoned),
            1,
            "the panicked mixed-null append left a reference to its batch behind"
        );
    }

    #[test]
    fn test_append_skips_nonfinite_child_null_and_cosine_zero_rows() {
        // L2 & Dot: outer null, child null, NaN, +inf, -inf are skipped; [0.0, 0.0] is valid.
        for metric in [DistanceType::L2, DistanceType::Dot] {
            let store = Arc::new(ArrowFixedSizeListVectorStore::try_new(16, 4, 2, metric).unwrap());
            let batch = Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    [
                        Some([Some(f32::NAN), Some(1.0)]),          // row 0: NaN -> skip
                        Some([Some(0.0), Some(0.0)]),               // row 1: zero -> keep (id 0)
                        Some([Some(f32::INFINITY), Some(2.0)]),     // row 2: +inf -> skip
                        Some([Some(3.0), None]),                    // row 3: child null -> skip
                        None,                                       // row 4: outer null -> skip
                        Some([Some(f32::NEG_INFINITY), Some(4.0)]), // row 5: -inf -> skip
                        Some([Some(5.0), Some(6.0)]),               // row 6: finite -> keep (id 1)
                    ],
                    2,
                ),
            );
            let range = store.append_batch(batch.clone(), 100).unwrap();
            assert_eq!(range, 0..2);
            let snapshot = store.snapshot();
            // Single batch skipped rows even if outer null_count were 0, so contiguous fast path MUST be off.
            assert_eq!(snapshot.contiguous_values_addr, 0);
            assert_eq!(snapshot.len(), 2);
            assert_eq!(snapshot.row_id(0), 101);
            assert_eq!(snapshot.vector(0), &[0.0, 0.0]);
            assert_eq!(snapshot.row_id(1), 106);
            assert_eq!(snapshot.vector(1), &[5.0, 6.0]);
        }

        // Cosine: [0.0, 0.0] and subnormal [1e-25, 0.0] (f32 norm underflow) are skipped,
        // while [Some(3.0), None] (backing [3.0, 0.0], normalize_fsl drops child nulls) is KEPT!
        let store = Arc::new(
            ArrowFixedSizeListVectorStore::try_new(16, 4, 2, DistanceType::Cosine).unwrap(),
        );
        let batch = Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                [
                    Some([Some(0.0), Some(0.0)]),           // row 0: zero norm -> skip
                    Some([Some(1e-25), Some(0.0)]),         // row 1: f32 norm_sq underflow -> skip
                    Some([Some(f32::NAN), Some(1.0)]),      // row 2: NaN -> skip
                    Some([Some(f32::INFINITY), Some(1.0)]), // row 3: +inf -> skip
                    Some([Some(3.0), None]), // row 4: child null, backing [3.0, 0.0] -> keep (id 0)
                    Some([None, None]),      // row 5: backing [0.0, 0.0] -> skip
                    None,                    // row 6: outer null -> skip
                    Some([Some(1.0), Some(2.0)]), // row 7: finite -> keep (id 1)
                ],
                2,
            ),
        );
        let range = store.append_batch(batch, 50).unwrap();
        assert_eq!(range, 0..2);
        let snapshot = store.snapshot();
        assert_eq!(snapshot.contiguous_values_addr, 0);
        assert_eq!(snapshot.row_id(0), 54);
        assert_eq!(snapshot.vector(0), &[3.0, 0.0]);
        assert_eq!(snapshot.row_id(1), 57);
        assert_eq!(snapshot.vector(1), &[1.0, 2.0]);
    }

    #[test]
    fn test_cosine_child_null_garbage_zero_filled_and_filtered() {
        let nulls = arrow_buffer::NullBuffer::from(vec![true, false, true, false, true, false]);
        let item_f32 = Arc::new(Field::new("item", DataType::Float32, true));
        let values_f32 = PrimitiveArray::<Float32Type>::new(
            arrow_buffer::ScalarBuffer::from(vec![0.0f32, 100.0, 3.0, 100.0, 1.0, f32::NAN]),
            Some(nulls.clone()),
        );
        let batch_f32 = Arc::new(
            FixedSizeListArray::try_new(item_f32, 2, Arc::new(values_f32.clone()), None).unwrap(),
        );
        assert!(!is_fsl_row_eligible::<Float32Type>(
            &batch_f32,
            &values_f32,
            2,
            0,
            DistanceType::Cosine
        ));
        assert!(is_fsl_row_eligible::<Float32Type>(
            &batch_f32,
            &values_f32,
            2,
            1,
            DistanceType::Cosine
        ));
        assert!(is_fsl_row_eligible::<Float32Type>(
            &batch_f32,
            &values_f32,
            2,
            2,
            DistanceType::Cosine
        ));
        assert!(!all_fsl_rows_eligible::<Float32Type>(
            &batch_f32,
            &values_f32,
            2,
            DistanceType::Cosine
        ));
        assert_eq!(
            count_fsl_eligible_rows::<Float32Type>(&batch_f32, 2, DistanceType::Cosine).unwrap(),
            2
        );
        let store_f32 = Arc::new(
            ArrowFixedSizeListVectorStore::<Float32Type>::try_new(8, 2, 2, DistanceType::Cosine)
                .unwrap(),
        );
        let range = store_f32.append_batch(batch_f32, 10).unwrap();
        assert_eq!(range, 0..2);
        let snap = store_f32.snapshot();
        assert_eq!(snap.row_id(0), 11);
        assert_eq!(snap.vector(0), &[3.0, 0.0]);
        assert_eq!(snap.row_id(1), 12);
        assert_eq!(snap.vector(1), &[1.0, 0.0]);

        let item_f16 = Arc::new(Field::new("item", DataType::Float16, true));
        let values_f16 = PrimitiveArray::<Float16Type>::new(
            arrow_buffer::ScalarBuffer::from(vec![
                f16::from_f32(0.0),
                f16::from_f32(100.0),
                f16::from_f32(3.0),
                f16::from_f32(100.0),
                f16::from_f32(1.0),
                f16::NAN,
            ]),
            Some(nulls),
        );
        let batch_f16 = Arc::new(
            FixedSizeListArray::try_new(item_f16, 2, Arc::new(values_f16.clone()), None).unwrap(),
        );
        assert!(!is_fsl_row_eligible::<Float16Type>(
            &batch_f16,
            &values_f16,
            2,
            0,
            DistanceType::Cosine
        ));
        assert!(!all_fsl_rows_eligible::<Float16Type>(
            &batch_f16,
            &values_f16,
            2,
            DistanceType::Cosine
        ));
        assert_eq!(
            count_fsl_eligible_rows::<Float16Type>(&batch_f16, 2, DistanceType::Cosine).unwrap(),
            2
        );
        let store_f16 = Arc::new(
            ArrowFixedSizeListVectorStore::<Float16Type>::try_new_typed(
                8,
                2,
                2,
                DistanceType::Cosine,
            )
            .unwrap(),
        );
        let range = store_f16.append_batch(batch_f16, 20).unwrap();
        assert_eq!(range, 0..2);
        let snap = store_f16.snapshot();
        assert_eq!(snap.row_id(0), 21);
        assert_eq!(snap.vector(0), &[f16::from_f32(3.0), f16::from_f32(0.0)]);
        assert_eq!(snap.row_id(1), 22);
        assert_eq!(snap.vector(1), &[f16::from_f32(1.0), f16::from_f32(0.0)]);

        // S1: no raw NaN anywhere; all_fsl_rows_eligible must still return false
        // when child nulls exist in Cosine mode.
        let no_nan_nulls = arrow_buffer::NullBuffer::from(vec![true, false, true, false]);
        let no_nan_values = PrimitiveArray::<Float32Type>::new(
            arrow_buffer::ScalarBuffer::from(vec![0.0f32, 100.0, 3.0, 100.0]),
            Some(no_nan_nulls),
        );
        let no_nan_batch = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(no_nan_values.clone()),
                None,
            )
            .unwrap(),
        );
        assert!(!all_fsl_rows_eligible::<Float32Type>(
            &no_nan_batch,
            &no_nan_values,
            2,
            DistanceType::Cosine
        ));
        assert_eq!(
            count_fsl_eligible_rows::<Float32Type>(&no_nan_batch, 2, DistanceType::Cosine).unwrap(),
            1
        );
    }

    #[test]
    fn test_cosine_outer_null_only_stays_zero_copy_and_child_null_copy_charged() {
        let store = Arc::new(
            ArrowFixedSizeListVectorStore::try_new(8, 4, 2, DistanceType::Cosine).unwrap(),
        );
        let reserved = ArrowFixedSizeListVectorStore::<Float32Type>::reserved_bytes(8, 4);
        assert_eq!(store.resident_bytes(), reserved);

        let outer_null_only = Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                [
                    Some([Some(1.0), Some(2.0)]),
                    None,
                    Some([Some(3.0), Some(4.0)]),
                ],
                2,
            ),
        );
        assert_eq!(outer_null_only.values().null_count(), 2);
        let input_ptr = outer_null_only
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .as_ptr();
        assert_eq!(store.append_batch(outer_null_only, 10).unwrap(), 0..2);
        let snap = store.snapshot();
        assert_eq!(snap.vector(0).as_ptr(), input_ptr);
        assert_eq!(store.resident_bytes(), reserved);

        let child_null_values = PrimitiveArray::<Float32Type>::new(
            arrow_buffer::ScalarBuffer::from(vec![3.0f32, 100.0]),
            Some(arrow_buffer::NullBuffer::from(vec![true, false])),
        );
        let child_null_batch = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(child_null_values),
                None,
            )
            .unwrap(),
        );
        assert_eq!(store.append_batch(child_null_batch, 20).unwrap(), 2..3);
        let snap2 = store.snapshot();
        assert_eq!(snap2.vector(2), &[3.0, 0.0]);
        assert_eq!(
            store.resident_bytes(),
            reserved + 2 * std::mem::size_of::<f32>()
        );
    }

    #[test]
    fn test_single_no_null_batch_with_skipped_nonfinite_disables_contiguous_fast_path() {
        // Regression guard for `snapshot_after_visible_len`: a batch with `null_count() == 0`
        // that skips row 0 (`[+inf, 1.0]`) has `visible_len == 2 < batch0._array.len() == 3`.
        // Had `contiguous_values_addr` stayed non-zero, `snapshot.vector(0)` would read `[+inf, 1.0]`!
        let store =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 2, 2, DistanceType::L2).unwrap());
        let batch = fsl(vec![f32::INFINITY, 1.0, 2.0, 3.0, 4.0, 5.0], 2);
        assert_eq!(batch.null_count(), 0);
        let range = store.append_batch(batch, 10).unwrap();
        assert_eq!(range, 0..2);

        let snapshot = store.snapshot();
        assert_eq!(snapshot.contiguous_values_addr, 0);
        assert_eq!(snapshot.row_id(0), 11);
        assert_eq!(snapshot.vector(0), &[2.0, 3.0]);
        assert_eq!(snapshot.row_id(1), 12);
        assert_eq!(snapshot.vector(1), &[4.0, 5.0]);
    }

    #[test]
    fn test_all_ineligible_batch_consumes_no_slot_and_preserves_slot0_fast_path() {
        // `max_batches = 1`: an all-ineligible batch must neither retain its Arc nor
        // consume the sole batch slot, and the subsequent clean batch must still get
        // the slot-0 `contiguous_values_addr` fast path.
        let store = Arc::new(
            ArrowFixedSizeListVectorStore::try_new(8, 1, 2, DistanceType::Cosine).unwrap(),
        );
        let bad = fsl(
            vec![
                f32::NAN,
                1.0,
                f32::INFINITY,
                2.0,
                0.0,
                0.0,
                f32::NEG_INFINITY,
                3.0,
            ],
            2,
        );
        assert_eq!(store.append_batch(bad.clone(), 0).unwrap(), 0..0);
        assert_eq!(store.committed_len(), 0);
        assert!(store.stored_arrays().is_empty());
        assert_eq!(Arc::strong_count(&bad), 1);

        let good = fsl(vec![1.0, 0.0, 0.0, 1.0], 2);
        assert_eq!(store.append_batch(good, 10).unwrap(), 0..2);
        let snapshot = store.snapshot();
        assert_ne!(snapshot.contiguous_values_addr, 0);
        assert_eq!(snapshot.row_id(0), 10);
        assert_eq!(snapshot.vector(0), &[1.0, 0.0]);
        assert_eq!(snapshot.row_id(1), 11);
        assert_eq!(snapshot.vector(1), &[0.0, 1.0]);

        // Also verify sliced array where non-finite/null values sit OUTSIDE the slice
        // preserves `contiguous_values_addr != 0`.
        let store2 =
            Arc::new(ArrowFixedSizeListVectorStore::try_new(8, 1, 2, DistanceType::L2).unwrap());
        let parent = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [
                None,
                Some([Some(f32::NAN), Some(1.0)]),
                Some([Some(f32::INFINITY), Some(2.0)]),
                Some([Some(7.0), Some(8.0)]),
                Some([Some(9.0), Some(10.0)]),
                Some([Some(11.0), None]),
            ],
            2,
        );
        // Non-byte-aligned slice offset 3, length 2: both rows inside the slice are finite & valid.
        let sliced = Arc::new(parent.slice(3, 2));
        assert_eq!(store2.append_batch(sliced, 40).unwrap(), 0..2);
        let snap2 = store2.snapshot();
        assert_ne!(snap2.contiguous_values_addr, 0);
        assert_eq!(snap2.row_id(0), 40);
        assert_eq!(snap2.vector(0), &[7.0, 8.0]);
        assert_eq!(snap2.row_id(1), 41);
        assert_eq!(snap2.vector(1), &[9.0, 10.0]);
    }
}
