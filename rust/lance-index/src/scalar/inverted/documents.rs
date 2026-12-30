// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Typed document-side state for partitioned FTS indices.
//!
//! Posting lists use dense, partition-local document identifiers.  This module
//! keeps that identity separate from dataset-version row addresses so scoring
//! never has to infer which value a numeric slot represents.

use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_ids_async};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, Weak};

use super::search_memory::{FtsSearchMemory, PostingAllocations, reserve_bytes};
use arc_swap::ArcSwapWeak;
use arrow::buffer::ScalarBuffer;
use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array};
use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool, MemoryReservation};
use lance_core::cache::{CacheKey, CacheLoadOrigin, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_io::storage::Path;
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use crate::FtsPrewarmDocumentStatus;
use crate::scalar::lance_format::index_payload_budget;
use crate::scalar::{IndexReader, IndexStore, OldIndexDataFilter, RowIdRemapper};

use super::index::{
    DocSet, NUM_TOKEN_COL, count_row_id_runs, dequantize_doc_length, doc_index_storage_column,
    fetch_active_warm_ram_entry, quantize_doc_length,
};
use uuid::Uuid;

/// The column holding each document's identity in a `docs.lance` file.
///
/// From [`INVERTED_ROW_ADDR_DOMAIN_VERSION`](super::INVERTED_ROW_ADDR_DOMAIN_VERSION)
/// a segment stores physical row addresses and names the column [`ROW_ADDR`];
/// a segment persisted before it stores row ids in [`ROW_ID`].
///
/// Resolved from the file's own schema rather than from the index version, so
/// one reader serves both without threading the version to every read site.
/// The names are what makes the two distinguishable at all: the values are
/// `u64` either way, so a file whose column disagrees with its declared
/// version fails here on a missing column instead of silently reinterpreting
/// addresses as ids.
pub(super) fn docs_identity_column_of(reader: &dyn IndexReader) -> Result<&'static str> {
    if reader.schema().field(ROW_ADDR).is_some() {
        Ok(ROW_ADDR)
    } else if reader.schema().field(ROW_ID).is_some() {
        Ok(ROW_ID)
    } else {
        Err(Error::invalid_input(format!(
            "docs file has neither a {ROW_ADDR} nor a {ROW_ID} column; it cannot identify its \
             documents"
        )))
    }
}

/// Schema metadata key persisted in every modern `docs.lance` partition.
pub(super) const TOTAL_TOKENS_KEY: &str = "total_tokens";

/// Candidate-side document reads stay sparse below this share of a partition.
/// Larger selections amortize one dense column read and populate the reusable
/// document cache for subsequent queries.
const SPARSE_DOCUMENT_READ_PERCENT: usize = 10;

/// Dense, immutable document identity inside one FTS partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct DocId(u32);

impl DocId {
    pub(crate) fn new(value: u32) -> Self {
        Self(value)
    }

    pub(crate) fn get(self) -> u32 {
        self.0
    }

    fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Immutable corpus statistics for one partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionStats {
    pub(crate) num_docs: usize,
    pub(crate) total_tokens: u64,
}

/// One partition's immutable `DocId -> row address` column.
///
/// The independently weighed cache entry is the only long-lived owner. The
/// address projection keeps a weak handle and query-local guards upgrade it,
/// so cache eviction releases the column once in-flight queries finish.
#[derive(Debug)]
pub(super) struct CachedDocRowIds {
    pub(crate) row_ids: Arc<UInt64Array>,
}

impl DeepSizeOf for CachedDocRowIds {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.row_ids.len() * std::mem::size_of::<u64>()
    }
}

/// Cache key for one partition's [`CachedDocRowIds`].
#[derive(Debug, Clone)]
pub(super) struct DocRowIdsKey {
    pub(crate) partition_id: u64,
}

impl CacheKey for DocRowIdsKey {
    type ValueType = CachedDocRowIds;

    fn key(&self) -> Cow<'_, str> {
        format!("doc-row-ids-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "DocRowIds"
    }
}

/// RAM-only cache key for one partition's immutable [`DocLengths`].
///
/// Owned and weighed by Moka when cache-backed so idle snapshots retain zero
/// strong references and cross-mapping opens share document lengths.
#[derive(Debug, Clone)]
pub(super) struct DocLengthsKey {
    pub(crate) partition_id: u64,
}

impl CacheKey for DocLengthsKey {
    type ValueType = DocLengths;

    fn key(&self) -> Cow<'_, str> {
        format!("doc-lengths-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "DocLengths"
    }
}

/// RAM-only mapping-scoped cache key for one partition's [`VersionAddressProjection`].
#[derive(Debug, Clone)]
pub(super) struct PartitionAddressProjectionKey {
    pub(crate) mapping_id: Uuid,
    pub(crate) partition_id: u64,
}

impl CacheKey for PartitionAddressProjectionKey {
    type ValueType = VersionAddressProjection;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "doc-address-projection-{}-{}",
            self.mapping_id, self.partition_id
        )
        .into()
    }

    fn type_name() -> &'static str {
        "PartitionAddressProjection"
    }
}

/// RAM-only mapping-scoped cache key for one partition's compact [`AddressDocIdLookup`].
#[derive(Debug, Clone)]
pub(super) struct PartitionReverseLookupKey {
    pub(crate) mapping_id: Uuid,
    pub(crate) partition_id: u64,
}

impl CacheKey for PartitionReverseLookupKey {
    type ValueType = AddressDocIdLookup;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "doc-reverse-lookup-{}-{}",
            self.mapping_id, self.partition_id
        )
        .into()
    }

    fn type_name() -> &'static str {
        "PartitionReverseLookup"
    }
}

/// Exact document lengths plus the optional quantized scoring representation.
pub(super) struct DocLengths {
    values: ScalarBuffer<u32>,
    total_tokens: u64,
    quantized_scoring: bool,
    norms: OnceLock<Box<[u8]>>,
    admitted_norms: Option<Box<dyn Send + Sync>>,
}

impl std::fmt::Debug for DocLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocLengths")
            .field("num_docs", &self.values.len())
            .field("total_tokens", &self.total_tokens)
            .field("quantized_scoring", &self.quantized_scoring)
            .finish()
    }
}

impl DeepSizeOf for DocLengths {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Conservatively charge quantized `norms` at insert time so lazy
        // `OnceLock` initialization never exceeds Moka's recorded weight.
        self.values.deep_size_of_children(context)
            + if self.quantized_scoring {
                self.values.len()
            } else {
                0
            }
    }
}

impl DocLengths {
    fn try_new(
        values: ScalarBuffer<u32>,
        expected_num_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        if values.len() != expected_num_docs {
            return Err(corrupt_docs(
                path,
                format!(
                    "{NUM_TOKEN_COL} has {} rows but the file footer reports {expected_num_docs}",
                    values.len()
                ),
            ));
        }
        let total_tokens = values.iter().try_fold(0_u64, |total, &value| {
            total
                .checked_add(u64::from(value))
                .ok_or_else(|| corrupt_docs(path, format!("{NUM_TOKEN_COL} sum overflows u64")))
        })?;
        if let Some(expected) = persisted_total_tokens
            && expected != total_tokens
        {
            return Err(corrupt_docs(
                path,
                format!(
                    "{TOTAL_TOKENS_KEY} metadata is {expected}, but {NUM_TOKEN_COL} sums to {total_tokens}"
                ),
            ));
        }
        Ok(Self {
            values,
            total_tokens,
            quantized_scoring,
            norms: OnceLock::new(),
            admitted_norms: None,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub(super) fn pin_for_search(
        self: &Arc<Self>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Vec<Arc<MemoryReservation>>> {
        let Some(memory) = memory else {
            return Ok(Vec::new());
        };
        let mut allocations = PostingAllocations::default();
        let buffer = self.values.inner();
        allocations.add(buffer.data_ptr().as_ptr() as usize, buffer.capacity());
        allocations.add(
            Arc::as_ptr(self) as usize,
            2 * size_of::<usize>() + size_of::<Self>()
            // This shared slot can be populated by scoring on any clone.
            + if self.quantized_scoring && self.admitted_norms.is_none() {
                self.values.len()
            } else {
                0
            },
        );
        memory.pin_lengths(allocations)
    }

    #[inline]
    pub(crate) fn exact(&self, doc_id: DocId) -> u32 {
        self.values[doc_id.as_usize()]
    }

    pub(crate) fn scoring_norms(&self) -> Option<&[u8]> {
        if !self.quantized_scoring {
            return None;
        }
        Some(
            self.norms
                .get_or_init(|| {
                    self.values
                        .iter()
                        .map(|&length| quantize_doc_length(length))
                        .collect()
                })
                .as_ref(),
        )
    }

    #[cfg(test)]
    pub(super) fn try_new_for_test(
        lengths: ScalarBuffer<u32>,
        expected_docs: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        path: &str,
    ) -> Result<Self> {
        Self::try_new(
            lengths,
            expected_docs,
            persisted_total_tokens,
            quantized_scoring,
            path,
        )
    }

    pub(super) fn scoring_ready(&self) -> bool {
        !self.quantized_scoring || self.norms.get().is_some()
    }

    #[inline]
    pub(crate) fn scoring(&self, doc_id: DocId) -> u32 {
        match self.scoring_norms() {
            Some(norms) => dequantize_doc_length(norms[doc_id.as_usize()]),
            None => self.exact(doc_id),
        }
    }
}

#[derive(Debug)]
enum AddressValues {
    Shared { len: usize },
    Owned(Arc<Vec<u64>>),
}

impl AddressValues {
    fn len(&self) -> usize {
        match self {
            Self::Shared { len } => *len,
            Self::Owned(values) => values.len(),
        }
    }
}

impl DeepSizeOf for AddressValues {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Shared { .. } => 0,
            Self::Owned(values) => values.deep_size_of_children(context),
        }
    }
}

/// A compact address-sorted view of the live DocIds in a projection.
///
/// Most newly built partitions already store addresses in DocId order, so the
/// identity variant adds no per-document memory. Remapped or otherwise
/// unsorted projections keep only a u32 permutation instead of duplicating
/// the u64 address column.
#[derive(Debug)]
pub(super) enum AddressDocIdLookup {
    Identity,
    Sorted(Box<[u32]>),
}

impl DeepSizeOf for AddressDocIdLookup {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Identity => 0,
            Self::Sorted(doc_ids) => std::mem::size_of_val(doc_ids.as_ref()),
        }
    }
}

impl AddressDocIdLookup {
    fn build(projection: &ResidentAddressProjection) -> Self {
        if projection.projection.live_docs.is_none()
            && (1..projection.len()).all(|index| {
                projection.stored_address(index - 1) <= projection.stored_address(index)
            })
        {
            return Self::Identity;
        }

        let mut doc_ids = match projection.projection.live_docs.as_ref() {
            Some(live_docs) => live_docs.iter().collect::<Vec<_>>(),
            None => (0..projection.len() as u32).collect::<Vec<_>>(),
        };
        doc_ids
            .sort_unstable_by_key(|&doc_id| (projection.stored_address(doc_id as usize), doc_id));
        Self::Sorted(doc_ids.into_boxed_slice())
    }

    fn len(&self, projection: &ResidentAddressProjection) -> usize {
        match self {
            Self::Identity => projection.len(),
            Self::Sorted(doc_ids) => doc_ids.len(),
        }
    }

    fn doc_id_at(&self, position: usize) -> u32 {
        match self {
            Self::Identity => position as u32,
            Self::Sorted(doc_ids) => doc_ids[position],
        }
    }

    fn address_at(&self, projection: &ResidentAddressProjection, position: usize) -> u64 {
        projection.stored_address(self.doc_id_at(position) as usize)
    }

    fn partition_point(
        &self,
        projection: &ResidentAddressProjection,
        mut predicate: impl FnMut(u64) -> bool,
    ) -> usize {
        let mut left = 0;
        let mut right = self.len(projection);
        while left < right {
            let middle = left + (right - left) / 2;
            if predicate(self.address_at(projection, middle)) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        left
    }

    /// The positions of every live DocId whose address falls in `start..=end`.
    fn positions_in_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
    ) -> Range<usize> {
        let len = self.len(projection);
        let first = self.partition_point(projection, |address| address < start);
        if start == end {
            if first >= len || self.address_at(projection, first) != start {
                return first..first;
            }
            let mut last = first + 1;
            while last < len && self.address_at(projection, last) == start {
                last += 1;
            }
            return first..last;
        }
        let after_last = self.partition_point(projection, |address| address <= end);
        first..after_last
    }

    fn insert_address_range(
        &self,
        projection: &ResidentAddressProjection,
        start: u64,
        end: u64,
        selected: &mut RoaringBitmap,
    ) {
        for position in self.positions_in_address_range(projection, start, end) {
            selected.insert(self.doc_id_at(position));
        }
    }

    fn matching_doc_ids(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &RowAddrTreeMap,
    ) -> RoaringBitmap {
        let mut selected = RoaringBitmap::new();
        for (&fragment_id, selection) in addresses.iter() {
            match selection {
                RowAddrSelection::Full => {
                    let start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
                    let end = u64::from(RowAddress::new_from_parts(fragment_id, u32::MAX));
                    self.insert_address_range(projection, start, end, &mut selected);
                }
                RowAddrSelection::Partial(offsets) => {
                    let mut offsets = offsets.iter();
                    while let Some(range) = offsets.next_range() {
                        let start =
                            u64::from(RowAddress::new_from_parts(fragment_id, *range.start()));
                        let end = u64::from(RowAddress::new_from_parts(fragment_id, *range.end()));
                        self.insert_address_range(projection, start, end, &mut selected);
                    }
                }
            }
        }
        selected
    }

    fn matching_sorted_addresses(
        &self,
        projection: &ResidentAddressProjection,
        addresses: &[u64],
    ) -> std::result::Result<RoaringBitmap, RowAddressProjectionOrderError> {
        let mut selected = RoaringBitmap::new();
        for &address in addresses {
            let first = self.partition_point(projection, |candidate| candidate < address);
            let after_last = self.partition_point(projection, |candidate| candidate <= address);
            if after_last.saturating_sub(first) > 1 {
                return Err(RowAddressProjectionOrderError::Duplicate {
                    first_doc_id: DocId::new(self.doc_id_at(first)),
                    duplicate_doc_id: DocId::new(self.doc_id_at(first + 1)),
                    address: RowAddress::new_from_u64(address),
                });
            }
            if first < after_last {
                selected.insert(self.doc_id_at(first));
            }
        }
        Ok(selected)
    }

    fn visibility(
        &self,
        projection: &ResidentAddressProjection,
        mask: &RowAddrMask,
    ) -> DocVisibility {
        match mask {
            RowAddrMask::AllowList(allowed) => {
                DocVisibility::Selected(Arc::new(self.matching_doc_ids(projection, allowed)))
            }
            RowAddrMask::BlockList(blocked) => {
                let blocked = self.matching_doc_ids(projection, blocked);
                let mut selected = (*projection.live_doc_ids()).clone();
                selected -= &blocked;
                DocVisibility::Selected(Arc::new(selected))
            }
        }
    }
}

/// Addresses projected into the dataset version that opened the index.
#[derive(Debug)]
pub(super) struct VersionAddressProjection {
    addresses: AddressValues,
    /// `None` means every slot is live.  Deleted documents retain their DocId
    /// slot but are absent from this bitmap.
    live_docs: Option<Arc<RoaringBitmap>>,
    doc_ids_by_address: OnceCell<Arc<AddressDocIdLookup>>,
    /// Inclusive live bounds in this version's row-ID domain, computed lazily.
    live_address_hull: OnceCell<Option<(u64, u64)>>,
    /// Run-compressed set of live row addresses (or row IDs for legacy row-ID
    /// segments) stored in this partition at the current dataset version.
    /// Populated lazily so `RowAddrMask::selects_all` can prove partition-wide
    /// visibility (`DocVisibility::All`) without per-posting mask lookups.
    live_row_coverage: OnceCell<RowAddrTreeMap>,
    /// Tracks whether `PartitionAddressProjectionKey` in the physical cache has
    /// been re-inserted after `live_row_coverage` was lazily populated so cache
    /// weight accounting reflects the coverage map.
    live_row_coverage_accounted: AtomicBool,
    /// Lazily cached piecewise-monotonic decomposition of live row addresses
    /// into strictly increasing runs (`K <= MAX_MONOTONIC_ADDRESS_RUNS`), used
    /// by cursor-guided search-after pruning on parallel-built inverted indices.
    monotonic_runs: std::sync::OnceLock<Option<Arc<MonotonicRowAddressRuns>>>,
    ordered_validation: Arc<AtomicU8>,
    /// Upper-bound candidate work materialized while order is still unknown.
    /// Once this exceeds the normal one-query flat-search budget, the next
    /// mapper pays for one reusable ordered validation instead.
    materialized_candidate_cost: AtomicUsize,
    #[cfg(test)]
    ordered_validation_visited_docs: AtomicUsize,
}

#[derive(Debug, Clone)]
struct ProjectionCacheBinding {
    index_cache: WeakLanceCache,
    mapping_id: Uuid,
    partition_id: u64,
    shared_projection: Arc<ArcSwapWeak<VersionAddressProjection>>,
    shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
}

/// A query-scoped projection guard. Shared addresses remain alive only while
/// this guard or their independently weighed cache entry owns the Arrow column.
#[derive(Debug, Clone)]
pub(super) struct ResidentAddressProjection {
    projection: Arc<VersionAddressProjection>,
    addresses: ResidentAddressValues,
    projection_cache: Option<ProjectionCacheBinding>,
    /// True when acquired under a finite query memory pool; suppresses lazy
    /// allocation of unreserved `live_row_coverage` while still allowing
    /// zero-allocation reuse of already-cached coverage.
    budgeted_query: bool,
}

fn is_finite_memory_pool(pool: &Arc<dyn MemoryPool>) -> bool {
    !matches!(pool.memory_limit(), MemoryLimit::Infinite)
}

#[derive(Debug, Clone)]
enum ResidentAddressValues {
    Shared {
        values: Arc<UInt64Array>,
        /// Shared query memory reservation for an evictable `Shared` address
        /// column. Concurrent readers upgrading `shared_addresses` clone this
        /// handle so the reservation stays charged until the last reader drops.
        _reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    },
    Owned(Arc<Vec<u64>>),
}

#[derive(Debug)]
struct SharedAddressReservationEntry {
    array: Weak<UInt64Array>,
    pool_ptr: usize,
    reservation: Weak<datafusion_execution::memory_pool::MemoryReservation>,
}

/// Pool-keyed active query memory reservations for live shared `UInt64Array`
/// address buffers.
///
/// Serialized by a short-lived mutex so concurrent readers on the SAME
/// `(UInt64Array, MemoryPool)` atomically reuse one `8N` reservation without
/// double-charging, while readers on DIFFERENT `MemoryPool`s validate and
/// charge their own pool independently and concurrent array rotations remain
/// isolated from stale readers.
#[derive(Debug, Default)]
struct SharedAddressReservations {
    entries: Vec<SharedAddressReservationEntry>,
}

impl SharedAddressReservations {
    fn pool_key(pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>) -> usize {
        Arc::as_ptr(pool) as *const () as usize
    }

    fn prune_dead(&mut self) {
        self.entries
            .retain(|entry| entry.array.strong_count() > 0 && entry.reservation.strong_count() > 0);
    }

    /// Attach an already-acquired `reservation` for `(values, pool)` if no live
    /// reservation for `(values, pool)` exists yet; otherwise reuse the live
    /// one (letting the caller drop its redundant `reservation`).
    fn reuse_or_register(
        &mut self,
        values: &Arc<UInt64Array>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        reservation: Arc<datafusion_execution::memory_pool::MemoryReservation>,
    ) -> Arc<datafusion_execution::memory_pool::MemoryReservation> {
        let array_ptr = Arc::as_ptr(values);
        let pool_ptr = Self::pool_key(pool);
        self.prune_dead();
        if let Some(existing) = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr && entry.pool_ptr == pool_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        }) {
            return existing;
        }
        self.entries.push(SharedAddressReservationEntry {
            array: Arc::downgrade(values),
            pool_ptr,
            reservation: Arc::downgrade(&reservation),
        });
        reservation
    }

    fn get_or_reserve(
        &mut self,
        values: &Arc<UInt64Array>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        bytes: usize,
    ) -> Result<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let array_ptr = Arc::as_ptr(values);
        let pool_ptr = Self::pool_key(pool);
        self.prune_dead();
        if let Some(existing) = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr && entry.pool_ptr == pool_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        }) {
            return Ok(existing);
        }
        let reservation = datafusion_execution::memory_pool::MemoryConsumer::new(
            "FtsSearchAfterAddressProjection",
        )
        .register(pool);
        if bytes > 0 {
            reserve_bytes(Some(&reservation), bytes)?;
        }
        let reservation = Arc::new(reservation);
        self.entries.push(SharedAddressReservationEntry {
            array: Arc::downgrade(values),
            pool_ptr,
            reservation: Arc::downgrade(&reservation),
        });
        Ok(reservation)
    }

    fn any_live(
        &mut self,
        values: &Arc<UInt64Array>,
    ) -> Option<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let array_ptr = Arc::as_ptr(values);
        self.prune_dead();
        let live = self.entries.iter().find_map(|entry| {
            (entry.array.as_ptr() == array_ptr)
                .then(|| entry.reservation.upgrade())
                .flatten()
        });
        if live.is_none() {
            // Every matching entry for `values` irreversibly failed `upgrade()`;
            // leave live entries belonging to other arrays untouched.
            self.entries
                .retain(|entry| entry.array.as_ptr() != array_ptr);
        }
        live
    }
}

/// Concurrent wrapper around [`SharedAddressReservations`] with a lock-free
/// empty fast path for unpooled readers (`memory_pool == None`).
#[derive(Debug, Default)]
pub(super) struct SharedAddressReservationTable {
    has_entries: AtomicBool,
    inner: std::sync::Mutex<SharedAddressReservations>,
}

impl SharedAddressReservationTable {
    fn reuse_or_register(
        &self,
        values: &Arc<UInt64Array>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        reservation: Arc<datafusion_execution::memory_pool::MemoryReservation>,
    ) -> Arc<datafusion_execution::memory_pool::MemoryReservation> {
        let mut guard = self.inner.lock().unwrap();
        let chosen = guard.reuse_or_register(values, pool, reservation);
        self.has_entries.store(true, AtomicOrdering::Release);
        chosen
    }

    fn get_or_reserve(
        &self,
        values: &Arc<UInt64Array>,
        pool: &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
        bytes: usize,
    ) -> Result<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        let mut guard = self.inner.lock().unwrap();
        match guard.get_or_reserve(values, pool, bytes) {
            Ok(reservation) => {
                self.has_entries.store(true, AtomicOrdering::Release);
                Ok(reservation)
            }
            Err(err) => {
                self.has_entries
                    .store(!guard.entries.is_empty(), AtomicOrdering::Release);
                Err(err)
            }
        }
    }

    fn any_live(
        &self,
        values: &Arc<UInt64Array>,
    ) -> Option<Arc<datafusion_execution::memory_pool::MemoryReservation>> {
        if !self.has_entries.load(AtomicOrdering::Acquire) {
            return None;
        }
        let mut guard = self.inner.lock().unwrap();
        let live = guard.any_live(values);
        self.has_entries
            .store(!guard.entries.is_empty(), AtomicOrdering::Release);
        live
    }

    #[cfg(test)]
    fn has_entries_flag(&self) -> bool {
        self.has_entries.load(AtomicOrdering::Acquire)
    }
}

/// A row-granularity projection whose live row addresses are strictly ordered
/// by partition-local document id.
///
/// Cross-column scorers can use this view to translate their local document
/// domain into the shared row-address domain without materializing all hits.
/// Construction deliberately rejects duplicate or descending live addresses;
/// callers can distinguish those cases and select a materialized fallback.
#[derive(Debug, Clone)]
pub(super) struct OrderedRowAddressProjection {
    projection: ResidentAddressProjection,
}

/// Why a resident address projection cannot be streamed in local DocId order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RowAddressProjectionOrderError {
    Duplicate {
        first_doc_id: DocId,
        duplicate_doc_id: DocId,
        address: RowAddress,
    },
    OutOfOrder {
        previous_doc_id: DocId,
        previous_address: RowAddress,
        doc_id: DocId,
        address: RowAddress,
    },
}

/// Maximum number of strictly increasing row-address runs cached per partition
/// for piecewise-monotonic cursor pruning (`64 * 32 = 2,048` bytes = 2 KiB).
pub(super) const MAX_MONOTONIC_ADDRESS_RUNS: usize = 64;

/// A single half-open `[start_doc_id, end_doc_id)` span of partition-local
/// `DocId`s whose live row addresses are strictly increasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MonotonicAddressRun {
    /// Inclusive first live `doc_id` in this run.
    pub(super) start_doc_id: u32,
    /// Exclusive upper `doc_id` bound (`last_live_doc_id + 1`) for this run.
    pub(super) end_doc_id: u32,
    /// Inclusive live-ordinal start in `live_docs` (equals `start_doc_id` when dense).
    live_start: u32,
    /// Exclusive live-ordinal end in `live_docs` (equals `end_doc_id` when dense).
    live_end: u32,
    /// Minimum live row address in this run (address of `start_doc_id`).
    pub(super) min_addr: u64,
    /// Maximum live row address in this run (address of `last_live_doc_id`).
    pub(super) max_addr: u64,
}

impl MonotonicAddressRun {
    /// Return the first live local `doc_id` in this run whose row address is at
    /// least `global_row_address`, or `None` if all live documents in this run
    /// have smaller row addresses.
    pub(super) fn lower_bound(
        &self,
        projection: &ResidentAddressProjection,
        global_row_address: u64,
    ) -> Option<u64> {
        if global_row_address <= self.min_addr {
            return Some(u64::from(self.start_doc_id));
        }
        if global_row_address > self.max_addr {
            return None;
        }
        let sparse_live = projection
            .projection
            .live_docs
            .as_ref()
            .filter(|live| live.len() as usize != projection.len());
        let mut left = self.live_start as usize;
        let mut right = self.live_end as usize;
        while left < right {
            let middle = left + (right - left) / 2;
            let doc_id = match sparse_live {
                Some(live) => live.select(u32::try_from(middle).ok()?)?,
                None => u32::try_from(middle).ok()?,
            };
            if projection.stored_address(doc_id as usize) < global_row_address {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        if left >= self.live_end as usize {
            return None;
        }
        let doc_id = match sparse_live {
            Some(live) => live.select(u32::try_from(left).ok()?)?,
            None => u32::try_from(left).ok()?,
        };
        Some(u64::from(doc_id))
    }
}

/// Compact piecewise-monotonic decomposition of a partition's live row
/// addresses into strictly increasing runs (`K = 1` for globally ordered
/// partitions; `K = num_builder_workers` for parallel-built inverted indices).
#[derive(Debug, Clone)]
pub(super) struct MonotonicRowAddressRuns {
    runs: Box<[MonotonicAddressRun]>,
}

impl MonotonicRowAddressRuns {
    pub(super) fn runs(&self) -> &[MonotonicAddressRun] {
        &self.runs
    }

    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let first = self.runs.first()?;
        let mut min_addr = first.min_addr;
        let mut max_addr = first.max_addr;
        for run in &self.runs[1..] {
            min_addr = min_addr.min(run.min_addr);
            max_addr = max_addr.max(run.max_addr);
        }
        Some((min_addr, max_addr))
    }

    fn build(projection: &ResidentAddressProjection) -> Option<Self> {
        let live_len = projection.live_len();
        if live_len == 0 {
            return Some(Self {
                runs: Box::default(),
            });
        }
        let sparse_live = projection
            .projection
            .live_docs
            .as_ref()
            .filter(|live| live.len() as usize != projection.len());
        if projection.cached_row_address_order() == CachedRowAddressOrder::Ordered {
            let (first_doc_id, last_doc_id) = match sparse_live {
                Some(live) => (
                    live.select(0)?,
                    live.select(u32::try_from(live_len - 1).ok()?)?,
                ),
                None => (0u32, u32::try_from(live_len - 1).ok()?),
            };
            let end_doc_id = last_doc_id.checked_add(1)?;
            let live_end = u32::try_from(live_len).ok()?;
            return Some(Self {
                runs: vec![MonotonicAddressRun {
                    start_doc_id: first_doc_id,
                    end_doc_id,
                    live_start: 0,
                    live_end,
                    min_addr: projection.stored_address(first_doc_id as usize),
                    max_addr: projection.stored_address(last_doc_id as usize),
                }]
                .into_boxed_slice(),
            });
        }
        if projection.cached_row_address_order() == CachedRowAddressOrder::Duplicate {
            return None;
        }

        let mut runs = Vec::new();
        let mut run_start_doc_id = 0u32;
        let mut run_live_start = 0u32;
        let mut run_min_addr = 0u64;
        let mut prev: Option<(u32, u64)> = None;
        let mut duplicate: Option<(DocId, DocId, u64)> = None;
        let mut first_out_of_order: Option<(DocId, u64, DocId, u64)> = None;
        let mut exceeded_max_runs = false;

        let mut visit = |live_pos: usize, doc_id: u32| -> bool {
            let Ok(live_pos_u32) = u32::try_from(live_pos) else {
                exceeded_max_runs = true;
                return false;
            };
            let addr = projection.stored_address(doc_id as usize);
            match prev {
                None => {
                    run_start_doc_id = doc_id;
                    run_live_start = live_pos_u32;
                    run_min_addr = addr;
                    prev = Some((doc_id, addr));
                    true
                }
                Some((prev_doc_id, prev_addr)) => {
                    if addr > prev_addr {
                        prev = Some((doc_id, addr));
                        true
                    } else if addr == prev_addr {
                        duplicate = Some((DocId::new(prev_doc_id), DocId::new(doc_id), addr));
                        false
                    } else {
                        if first_out_of_order.is_none() {
                            first_out_of_order = Some((
                                DocId::new(prev_doc_id),
                                prev_addr,
                                DocId::new(doc_id),
                                addr,
                            ));
                        }
                        let Some(end_doc_id) = prev_doc_id.checked_add(1) else {
                            exceeded_max_runs = true;
                            return false;
                        };
                        runs.push(MonotonicAddressRun {
                            start_doc_id: run_start_doc_id,
                            end_doc_id,
                            live_start: run_live_start,
                            live_end: live_pos_u32,
                            min_addr: run_min_addr,
                            max_addr: prev_addr,
                        });
                        if runs.len() >= MAX_MONOTONIC_ADDRESS_RUNS {
                            exceeded_max_runs = true;
                            return false;
                        }
                        run_start_doc_id = doc_id;
                        run_live_start = live_pos_u32;
                        run_min_addr = addr;
                        prev = Some((doc_id, addr));
                        true
                    }
                }
            }
        };

        match sparse_live {
            Some(live) => {
                for (live_pos, doc_id) in live.iter().enumerate() {
                    if !visit(live_pos, doc_id) {
                        break;
                    }
                }
            }
            None => {
                for doc_id in 0..projection.len() {
                    if !visit(doc_id, doc_id as u32) {
                        break;
                    }
                }
            }
        }

        if let Some((first_doc_id, duplicate_doc_id, addr)) = duplicate {
            // Only publish `Duplicate` when no earlier out-of-order transition
            // preceded it, matching `OrderedRowAddressProjection::validate`'s
            // exact first-error category.
            if first_out_of_order.is_none() {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::Duplicate {
                        first_doc_id,
                        duplicate_doc_id,
                        address: RowAddress::new_from_u64(addr),
                    },
                ));
            } else if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id: prev_doc_id,
                        previous_address: RowAddress::new_from_u64(prev_addr),
                        doc_id,
                        address: RowAddress::new_from_u64(ooo_addr),
                    },
                ));
            }
            return None;
        }
        if exceeded_max_runs {
            if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
                projection.publish_ordered_validation(&Err(
                    RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id: prev_doc_id,
                        previous_address: RowAddress::new_from_u64(prev_addr),
                        doc_id,
                        address: RowAddress::new_from_u64(ooo_addr),
                    },
                ));
            }
            return None;
        }
        if let Some((last_doc_id, last_addr)) = prev {
            let end_doc_id = last_doc_id.checked_add(1)?;
            let live_end = u32::try_from(live_len).ok()?;
            runs.push(MonotonicAddressRun {
                start_doc_id: run_start_doc_id,
                end_doc_id,
                live_start: run_live_start,
                live_end,
                min_addr: run_min_addr,
                max_addr: last_addr,
            });
        }
        if runs.len() <= 1 {
            projection.publish_ordered_validation(&Ok(()));
        } else if let Some((prev_doc_id, prev_addr, doc_id, ooo_addr)) = first_out_of_order {
            projection.publish_ordered_validation(&Err(
                RowAddressProjectionOrderError::OutOfOrder {
                    previous_doc_id: prev_doc_id,
                    previous_address: RowAddress::new_from_u64(prev_addr),
                    doc_id,
                    address: RowAddress::new_from_u64(ooo_addr),
                },
            ));
        }
        Some(Self {
            runs: runs.into_boxed_slice(),
        })
    }
}

impl DeepSizeOf for MonotonicRowAddressRuns {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.runs.len() * std::mem::size_of::<MonotonicAddressRun>()
    }
}

/// Non-triggering view of the immutable ordered-validation cache.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CachedRowAddressOrder {
    Unknown = 0,
    Ordered = 1,
    Duplicate = 2,
    OutOfOrder = 3,
}

impl CachedRowAddressOrder {
    fn from_raw(value: u8) -> Self {
        match value {
            value if value == Self::Ordered as u8 => Self::Ordered,
            value if value == Self::Duplicate as u8 => Self::Duplicate,
            value if value == Self::OutOfOrder as u8 => Self::OutOfOrder,
            value => {
                debug_assert_eq!(
                    value,
                    Self::Unknown as u8,
                    "ordered row-address validation cache contains invalid state {value}"
                );
                // Treat impossible/corrupt state as cold in release builds so
                // callers safely recompute the immutable projection order.
                Self::Unknown
            }
        }
    }

    fn from_validation(
        validation: &std::result::Result<(), RowAddressProjectionOrderError>,
    ) -> Self {
        match validation {
            Ok(()) => Self::Ordered,
            Err(RowAddressProjectionOrderError::Duplicate { .. }) => Self::Duplicate,
            Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => Self::OutOfOrder,
        }
    }
}

impl std::fmt::Display for RowAddressProjectionOrderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duplicate {
                first_doc_id,
                duplicate_doc_id,
                address,
            } => write!(
                formatter,
                "row address {} is shared by local documents {} and {}",
                u64::from(*address),
                first_doc_id.get(),
                duplicate_doc_id.get()
            ),
            Self::OutOfOrder {
                previous_doc_id,
                previous_address,
                doc_id,
                address,
            } => write!(
                formatter,
                "row address {} for local document {} follows larger address {} for local document {}",
                u64::from(*address),
                doc_id.get(),
                u64::from(*previous_address),
                previous_doc_id.get()
            ),
        }
    }
}

impl std::error::Error for RowAddressProjectionOrderError {}

impl OrderedRowAddressProjection {
    fn validate_doc_ids(
        projection: &ResidentAddressProjection,
        doc_ids: impl Iterator<Item = u32>,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        let mut previous = None;
        for doc_id in doc_ids {
            #[cfg(test)]
            projection
                .projection
                .ordered_validation_visited_docs
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

            let doc_id = DocId::new(doc_id);
            let address = projection.stored_address(doc_id.as_usize());
            if let Some((previous_doc_id, previous_address)) = previous {
                if address == previous_address {
                    return Err(RowAddressProjectionOrderError::Duplicate {
                        first_doc_id: previous_doc_id,
                        duplicate_doc_id: doc_id,
                        address: RowAddress::new_from_u64(address),
                    });
                }
                if address < previous_address {
                    return Err(RowAddressProjectionOrderError::OutOfOrder {
                        previous_doc_id,
                        previous_address: RowAddress::new_from_u64(previous_address),
                        doc_id,
                        address: RowAddress::new_from_u64(address),
                    });
                }
            }
            previous = Some((doc_id, address));
        }
        Ok(())
    }

    fn validate(
        projection: &ResidentAddressProjection,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        match projection.projection.live_docs.as_ref() {
            Some(live_docs) => Self::validate_doc_ids(projection, live_docs.iter()),
            None => Self::validate_doc_ids(projection, 0..projection.len() as u32),
        }
    }

    fn try_new(
        projection: &ResidentAddressProjection,
    ) -> std::result::Result<Self, RowAddressProjectionOrderError> {
        match projection.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => {}
            CachedRowAddressOrder::Unknown => {
                // Validation intentionally runs before the atomic publish. A
                // racing query may repeat this work, but never waits for a
                // query holding a lock while occupying a CPU worker.
                let validation = projection.compute_ordered_validation();
                projection.publish_ordered_validation(&validation);
                validation?;
            }
            cached @ (CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder) => {
                // The compact cache intentionally stores only the category.
                // Reconstruct the exact diagnostics only for callers that ask
                // for an ordered view after learning the projection is invalid.
                let validation = projection.compute_ordered_validation();
                debug_assert_eq!(CachedRowAddressOrder::from_validation(&validation), cached);
                validation?;
            }
        }

        Ok(Self {
            projection: projection.clone(),
        })
    }

    fn has_sparse_live_docs(&self) -> bool {
        self.projection
            .projection
            .live_docs
            .as_ref()
            .is_some_and(|live_docs| live_docs.len() as usize != self.len())
    }

    fn doc_id_at(&self, position: usize) -> Option<u32> {
        if self.has_sparse_live_docs() {
            self.projection
                .projection
                .live_docs
                .as_ref()?
                .select(u32::try_from(position).ok()?)
        } else {
            let doc_id = u32::try_from(position).ok()?;
            (position < self.len()).then_some(doc_id)
        }
    }

    fn first_after(&self, local_doc: u64) -> Option<u32> {
        let next_doc = u32::try_from(local_doc.checked_add(1)?).ok()?;
        if self.has_sparse_live_docs() {
            self.projection
                .projection
                .live_docs
                .as_ref()?
                .range(next_doc..)
                .next()
        } else {
            ((next_doc as usize) < self.len()).then_some(next_doc)
        }
    }

    /// Number of slots in the partition-local DocId domain, including deleted
    /// slots. This is the terminal boundary used by shallow-advance mapping.
    pub(super) fn len(&self) -> usize {
        self.projection.len()
    }

    pub(super) fn live_len(&self) -> usize {
        self.projection.live_len()
    }

    /// Inclusive minimum and maximum row addresses among live documents.
    ///
    /// Strict ordering makes this an O(1) lookup apart from sparse-bitmap
    /// selection. Deleted DocId slots never contribute to the hull.
    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let first_doc_id = self.doc_id_at(0)?;
        let last_position = self.live_len().checked_sub(1)?;
        let last_doc_id = self.doc_id_at(last_position)?;
        Some((
            self.projection.stored_address(first_doc_id as usize),
            self.projection.stored_address(last_doc_id as usize),
        ))
    }

    /// Map sorted, deduplicated row-address candidates into live local DocIds.
    ///
    /// Each candidate uses binary search over live documents. Independent
    /// lookups also keep the result exact if an internal caller accidentally
    /// supplies duplicate or out-of-order candidates.
    pub(super) fn select_sorted_addresses(&self, addresses: &[u64]) -> RoaringBitmap {
        addresses
            .iter()
            .filter_map(|&address| {
                let local_doc = self.lower_bound(address)?;
                (self.address(local_doc) == Some(address)).then_some(local_doc as u32)
            })
            .collect()
    }

    /// Translate a live partition-local document into its row address.
    pub(super) fn address(&self, local_doc: u64) -> Option<u64> {
        let local_doc = u32::try_from(local_doc).ok()?;
        if local_doc as usize >= self.len() {
            return None;
        }
        self.projection.address(DocId::new(local_doc))
    }

    /// Return the first live local document whose row address is at least the
    /// requested global row address.
    pub(super) fn lower_bound(&self, global_row_address: u64) -> Option<u64> {
        let mut left = 0;
        let mut right = self.live_len();
        while left < right {
            let middle = left + (right - left) / 2;
            let doc_id = self.doc_id_at(middle)?;
            if self.projection.stored_address(doc_id as usize) < global_row_address {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        self.doc_id_at(left).map(u64::from)
    }

    /// Return the address of the first live document after `local_doc`.
    ///
    /// Deleted slots are skipped, so this can turn an inclusive local shallow
    /// endpoint into an exclusive boundary in the shared row-address domain.
    pub(super) fn next_address(&self, local_doc: u64) -> Option<u64> {
        let next_doc = self.first_after(local_doc)?;
        Some(self.projection.stored_address(next_doc as usize))
    }
}

#[cfg(test)]
pub(super) fn resident_row_address_projection_for_test(
    addresses: Vec<u64>,
) -> ResidentAddressProjection {
    let projection = Arc::new(VersionAddressProjection {
        addresses: AddressValues::Owned(Arc::new(addresses)),
        live_docs: None,
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
        live_row_coverage: OnceCell::new(),
        live_row_coverage_accounted: AtomicBool::new(false),
        monotonic_runs: std::sync::OnceLock::new(),
        ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
        materialized_candidate_cost: AtomicUsize::new(0),
        ordered_validation_visited_docs: AtomicUsize::new(0),
    });
    projection
        .resident(None)
        .expect("owned test row addresses must be resident")
}

#[cfg(test)]
pub(super) fn ordered_row_address_projection_for_test(
    addresses: Vec<u64>,
) -> OrderedRowAddressProjection {
    resident_row_address_projection_for_test(addresses)
        .try_ordered_row_addresses()
        .expect("test row addresses must be strictly increasing and unique")
}

impl DeepSizeOf for VersionAddressProjection {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.addresses.deep_size_of_children(context)
            + self
                .live_docs
                .as_ref()
                .map(|live| live.serialized_size())
                .unwrap_or(0)
            + self
                .doc_ids_by_address
                .get()
                .map(|lookup| lookup.deep_size_of_children(context))
                .unwrap_or(0)
            + self
                .live_row_coverage
                .get()
                .map(|coverage| coverage.deep_size_of_children(context))
                .unwrap_or(0)
            + self
                .monotonic_runs
                .get()
                .and_then(|runs| runs.as_ref())
                .map(|runs| {
                    std::mem::size_of::<MonotonicRowAddressRuns>()
                        + runs.deep_size_of_children(context)
                })
                .unwrap_or(0)
    }
}

const BATCH_REMAP_CHUNK_SIZE: usize = 64 * 1024;

fn validate_document_identities(
    raw: &UInt64Array,
    expected_num_docs: usize,
    path: &str,
) -> Result<()> {
    if raw.len() != expected_num_docs {
        return Err(corrupt_docs(
            path,
            format!(
                "{ROW_ID} has {} rows but the file footer reports {expected_num_docs}",
                raw.len()
            ),
        ));
    }
    if raw.null_count() != 0 {
        return Err(corrupt_docs(path, format!("{ROW_ID} contains null values")));
    }
    Ok(())
}

impl VersionAddressProjection {
    /// Additive sibling of [`Self::try_new`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn try_new_with_remapping(
        raw: &UInt64Array,
        num_docs: usize,
        remapping: &dyn BatchRowIdRemapper,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        let mut projection = Self::try_new(raw, num_docs, None, path, ordered_validation)?;
        let mut addresses = Vec::with_capacity(raw.len());
        let mut live_docs = RoaringBitmap::new();
        for ids in raw.values().chunks(BATCH_REMAP_CHUNK_SIZE) {
            for address in remap_row_ids_async(remapping, ids).await? {
                let doc_id = addresses.len() as u32;
                if let Some(address) = address {
                    live_docs.insert(doc_id);
                    addresses.push(address);
                } else {
                    addresses.push(0);
                }
            }
        }
        projection.addresses = AddressValues::Owned(Arc::new(addresses));
        projection.live_docs = Some(Arc::new(live_docs));
        Ok(projection)
    }

    fn try_new(
        raw: &UInt64Array,
        expected_num_docs: usize,
        remapper: Option<&dyn RowIdRemapper>,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        validate_document_identities(raw, expected_num_docs, path)?;

        let Some(remapper) = remapper else {
            return Ok(Self {
                addresses: AddressValues::Shared { len: raw.len() },
                live_docs: None,
                doc_ids_by_address: OnceCell::new(),
                live_address_hull: OnceCell::new(),
                live_row_coverage: OnceCell::new(),
                live_row_coverage_accounted: AtomicBool::new(false),
                monotonic_runs: std::sync::OnceLock::new(),
                ordered_validation,
                materialized_candidate_cost: AtomicUsize::new(0),
                #[cfg(test)]
                ordered_validation_visited_docs: AtomicUsize::new(0),
            });
        };

        let mut addresses = Vec::with_capacity(raw.len());
        let mut all_live = true;
        let mut live_docs = RoaringBitmap::new();
        for (doc_id, &address) in raw.values().iter().enumerate() {
            match remapper.remap_row_id(address) {
                Some(current) => {
                    addresses.push(current);
                    if !all_live {
                        let pushed = live_docs.try_push(doc_id as u32);
                        debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                    }
                }
                None => {
                    if all_live {
                        all_live = false;
                        // Completed 65,536-doc prefix chunks will never receive
                        // later `try_push` calls, so a 1-interval run container
                        // stays 4 bytes. Populate the current partial chunk via
                        // `try_push` so `roaring` builds a bounded array/bitmap
                        // container (<= 8 KiB) instead of a run container that
                        // never auto-converts on subsequent pushes.
                        let full_chunks_end = doc_id & !0xFFFF;
                        if full_chunks_end > 0 {
                            live_docs.insert_range(0..(full_chunks_end as u32));
                        }
                        for prev in full_chunks_end..doc_id {
                            let pushed = live_docs.try_push(prev as u32);
                            debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                        }
                    }
                    // The value in a dead slot is intentionally meaningless;
                    // callers must consult `live_docs` before reading it.
                    addresses.push(0);
                }
            }
        }
        if all_live && !raw.is_empty() {
            live_docs.insert_range(0..=(raw.len() - 1) as u32);
        }
        Ok(Self {
            addresses: AddressValues::Owned(Arc::new(addresses)),
            live_docs: Some(Arc::new(live_docs)),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation,
            materialized_candidate_cost: AtomicUsize::new(0),
            #[cfg(test)]
            ordered_validation_visited_docs: AtomicUsize::new(0),
        })
    }

    async fn try_new_async(
        raw: Arc<UInt64Array>,
        expected_num_docs: usize,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        path: String,
        ordered_validation: Arc<AtomicU8>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    ) -> Result<Self> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        if remapper.is_some() && raw.len() >= CPU_OFFLOAD_MIN_DOCS {
            let (projection, _guard) = spawn_cpu(move || {
                let res = Self::try_new(
                    raw.as_ref(),
                    expected_num_docs,
                    remapper.as_deref(),
                    &path,
                    ordered_validation,
                );
                drop(raw);
                res.map(|projection| (projection, guard))
            })
            .await?;
            Ok(projection)
        } else {
            Self::try_new(
                raw.as_ref(),
                expected_num_docs,
                remapper.as_deref(),
                &path,
                ordered_validation,
            )
        }
    }

    #[cfg(test)]
    fn resident(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<UInt64Array>>,
    ) -> Option<ResidentAddressProjection> {
        self.resident_with_reservation(shared_addresses, None, None, false)
    }

    fn resident_with_reservation(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<UInt64Array>>,
        reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        projection_cache: Option<ProjectionCacheBinding>,
        budgeted_query: bool,
    ) -> Option<ResidentAddressProjection> {
        match &self.addresses {
            AddressValues::Shared { len } => {
                let shared_addresses = shared_addresses?;
                debug_assert_eq!(shared_addresses.len(), *len);
                Some(ResidentAddressProjection {
                    projection: self.clone(),
                    addresses: ResidentAddressValues::Shared {
                        values: shared_addresses,
                        _reservation: reservation,
                    },
                    projection_cache,
                    budgeted_query,
                })
            }
            AddressValues::Owned(values) => Some(ResidentAddressProjection {
                projection: self.clone(),
                addresses: ResidentAddressValues::Owned(values.clone()),
                projection_cache,
                budgeted_query,
            }),
        }
    }
}

impl ResidentAddressProjection {
    /// Mark this query-scoped projection handle as running under a finite
    /// query memory budget so lazy unreserved coverage construction is skipped.
    pub(super) fn mark_budgeted(&mut self) {
        self.budgeted_query = true;
    }
    /// True when this projection already has query-level memory accounting
    /// (either permanently `Owned` in `OnceCell` or carrying an active
    /// `MemoryReservation`). Cache-backed `Shared` projections without a live
    /// reservation still need a query-scoped `8N` reservation while scoring so
    /// mid-flight cache eviction cannot leave an active reader uncharged.
    #[cfg(test)]
    pub(crate) fn has_query_reservation(&self) -> bool {
        match &self.addresses {
            ResidentAddressValues::Owned(_) => true,
            ResidentAddressValues::Shared { _reservation, .. } => _reservation.is_some(),
        }
    }

    fn len(&self) -> usize {
        self.projection.addresses.len()
    }

    pub(super) fn live_len(&self) -> usize {
        self.projection
            .live_docs
            .as_ref()
            .map_or(self.len(), |live_docs| live_docs.len() as usize)
    }

    #[cfg(test)]
    pub(super) fn live_docs_serialized_size(&self) -> Option<usize> {
        self.projection
            .live_docs
            .as_ref()
            .map(|live_docs| live_docs.serialized_size())
    }

    /// Inclusive minimum and maximum row addresses among live documents.
    ///
    /// This scans the live projection because remapping may reorder addresses. Deleted
    /// DocId slots never contribute to the hull.
    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let mut hull: Option<(u64, u64)> = None;
        let mut include_doc = |doc_id: u32| {
            let address = self.stored_address(doc_id as usize);
            hull = Some(match hull {
                Some((minimum, maximum)) => (minimum.min(address), maximum.max(address)),
                None => (address, address),
            });
        };
        match self.projection.live_docs.as_ref() {
            Some(live_docs) => live_docs.iter().for_each(&mut include_doc),
            None => (0..self.len() as u32).for_each(include_doc),
        }
        hull
    }

    /// Conservatively check whether `mask` could possibly select every live
    /// document in this partition before materializing `live_row_coverage`.
    ///
    /// Under row granularity (`distinct_row_per_doc == true`), each live
    /// document maps to a distinct row address, so any allow-list whose maximum
    /// cardinality is strictly smaller than `live_len()` cannot cover every
    /// live document. List-element granularity (`distinct_row_per_doc == false`)
    /// can map multiple documents to one row address, so it always defers to
    /// the exact coverage check.
    fn mask_may_select_all_live(&self, mask: &RowAddrMask, distinct_row_per_doc: bool) -> bool {
        !distinct_row_per_doc
            || mask
                .max_len()
                .is_none_or(|selected| selected >= self.live_len() as u64)
    }

    /// Build a compact, run-compressed [`RowAddrTreeMap`] of every live address
    /// stored in this partition.
    fn build_live_row_coverage(&self) -> RowAddrTreeMap {
        let mut bitmaps: BTreeMap<u32, RoaringBitmap> = BTreeMap::new();
        let mut current_run: Option<(u32, u32, u32)> = None;

        // In `roaring 0.11.5`, calling `insert_range` on a brand-new 65,536-row
        // chunk with >= 3 elements creates a `RunContainer` that never
        // auto-converts to a `BitmapContainer` on subsequent inserts, risking
        // 16-32x transient over-allocation and O(R^2) unordered inserts before
        // `optimize()`. Insert full 65,536-aligned chunks directly as 1-interval
        // full runs, and seed partial chunks via `insert(first)` so `roaring`
        // keeps bounded array/bitmap containers until `bitmap.optimize()`.
        let insert_chunk_range = |bitmap: &mut RoaringBitmap, lo: u32, hi: u32| {
            if (lo & 0xFFFF) == 0 && (hi & 0xFFFF) == 0xFFFF {
                bitmap.insert_range(lo..=hi);
            } else {
                bitmap.insert(lo);
                if lo < hi {
                    bitmap.insert_range((lo + 1)..=hi);
                }
            }
        };

        let flush_run = |run: (u32, u32, u32), bitmaps: &mut BTreeMap<u32, RoaringBitmap>| {
            let (frag_id, start, end) = run;
            let bitmap = bitmaps.entry(frag_id).or_default();
            let start_chunk = start >> 16;
            let end_chunk = end >> 16;
            if start_chunk == end_chunk {
                insert_chunk_range(bitmap, start, end);
                return;
            }
            let head_end = (start_chunk << 16) | 0xFFFF;
            insert_chunk_range(bitmap, start, head_end);

            let first_full_chunk = start_chunk + 1;
            let tail_start = end_chunk << 16;
            if first_full_chunk < end_chunk {
                let full_start = first_full_chunk << 16;
                let full_end = tail_start - 1;
                bitmap.insert_range(full_start..=full_end);
            }

            insert_chunk_range(bitmap, tail_start, end);
        };

        let mut visit_addr = |addr: u64| {
            // Numeric high/low 32-bit buckets matching `RowAddrTreeMap` for both
            // physical row addresses and legacy stable row IDs.
            let row_addr = RowAddress::new_from_u64(addr);
            let frag_id = row_addr.fragment_id();
            let offset = row_addr.row_offset();
            match current_run {
                Some((cur_frag, start, end))
                    if cur_frag == frag_id && end != u32::MAX && offset == end + 1 =>
                {
                    current_run = Some((cur_frag, start, offset));
                }
                Some((cur_frag, _, end)) if cur_frag == frag_id && offset == end => {
                    // Duplicate row address (e.g. list-element granularity).
                }
                Some(run) => {
                    flush_run(run, &mut bitmaps);
                    current_run = Some((frag_id, offset, offset));
                }
                None => {
                    current_run = Some((frag_id, offset, offset));
                }
            }
        };

        match self.projection.live_docs.as_ref() {
            Some(live_docs) => {
                for doc_id in live_docs.iter() {
                    visit_addr(self.stored_address(doc_id as usize));
                }
            }
            None => {
                for doc_id in 0..self.len() {
                    visit_addr(self.stored_address(doc_id));
                }
            }
        }

        if let Some(run) = current_run {
            flush_run(run, &mut bitmaps);
        }

        let mut coverage = RowAddrTreeMap::new();
        for (frag_id, mut bitmap) in bitmaps {
            bitmap.optimize();
            coverage.insert_bitmap(frag_id, bitmap);
        }
        coverage
    }

    /// Return the lazily cached set of live addresses stored in this partition.
    pub(super) async fn live_row_coverage(&self) -> Result<&RowAddrTreeMap> {
        self.live_row_coverage_with_cache(None).await
    }

    async fn live_row_coverage_with_cache(
        &self,
        cache_override: Option<&WeakLanceCache>,
    ) -> Result<&RowAddrTreeMap> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        let coverage = self
            .projection
            .live_row_coverage
            .get_or_try_init(|| async {
                if self.live_len() >= CPU_OFFLOAD_MIN_DOCS {
                    // Holding `projection` pins any shared address reservation
                    // for the duration of the CPU worker even on cancellation.
                    let projection = self.clone();
                    spawn_cpu(move || Result::Ok(projection.build_live_row_coverage())).await
                } else {
                    Ok(self.build_live_row_coverage())
                }
            })
            .await?;
        if let Some(binding) = &self.projection_cache
            && !self
                .projection
                .live_row_coverage_accounted
                .load(AtomicOrdering::Acquire)
        {
            let cache = cache_override.unwrap_or(&binding.index_cache);
            if cache.is_enabled()
                && binding
                    .shared_projection
                    .load()
                    .upgrade()
                    .is_none_or(|current| Arc::ptr_eq(&current, &self.projection))
            {
                let key = PartitionAddressProjectionKey {
                    mapping_id: binding.mapping_id,
                    partition_id: binding.partition_id,
                };
                if cache
                    .insert_with_key(&key, Arc::clone(&self.projection))
                    .await
                {
                    binding
                        .shared_projection
                        .store(Arc::downgrade(&self.projection));
                    self.projection
                        .live_row_coverage_accounted
                        .store(true, AtomicOrdering::Release);
                }
            }
        }
        Ok(coverage)
    }

    /// Return whether `mask` selects every live document stored in this
    /// partition. Reuses already-cached `live_row_coverage` with zero
    /// allocation, and lazily builds it only when `allow_lazy_build` is true
    /// (unbudgeted queries) and `mask` can plausibly cover the whole partition.
    async fn mask_selects_all_live(
        &self,
        mask: &RowAddrMask,
        distinct_row_per_doc: bool,
        allow_lazy_build: bool,
    ) -> Result<bool> {
        if let Some(coverage) = self.projection.live_row_coverage.get() {
            return Ok(mask.selects_all(coverage));
        }
        if !allow_lazy_build || !self.mask_may_select_all_live(mask, distinct_row_per_doc) {
            return Ok(false);
        }
        let coverage = self.live_row_coverage().await?;
        Ok(mask.selects_all(coverage))
    }

    /// Decide whether another unknown-order source should be materialized.
    ///
    /// A single sparse query avoids an O(all documents) validation. Repeated
    /// queries share this lock-free budget through the immutable version
    /// projection, so materialization cannot remain the permanent execution
    /// mode once its cumulative upper-bound cost exceeds one validation
    /// threshold.
    pub(super) fn should_materialize_unknown_projection(
        &self,
        source_cost: usize,
        flat_search_percent_threshold: u64,
    ) -> bool {
        let mut current = self
            .projection
            .materialized_candidate_cost
            .load(AtomicOrdering::Relaxed);
        let cumulative_cost = loop {
            let next = current.saturating_add(source_cost);
            match self
                .projection
                .materialized_candidate_cost
                .compare_exchange_weak(
                    current,
                    next,
                    AtomicOrdering::Relaxed,
                    AtomicOrdering::Relaxed,
                ) {
                Ok(_) => break next,
                Err(observed) => current = observed,
            }
        };

        (cumulative_cost as u128).saturating_mul(100)
            <= u128::from(flat_search_percent_threshold).saturating_mul(self.live_len() as u128)
    }

    #[cfg(test)]
    pub(super) fn ordered_validation_visited_docs(&self) -> usize {
        self.projection
            .ordered_validation_visited_docs
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Inspect ordered-validation state without starting validation or waiting
    /// for another query's validation.
    pub(super) fn cached_row_address_order(&self) -> CachedRowAddressOrder {
        CachedRowAddressOrder::from_raw(
            self.projection
                .ordered_validation
                .load(AtomicOrdering::Acquire),
        )
    }

    fn compute_ordered_validation(
        &self,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        OrderedRowAddressProjection::validate(self)
    }

    fn publish_ordered_validation(
        &self,
        validation: &std::result::Result<(), RowAddressProjectionOrderError>,
    ) {
        let status = CachedRowAddressOrder::from_validation(validation);
        // All validation work happened before this non-blocking publication.
        // Immutable projections make racing results deterministic, so losing
        // the compare-exchange requires no reconciliation or wait.
        if let Err(observed) = self.projection.ordered_validation.compare_exchange(
            CachedRowAddressOrder::Unknown as u8,
            status as u8,
            AtomicOrdering::Release,
            AtomicOrdering::Relaxed,
        ) {
            debug_assert_eq!(
                observed, status as u8,
                "immutable row-address projection published conflicting validation states"
            );
        }
    }

    /// Validate that this row-granularity projection can be streamed in the
    /// shared row-address domain.
    pub(super) fn try_ordered_row_addresses(
        &self,
    ) -> std::result::Result<OrderedRowAddressProjection, RowAddressProjectionOrderError> {
        OrderedRowAddressProjection::try_new(self)
    }

    /// Return whether live documents in this projection have strictly increasing
    /// resolved row addresses with ascending `doc_id`.
    ///
    /// Both positive (`Ordered`) and negative (`Duplicate` / `OutOfOrder`) cache
    /// verdicts return in O(1) without rescanning.
    #[cfg(test)]
    pub(super) fn is_strictly_ordered_row_addresses(&self) -> bool {
        match self.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => true,
            CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder => false,
            CachedRowAddressOrder::Unknown => {
                let validation = self.compute_ordered_validation();
                self.publish_ordered_validation(&validation);
                validation.is_ok()
            }
        }
    }

    /// Return the lazily cached piecewise-monotonic decomposition of live row
    /// addresses into strictly increasing runs (`K <= MAX_MONOTONIC_ADDRESS_RUNS`).
    ///
    /// Callers must only invoke this on eligible cursor queries (`after.is_some()`
    /// with no external row-ID resolver) so cold non-cursor and SRID queries
    /// never pay an O(N) scan.
    pub(super) fn monotonic_row_address_runs(&self) -> Option<Arc<MonotonicRowAddressRuns>> {
        self.projection
            .monotonic_runs
            .get_or_init(|| MonotonicRowAddressRuns::build(self).map(Arc::new))
            .clone()
    }

    /// Non-triggering peek of a previously cached piecewise-monotonic hull.
    pub(super) fn peek_cached_monotonic_hull(&self) -> Option<(u64, u64)> {
        if let Some(runs) = self
            .projection
            .monotonic_runs
            .get()
            .and_then(Option::as_ref)
        {
            return runs.live_address_hull();
        }
        if self.cached_row_address_order() == CachedRowAddressOrder::Ordered {
            return self
                .try_ordered_row_addresses()
                .ok()
                .and_then(|ordered| ordered.live_address_hull());
        }
        None
    }

    fn stored_address(&self, index: usize) -> u64 {
        match &self.addresses {
            ResidentAddressValues::Shared { values, .. } => values.value(index),
            ResidentAddressValues::Owned(values) => values[index],
        }
    }

    pub(super) fn address(&self, doc_id: DocId) -> Option<u64> {
        if self
            .projection
            .live_docs
            .as_ref()
            .is_some_and(|live| !live.contains(doc_id.get()))
        {
            None
        } else {
            Some(self.stored_address(doc_id.as_usize()))
        }
    }

    /// Fold a native window without building or caching an uncharged reverse
    /// permutation. The common dense ordered projection uses two binary searches.
    pub(super) fn visit_address_window(
        &self,
        window: Range<u64>,
        mut visit: impl FnMut(u64, DocId),
    ) -> Result<()> {
        if window.is_empty() {
            return Ok(());
        }
        let dense_ordered = match self.try_ordered_row_addresses() {
            Ok(ordered) => !ordered.has_sparse_live_docs(),
            Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => false,
            Err(error @ RowAddressProjectionOrderError::Duplicate { .. }) => {
                return Err(Error::index(format!(
                    "invalid FTS row-address projection: {error}"
                )));
            }
        };
        if dense_ordered {
            let positions = AddressDocIdLookup::Identity.positions_in_address_range(
                self,
                window.start,
                window.end - 1,
            );
            for index in positions {
                visit(self.stored_address(index), DocId::new(index as u32));
            }
        } else {
            for index in 0..self.len() {
                let doc_id = DocId::new(index as u32);
                if let Some(address) = self.address(doc_id)
                    && window.contains(&address)
                {
                    visit(address, doc_id);
                }
            }
        }
        Ok(())
    }

    /// Add only fragments containing a visible document in this projection.
    pub(super) fn extend_candidate_fragments(
        &self,
        visibility: &DocVisibility,
        fragments: &mut RoaringBitmap,
    ) {
        match visibility {
            DocVisibility::All => self.extend_fragments_where(fragments, |_| true),
            DocVisibility::Selected(selected) => {
                fragments.extend(
                    selected
                        .iter()
                        .filter_map(|doc| self.address(DocId::new(doc)))
                        .map(|addr| RowAddress::from(addr).fragment_id()),
                );
            }
            DocVisibility::Filtered { mask, .. } => {
                self.extend_fragments_where(fragments, |addr| mask.selected(addr));
            }
        }
    }

    pub(super) async fn candidate_fragment_scope(
        &self,
        visibility: &DocVisibility,
    ) -> Result<RoaringBitmap> {
        let find_fragments = |projection: &Self, visibility: &DocVisibility| {
            let mut scope = RoaringBitmap::new();
            projection.extend_candidate_fragments(visibility, &mut scope);
            scope
        };
        if visibility.len(self.len()) < 4096 {
            return Ok(find_fragments(self, visibility));
        }
        let projection = self.clone();
        let visibility = visibility.clone();
        spawn_cpu(move || Ok(find_fragments(&projection, &visibility))).await
    }

    fn extend_fragments_where(&self, fragments: &mut RoaringBitmap, visible: impl Fn(u64) -> bool) {
        let mut include = |doc| {
            let address = self.stored_address(doc as usize);
            let fragment = RowAddress::from(address).fragment_id();
            if !fragments.contains(fragment) && visible(address) {
                fragments.insert(fragment);
            }
        };
        if let Some(live) = &self.projection.live_docs {
            live.iter().for_each(&mut include);
        } else {
            (0..self.len() as u32).for_each(include);
        }
    }

    fn live_doc_ids(&self) -> Arc<RoaringBitmap> {
        self.projection
            .live_docs
            .clone()
            .unwrap_or_else(|| Arc::new((0..self.len() as u32).collect()))
    }

    /// True iff every slot is live and addresses ascend strictly with DocId.
    ///
    /// DocId order then equals address order and no two documents share a row,
    /// so a contiguous DocId range spans a contiguous address interval. Row
    /// granularity relies on the second half: cross-field statistics count
    /// distinct rows, so an ascending partition can answer
    /// [`AddressKeyedDocuments::num_distinct_rows`] without walking it.
    ///
    /// The ordering half is [`OrderedRowAddressProjection`], whose verdict this
    /// projection already caches for the cross-column scorer. Density is the
    /// extra condition: an ordered projection may still hold dead slots, and
    /// those report [`RowAddress::TOMBSTONE_ROW`], which the block-skip cursor
    /// cannot tell from an exhausted cursor. A remapper is attached whenever the
    /// dataset carries a fragment reuse index, even when it retains every
    /// document, so liveness has to be decided on cardinality.
    pub(super) fn dense_and_strictly_ascending(&self) -> bool {
        // A cached invalid verdict already decides the answer. Asking for the
        // ordered view would rebuild its diagnostics by rescanning the documents
        // up to the first violation, only to discard them.
        if matches!(
            self.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate | CachedRowAddressOrder::OutOfOrder
        ) {
            return false;
        }
        match self.try_ordered_row_addresses() {
            Ok(ordered) => !ordered.has_sparse_live_docs(),
            Err(_) => false,
        }
    }

    async fn doc_ids_by_address(&self) -> Result<Arc<AddressDocIdLookup>> {
        self.doc_ids_by_address_with_cache(
            None,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    async fn doc_ids_by_address_with_guard(
        &self,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Arc<AddressDocIdLookup>> {
        self.doc_ids_by_address_with_cache(
            None,
            guard,
            #[cfg(test)]
            pause_hook,
        )
        .await
    }

    async fn doc_ids_by_address_with_cache(
        &self,
        cache_override: Option<&WeakLanceCache>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Arc<AddressDocIdLookup>> {
        if let Some(binding) = &self.projection_cache {
            let cache = cache_override.unwrap_or(&binding.index_cache);
            if cache.is_enabled() {
                if let Some(lookup) = binding.shared_reverse_lookup.load().upgrade() {
                    if cache_override.is_none() {
                        return Ok(lookup);
                    }
                    let key = PartitionReverseLookupKey {
                        mapping_id: binding.mapping_id,
                        partition_id: binding.partition_id,
                    };
                    if let Some(actual) = fetch_active_warm_ram_entry(cache, &key).await {
                        binding.shared_reverse_lookup.store(Arc::downgrade(&actual));
                        return Ok(actual);
                    }
                    cache.insert_with_key(&key, lookup.clone()).await;
                    return Ok(lookup);
                }
                let projection = self.clone();
                let key = PartitionReverseLookupKey {
                    mapping_id: binding.mapping_id,
                    partition_id: binding.partition_id,
                };
                let lookup = cache
                    .get_or_insert_with_key(key, || async move {
                        spawn_cpu(move || {
                            let _guard = guard;
                            #[cfg(test)]
                            if let Some(hook) = pause_hook {
                                hook();
                            }
                            Result::Ok(AddressDocIdLookup::build(&projection))
                        })
                        .await
                    })
                    .await?;
                binding.shared_reverse_lookup.store(Arc::downgrade(&lookup));
                return Ok(lookup);
            }
        }
        self.projection
            .doc_ids_by_address
            .get_or_try_init(|| {
                let projection = self.clone();
                async move {
                    spawn_cpu(move || {
                        let _guard = guard;
                        #[cfg(test)]
                        if let Some(hook) = pause_hook {
                            hook();
                        }
                        Result::Ok(Arc::new(AddressDocIdLookup::build(&projection)))
                    })
                    .await
                }
            })
            .await
            .cloned()
    }

    /// Map sorted, deduplicated row-address candidates into live local DocIds.
    ///
    /// The reusable reverse lookup handles unordered remapped projections. A
    /// candidate that resolves to multiple live DocIds is rejected as an
    /// invalid FTS row-address projection instead of silently merging them.
    /// The lookup is exact for any candidate order; sorting only avoids
    /// redundant caller work.
    pub(super) async fn select_sorted_addresses(&self, addresses: &[u64]) -> Result<RoaringBitmap> {
        if addresses.is_empty() || self.live_len() == 0 {
            return Ok(RoaringBitmap::new());
        }

        let ordered = match self.cached_row_address_order() {
            CachedRowAddressOrder::Ordered => {
                Some(self.try_ordered_row_addresses().map_err(|error| {
                    Error::index(format!("invalid FTS row-address projection: {error}"))
                })?)
            }
            CachedRowAddressOrder::OutOfOrder => None,
            CachedRowAddressOrder::Unknown | CachedRowAddressOrder::Duplicate => {
                let projection = self.clone();
                match spawn_cpu(move || Result::Ok(projection.try_ordered_row_addresses())).await? {
                    Ok(ordered) => Some(ordered),
                    Err(error @ RowAddressProjectionOrderError::Duplicate { .. }) => {
                        return Err(Error::index(format!(
                            "invalid FTS row-address projection: {error}"
                        )));
                    }
                    Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => None,
                }
            }
        };
        if let Some(ordered) = ordered {
            return Ok(ordered.select_sorted_addresses(addresses));
        }

        let lookup = self.doc_ids_by_address().await?;
        lookup
            .matching_sorted_addresses(self, addresses)
            .map_err(|error| Error::index(format!("invalid FTS row-address projection: {error}")))
    }

    async fn materialize_visibility(self, mask: Arc<RowAddrMask>) -> Result<DocVisibility> {
        self.materialize_visibility_with_guard(
            mask,
            None,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    async fn materialize_visibility_with_guard(
        self,
        mask: Arc<RowAddrMask>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        pinned_lookup: Option<Arc<AddressDocIdLookup>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<DocVisibility> {
        let lookup = match pinned_lookup {
            Some(lookup) => lookup,
            None => {
                self.doc_ids_by_address_with_guard(
                    guard.clone(),
                    #[cfg(test)]
                    pause_hook,
                )
                .await?
            }
        };
        let projection = self;
        spawn_cpu(move || {
            let _guard = guard;
            Result::Ok(lookup.visibility(&projection, &mask))
        })
        .await
    }
}

/// Query-local selection in the partition-local DocId domain.
#[derive(Debug, Clone)]
pub(super) enum DocVisibility {
    All,
    Selected(Arc<RoaringBitmap>),
    Filtered {
        projection: ResidentAddressProjection,
        mask: Arc<RowAddrMask>,
    },
}

impl DocVisibility {
    pub(crate) fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    #[inline]
    pub(crate) fn selected(&self, doc_id: DocId) -> bool {
        match self {
            Self::All => true,
            Self::Selected(selected) => selected.contains(doc_id.get()),
            Self::Filtered { projection, mask } => projection
                .address(doc_id)
                .is_some_and(|address| mask.selected(address)),
        }
    }

    pub(crate) fn len(&self, total_docs: usize) -> usize {
        match self {
            Self::All => total_docs,
            Self::Selected(selected) => selected.len() as usize,
            Self::Filtered { .. } => total_docs,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Selected(selected) if selected.is_empty())
    }

    /// Conservatively prove a partition empty before loading its posting lists.
    /// Bounds use live, remapped row IDs; overlapping bounds still require exact
    /// filtering during scoring. Block lists cannot use this allow-list proof.
    pub(super) async fn may_match(&self) -> Result<bool> {
        self.may_match_with_guard(
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    pub(super) async fn may_match_with_guard(
        &self,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        #[cfg(test)] pause_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<bool> {
        let Self::Filtered { projection, mask } = self else {
            return Ok(!self.is_empty());
        };
        let Some(allowed) = mask.allow_list() else {
            return Ok(true);
        };
        let hull = projection
            .projection
            .live_address_hull
            .get_or_try_init(|| {
                let projection = projection.clone();
                async move {
                    spawn_cpu(move || {
                        let _guard = guard;
                        #[cfg(test)]
                        if let Some(hook) = pause_hook {
                            hook();
                        }
                        Result::Ok(projection.live_address_hull())
                    })
                    .await
                }
            })
            .await?;
        let Some((minimum, maximum)) = *hull else {
            return Ok(false);
        };
        Ok(allowed.iter().any(|(&key, selection)| {
            // These are numeric buckets for both stable IDs and physical
            // addresses; no physical-fragment ownership is assumed here.
            let bucket_start = u64::from(RowAddress::new_from_parts(key, 0));
            let bucket_end = u64::from(RowAddress::new_from_parts(key, u32::MAX));
            if bucket_end < minimum || bucket_start > maximum {
                return false;
            }
            match selection {
                RowAddrSelection::Full => true,
                RowAddrSelection::Partial(rows) => rows
                    .range(
                        (minimum.max(bucket_start) - bucket_start) as u32
                            ..=(maximum.min(bucket_end) - bucket_start) as u32,
                    )
                    .next()
                    .is_some(),
            }
        }))
    }

    pub(crate) fn iter(&self) -> Option<impl Iterator<Item = DocId> + '_> {
        match self {
            Self::Selected(selected) => Some(selected.iter().map(DocId::new)),
            Self::All | Self::Filtered { .. } => None,
        }
    }

    /// Iterate selected `DocId`s in `[start, end_exclusive)` directly via
    /// `RoaringBitmap::range` in ascending `DocId` order with O(log containers)
    /// seek and zero full-bitmap scan or allocation.
    pub(crate) fn iter_range(
        &self,
        start: u64,
        end_exclusive: Option<u64>,
    ) -> Option<Box<dyn Iterator<Item = DocId> + '_>> {
        match self {
            Self::Selected(selected) => {
                let Ok(lo) = u32::try_from(start) else {
                    return Some(Box::new(std::iter::empty()));
                };
                match end_exclusive {
                    Some(end) => {
                        if end <= start {
                            return Some(Box::new(std::iter::empty()));
                        }
                        match u32::try_from(end) {
                            Ok(hi) => Some(Box::new(selected.range(lo..hi).map(DocId::new))),
                            Err(_) => Some(Box::new(selected.range(lo..).map(DocId::new))),
                        }
                    }
                    None => Some(Box::new(selected.range(lo..).map(DocId::new))),
                }
            }
            Self::All | Self::Filtered { .. } => None,
        }
    }

    /// Return `false` if this visibility provably contains no selected `DocId`
    /// in `[start, end_exclusive)` (O(log containers) for `Selected`;
    /// conservative `true` for `All` and `Filtered`).
    pub(crate) fn has_selected_in_range(&self, start: u64, end_exclusive: u64) -> bool {
        if start >= end_exclusive {
            return false;
        }
        match self {
            Self::Selected(selected) => {
                let Ok(lo) = u32::try_from(start) else {
                    return false;
                };
                match u32::try_from(end_exclusive) {
                    Ok(hi) => selected.range(lo..hi).next().is_some(),
                    Err(_) => selected.range(lo..).next().is_some(),
                }
            }
            Self::All | Self::Filtered { .. } => true,
        }
    }
}

/// A request's row-ID translation, excluded from reader-free cache snapshots.
#[derive(Clone)]
pub(super) enum DocumentRemapping {
    Sync(Arc<dyn RowIdRemapper>),
    Batch(Arc<dyn BatchRowIdRemapper>),
}

/// Reader-free, zero-strong-payload shared state preserved across verified
/// `FtsMappingSnapshot` idle caching and `with_store_and_cache` rebinds.
#[derive(Debug, Clone)]
pub(super) struct PartitionDocumentsSharedState {
    pub(super) shared_lengths: Arc<ArcSwapWeak<DocLengths>>,
    pub(super) shared_projection: Arc<ArcSwapWeak<VersionAddressProjection>>,
    pub(super) shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
    pub(super) shared_addresses: Arc<ArcSwapWeak<UInt64Array>>,
    pub(super) shared_address_reservations: Arc<SharedAddressReservationTable>,
    pub(super) ordered_validation: Arc<AtomicU8>,
    pub(super) prewarm_complete: Arc<OnceCell<()>>,
}

impl DeepSizeOf for PartitionDocumentsSharedState {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        std::mem::size_of::<ArcSwapWeak<DocLengths>>()
            + std::mem::size_of::<ArcSwapWeak<VersionAddressProjection>>()
            + std::mem::size_of::<ArcSwapWeak<AddressDocIdLookup>>()
            + std::mem::size_of::<ArcSwapWeak<UInt64Array>>()
            + std::mem::size_of::<SharedAddressReservationTable>()
            + std::mem::size_of::<AtomicU8>()
            + std::mem::size_of::<OnceCell<()>>()
    }
}

/// Modern query-side document state for one partition.
pub(super) struct PartitionDocuments {
    store: Arc<dyn IndexStore>,
    path: String,
    partition_id: u64,
    index_cache: WeakLanceCache,
    mapping_id: Uuid,
    use_physical_cache: bool,
    num_docs: usize,
    coordinate_rank: usize,
    persisted_total_tokens: Option<u64>,
    quantized_scoring: bool,
    /// The column this file names its document identities with, resolved once
    /// at load ([`docs_identity_column_of`]) so every read of the file agrees
    /// and `InvertedIndex::load` can check it against the domain the manifest
    /// declares.
    identity_column: &'static str,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    remapper: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    lengths: Arc<OnceCell<Arc<DocLengths>>>,
    shared_lengths: Arc<ArcSwapWeak<DocLengths>>,
    projection: Arc<OnceCell<Arc<VersionAddressProjection>>>,
    shared_projection: Arc<ArcSwapWeak<VersionAddressProjection>>,
    shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
    shared_addresses: Arc<ArcSwapWeak<UInt64Array>>,
    shared_address_reservations: Arc<SharedAddressReservationTable>,
    ordered_validation: Arc<AtomicU8>,
    prewarm_complete: Arc<OnceCell<()>>,
    #[cfg(test)]
    reverse_lookup_pause_hook: Arc<ReverseLookupPauseHook>,
    #[cfg(test)]
    live_hull_pause_hook: Arc<ReverseLookupPauseHook>,
}

#[cfg(test)]
#[derive(Default)]
struct ReverseLookupPauseHook(std::sync::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>);

#[cfg(test)]
impl std::fmt::Debug for ReverseLookupPauseHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ReverseLookupPauseHook")
    }
}

/// Load-boundary discriminator between the read-only legacy representation and
/// the typed partitioned representation.  Query code dispatches on this enum
/// once; modern scoring never receives a partial legacy [`DocSet`].
#[derive(Debug, Clone)]
pub(super) enum PartitionDocumentStore {
    Legacy(Arc<DocSet>),
    Modern(Arc<PartitionDocuments>),
}

impl DeepSizeOf for PartitionDocumentStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Legacy(docs) => docs.deep_size_of_children(context),
            Self::Modern(docs) => docs.deep_size_of_children(context),
        }
    }
}

impl PartitionDocumentStore {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Legacy(docs) => docs.len(),
            Self::Modern(docs) => docs.len(),
        }
    }

    pub(crate) fn coordinate_rank(&self) -> usize {
        match self {
            Self::Legacy(docs) => docs.coordinate_rank(),
            Self::Modern(docs) => docs.coordinate_rank(),
        }
    }

    /// The column the partition's file names its document identities with,
    /// which `InvertedIndex::load` checks against the domain the manifest
    /// declared for the segment.
    pub(crate) fn identity_column(&self) -> &'static str {
        match self {
            Self::Legacy(docs) => docs.identity_column(),
            Self::Modern(docs) => docs.identity_column(),
        }
    }

    pub(crate) fn legacy(&self) -> Option<&Arc<DocSet>> {
        match self {
            Self::Legacy(docs) => Some(docs),
            Self::Modern(_) => None,
        }
    }

    pub(crate) fn modern(&self) -> Option<&Arc<PartitionDocuments>> {
        match self {
            Self::Legacy(_) => None,
            Self::Modern(docs) => Some(docs),
        }
    }

    pub(crate) async fn stats_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<PartitionStats> {
        match self {
            Self::Legacy(docs) => Ok(PartitionStats {
                num_docs: docs.len(),
                total_tokens: docs.total_tokens_num(),
            }),
            Self::Modern(docs) => docs.stats_with_io_stats(io_stats).await,
        }
    }

    pub(crate) fn cached_stats(&self) -> Option<PartitionStats> {
        match self {
            Self::Legacy(docs) => Some(PartitionStats {
                num_docs: docs.len(),
                total_tokens: docs.total_tokens_num(),
            }),
            Self::Modern(docs) => docs.cached_stats(),
        }
    }

    pub(crate) async fn prewarm(&self) -> Result<()> {
        match self {
            Self::Legacy(_) => Ok(()),
            Self::Modern(docs) => docs.prewarm().await,
        }
    }

    #[cfg(test)]
    pub(crate) fn query_ready(&self) -> bool {
        match self {
            Self::Legacy(_) => true,
            Self::Modern(docs) => docs.query_ready(),
        }
    }

    #[cfg(test)]
    pub(crate) fn prewarm_status(&self) -> FtsPrewarmDocumentStatus {
        match self {
            Self::Legacy(_) => FtsPrewarmDocumentStatus {
                prewarm_complete: true,
                scoring_ready: true,
                reverse_lookup_ready: true,
                ascending_addresses_ready: true,
                projection_resident: true,
            },
            Self::Modern(docs) => docs.prewarm_status(),
        }
    }

    pub(crate) async fn prewarm_status_async(
        &self,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        match self {
            Self::Legacy(_) => FtsPrewarmDocumentStatus {
                prewarm_complete: true,
                scoring_ready: true,
                reverse_lookup_ready: true,
                ascending_addresses_ready: true,
                projection_resident: true,
            },
            Self::Modern(docs) => docs.prewarm_status_async(passive_only).await,
        }
    }

    pub(crate) async fn load_build_docset(&self) -> Result<DocSet> {
        match self {
            Self::Legacy(docs) => Ok((**docs).clone()),
            Self::Modern(docs) => docs.load_build_docset().await,
        }
    }

    /// Estimated `(num_docs, bytes_per_doc_row)` for pre-load budget admission
    /// without reading `docs.lance`.
    pub(crate) fn estimated_docset_load_bytes(&self) -> (usize, usize) {
        match self {
            Self::Legacy(docs) => (docs.len(), 8 + 4 + 4 * docs.coordinate_rank()),
            Self::Modern(docs) => (docs.num_docs, 8 + 4 + 4 * docs.coordinate_rank),
        }
    }

    /// Stream `docs.lance` in bounded 65,536-row chunks with zero `inv`
    /// allocation, applying any active FRI remapping in place (tombstoning
    /// deleted rows) so filtered rewrites never spike peak memory.
    pub(crate) async fn load_build_docset_for_filter(&self) -> Result<DocSet> {
        match self {
            Self::Legacy(docs) => {
                let mut cloned = (**docs).clone();
                cloned.clear_reverse_lookup();
                Ok(cloned)
            }
            Self::Modern(docs) => docs.load_build_docset_for_filter().await,
        }
    }

    /// This partition's documents keyed by row address; see
    /// [`AddressKeyedDocuments`].
    #[cfg(test)]
    pub(crate) async fn address_keyed(&self) -> Result<AddressKeyedDocuments> {
        self.address_keyed_with_io_stats(None).await
    }

    pub(crate) async fn address_keyed_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<AddressKeyedDocuments> {
        match self {
            Self::Legacy(docs) => Ok(AddressKeyedDocuments::from_docset(docs.clone())),
            Self::Modern(docs) => docs.address_keyed_with_io_stats(io_stats).await,
        }
    }
}

/// One partition's documents keyed by row address instead of [`DocId`].
///
/// A scan that spans several columns can only join them on the row address:
/// each column has its own index, its own partitioning and its own DocId space.
/// Such a scan needs both directions: `DocId -> address` to place a posting,
/// and `address -> length` to read a candidate row's contribution from a column
/// it may hold no posting for at all, which rules out carrying a DocId through
/// the merge instead.
///
/// The modern variant materializes nothing per query: it clones the partition's
/// cached lengths, its resident address projection and the address-sorted DocId
/// lookup, all of which are per-partition state that [`PartitionDocuments::prewarm`]
/// fills and that outlives the query. It does keep the whole address column
/// resident, unlike the single-column path which resolves addresses only for the
/// final top-k, because every candidate row needs a length from every column.
#[derive(Debug, Clone)]
pub(super) struct AddressKeyedDocuments(AddressKeyedSource);

#[derive(Debug, Clone)]
enum AddressKeyedSource {
    /// Legacy partitions already own a complete row-address-keyed [`DocSet`].
    Legacy(Arc<DocSet>),
    Modern {
        projection: ResidentAddressProjection,
        doc_ids_by_address: Arc<AddressDocIdLookup>,
        lengths: Arc<DocLengths>,
        /// Memoized per partition; see
        /// [`ResidentAddressProjection::dense_and_strictly_ascending`].
        strictly_ascending: bool,
    },
}

impl AddressKeyedDocuments {
    /// View a legacy partition's complete [`DocSet`], which is already keyed by
    /// row address.
    pub(crate) fn from_docset(docs: Arc<DocSet>) -> Self {
        Self(AddressKeyedSource::Legacy(docs))
    }

    /// Number of documents, counting the dead slots a remapped partition keeps
    /// so its DocIds stay aligned with the posting lists.
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.len(),
            AddressKeyedSource::Modern { lengths, .. } => lengths.len(),
        }
    }

    /// Row address of `doc_id`, or [`RowAddress::TOMBSTONE_ROW`] when the slot is
    /// not live.
    #[inline]
    pub(crate) fn row_address(&self, doc_id: u32) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.row_id(doc_id),
            AddressKeyedSource::Modern { projection, .. } => projection
                .address(DocId::new(doc_id))
                .unwrap_or(RowAddress::TOMBSTONE_ROW),
        }
    }

    /// Add the fragments that can contribute a hit under this source's mask.
    pub(super) fn extend_candidate_fragments(
        &self,
        mask: &RowAddrMask,
        fragments: &mut RoaringBitmap,
    ) {
        match &self.0 {
            AddressKeyedSource::Modern { projection, .. } => {
                projection.extend_fragments_where(fragments, |addr| mask.selected(addr));
            }
            AddressKeyedSource::Legacy(docs) => {
                for (&addr, _) in docs.iter() {
                    let fragment = RowAddress::from(addr).fragment_id();
                    if addr != RowAddress::TOMBSTONE_ROW
                        && !fragments.contains(fragment)
                        && mask.selected(addr)
                    {
                        fragments.insert(fragment);
                    }
                }
            }
        }
    }

    /// Closed `(min_address, max_address)` bounds of live documents in this
    /// partition when known in O(1), or `None` for legacy DocSets.
    /// Returns `Some((1, 0))` (an empty range) for an empty modern partition.
    #[inline]
    pub(crate) fn address_bounds(&self) -> Option<(u64, u64)> {
        match &self.0 {
            AddressKeyedSource::Legacy(_) => None,
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                ..
            } => {
                let len = doc_ids_by_address.len(projection);
                if len == 0 {
                    Some((1, 0))
                } else {
                    Some((
                        doc_ids_by_address.address_at(projection, 0),
                        doc_ids_by_address.address_at(projection, len - 1),
                    ))
                }
            }
        }
    }

    /// Total length of the row at `address`: the sum over every document the row
    /// owns in this partition, or 0 when the partition holds none (an empty or
    /// null field, a row outside the partition, or a dead slot).
    ///
    /// Released V1/V2 list indexes indexed each `List<String>` element as its own
    /// document, so one row can own a whole run of documents and every one of
    /// them contributes.
    #[inline]
    pub(crate) fn doc_length_at(&self, address: u64) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.doc_length_by_row_id(address),
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                lengths,
                ..
            } => doc_ids_by_address
                .positions_in_address_range(projection, address, address)
                .map(|position| {
                    u64::from(lengths.exact(DocId::new(doc_ids_by_address.doc_id_at(position))))
                })
                .sum(),
        }
    }

    /// Every live DocId the row at `address` owns in this partition.
    ///
    /// `None` for a legacy partition: its [`DocSet`] does not key documents by the
    /// DocIds a compressed posting list holds, so callers keep walking postings
    /// through [`Self::row_address`] there.
    pub(crate) fn doc_ids_at(&self, address: u64) -> Option<impl Iterator<Item = u32> + '_> {
        match &self.0 {
            AddressKeyedSource::Legacy(_) => None,
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                ..
            } => Some(
                doc_ids_by_address
                    .positions_in_address_range(projection, address, address)
                    .map(|position| doc_ids_by_address.doc_id_at(position)),
            ),
        }
    }

    /// Number of distinct row addresses the live documents cover.
    ///
    /// Equal to [`Self::len`] whenever each row owns a single live document.
    /// Row-granularity corpus statistics need this count; see
    /// [`Self::doc_length_at`] for why the two can differ.
    pub(crate) fn num_distinct_rows(&self) -> usize {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.num_distinct_rows(),
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                strictly_ascending,
                ..
            } => {
                if *strictly_ascending {
                    return self.len();
                }
                // The lookup lists the live DocIds in address order, so the
                // documents of one row form a contiguous run.
                count_row_id_runs(
                    (0..doc_ids_by_address.len(projection))
                        .map(|position| doc_ids_by_address.address_at(projection, position)),
                )
            }
        }
    }
}

impl std::fmt::Debug for PartitionDocuments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionDocuments")
            .field("path", &self.path)
            .field("num_docs", &self.num_docs)
            .field("coordinate_rank", &self.coordinate_rank)
            .field("persisted_total_tokens", &self.persisted_total_tokens)
            .field("lengths_loaded", &self.has_cached_lengths())
            .field("projection_loaded", &self.current_projection().is_some())
            .finish()
    }
}

impl DeepSizeOf for PartitionDocuments {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.lengths
            .get()
            .map(|lengths| lengths.deep_size_of_children(context))
            .unwrap_or(0)
            + self
                .projection
                .get()
                .map(|projection| projection.deep_size_of_children(context))
                .unwrap_or(0)
    }
}

pub(super) struct DocsFileMetadata {
    pub(super) num_docs: usize,
    pub(super) coordinate_rank: usize,
    pub(super) persisted_total_tokens: Option<u64>,
    pub(super) identity_column: &'static str,
}

impl PartitionDocuments {
    pub(super) fn parse_file_metadata(
        reader: &dyn IndexReader,
        path: &str,
    ) -> Result<DocsFileMetadata> {
        let num_docs = reader.num_rows();
        if num_docs > u32::MAX as usize {
            return Err(corrupt_docs(
                path,
                format!("document count {num_docs} exceeds dense DocId capacity"),
            ));
        }
        let persisted_total_tokens = reader
            .schema()
            .metadata
            .get(TOTAL_TOKENS_KEY)
            .map(|value| {
                value.parse::<u64>().map_err(|error| {
                    corrupt_docs(
                        path,
                        format!("invalid {TOTAL_TOKENS_KEY} metadata value {value:?}: {error}"),
                    )
                })
            })
            .transpose()?;
        let coordinate_rank = super::stored_document_coordinates(reader.schema()).len();
        let identity_column = docs_identity_column_of(reader)?;
        Ok(DocsFileMetadata {
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            identity_column,
        })
    }

    pub(crate) fn try_new(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        reader: &dyn IndexReader,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        quantized_scoring: bool,
    ) -> Result<Self> {
        let num_docs = reader.num_rows();
        if num_docs > u32::MAX as usize {
            return Err(corrupt_docs(
                &path,
                format!("document count {num_docs} exceeds dense DocId capacity"),
            ));
        }
        let persisted_total_tokens = reader
            .schema()
            .metadata
            .get(TOTAL_TOKENS_KEY)
            .map(|value| {
                value.parse::<u64>().map_err(|error| {
                    corrupt_docs(
                        &path,
                        format!("invalid {TOTAL_TOKENS_KEY} metadata value {value:?}: {error}"),
                    )
                })
            })
            .transpose()?;
        let coordinate_rank = super::stored_document_coordinates(reader.schema()).len();
        let identity_column = docs_identity_column_of(reader)?;
        Ok(Self {
            store,
            path,
            partition_id,
            index_cache,
            mapping_id: Uuid::new_v4(),
            use_physical_cache: false,
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            quantized_scoring,
            identity_column,
            remapper,
            batch_remapper: None,
            lengths: Arc::new(OnceCell::new()),
            shared_lengths: Arc::new(ArcSwapWeak::from(Weak::new())),
            projection: Arc::new(OnceCell::new()),
            shared_projection: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_reverse_lookup: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_addresses: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_address_reservations: Arc::new(SharedAddressReservationTable::default()),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            prewarm_complete: Arc::new(OnceCell::new()),
            #[cfg(test)]
            reverse_lookup_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
            #[cfg(test)]
            live_hull_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_physical(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        mapping_id: Uuid,
        num_docs: usize,
        coordinate_rank: usize,
        persisted_total_tokens: Option<u64>,
        quantized_scoring: bool,
        identity_column: &'static str,
        remapping: Option<DocumentRemapping>,
        shared_state: Option<PartitionDocumentsSharedState>,
    ) -> Self {
        let (remapper, batch_remapper) = match remapping {
            Some(DocumentRemapping::Sync(remapper)) => (Some(remapper), None),
            Some(DocumentRemapping::Batch(remapper)) => (None, Some(remapper)),
            None => (None, None),
        };
        let state = shared_state.unwrap_or_else(|| PartitionDocumentsSharedState {
            shared_lengths: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_projection: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_reverse_lookup: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_addresses: Arc::new(ArcSwapWeak::from(Weak::new())),
            shared_address_reservations: Arc::new(SharedAddressReservationTable::default()),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            prewarm_complete: Arc::new(OnceCell::new()),
        });
        let docs = Self {
            store,
            path,
            partition_id,
            index_cache,
            mapping_id,
            use_physical_cache: true,
            num_docs,
            coordinate_rank,
            persisted_total_tokens,
            quantized_scoring,
            identity_column,
            remapper,
            batch_remapper,
            lengths: Arc::new(OnceCell::new()),
            shared_lengths: state.shared_lengths,
            projection: Arc::new(OnceCell::new()),
            shared_projection: state.shared_projection,
            shared_reverse_lookup: state.shared_reverse_lookup,
            shared_addresses: state.shared_addresses,
            shared_address_reservations: state.shared_address_reservations,
            ordered_validation: state.ordered_validation,
            prewarm_complete: state.prewarm_complete,
            #[cfg(test)]
            reverse_lookup_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
            #[cfg(test)]
            live_hull_pause_hook: Arc::new(ReverseLookupPauseHook::default()),
        };
        docs.prebind_from_cache();
        docs
    }

    pub(super) fn shared_state(&self) -> PartitionDocumentsSharedState {
        PartitionDocumentsSharedState {
            shared_lengths: self.shared_lengths.clone(),
            shared_projection: self.shared_projection.clone(),
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
            shared_addresses: self.shared_addresses.clone(),
            shared_address_reservations: self.shared_address_reservations.clone(),
            ordered_validation: self.ordered_validation.clone(),
            prewarm_complete: self.prewarm_complete.clone(),
        }
    }

    pub(crate) fn prebind_from_cache(&self) {
        if !self.use_physical_cache || !self.index_cache.is_enabled() {
            return;
        }
        if self.shared_lengths.load().strong_count() == 0
            && let Some(lengths) = self.index_cache.try_get_immediate_with_key(&DocLengthsKey {
                partition_id: self.partition_id,
            })
        {
            self.shared_lengths.store(Arc::downgrade(&lengths));
        }
        if self.shared_projection.load().strong_count() == 0
            && let Some(projection) =
                self.index_cache
                    .try_get_immediate_with_key(&PartitionAddressProjectionKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    })
        {
            self.shared_projection.store(Arc::downgrade(&projection));
        }
        if self.shared_reverse_lookup.load().strong_count() == 0
            && let Some(lookup) =
                self.index_cache
                    .try_get_immediate_with_key(&PartitionReverseLookupKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    })
        {
            self.shared_reverse_lookup.store(Arc::downgrade(&lookup));
        }
        if self.shared_addresses.load().strong_count() == 0
            && let Some(row_ids) = self.index_cache.try_get_immediate_with_key(&DocRowIdsKey {
                partition_id: self.partition_id,
            })
        {
            self.shared_addresses
                .store(Arc::downgrade(&row_ids.row_ids));
        }
    }

    /// Async RAM-only probe sibling of [`Self::prebind_from_cache`] so
    /// async-only cache backends (such as Moka) also prebind resident document
    /// metadata across address mappings without promoting from disk.
    pub(crate) async fn prebind_from_cache_async(&self) {
        if !self.use_physical_cache || !self.index_cache.is_enabled() {
            return;
        }
        if self.shared_lengths.load().strong_count() == 0 {
            let key = DocLengthsKey {
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(lengths) = hit {
                self.shared_lengths.store(Arc::downgrade(&lengths));
            }
        }
        if self.shared_projection.load().strong_count() == 0 {
            let key = PartitionAddressProjectionKey {
                mapping_id: self.mapping_id,
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(projection) = hit {
                self.shared_projection.store(Arc::downgrade(&projection));
            }
        }
        if self.shared_reverse_lookup.load().strong_count() == 0 {
            let key = PartitionReverseLookupKey {
                mapping_id: self.mapping_id,
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(lookup) = hit {
                self.shared_reverse_lookup.store(Arc::downgrade(&lookup));
            }
        }
        if self.shared_addresses.load().strong_count() == 0 {
            let key = DocRowIdsKey {
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await);
            if let Some(row_ids) = hit {
                self.shared_addresses
                    .store(Arc::downgrade(&row_ids.row_ids));
            }
        }
    }

    /// Additive sibling of [`Self::try_new`] for mappings that require
    /// asynchronous batch row-ID translation.
    pub(crate) fn try_new_with_remapping(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        index_cache: WeakLanceCache,
        reader: &dyn IndexReader,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        quantized_scoring: bool,
    ) -> Result<Self> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let mut docs = Self::try_new(
            store,
            path,
            partition_id,
            index_cache,
            reader,
            None,
            quantized_scoring,
        )?;
        docs.batch_remapper = remapping;
        debug_assert!(docs.remapper.is_none() || docs.batch_remapper.is_none());
        Ok(docs)
    }

    /// Share reader-free state within the same index and fragment-reuse namespace.
    /// Cache misses use the current store and remapper; no previous request's
    /// readers or storage credentials are retained by the shared cells.
    pub(crate) fn with_store(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
    ) -> Self {
        self.with_store_and_cache(store, remapping, None)
    }

    /// Like [`Self::with_store`], optionally rebinding the weak partition cache
    /// handle to a live `LanceCache` across session turnover while preserving
    /// decoded document lengths and projections.
    pub(crate) fn with_store_and_cache(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        index_cache: Option<&lance_core::cache::LanceCache>,
    ) -> Self {
        let (remapper, batch_remapper) = match remapping {
            Some(DocumentRemapping::Sync(remapper)) => (Some(remapper), None),
            Some(DocumentRemapping::Batch(remapper)) => (None, Some(remapper)),
            None => (None, None),
        };
        Self {
            store,
            path: self.path.clone(),
            partition_id: self.partition_id,
            index_cache: index_cache
                .map(WeakLanceCache::from)
                .unwrap_or_else(|| self.index_cache.clone()),
            mapping_id: self.mapping_id,
            use_physical_cache: self.use_physical_cache,
            num_docs: self.num_docs,
            coordinate_rank: self.coordinate_rank,
            persisted_total_tokens: self.persisted_total_tokens,
            quantized_scoring: self.quantized_scoring,
            identity_column: self.identity_column,
            remapper,
            batch_remapper,
            lengths: self.lengths.clone(),
            shared_lengths: self.shared_lengths.clone(),
            projection: self.projection.clone(),
            shared_projection: self.shared_projection.clone(),
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
            shared_addresses: self.shared_addresses.clone(),
            shared_address_reservations: self.shared_address_reservations.clone(),
            ordered_validation: self.ordered_validation.clone(),
            prewarm_complete: self.prewarm_complete.clone(),
            #[cfg(test)]
            reverse_lookup_pause_hook: self.reverse_lookup_pause_hook.clone(),
            #[cfg(test)]
            live_hull_pause_hook: self.live_hull_pause_hook.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_reverse_lookup_pause_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.reverse_lookup_pause_hook.0.lock().unwrap() = hook;
    }

    #[cfg(test)]
    pub(crate) fn set_live_hull_pause_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.live_hull_pause_hook.0.lock().unwrap() = hook;
    }

    #[cfg(test)]
    pub(crate) fn live_hull_pause_hook(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.live_hull_pause_hook.0.lock().unwrap().clone()
    }

    pub(crate) fn len(&self) -> usize {
        self.num_docs
    }

    /// Bytes retained by the shared `UInt64Array` address column (`8N`).
    pub(crate) fn retained_address_bytes(&self) -> usize {
        self.num_docs.saturating_mul(std::mem::size_of::<u64>())
    }

    /// Upper-bound peak bytes allocated when materializing a cold address
    /// projection, including raw `ROW_ID`, remapped `Vec<u64>`, `live_docs`
    /// `RoaringBitmap`, and `remap_row_ids_async` chunk scratch buffers.
    pub(crate) fn address_projection_decode_bytes(&self) -> usize {
        let raw = self.num_docs.saturating_mul(std::mem::size_of::<u64>());
        if self.batch_remapper.is_some() || self.remapper.is_some() {
            // Peak live allocations for remapping:
            // 1. Raw `UInt64Array` (`8N`) + remapped `Vec<u64>` (`8N`).
            // 2. `RoaringBitmap` over `0..N`: at most 8 KiB + 64 B header per
            //    65,536-doc container (and <= 2 B/doc for tiny partitions).
            let containers = self.num_docs.div_ceil(65_536);
            let live_docs_upper = self
                .num_docs
                .saturating_mul(std::mem::size_of::<u16>())
                .min(containers.saturating_mul(8 * 1024))
                .saturating_add(containers.saturating_mul(64));
            // 3. Batch remapping chunk scratch (`C = min(N, BATCH_REMAP_CHUNK_SIZE)`):
            //    - `remap_row_ids_async`: outer `result: Vec<Option<u64>>` (`16C`).
            //    - `QueryRowIdRemapper::remap_row_ids_excluding`: inner
            //      `result: Vec<Option<u64>>` (`16C`), `output: Vec<Option<u64>>` (`16C`),
            //      `owned: Vec<bool>` (`1C`), `pending`/`positions: Vec<usize>` with
            //      growth headroom (`2 * size_of::<usize>() * C`), per-hop input
            //      `rows: Vec<u64>` (`8C`), and per-hop output `Vec<Option<u64>>` (`16C`).
            //    - `StablePartitionMapping::remap_row_ids`: `requests: Vec<(u64, usize)>`
            //      (`16C`) plus a full held `RowMapChunk` (`ROW_MAP_CACHE_CHUNK_BLOCKS *
            //      DEFAULT_BLOCK_ROWS` `u16` labels + Arrow validity bitmap), because even
            //      a sparse fragment with few non-null indexed docs decodes full row-map
            //      blocks / chunks.
            let batch_scratch = if self.batch_remapper.is_some() && self.num_docs > 0 {
                let chunk = self.num_docs.min(BATCH_REMAP_CHUNK_SIZE);
                let per_row_scratch = std::mem::size_of::<Option<u64>>()
                    .saturating_mul(4)
                    .saturating_add(std::mem::size_of::<bool>())
                    .saturating_add(std::mem::size_of::<usize>().saturating_mul(2))
                    .saturating_add(std::mem::size_of::<u64>())
                    .saturating_add(std::mem::size_of::<(u64, usize)>());
                let max_label_chunk_rows = crate::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BLOCKS
                    .saturating_mul(
                        lance_core::utils::stable_partition::DEFAULT_BLOCK_ROWS as usize,
                    );
                let label_chunk_bytes = crate::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BYTES
                    .saturating_add(max_label_chunk_rows.div_ceil(8));
                chunk
                    .saturating_mul(per_row_scratch)
                    .saturating_add(label_chunk_bytes)
            } else {
                0
            };
            raw.saturating_mul(2)
                .saturating_add(live_docs_upper)
                .saturating_add(batch_scratch)
        } else {
            raw
        }
    }

    fn has_cached_lengths(&self) -> bool {
        self.lengths.get().is_some() || self.shared_lengths.load().strong_count() > 0
    }

    fn current_projection(&self) -> Option<Arc<VersionAddressProjection>> {
        self.projection
            .get()
            .cloned()
            .or_else(|| self.shared_projection.load().upgrade())
    }

    /// Pin an already-resident reverse lookup or report the upper-bound `4N`
    /// build bytes required when none is currently alive. Callers pass the
    /// pinned lookup into [`Self::visibility_with_projection`] so cache
    /// eviction while awaiting projection loading cannot trigger an unreserved
    /// rebuild of the `Box<[u32]>` permutation.
    pub(crate) fn pin_or_size_reverse_lookup(&self) -> (Option<Arc<AddressDocIdLookup>>, usize) {
        let existing = self.shared_reverse_lookup.load().upgrade().or_else(|| {
            self.current_projection()
                .and_then(|projection| projection.doc_ids_by_address.get().cloned())
        });
        match existing {
            Some(lookup) => (Some(lookup), 0),
            None => (
                None,
                self.num_docs.saturating_mul(std::mem::size_of::<u32>()),
            ),
        }
    }

    fn projection_cache_binding(&self) -> Option<ProjectionCacheBinding> {
        self.use_physical_cache.then(|| ProjectionCacheBinding {
            index_cache: self.index_cache.clone(),
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
            shared_projection: self.shared_projection.clone(),
            shared_reverse_lookup: self.shared_reverse_lookup.clone(),
        })
    }

    pub(crate) fn identity_column(&self) -> &'static str {
        self.identity_column
    }

    /// Raw partition files are reusable only if maintenance needs neither
    /// address translation nor removal of any persisted document.
    ///
    /// Scans identities in explicit bounded 65,536-row `read_range` windows
    /// (and slices resident addresses into the same windows) so fallback
    /// readers inheriting `IndexReader::read_range_stream` never materialize
    /// the entire identity column before strict-memory admission, stopping on
    /// the first excluded row.
    pub(crate) async fn can_copy_unchanged(
        &self,
        filter: Option<&OldIndexDataFilter>,
    ) -> Result<bool> {
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            return Ok(false);
        }
        let Some(filter) = filter else {
            return Ok(true);
        };
        if self.num_docs == 0 {
            return Ok(true);
        }
        const CAN_COPY_WINDOW_ROWS: usize = 65_536;
        if let Some(row_ids) = self.shared_addresses.load().upgrade() {
            for start in (0..row_ids.len()).step_by(CAN_COPY_WINDOW_ROWS) {
                let len = (row_ids.len() - start).min(CAN_COPY_WINDOW_ROWS);
                let window = row_ids.slice(start, len);
                if filter.filter_row_ids(&window).true_count() != len {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let reader = self.reader().await?;
        for start in (0..self.num_docs).step_by(CAN_COPY_WINDOW_ROWS) {
            let end = (start + CAN_COPY_WINDOW_ROWS).min(self.num_docs);
            let batch = reader
                .read_range(start..end, Some(&[self.identity_column]))
                .await?;
            let row_ids = required_u64_column(&batch, self.identity_column, &self.path)?;
            if row_ids.null_count() != 0 {
                return Err(corrupt_docs(
                    &self.path,
                    format!("{} contains null values", self.identity_column),
                ));
            }
            let expected = end - start;
            if row_ids.len() != expected {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "{} returned {} rows for range {start}..{end}",
                        self.identity_column,
                        row_ids.len()
                    ),
                ));
            }
            if filter.filter_row_ids(row_ids).true_count() != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn coordinate_rank(&self) -> usize {
        self.coordinate_rank
    }

    #[cfg(test)]
    pub(crate) fn lengths_loaded(&self) -> bool {
        self.has_cached_lengths()
    }

    #[cfg(test)]
    pub(crate) fn projection_loaded(&self) -> bool {
        self.current_projection().is_some()
    }

    #[cfg(test)]
    pub(crate) fn address_buffer_handle(&self) -> Weak<UInt64Array> {
        self.shared_addresses.load_full()
    }

    pub(crate) fn projection_resident(&self) -> bool {
        let Some(projection) = self.current_projection() else {
            return false;
        };
        match &projection.addresses {
            AddressValues::Owned(_) => true,
            AddressValues::Shared { .. } => self.shared_addresses.load().strong_count() > 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn query_ready(&self) -> bool {
        self.prewarm_status().query_ready()
    }

    #[cfg(test)]
    pub(crate) fn prewarm_status(&self) -> FtsPrewarmDocumentStatus {
        FtsPrewarmDocumentStatus {
            prewarm_complete: self.prewarm_complete.initialized(),
            scoring_ready: self
                .cached_lengths()
                .is_some_and(|lengths| lengths.scoring_ready()),
            reverse_lookup_ready: self.pin_or_size_reverse_lookup().0.is_some(),
            ascending_addresses_ready: CachedRowAddressOrder::from_raw(
                self.ordered_validation.load(AtomicOrdering::Acquire),
            ) != CachedRowAddressOrder::Unknown,
            projection_resident: self.projection_resident(),
        }
    }

    pub(crate) async fn prewarm_status_async(
        &self,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        if self.use_physical_cache && self.index_cache.is_enabled() {
            return Self::prewarm_status_from_shared(
                &self.shared_state(),
                &self.index_cache,
                self.mapping_id,
                self.partition_id,
                self.quantized_scoring,
                passive_only,
            )
            .await;
        }

        let ascending_addresses_ready =
            CachedRowAddressOrder::from_raw(self.ordered_validation.load(AtomicOrdering::Acquire))
                != CachedRowAddressOrder::Unknown;
        let projection_resident = match self.projection.get() {
            Some(projection) => match &projection.addresses {
                AddressValues::Owned(_) => true,
                AddressValues::Shared { .. } => {
                    let row_ids_key = DocRowIdsKey {
                        partition_id: self.partition_id,
                    };
                    if passive_only {
                        if self.index_cache.is_enabled() {
                            self.index_cache.peek_resident_with_key(&row_ids_key).await
                        } else {
                            self.shared_addresses.load().strong_count() > 0
                        }
                    } else if self.index_cache.is_enabled() {
                        if self.index_cache.peek_resident_with_key(&row_ids_key).await {
                            match self
                                .index_cache
                                .with_load_origin(CacheLoadOrigin::Warm)
                                .get_resident_with_key(&row_ids_key)
                                .await
                            {
                                Some(actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                None => false,
                            }
                        } else if self.shared_addresses.load().strong_count() > 0 {
                            match fetch_active_warm_ram_entry(&self.index_cache, &row_ids_key).await
                            {
                                Some(actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                None => false,
                            }
                        } else {
                            false
                        }
                    } else {
                        self.shared_addresses.load().strong_count() > 0
                    }
                }
            },
            None => false,
        };

        FtsPrewarmDocumentStatus {
            prewarm_complete: self.prewarm_complete.initialized(),
            scoring_ready: self
                .lengths
                .get()
                .is_some_and(|lengths| lengths.scoring_ready()),
            reverse_lookup_ready: self
                .projection
                .get()
                .is_some_and(|projection| projection.doc_ids_by_address.initialized()),
            ascending_addresses_ready,
            projection_resident,
        }
    }

    pub(super) async fn prewarm_status_from_shared(
        shared: &PartitionDocumentsSharedState,
        index_cache: &WeakLanceCache,
        mapping_id: Uuid,
        partition_id: u64,
        quantized_scoring: bool,
        passive_only: bool,
    ) -> FtsPrewarmDocumentStatus {
        let ascending_addresses_ready = CachedRowAddressOrder::from_raw(
            shared.ordered_validation.load(AtomicOrdering::Acquire),
        ) != CachedRowAddressOrder::Unknown;
        let lengths_key = DocLengthsKey { partition_id };
        let proj_key = PartitionAddressProjectionKey {
            mapping_id,
            partition_id,
        };
        let reverse_key = PartitionReverseLookupKey {
            mapping_id,
            partition_id,
        };
        let row_ids_key = DocRowIdsKey { partition_id };

        if passive_only {
            let lengths_resident = index_cache.peek_resident_with_key(&lengths_key).await;
            let scoring_ready = lengths_resident
                && if quantized_scoring {
                    shared
                        .shared_lengths
                        .load()
                        .upgrade()
                        .is_some_and(|lengths| lengths.scoring_ready())
                } else {
                    true
                };
            let proj_resident_key = index_cache.peek_resident_with_key(&proj_key).await;
            let projection_resident = if proj_resident_key {
                match shared.shared_projection.load().upgrade() {
                    Some(proj) => match &proj.addresses {
                        AddressValues::Owned(_) => true,
                        AddressValues::Shared { .. } => {
                            index_cache.peek_resident_with_key(&row_ids_key).await
                        }
                    },
                    None => false,
                }
            } else {
                false
            };
            let reverse_lookup_ready = index_cache.peek_resident_with_key(&reverse_key).await;
            return FtsPrewarmDocumentStatus {
                prewarm_complete: shared.prewarm_complete.initialized(),
                scoring_ready,
                reverse_lookup_ready,
                ascending_addresses_ready,
                projection_resident,
            };
        }

        let scoring_ready = match fetch_active_warm_ram_entry(index_cache, &lengths_key).await {
            Some(actual) => {
                shared.shared_lengths.store(Arc::downgrade(&actual));
                actual.scoring_ready()
            }
            None => false,
        };
        let projection_resident = match fetch_active_warm_ram_entry(index_cache, &proj_key).await {
            Some(actual_proj) => {
                shared.shared_projection.store(Arc::downgrade(&actual_proj));
                match &actual_proj.addresses {
                    AddressValues::Owned(_) => true,
                    AddressValues::Shared { .. } => {
                        match fetch_active_warm_ram_entry(index_cache, &row_ids_key).await {
                            Some(actual_row_ids) => {
                                shared
                                    .shared_addresses
                                    .store(Arc::downgrade(&actual_row_ids.row_ids));
                                true
                            }
                            None => false,
                        }
                    }
                }
            }
            None => false,
        };
        let reverse_lookup_ready =
            match fetch_active_warm_ram_entry(index_cache, &reverse_key).await {
                Some(actual) => {
                    shared.shared_reverse_lookup.store(Arc::downgrade(&actual));
                    true
                }
                None => false,
            };

        FtsPrewarmDocumentStatus {
            prewarm_complete: shared.prewarm_complete.initialized(),
            scoring_ready,
            reverse_lookup_ready,
            ascending_addresses_ready,
            projection_resident,
        }
    }

    async fn reader(&self) -> Result<Arc<dyn IndexReader>> {
        self.reader_with_io_stats(None).await
    }

    async fn reader_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<dyn IndexReader>> {
        match io_stats {
            Some(stats) => {
                self.store
                    .open_index_file_with_io_stats(&self.path, stats)
                    .await
            }
            None => self.store.open_index_file(&self.path).await,
        }
    }

    async fn row_ids_column_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<UInt64Array>> {
        self.row_ids_column_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await
            .map(|(row_ids, _)| row_ids)
    }

    async fn row_ids_column_with_cache_and_reservation(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        Arc<UInt64Array>,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let store = self.store.clone();
        let path = self.path.clone();
        let num_docs = self.num_docs;
        let identity = self.identity_column;
        let cached = index_cache
            .get_or_insert_with_key(
                DocRowIdsKey {
                    partition_id: self.partition_id,
                },
                || async move {
                    let reader = match io_stats {
                        Some(stats) => store.open_index_file_with_io_stats(&path, stats).await?,
                        None => store.open_index_file(&path).await?,
                    };
                    let batch = reader.read_range(0..num_docs, Some(&[identity])).await?;
                    let row_ids = required_u64_column(&batch, identity, &path)?;
                    validate_document_identities(row_ids, num_docs, &path)?;
                    Ok(CachedDocRowIds {
                        row_ids: Arc::new(row_ids.clone()),
                    })
                },
            )
            .await?;
        let row_ids = cached.row_ids.clone();
        // Bind or deduplicate the pool-keyed reservation BEFORE publishing
        // `shared_addresses` so any concurrent reader upgrading the weak
        // pointer observes it immediately.
        let chosen_reservation = match pool_reservation {
            Some((pool, reservation))
                if self.remapper.is_none() && self.batch_remapper.is_none() =>
            {
                Some(self.shared_address_reservations.reuse_or_register(
                    &row_ids,
                    pool,
                    reservation,
                ))
            }
            Some((_, reservation)) => Some(reservation),
            None => None,
        };
        self.shared_addresses.store(Arc::downgrade(&row_ids));
        Ok((row_ids, chosen_reservation))
    }

    fn lengths_from_batch(&self, batch: &RecordBatch) -> Result<DocLengths> {
        let column = required_u32_column(batch, NUM_TOKEN_COL, &self.path)?;
        if column.null_count() != 0 {
            return Err(corrupt_docs(
                &self.path,
                format!("{NUM_TOKEN_COL} contains null values"),
            ));
        }
        let mut lengths = DocLengths::try_new(
            column.values().clone(),
            self.num_docs,
            self.persisted_total_tokens,
            self.quantized_scoring,
            &self.path,
        )?;
        if self.quantized_scoring
            && let Some(budget) = index_payload_budget(self.store.as_ref())
        {
            // The lengths cell survives the scoring caller. The quantized
            // backing stays admitted until the last owner drops the cell.
            let bytes = (self.num_docs as u64)
                .checked_mul(2)
                .ok_or_else(|| Error::backpressure("FTS document norms exceed their size bound"))?;
            lengths.admitted_norms = Some(budget.reserve(bytes)?);
        }
        Ok(lengths)
    }

    #[cfg(test)]
    pub(crate) async fn stats(&self) -> Result<PartitionStats> {
        self.stats_with_io_stats(None).await
    }

    pub(crate) async fn stats_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<PartitionStats> {
        let total_tokens = match self.persisted_total_tokens {
            Some(total_tokens) => total_tokens,
            None => self.lengths_with_io_stats(io_stats).await?.total_tokens(),
        };
        Ok(PartitionStats {
            num_docs: self.num_docs,
            total_tokens,
        })
    }

    pub(crate) fn cached_stats(&self) -> Option<PartitionStats> {
        self.persisted_total_tokens
            .or_else(|| self.cached_lengths().map(|lengths| lengths.total_tokens()))
            .map(|total_tokens| PartitionStats {
                num_docs: self.num_docs,
                total_tokens,
            })
    }

    #[cfg(test)]
    pub(crate) async fn lengths(&self) -> Result<Arc<DocLengths>> {
        self.lengths_with_io_stats(None).await
    }

    pub(crate) async fn lengths_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<DocLengths>> {
        self.lengths_with_cache(&self.index_cache, io_stats).await
    }

    async fn lengths_with_cache(
        &self,
        index_cache: &WeakLanceCache,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Arc<DocLengths>> {
        if self.use_physical_cache && index_cache.is_enabled() {
            if let Some(lengths) = self.shared_lengths.load().upgrade() {
                return Ok(lengths);
            }
            let key = DocLengthsKey {
                partition_id: self.partition_id,
            };
            if let Some(local_lengths) = self.lengths.get() {
                // Promote a local OnceCell loaded while cache capacity was 0
                // into the now-enabled cache with zero duplicate I/O.
                let cached = match index_cache.get_resident_with_key(&key).await {
                    Some(existing) => existing,
                    None => {
                        index_cache
                            .insert_with_key(&key, local_lengths.clone())
                            .await;
                        local_lengths.clone()
                    }
                };
                self.shared_lengths.store(Arc::downgrade(&cached));
                return Ok(cached);
            }
            let cached = index_cache
                .get_or_insert_with_key(key, || async {
                    let reader = self.reader_with_io_stats(io_stats).await?;
                    let batch = reader
                        .read_range(0..self.num_docs, Some(&[NUM_TOKEN_COL]))
                        .await?;
                    self.lengths_from_batch(&batch)
                })
                .await?;
            self.shared_lengths.store(Arc::downgrade(&cached));
            return Ok(cached);
        }
        if let Some(lengths) = self.lengths.get() {
            return Ok(lengths.clone());
        }
        self.lengths
            .get_or_try_init(|| async {
                let reader = self.reader_with_io_stats(io_stats).await?;
                let batch = reader
                    .read_range(0..self.num_docs, Some(&[NUM_TOKEN_COL]))
                    .await?;
                self.lengths_from_batch(&batch).map(Arc::new)
            })
            .await
            .cloned()
    }

    /// Return resident lengths without entering the asynchronous singleflight path.
    pub(crate) fn cached_lengths(&self) -> Option<Arc<DocLengths>> {
        self.lengths
            .get()
            .cloned()
            .or_else(|| self.shared_lengths.load().upgrade())
    }

    pub(super) fn resident_address_projection(&self) -> Option<ResidentAddressProjection> {
        let projection = self.current_projection()?;
        let (shared_addresses, shared_reservation) = match &projection.addresses {
            AddressValues::Shared { .. } => {
                let values = self.shared_addresses.load().upgrade()?;
                let reservation = self.shared_address_reservations.any_live(&values);
                (Some(values), reservation)
            }
            AddressValues::Owned(_) => (None, None),
        };
        projection.resident_with_reservation(
            shared_addresses,
            shared_reservation,
            self.projection_cache_binding(),
            false,
        )
    }

    /// Return whether this partition has an already-resident, unremapped, dense
    /// row-address projection whose cached validation proved strictly ascending
    /// addresses in local DocId order.
    ///
    /// This check is read-only and non-triggering: it never reads `docs.lance`,
    /// starts validation, or traverses documents, and it rejects any remapper,
    /// owned/remapped projection, deleted-slot bitmap (`live_docs`), evicted
    /// shared buffer, or non-`Ordered` validation state.
    pub(crate) fn has_resident_ordered_unremapped_addresses(&self) -> bool {
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            return false;
        }
        let Some(projection) = self.current_projection() else {
            return false;
        };
        matches!(projection.addresses, AddressValues::Shared { .. })
            && projection.live_docs.is_none()
            && self.shared_addresses.load().strong_count() > 0
            && CachedRowAddressOrder::from_raw(
                self.ordered_validation.load(AtomicOrdering::Acquire),
            ) == CachedRowAddressOrder::Ordered
    }

    /// Return the inclusive `(min_row_addr, max_row_addr)` hull of live
    /// documents if the address projection is already resident in memory and
    /// its cached validation is `Ordered` (or its `live_address_hull` cell is
    /// already populated). Never performs I/O, never starts validation, never
    /// traverses all documents, and never acquires a pool reservation.
    pub(super) fn peek_cached_live_address_hull(&self) -> Option<(u64, u64)> {
        let projection = self.current_projection()?;
        if let Some(cached) = projection.live_address_hull.get() {
            return *cached;
        }
        if CachedRowAddressOrder::from_raw(self.ordered_validation.load(AtomicOrdering::Acquire))
            != CachedRowAddressOrder::Ordered
        {
            return None;
        }
        let resident = match &projection.addresses {
            AddressValues::Owned(_) => {
                projection.resident_with_reservation(None, None, None, false)?
            }
            AddressValues::Shared { .. } => {
                let values = self.shared_addresses.load().upgrade()?;
                projection.resident_with_reservation(Some(values), None, None, false)?
            }
        };
        let ordered = resident.try_ordered_row_addresses().ok()?;
        ordered.live_address_hull()
    }

    /// Atomically pin a resident address projection and acquire (or reuse) a
    /// pool-scoped `8N` reservation for evictable `Shared` buffers.
    ///
    /// Concurrent readers sharing the same `(UInt64Array, MemoryPool)` reuse
    /// one reservation without double-charging; readers on different pools
    /// validate and charge their own pool independently.
    pub(super) fn acquire_resident_address_projection(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
    ) -> Result<
        Option<(
            ResidentAddressProjection,
            Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        )>,
    > {
        let Some(projection) = self.current_projection() else {
            return Ok(None);
        };
        let budgeted_query = memory_pool.is_some_and(is_finite_memory_pool);
        match &projection.addresses {
            AddressValues::Owned(_) => Ok(projection
                .resident_with_reservation(
                    None,
                    None,
                    self.projection_cache_binding(),
                    budgeted_query,
                )
                .map(|proj| (proj, None))),
            AddressValues::Shared { .. } => {
                let Some(values) = self.shared_addresses.load().upgrade() else {
                    return Ok(None);
                };
                let reservation = match memory_pool {
                    Some(pool) => Some(self.shared_address_reservations.get_or_reserve(
                        &values,
                        pool,
                        self.retained_address_bytes(),
                    )?),
                    None => self.shared_address_reservations.any_live(&values),
                };
                Ok(projection
                    .resident_with_reservation(
                        Some(values),
                        reservation.clone(),
                        self.projection_cache_binding(),
                        budgeted_query,
                    )
                    .map(|proj| (proj, reservation)))
            }
        }
    }

    pub(crate) async fn address_projection(&self) -> Result<ResidentAddressProjection> {
        self.address_projection_with_io_stats(None).await
    }

    pub(crate) async fn address_projection_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<ResidentAddressProjection> {
        self.address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await
            .map(|(proj, _)| proj)
    }

    /// Pin the existing projection, charging its shared buffer to the query
    /// pool, or reserve the cold decode before acquiring it.
    pub(super) async fn address_projection_for_search(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(ResidentAddressProjection, Option<Arc<MemoryReservation>>)> {
        if let Some(resident) = self.acquire_resident_address_projection(memory_pool)? {
            return Ok(resident);
        }
        let bytes = self.address_projection_decode_bytes();
        let reservation = if bytes > 0
            && let Some(pool) = memory_pool
        {
            let reservation = datafusion_execution::memory_pool::MemoryConsumer::new(
                "FtsSearchAfterAddressProjection",
            )
            .register(pool);
            reserve_bytes(Some(&reservation), bytes)?;
            Some(Arc::new(reservation))
        } else {
            None
        };
        let (mut projection, reservation) = self
            .address_projection_with_pool_reservation(memory_pool.zip(reservation), io_stats)
            .await?;
        if memory_pool.is_some_and(is_finite_memory_pool) {
            projection.mark_budgeted();
        }
        Ok((projection, reservation))
    }

    pub(super) async fn address_projection_with_pool_reservation(
        &self,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        ResidentAddressProjection,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        self.address_projection_with_cache_and_reservation(
            &self.index_cache,
            pool_reservation,
            io_stats,
        )
        .await
    }

    async fn address_projection_with_cache(
        &self,
        index_cache: &WeakLanceCache,
    ) -> Result<ResidentAddressProjection> {
        self.address_projection_with_cache_and_reservation(index_cache, None, None)
            .await
            .map(|(proj, _)| proj)
    }

    async fn address_projection_with_cache_and_reservation(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        ResidentAddressProjection,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let cache_backed = self.use_physical_cache && index_cache.is_enabled();
        let budgeted_query = pool_reservation
            .as_ref()
            .is_some_and(|(pool, _)| is_finite_memory_pool(pool));
        // Re-check residency using the ALREADY-ACQUIRED `pool_reservation` so a
        // cold-to-warm race never calls `try_grow` a second time on the same pool:
        // if another pool warmed the array, bind our existing reservation; if the
        // same pool warmed it, reuse its live reservation and drop our redundant one.
        // When `cache_backed` is true, require `shared_projection` so a local
        // `OnceCell` loaded while capacity was 0 is promoted into `index_cache`.
        let fast_projection = if cache_backed {
            self.shared_projection.load().upgrade()
        } else {
            self.current_projection()
        };
        if let Some(projection) = fast_projection {
            match &projection.addresses {
                AddressValues::Owned(_) => {
                    if let Some(proj) = projection.resident_with_reservation(
                        None,
                        None,
                        self.projection_cache_binding(),
                        budgeted_query,
                    ) {
                        return Ok((proj, None));
                    }
                }
                AddressValues::Shared { .. } => {
                    if let Some(values) = self.shared_addresses.load().upgrade() {
                        let chosen = match pool_reservation {
                            Some((pool, res)) => Some(
                                self.shared_address_reservations
                                    .reuse_or_register(&values, pool, res),
                            ),
                            None => self.shared_address_reservations.any_live(&values),
                        };
                        if let Some(proj) = projection.resident_with_reservation(
                            Some(values),
                            chosen.clone(),
                            self.projection_cache_binding(),
                            budgeted_query,
                        ) {
                            return Ok((proj, chosen));
                        }
                        return Err(Error::internal(format!(
                            "address projection for {} could not bind its resident ROW_ID column",
                            self.path
                        )));
                    }
                }
            }
        }

        let (row_ids, chosen_reservation) = self
            .row_ids_column_with_cache_and_reservation(index_cache, pool_reservation, io_stats)
            .await?;
        let projection = if cache_backed {
            if let Some(existing) = self.shared_projection.load().upgrade() {
                existing
            } else {
                let key = PartitionAddressProjectionKey {
                    mapping_id: self.mapping_id,
                    partition_id: self.partition_id,
                };
                if let Some(local_proj) = self.projection.get() {
                    // Promote a local OnceCell loaded while cache capacity was 0
                    // into the now-enabled cache with zero duplicate work.
                    let cached = match index_cache.get_resident_with_key(&key).await {
                        Some(existing) => existing,
                        None => {
                            index_cache.insert_with_key(&key, local_proj.clone()).await;
                            local_proj.clone()
                        }
                    };
                    self.shared_projection.store(Arc::downgrade(&cached));
                    cached
                } else {
                    let ordered_validation = Arc::clone(&self.ordered_validation);
                    let remap_guard = chosen_reservation.clone();
                    let cached = index_cache
                        .get_or_insert_with_key(key, || async {
                            if let Some(remapping) = &self.batch_remapper {
                                VersionAddressProjection::try_new_with_remapping(
                                    row_ids.as_ref(),
                                    self.num_docs,
                                    remapping.as_ref(),
                                    &self.path,
                                    ordered_validation,
                                )
                                .await
                            } else {
                                VersionAddressProjection::try_new_async(
                                    row_ids.clone(),
                                    self.num_docs,
                                    self.remapper.clone(),
                                    self.path.clone(),
                                    ordered_validation,
                                    remap_guard,
                                )
                                .await
                            }
                        })
                        .await?;
                    self.shared_projection.store(Arc::downgrade(&cached));
                    cached
                }
            }
        } else if let Some(existing) = self.projection.get() {
            existing.clone()
        } else {
            let ordered_validation = Arc::clone(&self.ordered_validation);
            let remap_guard = chosen_reservation.clone();
            self.projection
                .get_or_try_init(|| async {
                    if let Some(remapping) = &self.batch_remapper {
                        // Tagged asynchronous path.
                        VersionAddressProjection::try_new_with_remapping(
                            row_ids.as_ref(),
                            self.num_docs,
                            remapping.as_ref(),
                            &self.path,
                            ordered_validation,
                        )
                        .await
                        .map(Arc::new)
                    } else {
                        // Legacy synchronous remapping path.
                        VersionAddressProjection::try_new_async(
                            row_ids.clone(),
                            self.num_docs,
                            self.remapper.clone(),
                            self.path.clone(),
                            ordered_validation,
                            remap_guard,
                        )
                        .await
                        .map(Arc::new)
                    }
                })
                .await
                .cloned()?
        };
        // An owned projection stays in the partition's OnceCell or cache. Its cold
        // reservation covers construction, including remapping scratch that
        // has already been freed. A shared raw column stays pinned by readers.
        let shared_reservation = match &projection.addresses {
            AddressValues::Shared { .. } => chosen_reservation,
            AddressValues::Owned(_) => None,
        };
        let resident = projection
            .resident_with_reservation(
                Some(row_ids),
                shared_reservation.clone(),
                self.projection_cache_binding(),
                budgeted_query,
            )
            .ok_or_else(|| {
                Error::internal(format!(
                    "address projection for {} could not bind its cache-managed ROW_ID column",
                    self.path
                ))
            })?;
        Ok((resident, shared_reservation))
    }

    fn has_payload_budget(&self) -> bool {
        index_payload_budget(self.store.as_ref()).is_some()
    }

    #[cfg(test)]
    pub(crate) async fn visibility(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
    ) -> Result<DocVisibility> {
        self.visibility_with_io_stats(mask, materialize_selected, None, None)
            .await
    }

    pub(crate) async fn visibility_with_io_stats(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        memory: Option<&FtsSearchMemory>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<DocVisibility> {
        if let Some(visibility) =
            self.immediate_visibility(mask.clone(), materialize_selected, memory)
        {
            return Ok(visibility);
        }

        let (projection, _) = self
            .address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await?;
        let all_slots_live = self.remapper.is_none()
            && self.batch_remapper.is_none()
            && projection.projection.live_docs.is_none();
        let allow_lazy_coverage = !self.has_payload_budget() && memory.is_none();
        if mask.is_select_all()
            || projection
                .mask_selects_all_live(&mask, self.coordinate_rank == 0, allow_lazy_coverage)
                .await?
        {
            return if all_slots_live {
                Ok(DocVisibility::All)
            } else {
                Ok(DocVisibility::Selected(projection.live_doc_ids()))
            };
        }
        if materialize_selected {
            projection.materialize_visibility(mask).await
        } else {
            Ok(DocVisibility::Filtered { projection, mask })
        }
    }

    /// Resolve visibility using an already-pinned [`ResidentAddressProjection`]
    /// so cache eviction cannot trigger a second unreserved decode between
    /// admission check and scoring. Shares `reservation` with any spawned
    /// blocking worker so cancelling the query cannot release memory while
    /// `AddressDocIdLookup::build` still holds its buffers.
    pub(super) async fn visibility_with_projection(
        &self,
        projection: ResidentAddressProjection,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        pinned_lookup: Option<Arc<AddressDocIdLookup>>,
    ) -> Result<DocVisibility> {
        if mask.max_len() == Some(0) {
            return Ok(DocVisibility::Selected(Arc::new(RoaringBitmap::new())));
        }
        let all_slots_live = self.remapper.is_none()
            && self.batch_remapper.is_none()
            && projection.projection.live_docs.is_none();
        let allow_lazy_coverage = !self.has_payload_budget() && !projection.budgeted_query;
        if mask.is_select_all()
            || projection
                .mask_selects_all_live(&mask, self.coordinate_rank == 0, allow_lazy_coverage)
                .await?
        {
            return if all_slots_live {
                Ok(DocVisibility::All)
            } else {
                Ok(DocVisibility::Selected(projection.live_doc_ids()))
            };
        }
        if materialize_selected {
            #[cfg(test)]
            let pause_hook = self.reverse_lookup_pause_hook.0.lock().unwrap().clone();
            projection
                .materialize_visibility_with_guard(
                    mask,
                    reservation,
                    pinned_lookup,
                    #[cfg(test)]
                    pause_hook,
                )
                .await
        } else {
            Ok(DocVisibility::Filtered { projection, mask })
        }
    }

    /// Resolve visibility without I/O or CPU-pool work when all required state is resident.
    pub(crate) fn immediate_visibility(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        memory: Option<&FtsSearchMemory>,
    ) -> Option<DocVisibility> {
        if mask.max_len() == Some(0) {
            return Some(DocVisibility::Selected(Arc::new(RoaringBitmap::new())));
        }
        let unremapped = self.remapper.is_none() && self.batch_remapper.is_none();
        let current_projection = self.current_projection();
        let all_slots_live = unremapped
            && current_projection
                .as_ref()
                .is_none_or(|p| p.live_docs.is_none());
        if mask.is_select_all() && all_slots_live {
            return Some(DocVisibility::All);
        }

        // Check cached partition coverage directly on `VersionAddressProjection`
        // so an unremapped partition can take `DocVisibility::All` even if its
        // raw `UInt64Array` address buffer has been evicted from cache.
        let cached_coverage_verdict = current_projection.as_ref().and_then(|projection| {
            let coverage = projection.live_row_coverage.get()?;
            Some(mask.selects_all(coverage))
        });
        if cached_coverage_verdict == Some(true) && all_slots_live {
            return Some(DocVisibility::All);
        }

        if !mask.is_select_all() && cached_coverage_verdict != Some(true) && materialize_selected {
            return None;
        }
        let projection = self.resident_address_projection()?;
        if mask.is_select_all() || cached_coverage_verdict == Some(true) {
            return Some(DocVisibility::Selected(projection.live_doc_ids()));
        }
        let allow_lazy_coverage = !self.has_payload_budget() && memory.is_none();
        if cached_coverage_verdict.is_none()
            && allow_lazy_coverage
            && projection.mask_may_select_all_live(&mask, self.coordinate_rank == 0)
        {
            // Defer once to the async path to compute and cache
            // `live_row_coverage` instead of falling back to per-doc filtering.
            return None;
        }
        Some(DocVisibility::Filtered { projection, mask })
    }

    /// Resolve final global top-k DocIds to current row addresses.
    #[cfg(test)]
    pub(crate) async fn resolve_addresses(&self, doc_ids: &[DocId]) -> Result<Vec<u64>> {
        self.resolve_addresses_with_io_stats(doc_ids, None).await
    }

    /// Resolve final global top-k DocIds to current row addresses, attributing
    /// any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_addresses_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u64>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;
        if let Some(projection) = self.resident_address_projection() {
            return self.resolve_projected_addresses(&projection, doc_ids);
        }
        if self.remapper.is_some() || self.batch_remapper.is_some() {
            let (projection, _) = self
                .address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
                .await?;
            return self.resolve_projected_addresses(&projection, doc_ids);
        }
        // Only use sparse uncached `read_ranges` for genuinely large cold
        // partitions (>2 MiB `_rowaddr` column) that are not already in cache.
        // Smaller partitions load in a single read and populate `DocRowIdsKey`
        // so subsequent warm queries resolve addresses in O(1) memory with 0 I/O.
        const SPARSE_ADDRESS_MIN_PARTITION_DOCS: usize = 262_144;
        if self.len() > SPARSE_ADDRESS_MIN_PARTITION_DOCS
            && self.shared_addresses.load().strong_count() == 0
            && self.prefer_sparse_document_read(doc_ids.len())
            && self
                .index_cache
                .get_with_key(&DocRowIdsKey {
                    partition_id: self.partition_id,
                })
                .await
                .is_none()
        {
            let ranges = doc_ids
                .iter()
                .map(|doc_id| {
                    let index = doc_id.as_usize();
                    index..index + 1
                })
                .collect::<Vec<_>>();
            let identity = self.identity_column;
            let batch = self
                .reader_with_io_stats(io_stats)
                .await?
                .read_ranges(&ranges, Some(&[identity]))
                .await?;
            let row_ids = required_u64_column(&batch, identity, &self.path)?;
            if row_ids.null_count() != 0 || row_ids.len() != doc_ids.len() {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "sparse {identity} projection returned {} rows with {} nulls for {} candidates",
                        row_ids.len(),
                        row_ids.null_count(),
                        doc_ids.len()
                    ),
                ));
            }
            return Ok(row_ids.values().to_vec());
        }

        let row_ids = self.row_ids_column_with_io_stats(io_stats).await?;
        Ok(doc_ids
            .iter()
            .map(|doc_id| row_ids.value(doc_id.as_usize()))
            .collect())
    }

    /// Load scoring document lengths for a bounded candidate set.
    ///
    /// The current format stores lengths in an independent dense column. Cold
    /// selective staged queries read only candidate rows; resident or dense
    /// queries reuse/populate the normal full-column cache. Returned values
    /// exactly match [`DocLengths::scoring`], including the quantized V3 path.
    #[cfg(test)]
    pub(crate) async fn resolve_scoring_lengths(&self, doc_ids: &[DocId]) -> Result<Vec<u32>> {
        self.resolve_scoring_lengths_with_io_stats(doc_ids, None)
            .await
    }

    pub(crate) async fn resolve_scoring_lengths_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u32>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;
        if let Some(lengths) = self.cached_lengths() {
            return Ok(doc_ids
                .iter()
                .map(|&doc_id| lengths.scoring(doc_id))
                .collect());
        }
        if !self.prefer_sparse_document_read(doc_ids.len()) {
            let lengths = self.lengths_with_io_stats(io_stats).await?;
            return Ok(doc_ids
                .iter()
                .map(|&doc_id| lengths.scoring(doc_id))
                .collect());
        }

        let ranges = doc_ids
            .iter()
            .map(|doc_id| {
                let index = doc_id.as_usize();
                index..index + 1
            })
            .collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&ranges, Some(&[NUM_TOKEN_COL]))
            .await?;
        let lengths = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
        if lengths.null_count() != 0 || lengths.len() != doc_ids.len() {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "sparse {NUM_TOKEN_COL} projection returned {} rows with {} nulls for {} candidates",
                    lengths.len(),
                    lengths.null_count(),
                    doc_ids.len()
                ),
            ));
        }
        Ok(lengths
            .values()
            .iter()
            .map(|&length| {
                if self.quantized_scoring {
                    dequantize_doc_length(quantize_doc_length(length))
                } else {
                    length
                }
            })
            .collect())
    }

    /// Resolve the row address and scoring length for a bounded candidate set.
    ///
    /// When neither document column is resident and the selection is sparse,
    /// both columns are projected by one `read_ranges` call. This avoids
    /// opening and scheduling the same document file twice during staged
    /// cross-column execution. Asymmetric cache states continue to reuse the
    /// resident side through the existing typed resolvers.
    #[cfg(test)]
    pub(crate) async fn resolve_scoring_documents(
        &self,
        doc_ids: &[DocId],
    ) -> Result<Vec<(u32, u64, u32)>> {
        self.resolve_scoring_documents_with_io_stats(doc_ids, None)
            .await
    }

    pub(crate) async fn resolve_scoring_documents_with_io_stats(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<(u32, u64, u32)>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;

        let addresses_need_sparse_read = !self.projection_resident()
            && self.remapper.is_none()
            && self.batch_remapper.is_none()
            && self.shared_addresses.load().strong_count() == 0
            && self.prefer_sparse_document_read(doc_ids.len());
        let lengths_need_sparse_read =
            !self.has_cached_lengths() && self.prefer_sparse_document_read(doc_ids.len());
        if addresses_need_sparse_read && lengths_need_sparse_read {
            let ranges = doc_ids
                .iter()
                .map(|doc_id| {
                    let index = doc_id.as_usize();
                    index..index + 1
                })
                .collect::<Vec<_>>();
            let reader = self.reader_with_io_stats(io_stats).await?;
            let identity = self.identity_column;
            let batch = reader
                .read_ranges(&ranges, Some(&[identity, NUM_TOKEN_COL]))
                .await?;
            let row_ids = required_u64_column(&batch, identity, &self.path)?;
            let lengths = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
            if row_ids.null_count() != 0
                || lengths.null_count() != 0
                || row_ids.len() != doc_ids.len()
                || lengths.len() != doc_ids.len()
            {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "sparse document projection returned {} row addresses ({} nulls) and {} lengths ({} nulls) for {} candidates",
                        row_ids.len(),
                        row_ids.null_count(),
                        lengths.len(),
                        lengths.null_count(),
                        doc_ids.len()
                    ),
                ));
            }
            return Ok(doc_ids
                .iter()
                .zip(row_ids.values())
                .zip(lengths.values())
                .map(|((&doc_id, &row_address), &length)| {
                    let scoring_length = if self.quantized_scoring {
                        dequantize_doc_length(quantize_doc_length(length))
                    } else {
                        length
                    };
                    (doc_id.get(), row_address, scoring_length)
                })
                .collect());
        }

        let (row_addresses, scoring_lengths) = futures::try_join!(
            self.resolve_addresses_with_io_stats(doc_ids, io_stats.clone()),
            self.resolve_scoring_lengths_with_io_stats(doc_ids, io_stats)
        )?;
        if row_addresses.len() != doc_ids.len() || scoring_lengths.len() != doc_ids.len() {
            return Err(Error::internal(format!(
                "resolved {} row addresses and {} lengths for {} FTS candidates",
                row_addresses.len(),
                scoring_lengths.len(),
                doc_ids.len()
            )));
        }
        Ok(doc_ids
            .iter()
            .zip(row_addresses)
            .zip(scoring_lengths)
            .map(|((&doc_id, row_address), scoring_length)| {
                (doc_id.get(), row_address, scoring_length)
            })
            .collect())
    }

    pub(crate) fn prefer_sparse_document_read(&self, selected: usize) -> bool {
        (selected as u128).saturating_mul(100)
            <= (SPARSE_DOCUMENT_READ_PERCENT as u128).saturating_mul(self.num_docs as u128)
    }

    /// Load the coordinate key for a partition that ranks list elements during scoring.
    pub(super) async fn tiebreak_coordinates(
        &self,
        memory: Option<&FtsSearchMemory>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(Vec<UInt32Array>, Option<MemoryReservation>)> {
        if self.coordinate_rank == 0 {
            return Ok((Vec::new(), None));
        }
        let reservation = memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            reservation.as_ref(),
            self.num_docs
                .saturating_mul(self.coordinate_rank)
                .saturating_mul(size_of::<u32>()),
        )?;
        let names = (0..self.coordinate_rank)
            .map(doc_index_storage_column)
            .collect::<Vec<_>>();
        let projection = names.iter().map(String::as_str).collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&[0..self.num_docs], Some(&projection))
            .await?;
        if batch.num_rows() != self.num_docs {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "expected {} FTS coordinates, found {}",
                    self.num_docs,
                    batch.num_rows()
                ),
            ));
        }
        let coordinates = names
            .iter()
            .map(|name| {
                let values = required_u32_column(&batch, name, &self.path)?;
                if values.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("document coordinate column {name} contains null values"),
                    ));
                }
                Ok(values.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((coordinates, reservation))
    }

    /// Resolve final global top-k DocIds to their logical FTS document keys,
    /// attributing any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_document_keys(
        &self,
        doc_ids: &[DocId],
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<(u64, Vec<u32>)>> {
        let row_ids = self
            .resolve_addresses_with_io_stats(doc_ids, io_stats.clone())
            .await?;
        if self.coordinate_rank == 0 {
            return Ok(row_ids
                .into_iter()
                .map(|row_id| (row_id, Vec::new()))
                .collect());
        }

        let ranges = doc_ids
            .iter()
            .map(|doc_id| {
                let index = doc_id.as_usize();
                index..index + 1
            })
            .collect::<Vec<_>>();
        let coordinate_names = (0..self.coordinate_rank)
            .map(doc_index_storage_column)
            .collect::<Vec<_>>();
        let projection = coordinate_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let batch = self
            .reader_with_io_stats(io_stats)
            .await?
            .read_ranges(&ranges, Some(&projection))
            .await?;
        if batch.num_rows() != row_ids.len() {
            return Err(corrupt_docs(
                &self.path,
                format!(
                    "document coordinate projection returned {} rows for {} candidates",
                    batch.num_rows(),
                    row_ids.len()
                ),
            ));
        }
        let coordinate_columns = coordinate_names
            .iter()
            .map(|name| {
                let column = required_u32_column(&batch, name, &self.path)?;
                if column.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("document coordinate column {name} contains null values"),
                    ));
                }
                Ok(column)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(row_ids
            .into_iter()
            .enumerate()
            .map(|(index, row_id)| {
                (
                    row_id,
                    coordinate_columns
                        .iter()
                        .map(|column| column.value(index))
                        .collect(),
                )
            })
            .collect())
    }

    fn validate_doc_ids(&self, doc_ids: &[DocId]) -> Result<()> {
        for doc_id in doc_ids {
            if doc_id.as_usize() >= self.num_docs {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "candidate DocId {} is outside [0, {})",
                        doc_id.get(),
                        self.num_docs
                    ),
                ));
            }
        }
        Ok(())
    }

    fn resolve_projected_addresses(
        &self,
        projection: &ResidentAddressProjection,
        doc_ids: &[DocId],
    ) -> Result<Vec<u64>> {
        doc_ids
            .iter()
            .map(|&doc_id| {
                projection.address(doc_id).ok_or_else(|| {
                    corrupt_docs(
                        &self.path,
                        format!("candidate DocId {} is not live", doc_id.get()),
                    )
                })
            })
            .collect()
    }

    /// Resolve addresses synchronously when the cache-managed projection buffer
    /// is resident. The returned `None` asks the caller to use the async reload path.
    pub(crate) fn cached_row_addresses(&self, doc_ids: &[DocId]) -> Result<Option<Vec<u64>>> {
        self.validate_doc_ids(doc_ids)?;
        let Some(projection) = self.resident_address_projection() else {
            return Ok(None);
        };
        self.resolve_projected_addresses(&projection, doc_ids)
            .map(Some)
    }

    /// Estimated Arrow payload retained while loading this partition's cached
    /// row-address column.
    /// The estimate is used to cap cross-partition read concurrency; a single
    /// oversized partition is still allowed to make progress.
    pub(crate) fn estimated_address_read_bytes(&self, doc_ids: &[DocId]) -> usize {
        if doc_ids.is_empty() || self.projection_resident() {
            return 0;
        }
        self.num_docs.saturating_mul(std::mem::size_of::<u64>())
    }

    /// This partition's documents keyed by row address; see
    /// [`AddressKeyedDocuments`].
    ///
    /// Every part is a per-partition cache, so a warm partition answers with
    /// four `Arc` clones and no IO, CPU-pool work or per-query allocation. A cold
    /// partition reads the two columns concurrently, since it needs both whatever
    /// the outcome.
    #[cfg(test)]
    pub(crate) async fn address_keyed(&self) -> Result<AddressKeyedDocuments> {
        self.address_keyed_with_io_stats(None).await
    }

    pub(crate) async fn address_keyed_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<AddressKeyedDocuments> {
        let (lengths, projection) = futures::try_join!(
            self.lengths_with_io_stats(io_stats.clone()),
            self.address_projection_with_io_stats(io_stats)
        )?;
        let doc_ids_by_address = projection.doc_ids_by_address().await?;
        let strictly_ascending = self.strictly_ascending_addresses(&projection).await?;
        Ok(AddressKeyedDocuments(AddressKeyedSource::Modern {
            projection,
            doc_ids_by_address,
            lengths,
            strictly_ascending,
        }))
    }

    /// Answer to [`ResidentAddressProjection::dense_and_strictly_ascending`],
    /// memoized by the projection's own ordering cache. The validation scan is
    /// O(num_docs), so it belongs to prewarmed partition state.
    async fn strictly_ascending_addresses(
        &self,
        projection: &ResidentAddressProjection,
    ) -> Result<bool> {
        if projection.cached_row_address_order() != CachedRowAddressOrder::Unknown {
            return Ok(projection.dense_and_strictly_ascending());
        }
        let projection = projection.clone();
        spawn_cpu(move || Result::Ok(projection.dense_and_strictly_ascending())).await
    }

    /// Materialize the build-side table for rewrite/update operations.
    pub(crate) async fn load_build_docset(&self) -> Result<DocSet> {
        if let Some(remapping) = &self.batch_remapper {
            // Tagged asynchronous path.
            DocSet::load_with_remapping(self.reader().await?, false, Some(remapping.clone())).await
        } else {
            // Legacy synchronous remapping path.
            DocSet::load(self.reader().await?, false, self.remapper.clone()).await
        }
    }

    /// Stream `docs.lance` in bounded 65,536-row chunks without building `inv`,
    /// then apply any active FRI remapping in place with tombstoning.
    pub(crate) async fn load_build_docset_for_filter(&self) -> Result<DocSet> {
        let mut docs = DocSet::load_for_remap(self.reader().await?).await?;
        if let Some(remapping) = &self.batch_remapper {
            docs.remap_row_ids_batch_in_place_tombstoning(remapping.as_ref())
                .await?;
        } else if let Some(remapper) = &self.remapper {
            docs.remap_row_ids_in_place_tombstoning(remapper.as_ref());
        }
        Ok(docs)
    }

    pub(crate) async fn prewarm(&self) -> Result<()> {
        let warm_cache = self.index_cache.with_load_origin(CacheLoadOrigin::Warm);
        let cache_backed = self.use_physical_cache && warm_cache.is_enabled();
        let lengths_key = DocLengthsKey {
            partition_id: self.partition_id,
        };
        let row_ids_key = DocRowIdsKey {
            partition_id: self.partition_id,
        };
        let proj_key = PartitionAddressProjectionKey {
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
        };
        let reverse_key = PartitionReverseLookupKey {
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
        };

        self.prewarm_complete
            .get_or_try_init(|| async {
                let mut need_combined_read =
                    !self.has_cached_lengths() && self.current_projection().is_none();
                if need_combined_read && cache_backed {
                    let existing_lengths =
                        fetch_active_warm_ram_entry(&warm_cache, &lengths_key).await;
                    let existing_row_ids =
                        fetch_active_warm_ram_entry(&warm_cache, &row_ids_key).await;
                    if let Some(lengths) = existing_lengths {
                        self.shared_lengths.store(Arc::downgrade(&lengths));
                        need_combined_read = false;
                    }
                    if let Some(row_ids) = existing_row_ids {
                        self.shared_addresses
                            .store(Arc::downgrade(&row_ids.row_ids));
                        need_combined_read = false;
                    }
                }
                if need_combined_read {
                    let reader = self.reader().await?;
                    let identity = self.identity_column;
                    let batch = reader
                        .read_range(0..self.num_docs, Some(&[identity, NUM_TOKEN_COL]))
                        .await?;
                    let lengths = self.lengths_from_batch(&batch)?;
                    let raw = required_u64_column(&batch, identity, &self.path)?;
                    validate_document_identities(raw, self.num_docs, &self.path)?;
                    let row_ids_owned = Arc::new(raw.clone());
                    let row_ids = if cache_backed {
                        // In physically-prefixed caches, never replace the array behind
                        // another reader's weak projection when a demand read or another
                        // prewarm won the race.
                        let cached_row_ids = warm_cache
                            .get_or_insert_with_key(row_ids_key.clone(), || async move {
                                Ok(CachedDocRowIds {
                                    row_ids: row_ids_owned,
                                })
                            })
                            .await?;
                        cached_row_ids.row_ids.clone()
                    } else {
                        row_ids_owned
                    };
                    if cache_backed {
                        self.shared_addresses.store(Arc::downgrade(&row_ids));
                    }

                    let projection = if let Some(remapping) = &self.batch_remapper {
                        // Tagged asynchronous path.
                        VersionAddressProjection::try_new_with_remapping(
                            row_ids.as_ref(),
                            self.num_docs,
                            remapping.as_ref(),
                            &self.path,
                            Arc::clone(&self.ordered_validation),
                        )
                        .await?
                    } else {
                        // Legacy synchronous remapping path.
                        VersionAddressProjection::try_new_async(
                            row_ids.clone(),
                            self.num_docs,
                            self.remapper.clone(),
                            self.path.clone(),
                            Arc::clone(&self.ordered_validation),
                            None,
                        )
                        .await?
                    };

                    if cache_backed {
                        let cached_lengths = warm_cache
                            .get_or_insert_with_key(
                                lengths_key.clone(),
                                || async move { Ok(lengths) },
                            )
                            .await?;
                        self.shared_lengths.store(Arc::downgrade(&cached_lengths));
                        let cached_proj = warm_cache
                            .get_or_insert_with_key(
                                proj_key.clone(),
                                || async move { Ok(projection) },
                            )
                            .await?;
                        self.shared_projection.store(Arc::downgrade(&cached_proj));
                    } else {
                        warm_cache
                            .insert_with_key(
                                &row_ids_key,
                                Arc::new(CachedDocRowIds {
                                    row_ids: row_ids.clone(),
                                }),
                            )
                            .await;
                        self.shared_addresses.store(Arc::downgrade(&row_ids));
                        // A concurrent single-column request may win either OnceCell.
                        // Awaiting the accessors below joins that initialization without
                        // replacing the already-published value.
                        let _ = self.lengths.set(Arc::new(lengths));
                        let _ = self.projection.set(Arc::new(projection));
                    }
                }

                let lengths = self.lengths_with_cache(&warm_cache, None).await?;
                if !lengths.scoring_ready() {
                    spawn_cpu(move || {
                        let _ = lengths.scoring_norms();
                        Result::Ok(())
                    })
                    .await?;
                }
                let projection = self.address_projection_with_cache(&warm_cache).await?;
                projection
                    .doc_ids_by_address_with_cache(
                        Some(&warm_cache),
                        None,
                        #[cfg(test)]
                        None,
                    )
                    .await?;
                self.strictly_ascending_addresses(&projection).await?;
                projection
                    .live_row_coverage_with_cache(Some(&warm_cache))
                    .await?;
                Result::Ok(())
            })
            .await?;

        // Post-prewarm_complete pin-proof recovery: verify actual RAM entries
        // and re-admit query-pinned Arcs (0 I/O) or reload evicted entries.
        if cache_backed {
            match fetch_active_warm_ram_entry(&warm_cache, &lengths_key).await {
                Some(actual) => {
                    self.shared_lengths.store(Arc::downgrade(&actual));
                    if !actual.scoring_ready() {
                        spawn_cpu(move || {
                            let _ = actual.scoring_norms();
                            Result::Ok(())
                        })
                        .await?;
                    }
                }
                None => {
                    if let Some(pinned) = self
                        .shared_lengths
                        .load()
                        .upgrade()
                        .or_else(|| self.lengths.get().cloned())
                    {
                        if !pinned.scoring_ready() {
                            let to_norm = pinned.clone();
                            spawn_cpu(move || {
                                let _ = to_norm.scoring_norms();
                                Result::Ok(())
                            })
                            .await?;
                        }
                        warm_cache
                            .insert_with_key(&lengths_key, pinned.clone())
                            .await;
                        self.shared_lengths.store(Arc::downgrade(&pinned));
                    } else {
                        let reloaded = self.lengths_with_cache(&warm_cache, None).await?;
                        if !reloaded.scoring_ready() {
                            spawn_cpu(move || {
                                let _ = reloaded.scoring_norms();
                                Result::Ok(())
                            })
                            .await?;
                        }
                    }
                }
            }
        }

        let status = self.prewarm_status_async(false).await;
        if !status.projection_resident {
            if cache_backed
                && let Some(pinned) = self
                    .shared_projection
                    .load()
                    .upgrade()
                    .or_else(|| self.projection.get().cloned())
                && fetch_active_warm_ram_entry(&warm_cache, &proj_key)
                    .await
                    .is_none()
            {
                warm_cache.insert_with_key(&proj_key, pinned.clone()).await;
                self.shared_projection.store(Arc::downgrade(&pinned));
            }
            if warm_cache.is_enabled()
                && let Some(pinned_arr) = self.shared_addresses.load().upgrade()
                && fetch_active_warm_ram_entry(&warm_cache, &row_ids_key)
                    .await
                    .is_none()
            {
                warm_cache
                    .insert_with_key(
                        &row_ids_key,
                        Arc::new(CachedDocRowIds {
                            row_ids: pinned_arr,
                        }),
                    )
                    .await;
            }
            let projection = self.address_projection_with_cache(&warm_cache).await?;
            self.strictly_ascending_addresses(&projection).await?;
            projection
                .live_row_coverage_with_cache(Some(&warm_cache))
                .await?;
        } else if self
            .current_projection()
            .is_some_and(|proj| !proj.live_row_coverage.initialized())
        {
            let projection = self.address_projection_with_cache(&warm_cache).await?;
            projection
                .live_row_coverage_with_cache(Some(&warm_cache))
                .await?;
        }

        if cache_backed {
            match fetch_active_warm_ram_entry(&warm_cache, &reverse_key).await {
                Some(actual) => {
                    self.shared_reverse_lookup.store(Arc::downgrade(&actual));
                }
                None => {
                    if let Some(pinned) = self.shared_reverse_lookup.load().upgrade() {
                        warm_cache.insert_with_key(&reverse_key, pinned).await;
                    } else {
                        let projection = self.address_projection_with_cache(&warm_cache).await?;
                        projection
                            .doc_ids_by_address_with_cache(
                                Some(&warm_cache),
                                None,
                                #[cfg(test)]
                                None,
                            )
                            .await?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn required_u32_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
    path: &str,
) -> Result<&'a UInt32Array> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| corrupt_docs(path, format!("required column {name} is missing")))?;
    column
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| {
            corrupt_docs(
                path,
                format!(
                    "column {name} has type {}, expected UInt32",
                    column.data_type()
                ),
            )
        })
}

fn required_u64_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
    path: &str,
) -> Result<&'a UInt64Array> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| corrupt_docs(path, format!("required column {name} is missing")))?;
    column
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            corrupt_docs(
                path,
                format!(
                    "column {name} has type {}, expected UInt64",
                    column.data_type()
                ),
            )
        })
}

fn corrupt_docs(path: &str, message: impl Into<String>) -> Error {
    Error::corrupt_file(Path::from(path), message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{ArrayRef, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool};
    use lance_core::cache::{LanceCache, QuickCacheBackend};
    use lance_core::utils::tempfile::TempObjDir;
    use lance_derive::async_trait;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;
    use roaring::RoaringTreemap;
    use tokio::sync::Notify;

    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::{IndexFile, IndexWriter};

    use super::*;

    #[derive(Debug, Default)]
    struct DocumentReadCounts {
        open_calls: AtomicUsize,
        range_calls: AtomicUsize,
        ranges_calls: AtomicUsize,
        rows: AtomicUsize,
        length_rows: AtomicUsize,
        address_rows: AtomicUsize,
    }

    impl DocumentReadCounts {
        fn record(&self, rows: usize, projection: Option<&[&str]>) {
            self.rows.fetch_add(rows, Ordering::Relaxed);
            if projection.is_none_or(|columns| columns.contains(&NUM_TOKEN_COL)) {
                self.length_rows.fetch_add(rows, Ordering::Relaxed);
            }
            if projection.is_none_or(|columns| columns.contains(&ROW_ID)) {
                self.address_rows.fetch_add(rows, Ordering::Relaxed);
            }
        }
    }

    const PAUSE_ONCE: usize = 1;
    const FAIL_ONCE: usize = 2;

    #[derive(Debug, Default)]
    struct ReadFault {
        action: AtomicUsize,
        started: Notify,
    }

    impl ReadFault {
        async fn apply(&self) -> Result<()> {
            match self.action.swap(0, Ordering::AcqRel) {
                PAUSE_ONCE => {
                    self.started.notify_one();
                    std::future::pending::<Result<()>>().await
                }
                FAIL_ONCE => Err(Error::io("injected document read failure")),
                _ => Ok(()),
            }
        }
    }

    struct CountingReader {
        inner: Arc<dyn IndexReader>,
        counts: Arc<DocumentReadCounts>,
        fault: Option<Arc<ReadFault>>,
    }

    #[async_trait]
    impl IndexReader for CountingReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
            self.inner.read_global_buffer(index).await
        }

        async fn read_range(
            &self,
            range: Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            self.counts.range_calls.fetch_add(1, Ordering::Relaxed);
            self.counts.record(range.len(), projection);
            if let Some(fault) = &self.fault {
                fault.apply().await?;
            }
            self.inner.read_range(range, projection).await
        }

        async fn read_ranges(
            &self,
            ranges: &[Range<usize>],
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            self.counts.ranges_calls.fetch_add(1, Ordering::Relaxed);
            self.counts
                .record(ranges.iter().map(Range::len).sum(), projection);
            if let Some(fault) = &self.fault {
                fault.apply().await?;
            }
            self.inner.read_ranges(ranges, projection).await
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }

        fn file_size_bytes(&self) -> Option<u64> {
            self.inner.file_size_bytes()
        }
    }

    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<dyn IndexStore>,
        target: String,
        counts: Arc<DocumentReadCounts>,
        fault: Option<Arc<ReadFault>>,
    }

    impl DeepSizeOf for CountingStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for CountingStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            let reader = self.inner.open_index_file(name).await?;
            if name == self.target {
                self.counts.open_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Arc::new(CountingReader {
                    inner: reader,
                    counts: self.counts.clone(),
                    fault: self.fault.clone(),
                }))
            } else {
                Ok(reader)
            }
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                target: self.target.clone(),
                counts: self.counts.clone(),
                fault: self.fault.clone(),
            })
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(name, new_name, dest_store)
                .await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    fn test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let directory = TempObjDir::default();
        let cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        test_store_with_cache(directory, cache)
    }

    fn eviction_test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let directory = TempObjDir::default();
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(1024 * 1024),
        )));
        test_store_with_cache(directory, cache)
    }

    fn test_store_with_cache(
        directory: TempObjDir,
        cache: Arc<LanceCache>,
    ) -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            directory.clone(),
            cache.clone(),
        ));
        (directory, store, cache)
    }

    async fn write_documents(
        store: &dyn IndexStore,
        path: &str,
        addresses: UInt64Array,
        lengths: UInt32Array,
        total_tokens: Option<&str>,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, addresses.null_count() != 0),
            Field::new(NUM_TOKEN_COL, DataType::UInt32, lengths.null_count() != 0),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(addresses) as ArrayRef,
                Arc::new(lengths) as ArrayRef,
            ],
        )
        .unwrap();
        let mut writer = store.new_index_file(path, schema).await.unwrap();
        writer.write_record_batch(batch).await.unwrap();
        if let Some(total_tokens) = total_tokens {
            writer
                .finish_with_metadata(HashMap::from([(
                    TOTAL_TOKENS_KEY.to_owned(),
                    total_tokens.to_owned(),
                )]))
                .await
                .unwrap();
        } else {
            writer.finish().await.unwrap();
        }
    }

    async fn open_documents(
        store: Arc<dyn IndexStore>,
        path: &str,
        index_cache: &LanceCache,
        remapper: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<PartitionDocuments> {
        let reader = store.open_index_file(path).await?;
        PartitionDocuments::try_new(
            store,
            path.to_owned(),
            0,
            WeakLanceCache::from(index_cache),
            reader.as_ref(),
            remapper,
            false,
        )
    }

    fn counted_store(
        inner: Arc<dyn IndexStore>,
        target: &str,
    ) -> (Arc<dyn IndexStore>, Arc<DocumentReadCounts>) {
        let counts = Arc::new(DocumentReadCounts::default());
        (
            Arc::new(CountingStore {
                inner,
                target: target.to_owned(),
                counts: counts.clone(),
                fault: None,
            }),
            counts,
        )
    }

    fn faulting_store(
        inner: Arc<dyn IndexStore>,
        target: &str,
        action: usize,
    ) -> (Arc<dyn IndexStore>, Arc<ReadFault>) {
        let fault = Arc::new(ReadFault {
            action: AtomicUsize::new(action),
            started: Notify::new(),
        });
        (
            Arc::new(CountingStore {
                inner,
                target: target.to_owned(),
                counts: Arc::new(DocumentReadCounts::default()),
                fault: Some(fault.clone()),
            }),
            fault,
        )
    }

    #[derive(Debug)]
    struct TestRemapper {
        mapping: HashMap<u64, Option<u64>>,
    }

    impl RowIdRemapper for TestRemapper {
        fn remap_row_id(&self, row_id: u64) -> Option<u64> {
            self.mapping.get(&row_id).copied().unwrap_or(Some(row_id))
        }

        fn remap_row_addrs_tree_map(&self, _: &RowAddrTreeMap) -> RowAddrTreeMap {
            unreachable!("not used by document projection tests")
        }

        fn remap_row_ids_roaring_tree_map(&self, _: &RoaringTreemap) -> RoaringTreemap {
            unreachable!("not used by document projection tests")
        }

        fn remap_row_ids_record_batch(&self, _: RecordBatch, _: usize) -> Result<RecordBatch> {
            unreachable!("not used by document projection tests")
        }
    }

    #[async_trait]
    impl BatchRowIdRemapper for TestRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids.iter().map(|&id| self.remap_row_id(id)).collect())
        }
    }

    #[test]
    fn required_document_columns_validate_name_and_type() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            NUM_TOKEN_COL,
            DataType::UInt64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(UInt64Array::from(vec![1])) as ArrayRef],
        )
        .unwrap();

        let missing = required_u64_column(&batch, ROW_ID, "docs.lance").unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("required column _rowid is missing")
        );
        let wrong_type = required_u32_column(&batch, NUM_TOKEN_COL, "docs.lance").unwrap_err();
        assert!(wrong_type.to_string().contains("expected UInt32"));
    }

    #[tokio::test]
    async fn live_documents_use_doc_ids() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![10, 20, 30])),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();
        let selected = projection.live_doc_ids();
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(projection.live_address_hull(), Some((10, 30)));
        let visibility = DocVisibility::Filtered {
            projection: projection.clone(),
            mask: Arc::new(RowAddrMask::from_allowed([9, 31].into_iter().collect())),
        };
        assert!(!visibility.may_match().await.unwrap());
        assert_eq!(
            projection.projection.live_address_hull.get(),
            Some(&Some((10, 30)))
        );

        let empty = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![10, 20, 30])),
            live_docs: Some(Arc::new(RoaringBitmap::new())),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let empty = empty.resident(None).unwrap();
        assert_eq!(empty.live_address_hull(), None);
        assert!(
            !DocVisibility::Filtered {
                projection: empty,
                mask: Arc::new(RowAddrMask::from_allowed([0, 10, 30].into_iter().collect())),
            }
            .may_match()
            .await
            .unwrap()
        );
    }

    #[rstest::rstest]
    #[case::below(vec![30, 10, 20], vec![0, 9], None, false)]
    #[case::above(vec![30, 10, 20], vec![31, 100], None, false)]
    #[case::minimum(vec![30, 10, 20], vec![10], None, true)]
    #[case::maximum(vec![30, 10, 20], vec![30], None, true)]
    #[case::overlapping_hole(vec![30, 10], vec![20], None, true)]
    #[case::duplicates(vec![30, 10, 10], vec![10], None, true)]
    #[case::empty(vec![], vec![10], None, false)]
    #[case::full_bucket(vec![30, 10], vec![], Some(0), true)]
    #[case::other_bucket(vec![30, 10], vec![], Some(1), false)]
    #[case::cross_bucket(vec![(1 << 32) + 10, (1 << 32) - 10], vec![1 << 32], None, true)]
    #[case::cross_bucket_miss(vec![(1 << 32) + 10, (1 << 32) - 10], vec![(1 << 32) + 11], None, false)]
    #[case::last_bucket(vec![u64::MAX - 1], vec![], Some(u32::MAX), true)]
    #[tokio::test]
    async fn visibility_bounds_are_conservative(
        #[case] addresses: Vec<u64>,
        #[case] allowed: Vec<u64>,
        #[case] full_bucket: Option<u32>,
        #[case] expected: bool,
    ) {
        let mut allowed = allowed.into_iter().collect::<RowAddrTreeMap>();
        if let Some(key) = full_bucket {
            allowed.insert_fragment(key);
        }
        let visibility = DocVisibility::Filtered {
            projection: resident_row_address_projection_for_test(addresses),
            mask: Arc::new(RowAddrMask::from_allowed(allowed)),
        };
        assert_eq!(visibility.may_match().await.unwrap(), expected);
        // Reusing cached bounds must give the same conservative answer.
        assert_eq!(visibility.may_match().await.unwrap(), expected);
    }

    #[tokio::test]
    async fn block_list_does_not_use_allow_list_bounds() {
        let projection = resident_row_address_projection_for_test(vec![10, 20]);
        let visibility = DocVisibility::Filtered {
            projection: projection.clone(),
            mask: Arc::new(!RowAddrMask::from_allowed([10, 20].into_iter().collect())),
        };
        assert!(visibility.may_match().await.unwrap());
        assert!(projection.projection.live_address_hull.get().is_none());
        assert!(DocVisibility::All.may_match().await.unwrap());
        assert!(
            !DocVisibility::Selected(Arc::new(RoaringBitmap::new()))
                .may_match()
                .await
                .unwrap()
        );
    }

    #[test]
    fn ordered_row_address_projection_maps_identity_domain() {
        let addresses = Arc::new(UInt64Array::from(vec![10, 20, 30]));
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Shared {
                len: addresses.len(),
            },
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(Some(addresses)).unwrap();
        let ordered = projection.try_ordered_row_addresses().unwrap();

        assert_eq!(ordered.len(), 3);
        assert_eq!(ordered.live_len(), 3);
        assert_eq!(ordered.live_address_hull(), Some((10, 30)));
        assert_eq!(
            ordered
                .select_sorted_addresses(&[5, 10, 25, 30, 50])
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert!(ordered.select_sorted_addresses(&[]).is_empty());
        assert_eq!(ordered.address(0), Some(10));
        assert_eq!(ordered.address(2), Some(30));
        assert_eq!(ordered.address(3), None);
        assert_eq!(ordered.lower_bound(0), Some(0));
        assert_eq!(ordered.lower_bound(10), Some(0));
        assert_eq!(ordered.lower_bound(11), Some(1));
        assert_eq!(ordered.lower_bound(30), Some(2));
        assert_eq!(ordered.lower_bound(31), None);
        assert_eq!(ordered.next_address(0), Some(20));
        assert_eq!(ordered.next_address(1), Some(30));
        assert_eq!(ordered.next_address(2), None);
        assert_eq!(ordered.next_address(u64::MAX), None);
    }

    #[test]
    fn ordered_row_address_projection_caches_successful_validation() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 0);

        let first = projection.try_ordered_row_addresses().unwrap();
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
        assert_eq!(first.lower_bound(25), Some(2));

        let second_query = projection.projection.resident(None).unwrap();
        let second = second_query.try_ordered_row_addresses().unwrap();
        assert_eq!(second_query.ordered_validation_visited_docs(), 4);
        assert_eq!(second.lower_bound(25), Some(2));
    }

    #[test]
    fn ordered_validation_computes_before_short_cache_publication() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);

        let validation = projection.compute_ordered_validation();
        assert_eq!(validation, Ok(()));
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );

        projection.publish_ordered_validation(&validation);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
    }

    #[test]
    fn ordered_validation_concurrent_race_publishes_one_stable_state() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let handles = (0..2)
            .map(|_| {
                let projection = projection.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    projection.try_ordered_row_addresses().map(drop)
                })
            })
            .collect::<Vec<_>>();

        barrier.wait();
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert!(matches!(
            projection.ordered_validation_visited_docs(),
            4 | 8
        ));
    }

    #[test]
    fn ordered_row_address_projection_skips_deleted_slots() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![10, 0, 30, 0, 50])),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2, 4]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 0);
        let ordered = projection.try_ordered_row_addresses().unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        projection.try_ordered_row_addresses().unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 3);

        assert_eq!(ordered.len(), 5);
        assert_eq!(ordered.live_len(), 3);
        assert_eq!(ordered.live_address_hull(), Some((10, 50)));
        assert_eq!(
            ordered
                .select_sorted_addresses(&[0, 10, 30, 40, 50, 60])
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 2, 4]
        );
        assert_eq!(ordered.address(0), Some(10));
        assert_eq!(ordered.address(1), None);
        assert_eq!(ordered.address(2), Some(30));
        assert_eq!(ordered.lower_bound(11), Some(2));
        assert_eq!(ordered.lower_bound(30), Some(2));
        assert_eq!(ordered.lower_bound(31), Some(4));
        assert_eq!(ordered.lower_bound(51), None);
        assert_eq!(ordered.next_address(0), Some(30));
        assert_eq!(ordered.next_address(1), Some(30));
        assert_eq!(ordered.next_address(2), Some(50));
        assert_eq!(ordered.next_address(4), None);
        assert_eq!(
            ordered.address(1).or_else(|| ordered.next_address(1)),
            Some(30)
        );
    }

    #[tokio::test]
    async fn ordered_row_address_projection_rejects_nonmonotonic_remap() {
        let raw = UInt64Array::from(vec![10, 20, 30, 40]);
        let remapper = TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, None), (30, Some(300))]),
        };
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                &raw,
                4,
                Some(&remapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection.resident(None).unwrap();

        let expected = RowAddressProjectionOrderError::OutOfOrder {
            previous_doc_id: DocId::new(2),
            previous_address: RowAddress::new_from_u64(300),
            doc_id: DocId::new(3),
            address: RowAddress::new_from_u64(40),
        };
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 6);
        for (allowed, may_match) in [
            (20, false),
            (40, true),
            (100, true),
            (300, true),
            (301, false),
        ] {
            let visibility = DocVisibility::Filtered {
                projection: projection.clone(),
                mask: Arc::new(RowAddrMask::from_allowed([allowed].into_iter().collect())),
            };
            assert_eq!(visibility.may_match().await.unwrap(), may_match);
        }
    }

    #[test]
    fn ordered_row_address_projection_rejects_duplicate_address() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![10, 20, 20, 30])),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        let expected = RowAddressProjectionOrderError::Duplicate {
            first_doc_id: DocId::new(1),
            duplicate_doc_id: DocId::new(2),
            address: RowAddress::new_from_u64(20),
        };
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
        assert_eq!(
            projection.try_ordered_row_addresses().unwrap_err(),
            expected
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 6);
    }

    #[test]
    fn is_strictly_ordered_row_addresses_caches_positive_and_negative_verdicts() {
        // Strictly ordered: scans once, cached O(1) true thereafter.
        let ordered = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        assert_eq!(ordered.ordered_validation_visited_docs(), 0);
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert_eq!(ordered.ordered_validation_visited_docs(), 4);
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert!(ordered.is_strictly_ordered_row_addresses());
        assert_eq!(ordered.ordered_validation_visited_docs(), 4);

        // Out-of-order: scans once up to failure, cached O(1) false thereafter.
        let out_of_order = resident_row_address_projection_for_test(vec![10, 30, 20, 40]);
        assert_eq!(out_of_order.ordered_validation_visited_docs(), 0);
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert_eq!(
            out_of_order.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        );
        let visited_ooo = out_of_order.ordered_validation_visited_docs();
        assert_eq!(visited_ooo, 3);
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert!(!out_of_order.is_strictly_ordered_row_addresses());
        assert_eq!(out_of_order.ordered_validation_visited_docs(), visited_ooo);

        // Duplicate: scans once up to failure, cached O(1) false thereafter.
        let duplicate = resident_row_address_projection_for_test(vec![10, 20, 20, 30]);
        assert_eq!(duplicate.ordered_validation_visited_docs(), 0);
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert_eq!(
            duplicate.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate
        );
        let visited_dup = duplicate.ordered_validation_visited_docs();
        assert_eq!(visited_dup, 3);
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert!(!duplicate.is_strictly_ordered_row_addresses());
        assert_eq!(duplicate.ordered_validation_visited_docs(), visited_dup);
    }

    #[tokio::test]
    async fn remap_preserves_doc_id_slots_and_filters_in_current_address_domain() {
        let raw = UInt64Array::from(vec![10, 20, 30, 40]);
        let remapper = TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, None), (30, Some(300))]),
        };
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                &raw,
                4,
                Some(&remapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection.resident(None).unwrap();

        assert_eq!(projection.address(DocId::new(0)), Some(100));
        assert_eq!(projection.address(DocId::new(1)), None);
        assert_eq!(projection.address(DocId::new(2)), Some(300));
        assert_eq!(projection.address(DocId::new(3)), Some(40));

        let all_live = projection.live_doc_ids();
        assert_eq!(all_live.iter().collect::<Vec<_>>(), vec![0, 2, 3]);
        assert_eq!(projection.live_address_hull(), Some((40, 300)));

        let allowed = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            100, 40,
        ])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(allowed)
            .await
            .expect("valid allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 3]);
        let candidate_selected = projection
            .select_sorted_addresses(&[10, 40, 100])
            .await
            .expect("valid candidate projection");
        assert_eq!(candidate_selected, *selected);

        let first_lookup = projection
            .doc_ids_by_address()
            .await
            .expect("cached address lookup");
        let blocked = Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([300])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(blocked)
            .await
            .expect("valid block-list")
        else {
            panic!("block-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 3]);
        let second_lookup = projection
            .doc_ids_by_address()
            .await
            .expect("cached address lookup");
        assert!(Arc::ptr_eq(&first_lookup, &second_lookup));
    }

    #[tokio::test]
    async fn materialized_visibility_handles_unsorted_duplicate_addresses_and_full_fragments() {
        let row_address = |fragment_id, row_offset| {
            u64::from(RowAddress::new_from_parts(fragment_id, row_offset))
        };
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![
                row_address(2, 5),
                row_address(1, 2),
                row_address(1, 2),
                row_address(1, 4),
            ])),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        let duplicate = projection
            .select_sorted_addresses(&[row_address(1, 2)])
            .await
            .unwrap_err();
        assert!(matches!(duplicate, Error::Index { .. }));
        assert!(
            duplicate
                .to_string()
                .contains("row address 4294967298 is shared by local documents 1 and 2")
        );

        let allowed = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            row_address(1, 2),
            row_address(1, 3),
            row_address(1, 4),
        ])));
        let DocVisibility::Selected(selected) = projection
            .clone()
            .materialize_visibility(allowed)
            .await
            .expect("valid allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![1, 2, 3]);

        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(2);
        let DocVisibility::Selected(selected) = projection
            .materialize_visibility(Arc::new(RowAddrMask::from_allowed(full_fragment)))
            .await
            .expect("valid full-fragment allow-list")
        else {
            panic!("allow-list must compile to DocIds")
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0]);
    }

    #[tokio::test]
    async fn candidate_projection_ignores_deleted_duplicate_addresses() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![30, 10, 10, 20])),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 1, 3]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let projection = projection.resident(None).unwrap();

        assert_eq!(projection.live_address_hull(), Some((10, 30)));
        let selected = projection
            .select_sorted_addresses(&[10, 20, 25, 30])
            .await
            .expect("deleted duplicate does not collide");
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 1, 3]);
    }

    #[test]
    fn lazy_visibility_projects_only_candidate_doc_ids() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(vec![10, 20, 30])),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            live_row_coverage: OnceCell::new(),
            live_row_coverage_accounted: AtomicBool::new(false),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        let resident = projection.resident(None).unwrap();
        let visibility = DocVisibility::Filtered {
            projection: resident,
            mask: Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                20, 30,
            ]))),
        };

        assert!(!visibility.selected(DocId::new(0)));
        assert!(!visibility.selected(DocId::new(1)));
        assert!(visibility.selected(DocId::new(2)));
        assert!(!projection.doc_ids_by_address.initialized());
    }

    /// A remapped partition that kept every document must still pass the gate.
    /// That is the common case: a fragment reuse index attaches a remapper on
    /// every index load, whether or not it removes anything.
    ///
    /// A dead slot stores address 0, so `dead_first_slot` keeps the stored
    /// addresses ascending and is rejected by the liveness half alone.
    #[rstest::rstest]
    #[case::no_remapper_ascending(vec![10, 20, 30], None, true)]
    #[case::no_remapper_ties(vec![10, 20, 20], None, false)]
    #[case::remapper_retains_every_document(vec![10, 20, 30], Some(vec![]), true)]
    #[case::remapper_rewrites_in_order(vec![10, 20, 30], Some(vec![(20, Some(25))]), true)]
    #[case::remapper_ties_addresses(vec![10, 20, 30], Some(vec![(20, Some(10))]), false)]
    #[case::remapper_reverses_addresses(vec![10, 20, 30], Some(vec![(30, Some(5))]), false)]
    #[case::dead_first_slot(vec![10, 20, 30], Some(vec![(10, None)]), false)]
    #[case::dead_middle_slot(vec![10, 20, 30], Some(vec![(20, None)]), false)]
    fn ascending_address_gate_requires_live_slots_and_strict_order(
        #[case] raw: Vec<u64>,
        #[case] remapping: Option<Vec<(u64, Option<u64>)>>,
        #[case] expected: bool,
    ) {
        let raw = Arc::new(UInt64Array::from(raw));
        let remapper = remapping.map(|entries| TestRemapper {
            mapping: entries.into_iter().collect(),
        });
        let projection = Arc::new(
            VersionAddressProjection::try_new(
                raw.as_ref(),
                raw.len(),
                remapper
                    .as_ref()
                    .map(|remapper| remapper as &dyn RowIdRemapper),
                "docs",
                Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            )
            .expect("valid projection"),
        );
        let projection = projection.resident(Some(raw)).unwrap();

        assert_eq!(projection.dense_and_strictly_ascending(), expected);
        // Later checks answer from the cached verdict without rescanning.
        let visited = projection.ordered_validation_visited_docs();
        assert_eq!(projection.dense_and_strictly_ascending(), expected);
        assert_eq!(projection.ordered_validation_visited_docs(), visited);
    }

    #[test]
    fn doc_lengths_validate_shape_total_and_memory() {
        let mismatch = DocLengths::try_new(ScalarBuffer::from(vec![2, 3]), 3, None, false, "docs")
            .unwrap_err();
        assert!(mismatch.to_string().contains("2 rows"));

        let mismatch = DocLengths::try_new(
            ScalarBuffer::from(vec![2, 3, 5]),
            3,
            Some(11),
            false,
            "docs",
        )
        .unwrap_err();
        assert!(mismatch.to_string().contains("sums to 10"));

        let unquantized = DocLengths::try_new(
            ScalarBuffer::from(vec![2, 3, 5]),
            3,
            Some(10),
            false,
            "docs",
        )
        .unwrap();
        let lengths =
            DocLengths::try_new(ScalarBuffer::from(vec![2, 3, 5]), 3, Some(10), true, "docs")
                .unwrap();
        let before_norms = lengths.deep_size_of();
        assert_eq!(before_norms - unquantized.deep_size_of(), 3);
        assert_eq!(lengths.total_tokens(), 10);
        assert_eq!(lengths.scoring_norms().unwrap().len(), 3);
        assert_eq!(lengths.deep_size_of(), before_norms);
    }

    #[rstest::rstest]
    #[case::row_id(ROW_ID)]
    #[case::row_address(ROW_ADDR)]
    #[tokio::test]
    async fn covering_document_roles_keep_payload_out_of_scoring_and_list_coordinates(
        #[case] identity: &'static str,
    ) {
        let (_directory, store, cache) = test_store();
        let numbers = Arc::new(UInt32Array::from(vec![3, 5])) as ArrayRef;
        let strings =
            Arc::new(arrow_array::StringArray::from(vec![Some("three"), None])) as ArrayRef;
        for (path, name, values, nullable, declaration, rank, covers) in [
            (
                "payload.lance",
                "id",
                numbers.clone(),
                true,
                Some("7"),
                0,
                true,
            ),
            (
                "reserved.lance",
                "_doc_index_0",
                numbers.clone(),
                false,
                Some("7"),
                0,
                false,
            ),
            (
                "bad-id.lance",
                "_doc_index_0",
                strings.clone(),
                true,
                Some("invalid"),
                0,
                false,
            ),
            (
                "missing.lance",
                "_doc_index_0",
                strings,
                true,
                None,
                0,
                false,
            ),
            (
                "nullable.lance",
                "_doc_index_0",
                numbers.clone(),
                true,
                None,
                0,
                false,
            ),
            (
                "gap.lance",
                "_doc_index_1",
                numbers.clone(),
                false,
                None,
                0,
                false,
            ),
            ("list.lance", "_doc_index_0", numbers, false, None, 1, false),
        ] {
            let metadata = declaration
                .map(|ids| ("covering_field_ids".to_string(), ids.to_string()))
                .into_iter()
                .collect();
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new(identity, DataType::UInt64, false),
                    Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
                    Field::new(name, values.data_type().clone(), nullable),
                ],
                metadata,
            ));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt64Array::from(vec![11, 12])),
                    Arc::new(UInt32Array::from(vec![1, 2])),
                    values,
                ],
            )
            .unwrap();
            let mut writer = store.new_index_file(path, schema).await.unwrap();
            writer.write_record_batch(batch).await.unwrap();
            writer.finish().await.unwrap();
            let reader = store.open_index_file(path).await.unwrap();
            assert_eq!(
                super::super::covering_document_fields(reader.schema(), &[7, 8]).is_some(),
                covers,
                "{path}"
            );
            let docs = DocSet::load(reader, false, None).await.unwrap();
            assert_eq!((docs.row_id(1), docs.total_tokens_num()), (12, 3));
            assert_eq!(docs.identity_column(), identity);
            assert_eq!(docs.coordinate_rank(), rank, "{path}");
            if rank != 0 {
                assert_eq!(docs.doc_index(1), vec![5]);
            }
            let lazy = open_documents(store.clone(), path, cache.as_ref(), None)
                .await
                .unwrap();
            assert_eq!(lazy.identity_column(), identity);
            assert_eq!(lazy.coordinate_rank, rank, "{path}");
        }
    }

    #[tokio::test]
    async fn persisted_stats_are_footer_only_and_compatible_with_full_docset_reader() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;

        let reader = store.open_index_file(path).await.unwrap();
        assert_eq!(
            reader.schema().metadata.get(TOTAL_TOKENS_KEY),
            Some(&"10".to_owned())
        );
        let complete = DocSet::load(reader, false, None).await.unwrap();
        assert_eq!(complete.len(), 3);
        assert_eq!(complete.row_id(1), 20);
        assert_eq!(complete.total_tokens_num(), 10);

        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(
            documents.stats().await.unwrap(),
            PartitionStats {
                num_docs: 3,
                total_tokens: 10,
            }
        );
        assert_eq!(counts.rows.load(Ordering::Relaxed), 0);
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn missing_stats_fall_back_once_to_lengths() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            None,
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        assert_eq!(documents.stats().await.unwrap().total_tokens, 10);
        assert_eq!(documents.stats().await.unwrap().total_tokens, 10);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 0);
        assert!(documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn prewarm_loads_document_columns_and_address_lookup_once() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        futures::future::join_all((0..8).map(|_| documents.prewarm()))
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let projection = documents.address_projection().await.unwrap();
        let first_lookup = projection.doc_ids_by_address().await.unwrap();
        documents.prewarm().await.unwrap();
        let second_lookup = documents
            .address_projection()
            .await
            .unwrap()
            .doc_ids_by_address()
            .await
            .unwrap();

        assert!(documents.lengths_loaded());
        assert!(documents.projection_loaded());
        assert!(documents.query_ready());
        assert_eq!(documents.cached_lengths().unwrap().total_tokens(), 10);
        assert!(matches!(
            documents.immediate_visibility(Arc::new(RowAddrMask::all_rows()), false, None),
            Some(DocVisibility::All)
        ));
        assert!(matches!(
            first_lookup.as_ref(),
            AddressDocIdLookup::Identity
        ));
        assert!(Arc::ptr_eq(&first_lookup, &second_lookup));
        assert_eq!(
            documents.cached_row_addresses(&[DocId::new(1)]).unwrap(),
            Some(vec![20])
        );
        assert_eq!(counts.open_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 3);
        assert!(
            cache
                .get_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );
        assert_eq!(
            CachedRowAddressOrder::from_raw(
                documents
                    .projection
                    .get()
                    .unwrap()
                    .ordered_validation
                    .load(AtomicOrdering::Acquire)
            ),
            CachedRowAddressOrder::Ordered
        );
    }

    /// Prewarm owns the O(num_docs) address scan, so the first cross-field query
    /// against a prewarmed partition spends no CPU deciding the fast path.
    #[rstest::rstest]
    #[case::retains_every_document(vec![], true)]
    #[case::deletes_a_document(vec![(20, None)], false)]
    #[tokio::test]
    async fn prewarm_answers_the_ascending_gate_for_a_remapped_partition(
        #[case] remapping: Vec<(u64, Option<u64>)>,
        #[case] strictly_ascending: bool,
    ) {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let remapper: Arc<dyn RowIdRemapper> = Arc::new(TestRemapper {
            mapping: remapping.into_iter().collect(),
        });
        let documents = open_documents(store, path, cache.as_ref(), Some(remapper))
            .await
            .unwrap();

        documents.prewarm().await.unwrap();

        assert!(documents.query_ready());
        assert_ne!(
            CachedRowAddressOrder::from_raw(
                documents
                    .projection
                    .get()
                    .unwrap()
                    .ordered_validation
                    .load(AtomicOrdering::Acquire)
            ),
            CachedRowAddressOrder::Unknown,
            "prewarm must leave the projection's ordering verdict cached"
        );
        let keyed = documents.address_keyed().await.unwrap();
        assert_eq!(keyed.row_address(0), 10);
        assert_eq!(keyed.doc_length_at(30), 5);
        if strictly_ascending {
            assert_eq!(keyed.num_distinct_rows(), 3);
            assert_eq!(keyed.row_address(1), 20);
            assert_eq!(keyed.doc_length_at(20), 3);
        } else {
            assert_eq!(keyed.num_distinct_rows(), 2);
            assert_eq!(keyed.row_address(1), RowAddress::TOMBSTONE_ROW);
            assert_eq!(keyed.doc_length_at(20), 0);
        }
    }

    /// A partition holding no documents satisfies the cross-field fast-path gate
    /// vacuously, and both document representations must say so: the gate is a
    /// per-partition decision, so disagreeing here would make an empty legacy
    /// partition alone force a whole query onto the full-read fallback.
    #[tokio::test]
    async fn the_ascending_gate_agrees_on_an_empty_partition() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(Vec::<u64>::new()),
            UInt32Array::from(Vec::<u32>::new()),
            Some("0"),
        )
        .await;
        let modern = open_documents(store, path, cache.as_ref(), None)
            .await
            .unwrap()
            .address_keyed()
            .await
            .unwrap();

        let legacy = AddressKeyedDocuments::from_docset(Arc::new(DocSet::default()));

        for (label, keyed) in [("modern", &modern), ("legacy", &legacy)] {
            assert_eq!(keyed.len(), 0, "{label}");
            assert_eq!(keyed.num_distinct_rows(), 0, "{label}");
        }
    }

    #[tokio::test]
    async fn filtered_visibility_releases_addresses_after_cache_eviction() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([20])));

        let visibility = documents.visibility(mask.clone(), false).await.unwrap();
        assert!(!visibility.selected(DocId::new(0)));
        assert!(visibility.selected(DocId::new(1)));
        assert!(!visibility.selected(DocId::new(2)));

        let weak_addresses = documents.address_buffer_handle();

        cache.clear().await;
        assert!(weak_addresses.upgrade().is_some());
        assert!(documents.projection_resident());

        drop(visibility);
        assert!(weak_addresses.upgrade().is_none());
        assert!(!documents.projection_resident());

        let reloaded = documents.visibility(mask, false).await.unwrap();
        assert!(reloaded.selected(DocId::new(1)));
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
    }

    #[tokio::test]
    async fn prewarm_reloads_addresses_after_cache_eviction() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());
        let weak_addresses = documents.address_buffer_handle();

        cache.clear().await;
        assert!(weak_addresses.upgrade().is_none());
        assert!(documents.projection_loaded());
        assert!(!documents.projection_resident());
        assert!(!documents.query_ready());

        let before = cache.diagnostics().activity;
        let before_by_type = cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Refreshed)
            .await
            .by_type
            .unwrap();
        documents.prewarm().await.unwrap();
        let after = cache.diagnostics().activity;
        let after_by_type = cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Refreshed)
            .await
            .by_type
            .unwrap();
        assert!(after.warm.attempts > before.warm.attempts);
        assert!(after.warm.loads_succeeded > before.warm.loads_succeeded);
        let before_doc_row_ids = before_by_type
            .activity
            .iter()
            .find(|row| row.type_name == "DocRowIds")
            .unwrap()
            .activity
            .clone();
        let after_doc_row_ids = after_by_type
            .activity
            .iter()
            .find(|row| row.type_name == "DocRowIds")
            .unwrap()
            .activity
            .clone();
        assert!(after_doc_row_ids.warm.attempts > before_doc_row_ids.warm.attempts);
        assert!(after_doc_row_ids.warm.loads_succeeded > before_doc_row_ids.warm.loads_succeeded);
        assert_eq!(
            after_doc_row_ids
                .hits
                .saturating_sub(after_doc_row_ids.warm.hits),
            before_doc_row_ids
                .hits
                .saturating_sub(before_doc_row_ids.warm.hits),
            "prewarm address reloads must not add demand hits"
        );
        assert_eq!(
            after_doc_row_ids
                .misses
                .saturating_sub(after_doc_row_ids.warm.loads_succeeded),
            before_doc_row_ids
                .misses
                .saturating_sub(before_doc_row_ids.warm.loads_succeeded),
            "prewarm address reloads must not add demand misses"
        );
        assert!(documents.query_ready());
        assert_eq!(
            documents
                .cached_row_addresses(&[DocId::new(2), DocId::new(0)])
                .unwrap(),
            Some(vec![30, 10])
        );
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
    }

    #[tokio::test]
    async fn prewarm_materializes_quantized_norms_before_becoming_query_ready() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 300, 5]),
            Some("307"),
        )
        .await;
        let reader = store.open_index_file(path).await.unwrap();
        let documents = PartitionDocuments::try_new(
            store,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            reader.as_ref(),
            None,
            true,
        )
        .unwrap();

        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        let lengths = documents.lengths().await.unwrap();
        assert!(lengths.scoring_ready());
        assert_eq!(lengths.scoring_norms().unwrap().len(), 3);
        assert!(documents.query_ready());
    }

    #[tokio::test]
    async fn cancelled_or_failed_prewarm_can_retry_without_partial_publication() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;

        let (pausing, pause) = faulting_store(store.clone(), path, PAUSE_ONCE);
        let documents = Arc::new(
            open_documents(pausing, path, cache.as_ref(), None)
                .await
                .unwrap(),
        );
        let task = tokio::spawn({
            let documents = documents.clone();
            async move { documents.prewarm().await }
        });
        tokio::time::timeout(Duration::from_secs(5), pause.started.notified())
            .await
            .expect("prewarm should reach the injected pending read");
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());

        let (failing, _fault) = faulting_store(store, path, FAIL_ONCE);
        let documents = open_documents(failing, path, cache.as_ref(), None)
            .await
            .unwrap();
        let error = documents.prewarm().await.unwrap_err();
        assert!(error.to_string().contains("injected document read failure"));
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
        assert!(!documents.query_ready());
        documents.prewarm().await.unwrap();
        assert!(documents.query_ready());
    }

    #[tokio::test]
    async fn prewarm_reuses_an_already_loaded_document_column() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        documents.lengths().await.unwrap();
        documents.prewarm().await.unwrap();
        documents.prewarm().await.unwrap();

        assert_eq!(counts.open_calls.load(Ordering::Relaxed), 3);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn invalid_or_mismatched_stats_are_corruption_not_fallback() {
        let (_directory, store, cache) = test_store();
        write_documents(
            store.as_ref(),
            "invalid.lance",
            UInt64Array::from(vec![10]),
            UInt32Array::from(vec![2]),
            Some("not-a-u64"),
        )
        .await;
        let error = open_documents(store.clone(), "invalid.lance", cache.as_ref(), None)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("invalid total_tokens"));

        write_documents(
            store.as_ref(),
            "mismatch.lance",
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("11"),
        )
        .await;
        let (counting, counts) = counted_store(store, "mismatch.lance");
        let documents = open_documents(counting, "mismatch.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(documents.stats().await.unwrap().total_tokens, 11);
        let error = documents.lengths().await.unwrap_err();
        assert!(error.to_string().contains("sums to 10"));
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), 3);
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn final_address_resolution_reuses_the_cached_row_id_column() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u64;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|id| id + 1_000)),
            UInt32Array::from_iter_values((0..num_docs).map(|_| 1)),
            Some("600"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        assert!(documents.resolve_addresses(&[]).await.unwrap().is_empty());
        assert_eq!(counts.rows.load(Ordering::Relaxed), 0);

        let point_ids = [DocId::new(5), DocId::new(6), DocId::new(10), DocId::new(5)];
        assert_eq!(
            documents.estimated_address_read_bytes(&point_ids),
            num_docs as usize * std::mem::size_of::<u64>()
        );
        assert_eq!(
            documents.resolve_addresses(&point_ids).await.unwrap(),
            vec![1005, 1006, 1010, 1005]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 600);
        assert!(
            cache
                .get_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );

        let bulk_ids = (0..=512).step_by(2).map(DocId::new).collect::<Vec<_>>();
        assert_eq!(
            documents.estimated_address_read_bytes(&bulk_ids),
            num_docs as usize * std::mem::size_of::<u64>()
        );
        let resolved = documents.resolve_addresses(&bulk_ids).await.unwrap();
        assert_eq!(resolved.first(), Some(&1000));
        assert_eq!(resolved.last(), Some(&1512));
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 600);
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_lengths_read_only_candidate_rows() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(u64::from)),
            UInt32Array::from_iter_values(1..=num_docs),
            Some(
                &u64::from(num_docs)
                    .saturating_mul(u64::from(num_docs + 1))
                    .div_ceil(2)
                    .to_string(),
            ),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let doc_ids = [DocId::new(2), DocId::new(10), DocId::new(2)];

        assert_eq!(
            documents.resolve_scoring_lengths(&doc_ids).await.unwrap(),
            vec![3, 11, 3]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_documents_share_one_candidate_read() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|doc_id| 10_000 + u64::from(doc_id))),
            UInt32Array::from_iter_values((0..num_docs).map(|doc_id| doc_id + 1)),
            Some("180300"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let documents = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();
        let doc_ids = [DocId::new(2), DocId::new(10), DocId::new(2)];

        assert_eq!(
            documents.resolve_scoring_documents(&doc_ids).await.unwrap(),
            vec![(2, 10_002, 3), (10, 10_010, 11), (2, 10_002, 3)]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), doc_ids.len());
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn selective_scoring_documents_preserve_quantized_lengths() {
        let (_directory, store, cache) = test_store();
        let path = "docs.lance";
        let num_docs = 600_u32;
        let lengths = (0..num_docs)
            .map(|doc_id| if doc_id == 10 { 300 } else { doc_id + 1 })
            .collect::<Vec<_>>();
        let total_tokens = lengths
            .iter()
            .map(|&length| u64::from(length))
            .sum::<u64>()
            .to_string();
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from_iter_values((0..num_docs).map(|doc_id| 20_000 + u64::from(doc_id))),
            UInt32Array::from(lengths.clone()),
            Some(&total_tokens),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let reader = counting.open_index_file(path).await.unwrap();
        let documents = PartitionDocuments::try_new(
            counting,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            reader.as_ref(),
            None,
            true,
        )
        .unwrap();
        let doc_ids = [DocId::new(10), DocId::new(500)];

        assert_eq!(
            documents.resolve_scoring_documents(&doc_ids).await.unwrap(),
            vec![
                (
                    10,
                    20_010,
                    dequantize_doc_length(quantize_doc_length(lengths[10])),
                ),
                (
                    500,
                    20_500,
                    dequantize_doc_length(quantize_doc_length(lengths[500])),
                ),
            ]
        );
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 1);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), doc_ids.len());
        assert_eq!(counts.length_rows.load(Ordering::Relaxed), doc_ids.len());
        assert!(!documents.lengths_loaded());
    }

    #[tokio::test]
    async fn final_address_resolution_reloads_after_cache_eviction() {
        let (_directory, store, _cache) = test_store();
        let path = "docs.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![2, 3, 5]),
            Some("10"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let no_retention_cache = LanceCache::no_cache();
        let documents = open_documents(counting, path, &no_retention_cache, None)
            .await
            .unwrap();

        for _ in 0..2 {
            assert_eq!(
                documents
                    .resolve_addresses(&[DocId::new(2), DocId::new(0)])
                    .await
                    .unwrap(),
                vec![30, 10]
            );
        }
        assert_eq!(counts.ranges_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counts.range_calls.load(Ordering::Relaxed), 2);
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 6);
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn document_column_nulls_are_reported_as_corruption() {
        let (_directory, store, cache) = test_store();
        write_documents(
            store.as_ref(),
            "null-length.lance",
            UInt64Array::from(vec![Some(10), Some(20)]),
            UInt32Array::from(vec![Some(2), None]),
            Some("2"),
        )
        .await;
        let documents = open_documents(store.clone(), "null-length.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(
            documents
                .lengths()
                .await
                .unwrap_err()
                .to_string()
                .contains("_num_tokens contains null")
        );

        write_documents(
            store.as_ref(),
            "null-address.lance",
            UInt64Array::from(vec![Some(10), None]),
            UInt32Array::from(vec![2, 3]),
            Some("5"),
        )
        .await;
        let documents = open_documents(store, "null-address.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(
            documents
                .resolve_addresses(&[DocId::new(1)])
                .await
                .unwrap_err()
                .to_string()
                .contains("_rowid contains null")
        );
        assert!(
            documents
                .prewarm()
                .await
                .unwrap_err()
                .to_string()
                .contains("_rowid contains null")
        );
        assert!(!documents.lengths_loaded());
        assert!(!documents.projection_loaded());
    }

    #[tokio::test]
    async fn resident_ordered_unremapped_address_gate_enforces_all_guards() {
        let (_directory, store, cache) = test_store();
        for (path, addrs) in [
            ("ordered.lance", [10, 20, 30]),
            ("unordered.lance", [30, 20, 10]),
            ("duplicate.lance", [10, 10, 20]),
        ] {
            write_documents(
                store.as_ref(),
                path,
                UInt64Array::from_iter_values(addrs),
                UInt32Array::from_iter_values([2, 3, 5]),
                Some("10"),
            )
            .await;
        }

        // Cold and loaded-but-unvalidated projections fail closed without I/O or scanning.
        let ordered = open_documents(store.clone(), "ordered.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert!(!ordered.has_resident_ordered_unremapped_addresses());
        assert!(!ordered.projection_loaded());
        let loaded = ordered.address_projection().await.unwrap();
        assert!(!ordered.has_resident_ordered_unremapped_addresses());
        assert_eq!(loaded.ordered_validation_visited_docs(), 0);
        ordered.prewarm().await.unwrap();
        assert!(ordered.has_resident_ordered_unremapped_addresses());

        // Evicted shared buffer fails closed even while `Ordered` stays cached.
        let no_cache = LanceCache::no_cache();
        let evicted = open_documents(store.clone(), "ordered.lance", &no_cache, None)
            .await
            .unwrap();
        {
            let resident = evicted.address_projection().await.unwrap();
            resident.try_ordered_row_addresses().unwrap();
            assert!(evicted.has_resident_ordered_unremapped_addresses());
        }
        assert!(evicted.prewarm_status().ascending_addresses_ready);
        assert!(!evicted.projection_resident());
        assert!(!evicted.has_resident_ordered_unremapped_addresses());

        // OutOfOrder and Duplicate projections are rejected.
        for path in ["unordered.lance", "duplicate.lance"] {
            let docs = open_documents(store.clone(), path, cache.as_ref(), None)
                .await
                .unwrap();
            docs.prewarm().await.unwrap();
            assert!(!docs.has_resident_ordered_unremapped_addresses(), "{path}");
        }

        // Sync/batch remappers and Owned/live_docs projections (even rebound without remapper) are rejected.
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::new(),
        });
        let sync: Arc<dyn RowIdRemapper> = remapper.clone();
        let batch: Arc<dyn BatchRowIdRemapper> = remapper;
        for remapping in [
            DocumentRemapping::Sync(sync.clone()),
            DocumentRemapping::Batch(batch),
        ] {
            assert!(
                !ordered
                    .with_store(store.clone(), Some(remapping))
                    .has_resident_ordered_unremapped_addresses()
            );
        }
        let remapped = open_documents(store.clone(), "ordered.lance", cache.as_ref(), Some(sync))
            .await
            .unwrap();
        remapped.prewarm().await.unwrap();
        assert!(
            !remapped
                .with_store(store, None)
                .has_resident_ordered_unremapped_addresses()
        );
    }

    #[test]
    fn shared_address_reservation_table_transitions_and_stale_array_isolation() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

        let table = SharedAddressReservationTable::default();
        let v1 = Arc::new(UInt64Array::from_iter_values([1, 2, 3, 4]));
        let v2 = Arc::new(UInt64Array::from_iter_values([5, 6, 7, 8]));
        let pool1: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let pool2: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16));

        // Fresh table stays lock-free empty.
        assert!(!table.has_entries_flag());
        assert!(table.any_live(&v1).is_none());
        assert!(!table.has_entries_flag());

        // Register reservation for v1 on pool1, then verify reuse_or_register
        // deduplicates a redundant reservation on the same (array, pool).
        let r1_raw = MemoryConsumer::new("test_r1").register(&pool1);
        reserve_bytes(Some(&r1_raw), 256).unwrap();
        let res1 = table.reuse_or_register(&v1, &pool1, Arc::new(r1_raw));
        assert!(table.has_entries_flag());
        assert_eq!(pool1.reserved(), 256);
        assert!(table.any_live(&v1).is_some());

        let r1_dup_raw = MemoryConsumer::new("test_r1_dup").register(&pool1);
        reserve_bytes(Some(&r1_dup_raw), 256).unwrap();
        let res1_reused = table.reuse_or_register(&v1, &pool1, Arc::new(r1_dup_raw));
        assert!(Arc::ptr_eq(&res1, &res1_reused));
        assert_eq!(pool1.reserved(), 256);
        drop(res1_reused);

        // Register reservation for v2 on pool2 concurrently with v1.
        let res2 = table.get_or_reserve(&v2, &pool2, 512).unwrap();
        assert!(table.has_entries_flag());
        assert_eq!(pool2.reserved(), 512);

        // Drop v1's reservation (v1 still held by a preempted reader).
        drop(res1);
        assert_eq!(pool1.reserved(), 0);

        // Stale any_live(&v1) and failing get_or_reserve(&v1, tiny_pool) must NOT
        // clobber v2's live reservation or clear has_entries.
        assert!(table.any_live(&v1).is_none());
        assert!(table.has_entries_flag());
        assert!(table.get_or_reserve(&v1, &tiny_pool, 512).is_err());
        assert!(table.has_entries_flag());
        assert!(table.any_live(&v2).is_some());

        // Second pooled caller on (v2, pool2) reuses res2 without double-charging.
        let res2_again = table.get_or_reserve(&v2, &pool2, 512).unwrap();
        assert!(Arc::ptr_eq(&res2, &res2_again));
        assert_eq!(pool2.reserved(), 512);
        drop(res2_again);

        // Once v2's last reservation drops, any_live prunes dead entries and resets has_entries.
        drop(res2);
        assert_eq!(pool2.reserved(), 0);
        assert!(table.any_live(&v2).is_none());
        assert!(!table.has_entries_flag());

        // Failed get_or_reserve on empty table leaves has_entries == false.
        assert!(table.get_or_reserve(&v2, &tiny_pool, 512).is_err());
        assert!(!table.has_entries_flag());

        // Dropping the array itself while a reservation survives lets prune_dead
        // reclaim the dead entry and clear has_entries on both any_live and a
        // failing get_or_reserve (true -> false error transition).
        let v3 = Arc::new(UInt64Array::from_iter_values([9, 10]));
        let res3 = table.get_or_reserve(&v3, &pool1, 128).unwrap();
        assert!(table.has_entries_flag());
        drop(v3);
        assert!(table.get_or_reserve(&v2, &tiny_pool, 512).is_err());
        assert!(!table.has_entries_flag());
        drop(res3);
        assert_eq!(pool1.reserved(), 0);

        let v4 = Arc::new(UInt64Array::from_iter_values([11, 12]));
        let res4 = table.get_or_reserve(&v4, &pool1, 128).unwrap();
        assert!(table.has_entries_flag());
        drop(v4);
        assert!(table.any_live(&v2).is_none());
        assert!(!table.has_entries_flag());
        drop(res4);
        assert_eq!(pool1.reserved(), 0);
    }

    #[test]
    fn shared_address_reservation_table_concurrent_pooled_and_unpooled_stress() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        use std::sync::Barrier;

        let table = Arc::new(SharedAddressReservationTable::default());
        let shared_addresses = Arc::new(ArcSwapWeak::from(Weak::new()));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));

        // Phase 1: Barrier-synchronized concurrent get_or_reserve charges the pool once.
        let v1 = Arc::new(UInt64Array::from_iter_values([1, 2, 3, 4]));
        shared_addresses.store(Arc::downgrade(&v1));
        let workers = 8usize;
        let start = Barrier::new(workers);
        let check = Barrier::new(workers);
        let reservations: Vec<Arc<MemoryReservation>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let table = table.clone();
                    let pool = pool.clone();
                    let v1 = v1.clone();
                    let start = &start;
                    let check = &check;
                    s.spawn(move || {
                        start.wait();
                        let res = table.get_or_reserve(&v1, &pool, 4096).unwrap();
                        check.wait();
                        assert_eq!(pool.reserved(), 4096);
                        res
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in &reservations[1..] {
            assert!(Arc::ptr_eq(&reservations[0], res));
        }
        drop(reservations);
        assert_eq!(pool.reserved(), 0);
        // Reset table to the lock-free empty state before Phase 2.
        assert!(table.any_live(&v1).is_none());
        assert!(!table.has_entries_flag());

        // Phase 2: Un-barriered concurrent array rotation + raw Release-Acquire
        // visibility + stale-reader isolation. The start barrier fires BEFORE
        // the writer registers and publishes `v_next`, so fresh readers spin on
        // `shared_addresses` and immediately probe `any_live` without any
        // post-publish barrier.
        for _ in 0..64 {
            shared_addresses.store(Arc::downgrade(&v1));
            let v_next = Arc::new(UInt64Array::from_iter_values([10, 20, 30, 40]));
            let r_raw = MemoryConsumer::new("test_rotate").register(&pool);
            reserve_bytes(Some(&r_raw), 2048).unwrap();
            let start_phase2 = Barrier::new(9);
            let hold_done = Barrier::new(9);
            std::thread::scope(|s| {
                let table_w = table.clone();
                let shared_w = shared_addresses.clone();
                let pool_w = pool.clone();
                let v_next_w = v_next.clone();
                let start_ref = &start_phase2;
                let hold_done_ref = &hold_done;
                s.spawn(move || {
                    start_ref.wait();
                    let chosen = table_w.reuse_or_register(&v_next_w, &pool_w, Arc::new(r_raw));
                    shared_w.store(Arc::downgrade(&v_next_w));
                    hold_done_ref.wait();
                    drop(chosen);
                });

                // 4 stale readers concurrently hammer any_live(&v1) during rotation.
                for _ in 0..4 {
                    let table_r = table.clone();
                    let v1_r = v1.clone();
                    let start_ref = &start_phase2;
                    let hold_done_ref = &hold_done;
                    s.spawn(move || {
                        start_ref.wait();
                        for _ in 0..64 {
                            assert!(table_r.any_live(&v1_r).is_none());
                        }
                        hold_done_ref.wait();
                    });
                }

                // 4 fresh readers race against publication: once `shared_addresses`
                // yields `v_next`, Release-Acquire ordering guarantees `any_live` sees
                // `v_next`'s live reservation despite concurrent stale `any_live(&v1)`.
                for _ in 0..4 {
                    let table_r = table.clone();
                    let shared_r = shared_addresses.clone();
                    let v_next_r = v_next.clone();
                    let start_ref = &start_phase2;
                    let hold_done_ref = &hold_done;
                    s.spawn(move || {
                        start_ref.wait();
                        let observed = loop {
                            if let Some(upgraded) = shared_r.load().upgrade()
                                && Arc::ptr_eq(&upgraded, &v_next_r)
                            {
                                break upgraded;
                            }
                            std::hint::spin_loop();
                        };
                        assert!(table_r.any_live(&observed).is_some());
                        for _ in 0..32 {
                            assert!(table_r.any_live(&observed).is_some());
                        }
                        hold_done_ref.wait();
                    });
                }
            });
            assert_eq!(pool.reserved(), 0);
            assert!(table.any_live(&v_next).is_none());
            assert!(!table.has_entries_flag());
        }
    }

    #[tokio::test]
    async fn projection_resident_and_shared_reservation_table_lifecycle() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let (_directory, store, cache) = eviction_test_store();
        let store: Arc<dyn IndexStore> = store;
        write_documents(
            store.as_ref(),
            "lifecycle.lance",
            UInt64Array::from_iter_values([10, 20, 30]),
            UInt32Array::from_iter_values([2, 3, 5]),
            Some("10"),
        )
        .await;

        let docs = open_documents(store.clone(), "lifecycle.lance", cache.as_ref(), None)
            .await
            .unwrap();
        let rebound = docs.with_store_and_cache(store.clone(), None, Some(cache.as_ref()));

        // 1. Uninitialized state.
        assert!(!docs.projection_resident());
        assert!(!rebound.projection_resident());
        assert!(!docs.shared_address_reservations.has_entries_flag());

        // 2. Unpooled warm load leaves reservation table on the lock-free empty path.
        docs.prewarm().await.unwrap();
        assert!(docs.projection_resident());
        assert!(rebound.projection_resident());
        assert!(docs.has_resident_ordered_unremapped_addresses());
        assert!(!docs.shared_address_reservations.has_entries_flag());
        let unpooled = docs.resident_address_projection().unwrap();
        assert!(!unpooled.has_query_reservation());
        drop(unpooled);

        // 3. Pooled reservation registered on `docs` is visible to `with_store_and_cache` clone.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let (pooled_proj, pooled_res) = docs
            .acquire_resident_address_projection(Some(&pool))
            .unwrap()
            .unwrap();
        assert!(pooled_res.is_some());
        assert!(docs.shared_address_reservations.has_entries_flag());
        assert!(rebound.shared_address_reservations.has_entries_flag());
        let via_rebound = rebound.resident_address_projection().unwrap();
        assert!(via_rebound.has_query_reservation());

        // 4. Held ResidentAddressProjection keeps projection_resident() true after cache.clear()
        //    until all handles drop.
        cache.clear().await;
        assert!(docs.projection_resident());
        assert!(docs.has_resident_ordered_unremapped_addresses());
        drop(via_rebound);
        drop(pooled_proj);
        drop(pooled_res);
        assert_eq!(pool.reserved(), 0);
        assert!(!docs.projection_resident());
        assert!(!docs.has_resident_ordered_unremapped_addresses());

        // 5. Reloading unpooled leaves dead entries flagged until probed.
        //    Verify immediate_visibility early-returns on (!select_all && materialize_selected)
        //    without probing resident_address_projection()/any_live(), then verify probing resets
        //    has_entries_flag to false on both handles.
        let reloaded = docs.address_projection().await.unwrap();
        assert!(docs.projection_resident());
        assert!(!reloaded.has_query_reservation());
        assert!(docs.shared_address_reservations.has_entries_flag());

        let selective_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            10_u64, 30_u64,
        ])));
        let empty_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::new()));
        assert!(
            docs.immediate_visibility(selective_mask.clone(), true, None)
                .is_none()
        );
        // Still true: early return bypassed resident_address_projection() / any_live().
        assert!(docs.shared_address_reservations.has_entries_flag());
        assert!(matches!(
            docs.immediate_visibility(empty_mask, true, None),
            Some(DocVisibility::Selected(_))
        ));
        assert!(matches!(
            docs.immediate_visibility(selective_mask, false, None),
            Some(DocVisibility::Filtered { .. })
        ));
        assert!(!docs.shared_address_reservations.has_entries_flag());
        assert!(!rebound.shared_address_reservations.has_entries_flag());
        drop(reloaded);

        // 6. Owned (remapped) projection stays projection_resident() == true even without cache,
        //    and immediate_visibility(all_rows, true, None) still returns Selected(live_doc_ids).
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, Some(200)), (30, Some(300))]),
        });
        let owned = open_documents(
            store,
            "lifecycle.lance",
            &LanceCache::no_cache(),
            Some(remapper),
        )
        .await
        .unwrap();
        assert!(!owned.projection_resident());
        let _ = owned.address_projection().await.unwrap();
        assert!(owned.projection_resident());
        assert!(!owned.has_resident_ordered_unremapped_addresses());
        assert!(matches!(
            owned.immediate_visibility(Arc::new(RowAddrMask::all_rows()), true, None),
            Some(DocVisibility::Selected(_))
        ));
    }

    #[tokio::test]
    async fn partition_coverage_promotes_covering_masks_to_doc_visibility_all() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "coverage_all.lance";
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));
        let row_addrs = vec![addr(0, 0), addr(0, 1), addr(0, 2), addr(1, 0), addr(1, 1)];
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(row_addrs.clone()),
            UInt32Array::from(vec![3, 4, 5, 6, 7]),
            Some("25"),
        )
        .await;
        let (counting, counts) = counted_store(store, path);
        let docs = open_documents(counting, path, cache.as_ref(), None)
            .await
            .unwrap();

        // 1. Multi-segment FTS `allowed_rows`: AllowList with Full fragment entries.
        let mut full_frags = RowAddrTreeMap::new();
        full_frags.insert_fragment(0);
        full_frags.insert_fragment(1);
        let full_frag_mask = Arc::new(RowAddrMask::from_allowed(full_frags));

        // Before coverage is cached, immediate_visibility defers once to async loading.
        assert!(
            docs.immediate_visibility(full_frag_mask.clone(), false, None)
                .is_none()
        );
        let vis = docs
            .visibility(full_frag_mask.clone(), false)
            .await
            .unwrap();
        assert!(vis.is_all(), "full-fragment allow-list must promote to All");
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 5);
        // Subsequent checks resolve synchronously without reloading addresses.
        assert!(matches!(
            docs.immediate_visibility(full_frag_mask.clone(), false, None),
            Some(DocVisibility::All)
        ));

        // 2. Scoped DatasetPreFilter: AllowList with bounded Partial ranges covering
        //    all live rows in this partition plus sibling fragments.
        let mut partial_covering = RowAddrTreeMap::from_iter(row_addrs.iter().copied());
        partial_covering.insert(addr(0, 3));
        partial_covering.insert(addr(2, 0));
        let partial_covering_mask = Arc::new(RowAddrMask::from_allowed(partial_covering));
        assert!(matches!(
            docs.immediate_visibility(partial_covering_mask.clone(), false, None),
            Some(DocVisibility::All)
        ));

        // 3. BlockList blocking rows/fragments outside this partition also promotes to All.
        let mut other_frag_blocked = RowAddrTreeMap::new();
        other_frag_blocked.insert_fragment(2);
        other_frag_blocked.insert(addr(0, 99));
        let other_block_mask = Arc::new(RowAddrMask::from_block(other_frag_blocked));
        assert!(matches!(
            docs.immediate_visibility(other_block_mask, false, None),
            Some(DocVisibility::All)
        ));

        // 4-6. Negative controls & visibility_with_projection in an inner scope
        //      so held `DocVisibility::Filtered` handles drop before cache eviction.
        {
            // 4. Negative control (DataReplacement / pruned fragment): AllowList covering
            //    only fragment 0 must NOT promote to All and must exclude fragment 1 rows.
            let mut frag0_only = RowAddrTreeMap::new();
            frag0_only.insert_fragment(0);
            let frag0_mask = Arc::new(RowAddrMask::from_allowed(frag0_only));
            let vis = docs.visibility(frag0_mask.clone(), false).await.unwrap();
            assert!(matches!(vis, DocVisibility::Filtered { .. }));
            assert!(vis.selected(DocId::new(0)));
            assert!(vis.selected(DocId::new(2)));
            assert!(!vis.selected(DocId::new(3)));
            assert!(!vis.selected(DocId::new(4)));

            // 5. Negative control (single deleted row in this partition): both AllowList
            //    and BlockList excluding (frag 0, offset 1) must stay Filtered.
            let partial_missing_one =
                Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                    addr(0, 0),
                    addr(0, 2),
                    addr(1, 0),
                    addr(1, 1),
                    addr(2, 0),
                ])));
            let vis = docs.visibility(partial_missing_one, false).await.unwrap();
            assert!(matches!(vis, DocVisibility::Filtered { .. }));
            assert!(vis.selected(DocId::new(0)));
            assert!(!vis.selected(DocId::new(1)));

            let block_one = Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([addr(
                0, 1,
            )])));
            let vis = docs.visibility(block_one, false).await.unwrap();
            assert!(matches!(vis, DocVisibility::Filtered { .. }));
            assert!(!vis.selected(DocId::new(1)));
            assert!(vis.selected(DocId::new(3)));

            // 6. visibility_with_projection (FtsSearchAfterExec / StoredIds path) also
            //    promotes covering masks to DocVisibility::All and keeps non-covering Filtered.
            let projection = docs.address_projection().await.unwrap();
            let vis = docs
                .visibility_with_projection(
                    projection.clone(),
                    full_frag_mask.clone(),
                    false,
                    None,
                    None,
                )
                .await
                .unwrap();
            assert!(vis.is_all());
            let vis = docs
                .visibility_with_projection(projection, frag0_mask, false, None, None)
                .await
                .unwrap();
            assert!(matches!(vis, DocVisibility::Filtered { .. }));
        }

        // 7. Even if the raw `UInt64Array` address buffer is evicted while
        //    `VersionAddressProjection` stays live, immediate_visibility still returns
        //    DocVisibility::All with zero disk reads.
        let pinned_projection = docs.current_projection().unwrap();
        cache.clear().await;
        assert!(docs.address_buffer_handle().upgrade().is_none());
        assert!(matches!(
            docs.immediate_visibility(full_frag_mask, false, None),
            Some(DocVisibility::All)
        ));
        assert_eq!(counts.address_rows.load(Ordering::Relaxed), 5);
        drop(pinned_projection);
    }

    #[tokio::test]
    async fn partition_coverage_keeps_remapped_partitions_in_selected_and_preserves_dead_slots() {
        let (_directory, store, _cache) = test_store();
        let path = "coverage_remapped.lance";
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(vec![10, 20, 30]),
            UInt32Array::from(vec![1, 2, 3]),
            Some("6"),
        )
        .await;
        let remapper = Arc::new(TestRemapper {
            mapping: HashMap::from([(10, Some(100)), (20, None), (30, Some(300))]),
        });
        let docs = open_documents(store.clone(), path, &LanceCache::no_cache(), Some(remapper))
            .await
            .unwrap();

        let covering = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            100u64, 300, 999,
        ])));
        // Covers every live row ([100, 300]), but dead slot 1 must remain excluded via Selected.
        let vis = docs.visibility(covering.clone(), true).await.unwrap();
        let DocVisibility::Selected(selected) = vis else {
            panic!("remapped partition must use Selected(live_doc_ids), not All");
        };
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![0, 2]);
        assert!(
            !docs
                .current_projection()
                .unwrap()
                .doc_ids_by_address
                .initialized(),
            "promoting a covering mask must skip building the reverse lookup"
        );
        assert!(matches!(
            docs.immediate_visibility(covering.clone(), true, None),
            Some(DocVisibility::Selected(_))
        ));

        // Even if rebound without a remapper (`with_store(store, None)`), the shared
        // projection still has `live_docs: Some(...)` with dead slot 1, so none of the
        // visibility paths may promote to `DocVisibility::All`.
        let rebound = docs.with_store(store, None);
        for mask in [Arc::new(RowAddrMask::all_rows()), covering] {
            let Some(DocVisibility::Selected(sel)) =
                rebound.immediate_visibility(mask.clone(), false, None)
            else {
                panic!(
                    "rebound projection with dead slots must stay Selected in immediate_visibility"
                );
            };
            assert_eq!(sel.iter().collect::<Vec<_>>(), vec![0, 2]);

            let DocVisibility::Selected(sel) =
                rebound.visibility(mask.clone(), false).await.unwrap()
            else {
                panic!("rebound projection with dead slots must stay Selected in visibility");
            };
            assert_eq!(sel.iter().collect::<Vec<_>>(), vec![0, 2]);

            let proj = rebound.address_projection().await.unwrap();
            let DocVisibility::Selected(sel) = rebound
                .visibility_with_projection(proj, mask, false, None, None)
                .await
                .unwrap()
            else {
                panic!(
                    "rebound projection with dead slots must stay Selected in visibility_with_projection"
                );
            };
            assert_eq!(sel.iter().collect::<Vec<_>>(), vec![0, 2]);
        }

        let partial = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            100u64,
        ])));
        let vis = docs.visibility(partial, false).await.unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        assert!(vis.selected(DocId::new(0)));
        assert!(!vis.selected(DocId::new(1)));
        assert!(!vis.selected(DocId::new(2)));
    }

    #[tokio::test]
    async fn partition_coverage_handles_list_duplicates_unordered_u32_max_empty_and_prewarm() {
        let (_directory, store, cache) = test_store();
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));

        // 1. List-element granularity: 3 docs share only 2 distinct row addresses.
        //    Even though mask.max_len() == 2 < num_docs == 3, it covers every doc.
        let list_schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new(ROW_ADDR, DataType::UInt64, false),
                Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
                Field::new("_doc_index_0", DataType::UInt32, false),
            ],
            HashMap::from([(TOTAL_TOKENS_KEY.to_string(), "6".to_string())]),
        ));
        let list_batch = RecordBatch::try_new(
            list_schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![addr(0, 0), addr(0, 0), addr(0, 1)])),
                Arc::new(UInt32Array::from(vec![2, 2, 2])),
                Arc::new(UInt32Array::from(vec![0, 1, 0])),
            ],
        )
        .unwrap();
        let mut writer = store
            .new_index_file("list_cov.lance", list_schema)
            .await
            .unwrap();
        writer.write_record_batch(list_batch).await.unwrap();
        writer.finish().await.unwrap();
        let list_docs = open_documents(store.clone(), "list_cov.lance", cache.as_ref(), None)
            .await
            .unwrap();
        assert_eq!(list_docs.coordinate_rank(), 1);
        let two_rows = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            addr(0, 0),
            addr(0, 1),
        ])));
        let vis = list_docs.visibility(two_rows, false).await.unwrap();
        assert!(
            vis.is_all(),
            "list-element partition covered by 2 distinct row addresses must promote to All"
        );

        // 2. Unordered, non-contiguous, and u32::MAX multi-element run + same-fragment
        //    wrap boundary (exercises insert_range(..=u32::MAX) and `end != u32::MAX`).
        let weird_addrs = vec![
            addr(2, u32::MAX - 1),
            addr(2, u32::MAX),
            addr(2, 0),
            addr(0, 5),
            addr(1, 0),
            addr(0, 6),
        ];
        write_documents(
            store.as_ref(),
            "weird_cov.lance",
            UInt64Array::from(weird_addrs.clone()),
            UInt32Array::from(vec![1, 1, 1, 1, 1, 1]),
            Some("6"),
        )
        .await;
        let weird_docs = open_documents(
            store.clone(),
            "weird_cov.lance",
            &LanceCache::no_cache(),
            None,
        )
        .await
        .unwrap();
        // Selective mask (2 < 6) must not lazily build live_row_coverage.
        let selective = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            addr(0, 5),
            addr(1, 0),
        ])));
        let vis = weird_docs.visibility(selective, false).await.unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        assert!(
            weird_docs
                .current_projection()
                .unwrap()
                .live_row_coverage
                .get()
                .is_none(),
            "selective row-granularity mask must skip building live_row_coverage"
        );
        // Full covering mask promotes to All and handles u32::MAX without overflow.
        let all_weird = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
            weird_addrs,
        )));
        assert!(
            weird_docs
                .visibility(all_weird, false)
                .await
                .unwrap()
                .is_all()
        );
        // Missing u32::MAX entry stays Filtered.
        let missing_max = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            addr(0, 5),
            addr(0, 6),
            addr(1, 0),
            addr(2, 0),
            addr(2, u32::MAX - 1),
        ])));
        let vis = weird_docs.visibility(missing_max, false).await.unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        assert!(!vis.selected(DocId::new(1)));

        // 3. Adversarial roaring 0.11.5 pattern: 3-element run followed by sparse
        //    descending offsets in the same 65K chunk plus a multi-chunk span.
        let mut sparse_addrs = vec![addr(4, 0), addr(4, 1), addr(4, 2)];
        for offset in (4..=10_000_u32).rev().step_by(2) {
            sparse_addrs.push(addr(4, offset));
        }
        // Also span across 3 65K chunks (partial head, full middle, partial tail).
        for offset in 65_530..=131_080_u32 {
            sparse_addrs.push(addr(5, offset));
        }
        let sparse_proj = resident_row_address_projection_for_test(sparse_addrs.clone());
        let sparse_cov = sparse_proj.live_row_coverage().await.unwrap();
        let expected_sparse = RowAddrTreeMap::from_iter(sparse_addrs);
        assert_eq!(sparse_cov, &expected_sparse);
        // Verify fragment 4's sparse chunk optimized to a bounded BitmapContainer
        // (<= 8 KiB) rather than retaining an oversized RunContainer.
        let frag4_bitmap = sparse_cov.get_fragment_bitmap(4).unwrap();
        assert!(
            frag4_bitmap.serialized_size() <= 8 * 1024 + 64,
            "sparse chunk should stay within bounded bitmap size, got {} bytes",
            frag4_bitmap.serialized_size()
        );

        // 4. Prewarm populates live_row_coverage so the first immediate_visibility succeeds.
        write_documents(
            store.as_ref(),
            "prewarm_cov.lance",
            UInt64Array::from(vec![addr(3, 0), addr(3, 1)]),
            UInt32Array::from(vec![2, 2]),
            Some("4"),
        )
        .await;
        let prewarmed = open_documents(
            store.clone(),
            "prewarm_cov.lance",
            &LanceCache::with_capacity(1024 * 1024),
            None,
        )
        .await
        .unwrap();
        prewarmed.prewarm().await.unwrap();
        let mut frag3 = RowAddrTreeMap::new();
        frag3.insert_fragment(3);
        assert!(matches!(
            prewarmed.immediate_visibility(Arc::new(RowAddrMask::from_allowed(frag3)), false, None),
            Some(DocVisibility::All)
        ));

        // 5. Empty partition coverage builds cleanly without panic.
        write_documents(
            store.as_ref(),
            "empty_cov.lance",
            UInt64Array::from(Vec::<u64>::new()),
            UInt32Array::from(Vec::<u32>::new()),
            Some("0"),
        )
        .await;
        let empty = open_documents(store, "empty_cov.lance", &LanceCache::no_cache(), None)
            .await
            .unwrap();
        let mut frag0 = RowAddrTreeMap::new();
        frag0.insert_fragment(0);
        assert!(
            empty
                .visibility(Arc::new(RowAddrMask::from_allowed(frag0)), false)
                .await
                .unwrap()
                .is_all()
        );
    }

    #[tokio::test]
    async fn partition_coverage_physical_cache_weight_and_prewarm_recovery() {
        let (_directory, store, cache) = eviction_test_store();
        let path = "phys_cov.lance";
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));
        // Spread across 64 fragments with sparse offsets so live_row_coverage has
        // substantial non-zero DeepSizeOf weight.
        let mut row_addrs = Vec::with_capacity(64 * 16);
        for frag in 0..64_u32 {
            for i in 0..16_u32 {
                row_addrs.push(addr(frag, i * 3));
            }
        }
        let lengths = vec![1_u32; row_addrs.len()];
        let total = row_addrs.len().to_string();
        write_documents(
            store.as_ref(),
            path,
            UInt64Array::from(row_addrs.clone()),
            UInt32Array::from(lengths),
            Some(&total),
        )
        .await;

        let mapping_id = Uuid::new_v4();
        let docs = PartitionDocuments::from_physical(
            store,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            mapping_id,
            row_addrs.len(),
            0,
            Some(row_addrs.len() as u64),
            false,
            ROW_ID,
            None,
            None,
        );

        let mut all_frags = RowAddrTreeMap::new();
        for frag in 0..64_u32 {
            all_frags.insert_fragment(frag);
        }
        let covering_mask = Arc::new(RowAddrMask::from_allowed(all_frags));

        // 1. Loading the address projection inserts PartitionAddressProjectionKey before
        //    live_row_coverage is populated; lazily computing coverage must re-weigh the
        //    cached entry in `index_cache`.
        let proj = docs.address_projection().await.unwrap();
        let before_deep = docs.current_projection().unwrap().deep_size_of();
        let before_cache_bytes = cache.size_bytes().await;
        drop(proj);

        let vis = docs.visibility(covering_mask.clone(), false).await.unwrap();
        assert!(vis.is_all());
        let after_deep = docs.current_projection().unwrap().deep_size_of();
        let after_cache_bytes = cache.size_bytes().await;
        assert!(
            after_deep > before_deep,
            "DeepSizeOf must grow once live_row_coverage is populated ({before_deep} -> {after_deep})"
        );
        assert_eq!(
            after_cache_bytes - before_cache_bytes,
            after_deep - before_deep,
            "physical cache weight must be updated to include live_row_coverage"
        );

        // 2. After initial prewarm and full cache eviction, a second prewarm() must
        //    repopulate live_row_coverage and restore synchronous DocVisibility::All.
        docs.prewarm().await.unwrap();
        let prewarmed_cache_bytes = cache.size_bytes().await;
        cache.clear().await;
        assert!(docs.current_projection().is_none());
        assert!(
            docs.immediate_visibility(covering_mask.clone(), false, None)
                .is_none()
        );

        docs.prewarm().await.unwrap();
        assert!(
            docs.current_projection()
                .unwrap()
                .live_row_coverage
                .initialized(),
            "post-eviction prewarm() must repopulate live_row_coverage"
        );
        assert!(matches!(
            docs.immediate_visibility(covering_mask.clone(), false, None),
            Some(DocVisibility::All)
        ));
        assert_eq!(cache.size_bytes().await, prewarmed_cache_bytes);

        // 3. If a selective demand query reloads PartitionAddressProjectionKey after
        //    eviction without populating live_row_coverage, a subsequent prewarm() must
        //    heal coverage and update cache weight.
        cache.clear().await;
        let selective = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            row_addrs[0],
        ])));
        let vis = docs.visibility(selective, false).await.unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        drop(vis);
        assert!(
            !docs
                .current_projection()
                .unwrap()
                .live_row_coverage
                .initialized()
        );

        docs.prewarm().await.unwrap();
        assert!(
            docs.current_projection()
                .unwrap()
                .live_row_coverage
                .initialized(),
            "prewarm() must heal missing live_row_coverage on a resident projection"
        );
        assert!(matches!(
            docs.immediate_visibility(covering_mask, false, None),
            Some(DocVisibility::All)
        ));
        assert_eq!(cache.size_bytes().await, prewarmed_cache_bytes);
    }

    #[tokio::test]
    async fn partition_coverage_preserves_bounded_memory_admission() {
        const N: usize = 4096;
        let (_directory, store, _cache) = test_store();
        let row_addrs: Vec<u64> = (0..N as u32)
            .map(|fragment| u64::from(RowAddress::new_from_parts(fragment, 0)))
            .collect();
        write_documents(
            store.as_ref(),
            "coverage_pool.lance",
            UInt64Array::from(row_addrs.clone()),
            UInt32Array::from(vec![1; N]),
            Some("4096"),
        )
        .await;

        let mut allowed = RowAddrTreeMap::new();
        for fragment in 0..N as u32 {
            allowed.insert_fragment(fragment);
        }
        let covering_mask = Arc::new(RowAddrMask::from_allowed(allowed));

        // 1. Finite GreedyMemoryPool sized exactly to the 8N address projection:
        //    visibility_with_projection must NOT allocate unreserved live_row_coverage
        //    and must keep exact DocVisibility::Filtered.
        let docs = open_documents(
            store.clone(),
            "coverage_pool.lance",
            &LanceCache::no_cache(),
            None,
        )
        .await
        .unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * N));
        let (projection, _guard) = docs
            .address_projection_for_search(Some(&pool), None)
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 8 * N);
        let before = projection.projection.deep_size_of();
        let vis = docs
            .visibility_with_projection(
                projection.clone(),
                covering_mask.clone(),
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(
            matches!(vis, DocVisibility::Filtered { .. }),
            "finite-pool query without cached coverage must stay Filtered"
        );
        assert!(vis.selected(DocId::new(0)));
        assert!(vis.selected(DocId::new((N - 1) as u32)));
        assert!(
            projection.projection.live_row_coverage.get().is_none(),
            "finite-pool query must not lazily build unreserved live_row_coverage"
        );
        assert_eq!(projection.projection.deep_size_of(), before);
        assert_eq!(pool.reserved(), 8 * N);
        drop(vis);

        // 2. Bounded FtsSearchMemory on visibility_with_io_stats / immediate_visibility
        //    also skips lazy live_row_coverage allocation and keeps exact filtering.
        let search_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let search_memory = FtsSearchMemory::for_pool(&search_pool).unwrap();
        let immediate =
            docs.immediate_visibility(covering_mask.clone(), false, Some(&search_memory));
        assert!(
            matches!(immediate, Some(DocVisibility::Filtered { .. })),
            "budgeted immediate_visibility must not defer to build unreserved coverage"
        );
        let vis = docs
            .visibility_with_io_stats(covering_mask.clone(), false, Some(&search_memory), None)
            .await
            .unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        assert!(projection.projection.live_row_coverage.get().is_none());
        assert_eq!(projection.projection.deep_size_of(), before);
        drop(vis);
        drop(immediate);
        drop(projection);
        drop(_guard);
        assert_eq!(pool.reserved(), 0);

        // 3. UnboundedMemoryPool (default DataFusion TaskContext) is not budgeted and
        //    still promotes visibility_with_projection to DocVisibility::All.
        let unbounded_pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let (unbounded_proj, _unbounded_guard) = docs
            .address_projection_for_search(Some(&unbounded_pool), None)
            .await
            .unwrap();
        let vis = docs
            .visibility_with_projection(
                unbounded_proj.clone(),
                covering_mask.clone(),
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(
            vis.is_all(),
            "UnboundedMemoryPool must still promote to DocVisibility::All"
        );
        assert!(unbounded_proj.projection.live_row_coverage.get().is_some());

        // 4. Once live_row_coverage is already cached (e.g. via prewarm), even a finite
        //    pool reuses it with zero extra allocation and promotes to DocVisibility::All.
        let before_cached = unbounded_proj.projection.deep_size_of();
        let (budgeted_cached_proj, _cached_guard) = docs
            .address_projection_for_search(Some(&pool), None)
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 8 * N);
        let vis = docs
            .visibility_with_projection(
                budgeted_cached_proj.clone(),
                covering_mask.clone(),
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(
            vis.is_all(),
            "already-cached coverage should promote under a finite pool with zero allocation"
        );
        assert_eq!(
            budgeted_cached_proj.projection.deep_size_of(),
            before_cached
        );
        assert_eq!(pool.reserved(), 8 * N);
        drop(budgeted_cached_proj);
        drop(_cached_guard);
        drop(unbounded_proj);
        drop(_unbounded_guard);
        assert_eq!(pool.reserved(), 0);

        // 5. Admitted PayloadReadBudget store (#13105) suppresses lazy coverage across
        //    all visibility entry points even without passing FtsSearchMemory explicitly.
        let v22_store = LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from(""),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        );
        write_documents(
            &v22_store,
            "coverage_pool.lance",
            UInt64Array::from(row_addrs),
            UInt32Array::from(vec![1; N]),
            Some("4096"),
        )
        .await;
        let admitted_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let admitted_store: Arc<dyn IndexStore> = Arc::new(
            v22_store.with_payload_read_budget(FtsSearchMemory::for_pool(&admitted_pool).unwrap()),
        );
        let admitted_docs = open_documents(
            admitted_store,
            "coverage_pool.lance",
            &LanceCache::no_cache(),
            None,
        )
        .await
        .unwrap();
        let vis = admitted_docs
            .visibility(covering_mask.clone(), false)
            .await
            .unwrap();
        assert!(
            matches!(vis, DocVisibility::Filtered { .. }),
            "PayloadReadBudget store must not lazily allocate unreserved coverage"
        );
        assert!(
            admitted_docs
                .current_projection()
                .unwrap()
                .live_row_coverage
                .get()
                .is_none()
        );
        assert!(matches!(
            admitted_docs.immediate_visibility(covering_mask.clone(), false, None),
            Some(DocVisibility::Filtered { .. })
        ));
        let admitted_proj = admitted_docs.address_projection().await.unwrap();
        let vis = admitted_docs
            .visibility_with_projection(admitted_proj, covering_mask, false, None, None)
            .await
            .unwrap();
        assert!(matches!(vis, DocVisibility::Filtered { .. }));
        assert!(
            admitted_docs
                .current_projection()
                .unwrap()
                .live_row_coverage
                .get()
                .is_none()
        );
    }
}
