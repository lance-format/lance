// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Typed document-side state for partitioned FTS indices.
//!
//! Posting lists use dense, partition-local document identifiers.  This module
//! keeps that identity separate from dataset-version row addresses so scoring
//! never has to infer which value a numeric slot represents.

mod compact;
#[cfg(test)]
mod compact_tests;
mod lookup;

pub(super) use compact::DocLengths;
use compact::{
    COMPACT_MIN_DOCS, CompactRowAddresses, CompactRowAddressesBuilder, DOC_READ_WINDOW_CONCURRENCY,
    DOC_READ_WINDOW_ROWS, DocLengthsBuilder,
};
pub(super) use lookup::AddressDocIdLookup;

use futures::TryStreamExt;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_ids_async};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Weak};

use super::search_memory::{FtsSearchMemory, reserve_bytes};
use arc_swap::ArcSwapWeak;
#[cfg(test)]
use arrow::buffer::ScalarBuffer;
use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array};
use datafusion_execution::memory_pool::MemoryReservation;
use futures::StreamExt;
use lance_core::cache::{CacheKey, CacheLoadOrigin, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_io::storage::Path;
use lance_select::{RowAddrMask, RowAddrSelection};
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use crate::FtsPrewarmDocumentStatus;
use crate::scalar::lance_format::{index_payload_budget, physical_store_identity};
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

    pub(super) fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Immutable corpus statistics for one partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionStats {
    pub(crate) num_docs: usize,
    pub(crate) total_tokens: u64,
}

#[derive(Debug)]
enum CachedRowIdsStoreIdentity {
    Verified {
        store_id: lance_io::storage::PhysicalStoreId,
        index_dir: Box<str>,
    },
    UnverifiedInstance {
        store_data_ptr: usize,
        _guard: Weak<dyn IndexStore>,
    },
}

impl CachedRowIdsStoreIdentity {
    fn from_store(store: &Arc<dyn IndexStore>) -> Self {
        match physical_store_identity(store.as_ref()) {
            Some(identity) => Self::Verified {
                store_id: identity.store_id,
                index_dir: identity.index_dir.into_boxed_str(),
            },
            None => Self::UnverifiedInstance {
                store_data_ptr: Arc::as_ptr(store) as *const () as usize,
                _guard: Arc::downgrade(store),
            },
        }
    }

    fn matches(&self, store: &Arc<dyn IndexStore>) -> bool {
        match self {
            Self::Verified {
                store_id,
                index_dir,
            } => physical_store_identity(store.as_ref()).is_some_and(|other| {
                other.store_id == *store_id && other.index_dir.as_str() == index_dir.as_ref()
            }),
            Self::UnverifiedInstance {
                store_data_ptr,
                _guard,
            } => {
                _guard.strong_count() > 0
                    && (Arc::as_ptr(store) as *const () as usize) == *store_data_ptr
            }
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Verified { index_dir, .. } => index_dir.len(),
            Self::UnverifiedInstance { .. } => 0,
        }
    }
}

/// One partition's immutable `DocId -> row address` column.
///
/// The independently weighed cache entry is the only long-lived owner. The
/// address projection keeps a weak handle and query-local guards upgrade it,
/// so cache eviction releases the column once in-flight queries finish.
#[derive(Debug)]
pub(super) struct CachedDocRowIds {
    pub(crate) row_ids: Arc<CompactRowAddresses>,
    store_identity: CachedRowIdsStoreIdentity,
    pub(crate) source_path: Box<str>,
    pub(crate) identity_column: &'static str,
    pub(crate) persisted_total_tokens: Option<u64>,
}

impl CachedDocRowIds {
    pub(super) fn new(
        row_ids: Arc<CompactRowAddresses>,
        store: &Arc<dyn IndexStore>,
        source_path: &str,
        identity_column: &'static str,
        persisted_total_tokens: Option<u64>,
    ) -> Self {
        Self {
            row_ids,
            store_identity: CachedRowIdsStoreIdentity::from_store(store),
            source_path: source_path.into(),
            identity_column,
            persisted_total_tokens,
        }
    }

    pub(super) fn matches_source(
        &self,
        store: &Arc<dyn IndexStore>,
        source_path: &str,
        identity_column: &'static str,
        num_docs: usize,
        persisted_total_tokens: Option<u64>,
    ) -> bool {
        self.row_ids.len() == num_docs
            && self.store_identity.matches(store)
            && self.source_path.as_ref() == source_path
            && self.identity_column == identity_column
            && self.persisted_total_tokens == persisted_total_tokens
    }

    #[cfg(test)]
    pub(super) fn metadata_heap_bytes(&self) -> usize {
        self.source_path.len() + self.store_identity.heap_bytes()
    }
}

impl DeepSizeOf for CachedDocRowIds {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `Arc<T>::deep_size_of_children` already accounts for `size_of::<T>()`.
        self.row_ids.deep_size_of_children(context)
            + self.source_path.len()
            + self.store_identity.heap_bytes()
    }
}

/// Probe a RAM-only [`DocRowIdsKey`] entry while preserving the caller's
/// `CacheLoadOrigin` and supporting custom backends that leave
/// [`CacheBackend::get_resident`](lance_core::cache::CacheBackend::get_resident)
/// at its default `None`.
async fn probe_resident_doc_row_ids(
    cache: &WeakLanceCache,
    key: &DocRowIdsKey,
) -> Option<Arc<CachedDocRowIds>> {
    if cache.peek_resident_with_key(key).await {
        return cache.get_resident_with_key(key).await;
    }
    if cache.supports_non_promoting_reads() {
        cache.get_without_promotion_with_key(key).await
    } else {
        cache.get_with_key(key).await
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

/// RAM-only cache key for one fixed-stride chunk of a partition's immutable
/// `DocId -> row address` column.
///
/// Reuses [`CachedDocRowIds`] so Moka weighs each cached 256-row chunk at
/// its exact `u64` byte footprint (2 KiB) while coalescing concurrent cold
/// sparse reads via Moka single-flight and serving warm repeats with 0 I/O.
#[derive(Debug, Clone)]
pub(super) struct DocRowIdChunkKey {
    pub(crate) partition_id: u64,
    pub(crate) chunk_idx: u32,
}

impl CacheKey for DocRowIdChunkKey {
    type ValueType = CachedDocRowIds;

    fn key(&self) -> Cow<'_, str> {
        format!("doc-row-ids-chunk-{}-{}", self.partition_id, self.chunk_idx).into()
    }

    fn type_name() -> &'static str {
        "DocRowIdChunk"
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

#[derive(Debug)]
enum AddressValues {
    Shared { len: usize },
    Owned(Arc<CompactRowAddresses>),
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
            // `Arc<T>::deep_size_of_children` already accounts for `size_of::<T>()`.
            Self::Owned(values) => values.deep_size_of_children(context),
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
struct ReverseLookupCacheBinding {
    index_cache: WeakLanceCache,
    mapping_id: Uuid,
    partition_id: u64,
    shared_reverse_lookup: Arc<ArcSwapWeak<AddressDocIdLookup>>,
}

/// A query-scoped projection guard. Shared addresses remain alive only while
/// this guard or their independently weighed cache entry owns the Arrow column.
#[derive(Debug, Clone)]
pub(super) struct ResidentAddressProjection {
    projection: Arc<VersionAddressProjection>,
    addresses: ResidentAddressValues,
    reverse_lookup_cache: Option<ReverseLookupCacheBinding>,
}

#[derive(Debug, Clone)]
enum ResidentAddressValues {
    Shared {
        values: Arc<CompactRowAddresses>,
        /// Shared query memory reservation for an evictable `Shared` address
        /// column. Concurrent readers upgrading `shared_addresses` clone this
        /// handle so the reservation stays charged until the last reader drops.
        _reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    },
    Owned(Arc<CompactRowAddresses>),
}

#[derive(Debug)]
struct SharedAddressReservationEntry {
    array: Weak<CompactRowAddresses>,
    pool_ptr: usize,
    reservation: Weak<datafusion_execution::memory_pool::MemoryReservation>,
}

/// Pool-keyed active query memory reservations for live shared
/// [`CompactRowAddresses`] buffers.
///
/// Serialized by a short-lived mutex so concurrent readers on the SAME
/// `(CompactRowAddresses, MemoryPool)` atomically reuse one reservation without
/// double-charging, while readers on DIFFERENT `MemoryPool`s validate and
/// charge their own pool independently and concurrent buffer rotations remain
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
        values: &Arc<CompactRowAddresses>,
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
        values: &Arc<CompactRowAddresses>,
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
        values: &Arc<CompactRowAddresses>,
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
        values: &Arc<CompactRowAddresses>,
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
        values: &Arc<CompactRowAddresses>,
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
        values: &Arc<CompactRowAddresses>,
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

        let mut live_pos = 0usize;
        projection.compact_addresses().for_each_live_address_while(
            sparse_live.map(|b| b.as_ref()),
            |doc_id, addr| {
                let Ok(live_pos_u32) = u32::try_from(live_pos) else {
                    exceeded_max_runs = true;
                    return false;
                };
                live_pos += 1;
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
            },
        );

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
    fn validate(
        projection: &ResidentAddressProjection,
    ) -> std::result::Result<(), RowAddressProjectionOrderError> {
        let mut previous: Option<(DocId, u64)> = None;
        let mut err: Option<RowAddressProjectionOrderError> = None;
        let live = projection.projection.live_docs.as_deref();
        projection
            .compact_addresses()
            .for_each_live_address_while(live, |doc_id, address| {
                #[cfg(test)]
                projection
                    .projection
                    .ordered_validation_visited_docs
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                let doc_id = DocId::new(doc_id);
                if let Some((previous_doc_id, previous_address)) = previous {
                    if address == previous_address {
                        err = Some(RowAddressProjectionOrderError::Duplicate {
                            first_doc_id: previous_doc_id,
                            duplicate_doc_id: doc_id,
                            address: RowAddress::new_from_u64(address),
                        });
                        return false;
                    }
                    if address < previous_address {
                        err = Some(RowAddressProjectionOrderError::OutOfOrder {
                            previous_doc_id,
                            previous_address: RowAddress::new_from_u64(previous_address),
                            doc_id,
                            address: RowAddress::new_from_u64(address),
                        });
                        return false;
                    }
                }
                previous = Some((doc_id, address));
                true
            });
        match err {
            Some(error) => Err(error),
            None => Ok(()),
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
        addresses: AddressValues::Owned(Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(addresses),
        )))),
        live_docs: None,
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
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

enum RemappedAddressSink {
    Compact(CompactRowAddressesBuilder),
    Raw(Vec<u64>),
}

/// Incremental builder for remapped [`VersionAddressProjection`]s.
///
/// Feeds `prev_addr.saturating_add(1)` (or `0` at slot `0`) into dead slots so
/// uncompacted tombstoned partitions stay [`CompactRowAddresses::SingleRun`]
/// (`0 B`) and compacted offset-shifted partitions stay
/// [`CompactRowAddresses::FragmentOffsets`] (`4 B/doc`). Callers always consult
/// `live_docs` before reading a slot.
struct RemappedProjectionBuilder {
    addresses: RemappedAddressSink,
    live_docs: RoaringBitmap,
    all_live: bool,
    doc_count: usize,
    last_addr: Option<u64>,
}

impl RemappedProjectionBuilder {
    fn new(expected_len: usize, compact: bool) -> Self {
        let addresses = if compact {
            RemappedAddressSink::Compact(CompactRowAddressesBuilder::new(expected_len))
        } else {
            RemappedAddressSink::Raw(Vec::with_capacity(expected_len))
        };
        Self {
            addresses,
            live_docs: RoaringBitmap::new(),
            all_live: true,
            doc_count: 0,
            last_addr: None,
        }
    }

    fn push_mapped(&mut self, mapped: Option<u64>) {
        let doc_id = self.doc_count;
        self.doc_count += 1;
        let stored = match mapped {
            Some(current) => {
                if !self.all_live {
                    let pushed = self.live_docs.try_push(doc_id as u32);
                    debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                }
                self.last_addr = Some(current);
                current
            }
            None => {
                if self.all_live {
                    self.all_live = false;
                    // Completed 65,536-doc prefix chunks will never receive
                    // later `try_push` calls, so a 1-interval run container
                    // stays 4 bytes. Populate the current partial chunk via
                    // `try_push` so `roaring` builds a bounded array/bitmap
                    // container (<= 8 KiB) instead of a run container that
                    // never auto-converts on subsequent pushes.
                    let full_chunks_end = doc_id & !0xFFFF;
                    if full_chunks_end > 0 {
                        self.live_docs.insert_range(0..(full_chunks_end as u32));
                    }
                    for prev in full_chunks_end..doc_id {
                        let pushed = self.live_docs.try_push(prev as u32);
                        debug_assert!(pushed.is_ok(), "doc_id indices are strictly ascending");
                    }
                }
                // Dead slots are never read because callers check `live_docs` first.
                // Continuing `prev + 1` keeps uncompacted tombstoned partitions in
                // `SingleRun` (0 B) and compacted partitions in `FragmentOffsets` (4 B/doc).
                let fill = self.last_addr.map_or(0, |prev| prev.saturating_add(1));
                self.last_addr = Some(fill);
                fill
            }
        };
        match &mut self.addresses {
            RemappedAddressSink::Compact(builder) => builder.push(stored),
            RemappedAddressSink::Raw(vec) => vec.push(stored),
        }
    }

    fn push_sync_slice(&mut self, raw: &[u64], remapper: &dyn RowIdRemapper) {
        for &address in raw {
            self.push_mapped(remapper.remap_row_id(address));
        }
    }

    fn push_sync_compact(&mut self, raw: &CompactRowAddresses, remapper: &dyn RowIdRemapper) {
        raw.for_each_address_while(|_, addr| {
            self.push_mapped(remapper.remap_row_id(addr));
            true
        });
    }

    async fn push_batch_slice(
        &mut self,
        raw: &[u64],
        remapping: &dyn BatchRowIdRemapper,
    ) -> Result<()> {
        for ids in raw.chunks(BATCH_REMAP_CHUNK_SIZE) {
            for address in remap_row_ids_async(remapping, ids).await? {
                self.push_mapped(address);
            }
        }
        Ok(())
    }

    async fn push_batch_compact(
        &mut self,
        raw: &CompactRowAddresses,
        remapping: &dyn BatchRowIdRemapper,
    ) -> Result<()> {
        if let CompactRowAddresses::Raw(arr) = raw {
            return self.push_batch_slice(arr.values(), remapping).await;
        }
        let len = raw.len();
        if len == 0 {
            return Ok(());
        }
        // Any non-Raw compact representation uses at most `5N` backing bytes
        // (`FragmentOffsets`: `4N + 16 * (N/16)`), leaving `>= 3N` bytes unused
        // within the `8N` raw-input allowance of `address_projection_decode_bytes`.
        // Capping the chunk buffer to `<= 3N / 8` u64s keeps
        // `raw.backing_bytes() + chunk_bytes <= 8N` for all `N` without adding
        // unaccounted scratch under cold pooled reservations.
        let chunk_cap = BATCH_REMAP_CHUNK_SIZE.min((len.saturating_mul(3) / 8).max(1));
        let mut chunk = Vec::with_capacity(chunk_cap);
        for start in (0..len).step_by(chunk_cap) {
            let end = (start + chunk_cap).min(len);
            raw.fill_window(start, end, &mut chunk);
            for address in remap_row_ids_async(remapping, &chunk).await? {
                self.push_mapped(address);
            }
        }
        Ok(())
    }

    fn finish(mut self, ordered_validation: Arc<AtomicU8>) -> VersionAddressProjection {
        if self.all_live && self.doc_count > 0 {
            self.live_docs.insert_range(0..=(self.doc_count - 1) as u32);
        }
        let addresses = match self.addresses {
            RemappedAddressSink::Compact(builder) => builder.finish(),
            RemappedAddressSink::Raw(vec) => {
                CompactRowAddresses::from_raw_array(Arc::new(UInt64Array::from(vec)))
            }
        };
        VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(addresses)),
            live_docs: Some(Arc::new(self.live_docs)),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation,
            materialized_candidate_cost: AtomicUsize::new(0),
            #[cfg(test)]
            ordered_validation_visited_docs: AtomicUsize::new(0),
        }
    }
}

impl VersionAddressProjection {
    fn new_shared(len: usize, ordered_validation: Arc<AtomicU8>) -> Self {
        Self {
            addresses: AddressValues::Shared { len },
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation,
            materialized_candidate_cost: AtomicUsize::new(0),
            #[cfg(test)]
            ordered_validation_visited_docs: AtomicUsize::new(0),
        }
    }

    /// Additive sibling of [`Self::try_new`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn try_new_with_remapping(
        raw: &UInt64Array,
        num_docs: usize,
        remapping: &dyn BatchRowIdRemapper,
        compact: bool,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        validate_document_identities(raw, num_docs, path)?;
        let mut builder = RemappedProjectionBuilder::new(raw.len(), compact);
        builder.push_batch_slice(raw.values(), remapping).await?;
        Ok(builder.finish(ordered_validation))
    }

    fn try_new_with_options(
        raw: &UInt64Array,
        expected_num_docs: usize,
        remapper: Option<&dyn RowIdRemapper>,
        compact: bool,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        validate_document_identities(raw, expected_num_docs, path)?;

        let Some(remapper) = remapper else {
            return Ok(Self::new_shared(raw.len(), ordered_validation));
        };

        let mut builder = RemappedProjectionBuilder::new(raw.len(), compact);
        builder.push_sync_slice(raw.values(), remapper);
        Ok(builder.finish(ordered_validation))
    }

    #[cfg(test)]
    fn try_new(
        raw: &UInt64Array,
        expected_num_docs: usize,
        remapper: Option<&dyn RowIdRemapper>,
        path: &str,
        ordered_validation: Arc<AtomicU8>,
    ) -> Result<Self> {
        Self::try_new_with_options(
            raw,
            expected_num_docs,
            remapper,
            expected_num_docs >= COMPACT_MIN_DOCS,
            path,
            ordered_validation,
        )
    }

    async fn try_new_async(
        raw: Arc<UInt64Array>,
        expected_num_docs: usize,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        compact: bool,
        path: String,
        ordered_validation: Arc<AtomicU8>,
        guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    ) -> Result<Self> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        if remapper.is_some() && raw.len() >= CPU_OFFLOAD_MIN_DOCS {
            let (projection, _guard) = spawn_cpu(move || {
                let res = Self::try_new_with_options(
                    raw.as_ref(),
                    expected_num_docs,
                    remapper.as_deref(),
                    compact,
                    &path,
                    ordered_validation,
                );
                drop(raw);
                res.map(|projection| (projection, guard))
            })
            .await?;
            Ok(projection)
        } else {
            Self::try_new_with_options(
                raw.as_ref(),
                expected_num_docs,
                remapper.as_deref(),
                compact,
                &path,
                ordered_validation,
            )
        }
    }

    #[cfg(test)]
    fn resident(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<CompactRowAddresses>>,
    ) -> Option<ResidentAddressProjection> {
        self.resident_with_reservation(shared_addresses, None, None)
    }

    fn resident_with_reservation(
        self: &Arc<Self>,
        shared_addresses: Option<Arc<CompactRowAddresses>>,
        reservation: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        reverse_lookup_cache: Option<ReverseLookupCacheBinding>,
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
                    reverse_lookup_cache,
                })
            }
            AddressValues::Owned(values) => Some(ResidentAddressProjection {
                projection: self.clone(),
                addresses: ResidentAddressValues::Owned(values.clone()),
                reverse_lookup_cache,
            }),
        }
    }
}

impl ResidentAddressProjection {
    fn shared_row_ids(&self) -> Option<Arc<CompactRowAddresses>> {
        match &self.addresses {
            ResidentAddressValues::Shared { values, .. } => Some(Arc::clone(values)),
            ResidentAddressValues::Owned(_) => None,
        }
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
    /// Uses an already-resident [`AddressDocIdLookup`] in O(runs) / O(1) when
    /// available (e.g., after `prewarm()` or a materialized filter), avoiding a
    /// full-column live scan on remapped `FragmentOffsets` or `Raw` projections.
    /// Otherwise scans the live projection because remapping may reorder
    /// addresses; deleted DocId slots never contribute to the hull.
    pub(super) fn live_address_hull(&self) -> Option<(u64, u64)> {
        let cached_lookup = self
            .reverse_lookup_cache
            .as_ref()
            .and_then(|binding| binding.shared_reverse_lookup.load().upgrade())
            .or_else(|| self.projection.doc_ids_by_address.get().cloned());
        if let Some(lookup) = cached_lookup {
            let (lo, hi) = lookup.address_bounds(self);
            return (lo <= hi).then_some((lo, hi));
        }
        let sparse_live = self
            .projection
            .live_docs
            .as_deref()
            .filter(|live| live.len() as usize != self.len());
        self.compact_addresses().live_address_hull(sparse_live)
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

    /// A local posting's cardinality is a row count only if every DocId maps
    /// to a distinct, visible row. Check unit-stride runs without walking the
    /// full address column. Other encodings use the checked per-hit path.
    pub(super) fn covers_distinct_rows(
        &self,
        physical_rows: &std::collections::HashMap<u32, usize>,
    ) -> bool {
        if self.projection.live_docs.is_some() {
            return false;
        }
        let mut previous = None;
        let mut check = |first: u64, len: usize| {
            let Some(last) = len.checked_sub(1).and_then(|n| first.checked_add(n as u64)) else {
                return false;
            };
            let end = RowAddress::from(last);
            if previous.is_some_and(|prev| prev >= first)
                || RowAddress::from(first).fragment_id() != end.fragment_id()
                || physical_rows
                    .get(&end.fragment_id())
                    .is_none_or(|rows| end.row_offset() as usize >= *rows)
            {
                return false;
            }
            previous = Some(last);
            true
        };
        match self.compact_addresses() {
            CompactRowAddresses::SingleRun { base, len } => check(*base, *len),
            CompactRowAddresses::ContiguousRuns { runs, .. } => runs
                .iter()
                .all(|run| check(run.addr_start, run.doc_len as usize)),
            _ => false,
        }
    }

    #[inline]
    fn compact_addresses(&self) -> &CompactRowAddresses {
        match &self.addresses {
            ResidentAddressValues::Shared { values, .. } | ResidentAddressValues::Owned(values) => {
                values.as_ref()
            }
        }
    }

    #[inline]
    fn stored_address(&self, index: usize) -> u64 {
        self.compact_addresses().value(index)
    }

    #[inline]
    pub(super) fn stored_address_with_hint(&self, index: usize, run_hint: &mut usize) -> u64 {
        self.compact_addresses().value_with_hint(index, run_hint)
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

    #[inline]
    pub(super) fn address_with_hint(&self, doc_id: DocId, run_hint: &mut usize) -> Option<u64> {
        if self
            .projection
            .live_docs
            .as_ref()
            .is_some_and(|live| !live.contains(doc_id.get()))
        {
            None
        } else {
            Some(self.stored_address_with_hint(doc_id.as_usize(), run_hint))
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
            let mut run_hint = 0usize;
            for index in 0..self.len() {
                let doc_id = DocId::new(index as u32);
                if let Some(address) = self.address_with_hint(doc_id, &mut run_hint)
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
            DocVisibility::All => {
                if self.projection.live_docs.is_none() {
                    match self.compact_addresses() {
                        CompactRowAddresses::Empty => return,
                        CompactRowAddresses::SingleRun { len, base } => {
                            let lo = RowAddress::from(*base).fragment_id();
                            let hi = RowAddress::from(*base + (*len - 1) as u64).fragment_id();
                            fragments.insert_range(lo..=hi);
                            return;
                        }
                        CompactRowAddresses::ContiguousRuns { runs, .. } => {
                            for run in runs.iter() {
                                let lo = RowAddress::from(run.addr_start).fragment_id();
                                let hi =
                                    RowAddress::from(run.addr_start + u64::from(run.doc_len - 1))
                                        .fragment_id();
                                fragments.insert_range(lo..=hi);
                            }
                            return;
                        }
                        CompactRowAddresses::FragmentOffsets { spans, .. } => {
                            for span in spans.iter() {
                                fragments.insert(span.fragment_id);
                            }
                            return;
                        }
                        CompactRowAddresses::Raw(_) => {}
                    }
                }
                self.extend_fragments_where(fragments, |_| true);
            }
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
        let live = self.projection.live_docs.as_deref();
        self.compact_addresses()
            .for_each_live_address_while(live, |_, address| {
                let fragment = RowAddress::from(address).fragment_id();
                if !fragments.contains(fragment) && visible(address) {
                    fragments.insert(fragment);
                }
                true
            });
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
        if let Some(binding) = &self.reverse_lookup_cache {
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

    #[inline]
    pub(crate) fn selected_with_hint(&self, doc_id: DocId, run_hint: &mut usize) -> bool {
        match self {
            Self::All => true,
            Self::Selected(selected) => selected.contains(doc_id.get()),
            Self::Filtered { projection, mask } => projection
                .address_with_hint(doc_id, run_hint)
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
    pub(super) shared_addresses: Arc<ArcSwapWeak<CompactRowAddresses>>,
    pub(super) shared_address_reservations: Arc<SharedAddressReservationTable>,
    pub(super) ordered_validation: Arc<AtomicU8>,
    pub(super) prewarm_complete: Arc<OnceCell<()>>,
}

impl DeepSizeOf for PartitionDocumentsSharedState {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        std::mem::size_of::<ArcSwapWeak<DocLengths>>()
            + std::mem::size_of::<ArcSwapWeak<VersionAddressProjection>>()
            + std::mem::size_of::<ArcSwapWeak<AddressDocIdLookup>>()
            + std::mem::size_of::<ArcSwapWeak<CompactRowAddresses>>()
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
    shared_addresses: Arc<ArcSwapWeak<CompactRowAddresses>>,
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
    #[cfg(test)]
    #[inline]
    pub(crate) fn row_address(&self, doc_id: u32) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.row_id(doc_id),
            AddressKeyedSource::Modern { projection, .. } => projection
                .address(DocId::new(doc_id))
                .unwrap_or(RowAddress::TOMBSTONE_ROW),
        }
    }

    /// Look up the row address for `doc_id` with a caller-maintained run hint
    /// for O(1) amortized sequential / posting-list scans.
    #[inline]
    pub(crate) fn row_address_with_hint(&self, doc_id: u32, run_hint: &mut usize) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.row_id(doc_id),
            AddressKeyedSource::Modern { projection, .. } => projection
                .address_with_hint(DocId::new(doc_id), run_hint)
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
            } => Some(doc_ids_by_address.address_bounds(projection)),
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
        let mut hint = 0usize;
        self.doc_length_at_with_hint(address, &mut hint)
    }

    /// Look up the total row length at `address` using a caller-maintained run
    /// hint for O(1) amortized ascending row-address scans (e.g., MAXSCORE).
    #[inline]
    pub(crate) fn doc_length_at_with_hint(&self, address: u64, run_hint: &mut usize) -> u64 {
        match &self.0 {
            AddressKeyedSource::Legacy(docs) => docs.doc_length_by_row_id(address),
            AddressKeyedSource::Modern {
                projection,
                doc_ids_by_address,
                lengths,
                ..
            } => {
                let mut sum = 0u64;
                doc_ids_by_address.for_each_doc_id_at_with_hint(
                    projection,
                    address,
                    run_hint,
                    |doc_id| {
                        sum += u64::from(lengths.exact(DocId::new(doc_id)));
                    },
                );
                sum
            }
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
            } => Some(doc_ids_by_address.doc_ids_at(projection, address)),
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
                doc_ids_by_address.num_distinct_rows(projection)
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

    fn matches_cached_row_ids(&self, cached: &CachedDocRowIds) -> bool {
        cached.matches_source(
            &self.store,
            &self.path,
            self.identity_column,
            self.num_docs,
            self.persisted_total_tokens,
        )
    }

    fn new_cached_row_ids(&self, row_ids: Arc<CompactRowAddresses>) -> CachedDocRowIds {
        CachedDocRowIds::new(
            row_ids,
            &self.store,
            &self.path,
            self.identity_column,
            self.persisted_total_tokens,
        )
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
        if !self.is_remapped()
            && self.shared_addresses.load().strong_count() == 0
            && let Some(row_ids) = self
                .index_cache
                .try_get_immediate_with_key(&DocRowIdsKey {
                    partition_id: self.partition_id,
                })
                .filter(|cached| self.matches_cached_row_ids(cached))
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
        if !self.is_remapped() && self.shared_addresses.load().strong_count() == 0 {
            let key = DocRowIdsKey {
                partition_id: self.partition_id,
            };
            let hit = self
                .index_cache
                .try_get_immediate_with_key(&key)
                .or(self.index_cache.get_resident_with_key(&key).await)
                .filter(|cached| self.matches_cached_row_ids(cached));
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

    #[inline]
    pub(in crate::scalar::inverted) fn is_remapped(&self) -> bool {
        self.remapper.is_some() || self.batch_remapper.is_some()
    }

    #[inline]
    fn should_compact(&self, has_pool_reservation: bool) -> bool {
        self.num_docs >= COMPACT_MIN_DOCS
            && !has_pool_reservation
            && index_payload_budget(self.store.as_ref()).is_none()
    }

    #[inline]
    fn should_window_read(&self, has_pool_reservation: bool) -> bool {
        self.should_window_read_with(has_pool_reservation, DOC_READ_WINDOW_ROWS)
    }

    #[inline]
    fn should_window_read_with(&self, has_pool_reservation: bool, window_rows: usize) -> bool {
        self.num_docs > window_rows
            && !has_pool_reservation
            && index_payload_budget(self.store.as_ref()).is_none()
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

    fn reverse_lookup_cache_binding(&self) -> Option<ReverseLookupCacheBinding> {
        self.use_physical_cache.then(|| ReverseLookupCacheBinding {
            index_cache: self.index_cache.clone(),
            mapping_id: self.mapping_id,
            partition_id: self.partition_id,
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
                let window = row_ids.slice_u64_window(start, len);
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
    pub(crate) fn address_buffer_handle(&self) -> Weak<CompactRowAddresses> {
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
                                Some(actual) if self.matches_cached_row_ids(&actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                _ => false,
                            }
                        } else if self.shared_addresses.load().strong_count() > 0 {
                            match fetch_active_warm_ram_entry(&self.index_cache, &row_ids_key).await
                            {
                                Some(actual) if self.matches_cached_row_ids(&actual) => {
                                    self.shared_addresses.store(Arc::downgrade(&actual.row_ids));
                                    true
                                }
                                _ => false,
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

    async fn row_ids_column_with_cache_and_reservation_and_reader(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        existing_reader: Option<Arc<dyn IndexReader>>,
    ) -> Result<(
        Arc<CompactRowAddresses>,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let store = self.store.clone();
        let path = self.path.clone();
        let num_docs = self.num_docs;
        let identity = self.identity_column;
        let persisted_total_tokens = self.persisted_total_tokens;
        let has_pool_reservation = pool_reservation.is_some();
        let compact = self.should_compact(has_pool_reservation);
        let windowed = self.should_window_read(has_pool_reservation);
        let io_stats_for_fallback = io_stats.clone();
        let cached = index_cache
            .get_or_insert_with_key(
                DocRowIdsKey {
                    partition_id: self.partition_id,
                },
                || async move {
                    let reader = match existing_reader {
                        Some(reader) => reader,
                        None => match io_stats {
                            Some(stats) => {
                                store.open_index_file_with_io_stats(&path, stats).await?
                            }
                            None => store.open_index_file(&path).await?,
                        },
                    };
                    if windowed {
                        let mut builder = CompactRowAddressesBuilder::new(num_docs);
                        let mut stream = open_bounded_doc_stream(
                            reader,
                            num_docs,
                            &[identity],
                            DOC_U64_WINDOW_ROWS,
                        )?;
                        let mut seen_rows = 0usize;
                        while let Some(batch) = stream.try_next().await? {
                            let rows = batch.num_rows();
                            if rows == 0 {
                                continue;
                            }
                            if seen_rows.saturating_add(rows) > num_docs {
                                return Err(corrupt_docs(
                                    &path,
                                    format!("{identity} stream exceeded {num_docs} rows"),
                                ));
                            }
                            let row_ids = required_u64_column(&batch, identity, &path)?;
                            validate_document_identities(row_ids, rows, &path)?;
                            builder.push_slice(row_ids.values());
                            seen_rows += rows;
                        }
                        if seen_rows != num_docs {
                            return Err(corrupt_docs(
                                &path,
                                format!("{identity} stream returned {seen_rows} rows, expected {num_docs}"),
                            ));
                        }
                        Ok(CachedDocRowIds::new(
                            Arc::new(builder.finish()),
                            &store,
                            &path,
                            identity,
                            persisted_total_tokens,
                        ))
                    } else {
                        let batch = reader.read_range(0..num_docs, Some(&[identity])).await?;
                        let row_ids = required_u64_column(&batch, identity, &path)?;
                        validate_document_identities(row_ids, num_docs, &path)?;
                        let row_ids = Arc::new(row_ids.clone());
                        let compact_ids = if compact {
                            CompactRowAddresses::from_array_compact(row_ids)
                        } else {
                            CompactRowAddresses::from_raw_array(row_ids)
                        };
                        Ok(CachedDocRowIds::new(
                            Arc::new(compact_ids),
                            &store,
                            &path,
                            identity,
                            persisted_total_tokens,
                        ))
                    }
                },
            )
            .await?;
        let row_ids = if self.matches_cached_row_ids(&cached) {
            cached.row_ids.clone()
        } else {
            // Unprefixed cache held another file under this partition ID; read
            // our own column directly rather than returning mismatched addresses.
            let reader = self.reader_with_io_stats(io_stats_for_fallback).await?;
            if windowed {
                let mut builder = CompactRowAddressesBuilder::new(self.num_docs);
                let mut stream = open_bounded_doc_stream(
                    reader,
                    self.num_docs,
                    &[identity],
                    DOC_U64_WINDOW_ROWS,
                )?;
                let mut seen_rows = 0usize;
                while let Some(batch) = stream.try_next().await? {
                    let rows = batch.num_rows();
                    if rows == 0 {
                        continue;
                    }
                    if seen_rows.saturating_add(rows) > self.num_docs {
                        return Err(corrupt_docs(
                            &self.path,
                            format!("{identity} stream exceeded {} rows", self.num_docs),
                        ));
                    }
                    let row_ids = required_u64_column(&batch, identity, &self.path)?;
                    validate_document_identities(row_ids, rows, &self.path)?;
                    builder.push_slice(row_ids.values());
                    seen_rows += rows;
                }
                if seen_rows != self.num_docs {
                    return Err(corrupt_docs(
                        &self.path,
                        format!(
                            "{identity} stream returned {seen_rows} rows, expected {}",
                            self.num_docs
                        ),
                    ));
                }
                Arc::new(builder.finish())
            } else {
                let batch = reader
                    .read_range(0..self.num_docs, Some(&[identity]))
                    .await?;
                let row_ids = required_u64_column(&batch, identity, &self.path)?;
                validate_document_identities(row_ids, self.num_docs, &self.path)?;
                let row_ids = Arc::new(row_ids.clone());
                Arc::new(if compact {
                    CompactRowAddresses::from_array_compact(row_ids)
                } else {
                    CompactRowAddresses::from_raw_array(row_ids)
                })
            }
        };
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
        if self.should_compact(false) {
            return DocLengths::try_new_compact(
                column.values(),
                self.num_docs,
                self.persisted_total_tokens,
                self.quantized_scoring,
                &self.path,
            );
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

    async fn read_lengths_from_reader(
        &self,
        reader: Arc<dyn IndexReader>,
        window_rows: usize,
    ) -> Result<DocLengths> {
        if self.should_window_read_with(false, window_rows) {
            let mut builder = DocLengthsBuilder::new(self.num_docs, self.quantized_scoring);
            let mut stream =
                open_bounded_doc_stream(reader, self.num_docs, &[NUM_TOKEN_COL], window_rows)?;
            let mut seen_rows = 0usize;
            while let Some(batch) = stream.try_next().await? {
                let rows = batch.num_rows();
                if rows == 0 {
                    continue;
                }
                if seen_rows.saturating_add(rows) > self.num_docs {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("{NUM_TOKEN_COL} stream exceeded {} rows", self.num_docs),
                    ));
                }
                let column = required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                if column.null_count() != 0 {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("{NUM_TOKEN_COL} contains null values"),
                    ));
                }
                if column.len() != rows {
                    return Err(corrupt_docs(
                        &self.path,
                        format!(
                            "{NUM_TOKEN_COL} returned {} rows for batch of {rows}",
                            column.len()
                        ),
                    ));
                }
                builder.push_slice(column.values(), &self.path)?;
                seen_rows += rows;
            }
            if seen_rows != self.num_docs {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "{NUM_TOKEN_COL} stream returned {seen_rows} rows, expected {}",
                        self.num_docs
                    ),
                ));
            }
            return builder.finish(self.persisted_total_tokens, &self.path);
        }
        let batch = reader
            .read_range(0..self.num_docs, Some(&[NUM_TOKEN_COL]))
            .await?;
        self.lengths_from_batch(&batch)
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
        self.lengths_with_cache_and_window(index_cache, io_stats, DOC_DEMAND_U32_WINDOW_ROWS)
            .await
    }

    async fn lengths_with_cache_and_window(
        &self,
        index_cache: &WeakLanceCache,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        window_rows: usize,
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
                    self.read_lengths_from_reader(reader, window_rows).await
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
                self.read_lengths_from_reader(reader, window_rows)
                    .await
                    .map(Arc::new)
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
            self.reverse_lookup_cache_binding(),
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
            AddressValues::Owned(_) => projection.resident_with_reservation(None, None, None)?,
            AddressValues::Shared { .. } => {
                let values = self.shared_addresses.load().upgrade()?;
                projection.resident_with_reservation(Some(values), None, None)?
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
    pub(in crate::scalar::inverted) fn acquire_resident_address_projection(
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
        match &projection.addresses {
            AddressValues::Owned(_) => Ok(projection
                .resident_with_reservation(None, None, self.reverse_lookup_cache_binding())
                .map(|proj| (proj, None))),
            AddressValues::Shared { .. } => {
                let Some(values) = self.shared_addresses.load().upgrade() else {
                    return Ok(None);
                };
                let reservation = match memory_pool {
                    Some(pool) => Some(self.shared_address_reservations.get_or_reserve(
                        &values,
                        pool,
                        values.backing_bytes(),
                    )?),
                    None => self.shared_address_reservations.any_live(&values),
                };
                Ok(projection
                    .resident_with_reservation(
                        Some(values),
                        reservation.clone(),
                        self.reverse_lookup_cache_binding(),
                    )
                    .map(|proj| (proj, reservation)))
            }
        }
    }

    #[cfg(test)]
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
        self.address_projection_for_search_with_reader(memory_pool, io_stats, None)
            .await
    }

    async fn address_projection_for_search_with_reader(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        existing_reader: Option<Arc<dyn IndexReader>>,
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
        self.address_projection_with_cache_and_reservation_with_options(
            &self.index_cache,
            memory_pool.zip(reservation),
            io_stats,
            None,
            existing_reader,
        )
        .await
    }

    #[cfg(test)]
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
        self.address_projection_with_cache_and_pinned_raw(index_cache, None)
            .await
    }

    async fn address_projection_with_cache_and_pinned_raw(
        &self,
        index_cache: &WeakLanceCache,
        pinned_raw: Option<Arc<CompactRowAddresses>>,
    ) -> Result<ResidentAddressProjection> {
        self.address_projection_with_cache_and_reservation_with_options(
            index_cache,
            None,
            None,
            pinned_raw,
            None,
        )
        .await
        .map(|(proj, _)| proj)
    }

    /// Build a remapped [`VersionAddressProjection`] directly without inserting
    /// `DocRowIdsKey` into `index_cache` or storing `self.shared_addresses`.
    ///
    /// Consumes a caller-pinned verified [`CompactRowAddresses`] when supplied;
    /// otherwise probes `DocRowIdsKey` (verifying source identity) so an
    /// already-resident raw column belonging to an unremapped mapping is reused
    /// with 0 I/O and preserved.
    async fn build_remapped_projection(
        &self,
        index_cache: &WeakLanceCache,
        has_pool_reservation: bool,
        remap_guard: Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
        pinned_raw: Option<Arc<CompactRowAddresses>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<VersionAddressProjection> {
        const CPU_OFFLOAD_MIN_DOCS: usize = 16_384;
        let compact = self.should_compact(has_pool_reservation);
        let windowed = self.should_window_read(has_pool_reservation);
        let ordered_validation = Arc::clone(&self.ordered_validation);

        let existing_raw = match pinned_raw {
            Some(raw) => Some(raw),
            None if index_cache.is_enabled() => probe_resident_doc_row_ids(
                index_cache,
                &DocRowIdsKey {
                    partition_id: self.partition_id,
                },
            )
            .await
            .filter(|cached| self.matches_cached_row_ids(cached))
            .map(|cached| cached.row_ids.clone()),
            None => None,
        };

        if let Some(existing_raw) = existing_raw {
            if let Some(remapping) = &self.batch_remapper {
                let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
                builder
                    .push_batch_compact(existing_raw.as_ref(), remapping.as_ref())
                    .await?;
                return Ok(builder.finish(ordered_validation));
            }
            if let Some(remapper) = self.remapper.clone() {
                if existing_raw.len() >= CPU_OFFLOAD_MIN_DOCS {
                    let num_docs = self.num_docs;
                    let (projection, _guard) = spawn_cpu(move || {
                        let mut builder = RemappedProjectionBuilder::new(num_docs, compact);
                        builder.push_sync_compact(existing_raw.as_ref(), remapper.as_ref());
                        drop(existing_raw);
                        Result::Ok((builder.finish(ordered_validation), remap_guard))
                    })
                    .await?;
                    return Ok(projection);
                }
                let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
                builder.push_sync_compact(existing_raw.as_ref(), remapper.as_ref());
                return Ok(builder.finish(ordered_validation));
            }
        }

        let reader = self.reader_with_io_stats(io_stats).await?;
        let identity = self.identity_column;
        if windowed {
            let mut builder = RemappedProjectionBuilder::new(self.num_docs, compact);
            let mut stream =
                open_bounded_doc_stream(reader, self.num_docs, &[identity], DOC_U64_WINDOW_ROWS)?;
            let mut seen_rows = 0usize;
            while let Some(batch) = stream.try_next().await? {
                let rows = batch.num_rows();
                if rows == 0 {
                    continue;
                }
                if seen_rows.saturating_add(rows) > self.num_docs {
                    return Err(corrupt_docs(
                        &self.path,
                        format!("{identity} stream exceeded {} rows", self.num_docs),
                    ));
                }
                let row_ids = required_u64_column(&batch, identity, &self.path)?;
                validate_document_identities(row_ids, rows, &self.path)?;
                if let Some(remapping) = &self.batch_remapper {
                    builder
                        .push_batch_slice(row_ids.values(), remapping.as_ref())
                        .await?;
                } else if let Some(remapper) = self.remapper.clone() {
                    let raw_window = Arc::new(row_ids.clone());
                    let guard = remap_guard.clone();
                    builder = spawn_cpu(move || {
                        let _guard = guard;
                        builder.push_sync_slice(raw_window.values(), remapper.as_ref());
                        drop(raw_window);
                        Result::Ok(builder)
                    })
                    .await?;
                }
                seen_rows += rows;
            }
            if seen_rows != self.num_docs {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "{identity} stream returned {seen_rows} rows, expected {}",
                        self.num_docs
                    ),
                ));
            }
            return Ok(builder.finish(ordered_validation));
        }

        let batch = reader
            .read_range(0..self.num_docs, Some(&[identity]))
            .await?;
        let row_ids = required_u64_column(&batch, identity, &self.path)?;
        validate_document_identities(row_ids, self.num_docs, &self.path)?;
        if let Some(remapping) = &self.batch_remapper {
            VersionAddressProjection::try_new_with_remapping(
                row_ids,
                self.num_docs,
                remapping.as_ref(),
                compact,
                &self.path,
                ordered_validation,
            )
            .await
        } else {
            VersionAddressProjection::try_new_async(
                Arc::new(row_ids.clone()),
                self.num_docs,
                self.remapper.clone(),
                compact,
                self.path.clone(),
                ordered_validation,
                remap_guard,
            )
            .await
        }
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
        self.address_projection_with_cache_and_reservation_with_options(
            index_cache,
            pool_reservation,
            io_stats,
            None,
            None,
        )
        .await
    }

    async fn address_projection_with_cache_and_reservation_with_options(
        &self,
        index_cache: &WeakLanceCache,
        pool_reservation: Option<(
            &Arc<dyn datafusion_execution::memory_pool::MemoryPool>,
            Arc<datafusion_execution::memory_pool::MemoryReservation>,
        )>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        pinned_raw: Option<Arc<CompactRowAddresses>>,
        existing_reader: Option<Arc<dyn IndexReader>>,
    ) -> Result<(
        ResidentAddressProjection,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        let cache_backed = self.use_physical_cache && index_cache.is_enabled();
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
                        self.reverse_lookup_cache_binding(),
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
                            self.reverse_lookup_cache_binding(),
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

        if self.is_remapped() {
            let has_pool_reservation = pool_reservation.is_some();
            let remap_guard = pool_reservation.map(|(_, res)| res);
            let projection = if cache_backed {
                if let Some(existing) = self.shared_projection.load().upgrade() {
                    existing
                } else {
                    let key = PartitionAddressProjectionKey {
                        mapping_id: self.mapping_id,
                        partition_id: self.partition_id,
                    };
                    if let Some(local_proj) = self.projection.get() {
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
                        let cached = index_cache
                            .get_or_insert_with_key(key, || {
                                self.build_remapped_projection(
                                    index_cache,
                                    has_pool_reservation,
                                    remap_guard.clone(),
                                    pinned_raw,
                                    io_stats,
                                )
                            })
                            .await?;
                        self.shared_projection.store(Arc::downgrade(&cached));
                        cached
                    }
                }
            } else if let Some(existing) = self.projection.get() {
                existing.clone()
            } else {
                self.projection
                    .get_or_try_init(|| async {
                        self.build_remapped_projection(
                            index_cache,
                            has_pool_reservation,
                            remap_guard.clone(),
                            pinned_raw,
                            io_stats,
                        )
                        .await
                        .map(Arc::new)
                    })
                    .await
                    .cloned()?
            };
            let resident = projection
                .resident_with_reservation(None, None, self.reverse_lookup_cache_binding())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "remapped address projection for {} could not bind its owned column",
                        self.path
                    ))
                })?;
            return Ok((resident, None));
        }

        let (row_ids, chosen_reservation) = match pinned_raw {
            Some(row_ids) => {
                let row_ids_key = DocRowIdsKey {
                    partition_id: self.partition_id,
                };
                if index_cache.is_enabled()
                    && probe_resident_doc_row_ids(index_cache, &row_ids_key)
                        .await
                        .filter(|cached| self.matches_cached_row_ids(cached))
                        .is_none()
                {
                    index_cache
                        .insert_with_key(
                            &row_ids_key,
                            Arc::new(self.new_cached_row_ids(row_ids.clone())),
                        )
                        .await;
                }
                let chosen = pool_reservation.map(|(pool, reservation)| {
                    self.shared_address_reservations
                        .reuse_or_register(&row_ids, pool, reservation)
                });
                self.shared_addresses.store(Arc::downgrade(&row_ids));
                (row_ids, chosen)
            }
            None => {
                self.row_ids_column_with_cache_and_reservation_and_reader(
                    index_cache,
                    pool_reservation,
                    io_stats,
                    existing_reader,
                )
                .await?
            }
        };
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
                    let num_docs = self.num_docs;
                    let cached = index_cache
                        .get_or_insert_with_key(key, || async move {
                            Ok(VersionAddressProjection::new_shared(
                                num_docs,
                                ordered_validation,
                            ))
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
            let num_docs = self.num_docs;
            self.projection
                .get_or_try_init(|| async move {
                    Ok::<_, Error>(Arc::new(VersionAddressProjection::new_shared(
                        num_docs,
                        ordered_validation,
                    )))
                })
                .await
                .cloned()?
        };
        // A shared raw/compact column stays pinned by readers.
        let shared_reservation = match &projection.addresses {
            AddressValues::Shared { .. } => chosen_reservation,
            AddressValues::Owned(_) => None,
        };
        let resident = projection
            .resident_with_reservation(
                Some(row_ids),
                shared_reservation.clone(),
                self.reverse_lookup_cache_binding(),
            )
            .ok_or_else(|| {
                Error::internal(format!(
                    "address projection for {} could not bind its cache-managed ROW_ID column",
                    self.path
                ))
            })?;
        Ok((resident, shared_reservation))
    }

    #[cfg(test)]
    pub(crate) async fn visibility(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
    ) -> Result<DocVisibility> {
        self.visibility_with_io_stats(mask, materialize_selected, None)
            .await
    }

    pub(crate) async fn visibility_with_io_stats(
        &self,
        mask: Arc<RowAddrMask>,
        materialize_selected: bool,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<DocVisibility> {
        if let Some(visibility) = self.immediate_visibility(mask.clone(), materialize_selected) {
            return Ok(visibility);
        }

        let (projection, _) = self
            .address_projection_with_cache_and_reservation(&self.index_cache, None, io_stats)
            .await?;
        if mask.is_select_all() {
            return Ok(DocVisibility::Selected(projection.live_doc_ids()));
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
        if mask.is_select_all() {
            return if self.remapper.is_none() && self.batch_remapper.is_none() {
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
    ) -> Option<DocVisibility> {
        if mask.max_len() == Some(0) {
            return Some(DocVisibility::Selected(Arc::new(RoaringBitmap::new())));
        }
        if mask.is_select_all() && self.remapper.is_none() && self.batch_remapper.is_none() {
            return Some(DocVisibility::All);
        }

        if !mask.is_select_all() && materialize_selected {
            return None;
        }
        let projection = self.resident_address_projection()?;
        if mask.is_select_all() {
            Some(DocVisibility::Selected(projection.live_doc_ids()))
        } else {
            Some(DocVisibility::Filtered { projection, mask })
        }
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
        self.resolve_addresses_with_pool_and_io_stats(doc_ids, None, io_stats)
            .await
    }

    /// Resolve final global top-k DocIds to current row addresses, charging
    /// sparse scratch and cold chunk/range decode buffers to `memory_pool` and
    /// attributing any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_addresses_with_pool_and_io_stats(
        &self,
        doc_ids: &[DocId],
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u64>> {
        self.resolve_addresses_impl(doc_ids, memory_pool, io_stats, false)
            .await
    }

    pub(super) async fn large_cold_address_column(&self) -> bool {
        self.len() > Self::SPARSE_ADDRESS_MIN_PARTITION_DOCS
            && self.shared_addresses.load().strong_count() == 0
            && !self.has_matching_cached_row_ids().await
    }

    async fn has_matching_cached_row_ids(&self) -> bool {
        self.index_cache
            .get_with_key(&DocRowIdsKey {
                partition_id: self.partition_id,
            })
            .await
            .is_some_and(|cached| self.matches_cached_row_ids(&cached))
    }

    async fn row_ids_column_for_search(
        &self,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(
        Arc<CompactRowAddresses>,
        Option<Arc<datafusion_execution::memory_pool::MemoryReservation>>,
    )> {
        if let Some(values) = self.shared_addresses.load().upgrade() {
            let reservation = match memory_pool {
                Some(pool) => Some(self.shared_address_reservations.get_or_reserve(
                    &values,
                    pool,
                    values.backing_bytes(),
                )?),
                None => self.shared_address_reservations.any_live(&values),
            };
            return Ok((values, reservation));
        }
        let bytes = self.address_projection_decode_bytes();
        let reservation = if bytes > 0
            && let Some(pool) = memory_pool
        {
            let reservation =
                datafusion_execution::memory_pool::MemoryConsumer::new("FtsFinalAddressResolution")
                    .register(pool);
            reserve_bytes(Some(&reservation), bytes)?;
            Some(Arc::new(reservation))
        } else {
            None
        };
        self.row_ids_column_with_cache_and_reservation_and_reader(
            &self.index_cache,
            memory_pool.zip(reservation),
            io_stats,
            None,
        )
        .await
    }

    async fn resolve_addresses_impl(
        &self,
        doc_ids: &[DocId],
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        populate_projection: bool,
    ) -> Result<Vec<u64>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_doc_ids(doc_ids)?;
        let mut resident_budget_refused = false;
        match self.acquire_resident_address_projection(memory_pool) {
            Ok(Some((projection, _reservation))) => {
                return self.resolve_projected_addresses(&projection, doc_ids);
            }
            Ok(None) => {}
            Err(err) if super::search_memory::FtsSearchMemory::is_budget_error(&err) => {
                if self.is_remapped() {
                    return Err(err);
                }
                // Tight finite caller pool refused the resident projection;
                // fall through to budgeted sparse reads without bypassing the
                // caller's pool limit.
                resident_budget_refused = true;
            }
            Err(err) => return Err(err),
        }
        if self.is_remapped() {
            let (projection, _) = self
                .address_projection_for_search(memory_pool, io_stats)
                .await?;
            return self.resolve_projected_addresses(&projection, doc_ids);
        }

        // Only use sparse chunk-cached / range reads for genuinely large cold
        // partitions (>2 MiB `_rowaddr` column) that are not already in cache
        // for this exact index source. Smaller winning partitions (and dense
        // candidate sets) load through the pool-admitted full-column path
        // (initializing `VersionAddressProjection` when `populate_projection`
        // is true, or caching `DocRowIdsKey` alone for Attempt-1 final address
        // resolution), falling back cleanly to budgeted sparse reads on finite
        // pool refusal or eviction races.
        let is_large_cold = !resident_budget_refused && self.large_cold_address_column().await;

        if !resident_budget_refused
            && (!is_large_cold || !self.prefer_sparse_document_read(doc_ids.len()))
        {
            if populate_projection {
                match self
                    .address_projection_for_search(memory_pool, io_stats.clone())
                    .await
                {
                    Ok((projection, _reservation)) => {
                        return self.resolve_projected_addresses(&projection, doc_ids);
                    }
                    Err(err) if super::search_memory::FtsSearchMemory::is_budget_error(&err) => {
                        return self
                            .resolve_sparse_row_ids_with_cache(
                                doc_ids,
                                memory_pool,
                                io_stats,
                                false,
                            )
                            .await;
                    }
                    Err(err) => return Err(err),
                }
            }
            match self
                .row_ids_column_for_search(memory_pool, io_stats.clone())
                .await
            {
                Ok((row_ids, _reservation)) => {
                    return Ok(doc_ids
                        .iter()
                        .map(|doc_id| row_ids.value(doc_id.as_usize()))
                        .collect());
                }
                Err(err) if super::search_memory::FtsSearchMemory::is_budget_error(&err) => {
                    return self
                        .resolve_sparse_row_ids_with_cache(doc_ids, memory_pool, io_stats, false)
                        .await;
                }
                Err(err) => return Err(err),
            }
        }

        self.resolve_sparse_row_ids_with_cache(
            doc_ids,
            memory_pool,
            io_stats,
            populate_projection && is_large_cold,
        )
        .await
    }

    /// Minimum partition document count (>2 MiB `_rowaddr` column) before
    /// cold address resolution uses sparse reads instead of loading
    /// the full resident column once.
    const SPARSE_ADDRESS_MIN_PARTITION_DOCS: usize = 262_144;

    /// Fixed-stride chunk size (in dense `DocId`s) for sparse `_rowaddr` /
    /// `_rowid` caching in `index_cache`. Uses a power-of-two stride (256 rows
    /// = 2 KiB decoded `UInt64Array`) aligned with Lance v2 power-of-two
    /// miniblocks (`1 << log_num_values`), avoiding cross-miniblock read
    /// amplification on large sparse queries while serving warm repeats at
    /// 0 B I/O and coalescing concurrent cold queries via Moka single-flight.
    const SPARSE_ROW_ID_CHUNK_DOCS: usize = 256;

    /// Worst-case simultaneously live local scratch bytes for sparse address
    /// resolution across all phases:
    /// - Base buffers (`unique_sorted`, `caller_to_unique`, `unique_resolved`,
    ///   `missed_groups`, `group_done`, and coalesced `Range<usize>`).
    /// - When `allow_full_crossover` runs `OpenedIndexFile::estimate_read_encoded_bytes`,
    ///   native estimator workspace remains live alongside the base buffers:
    ///   `CurrentIndexReader::estimate_read_detail` allocates `Vec<Range<u64>>`
    ///   (exact capacity, 16 B/range), `FileReaderCore::estimate_read`
    ///   materializes `overlapping: Vec<(f64, f64)>` (filtered collect with
    ///   minimum initial capacity 4 and power-of-two growth) plus `loaded:
    ///   Vec<(f64, f64)>` (exact capacity, 16 B/range).
    ///
    /// Underlying file metadata, page decode workspace, dictionary buffers, and
    /// physical/coalesced I/O are admitted directly by `FileReader::admit_flat_index_ranges`
    /// and `FileScheduler::submit_admitted_request` via `PayloadReadBudget`.
    pub(in crate::scalar::inverted) const fn sparse_address_scratch_bytes(
        num_candidates: usize,
        allow_full_crossover: bool,
    ) -> usize {
        if num_candidates == 0 {
            return 0;
        }
        let base_per_candidate = std::mem::size_of::<usize>()
            .saturating_mul(2)
            .saturating_add(std::mem::size_of::<u64>())
            .saturating_add(std::mem::size_of::<(u32, Range<usize>)>())
            .saturating_add(std::mem::size_of::<Range<usize>>())
            .saturating_add(std::mem::size_of::<bool>());
        let base_bytes = num_candidates.saturating_mul(base_per_candidate);
        let estimator_bytes = if allow_full_crossover {
            let overlapping_cap = match num_candidates.checked_next_power_of_two() {
                Some(cap) if cap >= 4 => cap,
                Some(_) => 4,
                None => usize::MAX,
            };
            num_candidates
                .saturating_mul(
                    std::mem::size_of::<Range<u64>>()
                        .saturating_add(std::mem::size_of::<(f64, f64)>()),
                )
                .saturating_add(overlapping_cap.saturating_mul(std::mem::size_of::<(f64, f64)>()))
        } else {
            0
        };
        base_bytes.saturating_add(estimator_bytes)
    }

    /// Execute uncached `reader.read_ranges` using the opened reader's
    /// page-aware `PayloadReadBudget` (`FileReader::admit_flat_index_ranges` +
    /// `FileScheduler::submit_admitted_request`). On a finite pool refusal,
    /// retries with coalescing disabled (`with_coalesce_gap(0)`) before halving
    /// batch width (and splitting a multi-row range down to single rows),
    /// propagating `ResourcesExhausted` cleanly when even one row exceeds the
    /// pool (e.g., an oversized dictionary page).
    async fn read_sparse_row_id_ranges_budgeted(
        &self,
        opened: &crate::scalar::lance_format::OpenedIndexFile,
        ranges: &[Range<usize>],
        has_finite_budget: bool,
        mut on_row: impl FnMut(u64),
    ) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let identity = self.identity_column;
        let reader = opened.as_reader();
        if !has_finite_budget {
            let expected_docs: usize = ranges.iter().map(Range::len).sum();
            let batch = reader.read_ranges(ranges, Some(&[identity])).await?;
            let row_ids = required_u64_column(&batch, identity, &self.path)?;
            if row_ids.null_count() != 0 || row_ids.len() != expected_docs {
                return Err(corrupt_docs(
                    &self.path,
                    format!(
                        "sparse {identity} projection returned {} rows with {} nulls for {} candidates",
                        row_ids.len(),
                        row_ids.null_count(),
                        expected_docs
                    ),
                ));
            }
            for idx in 0..row_ids.len() {
                on_row(row_ids.value(idx));
            }
            return Ok(());
        }

        const MAX_UNCACHED_BATCH_RANGES: usize = 256;
        let can_disable_coalesce = opened.coalesce_gap() > 0;
        let mut uncoalesced_reader: Option<Arc<dyn IndexReader>> = None;
        let mut offset = 0usize;
        let mut max_batch_ranges = ranges.len().min(MAX_UNCACHED_BATCH_RANGES);
        while offset < ranges.len() {
            let mut batch_len = (ranges.len() - offset).min(max_batch_ranges);
            let mut use_coalesced = can_disable_coalesce;
            loop {
                let slice = &ranges[offset..offset + batch_len];
                let slice_docs: usize = slice.iter().map(Range::len).sum();
                let batch_reader = if use_coalesced {
                    Arc::clone(&reader)
                } else {
                    Arc::clone(uncoalesced_reader.get_or_insert_with(|| {
                        opened
                            .reader_with_coalesce_gap(0)
                            .unwrap_or_else(|| Arc::clone(&reader))
                    }))
                };
                match batch_reader.read_ranges(slice, Some(&[identity])).await {
                    Ok(batch) => {
                        let row_ids = required_u64_column(&batch, identity, &self.path)?;
                        if row_ids.null_count() != 0 || row_ids.len() != slice_docs {
                            return Err(corrupt_docs(
                                &self.path,
                                format!(
                                    "sparse {identity} projection returned {} rows with {} nulls for {} batch candidates",
                                    row_ids.len(),
                                    row_ids.null_count(),
                                    slice_docs
                                ),
                            ));
                        }
                        for idx in 0..row_ids.len() {
                            on_row(row_ids.value(idx));
                        }
                        drop(batch);
                        max_batch_ranges = batch_len;
                        offset += batch_len;
                        break;
                    }
                    Err(err)
                        if super::search_memory::FtsSearchMemory::is_budget_error(&err)
                            && use_coalesced =>
                    {
                        use_coalesced = false;
                    }
                    Err(err)
                        if super::search_memory::FtsSearchMemory::is_budget_error(&err)
                            && batch_len > 1 =>
                    {
                        batch_len /= 2;
                        use_coalesced = can_disable_coalesce;
                    }
                    Err(err)
                        if super::search_memory::FtsSearchMemory::is_budget_error(&err)
                            && slice_docs > 1 =>
                    {
                        // Even a single multi-row range exceeded the tight pool;
                        // sub-batch its rows on the uncoalesced reader down to
                        // single-row reads.
                        let range = &ranges[offset];
                        let sub_reader = Arc::clone(uncoalesced_reader.get_or_insert_with(|| {
                            opened
                                .reader_with_coalesce_gap(0)
                                .unwrap_or_else(|| Arc::clone(&reader))
                        }));
                        let mut pos = range.start;
                        let mut sub_len = (range.len() / 2).max(1);
                        while pos < range.end {
                            let mut try_len = sub_len.min(range.end - pos);
                            loop {
                                let sub = pos..pos + try_len;
                                match sub_reader.read_range(sub.clone(), Some(&[identity])).await {
                                    Ok(batch) => {
                                        let row_ids =
                                            required_u64_column(&batch, identity, &self.path)?;
                                        if row_ids.null_count() != 0 || row_ids.len() != try_len {
                                            return Err(corrupt_docs(
                                                &self.path,
                                                format!(
                                                    "sparse {identity} range {sub:?} returned {} rows with {} nulls, expected {try_len}",
                                                    row_ids.len(),
                                                    row_ids.null_count(),
                                                ),
                                            ));
                                        }
                                        for idx in 0..row_ids.len() {
                                            on_row(row_ids.value(idx));
                                        }
                                        drop(batch);
                                        sub_len = try_len;
                                        pos += try_len;
                                        break;
                                    }
                                    Err(sub_err)
                                        if super::search_memory::FtsSearchMemory::is_budget_error(
                                            &sub_err,
                                        )
                                            && try_len > 1 =>
                                    {
                                        try_len /= 2;
                                    }
                                    Err(sub_err) => return Err(sub_err),
                                }
                            }
                        }
                        max_batch_ranges = 1;
                        offset += 1;
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(())
    }

    /// Resolve surviving Phase-2B deferred `StoredIds` candidate DocIds to
    /// canonical row addresses using an encoded-byte crossover
    /// (`sparse_encoded_bytes * 2 < full_encoded_bytes`) on large cold
    /// partitions (`> SPARSE_ADDRESS_MIN_PARTITION_DOCS`), while initializing
    /// `VersionAddressProjection` on small winning partitions and full-read
    /// crossovers so subsequent queries hit the resident fast path (falling
    /// back cleanly to sparse chunk-cached / range reads on finite memory-pool
    /// refusal).
    pub(in crate::scalar::inverted) async fn resolve_stored_ids_addresses_with_pool(
        &self,
        doc_ids: &[DocId],
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<u64>> {
        self.resolve_addresses_impl(doc_ids, memory_pool, io_stats, true)
            .await
    }

    async fn resolve_sparse_row_ids_with_cache(
        &self,
        doc_ids: &[DocId],
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        allow_full_crossover: bool,
    ) -> Result<Vec<u64>> {
        const SPARSE_ADDRESS_FALLBACK_MAX_CANDIDATES: usize = 2048;

        // Charge worst-case simultaneously live scratch buffers before allocating
        // via `Self::sparse_address_scratch_bytes` (base buffers + native
        // `estimate_read_encoded_bytes` workspace when `allow_full_crossover` is
        // true). Every Vec is pre-sized to its exact upper bound so earlier and
        // later phases stay strictly below this peak.
        let _sparse_scratch_reservation = if let Some(pool) = memory_pool {
            let scratch_bytes =
                Self::sparse_address_scratch_bytes(doc_ids.len(), allow_full_crossover);
            let reservation = datafusion_execution::memory_pool::MemoryConsumer::new(
                "FtsSparseAddressResolution",
            )
            .register(pool);
            reserve_bytes(Some(&reservation), scratch_bytes)?;
            Some(reservation)
        } else {
            None
        };

        // Deduplicate & sort `doc_ids` while preserving an inverse mapping to
        // restore arbitrary caller order.
        let mut indexed: Vec<(usize, usize)> = doc_ids
            .iter()
            .enumerate()
            .map(|(caller_idx, doc_id)| (doc_id.as_usize(), caller_idx))
            .collect();
        indexed.sort_unstable_by_key(|&(doc_idx, _)| doc_idx);

        let mut unique_sorted = Vec::with_capacity(indexed.len());
        let mut caller_to_unique = vec![0usize; doc_ids.len()];
        for (doc_idx, caller_idx) in indexed {
            if unique_sorted.last().copied() != Some(doc_idx) {
                unique_sorted.push(doc_idx);
            }
            caller_to_unique[caller_idx] = unique_sorted.len() - 1;
        }

        let chunk_bytes = Self::SPARSE_ROW_ID_CHUNK_DOCS.saturating_mul(std::mem::size_of::<u64>());
        let can_cache_chunks = self.index_cache.is_enabled()
            && self
                .index_cache
                .capacity_bytes()
                .is_none_or(|cap| cap >= chunk_bytes);

        let mut unique_resolved = Vec::new();
        let mut missed_groups: Vec<(u32, Range<usize>)> = Vec::new();
        if can_cache_chunks {
            unique_resolved = vec![0u64; unique_sorted.len()];
            missed_groups = Vec::with_capacity(unique_sorted.len());
            let mut idx = 0;
            while idx < unique_sorted.len() {
                let chunk_idx_usize = unique_sorted[idx] / Self::SPARSE_ROW_ID_CHUNK_DOCS;
                let group_start = idx;
                idx += 1;
                while idx < unique_sorted.len()
                    && unique_sorted[idx] / Self::SPARSE_ROW_ID_CHUNK_DOCS == chunk_idx_usize
                {
                    idx += 1;
                }
                let chunk_idx = u32::try_from(chunk_idx_usize).map_err(|_| {
                    corrupt_docs(
                        &self.path,
                        format!(
                            "document index {} exceeds u32 chunk range",
                            unique_sorted[group_start]
                        ),
                    )
                })?;
                let chunk_start = chunk_idx_usize * Self::SPARSE_ROW_ID_CHUNK_DOCS;
                let chunk_end = (chunk_start + Self::SPARSE_ROW_ID_CHUNK_DOCS).min(self.num_docs);
                let expected_len = chunk_end - chunk_start;
                if let Some(cached) = self
                    .index_cache
                    .get_with_key(&DocRowIdChunkKey {
                        partition_id: self.partition_id,
                        chunk_idx,
                    })
                    .await
                    .filter(|cached| {
                        cached.matches_source(
                            &self.store,
                            &self.path,
                            self.identity_column,
                            expected_len,
                            self.persisted_total_tokens,
                        )
                    })
                {
                    for unique_idx in group_start..idx {
                        unique_resolved[unique_idx] = cached
                            .row_ids
                            .value(unique_sorted[unique_idx] - chunk_start);
                    }
                } else {
                    missed_groups.push((chunk_idx, group_start..idx));
                }
            }
            if missed_groups.is_empty() {
                drop(missed_groups);
                drop(unique_sorted);
                return Ok(caller_to_unique
                    .into_iter()
                    .map(|unique_idx| unique_resolved[unique_idx])
                    .collect());
            }
        }

        fn coalesce_sorted_iter(
            indices: impl Iterator<Item = usize>,
            max_len: usize,
        ) -> Vec<Range<usize>> {
            let mut ranges: Vec<Range<usize>> = Vec::with_capacity(max_len);
            for doc_idx in indices {
                if let Some(last) = ranges.last_mut()
                    && last.end == doc_idx
                {
                    last.end = doc_idx + 1;
                } else {
                    ranges.push(doc_idx..doc_idx + 1);
                }
            }
            ranges
        }

        let identity = self.identity_column;
        let finite_memory = memory_pool.and_then(super::search_memory::FtsSearchMemory::for_pool);
        let has_finite_budget = finite_memory.is_some();
        let payload_budget = finite_memory
            .as_ref()
            .map(|mem| Arc::clone(mem) as Arc<dyn lance_io::scheduler::PayloadReadBudget>);
        let opened =
            match crate::scalar::lance_format::open_index_file_with_io_stats_and_budget_opened(
                self.store.as_ref(),
                &self.path,
                io_stats.clone(),
                payload_budget,
            )
            .await
            {
                Ok(opened) => opened,
                Err(err) if has_finite_budget && matches!(err, Error::Backpressure { .. }) => {
                    // Legacy V2.0/V2.1 files and opaque wrapped stores cannot
                    // bind a V2.2 page-aware `PayloadReadBudget`. Fall back to
                    // admitted full projection (`address_projection_for_search`,
                    // which reserves `address_projection_decode_bytes()` upfront
                    // and fails closed with `ResourcesExhausted` if it does not
                    // fit in the caller's pool).
                    drop(missed_groups);
                    drop(unique_resolved);
                    drop(unique_sorted);
                    drop(caller_to_unique);
                    drop(_sparse_scratch_reservation);
                    let (projection, _reservation) = self
                        .address_projection_for_search(memory_pool, io_stats)
                        .await?;
                    return self.resolve_projected_addresses(&projection, doc_ids);
                }
                Err(err) => return Err(err),
            };

        let exact_ranges = if can_cache_chunks {
            Vec::new()
        } else {
            coalesce_sorted_iter(unique_sorted.iter().copied(), unique_sorted.len())
        };

        let use_sparse = if allow_full_crossover {
            let missed_exact_ranges = if can_cache_chunks {
                let missed_count: usize = missed_groups.iter().map(|(_, range)| range.len()).sum();
                coalesce_sorted_iter(
                    missed_groups
                        .iter()
                        .flat_map(|(_, range)| unique_sorted[range.clone()].iter().copied()),
                    missed_count,
                )
            } else {
                Vec::new()
            };
            let estimate_ranges = if can_cache_chunks {
                missed_exact_ranges.as_slice()
            } else {
                exact_ranges.as_slice()
            };
            let sparse_bytes = opened
                .estimate_read_encoded_bytes(estimate_ranges, Some(&[identity]))
                .await?;
            let full_bytes = opened
                .estimate_read_encoded_bytes(&[0..self.num_docs], Some(&[identity]))
                .await?;
            match (sparse_bytes, full_bytes) {
                (Some(sparse), Some(full)) if sparse > 0 && full > 0 => {
                    sparse.saturating_mul(2) < full
                }
                _ => {
                    unique_sorted.len() <= SPARSE_ADDRESS_FALLBACK_MAX_CANDIDATES
                        && self.prefer_sparse_document_read(unique_sorted.len())
                }
            }
        } else {
            true
        };
        let reader = opened.as_reader();
        if !use_sparse {
            // Never reuse a `PayloadReadBudget`-bound reader when populating
            // shared Moka `DocRowIdsKey`, or its Arrow buffers would pin this
            // query's memory reservation inside the cache.
            let existing_reader = if has_finite_budget {
                None
            } else {
                Some(Arc::clone(&reader))
            };
            match self
                .address_projection_for_search_with_reader(
                    memory_pool,
                    io_stats.clone(),
                    existing_reader,
                )
                .await
            {
                Ok((projection, _reservation)) => {
                    return self.resolve_projected_addresses(&projection, doc_ids);
                }
                Err(err) if super::search_memory::FtsSearchMemory::is_budget_error(&err) => {
                    // Tight finite pool refused the full projection decode;
                    // fall through to sparse reads on the already-opened reader.
                }
                Err(err) => return Err(err),
            }
        }

        if can_cache_chunks {
            let max_concurrency = self
                .store
                .io_parallelism()
                .clamp(1, 64)
                .min(missed_groups.len());
            let num_docs = self.num_docs;
            let partition_id = self.partition_id;
            let path = self.path.clone();
            let index_cache = self.index_cache.clone();
            // Under finite memory pools, bound coalescing to 0 on single-chunk
            // reads so a chunk straddling a page boundary cannot bridge an
            // intervening column page into the physical read buffer.
            let chunk_reader = if has_finite_budget {
                opened
                    .reader_with_coalesce_gap(0)
                    .unwrap_or_else(|| Arc::clone(&reader))
            } else {
                Arc::clone(&reader)
            };

            #[allow(clippy::too_many_arguments)]
            #[derive(Clone)]
            struct SparseChunkFetchCtx {
                reader: Arc<dyn IndexReader>,
                store: Arc<dyn IndexStore>,
                index_cache: WeakLanceCache,
                path: String,
                partition_id: u64,
                num_docs: usize,
                identity: &'static str,
                persisted_total_tokens: Option<u64>,
                has_finite_budget: bool,
            }

            async fn read_sparse_chunk_values(
                ctx: &SparseChunkFetchCtx,
                chunk_idx: u32,
                chunk_start: usize,
                chunk_end: usize,
                expected_len: usize,
            ) -> Result<Arc<CompactRowAddresses>> {
                let identity = ctx.identity;
                let batch = ctx
                    .reader
                    .read_range(chunk_start..chunk_end, Some(&[identity]))
                    .await?;
                let row_ids = required_u64_column(&batch, identity, &ctx.path)?;
                if row_ids.null_count() != 0 || row_ids.len() != expected_len {
                    return Err(corrupt_docs(
                        &ctx.path,
                        format!(
                            "sparse {identity} chunk {chunk_idx} \
                             ({chunk_start}..{chunk_end}) returned {} \
                             rows with {} nulls, expected {expected_len}",
                            row_ids.len(),
                            row_ids.null_count(),
                        ),
                    ));
                }
                // Copy <= 256 u64 values into an unleased array when reading
                // under a finite pool so the cache entry never retains this
                // query's `PayloadReadBudget` reservation.
                let detached = if ctx.has_finite_budget {
                    let copied = UInt64Array::from(row_ids.values().to_vec());
                    drop(batch);
                    Arc::new(copied)
                } else {
                    Arc::new(row_ids.clone())
                };
                Ok(Arc::new(CompactRowAddresses::from_raw_array(detached)))
            }

            async fn fetch_sparse_chunk(
                group_idx: usize,
                chunk_idx: u32,
                unique_range: Range<usize>,
                ctx: SparseChunkFetchCtx,
            ) -> Result<(usize, Range<usize>, usize, Arc<CompactRowAddresses>)> {
                let chunk_start =
                    (chunk_idx as usize) * PartitionDocuments::SPARSE_ROW_ID_CHUNK_DOCS;
                let chunk_end =
                    (chunk_start + PartitionDocuments::SPARSE_ROW_ID_CHUNK_DOCS).min(ctx.num_docs);
                let expected_len = chunk_end - chunk_start;
                let cached = ctx
                    .index_cache
                    .get_or_insert_with_key(
                        DocRowIdChunkKey {
                            partition_id: ctx.partition_id,
                            chunk_idx,
                        },
                        || {
                            let ctx = ctx.clone();
                            async move {
                                let row_ids = read_sparse_chunk_values(
                                    &ctx,
                                    chunk_idx,
                                    chunk_start,
                                    chunk_end,
                                    expected_len,
                                )
                                .await?;
                                Ok(CachedDocRowIds::new(
                                    row_ids,
                                    &ctx.store,
                                    &ctx.path,
                                    ctx.identity,
                                    ctx.persisted_total_tokens,
                                ))
                            }
                        },
                    )
                    .await?;
                let row_ids = if cached.matches_source(
                    &ctx.store,
                    &ctx.path,
                    ctx.identity,
                    expected_len,
                    ctx.persisted_total_tokens,
                ) {
                    cached.row_ids.clone()
                } else {
                    // Unprefixed cache held another file under this partition ID;
                    // read this file's chunk directly without trusting mismatched rows.
                    read_sparse_chunk_values(&ctx, chunk_idx, chunk_start, chunk_end, expected_len)
                        .await?
                };
                Ok((group_idx, unique_range, chunk_start, row_ids))
            }

            let fetch_ctx = SparseChunkFetchCtx {
                reader: Arc::clone(&chunk_reader),
                store: Arc::clone(&self.store),
                index_cache,
                path,
                partition_id,
                num_docs,
                identity,
                persisted_total_tokens: self.persisted_total_tokens,
                has_finite_budget,
            };

            let mut group_done = vec![false; missed_groups.len()];
            let mut need_range_fallback = false;
            let mut try_sequential = false;
            {
                let mut in_flight = futures::stream::FuturesUnordered::new();
                let mut next_group = 0usize;
                while next_group < missed_groups.len() && in_flight.len() < max_concurrency {
                    let (chunk_idx, ref unique_range) = missed_groups[next_group];
                    in_flight.push(fetch_sparse_chunk(
                        next_group,
                        chunk_idx,
                        unique_range.clone(),
                        fetch_ctx.clone(),
                    ));
                    next_group += 1;
                }

                while let Some(res) = in_flight.next().await {
                    match res {
                        Ok((group_idx, unique_range, chunk_start, row_ids)) => {
                            group_done[group_idx] = true;
                            for unique_idx in unique_range {
                                unique_resolved[unique_idx] =
                                    row_ids.value(unique_sorted[unique_idx] - chunk_start);
                            }
                            if next_group < missed_groups.len() {
                                let (chunk_idx, ref unique_range) = missed_groups[next_group];
                                in_flight.push(fetch_sparse_chunk(
                                    next_group,
                                    chunk_idx,
                                    unique_range.clone(),
                                    fetch_ctx.clone(),
                                ));
                                next_group += 1;
                            }
                        }
                        Err(err)
                            if has_finite_budget
                                && super::search_memory::FtsSearchMemory::is_budget_error(&err) =>
                        {
                            if max_concurrency > 1 {
                                try_sequential = true;
                            } else {
                                need_range_fallback = true;
                            }
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
            }

            if try_sequential {
                for (group_idx, (chunk_idx, unique_range)) in missed_groups.iter().enumerate() {
                    if group_done[group_idx] {
                        continue;
                    }
                    match fetch_sparse_chunk(
                        group_idx,
                        *chunk_idx,
                        unique_range.clone(),
                        fetch_ctx.clone(),
                    )
                    .await
                    {
                        Ok((group_idx, unique_range, chunk_start, row_ids)) => {
                            group_done[group_idx] = true;
                            for unique_idx in unique_range {
                                unique_resolved[unique_idx] =
                                    row_ids.value(unique_sorted[unique_idx] - chunk_start);
                            }
                        }
                        Err(err)
                            if super::search_memory::FtsSearchMemory::is_budget_error(&err) =>
                        {
                            need_range_fallback = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
            }

            if !need_range_fallback {
                drop(group_done);
                drop(missed_groups);
                drop(unique_sorted);
                return Ok(caller_to_unique
                    .into_iter()
                    .map(|unique_idx| unique_resolved[unique_idx])
                    .collect());
            }

            // Ultra-tiny finite caller pool could not admit a single 256-row
            // chunk decode; fall back to admitted uncached `read_ranges` for
            // only the remaining cache-missed DocIds.
            let missed_count: usize = missed_groups
                .iter()
                .enumerate()
                .filter(|(group_idx, _)| !group_done[*group_idx])
                .map(|(_, (_, range))| range.len())
                .sum();
            let missed_ranges = coalesce_sorted_iter(
                missed_groups
                    .iter()
                    .enumerate()
                    .filter(|(group_idx, _)| !group_done[*group_idx])
                    .flat_map(|(_, (_, range))| unique_sorted[range.clone()].iter().copied()),
                missed_count,
            );
            drop(unique_sorted);
            let mut missed_iter = missed_groups
                .into_iter()
                .enumerate()
                .filter(|(group_idx, _)| !group_done[*group_idx])
                .flat_map(|(_, (_, range))| range);
            self.read_sparse_row_id_ranges_budgeted(
                &opened,
                &missed_ranges,
                has_finite_budget,
                |val| {
                    if let Some(unique_idx) = missed_iter.next() {
                        unique_resolved[unique_idx] = val;
                    }
                },
            )
            .await?;
            drop(missed_ranges);
            drop(group_done);
            return Ok(caller_to_unique
                .into_iter()
                .map(|unique_idx| unique_resolved[unique_idx])
                .collect());
        }

        let unique_len = unique_sorted.len();
        drop(unique_sorted);
        let mut unique_resolved = Vec::with_capacity(unique_len);
        self.read_sparse_row_id_ranges_budgeted(&opened, &exact_ranges, has_finite_budget, |val| {
            unique_resolved.push(val)
        })
        .await?;
        drop(exact_ranges);
        Ok(caller_to_unique
            .into_iter()
            .map(|unique_idx| unique_resolved[unique_idx])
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
    /// charging sparse scratch/decode buffers to `memory_pool` and attributing
    /// any cold document file reads to `io_stats` when provided.
    pub(crate) async fn resolve_document_keys(
        &self,
        doc_ids: &[DocId],
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<Vec<(u64, Vec<u32>)>> {
        let row_ids = self
            .resolve_addresses_with_pool_and_io_stats(doc_ids, memory_pool, io_stats.clone())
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

    /// Ensure `DocRowIdsKey` holds an entry matching `self` in `warm_cache`,
    /// republishing `row_ids` when the key is absent or holds an entry from
    /// another store/directory sharing this unprefixed cache key.
    async fn ensure_matching_warm_row_ids_cached(
        &self,
        warm_cache: &WeakLanceCache,
        row_ids_key: &DocRowIdsKey,
        row_ids: Arc<CompactRowAddresses>,
    ) {
        if self.is_remapped() || !warm_cache.is_enabled() {
            return;
        }
        let has_matching = fetch_active_warm_ram_entry(warm_cache, row_ids_key)
            .await
            .is_some_and(|cached| self.matches_cached_row_ids(&cached));
        if !has_matching {
            warm_cache
                .insert_with_key(
                    row_ids_key,
                    Arc::new(self.new_cached_row_ids(row_ids.clone())),
                )
                .await;
            self.shared_addresses.store(Arc::downgrade(&row_ids));
        }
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
                // Keep any pre-existing resident `DocRowIdsKey` pinned across the
                // single-column lengths load so direct-loader (`use_physical_cache=false`)
                // and physical-cache FRI prewarms reuse resident addresses with 0 I/O
                // even under mid-load eviction or backends without `get_resident`.
                let mut pinned_existing_row_ids: Option<Arc<CachedDocRowIds>> = None;
                if need_combined_read && warm_cache.is_enabled() {
                    // In physically-prefixed caches (`cache_backed`), probe all
                    // document cache keys. In unprefixed direct-loader caches
                    // (`use_physical_cache=false`, as in `InvertedIndex::load`),
                    // only remapped FRI prewarm probes resident `DocRowIdsKey`
                    // (matching source path, identity column, row count, and
                    // total tokens) so distinct files sharing an unprefixed cache
                    // never collide on `partition_id`.
                    if (cache_backed || self.is_remapped())
                        && let Some(row_ids) =
                            fetch_active_warm_ram_entry(&warm_cache, &row_ids_key)
                                .await
                                .filter(|cached| self.matches_cached_row_ids(cached))
                    {
                        if !self.is_remapped() {
                            self.shared_addresses
                                .store(Arc::downgrade(&row_ids.row_ids));
                        }
                        pinned_existing_row_ids = Some(row_ids);
                        need_combined_read = false;
                    }
                    if cache_backed {
                        if let Some(lengths) =
                            fetch_active_warm_ram_entry(&warm_cache, &lengths_key).await
                        {
                            self.shared_lengths.store(Arc::downgrade(&lengths));
                            need_combined_read = false;
                        }
                        if self.is_remapped()
                            && let Some(existing_proj) =
                                fetch_active_warm_ram_entry(&warm_cache, &proj_key).await
                        {
                            self.shared_projection.store(Arc::downgrade(&existing_proj));
                            need_combined_read = false;
                        }
                    }
                }
                if need_combined_read {
                    let reader = self.reader().await?;
                    let identity = self.identity_column;
                    let compact = self.should_compact(false);
                    let windowed = self.should_window_read(false);
                    let (lengths, row_ids_opt, projection) = if windowed {
                        let mut lengths_builder =
                            DocLengthsBuilder::new(self.num_docs, self.quantized_scoring);
                        let mut stream = open_bounded_doc_stream(
                            reader,
                            self.num_docs,
                            &[identity, NUM_TOKEN_COL],
                            DOC_COMBINED_WINDOW_ROWS,
                        )?;
                        let mut seen_rows = 0usize;
                        if self.is_remapped() {
                            let mut remap_builder =
                                RemappedProjectionBuilder::new(self.num_docs, compact);
                            while let Some(batch) = stream.try_next().await? {
                                let rows = batch.num_rows();
                                if rows == 0 {
                                    continue;
                                }
                                if seen_rows.saturating_add(rows) > self.num_docs {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("document stream exceeded {} rows", self.num_docs),
                                    ));
                                }
                                let len_col =
                                    required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                                if len_col.null_count() != 0 {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("{NUM_TOKEN_COL} contains null values"),
                                    ));
                                }
                                if len_col.len() != rows {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!(
                                            "{NUM_TOKEN_COL} returned {} rows for batch of {rows}",
                                            len_col.len()
                                        ),
                                    ));
                                }
                                let raw = required_u64_column(&batch, identity, &self.path)?;
                                validate_document_identities(raw, rows, &self.path)?;
                                lengths_builder.push_slice(len_col.values(), &self.path)?;
                                if let Some(remapping) = &self.batch_remapper {
                                    remap_builder
                                        .push_batch_slice(raw.values(), remapping.as_ref())
                                        .await?;
                                } else if let Some(remapper) = self.remapper.clone() {
                                    let raw_window = Arc::new(raw.clone());
                                    remap_builder = spawn_cpu(move || {
                                        remap_builder.push_sync_slice(
                                            raw_window.values(),
                                            remapper.as_ref(),
                                        );
                                        drop(raw_window);
                                        Result::Ok(remap_builder)
                                    })
                                    .await?;
                                }
                                seen_rows += rows;
                            }
                            if seen_rows != self.num_docs {
                                return Err(corrupt_docs(
                                    &self.path,
                                    format!(
                                        "document stream returned {seen_rows} rows, expected {}",
                                        self.num_docs
                                    ),
                                ));
                            }
                            let lengths =
                                lengths_builder.finish(self.persisted_total_tokens, &self.path)?;
                            let projection =
                                remap_builder.finish(Arc::clone(&self.ordered_validation));
                            (lengths, None, projection)
                        } else {
                            let mut addr_builder = CompactRowAddressesBuilder::new(self.num_docs);
                            while let Some(batch) = stream.try_next().await? {
                                let rows = batch.num_rows();
                                if rows == 0 {
                                    continue;
                                }
                                if seen_rows.saturating_add(rows) > self.num_docs {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("document stream exceeded {} rows", self.num_docs),
                                    ));
                                }
                                let len_col =
                                    required_u32_column(&batch, NUM_TOKEN_COL, &self.path)?;
                                if len_col.null_count() != 0 {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!("{NUM_TOKEN_COL} contains null values"),
                                    ));
                                }
                                if len_col.len() != rows {
                                    return Err(corrupt_docs(
                                        &self.path,
                                        format!(
                                            "{NUM_TOKEN_COL} returned {} rows for batch of {rows}",
                                            len_col.len()
                                        ),
                                    ));
                                }
                                let raw = required_u64_column(&batch, identity, &self.path)?;
                                validate_document_identities(raw, rows, &self.path)?;
                                lengths_builder.push_slice(len_col.values(), &self.path)?;
                                addr_builder.push_slice(raw.values());
                                seen_rows += rows;
                            }
                            if seen_rows != self.num_docs {
                                return Err(corrupt_docs(
                                    &self.path,
                                    format!(
                                        "document stream returned {seen_rows} rows, expected {}",
                                        self.num_docs
                                    ),
                                ));
                            }
                            let lengths =
                                lengths_builder.finish(self.persisted_total_tokens, &self.path)?;
                            let row_ids = Arc::new(addr_builder.finish());
                            let projection = VersionAddressProjection::new_shared(
                                self.num_docs,
                                Arc::clone(&self.ordered_validation),
                            );
                            (lengths, Some(row_ids), projection)
                        }
                    } else {
                        let batch = reader
                            .read_range(0..self.num_docs, Some(&[identity, NUM_TOKEN_COL]))
                            .await?;
                        let lengths = self.lengths_from_batch(&batch)?;
                        let raw = required_u64_column(&batch, identity, &self.path)?;
                        validate_document_identities(raw, self.num_docs, &self.path)?;
                        if self.is_remapped() {
                            let projection = if let Some(remapping) = &self.batch_remapper {
                                VersionAddressProjection::try_new_with_remapping(
                                    raw,
                                    self.num_docs,
                                    remapping.as_ref(),
                                    compact,
                                    &self.path,
                                    Arc::clone(&self.ordered_validation),
                                )
                                .await?
                            } else {
                                VersionAddressProjection::try_new_async(
                                    Arc::new(raw.clone()),
                                    self.num_docs,
                                    self.remapper.clone(),
                                    compact,
                                    self.path.clone(),
                                    Arc::clone(&self.ordered_validation),
                                    None,
                                )
                                .await?
                            };
                            (lengths, None, projection)
                        } else {
                            let raw_arc = Arc::new(raw.clone());
                            let row_ids_owned = Arc::new(if compact {
                                CompactRowAddresses::from_array_compact(raw_arc)
                            } else {
                                CompactRowAddresses::from_raw_array(raw_arc)
                            });
                            let projection = VersionAddressProjection::new_shared(
                                self.num_docs,
                                Arc::clone(&self.ordered_validation),
                            );
                            (lengths, Some(row_ids_owned), projection)
                        }
                    };

                    if cache_backed {
                        if let Some(row_ids_owned) = row_ids_opt {
                            // In physically-prefixed caches, never replace the array behind
                            // another reader's weak projection when a demand read or another
                            // prewarm won the race.
                            let cached_entry = self.new_cached_row_ids(row_ids_owned.clone());
                            let cached_row_ids = warm_cache
                                .get_or_insert_with_key(row_ids_key.clone(), || async move {
                                    Ok(cached_entry)
                                })
                                .await?;
                            if self.matches_cached_row_ids(&cached_row_ids) {
                                self.shared_addresses
                                    .store(Arc::downgrade(&cached_row_ids.row_ids));
                            } else {
                                warm_cache
                                    .insert_with_key(
                                        &row_ids_key,
                                        Arc::new(self.new_cached_row_ids(row_ids_owned.clone())),
                                    )
                                    .await;
                                self.shared_addresses.store(Arc::downgrade(&row_ids_owned));
                            }
                        }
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
                        if let Some(row_ids) = row_ids_opt {
                            warm_cache
                                .insert_with_key(
                                    &row_ids_key,
                                    Arc::new(self.new_cached_row_ids(row_ids.clone())),
                                )
                                .await;
                            self.shared_addresses.store(Arc::downgrade(&row_ids));
                        }
                        // A concurrent single-column request may win either OnceCell.
                        // Awaiting the accessors below joins that initialization without
                        // replacing the already-published value.
                        let _ = self.lengths.set(Arc::new(lengths));
                        let _ = self.projection.set(Arc::new(projection));
                    }
                }

                let lengths = self
                    .lengths_with_cache_and_window(&warm_cache, None, DOC_PREWARM_U32_WINDOW_ROWS)
                    .await?;
                if !lengths.scoring_ready() {
                    spawn_cpu(move || {
                        let _ = lengths.scoring_norms();
                        Result::Ok(())
                    })
                    .await?;
                }
                let pinned_raw = pinned_existing_row_ids.map(|cached| cached.row_ids.clone());
                let projection = self
                    .address_projection_with_cache_and_pinned_raw(&warm_cache, pinned_raw)
                    .await?;
                if let Some(row_ids) = projection.shared_row_ids() {
                    self.ensure_matching_warm_row_ids_cached(&warm_cache, &row_ids_key, row_ids)
                        .await;
                }
                projection
                    .doc_ids_by_address_with_cache(
                        Some(&warm_cache),
                        None,
                        #[cfg(test)]
                        None,
                    )
                    .await?;
                self.strictly_ascending_addresses(&projection).await?;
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
                        let reloaded = self
                            .lengths_with_cache_and_window(
                                &warm_cache,
                                None,
                                DOC_PREWARM_U32_WINDOW_ROWS,
                            )
                            .await?;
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
            if !self.is_remapped()
                && let Some(pinned_arr) = self.shared_addresses.load().upgrade()
            {
                self.ensure_matching_warm_row_ids_cached(&warm_cache, &row_ids_key, pinned_arr)
                    .await;
            }
            let projection = self.address_projection_with_cache(&warm_cache).await?;
            if let Some(reloaded_arr) = projection.shared_row_ids() {
                self.ensure_matching_warm_row_ids_cached(&warm_cache, &row_ids_key, reloaded_arr)
                    .await;
            }
            self.strictly_ascending_addresses(&projection).await?;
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

/// Open a strictly memory-bounded, pipelined document batch stream over `0..num_docs`.
///
/// Issues fixed-row-count `reader.read_range(start..end, projection)` windows
/// with bounded concurrency (`DOC_READ_WINDOW_CONCURRENCY = 3`) in deterministic
/// row order (`StreamExt::buffered`). This never calls `read_range_stream` (so
/// default/custom/forwarding wrapper readers cannot materialize the full `0..N`
/// range), bounds in-flight decoded Arrow payload across every `IndexStore` /
/// `IndexReader` implementation according to the caller's `window_rows`, and
/// overlaps remote object-store RTTs across concurrent windows.
fn open_bounded_doc_stream(
    reader: Arc<dyn IndexReader>,
    num_docs: usize,
    projection: &[&'static str],
    window_rows: usize,
) -> Result<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
    use futures::StreamExt;

    let projected = reader.schema().project(projection)?;
    let schema: Arc<arrow_schema::Schema> = Arc::new((&projected).into());
    let cols: Arc<[&'static str]> = Arc::from(projection);
    let step = window_rows.max(1);
    let stream = futures::stream::iter((0..num_docs).step_by(step))
        .map(move |start| {
            let reader = Arc::clone(&reader);
            let cols = Arc::clone(&cols);
            let end = (start + step).min(num_docs);
            async move { reader.read_range(start..end, Some(cols.as_ref())).await }
        })
        .buffered(DOC_READ_WINDOW_CONCURRENCY);
    Ok(Box::pin(lance_io::stream::RecordBatchStreamAdapter::new(
        schema, stream,
    )))
}

// Per-window row bounds for `open_bounded_doc_stream` (pipelined with
// `DOC_READ_WINDOW_CONCURRENCY = 3` concurrent `read_range` windows):
// - `u64` (`ROW_ID`): 1,048,576 rows = 8 MiB/window (<= 24 MiB across 3 windows)
// - Prewarm `u32` (`NUM_TOKEN_COL` recovery): 2,097,152 rows = 8 MiB/window
//   (<= 24 MiB across 3 windows, preserving prewarm's tight memory envelope)
// - Demand `u32` (`NUM_TOKEN_COL` cold search): 10,485,760 rows = 40 MiB/window
//   (single parallel read up to 10M docs, matching baseline cold S3 IOPS/RTT,
//   while still bounding >10M partitions to <= 120 MiB across 3 windows)
// - Combined (`u64 + u32` prewarm): 1,048,576 rows = 12 MiB/window (<= 36 MiB across 3 windows)
const DOC_U64_WINDOW_ROWS: usize = DOC_READ_WINDOW_ROWS;
const DOC_PREWARM_U32_WINDOW_ROWS: usize = DOC_READ_WINDOW_ROWS * 2;
const DOC_DEMAND_U32_WINDOW_ROWS: usize = DOC_READ_WINDOW_ROWS * 10;
const DOC_COMBINED_WINDOW_ROWS: usize = DOC_READ_WINDOW_ROWS;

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

pub(super) fn corrupt_docs(path: &str, message: impl Into<String>) -> Error {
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
    use lance_core::cache::{LanceCache, QuickCacheBackend};
    use lance_core::utils::tempfile::TempObjDir;
    use lance_derive::async_trait;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;
    use roaring::RoaringTreemap;
    use tokio::sync::Notify;

    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::{IndexFile, IndexWriter};

    use super::*;

    #[derive(Debug, Default)]
    pub(super) struct DocumentReadCounts {
        pub(super) open_calls: AtomicUsize,
        pub(super) range_calls: AtomicUsize,
        pub(super) ranges_calls: AtomicUsize,
        pub(super) rows: AtomicUsize,
        pub(super) length_rows: AtomicUsize,
        pub(super) address_rows: AtomicUsize,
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

        async fn read_range_stream(
            &self,
            range: Range<usize>,
            projection: Option<&[&str]>,
            batch_size: u64,
            batch_readahead: u32,
        ) -> Result<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
            self.counts.range_calls.fetch_add(1, Ordering::Relaxed);
            self.counts.record(range.len(), projection);
            if let Some(fault) = &self.fault {
                fault.apply().await?;
            }
            self.inner
                .read_range_stream(range, projection, batch_size, batch_readahead)
                .await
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

    pub(super) fn test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
        let directory = TempObjDir::default();
        let cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        test_store_with_cache(directory, cache)
    }

    pub(super) fn eviction_test_store() -> (TempObjDir, Arc<LanceIndexStore>, Arc<LanceCache>) {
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

    pub(super) async fn write_documents(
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

    pub(super) async fn open_documents(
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

    pub(super) fn counted_store(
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
    pub(super) struct TestRemapper {
        pub(super) mapping: HashMap<u64, Option<u64>>,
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

    pub(super) fn test_owned_addresses(values: Vec<u64>) -> AddressValues {
        AddressValues::Owned(Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(values),
        ))))
    }

    #[test]
    fn count_requires_in_scope_non_overlapping_runs() {
        let compact = |values: Vec<u64>| {
            let mut projection = resident_row_address_projection_for_test(vec![]);
            let addresses = Arc::new(CompactRowAddresses::from_array_compact(Arc::new(
                UInt64Array::from(values),
            )));
            projection.addresses = ResidentAddressValues::Owned(addresses.clone());
            Arc::get_mut(&mut projection.projection).unwrap().addresses =
                AddressValues::Owned(addresses);
            projection
        };
        let rows = HashMap::from([(0, 5000), (7, 3000)]);
        let run = compact((0..5000).collect());
        assert!(run.covers_distinct_rows(&rows));
        assert!(!run.covers_distinct_rows(&HashMap::from([(0, 4999)])));
        let second = 7u64 << 32;
        let mut runs = compact((0..2000).chain(second..second + 3000).collect());
        assert!(runs.covers_distinct_rows(&rows));
        assert!(!runs.covers_distinct_rows(&HashMap::from([(0, 5000)])));
        Arc::get_mut(&mut runs.projection).unwrap().live_docs = Some(Arc::new((0..4999).collect()));
        assert!(!runs.covers_distinct_rows(&rows));
        assert!(!compact((0..2500).chain(2499..4999).collect()).covers_distinct_rows(&rows));
        assert!(!compact((2500..5000).chain(0..2500).collect()).covers_distinct_rows(&rows));
    }

    #[tokio::test]
    async fn live_documents_use_doc_ids() {
        let projection = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::new())),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
        let addresses = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(vec![10, 20, 30]),
        )));
        let projection = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Shared {
                len: addresses.len(),
            },
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![10, 0, 30, 0, 50]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2, 4]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![10, 20, 20, 30]),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![
                row_address(2, 5),
                row_address(1, 2),
                row_address(1, 2),
                row_address(1, 4),
            ]),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![30, 10, 10, 20]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 1, 3]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
            addresses: test_owned_addresses(vec![10, 20, 30]),
            live_docs: Some(Arc::new(RoaringBitmap::from_iter([0, 2]))),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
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
        let projection = projection
            .resident(Some(Arc::new(CompactRowAddresses::from_raw_array(raw))))
            .unwrap();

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
            documents.immediate_visibility(Arc::new(RowAddrMask::all_rows()), false),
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
        let v1 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([1, 2, 3, 4]),
        )));
        let v2 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([5, 6, 7, 8]),
        )));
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
        let v3 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([9, 10]),
        )));
        let res3 = table.get_or_reserve(&v3, &pool1, 128).unwrap();
        assert!(table.has_entries_flag());
        drop(v3);
        assert!(table.get_or_reserve(&v2, &tiny_pool, 512).is_err());
        assert!(!table.has_entries_flag());
        drop(res3);
        assert_eq!(pool1.reserved(), 0);

        let v4 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([11, 12]),
        )));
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
        let v1 = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from_iter_values([1, 2, 3, 4]),
        )));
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
            let v_next = Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
                UInt64Array::from_iter_values([10, 20, 30, 40]),
            )));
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
            docs.immediate_visibility(selective_mask.clone(), true)
                .is_none()
        );
        // Still true: early return bypassed resident_address_projection() / any_live().
        assert!(docs.shared_address_reservations.has_entries_flag());
        assert!(matches!(
            docs.immediate_visibility(empty_mask, true),
            Some(DocVisibility::Selected(_))
        ));
        assert!(matches!(
            docs.immediate_visibility(selective_mask, false),
            Some(DocVisibility::Filtered { .. })
        ));
        assert!(!docs.shared_address_reservations.has_entries_flag());
        assert!(!rebound.shared_address_reservations.has_entries_flag());
        drop(reloaded);

        // 6. Owned (remapped) projection stays projection_resident() == true even without cache,
        //    and immediate_visibility(all_rows, true) still returns Selected(live_doc_ids).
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
            owned.immediate_visibility(Arc::new(RowAddrMask::all_rows()), true),
            Some(DocVisibility::Selected(_))
        ));
    }

    #[tokio::test]
    async fn shared_cache_distinct_directory_large_sparse_reads_enforce_finite_pool() {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use lance_io::scheduler::IoStats;

        let dir_a = TempObjDir::default();
        let dir_b = TempObjDir::default();
        let shared_cache = Arc::new(LanceCache::with_capacity(32 * 1024 * 1024));
        let part_cache = shared_cache.with_key_prefix("part-0");

        let store_a = Arc::new(LanceIndexStore::with_format_version(
            Storage::local().into(),
            dir_a.clone(),
            shared_cache.clone(),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let store_b = Arc::new(LanceIndexStore::with_format_version(
            Storage::local().into(),
            dir_b.clone(),
            shared_cache.clone(),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));

        let path = "part_0_docs.lance";
        let n = PartitionDocuments::SPARSE_ADDRESS_MIN_PARTITION_DOCS + 1;
        let lens = UInt32Array::from(vec![10u32; n]);
        let total_tokens = (10 * n as u64).to_string();
        let addrs_a: Vec<u64> = (0..n as u64).map(|i| (4u64 << 32) | i).collect();
        let addrs_b: Vec<u64> = (0..n as u64).map(|i| (9u64 << 32) | i).collect();
        write_documents(
            store_a.as_ref(),
            path,
            UInt64Array::from(addrs_a),
            lens.clone(),
            Some(&total_tokens),
        )
        .await;
        write_documents(
            store_b.as_ref(),
            path,
            UInt64Array::from(addrs_b),
            lens,
            Some(&total_tokens),
        )
        .await;

        // 1. Prewarm directory A into the shared `part-0` cache so DocRowIdsKey(0)
        //    is occupied by directory A's foreign column.
        let docs_a = open_documents(store_a.clone(), path, &part_cache, None)
            .await
            .unwrap();
        docs_a.prewarm().await.unwrap();
        assert!(
            part_cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );

        let docs_b = open_documents(store_b.clone(), path, &part_cache, None)
            .await
            .unwrap();
        let sample_ids = [DocId::new(0), DocId::new(1024), DocId::new((n - 1) as u32)];
        let expected_b: Vec<u64> = sample_ids
            .iter()
            .map(|id| (9u64 << 32) | id.as_usize() as u64)
            .collect();
        let full_col_bytes = n * std::mem::size_of::<u64>();

        // 2. Tight finite pool (< full 8*N column): both Attempt 1 and StoredIds
        //    MUST ignore directory A's foreign DocRowIdsKey, stay on the sparse
        //    path with bounded I/O and bounded pool admission, and return B's rows.
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        assert!(512 * 1024 < full_col_bytes);

        let io_attempt1 = IoStats::new();
        let got_attempt1 = docs_b
            .resolve_addresses_with_pool_and_io_stats(
                &sample_ids,
                Some(&tight_pool),
                Some(io_attempt1.recorder()),
            )
            .await
            .unwrap();
        assert_eq!(got_attempt1, expected_b);
        assert_eq!(tight_pool.reserved(), 0);
        assert!(!docs_b.projection_resident());
        assert!(
            (io_attempt1.snapshot().bytes_read as usize) < full_col_bytes / 4,
            "Attempt 1 sparse read should not fall back to full column (read {} vs full {})",
            io_attempt1.snapshot().bytes_read,
            full_col_bytes
        );

        // 3. Ample finite pool (> full 8*N column): StoredIds with a foreign
        //    DocRowIdsKey(0) MUST still take the sparse crossover instead of
        //    loading B's full 8*N column.
        let docs_b_stored = open_documents(store_b.clone(), path, &part_cache, None)
            .await
            .unwrap();
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let fresh_ids = [DocId::new(4096), DocId::new(131_072)];
        let expected_fresh: Vec<u64> = fresh_ids
            .iter()
            .map(|id| (9u64 << 32) | id.as_usize() as u64)
            .collect();
        let io_stored = IoStats::new();
        let got_stored = docs_b_stored
            .resolve_stored_ids_addresses_with_pool(
                &fresh_ids,
                Some(&ample_pool),
                Some(io_stored.recorder()),
            )
            .await
            .unwrap();
        assert_eq!(got_stored, expected_fresh);
        assert_eq!(ample_pool.reserved(), 0);
        assert!(!docs_b_stored.projection_resident());
        assert!(
            (io_stored.snapshot().bytes_read as usize) < full_col_bytes / 4,
            "StoredIds sparse crossover should not load full column (read {} vs full {})",
            io_stored.snapshot().bytes_read,
            full_col_bytes
        );

        // 4. Tight finite pool on a small partition (`<= SPARSE_ADDRESS_MIN_PARTITION_DOCS`)
        //    forces Attempt 1 onto the full-read fallback path. Under a finite pool
        //    smaller than `address_projection_decode_bytes()`, it MUST honor the
        //    pool via `address_projection_for_search` and fall back to budgeted
        //    sparse reads rather than performing an unbudgeted full-column read.
        let small_n = 32_768usize;
        let small_path = "part_0_small_docs.lance";
        let small_lens = UInt32Array::from(vec![5u32; small_n]);
        let small_tokens = (5 * small_n as u64).to_string();
        let small_addrs: Vec<u64> = (0..small_n as u64).map(|i| (11u64 << 32) | i).collect();
        write_documents(
            store_b.as_ref(),
            small_path,
            UInt64Array::from(small_addrs),
            small_lens,
            Some(&small_tokens),
        )
        .await;
        let docs_small = open_documents(store_b, small_path, &part_cache, None)
            .await
            .unwrap();
        let small_full_bytes = docs_small.address_projection_decode_bytes();
        let small_tight_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(small_full_bytes / 2));
        let small_ids = [
            DocId::new(0),
            DocId::new(1024),
            DocId::new((small_n - 1) as u32),
        ];
        let expected_small: Vec<u64> = small_ids
            .iter()
            .map(|id| (11u64 << 32) | id.as_usize() as u64)
            .collect();
        let got_small = docs_small
            .resolve_addresses_with_pool_and_io_stats(&small_ids, Some(&small_tight_pool), None)
            .await
            .unwrap();
        assert_eq!(got_small, expected_small);
        assert_eq!(small_tight_pool.reserved(), 0);
        assert!(!docs_small.projection_resident());
    }
}
