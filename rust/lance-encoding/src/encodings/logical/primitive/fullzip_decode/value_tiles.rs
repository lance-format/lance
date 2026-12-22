// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Aligned Buffer 0 tile caching for [`FullZipScheduler`].
//!
//! Blob v2 descriptor columns store lightweight pointers in Buffer 0 while
//! keeping payloads out-of-line or in sidecar objects. Caching aligned Buffer 0
//! tiles in the file-scoped [`LanceCache`] turns warm random point reads into
//! zero-I/O memory slices, avoiding a second round trip to object storage
//! before reading payload bytes.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use bytes::{Bytes, BytesMut};
use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use lance_core::cache::{
    CacheKey, CacheKeySchema, Context, DeepSizeOf, ImmediateCacheLookup, KeyBuilder, WeakLanceCache,
};
use lance_core::error::CloneableError;
use lance_core::{Error, Result};

use crate::EncodingsIo;
use crate::buffer::LanceBuffer;

/// Default aligned tile size for cloud / high-latency object storage (64 KiB).
///
/// At 16 B per fixed-width Blob v2 descriptor, one tile holds 4,096 rows and
/// matches typical cloud object-store request quantum with negligible transfer
/// overhead compared to a 16 B range read.
pub(super) const DEFAULT_VALUE_TILE_BYTES: u64 = 64 * 1024;

/// Smaller tile size when the underlying I/O reports a small local block size
/// (`<= 4 KiB`), holding 1,024 fixed-width 16 B descriptors per tile.
pub(super) const LOCAL_VALUE_TILE_BYTES: u64 = 16 * 1024;

/// Coalescing gap threshold at or below which storage is treated as local
/// low-latency storage for tile sizing.
const LOCAL_IO_QUANTUM_MAX_BYTES: u64 = 4 * 1024;

/// Pages whose Buffer 0 is at most this large are cached as a single whole-page
/// tile on first miss (e.g., 25k x 16 B = 400 KiB fits in one GET).
pub(super) const SMALL_PAGE_DIRECT_TILE_MAX_BYTES: u64 = 512 * 1024;

/// Maximum uncached tile bytes expanded per column read job.
///
/// Shared across every page touched by a single `StructuralPrimitiveFieldSchedulingJob`
/// so high-fanout scattered takes on billion-row tables cannot amplify across
/// hundreds of pages; tiles touched by multiple ranges are filled first, and
/// misses beyond this budget fall back to exact remote range reads.
pub(in super::super) const MAX_TILE_FILL_BYTES_PER_READ: u64 = 4 * 1024 * 1024;

/// Maximum fraction of total cache capacity a single tile entry may occupy.
///
/// Prevents inserting tiles that would immediately thrash small caches.
const MAX_TILE_CACHE_FRACTION_DIVISOR: usize = 4;

/// Maximum fraction of bounded `io_buffer_size` that tile expansion may use in
/// a single scheduling call.
const IO_BUFFER_BUDGET_DIVISOR: u64 = 4;

type SharedTileFuture =
    Shared<BoxFuture<'static, std::result::Result<Arc<FullZipValueTile>, CloneableError>>>;

/// Deduplicates concurrent cold single-tile loads on a shared page scheduler
/// while submitting the leader's read synchronously during scheduling.
///
/// Entries are stored as [`Weak`] references owned by active callers so
/// cancelling a scheduled load before or during polling immediately drops the
/// underlying I/O future (and any backpressure reservation it holds) and
/// removes the entry without forming a reference cycle.
#[derive(Debug, Default)]
pub(super) struct InFlightValueTiles {
    loads: Mutex<HashMap<Range<u64>, Weak<SharedTileEntry>>>,
}

struct SharedTileEntry {
    future: SharedTileFuture,
    in_flight: Weak<InFlightValueTiles>,
    range: Range<u64>,
}

impl Drop for SharedTileEntry {
    fn drop(&mut self) {
        if let Some(in_flight) = self.in_flight.upgrade() {
            in_flight.remove_if_dead(&self.range);
        }
    }
}

enum TileLoadStart {
    /// Tile was already populated in the synchronous cache by a concurrent
    /// reader between the initial miss probe and acquiring the in-flight lock.
    CacheHit(Arc<FullZipValueTile>),
    /// Joined an active leader's in-flight load.
    Joined(Arc<SharedTileEntry>),
    /// Started a new leader load synchronously into `io`.
    Started(Arc<SharedTileEntry>),
}

impl InFlightValueTiles {
    fn get(&self, range: &Range<u64>) -> Option<Arc<SharedTileEntry>> {
        let mut loads = self
            .loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match loads.get(range).and_then(Weak::upgrade) {
            Some(entry) => Some(entry),
            None => {
                loads.remove(range);
                None
            }
        }
    }

    /// Atomically joins a live in-flight load, serves a concurrent synchronous
    /// cache fill, or invokes `start_io` while holding the map lock so
    /// concurrent cold callers never race to submit duplicate I/O for the same
    /// tile.
    fn get_or_start(
        self: &Arc<Self>,
        range: Range<u64>,
        cache: WeakLanceCache,
        start_io: impl FnOnce(&Range<u64>) -> BoxFuture<'static, Result<Vec<Bytes>>>,
    ) -> TileLoadStart {
        let mut loads = self
            .loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = loads.get(&range).and_then(Weak::upgrade) {
            return TileLoadStart::Joined(existing);
        }
        // Re-check the synchronous cache under the lock in case a previous
        // leader completed, inserted into the cache, and dropped its entry
        // after our initial miss probe.
        let key = FullZipValueTileKey::from_range(&range);
        if let ImmediateCacheLookup::Hit(tile) = cache.probe_immediate_with_key(&key) {
            return TileLoadStart::CacheHit(tile);
        }

        let io_fut = start_io(&range);
        let key_range = range.clone();
        let future = async move {
            let mut buffers = io_fut.await.map_err(CloneableError::new)?;
            let bytes = buffers.pop().ok_or_else(|| {
                CloneableError::new(Error::io(format!(
                    "Full-zip value tile read returned no buffer for range {key_range:?}"
                )))
            })?;
            let tile = validate_and_own_tile(&key_range, bytes).map_err(CloneableError::new)?;
            let key = FullZipValueTileKey::from_range(&key_range);
            cache.insert_with_key(&key, tile.clone()).await;
            Ok(tile)
        }
        .boxed()
        .shared();

        let entry = Arc::new(SharedTileEntry {
            future,
            in_flight: Arc::downgrade(self),
            range: range.clone(),
        });
        loads.insert(range, Arc::downgrade(&entry));
        TileLoadStart::Started(entry)
    }

    fn remove_if_dead(&self, range: &Range<u64>) {
        let mut loads = self
            .loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if loads
            .get(range)
            .is_some_and(|weak| weak.strong_count() == 0)
        {
            loads.remove(range);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Result of scheduling Buffer 0 byte ranges through the value tile cache.
pub(super) enum ValueTileSchedule {
    /// Every requested range was served synchronously from resident RAM tiles.
    Ready(VecDeque<LanceBuffer>),
    /// At least one tile missed synchronous lookup and must be awaited.
    Pending(BoxFuture<'static, Result<VecDeque<LanceBuffer>>>),
}

#[derive(Debug, Clone)]
pub(super) struct ValueTileConfig {
    pub(super) default_tile_bytes: u64,
    pub(super) local_tile_bytes: u64,
    pub(super) small_page_direct_max_bytes: u64,
    pub(super) max_fill_bytes_per_read: u64,
}

impl Default for ValueTileConfig {
    fn default() -> Self {
        Self {
            default_tile_bytes: DEFAULT_VALUE_TILE_BYTES,
            local_tile_bytes: LOCAL_VALUE_TILE_BYTES,
            small_page_direct_max_bytes: SMALL_PAGE_DIRECT_TILE_MAX_BYTES,
            max_fill_bytes_per_read: MAX_TILE_FILL_BYTES_PER_READ,
        }
    }
}

#[derive(Debug, Clone)]
struct FullZipValueTile(Bytes);

impl DeepSizeOf for FullZipValueTile {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.0.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FullZipValueTileKey {
    start: u64,
    end: u64,
}

impl FullZipValueTileKey {
    fn from_range(range: &Range<u64>) -> Self {
        Self {
            start: range.start,
            end: range.end,
        }
    }
}

impl CacheKey for FullZipValueTileKey {
    type ValueType = FullZipValueTile;

    fn key(&self) -> Cow<'_, str> {
        format!("fullzip_value_tile/{}/{}", self.start, self.end).into()
    }

    fn type_name() -> &'static str {
        "FullZipValueTile"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.encoding.fullzip-value-tile", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.start);
        builder.write_u64(self.end);
    }
}

enum TileProbe {
    Hit(Arc<FullZipValueTile>),
    Miss { range: Range<u64>, hit_count: usize },
    Deferred { range: Range<u64> },
}

enum RangePlan {
    Empty,
    Tiled {
        range: Range<u64>,
        first_tile: u64,
        last_tile: u64,
    },
    DirectRemote {
        direct_idx: usize,
    },
}

/// Schedule Buffer 0 `byte_ranges` through aligned tile caching in `cache`.
///
/// Returns `Ok(None)` when tile caching is inapplicable or bypassed (for
/// example dropped/zero-capacity cache, whole-buffer scan, or tiny cache
/// capacity), signaling the caller to issue a normal uncached remote read.
#[allow(clippy::too_many_arguments)]
pub(super) fn schedule_cached_value_ranges(
    byte_ranges: &[Range<u64>],
    data_buf_position: u64,
    data_buf_size: u64,
    cache: &WeakLanceCache,
    in_flight: &Arc<InFlightValueTiles>,
    io: &Arc<dyn EncodingsIo>,
    priority: u64,
    tile_fill_budget: Option<&Arc<AtomicU64>>,
    allow_full_buffer: bool,
) -> Result<Option<ValueTileSchedule>> {
    schedule_cached_value_ranges_with_config(
        byte_ranges,
        data_buf_position,
        data_buf_size,
        cache,
        in_flight,
        io,
        priority,
        tile_fill_budget,
        allow_full_buffer,
        &ValueTileConfig::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn schedule_cached_value_ranges_with_config(
    byte_ranges: &[Range<u64>],
    data_buf_position: u64,
    data_buf_size: u64,
    cache: &WeakLanceCache,
    in_flight: &Arc<InFlightValueTiles>,
    io: &Arc<dyn EncodingsIo>,
    priority: u64,
    tile_fill_budget: Option<&Arc<AtomicU64>>,
    allow_full_buffer: bool,
    config: &ValueTileConfig,
) -> Result<Option<ValueTileSchedule>> {
    if data_buf_size == 0 || byte_ranges.is_empty() || !cache.is_enabled() {
        return Ok(None);
    }
    let cache_capacity = cache.capacity_bytes();

    let data_buf_end = data_buf_position.checked_add(data_buf_size).ok_or_else(|| {
        Error::corrupt_file_named(
            "full_zip_layout",
            format!(
                "Full-zip data buffer range overflows u64: position={data_buf_position}, size={data_buf_size}"
            ),
        )
    })?;

    let mut total_requested = 0_u64;
    for range in byte_ranges {
        if range.start > range.end || range.start < data_buf_position || range.end > data_buf_end {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Requested full-zip byte range {range:?} is outside data buffer {data_buf_position}..{data_buf_end}"
                ),
            ));
        }
        total_requested = total_requested
            .checked_add(range.end - range.start)
            .ok_or_else(|| {
                Error::corrupt_file_named(
                    "full_zip_layout",
                    "Requested full-zip byte range total overflows u64",
                )
            })?;
    }

    // Whole-buffer sequential reads bypass the tile cache unless the caller
    // explicitly proved this is a point lookup on a sparse outer page whose
    // materialized value buffer is small (for example a single non-null row).
    if total_requested == 0
        || (total_requested >= data_buf_size
            && (!allow_full_buffer || data_buf_size > config.small_page_direct_max_bytes))
    {
        return Ok(None);
    }

    let cache_tile_limit = cache_capacity.map(|cap| cap / MAX_TILE_CACHE_FRACTION_DIVISOR);
    let io_buffer_size = io.io_buffer_size();
    let prefetch_limit = io.max_single_prefetch_size();
    // When the file scheduler reports an I/O budget and explicitly disables
    // prefetch (for example under a session `ReadMemoryBudget`), never expand
    // uncached ranges into larger tiles; resident RAM hits may still be served.
    let prefetch_disabled = io_buffer_size.is_some() && prefetch_limit.is_none();
    let io_budget_cap = match io_buffer_size {
        Some(budget) if budget > 0 => Some(budget / IO_BUFFER_BUDGET_DIVISOR),
        _ => None,
    };

    let base_tile_bytes = choose_base_tile_bytes(io.coalesce_gap(), config);
    let mut small_page_limit = config.small_page_direct_max_bytes;
    if let Some(io_cap) = io_budget_cap {
        small_page_limit = small_page_limit.min(io_cap);
    }
    if let Some(limit) = prefetch_limit {
        small_page_limit = small_page_limit.min(limit);
    }
    let small_page_fits_cache = cache_tile_limit
        .is_none_or(|limit| usize::try_from(data_buf_size).is_ok_and(|sz| sz <= limit));

    let tile_bytes = if data_buf_size <= small_page_limit && small_page_fits_cache {
        data_buf_size
    } else {
        base_tile_bytes.min(data_buf_size)
    };
    if tile_bytes == 0 {
        return Ok(None);
    }
    if cache_tile_limit
        .is_some_and(|limit| usize::try_from(tile_bytes).ok().is_none_or(|sz| sz > limit))
    {
        return Ok(None);
    }
    if !prefetch_disabled && io_budget_cap.is_some_and(|cap| cap < tile_bytes) {
        return Ok(None);
    }
    if prefetch_limit.is_some_and(|limit| limit < tile_bytes) {
        return Ok(None);
    }

    let mut fill_budget = if prefetch_disabled {
        0
    } else {
        config.max_fill_bytes_per_read
    };
    if let Some(io_cap) = io_budget_cap {
        fill_budget = fill_budget.min(io_cap);
    }
    if let Some(limit) = prefetch_limit {
        fill_budget = fill_budget.min(limit);
    }
    if let Some(cap) = cache_capacity {
        fill_budget = fill_budget.min((cap / 2) as u64);
    }

    // Phase 1: Synchronous cache probe for every tile touched by `byte_ranges`.
    let mut tile_probes: HashMap<u64, TileProbe> = HashMap::new();
    let mut range_spans: Vec<Option<(Range<u64>, u64, u64)>> =
        Vec::with_capacity(byte_ranges.len());
    let mut any_miss = false;
    let mut any_deferred = false;

    for range in byte_ranges {
        if range.is_empty() {
            range_spans.push(None);
            continue;
        }
        let rel_start = range.start - data_buf_position;
        let rel_end = range.end - data_buf_position;
        let first_tile = rel_start / tile_bytes;
        let last_tile = (rel_end - 1) / tile_bytes;

        for tile_idx in first_tile..=last_tile {
            let entry = tile_probes.entry(tile_idx).or_insert_with(|| {
                let tile_range =
                    tile_byte_range(data_buf_position, data_buf_size, tile_idx, tile_bytes);
                let key = FullZipValueTileKey::from_range(&tile_range);
                match cache.probe_immediate_with_key(&key) {
                    ImmediateCacheLookup::Hit(tile) => TileProbe::Hit(tile),
                    ImmediateCacheLookup::Miss => TileProbe::Miss {
                        range: tile_range,
                        hit_count: 0,
                    },
                    ImmediateCacheLookup::Deferred => TileProbe::Deferred { range: tile_range },
                }
            });
            match entry {
                TileProbe::Hit(_) => {}
                TileProbe::Miss { hit_count, .. } => {
                    any_miss = true;
                    *hit_count += 1;
                }
                TileProbe::Deferred { .. } => {
                    any_deferred = true;
                }
            }
        }
        range_spans.push(Some((range.clone(), first_tile, last_tile)));
    }

    // Fast path: every touched tile is resident in RAM. Slice synchronously
    // with zero I/O submissions and zero async cache lookups.
    if !any_miss && !any_deferred {
        let mut resident_tiles = HashMap::with_capacity(tile_probes.len());
        for (tile_idx, probe) in tile_probes {
            if let TileProbe::Hit(tile) = probe {
                resident_tiles.insert(tile_idx, tile);
            }
        }
        let buffers =
            assemble_from_tiles(&range_spans, &resident_tiles, data_buf_position, tile_bytes)?;
        return Ok(Some(ValueTileSchedule::Ready(buffers)));
    }

    // Async-only backend (for example Moka or a tiered disk cache): probe all
    // touched tiles asynchronously FIRST before applying the cold-fill budget
    // so warm entries are never evicted into remote reads, and issue actual
    // misses with bypass-backpressure so late submission cannot deadlock
    // against sibling columns holding bounded I/O budget.
    if any_deferred {
        if prefetch_disabled {
            // Avoid async miss scheduling overhead when prefetch is disabled
            // and the backend cannot answer synchronously.
            return Ok(None);
        }
        let mut resident_tiles = HashMap::new();
        let mut deferred_tiles = Vec::new();
        for (tile_idx, probe) in tile_probes {
            match probe {
                TileProbe::Hit(tile) => {
                    resident_tiles.insert(tile_idx, tile);
                }
                TileProbe::Deferred { range } | TileProbe::Miss { range, .. } => {
                    deferred_tiles.push((tile_idx, range));
                }
            }
        }
        deferred_tiles.sort_by_key(|(tile_idx, _)| *tile_idx);
        let cache = cache.clone();
        let async_io = io.with_bypass_backpressure().unwrap_or_else(|| io.clone());
        let shared_budget = tile_fill_budget.cloned();
        let fut = async move {
            load_deferred_tiles_and_assemble(
                range_spans,
                resident_tiles,
                deferred_tiles,
                data_buf_position,
                tile_bytes,
                fill_budget,
                cache_tile_limit,
                shared_budget,
                cache,
                async_io,
                priority,
            )
            .await
        }
        .boxed();
        return Ok(Some(ValueTileSchedule::Pending(fut)));
    }

    // Synchronous backend (`QuickCacheBackend`): every hit/miss is known right
    // now inside `schedule_ranges`. Plan budgeted tile fills and submit ALL
    // needed reads synchronously into `io` (`RequestBatch`) so cold tile reads
    // preserve scheduling order, cross-column coalescing, `pending_bytes()`
    // accounting, and cannot deadlock under bounded I/O backpressure.
    let mut resident_tiles = HashMap::new();
    let mut miss_tiles = HashMap::new();
    for (tile_idx, probe) in tile_probes {
        match probe {
            TileProbe::Hit(tile) => {
                resident_tiles.insert(tile_idx, tile);
            }
            TileProbe::Miss { range, .. } => {
                miss_tiles.insert(tile_idx, range);
            }
            TileProbe::Deferred { .. } => unreachable!(),
        }
    }

    let planned = plan_tile_fills(
        &range_spans,
        &resident_tiles,
        &miss_tiles,
        tile_bytes,
        fill_budget,
        cache_tile_limit,
        tile_fill_budget.map(Arc::as_ref),
    );
    let Some(planned) = planned else {
        return Ok(None);
    };

    // Fast single-tile cold miss: atomically join an existing in-flight load,
    // serve a concurrent cache fill, or submit a new leader load synchronously
    // into `io` so concurrent cold readers deduplicate into one remote GET.
    if planned.tiles_to_fill.len() == 1 && planned.direct_remote_ranges.is_empty() {
        let (tile_idx, tile_range) = planned.tiles_to_fill.into_iter().next().ok_or_else(|| {
            Error::internal("Missing single full-zip tile entry during synchronous load")
        })?;
        let (entry, is_leader) =
            match in_flight.get_or_start(tile_range.clone(), cache.clone(), |range| {
                io.submit_request(vec![range.clone()], priority)
            }) {
                TileLoadStart::CacheHit(tile) => {
                    if let Some(shared) = tile_fill_budget {
                        shared.fetch_add(tile_range.end - tile_range.start, Ordering::AcqRel);
                    }
                    resident_tiles.insert(tile_idx, tile);
                    let assembled = assemble_planned(
                        &planned.plans,
                        &resident_tiles,
                        &[],
                        data_buf_position,
                        tile_bytes,
                    )?;
                    return Ok(Some(ValueTileSchedule::Ready(assembled)));
                }
                TileLoadStart::Joined(entry) => (entry, false),
                TileLoadStart::Started(entry) => (entry, true),
            };
        let retry_io =
            (!is_leader).then(|| io.with_bypass_backpressure().unwrap_or_else(|| io.clone()));
        let cache = cache.clone();
        let plans = planned.plans;
        let load_fut = async move {
            let result = entry.future.clone().await;
            drop(entry);
            let tile = match result {
                Ok(tile) => tile,
                Err(err) if is_leader => return Err(err.into_inner()),
                Err(_) => {
                    let fallback_io = retry_io.as_ref().ok_or_else(|| {
                        Error::internal("Missing retry I/O for cancelled in-flight tile")
                    })?;
                    fetch_and_cache_single_tile(&tile_range, fallback_io, &cache, priority).await?
                }
            };
            resident_tiles.insert(tile_idx, tile);
            assemble_planned(&plans, &resident_tiles, &[], data_buf_position, tile_bytes)
        }
        .boxed();
        return Ok(Some(ValueTileSchedule::Pending(load_fut)));
    }

    // Separate tiles already in flight on this page scheduler (singleflight
    // followers) from newly missing tiles that we submit synchronously now.
    let mut joined_in_flight: Vec<(u64, Range<u64>, Arc<SharedTileEntry>)> = Vec::new();
    let mut new_tiles: Vec<(u64, Range<u64>)> = Vec::new();
    for (tile_idx, tile_range) in planned.tiles_to_fill {
        if let Some(entry) = in_flight.get(&tile_range) {
            joined_in_flight.push((tile_idx, tile_range, entry));
        } else {
            let key = FullZipValueTileKey::from_range(&tile_range);
            if let ImmediateCacheLookup::Hit(tile) = cache.probe_immediate_with_key(&key) {
                if let Some(shared) = tile_fill_budget {
                    shared.fetch_add(tile_range.end - tile_range.start, Ordering::AcqRel);
                }
                resident_tiles.insert(tile_idx, tile);
            } else {
                new_tiles.push((tile_idx, tile_range));
            }
        }
    }

    if joined_in_flight.is_empty()
        && new_tiles.is_empty()
        && planned.direct_remote_ranges.is_empty()
    {
        let assembled = assemble_planned(
            &planned.plans,
            &resident_tiles,
            &[],
            data_buf_position,
            tile_bytes,
        )?;
        return Ok(Some(ValueTileSchedule::Ready(assembled)));
    }

    // Submit all newly missing tiles and direct fallback ranges synchronously
    // in one non-overlapping, offset-sorted `io.submit_request` call inside
    // `schedule_ranges`.
    let num_new_tiles = new_tiles.len();
    let num_direct = planned.direct_remote_ranges.len();
    let batch_req = if num_new_tiles > 0 || num_direct > 0 {
        let sorted = build_sorted_batch(&new_tiles, &planned.direct_remote_ranges)?;
        let expected_ranges = sorted.ranges.clone();
        let fut = io.submit_request(sorted.ranges, priority);
        Some((fut, expected_ranges, sorted.slots))
    } else {
        None
    };

    let retry_io = if !joined_in_flight.is_empty() {
        Some(io.with_bypass_backpressure().unwrap_or_else(|| io.clone()))
    } else {
        None
    };
    let cache = cache.clone();
    let plans = planned.plans;
    let load_fut = async move {
        // Resolve any joined singleflight tiles; if a leader's batch was
        // dropped before flushing, transparently retry this tile once.
        for (tile_idx, tile_range, entry) in joined_in_flight {
            let result = entry.future.clone().await;
            drop(entry);
            let tile = match result {
                Ok(tile) => tile,
                Err(_) => {
                    let fallback_io = retry_io.as_ref().ok_or_else(|| {
                        Error::internal("Missing retry I/O for cancelled in-flight tile")
                    })?;
                    fetch_and_cache_single_tile(&tile_range, fallback_io, &cache, priority).await?
                }
            };
            resident_tiles.insert(tile_idx, tile);
        }

        let direct_buffers = if let Some((batch_fut, expected_ranges, slots)) = batch_req {
            let loaded = batch_fut.await?;
            let (tile_buffers, direct_buffers) =
                scatter_batch_results(loaded, &expected_ranges, &slots, num_new_tiles, num_direct)?;
            for ((tile_idx, tile_range), bytes) in new_tiles.into_iter().zip(tile_buffers) {
                let tile = validate_and_own_tile(&tile_range, bytes)?;
                let key = FullZipValueTileKey::from_range(&tile_range);
                cache.insert_with_key(&key, tile.clone()).await;
                resident_tiles.insert(tile_idx, tile);
            }
            direct_buffers
        } else {
            Vec::new()
        };

        assemble_planned(
            &plans,
            &resident_tiles,
            &direct_buffers,
            data_buf_position,
            tile_bytes,
        )
    }
    .boxed();

    Ok(Some(ValueTileSchedule::Pending(load_fut)))
}

struct PlannedTileReads {
    plans: Vec<RangePlan>,
    tiles_to_fill: Vec<(u64, Range<u64>)>,
    direct_remote_ranges: Vec<Range<u64>>,
}

/// Plan which missing tiles are admitted within budget and which ranges fall
/// back to exact remote reads. Returns `None` when no range uses tiles.
fn plan_tile_fills(
    range_spans: &[Option<(Range<u64>, u64, u64)>],
    resident_tiles: &HashMap<u64, Arc<FullZipValueTile>>,
    miss_tiles: &HashMap<u64, Range<u64>>,
    tile_bytes: u64,
    fill_budget: u64,
    cache_tile_limit: Option<usize>,
    shared_budget: Option<&AtomicU64>,
) -> Option<PlannedTileReads> {
    let max_expandable_range_bytes = tile_bytes.saturating_mul(2);

    // Large contiguous ranges (> 2 tiles) that missed RAM are not tile-expanded.
    let mut expandable_tile_hits: HashMap<u64, (Range<u64>, usize)> = HashMap::new();
    for span in range_spans.iter().flatten() {
        let (range, first_tile, last_tile) = span;
        if range.end - range.start > max_expandable_range_bytes {
            continue;
        }
        for tile_idx in *first_tile..=*last_tile {
            if let Some(tile_range) = miss_tiles.get(&tile_idx) {
                expandable_tile_hits
                    .entry(tile_idx)
                    .and_modify(|(_, count)| *count += 1)
                    .or_insert_with(|| (tile_range.clone(), 1));
            }
        }
    }

    let mut effective_budget = fill_budget;
    if let Some(shared) = shared_budget {
        effective_budget = effective_budget.min(shared.load(Ordering::Acquire));
    }

    // Prioritize tiles referenced by multiple ranges in this read, breaking
    // ties by ascending file offset for sequential coalescing.
    let mut ranked_misses: Vec<(u64, Range<u64>, usize)> = expandable_tile_hits
        .into_iter()
        .map(|(tile_idx, (range, hits))| (tile_idx, range, hits))
        .collect();
    ranked_misses.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut candidate_tiles: HashMap<u64, Range<u64>> = HashMap::new();
    let mut planned_bytes = 0_u64;
    for (tile_idx, tile_range, _) in ranked_misses {
        let tile_len = tile_range.end - tile_range.start;
        if cache_tile_limit
            .is_some_and(|limit| usize::try_from(tile_len).ok().is_none_or(|sz| sz > limit))
        {
            continue;
        }
        if planned_bytes.saturating_add(tile_len) <= effective_budget {
            planned_bytes += tile_len;
            candidate_tiles.insert(tile_idx, tile_range);
        }
    }

    // Keep only candidate tiles actually needed by ranges whose every spanned
    // tile is either resident or admitted (avoiding orphaned tile loads).
    let mut used_tiles: HashMap<u64, Range<u64>> = HashMap::new();
    for span in range_spans.iter().flatten() {
        let (_, first_tile, last_tile) = span;
        let all_covered = (*first_tile..=*last_tile).all(|tile_idx| {
            resident_tiles.contains_key(&tile_idx) || candidate_tiles.contains_key(&tile_idx)
        });
        if all_covered {
            for tile_idx in *first_tile..=*last_tile {
                if let Some(tile_range) = candidate_tiles.get(&tile_idx) {
                    used_tiles
                        .entry(tile_idx)
                        .or_insert_with(|| tile_range.clone());
                }
            }
        }
    }

    // Atomically charge the final pruned tile bytes against `shared_budget`.
    let mut admitted_tiles = used_tiles;
    if let Some(shared) = shared_budget
        && !admitted_tiles.is_empty()
    {
        let total_needed: u64 = admitted_tiles.values().map(|r| r.end - r.start).sum();
        if !try_claim_shared_budget(shared, total_needed) {
            // Contended budget: greedily claim tile-by-tile in ascending order.
            let mut ordered: Vec<(u64, Range<u64>)> = admitted_tiles.into_iter().collect();
            ordered.sort_by_key(|(idx, _)| *idx);
            let mut claimed = HashMap::new();
            for (tile_idx, tile_range) in ordered {
                if try_claim_shared_budget(shared, tile_range.end - tile_range.start) {
                    claimed.insert(tile_idx, tile_range);
                }
            }
            admitted_tiles = claimed;
        }
    }

    // Build final range plans and prune any tile orphaned after contended claim.
    let mut plans = Vec::with_capacity(range_spans.len());
    let mut direct_remote_ranges = Vec::new();
    let mut final_tiles: HashMap<u64, Range<u64>> = HashMap::new();
    let mut any_tiled_range = false;

    for span in range_spans {
        let Some((range, first_tile, last_tile)) = span else {
            plans.push(RangePlan::Empty);
            continue;
        };
        let all_tiled = (*first_tile..=*last_tile).all(|tile_idx| {
            resident_tiles.contains_key(&tile_idx) || admitted_tiles.contains_key(&tile_idx)
        });
        if all_tiled {
            any_tiled_range = true;
            for tile_idx in *first_tile..=*last_tile {
                if let Some(tile_range) = admitted_tiles.get(&tile_idx) {
                    final_tiles
                        .entry(tile_idx)
                        .or_insert_with(|| tile_range.clone());
                }
            }
            plans.push(RangePlan::Tiled {
                range: range.clone(),
                first_tile: *first_tile,
                last_tile: *last_tile,
            });
        } else {
            let direct_idx = direct_remote_ranges.len();
            direct_remote_ranges.push(range.clone());
            plans.push(RangePlan::DirectRemote { direct_idx });
        }
    }

    if let Some(shared) = shared_budget {
        let refunded: u64 = admitted_tiles
            .iter()
            .filter(|(idx, _)| !final_tiles.contains_key(idx))
            .map(|(_, r)| r.end - r.start)
            .sum();
        if refunded > 0 {
            shared.fetch_add(refunded, Ordering::AcqRel);
        }
    }

    if !any_tiled_range {
        return None;
    }

    let mut tiles_to_fill: Vec<(u64, Range<u64>)> = final_tiles.into_iter().collect();
    tiles_to_fill.sort_by_key(|(tile_idx, _)| *tile_idx);

    Some(PlannedTileReads {
        plans,
        tiles_to_fill,
        direct_remote_ranges,
    })
}

fn try_claim_shared_budget(shared: &AtomicU64, bytes: u64) -> bool {
    if bytes == 0 {
        return true;
    }
    shared
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            current.checked_sub(bytes)
        })
        .is_ok()
}

#[derive(Debug, Clone, Copy)]
enum BatchTarget {
    Tile(usize),
    Direct(usize),
}

#[derive(Debug, Clone)]
struct BatchSlot {
    merged_idx: usize,
    slice: Range<usize>,
    target: BatchTarget,
}

struct SortedBatchRequest {
    ranges: Vec<Range<u64>>,
    slots: Vec<BatchSlot>,
}

/// Combines tile fills and direct fallback ranges into strictly non-overlapping,
/// offset-sorted spans.
///
/// `LanceEncodingsIo` splits large ranges in place by `read_chunk_size` before
/// handing them to `FileScheduler`, which requires ascending `range.start`.
/// Merging strictly overlapping spans (`next.start < current.end`) guarantees
/// every post-split chunk remains sorted while avoiding duplicate reads of the
/// overlapped bytes.
fn build_sorted_batch(
    tiles: &[(u64, Range<u64>)],
    direct_ranges: &[Range<u64>],
) -> Result<SortedBatchRequest> {
    let total = tiles.len().saturating_add(direct_ranges.len());
    let mut entries: Vec<(Range<u64>, BatchTarget)> = Vec::with_capacity(total);
    for (idx, (_, range)) in tiles.iter().enumerate() {
        entries.push((range.clone(), BatchTarget::Tile(idx)));
    }
    for (idx, range) in direct_ranges.iter().enumerate() {
        entries.push((range.clone(), BatchTarget::Direct(idx)));
    }
    entries.sort_by_key(|(range, _)| (range.start, range.end));

    let mut ranges: Vec<Range<u64>> = Vec::with_capacity(total);
    let mut slots: Vec<BatchSlot> = Vec::with_capacity(total);
    for (range, target) in entries {
        if let Some(last) = ranges.last_mut()
            && range.start < last.end
        {
            let slice_start = usize::try_from(range.start - last.start).map_err(|_| {
                Error::internal(format!(
                    "Merged full-zip batch offset overflow for range {range:?} in {last:?}"
                ))
            })?;
            let slice_end = usize::try_from(range.end - last.start).map_err(|_| {
                Error::internal(format!(
                    "Merged full-zip batch end overflow for range {range:?} in {last:?}"
                ))
            })?;
            last.end = last.end.max(range.end);
            slots.push(BatchSlot {
                merged_idx: ranges.len() - 1,
                slice: slice_start..slice_end,
                target,
            });
        } else {
            let slice_end = usize::try_from(range.end - range.start).map_err(|_| {
                Error::internal(format!(
                    "Full-zip batch length overflow for range {range:?}"
                ))
            })?;
            let merged_idx = ranges.len();
            ranges.push(range);
            slots.push(BatchSlot {
                merged_idx,
                slice: 0..slice_end,
                target,
            });
        }
    }
    Ok(SortedBatchRequest { ranges, slots })
}

fn scatter_batch_results(
    loaded: Vec<Bytes>,
    expected_ranges: &[Range<u64>],
    slots: &[BatchSlot],
    num_tiles: usize,
    num_direct: usize,
) -> Result<(Vec<Bytes>, Vec<Bytes>)> {
    if loaded.len() != expected_ranges.len() {
        return Err(Error::io(format!(
            "Full-zip value tile batch returned {} buffers, expected {}",
            loaded.len(),
            expected_ranges.len(),
        )));
    }
    for (buf, expected_range) in loaded.iter().zip(expected_ranges) {
        let expected_len = expected_range.end - expected_range.start;
        if buf.len() as u64 != expected_len {
            return Err(Error::io(format!(
                "Full-zip value tile batch returned {} bytes for range {expected_range:?} (expected {expected_len})",
                buf.len(),
            )));
        }
    }
    let mut tile_buffers = vec![None; num_tiles];
    let mut direct_buffers = vec![None; num_direct];
    for slot in slots {
        let buf = loaded
            .get(slot.merged_idx)
            .ok_or_else(|| Error::internal("Merged full-zip batch slot out of bounds"))?;
        if slot.slice.end > buf.len() {
            return Err(Error::internal(format!(
                "Merged full-zip batch slice {:?} exceeds buffer len {}",
                slot.slice,
                buf.len()
            )));
        }
        let sliced = buf.slice(slot.slice.clone());
        match slot.target {
            BatchTarget::Tile(idx) => tile_buffers[idx] = Some(sliced),
            BatchTarget::Direct(idx) => direct_buffers[idx] = Some(sliced),
        }
    }
    let tile_buffers = tile_buffers
        .into_iter()
        .map(|buf| {
            buf.ok_or_else(|| Error::internal("Missing loaded buffer for full-zip value tile"))
        })
        .collect::<Result<Vec<_>>>()?;
    let direct_buffers = direct_buffers
        .into_iter()
        .map(|buf| {
            buf.ok_or_else(|| Error::internal("Missing loaded buffer for full-zip direct range"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((tile_buffers, direct_buffers))
}

async fn fetch_and_cache_single_tile(
    tile_range: &Range<u64>,
    io: &Arc<dyn EncodingsIo>,
    cache: &WeakLanceCache,
    priority: u64,
) -> Result<Arc<FullZipValueTile>> {
    let bytes = io.submit_single(tile_range.clone(), priority).await?;
    let tile = validate_and_own_tile(tile_range, bytes)?;
    let key = FullZipValueTileKey::from_range(tile_range);
    cache.insert_with_key(&key, tile.clone()).await;
    Ok(tile)
}

fn validate_and_own_tile(tile_range: &Range<u64>, bytes: Bytes) -> Result<Arc<FullZipValueTile>> {
    let expected_len = tile_range.end - tile_range.start;
    if bytes.len() as u64 != expected_len {
        return Err(Error::io(format!(
            "Full-zip value tile read returned {} bytes for range {tile_range:?} (expected {expected_len})",
            bytes.len(),
        )));
    }
    // Copy into an exact-sized allocation so a coalesced larger read buffer is
    // never retained inside the cache.
    Ok(Arc::new(FullZipValueTile(Bytes::copy_from_slice(&bytes))))
}

#[allow(clippy::too_many_arguments)]
async fn load_deferred_tiles_and_assemble(
    range_spans: Vec<Option<(Range<u64>, u64, u64)>>,
    mut resident_tiles: HashMap<u64, Arc<FullZipValueTile>>,
    deferred_tiles: Vec<(u64, Range<u64>)>,
    data_buf_position: u64,
    tile_bytes: u64,
    fill_budget: u64,
    cache_tile_limit: Option<usize>,
    shared_budget: Option<Arc<AtomicU64>>,
    cache: WeakLanceCache,
    io: Arc<dyn EncodingsIo>,
    priority: u64,
) -> Result<VecDeque<LanceBuffer>> {
    // Check EVERY touched tile in the async cache first so warm entries are
    // never bypassed by the cold-fill budget.
    let mut miss_tiles = HashMap::new();
    for (tile_idx, tile_range) in deferred_tiles {
        let key = FullZipValueTileKey::from_range(&tile_range);
        if let Some(tile) = cache.get_with_key(&key).await {
            resident_tiles.insert(tile_idx, tile);
        } else {
            miss_tiles.insert(tile_idx, tile_range);
        }
    }

    if miss_tiles.is_empty() {
        return assemble_from_tiles(&range_spans, &resident_tiles, data_buf_position, tile_bytes);
    }

    let planned = plan_tile_fills(
        &range_spans,
        &resident_tiles,
        &miss_tiles,
        tile_bytes,
        fill_budget,
        cache_tile_limit,
        shared_budget.as_deref(),
    );
    let Some(planned) = planned else {
        // Nothing tiled after budget accounting: fetch exact ranges directly.
        let mut exact_ranges = Vec::new();
        let mut positions = Vec::with_capacity(range_spans.len());
        for span in &range_spans {
            if let Some((range, _, _)) = span {
                positions.push(Some(exact_ranges.len()));
                exact_ranges.push(range.clone());
            } else {
                positions.push(None);
            }
        }
        let sorted = build_sorted_batch(&[], &exact_ranges)?;
        let expected_ranges = sorted.ranges.clone();
        let loaded = io.submit_request(sorted.ranges, priority).await?;
        let (_, direct_buffers) = scatter_batch_results(
            loaded,
            &expected_ranges,
            &sorted.slots,
            0,
            exact_ranges.len(),
        )?;
        let mut out = VecDeque::with_capacity(range_spans.len());
        for pos in positions {
            match pos {
                None => out.push_back(LanceBuffer::empty()),
                Some(idx) => out.push_back(LanceBuffer::from_bytes(direct_buffers[idx].clone(), 1)),
            }
        }
        return Ok(out);
    };

    let mut direct_buffers = Vec::new();
    if planned.tiles_to_fill.len() == 1 && planned.direct_remote_ranges.is_empty() {
        let (tile_idx, tile_range) = planned.tiles_to_fill.into_iter().next().ok_or_else(|| {
            Error::internal("Missing single full-zip tile entry during singleflight load")
        })?;
        let key = FullZipValueTileKey::from_range(&tile_range);
        let tile_range_for_load = tile_range.clone();
        let io_for_load = io.clone();
        let tile = cache
            .get_or_insert_with_key(key, || async move {
                let bytes = io_for_load
                    .submit_single(tile_range_for_load.clone(), priority)
                    .await?;
                let expected_len = tile_range_for_load.end - tile_range_for_load.start;
                if bytes.len() as u64 != expected_len {
                    return Err(Error::io(format!(
                        "Full-zip value tile read returned {} bytes for range {:?} (expected {})",
                        bytes.len(),
                        tile_range_for_load,
                        expected_len
                    )));
                }
                Ok(FullZipValueTile(Bytes::copy_from_slice(&bytes)))
            })
            .await?;
        resident_tiles.insert(tile_idx, tile);
    } else if !planned.tiles_to_fill.is_empty() || !planned.direct_remote_ranges.is_empty() {
        let num_tile_reads = planned.tiles_to_fill.len();
        let num_direct = planned.direct_remote_ranges.len();
        let sorted = build_sorted_batch(&planned.tiles_to_fill, &planned.direct_remote_ranges)?;
        let expected_ranges = sorted.ranges.clone();
        let loaded = io.submit_request(sorted.ranges, priority).await?;
        let (tile_buffers, direct) = scatter_batch_results(
            loaded,
            &expected_ranges,
            &sorted.slots,
            num_tile_reads,
            num_direct,
        )?;

        for ((tile_idx, tile_range), bytes) in planned.tiles_to_fill.into_iter().zip(tile_buffers) {
            let owned = validate_and_own_tile(&tile_range, bytes)?;
            let key = FullZipValueTileKey::from_range(&tile_range);
            cache.insert_with_key(&key, owned.clone()).await;
            resident_tiles.insert(tile_idx, owned);
        }
        direct_buffers = direct;
    }

    assemble_planned(
        &planned.plans,
        &resident_tiles,
        &direct_buffers,
        data_buf_position,
        tile_bytes,
    )
}

fn choose_base_tile_bytes(coalesce_gap: u64, config: &ValueTileConfig) -> u64 {
    if coalesce_gap > 0 && coalesce_gap <= LOCAL_IO_QUANTUM_MAX_BYTES {
        config.local_tile_bytes
    } else {
        config.default_tile_bytes
    }
}

fn tile_byte_range(
    data_buf_position: u64,
    data_buf_size: u64,
    tile_idx: u64,
    tile_bytes: u64,
) -> Range<u64> {
    let rel_start = tile_idx.saturating_mul(tile_bytes);
    let rel_end = rel_start.saturating_add(tile_bytes).min(data_buf_size);
    (data_buf_position + rel_start)..(data_buf_position + rel_end)
}

fn assemble_planned(
    plans: &[RangePlan],
    resident_tiles: &HashMap<u64, Arc<FullZipValueTile>>,
    direct_buffers: &[Bytes],
    data_buf_position: u64,
    tile_bytes: u64,
) -> Result<VecDeque<LanceBuffer>> {
    let mut out = VecDeque::with_capacity(plans.len());
    for plan in plans {
        match plan {
            RangePlan::Empty => out.push_back(LanceBuffer::empty()),
            RangePlan::Tiled {
                range,
                first_tile,
                last_tile,
            } => {
                out.push_back(slice_from_tiles(
                    range,
                    *first_tile,
                    *last_tile,
                    resident_tiles,
                    data_buf_position,
                    tile_bytes,
                )?);
            }
            RangePlan::DirectRemote { direct_idx } => {
                let bytes = direct_buffers.get(*direct_idx).ok_or_else(|| {
                    Error::internal(format!(
                        "Missing direct full-zip buffer at index {direct_idx}"
                    ))
                })?;
                out.push_back(LanceBuffer::from_bytes(bytes.clone(), 1));
            }
        }
    }
    Ok(out)
}

fn assemble_from_tiles(
    range_spans: &[Option<(Range<u64>, u64, u64)>],
    tiles: &HashMap<u64, Arc<FullZipValueTile>>,
    data_buf_position: u64,
    tile_bytes: u64,
) -> Result<VecDeque<LanceBuffer>> {
    let mut out = VecDeque::with_capacity(range_spans.len());
    for span in range_spans {
        match span {
            None => out.push_back(LanceBuffer::empty()),
            Some((range, first_tile, last_tile)) => {
                out.push_back(slice_from_tiles(
                    range,
                    *first_tile,
                    *last_tile,
                    tiles,
                    data_buf_position,
                    tile_bytes,
                )?);
            }
        }
    }
    Ok(out)
}

fn slice_from_tiles(
    range: &Range<u64>,
    first_tile: u64,
    last_tile: u64,
    tiles: &HashMap<u64, Arc<FullZipValueTile>>,
    data_buf_position: u64,
    tile_bytes: u64,
) -> Result<LanceBuffer> {
    if first_tile == last_tile {
        let tile = tiles.get(&first_tile).ok_or_else(|| {
            Error::internal(format!(
                "Missing resident full-zip value tile {first_tile} for range {range:?}"
            ))
        })?;
        let tile_start = data_buf_position + first_tile * tile_bytes;
        let local_start = usize::try_from(range.start - tile_start).map_err(|_| {
            Error::corrupt_file_named("full_zip_layout", "Tile slice start overflows usize")
        })?;
        let local_end = usize::try_from(range.end - tile_start).map_err(|_| {
            Error::corrupt_file_named("full_zip_layout", "Tile slice end overflows usize")
        })?;
        if local_end > tile.0.len() || local_start > local_end {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Tile slice {local_start}..{local_end} exceeds cached tile length {}",
                    tile.0.len()
                ),
            ));
        }
        return Ok(LanceBuffer::from_bytes(
            tile.0.slice(local_start..local_end),
            1,
        ));
    }

    let total_len = usize::try_from(range.end - range.start).map_err(|_| {
        Error::corrupt_file_named("full_zip_layout", "Cross-tile range length overflows usize")
    })?;
    let mut assembled = BytesMut::with_capacity(total_len);
    for tile_idx in first_tile..=last_tile {
        let tile = tiles.get(&tile_idx).ok_or_else(|| {
            Error::internal(format!(
                "Missing resident full-zip value tile {tile_idx} for cross-tile range {range:?}"
            ))
        })?;
        let tile_start = data_buf_position + tile_idx * tile_bytes;
        let tile_end = tile_start + tile.0.len() as u64;
        let seg_start = range.start.max(tile_start);
        let seg_end = range.end.min(tile_end);
        let local_start = usize::try_from(seg_start - tile_start).map_err(|_| {
            Error::corrupt_file_named("full_zip_layout", "Cross-tile slice start overflows usize")
        })?;
        let local_end = usize::try_from(seg_end - tile_start).map_err(|_| {
            Error::corrupt_file_named("full_zip_layout", "Cross-tile slice end overflows usize")
        })?;
        if local_end > tile.0.len() || local_start > local_end {
            return Err(Error::corrupt_file_named(
                "full_zip_layout",
                format!(
                    "Cross-tile slice {local_start}..{local_end} exceeds cached tile length {}",
                    tile.0.len()
                ),
            ));
        }
        assembled.extend_from_slice(&tile.0[local_start..local_end]);
    }
    Ok(LanceBuffer::from_bytes(assembled.freeze(), 1))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use lance_core::cache::{LanceCache, QuickCacheBackend};
    use rstest::rstest;
    use tokio::sync::Notify;

    use super::*;

    #[derive(Debug)]
    struct MockTileIo {
        data: Bytes,
        coalesce_gap: u64,
        io_buffer_size: Option<u64>,
        max_single_prefetch_size: Option<u64>,
        requests: Mutex<Vec<Vec<Range<u64>>>>,
    }

    impl MockTileIo {
        fn new(data: Bytes) -> Arc<Self> {
            Arc::new(Self {
                data,
                coalesce_gap: 64 * 1024,
                io_buffer_size: None,
                max_single_prefetch_size: None,
                requests: Mutex::new(Vec::new()),
            })
        }

        fn with_coalesce_gap(self: Arc<Self>, coalesce_gap: u64) -> Arc<Self> {
            Arc::new(Self {
                data: self.data.clone(),
                coalesce_gap,
                io_buffer_size: self.io_buffer_size,
                max_single_prefetch_size: self.max_single_prefetch_size,
                requests: Mutex::new(Vec::new()),
            })
        }

        fn with_budgets(
            self: Arc<Self>,
            io_buffer_size: Option<u64>,
            max_single_prefetch_size: Option<u64>,
        ) -> Arc<Self> {
            Arc::new(Self {
                data: self.data.clone(),
                coalesce_gap: self.coalesce_gap,
                io_buffer_size,
                max_single_prefetch_size,
                requests: Mutex::new(Vec::new()),
            })
        }

        fn requests(&self) -> Vec<Vec<Range<u64>>> {
            self.requests.lock().unwrap().clone()
        }

        fn clear_requests(&self) {
            self.requests.lock().unwrap().clear();
        }
    }

    impl EncodingsIo for MockTileIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            // Mirror FileScheduler + LanceEncodingsIo's sorted, non-overlapping contract.
            if let Some((idx, pair)) = ranges
                .windows(2)
                .enumerate()
                .find(|(_, pair)| pair[0].end > pair[1].start)
            {
                return std::future::ready(Err(Error::invalid_input(format!(
                    "I/O request ranges must be sorted and non-overlapping: index {idx} is {:?}, index {} is {:?}",
                    pair[0],
                    idx + 1,
                    pair[1]
                ))))
                .boxed();
            }
            self.requests.lock().unwrap().push(ranges.clone());
            let buffers = ranges
                .into_iter()
                .map(|r| self.data.slice(r.start as usize..r.end as usize))
                .collect();
            std::future::ready(Ok(buffers)).boxed()
        }

        fn io_buffer_size(&self) -> Option<u64> {
            self.io_buffer_size
        }

        fn max_single_prefetch_size(&self) -> Option<u64> {
            self.max_single_prefetch_size
        }

        fn coalesce_gap(&self) -> u64 {
            self.coalesce_gap
        }
    }

    fn pattern_bytes(len: usize) -> Bytes {
        Bytes::from(
            (0..len)
                .map(|i| ((i * 31 + 7) & 0xff) as u8)
                .collect::<Vec<_>>(),
        )
    }

    fn quick_cache(capacity: usize) -> LanceCache {
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(capacity)))
    }

    async fn resolve(schedule: ValueTileSchedule) -> Result<VecDeque<LanceBuffer>> {
        match schedule {
            ValueTileSchedule::Ready(bufs) => Ok(bufs),
            ValueTileSchedule::Pending(fut) => fut.await,
        }
    }

    #[rstest]
    #[case::quick_sync_hit(true)]
    #[case::moka_async_hit(false)]
    #[tokio::test]
    async fn test_small_page_direct_fill_and_warm_hit(#[case] use_quick: bool) {
        let base = 128_u64;
        let page_size = 4096_u64; // <= SMALL_PAGE_DIRECT_TILE_MAX_BYTES
        let raw = pattern_bytes((base + page_size) as usize);
        let mock_io = MockTileIo::new(raw.clone());
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        let cache = if use_quick {
            quick_cache(4 * 1024 * 1024)
        } else {
            LanceCache::with_capacity(4 * 1024 * 1024)
        };
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Cold miss loads the entire small page in one GET. On QuickCacheBackend
        // the read is submitted synchronously before `resolve` is polled.
        let r0 = (base + 16)..(base + 32);
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            base,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap()
        .expect("small page should use tile cache");
        assert!(matches!(sched, ValueTileSchedule::Pending(_)));
        if use_quick {
            assert_eq!(
                mock_io.requests(),
                vec![vec![base..(base + page_size)]],
                "synchronous backend must submit cold tile read during schedule_ranges"
            );
        }
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(bufs[0].as_ref(), &raw[r0.start as usize..r0.end as usize]);
        assert_eq!(mock_io.requests(), vec![vec![base..(base + page_size)]]);

        // Subsequent arbitrary reads hit cache with zero I/O; QuickCacheBackend
        // resolves synchronously via `ValueTileSchedule::Ready`.
        mock_io.clear_requests();
        for row in [0_u64, 5, 127, 255] {
            let r = (base + row * 16)..(base + (row + 1) * 16);
            let sched = schedule_cached_value_ranges(
                std::slice::from_ref(&r),
                base,
                page_size,
                &weak,
                &in_flight,
                &io,
                0,
                None,
                false,
            )
            .unwrap()
            .expect("warm hit should use tile cache");
            if use_quick {
                assert!(
                    matches!(sched, ValueTileSchedule::Ready(_)),
                    "expected synchronous RAM hit on QuickCacheBackend"
                );
            }
            let bufs = resolve(sched).await.unwrap();
            assert_eq!(bufs[0].as_ref(), &raw[r.start as usize..r.end as usize]);
        }
        assert!(mock_io.requests().is_empty());
    }

    #[rstest]
    #[case::cloud_64k(64 * 1024, 64 * 1024)]
    #[case::local_16k(4 * 1024, 16 * 1024)]
    #[tokio::test]
    async fn test_aligned_and_cross_tile_reads(
        #[case] coalesce_gap: u64,
        #[case] expected_tile_bytes: u64,
    ) {
        let base = 256_u64;
        // Larger than SMALL_PAGE_DIRECT_TILE_MAX_BYTES so aligned tiling is used.
        let page_size = 640 * 1024_u64;
        let raw = pattern_bytes((base + page_size) as usize);
        let mock_io = MockTileIo::new(raw.clone()).with_coalesce_gap(coalesce_gap);
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        let cache = quick_cache(8 * 1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Single-tile read at tile 1.
        let r1 = (base + expected_tile_bytes + 32)..(base + expected_tile_bytes + 48);
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&r1),
            base,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(bufs[0].as_ref(), &raw[r1.start as usize..r1.end as usize]);
        assert_eq!(
            mock_io.requests(),
            vec![vec![
                (base + expected_tile_bytes)..(base + 2 * expected_tile_bytes)
            ]]
        );

        // Cross-tile read spanning end of tile 1 into start of tile 2.
        // Tile 1 is already resident; only tile 2 should be fetched.
        mock_io.clear_requests();
        let cross = (base + 2 * expected_tile_bytes - 10)..(base + 2 * expected_tile_bytes + 14);
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&cross),
            base,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(
            bufs[0].as_ref(),
            &raw[cross.start as usize..cross.end as usize]
        );
        assert_eq!(
            mock_io.requests(),
            vec![vec![
                (base + 2 * expected_tile_bytes)..(base + 3 * expected_tile_bytes)
            ]]
        );

        // Re-reading the cross-tile range is now a synchronous RAM hit.
        mock_io.clear_requests();
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&cross),
            base,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let ValueTileSchedule::Ready(bufs) = sched else {
            panic!("expected synchronous hit after cross-tile fill");
        };
        assert_eq!(
            bufs[0].as_ref(),
            &raw[cross.start as usize..cross.end as usize]
        );
        assert!(mock_io.requests().is_empty());
    }

    #[rstest]
    #[case::quick_sync_singleflight(true)]
    #[case::moka_async_singleflight(false)]
    #[tokio::test]
    async fn test_singleflight_deduplicates_concurrent_cold_tile_misses(#[case] use_quick: bool) {
        #[derive(Debug)]
        struct GatedTileIo {
            data: Bytes,
            calls: AtomicUsize,
            started: Notify,
            release: Notify,
        }

        #[derive(Debug)]
        struct SharedGatedIo(Arc<GatedTileIo>);

        impl EncodingsIo for SharedGatedIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                let inner = self.0.clone();
                async move {
                    inner.calls.fetch_add(1, Ordering::SeqCst);
                    inner.started.notify_waiters();
                    inner.release.notified().await;
                    Ok(ranges
                        .into_iter()
                        .map(|r| inner.data.slice(r.start as usize..r.end as usize))
                        .collect())
                }
                .boxed()
            }
        }

        let base = 64_u64;
        let page_size = 4096_u64;
        let raw = pattern_bytes((base + page_size) as usize);
        let gated = Arc::new(GatedTileIo {
            data: raw.clone(),
            calls: AtomicUsize::new(0),
            started: Notify::new(),
            release: Notify::new(),
        });
        let io: Arc<dyn EncodingsIo> = Arc::new(SharedGatedIo(gated.clone()));
        let cache = if use_quick {
            quick_cache(4 * 1024 * 1024)
        } else {
            LanceCache::with_capacity(4 * 1024 * 1024)
        };
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        let mut handles = Vec::new();
        for row in 0..8_u64 {
            let r = (base + row * 16)..(base + (row + 1) * 16);
            let sched = schedule_cached_value_ranges(
                std::slice::from_ref(&r),
                base,
                page_size,
                &weak,
                &in_flight,
                &io,
                0,
                None,
                false,
            )
            .unwrap()
            .unwrap();
            handles.push(tokio::spawn(
                async move { (r, resolve(sched).await.unwrap()) },
            ));
        }

        // Wait until the leader loader starts, then release it.
        gated.started.notified().await;
        tokio::task::yield_now().await;
        gated.release.notify_waiters();

        for handle in handles {
            let (r, bufs) = handle.await.unwrap();
            assert_eq!(bufs[0].as_ref(), &raw[r.start as usize..r.end as usize]);
        }
        assert_eq!(
            gated.calls.load(Ordering::SeqCst),
            1,
            "concurrent cold misses for the same tile must deduplicate to one I/O"
        );
    }

    #[rstest]
    #[case::quick(true)]
    #[case::moka(false)]
    #[tokio::test]
    async fn test_per_read_tile_budget_prioritizes_multi_hit_and_falls_back(
        #[case] use_quick: bool,
    ) {
        let base = 0_u64;
        let config = ValueTileConfig {
            default_tile_bytes: 1024,
            local_tile_bytes: 1024,
            small_page_direct_max_bytes: 512,
            // Allow at most 2 tiles (2048 B) to be expanded in one read.
            max_fill_bytes_per_read: 2048,
        };
        let page_size = 8 * 1024_u64; // 8 tiles of 1 KiB
        let raw = pattern_bytes(page_size as usize);
        let mock_io = MockTileIo::new(raw.clone());
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        let cache = if use_quick {
            quick_cache(1024 * 1024)
        } else {
            LanceCache::with_capacity(1024 * 1024)
        };
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Tile 5 is hit twice; tiles 0, 2, 7 are hit once each.
        // Budget fits 2 tiles -> tile 5 (2 hits) + tile 0 (1 hit, lowest idx)
        // are tile-filled; tiles 2 and 7 fall back to exact 16 B reads.
        let ranges = vec![
            0..16,      // tile 0 (1 hit -> admitted)
            2048..2064, // tile 2 (1 hit -> direct fallback)
            5120..5136, // tile 5 (2 hits -> admitted)
            5152..5168, // tile 5 (2 hits -> admitted)
            7168..7184, // tile 7 (1 hit -> direct fallback)
        ];
        let sched = schedule_cached_value_ranges_with_config(
            &ranges, base, page_size, &weak, &in_flight, &io, 0, None, false, &config,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(bufs.len(), ranges.len());
        for (buf, range) in bufs.iter().zip(&ranges) {
            assert_eq!(buf.as_ref(), &raw[range.start as usize..range.end as usize]);
        }

        // Single offset-sorted submit_request: tiles 0 and 5 interleaved in
        // ascending start order with exact 16 B fallback ranges 2 and 7.
        assert_eq!(
            mock_io.requests(),
            vec![vec![0..1024, 2048..2064, 5120..6144, 7168..7184]]
        );
    }

    #[tokio::test]
    async fn test_single_tile_cancel_before_and_during_poll_releases_resources() {
        #[derive(Debug)]
        struct ReservationIo {
            held_resource: Arc<()>,
            release: Arc<Notify>,
        }

        impl EncodingsIo for ReservationIo {
            fn submit_request(
                &self,
                _ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                // Simulates a backpressure reservation held by the I/O future.
                let reservation = self.held_resource.clone();
                let release = self.release.clone();
                async move {
                    let _keep_alive = reservation;
                    release.notified().await;
                    Ok(Vec::new())
                }
                .boxed()
            }
        }

        let page_size = 4096_u64;
        let cache = quick_cache(4 * 1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());
        let r0 = 16..32;

        // Case 1: cancelled immediately after scheduling, before first poll.
        let resource_a = Arc::new(());
        let io_a: Arc<dyn EncodingsIo> = Arc::new(ReservationIo {
            held_resource: resource_a.clone(),
            release: Arc::new(Notify::new()),
        });
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            0,
            page_size,
            &weak,
            &in_flight,
            &io_a,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(in_flight.len(), 1);
        // `resource_a` is held by this test, `io_a`, and the pending I/O future.
        assert_eq!(Arc::strong_count(&resource_a), 3);
        drop(sched);
        assert_eq!(
            in_flight.len(),
            0,
            "dropping unpolled tile future must remove in-flight entry"
        );
        assert_eq!(
            Arc::strong_count(&resource_a),
            2,
            "dropping unpolled tile future must release I/O future and its reservation"
        );

        // Case 2: polled once into `Pending`, then cancelled with no other reader.
        let resource_b = Arc::new(());
        let io_b: Arc<dyn EncodingsIo> = Arc::new(ReservationIo {
            held_resource: resource_b.clone(),
            release: Arc::new(Notify::new()),
        });
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            0,
            page_size,
            &weak,
            &in_flight,
            &io_b,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let ValueTileSchedule::Pending(mut fut) = sched else {
            panic!("expected pending cold tile schedule");
        };
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(in_flight.len(), 1);
        assert_eq!(Arc::strong_count(&resource_b), 3);
        drop(fut);
        assert_eq!(
            in_flight.len(),
            0,
            "dropping Pending tile future must remove in-flight entry"
        );
        assert_eq!(
            Arc::strong_count(&resource_b),
            2,
            "dropping Pending tile future must release I/O future and its reservation"
        );
    }

    #[tokio::test]
    async fn test_singleflight_concurrent_schedule_is_atomic() {
        #[derive(Debug)]
        struct CountingIo {
            data: Bytes,
            calls: AtomicUsize,
        }

        impl EncodingsIo for CountingIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let data = self.data.clone();
                async move {
                    tokio::task::yield_now().await;
                    Ok(ranges
                        .into_iter()
                        .map(|r| data.slice(r.start as usize..r.end as usize))
                        .collect())
                }
                .boxed()
            }
        }

        let base = 64_u64;
        let page_size = 4096_u64;
        let raw = pattern_bytes((base + page_size) as usize);
        let counting = Arc::new(CountingIo {
            data: raw.clone(),
            calls: AtomicUsize::new(0),
        });
        let io: Arc<dyn EncodingsIo> = counting.clone();
        let cache = quick_cache(4 * 1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Race 8 OS threads through `schedule_cached_value_ranges` simultaneously
        // for the same cold tile to verify atomic lookup + registration.
        let threads = 8_usize;
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let mut scheduled = Vec::with_capacity(threads);
        std::thread::scope(|scope| {
            let mut join_handles = Vec::with_capacity(threads);
            for row in 0..threads as u64 {
                let barrier = barrier.clone();
                let weak = weak.clone();
                let in_flight = in_flight.clone();
                let io = io.clone();
                join_handles.push(scope.spawn(move || {
                    let r = (base + row * 16)..(base + (row + 1) * 16);
                    barrier.wait();
                    let sched = schedule_cached_value_ranges(
                        std::slice::from_ref(&r),
                        base,
                        page_size,
                        &weak,
                        &in_flight,
                        &io,
                        0,
                        None,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    (r, sched)
                }));
            }
            for h in join_handles {
                scheduled.push(h.join().unwrap());
            }
        });

        assert_eq!(
            counting.calls.load(Ordering::SeqCst),
            1,
            "concurrent cold schedule calls must submit exactly one I/O"
        );
        for (r, sched) in scheduled {
            let bufs = resolve(sched).await.unwrap();
            assert_eq!(bufs[0].as_ref(), &raw[r.start as usize..r.end as usize]);
        }
        assert_eq!(in_flight.len(), 0);
    }

    #[rstest]
    #[case::quick(true)]
    #[case::moka(false)]
    #[tokio::test]
    async fn test_overlapping_direct_and_expanded_tile_merges_into_disjoint_span(
        #[case] use_quick: bool,
    ) {
        // Large contiguous range (> 2 tiles -> DirectRemote) overlaps the
        // aligned tile expanded for a following small point read.
        let page_size = 640 * 1024_u64;
        let raw = pattern_bytes(page_size as usize);
        let mock_io = MockTileIo::new(raw.clone());
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        let cache = if use_quick {
            quick_cache(8 * 1024 * 1024)
        } else {
            LanceCache::with_capacity(8 * 1024 * 1024)
        };
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        let ranges = vec![32_768..196_544, 196_576..196_592];
        let sched = schedule_cached_value_ranges(
            &ranges, 0, page_size, &weak, &in_flight, &io, 0, None, false,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(bufs.len(), 2);
        for (buf, range) in bufs.iter().zip(&ranges) {
            assert_eq!(buf.as_ref(), &raw[range.start as usize..range.end as usize]);
        }
        // Direct 32768..196544 and tile 2 (131072..196608) merge into one
        // non-overlapping span without re-reading the overlapped bytes.
        assert_eq!(mock_io.requests(), vec![vec![32_768..196_608]]);

        // Tile 2 is now resident; re-reading the point slice issues 0 I/O.
        mock_io.clear_requests();
        let point = 196_576..196_592;
        let sched = schedule_cached_value_ranges(
            std::slice::from_ref(&point),
            0,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        assert_eq!(bufs[0].as_ref(), &raw[196_576..196_592]);
        assert!(mock_io.requests().is_empty());
    }

    #[tokio::test]
    async fn test_in_flight_get_or_start_rechecks_cache_under_lock() {
        let range = 0..4096_u64;
        let tile = Arc::new(FullZipValueTile(pattern_bytes(4096)));
        let cache = quick_cache(4 * 1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Simulate a concurrent leader finishing, populating the cache, and
        // dropping its in-flight entry after another thread's initial miss probe.
        cache
            .insert_with_key(&FullZipValueTileKey::from_range(&range), tile.clone())
            .await;

        let io_started = AtomicUsize::new(0);
        let start = in_flight.get_or_start(range, weak, |_| {
            io_started.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(Vec::new())).boxed()
        });
        assert_eq!(io_started.load(Ordering::SeqCst), 0);
        match start {
            TileLoadStart::CacheHit(hit) => assert_eq!(hit.0, tile.0),
            TileLoadStart::Joined(_) | TileLoadStart::Started(_) => {
                panic!("expected synchronous cache hit inside get_or_start")
            }
        }
        assert_eq!(in_flight.len(), 0);
    }

    #[tokio::test]
    async fn test_shared_budget_caps_multi_page_tile_expansion() {
        let config = ValueTileConfig {
            default_tile_bytes: 1024,
            local_tile_bytes: 1024,
            small_page_direct_max_bytes: 1024,
            max_fill_bytes_per_read: 2048,
        };
        let raw = pattern_bytes(8 * 1024);
        let mock_io = MockTileIo::new(raw.clone());
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        let cache = quick_cache(1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());
        let shared_budget = Arc::new(AtomicU64::new(2048)); // fits 2 pages of 1 KiB

        // 4 distinct 1 KiB pages scheduled under one shared budget:
        // pages 0 and 1 expand to 1 KiB tiles; pages 2 and 3 exhaust the shared
        // budget and return `None` (exact 16 B remote fallback).
        for page in 0..4_u64 {
            let base = page * 1024;
            let range = (base + 16)..(base + 32);
            let sched = schedule_cached_value_ranges_with_config(
                std::slice::from_ref(&range),
                base,
                1024,
                &weak,
                &in_flight,
                &io,
                0,
                Some(&shared_budget),
                false,
                &config,
            )
            .unwrap();
            if page < 2 {
                let bufs = resolve(sched.expect("within shared budget")).await.unwrap();
                assert_eq!(
                    bufs[0].as_ref(),
                    &raw[range.start as usize..range.end as usize]
                );
            } else {
                assert!(
                    sched.is_none(),
                    "page {page} must fall back to exact read once shared budget is exhausted"
                );
            }
        }
        assert_eq!(shared_budget.load(Ordering::Acquire), 0);
        assert_eq!(mock_io.requests(), vec![vec![0..1024], vec![1024..2048]]);
    }

    #[tokio::test]
    async fn test_moka_checks_all_warm_tiles_before_applying_cold_budget() {
        let config = ValueTileConfig {
            default_tile_bytes: 1024,
            local_tile_bytes: 1024,
            small_page_direct_max_bytes: 512,
            // Cold budget only permits 2 tiles (2048 B), but we warm 4 tiles.
            max_fill_bytes_per_read: 2048,
        };
        let page_size = 8 * 1024_u64;
        let raw = pattern_bytes(page_size as usize);
        let mock_io = MockTileIo::new(raw.clone());
        let io: Arc<dyn EncodingsIo> = mock_io.clone();
        // MokaCacheBackend returns Deferred from synchronous probe.
        let cache = LanceCache::with_capacity(1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Warm 4 tiles individually (each within the 2-tile cold budget).
        for tile in 0..4_u64 {
            let r = (tile * 1024)..(tile * 1024 + 16);
            let sched = schedule_cached_value_ranges_with_config(
                std::slice::from_ref(&r),
                0,
                page_size,
                &weak,
                &in_flight,
                &io,
                0,
                None,
                false,
                &config,
            )
            .unwrap()
            .unwrap();
            let _ = resolve(sched).await.unwrap();
        }
        mock_io.clear_requests();

        // Now read one row from all 4 warm tiles in one call (exceeding 2-tile
        // cold budget): all 4 must hit Moka with zero remote I/O.
        let warm_ranges: Vec<Range<u64>> = (0..4_u64)
            .map(|tile| (tile * 1024 + 32)..(tile * 1024 + 48))
            .collect();
        let sched = schedule_cached_value_ranges_with_config(
            &warm_ranges,
            0,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
            &config,
        )
        .unwrap()
        .unwrap();
        let bufs = resolve(sched).await.unwrap();
        for (buf, range) in bufs.iter().zip(&warm_ranges) {
            assert_eq!(buf.as_ref(), &raw[range.start as usize..range.end as usize]);
        }
        assert!(
            mock_io.requests().is_empty(),
            "all warm Moka tiles must hit cache even when count exceeds cold fill budget"
        );
    }

    #[tokio::test]
    async fn test_prefetch_disabled_bypasses_expansion_but_serves_warm_ram_hits() {
        let page_size = 4096_u64;
        let raw = pattern_bytes(page_size as usize);
        let warm_io: Arc<dyn EncodingsIo> = MockTileIo::new(raw.clone());
        let no_prefetch_mock = MockTileIo::new(raw.clone()).with_budgets(Some(1024 * 1024), None);
        let no_prefetch_io: Arc<dyn EncodingsIo> = no_prefetch_mock.clone();
        let cache = quick_cache(4 * 1024 * 1024);
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());

        // Cold read with prefetch disabled (`io_buffer_size = Some`,
        // `max_single_prefetch_size = None`) must bypass tile expansion.
        let r0 = 16..32;
        let cold = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            0,
            page_size,
            &weak,
            &in_flight,
            &no_prefetch_io,
            0,
            None,
            false,
        )
        .unwrap();
        assert!(cold.is_none());
        assert!(no_prefetch_mock.requests().is_empty());

        // Once another reader populates the shared cache, even a prefetch-disabled
        // reader can serve resident RAM hits with 0 I/O.
        let fill = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            0,
            page_size,
            &weak,
            &in_flight,
            &warm_io,
            0,
            None,
            false,
        )
        .unwrap()
        .unwrap();
        let _ = resolve(fill).await.unwrap();

        let hit = schedule_cached_value_ranges(
            std::slice::from_ref(&r0),
            0,
            page_size,
            &weak,
            &in_flight,
            &no_prefetch_io,
            0,
            None,
            false,
        )
        .unwrap()
        .expect("resident RAM tile should still be served");
        let ValueTileSchedule::Ready(bufs) = hit else {
            panic!("expected synchronous RAM hit");
        };
        assert_eq!(bufs[0].as_ref(), &raw[16..32]);
        assert!(no_prefetch_mock.requests().is_empty());
    }

    #[rstest]
    #[case::zero_capacity(LanceCache::no_cache(), None, None, 16..32)]
    #[case::tiny_cache(quick_cache(64 * 1024), None, None, 16..32)]
    #[case::whole_buffer(quick_cache(8 * 1024 * 1024), None, None, 0..(640 * 1024))]
    #[case::tight_io_budget(quick_cache(8 * 1024 * 1024), Some(64 * 1024), Some(64 * 1024), 16..32)]
    #[case::prefetch_disabled(quick_cache(8 * 1024 * 1024), Some(8 * 1024 * 1024), None, 16..32)]
    #[test]
    fn test_tile_cache_bypass_guards(
        #[case] cache: LanceCache,
        #[case] io_buffer_size: Option<u64>,
        #[case] max_single_prefetch_size: Option<u64>,
        #[case] range: Range<u64>,
    ) {
        let page_size = 640 * 1024_u64;
        let mock_io = MockTileIo::new(pattern_bytes(page_size as usize))
            .with_budgets(io_buffer_size, max_single_prefetch_size);
        let io: Arc<dyn EncodingsIo> = mock_io;
        let weak = WeakLanceCache::from(&cache);
        let in_flight = Arc::new(InFlightValueTiles::default());
        let scheduled = schedule_cached_value_ranges(
            std::slice::from_ref(&range),
            0,
            page_size,
            &weak,
            &in_flight,
            &io,
            0,
            None,
            false,
        )
        .unwrap();
        assert!(scheduled.is_none());
    }
}
