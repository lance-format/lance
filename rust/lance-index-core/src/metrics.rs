// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use std::sync::Arc;

use lance_core::Result;
use lance_core::cache::{CacheKey, CacheTier, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_io::read_budget::{BudgetReader, Reservation};

/// Coarse ANN stage timings. Durations are cumulative wall times, including waits.
/// Nested stages and concurrent partitions overlap; these are not additive query latency.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum IndexTiming {
    /// Cache lookup, cache-fill wait, and loading/decoding a partition on a miss.
    PartitionLoad,
    /// Partition loading and per-partition filter preparation, including overlapping waits.
    PartitionPrepare,
    /// Time waiting until the shared filter is ready; not filter construction CPU time.
    PrefilterWait,
    /// Delay between submitting a search task and starting its CPU closure.
    CpuQueueWait,
    /// CPU search of a prepared partition, including query preparation and result construction.
    Search,
    /// Distance calculator and lookup-table construction for a partition query.
    QueryPrepare,
    /// Fused candidate filtering, distance evaluation, and TopK heap updates.
    DistanceTopK,
    /// Conversion of a result heap into Arrow arrays and a record batch.
    ResultMaterialize,
    /// Opening an index handle, including cache lookup and metadata reads.
    IndexOpen,
}

impl IndexTiming {
    /// All stages in discriminant order, for fixed-size metric storage.
    pub const ALL: [Self; 9] = [
        Self::PartitionLoad,
        Self::PartitionPrepare,
        Self::PrefilterWait,
        Self::CpuQueueWait,
        Self::Search,
        Self::QueryPrepare,
        Self::DistanceTopK,
        Self::ResultMaterialize,
        Self::IndexOpen,
    ];

    /// Key used in execution summaries and language-binding statistics.
    pub fn name(self) -> &'static str {
        match self {
            Self::PartitionLoad => "index_partition_load_time",
            Self::PartitionPrepare => "index_partition_prepare_time",
            Self::PrefilterWait => "index_prefilter_wait_time",
            Self::CpuQueueWait => "index_cpu_queue_wait_time",
            Self::Search => "index_search_time",
            Self::QueryPrepare => "index_query_prepare_time",
            Self::DistanceTopK => "index_distance_topk_time",
            Self::ResultMaterialize => "index_result_materialize_time",
            Self::IndexOpen => "index_open_time",
        }
    }
}

/// Records one partition/batch stage, never one candidate or distance evaluation.
pub struct IndexTimer<'a> {
    metrics: &'a dyn MetricsCollector,
    stage: IndexTiming,
    start: Instant,
}

impl<'a> IndexTimer<'a> {
    /// Start a scope timer; dropping it also records early-return and cancellation paths.
    pub fn new(metrics: &'a dyn MetricsCollector, stage: IndexTiming) -> Self {
        Self {
            metrics,
            stage,
            start: Instant::now(),
        }
    }
}

impl Drop for IndexTimer<'_> {
    fn drop(&mut self) {
        self.metrics.record_timing(self.stage, self.start.elapsed());
    }
}

/// A trait used by the index to report metrics
///
/// Callers can implement this trait to collect metrics. Production collectors
/// must stay coarse-grained: do not record per-document, posting, candidate, or
/// window events here. Benchmark-only instrumentation belongs in test- or
/// benchmark-local hooks.
pub trait MetricsCollector: Send + Sync {
    /// Whether this collector requests identities of segments actually selected for opening.
    /// Disabled by default to avoid allocating diagnostic labels in normal queries.
    fn records_index_segments(&self) -> bool {
        false
    }

    /// Record selected physical segment identities, including cache-served opens.
    fn record_index_segments(&self, _segments: &[String]) {}
    /// Record a scalar predicate search as it starts, including a cache-served search.
    fn record_scalar_index_evaluation(&self) {}
    /// Record a coarse stage duration; existing collectors may ignore timings.
    fn record_timing(&self, _stage: IndexTiming, _duration: Duration) {}

    /// Record partition loads
    ///
    /// Many indices consist of partitions that may need to be loaded
    /// into cache.  For example, an inverted index or ngram index has a
    /// posting list for each token.
    ///
    /// In the ideal case, these shards are in the cache and will not need
    /// to be loaded from disk.  This method should not be called if the
    /// shard is in the cache.
    fn record_parts_loaded(&self, num_parts: usize);

    /// Record a shard load
    fn record_part_load(&self) {
        self.record_parts_loaded(1);
    }

    /// Record an index load
    ///
    /// This should be called when a scalar index is loaded from storage.
    /// It should not be called if the index is already in memory.
    fn record_index_loads(&self, num_indexes: usize);

    /// Record an index load
    fn record_index_load(&self) {
        self.record_index_loads(1);
    }

    /// Record the number of "comparisons" made by the index
    ///
    /// What exactly constitutes a comparison depends on the index type.
    /// For example, a B-tree index may make comparisons while searching for a value.
    /// On the other hand, a bitmap index makes comparisons when computing the intersection
    /// of two bitmaps.
    ///
    /// The goal is to provide some visibility into the compute cost of the search
    fn record_comparisons(&self, num_comparisons: usize);

    /// Record index cache hits observed while serving this query.
    ///
    /// A "hit" is one page-level lookup (partition, posting list, BTree page, etc.)
    /// that was served from the in-memory index cache without touching storage.
    fn record_index_cache_hits(&self, _num_hits: usize) {}

    /// Convenience for a single cache hit.
    fn record_index_cache_hit(&self) {
        self.record_index_cache_hits(1);
    }

    /// Record index cache misses observed while serving this query.
    ///
    /// A "miss" is one page-level lookup that had to be loaded from storage
    /// because it was not present in the cache.
    fn record_index_cache_misses(&self, _num_misses: usize) {}

    /// Convenience for a single cache miss.
    fn record_index_cache_miss(&self) {
        self.record_index_cache_misses(1);
    }

    /// Record calls to `IndexReader::read_record_batches` made while serving
    /// this query: one coalesced, batched request for several pages/parts at
    /// once, as opposed to one request per page.
    ///
    /// This is a request count, not a page count - [`Self::record_parts_loaded`]
    /// already tracks how many pages were materialized regardless of how many
    /// requests it took to fetch them. A query whose predicate spans many
    /// pages should show a `record_parts_loaded` count much larger than this
    /// one when the reader is coalescing well. See
    /// [`Self::record_single_page_reads`] for the unbatched counterpart -
    /// together they account for every `IndexReader` read issued.
    fn record_batch_reads(&self, _num_reads: usize) {}

    /// Convenience for a single batched read.
    fn record_batch_read(&self) {
        self.record_batch_reads(1);
    }

    /// Record calls to `IndexReader::read_record_batch` (singular) made while
    /// serving this query: one request for exactly one page/part, taken
    /// outside of [`Self::record_batch_reads`]'s coalesced path - e.g. a
    /// page that turned out to already be evicted by the time it was looked
    /// up, or a caller (such as `BTreeIndex::contains_keys`) that looks pages
    /// up individually rather than as a batch.
    ///
    /// A query dominated by this counter instead of `record_batch_reads` is
    /// not benefiting from request coalescing.
    fn record_single_page_reads(&self, _num_reads: usize) {}

    /// Convenience for a single unbatched read.
    fn record_single_page_read(&self) {
        self.record_single_page_reads(1);
    }

    /// Returns an optional sink for recording exact I/O statistics (bytes read,
    /// IOPS, and requests) performed on behalf of this collector.
    ///
    /// Index implementations that read from a
    /// [`lance_io::scheduler::ScanScheduler`] can attach the returned handle to
    /// their file readers so the I/O performed for a single query is measured
    /// and attributed here.  The default returns `None`, meaning the caller does
    /// not want I/O measured (and index implementations should then take their
    /// normal, uninstrumented read path).
    fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
        None
    }

    /// A reader of the query's read memory budget for loading index data;
    /// `None` (the default) when index loads are not budgeted.
    fn read_budget(&self) -> Option<BudgetReader> {
        None
    }
}

/// Waits for the query's read memory budget to admit an index load of the
/// bytes `estimate` gives (0, or a failed estimate, reserves nothing), and
/// returns the reservation to hold until the load finishes. Never call this
/// inside a cache's single-flight loader: other queries waiting on that
/// loader could hold the memory this one waits for.
pub async fn reserve_index_load<F, Fut>(
    metrics: &dyn MetricsCollector,
    estimate: F,
) -> Option<Reservation>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<u64>>,
{
    reserve_with(metrics.read_budget(), estimate).await
}

/// [`reserve_index_load`] from `budget`, for a load that outlives the call.
pub async fn reserve_with<F, Fut>(budget: Option<BudgetReader>, estimate: F) -> Option<Reservation>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<u64>>,
{
    let reader = budget?;
    match estimate().await {
        Ok(0) => None,
        Ok(bytes) => Some(reader.admission().reserve(bytes).await),
        // Sizing is advisory: the load itself reports a real failure.
        Err(_) => None,
    }
}

/// The entry for `key` if the cache has it. Under a read budget only an entry
/// in RAM counts: one below RAM would be read back into memory unreserved,
/// so the caller loads it through [`get_or_load`] or its own reserved read.
pub async fn get_cached<K>(
    cache: &WeakLanceCache,
    key: &K,
    metrics: &dyn MetricsCollector,
) -> Option<Arc<K::ValueType>>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    if metrics.read_budget().is_some() {
        cache.get_resident_with_key(key).await
    } else {
        cache.get_with_key(key).await
    }
}

/// An entry [`get_cached`] passed over because it is below RAM, taken from
/// the cache once its load is reserved rather than read from the source.
/// `None` without a budget, where `get_cached` already looked.
pub async fn get_reserved<K>(
    cache: &WeakLanceCache,
    key: &K,
    metrics: &dyn MetricsCollector,
) -> Option<Arc<K::ValueType>>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    if metrics.read_budget().is_some() {
        cache.get_with_key(key).await
    } else {
        None
    }
}

/// Reads `key` through `cache`, loading it with `load` on a miss after
/// reserving `estimate` ([`reserve_index_load`]). Under a budget an entry in
/// RAM is taken first, which also keeps it from being evicted. Returns the
/// entry and whether the cache served it.
pub async fn get_or_load<K, E, EFut, L, LFut>(
    cache: &WeakLanceCache,
    key: K,
    metrics: &dyn MetricsCollector,
    estimate: E,
    load: L,
) -> Result<(Arc<K::ValueType>, bool)>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
    E: FnOnce() -> EFut,
    EFut: Future<Output = Result<u64>>,
    L: FnOnce() -> LFut + Send,
    LFut: Future<Output = Result<K::ValueType>> + Send,
{
    let (entry, hit, _) = get_or_load_with_reservation(cache, key, metrics, estimate, load).await?;
    Ok((entry, hit))
}

/// [`get_or_load`], also returning the load's reservation, for a caller that
/// holds the entry's bytes while the cache does not.
pub async fn get_or_load_with_reservation<K, E, EFut, L, LFut>(
    cache: &WeakLanceCache,
    key: K,
    metrics: &dyn MetricsCollector,
    estimate: E,
    load: L,
) -> Result<(Arc<K::ValueType>, bool, Option<Reservation>)>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
    E: FnOnce() -> EFut,
    EFut: Future<Output = Result<u64>>,
    L: FnOnce() -> LFut + Send,
    LFut: Future<Output = Result<K::ValueType>> + Send,
{
    if metrics.read_budget().is_some()
        && let Some(entry) = cache.get_resident_with_key(&key).await
    {
        return Ok((entry, true, None));
    }
    let reservation = reserve_index_load(metrics, estimate).await;
    let (entry, hit) = cache.get_or_insert_with_key_hit(key, load).await?;
    Ok((entry, hit, reservation))
}

/// `reservation`, unless `cache` keeps `key` in RAM: the caller then holds
/// the only RAM copy, so it keeps the charge with it. A copy kept below RAM
/// does not account for the one the caller decoded.
pub async fn unless_resident<K>(
    cache: &WeakLanceCache,
    key: &K,
    reservation: Option<Reservation>,
) -> Option<Reservation>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    let reservation = reservation?;
    (!is_resident(cache, key).await).then_some(reservation)
}

/// Whether `cache` keeps `key` in RAM, so reading it allocates nothing.
pub async fn is_resident<K>(cache: &WeakLanceCache, key: &K) -> bool
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    cache.peek_tier_with_key(key).await == CacheTier::Resident
}

/// A loaded entry with the charge for its bytes while no cache keeps them in
/// RAM; dropping it releases the charge.
pub struct Held<V> {
    value: Arc<V>,
    reservation: Option<Reservation>,
}

impl<V> Held<V> {
    /// An entry whose bytes are accounted elsewhere.
    pub fn unheld(value: Arc<V>) -> Self {
        Self {
            value,
            reservation: None,
        }
    }

    /// The value and its charge, for a caller that keeps the charge with
    /// something else derived from the value.
    pub fn into_parts(self) -> (Arc<V>, Option<Reservation>) {
        (self.value, self.reservation)
    }
}

impl<V: Clone> Held<V> {
    /// The value, moved out of the entry or copied if the cache shares it,
    /// for a caller that hands it on as its output.
    pub fn into_owned(self) -> V {
        Arc::unwrap_or_clone(self.value)
    }
}

impl<V> AsRef<V> for Held<V> {
    fn as_ref(&self) -> &V {
        &self.value
    }
}

impl<V> std::ops::Deref for Held<V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.value
    }
}

/// [`get_or_load`] for a caller that uses the entry after the load returns:
/// the entry keeps the load's charge unless the cache keeps it in RAM.
pub async fn get_or_load_held<K, E, EFut, L, LFut>(
    cache: &WeakLanceCache,
    key: K,
    metrics: &dyn MetricsCollector,
    estimate: E,
    load: L,
) -> Result<(Held<K::ValueType>, bool)>
where
    K: CacheKey + Clone,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
    E: FnOnce() -> EFut,
    EFut: Future<Output = Result<u64>>,
    L: FnOnce() -> LFut + Send,
    LFut: Future<Output = Result<K::ValueType>> + Send,
{
    let peek_key = key.clone();
    let (value, hit, reservation) =
        get_or_load_with_reservation(cache, key, metrics, estimate, load).await?;
    let held = Held {
        value,
        reservation: unless_resident(cache, &peek_key, reservation).await,
    };
    Ok((held, hit))
}

/// A no-op metrics collector that does nothing
pub struct NoOpMetricsCollector;

impl MetricsCollector for NoOpMetricsCollector {
    fn record_parts_loaded(&self, _num_parts: usize) {}
    fn record_index_loads(&self, _num_indexes: usize) {}
    fn record_comparisons(&self, _num_comparisons: usize) {}
}

#[derive(Default)]
pub struct LocalMetricsCollector {
    timings: [AtomicUsize; IndexTiming::ALL.len()],
    pub parts_loaded: AtomicUsize,
    pub index_loads: AtomicUsize,
    pub comparisons: AtomicUsize,
    // Kept `pub(crate)` so that adding new metric fields to this public struct
    // does not break downstream callers that construct or destructure the
    // existing three fields. Callers can still read cumulative values via
    // [`Self::index_cache_hits`] / [`Self::index_cache_misses`] /
    // [`Self::batch_reads`] / [`Self::single_page_reads`].
    pub(crate) index_cache_hits: AtomicUsize,
    pub(crate) index_cache_misses: AtomicUsize,
    pub(crate) batch_reads: AtomicUsize,
    pub(crate) single_page_reads: AtomicUsize,
}

impl LocalMetricsCollector {
    /// Forward all accumulated metrics into `other`, consuming this collector.
    pub fn dump_into(self, other: &dyn MetricsCollector) {
        self.record_into(other);
    }

    /// Forward all counts and timings accumulated so far into `other` without
    /// consuming or resetting this collector.
    ///
    /// ```
    /// use std::sync::atomic::Ordering;
    /// use lance_index_core::metrics::{LocalMetricsCollector, MetricsCollector};
    ///
    /// let local = LocalMetricsCollector::default();
    /// local.record_parts_loaded(2);
    /// local.record_comparisons(5);
    ///
    /// let sink = LocalMetricsCollector::default();
    /// local.record_into(&sink);
    /// assert_eq!(sink.parts_loaded.load(Ordering::Relaxed), 2);
    /// assert_eq!(sink.comparisons.load(Ordering::Relaxed), 5);
    /// assert_eq!(local.parts_loaded.load(Ordering::Relaxed), 2);
    /// ```
    pub fn record_into(&self, other: &dyn MetricsCollector) {
        for stage in IndexTiming::ALL {
            other.record_timing(
                stage,
                Duration::from_nanos(self.timings[stage as usize].load(Ordering::Relaxed) as u64),
            );
        }
        other.record_parts_loaded(self.parts_loaded.load(Ordering::Relaxed));
        other.record_index_loads(self.index_loads.load(Ordering::Relaxed));
        other.record_comparisons(self.comparisons.load(Ordering::Relaxed));
        other.record_index_cache_hits(self.index_cache_hits.load(Ordering::Relaxed));
        other.record_index_cache_misses(self.index_cache_misses.load(Ordering::Relaxed));
        other.record_batch_reads(self.batch_reads.load(Ordering::Relaxed));
        other.record_single_page_reads(self.single_page_reads.load(Ordering::Relaxed));
    }

    /// Cumulative index cache hits recorded so far.
    pub fn index_cache_hits(&self) -> usize {
        self.index_cache_hits.load(Ordering::Relaxed)
    }

    /// Cumulative index cache misses recorded so far.
    pub fn index_cache_misses(&self) -> usize {
        self.index_cache_misses.load(Ordering::Relaxed)
    }

    /// Cumulative batched `read_record_batches` calls recorded so far.
    pub fn batch_reads(&self) -> usize {
        self.batch_reads.load(Ordering::Relaxed)
    }

    /// Cumulative unbatched `read_record_batch` calls recorded so far.
    pub fn single_page_reads(&self) -> usize {
        self.single_page_reads.load(Ordering::Relaxed)
    }
}

impl MetricsCollector for LocalMetricsCollector {
    fn record_timing(&self, stage: IndexTiming, duration: Duration) {
        self.timings[stage as usize].fetch_add(duration.as_nanos() as usize, Ordering::Relaxed);
    }

    fn record_parts_loaded(&self, num_parts: usize) {
        self.parts_loaded.fetch_add(num_parts, Ordering::Relaxed);
    }

    fn record_index_loads(&self, num_indexes: usize) {
        self.index_loads.fetch_add(num_indexes, Ordering::Relaxed);
    }

    fn record_comparisons(&self, num_comparisons: usize) {
        self.comparisons
            .fetch_add(num_comparisons, Ordering::Relaxed);
    }

    fn record_index_cache_hits(&self, num_hits: usize) {
        self.index_cache_hits.fetch_add(num_hits, Ordering::Relaxed);
    }

    fn record_index_cache_misses(&self, num_misses: usize) {
        self.index_cache_misses
            .fetch_add(num_misses, Ordering::Relaxed);
    }

    fn record_batch_reads(&self, num_reads: usize) {
        self.batch_reads.fetch_add(num_reads, Ordering::Relaxed);
    }

    fn record_single_page_reads(&self, num_reads: usize) {
        self.single_page_reads
            .fetch_add(num_reads, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::cache::LanceCache;
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};

    struct SumSink {
        parts: AtomicUsize,
        loads: AtomicUsize,
        comparisons: AtomicUsize,
        hits: AtomicUsize,
        misses: AtomicUsize,
        batch_reads: AtomicUsize,
        single_page_reads: AtomicUsize,
    }

    impl MetricsCollector for SumSink {
        fn record_parts_loaded(&self, n: usize) {
            self.parts.fetch_add(n, Ordering::Relaxed);
        }
        fn record_index_loads(&self, n: usize) {
            self.loads.fetch_add(n, Ordering::Relaxed);
        }
        fn record_comparisons(&self, n: usize) {
            self.comparisons.fetch_add(n, Ordering::Relaxed);
        }
        fn record_index_cache_hits(&self, n: usize) {
            self.hits.fetch_add(n, Ordering::Relaxed);
        }
        fn record_index_cache_misses(&self, n: usize) {
            self.misses.fetch_add(n, Ordering::Relaxed);
        }
        fn record_batch_reads(&self, n: usize) {
            self.batch_reads.fetch_add(n, Ordering::Relaxed);
        }
        fn record_single_page_reads(&self, n: usize) {
            self.single_page_reads.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[test]
    fn local_metrics_collector_forwards_cache_counts() {
        let local = LocalMetricsCollector::default();
        local.record_index_cache_hit();
        local.record_index_cache_hit();
        local.record_index_cache_misses(3);
        local.record_part_load();
        local.record_index_load();
        local.record_comparisons(5);
        local.record_batch_read();
        local.record_batch_reads(2);
        local.record_single_page_read();
        local.record_single_page_reads(3);
        assert_eq!(local.batch_reads(), 3);
        assert_eq!(local.single_page_reads(), 4);

        let sink = SumSink {
            parts: AtomicUsize::new(0),
            loads: AtomicUsize::new(0),
            comparisons: AtomicUsize::new(0),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            batch_reads: AtomicUsize::new(0),
            single_page_reads: AtomicUsize::new(0),
        };
        local.dump_into(&sink);

        assert_eq!(sink.parts.load(Ordering::Relaxed), 1);
        assert_eq!(sink.loads.load(Ordering::Relaxed), 1);
        assert_eq!(sink.comparisons.load(Ordering::Relaxed), 5);
        assert_eq!(sink.hits.load(Ordering::Relaxed), 2);
        assert_eq!(sink.misses.load(Ordering::Relaxed), 3);
        assert_eq!(sink.batch_reads.load(Ordering::Relaxed), 3);
        assert_eq!(sink.single_page_reads.load(Ordering::Relaxed), 4);
    }

    #[derive(Clone)]
    struct BytesKey;

    impl CacheKey for BytesKey {
        type ValueType = Vec<u8>;

        fn key(&self) -> std::borrow::Cow<'_, str> {
            "bytes".into()
        }

        fn type_name() -> &'static str {
            "TestBytes"
        }
    }

    struct Budgeted(BudgetReader);

    impl MetricsCollector for Budgeted {
        fn record_parts_loaded(&self, _: usize) {}
        fn record_index_loads(&self, _: usize) {}
        fn record_comparisons(&self, _: usize) {}
        fn read_budget(&self) -> Option<BudgetReader> {
            Some(self.0.sibling())
        }
    }

    /// A held load keeps its exact charge until dropped unless the cache
    /// keeps the entry in RAM, and a later hit on a resident entry is free.
    /// Loaders' tests cover entries kept below RAM.
    #[tokio::test]
    async fn held_load_keeps_its_charge_unless_resident() {
        const ESTIMATE: u64 = 4096;
        for (cache, held) in [
            (LanceCache::with_capacity(1 << 20), false),
            (LanceCache::no_cache(), true),
        ] {
            let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
            let metrics = Budgeted(budget.reader(QueryId::unique()));
            let cache = WeakLanceCache::from(&cache);
            let load = || {
                get_or_load_held(
                    &cache,
                    BytesKey,
                    &metrics,
                    || async { Ok(ESTIMATE) },
                    || async { Ok(vec![7; 16]) },
                )
            };
            let (value, _) = load().await.unwrap();
            assert_eq!(*value, vec![7; 16]);
            let expected = if held { ESTIMATE } else { 0 };
            assert_eq!(budget.reserved_bytes(), expected, "held {held}");
            drop(value);
            assert_eq!(budget.reserved_bytes(), 0);
            if !held {
                budget.reset_peak();
                let (_value, hit) = load().await.unwrap();
                assert!(hit);
                assert_eq!(budget.stats().peak_reserved_bytes, 0);
            }
        }
    }

    #[test]
    fn local_metrics_collector_forwards_timings() {
        let local = LocalMetricsCollector::default();
        let sink = LocalMetricsCollector::default();
        for stage in IndexTiming::ALL {
            local.record_timing(stage, Duration::from_nanos(7));
            local.record_timing(stage, Duration::from_nanos(11));
        }
        local.dump_into(&sink);
        for stage in IndexTiming::ALL {
            assert_eq!(sink.timings[stage as usize].load(Ordering::Relaxed), 18);
        }
    }

    #[test]
    fn local_metrics_collector_record_into_is_non_consuming() {
        let local = LocalMetricsCollector::default();
        for (idx, stage) in IndexTiming::ALL.into_iter().enumerate() {
            local.record_timing(stage, Duration::from_nanos((idx as u64 + 1) * 10));
        }
        local.record_parts_loaded(2);
        local.record_index_loads(3);
        local.record_comparisons(11);
        local.record_index_cache_hits(4);
        local.record_index_cache_misses(5);
        local.record_batch_reads(6);
        local.record_single_page_reads(7);

        let first = LocalMetricsCollector::default();
        local.record_into(&first);

        assert_eq!(first.parts_loaded.load(Ordering::Relaxed), 2);
        assert_eq!(first.index_loads.load(Ordering::Relaxed), 3);
        assert_eq!(first.comparisons.load(Ordering::Relaxed), 11);
        assert_eq!(first.index_cache_hits(), 4);
        assert_eq!(first.index_cache_misses(), 5);
        assert_eq!(first.batch_reads(), 6);
        assert_eq!(first.single_page_reads(), 7);
        for (idx, stage) in IndexTiming::ALL.into_iter().enumerate() {
            assert_eq!(
                first.timings[stage as usize].load(Ordering::Relaxed),
                (idx + 1) * 10
            );
        }

        // Underlying counts remain intact after `record_into` and keep accumulating.
        assert_eq!(local.parts_loaded.load(Ordering::Relaxed), 2);
        assert_eq!(local.comparisons.load(Ordering::Relaxed), 11);
        local.record_part_load();
        local.record_comparisons(4);
        local.record_timing(IndexTiming::Search, Duration::from_nanos(5));

        let second = LocalMetricsCollector::default();
        local.record_into(&second);
        assert_eq!(second.parts_loaded.load(Ordering::Relaxed), 3);
        assert_eq!(second.index_loads.load(Ordering::Relaxed), 3);
        assert_eq!(second.comparisons.load(Ordering::Relaxed), 15);
        assert_eq!(second.index_cache_hits(), 4);
        assert_eq!(second.index_cache_misses(), 5);
        assert_eq!(second.batch_reads(), 6);
        assert_eq!(second.single_page_reads(), 7);
        assert_eq!(
            second.timings[IndexTiming::Search as usize].load(Ordering::Relaxed),
            (IndexTiming::Search as usize + 1) * 10 + 5
        );
        // Forwarding into `second` must not alter `first`.
        assert_eq!(first.parts_loaded.load(Ordering::Relaxed), 2);
        assert_eq!(first.comparisons.load(Ordering::Relaxed), 11);
    }

    #[test]
    fn no_op_metrics_collector_ignores_cache_counts() {
        // Ensures existing implementors that do not override cache-count methods
        // remain sound (default impl is a no-op).
        let collector = NoOpMetricsCollector;
        collector.record_index_cache_hit();
        collector.record_index_cache_miss();
        collector.record_index_cache_hits(10);
        collector.record_index_cache_misses(20);
        collector.record_batch_read();
        collector.record_batch_reads(10);
        collector.record_single_page_read();
        collector.record_single_page_reads(10);
    }
}
