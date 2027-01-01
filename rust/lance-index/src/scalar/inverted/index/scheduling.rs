// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::Poll;

use futures::{Stream, TryStreamExt};
use lance_core::{Result, utils::tokio::spawn_cpu};
use tokio::sync::OwnedMutexGuard;

use super::format::{DEFAULT_FTS_SEARCH_CHUNK, configured_fts_search_chunk};
use crate::scalar::inverted::{FtsSearchMemory, FtsSearchResults};

// A large partition can retain much more position data than a small one. Bound
// the data queued with each CPU task independently of the partition count.
// One indivisible partition may exceed this target and is scored alone.
const SCORING_BATCH_BYTES: usize = 16 * 1024 * 1024;

fn ready_scoring_chunks<T, S, W>(
    loads: S,
    max_items: usize,
    max_bytes: usize,
    weight: W,
) -> impl Stream<Item = Result<Vec<T>>>
where
    S: Stream<Item = Result<T>>,
    W: Fn(&T) -> usize,
{
    debug_assert!(
        max_items > 0 && max_bytes > 0,
        "scoring chunk item and byte targets must be positive"
    );
    let mut loads = Box::pin(loads);
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    let mut pending = None;
    let mut finished = false;
    futures::stream::poll_fn(move |cx| {
        if finished {
            return Poll::Ready(None);
        }
        loop {
            let (item, bytes) = match pending.take() {
                Some(item) => item,
                None => match loads.as_mut().poll_next(cx) {
                    Poll::Ready(Some(Ok(item))) => {
                        let bytes = weight(&item);
                        (item, bytes)
                    }
                    Poll::Ready(Some(Err(error))) => {
                        finished = true;
                        batch.clear();
                        return Poll::Ready(Some(Err(error)));
                    }
                    Poll::Ready(None) => {
                        finished = true;
                        return Poll::Ready(
                            (!batch.is_empty()).then(|| Ok(std::mem::take(&mut batch))),
                        );
                    }
                    Poll::Pending if batch.is_empty() => return Poll::Pending,
                    Poll::Pending => {
                        batch_bytes = 0;
                        return Poll::Ready(Some(Ok(std::mem::take(&mut batch))));
                    }
                },
            };
            if !batch.is_empty() && batch_bytes.saturating_add(bytes) > max_bytes {
                // Retain only the next item, rather than materializing a whole
                // count-based chunk before splitting it into smaller tasks.
                pending = Some((item, bytes));
                batch_bytes = 0;
                return Poll::Ready(Some(Ok(std::mem::take(&mut batch))));
            }
            batch_bytes = batch_bytes.saturating_add(bytes);
            batch.push(item);
            if batch.len() >= max_items || batch_bytes >= max_bytes {
                batch_bytes = 0;
                return Poll::Ready(Some(Ok(std::mem::take(&mut batch))));
            }
        }
    })
}

/// A finite search admits a single partition and returns its permit with the
/// output for the caller to hold through the merge. Without a pool limit,
/// consume ready inputs in up to two CPU batches with one pending input.
/// Their byte target measures inputs after fetch yields them.
pub(super) async fn score_ready_partitions<T, R, S, W, F>(
    memory: Option<Arc<FtsSearchMemory>>,
    loads: S,
    chunk_size: usize,
    weight: W,
    score: F,
) -> Result<(FtsSearchResults<R>, Option<OwnedMutexGuard<()>>)>
where
    T: Send + 'static,
    R: Send + 'static,
    S: Stream<Item = Result<T>>,
    W: Fn(&T) -> usize,
    F: Fn(Vec<T>) -> Result<FtsSearchResults<R>> + Clone + Send + 'static,
{
    if let Some(memory) = memory {
        // A limited chunk contains exactly one partition. Take the permit
        // before polling any load and move it through the actual CPU job:
        // cancelling the async caller does not wait for a running scorer to
        // stop. The caller keeps the permit until it has merged the temporary
        // results.
        debug_assert_eq!(chunk_size, 1);
        let permit = memory.admit_partition().await;
        let loaded: Vec<T> = loads.try_collect().await?;
        if loaded.is_empty() {
            return Ok((FtsSearchResults::unaccounted(Vec::new()), Some(permit)));
        }
        return spawn_cpu(move || Ok((score(loaded)?, Some(permit)))).await;
    }
    let batches = score_ready_batches(loads, chunk_size, weight, score);
    futures::pin_mut!(batches);
    let Some(mut output) = batches.try_next().await? else {
        return Ok((FtsSearchResults::unaccounted(Vec::new()), None));
    };
    while let Some(batch) = batches.try_next().await? {
        output.append(batch)?;
    }
    Ok((output, None))
}

fn score_ready_batches<T, R, S, W, F>(
    loads: S,
    chunk_size: usize,
    weight: W,
    score: F,
) -> impl Stream<Item = Result<R>>
where
    T: Send + 'static,
    R: Send + 'static,
    S: Stream<Item = Result<T>>,
    W: Fn(&T) -> usize,
    F: Fn(Vec<T>) -> Result<R> + Clone + Send + 'static,
{
    ready_scoring_chunks(loads, chunk_size, SCORING_BATCH_BYTES, weight)
        .map_ok(move |loaded| {
            let score = score.clone();
            async move { spawn_cpu(move || score(loaded)).await }
        })
        .try_buffer_unordered(2)
}

/// Preserve the original partition-load window when scoring batches shrink.
pub(super) fn buffered_search_chunks(
    partitions: usize,
    chunk: usize,
    workers: usize,
    io_parallelism: usize,
) -> usize {
    if chunk >= DEFAULT_FTS_SEARCH_CHUNK || configured_fts_search_chunk().is_some() {
        return workers;
    }
    // The caller caps workers at 32, bounding this product to 512. Keeping
    // only `workers` small batches in flight would reduce remote I/O overlap.
    let load_window = partitions.div_ceil(DEFAULT_FTS_SEARCH_CHUNK).min(workers)
        * DEFAULT_FTS_SEARCH_CHUNK.min(io_parallelism);
    load_window.div_ceil(chunk.min(io_parallelism)).max(1)
}

// All indices share the CPU pool, so query pressure must span index instances.
pub(in crate::scalar::inverted) static MODERN_SEARCHES: SearchConcurrency = SearchConcurrency {
    active: AtomicUsize::new(0),
};

#[derive(Default)]
pub(in crate::scalar::inverted) struct SearchConcurrency {
    active: AtomicUsize,
}

impl SearchConcurrency {
    pub(in crate::scalar::inverted) fn enter(&self) -> SearchGuard<'_> {
        self.active.fetch_add(1, Ordering::Relaxed);
        SearchGuard(self)
    }
}

pub(in crate::scalar::inverted) struct SearchGuard<'a>(&'a SearchConcurrency);

impl SearchGuard<'_> {
    pub(super) fn scheduling(
        &self,
        partitions: usize,
        workers: usize,
        io_parallelism: usize,
        memory: Option<&FtsSearchMemory>,
    ) -> (usize, usize) {
        if memory.is_some() {
            // Neither a posting's decoded size nor its scoring peak is known
            // before loading. Merge one partition before starting the next.
            return (1, 1);
        }
        let chunk = self.chunk_size(partitions, workers);
        (
            chunk,
            buffered_search_chunks(partitions, chunk, workers, io_parallelism),
        )
    }

    pub(super) fn chunk_size(&self, partitions: usize, workers: usize) -> usize {
        configured_fts_search_chunk().unwrap_or_else(|| {
            // Keep roughly two waves of work per available worker so uneven
            // partitions do not leave a lone query waiting on a large batch.
            // Concurrent searches already supply parallel work and use larger
            // batches. Power-of-two sizes avoid small changes in query pressure
            // repeatedly changing the task shape.
            let active = self.0.active.load(Ordering::Relaxed).max(1);
            let workers_per_search = workers.div_ceil(active).max(1);
            (partitions / workers_per_search / 2)
                .clamp(2, DEFAULT_FTS_SEARCH_CHUNK)
                .next_power_of_two()
        })
    }

    /// Partition chunk size and in-flight task limit for multi-partition
    /// compound scoring on `lance-cpu`.
    ///
    /// Unlike `chunk_size` (which targets two waves per worker and floors at 2
    /// for streaming I/O+CPU overlap), compound scoring runs after partitions
    /// are loaded, so low concurrency uses `1` partition per task to preserve
    /// full intra-query parallelism, while high concurrency collapses
    /// partitions into larger chunks (up to `DEFAULT_FTS_SEARCH_CHUNK`) and
    /// caps in-flight `spawn_cpu` tasks to avoid oversubscribing the shared
    /// CPU pool or violating `with_compute_concurrency`.
    pub(in crate::scalar::inverted) fn compound_scheduling(
        &self,
        partitions: usize,
        workers: usize,
    ) -> (usize, usize) {
        let workers = workers.max(1);
        if let Some(chunk) = configured_fts_search_chunk() {
            return (chunk, workers);
        }
        let active = self.0.active.load(Ordering::Relaxed).max(1);
        let workers_per_search = workers.div_ceil(active).max(1);
        let chunk = partitions
            .div_ceil(workers_per_search)
            .clamp(1, DEFAULT_FTS_SEARCH_CHUNK);
        (chunk, workers_per_search)
    }

    /// Term chunk size and in-flight task limit for `combined_fields` term
    /// materialization on `lance-cpu`.
    ///
    /// Unlike `chunk_size` (which batches partition I/O+CPU waves), all loaded
    /// postings are already resident in memory before term materialization
    /// starts. We therefore do not impose a 16-item ceiling: when
    /// `workers_per_search == 1` (single worker or saturated concurrency),
    /// `chunk_size >= terms` keeps all terms in a single `spawn_cpu` hop,
    /// while multi-worker queries finish materialization in one parallel wave.
    pub(in crate::scalar::inverted) fn combined_term_scheduling(
        &self,
        terms: usize,
        workers: usize,
    ) -> (usize, usize) {
        let workers = workers.max(1);
        let active = self.0.active.load(Ordering::Relaxed).max(1);
        let workers_per_search = workers.div_ceil(active).max(1);
        let chunk = terms.div_ceil(workers_per_search).max(1);
        (chunk, workers_per_search)
    }
}

impl Drop for SearchGuard<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use futures::StreamExt;
    use tokio::sync::{Notify, oneshot};

    use super::super::search_candidates::{
        PartitionCandidates, rescore_partition_candidates_with_memory,
    };
    use super::super::{DocCandidate, DocId, MemBM25Scorer, Scorer};
    use super::*;

    async fn score_ready_partitions<T, R, S, W, F>(
        loads: S,
        chunk_size: usize,
        weight: W,
        score: F,
    ) -> Result<Vec<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        S: Stream<Item = Result<T>>,
        W: Fn(&T) -> usize,
        F: Fn(Vec<T>) -> Result<Vec<R>> + Clone + Send + 'static,
    {
        score_ready_batches(loads, chunk_size, weight, score)
            .try_concat()
            .await
    }

    #[tokio::test]
    async fn posting_admission_precedes_loading_and_survives_scoring() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let loaded = Arc::new(AtomicUsize::new(0));
        let segment = || {
            let loaded = loaded.clone();
            super::score_ready_partitions(
                Some(memory.clone()),
                futures::stream::once(async move { Ok(loaded.fetch_add(1, Ordering::Relaxed)) }),
                1,
                |_| 1,
                |rows| Ok(FtsSearchResults::unaccounted(rows)),
            )
        };
        let (first, permit) = segment().await.unwrap();
        assert_eq!(first.rows, [0]);
        let mut cancelled = Box::pin(segment());
        assert!(futures::poll!(&mut cancelled).is_pending());
        drop(cancelled);
        let mut next = Box::pin(segment());
        assert!(futures::poll!(&mut next).is_pending());
        assert_eq!(loaded.load(Ordering::Relaxed), 1);
        drop((first, permit));
        let (second, _) = tokio::time::timeout(Duration::from_secs(5), next)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.rows, [1]);
    }

    #[tokio::test]
    async fn ready_partition_releases_before_pending_load() {
        let released = std::sync::Arc::new(AtomicUsize::new(0));
        let progress = released.clone();
        let loads = futures::stream::once(async { Ok(7) }).chain(futures::stream::once(async {
            // The next read cannot acquire its resource until the first
            // result has been consumed, even though both fit one CPU batch.
            while progress.load(Ordering::Acquire) == 0 {
                tokio::task::yield_now().await;
            }
            Ok(11)
        }));
        let mut result = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            score_ready_partitions(
                loads,
                16,
                |_| 1,
                move |items| {
                    released.fetch_add(items.len(), Ordering::Release);
                    Ok(items)
                },
            ),
        )
        .await
        .expect("ready work must not wait for the whole I/O window")
        .unwrap();
        result.sort_unstable();
        assert_eq!(result, vec![7, 11]);
    }

    #[tokio::test]
    async fn ready_scoring_bounds_retained_batches() {
        struct Input(std::sync::Arc<AtomicUsize>, usize);
        impl Drop for Input {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let live = std::sync::Arc::new(AtomicUsize::new(0));
        let peak = std::sync::Arc::new(AtomicUsize::new(0));
        let loads = futures::stream::iter(0..33).map(|id| {
            let count = live.fetch_add(1, Ordering::Relaxed) + 1;
            peak.fetch_max(count, Ordering::Relaxed);
            Ok(Input(live.clone(), id))
        });
        let mut result = score_ready_partitions(
            loads,
            4,
            |_| 1,
            |items| {
                assert!(items.len() <= 4);
                Ok(items.into_iter().map(|item| item.1).collect())
            },
        )
        .await
        .unwrap();
        result.sort_unstable();
        assert_eq!(result, (0..33).collect::<Vec<_>>());
        assert!(peak.load(Ordering::Relaxed) <= 8);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }

    #[rstest::rstest]
    #[case::consume(false)]
    #[case::cancel(true)]
    #[tokio::test]
    async fn scored_partition_keeps_output_reserved_until_drop(#[case] cancel: bool) {
        struct NotifyOnDrop(Arc<Notify>);

        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                self.0.notify_one();
            }
        }

        struct ScoredPartition {
            rows: FtsSearchResults<(DocId, f32)>,
            _released: NotifyOnDrop,
        }

        let doc_id = DocId::new(0);
        let scorer = MemBM25Scorer::new(2, 1, Default::default());
        let expected_score = scorer.doc_weight(2, 2);
        let partition = PartitionCandidates {
            idf_by_position: vec![1.0],
            grouped_expansions: Vec::new(),
            candidates: vec![DocCandidate {
                document: doc_id,
                freqs: vec![(0, 2)],
                doc_length: 2,
                score: 0.0,
            }],
        };
        let (finish_loading, pending_load) = oneshot::channel::<()>();
        let loads = futures::stream::iter([Ok(partition)])
            .chain(futures::stream::once(pending_load).filter_map(|_| std::future::ready(None)));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let produced = Arc::new(Notify::new());
        let released = Arc::new(Notify::new());
        let mut scoring = Box::pin(super::score_ready_partitions(None, loads, 1, |_| 1, {
            let memory = FtsSearchMemory::for_pool(&pool).unwrap();
            let produced = produced.clone();
            let released = released.clone();
            move |mut partitions| {
                let rows = rescore_partition_candidates_with_memory(
                    partitions.pop().unwrap(),
                    &scorer,
                    Some(memory.as_ref()),
                    None,
                    None,
                )?;
                let output = ScoredPartition {
                    rows,
                    _released: NotifyOnDrop(released.clone()),
                };
                produced.notify_one();
                Ok(FtsSearchResults::unaccounted(vec![output]))
            }
        }));

        let timeout = Duration::from_secs(10);
        tokio::time::timeout(timeout, async {
            tokio::select! {
                _ = produced.notified() => {},
                _ = &mut scoring => panic!("scoring finished while an input was pending"),
            }
        })
        .await
        .expect("the ready partition must score before the pending input finishes");
        assert!(pool.reserved() > 0);

        if cancel {
            drop(scoring);
        } else {
            finish_loading.send(()).unwrap();
            let (output, _) = tokio::time::timeout(timeout, scoring)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].rows.rows, [(doc_id, expected_score)]);
            assert_eq!(
                pool.reserved(),
                output[0].rows.rows.capacity() * std::mem::size_of::<(DocId, f32)>()
            );
            drop(output);
        }
        tokio::time::timeout(timeout, released.notified())
            .await
            .expect("the output must release its reservation after consumption or cancellation");
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn ready_scoring_limits_bytes_without_splitting_partitions() {
        let mib = 1024 * 1024;
        let weights = [12 * mib, 8 * mib, 8 * mib, 20 * mib, usize::MAX, 0];
        let loads = futures::stream::iter(weights.into_iter().enumerate().map(Ok));
        let mut result = score_ready_partitions(
            loads,
            16,
            |item| item.1,
            |items| {
                let bytes = items.iter().map(|item| item.1).sum::<usize>();
                assert!(bytes <= SCORING_BATCH_BYTES || items.len() == 1);
                Ok(items.into_iter().map(|item| item.0).collect())
            },
        )
        .await
        .unwrap();
        result.sort_unstable();
        assert_eq!(result, (0..weights.len()).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn ready_scoring_limits_zero_byte_item_count() {
        let batches = ready_scoring_chunks(
            futures::stream::iter((0..7).map(Ok)),
            2,
            SCORING_BATCH_BYTES,
            |_| 0,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        assert!(batches.iter().all(|batch| batch.len() <= 2));
        assert_eq!(batches.concat(), (0..7).collect::<Vec<_>>());
    }

    struct WeightedInput {
        live: std::sync::Arc<AtomicUsize>,
        bytes: usize,
        id: usize,
    }

    impl Drop for WeightedInput {
        fn drop(&mut self) {
            self.live.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn ready_scoring_releases_weighted_inputs() {
        let live = std::sync::Arc::new(AtomicUsize::new(0));
        let peak = std::sync::Arc::new(AtomicUsize::new(0));
        let bytes = 12 * 1024 * 1024;
        let loads = futures::stream::iter(0..17).map(|id| {
            let retained = live.fetch_add(bytes, Ordering::Relaxed) + bytes;
            peak.fetch_max(retained, Ordering::Relaxed);
            Ok(WeightedInput {
                live: live.clone(),
                bytes,
                id,
            })
        });
        let mut result = score_ready_partitions(
            loads,
            16,
            |item| item.bytes,
            |items| Ok(items.into_iter().map(|item| item.id).collect()),
        )
        .await
        .unwrap();
        result.sort_unstable();
        assert_eq!(result, (0..17).collect::<Vec<_>>());
        // Two submitted batches plus the next partition that did not fit.
        assert!(peak.load(Ordering::Relaxed) <= 3 * bytes);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn ready_scoring_drop_releases_pending_input() {
        let live = std::sync::Arc::new(AtomicUsize::new(0));
        let bytes = 12 * 1024 * 1024;
        let loads = futures::stream::iter(0..3).map(|id| {
            live.fetch_add(bytes, Ordering::Relaxed);
            Ok(WeightedInput {
                live: live.clone(),
                bytes,
                id,
            })
        });
        let mut batches = Box::pin(ready_scoring_chunks(
            loads,
            16,
            SCORING_BATCH_BYTES,
            |item| item.bytes,
        ));
        let first = batches.next().await.unwrap().unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(live.load(Ordering::Relaxed), 2 * bytes);
        drop(first);
        drop(batches);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn ready_scoring_error_releases_unsubmitted_input() {
        let live = std::sync::Arc::new(AtomicUsize::new(12));
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let scored = calls.clone();
        let loads = futures::stream::iter([
            Ok(WeightedInput {
                live: live.clone(),
                bytes: 12,
                id: 0,
            }),
            Err(lance_core::Error::index("load failed")),
        ]);
        let error = score_ready_partitions(
            loads,
            16,
            |item| item.bytes,
            move |items| {
                scored.fetch_add(1, Ordering::Relaxed);
                Ok(items.into_iter().map(|item| item.id).collect())
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(&error, lance_core::Error::Index { .. }));
        assert!(error.to_string().contains("load failed"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }

    #[rstest::rstest]
    #[case::remote(128, 2, 32, 128, 128)]
    #[case::local(128, 2, 32, 8, 64)]
    #[case::partial_last_batch(37, 2, 32, 8, 21)]
    #[case::few_workers(128, 4, 2, 8, 16)]
    #[case::empty(0, 2, 32, 8, 0)]
    fn scoring_batches_preserve_load_parallelism(
        #[case] partitions: usize,
        #[case] chunk: usize,
        #[case] workers: usize,
        #[case] io_parallelism: usize,
        #[case] baseline_loads: usize,
    ) {
        let concurrency = buffered_search_chunks(partitions, chunk, workers, io_parallelism);
        let partitions = (0..partitions).collect::<Vec<_>>();
        let initial_loads: usize = partitions
            .chunks(chunk)
            .take(concurrency)
            .map(|batch| batch.len().min(io_parallelism))
            .sum();
        assert!(initial_loads >= baseline_loads);
        assert!(concurrency > 0);
    }

    #[test]
    fn concurrent_searches_share_workers() {
        let concurrency = SearchConcurrency::default();
        let first = concurrency.enter();
        assert_eq!(first.chunk_size(128, 32), 2);
        let second = concurrency.enter();
        assert_eq!(second.chunk_size(128, 32), 4);
        let third = concurrency.enter();
        let fourth = concurrency.enter();
        assert_eq!(fourth.chunk_size(128, 32), 8);
        drop((second, third, fourth));
        assert_eq!(first.chunk_size(128, 32), 2);
    }

    #[rstest::rstest]
    #[case::few_partitions(2, 32, 2)]
    #[case::one_worker(128, 1, 16)]
    #[case::many_partitions(1024, 32, 16)]
    fn batches_remain_bounded(
        #[case] partitions: usize,
        #[case] workers: usize,
        #[case] expected: usize,
    ) {
        let concurrency = SearchConcurrency::default();
        assert_eq!(
            concurrency.enter().chunk_size(partitions, workers),
            expected
        );
    }

    #[tokio::test]
    async fn cancellation_releases_query_pressure() {
        let concurrency = std::sync::Arc::new(SearchConcurrency::default());
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn({
            let concurrency = concurrency.clone();
            async move {
                let _guard = concurrency.enter();
                ready_tx.send(()).unwrap();
                std::future::pending::<()>().await;
            }
        });
        ready_rx.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(concurrency.enter().chunk_size(128, 32), 2);
    }

    #[test]
    fn compound_scheduling_adapts_to_concurrency() {
        let concurrency = SearchConcurrency::default();
        let g1 = concurrency.enter();
        // Low concurrency preserves per-partition parallelism (chunk = 1).
        assert_eq!(g1.compound_scheduling(0, 32), (1, 32));
        assert_eq!(g1.compound_scheduling(1, 32), (1, 32));
        assert_eq!(g1.compound_scheduling(4, 32), (1, 32));
        assert_eq!(g1.compound_scheduling(8, 32), (1, 32));
        assert_eq!(g1.compound_scheduling(16, 32), (1, 32));
        assert_eq!(g1.compound_scheduling(64, 32), (2, 32));
        // Zero / single workers never divide by zero and cap in-flight tasks at 1.
        assert_eq!(g1.compound_scheduling(4, 0), (4, 1));
        assert_eq!(g1.compound_scheduling(64, 0), (DEFAULT_FTS_SEARCH_CHUNK, 1));
        assert_eq!(g1.compound_scheduling(64, 1), (DEFAULT_FTS_SEARCH_CHUNK, 1));

        // At active = 16 on 32 workers, workers_per_search = 2.
        let extra_15: Vec<_> = (0..15).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.compound_scheduling(4, 32), (2, 2));
        assert_eq!(g1.compound_scheduling(5, 32), (3, 2));
        assert_eq!(g1.compound_scheduling(8, 32), (4, 2));
        assert_eq!(g1.compound_scheduling(16, 32), (8, 2));

        // At active = 32 on 32 workers, workers_per_search = 1: collapse into one task (capped at 16).
        let extra_16: Vec<_> = (0..16).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.compound_scheduling(4, 32), (4, 1));
        assert_eq!(g1.compound_scheduling(8, 32), (8, 1));
        assert_eq!(g1.compound_scheduling(16, 32), (16, 1));
        assert_eq!(
            g1.compound_scheduling(64, 32),
            (DEFAULT_FTS_SEARCH_CHUNK, 1)
        );

        // Saturated active > workers (e.g., C=64 on 32 workers) keeps max_in_flight = 1.
        let extra_32: Vec<_> = (0..32).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.compound_scheduling(4, 32), (4, 1));
        assert_eq!(
            g1.compound_scheduling(64, 32),
            (DEFAULT_FTS_SEARCH_CHUNK, 1)
        );
        // 54 workers at active = 64 also collapses to (chunk, 1).
        assert_eq!(g1.compound_scheduling(4, 54), (4, 1));

        drop(extra_32);
        drop(extra_16);
        drop(extra_15);
        assert_eq!(g1.compound_scheduling(4, 32), (1, 32));
    }

    #[test]
    fn combined_term_scheduling_adapts_to_concurrency() {
        let concurrency = SearchConcurrency::default();
        let g1 = concurrency.enter();
        // Low concurrency: 1 term per task up to `workers`, 1 wave beyond `workers`.
        assert_eq!(g1.combined_term_scheduling(0, 32), (1, 32));
        assert_eq!(g1.combined_term_scheduling(1, 32), (1, 32));
        assert_eq!(g1.combined_term_scheduling(4, 32), (1, 32));
        assert_eq!(g1.combined_term_scheduling(20, 32), (1, 32));
        assert_eq!(g1.combined_term_scheduling(64, 32), (2, 32));

        // Zero / single workers keep everything in one chunk (even >16 terms).
        assert_eq!(g1.combined_term_scheduling(0, 0), (1, 1));
        assert_eq!(g1.combined_term_scheduling(4, 0), (4, 1));
        assert_eq!(g1.combined_term_scheduling(20, 1), (20, 1));
        assert_eq!(g1.combined_term_scheduling(64, 1), (64, 1));

        // At active = 16 on 32 workers, workers_per_search = 2; on 54 workers,
        // non-divisible `54.div_ceil(16) = 4`.
        let extra_15: Vec<_> = (0..15).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.combined_term_scheduling(4, 32), (2, 2));
        assert_eq!(g1.combined_term_scheduling(5, 32), (3, 2));
        assert_eq!(g1.combined_term_scheduling(20, 32), (10, 2));
        assert_eq!(g1.combined_term_scheduling(64, 32), (32, 2));
        assert_eq!(g1.combined_term_scheduling(20, 54), (5, 4));

        // At active = 32 on 32 workers, workers_per_search = 1: single chunk for all term counts.
        let extra_16: Vec<_> = (0..16).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.combined_term_scheduling(4, 32), (4, 1));
        assert_eq!(g1.combined_term_scheduling(20, 32), (20, 1));
        assert_eq!(g1.combined_term_scheduling(64, 32), (64, 1));

        // Saturated active > workers (C=64 on 32 and 54 workers).
        let extra_32: Vec<_> = (0..32).map(|_| concurrency.enter()).collect();
        assert_eq!(g1.combined_term_scheduling(20, 32), (20, 1));
        assert_eq!(g1.combined_term_scheduling(20, 54), (20, 1));

        drop(extra_32);
        drop(extra_16);
        drop(extra_15);
        assert_eq!(g1.combined_term_scheduling(4, 32), (1, 32));
    }
}
