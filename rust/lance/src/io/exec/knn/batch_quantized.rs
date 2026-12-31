// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow::array::{Float32Builder, Int32Builder, UInt64Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_select::concat::concat_batches;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::physical_plan::metrics::{Count, Time};
use futures::stream::FuturesUnordered;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_index::IndexType;
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::minhash_lsh::{MinHashHit, TopHits};
use lance_index::vector::{ApproxMode, Query, VectorIndex};
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;
use tokio::sync::{OnceCell, Semaphore};
use tracing::{Instrument, trace_span};

use super::adaptive_probe::AutoProbePolicy;
use super::batch::ANNIvfBatchExec;
use super::refine::{ChunkRefiner, EXACT_WORK_BYTES};
use super::translate_hits_to_row_ids;
use super::{
    AnnIndexMetrics, ResultRestriction, SegmentFilter, batch_probe, cached_quantized_partition,
    cached_quantized_partition_nonblocking, capped_cpu_pool_size, check_segment_contract,
    delta_segment_efs, knn_empty_result_schema, normalize_query_for_index, quantized_top_k,
    restrict_to_segment,
};
use crate::Dataset;
use crate::dataset::rowids::RowAddrToRowId;
use crate::index::loading::VectorOpenSchedulers;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::ivf::{
    VectorQueryContract,
    search_memory::{PartitionReservation, PartitionSearchMemory, SegmentSearchMemory},
    v2::{load_shared_quantized_partition, quantized_partition_cache_miss},
};
use crate::index::vector::vector_segments_row_addr_to_row_id;
use crate::session::index_caches::{
    QuantizedRefinementCache, QuantizedRefinementKey, QuantizedRefinementOptions,
};

/// Target for query/probe assignments, result heaps and candidate buffers.
const STAGING_BYTES: usize = 32 * 1024 * 1024;
/// Limit concurrently pinned partition storage and row-sized scoring scratch.
/// A partition larger than this estimate runs by itself.
const PARTITION_WORK_BYTES: usize = 32 * 1024 * 1024;
const MAX_SCORERS_PER_PARTITION: usize = 4;
/// Cap chunk width independently of the size estimate for small queries.
const MAX_QUERIES_PER_CHUNK: usize = 128;
/// Cap concurrent vector segment opens to bound transient centroid and
/// resident-column decode memory on tables with many segments and high store
/// parallelism.
const MAX_CONCURRENT_VECTOR_OPENS: usize = 16;

/// Compute the tightest `io_parallelism` across the distinct object stores
/// backing `indices`, resolving bases in manifest traversal order.
pub(super) async fn vector_open_concurrency(
    dataset: &Dataset,
    indices: &[IndexMetadata],
) -> DataFusionResult<usize> {
    if indices.len() <= 1 {
        return Ok(1);
    }
    let mut seen_bases = Vec::<Option<u32>>::new();
    let mut min_parallelism = usize::MAX;
    for metadata in indices {
        if !seen_bases.contains(&metadata.base_id) {
            seen_bases.push(metadata.base_id);
            let store = dataset.storage_for_index(metadata).await?;
            min_parallelism = min_parallelism.min(store.io_parallelism().max(1));
        }
    }
    Ok(min_parallelism
        .min(MAX_CONCURRENT_VECTOR_OPENS)
        .min(indices.len())
        .max(1))
}

/// Open a slice of vector index segments using the given concurrency cap,
/// sharing one `ScanScheduler` per resolved object store when opening
/// concurrently and preserving manifest order for results and errors.
pub(super) async fn open_vector_segments_for_batch_with_concurrency(
    dataset: &Dataset,
    column: &str,
    indices: &[IndexMetadata],
    open_concurrency: usize,
    index_metrics: &dyn MetricsCollector,
) -> DataFusionResult<Vec<Arc<dyn VectorIndex>>> {
    let open_concurrency = open_concurrency.min(indices.len()).max(1);
    if indices.len() <= 1 || open_concurrency <= 1 {
        let mut opened = Vec::with_capacity(indices.len());
        for metadata in indices {
            let _timer = IndexTimer::new(index_metrics, IndexTiming::IndexOpen);
            opened.push(
                dataset
                    .open_vector_index_from_metadata_for_query(column, metadata, index_metrics)
                    .await?,
            );
        }
        return Ok(opened);
    }
    let shared_schedulers = VectorOpenSchedulers::default();
    let _timer = IndexTimer::new(index_metrics, IndexTiming::IndexOpen);
    let opened_result: crate::Result<Vec<Arc<dyn VectorIndex>>> = stream::iter(0..indices.len())
        .map(|idx| {
            let metadata = &indices[idx];
            let shared_schedulers = &shared_schedulers;
            async move {
                dataset
                    .open_vector_index_from_metadata_for_query_with_schedulers(
                        column,
                        metadata,
                        index_metrics,
                        Some(shared_schedulers),
                    )
                    .await
            }
        })
        .buffered(open_concurrency)
        .try_collect()
        .await;
    shared_schedulers.flush_open_io_stats(index_metrics).await;
    shared_schedulers.publish_live_indices(dataset).await;
    Ok(opened_result?)
}

/// Open all vector index segments for a batch query within the tightest
/// backing-store `io_parallelism` bound, sharing one `ScanScheduler` per
/// resolved object store and preserving manifest order for results and errors.
pub(super) async fn open_vector_segments_for_batch(
    dataset: &Dataset,
    column: &str,
    indices: &[IndexMetadata],
    index_metrics: &dyn MetricsCollector,
) -> DataFusionResult<Vec<Arc<dyn VectorIndex>>> {
    let open_concurrency = vector_open_concurrency(dataset, indices).await?;
    open_vector_segments_for_batch_with_concurrency(
        dataset,
        column,
        indices,
        open_concurrency,
        index_metrics,
    )
    .await
}

#[derive(Clone, Copy, Debug)]
pub struct QuantizedBatchOptions {
    factor: u32,
    candidate_limit: usize,
    queries_per_chunk: usize,
    adaptive_exact: bool,
    cache: Option<QuantizedRefinementOptions>,
}

impl QuantizedBatchOptions {
    /// Large individual searches keep the per-query path. Charge each query
    /// for the maximum size of its candidate buffers even when pools overlap.
    pub fn for_query(
        query: &Query,
        query_count: usize,
        factor: u32,
        cache: Option<QuantizedRefinementOptions>,
        retained_bytes_per_query: usize,
    ) -> Option<Self> {
        let candidate_limit = query.k.checked_mul(factor as usize)?;
        // A fixed probe can leave one partition result waiting to be merged.
        // The extra buffers cover discovery, reranking, and the chunk's heaps
        // and output. Charge every probe for its map entry and assignment.
        let probes = query.minimum_nprobes;
        if query.maximum_nprobes != Some(probes) {
            return None;
        }
        let bytes_per_query = candidate_limit
            .checked_mul(probes.checked_add(3)?)?
            .checked_mul(128)?
            .checked_add(probes.checked_mul(128)?)?
            .checked_add(query.key.len().checked_div(query_count)?.checked_mul(32)?)?
            .checked_add(512)?
            .checked_add(retained_bytes_per_query)?;
        let queries_per_chunk = (STAGING_BYTES / bytes_per_query).min(MAX_QUERIES_PER_CHUNK);
        (queries_per_chunk > 0).then_some(Self {
            factor,
            candidate_limit,
            queries_per_chunk,
            adaptive_exact: false,
            cache,
        })
    }

    pub(super) fn factor(self) -> u32 {
        self.factor
    }

    pub(crate) fn with_adaptive_exact(mut self, adaptive_exact: bool) -> Self {
        self.adaptive_exact = adaptive_exact;
        self
    }

    pub(super) fn adaptive_exact(self) -> bool {
        self.adaptive_exact
    }
}

fn prefer_independent(assignments: usize, cold_partitions: usize, workers: usize) -> bool {
    workers > 1 && assignments >= 4 && cold_partitions >= (assignments * 2).div_ceil(3)
}

/// Keep restricted scoring on the same filtered kernel while sharing the
/// segment's ready mask across every partition and query chunk.
struct PreparedSegmentMask(Arc<RowAddrMask>);

#[lance_derive::async_trait]
impl PreFilter for PreparedSegmentMask {
    async fn wait_for_ready(&self) -> crate::Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.0.clone()
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.0.selected_indices(row_ids)
    }
}

struct Segment {
    index: Arc<dyn VectorIndex>,
    policy: AutoProbePolicy,
    filter: SegmentFilter,
    cache: Option<QuantizedRefinementCache>,
    ef: Option<usize>,
    memory: Option<SegmentSearchMemory>,
}

pub(super) struct QuantizedMetrics {
    pub ownership_checks: Count,
    pub find_partitions_elapsed: Time,
    pub shared_chunks: Count,
    pub independent_chunks: Count,
    pub cached_spread_chunks: Count,
    pub probe_cache_misses: Count,
}

type Assignment = (usize, f32);

struct RankedChunk {
    queries: Vec<(Query, Option<QuantizedRefinementCache>)>,
    partitions: BTreeMap<usize, Vec<Assignment>>,
}

pub(super) struct QuantizedBatchSearch {
    segments: Vec<Segment>,
    query: Query,
    query_count: usize,
    options: QuantizedBatchOptions,
    metrics: Arc<AnnIndexMetrics>,
    quantized_metrics: QuantizedMetrics,
    cpu_count: usize,
    next_query: usize,
    previous_chunk_independent: bool,
    /// Turns the addresses an address-domain segment reports into the row ids
    /// the refiner takes by and the plan above expects. `None` when the two
    /// coincide. See [`vector_segments_row_addr_to_row_id`].
    to_row_ids: Option<Arc<RowAddrToRowId>>,
}

impl QuantizedBatchSearch {
    pub(super) async fn prepare(
        exec: ANNIvfBatchExec,
        memory: Option<Arc<PartitionSearchMemory>>,
        pre_filter: Arc<DatasetPreFilter>,
        options: QuantizedBatchOptions,
        metrics: Arc<AnnIndexMetrics>,
        target_partitions: Option<usize>,
        quantized_metrics: QuantizedMetrics,
    ) -> DataFusionResult<Self> {
        let query = exec.query();
        let dataset = exec.dataset();
        let indices = exec.indices();
        let mut segments = Vec::with_capacity(indices.len());
        let mut contract = None;
        let segment_efs = delta_segment_efs(dataset, indices, query).await?;
        let opened_indices =
            open_vector_segments_for_batch(dataset, &query.column, indices, &metrics.index_metrics)
                .await?;
        for (metadata, index) in indices.iter().zip(opened_indices) {
            check_segment_contract(
                &mut contract,
                metadata.uuid,
                VectorQueryContract::of_index(index.as_ref()),
            )?;
            quantized_metrics.ownership_checks.add(1);
            // Quantized batches always check each available ownership mask,
            // even when another segment lacks a fragment bitmap.
            let mut filter = SegmentFilter::load(
                dataset,
                metadata,
                pre_filter.clone(),
                ResultRestriction::ByOwnership,
            )
            .await?;
            let policy = AutoProbePolicy::from_env(
                query,
                index.as_ref(),
                pre_filter.as_ref(),
                filter.prefilter.as_ref(),
            )
            .await?;
            filter.prefilter.wait_for_ready().await?;
            if filter.prefilter.selects_nothing() {
                metrics.segments_skipped.add(1);
                continue;
            }
            let cache = if let Some(cache) = options.cache {
                QuantizedRefinementCache::segment_identity(dataset, metadata, cache).await?
            } else {
                None
            };
            if filter.result_mask.is_some() {
                filter.prefilter = Arc::new(PreparedSegmentMask(filter.prefilter.mask()));
            }
            segments.push(Segment {
                memory: memory.clone().map(|memory| {
                    SegmentSearchMemory::for_quantized_batch(
                        memory,
                        &index,
                        is_reranking(index.as_ref(), query),
                    )
                }),
                index,
                policy,
                filter,
                cache,
                ef: segment_efs.get(&metadata.uuid).copied(),
            });
        }
        Ok(Self {
            segments,
            query: query.clone(),
            query_count: exec.query_count(),
            options,
            metrics,
            quantized_metrics,
            cpu_count: capped_cpu_pool_size(get_num_compute_intensive_cpus(), target_partitions),
            next_query: 0,
            previous_chunk_independent: false,
            to_row_ids: vector_segments_row_addr_to_row_id(dataset, indices).await?,
        })
    }

    pub(super) async fn next_batch(
        &mut self,
        refiner: Option<&ChunkRefiner>,
    ) -> DataFusionResult<Option<RecordBatch>> {
        let start = self.next_query;
        if start == self.query_count {
            return Ok(None);
        }
        let end = start + self.options.queries_per_chunk.min(self.query_count - start);
        let dim = self.query.key.len() / self.query_count;
        let mut query = self.query.clone();
        query.key = query.key.slice(start * dim, (end - start) * dim);

        let mut candidates = (start..end)
            .map(|_| TopHits::new(self.query.k))
            .collect::<Vec<_>>();
        for segment in &self.segments {
            let ranked = segment
                .rank(
                    query.clone(),
                    end - start,
                    self.options.factor,
                    &self.quantized_metrics.find_partitions_elapsed,
                )
                .await?;
            if self.options.adaptive_exact
                && self.segments.len() == 1
                && let Some(refiner) = refiner
                && self.cpu_count > 1
                && end - start >= 4
                && ranked
                    .prefers_independent(
                        segment,
                        self.cpu_count,
                        self.previous_chunk_independent,
                        refiner.has_row_stream(),
                        &self.quantized_metrics,
                    )
                    .await
            {
                self.quantized_metrics.independent_chunks.add(1);
                let batch = self
                    .refine_independently(segment, ranked, refiner, start, dim)
                    .await?;
                self.next_query = end;
                self.previous_chunk_independent = true;
                return Ok(Some(batch));
            }
            segment
                .search_shared(
                    ranked,
                    self.options,
                    &self.metrics,
                    &mut candidates,
                    dim,
                    self.cpu_count,
                )
                .await?;
        }
        if !self.segments.is_empty() {
            self.quantized_metrics.shared_chunks.add(1);
        }
        let batch = candidate_batch(start, candidates)?;
        // The refiner takes raw vectors by row id, and so does everything
        // above this node, so an address-domain segment's hits are translated
        // here -- on the top-k a chunk returns, not on the whole scan.
        let batch = match &self.to_row_ids {
            Some(lookup) => translate_hits_to_row_ids(batch, lookup.as_ref())?,
            None => batch,
        };
        self.metrics
            .baseline_metrics
            .record_output(batch.num_rows());
        let batch = match refiner {
            Some(refiner) => refiner.refine(batch, start..end).await?,
            None => batch,
        };
        self.next_query = end;
        self.previous_chunk_independent = false;
        Ok(Some(batch))
    }

    #[tracing::instrument(level = "trace", skip_all, fields(first_query = start))]
    async fn refine_independently(
        &self,
        segment: &Segment,
        ranked: RankedChunk,
        refiner: &ChunkRefiner,
        start: usize,
        dim: usize,
    ) -> DataFusionResult<RecordBatch> {
        // Admissions are independent across the ANN and exact stages. A
        // pipeline gives up its partition reservation before waiting on a
        // take. The chunk budget covers completed output waiting for earlier
        // queries, so an early slow query cannot leave other workers idle.
        let partition_bytes = Semaphore::new(PARTITION_WORK_BYTES);
        let exact_bytes = Semaphore::new(EXACT_WORK_BYTES);
        let query_count = ranked.queries.len();
        let mut probes = vec![None; query_count];
        for (partition_id, assignments) in ranked.partitions {
            for (query_index, distance) in assignments {
                probes[query_index] = Some((partition_id, distance));
            }
        }
        let mut batches: Vec<_> = stream::iter(probes.into_iter().enumerate())
            .map(|(query_index, probe)| {
                let partition_bytes = &partition_bytes;
                let exact_bytes = &exact_bytes;
                let queries = &ranked.queries;
                async move {
                    let query_index = start + query_index;
                    let row_ids = if let Some((partition_id, distance)) = probe {
                        let query = &queries[query_index - start];
                        let cached =
                            cached_partition_result(query.1.as_ref(), partition_id, distance).await;
                        let batch = if let Some(batch) = cached {
                            self.metrics.partitions_searched.add(1);
                            batch
                        } else {
                            let rows = segment.index.partition_size(partition_id);
                            let work = PartitionWork::new(rows, dim, 1);
                            let counted = std::sync::atomic::AtomicBool::new(false);
                            let batch = cached_quantized_partition(
                                query.1.as_ref(),
                                partition_id,
                                distance,
                                || async {
                                    let _permit = partition_bytes
                                        .acquire_many(work.reserved_bytes as u32)
                                        .instrument(trace_span!(
                                            "quantized_partition_admission",
                                            query_index
                                        ))
                                        .await
                                        .map_err(|error| {
                                            DataFusionError::Internal(error.to_string())
                                        })?;
                                    // Reserve IVF partition memory strictly inside singleflight
                                    // (and after acquiring the work permit) so a follower never
                                    // holds pool bytes while waiting on a leader. Increment
                                    // `partitions_searched` only after admission so pool
                                    // observers see only earlier granted admissions.
                                    let reservation = match &segment.memory {
                                        Some(memory) => Some(memory.reserve(partition_id).await?),
                                        None => None,
                                    };
                                    self.metrics.partitions_searched.add(1);
                                    counted.store(true, std::sync::atomic::Ordering::Relaxed);
                                    segment
                                        .score_uncached(
                                            partition_id,
                                            distance,
                                            &query.0,
                                            self.options,
                                            &self.metrics,
                                            &OnceCell::new(),
                                            &reservation,
                                        )
                                        .instrument(trace_span!(
                                            "quantized_query_score",
                                            query_index
                                        ))
                                        .await
                                },
                            )
                            .await?;
                            if !counted.load(std::sync::atomic::Ordering::Relaxed) {
                                self.metrics.partitions_searched.add(1);
                            }
                            batch
                        };
                        batch
                            .column_by_name(ROW_ID)
                            .ok_or_else(|| {
                                DataFusionError::Internal("Missing ANN result column _rowid".into())
                            })?
                            .as_primitive::<UInt64Type>()
                            .clone()
                    } else {
                        UInt64Array::new_null(0)
                    };
                    // As in the shared path above: the refiner takes by row
                    // id. A candidate whose address no longer resolves is
                    // dropped rather than refined against whatever row now
                    // occupies its slot.
                    let row_ids = match &self.to_row_ids {
                        Some(lookup) => UInt64Array::from_iter_values(
                            row_ids.values().iter().filter_map(|addr| lookup(*addr)),
                        ),
                        None => row_ids,
                    };
                    self.metrics.baseline_metrics.record_output(row_ids.len());
                    let _permit = exact_bytes
                        .acquire_many(refiner.reservation(row_ids.len()) as u32)
                        .instrument(trace_span!("quantized_exact_admission", query_index))
                        .await
                        .map_err(|error| DataFusionError::Internal(error.to_string()))?;
                    Ok::<_, DataFusionError>((
                        query_index,
                        refiner.refine_query(&row_ids, query_index).await?,
                    ))
                }
                .instrument(trace_span!(
                    "quantized_independent_query",
                    query_index = start + query_index
                ))
            })
            .buffer_unordered(self.cpu_count)
            .try_collect()
            .await?;
        batches.sort_unstable_by_key(|(query_index, _)| *query_index);
        Ok(concat_batches(
            &refiner.schema(),
            batches.iter().map(|(_, batch)| batch),
        )?)
    }
}

fn candidate_batch(start: usize, candidates: Vec<TopHits>) -> DataFusionResult<RecordBatch> {
    let capacity = candidates.iter().map(|hits| hits.iter().count()).sum();
    let mut query_index = Int32Builder::with_capacity(capacity);
    let mut distance = Float32Builder::with_capacity(capacity);
    let mut row_id = UInt64Builder::with_capacity(capacity);
    for (offset, hits) in candidates.into_iter().enumerate() {
        for MinHashHit {
            distance: score,
            row_id: id,
        } in hits.into_sorted()
        {
            query_index.append_value((start + offset) as i32);
            distance.append_value(score.0);
            row_id.append_value(id);
        }
    }
    Ok(RecordBatch::try_new(
        knn_empty_result_schema(true),
        vec![
            Arc::new(query_index.finish()),
            Arc::new(distance.finish()),
            Arc::new(row_id.finish()),
        ],
    )?)
}

async fn cached_partition_result(
    cache: Option<&QuantizedRefinementCache>,
    partition_id: usize,
    dist_q_c: f32,
) -> Option<RecordBatch> {
    let cache = cache?;
    let key = QuantizedRefinementKey {
        identity: cache.identity,
        partition_id,
        dist_q_c,
    };
    // Defer miss accounting until scoring. Another query may fill the cache first.
    let result = cache.cache.get_if_present_with_key(&key).await?;
    Some(result.0.clone())
}

impl RankedChunk {
    /// Merge hits before admission so a fully cached partition needs no
    /// reservation even if its codes have been evicted.
    async fn take_cached(
        &mut self,
        candidates: &mut [TopHits],
        concurrency: usize,
    ) -> DataFusionResult<()> {
        if self.queries.iter().all(|(_, cache)| cache.is_none()) {
            return Ok(());
        }
        let queries = &self.queries;
        let assignments = std::mem::take(&mut self.partitions).into_iter().flat_map(
            |(partition_id, assignments)| {
                assignments
                    .into_iter()
                    .map(move |assignment| (partition_id, assignment))
            },
        );
        let mut results = stream::iter(assignments)
            .map(|(partition_id, (query_index, dist_q_c))| async move {
                let cache = queries[query_index].1.as_ref();
                let batch = cached_partition_result(cache, partition_id, dist_q_c).await;
                (partition_id, (query_index, dist_q_c), batch)
            })
            .buffered(concurrency);
        while let Some((partition_id, assignment, batch)) = results.next().await {
            match batch {
                Some(batch) => {
                    batch_probe::append_candidates(&batch, &mut candidates[assignment.0])?;
                }
                None => self
                    .partitions
                    .entry(partition_id)
                    .or_default()
                    .push(assignment),
            }
        }
        Ok(())
    }

    async fn prefers_independent(
        &self,
        segment: &Segment,
        workers: usize,
        previous_chunk_independent: bool,
        has_row_stream: bool,
        metrics: &QuantizedMetrics,
    ) -> bool {
        let assignments = self.partitions.values().map(Vec::len).sum();
        let is_reranking = segment.index.index_type() == IndexType::IvfRq;
        let mut misses = 0;
        for &partition_id in self.partitions.keys() {
            if quantized_partition_cache_miss(segment.index.as_ref(), partition_id, is_reranking)
                .await
            {
                misses += 1;
            }
        }
        metrics.probe_cache_misses.add(misses);
        if prefer_independent(assignments, misses, workers) {
            return true;
        }
        // Earlier chunks can warm the partitions without introducing any
        // exact-vector reuse. Keep the row-stream pipeline for a consecutive
        // spread chunk with few repeated probes.
        let spread =
            has_row_stream && prefer_independent(assignments, self.partitions.len(), workers);
        if spread && previous_chunk_independent {
            metrics.cached_spread_chunks.add(1);
            return true;
        }
        // A warm RQ chunk with dispersed probes has little exact-vector
        // reuse. Start the row-stream pipeline even without a cold chunk.
        spread && is_reranking && misses == 0
    }
}

impl Segment {
    #[tracing::instrument(level = "trace", skip_all, fields(query_count))]
    async fn rank(
        &self,
        mut query: Query,
        query_count: usize,
        factor: u32,
        find_partitions_elapsed: &Time,
    ) -> DataFusionResult<RankedChunk> {
        if self.ef.is_some() {
            query.ef = self.ef;
        }
        let index = self.index.clone();
        let policy = self.policy;
        let cache = self.cache.clone();
        let dim = query.key.len() / query_count;
        let find_partitions_elapsed = find_partitions_elapsed.clone();
        spawn_cpu(move || {
            let _timer = find_partitions_elapsed.timer();
            let mut queries = Vec::with_capacity(query_count);
            let mut partitions = BTreeMap::<usize, Vec<Assignment>>::new();
            for query_index in 0..query_count {
                let mut query = query.clone();
                query.key = query.key.slice(query_index * dim, dim);
                let cache = cache.as_ref().and_then(|cache| cache.for_query(&query));
                let mut query = normalize_query_for_index(index.as_ref(), query)?;
                let (ids, distances) = index.find_partitions(&query)?;
                policy.apply(&mut query, distances.values(), index.metric_type());
                for (&partition, &distance) in ids
                    .values()
                    .iter()
                    .zip(distances.values())
                    .take(query.minimum_nprobes)
                {
                    partitions
                        .entry(partition as usize)
                        .or_default()
                        .push((query_index, distance));
                }
                let cache = cache.map(|mut cache| {
                    cache.identity = QuantizedRefinementKey::query_identity(
                        cache.identity,
                        &query,
                        index.metric_type(),
                        factor,
                    );
                    cache
                });
                queries.push((query, cache));
            }
            Ok(RankedChunk {
                queries,
                partitions,
            })
        })
        .await
    }

    async fn search_shared(
        &self,
        mut ranked: RankedChunk,
        options: QuantizedBatchOptions,
        metrics: &AnnIndexMetrics,
        candidates: &mut [TopHits],
        dim: usize,
        cpu_count: usize,
    ) -> DataFusionResult<()> {
        let probed = ranked.partitions.len();
        ranked.take_cached(candidates, cpu_count).await?;
        let fully_cached = probed - ranked.partitions.len();
        metrics.partitions_searched.add(fully_cached);
        let (concurrency, scorers) = partition_parallelism(cpu_count, ranked.partitions.len());
        let work = ranked
            .partitions
            .into_iter()
            .map(|(partition_id, assignments)| {
                let rows = self.index.partition_size(partition_id);
                let work = PartitionWork::new(rows, dim, scorers.min(assignments.len()));
                ((partition_id, assignments), work)
            });
        run_partition_work(
            work,
            concurrency,
            self.memory.as_ref(),
            |(partition_id, _)| *partition_id,
            |(partition_id, assignments), work, reservation| {
                self.search_partition(
                    partition_id,
                    assignments,
                    &ranked.queries,
                    options,
                    metrics,
                    work.scorers,
                    reservation,
                )
            },
            |results| {
                for (query_index, batch) in results {
                    batch_probe::append_candidates(&batch, &mut candidates[query_index])?;
                }
                Ok(())
            },
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_partition(
        &self,
        partition_id: usize,
        assignments: Vec<(usize, f32)>,
        queries: &[(Query, Option<QuantizedRefinementCache>)],
        options: QuantizedBatchOptions,
        metrics: &AnnIndexMetrics,
        scorers: usize,
        reservation: Option<Arc<PartitionReservation>>,
    ) -> DataFusionResult<Vec<(usize, RecordBatch)>> {
        metrics.partitions_searched.add(1);
        // Share one load across assignments that still miss at scoring time.
        // Group identical refinement-cache keys within this partition so
        // concurrent `scorers` do not redundantly miss/recompute the same key
        // under `cached_quantized_partition_nonblocking` (while still never
        // blocking on global result-cache singleflight with a pooled
        // reservation held).
        let mut grouped: Vec<(usize, f32, Vec<usize>)> = Vec::with_capacity(assignments.len());
        let mut by_key: HashMap<(_, u32), usize> = HashMap::new();
        for (query_index, dist_q_c) in assignments {
            if let Some(cache) = queries[query_index].1.as_ref() {
                let key = (cache.identity, dist_q_c.to_bits());
                if let Some(&slot) = by_key.get(&key) {
                    grouped[slot].2.push(query_index);
                } else {
                    let slot = grouped.len();
                    by_key.insert(key, slot);
                    grouped.push((query_index, dist_q_c, Vec::new()));
                }
            } else {
                grouped.push((query_index, dist_q_c, Vec::new()));
            }
        }
        let loaded = OnceCell::new();
        let nested: Vec<Vec<(usize, RecordBatch)>> = stream::iter(grouped)
            .map(|(leader, dist_q_c, followers)| {
                let loaded = &loaded;
                let reservation = &reservation;
                async move {
                    let batch = self
                        .score(
                            partition_id,
                            dist_q_c,
                            &queries[leader],
                            options,
                            metrics,
                            loaded,
                            reservation,
                        )
                        .await?;
                    let mut out = Vec::with_capacity(1 + followers.len());
                    for follower in followers {
                        out.push((follower, batch.clone()));
                    }
                    out.push((leader, batch));
                    Ok::<_, DataFusionError>(out)
                }
            })
            .buffer_unordered(scorers)
            .try_collect()
            .await?;
        Ok(nested.into_iter().flatten().collect())
    }

    #[allow(clippy::too_many_arguments)]
    async fn score<'a>(
        &'a self,
        partition_id: usize,
        dist_q_c: f32,
        query: &(Query, Option<QuantizedRefinementCache>),
        options: QuantizedBatchOptions,
        metrics: &'a AnnIndexMetrics,
        loaded: &OnceCell<Box<dyn crate::index::vector::ivf::v2::SharedQuantizedPartition + 'a>>,
        reservation: &Option<Arc<PartitionReservation>>,
    ) -> DataFusionResult<RecordBatch> {
        let (query, cache) = query;
        // Shared batch scoring already holds `reservation` (and shares `loaded`
        // across assignments), so use the non-blocking cache path instead of
        // waiting on result-cache singleflight while retaining pool bytes.
        cached_quantized_partition_nonblocking(cache.as_ref(), partition_id, dist_q_c, || {
            self.score_uncached(
                partition_id,
                dist_q_c,
                query,
                options,
                metrics,
                loaded,
                reservation,
            )
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_uncached<'a>(
        &'a self,
        partition_id: usize,
        dist_q_c: f32,
        query: &Query,
        options: QuantizedBatchOptions,
        metrics: &'a AnnIndexMetrics,
        loaded: &OnceCell<Box<dyn crate::index::vector::ivf::v2::SharedQuantizedPartition + 'a>>,
        reservation: &Option<Arc<PartitionReservation>>,
    ) -> DataFusionResult<RecordBatch> {
        let mut query = query.clone();
        query.dist_q_c = dist_q_c;
        let rerank = is_reranking(self.index.as_ref(), &query);
        if self.index.index_type() == IndexType::IvfRq && !rerank {
            query.approx_mode = ApproxMode::Accurate;
        }
        let partition = loaded
            .get_or_try_init(|| {
                load_shared_quantized_partition(
                    self.index.as_ref(),
                    partition_id,
                    self.filter.prefilter.clone(),
                    &metrics.index_metrics,
                    rerank.then_some(options.candidate_limit),
                    reservation.clone(),
                )
            })
            .await?;
        let batch = restrict_to_segment(
            partition.search(&query).await?,
            self.filter.result_mask.as_deref(),
        )?;
        if rerank {
            Ok(quantized_top_k(&batch, &query)?)
        } else {
            Ok(batch)
        }
    }
}

/// RaBitQ range filters need accurate distances during candidate selection.
/// Unbounded searches can use fast discovery followed by accurate reranking.
fn is_reranking(index: &dyn VectorIndex, query: &Query) -> bool {
    index.index_type() == IndexType::IvfRq
        && query.lower_bound.is_none()
        && query.upper_bound.is_none()
}

fn partition_parallelism(cpu_count: usize, partition_count: usize) -> (usize, usize) {
    let concurrency = partition_count.clamp(1, cpu_count);
    let scorers = (cpu_count / concurrency).clamp(1, MAX_SCORERS_PER_PARTITION);
    (concurrency, scorers)
}

#[derive(Clone, Copy)]
struct PartitionWork {
    reserved_bytes: usize,
    scorers: usize,
}

impl PartitionWork {
    fn new(rows: usize, dim: usize, scorers: usize) -> Self {
        // Charge expanded storage conservatively, including full row IDs and
        // distance scratch. Unknown/oversized weights run in isolation.
        let bytes = dim
            .checked_mul(4)
            .and_then(|width| width.checked_add(64 * scorers))
            .and_then(|width| width.checked_mul(rows))
            .unwrap_or(usize::MAX);
        if bytes > PARTITION_WORK_BYTES {
            Self {
                reserved_bytes: PARTITION_WORK_BYTES,
                scorers: 1,
            }
        } else {
            Self {
                reserved_bytes: bytes.max(1),
                scorers,
            }
        }
    }
}

/// Check both the local work limit and task-pool admission before scheduling.
async fn run_partition_work<T, R, F: Future<Output = DataFusionResult<R>>>(
    partitions: impl Iterator<Item = (T, PartitionWork)>,
    concurrency: usize,
    memory: Option<&SegmentSearchMemory>,
    partition_id: impl Fn(&T) -> usize,
    search: impl Fn(T, PartitionWork, Option<Arc<PartitionReservation>>) -> F,
    mut consume: impl FnMut(R) -> DataFusionResult<()>,
) -> DataFusionResult<()> {
    let mut partitions = partitions.peekable();
    let mut active = FuturesUnordered::new();
    let mut active_bytes = 0usize;
    loop {
        while active.len() < concurrency {
            let Some((partition, work)) = partitions.peek() else {
                break;
            };
            if active_bytes + work.reserved_bytes > PARTITION_WORK_BYTES {
                break;
            }
            let reservation = match memory {
                None => None,
                // Poll active searches to release their reservations. Waiting
                // here for capacity would stall those same futures.
                Some(memory) => {
                    let id = partition_id(partition);
                    match memory.try_reserve(id).await? {
                        Some(reservation) => Some(reservation),
                        None if active.is_empty() => Some(memory.reserve(id).await?),
                        None => break,
                    }
                }
            };
            if let Some((partition, work)) = partitions.next() {
                let search = &search;
                active.push(async move {
                    Ok::<_, DataFusionError>((
                        work.reserved_bytes,
                        search(partition, work, reservation).await?,
                    ))
                });
                active_bytes += work.reserved_bytes;
            }
        }

        let Some((bytes, results)) = active.try_next().await? else {
            return Ok(());
        };
        active_bytes -= bytes;
        consume(results)?;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::record_batch;
    use datafusion::execution::context::SessionConfig;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use futures::future::pending;
    use lance_core::cache::{CacheKey, CacheNamespace, KeyBuilder, LanceCache, QuickCacheBackend};
    use tokio::sync::Semaphore;

    use super::*;
    use crate::io::exec::knn::explicit_target_partitions;

    #[rstest::rstest]
    #[case::cold(96, 90, 8, true)]
    #[case::partially_warm(96, 89, 8, true)]
    #[case::warm(96, 0, 8, false)]
    #[case::overlap(96, 1, 8, false)]
    #[case::single_worker(96, 90, 1, false)]
    #[case::tail(3, 3, 8, false)]
    fn test_batch_knn_quantized_refinement_spread_probe_gate(
        #[case] assignments: usize,
        #[case] misses: usize,
        #[case] workers: usize,
        #[case] expected: bool,
    ) {
        assert_eq!(prefer_independent(assignments, misses, workers), expected);
    }

    #[rstest::rstest]
    #[case::disjoint(&[1; 12])]
    #[case::overlapping(&[12])]
    #[case::mixed(&[1, 15, 2])]
    #[tokio::test]
    async fn test_batch_knn_quantized_refinement_partition_work(
        #[case] assignments: &[usize],
        #[values(None, Some(1))] target_partitions: Option<usize>,
    ) {
        let session_target = target_partitions.and_then(|target| {
            explicit_target_partitions(&SessionConfig::new().with_target_partitions(target))
        });
        assert_eq!(session_target, target_partitions);
        let cpu_count = capped_cpu_pool_size(8, session_target);
        let (concurrency, scorers) = partition_parallelism(cpu_count, assignments.len());
        assert_eq!(concurrency, assignments.len().min(cpu_count));
        let expected_scorers = match (target_partitions, assignments.len()) {
            (Some(1), _) | (None, 12) => 1,
            (None, 3) => 2,
            (None, 1) => 4,
            _ => panic!("unexpected fixture"),
        };
        assert_eq!(scorers, expected_scorers);

        let gates: Vec<_> = assignments.iter().map(|_| Semaphore::new(0)).collect();
        let active = RefCell::new(BTreeMap::new());
        let work = assignments
            .iter()
            .enumerate()
            .map(|(id, &count)| (id, PartitionWork::new(10, 32, scorers.min(count))));
        let mut scheduled = std::pin::pin!(run_partition_work(
            work,
            concurrency,
            None,
            |id| *id,
            |id, work, _| {
                let active = &active;
                let gates = &gates;
                async move {
                    active.borrow_mut().insert(id, work.scorers);
                    gates[id].acquire().await.unwrap().forget();
                    active.borrow_mut().remove(&id);
                    Ok(())
                }
            },
            |()| Ok(()),
        ));
        for start in (0..assignments.len()).step_by(concurrency) {
            assert!(futures::poll!(scheduled.as_mut()).is_pending());
            let end = (start + concurrency).min(assignments.len());
            assert_eq!(
                active.borrow().keys().copied().collect::<Vec<_>>(),
                (start..end).collect::<Vec<_>>()
            );
            assert_eq!(
                active.borrow().values().copied().collect::<Vec<_>>(),
                assignments[start..end]
                    .iter()
                    .map(|&count| count.min(expected_scorers))
                    .collect::<Vec<_>>()
            );
            assert!(active.borrow().values().sum::<usize>() <= cpu_count);
            for gate in &gates[start..end] {
                gate.add_permits(1);
            }
        }
        scheduled.await.unwrap();
    }

    #[rstest::rstest]
    #[case::work_budget(None, 4)]
    #[case::two_fit(Some(8), 2)]
    #[case::exhausted(Some(0), 1)]
    #[tokio::test]
    async fn test_batch_knn_quantized_refinement_partition_work_byte_admission(
        #[case] capacity: Option<usize>,
        #[case] width: usize,
    ) {
        let pool =
            capacity.map(|bytes| Arc::new(GreedyMemoryPool::new(bytes)) as Arc<dyn MemoryPool>);
        let memory = pool.as_ref().map(|pool| {
            let search = PartitionSearchMemory::for_pool(pool).unwrap();
            SegmentSearchMemory::with_partition_bytes(search, &[4; 6])
        });
        let gates: Vec<_> = (0..6).map(|_| Semaphore::new(0)).collect();
        let active = RefCell::new(BTreeMap::new());
        let bytes = PARTITION_WORK_BYTES / 4;
        let work = (0..6).map(|id| {
            let rows = match id {
                // A partition that fits with only one scorer and a partition
                // whose size overflows must each run alone.
                4 => PARTITION_WORK_BYTES / (32 * 4 + 64),
                5 => usize::MAX,
                _ => bytes / (32 * 4 + 64 * 2),
            };
            (id, PartitionWork::new(rows, 32, 2))
        });
        let mut scheduled = std::pin::pin!(run_partition_work(
            work,
            8,
            memory.as_ref(),
            |id| *id,
            |id, work, reservation| {
                let active = &active;
                let gates = &gates;
                async move {
                    assert_eq!(reservation.is_some(), capacity.is_some());
                    active
                        .borrow_mut()
                        .insert(id, (work.reserved_bytes, work.scorers));
                    gates[id].acquire().await.unwrap().forget();
                    active.borrow_mut().remove(&id);
                    Ok(())
                }
            },
            |()| Ok(()),
        ));
        for (start, gate) in gates.iter().enumerate() {
            assert!(futures::poll!(scheduled.as_mut()).is_pending());
            let expected = if start < 4 {
                let end = (start + width).min(4);
                BTreeMap::from_iter((start..end).map(|id| (id, (bytes, 2))))
            } else {
                BTreeMap::from([(start, (PARTITION_WORK_BYTES, 1))])
            };
            assert_eq!(*active.borrow(), expected);
            if let Some(pool) = &pool {
                assert_eq!(pool.reserved(), 4 * expected.len());
            }
            gate.add_permits(1);
        }
        scheduled.await.unwrap();
        if let Some(pool) = pool {
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn test_batch_knn_quantized_refinement_staging_budget() {
        let mut query = Query {
            column: "vec".into(),
            key: Arc::new(arrow_array::Float32Array::from(vec![0.0; 128])),
            k: 192,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: Some(1),
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: None,
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };
        let one_probe = QuantizedBatchOptions::for_query(&query, 1, 4, None, 0).unwrap();
        assert_eq!(one_probe.queries_per_chunk, 84);
        query.minimum_nprobes = 8;
        query.maximum_nprobes = Some(8);
        let eight_probes = QuantizedBatchOptions::for_query(&query, 1, 4, None, 0).unwrap();
        assert_eq!(eight_probes.queries_per_chunk, 30);
        let retained = QuantizedBatchOptions::for_query(&query, 1, 4, None, 512 * 1024).unwrap();
        assert!(retained.queries_per_chunk < eight_probes.queries_per_chunk);
        assert!(QuantizedBatchOptions::for_query(&query, 1, 4, None, STAGING_BYTES).is_none());
        query.minimum_nprobes = usize::MAX;
        query.maximum_nprobes = Some(usize::MAX);
        assert!(QuantizedBatchOptions::for_query(&query, 1, 4, None, 0).is_none());
    }

    #[tokio::test]
    async fn test_batch_knn_quantized_refinement_shares_prepared_mask_allocation() {
        let mask = Arc::new(RowAddrMask::default());
        let filter = PreparedSegmentMask(mask.clone());
        for _ in 0..2 {
            let completed = Cell::new(0);
            let work = (0..3).map(|id| (id, PartitionWork::new(10, 32, 2)));
            run_partition_work(
                work,
                2,
                None,
                |id| *id,
                |_, _, _| async {
                    filter.wait_for_ready().await?;
                    assert!(Arc::ptr_eq(&mask, &filter.mask()));
                    assert!(!filter.is_empty());
                    assert!(!filter.needs_partition_row_ids());
                    Ok(())
                },
                |()| {
                    completed.set(completed.get() + 1);
                    Ok(())
                },
            )
            .await
            .unwrap();
            assert_eq!(completed.get(), 3);
        }
    }

    #[tokio::test]
    async fn test_batch_knn_quantized_refinement_cancellation_and_cache_pressure() {
        let cache = LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(4096)));
        let identity = KeyBuilder::new(
            CacheNamespace::root(),
            QuantizedRefinementKey::type_name(),
            QuantizedRefinementKey::schema(),
        )
        .finish();
        let cache = QuantizedRefinementCache { cache, identity };
        let started = AtomicUsize::new(0);
        {
            let work = (0..2).map(|id| (id, PartitionWork::new(10, 32, 1)));
            let mut scheduled = std::pin::pin!(run_partition_work(
                work,
                1,
                None,
                |id| *id,
                |id, _, _| {
                    let cache = &cache;
                    let started = &started;
                    async move {
                        cached_quantized_partition(Some(cache), id, 0.0, || async {
                            started.fetch_add(1, Ordering::Relaxed);
                            pending::<DataFusionResult<RecordBatch>>().await
                        })
                        .await
                    }
                },
                |_| panic!("pending partition completed"),
            ));
            assert!(futures::poll!(scheduled.as_mut()).is_pending());
        }
        assert_eq!(started.load(Ordering::Relaxed), 1);
        let batch = record_batch!(("_distance", Float32, [1.0]), ("_rowid", UInt64, [7])).unwrap();
        let fill = |partition_id| {
            cached_quantized_partition(Some(&cache), partition_id, 0.0, || async {
                started.fetch_add(1, Ordering::Relaxed);
                Ok(batch.clone())
            })
        };
        assert_eq!(fill(0).await.unwrap(), batch);
        assert_eq!(started.load(Ordering::Relaxed), 2);
        fill(0).await.unwrap();
        assert_eq!(started.load(Ordering::Relaxed), 2);
        let key = QuantizedRefinementKey {
            identity,
            partition_id: 0,
            dist_q_c: 0.0,
        };
        assert!(cache.cache.get_with_key(&key).await.is_some());
        // Constrain the resident capacity below the smallest result to require
        // eviction regardless of the backend's admission order.
        cache.cache.set_capacity(1).unwrap();
        assert!(cache.cache.get_with_key(&key).await.is_none());
        cache.cache.set_capacity(4096).unwrap();
        assert_eq!(fill(0).await.unwrap(), batch);
        assert_eq!(started.load(Ordering::Relaxed), 3);
    }
}
