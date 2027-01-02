// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Unfiltered IVF search that reads the deletion files of its nearest rows only.

use std::sync::Arc;

use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::cast::AsArray;
use arrow_array::{BooleanArray, Float32Array, RecordBatch, UInt32Array};
use arrow_select::concat::concat_batches;
use arrow_select::filter::filter_record_batch;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_index::metrics::{IndexTimer, IndexTiming};
use lance_index::vector::quantizer::Quantizer;
use lance_index::vector::segment_ef::SegmentRows;
use lance_index::vector::{DIST_COL, Query, VectorIndex};
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::adaptive_probe::{AutoProbePrefilterContext, compute_auto_probe_nprobes};
use super::{
    ANNIvfEarlySearchResults, ANNIvfSubIndexExec, AnnIndexMetrics, KNN_INDEX_SCHEMA,
    OpenedIndicesMap, SegmentFilter, SegmentPreFilter, covered_segment_rows, delta_segment_efs,
    normalize_query_for_index, segment_ownership_mask_key, translate_top_k_to_row_ids,
};
use crate::index::prefilter::DatasetPreFilter;
use crate::index::prefilter::candidates::CandidateDeletions;
use crate::index::vector::ivf::search_memory::{PartitionSearchMemory, SegmentSearchMemory};
use crate::{Dataset, Result};

/// How many rows may tie for the last place among the nearest ones, about 100 KB
/// of hits. The search waits for the complete mask when there are more, so that
/// its memory stays bounded.
const MAX_TIED_ROWS: usize = 8192;

/// The ranked partitions of one segment, their centroid distances, and the segment.
pub(super) type SegmentProbes = (Arc<UInt32Array>, Arc<Float32Array>, Uuid);

/// A search without a filter that ranks rows before it knows which are deleted.
///
/// It returns the rows a search with the complete deletion mask returns. A
/// deleted row takes the place of a live one only if it is among the nearest
/// rows itself, and those are checked. When none of them is deleted, enough
/// live rows were found, so both searches also stop probing at the same
/// partition. This does not hold for an index that [`prunes_by_estimate`], so
/// its searches wait for the complete mask. An HNSW search is approximate within
/// a partition: deleted rows it does not know of count towards `ef`, so it finds
/// what it would find if nothing were deleted.
pub(super) struct CandidateSearch {
    pub dataset: Arc<Dataset>,
    pub segments: Arc<Vec<IndexMetadata>>,
    pub address_domain: bool,
    pub query: Query,
    /// See [`ANNIvfEarlySearchResults::deferred_upper_bound`].
    pub deferred_upper_bound: Option<f32>,
    pub opened_indices: Option<OpenedIndicesMap>,
    pub metrics: Arc<AnnIndexMetrics>,
    pub memory: Option<Arc<PartitionSearchMemory>>,
    pub target_partitions: Option<usize>,
}

struct PreparedSegment {
    index: Arc<dyn VectorIndex>,
    fragments: RoaringBitmap,
    /// Its probe budget already accounts for the deleted rows.
    query: Query,
    partitions: Arc<UInt32Array>,
    centroid_distances: Arc<Float32Array>,
    memory: Option<SegmentSearchMemory>,
}

impl CandidateSearch {
    /// Rows returned to the sort above, or to refinement.
    fn limit(&self) -> usize {
        self.query
            .k
            .saturating_mul(self.query.refine_factor.unwrap_or(1) as usize)
    }

    /// `None` when waiting for all deletion files is as fast as checking
    /// candidates, for example because they are cached.
    pub(super) async fn candidate_deletions(&self) -> Result<Option<CandidateDeletions>> {
        if self.limit() == 0 {
            return Ok(None);
        }
        for segment in self.segments.iter() {
            // A cached mask spares even the cache lookup of every deletion file.
            let key = segment_ownership_mask_key(&self.dataset, segment);
            if self.dataset.index_cache.peek_resident_with_key(&key).await {
                return Ok(None);
            }
        }
        CandidateDeletions::try_new(self.dataset.clone(), &self.segments, self.limit()).await
    }

    /// The nearest live rows, or `None` when the search should rather use
    /// `complete`, the prefilter with the deletions of every fragment. It
    /// loads in the background, so it bounds how long candidates are checked.
    pub(super) async fn run(
        &self,
        probes: &[SegmentProbes],
        mut deletions: CandidateDeletions,
        complete: &DatasetPreFilter,
    ) -> DataFusionResult<Option<RecordBatch>> {
        if complete.is_ready() {
            return Ok(None);
        }
        let Some(segments) = self.prepare_segments(probes).await? else {
            return Ok(None);
        };
        while !complete.is_ready() {
            let Some(nearest) = self.search(&segments, &deletions).await? else {
                return Ok(None);
            };
            let rows = nearest[ROW_ID].as_primitive::<UInt64Type>().values();
            if deletions.are_live(rows).await? {
                return translate_top_k_to_row_ids(
                    &self.dataset,
                    &self.segments,
                    self.address_domain,
                    nearest,
                )
                .await
                .map(Some);
            }
        }
        Ok(None)
    }

    /// `None` when the search needs the complete mask: the manifest does not tell
    /// how many rows are live, all of them are wanted, or a segment
    /// [`prunes_by_estimate`].
    async fn prepare_segments(
        &self,
        probes: &[SegmentProbes],
    ) -> DataFusionResult<Option<Vec<PreparedSegment>>> {
        let Some(segment_rows) = covered_segment_rows(&self.dataset, &self.segments).await? else {
            return Ok(None);
        };
        let num_live = |segment: &SegmentRows| (segment.rows - segment.dead_rows) as u64;
        let total_live = segment_rows.iter().map(num_live).sum::<u64>();
        if total_live <= self.query.k as u64 {
            return Ok(None);
        }

        let segment_efs = delta_segment_efs(&self.dataset, &self.segments, &self.query).await?;
        let mut prepared = Vec::with_capacity(probes.len());
        for (partitions, centroid_distances, uuid) in probes {
            let Some(position) = self.segments.iter().position(|index| index.uuid == *uuid) else {
                return Ok(None);
            };
            let Some(fragments) = self.segments[position].fragment_bitmap.clone() else {
                return Ok(None);
            };
            let index = self.open_index(uuid).await?;
            if prunes_by_estimate(index.as_ref()) {
                return Ok(None);
            }
            let mut query = normalize_query_for_index(index.as_ref(), self.query.clone())?;
            if let Some(ef) = segment_efs.get(uuid) {
                query.ef = Some(*ef);
            }
            query.minimum_nprobes = compute_auto_probe_nprobes(
                &query,
                centroid_distances.values(),
                index.metric_type(),
                Some(AutoProbePrefilterContext {
                    index_rows: index.num_rows(),
                    filter_active: true,
                    deletions_only: true,
                    global_allowed: Some(total_live),
                    segment_allowed: Some(num_live(&segment_rows[position])),
                }),
            )?;
            let memory = self
                .memory
                .clone()
                .filter(|_| index.supports_prepared_partition_search())
                .map(|memory| SegmentSearchMemory::new(memory, &index));
            prepared.push(PreparedSegment {
                index,
                fragments,
                query,
                partitions: partitions.clone(),
                centroid_distances: centroid_distances.clone(),
                memory,
            });
        }
        Ok(Some(prepared))
    }

    async fn open_index(&self, uuid: &Uuid) -> DataFusionResult<Arc<dyn VectorIndex>> {
        let opened = self
            .opened_indices
            .as_ref()
            .and_then(|indices| indices.lock().ok()?.get(uuid).cloned());
        if let Some(index) = opened {
            return Ok(index);
        }
        let _open_timer = IndexTimer::new(&self.metrics.index_metrics, IndexTiming::IndexOpen);
        Ok(self
            .dataset
            .open_vector_index_for_query(&self.query.column, uuid, &self.metrics.index_metrics)
            .await?)
    }

    /// Search every segment with the deletions known so far. Returns the nearest
    /// rows, or `None` when too many tie for the last place among them.
    async fn search(
        &self,
        segments: &[PreparedSegment],
        deletions: &CandidateDeletions,
    ) -> DataFusionResult<Option<RecordBatch>> {
        let covered = segments
            .iter()
            .fold(RoaringBitmap::new(), |covered, segment| {
                covered | &segment.fragments
            });
        let base = Arc::new(DatasetPreFilter::new_with_deletion_mask(Arc::new(
            deletions.mask(&covered),
        )));
        let state = Arc::new(
            ANNIvfEarlySearchResults::new(segments.len(), self.query.k)
                .with_deferred_upper_bound(self.deferred_upper_bound),
        );
        let searches = segments
            .iter()
            .map(|segment| {
                let mask = Arc::new(deletions.mask(&segment.fragments));
                Ok::<_, DataFusionError>(self.search_segment(segment, mask, &base, &state))
            })
            .collect::<Vec<_>>();
        // The late search of a segment waits for the initial one of all others.
        let hits = stream::iter(searches).try_flatten_unordered(None);
        nearest_rows(hits, self.limit()).await
    }

    fn search_segment(
        &self,
        segment: &PreparedSegment,
        mask: Arc<RowAddrMask>,
        base: &Arc<DatasetPreFilter>,
        state: &Arc<ANNIvfEarlySearchResults>,
    ) -> stream::BoxStream<'static, DataFusionResult<RecordBatch>> {
        let filter = SegmentFilter {
            prefilter: Arc::new(SegmentPreFilter::new(base.clone(), mask.clone())),
            result_mask: Some(mask),
        };
        let initial_search = ANNIvfSubIndexExec::initial_search_with_rq_context(
            segment.index.clone(),
            segment.query.clone(),
            segment.partitions.clone(),
            segment.centroid_distances.clone(),
            filter.clone(),
            self.metrics.clone(),
            state.clone(),
            self.target_partitions,
            None,
            None,
            None,
            segment.memory.clone(),
        );
        let late_search = ANNIvfSubIndexExec::late_search_with_rq_context(
            segment.index.clone(),
            segment.query.clone(),
            segment.partitions.clone(),
            segment.centroid_distances.clone(),
            filter,
            base.clone(),
            self.metrics.clone(),
            state.clone(),
            self.target_partitions,
            None,
            None,
            None,
            segment.memory.clone(),
        );
        initial_search.chain(late_search).boxed()
    }
}

/// Whether a scan of `index` skips rows by an estimate that can be wrong.
///
/// RaBitQ with several bits per dimension computes the distance of a row only if
/// the estimate from its first bit is below the distances found so far. A deleted
/// row among these can make it skip a nearer live row, and a third row can then
/// take the place of the deleted one, so the rows found do not tell.
fn prunes_by_estimate(index: &dyn VectorIndex) -> bool {
    matches!(index.quantizer(), Quantizer::Rabit(rabit) if rabit.num_bits() > 1)
}

/// The rows of `hits` that are no further away than the `limit`-th nearest, or
/// `None` when more share its distance than [`NearestHits::max_rows`] allows.
async fn nearest_rows(
    hits: impl Stream<Item = DataFusionResult<RecordBatch>>,
    limit: usize,
) -> DataFusionResult<Option<RecordBatch>> {
    let mut hits = std::pin::pin!(hits);
    let mut nearest = NearestHits::new(limit);
    while let Some(batch) = hits.try_next().await? {
        nearest.push(batch)?;
        if nearest.num_rows > nearest.max_rows() {
            return Ok(None);
        }
    }
    nearest.finish().map(Some)
}

/// The nearest `limit` of the hits seen so far, and those that share the distance
/// of the last one: the sort above this node picks among them.
struct NearestHits {
    limit: usize,
    /// May also hold hits that are further away, but not more than
    /// [`Self::max_rows`], however many partitions are searched.
    hits: Vec<RecordBatch>,
    num_rows: usize,
}

impl NearestHits {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            hits: Vec::new(),
            num_rows: 0,
        }
    }

    /// Dropping the hits that are too far away only once this many are held
    /// spreads the cost of ranking them.
    fn max_rows(&self) -> usize {
        self.limit.saturating_mul(2).saturating_add(MAX_TIED_ROWS)
    }

    /// Add the hits of a partition. If more than [`Self::max_rows`] are left, that
    /// many are tied.
    fn push(&mut self, hits: RecordBatch) -> DataFusionResult<()> {
        if hits.num_rows() == 0 {
            return Ok(());
        }
        self.num_rows += hits.num_rows();
        self.hits.push(hits);
        if self.num_rows > self.max_rows() {
            let nearest = std::mem::replace(self, Self::new(self.limit)).finish()?;
            self.num_rows = nearest.num_rows();
            self.hits.push(nearest);
        }
        Ok(())
    }

    fn finish(self) -> DataFusionResult<RecordBatch> {
        let hits = concat_batches(&KNN_INDEX_SCHEMA, &self.hits)?;
        if hits.num_rows() <= self.limit {
            return Ok(hits);
        }
        let distances = hits[DIST_COL].as_primitive::<Float32Type>();
        let mut ranked = distances.values().to_vec();
        let (_, furthest, _) = ranked.select_nth_unstable_by(self.limit - 1, f32::total_cmp);
        let is_near =
            BooleanArray::from_unary(distances, |distance| distance.total_cmp(furthest).is_le());
        Ok(filter_record_batch(&hits, &is_near)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::UInt64Array;
    use rstest::rstest;

    fn hits(distances: Vec<f32>, rows: Vec<u64>) -> RecordBatch {
        RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(rows)),
            ],
        )
        .unwrap()
    }

    fn row_ids(hits: &RecordBatch) -> Vec<u64> {
        hits[ROW_ID].as_primitive::<UInt64Type>().values().to_vec()
    }

    #[rstest]
    #[case(1, vec![2])]
    #[case(2, vec![2, 5])]
    #[case(3, vec![2, 3, 4, 5, 6])]
    #[case(6, vec![1, 2, 3, 4, 5, 6])]
    #[tokio::test]
    async fn nearest_rows_keep_ties_at_the_limit(#[case] limit: usize, #[case] expected: Vec<u64>) {
        let partitions = [
            hits(vec![0.4, 0.1, 0.3], vec![1, 2, 3]),
            hits(vec![0.3, 0.2, 0.3], vec![4, 5, 6]),
        ];
        let nearest = nearest_rows(stream::iter(partitions).map(Ok), limit).await;
        assert_eq!(row_ids(&nearest.unwrap().unwrap()), expected);
        let nothing = nearest_rows(stream::empty(), limit).await.unwrap().unwrap();
        assert_eq!(nothing.num_rows(), 0);
    }

    /// Every partition returns `LIMIT` hits, nearer ones than those before it, so
    /// all of them belong to the nearest at first. Empty ones are in between.
    #[rstest]
    #[tokio::test]
    async fn retained_hits_do_not_grow_with_the_probes(#[values(100, 400)] num_partitions: usize) {
        const LIMIT: usize = 200;
        let num_hits = num_partitions * LIMIT;
        let mut nearest = NearestHits::new(LIMIT);
        let mut max_retained = 0;
        for partition in 0..num_partitions {
            let rows = (partition * LIMIT..).take(LIMIT);
            nearest
                .push(hits(
                    rows.clone().map(|row| (num_hits - row) as f32).collect(),
                    rows.map(|row| row as u64).collect(),
                ))
                .unwrap();
            nearest.push(hits(vec![], vec![])).unwrap();
            let retained = nearest.hits.iter().map(RecordBatch::num_rows);
            assert!(retained.clone().all(|num_rows| num_rows > 0));
            let retained = retained.sum::<usize>();
            assert_eq!(retained, nearest.num_rows);
            max_retained = max_retained.max(retained);
        }
        assert!(num_hits > 2 * nearest.max_rows());
        assert!(max_retained <= 2 * LIMIT + MAX_TIED_ROWS, "{max_retained}");
        let expected = ((num_hits - LIMIT) as u64..num_hits as u64).collect::<Vec<_>>();
        assert_eq!(row_ids(&nearest.finish().unwrap()), expected);
    }

    #[rstest]
    #[case::few(MAX_TIED_ROWS, true)]
    #[case::too_many(MAX_TIED_ROWS + 100, false)]
    #[tokio::test]
    async fn gives_up_on_too_many_ties(#[case] num_tied: usize, #[case] expected: bool) {
        let partitions = (0..num_tied as u64).map(|row| Ok(hits(vec![0.5], vec![row])));
        let nearest = nearest_rows(stream::iter(partitions), 10).await.unwrap();
        assert_eq!(
            nearest.map(|rows| rows.num_rows()),
            expected.then_some(num_tied)
        );
    }
}
