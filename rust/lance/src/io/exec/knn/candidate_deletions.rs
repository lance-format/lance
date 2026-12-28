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
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_index::metrics::{IndexTimer, IndexTiming};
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

/// The ranked partitions of one segment, their centroid distances, and the segment.
pub(super) type SegmentProbes = (Arc<UInt32Array>, Arc<Float32Array>, Uuid);

/// A search without a filter that ranks rows before it knows which are deleted.
///
/// It returns the rows a search with the complete deletion mask returns. A
/// deleted row takes the place of a live one only if it is among the nearest
/// rows itself, and those are checked. When none of them is deleted, enough
/// live rows were found, so both searches also stop probing at the same
/// partition. An HNSW search is approximate within a partition: deleted rows
/// it does not know of count towards `ef`, so it finds what it would find if
/// nothing were deleted.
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
            let hits = self.search(&segments, &deletions).await?;
            let nearest = nearest_rows(&hits, self.limit())?;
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

    /// `None` when the manifest does not tell how many rows are live, or when
    /// the search returns all of them, which needs the complete mask.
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

    /// Search every segment with the deletions known so far.
    async fn search(
        &self,
        segments: &[PreparedSegment],
        deletions: &CandidateDeletions,
    ) -> DataFusionResult<Vec<RecordBatch>> {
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
        stream::iter(searches)
            .try_flatten_unordered(None)
            .try_collect()
            .await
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

/// The rows of `hits` that are no further away than the `limit`-th nearest.
/// More than `limit` rows when several share its distance: the sort above
/// this node picks among them.
fn nearest_rows(hits: &[RecordBatch], limit: usize) -> DataFusionResult<RecordBatch> {
    let hits = concat_batches(&KNN_INDEX_SCHEMA, hits)?;
    if hits.num_rows() <= limit {
        return Ok(hits);
    }
    let distances = hits[DIST_COL].as_primitive::<Float32Type>();
    let mut ranked = distances.values().to_vec();
    let (_, furthest, _) = ranked.select_nth_unstable_by(limit - 1, f32::total_cmp);
    let is_near =
        BooleanArray::from_unary(distances, |distance| distance.total_cmp(furthest).is_le());
    Ok(filter_record_batch(&hits, &is_near)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::UInt64Array;

    #[test]
    fn nearest_rows_keep_ties_at_the_limit() {
        let batch = |distances: Vec<f32>, rows: Vec<u64>| {
            RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![
                    Arc::new(Float32Array::from(distances)),
                    Arc::new(UInt64Array::from(rows)),
                ],
            )
            .unwrap()
        };
        let hits = [
            batch(vec![0.4, 0.1, 0.3], vec![1, 2, 3]),
            batch(vec![0.3, 0.2, 0.3], vec![4, 5, 6]),
        ];
        let rows = |limit| {
            nearest_rows(&hits, limit).unwrap()[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec()
        };
        assert_eq!(rows(1), [2]);
        assert_eq!(rows(2), [2, 5]);
        assert_eq!(rows(3), [2, 3, 4, 5, 6]);
        assert_eq!(rows(6), [1, 2, 3, 4, 5, 6]);
        assert_eq!(nearest_rows(&[], 3).unwrap().num_rows(), 0);
    }
}
