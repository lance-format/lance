// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-segment coverage used to remove stale index hits at query time.

use std::sync::Arc;

use arrow::compute::filter_record_batch;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{BooleanArray, RecordBatch};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::deepsize::Context;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_index::prefilter::{FragmentRowCounts, SegmentSearchMask};
use lance_index::scalar::SearchResult;
use lance_select::{NullableRowAddrSet, RowAddrMask, RowAddrTreeMap, RowSetOps};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use crate::Dataset;
use crate::index::frag_reuse::resolve_query_segment_coverages;
use crate::index::prefilter::DatasetPreFilter;

#[async_trait::async_trait]
impl FragmentRowCounts for Dataset {
    async fn physical_row_count(&self, fragment: u32) -> Result<usize> {
        let metadata = self.find_fragment(u64::from(fragment)).ok_or_else(|| {
            Error::internal(format!(
                "index coverage refers to unknown fragment {fragment}"
            ))
        })?;
        // Match FileFragment::physical_rows: early writers could persist an incorrect count.
        if self.manifest.writer_version.is_some()
            && let Some(count) = metadata.physical_rows
        {
            return Ok(count);
        }
        crate::dataset::fragment::FileFragment::new(Arc::new(self.clone()), metadata.clone())
            .physical_rows()
            .await
    }
}

/// The row domain produced by an index segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SegmentRowDomain {
    /// Row ids. Under stable row ids an update can move a row to a fragment another segment
    /// covers while it keeps its id, so a hit must name a live row stored in the segment's
    /// fragments.
    RowId,
    /// Physical row addresses. An in-place column rewrite keeps a row's address but takes its
    /// fragment out of the segment's coverage, so a hit must lie in a fragment the segment
    /// still covers.
    RowAddress,
}

/// The current fragment coverage of each segment in a logical index.
///
/// A segment's files can hold entries for rows it no longer answers for: an in-place column
/// rewrite takes a fragment out of the segment's coverage and leaves its old entries behind,
/// and under stable row ids an update can move a row into a fragment another segment covers.
/// The scan bounds index answers only by the union of every segment's coverage, so once
/// another segment covers such a fragment, each segment's hits must be limited to its own.
#[derive(Debug)]
pub struct SegmentCoverage {
    /// Current fragment coverage in segment order.
    fragments: Vec<RoaringBitmap>,
    restriction: Restriction,
}

/// How [`SegmentCoverage`] limits a segment's hits.
#[derive(Debug)]
enum Restriction {
    /// Stable row ids: the live rows currently stored in the segment's fragments.
    LiveRowIds(Arc<Dataset>),
    /// Row addresses: the segment's fragments.
    Fragments(Arc<Dataset>),
}

/// The rows one segment may report.
enum AllowedRows<'a> {
    LiveRowIds(Arc<RowAddrMask>),
    Fragments(&'a RoaringBitmap),
}

impl AllowedRows<'_> {
    fn contains(&self, row: u64) -> bool {
        match self {
            Self::LiveRowIds(allowed) => allowed.selected(row),
            Self::Fragments(fragments) => {
                fragments.contains(RowAddress::new_from_u64(row).fragment_id())
            }
        }
    }

    fn restrict(&self, rows: &mut RowAddrTreeMap) {
        match self {
            Self::LiveRowIds(allowed) => rows.mask(allowed),
            // Walk the hits, not the coverage: the coverage can span the whole table, and
            // `MapIndexExec` searches for every input batch.
            Self::Fragments(fragments) => {
                let covered = rows
                    .iter()
                    .map(|(fragment, _)| *fragment)
                    .filter(|fragment| fragments.contains(*fragment))
                    .collect::<Vec<_>>();
                rows.retain_fragments(covered);
            }
        }
    }
}

impl SegmentCoverage {
    /// Resolve each segment's current coverage when its hits need limiting.
    ///
    /// `None` for a single segment, whose coverage is the union the scan already applies, and
    /// for row-id hits on a table without stable row ids. Callers use
    /// [`SegmentRowDomain::RowAddress`] for such tables to restrict hits by fragment.
    pub(crate) async fn resolve(
        dataset: &Dataset,
        segments: &[&IndexMetadata],
        row_domain: SegmentRowDomain,
    ) -> Result<Option<Self>> {
        if segments.len() <= 1 {
            return Ok(None);
        }
        let restriction = match row_domain {
            SegmentRowDomain::RowAddress => Restriction::Fragments(Arc::new(dataset.clone())),
            SegmentRowDomain::RowId if dataset.manifest.uses_stable_row_ids() => {
                Restriction::LiveRowIds(Arc::new(dataset.clone()))
            }
            SegmentRowDomain::RowId => return Ok(None),
        };

        let fragments = resolve_query_segment_coverages(dataset, segments).await?;
        Ok(Some(Self {
            fragments,
            restriction,
        }))
    }

    /// The resolved fragment ownership for a segment, in input order.
    pub(crate) fn coverage(&self, index: usize) -> Result<&RoaringBitmap> {
        self.fragments.get(index).ok_or_else(|| {
            Error::internal(format!(
                "segment coverage index {index} is out of bounds for {} segments",
                self.fragments.len()
            ))
        })
    }

    /// The live stable row ids currently stored in segment `index`'s coverage.
    ///
    /// `DatasetPreFilter` caches the allow-list by dataset version and coverage. Callers keep
    /// loading it lazily so a segment with no hits does not read row-id sequences or deletion
    /// vectors.
    pub(crate) async fn live_rows(&self, index: usize) -> Result<Arc<RowAddrMask>> {
        let Restriction::LiveRowIds(dataset) = &self.restriction else {
            return Err(Error::internal(
                "segment coverage of row-address hits has no live row ids",
            ));
        };
        DatasetPreFilter::do_create_deletion_mask_row_id(
            dataset.clone(),
            Some(self.coverage(index)?.clone()),
        )
        .await
    }

    /// The rows segment `index` may report, as a mask over its own stored
    /// identifiers.
    ///
    /// [`Self::restrict`] and [`Self::restrict_lookup`] filter hits a segment
    /// has already produced, so they can test one row at a time against
    /// [`AllowedRows`]. FTS instead hands the restriction to the segment's own
    /// search to apply while it scores (see
    /// [`InvertedIndex::with_search_mask`](lance_index::scalar::inverted::InvertedIndex::with_search_mask)),
    /// which needs it up front as a mask.
    ///
    /// For row-address hits that mask allows the segment's covered fragments
    /// whole, which is what `AllowedRows::Fragments` tests one row at a time.
    /// Each fragment is one entry carrying no per-row bitmap, so a coverage
    /// spanning the whole table costs one small entry per fragment rather than
    /// one per row.
    pub(crate) async fn search_mask(&self, index: usize) -> Result<SegmentSearchMask> {
        match &self.restriction {
            Restriction::LiveRowIds(_) => {
                Ok(SegmentSearchMask::from_rows(self.live_rows(index).await?))
            }
            Restriction::Fragments(dataset) => Ok(SegmentSearchMask::from_fragments(
                self.coverage(index)?,
                dataset.clone(),
            )),
        }
    }

    async fn allowed_rows(&self, index: usize) -> Result<AllowedRows<'_>> {
        Ok(match &self.restriction {
            Restriction::LiveRowIds(_) => AllowedRows::LiveRowIds(self.live_rows(index).await?),
            Restriction::Fragments(_) => AllowedRows::Fragments(self.coverage(index)?),
        })
    }

    /// Drop the hits of segment `index` that lie outside its coverage.
    pub(crate) async fn restrict(
        &self,
        index: usize,
        result: SearchResult,
    ) -> Result<SearchResult> {
        let set = result.row_addrs();
        if set.selected_rows().is_empty() && set.null_rows().is_empty() {
            return Ok(result);
        }
        let allowed = self.allowed_rows(index).await?;
        let restrict = |set: NullableRowAddrSet| {
            let (mut selected, mut nulls) = set.into_parts();
            allowed.restrict(&mut selected);
            allowed.restrict(&mut nulls);
            NullableRowAddrSet::new(selected, nulls)
        };
        Ok(match result {
            SearchResult::Exact(set) => SearchResult::Exact(restrict(set)),
            SearchResult::AtMost(set) => SearchResult::AtMost(restrict(set)),
            SearchResult::AtLeast(set) => SearchResult::AtLeast(restrict(set)),
        })
    }

    /// Drop lookup matches of segment `index` that lie outside its coverage. `row_column`
    /// names the matched-row column of the lookup batches.
    pub(crate) fn restrict_lookup<'a>(
        &'a self,
        index: usize,
        row_column: &'a str,
        matches: BoxStream<'a, Result<RecordBatch>>,
    ) -> BoxStream<'a, Result<RecordBatch>> {
        let allowed = Arc::new(OnceCell::new());
        matches
            .and_then(move |batch| {
                let allowed = allowed.clone();
                async move {
                    let allowed = allowed.get_or_try_init(|| self.allowed_rows(index)).await?;
                    let rows = batch.column_by_name(row_column).ok_or_else(|| {
                        Error::internal(format!(
                            "scalar index lookup batch is missing the {row_column} column"
                        ))
                    })?;
                    let keep = rows
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .map(|&row| allowed.contains(row))
                        .collect::<BooleanArray>();
                    Ok(filter_record_batch(&batch, &keep)?)
                }
            })
            .try_filter(|batch| std::future::ready(batch.num_rows() > 0))
            .boxed()
    }

    pub(crate) fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.fragments
            .iter()
            .map(|fragments| fragments.serialized_size())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{RecordBatchIterator, record_batch};
    use rstest::rstest;
    use uuid::Uuid;

    use super::*;
    use crate::dataset::WriteParams;

    fn segment(fragment_bitmap: Option<RoaringBitmap>) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "idx".to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }

    async fn dataset(enable_stable_row_ids: bool) -> Dataset {
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn segment_row_count_reads_file_when_writer_version_is_unknown() {
        let mut dataset = dataset(false).await;
        let manifest = Arc::make_mut(&mut dataset.manifest);
        manifest.writer_version = None;
        Arc::make_mut(&mut manifest.fragments)[0].physical_rows = Some(17);
        assert_eq!(dataset.physical_row_count(0).await.unwrap(), 1);
    }

    async fn two_fragment_dataset() -> Dataset {
        let batch = record_batch!(("value", Int32, [1, 2])).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    /// FTS applies a segment's coverage inside its own search rather than
    /// filtering hits afterward, so it takes the restriction as a mask. For
    /// row-address hits that mask has to allow each covered fragment whole --
    /// including offsets it holds no posting for -- and agree with the per-row
    /// test the filtering paths use.
    #[tokio::test]
    async fn row_address_coverage_masks_whole_fragments() {
        let dataset = two_fragment_dataset().await;
        let first = segment(Some(RoaringBitmap::from_iter([0])));
        let second = segment(Some(RoaringBitmap::from_iter([1])));
        let coverage =
            SegmentCoverage::resolve(&dataset, &[&first, &second], SegmentRowDomain::RowAddress)
                .await
                .unwrap()
                .expect("two segments need masking");

        for (index, covered, uncovered) in [(0usize, 0u32, 1u32), (1, 1, 0)] {
            let ownership = coverage.search_mask(index).await.unwrap();
            let mask = ownership.allowed_rows();
            let per_row = coverage.allowed_rows(index).await.unwrap();
            for offset in [0u32, 7, u32::MAX] {
                let inside = u64::from(RowAddress::new_from_parts(covered, offset));
                let outside = u64::from(RowAddress::new_from_parts(uncovered, offset));
                assert!(
                    mask.selected(inside),
                    "segment {index} should allow all of fragment {covered}"
                );
                assert!(
                    !mask.selected(outside),
                    "segment {index} should not allow fragment {uncovered}"
                );
                assert_eq!(mask.selected(inside), per_row.contains(inside));
                assert_eq!(mask.selected(outside), per_row.contains(outside));
            }
        }
    }

    #[tokio::test]
    async fn skips_masking_for_one_segment_or_row_ids_without_stable_row_ids() {
        let stable = dataset(true).await;
        let single = segment(None);
        for row_domain in [SegmentRowDomain::RowId, SegmentRowDomain::RowAddress] {
            assert!(
                SegmentCoverage::resolve(&stable, &[&single], row_domain)
                    .await
                    .unwrap()
                    .is_none()
            );
        }

        let first = segment(None);
        let second = segment(None);
        let plain = dataset(false).await;
        assert!(
            SegmentCoverage::resolve(&plain, &[&first, &second], SegmentRowDomain::RowId)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[rstest]
    #[case::row_ids(true, SegmentRowDomain::RowId)]
    #[case::row_addresses(true, SegmentRowDomain::RowAddress)]
    #[case::row_addresses_without_stable_row_ids(false, SegmentRowDomain::RowAddress)]
    #[tokio::test]
    async fn refuses_unknown_coverage_when_masking_is_required(
        #[case] stable_row_ids: bool,
        #[case] row_domain: SegmentRowDomain,
    ) {
        let dataset = dataset(stable_row_ids).await;
        let first = segment(None);
        let second = segment(Some(RoaringBitmap::from_iter([0])));
        let error = SegmentCoverage::resolve(&dataset, &[&first, &second], row_domain)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("missing fragment coverage"),
            "{error}"
        );

        let first = segment(Some(RoaringBitmap::from_iter([0])));
        let second = segment(Some(RoaringBitmap::from_iter([0])));
        let coverage = SegmentCoverage::resolve(&dataset, &[&first, &second], row_domain)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            coverage.fragments,
            vec![RoaringBitmap::from_iter([0]), RoaringBitmap::from_iter([0])]
        );
    }
}
