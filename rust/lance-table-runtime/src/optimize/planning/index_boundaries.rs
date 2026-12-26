// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index coverage boundaries in the default fragment rewrite plan.

use super::{CandidateBin, IndexMetadata, MAX_PREVIEW_ITEMS, RoaringBitmap};
use uuid::Uuid;

// One observation per original run, before size-tier and source-budget decisions.
// Only a change in index coverage *within* that run can strand its neighbors.
#[derive(Debug, Default)]
pub(super) struct IndexSplitDiagnostics {
    candidate_runs: usize,
    constrained_bins: usize,
    split_runs: usize,
    index_splits: usize,
    isolated_singletons: usize,
    isolated_fragment_ids_preview: Vec<u64>,
    // (last fragment on the left, first on the right, changed index positions)
    boundaries_preview: Vec<(u64, u64, Vec<usize>)>,
    segment_count: usize,
    // Multiple compatible vector segments can share one coverage position.
    segments_preview: Vec<(usize, String, Uuid)>,
}

impl IndexSplitDiagnostics {
    pub(super) fn record_segment(&mut self, position: usize, index: &IndexMetadata) {
        self.segment_count += 1;
        if self.segments_preview.len() < MAX_PREVIEW_ITEMS {
            self.segments_preview
                .push((position, index.name.clone(), index.uuid));
        }
    }

    fn record_run(&mut self, bins: &[CandidateBin]) {
        self.candidate_runs += 1;
        self.constrained_bins += bins.len();
        if bins.len() < 2 {
            return;
        }
        self.split_runs += 1;
        self.index_splits += bins.len() - 1;
        for bin in bins.iter().filter(|bin| bin.is_noop()) {
            self.isolated_singletons += 1;
            if self.isolated_fragment_ids_preview.len() < MAX_PREVIEW_ITEMS {
                self.isolated_fragment_ids_preview.push(bin.fragments[0].id);
            }
        }
        for pair in bins
            .windows(2)
            .take(MAX_PREVIEW_ITEMS - self.boundaries_preview.len())
        {
            let (left, right) = (&pair[0], &pair[1]);
            // The planner lists coverage positions in ascending order. Report
            // only the positions that change, even if many indices span both sides.
            let changed = left
                .indices
                .iter()
                .filter(|pos| right.indices.binary_search(pos).is_err())
                .chain(
                    right
                        .indices
                        .iter()
                        .filter(|pos| left.indices.binary_search(pos).is_err()),
                )
                .copied()
                .take(MAX_PREVIEW_ITEMS)
                .collect();
            self.boundaries_preview.push((
                left.fragments[left.fragments.len() - 1].id,
                right.fragments[0].id,
                changed,
            ));
        }
    }
}

pub(super) fn constrain_bins(
    candidate_bins: Vec<CandidateBin>,
    index_fragmaps: &[RoaringBitmap],
    mut diagnostics: Option<&mut IndexSplitDiagnostics>,
) -> Vec<CandidateBin> {
    let indices_containing_frag = |frag_id: u32| {
        index_fragmaps
            .iter()
            .enumerate()
            .filter(|(_, bitmap)| bitmap.contains(frag_id))
            .map(|(pos, _)| pos)
            .collect::<Vec<_>>()
    };

    let mut constrained_bins = Vec::new();
    for bin in candidate_bins {
        let start = constrained_bins.len();
        let mut current: Option<CandidateBin> = None;
        for (offset, ((fragment, candidacy), row_count)) in bin
            .fragments
            .into_iter()
            .zip(bin.candidacy)
            .zip(bin.row_counts)
            .enumerate()
        {
            let indices = indices_containing_frag(fragment.id as u32);
            if current
                .as_ref()
                .is_some_and(|current| current.indices != indices)
            {
                constrained_bins.extend(current.take());
            }
            let pos = bin.pos_range.start + offset;
            let current = current.get_or_insert_with(|| CandidateBin {
                fragments: Vec::new(),
                candidacy: Vec::new(),
                row_counts: Vec::new(),
                pos_range: pos..pos,
                indices,
            });
            current.fragments.push(fragment);
            current.candidacy.push(candidacy);
            current.row_counts.push(row_count);
            current.pos_range.end = pos + 1;
        }
        constrained_bins.extend(current);
        if let Some(stats) = &mut diagnostics {
            stats.record_run(&constrained_bins[start..]);
        }
    }
    constrained_bins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::planning::CompactionCandidacy::{CompactItself, CompactWithNeighbors};
    use lance_table::format::Fragment;
    use rstest::rstest;

    fn run(ids: &[u64]) -> CandidateBin {
        CandidateBin {
            fragments: ids.iter().map(|&id| Fragment::new(id)).collect(),
            pos_range: 0..ids.len(),
            candidacy: vec![CompactWithNeighbors; ids.len()],
            row_counts: vec![100; ids.len()],
            indices: Vec::new(),
        }
    }

    #[rstest]
    #[case::staggered([2, 4, 6, 7], 5, &[6, 7], (1, 2, vec![0, 1]))]
    #[case::aligned([4, 4, 4, 4], 2, &[], (3, 4, vec![0, 2, 4, 6, 1, 3, 5, 7]))]
    fn reports_coverage_changes(
        #[case] cuts: [u32; 4],
        #[case] count: usize,
        #[case] isolated: &[u64],
        #[case] first_boundary: (u64, u64, Vec<usize>),
    ) {
        // Four fully indexed columns, each with two physical segments.
        let maps = cuts
            .into_iter()
            .flat_map(|cut| [(0..cut).collect::<RoaringBitmap>(), (cut..8).collect()])
            .collect::<Vec<_>>();
        let mut stats = IndexSplitDiagnostics::default();
        let bins = constrain_bins(
            vec![run(&[0, 1, 2, 3, 4, 5, 6, 7])],
            &maps,
            Some(&mut stats),
        );
        assert_eq!(bins.len(), count);
        assert_eq!(stats.constrained_bins, count);
        assert_eq!((stats.candidate_runs, stats.split_runs), (1, 1));
        assert_eq!(stats.index_splits, count - 1);
        assert_eq!(stats.isolated_singletons, isolated.len());
        assert_eq!(stats.isolated_fragment_ids_preview, isolated);
        assert_eq!(stats.boundaries_preview[0], first_boundary);
    }

    #[test]
    fn counts_only_noop_singletons_created_by_index_splits() {
        let mut forced = run(&[3, 9]);
        forced.candidacy[1] = CompactItself;
        let mut stats = IndexSplitDiagnostics::default();
        let bins = constrain_bins(
            vec![run(&[0]), forced],
            &[RoaringBitmap::from_iter([3])],
            Some(&mut stats),
        );
        assert_eq!((stats.candidate_runs, stats.split_runs), (2, 1));
        assert_eq!(stats.boundaries_preview, [(3, 9, vec![0])]);
        assert_eq!(stats.isolated_fragment_ids_preview, [3]);
        assert!(!bins[2].is_noop());
    }

    #[test]
    fn unchanged_coverage_preserves_separate_runs() {
        let maps = [RoaringBitmap::from_iter([0, 1, 4, 5])];
        let mut stats = IndexSplitDiagnostics::default();
        let bins = constrain_bins(vec![run(&[0, 1]), run(&[4, 5])], &maps, Some(&mut stats));
        assert_eq!(bins.len(), 2);
        assert_eq!((stats.candidate_runs, stats.constrained_bins), (2, 2));
        assert_eq!((stats.split_runs, stats.index_splits), (0, 0));
        assert!(stats.boundaries_preview.is_empty());
        assert_eq!(stats.isolated_singletons, 0);
    }

    #[test]
    fn truncates_previews_but_counts_all_splits() {
        let count = MAX_PREVIEW_ITEMS as u32 + 2;
        let ids = (0..count).map(u64::from).collect::<Vec<_>>();
        let maps = vec![(0..count).step_by(2).collect::<RoaringBitmap>(); MAX_PREVIEW_ITEMS + 1];
        let mut stats = IndexSplitDiagnostics::default();
        constrain_bins(vec![run(&ids)], &maps, Some(&mut stats));
        assert_eq!(stats.isolated_singletons, ids.len());
        assert_eq!(stats.index_splits, ids.len() - 1);
        assert_eq!(stats.isolated_fragment_ids_preview.len(), MAX_PREVIEW_ITEMS);
        assert_eq!(stats.boundaries_preview.len(), MAX_PREVIEW_ITEMS);
        assert_eq!(stats.boundaries_preview[0].2.len(), MAX_PREVIEW_ITEMS);
    }
}
