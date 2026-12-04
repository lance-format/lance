// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::wand::collector::TIE_RETENTION_LIMIT;

#[test]
fn test_top_k_collector_reuses_frequency_slots() -> Result<()> {
    const LIMIT: usize = 8;
    const NUM_DOCS: usize = 10_000;
    let mut collector = TopKCollector::new(LIMIT, LIMIT);

    for doc in 0..NUM_DOCS {
        let num_terms = doc % 4 + 1;
        let inserted = collector.insert(
            ScoredDoc::new(doc as u64, doc as f32),
            num_terms as u32,
            doc as u64,
            (0..num_terms).map(|term| (term as u32, doc as u32)),
        )?;
        assert!(inserted);
        assert!(collector.num_frequency_slots() <= LIMIT);
    }
    assert_eq!(collector.num_frequency_slots(), LIMIT);

    let mut candidates = collector.into_candidates(|key| key)?;
    candidates.sort_unstable_by_key(|candidate| candidate.posting_doc_id);
    assert_eq!(candidates.len(), LIMIT);
    for (candidate, expected_doc) in candidates.iter().zip(NUM_DOCS - LIMIT..NUM_DOCS) {
        assert_eq!(candidate.posting_doc_id, expected_doc as u64);
        assert_eq!(candidate.document, expected_doc as u64);
        let expected_freqs = (0..expected_doc % 4 + 1)
            .map(|term| (term as u32, expected_doc as u32))
            .collect::<Vec<_>>();
        assert_eq!(candidate.freqs, expected_freqs);
    }
    Ok(())
}

/// Insert `count` documents all scoring `score`, numbered from `first_doc`.
fn insert_tied(
    collector: &mut TopKCollector,
    first_doc: u64,
    count: u64,
    score: f32,
) -> Result<()> {
    for doc in first_doc..first_doc + count {
        collector.insert(ScoredDoc::new(doc, score), 1, doc, std::iter::once((0, 1)))?;
    }
    Ok(())
}

#[test]
fn test_top_k_collector_without_retention_returns_exactly_limit() -> Result<()> {
    // Every caller that treats the collector's output as the final top-k relies
    // on this: retention is opt-in, so a tie never widens the result.
    let mut collector = TopKCollector::new(1, 1);
    insert_tied(&mut collector, 0, 64, 5.0)?;
    assert_eq!(collector.into_candidates(|key| key)?.len(), 1);
    Ok(())
}

#[test]
fn test_top_k_collector_retains_ties_at_the_kth_score() -> Result<()> {
    let mut collector = TopKCollector::new(2, 2).retaining_ties(true);
    collector.insert(ScoredDoc::new(0, 9.0), 1, 0, std::iter::once((0, 1)))?;
    insert_tied(&mut collector, 1, 5, 5.0)?;
    // Documents below the k-th score are still dropped outright.
    insert_tied(&mut collector, 100, 5, 1.0)?;

    let candidates = collector.into_candidates(|key| key)?;
    let mut docs = candidates
        .iter()
        .map(|candidate| candidate.document)
        .collect::<Vec<_>>();
    docs.sort_unstable();
    // The winner, the k-th, and the four documents tying the k-th.
    assert_eq!(docs, vec![0, 1, 2, 3, 4, 5]);
    Ok(())
}

#[test]
fn test_top_k_collector_drops_retained_ties_when_the_kth_score_rises() -> Result<()> {
    let mut collector = TopKCollector::new(1, 1).retaining_ties(true);
    insert_tied(&mut collector, 0, 8, 5.0)?;
    // A strictly better document raises the k-th score, so every document tied
    // to the old one is now below the cutoff and must not survive.
    collector.insert(ScoredDoc::new(100, 9.0), 1, 100, std::iter::once((0, 1)))?;

    let candidates = collector.into_candidates(|key| key)?;
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].document, 100);
    Ok(())
}

#[test]
fn test_top_k_collector_bounds_retained_ties() -> Result<()> {
    let mut collector = TopKCollector::new(1, 1).retaining_ties(true);
    insert_tied(&mut collector, 0, 1_000, 5.0)?;
    assert_eq!(
        collector.into_candidates(|key| key)?.len(),
        1 + TIE_RETENTION_LIMIT
    );
    Ok(())
}

#[test]
fn test_top_k_collector_rejects_score_tracks_tie_retention() -> Result<()> {
    // `rejects_score` is a short-circuit for `insert`, so the two must agree
    // about ties -- otherwise callers that gate on it drop the tie first.
    let mut collector = TopKCollector::new(1, 1).retaining_ties(true);
    collector.insert(ScoredDoc::new(0, 5.0), 1, 0, std::iter::once((0, 1)))?;
    assert!(!collector.rejects_score(5.0));
    assert!(collector.rejects_score(4.0));

    insert_tied(&mut collector, 1, TIE_RETENTION_LIMIT as u64, 5.0)?;
    // Budget spent: the tie is rejected again, restoring the pruning strength.
    assert!(collector.rejects_score(5.0));

    let mut without = TopKCollector::new(1, 1);
    without.insert(ScoredDoc::new(0, 5.0), 1, 0, std::iter::once((0, 1)))?;
    assert!(without.rejects_score(5.0));
    Ok(())
}
