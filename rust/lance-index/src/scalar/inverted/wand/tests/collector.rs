// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::UInt32Array;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

use super::*;

#[test]
fn test_top_k_collector_reuses_frequency_slots() -> Result<()> {
    const LIMIT: usize = 8;
    const NUM_DOCS: usize = 10_000;
    const INITIAL_TERMS: usize = 16;
    let mut collector = TopKCollector::new(LIMIT, LIMIT);

    for doc in 0..NUM_DOCS {
        let num_terms = if doc < LIMIT {
            INITIAL_TERMS
        } else {
            doc % 4 + 1
        };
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
        // Replacing the first hits cleared their slots without freeing the
        // allocations that the collector now hands to the candidates.
        assert!(candidate.freqs.capacity() >= INITIAL_TERMS);
    }
    Ok(())
}

#[test]
fn mapped_score_ties_reuse_bounded_slots_and_coordinate_keys() -> Result<()> {
    const NUM_HITS: u64 = 4096;
    const LIMIT: usize = 2;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = memory.reservation();
    // Groups of four documents share a row. Both row IDs and coordinates come
    // in decreasing order, so the winning tie arrives after all slots fill.
    let stable_id = |stored: u64| Ok(Some((NUM_HITS - 1 - stored) / 4));
    let coordinates = [UInt32Array::from_iter_values(
        (0..NUM_HITS).map(|doc| 3 - (doc % 4) as u32),
    )];
    let mut collector = TopKCollector::new_with_search_after(
        LIMIT,
        LIMIT,
        Some(SearchAfterConfig {
            after: None,
            resolve_row_addr: &stable_id,
            boost: 1.0,
        }),
        &coordinates,
        Some(&memory),
        Some(&results),
    );
    for stored in 0..NUM_HITS {
        assert!(!collector.rejects_score(1.0));
        assert!(collector.insert(
            ScoredDoc::new(stored, 1.0),
            5,
            stored,
            std::iter::once((0, 1))
        )?);
        assert!(collector.num_frequency_slots() <= LIMIT);
    }
    assert_eq!(collector.kth_score_if_full(), Some(1.0));
    let mut stored: Vec<_> = collector
        .into_candidates(|key| key)?
        .into_iter()
        .map(|candidate| candidate.document)
        .collect();
    stored.sort_unstable();
    assert_eq!(stored, [NUM_HITS - 2, NUM_HITS - 1]);
    drop(results);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
