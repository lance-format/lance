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
    candidates.sort_unstable_by_key(|candidate| candidate.document);
    assert_eq!(candidates.len(), LIMIT);
    for (candidate, expected_doc) in candidates.iter().zip(NUM_DOCS - LIMIT..NUM_DOCS) {
        assert_eq!(candidate.document, expected_doc as u64);
        let expected_freqs = (0..expected_doc % 4 + 1)
            .map(|term| (term as u32, expected_doc as u32))
            .collect::<Vec<_>>();
        assert_eq!(candidate.freqs.as_slice(), expected_freqs.as_slice());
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

#[test]
fn deferred_tie_sidecar_exact_entry_cap_and_case3b_slot_boundary() -> Result<()> {
    use super::super::collector::{
        DeferredTieConfig, SPARSE_TIE_SIDECAR_MAX_ENTRIES, SidecarOverflowReason,
    };

    // 1. Exact K + 4,096 boundary: K=20 + 4,096 sidecar = 4,116 stays Candidates;
    //    4,117th tie overflows with EntryCap and switches to local Exclusive.
    const K: usize = 20;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = memory.reservation();
    let mut collector = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig::new(1.0)),
        &[],
        Some(&memory),
        Some(&results),
    );
    for doc in 0..(K + SPARSE_TIE_SIDECAR_MAX_ENTRIES) {
        collector.insert(
            ScoredDoc::new(doc as u64, 5.0),
            10,
            doc as u64,
            std::iter::once((0, 1)),
        )?;
    }
    assert!(!collector.rejects_score(5.0));
    assert_eq!(
        collector
            .threshold_update(CompetitiveFloorMode::Inclusive)
            .map(|u| u.local_mode),
        Some(CompetitiveFloorMode::Inclusive)
    );
    // 4,117th tie triggers Overflow-to-Exclusive!
    let transitioned = collector.insert(
        ScoredDoc::new(99_999, 5.0),
        10,
        99_999,
        std::iter::once((0, 1)),
    )?;
    assert!(transitioned);
    assert!(collector.rejects_score(5.0));
    assert!(!collector.rejects_score(5.1));
    assert_eq!(
        collector
            .threshold_update(CompetitiveFloorMode::Inclusive)
            .map(|u| u.local_mode),
        Some(CompetitiveFloorMode::Exclusive)
    );
    let (candidates, summary) = collector.into_candidates_with_summary(|k| k)?;
    let summary = summary.expect("deferred tie summary must be present");
    assert_eq!(candidates.len(), 0);
    assert_eq!(summary.overflow_count, 1);
    assert_eq!(
        summary.overflow,
        Some((5.0, K, SidecarOverflowReason::EntryCap))
    );
    drop(candidates);
    drop(results);
    assert_eq!(pool.reserved(), 0);

    // 2. Case 3b at exact K + sidecar == 4,096 slot boundary (K=20, sidecar=4,076):
    //    inserting a strictly higher doc (new_kth == kth_score) must preflight
    //    outer `frequency_slots.slots` growth, reject before allocation, drain
    //    sidecar, and reuse `evicted.frequency_slot` in-place with ZERO 4,096 -> 8,192
    //    slot-capacity overshoot!
    let pool2: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let memory2 = FtsSearchMemory::for_pool(&pool2).unwrap();
    let results2 = memory2.reservation();
    let mut c2 = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig {
            boost: 1.0,
            max_entries: 4096 - K,
            max_bytes: 2 * 1024 * 1024,
        }),
        &[],
        Some(&memory2),
        Some(&results2),
    );
    for doc in 0..4096u64 {
        c2.insert(ScoredDoc::new(doc, 5.0), 10, doc, std::iter::once((0, 1)))?;
    }
    let cap_before = c2.frequency_slots_capacity();
    assert!(cap_before <= 4096);
    // Insert strictly higher winner: Case 3b evicts one 5.0 doc while new_kth stays 5.0!
    let transitioned = c2.insert(
        ScoredDoc::new(50_000, 10.0),
        10,
        50_000,
        std::iter::once((0, 2)),
    )?;
    assert!(transitioned);
    assert!(
        c2.frequency_slots_capacity() <= cap_before,
        "Case 3b overflow preflight must prevent 4096 -> 8192 outer slots growth (got {}, before {})",
        c2.frequency_slots_capacity(),
        cap_before
    );
    let (cands2, summary2) = c2.into_candidates_with_summary(|k| k)?;
    let summary2 = summary2.expect("deferred tie summary must be present");
    assert_eq!(cands2.len(), 1);
    assert_eq!(summary2.overflow_count, 1);
    assert_eq!(
        summary2.overflow,
        Some((5.0, K - 1, SidecarOverflowReason::EntryCap))
    );
    drop(cands2);
    drop(results2);
    assert_eq!(pool2.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_transient_overflow_clears_and_restores_inclusive() -> Result<()> {
    use super::super::collector::{DeferredTieConfig, SPARSE_TIE_SIDECAR_MAX_ENTRIES};

    const K: usize = 20;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = memory.reservation();
    let mut collector = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig::new(1.0)),
        &[],
        Some(&memory),
        Some(&results),
    );
    for doc in 0..=(K + SPARSE_TIE_SIDECAR_MAX_ENTRIES) {
        collector.insert(
            ScoredDoc::new(doc as u64, 1.0),
            10,
            doc as u64,
            std::iter::once((0, 1)),
        )?;
    }
    assert!(collector.rejects_score(1.0));
    assert_eq!(
        collector
            .threshold_update(CompetitiveFloorMode::Inclusive)
            .map(|u| u.local_mode),
        Some(CompetitiveFloorMode::Exclusive)
    );
    // 20 strictly higher winners replace the entire heap and clear overflow.
    for doc in 100_000..(100_000 + K as u64) {
        collector.insert(ScoredDoc::new(doc, 10.0), 10, doc, std::iter::once((0, 5)))?;
    }
    assert!(!collector.rejects_score(10.0));
    assert_eq!(
        collector
            .threshold_update(CompetitiveFloorMode::Inclusive)
            .map(|u| u.local_mode),
        Some(CompetitiveFloorMode::Inclusive)
    );
    let (candidates, summary) = collector.into_candidates_with_summary(|k| k)?;
    let summary = summary.expect("deferred tie summary must be present");
    assert_eq!(candidates.len(), K);
    assert_eq!(summary.overflow_count, 1);
    assert_eq!(summary.overflow, None);
    drop(candidates);
    drop(results);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_64_term_byte_cap_overflow() -> Result<()> {
    use super::super::collector::{DeferredTieConfig, SidecarOverflowReason};

    const K: usize = 20;
    const NUM_TERMS: usize = 64;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = memory.reservation();
    let mut collector = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig {
            boost: 1.0,
            max_entries: 4096,
            max_bytes: 2 * 1024 * 1024,
        }),
        &[],
        Some(&memory),
        Some(&results),
    );
    for doc in 0..4096u64 {
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 1));
        collector.insert(ScoredDoc::new(doc, 3.0), 64, doc, pairs)?;
        if collector.rejects_score(3.0) {
            break;
        }
    }
    assert!(collector.rejects_score(3.0));
    let (candidates, summary) = collector.into_candidates_with_summary(|k| k)?;
    let summary = summary.expect("deferred tie summary must be present");
    assert_eq!(candidates.len(), 0);
    assert_eq!(summary.overflow_count, 1);
    assert_eq!(
        summary.overflow,
        Some((3.0, K, SidecarOverflowReason::ByteCap))
    );
    drop(candidates);
    drop(results);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_non_pow2_33_pairs_and_coords_never_exceed_byte_cap() -> Result<()> {
    use super::super::collector::{DeferredTieConfig, SidecarOverflowReason};
    use arrow_array::UInt32Array;

    const K: usize = 20;
    const NUM_TERMS: usize = 33; // non-power-of-two frequency count (Case 2 & Case 3b)
    const MAX_BYTES: usize = 2 * 1024 * 1024;
    const NUM_DOCS: usize = 6500;

    for coord_cols in [0usize, 1, 2, 3] {
        let coords: Vec<UInt32Array> = (0..coord_cols)
            .map(|c| UInt32Array::from_iter_values((0..NUM_DOCS as u32).map(|d| d + c as u32)))
            .collect();

        // Case 2 (equal cutoff ties) under finite pool — high max_entries forces exact ByteCap
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = memory.reservation();
        let mut collector = TopKCollector::new_with_options(
            K,
            K,
            None,
            Some(DeferredTieConfig {
                boost: 1.0,
                max_entries: 10_000,
                max_bytes: MAX_BYTES,
            }),
            &coords,
            Some(&memory),
            Some(&results),
        );
        for doc in 0..NUM_DOCS as u64 {
            let pairs = (0..NUM_TERMS as u32).map(|t| (t, 1));
            collector.insert(ScoredDoc::new(doc, 3.0), 33, doc, pairs)?;
            assert!(
                collector.sidecar_current_bytes_for_test() <= MAX_BYTES,
                "Case 2 exceeded max_bytes with coord_cols={coord_cols} at doc={doc}"
            );
            if collector.rejects_score(3.0) {
                break;
            }
        }
        let (_, summary) = collector.into_candidates_with_summary(|k| k)?;
        let summary = summary.unwrap();
        assert_eq!(
            summary.overflow,
            Some((3.0, K, SidecarOverflowReason::ByteCap)),
            "Case 2 with 33 pairs and coord_cols={coord_cols} must hit exact ByteCap without overshoot"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);

        // Case 3b (evicting a 3.0 tie into sidecar as 10.0 winners replace heap slots)
        let pool3b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let memory3b = FtsSearchMemory::for_pool(&pool3b).unwrap();
        let results3b = memory3b.reservation();
        let mut c3b = TopKCollector::new_with_options(
            K,
            K,
            None,
            Some(DeferredTieConfig {
                boost: 1.0,
                max_entries: 10_000,
                max_bytes: MAX_BYTES,
            }),
            &coords,
            Some(&memory3b),
            Some(&results3b),
        );
        // Fill right up to near 2 MiB with 3.0 ties, then trigger Case 3b winners.
        let mut next_doc = 0u64;
        while next_doc < (NUM_DOCS - K) as u64 {
            let pairs = (0..NUM_TERMS as u32).map(|t| (t, 1));
            c3b.insert(ScoredDoc::new(next_doc, 3.0), 33, next_doc, pairs)?;
            assert!(c3b.sidecar_current_bytes_for_test() <= MAX_BYTES);
            next_doc += 1;
            if c3b.sidecar_current_bytes_for_test() + 1024 >= MAX_BYTES {
                break;
            }
        }
        for w in 0..(K - 1) as u64 {
            let doc = next_doc + w;
            let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
            c3b.insert(ScoredDoc::new(doc, 10.0), 33, doc, pairs)?;
            assert!(
                c3b.sidecar_current_bytes_for_test() <= MAX_BYTES,
                "Case 3b exceeded max_bytes with coord_cols={coord_cols} at winner={w}"
            );
        }
        let _ = c3b.into_candidates_with_summary(|k| k)?;
        drop(results3b);
        assert_eq!(pool3b.reserved(), 0);
    }
    Ok(())
}

#[test]
fn deferred_tie_sidecar_obsolete_tier_drain_leaves_zero_retained_bytes() -> Result<()> {
    use super::super::collector::DeferredTieConfig;

    const K: usize = 20;
    const NUM_TERMS: usize = 64;
    const MAX_BYTES: usize = 2 * 1024 * 1024;
    const LOW_TIES: usize = 3_072;
    const HIGH_TIES: usize = 3_396;

    // Run A: 3,072 obsolete low-score ties BEFORE 3,396 high-score ties (simulating
    // Partition A first without shared-floor pruning of low matches).
    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let mem_a = FtsSearchMemory::for_pool(&pool_a).unwrap();
    let res_a = mem_a.reservation();
    let mut col_a = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig {
            boost: 1.0,
            max_entries: 4096,
            max_bytes: MAX_BYTES,
        }),
        &[],
        Some(&mem_a),
        Some(&res_a),
    );
    for doc in 0..LOW_TIES as u64 {
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 1));
        col_a.insert(ScoredDoc::new(doc, 1.0), 64, doc, pairs)?;
    }
    assert!(col_a.sidecar_current_bytes_for_test() > 0);
    // First K high-score winners advance kth from 1.0 -> 5.0 and drain/compact the obsolete tier.
    for i in 0..K as u64 {
        let doc = 10_000 + i;
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
        col_a.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
    }
    // After draining the obsolete tier, retained bytes MUST match a brand-new
    // collector that has only filled its K heap entries (bit-identical slots cap).
    let after_drain_a = col_a.sidecar_current_bytes_for_test();
    for i in K as u64..HIGH_TIES as u64 {
        let doc = 10_000 + i;
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
        col_a.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
    }
    let bytes_a = col_a.sidecar_current_bytes_for_test();
    let (cands_a, sum_a) = col_a.into_candidates_with_summary(|k| k)?;
    let sum_a = sum_a.unwrap();

    // Run B: ONLY the 3,396 high-score ties (simulating B-first shared floor pruning low matches).
    let pool_b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let mem_b = FtsSearchMemory::for_pool(&pool_b).unwrap();
    let res_b = mem_b.reservation();
    let mut col_b = TopKCollector::new_with_options(
        K,
        K,
        None,
        Some(DeferredTieConfig {
            boost: 1.0,
            max_entries: 4096,
            max_bytes: MAX_BYTES,
        }),
        &[],
        Some(&mem_b),
        Some(&res_b),
    );
    for i in 0..K as u64 {
        let doc = 10_000 + i;
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
        col_b.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
    }
    assert_eq!(
        after_drain_a,
        col_b.sidecar_current_bytes_for_test(),
        "obsolete tier drain must leave exact fresh-heap sidecar bytes"
    );
    for i in K as u64..HIGH_TIES as u64 {
        let doc = 10_000 + i;
        let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
        col_b.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
    }
    let bytes_b = col_b.sidecar_current_bytes_for_test();
    let (cands_b, sum_b) = col_b.into_candidates_with_summary(|k| k)?;
    let sum_b = sum_b.unwrap();

    assert_eq!(
        bytes_a, bytes_b,
        "retained sidecar bytes must be order-independent"
    );
    assert_eq!(
        sum_a.overflow, None,
        "Run A must NOT spuriously overflow ByteCap"
    );
    assert_eq!(sum_b.overflow, None, "Run B must NOT overflow ByteCap");
    assert_eq!(cands_a.len(), HIGH_TIES);
    assert_eq!(cands_b.len(), HIGH_TIES);
    drop((cands_a, cands_b, res_a, res_b));
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(pool_b.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_mixed_width_63_to_64_term_order_invariance() -> Result<()> {
    use super::super::collector::DeferredTieConfig;

    const K: usize = 20;
    const MAX_BYTES: usize = 2 * 1024 * 1024;
    const LOW_WIDTH: usize = 63;
    const HIGH_WIDTH: usize = 64;
    const HIGH_TIES: usize = 3_411;

    // Exact mixed-width Case 3a -> Case 3b regression:
    // Run A sees a 63-term low tier first (filling K=20 heap slots with cap=63),
    // then 3,411 equal 64-term higher matches (Case 3a recycles those 63-pair
    // slots), followed by 1 strictly better match (Case 3b transfers one of those
    // recycled heap slots into the sidecar, bringing sidecar entries to 3,392).
    // Run B skips the low tier (simulating sibling floor pruning).
    // Both paths MUST have bit-identical sidecar bytes (<= 2 MiB) and 0 overflows!
    let run_path = |include_low_tier: bool| -> Result<(usize, usize, bool)> {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let res = mem.reservation();
        let mut col = TopKCollector::new_with_options(
            K,
            K,
            None,
            Some(DeferredTieConfig {
                boost: 1.0,
                max_entries: 4096,
                max_bytes: MAX_BYTES,
            }),
            &[],
            Some(&mem),
            Some(&res),
        );
        if include_low_tier {
            for doc in 0..(K as u64 + 64) {
                let pairs = (0..LOW_WIDTH as u32).map(|t| (t, 1));
                col.insert(ScoredDoc::new(doc, 1.0), 63, doc, pairs)?;
            }
        }
        for i in 0..HIGH_TIES as u64 {
            let doc = 10_000 + i;
            let pairs = (0..HIGH_WIDTH as u32).map(|t| (t, 2));
            col.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
            assert!(col.sidecar_current_bytes_for_test() <= MAX_BYTES);
        }
        // Strictly better match -> Case 3b transfers a recycled 64-term heap slot
        // into the sidecar (total sidecar entries = 3,392).
        let winner_doc = 50_000u64;
        let winner_pairs = (0..HIGH_WIDTH as u32).map(|t| (t, 3));
        col.insert(
            ScoredDoc::new(winner_doc, 10.0),
            64,
            winner_doc,
            winner_pairs,
        )?;
        let bytes = col.sidecar_current_bytes_for_test();
        assert!(bytes <= MAX_BYTES);
        let (cands, sum) = col.into_candidates_with_summary(|k| k)?;
        let overflowed = sum.unwrap().overflow.is_some();
        let len = cands.len();
        drop((cands, res));
        assert_eq!(pool.reserved(), 0);
        Ok((bytes, len, overflowed))
    };

    let (bytes_reused, len_reused, overflow_reused) = run_path(true)?;
    let (bytes_fresh, len_fresh, overflow_fresh) = run_path(false)?;

    assert_eq!(
        bytes_reused, bytes_fresh,
        "mixed-width Case 3a -> Case 3b sidecar bytes must be bit-identical across orders"
    );
    assert!(
        !overflow_reused,
        "reused mixed-width path must NOT overflow ByteCap"
    );
    assert!(
        !overflow_fresh,
        "fresh mixed-width path must NOT overflow ByteCap"
    );
    assert_eq!(len_reused, HIGH_TIES + 1);
    assert_eq!(len_fresh, HIGH_TIES + 1);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_unbounded_k2000_initial1280_order_invariance() -> Result<()> {
    use super::super::collector::{DeferredTieConfig, SidecarOverflowReason};

    // Exact unbounded-pool counterexample: production WAND initializes with
    // `initial_capacity = min(K, 1280)`. With K = 2000 and 5,240 equal 64-term
    // winners, fresh execution fills K = 2000 at capacity 2560 (1280 -> 2560),
    // then grows 2560 -> 5120 -> 10240. After draining an obsolete low tier,
    // `drain_sidecar_entries` MUST restore `fresh_slots_cap = 2560` in place so
    // BOTH paths hit the exact same capacity progression and ByteCap decision!
    const K: usize = 2000;
    const INITIAL_CAP: usize = 1280;
    const NUM_TERMS: usize = 64;
    const MAX_BYTES: usize = 2 * 1024 * 1024;
    const HIGH_TIES: usize = 5_240;

    type RunResult = (usize, usize, usize, Option<SidecarOverflowReason>);
    let run = |include_low_tier: bool| -> Result<RunResult> {
        let mut col = TopKCollector::new_with_options(
            K,
            INITIAL_CAP,
            None,
            Some(DeferredTieConfig {
                boost: 1.0,
                max_entries: 4096,
                max_bytes: MAX_BYTES,
            }),
            &[],
            None,
            None,
        );
        if include_low_tier {
            for doc in 0..(K as u64 + 600) {
                let pairs = (0..NUM_TERMS as u32).map(|t| (t, 1));
                col.insert(ScoredDoc::new(doc, 1.0), 64, doc, pairs)?;
            }
        }
        let mut cap_after_k = 0usize;
        for i in 0..HIGH_TIES as u64 {
            let doc = 100_000 + i;
            let pairs = (0..NUM_TERMS as u32).map(|t| (t, 2));
            col.insert(ScoredDoc::new(doc, 5.0), 64, doc, pairs)?;
            if i as usize + 1 == K {
                cap_after_k = col.frequency_slots_capacity();
            }
            if col.rejects_score(5.0) {
                break;
            }
        }
        let bytes = col.sidecar_current_bytes_for_test();
        let (cands, sum) = col.into_candidates_with_summary(|k| k)?;
        let reason = sum.unwrap().overflow.map(|(_, _, r)| r);
        Ok((cap_after_k, bytes, cands.len(), reason))
    };

    let (cap_reused, bytes_reused, len_reused, reason_reused) = run(true)?;
    let (cap_fresh, bytes_fresh, len_fresh, reason_fresh) = run(false)?;

    assert_eq!(cap_fresh, 2560);
    assert_eq!(
        cap_reused, cap_fresh,
        "unbounded post-drain outer-slot capacity must match fresh capacity (2560)"
    );
    assert_eq!(
        bytes_reused, bytes_fresh,
        "unbounded sidecar bytes must be identical across orders"
    );
    assert_eq!(
        reason_reused,
        Some(SidecarOverflowReason::ByteCap),
        "expected ByteCap overflow at 10,240-slot progression"
    );
    assert_eq!(
        reason_reused, reason_fresh,
        "unbounded ByteCap overflow decision must be identical across orders"
    );
    assert_eq!(len_reused, len_fresh);
    Ok(())
}

#[test]
fn deferred_tie_finalization_refusal_drains_sidecar_and_emits_strictly_higher_only() -> Result<()> {
    use super::super::bounds::CompetitiveFloorMode;
    use super::super::collector::{DeferredTieConfig, SidecarOverflowReason};
    use crate::scalar::inverted::documents::DocId;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool, MemoryReservation};

    const K: usize = 20;
    const TIES: usize = 4_096;

    fn build_populated_collector<'a>(
        above_count: usize,
        mem: &FtsSearchMemory,
        res: &'a MemoryReservation,
    ) -> Result<TopKCollector<'a>> {
        let mut col = TopKCollector::new_with_options(
            K,
            K,
            None,
            Some(DeferredTieConfig::new(1.0)),
            &[],
            Some(mem),
            Some(res),
        );
        for i in 0..above_count as u64 {
            col.insert(ScoredDoc::new(i, 10.0), 10, i, std::iter::once((0, 2)))?;
        }
        for i in 0..TIES as u64 {
            let doc = 10_000 + i;
            col.insert(ScoredDoc::new(doc, 5.0), 10, doc, std::iter::once((0, 1)))?;
        }
        Ok(col)
    }

    for above_count in [0usize, 10usize] {
        // Measure exact post-insertion reserved bytes so all insertions fit
        // without overflowing, while finalization's `Vec<DocCandidate<DocId>>`
        // reservation exceeds the finite pool.
        let probe_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
        let probe_mem = FtsSearchMemory::for_pool(&probe_pool).unwrap();
        let probe_res = probe_mem.reservation();
        let probe = build_populated_collector(above_count, &probe_mem, &probe_res)?;
        assert_eq!(
            probe
                .threshold_update(CompetitiveFloorMode::Inclusive)
                .unwrap()
                .local_mode,
            CompetitiveFloorMode::Inclusive
        );
        let insert_reserved = probe_pool.reserved();
        drop(probe);
        drop(probe_res);
        assert_eq!(probe_pool.reserved(), 0);

        // Run with `limit = insert_reserved + 1024`: strictly enough for every
        // insertion (0 insertion overflows), strictly insufficient for
        // `into_candidates_with_summary`'s `(above_count + TIES) * size_of::<DocCandidate<DocId>>()`.
        let tight_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(insert_reserved + 1024));
        let tight_mem = FtsSearchMemory::for_pool(&tight_pool).unwrap();
        let tight_res = tight_mem.reservation();
        let col = build_populated_collector(above_count, &tight_mem, &tight_res)?;
        assert_eq!(
            col.threshold_update(CompetitiveFloorMode::Inclusive)
                .unwrap()
                .local_mode,
            CompetitiveFloorMode::Inclusive,
            "all 4,096 insertions must fit before finalization refusal (above_count={above_count})"
        );
        let (cands, summary) = col.into_candidates_with_summary(|id| DocId::new(id as u32))?;
        let summary = summary.expect("deferred summary must be present");
        assert_eq!(cands.len(), above_count);
        assert!(cands.iter().all(|c| c.score == 10.0));
        assert_eq!(summary.overflow_count, 1);
        assert_eq!(
            summary.overflow,
            Some((5.0, K - above_count, SidecarOverflowReason::ByteCap))
        );
        drop(cands);
        drop(tight_res);
        assert_eq!(tight_pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn inline_freqs_zero_pool_ops_and_exact_spilled_accounting() -> Result<()> {
    use crate::scalar::inverted::index::tests::PeakTrackingPool;

    const NUM_DOCS: usize = 4096;

    for num_terms in [1usize, 2usize] {
        let scratch_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let results_pool = Arc::new(PeakTrackingPool::new(16 * 1024 * 1024));
        let results_pool_dyn: Arc<dyn MemoryPool> = results_pool.clone();
        let scratch_mem = FtsSearchMemory::for_pool(&scratch_pool).unwrap();
        let results_mem = FtsSearchMemory::for_pool(&results_pool_dyn).unwrap();
        let results = results_mem.reservation();

        let mut collector = TopKCollector::new_with_search_after(
            usize::MAX,
            0,
            None,
            &[],
            Some(&scratch_mem),
            Some(&results),
        );
        for doc in 0..NUM_DOCS {
            assert!(collector.insert(
                ScoredDoc::new(doc as u64, (doc + 1) as f32),
                num_terms as u32,
                doc as u64,
                (0..num_terms).map(|term| (term as u32, 1)),
            )?);
        }
        assert_eq!(
            results.size(),
            0,
            "inline {num_terms}-term hits must charge 0 frequency bytes"
        );
        assert_eq!(
            results_pool.try_grow_calls(),
            0,
            "inline {num_terms}-term collection must make 0 frequency try_grow calls"
        );
        assert_eq!(
            results_pool.shrink_calls(),
            0,
            "inline {num_terms}-term collection must make 0 shrink calls"
        );

        let candidates = collector.into_candidates(|key| key)?;
        assert_eq!(candidates.len(), NUM_DOCS);
        assert!(candidates.iter().all(|c| !c.freqs.spilled()));
        assert_eq!(
            results_pool.try_grow_calls(),
            1,
            "finalization must reserve only the outer Vec<DocCandidate> once"
        );
        assert_eq!(
            results.size(),
            candidates.capacity() * std::mem::size_of::<DocCandidate<u64>>()
        );
        drop(candidates);
        drop(results);
        assert_eq!(scratch_pool.reserved(), 0);
        assert_eq!(results_pool_dyn.reserved(), 0);
    }

    // Spilled 4-term hits preserve exact byte-for-byte accounting.
    let pool: Arc<dyn MemoryPool> = Arc::new(PeakTrackingPool::new(16 * 1024 * 1024));
    let mem = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = mem.reservation();
    let mut collector =
        TopKCollector::new_with_search_after(usize::MAX, 0, None, &[], Some(&mem), Some(&results));
    for doc in 0..NUM_DOCS {
        assert!(collector.insert(
            ScoredDoc::new(doc as u64, (doc + 1) as f32),
            4,
            doc as u64,
            (0..4u32).map(|term| (term, 1)),
        )?);
    }
    let expected_freq_bytes = NUM_DOCS * 4 * std::mem::size_of::<(u32, u32)>();
    assert_eq!(results.size(), expected_freq_bytes);
    let candidates = collector.into_candidates(|key| key)?;
    assert!(candidates.iter().all(|c| c.freqs.spilled()));
    let expected_outer = candidates.capacity() * std::mem::size_of::<DocCandidate<u64>>();
    assert_eq!(results.size(), expected_freq_bytes + expected_outer);
    drop(candidates);
    drop(results);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn uncharged_exact_size_non_power_of_two_width_is_preserved() -> Result<()> {
    // 5-pair exact-size iterator (matching bulk_conjunction.rs) must allocate
    // exact capacity 5 rather than rounding up to 8 in both push and replace.
    let mut collector = TopKCollector::new(2, 2);
    assert!(collector.insert(ScoredDoc::new(0, 1.0), 2, 0, (0..2u32).map(|t| (t, 1)))?);
    assert!(collector.insert(ScoredDoc::new(1, 2.0), 5, 1, (0..5u32).map(|t| (t, 1)))?);
    // Replace slot 0 (inline, score 1.0) with a 5-pair exact-size iterator.
    assert!(collector.insert(ScoredDoc::new(2, 3.0), 5, 2, (0..5u32).map(|t| (t, 2)))?);
    let mut candidates = collector.into_candidates(|key| key)?;
    candidates.sort_unstable_by_key(|c| c.document);
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].document, 1);
    assert_eq!(candidates[0].freqs.len(), 5);
    assert_eq!(candidates[0].freqs.capacity(), 5);
    assert_eq!(candidates[1].document, 2);
    assert_eq!(candidates[1].freqs.len(), 5);
    assert_eq!(candidates[1].freqs.capacity(), 5);

    // Inline 2-pair hit stays unspilled.
    let mut inline_col = TopKCollector::new(1, 1);
    assert!(inline_col.insert(ScoredDoc::new(10, 1.0), 2, 10, (0..2u32).map(|t| (t, 1)))?);
    let inline_cands = inline_col.into_candidates(|key| key)?;
    assert!(!inline_cands[0].freqs.spilled());
    Ok(())
}

#[test]
fn borrowed_reservation_rollback_on_insert_errors() -> Result<()> {
    let coordinates = [UInt32Array::from_iter_values(0..16u32)];

    for pre_balance in [0usize, 128usize] {
        // (a) Ordinary insert: coordinate reservation OOM leaves borrowed `results` untouched.
        // Calibrate pool so `pre_balance + reserve_heap` succeeds, then `fill_doc_coordinates`
        // (which needs 4 * size_of::<u32>() = 16 B) is refused.
        let heap_initial_bytes = {
            let probe_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
            let probe_mem = FtsSearchMemory::for_pool(&probe_pool).unwrap();
            let probe_res = probe_mem.reservation();
            let mut probe = TopKCollector::new_with_search_after(
                4,
                0,
                None,
                &[],
                Some(&probe_mem),
                Some(&probe_res),
            );
            probe.insert(ScoredDoc::new(0, 1.0), 1, 0, std::iter::once((0, 1)))?;
            let reserved_after_heap_and_slots = probe_pool.reserved();
            drop(probe);
            drop(probe_res);
            // `reserve_heap` runs before `fill_doc_coordinates`, which runs before
            // `reserve_vec(&mut self.slots, 1, ...)`. Subtract the 4-slot outer Vec
            // (4 * size_of::<CandidateFreqs>() = 96 B) to get exact heap-only bytes.
            reserved_after_heap_and_slots - 4 * std::mem::size_of::<CandidateFreqs>()
        };

        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(pre_balance + heap_initial_bytes + 8));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = mem.reservation();
        if pre_balance > 0 {
            results.try_grow(pre_balance).unwrap();
        }
        let mut collector = TopKCollector::new_with_search_after(
            4,
            0,
            None,
            &coordinates,
            Some(&mem),
            Some(&results),
        );
        let err = collector
            .insert(ScoredDoc::new(0, 1.0), 4, 0, (0..4u32).map(|t| (t, 1)))
            .expect_err("coordinate reservation must fail under calibrated budget");
        assert!(FtsSearchMemory::is_budget_error(&err));
        drop(collector);
        assert_eq!(
            results.size(),
            pre_balance,
            "ordinary coordinate OOM must preserve exact pre_balance={pre_balance}"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);

        // (b) `insert_deferred_tie` Case 0: coordinate reservation OOM leaves `results` untouched.
        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(pre_balance + heap_initial_bytes + 8));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = mem.reservation();
        if pre_balance > 0 {
            results.try_grow(pre_balance).unwrap();
        }
        let mut collector = TopKCollector::new_with_options(
            4,
            0,
            None,
            Some(DeferredTieConfig::new(1.0)),
            &coordinates,
            Some(&mem),
            Some(&results),
        );
        let err = collector
            .insert(ScoredDoc::new(0, 1.0), 4, 0, (0..4u32).map(|t| (t, 1)))
            .expect_err("deferred-tie Case 0 coordinate reservation must fail");
        assert!(FtsSearchMemory::is_budget_error(&err));
        drop(collector);
        assert_eq!(
            results.size(),
            pre_balance,
            "deferred-tie Case 0 coordinate OOM must preserve exact pre_balance={pre_balance}"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);

        // (c) Ordinary push mid-fill 5-term OOM: first 4 terms spill (32 B), 5th term
        // needs +32 B (cap 4 -> 8) and fails; partial 32 B must be rolled back.
        let outer_slots_initial = 4 * std::mem::size_of::<CandidateFreqs>();
        let push_budget = pre_balance + heap_initial_bytes + outer_slots_initial + 32;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(push_budget));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = mem.reservation();
        if pre_balance > 0 {
            results.try_grow(pre_balance).unwrap();
        }
        let mut collector =
            TopKCollector::new_with_search_after(4, 0, None, &[], Some(&mem), Some(&results));
        let err = collector
            .insert(ScoredDoc::new(0, 1.0), 5, 0, (0..5u32).map(|t| (t, 1)))
            .expect_err("5th pair growth 4->8 must fail under calibrated budget");
        assert!(FtsSearchMemory::is_budget_error(&err));
        drop(collector);
        assert_eq!(
            results.size(),
            pre_balance,
            "mid-fill push OOM must roll back partial 32 B spill (pre_balance={pre_balance})"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);

        // (d) Ordinary replace mid-fill OOM:
        // Case d1: replacing an inline slot with 5 terms failing on 4->8 leaves exact pre_balance.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(push_budget));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = mem.reservation();
        if pre_balance > 0 {
            results.try_grow(pre_balance).unwrap();
        }
        let mut collector =
            TopKCollector::new_with_search_after(1, 0, None, &[], Some(&mem), Some(&results));
        assert!(collector.insert(ScoredDoc::new(0, 1.0), 1, 0, std::iter::once((0, 1)))?);
        assert_eq!(results.size(), pre_balance);
        let err = collector
            .insert(ScoredDoc::new(1, 2.0), 5, 1, (0..5u32).map(|t| (t, 1)))
            .expect_err("replace 5th pair growth 4->8 must fail");
        assert!(FtsSearchMemory::is_budget_error(&err));
        drop(collector);
        assert_eq!(
            results.size(),
            pre_balance,
            "replace mid-fill OOM on inline slot must preserve pre_balance={pre_balance}"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);

        // Case d2: replacing an already-spilled 4-term slot (32 B) with 5 terms failing on
        // 4->8 releases the dead slot's 32 B so `results.size()` matches remaining live slots.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(push_budget));
        let mem = FtsSearchMemory::for_pool(&pool).unwrap();
        let results = mem.reservation();
        if pre_balance > 0 {
            results.try_grow(pre_balance).unwrap();
        }
        let mut collector =
            TopKCollector::new_with_search_after(1, 0, None, &[], Some(&mem), Some(&results));
        assert!(collector.insert(ScoredDoc::new(0, 1.0), 4, 0, (0..4u32).map(|t| (t, 1)))?);
        assert_eq!(results.size(), pre_balance + 32);
        let err = collector
            .insert(ScoredDoc::new(1, 2.0), 5, 1, (0..5u32).map(|t| (t, 1)))
            .expect_err("replace 5th pair growth 4->8 must fail on spilled slot");
        assert!(FtsSearchMemory::is_budget_error(&err));
        drop(collector);
        assert_eq!(
            results.size(),
            pre_balance,
            "replace mid-fill OOM on spilled slot must leave only remaining live slots"
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn shared_pool_concurrent_unbounded_collectors_exact_parity() -> Result<()> {
    // 4 unbounded collectors, each collecting 4,096 four-term hits, sharing a
    // tight pool sized analytically from baseline `Vec<(u32, u32)>` / heap /
    // slot / candidate formulas (independent of probing the implementation).
    use super::super::collector::HEAP_CANDIDATE_SIZE;
    use crate::scalar::inverted::index::tests::PeakTrackingPool;

    const N: usize = 4096;
    const PEERS: usize = 4;

    // Exact baseline capacity for N = 4096 (power-of-two doubling from 4 -> 4096):
    // heap + outer slots Vec<Vec<(u32, u32)>> + N * 4-term Vec<(u32, u32)> heap buffers.
    let baseline_heap_bytes = N * HEAP_CANDIDATE_SIZE;
    let baseline_slots_bytes = N * std::mem::size_of::<Vec<(u32, u32)>>();
    let baseline_freq_bytes = N * 4 * std::mem::size_of::<(u32, u32)>();
    let single_baseline_bytes = baseline_heap_bytes + baseline_slots_bytes + baseline_freq_bytes;
    let final_candidates_bytes = N * std::mem::size_of::<DocCandidate<u64>>();
    let exact_pool_limit = PEERS * single_baseline_bytes + final_candidates_bytes;

    let pool = Arc::new(PeakTrackingPool::new(exact_pool_limit));
    let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
    let mem = FtsSearchMemory::for_pool(&pool_dyn).unwrap();
    let mut reservations = Vec::with_capacity(PEERS);
    for _ in 0..PEERS {
        reservations.push(mem.reservation());
    }
    let mut collectors: Vec<TopKCollector<'_>> = reservations
        .iter()
        .map(|res| {
            TopKCollector::new_with_search_after(usize::MAX, 0, None, &[], Some(&mem), Some(res))
        })
        .collect();

    for doc in 0..N {
        for collector in &mut collectors {
            assert!(collector.insert(
                ScoredDoc::new(doc as u64, (doc + 1) as f32),
                4,
                doc as u64,
                (0..4u32).map(|t| (t, 1)),
            )?);
        }
    }
    assert_eq!(pool_dyn.reserved(), PEERS * single_baseline_bytes);

    // Every collector finalizes sequentially at the exact analytical baseline
    // peak without premature OOM.
    let mut outputs = Vec::with_capacity(PEERS);
    for collector in collectors {
        let cands = collector.into_candidates(|key| key)?;
        assert_eq!(cands.len(), N);
        outputs.push(cands);
    }
    assert_eq!(pool.peak(), exact_pool_limit);
    drop(outputs);
    drop(reservations);
    assert_eq!(pool_dyn.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_tie_sidecar_inline_and_spilled_normalization_and_exact_drain() -> Result<()> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let mem = FtsSearchMemory::for_pool(&pool).unwrap();
    let results = mem.reservation();
    let mut collector = TopKCollector::new_with_options(
        2,
        0,
        None,
        Some(DeferredTieConfig {
            boost: 1.0,
            max_entries: 64,
            max_bytes: 1024 * 1024,
        }),
        &[],
        Some(&mem),
        Some(&results),
    );

    // Fill heap with two 4-term spilled slots at score 2.0 (2 * 32 B = 64 B).
    assert!(collector.insert(ScoredDoc::new(0, 2.0), 4, 0, (0..4u32).map(|t| (t, 1)))?);
    assert!(collector.insert(ScoredDoc::new(1, 2.0), 4, 1, (0..4u32).map(|t| (t, 1)))?);
    assert_eq!(results.size(), 64);
    let baseline_sidecar_bytes = collector.sidecar_current_bytes_for_test();

    // Admit one inline 2-term tie (0 freq heap bytes) and one spilled 4-term tie (32 B).
    assert!(!collector.insert(ScoredDoc::new(2, 2.0), 2, 2, (0..2u32).map(|t| (t, 1)))?);
    assert_eq!(results.size(), 64);
    assert!(!collector.insert(ScoredDoc::new(3, 2.0), 4, 3, (0..4u32).map(|t| (t, 1)))?);
    assert_eq!(results.size(), 96);

    // Advance k-th tier with two 1-term hits:
    // - Hit 4 (5.0): Case 3b (`new_kth` still 2.0 -> returns `Ok(false)`, retains evicted 4-term
    //   slot in sidecar and admits inline 1-term winner -> 96 B still live).
    // - Hit 5 (6.0): Case 3a (`new_kth` advances to 5.0 -> returns `Ok(true)`, drains sidecar and
    //   normalizes recycled 4-term spilled slot down to inline -> 0 B!).
    assert!(!collector.insert(ScoredDoc::new(4, 5.0), 1, 4, std::iter::once((0, 1)))?);
    assert_eq!(results.size(), 96);
    assert!(collector.insert(ScoredDoc::new(5, 6.0), 1, 5, std::iter::once((0, 1)))?);
    assert_eq!(
        results.size(),
        0,
        "Case 3a normalization down to inline must release all spilled slot bytes"
    );
    assert_eq!(
        collector.sidecar_current_bytes_for_test(),
        baseline_sidecar_bytes
    );

    let (cands, summary) = collector.into_candidates_with_summary(|key| key)?;
    assert_eq!(cands.len(), 2);
    assert!(cands.iter().all(|c| !c.freqs.spilled()));
    assert_eq!(summary.unwrap().overflow, None);
    drop(cands);
    drop(results);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
