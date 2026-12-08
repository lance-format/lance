// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::query::{FtsSearchAfter, normalize_fts_score};

fn score_candidate(candidate: &DocCandidate<u64>, scorer: &dyn Scorer) -> f32 {
    let mut freqs = candidate.freqs.clone();
    freqs.sort_unstable_by_key(|(term_idx, _)| *term_idx);
    normalize_fts_score(freqs.iter().fold(0.0_f32, |acc, (_, freq)| {
        acc + scorer.doc_weight(*freq, candidate.doc_length)
    }))
}

#[test]
fn test_fts_search_after_negative_zero_and_ordering() {
    let cursor = FtsSearchAfter::new(-0.0_f32, 10);
    assert_eq!(cursor.score_bits, 0.0_f32.to_bits());
    assert!(!cursor.accepts(-0.0_f32, 10));
    assert!(!cursor.accepts(0.0_f32, 10));
    assert!(!cursor.accepts(0.0_f32, 9));
    assert!(cursor.accepts(-0.0_f32, 11));
    assert!(cursor.accepts(0.0_f32, 11));
    assert!(cursor.accepts(-0.5_f32, 0));
    assert!(!cursor.accepts(0.5_f32, u64::MAX));
}

#[rstest]
#[case(Operator::Or)]
#[case(Operator::And)]
fn test_search_after_500_way_tie_across_blocks(#[case] operator: Operator) -> Result<()> {
    const NUM_DOCS: usize = 500;
    const PAGE_SIZE: usize = 7;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs = vec![1u32; NUM_DOCS];
    let doc_lengths = vec![5u32; NUM_DOCS];

    let posting_a = generate_impact_posting_list_with_freqs(
        doc_ids.clone(),
        freqs.clone(),
        doc_lengths.clone(),
    );
    let posting_b = generate_impact_posting_list_with_freqs(doc_ids, freqs, doc_lengths);

    // Scramble `doc_id -> row_addr` non-monotonically so later posting entries
    // have smaller `_rowaddr`s than earlier ones (mimicking fragment reuse).
    let row_addrs: Vec<u64> = (0..NUM_DOCS)
        .map(|i| {
            let frag = ((NUM_DOCS - 1 - i) % 13) as u64;
            let off = ((i * 37) % NUM_DOCS) as u64;
            (frag << 32) | off
        })
        .collect();
    let mut docs = DocSet::default();
    for &addr in &row_addrs {
        docs.append(addr, 5);
    }

    let params = FtsSearchParams::new().with_limit(Some(PAGE_SIZE));
    let mut after: Option<FtsSearchAfter> = None;
    let mut collected: Vec<(u64, f32)> = Vec::new();
    let mut pages = 0usize;

    loop {
        let postings = vec![
            PostingIterator::with_query_weight(
                "alpha".to_owned(),
                0,
                0,
                1.0,
                posting_a.clone(),
                NUM_DOCS,
            ),
            PostingIterator::with_query_weight(
                "beta".to_owned(),
                1,
                1,
                1.0,
                posting_b.clone(),
                NUM_DOCS,
            ),
        ];
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(operator, postings.into_iter(), &docs, UnitScorer)
            .with_search_after(SearchAfterConfig {
                after,
                resolve_row_addr: &resolver,
            });
        let hits = wand.search(&params, &NoOpMetricsCollector)?;
        if hits.is_empty() {
            break;
        }
        let mut scored: Vec<(u64, f32)> = hits
            .iter()
            .map(|hit| (hit.document, score_candidate(hit, &UnitScorer)))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pages += 1;
        assert!(scored.len() <= PAGE_SIZE);
        collected.extend(scored.iter().copied());
        if scored.len() < PAGE_SIZE {
            break;
        }
        let &(last_doc, last_score) = scored.last().unwrap();
        after = Some(FtsSearchAfter::new(last_score, last_doc));
    }

    assert_eq!(pages, NUM_DOCS.div_ceil(PAGE_SIZE));
    assert_eq!(collected.len(), NUM_DOCS);

    // Every doc has identical score = 2.0, so the exact oracle is sorted by `_rowaddr ASC`.
    let mut expected: Vec<(u64, f32)> = row_addrs.into_iter().map(|addr| (addr, 2.0)).collect();
    expected.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    assert_eq!(collected, expected);
    Ok(())
}

#[rstest]
#[case(Operator::Or)]
#[case(Operator::And)]
fn test_search_after_evicted_tie_3_posting_counterexample(
    #[case] operator: Operator,
) -> Result<()> {
    // 3 postings across 400 docs spanning 4 blocks with varied frequencies,
    // repeated tied score plateaus, and non-monotonic `doc_id -> row_addr` mapping.
    const NUM_DOCS: usize = 400;
    const PAGE_SIZE: usize = 3;

    let mut ids_a = Vec::new();
    let mut freqs_a = Vec::new();
    let mut lens_a = Vec::new();
    let mut ids_b = Vec::new();
    let mut freqs_b = Vec::new();
    let mut lens_b = Vec::new();
    let mut ids_c = Vec::new();
    let mut freqs_c = Vec::new();
    let mut lens_c = Vec::new();

    // Reverse row_addr order relative to posting doc_id order so every tie group's
    // winning (lowest) `_rowaddr` sits at the END of the posting block.
    let row_addrs: Vec<u64> = (0..NUM_DOCS).map(|i| (NUM_DOCS - i) as u64).collect();
    let mut docs = DocSet::default();
    let mut oracle: Vec<(u64, f32)> = Vec::new();

    for (i, &row_addr) in row_addrs.iter().enumerate() {
        let len = 4u32 + (i % 3) as u32;
        docs.append(row_addr, len);
        let in_a = operator == Operator::And || i % 2 == 0 || i % 5 == 0;
        let in_b = operator == Operator::And || i % 3 == 0 || i % 5 == 0;
        let in_c = operator == Operator::And || i % 4 == 0 || i % 5 == 0;

        let mut score = 0.0_f32;
        if in_a {
            let f = 1u32 + (i % 3) as u32;
            ids_a.push(i as u32);
            freqs_a.push(f);
            lens_a.push(len);
            score += bm25_doc_weight_with_norm(f, 0.3 + len as f32 * 0.1);
        }
        if in_b {
            let f = 1u32 + ((i + 1) % 3) as u32;
            ids_b.push(i as u32);
            freqs_b.push(f);
            lens_b.push(len);
            score += bm25_doc_weight_with_norm(f, 0.3 + len as f32 * 0.1);
        }
        if in_c {
            let f = 1u32 + ((i + 2) % 3) as u32;
            ids_c.push(i as u32);
            freqs_c.push(f);
            lens_c.push(len);
            score += bm25_doc_weight_with_norm(f, 0.3 + len as f32 * 0.1);
        }
        if in_a || in_b || in_c {
            oracle.push((row_addr, normalize_fts_score(score)));
        }
    }
    oracle.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p_a = generate_impact_posting_list_with_freqs(ids_a, freqs_a, lens_a);
    let p_b = generate_impact_posting_list_with_freqs(ids_b, freqs_b, lens_b);
    let p_c = generate_impact_posting_list_with_freqs(ids_c, freqs_c, lens_c);

    let params = FtsSearchParams::new().with_limit(Some(PAGE_SIZE));
    let mut after: Option<FtsSearchAfter> = None;
    let mut collected: Vec<(u64, f32)> = Vec::new();

    loop {
        let postings = vec![
            PostingIterator::with_query_weight("a".to_owned(), 0, 0, 1.0, p_a.clone(), NUM_DOCS),
            PostingIterator::with_query_weight("b".to_owned(), 1, 1, 1.0, p_b.clone(), NUM_DOCS),
            PostingIterator::with_query_weight("c".to_owned(), 2, 2, 1.0, p_c.clone(), NUM_DOCS),
        ];
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(operator, postings.into_iter(), &docs, VariedBm25ShapeScorer)
            .with_search_after(SearchAfterConfig {
                after,
                resolve_row_addr: &resolver,
            });
        let hits = wand.search(&params, &NoOpMetricsCollector)?;
        if hits.is_empty() {
            break;
        }
        let mut scored: Vec<(u64, f32)> = hits
            .iter()
            .map(|hit| (hit.document, score_candidate(hit, &VariedBm25ShapeScorer)))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        collected.extend(scored.iter().copied());
        if scored.len() < PAGE_SIZE {
            break;
        }
        let &(last_doc, last_score) = scored.last().unwrap();
        after = Some(FtsSearchAfter::new(last_score, last_doc));
    }

    assert_eq!(collected, oracle);
    Ok(())
}

#[rstest]
#[case(0)]
#[case(1)]
fn test_search_after_phrase_ties_across_blocks(#[case] slop: u32) -> Result<()> {
    const NUM_DOCS: usize = 300;
    const PAGE_SIZE: usize = 5;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let pos_a: Vec<Vec<u32>> = (0..NUM_DOCS).map(|_| vec![0]).collect();
    // Half of docs match with slop 0 (pos 1), the other half match only with slop >= 1 (pos 2).
    let pos_b: Vec<Vec<u32>> = (0..NUM_DOCS)
        .map(|i| if i % 2 == 0 { vec![1] } else { vec![2] })
        .collect();

    let posting_a = generate_posting_list_with_positions(doc_ids.clone(), pos_a, 1.0, true);
    let posting_b = generate_posting_list_with_positions(doc_ids, pos_b, 1.0, true);

    let row_addrs: Vec<u64> = (0..NUM_DOCS)
        .map(|i| ((NUM_DOCS - i) as u64) * 10)
        .collect();
    let mut docs = DocSet::default();
    for &addr in &row_addrs {
        docs.append(addr, 4);
    }

    let params = FtsSearchParams::new()
        .with_limit(Some(PAGE_SIZE))
        .with_phrase_slop(Some(slop));
    let mut after: Option<FtsSearchAfter> = None;
    let mut collected: Vec<(u64, f32)> = Vec::new();

    loop {
        let postings = vec![
            PostingIterator::with_query_weight(
                "quick".to_owned(),
                0,
                0,
                1.0,
                posting_a.clone(),
                NUM_DOCS,
            ),
            PostingIterator::with_query_weight(
                "brown".to_owned(),
                1,
                1,
                1.0,
                posting_b.clone(),
                NUM_DOCS,
            ),
        ];
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_search_after(SearchAfterConfig {
                after,
                resolve_row_addr: &resolver,
            });
        let hits = wand.search(&params, &NoOpMetricsCollector)?;
        if hits.is_empty() {
            break;
        }
        let mut scored: Vec<(u64, f32)> = hits
            .iter()
            .map(|hit| (hit.document, score_candidate(hit, &UnitScorer)))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        collected.extend(scored.iter().copied());
        if scored.len() < PAGE_SIZE {
            break;
        }
        let &(last_doc, last_score) = scored.last().unwrap();
        after = Some(FtsSearchAfter::new(last_score, last_doc));
    }

    let mut expected: Vec<(u64, f32)> = (0..NUM_DOCS)
        .filter(|i| slop >= 1 || i % 2 == 0)
        .map(|i| (row_addrs[i], 2.0))
        .collect();
    expected.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    assert_eq!(collected, expected);
    Ok(())
}
