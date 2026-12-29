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
                boost: 1.0,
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
                boost: 1.0,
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
                boost: 1.0,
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

#[test]
fn test_search_after_maxscore_two_term_f64_vs_f32_rounding_counterexample() -> Result<()> {
    // Gate 2 R1 Finding 1: 1,024 equal-length documents, term DFs 768 and 389.
    // With unit doc weights, f64 sum of the two IDFs is 1.255591332912445 while
    // f32 addition rounds UP to 1.2555913925170898. Without outward f32 rounding
    // of MaxScore's prefix bound, MaxScore skips later blocks holding equal-score
    // winners with smaller `_rowaddr`s.
    use crate::scalar::inverted::scorer::idf;

    const NUM_DOCS: usize = 1024;
    const PAGE_SIZE: usize = 3;

    let w_a = idf(768, NUM_DOCS);
    let w_b = idf(389, NUM_DOCS);
    let f64_sum = f64::from(w_a) + f64::from(w_b);
    let f32_sum = w_a + w_b;
    assert!(
        f64_sum < f64::from(f32_sum),
        "counterexample requires f64_sum ({f64_sum}) < f32_sum ({f32_sum})"
    );

    // Every doc appears in both postings (equal length 1, freq 1), across 8
    // compressed impact blocks; reverse `_rowaddr` so the true winner (smallest
    // `_rowaddr`) lives in the LAST compressed block.
    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs = vec![1u32; NUM_DOCS];
    let lengths = vec![1u32; NUM_DOCS];
    let list_a =
        generate_impact_posting_list_with_freqs(doc_ids.clone(), freqs.clone(), lengths.clone());
    let list_b = generate_impact_posting_list_with_freqs(doc_ids, freqs, lengths);

    let row_addrs: Vec<u64> = (0..NUM_DOCS).map(|i| (NUM_DOCS - i) as u64).collect();
    let mut docs = DocSet::default();
    for &addr in &row_addrs {
        docs.append(addr, 1);
    }

    struct FixedWeightUnitScorer {
        w_a: f32,
        w_b: f32,
    }
    impl Scorer for FixedWeightUnitScorer {
        fn query_weight(&self, token: &str) -> f32 {
            if token == "a" { self.w_a } else { self.w_b }
        }
        fn doc_weight(&self, _freq: u32, _doc_tokens: u32) -> f32 {
            1.0
        }
        fn doc_weight_upper_bound(&self) -> Option<f32> {
            Some(1.0)
        }
    }

    let scorer = FixedWeightUnitScorer { w_a, w_b };
    let params = FtsSearchParams::new().with_limit(Some(PAGE_SIZE));
    let mut after: Option<FtsSearchAfter> = None;
    let mut collected: Vec<(u64, f32)> = Vec::new();

    loop {
        let postings = vec![
            PostingIterator::with_query_weight("a".to_owned(), 0, 0, w_a, list_a.clone(), NUM_DOCS),
            PostingIterator::with_query_weight("b".to_owned(), 1, 1, w_b, list_b.clone(), NUM_DOCS),
        ];
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(
            Operator::Or,
            postings.into_iter(),
            &docs,
            FixedWeightUnitScorer { w_a, w_b },
        )
        .with_search_after(SearchAfterConfig {
            after,
            resolve_row_addr: &resolver,
            boost: 1.0,
        });
        let hits = wand.search(&params, &NoOpMetricsCollector)?;
        if hits.is_empty() {
            break;
        }
        let mut scored: Vec<(u64, f32)> = hits
            .iter()
            .map(|hit| {
                let mut freqs = hit.freqs.clone();
                freqs.sort_unstable_by_key(|(term_idx, _)| *term_idx);
                let s = freqs.iter().fold(0.0_f32, |acc, (term_idx, freq)| {
                    let qw = if *term_idx == 0 {
                        scorer.w_a
                    } else {
                        scorer.w_b
                    };
                    acc + qw * scorer.doc_weight(*freq, hit.doc_length)
                });
                (hit.document, normalize_fts_score(s))
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        collected.extend(scored.iter().copied());
        if scored.len() < PAGE_SIZE {
            break;
        }
        let &(last_doc, last_score) = scored.last().unwrap();
        after = Some(FtsSearchAfter::new(last_score, last_doc));
    }

    let mut expected: Vec<(u64, f32)> = row_addrs
        .into_iter()
        .map(|addr| (addr, normalize_fts_score(f32_sum)))
        .collect();
    expected.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    assert_eq!(collected, expected);
    Ok(())
}

#[test]
fn test_zero_score_single_term_maxscore_parity_between_ordinary_and_search_after() -> Result<()> {
    // Gate 2 R1 Finding 8: a term present in all 10M docs has `idf == 0.0_f32`.
    // Both ordinary MaxScore and search-after MaxScore must agree on admitting
    // valid zero-score matches when the heap is not yet full.
    use crate::scalar::inverted::scorer::idf;

    let zero_idf = idf(10_000_000, 10_000_000);
    assert_eq!(zero_idf, 0.0_f32);

    const NUM_DOCS: usize = 256;
    const PAGE_SIZE: usize = 16;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs = vec![1u32; NUM_DOCS];
    let lengths = vec![2u32; NUM_DOCS];
    let list = generate_impact_posting_list_with_freqs(doc_ids, freqs, lengths);

    let row_addrs: Vec<u64> = (0..NUM_DOCS).map(|i| (NUM_DOCS - i) as u64).collect();
    let mut docs = DocSet::default();
    for &addr in &row_addrs {
        docs.append(addr, 2);
    }

    struct ZeroIdfScorer;
    impl Scorer for ZeroIdfScorer {
        fn query_weight(&self, _token: &str) -> f32 {
            0.0
        }
        fn doc_weight(&self, _freq: u32, _doc_tokens: u32) -> f32 {
            1.0
        }
        fn doc_weight_upper_bound(&self) -> Option<f32> {
            Some(1.0)
        }
    }

    let mut expected = row_addrs.clone();
    expected.sort_unstable();

    // 1 & 2. Verify BOTH MaxScore and Classic WAND (`LANCE_FTS_MAXSCORE=0`)
    // admit every zero-score match for ordinary search AND paginated search-after.
    for use_maxscore in [true, false] {
        let ordinary_posting = PostingIterator::with_query_weight(
            "common".to_owned(),
            0,
            0,
            zero_idf,
            list.clone(),
            NUM_DOCS,
        );
        let mut ordinary_wand = Wand::new(
            Operator::Or,
            std::iter::once(ordinary_posting),
            &docs,
            ZeroIdfScorer,
        )
        .with_use_maxscore(use_maxscore);
        let ordinary_hits = ordinary_wand.search(
            &FtsSearchParams::new().with_limit(Some(NUM_DOCS)),
            &NoOpMetricsCollector,
        )?;
        assert_eq!(
            ordinary_hits.len(),
            NUM_DOCS,
            "ordinary zero-score search dropped matches with use_maxscore={use_maxscore}"
        );

        let params = FtsSearchParams::new().with_limit(Some(PAGE_SIZE));
        let mut after: Option<FtsSearchAfter> = None;
        let mut paged: Vec<u64> = Vec::new();
        loop {
            let posting = PostingIterator::with_query_weight(
                "common".to_owned(),
                0,
                0,
                zero_idf,
                list.clone(),
                NUM_DOCS,
            );
            let resolver = |key: u64| Ok(Some(key));
            let mut wand = Wand::new(Operator::Or, std::iter::once(posting), &docs, ZeroIdfScorer)
                .with_use_maxscore(use_maxscore)
                .with_search_after(SearchAfterConfig {
                    after,
                    resolve_row_addr: &resolver,
                    boost: 1.0,
                });
            let hits = wand.search(&params, &NoOpMetricsCollector)?;
            if hits.is_empty() {
                break;
            }
            let mut page_addrs: Vec<u64> = hits.into_iter().map(|h| h.document).collect();
            page_addrs.sort_unstable();
            paged.extend_from_slice(&page_addrs);
            if page_addrs.len() < PAGE_SIZE {
                break;
            }
            after = Some(FtsSearchAfter::new(0.0, *page_addrs.last().unwrap()));
        }
        assert_eq!(
            paged, expected,
            "paginated zero-score search diverged with use_maxscore={use_maxscore}"
        );
    }

    // 3. Sparse-prefilter OR (`flat_search`, runs before MaxScore selection when
    // <= 10% of documents are selected) must also admit all selected zero-score docs.
    struct SparsePrefilterDocs<'a> {
        inner: &'a DocSet,
        selected: Vec<(u64, u64)>,
    }
    impl WandDocuments for SparsePrefilterDocs<'_> {
        type Candidate = u64;

        fn len(&self) -> usize {
            self.inner.len()
        }

        fn doc_length(&self, doc: &DocInfo) -> u32 {
            self.inner.doc_length(doc)
        }

        fn scoring_norms(&self) -> Option<&[u8]> {
            self.inner.scoring_norms()
        }

        fn scoring_num_tokens(&self, doc_id: u32) -> u32 {
            self.inner.scoring_num_tokens(doc_id)
        }

        fn document_key(&self, doc: &DocInfo) -> Option<u64> {
            self.inner.document_key(doc)
        }

        fn document_key_for_doc_id(&self, doc_id: u32) -> Option<u64> {
            self.inner.document_key_for_doc_id(doc_id)
        }

        fn candidate_from_key(&self, key: u64) -> Self::Candidate {
            key
        }

        fn flat_documents(&self) -> Option<FlatDocuments<'_>> {
            Some((self.selected.len(), Box::new(self.selected.iter().copied())))
        }

        fn flat_doc_length(&self, doc_id: u64, document_key: u64, compressed: bool) -> u32 {
            self.inner.flat_doc_length(doc_id, document_key, compressed)
        }
    }

    let selected: Vec<(u64, u64)> = (0..12usize)
        .map(|i| {
            let doc_id = (i * 19) as u64;
            (doc_id, row_addrs[doc_id as usize])
        })
        .collect();
    let sparse_docs = SparsePrefilterDocs {
        inner: &docs,
        selected: selected.clone(),
    };
    let mut expected_sparse: Vec<u64> = selected.iter().map(|(_, addr)| *addr).collect();
    expected_sparse.sort_unstable();

    let ordinary_sparse_posting = PostingIterator::with_query_weight(
        "common".to_owned(),
        0,
        0,
        zero_idf,
        list.clone(),
        NUM_DOCS,
    );
    let mut ordinary_sparse_wand = Wand::new(
        Operator::Or,
        std::iter::once(ordinary_sparse_posting),
        &sparse_docs,
        ZeroIdfScorer,
    );
    let ordinary_sparse_hits = ordinary_sparse_wand.search(
        &FtsSearchParams::new().with_limit(Some(selected.len())),
        &NoOpMetricsCollector,
    )?;
    let mut ordinary_sparse_addrs: Vec<u64> = ordinary_sparse_hits
        .into_iter()
        .map(|h| h.document)
        .collect();
    ordinary_sparse_addrs.sort_unstable();
    assert_eq!(ordinary_sparse_addrs, expected_sparse);

    let sparse_page_size = 5;
    let sparse_params = FtsSearchParams::new().with_limit(Some(sparse_page_size));
    let mut after: Option<FtsSearchAfter> = None;
    let mut paged_sparse: Vec<u64> = Vec::new();
    loop {
        let posting = PostingIterator::with_query_weight(
            "common".to_owned(),
            0,
            0,
            zero_idf,
            list.clone(),
            NUM_DOCS,
        );
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(
            Operator::Or,
            std::iter::once(posting),
            &sparse_docs,
            ZeroIdfScorer,
        )
        .with_search_after(SearchAfterConfig {
            after,
            resolve_row_addr: &resolver,
            boost: 1.0,
        });
        let hits = wand.search(&sparse_params, &NoOpMetricsCollector)?;
        if hits.is_empty() {
            break;
        }
        let mut page_addrs: Vec<u64> = hits.into_iter().map(|h| h.document).collect();
        page_addrs.sort_unstable();
        paged_sparse.extend_from_slice(&page_addrs);
        if page_addrs.len() < sparse_page_size {
            break;
        }
        after = Some(FtsSearchAfter::new(0.0, *page_addrs.last().unwrap()));
    }
    assert_eq!(paged_sparse, expected_sparse);
    Ok(())
}

#[rstest]
#[case(2.5_f32)]
#[case(0.37_f32)]
fn test_search_after_boosted_collector_peak_bounded_and_exact(#[case] boost: f32) -> Result<()> {
    // Gate 2 R5 Finding 4: positive-boost search-after keeps TopKCollector
    // strictly bounded at O(limit) even across 512 identical-score ties with
    // reversed `_rowaddr` order, while producing bit-identical boosted scores.
    use crate::scalar::inverted::wand::collector::{
        last_search_after_collector_peak_len, reset_search_after_collector_peak_len,
    };

    const NUM_DOCS: usize = 512;
    const PAGE_SIZE: usize = 2;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs: Vec<u32> = (0..NUM_DOCS).map(|i| if i < 400 { 1 } else { 2 }).collect();
    let doc_lengths: Vec<u32> = vec![5u32; NUM_DOCS];

    let posting = generate_impact_posting_list_with_freqs(doc_ids, freqs.clone(), doc_lengths);
    let row_addrs: Vec<u64> = (0..NUM_DOCS).map(|i| (NUM_DOCS - i) as u64).collect();
    let mut docs = DocSet::default();
    for &addr in &row_addrs {
        docs.append(addr, 5);
    }

    let mut oracle: Vec<(u64, u32)> = row_addrs
        .iter()
        .enumerate()
        .map(|(i, &addr)| {
            let raw = VariedBm25ShapeScorer.doc_weight(freqs[i], 5);
            let boosted = normalize_fts_score(raw * boost);
            (addr, boosted.to_bits())
        })
        .collect();
    oracle.sort_unstable_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let params = FtsSearchParams::new().with_limit(Some(PAGE_SIZE));
    let mut after: Option<FtsSearchAfter> = None;
    let mut collected: Vec<(u64, u32)> = Vec::new();
    let mut pages = 0usize;

    loop {
        reset_search_after_collector_peak_len();
        let posting_iter = PostingIterator::with_query_weight(
            "common".to_owned(),
            0,
            0,
            1.0,
            posting.clone(),
            NUM_DOCS,
        );
        let resolver = |key: u64| Ok(Some(key));
        let mut wand = Wand::new(
            Operator::Or,
            std::iter::once(posting_iter),
            &docs,
            VariedBm25ShapeScorer,
        )
        .with_search_after(SearchAfterConfig {
            after,
            resolve_row_addr: &resolver,
            boost,
        });
        let hits = wand.search(&params, &NoOpMetricsCollector)?;
        assert!(
            last_search_after_collector_peak_len() <= PAGE_SIZE,
            "boosted TopKCollector peak {} exceeded PAGE_SIZE {PAGE_SIZE}",
            last_search_after_collector_peak_len()
        );
        if hits.is_empty() {
            break;
        }
        let mut scored: Vec<(u64, u32)> = hits
            .iter()
            .map(|hit| {
                let raw = score_candidate(hit, &VariedBm25ShapeScorer);
                (hit.document, normalize_fts_score(raw * boost).to_bits())
            })
            .collect();
        scored.sort_unstable_by(|a, b| {
            f32::from_bits(b.1)
                .total_cmp(&f32::from_bits(a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        pages += 1;
        assert!(scored.len() <= PAGE_SIZE);
        collected.extend(scored.iter().copied());
        if scored.len() < PAGE_SIZE {
            break;
        }
        let &(last_doc, last_score_bits) = scored.last().unwrap();
        after = Some(FtsSearchAfter::new(
            f32::from_bits(last_score_bits),
            last_doc,
        ));
    }

    assert_eq!(pages, NUM_DOCS.div_ceil(PAGE_SIZE));
    assert_eq!(collected, oracle);
    Ok(())
}

#[rstest]
#[case::or_1term(Operator::Or, 1)]
#[case::or_2term(Operator::Or, 2)]
#[case::and_2term(Operator::And, 2)]
fn test_with_search_after_monotonic_exclusive_prunes_early_while_inclusive_preserves_ties(
    #[case] operator: Operator,
    #[case] num_terms: usize,
) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const NUM_DOCS: usize = 2_560;
    const LIMIT: usize = 10;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs = vec![1u32; NUM_DOCS];
    let doc_lengths = vec![5u32; NUM_DOCS];
    let posting = generate_impact_posting_list_with_freqs(doc_ids, freqs, doc_lengths);

    let make_postings = || {
        (0..num_terms)
            .map(|t| {
                PostingIterator::with_query_weight(
                    format!("term_{t}"),
                    t as u32,
                    t as u32,
                    1.0,
                    posting.clone(),
                    NUM_DOCS,
                )
            })
            .collect::<Vec<_>>()
    };

    // 1. Monotonic partition: `monotonic_local_rank_key = true` enables
    //    `CompetitiveFloorMode::Exclusive`, proving WAND actually prunes the
    //    remaining blocks of identical-score ties instead of scoring all 2,560 docs.
    let mut mono_docs = DocSet::default();
    for i in 0..NUM_DOCS {
        mono_docs.append(1000 + i as u64, 5);
    }
    let mono_calls = AtomicUsize::new(0);
    let mono_resolver = |key: u64| {
        mono_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let params = FtsSearchParams::new().with_limit(Some(LIMIT));
    let mut wand = Wand::new(
        operator,
        make_postings().into_iter(),
        &mono_docs,
        UnitScorer,
    )
    .with_search_after_monotonic(
        SearchAfterConfig {
            after: None,
            resolve_row_addr: &mono_resolver,
            boost: 1.0,
        },
        true,
    );
    let hits = wand.search(&params, &NoOpMetricsCollector)?;
    let mut got: Vec<u64> = hits.iter().map(|h| h.document).collect();
    got.sort_unstable();
    assert_eq!(got, (1000u64..1000 + LIMIT as u64).collect::<Vec<_>>());
    let scored_monotonic = mono_calls.load(Ordering::Relaxed);
    assert!(
        scored_monotonic < NUM_DOCS / 4,
        "expected Exclusive monotonic WAND to prune tied blocks early (scored {scored_monotonic} of {NUM_DOCS})"
    );

    // 2. Non-monotonic (reversed) partition: `monotonic_local_rank_key = false`
    //    keeps `CompetitiveFloorMode::Inclusive` so late-arriving lower addresses
    //    are never pruned prematurely.
    let mut rev_docs = DocSet::default();
    for i in 0..NUM_DOCS {
        rev_docs.append((NUM_DOCS - i) as u64, 5);
    }
    let rev_calls = AtomicUsize::new(0);
    let rev_resolver = |key: u64| {
        rev_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let mut wand_rev = Wand::new(operator, make_postings().into_iter(), &rev_docs, UnitScorer)
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: None,
                resolve_row_addr: &rev_resolver,
                boost: 1.0,
            },
            false,
        );
    let rev_hits = wand_rev.search(&params, &NoOpMetricsCollector)?;
    let mut got_rev: Vec<u64> = rev_hits.iter().map(|h| h.document).collect();
    got_rev.sort_unstable();
    assert_eq!(got_rev, (1u64..=LIMIT as u64).collect::<Vec<_>>());
    assert_eq!(rev_calls.load(Ordering::Relaxed), NUM_DOCS);

    Ok(())
}

#[rstest]
#[case::or_maxscore(Operator::Or, 2, Some(true), None, None)]
#[case::or_classic(Operator::Or, 2, Some(false), None, None)]
#[case::and_bulk(Operator::And, 2, None, Some(BulkAndMode::On), None)]
#[case::and_classic(Operator::And, 2, None, Some(BulkAndMode::Off), None)]
#[case::phrase_bulk(Operator::And, 2, None, Some(BulkAndMode::On), Some(0))]
#[case::phrase_classic(Operator::And, 2, None, Some(BulkAndMode::Off), Some(0))]
fn test_search_after_cursor_tie_saturation_and_range_pruning(
    #[case] operator: Operator,
    #[case] num_terms: usize,
    #[case] use_maxscore: Option<bool>,
    #[case] bulk_and: Option<BulkAndMode>,
    #[case] phrase_slop: Option<u32>,
) -> Result<()> {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const NUM_DOCS: usize = 2_048;
    const LIMIT: usize = 8;
    const SPLIT_DOC: u64 = 1_200;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let lists: Vec<PostingList> = if phrase_slop.is_some() {
        (0..num_terms)
            .map(|t| {
                let positions: Vec<Vec<u32>> = (0..NUM_DOCS).map(|_| vec![t as u32]).collect();
                generate_posting_list_with_positions(doc_ids.clone(), positions, 1.0, true)
            })
            .collect()
    } else {
        let freqs = vec![1u32; NUM_DOCS];
        let lens = vec![5u32; NUM_DOCS];
        let list = generate_impact_posting_list_with_freqs(doc_ids, freqs, lens);
        vec![list; num_terms]
    };

    let mut docs = DocSet::default();
    for i in 0..NUM_DOCS {
        docs.append(10_000 + i as u64, 5);
    }

    let cursor_addr = 10_000 + SPLIT_DOC - 1;
    let cursor = FtsSearchAfter::new(num_terms as f32, cursor_addr);
    let params = FtsSearchParams::new()
        .with_limit(Some(LIMIT))
        .with_phrase_slop(phrase_slop);

    // 1. Phase A suffix seek: starts at SPLIT_DOC, fills LIMIT ties at cursor.score(),
    //    sets local_cursor_tier_saturated + shared atomic, and breaks in O(LIMIT).
    let shared_kth = Arc::new(AtomicU64::new(u64::MAX));
    let calls = AtomicUsize::new(0);
    let resolver = |key: u64| {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let mut postings: Vec<PostingIterator> = lists
        .iter()
        .enumerate()
        .map(|(t, list)| {
            let mut p = PostingIterator::with_query_weight(
                format!("term_{t}"),
                t as u32,
                t as u32,
                1.0,
                list.clone(),
                NUM_DOCS,
            );
            p.seek_lower_bound(SPLIT_DOC);
            p
        })
        .collect();
    // Verify PostingSeed round-trip preserves upper-bound metadata without allocating decode state.
    let seeds: Vec<PostingSeed> = postings
        .iter()
        .map(|p| p.to_seed().expect("ungrouped posting produces seed"))
        .collect();
    assert_eq!(seeds.len(), num_terms);
    for p in &mut postings {
        assert_eq!(p.current_doc_id(), Some(SPLIT_DOC));
    }

    let mut wand = Wand::new(operator, postings.into_iter(), &docs, UnitScorer)
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(cursor),
                resolve_row_addr: &resolver,
                boost: 1.0,
            },
            true,
        )
        .with_doc_id_range(SPLIT_DOC, None)
        .with_cursor_tie_pruning(shared_kth.clone(), false, Some(10_000 + SPLIT_DOC));
    if let Some(ms) = use_maxscore {
        wand = wand.with_use_maxscore(ms);
    }
    if let Some(mode) = bulk_and {
        wand = wand.with_bulk_and_mode(mode);
    }
    let hits = wand.search(&params, &NoOpMetricsCollector)?;
    let mut got: Vec<u64> = hits.iter().map(|h| h.document).collect();
    got.sort_unstable();
    let expected: Vec<u64> = (cursor_addr + 1..=cursor_addr + LIMIT as u64).collect();
    assert_eq!(got, expected);
    assert!(
        wand.local_cursor_tier_saturated(),
        "Phase A must report local_cursor_tier_saturated once LIMIT cursor ties fill the heap"
    );
    assert_eq!(
        shared_kth.load(Ordering::Acquire),
        cursor_addr + LIMIT as u64
    );
    assert!(
        calls.load(Ordering::Relaxed) <= LIMIT * 2,
        "expected O(LIMIT) evaluations after cursor-tie saturation, got {}",
        calls.load(Ordering::Relaxed)
    );

    // 2. Empty range `[0, 0)` must immediately return empty without panicking.
    let empty_postings = seeds
        .iter()
        .cloned()
        .map(|seed| seed.into_iterator(None))
        .collect::<Result<Vec<_>>>()?;
    let mut empty_wand = Wand::new(operator, empty_postings.into_iter(), &docs, UnitScorer)
        .with_doc_id_range(0, Some(0));
    if let Some(ms) = use_maxscore {
        empty_wand = empty_wand.with_use_maxscore(ms);
    }
    if let Some(mode) = bulk_and {
        empty_wand = empty_wand.with_bulk_and_mode(mode);
    }
    assert!(
        empty_wand
            .search(&params, &NoOpMetricsCollector)?
            .is_empty(),
        "max_doc_id_exclusive=Some(0) must return empty"
    );

    // 3. Strict-prefix search sees the already-saturated `shared_kth` and exits
    //    immediately with zero resolver calls.
    let prefix_calls = AtomicUsize::new(0);
    let prefix_resolver = |key: u64| {
        prefix_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let prefix_postings = seeds
        .iter()
        .cloned()
        .map(|seed| seed.into_iterator(None))
        .collect::<Result<Vec<_>>>()?;
    let mut prefix_wand = Wand::new(operator, prefix_postings.into_iter(), &docs, UnitScorer)
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(cursor),
                resolve_row_addr: &prefix_resolver,
                boost: 1.0,
            },
            true,
        )
        .with_doc_id_range(0, Some(SPLIT_DOC))
        .with_cursor_tie_pruning(shared_kth, true, Some(10_000));
    if let Some(ms) = use_maxscore {
        prefix_wand = prefix_wand.with_use_maxscore(ms);
    }
    if let Some(mode) = bulk_and {
        prefix_wand = prefix_wand.with_bulk_and_mode(mode);
    }
    assert!(
        prefix_wand
            .search(&params, &NoOpMetricsCollector)?
            .is_empty(),
        "strict-prefix search must exit immediately when shared_kth is saturated"
    );
    assert_eq!(prefix_calls.load(Ordering::Relaxed), 0);

    // 4. Phase B `[0, SPLIT_DOC)` without saturation must strictly exclude docs >= SPLIT_DOC.
    let range_calls = AtomicUsize::new(0);
    let range_resolver = |key: u64| {
        range_calls.fetch_add(1, Ordering::Relaxed);
        assert!(
            key < 10_000 + SPLIT_DOC,
            "doc with addr {key} leaked past max_doc_id_exclusive"
        );
        Ok(Some(key))
    };
    let range_postings = seeds
        .into_iter()
        .map(|seed| seed.into_iterator(None))
        .collect::<Result<Vec<_>>>()?;
    let mut range_wand = Wand::new(operator, range_postings.into_iter(), &docs, UnitScorer)
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(FtsSearchAfter::new(num_terms as f32 + 1.0, 0)),
                resolve_row_addr: &range_resolver,
                boost: 1.0,
            },
            true,
        )
        .with_doc_id_range(0, Some(SPLIT_DOC));
    if let Some(ms) = use_maxscore {
        range_wand = range_wand.with_use_maxscore(ms);
    }
    if let Some(mode) = bulk_and {
        range_wand = range_wand.with_bulk_and_mode(mode);
    }
    let range_hits = range_wand.search(&params, &NoOpMetricsCollector)?;
    let mut range_addrs: Vec<u64> = range_hits.iter().map(|h| h.document).collect();
    range_addrs.sort_unstable();
    assert_eq!(
        range_addrs,
        (10_000u64..10_000 + LIMIT as u64).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn test_search_after_zero_score_and_boost_saturation_break() -> Result<()> {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const NUM_DOCS: usize = 1_024;
    const LIMIT: usize = 6;
    const SPLIT_DOC: u64 = 500;

    let doc_ids: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let freqs = vec![1u32; NUM_DOCS];
    let lens = vec![4u32; NUM_DOCS];
    let list = generate_impact_posting_list_with_freqs(doc_ids, freqs, lens);
    let mut docs = DocSet::default();
    for i in 0..NUM_DOCS {
        docs.append(100 + i as u64, 4);
    }

    struct ZeroIdfScorer;
    impl Scorer for ZeroIdfScorer {
        fn query_weight(&self, _token: &str) -> f32 {
            0.0
        }
        fn doc_weight(&self, _freq: u32, _doc_tokens: u32) -> f32 {
            1.0
        }
        fn doc_weight_upper_bound(&self) -> Option<f32> {
            Some(1.0)
        }
    }

    // Zero-score cursor (`threshold == 0.0`): `on_candidate_inserted` must still
    // saturate and break immediately after LIMIT docs instead of scanning to EOF.
    let shared_kth = Arc::new(AtomicU64::new(u64::MAX));
    let calls = AtomicUsize::new(0);
    let resolver = |key: u64| {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let mut posting =
        PostingIterator::with_query_weight("common".to_owned(), 0, 0, 0.0, list.clone(), NUM_DOCS);
    posting.seek_lower_bound(SPLIT_DOC);
    let cursor = FtsSearchAfter::new(0.0, 100 + SPLIT_DOC - 1);
    let mut wand = Wand::new(Operator::Or, std::iter::once(posting), &docs, ZeroIdfScorer)
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(cursor),
                resolve_row_addr: &resolver,
                boost: 1.0,
            },
            true,
        )
        .with_doc_id_range(SPLIT_DOC, None)
        .with_cursor_tie_pruning(shared_kth.clone(), false, Some(100 + SPLIT_DOC));
    let hits = wand.search(
        &FtsSearchParams::new().with_limit(Some(LIMIT)),
        &NoOpMetricsCollector,
    )?;
    let mut got: Vec<u64> = hits.iter().map(|h| h.document).collect();
    got.sort_unstable();
    assert_eq!(
        got,
        (100 + SPLIT_DOC..100 + SPLIT_DOC + LIMIT as u64).collect::<Vec<_>>()
    );
    assert!(wand.local_cursor_tier_saturated());
    assert_eq!(
        shared_kth.load(Ordering::Acquire),
        100 + SPLIT_DOC + LIMIT as u64 - 1
    );
    assert!(calls.load(Ordering::Relaxed) <= LIMIT * 2);

    // Boosted (`boost = 2.5`) monotonic saturation break.
    let boost = 2.5_f32;
    let boosted_score = normalize_fts_score(1.0 * boost);
    let boost_calls = AtomicUsize::new(0);
    let boost_resolver = |key: u64| {
        boost_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Some(key))
    };
    let mut boost_posting =
        PostingIterator::with_query_weight("common".to_owned(), 0, 0, 1.0, list, NUM_DOCS);
    boost_posting.seek_lower_bound(SPLIT_DOC);
    let mut boost_wand = Wand::new(
        Operator::Or,
        std::iter::once(boost_posting),
        &docs,
        UnitScorer,
    )
    .with_search_after_monotonic(
        SearchAfterConfig {
            after: Some(FtsSearchAfter::new(boosted_score, 100 + SPLIT_DOC - 1)),
            resolve_row_addr: &boost_resolver,
            boost,
        },
        true,
    )
    .with_doc_id_range(SPLIT_DOC, None);
    let boost_hits = boost_wand.search(
        &FtsSearchParams::new().with_limit(Some(LIMIT)),
        &NoOpMetricsCollector,
    )?;
    let mut boost_got: Vec<u64> = boost_hits.iter().map(|h| h.document).collect();
    boost_got.sort_unstable();
    assert_eq!(
        boost_got,
        (100 + SPLIT_DOC..100 + SPLIT_DOC + LIMIT as u64).collect::<Vec<_>>()
    );
    assert!(boost_wand.local_cursor_tier_saturated());
    assert!(boost_calls.load(Ordering::Relaxed) <= LIMIT * 2);
    Ok(())
}

#[rstest]
#[case::packed_delta(PositionStreamCodec::PackedDelta)]
#[case::varint_doc_delta(PositionStreamCodec::VarintDocDelta)]
fn test_search_after_posting_seed_positional_singleton_phrase_parity(
    #[case] codec: PositionStreamCodec,
) -> Result<()> {
    use crate::scalar::inverted::encoding::encode_position_stream_block_into;
    use crate::scalar::inverted::index::{
        CompressedPositionStorage, PostingTailCodec, QueryPosting, SharedPositionStream,
        SingletonPostingList,
    };
    use crate::scalar::inverted::search_memory::FtsSearchMemory;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    const NUM_DOCS: usize = 64;
    const TARGET_DOC: u32 = 30;
    const BASE_ADDR: u64 = 1_000;

    let mut docs = DocSet::default();
    for i in 0..NUM_DOCS {
        docs.append(BASE_ADDR + i as u64, 8);
    }

    // Multi-doc positional posting for term 0 ("common") at pos 0 in every doc.
    let all_docs: Vec<u32> = (0..NUM_DOCS as u32).collect();
    let all_pos: Vec<Vec<u32>> = (0..NUM_DOCS).map(|_| vec![0]).collect();
    let mut multi_list = generate_posting_list_with_positions(all_docs, all_pos, 1.0, true);
    let mut multi_bytes = Vec::new();
    encode_position_stream_block_into(
        &[0u32; NUM_DOCS],
        &[1u32; NUM_DOCS],
        codec,
        &mut multi_bytes,
    )?;
    if let PostingList::Compressed(ref mut list) = multi_list {
        list.positions = Some(CompressedPositionStorage::SharedStream(
            SharedPositionStream::new(codec, vec![0], multi_bytes.into()),
        ));
    }

    // Singleton positional posting for term 1 ("rare") on TARGET_DOC with positions [2, 5] (TF=2):
    // matches slop >= 1 (distance 1 from pos 0 to pos 2), does NOT match slop == 0.
    let mut singleton_bytes = Vec::new();
    encode_position_stream_block_into(&[2u32, 5], &[2u32], codec, &mut singleton_bytes)?;
    let mut singleton_miss = SingletonPostingList::new(
        TARGET_DOC,
        2,
        10.0,
        128,
        PostingTailCodec::VarintDelta,
        Some(8),
    );
    singleton_miss.positions = Some(CompressedPositionStorage::SharedStream(
        SharedPositionStream::new(codec, vec![0], singleton_bytes.into()),
    ));

    // Second singleton positional posting for term 1 ("exact") on TARGET_DOC with positions [1, 4] (TF=2):
    // matches BOTH slop == 0 (pos 0 -> pos 1) and slop == 1.
    let mut exact_bytes = Vec::new();
    encode_position_stream_block_into(&[1u32, 4], &[2u32], codec, &mut exact_bytes)?;
    let mut singleton_hit = SingletonPostingList::new(
        TARGET_DOC,
        2,
        10.0,
        128,
        PostingTailCodec::VarintDelta,
        Some(8),
    );
    singleton_hit.positions = Some(CompressedPositionStorage::SharedStream(
        SharedPositionStream::new(codec, vec![0], exact_bytes.into()),
    ));

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);

    for (label, singleton, slop, expect_match) in [
        ("miss_slop0", singleton_miss.clone(), 0u32, false),
        ("hit_slop1", singleton_miss, 1u32, true),
        ("hit_slop0", singleton_hit, 0u32, true),
    ] {
        // Direct (unseeded) oracle run.
        let direct_postings = vec![
            PostingIterator::with_query_weight(
                "common".to_owned(),
                0,
                0,
                1.0,
                multi_list.clone(),
                NUM_DOCS,
            ),
            PostingIterator::with_query_weight(
                label.to_owned(),
                1,
                1,
                1.0,
                QueryPosting::Singleton(singleton.clone()),
                NUM_DOCS,
            ),
        ];
        let resolver = |key: u64| Ok(Some(key));
        let params = FtsSearchParams::new()
            .with_limit(Some(4))
            .with_phrase_slop(Some(slop));
        let mut oracle_wand = Wand::new(
            Operator::And,
            direct_postings.into_iter(),
            &docs,
            UnitScorer,
        )
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(FtsSearchAfter::new(f32::MAX, 0)),
                resolve_row_addr: &resolver,
                boost: 1.0,
            },
            true,
        );
        let oracle_hits: Vec<(u64, u32)> = oracle_wand
            .search(&params, &NoOpMetricsCollector)?
            .iter()
            .map(|h| (h.document, score_candidate(h, &UnitScorer).to_bits()))
            .collect();
        assert_eq!(oracle_hits.len(), usize::from(expect_match), "{label}");

        // Reconstruct through `PostingSeed::into_iterator` (exact cursor Phase A/B path)
        // with memory pool charging enabled.
        let seeds: Vec<PostingSeed> = [
            PostingIterator::with_query_weight(
                "common".to_owned(),
                0,
                0,
                1.0,
                multi_list.clone(),
                NUM_DOCS,
            ),
            PostingIterator::with_query_weight(
                label.to_owned(),
                1,
                1,
                1.0,
                QueryPosting::Singleton(singleton),
                NUM_DOCS,
            ),
        ]
        .iter()
        .map(|p| p.to_seed().expect("un-grouped posting must yield seed"))
        .collect();

        // Independently verify the singleton seed charges its `CompressedState::new_singleton`
        // buffers (`doc_ids` + `freqs`) plus token capacity and drains cleanly on drop.
        let singleton_probe = seeds[1].to_iterator(memory.as_deref())?;
        let min_singleton_bytes = 2 * std::mem::size_of::<u32>() + label.len();
        assert!(
            pool.reserved() >= min_singleton_bytes,
            "SharedStream singleton reconstructed from PostingSeed must charge CompressedState (reserved={}, min={min_singleton_bytes})",
            pool.reserved()
        );
        drop(singleton_probe);
        assert_eq!(pool.reserved(), 0);

        let seeded_postings: Vec<PostingIterator> = seeds
            .into_iter()
            .map(|seed| seed.into_iterator(memory.as_deref()))
            .collect::<Result<Vec<_>>>()?;
        let mut seeded_wand = Wand::new(
            Operator::And,
            seeded_postings.into_iter(),
            &docs,
            UnitScorer,
        )
        .with_search_after_monotonic(
            SearchAfterConfig {
                after: Some(FtsSearchAfter::new(f32::MAX, 0)),
                resolve_row_addr: &resolver,
                boost: 1.0,
            },
            true,
        )
        .with_doc_id_range(0, Some(NUM_DOCS as u64));
        let seeded_hits: Vec<(u64, u32)> = seeded_wand
            .search(&params, &NoOpMetricsCollector)?
            .iter()
            .map(|h| (h.document, score_candidate(h, &UnitScorer).to_bits()))
            .collect();
        assert_eq!(seeded_hits, oracle_hits, "{label} codec={codec:?}");
        drop(seeded_wand);
        assert_eq!(pool.reserved(), 0, "{label} codec={codec:?}");
    }

    Ok(())
}
