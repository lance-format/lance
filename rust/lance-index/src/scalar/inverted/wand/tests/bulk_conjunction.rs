// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::conjunction::{SplitCorpus, published_floor, split_conjunction, split_search};
use super::*;
use crate::scalar::inverted::LEGACY_BLOCK_SIZE;

#[rstest]
fn bulk_and_and_classic_publish_identical_query_order_score_bits(
    #[values(3, 4, 5, 8, 16)] num_clauses: usize,
) {
    let contributions = [0.002_972_301_6_f32, 0.001_982_450_7_f32, 0.001_882_293_f32]
        .into_iter()
        .cycle()
        .take(num_clauses)
        .collect::<Vec<_>>();
    let bounds = [0.002_99_f32, 0.001_99_f32, 0.003_f32];
    // Different posting lengths force cost order 1, 2, 0 instead of query
    // order 0, 1, 2.
    let clause_docs = [vec![0, 1, 2], vec![0], vec![0, 1]];
    let mut docs = DocSet::default();
    for doc_id in 0..3 {
        docs.append(doc_id, 1);
    }

    let run = |mode| {
        let postings = contributions
            .iter()
            .copied()
            .zip(bounds.into_iter().cycle())
            .zip(clause_docs.iter().cycle())
            .enumerate()
            .map(|(position, ((query_weight, max_score), doc_ids))| {
                PostingIterator::with_query_weight(
                    format!("t{position}"),
                    position as u32,
                    position as u32,
                    query_weight,
                    generate_posting_list(doc_ids.clone(), max_score, None, true),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let shared_floor = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_shared_threshold(shared_floor.clone());
        let hits = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(1)),
                &NoOpMetricsCollector,
            )
            .unwrap();
        (
            hits,
            shared_floor.load(Ordering::Relaxed),
            wand.bulk_and_searches > 0,
        )
    };

    let (bulk, bulk_score, bulk_used) = run(BulkAndMode::On);
    let (classic, classic_score, classic_used) = run(BulkAndMode::Off);
    assert!(bulk_used);
    assert!(!classic_used);
    assert_eq!(bulk.len(), 1);
    assert_eq!(classic.len(), 1);
    assert_eq!(bulk[0].document, 0);
    assert_eq!(classic[0].document, 0);
    assert_eq!(
        bulk_score,
        contributions
            .iter()
            .fold(0.0_f32, |sum, value| sum + value)
            .to_bits()
    );
    assert_eq!(classic_score, bulk_score);
}

#[rstest]
#[case::small(LEGACY_BLOCK_SIZE)]
#[case::large(MAX_POSTING_BLOCK_SIZE)]
fn bulk_and_fused_narrow_window_preserves_bounds_and_score_bits(#[case] block_size: usize) {
    let num_docs = (block_size * 3) as u32;
    let docs = CostOnlyDocuments {
        total_docs: num_docs as usize,
        visible_cost_upper_bound: num_docs as usize,
    };
    let build = |mode| {
        let postings = [0.75_f32, 0.103, 0.0019]
            .into_iter()
            .enumerate()
            .map(|(term, weight)| {
                let mut doc_ids = (term as u32..num_docs).collect::<Vec<_>>();
                doc_ids.truncate(doc_ids.len() - term);
                let freqs = doc_ids
                    .iter()
                    .enumerate()
                    .map(|(i, doc)| {
                        if i < block_size {
                            1
                        } else {
                            1 + (doc + term as u32) % 7
                        }
                    })
                    .collect();
                let len = doc_ids.len();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    weight,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        doc_ids,
                        freqs,
                        vec![1; len],
                        block_size,
                    ),
                    docs.len(),
                )
            });
        Wand::new(Operator::And, postings, &docs, UnitScorer).with_bulk_and_mode(mode)
    };

    // Staggered block ends let a high floor skip up to the lead boundary.
    // At the lower floor the next follower block can still compete.
    for (target, floor, is_competitive, wide_skips) in [
        (2, 100.0, false, 1),
        (2, 1.0, false, 0),
        (block_size as u32 + 1, 1.0, true, 0),
    ] {
        let mut classic = build(BulkAndMode::Off);
        classic.score_first_and_enabled = false;
        classic.threshold = floor;
        classic.and_move_to_next_block(u64::from(target));

        let mut bulk = build(BulkAndMode::On);
        bulk.threshold = floor;
        let prepared = bulk.prepare_bulk_narrow_window(target);
        assert_eq!(prepared.is_some(), is_competitive);
        assert_eq!(bulk.and_window_stats.windows_wide, wide_skips);
        if let Some((end, followers)) = prepared {
            let classic_followers = classic.lead[1..]
                .iter()
                .map(|posting| f64::from(posting.block_max_score(&classic.scorer)))
                .sum::<f64>();
            assert_eq!(Some(end), classic.up_to);
            assert_eq!(followers.to_bits(), classic_followers.to_bits());
        }
        assert_eq!(bulk.up_to, classic.up_to);
        assert_eq!(
            bulk.and_max_score.to_bits(),
            classic.and_max_score.to_bits()
        );
        assert!(
            bulk.lead
                .iter()
                .zip(&classic.lead)
                .all(|(bulk, classic)| { bulk.block_idx == classic.block_idx })
        );
    }
}

#[rstest]
#[case::all_below_floor(&[], 2)]
#[case::alternating_windows(&[1, 3, 5], 3)]
#[case::adjacent_competitive_windows(&[1, 2, 5], 2)]
fn bulk_and_fused_narrow_window_skips_low_bounds_and_resumes(
    #[case] competitive_blocks: &[usize],
    #[case] limit: usize,
    #[values(LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 5 * block_size + 3;
    let docs = CostOnlyDocuments {
        total_docs: num_docs,
        visible_cost_upper_bound: num_docs,
    };
    let floor = 10.0_f32;
    // Ordinary docs score seven. Each competitive block has one hit,
    // including the partial tail when there are competitive blocks.
    let competitive = competitive_blocks
        .iter()
        .zip([2_u32, 4, 8])
        .map(|(&block, freq)| (block * block_size + 2, freq))
        .collect::<Vec<_>>();
    let run = |mode| {
        let postings = [1.0, 2.0, 4.0]
            .into_iter()
            .enumerate()
            .map(|(term, weight)| {
                let mut freqs = vec![1; num_docs];
                for &(doc, freq) in &competitive {
                    freqs[doc] = freq + term as u32;
                }
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    weight,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        (0..num_docs as u32).collect(),
                        freqs,
                        vec![1; num_docs],
                        block_size,
                    ),
                    docs.len(),
                )
            });
        let shared = Arc::new(AtomicU32::new(floor.to_bits()));
        let mut wand = Wand::new(Operator::And, postings, &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_shared_threshold(shared.clone());
        let mut hits = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(limit)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|mut hit| {
                hit.freqs.sort_unstable();
                (hit.document, hit.doc_length, hit.freqs)
            })
            .collect::<Vec<_>>();
        hits.sort_unstable_by_key(|hit| hit.0);
        if mode == BulkAndMode::On {
            assert!(wand.bulk_and_searches > 0);
            assert_eq!(wand.and_window_stats.windows_skipped, 6 - competitive.len());
            assert!(wand.and_window_stats.windows_sliced >= competitive.len());
            assert!(wand.and_window_stats.candidates_returned >= competitive.len());
            if competitive.is_empty() {
                assert_eq!(wand.and_window_stats.candidates_returned, 0);
            }
        }
        (hits, shared.load(Ordering::Relaxed))
    };

    let bulk = run(BulkAndMode::On);
    assert_eq!(bulk, run(BulkAndMode::Off));
    let (hits, shared_floor) = bulk;
    let winners = &competitive[competitive.len().saturating_sub(limit)..];
    if let Some(&(_, kth_freq)) = winners.first() {
        assert_eq!(hits.len(), winners.len());
        for ((doc, length, freqs), &(expected_doc, freq)) in hits.iter().zip(winners) {
            assert_eq!(*doc, expected_doc as u64);
            assert_eq!(*length, 1);
            assert_eq!(freqs.as_slice(), &[(0, freq), (1, freq + 1), (2, freq + 2)]);
        }
        let kth_freq = kth_freq as f32;
        let kth_score = kth_freq + 2.0 * (kth_freq + 1.0) + 4.0 * (kth_freq + 2.0);
        assert_eq!(shared_floor, kth_score.to_bits());
    } else {
        assert!(hits.is_empty());
        assert_eq!(shared_floor, floor.to_bits());
    }
}

/// The bulk conjunction path must return exactly the classic loop's
/// results — same docs, freqs, and doc lengths — for both plain AND and
/// phrase queries, across multi-block lists with heap/threshold pruning
/// in play.
#[rstest]
#[case::and_k10(false, 0, 10, 3)]
#[case::and_k3(false, 0, 3, 3)]
#[case::and_two_clauses(false, 0, 10, 2)]
#[case::and_one_clause(false, 0, 10, 1)]
#[case::and_four_clauses(false, 0, 10, 4)]
#[case::and_five_clauses(false, 0, 10, 5)]
#[case::and_six_clauses(false, 0, 10, 6)]
#[case::and_eight_clauses(false, 0, 10, 8)]
#[case::and_twelve_clauses(false, 0, 10, 12)]
#[case::and_sixteen_clauses(false, 0, 10, 16)]
#[case::phrase_k10(true, 0, 10, 3)]
#[case::phrase_k3(true, 0, 3, 3)]
#[case::phrase_slop_three(true, 3, 10, 3)]
#[case::phrase_two_clauses(true, 0, 10, 2)]
#[case::phrase_four_clauses(true, 0, 10, 4)]
#[case::phrase_five_clauses(true, 0, 10, 5)]
#[case::phrase_six_clauses(true, 0, 10, 6)]
#[case::phrase_eight_clauses(true, 0, 10, 8)]
#[case::phrase_sixteen_clauses(true, 0, 10, 16)]
fn test_bulk_and_matches_classic(
    #[case] phrase: bool,
    #[case] slop: u32,
    #[case] limit: usize,
    #[case] num_clauses: usize,
) {
    let num_docs = (BLOCK_SIZE * 8 + 37) as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), 32 + doc_id % 57);
    }

    // Clauses with different densities; membership comes from a cheap
    // deterministic mix so docs scatter across blocks. Clause count picks
    // the dedicated (1-3) or generic (4+) merge kernel.
    let clause_docs = |modulus: u32, salt: u32| -> Vec<u32> {
        (0..num_docs)
            .filter(|doc| (doc.wrapping_mul(2654435761).wrapping_add(salt)) % modulus < 2)
            .collect()
    };
    let clauses = [
        clause_docs(3, 7),
        clause_docs(4, 13),
        clause_docs(5, 29),
        clause_docs(3, 41),
        clause_docs(3, 7),
        clause_docs(4, 13),
    ]
    .into_iter()
    .cycle()
    .take(num_clauses)
    .collect::<Vec<_>>();

    let build_postings = || {
        clauses
            .iter()
            .enumerate()
            .map(|(term_pos, doc_ids)| {
                let list = if phrase {
                    // Roughly half of each clause's docs put the token at
                    // position base+term_pos (forming the phrase); the
                    // rest scatter so the position check has misses.
                    let positions = doc_ids
                        .iter()
                        .map(|&doc| {
                            if doc % 2 == 0 {
                                vec![5 + term_pos as u32, 40 + (doc % 3)]
                            } else {
                                vec![20 + (term_pos as u32) * 4]
                            }
                        })
                        .collect::<Vec<_>>();
                    generate_posting_list_with_positions(doc_ids.clone(), positions, 8.0, true)
                } else {
                    generate_posting_list(doc_ids.clone(), 8.0, None, true)
                };
                PostingIterator::with_query_weight(
                    format!("t{term_pos}"),
                    term_pos as u32,
                    term_pos as u32,
                    1.0 + term_pos as f32 * 0.5,
                    list,
                    docs.len(),
                )
            })
            .collect::<Vec<_>>()
    };

    let mut params = FtsSearchParams::default().with_limit(Some(limit));
    if phrase {
        params.phrase_slop = Some(slop);
    }

    let normalize = |result: Vec<DocCandidate<u64>>| {
        let mut rows = result
            .into_iter()
            .map(|candidate| (candidate.doc_length, candidate.freqs, candidate.document))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    };

    let run_with = |mode, portable_merge_kernels| {
        let shared_floor = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let mut wand = Wand::new(
            Operator::And,
            build_postings().into_iter(),
            &docs,
            UnitScorer,
        )
        .with_bulk_and_mode(mode)
        .with_shared_threshold(shared_floor.clone());
        if portable_merge_kernels {
            wand = wand.with_portable_merge_kernels();
        }
        let rows = normalize(wand.search(&params, &NoOpMetricsCollector).unwrap());
        let used_bulk = wand.bulk_and_searches > 0;
        ((rows, shared_floor.load(Ordering::Relaxed)), used_bulk)
    };

    let run = |mode| run_with(mode, false);

    let (bulk, bulk_used) = run(BulkAndMode::On);
    let (bulk_portable, _) = run_with(BulkAndMode::On, true);
    let (classic, classic_used) = run(BulkAndMode::Off);
    let (auto, auto_used) = run(BulkAndMode::Auto);
    assert!(bulk_used, "on should use bulk conjunction search");
    assert!(!classic_used, "off should use classic conjunction search");
    assert_eq!(auto_used, matches!(num_clauses, 2 | 3));
    assert!(!bulk.0.is_empty(), "test corpus should produce matches");
    assert_eq!(bulk, classic);
    assert_eq!(bulk_portable, classic, "portable merge kernels");
    assert_eq!(auto, classic);
}

#[rstest]
#[case::bulk_two(BulkAndMode::On, 2)]
#[case::bulk_four(BulkAndMode::On, 4)]
#[case::bulk_eight(BulkAndMode::On, 8)]
#[case::bulk_sixteen(BulkAndMode::On, 16)]
#[case::classic_four(BulkAndMode::Off, 4)]
#[case::classic_five(BulkAndMode::Off, 5)]
fn underfilled_disjoint_and_decodes_no_frequencies_or_bounds(
    #[case] mode: BulkAndMode,
    #[case] num_clauses: usize,
) {
    let num_docs = (BLOCK_SIZE * 3) as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), 1);
    }
    let even = (0..num_docs).filter(|doc| doc % 2 == 0).collect::<Vec<_>>();
    let odd = (0..num_docs).filter(|doc| doc % 2 == 1).collect::<Vec<_>>();
    let all = (0..num_docs).collect::<Vec<_>>();
    let postings = (0..num_clauses)
        .map(|term| {
            let doc_ids = match term {
                0 => even.clone(),
                1 => odd.clone(),
                _ => all.clone(),
            };
            let len = doc_ids.len();
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term as u32,
                term as u32,
                1.0,
                generate_impact_posting_list_with_freqs(doc_ids, vec![1; len], vec![1; len]),
                docs.len(),
            )
        })
        .collect::<Vec<_>>();
    let scored = Arc::new(AtomicUsize::new(0));
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        CountingScorer {
            scored: scored.clone(),
        },
    )
    .with_bulk_and_mode(mode);

    let hits = wand
        .search(
            &FtsSearchParams::default().with_limit(Some(10)),
            &NoOpMetricsCollector,
        )
        .unwrap();

    assert!(hits.is_empty());
    assert_eq!(scored.load(Ordering::Relaxed), 0);
    assert_eq!(
        wand.lead
            .iter()
            .map(|posting| posting.frequency_blocks_decoded())
            .sum::<usize>(),
        0
    );
    assert_eq!(
        wand.lead
            .iter()
            .map(|posting| posting.impact_bound_computations())
            .sum::<usize>(),
        0
    );
}

#[rstest]
#[case::legacy_full(crate::scalar::inverted::LEGACY_BLOCK_SIZE, 0)]
#[case::legacy_tail(crate::scalar::inverted::LEGACY_BLOCK_SIZE, 7)]
#[case::modern_full(MAX_POSTING_BLOCK_SIZE, 0)]
#[case::modern_tail(MAX_POSTING_BLOCK_SIZE, 7)]
fn underfilled_sparse_and_decodes_only_matching_frequency_blocks(
    #[values(BulkAndMode::On, BulkAndMode::Off)] mode: BulkAndMode,
    #[case] block_size: usize,
    #[case] tail_len: usize,
) {
    let posting_len = block_size * 2 + tail_len;
    let first = (0..posting_len)
        .map(|index| (index * 2) as u32)
        .collect::<Vec<_>>();
    let mut second = (0..posting_len)
        .map(|index| (index * 2 + 1) as u32)
        .collect::<Vec<_>>();
    let last_doc = *first.last().unwrap();
    *second.last_mut().unwrap() = last_doc;
    let num_docs = posting_len * 2;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }
    let postings = [first, second]
        .into_iter()
        .enumerate()
        .map(|(term, doc_ids)| {
            let len = doc_ids.len();
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term as u32,
                term as u32,
                1.0,
                generate_impact_posting_list_with_freqs_and_block_size(
                    doc_ids,
                    vec![1; len],
                    vec![1; len],
                    block_size,
                ),
                docs.len(),
            )
        })
        .collect::<Vec<_>>();
    let scored = Arc::new(AtomicUsize::new(0));
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        CountingScorer {
            scored: scored.clone(),
        },
    )
    .with_bulk_and_mode(mode);

    let hits = wand
        .search(
            &FtsSearchParams::default().with_limit(Some(10)),
            &NoOpMetricsCollector,
        )
        .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document, u64::from(last_doc));
    assert_eq!(scored.load(Ordering::Relaxed), 2);
    assert_eq!(
        wand.lead
            .iter()
            .map(|posting| posting.frequency_blocks_decoded())
            .sum::<usize>(),
        2,
        "only the two blocks containing the surviving match need frequencies"
    );
    assert_eq!(
        wand.lead
            .iter()
            .map(|posting| posting.impact_bound_computations())
            .sum::<usize>(),
        0
    );
}

/// A sparse lead over dense followers must drive the window traversal:
/// after an empty window the next one starts at the lead's next document,
/// so the number of sliced windows tracks the lead's documents rather than
/// the followers' block count. Results stay identical to the classic loop.
#[rstest]
fn bulk_and_windows_jump_to_next_lead_document(
    #[values(2, 4)] num_clauses: usize,
    #[values(0.0, 0.05)] initial_floor: f32,
) {
    let num_docs = MAX_POSTING_BLOCK_SIZE * 64;
    let lead_stride = 2_000;
    let docs = CostOnlyDocuments {
        total_docs: num_docs,
        visible_cost_upper_bound: num_docs,
    };
    let run = |mode| {
        let postings = (0..num_clauses)
            .map(|term| {
                let doc_ids = if term == 0 {
                    (0..num_docs as u32)
                        .step_by(lead_stride)
                        .collect::<Vec<_>>()
                } else {
                    (0..num_docs as u32)
                        .filter(|doc| doc % 3 != term as u32)
                        .collect()
                };
                let len = doc_ids.len();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    1.0,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        doc_ids,
                        (0..len).map(|index| 1 + (index % 5) as u32).collect(),
                        vec![1; len],
                        MAX_POSTING_BLOCK_SIZE,
                    ),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let shared_floor = Arc::new(AtomicU32::new(initial_floor.to_bits()));
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_shared_threshold(shared_floor.clone());
        let mut rows = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(10)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.doc_length, hit.freqs))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        (
            rows,
            shared_floor.load(Ordering::Relaxed),
            wand.and_window_stats.windows_sliced,
        )
    };
    let (classic, classic_floor, _) = run(BulkAndMode::Off);
    let (bulk, bulk_floor, windows) = run(BulkAndMode::On);
    assert_eq!(bulk, classic);
    assert_eq!(bulk_floor, classic_floor);
    let lead_docs = num_docs / lead_stride + 1;
    let follower_blocks = (num_docs * 2 / 3) / MAX_POSTING_BLOCK_SIZE;
    assert!(
        windows <= 2 * lead_docs + 2,
        "sliced {windows} windows for {lead_docs} lead docs; followers have {follower_blocks} blocks each"
    );
}

#[rstest]
#[case::dense("dense")]
#[case::sparse("sparse")]
#[case::shifted("shifted")]
#[case::underfilled_five("five")]
#[case::underfilled_zero("zero")]
#[case::max_doc_id("max")]
fn pairwise_and_matches_classic(
    #[case] shape: &str,
    #[values(4, 5, 8, 16)] num_clauses: usize,
    #[values(0.0, 0.1)] initial_floor: f32,
    #[values(
        crate::scalar::inverted::tokenizer::DEFAULT_BLOCK_SIZE,
        MAX_POSTING_BLOCK_SIZE
    )]
    block_size: usize,
) {
    let posting_len = block_size * 3 + 7;
    let docs = CostOnlyDocuments {
        total_docs: posting_len * 2 + num_clauses,
        visible_cost_upper_bound: posting_len * 2 + num_clauses,
    };
    let run = |mode| {
        let postings = (0..num_clauses)
            .map(|term| {
                let doc_ids = (0..posting_len)
                    .map(|index| match shape {
                        "dense" => index as u32,
                        "shifted" => (index + term) as u32,
                        "sparse" => (index * 3) as u32,
                        "max" => u32::MAX - ((posting_len - index - 1) * 1_000_003) as u32,
                        "zero" | "five" => {
                            let is_last_clause = term + 1 == num_clauses;
                            let is_match = shape == "five" && index >= posting_len - 5;
                            (index * 2 + usize::from(is_last_clause && !is_match)) as u32
                        }
                        _ => unreachable!(),
                    })
                    .collect::<Vec<_>>();
                let frequencies = (0..posting_len)
                    .map(|index| 1 + ((index + term) % 7) as u32)
                    .collect::<Vec<_>>();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    [0.002_972_301_6, 0.001_982_450_7, 0.001_882_293][term % 3],
                    generate_impact_posting_list_with_freqs_and_block_size(
                        doc_ids,
                        frequencies,
                        vec![1; posting_len],
                        block_size,
                    ),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let shared_floor = Arc::new(AtomicU32::new(initial_floor.to_bits()));
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_shared_threshold(shared_floor.clone());
        let hits = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(10)),
                &NoOpMetricsCollector,
            )
            .unwrap();
        let mut rows = hits
            .into_iter()
            .map(|hit| (hit.document, hit.doc_length, hit.freqs))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(
            wand.bulk_and_searches,
            usize::from(mode != BulkAndMode::Off)
        );
        if mode != BulkAndMode::Off {
            assert_eq!(
                wand.and_window_stats.pairwise_intersections > 0,
                initial_floor == 0.0
            );
            if initial_floor == 0.0 && matches!(shape, "five" | "zero") {
                assert_eq!(rows.len(), if shape == "five" { 5 } else { 0 });
                assert_eq!(
                    wand.lead
                        .iter()
                        .map(|posting| posting.frequency_blocks_decoded())
                        .sum::<usize>(),
                    if shape == "five" { num_clauses } else { 0 },
                    "only final matching blocks need frequency decoding"
                );
                assert_eq!(
                    wand.lead
                        .iter()
                        .map(|posting| posting.impact_bound_computations())
                        .sum::<usize>(),
                    0
                );
            }
        }
        (rows, shared_floor.load(Ordering::Relaxed))
    };
    let classic = run(BulkAndMode::Off);
    assert_eq!(run(BulkAndMode::On), classic);
    assert_eq!(run(BulkAndMode::Auto), classic);
}

#[rstest]
fn pairwise_and_preserves_phrase_and_visibility(
    #[values(4, 8, 16)] num_clauses: u32,
    #[values(None, Some(0), Some(3))] phrase_slop: Option<u32>,
    #[values(false, true)] is_filtered: bool,
) {
    let num_docs = MAX_POSTING_BLOCK_SIZE * 2 + 7;
    let mut docs = DocSet::default();
    for doc in 0..num_docs {
        docs.append(doc as u64, 1);
    }
    let mask = if is_filtered {
        RowAddrMask::from_block([0, (num_docs - 1) as u64].into_iter().collect())
    } else {
        RowAddrMask::all_rows()
    };
    let documents = LegacyWandDocuments::new(&docs, &mask);
    let run = |mode| {
        let postings = (0..num_clauses)
            .map(|term| {
                let mut list = generate_impact_posting_list_with_freqs_and_block_size(
                    (0..num_docs as u32).collect(),
                    vec![1; num_docs],
                    vec![1; num_docs],
                    MAX_POSTING_BLOCK_SIZE,
                );
                let mut bytes = Vec::new();
                let mut offsets = Vec::new();
                for start in (0..num_docs).step_by(MAX_POSTING_BLOCK_SIZE) {
                    let end = (start + MAX_POSTING_BLOCK_SIZE).min(num_docs);
                    let positions = (start..end)
                        .map(|doc| {
                            if doc >= num_docs - 5 {
                                5 + term
                            } else {
                                5 + term * 8
                            }
                        })
                        .collect::<Vec<_>>();
                    offsets.push(bytes.len() as u32);
                    encode_position_stream_block_into(
                        &positions,
                        &vec![1; end - start],
                        PositionStreamCodec::VarintDocDelta,
                        &mut bytes,
                    )
                    .unwrap();
                }
                if let PostingList::Compressed(list) = &mut list {
                    list.positions = Some(CompressedPositionStorage::SharedStream(
                        SharedPositionStream::new(
                            PositionStreamCodec::VarintDocDelta,
                            offsets,
                            bytes.into(),
                        ),
                    ));
                }
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term,
                    term,
                    1.0,
                    list,
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &documents, UnitScorer)
            .with_bulk_and_mode(mode);
        let mut params = FtsSearchParams::default().with_limit(Some(10));
        params.phrase_slop = phrase_slop;
        let mut hits = wand
            .search(&params, &NoOpMetricsCollector)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.freqs))
            .collect::<Vec<_>>();
        hits.sort_unstable();
        if mode == BulkAndMode::On {
            assert!(wand.and_window_stats.pairwise_intersections > 0);
        }
        assert_eq!(
            hits.len(),
            if phrase_slop.is_some() {
                5 - usize::from(is_filtered)
            } else {
                10
            }
        );
        (hits, wand.threshold.to_bits())
    };
    let classic = run(BulkAndMode::Off);
    assert_eq!(run(BulkAndMode::On), classic);
    assert_eq!(run(BulkAndMode::Auto), classic);
}

#[rstest]
fn pairwise_and_requires_impact_data(
    #[values(BulkAndMode::On, BulkAndMode::Auto)] mode: BulkAndMode,
    #[values(2, 3, 4, 16)] num_clauses: usize,
    #[values(crate::scalar::inverted::LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
    #[values(false, true)] has_impacts: bool,
    #[values(false, true)] has_grouped_terms: bool,
) {
    let docs = CostOnlyDocuments {
        total_docs: 5,
        visible_cost_upper_bound: 5,
    };
    let postings = (0..num_clauses)
        .map(|term| {
            let mut list = generate_impact_posting_list_with_freqs_and_block_size(
                vec![0, 2, 4, 6, 8],
                vec![1; 5],
                vec![1; 5],
                block_size,
            );
            if !has_impacts && let PostingList::Compressed(list) = &mut list {
                list.impacts = None;
            }
            let grouped_terms = has_grouped_terms
                .then(|| Arc::<[GroupedTermScorer]>::from([GroupedTermScorer::new(1.0, &list)]));
            let posting = PostingIterator::with_query_weight(
                format!("t{term}"),
                term as u32,
                term as u32,
                1.0,
                list,
                docs.len(),
            );
            if let Some(grouped_terms) = grouped_terms {
                posting.with_grouped_terms(grouped_terms)
            } else {
                posting
            }
        })
        .collect::<Vec<_>>();
    let mut wand =
        Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer).with_bulk_and_mode(mode);
    let hits = wand
        .search(
            &FtsSearchParams::default().with_limit(Some(10)),
            &NoOpMetricsCollector,
        )
        .unwrap();
    assert_eq!(hits.len(), 5);
    assert_eq!(
        wand.and_window_stats.pairwise_intersections > 0,
        num_clauses >= 4 && has_impacts && !has_grouped_terms
    );
    let uses_bulk = !has_grouped_terms
        && (mode == BulkAndMode::On || matches!(num_clauses, 2 | 3) || has_impacts);
    assert_eq!(wand.bulk_and_searches, usize::from(uses_bulk));
}

#[rstest]
fn bulk_and_activates_frequencies_and_bounds_after_heap_fills(
    #[values(2, 4, 8, 16)] num_clauses: u32,
) {
    let num_docs = (BLOCK_SIZE * 2) as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), 1);
    }
    let frequencies = (0..num_docs)
        .map(|doc| if doc < BLOCK_SIZE as u32 { 1 } else { 10 })
        .collect::<Vec<_>>();
    let postings = (0..num_clauses)
        .map(|term| {
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term,
                term,
                1.0,
                generate_impact_posting_list_with_freqs(
                    (0..num_docs).collect(),
                    frequencies.clone(),
                    vec![1; num_docs as usize],
                ),
                docs.len(),
            )
        })
        .collect::<Vec<_>>();
    let scored = Arc::new(AtomicUsize::new(0));
    let mut wand = Wand::new(
        Operator::And,
        postings.into_iter(),
        &docs,
        CountingScorer {
            scored: scored.clone(),
        },
    )
    .with_bulk_and_mode(BulkAndMode::On);

    let hits = wand
        .search(
            &FtsSearchParams::default().with_limit(Some(1)),
            &NoOpMetricsCollector,
        )
        .unwrap();

    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document, BLOCK_SIZE as u64);
    assert!(wand.threshold > 0.0);
    assert!(
        wand.lead
            .iter()
            .map(|posting| posting.frequency_blocks_decoded())
            .sum::<usize>()
            >= 4,
        "the competitive second window must decode its frequency blocks"
    );
    assert!(
        wand.lead
            .iter()
            .map(|posting| posting.impact_bound_computations())
            .sum::<usize>()
            > 0,
        "impact bounds must activate on the first window after the heap fills"
    );
    assert!(scored.load(Ordering::Relaxed) > 0);
}

#[rstest]
#[case::top_ten(10, Some(10), false)]
#[case::top_hundred(10, Some(100), false)]
#[case::many_maxima(100, Some(100), false)]
#[case::unbounded(100, None, false)]
#[case::last_block_wins(9, Some(10), false)]
#[case::shared_tie(9, Some(10), true)]
fn bulk_and_stops_only_at_a_local_maximum(
    #[case] early_maxima: u32,
    #[case] limit: Option<usize>,
    #[case] shared_max: bool,
    #[values(LEGACY_BLOCK_SIZE, MAX_POSTING_BLOCK_SIZE)] block_size: usize,
) {
    let num_docs = 3_072;
    let mut docs = DocSet::default();
    for id in 0..num_docs {
        docs.append(id as u64, 32);
    }
    let scorer = MemBM25Scorer::new(32 * num_docs as u64, num_docs, Default::default());
    // Choose weights whose maximum sum rounds down to the actual f32 score.
    let max_weight = scorer.doc_weight(10, 32);
    let max_score = max_weight + 0.15 * max_weight;
    assert!(f64::from(max_score) < f64::from(max_weight) + f64::from(0.15 * max_weight));

    // The follower is three times as dense as the lead. In the tail each
    // block still has both maxima, but only the last match attains both.
    let last = num_docs as u32 - 3;
    let clause = |term: u32, step, weight| {
        let ids = (0..num_docs as u32).step_by(step).collect::<Vec<_>>();
        let freqs = ids
            .iter()
            .map(|&id| {
                if id < early_maxima * 3 || id == last || id % 48 == term * 3 {
                    10
                } else {
                    1
                }
            })
            .collect();
        let lengths = vec![32; ids.len()];
        let list =
            generate_impact_posting_list_with_freqs_and_block_size(ids, freqs, lengths, block_size);
        PostingIterator::with_query_weight(format!("t{term}"), term, term, weight, list, num_docs)
    };
    let run = |wide| {
        let floor = Arc::new(AtomicU32::new(if shared_max {
            max_score.to_bits()
        } else {
            0
        }));
        let postings = [clause(0, 3, 1.0), clause(1, 1, 0.15)];
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, scorer.clone())
            .with_bulk_and_mode(BulkAndMode::Auto)
            .with_bulk_and_wide(wide)
            .with_shared_threshold(floor.clone());
        let hits = wand
            .search(
                &FtsSearchParams::default().with_limit(limit),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.score.to_bits(), hit.freqs))
            .collect::<Vec<_>>();
        assert_eq!(wand.bulk_and_searches, 1);
        assert_eq!(wand.and_window_stats.wide_windows, 0);
        (
            hits,
            floor.load(Ordering::Relaxed),
            wand.and_window_stats.windows_sliced,
        )
    };

    let (auto, floor, windows) = run(WideOverride::Auto);
    let (narrow, expected_floor, all_windows) = run(WideOverride::Off);
    assert_eq!(auto.len(), limit.unwrap_or(num_docs / 3));
    assert_eq!(auto, narrow);
    assert_eq!(floor, expected_floor);
    let fills_early = limit.is_some_and(|k| k <= early_maxima as usize);
    assert_eq!(
        auto.iter().any(|hit| hit.0 == u64::from(last)),
        !fills_early
    );
    assert_eq!(windows < all_windows, fills_early);
}

/// The floor turns positive in the middle of the first window, where only
/// the per-candidate prune refreshes the score limit. The second window
/// has the same floor and the same follower block max, so the frequency
/// prune table must still be built for it instead of staying disabled.
#[test]
fn bulk_and_builds_frequency_prune_table_after_mid_window_floor() {
    let num_docs = (MAX_POSTING_BLOCK_SIZE * 2) as u32;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(u64::from(doc_id), 1);
    }
    let run = |mode| {
        // One block spanning both windows; only document 0 can win.
        let sparse_docs = (0..num_docs).step_by(2).collect::<Vec<_>>();
        let sparse_freqs = sparse_docs
            .iter()
            .map(|&doc| if doc == 0 { 10 } else { 1 })
            .collect::<Vec<_>>();
        // Two blocks with the same block max, so the follower bound is
        // identical in both windows. Document 257 keeps the second window
        // competitive by block max without matching the sparse clause.
        let dense_docs = (0..num_docs).collect::<Vec<_>>();
        let dense_freqs = dense_docs
            .iter()
            .map(|&doc| if doc == 0 || doc == 257 { 10 } else { 1 })
            .collect::<Vec<_>>();
        let postings = [(sparse_docs, sparse_freqs), (dense_docs, dense_freqs)]
            .into_iter()
            .enumerate()
            .map(|(term, (doc_ids, freqs))| {
                let len = doc_ids.len();
                PostingIterator::with_query_weight(
                    format!("t{term}"),
                    term as u32,
                    term as u32,
                    1.0,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        doc_ids,
                        freqs,
                        vec![1; len],
                        MAX_POSTING_BLOCK_SIZE,
                    ),
                    docs.len(),
                )
            })
            .collect::<Vec<_>>();
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode);
        let hits = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(1)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.document, hit.doc_length, hit.freqs))
            .collect::<Vec<_>>();
        (
            hits,
            wand.threshold,
            wand.and_window_stats.windows_sliced,
            wand.and_window_stats.windows_frequency_pruned,
        )
    };
    let (classic, classic_floor, _, _) = run(BulkAndMode::Off);
    let (bulk, bulk_floor, windows_sliced, windows_frequency_pruned) = run(BulkAndMode::On);
    assert_eq!(bulk, classic);
    assert_eq!(bulk.len(), 1);
    assert_eq!(bulk[0].0, 0);
    assert_eq!(bulk_floor, 20.0);
    assert_eq!(bulk_floor, classic_floor);
    assert_eq!(
        windows_sliced, 2,
        "the dense clause's block boundary splits two windows"
    );
    assert_eq!(
        windows_frequency_pruned, 1,
        "the second window must apply the frequency prune table"
    );
}

/// Bulk AND must not let a sibling partition's floor prune a tie that the
/// cross-partition merge would have ranked ahead on partition ordinal.
///
/// The bulk kernels prune through `exclusive_partial_score_limit`, which
/// inverts the *exclusive* predicate into a precomputed limit and so cannot
/// express an inclusive floor. With that limit left on, whichever partition
/// finished first kept its hit and the other produced no candidate at all --
/// making the winner follow completion order rather than the tie key.
#[rstest]
fn bulk_and_shared_floor_keeps_a_tie_whatever_order_partitions_finish_in(
    #[values(BulkAndMode::On, BulkAndMode::Off)] mode: BulkAndMode,
) {
    let survivors = |order: [u32; 2]| {
        let floor = Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()));
        let params = FtsSearchParams::default().with_limit(Some(1));
        let mut retained = Vec::new();
        let mut used_bulk = false;
        for ordinal in order {
            let mut docs = DocSet::default();
            docs.append(0, 1);
            // Two clauses so the conjunction path engages; one shared doc, so
            // both "partitions" produce exactly one equally scoring hit.
            let postings = (0..2u32)
                .map(|position| {
                    PostingIterator::with_query_weight(
                        format!("t{position}"),
                        position,
                        position,
                        1.0,
                        generate_posting_list(vec![0], 1.0, None, true),
                        docs.len(),
                    )
                })
                .collect::<Vec<_>>();
            let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
                .with_bulk_and_mode(mode)
                .with_shared_threshold(floor.clone());
            let hits = wand.search(&params, &NoOpMetricsCollector).unwrap();
            used_bulk |= wand.bulk_and_searches > 0;
            if !hits.is_empty() {
                retained.push(ordinal);
            }
        }
        (retained, used_bulk)
    };

    // The merge ranks a tie on the partition ordinal, so partition 0 must reach
    // it whichever partition finished first. The loser need not survive.
    let (forward, forward_bulk) = survivors([0, 1]);
    let (reverse, reverse_bulk) = survivors([1, 0]);
    assert_eq!(forward.into_iter().min(), Some(0));
    assert_eq!(reverse.into_iter().min(), Some(0));
    if mode == BulkAndMode::On {
        // Guard the premise: a test that silently fell back to the classic
        // path would not cover the kernels this fix is about.
        assert!(
            forward_bulk && reverse_bulk,
            "expected the bulk AND path to be exercised"
        );
    }
}

// A same-position group of two members (`bulk_conjunction/group.rs`).

/// `(salt, modulus, residues, max_frequency)`: a term on the documents whose
/// draw under `salt`, modulo `modulus`, is one of `residues`. Terms of one
/// salt and modulus are identical, nested or disjoint as their residues are.
const GROUP_TERMS: [(u32, u32, &[u32], u32); 14] = [
    (1, 2, &[0], 2),       // t0: common, weak
    (2, 25, &[0], 4),      // t1: rare, strong
    (3, 3, &[0], 3),       // t2
    (4, 5, &[0], 2),       // t3
    (5, 5, &[0, 1, 2], 3), // t4: dense
    (6, 150, &[0], 5),     // t5: very rare
    (7, 4, &[0], 3),       // t6
    (7, 4, &[1], 2),       // t7: disjoint from t6
    (7, 4, &[0, 1], 2),    // t8: holds t6
    (7, 4, &[0], 1),       // t9: t6's documents
    (8, 2, &[0], 2),       // t10: half the documents
    (8, 2, &[1], 2),       // t11: the other half
    (9, 3, &[0], 3),       // t12
    (2, 25, &[0], 4),      // t13: t1, with no finite block bound
];

#[cfg_attr(coverage, coverage(off))]
fn group_corpus(block_size: usize) -> SplitCorpus {
    let draw = |doc: u32, salt: u32| {
        let mixed = (doc ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        (mixed ^ (mixed >> 13)).wrapping_mul(0xc2b2_ae35) >> 7
    };
    let num_docs = (MAX_POSTING_BLOCK_SIZE * 12 + 37) as u32;
    let lengths = (0..num_docs).map(|doc| 1 + draw(doc, 0) % 24).collect();
    let terms = (GROUP_TERMS.iter())
        .map(|&(salt, modulus, residues, max_frequency)| {
            (0..num_docs)
                .filter(|&doc| residues.contains(&(draw(doc, salt) % modulus)))
                .map(|doc| (doc, 1 + draw(doc, salt ^ 0x5bd1) % max_frequency))
                .unzip()
        })
        .collect();
    let mut corpus = SplitCorpus::new(lengths, terms, block_size);
    corpus.unbounded_term = Some(13);
    // On three documents in four: members on one document often share the
    // phrase's position, one may hold it alone, and phrases fail by position.
    corpus.holds_phrase_position = Some(|doc, term| !(doc / 3 + term as u32).is_multiple_of(4));
    corpus
}

/// The bulk path with a group of two returns the classic loop's candidates,
/// order, pairs, lengths, number scored, position checks and published floor,
/// alone and under a sibling's floor (inclusive while it holds the floor up).
#[rstest]
// `t1` (rare, strong) beside `t0` (common, weak): the split holds.
#[case::group_follows_split(&[&[0, 1][..], &[2]], LEGACY_BLOCK_SIZE, false, Some(true), None)]
#[case::group_leads_split(&[&[3, 1][..], &[4]], LEGACY_BLOCK_SIZE, true, Some(true), None)]
// `t5` is seldom in a window: the essential member often has no document there.
#[case::essential_often_empty(&[&[0, 5][..], &[2]], LEGACY_BLOCK_SIZE, false, Some(true), None)]
// A fuzzy term with two expansions: two rare words, seldom on one document.
#[case::fuzzy_two_expansions(&[&[1, 5][..], &[2]], LEGACY_BLOCK_SIZE, true, None, None)]
#[case::disjoint(&[&[6, 7][..], &[2]], LEGACY_BLOCK_SIZE, false, None, None)]
// An identifier and its subword under `preserve_original`: one holds the other.
#[case::nested(&[&[6, 8][..], &[2]], LEGACY_BLOCK_SIZE, false, None, None)]
#[case::identical(&[&[6, 9][..], &[2]], LEGACY_BLOCK_SIZE, false, None, None)]
#[case::three_clauses(&[&[0, 1][..], &[2], &[4]], LEGACY_BLOCK_SIZE, false, Some(true), None)]
#[case::four_clauses(&[&[0, 1][..], &[2], &[4], &[12]], LEGACY_BLOCK_SIZE, false, Some(true), None)]
// Members of 256-entry blocks over a window twice as wide: the union is cut.
#[case::union_longer_than_a_block(&[&[10, 11][..], &[12]], MAX_POSTING_BLOCK_SIZE, false, None, None)]
// A following group with an infinite member bound: no frequency prune under a floor.
#[case::member_without_bound(&[&[0, 13][..], &[2]], LEGACY_BLOCK_SIZE, false, None, None)]
// Phrases, the group parked on each candidate for the position check.
#[case::phrase_split(&[&[0, 1][..], &[2]], LEGACY_BLOCK_SIZE, false, Some(true), Some(0))]
#[case::phrase_split_slop_two(&[&[0, 1][..], &[2]], LEGACY_BLOCK_SIZE, false, Some(true), Some(2))]
#[case::phrase_group_leads(&[&[3, 1][..], &[4]], LEGACY_BLOCK_SIZE, true, Some(true), Some(0))]
#[case::phrase_nested(&[&[6, 8][..], &[2]], LEGACY_BLOCK_SIZE, false, None, Some(0))]
#[case::phrase_nested_second(&[&[2][..], &[6, 8]], LEGACY_BLOCK_SIZE, false, None, Some(2))]
#[case::phrase_disjoint(&[&[6, 7][..], &[2]], LEGACY_BLOCK_SIZE, false, None, Some(0))]
#[case::phrase_three_clauses(&[&[0, 1][..], &[2], &[4]], LEGACY_BLOCK_SIZE, false, None, Some(2))]
#[case::phrase_union_cut(&[&[10, 11][..], &[12]], MAX_POSTING_BLOCK_SIZE, false, None, Some(0))]
fn test_bulk_group_matches_classic(
    #[case] clauses: &[&[usize]],
    #[case] block_size: usize,
    #[case] is_group_lead: bool,
    #[case] is_split: Option<bool>,
    #[case] phrase_slop: Option<u32>,
) {
    let corpus = group_corpus(block_size);
    let wand = split_conjunction(&corpus, clauses, true);
    assert_eq!(wand.lead[0].has_grouped_terms(), is_group_lead);
    let sibling_floor = published_floor(&corpus, clauses, phrase_slop);
    let (mut num_split, mut num_cut, mut num_without_essential, mut num_unpruned) = (0, 0, 0, 0);
    for shared_floor in [None, Some(sibling_floor)] {
        for limit in [None, Some(100), Some(10), Some(3), Some(1)] {
            let search = |mode| {
                split_search(
                    &corpus,
                    clauses,
                    limit,
                    phrase_slop,
                    true,
                    shared_floor,
                    mode,
                )
            };
            let ((bulk, stats, _), (classic, classic_stats, _)) =
                (search(BulkAndMode::Auto), search(BulkAndMode::Off));
            assert!(!bulk.0.is_empty(), "{limit:?} {shared_floor:?}");
            assert_eq!(bulk, classic, "{limit:?} {shared_floor:?}");
            assert!(stats.windows_sliced > 0 && classic_stats.windows_sliced == 0);
            if phrase_slop.is_some() && limit.is_none() && shared_floor.is_none() {
                assert!(bulk.3 > bulk.0.len(), "a candidate fails by position");
            }
            num_split += stats.windows_with_non_essential_members;
            num_cut += stats.group_union_cuts;
            num_without_essential += stats.group_windows_without_essential;
            num_unpruned += stats.windows_floor_unpruned;
        }
    }
    if phrase_slop.is_some() {
        // Where every candidate holds the phrase, the phrase's windows are the
        // AND's: the members parked for a check are back past the window.
        let mut corpus = group_corpus(block_size);
        corpus.holds_phrase_position = Some(|_, _| true);
        for limit in [Some(10), Some(1)] {
            let search =
                |slop| split_search(&corpus, clauses, limit, slop, true, None, BulkAndMode::Auto);
            let ((phrase, phrase_stats, _), (and, and_stats, _)) =
                (search(phrase_slop), search(None));
            assert_eq!((phrase.0, phrase.1), (and.0, and.1));
            let windows = |stats: &AndWindowStats| (stats.windows_sliced, stats.windows_skipped);
            assert_eq!(windows(&phrase_stats), windows(&and_stats));
        }
    }
    if let Some(is_split) = is_split {
        assert_eq!(num_split > 0, is_split);
    }
    assert_eq!(num_cut > 0, block_size == MAX_POSTING_BLOCK_SIZE);
    if clauses[0] == [0, 5] {
        assert!(num_without_essential > 0);
    }
    if !is_group_lead {
        assert_eq!(num_unpruned > 0, clauses[0].contains(&13));
    }
}

// A conjunction of groups only, read window by window
// (`bulk_conjunction/group_window.rs`).

/// Term ids `0..65` of `window_corpus`: 64 spread terms, each on about one
/// document in nine, then the first dense term.
const SIXTY_FIVE: [usize; 65] = {
    let mut ids = [0; 65];
    let mut id = 0;
    while id < 65 {
        ids[id] = id;
        id += 1;
    }
    ids
};
const DENSE: [usize; 4] = [64, 65, 66, 67];
const DISJOINT: [usize; 4] = [68, 69, 70, 71];
/// `t72`, the half of its documents `t73`, and `t74` on the same as `t72`.
const NESTED_AND_IDENTICAL: [usize; 3] = [72, 73, 74];
const RARE: [usize; 2] = [75, 76];
/// Two pairs of terms on a few ranges of documents only, which overlap in one.
const EARLY_RANGES: [usize; 2] = [77, 78];
const LATE_RANGES: [usize; 2] = [79, 80];
/// Terms with high frequencies before document 1,200 and frequency 1 after.
const STRONG_FIRST: [usize; 4] = [81, 82, 83, 84];
/// Two light terms, each on nine documents in ten.
const LIGHT: [usize; 2] = [85, 86];
/// Two light terms as `LIGHT`, with frequency 1 before document 2,048 and up
/// to 3 from there, and two rare terms from document 2,048 on.
const STEPPED_LIGHT: [usize; 2] = [87, 88];
const LATE_RARE: [usize; 2] = [89, 90];

/// `num_docs` documents: 5,000 span three windows of 2,048 documents, and the
/// ranges of the terms below are set within them.
#[cfg_attr(coverage, coverage(off))]
fn window_corpus(block_size: usize, num_docs: u32) -> SplitCorpus {
    let draw = |doc: u32, salt: u32| {
        let mixed = (doc ^ salt.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        (mixed ^ (mixed >> 13)).wrapping_mul(0xc2b2_ae35) >> 7
    };
    let lengths = (0..num_docs).map(|doc| 1 + draw(doc, 0) % 24).collect();
    let term = |holds: &dyn Fn(u32) -> Option<u32>| -> (Vec<u32>, Vec<u32>) {
        (0..num_docs)
            .filter_map(|doc| Some((doc, holds(doc)?)))
            .unzip()
    };
    let mut terms = Vec::new();
    for salt in 1..=64 {
        terms.push(term(&|doc| {
            (draw(doc, salt) % 9 == 0).then(|| 1 + draw(doc, salt + 100) % 3)
        }));
    }
    // On three documents in four: some 1,500 postings per window, a dozen
    // blocks of 128 that each member crosses inside one window.
    for salt in 200..204 {
        terms.push(term(&|doc| {
            (draw(doc, salt) % 4 != 0).then(|| 1 + draw(doc, salt + 10) % 4)
        }));
    }
    for residue in 0..4 {
        terms.push(term(&|doc| {
            (draw(doc, 300) % 5 == residue).then(|| 1 + draw(doc, 301 + residue) % 3)
        }));
    }
    for modulus in [3, 6, 3] {
        terms.push(term(&|doc| {
            (draw(doc, 400) % modulus == 0).then(|| 1 + draw(doc, 400 + modulus) % 3)
        }));
    }
    for salt in 500..502 {
        terms.push(term(&|doc| (draw(doc, salt) % 150 == 0).then_some(2)));
    }
    let early = |doc: u32| doc < 1_500 || (2_100..2_500).contains(&doc);
    let late = |doc: u32| (1_000..1_600).contains(&doc) || (4_600..4_700).contains(&doc);
    for salt in 600..602 {
        terms.push(term(&|doc| {
            (early(doc) && draw(doc, salt) % 4 == 0).then_some(1)
        }));
    }
    for salt in 610..612 {
        terms.push(term(&|doc| {
            (late(doc) && draw(doc, salt) % 2 == 0).then_some(1)
        }));
    }
    for salt in 700..704 {
        terms.push(term(&|doc| {
            (draw(doc, salt) % 3 == 0).then(|| {
                if doc < 1_200 {
                    6 + draw(doc, salt) % 5
                } else {
                    1
                }
            })
        }));
    }
    for salt in 800..802 {
        terms.push(term(&|doc| (draw(doc, salt) % 10 != 0).then_some(1)));
    }
    for salt in 810..812 {
        terms.push(term(&|doc| {
            (draw(doc, salt) % 10 != 0).then(|| {
                if doc < 2_048 {
                    1
                } else {
                    1 + draw(doc, salt + 5) % 3
                }
            })
        }));
    }
    for salt in 820..822 {
        terms.push(term(&|doc| {
            (doc >= 2_048 && draw(doc, salt) % 150 == 0).then_some(2)
        }));
    }
    SplitCorpus::new(lengths, terms, block_size)
}

/// What a case of `test_group_window_matches_classic` is built to show
/// besides equal results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowShape {
    Read,
    /// Under the floor of limit 1, the window bound skips a window.
    BoundSkips,
    /// A follower's member is moved to the shared documents, not read.
    Probes,
    /// Under a floor the light members are non-essential (from the second
    /// window when the search's own floor rises), pass B takes up far fewer
    /// documents than the groups share, and a scored document holds the second
    /// group only through its light member.
    Splits,
    /// Under the floor of a limit, the windows before the rare members do not
    /// split, so the split test is skipped in some, and a later window splits.
    SplitsAfterStretch,
    /// The classic loop runs instead.
    Classic,
}

/// A conjunction of groups returns the classic loop's candidates, order,
/// pairs, lengths, number scored and published floor, alone and under a
/// sibling's floor (inclusive while it holds the floor up). The cases with
/// many members read fewer documents, to keep each well under a second.
#[rstest]
#[case::two_members_each(&[&SIXTY_FIVE[0..2], &SIXTY_FIVE[2..4]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::three_members_each(&[&SIXTY_FIVE[0..3], &SIXTY_FIVE[3..6]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::five_members_each(&[&SIXTY_FIVE[0..5], &SIXTY_FIVE[5..10]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::twenty_five_members_each(&[&SIXTY_FIVE[0..25], &SIXTY_FIVE[25..50]], LEGACY_BLOCK_SIZE, 3_000, WindowShape::Read)]
#[case::twenty_five_members_in_blocks_of_256(&[&SIXTY_FIVE[0..25], &SIXTY_FIVE[25..50]], MAX_POSTING_BLOCK_SIZE, 3_000, WindowShape::Read)]
#[case::three_groups(&[&SIXTY_FIVE[0..3], &SIXTY_FIVE[3..8], &SIXTY_FIVE[8..16]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::disjoint_members(&[&DISJOINT[..], &SIXTY_FIVE[0..3]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::nested_and_identical_members(&[&NESTED_AND_IDENTICAL[..], &SIXTY_FIVE[0..2]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::members_cross_blocks_in_a_window(&[&DENSE[..], &SIXTY_FIVE[0..5]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::windows_without_a_match(&[&EARLY_RANGES[..], &LATE_RANGES[..]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::bound_skips_windows(&[&STRONG_FIRST[0..2], &STRONG_FIRST[2..4]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::BoundSkips)]
#[case::sparse_lead_probes(&[&RARE[..], &DENSE[..]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Probes)]
#[case::sixty_four_members(&[&SIXTY_FIVE[..64], &DENSE[1..]], LEGACY_BLOCK_SIZE, 2_100, WindowShape::Read)]
#[case::sixty_five_members(&[&SIXTY_FIVE[..], &DENSE[1..]], LEGACY_BLOCK_SIZE, 1_200, WindowShape::Classic)]
#[case::light_beside_rare_members(&[&[LIGHT[0], RARE[0]][..], &[LIGHT[1], RARE[1]]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Splits)]
#[case::three_groups_one_complete(&[&[LIGHT[0], DENSE[0]][..], &[LIGHT[1], DENSE[1]], &RARE[..]], LEGACY_BLOCK_SIZE, 5_000, WindowShape::Read)]
#[case::splits_after_a_stretch(&[&[STEPPED_LIGHT[0], LATE_RARE[0]][..], &[STEPPED_LIGHT[1], LATE_RARE[1]]], LEGACY_BLOCK_SIZE, 9_000, WindowShape::SplitsAfterStretch)]
fn test_group_window_matches_classic(
    #[case] clauses: &[&[usize]],
    #[case] block_size: usize,
    #[case] num_docs: u32,
    #[case] shape: WindowShape,
) {
    let corpus = window_corpus(block_size, num_docs);
    let sibling_floor = published_floor(&corpus, clauses, None);
    let (mut num_skipped, mut num_probed, mut num_shared) = (0, 0, 0);
    let mut is_held_through_light = false;
    for shared_floor in [None, Some(sibling_floor)] {
        for limit in [None, Some(10), Some(1)] {
            let search =
                |mode| split_search(&corpus, clauses, limit, None, true, shared_floor, mode);
            let ((window, stats, _), (classic, classic_stats, _)) =
                (search(BulkAndMode::Auto), search(BulkAndMode::Off));
            assert!(!window.0.is_empty(), "{limit:?} {shared_floor:?}");
            assert_eq!(window, classic, "{limit:?} {shared_floor:?}");
            assert_eq!(stats.windows_sliced > 0, shape != WindowShape::Classic);
            assert_eq!(classic_stats.windows_sliced, 0);
            // Without a floor pass B takes up every document the groups share.
            if (shared_floor, limit) == (None, None) {
                num_shared = stats.group_window_documents;
            }
            if shape == WindowShape::Splits {
                let num_split = stats.windows_with_non_essential_members;
                assert_eq!(num_split == 0, (shared_floor, limit) == (None, None));
                assert!(stats.group_members_non_essential >= num_split);
                if shared_floor.is_none() && limit.is_some() {
                    // The first window opens without a floor; the final pass reads none.
                    assert!(num_split + 1 < stats.windows_sliced, "{limit:?}");
                }
                if shared_floor.is_some() {
                    assert!(
                        stats.group_window_documents * 4 < num_shared,
                        "{limit:?} {} {num_shared}",
                        stats.group_window_documents
                    );
                }
                let light = clauses.len() as u32 + clauses[1][0] as u32;
                let rare = clauses.len() as u32 + clauses[1][1] as u32;
                let holds = |pairs: &[(u32, u32)], term| pairs.iter().any(|pair| pair.0 == term);
                is_held_through_light |= num_split > 0
                    && (window.0.iter())
                        .any(|(_, pairs, _)| holds(pairs, light) && !holds(pairs, rare));
            }
            if shape == WindowShape::SplitsAfterStretch && shared_floor.is_none() && limit.is_some()
            {
                assert!(
                    stats.split_tests_skipped_before_a_split > Some(0),
                    "{limit:?}"
                );
            }
            if limit == Some(1) {
                num_skipped += stats.windows_skipped;
            }
            num_probed += stats.group_members_probed;
        }
    }
    if shape == WindowShape::BoundSkips {
        assert!(num_skipped > 0);
    }
    if shape == WindowShape::Probes {
        assert!(num_probed > 0);
    }
    assert_eq!(is_held_through_light, shape == WindowShape::Splits);
}

/// Narrow windows skip both the 64-bucket prune table and early lead frequency
/// decode when no positive bucket can be pruned (low or inclusive floor).
#[rstest]
#[case::b128(LEGACY_BLOCK_SIZE)]
#[case::b256(MAX_POSTING_BLOCK_SIZE)]
fn narrow_frequency_prune_guard_skips_early_lead_decode_when_unprunable(#[case] block_size: usize) {
    let stride = block_size as u32;
    let num_docs = block_size * 4;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }
    // Block 0 matches doc 0 (score 5+1=6) filling K=1; disjoint freq-6 docs
    // hold follower block max at 6 in both blocks. Block 1 is disjoint.
    let mut lead_ids: Vec<u32> = (0..stride).map(|i| i * 2).collect();
    lead_ids.extend((0..stride).map(|i| stride * 2 + i * 2));
    let mut lead_freqs = vec![1u32; lead_ids.len()];
    lead_freqs[0] = 5;
    let mut fol_ids = vec![0u32];
    fol_ids.extend((1..stride).map(|i| i * 2 + 1));
    fol_ids.extend((0..stride).map(|i| stride * 2 + i * 2 + 1));
    let mut fol_freqs = vec![6u32; fol_ids.len()];
    fol_freqs[0] = 1;

    let make = |term: u32, ids: &[u32], freqs: &[u32]| {
        let list = if block_size == MAX_POSTING_BLOCK_SIZE {
            generate_impact_posting_list_with_freqs_and_block_size(
                ids.to_vec(),
                freqs.to_vec(),
                vec![1; ids.len()],
                block_size,
            )
        } else {
            let max = freqs.iter().copied().max().unwrap_or(1) as f32;
            generate_posting_list_with_freqs(ids.to_vec(), freqs.to_vec(), max, None, true)
        };
        PostingIterator::with_query_weight(format!("t{term}"), term, term, 1.0, list, num_docs)
    };
    let run = |mode, shared_floor: Option<f32>| {
        let postings = [
            make(0, &lead_ids, &lead_freqs),
            make(1, &fol_ids, &fol_freqs),
        ];
        let mut wand = Wand::new(Operator::And, postings.into_iter(), &docs, UnitScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(WideOverride::Off);
        if let Some(floor) = shared_floor {
            wand = wand.with_shared_threshold(Arc::new(AtomicU32::new(floor.to_bits())));
        }
        let hits: Vec<_> = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(1)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        (
            hits,
            wand.lead[0].frequency_blocks_decoded(),
            wand.and_window_stats.windows_frequency_pruned,
        )
    };

    // Exclusive floor 6.0 (1+6 > 6) and inclusive shared floor 7.0 (1+6 <= 7)
    // must both skip early lead frequency decode on disjoint block 1.
    for floor in [None, Some(7.0)] {
        let (classic, ..) = run(BulkAndMode::Off, floor);
        let (bulk, decodes, pruned) = run(BulkAndMode::On, floor);
        assert_eq!(bulk, classic);
        assert_eq!(decodes, 1);
        assert_eq!(pruned, 0);
    }
}

/// The narrow prune guard must not assume scorer monotonicity in frequency and
/// must stay exact with zero-frequency postings.
#[test]
fn narrow_frequency_prune_guard_handles_non_monotone_and_zero_freq_scorer() {
    struct NonMonotoneScorer;
    impl Scorer for NonMonotoneScorer {
        fn query_weight(&self, _: &str) -> f32 {
            1.0
        }
        fn doc_weight(&self, freq: u32, _: u32) -> f32 {
            match freq {
                0 => 0.0,
                1 => 10.0,
                2 => 1.0,
                _ => 9.0,
            }
        }
        fn impact_doc_weight_upper_bound(&self, _: u32, _: u32) -> f32 {
            10.0
        }
    }

    let block_size = MAX_POSTING_BLOCK_SIZE;
    let num_docs = block_size * 2;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }
    let ids: Vec<u32> = (0..num_docs as u32).collect();
    let mut lead_freqs = vec![2u32; num_docs];
    lead_freqs[0] = 1;
    lead_freqs[block_size] = 0;
    lead_freqs[block_size + 1] = 1;
    lead_freqs[block_size + 2] = 3;
    let fol_freqs = vec![2u32; num_docs];

    let run = |mode, limit| {
        let postings = [(0, &lead_freqs), (1, &fol_freqs)]
            .into_iter()
            .map(|(t, f)| {
                PostingIterator::with_query_weight(
                    format!("t{t}"),
                    t,
                    t,
                    1.0,
                    generate_impact_posting_list_with_freqs_and_block_size(
                        ids.clone(),
                        f.clone(),
                        vec![1; num_docs],
                        block_size,
                    ),
                    num_docs,
                )
            });
        let mut wand = Wand::new(Operator::And, postings, &docs, NonMonotoneScorer)
            .with_bulk_and_mode(mode)
            .with_bulk_and_wide(WideOverride::Off);
        let hits: Vec<_> = wand
            .search(
                &FtsSearchParams::default().with_limit(Some(limit)),
                &NoOpMetricsCollector,
            )
            .unwrap()
            .into_iter()
            .map(|h| (h.document, h.score.to_bits()))
            .collect();
        (hits, wand.and_window_stats.windows_frequency_pruned)
    };

    // K=1: lut[1]=10 cannot prune at limit=1, yet lut[2]=1 can; min_pos_bound=1 enables pruning.
    let (classic1, _) = run(BulkAndMode::Off, 1);
    let (bulk1, pruned1) = run(BulkAndMode::On, 1);
    assert_eq!(bulk1, classic1);
    assert!(pruned1 > 0);
    assert_eq!(run(BulkAndMode::On, 300).0, run(BulkAndMode::Off, 300).0);
}

/// Four-clause narrow conjunction with a positive but non-pruning floor must
/// route through `MERGE_WINDOW_DOCS_N` (both host SIMD and portable kernels)
/// while skipping early lead frequency decode on disjoint blocks and matching
/// classic results across `wand_factor` values.
#[test]
fn narrow_merge_window_docs_n_four_clauses_low_floor_and_portable() {
    let block_size = MAX_POSTING_BLOCK_SIZE;
    let stride = block_size as u32;
    let num_docs = block_size * 3;
    let mut docs = DocSet::default();
    for doc_id in 0..num_docs {
        docs.append(doc_id as u64, 1);
    }

    // Block 0 matches doc 0 (score = 2+1+1+1 = 5), filling K=1; high follower
    // block maxes (6 each => others = 18 > 5) keep block 1 & 2 unprunable.
    // Block 1 is disjoint (must skip early lead freq decode); block 2 matches
    // doc `stride*2` (score = 3+2+2+2 = 9, wins top-1 via MERGE_WINDOW_DOCS_N).
    let mut lead_ids: Vec<u32> = (0..stride).map(|i| i * 2).collect();
    lead_ids.extend((0..stride).map(|i| stride * 2 + i * 2));
    let mut lead_freqs = vec![1u32; lead_ids.len()];
    lead_freqs[0] = 2;
    lead_freqs[block_size] = 3;

    let mut fol_ids = vec![0u32];
    fol_ids.extend((1..stride).map(|i| i * 2 + 1));
    fol_ids.push(stride * 2);
    fol_ids.extend((1..stride).map(|i| stride * 2 + i * 2 + 1));
    let mut fol_freqs = vec![6u32; fol_ids.len()];
    fol_freqs[0] = 1;
    fol_freqs[block_size] = 2;

    let build = || {
        let make = |term: u32, ids: &[u32], freqs: &[u32]| {
            PostingIterator::with_query_weight(
                format!("t{term}"),
                term,
                term,
                1.0,
                generate_impact_posting_list_with_freqs_and_block_size(
                    ids.to_vec(),
                    freqs.to_vec(),
                    vec![1; ids.len()],
                    block_size,
                ),
                num_docs,
            )
        };
        vec![
            make(0, &lead_ids, &lead_freqs),
            make(1, &fol_ids, &fol_freqs),
            make(2, &fol_ids, &fol_freqs),
            make(3, &fol_ids, &fol_freqs),
        ]
    };

    for wand_factor in [0.5_f32, 1.0] {
        let params = FtsSearchParams::default()
            .with_limit(Some(1))
            .with_wand_factor(wand_factor);
        let run = |mode, portable| {
            let mut wand = Wand::new(Operator::And, build().into_iter(), &docs, UnitScorer)
                .with_bulk_and_mode(mode)
                .with_bulk_and_wide(WideOverride::Off);
            if portable {
                wand = wand.with_portable_merge_kernels();
            }
            let hits: Vec<_> = wand
                .search(&params, &NoOpMetricsCollector)
                .unwrap()
                .into_iter()
                .map(|h| (h.document, h.score.to_bits()))
                .collect();
            (
                hits,
                wand.and_window_stats.pairwise_intersections,
                wand.and_window_stats.windows_frequency_pruned,
            )
        };
        let (classic, ..) = run(BulkAndMode::Off, false);
        let (native, pairwise, pruned) = run(BulkAndMode::On, false);
        let (portable, ..) = run(BulkAndMode::On, true);
        assert_eq!(native, classic);
        assert_eq!(portable, classic);
        assert_eq!(pairwise, 1, "only block 0 (floor == 0) uses pairwise");
        assert_eq!(pruned, 0);
    }
}
